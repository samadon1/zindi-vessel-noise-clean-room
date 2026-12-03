"""v13 Full-Scale Trainer:
- 32-channel Dual-Sharpness (w^2 + w^6) + Two-Source Residual Peel + Flanking-BG fixed similarity features.
- Fixed median-bg-minute SNR scaling (eliminates +22..67 dB mean-bg tail mismatch).
- Two distinct architectures:
    --arch ms_axial  : MultiScaleAxialNet (w=256, d=12, 3 regularized SDPA Axial blocks)
    --arch res_wide  : WideFreqResNet (w=320, d=14, multi-scale convs + freq_emb + event_head, NO axial attn, ~2x faster!)
- Supports --all-stations (trains on ALL 10 SA stations from bg_windows.npz + incomplete_windows.npz per thread 36366!).
- Keeps id_w=0.30 ON throughout + 2x time-reversed backgrounds + p_drift=0.12 + EMA (0.999).
"""
import argparse, copy, dataclasses, json, math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from vnoise import backgrounds as B
from vnoise.core import N_MIN, score
from vnoise.gpusim2 import Sim2Config, _slice, bg_weights, cell_energy, pack_segments, sim_batch2
from vnoise.libmatch_v13 import build_library_v13, prep_v13
from train_v12 import MultiScaleAxialNet, MultiScaleBlock, shares, update_ema


class WideFreqResNet(nn.Module):
    """4th distinct family: Wide (w=320, d=14) Multi-Scale 2D ResNet with learnable frequency
    positional embeddings, per-minute full-spectrum event head, and DropPath (no axial attn -> 2x faster)."""
    def __init__(self, w=320, depth=14, n_ids=0, cin=32, drop_path=0.06):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin, w, 3, padding=1), nn.BatchNorm2d(w), nn.GELU())
        self.freq_emb = nn.Parameter(torch.randn(1, w, 1, 25) * 0.02)
        blocks = [MultiScaleBlock(w, drop_path=drop_path * (i / max(1, depth - 1))) for i in range(depth)]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Conv2d(w, 3, 1)
        self.event = nn.Conv2d(w, 2, (1, 25))
        nn.init.zeros_(self.event.weight)
        nn.init.zeros_(self.event.bias)
        self.idhead = nn.Conv2d(w, n_ids, 1) if n_ids else None

    def forward(self, x, ids=False):
        h = self.stem(x) + self.freq_emb
        h = self.body(h)
        logits = self.head(h).float()
        added, cls = self.event(h).float().unbind(1)
        logits = logits + torch.stack([-added, added + cls, added - cls], dim=1)
        return (logits, self.idhead(h).float()) if ids else logits


def sim_batch_v13(BG, pk, B_n, g, cfg, bgw=None):
    """Like sim_batch2(with_ids=True), but handles naturally-incomplete background windows (NaNs)
    AND scales slice SNR relative to the MEDIAN background minute energy (fixing the mean-bg tail bug!)."""
    dev = BG.device
    R = lambda *s: torch.rand(*s, device=dev, generator=g)
    bi = torch.randint(len(BG), (B_n,), device=dev, generator=g) if bgw is None else torch.multinomial(bgw, B_n, replacement=True, generator=g)
    bg_db = BG[bi]
    bg_fin = torch.isfinite(bg_db)
    med = torch.nanmedian(bg_db.flatten(1), dim=1).values[:, None, None]
    bg = torch.where(bg_fin, 10.0 ** ((bg_db - med) / 10.0), torch.zeros_like(bg_db))

    obs = bg_fin.all(2, keepdim=True)  # preserve any natural missing minutes
    obs[:, 0, 0] = obs[:, 0, 0] & (R(B_n) >= cfg.p_miss_first)
    obs[:, -1, 0] = obs[:, -1, 0] & (R(B_n) >= cfg.p_miss_last)

    # MEDIAN observed background minute energy (eliminates +35..67 dB mean-bg spikes!)
    bg_min_e = bg.sum(2)
    bg_min_obs = torch.where(obs[:, :, 0], bg_min_e, torch.full_like(bg_min_e, float("nan")))
    bm = torch.nanmedian(bg_min_obs, dim=1).values.clamp(min=1e-30)

    cum = torch.cumsum(torch.tensor(cfg.p_events, device=dev), 0)
    K = (R(B_n)[:, None] > cum[None, :-1]).sum(1)
    ves = torch.zeros_like(bg); dec = torch.zeros_like(bg)
    top = torch.zeros_like(bg); ids = torch.full(bg.shape, -1, dtype=torch.long, device=dev)

    for j in range(len(cfg.p_events) - 1):
        isv = R(B_n) < cfg.p_vessel
        E, cid = _slice(pk, isv, B_n, g, cfg)
        E = E * obs
        a = E.sum((1, 2))
        snr = (cfg.snr_mu_db + cfg.snr_sd_db * torch.randn(B_n, device=dev, generator=g)).clamp(cfg.snr_lo_db, cfg.snr_hi_db)
        peak = E.sum(2).max(1).values
        sc = 10.0 ** (snr / 10.0) * bm / peak.clamp(min=1e-30)
        E = E * torch.where((K > j) & (a > 0), sc, torch.zeros_like(sc))[:, None, None]
        ids = torch.where(E > top, cid[:, None, None].expand_as(ids), ids)
        top = torch.maximum(top, E)
        ves = ves + torch.where(isv[:, None, None], E, torch.zeros_like(E))
        dec = dec + torch.where(isv[:, None, None], torch.zeros_like(E), E)

    total = (bg + ves + dec).clamp(min=1e-30)
    den = (total * obs).sum((1, 2)).clamp(min=1e-30)
    X = 10.0 * torch.log10(total) + med
    if cfg.round_db:
        X = torch.round(X / cfg.round_db) * cfg.round_db
    X = torch.where(obs, X, torch.full_like(X, float("nan")))
    ids = torch.where(obs & (top > bg), ids, torch.full_like(ids, -1))
    return X, (ves * obs).sum((1, 2)) / den, (dec * obs).sum((1, 2)) / den, (ves / total) * obs, (dec / total) * obs, ids


def bg_weights_nan(BG, cfg):
    """NaN-safe sampling weights over background windows (N, 15, 25)."""
    lev = torch.nanmedian(BG.flatten(1), dim=1).values
    mean_b = torch.nanmean(BG, dim=1, keepdim=True)
    sd = torch.nanmean((BG - mean_b).pow(2), dim=1).sqrt().nanmean(1)
    w = torch.exp(cfg.bg_lev_tilt * (lev - lev.mean()) / 10.0) * sd.clamp(min=0.05) ** cfg.bg_sd_pow
    w = torch.where(torch.isfinite(w) & (w > 0), w, torch.zeros_like(w))
    return w / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("ms_axial", "res_wide"), default="ms_axial")
    ap.add_argument("--all-stations", action="store_true", help="train on ALL 10 SA stations (bg_windows + incomplete_windows)")
    ap.add_argument("--steps", type=int, default=44000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--n-val", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--cell-w", type=float, default=0.15)
    ap.add_argument("--id-w", type=float, default=0.30)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--test", default="data/raw/Test.csv")
    ap.add_argument("--sample", default="data/raw/sample_submission.csv")
    ap.add_argument("--cfg", default="src_seg=60,exact=1,p_r1=0.5,knot_sd=2.2,tilt_sd=0,ripple_sd=0,p_envelope=0,snr_mu_db=2.5,snr_sd_db=7,snr_hi_db=13,p_events=0.06/0.48/0.37/0.09,p_drift=0.12,drift_sd=1.8,bg_lev_tilt=0.35,bg_sd_pow=0.65")
    ap.add_argument("--tag", default="v13")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp = dev.type == "cuda"
    print(f"arch={a.arch} all_stations={a.all_stations} device={dev} dtype={amp_dtype}", flush=True)

    S = np.load("data/cache/vtuad_seg.npz")["S"]
    idx = pd.read_csv("data/cache/vtuad_seg_index.csv")
    pk_tr = pack_segments(S, idx, dev)
    lib = build_library_v13(pk_tr)
    print(f"lib1={len(lib['L'])} lib_hi={len(lib['L_hi'])} lib2_v={len(lib['L2_v'])} lib2_b={len(lib['L2_b'])}", flush=True)

    bg = B.load()
    tr, vt, vs = B.split(bg)
    base_cfg = Sim2Config()
    tcfg = dataclasses.replace(
        base_cfg,
        **{k: (tuple(float(z) for z in v.split("/")) if "/" in v else float(v))
           for k, v in (kv.split("=") for kv in a.cfg.split(",") if kv)},
    )
    v5_cfg = dataclasses.replace(tcfg, p_drift=0.0)
    use_bgw = bool(tcfg.bg_lev_tilt or tcfg.bg_sd_pow)

    t0 = time.time()
    def precompute(X):
        outs, ws = [], []
        batch = 512 if dev.type == "cuda" else 64
        with torch.no_grad():
            for i in range(0, len(X), batch):
                x = X[i:i + batch]
                outs.append(prep_v13(x, lib).to(torch.float16 if dev.type == "cuda" else torch.float32))
                ws.append(cell_energy(x))
        return torch.cat(outs), torch.cat(ws)

    # Exact v5 validation sets (seed 1005) for apples-to-apples comparison against v8k/v9b/v12a!
    V_pre = {}
    gv = torch.Generator(device=dev)
    gv.manual_seed(1005)
    with torch.no_grad():
        for nm_, rows_ in (("time_seen_v5", vt), ("stn_seen_v5", vs)):
            Bv = torch.from_numpy(bg["X"][rows_]).to(dev)
            Xv, yv, dv = sim_batch2(Bv, pk_tr, a.n_val, gv, v5_cfg, bgw=bg_weights(Bv, v5_cfg) if use_bgw else None)
            Tv, Wv = precompute(Xv)
            V_pre[nm_] = (Tv, Wv, yv.cpu().numpy(), dv.cpu().numpy())
            del Xv

    Xt_pre = None
    sample_df = None
    if a.test and Path(a.test).is_file() and Path(a.sample).is_file():
        te = pd.read_csv(a.test, dtype={"ID": str}).set_index("ID")
        sample_df = pd.read_csv(a.sample, dtype={"ID": str}).set_index("ID")
        Xt = torch.from_numpy(te.loc[sample_df.index].to_numpy(np.float32).reshape(-1, 15, 25)).to(dev)
        Xt_pre = precompute(Xt)
        del Xt
        print(f"precomputed test features: {tuple(Xt_pre[0].shape)}", flush=True)

    # Build training background pool
    if a.all_stations:
        bg_list = [bg["X"]]
        inc_p = Path("data/cache/incomplete_windows.npz")
        if inc_p.is_file():
            inc = np.load(inc_p)
            for k_inc in ("train_x", "period_x", "station_x"):
                arr = inc[k_inc]
                # Keep windows with >= 12 fully finite minutes
                ok_w = np.isfinite(arr).all(2).sum(1) >= 12
                if ok_w.any():
                    bg_list.append(arr[ok_w].astype(np.float32))
        BG_raw = torch.from_numpy(np.concatenate(bg_list, axis=0)).to(dev)
    else:
        BG_raw = torch.from_numpy(bg["X"][tr]).to(dev)

    # 2x time-reversal augmentation on backgrounds
    BG = torch.cat([BG_raw, BG_raw.flip(1)], 0)
    BGW = bg_weights_nan(BG, tcfg) if use_bgw else None
    del BG_raw
    print(f"training backgrounds: {len(BG)} (all_stations={a.all_stations}, 2x time-rev)", flush=True)

    g = torch.Generator(device=dev)
    g.manual_seed(a.seed)

    if a.arch == "ms_axial":
        net = MultiScaleAxialNet(a.width, a.depth, n_ids=len(idx) if a.id_w > 0 else 0, cin=32, attn_every=4).to(dev)
    else:
        net = WideFreqResNet(a.width, a.depth, n_ids=len(idx) if a.id_w > 0 else 0, cin=32).to(dev)
    if dev.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.08)
    scaler = torch.amp.GradScaler(enabled=amp and not use_bf16)

    a.out.mkdir(parents=True, exist_ok=True)
    print(f"setup {time.time()-t0:.1f}s; {sum(p.numel() for p in net.parameters())/1e6:.2f}M params", flush=True)

    def predict_pre(model, T_pre, W_pre):
        model.eval()
        out = []
        batch = 512 if dev.type == "cuda" else 64
        with torch.no_grad(), torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
            for i in range(0, len(T_pre), batch):
                sv, sd_, _ = shares(model(T_pre[i:i + batch].to(dev, dtype=torch.float32)), W_pre[i:i + batch].to(dev))
                out.append(torch.stack([sv, sd_], 1).float().cpu().numpy())
        return np.concatenate(out)

    def save_test_preds(model, suffix):
        if Xt_pre is None:
            return
        p = np.clip(predict_pre(model, Xt_pre[0], Xt_pre[1])[:, 0], 0.0, 1.0).astype(np.float64)
        np.save(a.out / f"pred_{a.tag}_{suffix}.npy", p)
        sub = sample_df.copy()
        sub["share_added_vessel"] = p
        sub["score_added_vessel"] = p
        sub.to_csv(a.out / f"sub_{a.tag}_{suffix}.csv")
        print(f"  saved sub_{a.tag}_{suffix}.csv mean={p.mean():.5f} std={p.std():.5f}", flush=True)

    best_mean = -1.0
    history = []
    t_train = time.time()
    acc_rmse = 0.0
    acc_n = 0

    for step in range(1, a.steps + 1):
        net.train()
        with torch.no_grad():
            X, y, d, fv, fd, ids = sim_batch_v13(BG, pk_tr, a.bs, g, tcfg, bgw=BGW)
            T = prep_v13(X, lib)
            w = cell_energy(X)
            obs = torch.isfinite(X)
            tgt = torch.stack([1.0 - fv - fd, fv, fd], 1).clamp(0.0, 1.0)

        with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
            lg, lid = net(T, ids=True)
        sv, sd_, _ = shares(lg, w)

        rmse_v = torch.sqrt(nn.functional.mse_loss(sv, y) + 1e-8)
        rmse_d = torch.sqrt(nn.functional.mse_loss(sd_, d) + 1e-8)
        ce = -(tgt * torch.log_softmax(lg.float(), 1)).sum(1)
        cell_loss = 0.5 * ((ce * obs).sum() / obs.sum().clamp(min=1)) + 0.5 * (ce * w).sum((1, 2)).mean()

        loss = rmse_v + 0.3 * rmse_d + a.cell_w * cell_loss
        if a.id_w > 0 and (ids >= 0).any():
            loss = loss + a.id_w * nn.functional.cross_entropy(lid.float(), ids, ignore_index=-1)

        opt.zero_grad(set_to_none=True)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
        update_ema(ema_net, net, min(a.ema_decay, 1.0 - 1.0 / (step + 10.0)))

        acc_rmse += rmse_v.item()
        acc_n += 1

        if step == 50:
            s_per = (time.time() - t_train) / 50.0
            print(f"50 steps: {s_per:.3f} s/step -> est {s_per * a.steps / 60:.1f} min total", flush=True)

        if step % a.eval_every == 0 or step == a.steps:
            res = {"step": step, "tr_rmse": round(acc_rmse / acc_n, 5), "elapsed_m": round((time.time() - t_train) / 60.0, 2)}
            acc_rmse = 0.0
            acc_n = 0
            for label, mdl in (("raw", net), ("ema", ema_net)):
                vals = []
                for k_, (Tv, Wv, yv, dv) in V_pre.items():
                    p = predict_pre(mdl, Tv, Wv)
                    sc = score(yv, p[:, 0])
                    res[f"{label}_{k_}"] = round(sc, 5)
                    vals.append(sc)
                    if k_ == "time_seen_v5" and label == "ema":
                        res["ema_total_added"] = round(score(yv + dv, p.sum(1)), 5)
                if label == "ema":
                    mean_sc = float(np.mean(vals))
                    res["ema_v5_mean"] = round(mean_sc, 5)
                    if mean_sc > best_mean:
                        best_mean = mean_sc
                        torch.save(ema_net.state_dict(), a.out / f"best_{a.tag}_ema.pt")
                        if step >= a.steps // 4:
                            save_test_preds(ema_net, "best_ema")
            history.append(res)
            print(json.dumps(res), flush=True)
            (a.out / f"history_{a.tag}.json").write_text(json.dumps(history, indent=2) + "\n")

    torch.save(ema_net.state_dict(), a.out / f"final_{a.tag}_ema.pt")
    save_test_preds(ema_net, "final_ema")


if __name__ == "__main__":
    main()

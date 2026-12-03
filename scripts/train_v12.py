"""v12 Multi-Scale Axial-ConvNeXt DenseNet with:
1. 26-channel two-source residual-peeled 5-knot fixed similarity + flanking-bg + edge Laplacian.
2. Multi-scale parallel (3x3 + 1x5 freq + 5x1 time) residual blocks + DropPath + SDPA Axial Attention
   (genuinely distinct 3rd architectural family from v8k ResNet and v9b Axial-ResNet!).
3. Background time-reversal augmentation (p=0.5 on BG before pasting forward VTUAD slices) + stronger
   weight decay (5e-4) + attention dropout (0.08) to eliminate v9b's train-val background overfitting!
4. Keeps id_w=0.30 ON throughout training + mild channel drift (p_drift=0.12, drift_sd=1.8).
5. Evaluates on exact clean v5 validation sets (seed 1005) + drift val set + saves best predictions incrementally.
"""
import argparse, copy, dataclasses, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

sys.path.insert(0, "src")
from vnoise import backgrounds as B
from vnoise.core import score
from vnoise.gpusim2 import Sim2Config, bg_weights, cell_energy, pack_segments, sim_batch2
from vnoise.libmatch_v12 import build_library_v12, prep_v12


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p <= 0.0:
            return x
        keep = 1.0 - self.p
        mask = torch.empty((x.shape[0], 1, 1, 1), dtype=x.dtype, device=x.device).bernoulli_(keep)
        return x * mask / keep


class MultiScaleBlock(nn.Module):
    """Multi-scale 2D block: parallel 3x3 + depthwise 1x5 (frequency) + depthwise 5x1 (time) + SE + DropPath."""
    def __init__(self, c, drop_path=0.0):
        super().__init__()
        self.c3 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.cf = nn.Conv2d(c, c, (1, 5), padding=(0, 2), groups=c, bias=False)
        self.ct = nn.Conv2d(c, c, (5, 1), padding=(2, 0), groups=c, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.se = nn.Sequential(nn.Linear(c, c // 4), nn.GELU(), nn.Linear(c // 4, c))
        self.dp = DropPath(drop_path)

    def forward(self, x):
        h = nn.functional.gelu(self.bn1(self.c3(x) + self.cf(x) + self.ct(x)))
        h = self.bn2(self.c2(h))
        h = h * torch.sigmoid(self.se(h.mean((2, 3))))[:, :, None, None]
        return nn.functional.gelu(x + self.dp(h))


class RegularizedAxialBlock(nn.Module):
    def __init__(self, c, heads=8, attn_drop=0.08, drop_path=0.05):
        super().__init__()
        self.heads = heads
        self.hd = c // heads
        self.attn_drop = attn_drop
        self.norm_f = nn.LayerNorm(c)
        self.qkv_f = nn.Linear(c, 3 * c, bias=False)
        self.proj_f = nn.Linear(c, c)
        self.gamma_f = nn.Parameter(torch.zeros(1))

        self.norm_t = nn.LayerNorm(c)
        self.qkv_t = nn.Linear(c, 3 * c, bias=False)
        self.proj_t = nn.Linear(c, c)
        self.gamma_t = nn.Parameter(torch.zeros(1))

        self.norm_ff = nn.LayerNorm(c)
        self.ff = nn.Sequential(nn.Linear(c, c * 2), nn.GELU(), nn.Dropout(attn_drop), nn.Linear(c * 2, c))
        self.gamma_ff = nn.Parameter(torch.zeros(1))
        self.dp = DropPath(drop_path)

    def _sdpa(self, x, norm, qkv_lin, proj_lin):
        N, L, C = x.shape
        q, k, v = qkv_lin(norm(x)).view(N, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4).unbind(0)
        dp = self.attn_drop if self.training else 0.0
        out = nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=dp)
        return proj_lin(out.transpose(1, 2).reshape(N, L, C))

    def forward(self, x):
        B, C, T, F = x.shape
        xf = x.permute(0, 2, 3, 1).reshape(B * T, F, C)
        xf = xf + self.gamma_f * self._sdpa(xf, self.norm_f, self.qkv_f, self.proj_f)
        xt = xf.reshape(B, T, F, C).permute(0, 2, 1, 3).reshape(B * F, T, C)
        xt = xt + self.gamma_t * self._sdpa(xt, self.norm_t, self.qkv_t, self.proj_t)
        xt = xt + self.gamma_ff * self.ff(self.norm_ff(xt))
        out = xt.reshape(B, F, T, C).permute(0, 3, 2, 1)
        return x + self.dp(out - x)


class MultiScaleAxialNet(nn.Module):
    def __init__(self, w=256, depth=12, n_ids=0, cin=26, attn_every=4, heads=8, drop_path=0.06):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin, w, 3, padding=1), nn.BatchNorm2d(w), nn.GELU())
        self.freq_emb = nn.Parameter(torch.randn(1, w, 1, 25) * 0.02)
        blocks = []
        for i in range(depth):
            dp = drop_path * (i / max(1, depth - 1))
            blocks.append(MultiScaleBlock(w, drop_path=dp))
            if attn_every > 0 and (i + 1) % attn_every == 0:
                blocks.append(RegularizedAxialBlock(w, heads=heads, attn_drop=0.08, drop_path=dp))
        self.body = nn.Sequential(*blocks)
        self.head = nn.Conv2d(w, 3, 1)
        self.event = nn.Conv2d(w, 2, (1, 25))
        nn.init.zeros_(self.event.weight)
        nn.init.zeros_(self.event.bias)
        self.idhead = nn.Conv2d(w, n_ids, 1) if n_ids else None

    def forward(self, x, ids=False):
        # Note: freq_emb ONLY (no time_emb so network stays strictly time-shift equivariant and cannot memorize bg time indices!)
        h = self.stem(x) + self.freq_emb
        h = self.body(h)
        logits = self.head(h).float()
        added, cls = self.event(h).float().unbind(1)
        logits = logits + torch.stack([-added, added + cls, added - cls], dim=1)
        return (logits, self.idhead(h).float()) if ids else logits


def shares(logits, w):
    f = torch.softmax(logits.float(), 1)
    return (f[:, 1] * w).sum((1, 2)), (f[:, 2] * w).sum((1, 2)), f


def update_ema(ema_net, net, decay):
    with torch.no_grad():
        for p_e, p in zip(ema_net.parameters(), net.parameters()):
            p_e.lerp_(p, 1.0 - decay)
        for b_e, b in zip(ema_net.buffers(), net.buffers()):
            b_e.copy_(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=44000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--n-val", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=12)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--attn-every", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--cell-w", type=float, default=0.15)
    ap.add_argument("--id-w", type=float, default=0.30)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--test", default="data/raw/Test.csv")
    ap.add_argument("--sample", default="data/raw/sample_submission.csv")
    ap.add_argument("--cfg", default="src_seg=60,exact=1,p_r1=0.5,knot_sd=2.2,tilt_sd=0,ripple_sd=0,p_envelope=0,snr_mu_db=2.5,snr_sd_db=7,snr_hi_db=13,p_events=0.06/0.48/0.37/0.09,p_drift=0.12,drift_sd=1.8,bg_lev_tilt=0.35,bg_sd_pow=0.65")
    ap.add_argument("--tag", default="v12a")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp = dev.type == "cuda"
    print(f"device={dev} amp={amp} dtype={amp_dtype}", flush=True)

    S = np.load("data/cache/vtuad_seg.npz")["S"]
    idx = pd.read_csv("data/cache/vtuad_seg_index.csv")
    pk_tr = pack_segments(S, idx, dev)
    lib = build_library_v12(pk_tr)
    print(f"lib1={len(lib['L'])} lib2_v={len(lib['L2_v'])} lib2_b={len(lib['L2_b'])} clips={lib['n_clips']}", flush=True)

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
    print("train recipe:", tcfg, flush=True)

    t0 = time.time()
    def precompute(X):
        outs, ws = [], []
        batch = 512 if dev.type == "cuda" else 64
        with torch.no_grad():
            for i in range(0, len(X), batch):
                x = X[i:i + batch]
                outs.append(prep_v12(x, lib).to(torch.float16 if dev.type == "cuda" else torch.float32))
                ws.append(cell_energy(x))
        return torch.cat(outs), torch.cat(ws)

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
        Bv = torch.from_numpy(bg["X"][vt]).to(dev)
        Xv, yv, dv = sim_batch2(Bv, pk_tr, a.n_val // 2, gv, tcfg, bgw=bg_weights(Bv, tcfg) if use_bgw else None)
        Tv, Wv = precompute(Xv)
        V_pre["time_drift"] = (Tv, Wv, yv.cpu().numpy(), dv.cpu().numpy())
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

    # Double training background pool via exact time-reversal augmentation (zero seam, physically valid for stationary ocean bg!)
    BG_raw = torch.from_numpy(bg["X"][tr]).to(dev)
    BG = torch.cat([BG_raw, BG_raw.flip(1)], 0)
    BGW = bg_weights(BG, tcfg) if use_bgw else None
    del BG_raw
    print(f"augmented training backgrounds: {len(BG)} (2x via time-reversal)", flush=True)

    g = torch.Generator(device=dev)
    g.manual_seed(a.seed)

    net = MultiScaleAxialNet(a.width, a.depth, n_ids=len(idx) if a.id_w > 0 else 0, cin=26, attn_every=a.attn_every).to(dev)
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
            X, y, d, fv, fd, ids = sim_batch2(BG, pk_tr, a.bs, g, tcfg, with_ids=True, bgw=BGW)
            T = prep_v12(X, lib)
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
                    if k_ != "time_drift":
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

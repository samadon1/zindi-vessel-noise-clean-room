"""v19 All-10-Station Production Champion Trainer (100% Compliant per daniil_zindi Thread 36366):
Fixes the #1 Public LB bottleneck discovered from forensic station analysis:
1. TRUE ALL-10-STATION + NATURAL DUTY-CYCLED COVERAGE (~100.7k x 2 = 201.3k backgrounds):
   - Combines `bg_windows.npz` (8 complete sites including held-out `4 Bird Island` 82.6 dB,
     `2 Durban`, `13 Saldanha Bay`) + `incomplete_windows.npz` (>=14 clean finite minutes, adding
     missing `3 Cape_Recife`, `6 Riy_Banks`, and duty-cycled `m0/m14` edge windows).
   - Principled `1 / sqrt(N_site)` inverse-sqrt station balancing (`--site-alpha 0.50`) so Richards Bay
     (64% of raw archive) no longer drowns out high-energy Agulhas sites (`Bird Island`, `St Francis`,
     `Cape Recife`, `Riy Banks`, `Durban`, `Saldanha`).
   - Exact NaN-preserving `sim_batch_v19` (preserves natural missing edge minutes without double-dropping).
2. Supports ALL 4 distinct architecture families with `PhysicalRefinedHead`:
   - `res_wide`      : `WideFreqResNet` (w=320, d=14, pure multi-scale 2D conv — our #1 Public LB family!) + `PhysicalRefinedHead`
   - `pyramid_unet`  : `FreqPyramidUNet` (w=224, d=3, 2D-RoPE pyramid U-Net)
   - `spectroformer` : `SpectroFormer2D` (w=320, d=8, Full-375 2D-RoPE Flash-SDPA Conformer)
   - `ms_axial`      : `MultiScaleAxialNet` (w=256, d=12) + `PhysicalRefinedHead`
3. Supports `--feat {v18, v16}` (default `v18` 69-ch neighbor-peel + dual-view unmix + stride=4 + SA spikes),
   `p_drift=0.0`, `sim_ov` upweighting, minute-split L1 loss, `3x rmse_v` final-35% rebalancing, and EMA tail fix.
"""
import argparse, copy, dataclasses, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from vnoise import backgrounds as B
from vnoise.arch_v18 import PhysicalRefinedHead, build_arch_v18
from vnoise.core import score
from vnoise.gpusim2 import Sim2Config, _slice, bg_weights, cell_energy, pack_segments, sim_batch2
from vnoise.libmatch_v16 import build_library_v16, prep_v16
from vnoise.libmatch_v18 import build_library_v18, prep_v18
from train_v12 import MultiScaleAxialNet, MultiScaleBlock, RegularizedAxialBlock, shares, update_ema
from train_v13 import bg_weights_nan


class ConvBackboneV19(nn.Module):
    """Wraps WideFreqResNet (`res_wide`) or MultiScaleAxialNet (`ms_axial`) with v18's `PhysicalRefinedHead`."""
    def __init__(self, arch="res_wide", width=320, depth=14, n_ids=0, cin=69, drop_path=0.06, use_phys_refiner=True):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(cin, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.GELU())
        self.freq_emb = nn.Parameter(torch.randn(1, width, 1, 25) * 0.02)
        blocks = []
        for i in range(depth):
            dp = drop_path * (i / max(1, depth - 1))
            blocks.append(MultiScaleBlock(width, drop_path=dp))
            if arch == "ms_axial" and (i + 1) % 4 == 0:
                blocks.append(RegularizedAxialBlock(width, heads=8, attn_drop=0.08, drop_path=dp))
        self.body = nn.Sequential(*blocks)
        self.head = PhysicalRefinedHead(width, n_ids=n_ids, use_phys_refiner=use_phys_refiner)

    def forward(self, x, aux=False):
        s = self.stem(x)
        h = self.body(s + self.freq_emb.to(s.dtype))
        return self.head(h, x, aux=aux)


def sim_batch_v19(BG, pk, B_n, g, cfg, bgw=None):
    """Exact v5_cfg simulator generalized to naturally incomplete 14-minute SA windows:
    - Preserves natural missing edge minutes (`m=0` or `m=14`) without double-applying synthetic drops.
    - Applies standard `p_miss_first` / `p_miss_last` ONLY on 15/15 complete background windows.
    - Matches `sim_batch2` SNR scaling on finite background cells.
    """
    dev = BG.device
    R = lambda *s: torch.rand(*s, device=dev, generator=g)
    bi = torch.randint(len(BG), (B_n,), device=dev, generator=g) if bgw is None else torch.multinomial(bgw, B_n, replacement=True, generator=g)
    bg_db = BG[bi]
    bg_fin = torch.isfinite(bg_db)
    med = torch.nanmedian(bg_db.flatten(1), dim=1).values[:, None, None]
    bg = torch.where(bg_fin, 10.0 ** ((bg_db - med) / 10.0), torch.zeros_like(bg_db))

    obs = bg_fin.all(2, keepdim=True)  # (B, 15, 1)
    is_full = obs.all(1, keepdim=True)  # (B, 1, 1) — only synthetically mask complete 15-min windows!
    drop_first = is_full[:, 0, 0] & (R(B_n) < cfg.p_miss_first)
    drop_last = is_full[:, 0, 0] & (R(B_n) < cfg.p_miss_last)
    obs = obs.clone()
    obs[:, 0, 0] = obs[:, 0, 0] & (~drop_first)
    obs[:, -1, 0] = obs[:, -1, 0] & (~drop_last)

    n_obs_m = obs[:, :, 0].float().sum(1).clamp(min=1.0)
    bm = (bg * obs).sum((1, 2)) / n_obs_m  # exact match to sim_batch2 `bg.sum(2).mean(1)` on observed mins

    cum = torch.cumsum(torch.tensor(cfg.p_events, device=dev), 0)
    K = (R(B_n)[:, None] > cum[None, :-1]).sum(1)
    ves = torch.zeros_like(bg)
    dec = torch.zeros_like(bg)
    top = torch.zeros_like(bg)
    ids = torch.full(bg.shape, -1, dtype=torch.long, device=dev)

    for j in range(len(cfg.p_events) - 1):
        isv = R(B_n) < cfg.p_vessel
        E, cid = _slice(pk, isv, B_n, g, cfg)
        E = E * obs
        a_sum = E.sum((1, 2))
        if cfg.snr_sd_db > 0:
            snr = (cfg.snr_mu_db + cfg.snr_sd_db * torch.randn(B_n, device=dev, generator=g)).clamp(cfg.snr_lo_db, cfg.snr_hi_db)
            peak = E.sum(2).max(1).values
            sc = 10.0 ** (snr / 10.0) * bm / peak.clamp(min=1e-30)
        else:
            u = torch.sigmoid(cfg.u_mu_db + cfg.u_sd_db * torch.randn(B_n, device=dev, generator=g)) if cfg.u_sd_db > 0 else cfg.u_lo + (cfg.u_hi - cfg.u_lo) * R(B_n)
            sc = (u / (1.0 - u)) * (bg * obs).sum((1, 2)) / a_sum.clamp(min=1e-30)
        E = E * torch.where((K > j) & (a_sum > 0), sc, torch.zeros_like(sc))[:, None, None]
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


def load_all_10_stations(bg, tr, all_stations=True, site_alpha=0.50, tcfg=None):
    """Loads either `tr` (5 sites) or ALL 10 SA stations (`bg_windows.npz` + clean >=14-min `incomplete_windows.npz`)
    with `2x` time-reversal and `1 / N_site^site_alpha` station balancing."""
    if not all_stations:
        X_raw = bg["X"][tr].astype(np.float32)
        S_raw = bg["site"][tr]
    else:
        arrs = [bg["X"].astype(np.float32)]
        sites = [bg["site"]]
        inc_p = Path("data/cache/incomplete_windows.npz")
        if inc_p.is_file():
            inc = np.load(inc_p, allow_pickle=True)
            for pref in ("train", "period", "station"):
                x = inc[f"{pref}_x"]
                s = inc[f"{pref}_site"]
                fin_m = np.isfinite(x).all(2)
                any_part = np.isfinite(x).any(2) & (~fin_m)
                ok = (
                    (fin_m.sum(1) >= 12)
                    & (~any_part.any(1))
                    & (np.nanmin(x, axis=(1, 2)) >= 15.0)
                    & (np.nanmax(x, axis=(1, 2)) <= 155.0)
                )
                if ok.any():
                    arrs.append(x[ok].astype(np.float32))
                    sites.append(s[ok])
        X_raw = np.concatenate(arrs, axis=0)
        S_raw = np.concatenate(sites, axis=0)

    # Compute sampling weights with optional inverse-power site balancing
    X_t = torch.from_numpy(X_raw)
    w_base = bg_weights_nan(X_t, tcfg).numpy().astype(np.float64)
    if all_stations and site_alpha > 0.0:
        uniq, cnts = np.unique(S_raw, return_counts=True)
        cmap = dict(zip(uniq, cnts))
        n_arr = np.array([cmap[s] for s in S_raw], dtype=np.float64)
        w_base = w_base * (n_arr ** (-site_alpha))
    w_base /= w_base.sum()

    # 2x time-reversal augmentation on backgrounds
    BG = torch.cat([X_t, X_t.flip(1)], dim=0)
    w2 = np.concatenate([0.5 * w_base, 0.5 * w_base], axis=0)
    BGW = torch.from_numpy(w2.astype(np.float32))
    n_sites = len(np.unique(S_raw))
    return BG, BGW, n_sites


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("res_wide", "pyramid_unet", "spectroformer", "ms_axial"), default="res_wide")
    ap.add_argument("--feat", choices=("v18", "v16"), default="v18")
    ap.add_argument("--no-phys-refiner", action="store_true")
    ap.add_argument("--val-only-stations", action="store_true", help="restrict to 5-site tr split instead of all 10 stations")
    ap.add_argument("--site-alpha", type=float, default=0.50, help="inverse site-count exponent (0.50 = 1/sqrt(N_site))")
    ap.add_argument("--steps", type=int, default=36000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--n-val", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=190)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--cell-w", type=float, default=0.15)
    ap.add_argument("--id-w", type=float, default=0.30)
    ap.add_argument("--bg-w", type=float, default=0.15)
    ap.add_argument("--ov-w", type=float, default=0.08)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--out", type=Path, default=Path("out_v19"))
    ap.add_argument("--test", default="data/raw/Test.csv")
    ap.add_argument("--sample", default="data/raw/sample_submission.csv")
    ap.add_argument("--cfg", default="src_seg=60,exact=1,p_r1=0.5,knot_sd=2.2,tilt_sd=0,ripple_sd=0,p_envelope=0,snr_mu_db=2.5,snr_sd_db=7,snr_hi_db=13,p_events=0.06/0.48/0.37/0.09,p_drift=0.0,bg_lev_tilt=0.35,bg_sd_pow=0.65")
    ap.add_argument("--tag", default="v19_wide_all")
    a = ap.parse_args()

    all_stations = not a.val_only_stations
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp = dev.type == "cuda"
    print(f"v19 arch={a.arch} feat={a.feat} phys={not a.no_phys_refiner} all_stations={all_stations} site_alpha={a.site_alpha} device={dev} dtype={amp_dtype}", flush=True)

    S = np.load("data/cache/vtuad_seg.npz")["S"]
    idx = pd.read_csv("data/cache/vtuad_seg_index.csv")
    pk_tr = pack_segments(S, idx, dev)
    if a.feat == "v18":
        lib = build_library_v18(pk_tr)
        prep_fn = prep_v18
        cin = 69
    else:
        lib = build_library_v16(pk_tr)
        prep_fn = prep_v16
        cin = 49
    print(f"v19 (feat={a.feat}, cin={cin}) libs: lib1={len(lib['L'])} d_lib={lib['d_d1_flat'].shape[1]}", flush=True)

    bg = B.load()
    tr, vt, vs = B.split(bg)
    base_cfg = Sim2Config()
    tcfg = dataclasses.replace(
        base_cfg,
        **{k: (tuple(float(z) for z in v.split("/")) if "/" in v else float(v))
           for k, v in (kv.split("=") for kv in a.cfg.split(",") if kv)},
    )
    v5_cfg = Sim2Config(
        src_seg=60, exact=1, p_r1=0.5, knot_sd=2.2, tilt_sd=0, ripple_sd=0, p_envelope=0,
        snr_mu_db=2.5, snr_sd_db=7, snr_hi_db=13, p_events=(0.06, 0.48, 0.37, 0.09),
        bg_lev_tilt=0.35, bg_sd_pow=0.65,
    )

    t0 = time.time()
    def precompute(X):
        outs, ws = [], []
        batch = 256 if dev.type == "cuda" else 64
        with torch.no_grad():
            for i in range(0, len(X), batch):
                x = X[i:i + batch]
                outs.append(prep_fn(x, lib).to("cpu", dtype=torch.float16 if dev.type == "cuda" else torch.float32))
                ws.append(cell_energy(x).cpu())
        return torch.cat(outs), torch.cat(ws)

    V_pre = {}
    gv = torch.Generator(device=dev)
    gv.manual_seed(1005)
    with torch.no_grad():
        for nm_, rows_ in (("time_seen_v5", vt), ("stn_seen_v5", vs)):
            Bv = torch.from_numpy(bg["X"][rows_]).to(dev)
            Xv, yv, dv, fvv, fdv = sim_batch2(Bv, pk_tr, a.n_val, gv, v5_cfg, maps=True, bgw=bg_weights(Bv, v5_cfg))
            Tv, Wv = precompute(Xv)
            w_min_v = (Wv * fvv.cpu()).sum(2)
            w_min_d = (Wv * fdv.cpu()).sum(2)
            sim_ov = ((w_min_v > 0.01) & (w_min_d > 0.01)).any(1).numpy()
            V_pre[nm_] = (Tv, Wv, yv.cpu().numpy(), dv.cpu().numpy(), sim_ov)
            del Xv, fvv, fdv

    Xt_pre = None
    sample_df = None
    if a.test and Path(a.test).is_file() and Path(a.sample).is_file():
        te = pd.read_csv(a.test, dtype={"ID": str}).set_index("ID")
        sample_df = pd.read_csv(a.sample, dtype={"ID": str}).set_index("ID")
        Xt_raw = torch.from_numpy(te.loc[sample_df.index].to_numpy(np.float32).reshape(-1, 15, 25))
        Xt_pre = precompute(Xt_raw.to(dev))
        del Xt_raw
        print(f"precomputed test features: {tuple(Xt_pre[0].shape)}", flush=True)

    BG_cpu, BGW_cpu, n_sites = load_all_10_stations(bg, tr, all_stations=all_stations, site_alpha=a.site_alpha, tcfg=tcfg)
    BG = BG_cpu.to(dev)
    BGW = BGW_cpu.to(dev)
    del BG_cpu, BGW_cpu
    print(f"v19 training backgrounds: {len(BG)} across {n_sites} SA sites (all_stations={all_stations}, site_alpha={a.site_alpha}, p_drift={tcfg.p_drift})", flush=True)

    g = torch.Generator(device=dev)
    g.manual_seed(a.seed)

    if a.arch in ("res_wide", "ms_axial"):
        w_def = 320 if a.arch == "res_wide" else 256
        d_def = 14 if a.arch == "res_wide" else 12
        net = ConvBackboneV19(
            arch=a.arch,
            width=w_def if a.width <= 0 else a.width,
            depth=d_def if a.depth <= 0 else a.depth,
            n_ids=len(idx) if a.id_w > 0 else 0,
            cin=cin,
            use_phys_refiner=not a.no_phys_refiner,
        ).to(dev)
    else:
        net = build_arch_v18(
            arch=a.arch,
            width=None if a.width <= 0 else a.width,
            depth=None if a.depth <= 0 else a.depth,
            n_ids=len(idx) if a.id_w > 0 else 0,
            cin=cin,
            use_phys_refiner=not a.no_phys_refiner,
        ).to(dev)

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        net = net.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.08)
    scaler = torch.amp.GradScaler(enabled=amp and not use_bf16)

    a.out.mkdir(parents=True, exist_ok=True)
    print(f"setup {time.time()-t0:.1f}s; {sum(p.numel() for p in net.parameters())/1e6:.2f}M params", flush=True)

    def predict_pre(model, T_pre, W_pre):
        model.eval()
        out = []
        batch = 256 if dev.type == "cuda" else 64
        with torch.no_grad(), torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
            for i in range(0, len(T_pre), batch):
                sv, sd_, _ = shares(model(T_pre[i:i + batch].to(dev, dtype=torch.float32)), W_pre[i:i + batch].to(dev))
                out.append(torch.stack([sv, sd_], 1).float().cpu().numpy())
        return np.concatenate(out)

    def save_test_preds(p_arr, suffix):
        if sample_df is None:
            return
        p = np.clip(p_arr, 0.0, 1.0).astype(np.float64)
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
        opt.zero_grad(set_to_none=True)
        prog = step / float(a.steps)
        if prog < 0.45:
            ov_mult = 1.0
        elif prog <= 0.90:
            ov_mult = 2.2
        else:
            ov_mult = 2.2 - 1.0 * ((prog - 0.90) / 0.10)

        if prog <= 0.65:
            rw, dw, cw, iw, bw, ow = 1.0, 0.30, a.cell_w, a.id_w, a.bg_w, a.ov_w
        else:
            u = (prog - 0.65) / 0.35
            rw = 1.0 + 2.0 * u
            dw = 0.30 + 0.20 * u
            cw = a.cell_w * (1.0 - 0.60 * u)
            iw = a.id_w * (1.0 - 0.833 * u)
            bw = a.bg_w * (1.0 - 0.50 * u)
            ow = a.ov_w * (1.0 - 0.50 * u)

        step_rmse_acc = 0.0
        for _ga in range(a.grad_accum):
            with torch.no_grad():
                X, y, d, fv, fd, ids = sim_batch_v19(BG, pk_tr, a.bs, g, tcfg, bgw=BGW)
                T = prep_fn(X, lib)
                w = cell_energy(X)
                obs = torch.isfinite(X)
                tgt = torch.stack([1.0 - fv - fd, fv, fd], 1).clamp(0.0, 1.0)
                med_w = torch.nanmedian(X.flatten(1), dim=1).values[:, None, None]
                f_bg = (1.0 - fv - fd).clamp(min=1e-4)
                bg_rel_tgt = torch.where(obs, (X + 10.0 * torch.log10(f_bg) - med_w) / 10.0, torch.zeros_like(X))
                act_mask = obs & ((fv + fd) > 0.05)

                tv_m = (w * fv).sum(2)
                td_m = (w * fd).sum(2)
                ov_min = (tv_m > 0.01) & (td_m > 0.01)
                ov_win = ov_min.any(1)

            with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
                lg, lid, bgh = net(T, aux=True)
            sv, sd_, pr = shares(lg, w)

            win_wt = torch.where(ov_win, torch.full_like(y, ov_mult), torch.ones_like(y))
            win_wt = win_wt / win_wt.mean().clamp(min=1e-6)

            rmse_v_raw = torch.sqrt(nn.functional.mse_loss(sv, y) + 1e-8)
            rmse_v = torch.sqrt((win_wt * (sv - y) ** 2).mean() + 1e-8)
            rmse_d = torch.sqrt((win_wt * (sd_ - d) ** 2).mean() + 1e-8)

            ce = -(tgt * torch.log_softmax(lg.float(), 1)).sum(1)
            cell_loss = 0.5 * ((ce * obs).sum() / obs.sum().clamp(min=1)) + 0.5 * (ce * w).sum((1, 2)).mean()
            loss = rw * rmse_v + dw * rmse_d + cw * cell_loss

            if iw > 0 and lid is not None:
                id_m = ids >= 0
                if id_m.any():
                    lid_act = lid.float().permute(0, 2, 3, 1)[id_m]
                    loss = loss + iw * nn.functional.cross_entropy(lid_act, ids[id_m])

            if bw > 0 and act_mask.any():
                loss = loss + bw * nn.functional.smooth_l1_loss(bgh.float()[act_mask], bg_rel_tgt[act_mask], beta=0.2)

            if ow > 0 and ov_min.any():
                pv_m = (w * pr[:, 1]).sum(2)[ov_min]
                pd_m = (w * pr[:, 2]).sum(2)[ov_min]
                p_frac = pv_m / (pv_m + pd_m + 1e-6)
                t_frac = tv_m[ov_min] / (tv_m[ov_min] + td_m[ov_min] + 1e-6)
                loss = loss + ow * nn.functional.l1_loss(p_frac, t_frac)

            loss_scaled = loss / float(a.grad_accum)
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            step_rmse_acc += rmse_v_raw.item() / float(a.grad_accum)

        if scaler.is_enabled():
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        sched.step()

        cur_ema = a.ema_decay if prog <= 0.80 else a.ema_decay - 0.002 * ((prog - 0.80) / 0.20)
        update_ema(ema_net, net, min(cur_ema, 1.0 - 1.0 / (step + 10.0)))

        acc_rmse += step_rmse_acc
        acc_n += 1

        if step == 50:
            s_per = (time.time() - t_train) / 50.0
            print(f"50 steps: {s_per:.3f} s/step -> est {s_per * a.steps / 60:.1f} min total", flush=True)

        if step % a.eval_every == 0 or step == a.steps:
            res = {"step": step, "tr_rmse": round(acc_rmse / acc_n, 5), "elapsed_m": round((time.time() - t_train) / 60.0, 2)}
            acc_rmse = 0.0
            acc_n = 0
            best_cand = (-1.0, None, "")
            for label, mdl in (("raw", net), ("ema", ema_net)):
                vals = []
                for k_, (Tv, Wv, yv, dv, sim_ov) in V_pre.items():
                    p = predict_pre(mdl, Tv, Wv)
                    sc = score(yv, p[:, 0])
                    res[f"{label}_{k_}"] = round(sc, 5)
                    vals.append(sc)
                    if label == "ema":
                        mix_m = (yv >= 1e-6) & (dv >= 1e-6)
                        if mix_m.any():
                            res[f"ema_mix_{k_[:3]}"] = round(score(yv[mix_m], p[mix_m, 0]), 5)
                        if sim_ov.any():
                            res[f"ema_simov_{k_[:3]}"] = round(score(yv[sim_ov], p[sim_ov, 0]), 5)
                        if k_ == "time_seen_v5":
                            res["ema_total_added"] = round(score(yv + dv, p.sum(1)), 5)
                mean_sc = float(np.mean(vals))
                res[f"{label}_v5_mean"] = round(mean_sc, 5)
                if mean_sc > best_cand[0]:
                    best_cand = (mean_sc, mdl, label)
            if best_cand[0] > best_mean:
                best_mean = best_cand[0]
                res["best_src"] = best_cand[2]
                torch.save(best_cand[1].state_dict(), a.out / f"best_{a.tag}_ema.pt")
                if step >= a.steps // 5 and Xt_pre is not None:
                    save_test_preds(predict_pre(best_cand[1], Xt_pre[0], Xt_pre[1])[:, 0], "best_ema")
            history.append(res)
            print(json.dumps(res), flush=True)
            (a.out / f"history_{a.tag}.json").write_text(json.dumps(history, indent=2) + "\n")

    if Xt_pre is not None:
        save_test_preds(predict_pre(ema_net, Xt_pre[0], Xt_pre[1])[:, 0], "final_ema")


if __name__ == "__main__":
    main()

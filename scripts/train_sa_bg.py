"""Self-Supervised Training & Hard Unseen-Station Gate Benchmark for `SABackgroundNet`.

Trains `SABackgroundNet` EXCLUSIVELY on real unlabelled South African hydrophone windows
(with purely random VTUAD-free positive perturbations), then benchmarks it ZERO-SHOT against
`irls_ar1_bg` and local bridge interpolation on HELD-OUT UNSEEN SA STATIONS (`vs`: Durban,
Saldanha Bay, Bird Island) across three distinct regimes:
  1. `self_vs`  : VTUAD-free random perturbations on unseen SA stations
  2. `clean_vs` : Clean-room broad-duration VTUAD vessel + decoy mixtures (zero-shot to VTUAD!)
  3. `v5_vs`    : 5-knot VTUAD mixtures on unseen SA stations (including exact window `idx=276`!)
"""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F

sys.path.insert(0, "src")
from vnoise import backgrounds as B
from vnoise.gpusim2 import Sim2Config, bg_weights, cell_energy, pack_segments, sim_batch2
from vnoise.libmatch_v14 import irls_ar1_bg
from vnoise.sa_bg_net import SABackgroundNet, corrupt_sa_window_batch
from vnoise.sim_clean import CleanSimConfig, legendre_channel_basis, load_clean_backgrounds, sim_batch_clean


def eval_bg_methods(name: str, net: SABackgroundNet, X_cpu: torch.Tensor, B_true_cpu: torch.Tensor, f_exc_true_cpu: torch.Tensor, dev: torch.device):
    """Compare SABackgroundNet vs irls_ar1_bg vs local bridge-min on identical unseen-station windows."""
    net.eval()
    N = len(X_cpu)
    B_net_l, S_net_l = [], []
    with torch.no_grad():
        for i in range(0, N, 128):
            xb = X_cpu[i:i + 128].to(dev)
            bh, sh = net(xb)
            B_net_l.append(bh.cpu())
            S_net_l.append(sh.cpu())
    B_net = torch.cat(B_net_l)
    S_net = torch.cat(S_net_l)

    with torch.no_grad():
        B_ar1, _, sd_ar1, _ = irls_ar1_bg(X_cpu)
        # Local 4-span minimum bridge baseline
        obs = torch.isfinite(X_cpu)
        med_b = torch.nanmedian(X_cpu, dim=1, keepdim=True).values
        med_b = torch.where(torch.isfinite(med_b), med_b, torch.zeros_like(med_b))
        Xf = torch.where(obs, X_cpu, med_b)
        Xp = F.pad(Xf.permute(0, 2, 1), (4, 4), mode="replicate")
        br = torch.stack([0.5 * (Xp[:, :, 4 - k:4 - k + 15] + Xp[:, :, 4 + k:4 + k + 15]) for k in (1, 2, 3, 4)], 0).amin(0).permute(0, 2, 1)
        B_br = torch.minimum(Xf, br)

    W = cell_energy(X_cpu)
    obs = torch.isfinite(X_cpu) & torch.isfinite(B_true_cpu)
    act_cell = obs & (f_exc_true_cpu > 0.05)
    act_b04 = act_cell[:, :, :5]
    act_min = ((W * f_exc_true_cpu).sum(2, keepdim=True) > 0.005)
    tot_true = (W * f_exc_true_cpu).sum((1, 2))

    res = {}
    print(f"\n=== GATE BENCHMARK: {name} (N={N}, active_cells={int(act_cell.sum())}) ===", flush=True)
    print(f"  {'Method':22s} {'Act_dB_RMSE':>11s} {'b0-4_dB_RMSE':>12s} {'AllMin_TotRMSE':>14s} {'ActMin_TotRMSE':>14s} {'Bias_Tot':>9s}", flush=True)
    for m_nm, B_est in [("irls_ar1_bg (current)", B_ar1), ("Bridge-min (local)", B_br), ("SABackgroundNet (NEW)", B_net)]:
        db_err = (B_est - B_true_cpu)[act_cell]
        db_rmse = float(torch.sqrt((db_err ** 2).mean()))
        b04_err = (B_est[:, :, :5] - B_true_cpu[:, :, :5])[act_b04]
        b04_rmse = float(torch.sqrt((b04_err ** 2).mean()))

        f_hat = torch.where(obs, (1.0 - 10.0 ** ((B_est - X_cpu) / 10.0)).clamp(0.0, 1.0), torch.zeros_like(X_cpu))
        tot_all = (W * f_hat).sum((1, 2))
        tot_act = (W * f_hat * act_min).sum((1, 2))
        r_all = float(torch.sqrt(((tot_all - tot_true) ** 2).mean()))
        r_act = float(torch.sqrt(((tot_act - tot_true) ** 2).mean()))
        bias_all = float((tot_all - tot_true).mean())
        print(f"  {m_nm:22s} {db_rmse:11.3f} {b04_rmse:12.3f} {r_all:14.5f} {r_act:14.5f} {bias_all:+9.5f}", flush=True)
        res[m_nm] = {"act_db_rmse": round(db_rmse, 4), "b04_db_rmse": round(b04_rmse, 4), "all_tot_rmse": round(r_all, 5), "act_tot_rmse": round(r_act, 5)}

    cov95 = float(((B_net - B_true_cpu).abs()[act_cell] <= 1.96 * S_net[act_cell]).float().mean())
    cov95_all = float(((B_net - B_true_cpu).abs()[obs] <= 1.96 * S_net[obs]).float().mean())
    print(f"  SABackgroundNet 95% CI coverage: all_cells={cov95_all*100:.1f}%  active_cells={cov95*100:.1f}%  (mean sigma={float(S_net[act_cell].mean()):.2f} dB)", flush=True)
    res["cov95_all"] = round(cov95_all, 4)
    res["cov95_act"] = round(cov95, 4)
    return res, B_net, S_net, B_ar1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-stations", action="store_true")
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--w", type=int, default=128)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=210)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/sa_bg_net"))
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    print(f"SABackgroundNet trainer: all_stations={a.all_stations} steps={a.steps} bs={a.bs} device={dev}", flush=True)

    bg = B.load()
    tr, vt, vs = B.split(bg)
    # Scrub <0 dB and >155 dB corrupted sensor glitches
    X_all_bg = bg["X"]
    clean_ok = (X_all_bg.min((1, 2)) >= 0.0) & (X_all_bg.max((1, 2)) <= 155.0)
    tr_c = tr & clean_ok
    vs_c = vs & clean_ok

    if a.all_stations:
        BG_np, BGW_np, n_sites, _ = load_clean_backgrounds(bg, tr_c, all_stations=True, site_alpha=0.50)
        # load_clean_backgrounds includes 2x flip; keep unflipped half since corrupt_sa_window_batch flips randomly
        half = len(BG_np) // 2
        BG_np, BGW_np = BG_np[:half], BGW_np[:half]
        ok_h = ( np.nanmin(BG_np, axis=(1, 2)) >= 0.0 ) & ( np.nanmax(BG_np, axis=(1, 2)) <= 155.0 )
        BG_np, BGW_np = BG_np[ok_h], BGW_np[ok_h] / BGW_np[ok_h].sum()
    else:
        BG_np = X_all_bg[tr_c]
        sites_tr = bg["site"][tr_c]
        uniq, inv, cnts = np.unique(sites_tr, return_inverse=True, return_counts=True)
        w_site = (1.0 / np.maximum(cnts, 1) ** 0.50)[inv].astype(np.float32)
        BGW_np = w_site / w_site.sum()
        n_sites = len(uniq)

    BG_tr = torch.from_numpy(BG_np).to(dev)
    BGW_tr = torch.from_numpy(BGW_np).to(dev)
    print(f"Scrubbed SA training windows: {len(BG_tr)} across {n_sites} sites", flush=True)

    # Build 3 deterministic UNSEEN-STATION (`vs`) gate suites on CPU!
    Bv_cpu = torch.from_numpy(X_all_bg[vs_c])
    g1 = torch.Generator(device="cpu").manual_seed(4001)
    X_self, B_self, F_self = corrupt_sa_window_batch(Bv_cpu, 512, g=g1)

    S = np.load("data/cache/vtuad_seg.npz")["S"]
    idx = pd.read_csv("data/cache/vtuad_seg_index.csv")
    pk = pack_segments(S, idx, torch.device("cpu"))

    # Suite 2: clean_vs (zero-shot to VTUAD!)
    cfg_clean = CleanSimConfig(site_alpha=0.50)
    leg = legendre_channel_basis(torch.device("cpu"))
    g2 = torch.Generator(device="cpu").manual_seed(3002)
    X_cln, _, _, fvv_c, fdv_c, _ = sim_batch_clean(Bv_cpu, pk, 512, g2, cfg_clean, basis=leg)
    g2b = torch.Generator(device="cpu").manual_seed(3002)
    bi_c = torch.randint(len(Bv_cpu), (512,), generator=g2b)
    B_cln = torch.where(torch.isfinite(X_cln), Bv_cpu[bi_c], torch.full_like(X_cln, float("nan")))
    F_cln = (fvv_c + fdv_c).clamp(0.0, 1.0)

    # Suite 3: v5_vs (including Bird Island natural ship overlap cases!)
    Bv_raw = torch.from_numpy(bg["X"][vs])
    v5_cfg = Sim2Config(src_seg=60, exact=1, p_r1=0.5, knot_sd=2.2, tilt_sd=0, ripple_sd=0, p_envelope=0,
                        snr_mu_db=2.5, snr_sd_db=7, snr_hi_db=13, p_events=(0.06, 0.48, 0.37, 0.09),
                        bg_lev_tilt=0.35, bg_sd_pow=0.65)
    g3 = torch.Generator(device="cpu").manual_seed(1005)
    bgw5 = bg_weights(Bv_raw, v5_cfg)
    X_v5, _, _, fv5, fd5 = sim_batch2(Bv_raw, pk, 512, g3, v5_cfg, maps=True, bgw=bgw5)
    g3b = torch.Generator(device="cpu").manual_seed(1005)
    bi5 = torch.multinomial(bgw5, 512, replacement=True, generator=g3b)
    B_v5 = torch.where(torch.isfinite(X_v5), Bv_raw[bi5], torch.full_like(X_v5, float("nan")))
    F_v5 = (fv5 + fd5).clamp(0.0, 1.0)

    net = SABackgroundNet(w=a.w, depth=a.depth).to(dev)
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)
    print(f"SABackgroundNet params: {sum(p.numel() for p in net.parameters())/1e6:.3f}M", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.08)

    t0 = time.time()
    acc_loss = 0.0
    for step in range(1, a.steps + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        Xb, Bb, Fb = corrupt_sa_window_batch(BG_tr, a.bs, g=None, bgw=BGW_tr)
        obs = torch.isfinite(Xb) & torch.isfinite(Bb)
        W = cell_energy(Xb)

        B_hat, sig_hat = net(Xb)
        f_hat = torch.where(obs, (1.0 - 10.0 ** ((B_hat - Xb) / 10.0)).clamp(0.0, 1.0), torch.zeros_like(Xb))

        # 1. Exact window-level Total-Added Energy RMSE (directly targets 60% Vessel-vs-BG bottleneck!)
        tot_hat = (W * f_hat).sum((1, 2))
        tot_tru = (W * Fb).sum((1, 2))
        loss_win = torch.sqrt(F.mse_loss(tot_hat, tot_tru) + 1e-8)

        # 2. Energy-weighted per-cell excess fraction L1 (puts 55% weight on 31.6-79.4 Hz!)
        loss_cell_f = (W * (f_hat - Fb).abs()).sum((1, 2)).mean()

        # 3. Calibrated Gaussian NLL in dB space (upweighted on active + energy-carrying bands)
        cell_wt = obs.float() * (0.25 + 0.75 * (Fb > 0.05).float()) * (0.3 + 0.7 * (W * 375.0).clamp(max=5.0))
        diff_db = torch.where(obs, B_hat - Bb, torch.zeros_like(Bb))
        nll = 0.5 * ((diff_db / sig_hat) ** 2) + torch.log(sig_hat)
        loss_nll = (cell_wt * nll).sum() / cell_wt.sum().clamp(min=1.0)

        loss = 2.0 * loss_win + 1.5 * loss_cell_f + 0.08 * loss_nll
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        decay = min(0.995, 1.0 - 1.0 / (step + 10.0))
        with torch.no_grad():
            for pe, pm in zip(ema_net.parameters(), net.parameters()):
                pe.mul_(decay).add_(pm, alpha=1.0 - decay)

        acc_loss += float(loss_win.item())
        if step % 500 == 0 or step == a.steps:
            if dev.type == "mps":
                torch.mps.synchronize()
            print(f"step {step:4d}/{a.steps} ({time.time()-t0:.1f}s): tr_tot_rmse={acc_loss/500.0:.5f}", flush=True)
            acc_loss = 0.0

    a.out.mkdir(parents=True, exist_ok=True)
    tag = "sa_bg_all" if a.all_stations else "sa_bg_val"
    torch.save(ema_net.state_dict(), a.out / f"{tag}_ema.pt")

    summary = {}
    r1, _, _, _ = eval_bg_methods("Suite 1: VTUAD-Free Random Perturbations (UNSEEN stations)", ema_net, X_self, B_self, F_self, dev)
    r2, _, _, _ = eval_bg_methods("Suite 2: ZERO-SHOT Clean-Room VTUAD (UNSEEN stations)", ema_net, X_cln, B_cln, F_cln, dev)
    r3, B_net5, S_net5, B_ar15 = eval_bg_methods("Suite 3: ZERO-SHOT v5 VTUAD (UNSEEN stations)", ema_net, X_v5, B_v5, F_v5, dev)
    summary = {"self_vs": r1, "clean_vs": r2, "v5_vs": r3}
    (a.out / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2))

    # Microscope check on famous idx=276 (4 Bird Island +45 dB natural local ship + vessel at m=3,4)!
    i = 276
    print(f"\n=== MICROSCOPE CHECK ON idx=276 (4 Bird Island 167 dB natural ship + added vessel, m=4, bands 0..5) ===", flush=True)
    print("  band | obs_dB  tru_BG  AR1_BG (err)    SABG_Net (err)   sigma", flush=True)
    for f in range(6):
        ob = float(X_v5[i, 4, f])
        tb = float(B_v5[i, 4, f])
        ab = float(B_ar15[i, 4, f])
        nb = float(B_net5[i, 4, f])
        sg = float(S_net5[i, 4, f])
        print(f"   {f:2d}  | {ob:6.1f}  {tb:6.1f}  {ab:6.1f} ({ab-tb:+6.1f})  {nb:6.1f} ({nb-tb:+6.1f})   {sg:5.2f}", flush=True)


if __name__ == "__main__":
    main()

"""100% Clean-Room Cross-Simulator Held-Out CPU Evaluator (Zero Test.csv).

Evaluates our purely-analytical World-1 (CleanSimConfig wide-support Legendre: v20/v22/v23)
and World-2 (dr_clean_config RBF-GP multipath + clean73: v25) full-checkpoint models across
ALL THREE unseen-station regimes (Bird Island, Durban, Saldanha Bay; total n=5,632 windows):
  1. clean_vs (n=2048): CleanSimConfig(site_alpha=0.50, p_drift=0.15)  [wide 3.5m / 18 dB + drift]
  2. stat_vs  (n=2048): CleanSimConfig(site_alpha=0.0,  p_drift=0.0)   [wide 3.5m / 18 dB stationary]
  3. dr_vs    (n=1536): dr_clean_config(site_alpha=0.50, p_drift=0.0)  [RBF-GP multipath]

Reuses cached predictions in runs/eval_v22/ and runs/eval_v25/ with exact target assertions.
Solves non-negative simplex weights strictly on held-out unseen stations (0% Test.csv).
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from vnoise import backgrounds as B
from vnoise.arch_v18 import build_arch_v18
from vnoise.core import score
from vnoise.gpusim2 import cell_energy, pack_segments
from vnoise.libmatch_clean import build_library_clean, prep_clean
from vnoise.sim_clean import (
    CleanSimConfig, dr_clean_config, legendre_channel_basis, rbf_gp_channel_bank, sim_batch_clean
)
from train_v12 import shares
from train_v19_all import ConvBackboneV19


WORLD1 = [
    ("v20_wide49_val",  "runs/v20_clean_wide49_colab/results/best_v20_clean_wide49_val_ema.pt",      "res_wide",     49, 320, 14, "runs/v20_clean_wide49_colab/results/sub_v20_clean_wide49_val_best_ema_tta.csv"),
    ("v23_wide53_a50",  "runs/v23_clean_wide53_a50_colab/results/best_v23_clean_wide53_a50_ema.pt",  "res_wide",     53, 320, 14, "runs/v23_clean_wide53_a50_colab/results/sub_v23_clean_wide53_a50_best_ema_tta.csv"),
    ("v22_wide69_val",  "runs/v22_clean_wide69_val_colab/results/best_v22_clean_wide69_val_ema.pt",  "res_wide",     69, 320, 14, "runs/v22_clean_wide69_val_colab/results/sub_v22_clean_wide69_val_final_ema.csv"),
    ("v22_wide53_val",  "runs/v22_clean_wide53_val_colab/results/best_v22_clean_wide53_val_ema.pt",  "res_wide",     53, 320, 14, "runs/v22_clean_wide53_val_colab/results/sub_v22_clean_wide53_val_best_ema_tta.csv"),
    ("v22_axial53_val", "runs/v22_clean_axial53_val_colab/results/best_v22_clean_axial53_val_ema.pt","ms_axial",     53, 288, 12, "runs/v22_clean_axial53_val_colab/results/sub_v22_clean_axial53_val_final_ema.csv"),
    ("v22_unet53_all",  "runs/v22_clean_unet53_all_colab/results/best_v22_clean_unet53_all_ema.pt",  "pyramid_unet", 53,   0,  0, "runs/v22_clean_unet53_all_colab/results/sub_v22_clean_unet53_all_final_ema.csv"),
]

WORLD2 = [
    ("v25_wide73_fast",  "runs/v25_clean_dr_wide73_fast_colab/results/best_v25_clean_dr_wide73_fast_ema.pt",  "res_wide",     73, 384, 16, "runs/v25_clean_dr_wide73_fast_colab/results/sub_v25_clean_dr_wide73_fast_final_ema.csv"),
    ("v25_axial73_fast", "runs/v25_clean_dr_axial73_fast_colab/results/best_v25_clean_dr_axial73_fast_ema.pt","ms_axial",     73, 288, 12, "runs/v25_clean_dr_axial73_fast_colab/results/sub_v25_clean_dr_axial73_fast_final_ema.csv"),
    ("v25_unet73_fast",  "runs/v25_clean_dr_unet73_fast_colab/results/best_v25_clean_dr_unet73_fast_ema.pt",  "pyramid_unet", 73,   0,  0, "runs/v25_clean_dr_unet73_fast_colab/results/sub_v25_clean_dr_unet73_fast_final_ema.csv"),
]


def slice_feat73(T73, cin):
    if cin == 73:
        return T73
    if cin == 69:
        return T73[:, :69]
    if cin == 49:
        return T73[:, :49]
    if cin == 53:
        return torch.cat([T73[:, :49], T73[:, 69:73]], dim=1)
    raise ValueError(cin)


def load_net(pt, arch, cin, w, d, n_ids):
    if arch in ("res_wide", "ms_axial"):
        net = ConvBackboneV19(arch=arch, width=w, depth=d, n_ids=n_ids, cin=cin, use_phys_refiner=False)
    else:
        net = build_arch_v18(arch=arch, width=None, depth=None, n_ids=n_ids, cin=cin, use_phys_refiner=False)
    net.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True))
    net.eval()
    return net


def predict(net, T73, W, cin, batch=64):
    outs = []
    with torch.no_grad():
        for i in range(0, len(T73), batch):
            xb = slice_feat73(T73[i:i + batch], cin)
            sv, _, _ = shares(net(xb), W[i:i + batch])
            outs.append(sv.numpy())
    return np.concatenate(outs)


def proj_simplex(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    rho = ind[u - cssv / ind > 0][-1]
    return np.maximum(v - cssv[rho - 1] / float(rho), 0.0)


def fit_simplex_balanced(Ps_list, ys_list, reg_wts=None):
    """Minimizes weighted average MSE across multiple simulator regimes on the probability simplex."""
    K = Ps_list[0].shape[1]
    if reg_wts is None:
        reg_wts = [1.0 / len(Ps_list)] * len(Ps_list)
    G = np.zeros((K, K), dtype=np.float64)
    b = np.zeros(K, dtype=np.float64)
    for rw, P, y in zip(reg_wts, Ps_list, ys_list):
        P64, y64 = P.astype(np.float64), y.astype(np.float64)
        G += rw * (P64.T @ P64) / len(y64)
        b += rw * (P64.T @ y64) / len(y64)
    w = np.ones(K, dtype=np.float64) / K
    step = 1.0 / (float(np.linalg.eigvalsh(G).max()) + 1e-12)
    for _ in range(6000):
        w = proj_simplex(w - step * (G @ w - b))
    return w


def main():
    dev = torch.device("cpu")
    out_dir = Path("runs/eval_cross_sim")
    out_dir.mkdir(parents=True, exist_ok=True)

    S = np.load("data/cache/vtuad_seg.npz")["S"]
    idx = pd.read_csv("data/cache/vtuad_seg_index.csv")
    n_ids = len(idx)
    pk = pack_segments(S, idx, dev)
    lib = build_library_clean(pk)
    bg = B.load()
    _, _, vs = B.split(bg)
    Bv = torch.from_numpy(bg["X"][vs])
    leg = legendre_channel_basis(dev)
    rbf = rbf_gp_channel_bank(dev)

    def precomp73(X):
        outs, ws = [], []
        with torch.no_grad():
            for i in range(0, len(X), 64):
                x = X[i:i + 64]
                outs.append(prep_clean(x, lib, clean76=True))
                ws.append(cell_energy(x))
        return torch.cat(outs), torch.cat(ws)

    t0 = time.time()
    # 1) Exact clean_vs (n=2048) & stat_vs (n=2048) matching runs/eval_v22/val_targets_n2048.npz
    y22 = np.load("runs/eval_v22/val_targets_n2048.npz")
    gv1 = torch.Generator(device=dev); gv1.manual_seed(2026)
    with torch.no_grad():
        Xc, yc, *_ = sim_batch_clean(Bv, pk, 2048, gv1, CleanSimConfig(site_alpha=0.50, p_drift=0.15), basis=leg)
        Xs, ys, *_ = sim_batch_clean(Bv, pk, 2048, gv1, CleanSimConfig(site_alpha=0.0, p_drift=0.0), basis=leg)
    assert np.allclose(yc.numpy(), y22["clean_vs"], atol=1e-6), "clean_vs target mismatch!"
    assert np.allclose(ys.numpy(), y22["stat_vs"], atol=1e-6), "stat_vs target mismatch!"
    Tc, Wc = precomp73(Xc); del Xc
    Ts, Ws = precomp73(Xs); del Xs

    # 2) Exact dr_vs (n=1536) matching runs/eval_v25/v25_heldout_preds_3fam.npz
    p25 = np.load("runs/eval_v25/v25_heldout_preds_3fam.npz")
    gv2 = torch.Generator(device=dev); gv2.manual_seed(2026)
    with torch.no_grad():
        Xd, yd, *_ = sim_batch_clean(Bv, pk, 1536, gv2, dr_clean_config(site_alpha=0.50, p_drift=0.0), basis=leg, rbf_bank=rbf)
    assert np.allclose(yd.numpy(), p25["y_dr_vs"], atol=1e-6), "dr_vs target mismatch!"
    Td, Wd = precomp73(Xd); del Xd
    print(f"Precomputed exact matched clean73 features for all 3 regimes in {time.time()-t0:.1f}s", flush=True)

    targets = {"clean_vs": y22["clean_vs"], "stat_vs": y22["stat_vs"], "dr_vs": p25["y_dr_vs"]}
    preds = {r: {} for r in ("clean_vs", "stat_vs", "dr_vs")}
    csv_map = {}

    # Load World-1 cached clean_vs + stat_vs, evaluate on dr_vs
    for nm, pt, arch, cin, w, d, csvp in WORLD1:
        csv_map[nm] = csvp
        z22 = np.load(f"runs/eval_v22/val_pred_{nm}_n2048.npz")
        preds["clean_vs"][nm] = z22["clean_vs"]
        preds["stat_vs"][nm] = z22["stat_vs"]
        cpath = out_dir / f"dr_vs_{nm}_n1536.npy"
        if cpath.is_file():
            preds["dr_vs"][nm] = np.load(cpath)
        else:
            t1 = time.time()
            net = load_net(pt, arch, cin, w, d, n_ids)
            pd_ = predict(net, Td, Wd, cin)
            np.save(cpath, pd_)
            preds["dr_vs"][nm] = pd_
            print(f"  [W1 dr_vs] {nm:16s}: dr_vs={score(targets['dr_vs'], pd_):.5f} ({time.time()-t1:.1f}s)", flush=True)
            del net

    # Load World-2 cached dr_vs, evaluate on clean_vs + stat_vs
    v25_key_map = {"v25_wide73_fast": "v25_wide73", "v25_axial73_fast": "v25_axial73", "v25_unet73_fast": "v25_unet73"}
    for nm, pt, arch, cin, w, d, csvp in WORLD2:
        csv_map[nm] = csvp
        preds["dr_vs"][nm] = p25[f"dr_vs_{v25_key_map[nm]}"]
        cpath = out_dir / f"w1suites_{nm}_n2048.npz"
        if cpath.is_file():
            z = np.load(cpath)
            preds["clean_vs"][nm], preds["stat_vs"][nm] = z["clean_vs"], z["stat_vs"]
        else:
            t1 = time.time()
            net = load_net(pt, arch, cin, w, d, n_ids)
            pc = predict(net, Tc, Wc, cin)
            ps = predict(net, Ts, Ws, cin)
            np.savez_compressed(cpath, clean_vs=pc, stat_vs=ps)
            preds["clean_vs"][nm], preds["stat_vs"][nm] = pc, ps
            print(f"  [W2 clean/stat] {nm:16s}: clean_vs={score(targets['clean_vs'], pc):.5f}  stat_vs={score(targets['stat_vs'], ps):.5f} ({time.time()-t1:.1f}s)", flush=True)
            del net

    all_names = [s[0] for s in WORLD1] + [s[0] for s in WORLD2]
    print("\n================ SINGLE-MODEL 3-REGIME UNSEEN-STATION MATRIX (n=5,632) ================")
    print(f"{'Model':18s} | {'clean_vs':>9s} | {'stat_vs':>9s} | {'dr_vs':>9s} | {'3-Reg Mean':>10s}")
    print("-" * 68)
    for nm in all_names:
        sc = score(targets["clean_vs"], preds["clean_vs"][nm])
        ss_ = score(targets["stat_vs"], preds["stat_vs"][nm])
        sd_ = score(targets["dr_vs"], preds["dr_vs"][nm])
        print(f"{nm:18s} | {sc:9.5f} | {ss_:9.5f} | {sd_:9.5f} | {(sc+ss_+sd_)/3:10.5f}")

    # Evaluate baselines on all 3 regimes
    def eval_dict(wdict, label):
        tot = sum(wdict.values())
        scs = []
        for r in ("clean_vs", "stat_vs", "dr_vs"):
            p = sum((w / tot) * preds[r][k] for k, w in wdict.items())
            scs.append(score(targets[r], p))
        print(f"{label:38s} | {scs[0]:9.5f} | {scs[1]:9.5f} | {scs[2]:9.5f} | {np.mean(scs):10.5f}")
        return scs

    print("\n================ ENSEMBLE COMPARISON ACROSS ALL 3 REGIMES ================")
    print(f"{'Ensemble':38s} | {'clean_vs':>9s} | {'stat_vs':>9s} | {'dr_vs':>9s} | {'3-Reg Mean':>10s}")
    print("-" * 88)
    eval_dict({"v20_wide49_val": 0.40, "v22_unet53_all": 0.30, "v22_wide53_val": 0.15, "v22_axial53_val": 0.15}, "qtD5XYKe (prior LB 0.98386)")
    eval_dict({"v25_wide73_fast": 0.6944, "v25_axial73_fast": 0.1422, "v25_unet73_fast": 0.1634}, "Dwsg7ztb (v25 LB 0.98097)")

    Ps = [np.stack([preds[r][nm] for nm in all_names], axis=1) for r in ("clean_vs", "stat_vs", "dr_vs")]
    ys_ = [targets[r] for r in ("clean_vs", "stat_vs", "dr_vs")]

    w_j3 = fit_simplex_balanced(Ps, ys_, [1/3, 1/3, 1/3])
    w_j3_dict = {nm: round(float(w), 4) for nm, w in zip(all_names, w_j3) if w >= 0.005}
    eval_dict(w_j3_dict, "Joint 3-Regime Simplex (1/3 each)")
    print("  Joint3 weights:", w_j3_dict)

    w_wide2 = fit_simplex_balanced(Ps[:2], ys_[:2], [0.5, 0.5])
    w_wide2_dict = {nm: round(float(w), 4) for nm, w in zip(all_names, w_wide2) if w >= 0.005}
    eval_dict(w_wide2_dict, "Wide-Support Simplex (clean+stat)")
    print("  Wide2  weights:", w_wide2_dict)

    # Also test World1-only optimal vs Cross-Sim optimal
    w1_names = [s[0] for s in WORLD1]
    Ps_w1 = [np.stack([preds[r][nm] for nm in w1_names], axis=1) for r in ("clean_vs", "stat_vs", "dr_vs")]
    w_w1_only = fit_simplex_balanced(Ps_w1[:2], ys_[:2], [0.5, 0.5])
    w_w1_dict = {nm: round(float(w), 4) for nm, w in zip(w1_names, w_w1_only) if w >= 0.005}
    eval_dict(w_w1_dict, "World1-Only Simplex (clean+stat)")
    print("  W1Only weights:", w_w1_dict)

    # Also test a balanced 50/50 cross-simulator blend of qtD5XYKe + v25_unet73_fast/3fam
    eval_dict({"v20_wide49_val": 0.25, "v23_wide53_a50": 0.20, "v22_unet53_all": 0.15, "v25_wide73_fast": 0.20, "v25_unet73_fast": 0.20}, "Cross-Sim 60% W1 + 40% W2 (simple)")

    # Write verified Joint3 and Wide2 submission CSVs + inspect stats vs qt & E5
    ss_df = pd.read_csv("data/raw/sample_submission.csv", dtype={"ID": str})
    e5 = pd.read_csv("runs/sub_ens3fam_v8k_v9b_v16_valw.csv")["share_added_vessel"].values
    qt = pd.read_csv("runs/sub_v22_clean_balanced3fam_40v20w_30u53_15v22w_15v22a.csv")["share_added_vessel"].values

    def save_cand(wdict, path):
        tot = sum(wdict.values())
        p = np.zeros(len(ss_df), dtype=np.float64)
        for nm, w in wdict.items():
            df = pd.read_csv(csv_map[nm], dtype={"ID": str})
            assert (df["ID"].values == ss_df["ID"].values).all()
            p += (w / tot) * df["share_added_vessel"].values
        p = np.clip(p, 0.0, 1.0)
        out = ss_df.copy()
        out["share_added_vessel"] = p
        out["score_added_vessel"] = p
        out.to_csv(path, index=False)
        print(f"SAVED {path}: mean={p.mean():.5f} std={p.std():.5f} rmsd_vs_E5={np.sqrt(np.mean((p-e5)**2)):.5f} max_vs_E5={np.abs(p-e5).max():.4f} rmsd_vs_qt={np.sqrt(np.mean((p-qt)**2)):.5f}")
        for r_i in (518, 1308, 123, 451):
            print(f"    row={r_i:4d}: pred={p[r_i]:.4f} (qt={qt[r_i]:.4f}, E5={e5[r_i]:.4f})")

    Path("runs/subs_v25").mkdir(parents=True, exist_ok=True)
    save_cand(w_j3_dict, "runs/subs_v25/sub_clean_cross_sim_joint3.csv")
    save_cand(w_wide2_dict, "runs/subs_v25/sub_clean_cross_sim_wide2.csv")

    summary = {"joint3_weights": w_j3_dict, "wide2_weights": w_wide2_dict, "w1only_weights": w_w1_dict}
    (out_dir / "summary_cross_sim.json").write_text(json.dumps(summary, indent=2))
    print("DONE_CROSS_SIM_OK", flush=True)


if __name__ == "__main__":
    main()

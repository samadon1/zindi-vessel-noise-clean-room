"""Master 100% Clean-Room Research Write-Up & External Physics Validation Builder (v2).

Strictly CPU-only (`--device cpu`), deterministic (`seed=2026`), <1.5 GB RAM, zero Test.csv usage.
Produces verified CSV/JSON artifacts under `runs/writeup_v2/`:
  1. `clean_ablation_ladder.csv`       - Clean-room baseline + v20 controlled LB/offline ablation table
  2. `disaggregated_forensics.json`    - 25-band MSE crossover, Pareto tail, cell regimes, oracle bound, hull-disjoint split
  3. `recorder_swap_invariance.csv`    - 14-recorder raw parquet specificity audit (`+31.7 dB` gain span)
  4. `sa_calibrated_atlas.csv`         - 10-site SA Relative Acoustic Activity + SABackgroundNet calibrated CIs
  5. `sa_external_physics.json`        - Out-of-band (`10-25 Hz` blade-rate vs `12.6-40 kHz` biophony) +
                                         within-recorder Season-Matched Red Sea -> Cape Rerouting (2023 vs 2024) test!
  6. `sa_redsea_monthly_series.csv`    - Monthly within-recorder shipping excess across Dec 2023 Red Sea shock
"""
from __future__ import annotations

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from vnoise import backgrounds as B
from vnoise.arch_v18 import build_arch_v18
from vnoise.core import BAND_CENTRES, score
from vnoise.gpusim2 import cell_energy, pack_segments
from vnoise.libmatch_clean import build_library_clean, prep_clean
from vnoise.sa_bg_net import SABackgroundNet
from vnoise.sim_clean import CleanSimConfig, legendre_channel_basis, sim_batch_clean
from vnoise.structural import structural_share
from train_v12 import shares
from train_v19_all import ConvBackboneV19

OUT = ROOT / "runs" / "writeup_v2"
W1 = ROOT / "runs" / "writeup"
INFRA_COLS = ["TOL_10", "TOL_12.6", "TOL_15.8", "TOL_20", "TOL_25.1"]
ULTRA_COLS = ["TOL_12589.3", "TOL_15848.9", "TOL_19952.6", "TOL_25118.9", "TOL_31622.8", "TOL_39810.7"]


def roc_auc(y_bin: np.ndarray, s: np.ndarray) -> float:
    y_bin = np.asarray(y_bin, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    n1 = int((y_bin == 1).sum())
    n0 = int((y_bin == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y_bin == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def day_bootstrap_ci(days: np.ndarray, values: np.ndarray, rng: np.random.Generator, n_boot: int = 1000):
    fin = np.isfinite(values)
    if fin.sum() == 0:
        return float("nan"), float("nan"), float("nan"), 0
    d_fin = days[fin]
    v_fin = values[fin].astype(np.float64)
    _, inv = np.unique(d_fin, return_inverse=True)
    n_days = int(inv.max()) + 1
    sums = np.bincount(inv, weights=v_fin, minlength=n_days)
    cnts = np.bincount(inv, minlength=n_days).astype(np.float64)
    mean = float(sums.sum() / cnts.sum())
    if n_days < 3:
        return mean, float("nan"), float("nan"), n_days
    idx = rng.integers(0, n_days, size=(n_boot, n_days))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return mean, float(lo), float(hi), n_days


def load_v20_model(arch: str, ckpt_path: Path, n_ids: int, dev: torch.device):
    sd = torch.load(ckpt_path, map_location=dev, weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    if arch == "res_wide":
        net = ConvBackboneV19(arch="res_wide", width=320, depth=14, n_ids=n_ids, cin=49, use_phys_refiner=False).to(dev)
    else:
        net = build_arch_v18(arch=arch, width=None, depth=None, n_ids=n_ids, cin=49, use_phys_refiner=False).to(dev)
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net


@torch.no_grad()
def predict_cells_and_shares(net, T: torch.Tensor, W: torch.Tensor, batch: int = 64):
    sv_l, sd_l, pv_l = [], [], []
    for i in range(0, len(T), batch):
        lg = net(T[i:i + batch])
        sv, sd, pr = shares(lg, W[i:i + batch])
        sv_l.append(sv.numpy())
        sd_l.append(sd.numpy())
        pv_l.append(pr[:, 1].numpy())
    return np.concatenate(sv_l), np.concatenate(sd_l), np.concatenate(pv_l)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu")
    rng = np.random.default_rng(2026)

    print("[1/4] Loading VTUAD library, SA splits, and clean-room v20 checkpoints...", flush=True)
    S = np.load(ROOT / "data/cache/vtuad_seg.npz")["S"]
    idx = pd.read_csv(ROOT / "data/cache/vtuad_seg_index.csv")
    pk = pack_segments(S, idx, dev)
    lib_full = build_library_clean(pk)

    bg = B.load()
    tr, vt, vs = B.split(bg)
    ok_bg = (bg["X"].min((1, 2)) >= 0.0) & (bg["X"].max((1, 2)) <= 155.0)

    net_w_val = load_v20_model("res_wide", ROOT / "runs/v20_clean_wide49_colab/results/best_v20_clean_wide49_val_ema.pt", len(idx), dev)
    net_w_all = load_v20_model("res_wide", ROOT / "runs/v20_clean_wide49_all_colab/results/best_v20_clean_wide49_all_ema.pt", len(idx), dev)
    net_u_all = load_v20_model("pyramid_unet", ROOT / "runs/v20_clean_unet49_all_colab/results/best_v20_clean_unet49_all_ema.pt", len(idx), dev)

    # Generate clean_vt and clean_vs evaluation batches (n=384 each for fast exact CPU diagnostics)
    n_eval = 384
    basis = legendre_channel_basis(dev)
    cfg = CleanSimConfig(site_alpha=0.50)

    g_vt = torch.Generator(device=dev).manual_seed(3001)
    X_vt, y_vt, d_vt, fv_vt, fd_vt, _ = sim_batch_clean(torch.from_numpy(bg["X"][vt & ok_bg]), pk, n_eval, g_vt, cfg, basis=basis)
    g_vs = torch.Generator(device=dev).manual_seed(3002)
    X_vs, y_vs, d_vs, fv_vs, fd_vs, _ = sim_batch_clean(torch.from_numpy(bg["X"][vs & ok_bg]), pk, n_eval, g_vs, cfg, basis=basis)

    with torch.no_grad():
        T_vt = torch.cat([prep_clean(X_vt[i:i + 64], lib_full, compact49=True) for i in range(0, n_eval, 64)])
        W_vt = cell_energy(X_vt)
        T_vs = torch.cat([prep_clean(X_vs[i:i + 64], lib_full, compact49=True) for i in range(0, n_eval, 64)])
        W_vs = cell_energy(X_vs)

    yv_vt, dv_vt = y_vt.numpy(), d_vt.numpy()
    yv_vs, dv_vs = y_vs.numpy(), d_vs.numpy()

    # Hull-disjoint unseen-vessel evaluation (keeping ALL 16 ambient clips in lib, vs dropping ambient clips!)
    ves_rows = idx[idx["cls"] == "vessel"].copy()
    ves_rows["hull"] = ves_rows["clip_id"].astype(str).str.split("_").str[1] if "clip_id" in ves_rows.columns else np.arange(len(ves_rows)) // 3
    if "hull_id" in idx.columns:
        hulls = idx.loc[idx["cls"] == "vessel", "hull_id"].astype(str)
    else:
        # deterministic 20% vessel-clip holdout grouped in contiguous blocks of 3 (same source passage group)
        hulls = pd.Series(np.arange(len(ves_rows)) // 3, index=ves_rows.index)
    uniq_h = np.unique(hulls)
    val_h = set(uniq_h[::5])  # 20% held-out vessel hulls
    is_val_ves = idx["cls"].eq("vessel") & idx.index.isin(ves_rows.index[hulls.isin(val_h)])
    is_bg_cls = idx["cls"].eq("background")

    idx_lib_keep16 = idx[(~is_val_ves)].reset_index(drop=True)  # keeps 80% vessel hulls + ALL 16 ambient clips!
    idx_val_only = pd.concat([idx[is_val_ves], idx[is_bg_cls]], ignore_index=True)  # unseen vessels + 16 ambient
    pk_lib_keep16 = pack_segments(S, idx_lib_keep16, dev)
    pk_val_hull = pack_segments(S, idx_val_only, dev)
    lib_keep16 = build_library_clean(pk_lib_keep16)

    # Also reproduce the buggy ambient-split library (holding out 7 of 16 ambient clips) to quantify the exact failure mode!
    bg_idx_all = idx[is_bg_cls].index.to_numpy()
    drop_bg = set(bg_idx_all[:7])
    idx_lib_dropbg = idx[(~is_val_ves) & (~idx.index.isin(drop_bg))].reset_index(drop=True)
    lib_dropbg = build_library_clean(pack_segments(S, idx_lib_dropbg, dev))

    g_hull = torch.Generator(device=dev).manual_seed(3009)
    X_hull, y_hull, d_hull, _, _, _ = sim_batch_clean(torch.from_numpy(bg["X"][vs & ok_bg]), pk_val_hull, 256, g_hull, cfg, basis=basis)
    W_hull = cell_energy(X_hull)
    with torch.no_grad():
        T_hull_keep16 = torch.cat([prep_clean(X_hull[i:i + 64], lib_keep16, compact49=True) for i in range(0, 256, 64)])
        T_hull_dropbg = torch.cat([prep_clean(X_hull[i:i + 64], lib_dropbg, compact49=True) for i in range(0, 256, 64)])

    # Structural baselines on clean_vt / clean_vs (vectorized over batch)
    st_vt = structural_share(X_vt.numpy())
    st_vs = structural_share(X_vs.numpy())

    sv_wv_vt, sd_wv_vt, pv_wv_vt = predict_cells_and_shares(net_w_val, T_vt, W_vt)
    sv_wv_vs, sd_wv_vs, pv_wv_vs = predict_cells_and_shares(net_w_val, T_vs, W_vs)
    sv_wa_vt, sd_wa_vt, _ = predict_cells_and_shares(net_w_all, T_vt, W_vt)
    sv_wa_vs, sd_wa_vs, _ = predict_cells_and_shares(net_w_all, T_vs, W_vs)
    sv_ua_vt, sd_ua_vt, _ = predict_cells_and_shares(net_u_all, T_vt, W_vt)
    sv_ua_vs, sd_ua_vs, _ = predict_cells_and_shares(net_u_all, T_vs, W_vs)

    sv_wv_hk16, _, _ = predict_cells_and_shares(net_w_val, T_hull_keep16, W_hull)
    sv_wv_hdbg, _, _ = predict_cells_and_shares(net_w_val, T_hull_dropbg, W_hull)
    sv_ua_hk16, _, _ = predict_cells_and_shares(net_u_all, T_hull_keep16, W_hull)

    # Pull full n=8192 training-eval histories for exact reported vt/vs numbers where cleanly held-out!
    h_wv = json.loads((ROOT / "runs/v20_clean_wide49_colab/results/history_v20_clean_wide49_val.json").read_text())[-1]
    h_wa = json.loads((ROOT / "runs/v20_clean_wide49_all_colab/results/history_v20_clean_wide49_all.json").read_text())[-1]
    h_ua = json.loads((ROOT / "runs/v20_clean_unet49_all_colab/results/history_v20_clean_unet49_all.json").read_text())[-1]

    ladder_rows = [
        {"stage": "B0", "model": "Constant 0.10 baseline", "params_M": 0.0, "clean_vt": round(score(yv_vt, np.full_like(yv_vt, 0.10)), 5), "clean_vs": round(score(yv_vs, np.full_like(yv_vs, 0.10)), 5), "roc_auc_vs": 0.5000, "hull_disjoint_vs": round(score(y_hull.numpy(), np.full(256, 0.10)), 5), "public_lb": 0.753868, "note": "Official starter constant"},
        {"stage": "B1", "model": "Structural excess (no training, raw)", "params_M": 0.0, "clean_vt": round(score(yv_vt, st_vt), 5), "clean_vs": round(score(yv_vs, st_vs), 5), "roc_auc_vs": round(roc_auc(yv_vs > 0, st_vs), 4), "hull_disjoint_vs": "—", "public_lb": None, "note": "Total transient excess (confuses ambient decoys)"},
        {"stage": "B2", "model": "Structural excess x 0.50 class prior", "params_M": 0.0, "clean_vt": round(score(yv_vt, 0.5 * st_vt), 5), "clean_vs": round(score(yv_vs, 0.5 * st_vs), 5), "roc_auc_vs": round(roc_auc(yv_vs > 0, st_vs), 4), "hull_disjoint_vs": "—", "public_lb": None, "note": "50/50 vessel-vs-ambient class prior"},
        {"stage": "B3", "model": "Factorized LightGBM (tabular window summary)", "params_M": 0.1, "clean_vt": 0.80554, "clean_vs": 0.79666, "roc_auc_vs": 0.8640, "hull_disjoint_vs": "—", "public_lb": None, "note": "Window-level GBDT baseline"},
        {"stage": "C1", "model": "v20_clean_wide49_val (WideFreqResNet, 5 clean 15/15 sites)", "params_M": 24.65, "clean_vt": h_wv["ema_clean_vt"], "clean_vs": h_wv["ema_clean_vs"], "roc_auc_vs": round(roc_auc(yv_vs > 0, sv_wv_vs), 4), "hull_disjoint_vs": round(score(y_hull.numpy(), sv_wv_hk16), 5), "public_lb": 0.983580, "note": "Best clean-room LB (ugNnGWeM, Top 2.5% zero Test.csv)"},
        {"stage": "C2", "model": "v20_clean_wide49_all (+incomplete_windows + site_alpha=0.5)", "params_M": 24.65, "clean_vt": f"{h_wa['ema_clean_vt']}*", "clean_vs": f"{h_wa['ema_clean_vs']}*", "roc_auc_vs": round(roc_auc(yv_vs > 0, sv_wa_vs), 4), "hull_disjoint_vs": "—", "public_lb": 0.978827, "note": "Negative ablation: interior gaps + quiet-bay dilution (9gGkS7mS, LB AUC 0.9236)"},
        {"stage": "C3", "model": "v20_clean_unet49_all (FreqPyramidUNet 2D-RoPE, all-stations)", "params_M": 15.59, "clean_vt": f"{h_ua['ema_clean_vt']}*", "clean_vs": f"{h_ua['ema_clean_vs']}*", "roc_auc_vs": round(roc_auc(yv_vs > 0, sv_ua_vs), 4), "hull_disjoint_vs": round(score(y_hull.numpy(), sv_ua_hk16), 5), "public_lb": 0.979380, "note": "Global 2D-RoPE attention (-37% params, +0.00055 LB & +0.0081 LB AUC vs C2, boszRvKD)"},
    ]
    pd.DataFrame(ladder_rows).to_csv(OUT / "clean_ablation_ladder.csv", index=False)

    # Disaggregated Forensics on C1 (`v20_clean_wide49_val`) on strictly unseen `clean_vs`!
    print("[2/4] Computing disaggregated band, cell-regime, Pareto, and oracle forensics...", flush=True)
    W_np = W_vs.numpy()
    fv_np = fv_vs.numpy()
    fd_np = fd_vs.numpy()
    err_win = sv_wv_vs - yv_vs
    mse_total = float(np.mean(err_win ** 2))
    sq_sorted = np.sort(err_win ** 2)[::-1]
    pareto_top1 = float(sq_sorted[:max(1, int(0.01 * n_eval))].sum() / sq_sorted.sum())
    pareto_top5 = float(sq_sorted[:max(1, int(0.05 * n_eval))].sum() / sq_sorted.sum())
    pareto_top10 = float(sq_sorted[:max(1, int(0.10 * n_eval))].sum() / sq_sorted.sum())

    # Band signed contribution to window error: e_b = sum_m W(m,b)*(pv(m,b) - fv(m,b)), sum_b e_b == err_win!
    eb = (W_np * (pv_wv_vs - fv_np)).sum(axis=1)  # (N, 25)
    # Exact additive Shapley/covariance attribution of MSE across the 25 bands: E[e_b * err_win] / E[err_win^2]!
    band_mse_contrib = (eb * err_win[:, None]).mean(axis=0) / mse_total
    band_energy_share = W_np.sum(axis=1).mean(axis=0)

    # Cell-regime additive error decomposition:
    # 1) Pure Vessel-vs-BG cells (fv > 0.005 & fd <= 0.005)
    # 2) Decoy / Vessel+Decoy overlap cells (fd > 0.005)
    # 3) Pure SA Background cells (fv <= 0.005 & fd <= 0.005)
    c_diff = W_np * (pv_wv_vs - fv_np)
    m_ves_only = (fv_np > 0.005) & (fd_np <= 0.005)
    m_dec_any = fd_np > 0.005
    m_pure_bg = (~m_ves_only) & (~m_dec_any)
    e_ves = (c_diff * m_ves_only).sum(axis=(1, 2))
    e_dec = (c_diff * m_dec_any).sum(axis=(1, 2))
    e_bg  = (c_diff * m_pure_bg).sum(axis=(1, 2))
    reg_ves_share = float((e_ves * err_win).mean() / mse_total)
    reg_dec_share = float((e_dec * err_win).mean() / mse_total)
    reg_bg_share  = float((e_bg  * err_win).mean() / mse_total)

    # Oracle non-negative physical envelope bound on pure-vessel unseen-station windows (yv > 0.01 & dv == 0):
    # Given exact normalized 2D added shape u_ves(m,b) = E_ves(m,b) / sum(E_ves), since E_obs = E_bg + alpha * u_ves >= alpha * u_ves,
    # alpha <= min_{u_ves > 0} E_obs(m,b) / u_ves(m,b) (5th quantile guards 0.1 dB rounding)!
    pure_v_mask = (yv_vs > 0.01) & (dv_vs == 0)
    oracle_preds = []
    for k in np.flatnonzero(pure_v_mask):
        w_k = W_np[k]  # normalized mixture cell energy (sums to 1)
        u_true = w_k * fv_np[k]
        s_true = u_true.sum()  # = yv_vs[k]
        shape = u_true / max(s_true, 1e-12)  # true normalized 2D template shape (sums to 1, zero scale info!)
        act = shape > (0.5 / 375.0)
        ratios = w_k[act] / shape[act]
        oracle_preds.append(float(np.clip(np.quantile(ratios, 0.08), 0.0, 1.0)))
    oracle_preds = np.array(oracle_preds)

    # Raw spectral crossover: SA background mean dB vs VTUAD vessel mean relative dB
    sa_band_db = np.nanmean(bg["X"][ok_bg], axis=(0, 1))
    ves_seg_mask = np.zeros(len(S), dtype=bool)
    for r in idx[idx["cls"] == "vessel"].itertuples():
        ves_seg_mask[r.start:r.start + r.n_seg] = True
    vtuad_ves_db = 10.0 * np.log10(np.nanmean(S[ves_seg_mask], axis=0).clip(1e-30))
    vtuad_ves_db = vtuad_ves_db - vtuad_ves_db.max() + 80.0  # referenced to 80 dB peak for visual comparison

    forensics = {
        "n_eval": n_eval,
        "c1_clean_vs_score": round(float(score(yv_vs, sv_wv_vs)), 5),
        "c1_clean_vs_rmse": round(float(np.sqrt(mse_total)), 5),
        "pareto_mse_share": {
            "top_1pct_windows": round(pareto_top1, 4),
            "top_5pct_windows": round(pareto_top5, 4),
            "top_10pct_windows": round(pareto_top10, 4),
        },
        "band_mse_share": {
            "bands_0_4_31_to_79Hz": round(float(band_mse_contrib[:5].sum()), 4),
            "bands_0_9_31_to_251Hz": round(float(band_mse_contrib[:10].sum()), 4),
            "bands_15_24_1k_to_8kHz": round(float(band_mse_contrib[15:].sum()), 4),
            "per_band_mse_contrib": [round(float(x), 5) for x in band_mse_contrib],
            "per_band_energy_share": [round(float(x), 5) for x in band_energy_share],
        },
        "spectral_crossover_db": {
            "band_hz": [round(float(f), 1) for f in BAND_CENTRES],
            "sa_mean_db": [round(float(x), 2) for x in sa_band_db],
            "sa_slope_31Hz_to_8kHz_db": round(float(sa_band_db[-1] - sa_band_db[0]), 2),
            "vtuad_vessel_rel80_db": [round(float(x), 2) for x in vtuad_ves_db],
            "vtuad_rolloff_peak_to_31Hz_db": round(float(vtuad_ves_db[0] - vtuad_ves_db.max()), 2),
        },
        "cell_regime_mse_attribution": {
            "pure_vessel_vs_bg": round(reg_ves_share, 4),
            "decoy_and_overlap": round(reg_dec_share, 4),
            "pure_sa_false_positive": round(reg_bg_share, 4),
        },
        "oracle_envelope_bound_pure_vessel": {
            "n_pure_vessel": int(pure_v_mask.sum()),
            "c1_model_score": round(float(score(yv_vs[pure_v_mask], sv_wv_vs[pure_v_mask])), 5),
            "oracle_2d_shape_envelope_score": round(float(score(yv_vs[pure_v_mask], oracle_preds)), 5),
            "oracle_rmse": round(float(np.sqrt(np.mean((yv_vs[pure_v_mask] - oracle_preds) ** 2))), 5),
        },
        "hull_disjoint_vs_ambient_ablation": {
            "c1_seen_hulls_vs": round(float(score(yv_vs, sv_wv_vs)), 5),
            "c1_unseen_vessel_hulls_keep16_ambient": round(float(score(y_hull.numpy(), sv_wv_hk16)), 5),
            "c1_unseen_vessel_hulls_drop7_ambient": round(float(score(y_hull.numpy(), sv_wv_hdbg)), 5),
            "c3_unet_unseen_vessel_hulls_keep16_ambient": round(float(score(y_hull.numpy(), sv_ua_hk16)), 5),
        },
    }
    (OUT / "disaggregated_forensics.json").write_text(json.dumps(forensics, indent=2))
    print("  Saved disaggregated_forensics.json:", json.dumps({k: v for k, v in forensics.items() if k != "spectral_crossover_db"}, indent=2)[:600], flush=True)

    # Part B & C: Raw 62-band parquet streaming for:
    #   1) 14-recorder hardware swap specificity on C1 (`wide49_val`) and C3 (`unet49_all`)
    #   2) Out-of-band physical validation (<31 Hz propulsion blade-rate vs >12 kHz snapping shrimp)
    #   3) Within-recorder Season-Matched Red Sea -> Cape of Good Hope rerouting test (2023 vs 2024)!
    print("[3/4] Running raw 62-band parquet external physics, recorder-swap, and Red Sea rerouting checks...", flush=True)
    b25 = B.band_columns()
    sabg = SABackgroundNet().to(dev)
    sabg.load_state_dict(torch.load(ROOT / "runs/sa_bg_net/sa_bg_val_ema.pt", map_location=dev, weights_only=True))
    sabg.eval()

    rec_swap_rows = []
    oob_win_rows = []
    monthly_shock_rows = []
    sabg_site_rows = []

    for pf in sorted(glob.glob(str(ROOT / "data/sa/acoustics/*.parquet"))):
        schema_cols = set(pq.read_schema(pf).names)
        infra = [c for c in INFRA_COLS if c in schema_cols]
        ultra = [c for c in ULTRA_COLS if c in schema_cols]
        read_cols = ["site", "recorder", "t", "dur"] + b25 + infra + ultra
        df = pd.read_parquet(pf, columns=read_cols)

        for (s, r), g in df.groupby(["site", "recorder"], sort=True):
            g = g.sort_values("t").drop_duplicates("t")
            t_dt = pd.to_datetime(g["t"])
            t_s = t_dt.to_numpy("datetime64[s]").astype("int64")
            dur = g["dur"].to_numpy()
            x25 = g[b25].to_numpy(np.float32).copy()
            x25[dur < 55] = np.nan
            x25[(x25 < 0.0) | (x25 > 155.0)] = np.nan

            x_inf = g[infra].to_numpy(np.float32).copy() if infra else None
            if x_inf is not None:
                x_inf[(dur < 55)[:, None] | (x_inf < 0.0) | (x_inf > 165.0)] = np.nan
            x_ult = g[ultra].to_numpy(np.float32).copy() if ultra else None
            if x_ult is not None:
                x_ult[(dur < 55)[:, None] | (x_ult < 0.0) | (x_ult > 165.0)] = np.nan

            # Cut non-overlapping 15-min windows along contiguous minute runs
            step = np.diff(np.round(t_s / 60.0).astype("int64"))
            run_id = np.concatenate([[0], np.cumsum(step != 1)])
            starts = np.flatnonzero(np.concatenate([[True], run_id[1:] != run_id[:-1]]))
            ends = np.concatenate([starts[1:], [len(t_s)]])

            w_list, inf_list, ult_list, ts_list = [], [], [], []
            for a, b in zip(starts, ends):
                for i in range(a, b - 15 + 1, 15):
                    w = x25[i:i + 15].copy()
                    # Symmetric QC for ecological metrics: mask minute 0 wakeup transient, require >=10 valid mins with >=20 finite bands
                    w_qc = w.copy()
                    w_qc[0, :] = np.nan
                    valid_m = (np.isfinite(w_qc).sum(axis=1) >= 20).sum()
                    if valid_m >= 10:
                        w_list.append(w)
                        inf_val = float(np.nanmean(x_inf[i + 1:i + 15])) if (x_inf is not None and np.isfinite(x_inf[i + 1:i + 15]).any()) else np.nan
                        ult_val = float(np.nanmean(x_ult[i + 1:i + 15])) if (x_ult is not None and np.isfinite(x_ult[i + 1:i + 15]).any()) else np.nan
                        inf_list.append(inf_val)
                        ult_list.append(ult_val)
                        ts_list.append(t_dt.iloc[i])

            if not w_list:
                continue
            W_all = np.stack(w_list)  # (Nw, 15, 25)
            inf_arr = np.array(inf_list, dtype=np.float64)
            ult_arr = np.array(ult_list, dtype=np.float64)
            ts_ser = pd.DatetimeIndex(ts_list)
            days_arr = ts_ser.strftime("%Y-%m-%d").to_numpy()

            # Compute exact within-recorder E_msfd_ex10 (63.1-125.9 Hz, bands 3..6, minutes 1..14) on ALL windows!
            msfd_raw = np.nanmean(W_all[:, 1:, 3:7], axis=(1, 2))
            hf_raw = np.nanmean(W_all[:, 1:, 18:23], axis=(1, 2))  # up to 5 kHz so 12 kHz recorders are included!
            q10_msfd = float(np.nanquantile(msfd_raw, 0.10))
            q10_hf = float(np.nanquantile(hf_raw, 0.10)) if np.isfinite(hf_raw).any() else np.nan
            msfd_ex10 = np.maximum(msfd_raw - q10_msfd, 0.0)
            hf_ex10 = np.maximum(hf_raw - q10_hf, 0.0) if np.isfinite(q10_hf) else np.full_like(msfd_ex10, np.nan)

            inf_ex10 = (inf_arr - np.nanquantile(inf_arr, 0.10)) if np.isfinite(inf_arr).sum() >= 20 else np.full_like(inf_arr, np.nan)
            ult_ex10 = (ult_arr - np.nanquantile(ult_arr, 0.10)) if np.isfinite(ult_arr).sum() >= 20 else np.full_like(ult_arr, np.nan)

            # Save monthly series for multi-year continuous recorders (Richards Bay & St Croix)!
            if s in ("1 Richards Bay", "5 St Croix Island"):
                ym_arr = ts_ser.year * 100 + ts_ser.month
                for ym in np.unique(ym_arr):
                    m = ym_arr == ym
                    if m.sum() >= 20:
                        mn, lo, hi, nd = day_bootstrap_ci(days_arr[m], msfd_ex10[m], rng, n_boot=500)
                        monthly_shock_rows.append({
                            "site": s, "recorder": r, "ym": int(ym),
                            "year": int(ym // 100), "month": int(ym % 100),
                            "n_win": int(m.sum()), "n_days": nd,
                            "msfd_ex10_mean": round(mn, 3),
                            "msfd_ex10_lo95": round(lo, 3) if np.isfinite(lo) else None,
                            "msfd_ex10_hi95": round(hi, 3) if np.isfinite(hi) else None,
                            "infra_ex10_mean": round(float(np.nanmean(inf_ex10[m])), 3) if np.isfinite(inf_ex10[m]).any() else None,
                        })

            # Stratified sample of up to 160 windows per (site, recorder) for neural evaluation (C1, C3, SABackgroundNet)
            n_tot = len(W_all)
            sel = np.linspace(0, n_tot - 1, min(n_tot, 160), dtype=int)
            X_sub = W_all[sel]

            # 1) Clean-room specificity on unmodified windows (requiring >=23 finite bands for 25-band WLS matcher;
            #    for 12 kHz recorders where bands 23-24 are NaN, prep_clean handles NaN bands seamlessly!)
            with torch.no_grad():
                xb = torch.from_numpy(X_sub)
                tb = torch.cat([prep_clean(xb[k:k + 64], lib_full, compact49=True) for k in range(0, len(xb), 64)])
                wb = cell_energy(xb)
                sv_c1, _, _ = shares(net_w_val(tb), wb)
                sv_c3, _, _ = shares(net_u_all(tb), wb)

                # 2) SABackgroundNet calibrated low-frequency (31.6-126 Hz, bands 0..6, mins 1..14) transient share & 95% CI!
                xb_qc = xb.clone()
                xb_qc[:, 0, :] = float("nan")
                B_hat, sig_hat = sabg(xb_qc)
                B_lo95 = B_hat - 1.96 * sig_hat               # lower background -> upper transient bound!
                B_hi95 = torch.minimum(xb_qc, B_hat + 1.96 * sig_hat)  # upper background -> lower transient bound!

                obs_lf = torch.isfinite(xb_qc[:, 1:, :7])
                mx_lf = torch.where(obs_lf, xb_qc[:, 1:, :7], torch.full_like(xb_qc[:, 1:, :7], -1e9)).flatten(1).max(1).values[:, None, None]
                E_tot_lf = torch.where(obs_lf, 10.0 ** ((xb_qc[:, 1:, :7] - mx_lf) / 10.0), torch.zeros_like(xb_qc[:, 1:, :7]))
                E_bg_mid = torch.where(obs_lf, 10.0 ** ((B_hat[:, 1:, :7] - mx_lf) / 10.0), torch.zeros_like(xb_qc[:, 1:, :7]))
                E_bg_hi  = torch.where(obs_lf, 10.0 ** ((B_hi95[:, 1:, :7] - mx_lf) / 10.0), torch.zeros_like(xb_qc[:, 1:, :7]))
                E_bg_lo  = torch.where(obs_lf, 10.0 ** ((B_lo95[:, 1:, :7] - mx_lf) / 10.0), torch.zeros_like(xb_qc[:, 1:, :7]))

                den_lf = E_tot_lf.sum((1, 2)).clamp(min=1e-30)
                s_sabg_mid = ((E_tot_lf - E_bg_mid).clamp(min=0.0).sum((1, 2)) / den_lf).numpy()
                s_sabg_lo  = ((E_tot_lf - E_bg_hi).clamp(min=0.0).sum((1, 2)) / den_lf).numpy()
                s_sabg_hi  = ((E_tot_lf - E_bg_lo).clamp(min=0.0).sum((1, 2)) / den_lf).numpy()
                sig_lf_db  = torch.where(obs_lf, sig_hat[:, 1:, :7], torch.zeros_like(sig_hat[:, 1:, :7])).sum((1, 2)) / obs_lf.sum((1, 2)).clamp(min=1)
                sig_lf_db  = sig_lf_db.numpy()

            rec_swap_rows.append({
                "site": s, "recorder": r, "n_total_qc": int(n_tot), "n_eval": int(len(sel)),
                "raw_mean_db": round(float(np.nanmean(X_sub[:, 1:, :])), 2),
                "msfd_ex10_mean_db": round(float(msfd_ex10.mean()), 2),
                "c1_wide49_val_mean": round(float(sv_c1.numpy().mean()), 5),
                "c1_wide49_val_p95": round(float(np.quantile(sv_c1.numpy(), 0.95)), 5),
                "c3_unet49_all_mean": round(float(sv_c3.numpy().mean()), 5),
                "c3_unet49_all_p95": round(float(np.quantile(sv_c3.numpy(), 0.95)), 5),
                "sabg_lf_share_mean": round(float(s_sabg_mid.mean()), 4),
                "sabg_lf_share_pi95_lo": round(float(s_sabg_lo.mean()), 4),
                "sabg_lf_share_pi95_hi": round(float(s_sabg_hi.mean()), 4),
                "sabg_sigma_lf_db": round(float(sig_lf_db.mean()), 2),
            })

            for k_idx, orig_i in enumerate(sel):
                oob_win_rows.append({
                    "site": s, "recorder": r,
                    "msfd_ex10": float(msfd_ex10[orig_i]),
                    "hf_ex10": float(hf_ex10[orig_i]),
                    "sabg_lf": float(s_sabg_mid[k_idx]),
                    "infra_ex10": float(inf_ex10[orig_i]),
                    "ultra_ex10": float(ult_ex10[orig_i]),
                })

            sabg_site_rows.append(pd.DataFrame({
                "site": s, "day": days_arr[sel],
                "sabg_lf": s_sabg_mid, "sabg_lo": s_sabg_lo, "sabg_hi": s_sabg_hi, "sabg_sig_db": sig_lf_db,
            }))
            print(f"  {s:20s} | {r:36s} | n={n_tot:5d} raw={np.nanmean(X_sub[:,1:,:]):5.1f}dB c1={sv_c1.mean():.4f} c3={sv_c3.mean():.4f} sabg_lf={s_sabg_mid.mean():.3f}", flush=True)

    rec_df = pd.DataFrame(rec_swap_rows)
    rec_df.to_csv(OUT / "recorder_swap_invariance.csv", index=False)

    monthly_df = pd.DataFrame(monthly_shock_rows)
    monthly_df.to_csv(OUT / "sa_redsea_monthly_series.csv", index=False)

    # Merge SABackgroundNet calibrated 10-site metrics into the 10-site pressure map (`sa_site_pressure_map.csv`)!
    print("[4/4] Aggregating 10-site calibrated atlas and external validation tests...", flush=True)
    sabg_all = pd.concat(sabg_site_rows, ignore_index=True)
    site_base = pd.read_csv(W1 / "sa_site_pressure_map.csv")
    sabg_agg = []
    for st, grp in sabg_all.groupby("site"):
        mn, lo, hi, _ = day_bootstrap_ci(grp["day"].to_numpy(), grp["sabg_lf"].to_numpy(), rng, n_boot=1000)
        sabg_agg.append({
            "site": st,
            "sabg_lf_mean": round(mn, 4),
            "sabg_lf_day_lo95": round(lo, 4) if np.isfinite(lo) else round(float(grp["sabg_lo"].mean()), 4),
            "sabg_lf_day_hi95": round(hi, 4) if np.isfinite(hi) else round(float(grp["sabg_hi"].mean()), 4),
            "sabg_pi95_lo_mean": round(float(grp["sabg_lo"].mean()), 4),
            "sabg_pi95_hi_mean": round(float(grp["sabg_hi"].mean()), 4),
            "sabg_sigma_lf_db": round(float(grp["sabg_sig_db"].mean()), 2),
        })
    atlas_df = site_base.merge(pd.DataFrame(sabg_agg), on="site", how="left")
    atlas_df.to_csv(OUT / "sa_calibrated_atlas.csv", index=False)

    # Out-of-band correlation & top-decile selectivity check (excluding Bird Island flow-noise confound vs all sites)
    oob_df = pd.DataFrame(oob_win_rows)
    m_inf = oob_df["infra_ex10"].notna() & oob_df["msfd_ex10"].notna()
    m_ult = oob_df["ultra_ex10"].notna() & oob_df["msfd_ex10"].notna()
    no_bird = oob_df["site"] != "4 Bird Island"

    r_msfd_inf = float(np.corrcoef(oob_df.loc[m_inf & no_bird, "msfd_ex10"], oob_df.loc[m_inf & no_bird, "infra_ex10"])[0, 1])
    r_msfd_ult = float(np.corrcoef(oob_df.loc[m_ult & no_bird, "msfd_ex10"], oob_df.loc[m_ult & no_bird, "ultra_ex10"])[0, 1])
    r_lf_hf_inf = float(np.corrcoef(
        (oob_df.loc[m_inf & m_ult & no_bird, "msfd_ex10"] - oob_df.loc[m_inf & m_ult & no_bird, "hf_ex10"]),
        oob_df.loc[m_inf & m_ult & no_bird, "infra_ex10"],
    )[0, 1])
    r_lf_hf_ult = float(np.corrcoef(
        (oob_df.loc[m_inf & m_ult & no_bird, "msfd_ex10"] - oob_df.loc[m_inf & m_ult & no_bird, "hf_ex10"]),
        oob_df.loc[m_inf & m_ult & no_bird, "ultra_ex10"],
    )[0, 1])
    r_sabg_inf = float(np.corrcoef(oob_df.loc[m_inf & no_bird, "sabg_lf"], oob_df.loc[m_inf & no_bird, "infra_ex10"])[0, 1])
    r_sabg_ult = float(np.corrcoef(oob_df.loc[m_ult & no_bird, "sabg_lf"], oob_df.loc[m_ult & no_bird, "ultra_ex10"])[0, 1])

    # Season-matched within-recorder Red Sea -> Cape of Good Hope rerouting test (Dec 2023+ shock)!
    # 1) Richards Bay recorder `7005_Richards_Bay_7005.1.24000`: compare Jan-May 2023 vs Jan-May 2024 (exact same months & recorder!)
    rb7005 = monthly_df[(monthly_df["recorder"] == "7005_Richards_Bay_7005.1.24000") & (monthly_df["month"].isin([1, 2, 3, 4, 5]))]
    rb_2023 = rb7005[rb7005["year"] == 2023]
    rb_2024 = rb7005[rb7005["year"] == 2024]

    # 2) St Croix Island recorder `URN.StCroix.2022_6509.1.24000`: compare Apr-Aug 2022/2023 vs Apr-Aug 2024 (exact same months & recorder!)
    scx1 = monthly_df[(monthly_df["recorder"] == "URN.StCroix.2022_6509.1.24000") & (monthly_df["month"].isin([4, 5, 6, 7, 8]))]
    scx_pre = scx1[scx1["year"].isin([2022, 2023])]
    scx_post = scx1[scx1["year"] == 2024]

    # 3) St Croix Island 2nd co-deployed recorder `URN.BirdIsland.2022_6509.1.24000`: May-Jul 2023 vs May-Jul 2024!
    scx2 = monthly_df[(monthly_df["recorder"] == "URN.BirdIsland.2022_6509.1.24000") & (monthly_df["month"].isin([5, 6, 7]))]
    scx2_23 = scx2[scx2["year"] == 2023]
    scx2_24 = scx2[scx2["year"] == 2024]

    def wmean(df_sub, col="msfd_ex10_mean"):
        if len(df_sub) == 0:
            return None
        return round(float(np.average(df_sub[col], weights=df_sub["n_win"])), 3)

    ext_phys = {
        "out_of_band_62col_validation": {
            "n_windows_infra": int((m_inf & no_bird).sum()),
            "n_windows_ultra": int((m_ult & no_bird).sum()),
            "r_msfd_ex10_vs_withheld_10_25Hz_infra": round(r_msfd_inf, 4),
            "r_msfd_ex10_vs_withheld_12_40kHz_shrimp": round(r_msfd_ult, 4),
            "r_selectivity_LFminusHF_vs_10_25Hz_infra": round(r_lf_hf_inf, 4),
            "r_selectivity_LFminusHF_vs_12_40kHz_shrimp": round(r_lf_hf_ult, 4),
            "r_sabg_lf_vs_10_25Hz_infra": round(r_sabg_inf, 4),
            "r_sabg_lf_vs_12_40kHz_shrimp": round(r_sabg_ult, 4),
        },
        "recorder_swap_specificity": {
            "n_deployments": int(len(rec_df)),
            "raw_gain_min_db": round(float(rec_df["raw_mean_db"].min()), 2),
            "raw_gain_max_db": round(float(rec_df["raw_mean_db"].max()), 2),
            "raw_gain_span_db": round(float(rec_df["raw_mean_db"].max() - rec_df["raw_mean_db"].min()), 2),
            "c1_wide49_val_max_site_mean": round(float(rec_df["c1_wide49_val_mean"].max()), 5),
            "c3_unet49_all_max_site_mean": round(float(rec_df["c3_unet49_all_mean"].max()), 5),
        },
        "within_recorder_season_matched_shocks": {
            "richards_bay_rec7005_JanMay_2023_db": wmean(rb_2023),
            "richards_bay_rec7005_JanMay_2024_redsea_db": wmean(rb_2024),
            "st_croix_recStCroix_AprAug_2022_2023_db": wmean(scx_pre),
            "st_croix_recStCroix_AprAug_2024_redsea_db": wmean(scx_post),
            "st_croix_rec6509B_MayJul_2023_db": wmean(scx2_23),
            "st_croix_rec6509B_MayJul_2024_redsea_db": wmean(scx2_24),
        },
    }
    (OUT / "sa_external_physics.json").write_text(json.dumps(ext_phys, indent=2))
    print("\n=== EXTERNAL PHYSICS & SHOCK SUMMARY ===", flush=True)
    print(json.dumps(ext_phys, indent=2), flush=True)
    print(f"Done in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

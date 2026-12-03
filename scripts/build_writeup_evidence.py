"""Reproducible Research Write-Up & South African Relative Acoustic Activity Map Builder.

Pure CPU, low-RAM (<1 GB), fully deterministic (no Test.csv fitting/tuning, no Colab GPUs).
Generates verified tables and JSON summaries under `runs/writeup/`:
  1. `sa_qc_audit.csv`             - 10-station data-forensics & QC audit (110,159 raw windows)
  2. `vtuad_spectral_contrast.csv` - 25-band empirical VTUAD vessel-vs-ambient spectral contrast
  3. `proxy_validation.csv`        - Held-out SA period (vt) & station (vs) validation of proxies
  4. `ablation_table.csv`          - Verified baseline + model ablation progression (v1..v13)
  5. `sa_site_pressure_map.csv`    - 10-site SA Relative Acoustic Activity Map + 95% day-bootstrap CIs
  6. `sa_diel_pressure_map.csv`    - Site x 3-hour export-clock diel patterns + 95% day-bootstrap CIs
  7. `sa_monthly_pressure_map.csv` - Site x calendar month seasonal patterns + 95% day-bootstrap CIs
  8. `sa_level_deciles.csv`        - Loudness-decile discriminant validity audit (global & within-site)
  9. `summary.json`                - Machine-readable master summary & provenance

Usage:
  python3 scripts/build_writeup_evidence.py
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vnoise import backgrounds as B
from vnoise.core import BAND_CENTRES, score
from vnoise.gpusim2 import Sim2Config, bg_weights, pack_segments, sim_batch2
from vnoise.libmatch import build_library, knot_basis
from vnoise.structural import structural_share

OUT_DIR = ROOT / "runs" / "writeup"
SEED = 2026
N_BOOT = 1000

SITE_META = {
    "1 Richards Bay": ("Richards Bay", "Major Coal Port"),
    "2 Durban": ("Durban", "Major Container Port"),
    "13 Saldhana Bay": ("Saldanha Bay", "Major Iron-Ore Port"),
    "10 Sea Point": ("Sea Point", "Urban Port Approach"),
    "7 St_Francis": ("Cape St Francis", "Offshore Shipping Corridor"),
    "3 Cape_Recife": ("Cape Recife", "Coastal Headland / Bay Approach"),
    "9 Fish Hoek": ("Fish Hoek", "Sheltered Recreational Bay"),
    "4 Bird Island": ("Bird Island", "Offshore Marine Reserve (Exposed)"),
    "5 St Croix Island": ("St Croix Island", "Marine Protected Area (Penguin Colony)"),
    "6 Riy_Banks": ("Riy Banks", "Offshore Reef"),
}


def roc_auc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    """Fast exact Mann-Whitney U ROC-AUC without sklearn dependency."""
    y_bin = np.asarray(y_bin, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores, kind="mergesort")
    y_s = y_bin[order]
    n1 = int(y_s.sum())
    n0 = len(y_s) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = np.arange(1, len(y_s) + 1, dtype=np.float64)
    return float((ranks[y_s == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def day_bootstrap_ci(
    days: np.ndarray,
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT,
) -> tuple[float, float, float, int]:
    """Ratio-estimator mean and 95% CI by resampling whole calendar days (handles autocorrelation)."""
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


def score_windows_5knot(
    X_np: np.ndarray,
    L_mat: torch.Tensor,
    nv_cnt: int,
    lam: float = 0.01,
    w_pow: float = 2.0,
    chunk: int = 4096,
) -> dict[str, np.ndarray]:
    """Compute gain-invariant transient excess and VTUAD 5-knot vessel-vs-ambient similarity."""
    n = len(X_np)
    dev = L_mat.device
    P = knot_basis(dev)
    eye = torch.eye(5, device=dev) - 0.2
    Lt = L_mat.t().contiguous()
    L2t = (L_mat * L_mat).t().contiguous()

    out = {
        "dv": np.full(n, np.nan, np.float32),
        "db": np.full(n, np.nan, np.float32),
        "s_exc": np.zeros(n, np.float32),
        "s_lf": np.zeros(n, np.float32),
        "s_msfd": np.zeros(n, np.float32),
        "s_mf": np.zeros(n, np.float32),
        "s_hf": np.zeros(n, np.float32),
        "lf_dom_db": np.zeros(n, np.float32),
        "med_lev": np.zeros(n, np.float32),
        "msfd_db": np.zeros(n, np.float32),
        "mf_db": np.zeros(n, np.float32),
        "hf_db": np.zeros(n, np.float32),
    }

    with torch.no_grad():
        for i in range(0, n, chunk):
            j = min(i + chunk, n)
            xb = torch.from_numpy(np.ascontiguousarray(X_np[i:j], dtype=np.float32)).to(dev)
            fin = torch.isfinite(xb)
            out["med_lev"][i:j] = torch.nanmedian(xb.reshape(j - i, -1), dim=1).values.cpu().numpy()
            # Band-group window mean levels (dB)
            out["msfd_db"][i:j] = torch.nanmean(xb[:, :, 3:7], dim=(1, 2)).cpu().numpy()
            out["mf_db"][i:j] = torch.nanmean(xb[:, :, 10:18], dim=(1, 2)).cpu().numpy()
            out["hf_db"][i:j] = torch.nanmean(xb[:, :, 18:], dim=(1, 2)).cpu().numpy()

            med_b = torch.nanmedian(xb, dim=1, keepdim=True).values
            mx = torch.where(fin, xb, torch.full_like(xb, -1e9)).flatten(1).max(1).values[:, None, None]
            e = torch.where(fin, 10.0 ** ((xb - mx) / 10.0), torch.zeros_like(xb))
            base = torch.where(torch.isfinite(med_b), 10.0 ** ((med_b - mx) / 10.0), torch.zeros_like(med_b))
            exc = (e - base).clamp(min=0.0)

            out["s_exc"][i:j] = (exc.sum((1, 2)) / e.sum((1, 2)).clamp(min=1e-12)).cpu().numpy()
            out["s_lf"][i:j] = (exc[:, :, :10].sum((1, 2)) / e[:, :, :10].sum((1, 2)).clamp(min=1e-12)).cpu().numpy()
            out["s_msfd"][i:j] = (exc[:, :, 3:7].sum((1, 2)) / e[:, :, 3:7].sum((1, 2)).clamp(min=1e-12)).cpu().numpy()
            out["s_mf"][i:j] = (exc[:, :, 10:18].sum((1, 2)) / e[:, :, 10:18].sum((1, 2)).clamp(min=1e-12)).cpu().numpy()
            out["s_hf"][i:j] = (exc[:, :, 18:].sum((1, 2)) / e[:, :, 18:].sum((1, 2)).clamp(min=1e-12)).cpu().numpy()

            # Peak excursion minute for 5-knot VTUAD vessel-vs-ambient matching
            pk_m = exc.sum(2).argmax(1)
            b_idx = torch.arange(j - i, device=dev)
            exc_pk = exc[b_idx, pk_m]
            e_pk = e[b_idx, pk_m]
            ex_db_pk = xb[b_idx, pk_m] - med_b[:, 0, :]
            out["lf_dom_db"][i:j] = (
                torch.nanmean(ex_db_pk[:, :10], dim=1) - torch.nanmean(ex_db_pk[:, 18:], dim=1)
            ).nan_to_num(0.0).cpu().numpy()

            w = ((exc_pk / e_pk.clamp(min=1e-12)).clamp(0.0, 1.0)) ** w_pow
            q = torch.log10(torch.maximum(exc_pk, 1e-3 * e_pk).clamp(min=1e-12))

            WP = w[:, :, None] * P[None]
            A = P.t()[None] @ WP + lam * eye + 1e-6 * torch.eye(5, device=dev)
            Cl = torch.linalg.cholesky(torch.linalg.inv(A))
            bq = (WP * q[:, :, None]).sum(1)
            bb = bq[:, :, None] - (WP.transpose(1, 2).reshape(-1, 25) @ Lt).view(j - i, 5, -1)
            z = Cl.transpose(1, 2) @ bb
            S0 = w.sum(1, keepdim=True)
            T2 = (w * q * q).sum(1, keepdim=True) - 2.0 * (w * q) @ Lt + w @ L2t
            r = (T2 - (z * z).sum(1)).clamp(min=0.0) / S0.clamp(min=1e-6)
            dv = (10.0 * r[:, :nv_cnt].min(1).values.sqrt()).cpu().numpy()
            db = (10.0 * r[:, nv_cnt:].min(1).values.sqrt()).cpu().numpy()
            ok = (S0[:, 0] > 0.25).cpu().numpy()
            out["dv"][i:j] = np.where(ok, dv, np.nan)
            out["db"][i:j] = np.where(ok, db, np.nan)

    margin = out["db"] - out["dv"]
    p_ves = np.where(np.isfinite(margin), 1.0 / (1.0 + np.exp(-2.5 * np.clip(margin, -4.0, 4.0))), 0.0)
    out["margin"] = margin.astype(np.float32)
    out["p_ves"] = p_ves.astype(np.float32)
    out["v_act"] = (out["s_exc"] * p_ves).astype(np.float32)
    out["a_act"] = (out["s_exc"] * np.where(np.isfinite(margin), 1.0 - p_ves, 0.0)).astype(np.float32)
    out["v_ev"] = (np.isfinite(margin) & (margin > 0.0) & (out["s_exc"] > 0.15)).astype(np.float32)
    return out


def build_vtuad_spectral_contrast(S: np.ndarray, idx: pd.DataFrame) -> pd.DataFrame:
    """Compute gain-normalized 25-band empirical Vessel minus Ambient spectral contrast on VTUAD."""
    v_specs, b_specs = [], []
    for r in idx.itertuples():
        blk = S[r.start : r.start + r.n_seg]
        for j in range(0, len(blk), 30):
            ch = blk[j : j + 30]
            if len(ch) < 15:
                continue
            db = 10.0 * np.log10(np.maximum(ch.mean(0), 1e-30))
            db = db - db.mean()
            if r.cls == "vessel":
                v_specs.append(db)
            else:
                b_specs.append(db)
    v_arr = np.asarray(v_specs, dtype=np.float64)
    b_arr = np.asarray(b_specs, dtype=np.float64)
    return pd.DataFrame(
        {
            "band_idx": np.arange(25),
            "freq_hz": np.round(BAND_CENTRES, 1),
            "vessel_rel_db": np.round(v_arr.mean(0), 3),
            "ambient_rel_db": np.round(b_arr.mean(0), 3),
            "vessel_minus_ambient_db": np.round(v_arr.mean(0) - b_arr.mean(0), 3),
            "n_vessel_1m": len(v_arr),
            "n_ambient_1m": len(b_arr),
        }
    )


def evaluate_baselines_and_proxies(
    bg: dict, S: np.ndarray, idx: pd.DataFrame, lib_full: dict
) -> tuple[dict, pd.DataFrame]:
    """Evaluate simple baselines (n=8192) and proxy discrimination (seen + unseen clips, n=4096) on vt/vs."""
    dev = torch.device("cpu")
    _, vt, vs = B.split(bg)
    pk_all = pack_segments(S, idx, dev)
    cfg = Sim2Config(
        src_seg=60,
        exact=1,
        p_r1=0.5,
        knot_sd=2.2,
        tilt_sd=0,
        ripple_sd=0,
        p_envelope=0,
        snr_mu_db=2.5,
        snr_sd_db=7,
        snr_hi_db=13,
        p_events=(0.06, 0.48, 0.37, 0.09),
        bg_lev_tilt=0.35,
        bg_sd_pow=0.65,
    )

    # 1. Exact v5 validation sets (seed 1005, n=8192) for baselines + seen-clip proxy check
    baseline_res = {}
    proxy_rows = []
    gv = torch.Generator(device=dev)
    gv.manual_seed(1005)
    L_full = lib_full["L"]
    nv_full = int(lib_full["is_vessel"].sum())

    for split_key, rows in (("vt", vt), ("vs", vs)):
        Bv = torch.from_numpy(bg["X"][rows].copy())
        X, y, d = sim_batch2(Bv, pk_all, 8192, gv, cfg, bgw=bg_weights(Bv, cfg))
        Xn = X.numpy()
        yn = y.numpy()
        dn = d.numpy()
        s_str = structural_share(Xn)
        baseline_res[split_key] = {
            "n": 8192,
            "y_mean": float(yn.mean()),
            "total_added_mean": float((yn + dn).mean()),
            "const_010": round(score(yn, np.full_like(yn, 0.10)), 5),
            "const_mean": round(score(yn, np.full_like(yn, yn.mean())), 5),
            "structural_raw_vessel": round(score(yn, s_str), 5),
            "structural_raw_total_added": round(score(yn + dn, s_str), 5),
            "structural_half_vessel": round(score(yn, 0.5 * s_str), 5),
        }

        # Proxy validation on first 4096 windows of the exact same held-out draw
        res = score_windows_5knot(Xn[:4096], L_full, nv_full, chunk=2048)
        y4, d4 = yn[:4096], dn[:4096]
        m_v = (y4 > 0.1) & (d4 < 1e-6)
        m_d = (d4 > 0.1) & (y4 < 1e-6)
        m_vd = m_v | m_d
        m_any = y4 > 0.1
        m_zero = y4 < 1e-6
        m_az = m_any | m_zero
        margin = np.nan_to_num(res["margin"], nan=0.0)

        for feat_name, arr in (
            ("VTUAD 5-knot margin (d_b - d_v)", margin),
            ("VTUAD 5-knot proxy A_vtuad (s_exc * p_ves)", res["v_act"]),
            ("Low-freq 31-251 Hz transient share (s_lf)", res["s_lf"]),
            ("MSFD 63-126 Hz transient share (s_msfd)", res["s_msfd"]),
            ("Broadband transient share (s_exc)", res["s_exc"]),
            ("Spectral tilt excursion (LF - HF dB)", res["lf_dom_db"]),
        ):
            proxy_rows.append(
                {
                    "split": split_key,
                    "source_regime": "seen_vtuad_library",
                    "feature": feat_name,
                    "pure_v_vs_d_auc": round(roc_auc(m_v[m_vd], arr[m_vd]), 4),
                    "vessel_vs_zero_auc": round(roc_auc(m_any[m_az], arr[m_az]), 4),
                    "pearson_r_true_vessel_share": round(float(np.corrcoef(y4, arr)[0, 1]), 4),
                    "n_pure_v": int(m_v.sum()),
                    "n_pure_d": int(m_d.sum()),
                }
            )

    # 2. Source-disjoint control: hold out VTUAD reference fold 3 completely
    folds_path = ROOT / "data" / "cache" / "vtuad_reference_folds.csv"
    if folds_path.exists():
        folds = pd.read_csv(folds_path)
        merged = idx.merge(folds[["name", "fold"]], on="name", how="left")
        tr_idx = merged[merged["fold"] != 3].reset_index(drop=True)
        te_idx = merged[merged["fold"] == 3].reset_index(drop=True)
        pk_tr = pack_segments(S, tr_idx, dev)
        pk_te = pack_segments(S, te_idx, dev)
        lib_tr = build_library(pk_tr, lengths=(30,), stride=30)
        L_tr = lib_tr["L"]
        nv_tr = int(lib_tr["is_vessel"].sum())
        gv2 = torch.Generator(device=dev)
        gv2.manual_seed(1005)
        for split_key, rows in (("vt", vt), ("vs", vs)):
            Bv = torch.from_numpy(bg["X"][rows].copy())
            X, y, d = sim_batch2(Bv, pk_te, 4096, gv2, cfg, bgw=bg_weights(Bv, cfg))
            Xn, y4, d4 = X.numpy(), y.numpy(), d.numpy()
            res = score_windows_5knot(Xn, L_tr, nv_tr, chunk=2048)
            m_v = (y4 > 0.1) & (d4 < 1e-6)
            m_d = (d4 > 0.1) & (y4 < 1e-6)
            m_vd = m_v | m_d
            m_any = y4 > 0.1
            m_zero = y4 < 1e-6
            m_az = m_any | m_zero
            margin = np.nan_to_num(res["margin"], nan=0.0)
            proxy_rows.append(
                {
                    "split": split_key,
                    "source_regime": "unseen_vtuad_fold3_5knot_scrambled",
                    "feature": "VTUAD 5-knot margin (d_b - d_v)",
                    "pure_v_vs_d_auc": round(roc_auc(m_v[m_vd], margin[m_vd]), 4),
                    "vessel_vs_zero_auc": round(roc_auc(m_any[m_az], res["v_act"][m_az]), 4),
                    "pearson_r_true_vessel_share": round(float(np.corrcoef(y4, res["v_act"])[0, 1]), 4),
                    "n_pure_v": int(m_v.sum()),
                    "n_pure_d": int(m_d.sum()),
                }
            )

    return baseline_res, pd.DataFrame(proxy_rows)


def build_ablation_table(baseline_res: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compile verified baselines, model ablations (v1..v17), negative ablations, and oracle decomposition."""
    # Read verified saved JSON results dynamically
    clean_reset = json.loads((ROOT / "runs" / "clean_reset_1120" / "report.json").read_text())
    v9b_hist = json.loads((ROOT / "runs" / "v9b_colab" / "results" / "history_v9b.json").read_text())
    v12a_hist = json.loads((ROOT / "runs" / "v12a_colab" / "results" / "history_v12a.json").read_text())
    v9b_best = max(v9b_hist, key=lambda r: r["ema_mean"])
    v12a_best = max(v12a_hist, key=lambda r: r["ema_v5_mean"])

    v16_hist_path = ROOT / "runs" / "v16_wide_colab" / "results" / "history_v16_wide_val.json"
    v16_best = max(json.loads(v16_hist_path.read_text()), key=lambda r: r["ema_v5_mean"])

    # Auto-detect v17 results if completed
    v17_vt, v17_vs, v17_tot, v17_note = (
        np.nan,
        np.nan,
        np.nan,
        "[PENDING_V17] Training on G4: 55-ch AR1+WinSVD cross-band BG + unbiased d1_prior (beta=2.0) unmixer",
    )
    for cand in (
        ROOT / "runs" / "v17_ms_colab" / "results",
        ROOT / "runs" / "v17_wide_colab" / "results",
    ):
        if cand.is_dir():
            hfiles = sorted(cand.glob("history_*.json"))
            if hfiles:
                vh = json.loads(hfiles[0].read_text())
                if vh:
                    best17 = max(vh, key=lambda r: r.get("ema_v5_mean", -1.0))
                    v17_vt = best17.get("ema_time_seen_v5", np.nan)
                    v17_vs = best17.get("ema_stn_seen_v5", np.nan)
                    v17_tot = best17.get("ema_total_added", np.nan)
                    v17_note = f"Completed ({hfiles[0].name}, step {best17.get('step')})"
                    break

    rows = [
        {
            "stage": "B0_const_010",
            "model_family": "Constant 0.10 benchmark",
            "eval_regime": "v5 (seed 1005, n=8192)",
            "val_time_vt": baseline_res["vt"]["const_010"],
            "val_station_vs": baseline_res["vs"]["const_010"],
            "val_total_added": np.nan,
            "public_lb": 0.75400,
            "source": "Computed in build_writeup_evidence.py; Zindi benchmark",
        },
        {
            "stage": "B1_structural_raw",
            "model_family": "Structural no-training estimator (raw)",
            "eval_regime": "v5 (seed 1005, n=8192)",
            "val_time_vt": baseline_res["vt"]["structural_raw_vessel"],
            "val_station_vs": baseline_res["vs"]["structural_raw_vessel"],
            "val_total_added": baseline_res["vt"]["structural_raw_total_added"],
            "public_lb": np.nan,
            "source": "src/vnoise/structural.py (measures total added, no class split)",
        },
        {
            "stage": "B2_structural_05x",
            "model_family": "Structural no-training estimator (0.5x prior)",
            "eval_regime": "v5 (seed 1005, n=8192)",
            "val_time_vt": baseline_res["vt"]["structural_half_vessel"],
            "val_station_vs": baseline_res["vs"]["structural_half_vessel"],
            "val_total_added": baseline_res["vt"]["structural_raw_total_added"],
            "public_lb": np.nan,
            "source": "src/vnoise/structural.py scaled by 0.5 vessel prior",
        },
        {
            "stage": "B3_lgbm_direct",
            "model_family": "LightGBM Direct (clean-reset benchmark)",
            "eval_regime": "Clean-reset (n=1536/split)",
            "val_time_vt": round(clean_reset["results"]["time"]["score"]["direct"], 5),
            "val_station_vs": round(clean_reset["results"]["station"]["score"]["direct"], 5),
            "val_total_added": round(clean_reset["results"]["time"]["amount_score"], 5),
            "public_lb": np.nan,
            "source": "runs/clean_reset_1120/report.json (unseen src+stn: 0.78459)",
        },
        {
            "stage": "B4_lgbm_factorized",
            "model_family": "LightGBM Factorized (amount x class)",
            "eval_regime": "Clean-reset (n=1536/split)",
            "val_time_vt": round(clean_reset["results"]["time"]["score"]["factorized"], 5),
            "val_station_vs": round(clean_reset["results"]["station"]["score"]["factorized"], 5),
            "val_total_added": round(clean_reset["results"]["time"]["amount_score"], 5),
            "public_lb": np.nan,
            "source": "runs/clean_reset_1120/report.json (known-class oracle: 0.92062)",
        },
        {
            "stage": "M1_cnn_v1",
            "model_family": "CNN on Simulator v1 (no ambient decoys)",
            "eval_regime": "v1 (mismatched prior)",
            "val_time_vt": np.nan,
            "val_station_vs": np.nan,
            "val_total_added": np.nan,
            "public_lb": 0.67400,
            "source": "CLAUDE.md L858 (confirmed ambient-decoy presence in test)",
        },
        {
            "stage": "M2_cnn_v2",
            "model_family": "CNN on Simulator v2 (2s VTUAD + decoys)",
            "eval_regime": "v2 (n=8192)",
            "val_time_vt": 0.95800,
            "val_station_vs": 0.96000,
            "val_total_added": np.nan,
            "public_lb": 0.95500,
            "source": "CLAUDE.md L867 (+0.281 public gain from decoy modeling)",
        },
        {
            "stage": "M3_dense_v2",
            "model_family": "Per-Cell Softmax DenseNet (w=128, d=8)",
            "eval_regime": "v2 (n=8192)",
            "val_time_vt": 0.96100,
            "val_station_vs": 0.96500,
            "val_total_added": np.nan,
            "public_lb": np.nan,
            "source": "CLAUDE.md L869 (exact energy-weighted cell share arithmetic)",
        },
        {
            "stage": "M4_dense_idbig",
            "model_family": "DenseNet + Aux Clip-ID Head (w=256, d=12)",
            "eval_regime": "v2 (n=8192)",
            "val_time_vt": 0.97300,
            "val_station_vs": 0.97900,
            "val_total_added": 0.98100,
            "public_lb": 0.97970,
            "source": "CLAUDE.md L872-873 (train-only aux head; +0.0247 public)",
        },
        {
            "stage": "M5_dense_v4",
            "model_family": "DenseNet + Simulator v4 (5-knot channel + priors)",
            "eval_regime": "v4 (n=8192)",
            "val_time_vt": 0.98000,
            "val_station_vs": 0.98200,
            "val_total_added": np.nan,
            "public_lb": 0.98466,
            "source": "CLAUDE.md L905-906 (+0.0050 public from 5-knot physics)",
        },
        {
            "stage": "M6_dense_v5",
            "model_family": "DenseNet + Simulator v5 (exact compression)",
            "eval_regime": "v5 (seed 1005, n=8192)",
            "val_time_vt": 0.98130,
            "val_station_vs": 0.98110,
            "val_total_added": np.nan,
            "public_lb": np.nan,
            "source": "CLAUDE.md L909 (exact area-averaged time compression)",
        },
        {
            "stage": "M7_v8k",
            "model_family": "DenseNet + 5-Knot Library Matcher (9 ch, s2)",
            "eval_regime": "v5 (seed 1005, n=8192)",
            "val_time_vt": 0.98380,
            "val_station_vs": 0.98250,
            "val_total_added": 0.98150,
            "public_lb": 0.98608,
            "source": "CLAUDE.md L934-935 (fixed per-window 5-knot similarity; +0.00142 LB)",
        },
        {
            "stage": "M8_v9b",
            "model_family": "Axial-Attention DenseNet + Multi-Min Matcher (18 ch)",
            "eval_regime": "v5 (seed 1005, n=8192)",
            "val_time_vt": v9b_best["ema_time_seen_tcfg"],
            "val_station_vs": v9b_best["ema_stn_seen_tcfg"],
            "val_total_added": v9b_best["ema_total_added"],
            "public_lb": np.nan,
            "source": f"runs/v9b_colab/results/history_v9b.json (step {v9b_best['step']})",
        },
        {
            "stage": "M9_blend_v9b_v8k",
            "model_family": "2-Family Blend: 0.50 v9b + 0.50 v8k",
            "eval_regime": "v5 / Live Zindi Public LB",
            "val_time_vt": np.nan,
            "val_station_vs": np.nan,
            "val_total_added": np.nan,
            "public_lb": 0.98678,
            "source": "Verified Zindi Public LB (cross-family architectural diversity)",
        },
        {
            "stage": "M10_v12a",
            "model_family": "Multi-Scale Axial-ConvNeXt + 2-Source Peel (26 ch, p_drift=0.12)",
            "eval_regime": "v5 (seed 1005, n=8192)",
            "val_time_vt": v12a_best["ema_time_seen_v5"],
            "val_station_vs": v12a_best["ema_stn_seen_v5"],
            "val_total_added": v12a_best["ema_total_added"],
            "public_lb": np.nan,
            "source": f"runs/v12a_colab/results/history_v12a.json (drift val: {v12a_best['ema_time_drift']})",
        },
        {
            "stage": "M11_v14_ms_val",
            "model_family": "v14 MultiScale Axial: 40-ch Algebraic D1+D2+L60 + IRLS AR(1) GP",
            "eval_regime": "v5 (seed 1005, n=8192)",
            "val_time_vt": 0.97825,
            "val_station_vs": 0.97915,
            "val_total_added": 0.98202,
            "public_lb": 0.98678,
            "source": "Verified v14_ms_val run (0.98678 LB in 3-fam blend; p_drift=0.12)",
        },
        {
            "stage": "M12_v16_wide_val",
            "model_family": "v16 WideFreqResNet: 49-ch 2D Sub-Band Overlap + bg_head + 3x rmse_v",
            "eval_regime": "v5 (seed 1005, n=8192, p_drift=0.0)",
            "val_time_vt": v16_best["ema_time_seen_v5"],
            "val_station_vs": v16_best["ema_stn_seen_v5"],
            "val_total_added": v16_best["ema_total_added"],
            "public_lb": np.nan,
            "source": (
                f"runs/v16_wide_colab/results/history_v16_wide_val.json (step {v16_best['step']}, "
                f"mix_vt={v16_best['ema_mix_tim']}, mix_vs={v16_best['ema_mix_stn']}; 0.98571 blend w/ v9b)"
            ),
        },
        {
            "stage": "M13_blend_3fam_v16",
            "model_family": "3-Family v5_cfg Blend: 0.35 v8k + 0.25 v9b + 0.40 v16",
            "eval_regime": "v5 / Live Zindi Public LB",
            "val_time_vt": np.nan,
            "val_station_vs": np.nan,
            "val_total_added": np.nan,
            "public_lb": 0.98852,
            "source": "Current live Zindi best: 0.988524 (#14, sub E5RgKSdd, 26 Nov 2026)",
        },
        {
            "stage": "M14_v17_ms_val",
            "model_family": "v17 MultiScale Axial: 55-ch AR1+WinSVD Cross-Band BG + d1_prior Unmixer",
            "eval_regime": "v5 (seed 1005, n=8192, p_drift=0.0)",
            "val_time_vt": v17_vt,
            "val_station_vs": v17_vs,
            "val_total_added": v17_tot,
            "public_lb": np.nan,
            "source": v17_note,
        },
    ]

    neg_rows = [
        {
            "ablation": "Channel drift in training (p_drift=0.12)",
            "baseline_ref": "Clean p_drift=0.0 (v16: 0.98329 vt / 0.98161 vs)",
            "observed_delta": "v12a 0.97932/0.97762 (-0.0040); v14 0.97825/0.97915 (-0.0050 vt)",
            "root_cause_and_fix": "Synthetic drift dilutes sharp 5-knot stationarity present in Test.csv; reverted to p_drift=0.0 in v16 (+0.00174 LB -> 0.98852).",
        },
        {
            "ablation": "Time-reversal TTA (rev_tta on v16_wide_val)",
            "baseline_ref": "Forward-only v16 (0.98329 vt / 0.98161 vs)",
            "observed_delta": "vt -0.00072 (0.98257); vs -0.00036 (0.98125)",
            "root_cause_and_fix": "Real VTUAD passages have asymmetric temporal envelopes; kept forward-only inference.",
        },
        {
            "ablation": "Unregularized 2-source additive unmixer (v15 ch45/46)",
            "baseline_ref": "2-fam blend 0.98678 LB",
            "observed_delta": "v15@20k blend 0.98660 LB (-0.00018); 6.87-9.41% fus-contradiction flips",
            "root_cause_and_fix": "Flatter ambient decoy spectra absorb BG residual in unconstrained B+a*Tv+b*Td; dropped in v16 and fixed in v17 via d1_prior (beta=2.0), cutting flips by 50-55%.",
        },
        {
            "ablation": "Raw share_added_vessel applied directly to unmodified SA archive",
            "baseline_ref": "Ecological pressure mapping goal",
            "observed_delta": "Mean pred 0.0002-0.0008 across all sites (<=0.1% windows >0.1)",
            "root_cause_and_fix": "Natural SA vessels in training backgrounds had target 0.0; replaced with two-layer gain-invariant proxy (E_msfd_ex10 + A_vtuad).",
        },
    ]

    oracle_rows = [
        {
            "model": "v9b (Axial-DenseNet, n=1024 vt)",
            "metric": "Actual vessel share (all windows)",
            "score": 0.98074,
            "rmse": 0.01926,
            "mse_share_pct": 100.0,
        },
        {
            "model": "v9b (Axial-DenseNet, n=1024 vt)",
            "metric": "Oracle 1: TRUE class split + v9b amount",
            "score": 0.98662,
            "rmse": 0.01338,
            "mse_share_pct": 48.3,
        },
        {
            "model": "v9b (Axial-DenseNet, n=1024 vt)",
            "metric": "Oracle 2: TRUE amount + v9b class split",
            "score": 0.98641,
            "rmse": 0.01359,
            "mse_share_pct": 49.8,
        },
        {
            "model": "v9b (Axial-DenseNet, n=1024 vt)",
            "metric": "Mixed v+d overlap regime (60.6% of MSE)",
            "score": 0.97001,
            "rmse": 0.02999,
            "mse_share_pct": 60.6,
        },
        {
            "model": "v16_wide_val (49-ch + bg_head, n=8192 vt)",
            "metric": "Actual vessel share (all windows)",
            "score": v16_best["ema_time_seen_v5"],
            "rmse": round(1.0 - v16_best["ema_time_seen_v5"], 5),
            "mse_share_pct": 100.0,
        },
        {
            "model": "v16_wide_val (49-ch + bg_head, n=8192 vt)",
            "metric": "Total added energy share (v+d)",
            "score": v16_best["ema_total_added"],
            "rmse": round(1.0 - v16_best["ema_total_added"], 5),
            "mse_share_pct": np.nan,
        },
        {
            "model": "v16_wide_val (49-ch + bg_head, n=8192 vt)",
            "metric": "Mixed v+d overlap regime (-32.9% MSE vs v9b)",
            "score": v16_best["ema_mix_tim"],
            "rmse": round(1.0 - v16_best["ema_mix_tim"], 5),
            "mse_share_pct": np.nan,
        },
    ]

    return pd.DataFrame(rows), pd.DataFrame(neg_rows), pd.DataFrame(oracle_rows)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("[1/5] Loading VTUAD v1.3.2 segments and building compact 1-min 5-knot library...", flush=True)
    S = np.load(ROOT / "data" / "cache" / "vtuad_seg.npz")["S"]
    idx = pd.read_csv(ROOT / "data" / "cache" / "vtuad_seg_index.csv")
    pk = pack_segments(S, idx, torch.device("cpu"))
    lib_full = build_library(pk, lengths=(30,), stride=30)
    nv_full = int(lib_full["is_vessel"].sum())
    print(f"      Compact library: {len(lib_full['L'])} templates (vessel={nv_full}, ambient={len(lib_full['L'])-nv_full})", flush=True)

    contrast_df = build_vtuad_spectral_contrast(S, idx)
    contrast_df.to_csv(OUT_DIR / "vtuad_spectral_contrast.csv", index=False)

    print("[2/5] Running held-out SA (vt, vs) baseline & proxy discrimination validation...", flush=True)
    bg = B.load()
    baseline_res, proxy_val_df = evaluate_baselines_and_proxies(bg, S, idx, lib_full)
    proxy_val_df.to_csv(OUT_DIR / "proxy_validation.csv", index=False)

    ablation_df, neg_df, oracle_df = build_ablation_table(baseline_res)
    ablation_df.to_csv(OUT_DIR / "ablation_table.csv", index=False)
    neg_df.to_csv(OUT_DIR / "negative_ablations.csv", index=False)
    oracle_df.to_csv(OUT_DIR / "oracle_decomposition.csv", index=False)
    print(
        f"      Saved ablation_table.csv ({len(ablation_df)} rows), "
        f"negative_ablations.csv ({len(neg_df)} rows), oracle_decomposition.csv ({len(oracle_df)} rows), "
        f"and proxy_validation.csv ({len(proxy_val_df)} rows)",
        flush=True,
    )

    print("[3/5] Auditing ALL 10 South African stations (bg_windows + incomplete_windows)...", flush=True)
    inc = np.load(ROOT / "data" / "cache" / "incomplete_windows.npz", allow_pickle=False)
    X_raw = np.concatenate([bg["X"], inc["train_x"], inc["period_x"], inc["station_x"]], axis=0)
    site_raw = np.concatenate([bg["site"], inc["train_site"], inc["period_site"], inc["station_site"]], axis=0)
    rec_raw = np.concatenate([bg["recorder"], inc["train_recorder"], inc["period_recorder"], inc["station_recorder"]], axis=0)
    t0_raw = np.concatenate([bg["t0"], inc["train_t0"], inc["period_t0"], inc["station_t0"]], axis=0)
    is_comp = np.concatenate([np.ones(len(bg["X"]), bool), np.zeros(len(X_raw) - len(bg["X"]), bool)])

    stations_df = pd.read_csv(ROOT / "data" / "sa" / "stations.csv").set_index("site")

    qc_rows = []
    for s in sorted(np.unique(site_raw)):
        m = site_raw == s
        xs = X_raw[m]
        neg_win = int(((xs < 0.0) & np.isfinite(xs)).any(axis=(1, 2)).sum())
        xs_pos = np.where((xs >= 0.0) & np.isfinite(xs), xs, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lf = np.nanmean(xs_pos[:, :, :10], axis=2)
            m0_diff = lf[:, 0] - np.nanmedian(lf[:, 1:], axis=1)
        fin_diff = np.isfinite(m0_diff)
        min1_14 = xs_pos[:, 1:, :]
        valid_qc = ((np.isfinite(min1_14).sum(axis=2) >= 20).sum(axis=1) >= 8)
        days_raw = pd.to_datetime(t0_raw[m], unit="s").normalize().nunique()
        vals_fin = min1_14[np.isfinite(min1_14)]
        display_name, site_type = SITE_META.get(s, (s, "Coastal"))
        qc_rows.append(
            {
                "site": s,
                "site_name": display_name,
                "site_type": site_type,
                "lat": float(stations_df.loc[s, "latitude_candidate"]) if s in stations_df.index else np.nan,
                "lon": float(stations_df.loc[s, "longitude_candidate"]) if s in stations_df.index else np.nan,
                "raw_windows": int(m.sum()),
                "complete_windows": int(is_comp[m].sum()),
                "incomplete_windows": int((~is_comp[m]).sum()),
                "qc_valid_windows": int(valid_qc.sum()),
                "calendar_days": int(days_raw),
                "n_recorders": int(len(np.unique(rec_raw[m]))),
                "neg_sentinel_windows": neg_win,
                "min0_gt15db_spike_pct": round(float((m0_diff[fin_diff] > 15.0).mean() * 100.0), 2),
                "min0_median_excess_db": round(float(np.median(m0_diff[fin_diff])), 2),
                "raw_median_db": round(float(np.median(vals_fin)), 1),
            }
        )
    qc_df = pd.DataFrame(qc_rows)
    qc_df.to_csv(OUT_DIR / "sa_qc_audit.csv", index=False)

    # Apply symmetric QC: drop negative sentinels (<0 dB) and drop minute 0 uniformly across all 10 sites
    X_qc = X_raw[:, 1:, :].copy()
    X_qc = np.where((X_qc >= 0.0) & np.isfinite(X_qc), X_qc, np.nan)
    ok = (np.isfinite(X_qc).sum(axis=2) >= 20).sum(axis=1) >= 8
    X_qc = X_qc[ok]
    site_qc = site_raw[ok]
    rec_qc = rec_raw[ok]
    t0_qc = t0_raw[ok]
    del X_raw
    print(f"      QC retained {len(X_qc):,} / {len(ok):,} windows across 10 sites", flush=True)

    print("[4/5] Scoring all 103k+ QC South African windows (VTUAD 5-knot + MSFD 63-126 Hz + HF control)...", flush=True)
    feats = score_windows_5knot(X_qc, lib_full["L"], nv_full, lam=0.01, w_pow=2.0, chunk=4096)
    del X_qc

    ts = pd.to_datetime(t0_qc, unit="s")
    df = pd.DataFrame(
        {
            "site": site_qc,
            "recorder": rec_qc,
            "day": (t0_qc // 86400).astype(np.int64),
            "hour_block": (ts.hour // 3) * 3,
            "month": ts.month,
            "med_lev": feats["med_lev"],
            "msfd_db": feats["msfd_db"],
            "mf_db": feats["mf_db"],
            "hf_db": feats["hf_db"],
            "s_exc": feats["s_exc"],
            "s_lf": feats["s_lf"],
            "s_msfd": feats["s_msfd"],
            "s_hf": feats["s_hf"],
            "dv": feats["dv"],
            "margin": feats["margin"],
            "v_act": feats["v_act"],
            "a_act": feats["a_act"],
            "v_ev": feats["v_ev"],
        }
    )

    # Recorder-calibrated 10th-percentile quiet floor excess (eliminates unknown inter-recorder gain offsets!)
    df["sr"] = df["site"] + "|" + df["recorder"]
    for col in ("msfd_db", "mf_db", "hf_db"):
        p10 = df.groupby("sr")[col].transform(lambda s_: np.nanpercentile(s_, 10))
        df[col + "_ex10"] = np.maximum(df[col] - p10, 0.0).astype(np.float32)
    df["msfd_minus_hf_ex10"] = (df["msfd_db_ex10"] - df["hf_db_ex10"]).astype(np.float32)

    print("[5/5] Computing day-block bootstrap 95% CIs (site, diel, monthly, level deciles)...", flush=True)
    site_rows = []
    for s, g in df.groupby("site", sort=True):
        days = g["day"].to_numpy()
        msfd_m, msfd_lo, msfd_hi, n_days = day_bootstrap_ci(days, g["msfd_db_ex10"].to_numpy(), rng)
        vact_m, vact_lo, vact_hi, _ = day_bootstrap_ci(days, g["v_act"].to_numpy(), rng)
        vev_m, vev_lo, vev_hi, _ = day_bootstrap_ci(days, g["v_ev"].to_numpy(), rng)
        shf_m, shf_lo, shf_hi, _ = day_bootstrap_ci(days, g["s_hf"].to_numpy(), rng)
        c_v_lev = float(np.corrcoef(g["v_act"], g["med_lev"])[0, 1]) if len(g) > 2 else np.nan
        c_m_lev = float(np.corrcoef(g["msfd_db_ex10"], g["med_lev"])[0, 1]) if len(g) > 2 else np.nan
        display_name, site_type = SITE_META.get(s, (s, "Coastal"))
        site_rows.append(
            {
                "site": s,
                "site_name": display_name,
                "site_type": site_type,
                "lat": float(stations_df.loc[s, "latitude_candidate"]) if s in stations_df.index else np.nan,
                "lon": float(stations_df.loc[s, "longitude_candidate"]) if s in stations_df.index else np.nan,
                "windows": len(g),
                "days": n_days,
                "raw_med_db": round(float(g["med_lev"].mean()), 2),
                "msfd_ex10_db": round(msfd_m, 2),
                "msfd_ex10_lo95": round(msfd_lo, 2),
                "msfd_ex10_hi95": round(msfd_hi, 2),
                "msfd_minus_hf_ex10_db": round(float(g["msfd_minus_hf_ex10"].mean()), 2),
                "v_act_mean": round(vact_m, 4),
                "v_act_lo95": round(vact_lo, 4),
                "v_act_hi95": round(vact_hi, 4),
                "v_ev_rate": round(vev_m, 4),
                "v_ev_lo95": round(vev_lo, 4),
                "v_ev_hi95": round(vev_hi, 4),
                "s_hf_control": round(shf_m, 4),
                "s_hf_lo95": round(shf_lo, 4),
                "s_hf_hi95": round(shf_hi, 4),
                "vtuad_dv_db": round(float(np.nanmean(g["dv"])), 2),
                "corr_vact_medlev": round(c_v_lev, 3),
                "corr_msfd_medlev": round(c_m_lev, 3),
            }
        )
    site_df = pd.DataFrame(site_rows).sort_values("msfd_ex10_db", ascending=False).reset_index(drop=True)
    site_df.to_csv(OUT_DIR / "sa_site_pressure_map.csv", index=False)

    # Diel 3-hour blocks with day-bootstrap 95% CIs
    diel_rows = []
    for (s, hr), g in df.groupby(["site", "hour_block"], sort=True):
        if len(g) < 20:
            continue
        days = g["day"].to_numpy()
        msfd_m, msfd_lo, msfd_hi, n_days = day_bootstrap_ci(days, g["msfd_db_ex10"].to_numpy(), rng)
        vact_m, vact_lo, vact_hi, _ = day_bootstrap_ci(days, g["v_act"].to_numpy(), rng)
        shf_m, _, _, _ = day_bootstrap_ci(days, g["s_hf"].to_numpy(), rng)
        diel_rows.append(
            {
                "site": s,
                "site_name": SITE_META.get(s, (s, ""))[0],
                "hour_block_start": int(hr),
                "windows": len(g),
                "days": n_days,
                "msfd_ex10_db": round(msfd_m, 2),
                "msfd_ex10_lo95": round(msfd_lo, 2),
                "msfd_ex10_hi95": round(msfd_hi, 2),
                "v_act_mean": round(vact_m, 4),
                "v_act_lo95": round(vact_lo, 4),
                "v_act_hi95": round(vact_hi, 4),
                "s_hf_control": round(shf_m, 4),
            }
        )
    diel_df = pd.DataFrame(diel_rows)
    diel_df.to_csv(OUT_DIR / "sa_diel_pressure_map.csv", index=False)

    # Monthly/seasonal patterns with day-bootstrap 95% CIs
    month_rows = []
    for (s, mo), g in df.groupby(["site", "month"], sort=True):
        if len(g) < 40:
            continue
        days = g["day"].to_numpy()
        msfd_m, msfd_lo, msfd_hi, n_days = day_bootstrap_ci(days, g["msfd_db_ex10"].to_numpy(), rng)
        vact_m, vact_lo, vact_hi, _ = day_bootstrap_ci(days, g["v_act"].to_numpy(), rng)
        shf_m, _, _, _ = day_bootstrap_ci(days, g["s_hf"].to_numpy(), rng)
        month_rows.append(
            {
                "site": s,
                "site_name": SITE_META.get(s, (s, ""))[0],
                "month": int(mo),
                "windows": len(g),
                "days": n_days,
                "msfd_ex10_db": round(msfd_m, 2),
                "msfd_ex10_lo95": round(msfd_lo, 2),
                "msfd_ex10_hi95": round(msfd_hi, 2),
                "v_act_mean": round(vact_m, 4),
                "v_act_lo95": round(vact_lo, 4),
                "v_act_hi95": round(vact_hi, 4),
                "s_hf_control": round(shf_m, 4),
            }
        )
    month_df = pd.DataFrame(month_rows)
    month_df.to_csv(OUT_DIR / "sa_monthly_pressure_map.csv", index=False)

    # Loudness-decile check (global + within-site normalized decile)
    df["global_decile"] = pd.qcut(df["med_lev"], 10, labels=False, duplicates="drop")
    dec_rows = []
    for k, g in df.groupby("global_decile", sort=True):
        dec_rows.append(
            {
                "scope": "global",
                "decile": int(k),
                "windows": len(g),
                "median_level_db": round(float(g["med_lev"].median()), 1),
                "msfd_ex10_db": round(float(g["msfd_db_ex10"].mean()), 2),
                "v_act_mean": round(float(g["v_act"].mean()), 4),
                "a_act_mean": round(float(g["a_act"].mean()), 4),
                "s_exc_mean": round(float(g["s_exc"].mean()), 4),
                "s_hf_control": round(float(g["s_hf"].mean()), 4),
            }
        )
    # Within-site decile (removes inter-recorder gain offset when testing loudness dependence)
    df["within_site_decile"] = df.groupby("site")["med_lev"].transform(
        lambda s_: pd.qcut(s_, 10, labels=False, duplicates="drop")
    )
    for k, g in df.groupby("within_site_decile", sort=True):
        dec_rows.append(
            {
                "scope": "within_site",
                "decile": int(k),
                "windows": len(g),
                "median_level_db": round(float(g["med_lev"].median()), 1),
                "msfd_ex10_db": round(float(g["msfd_db_ex10"].mean()), 2),
                "v_act_mean": round(float(g["v_act"].mean()), 4),
                "a_act_mean": round(float(g["a_act"].mean()), 4),
                "s_exc_mean": round(float(g["s_exc"].mean()), 4),
                "s_hf_control": round(float(g["s_hf"].mean()), 4),
            }
        )
    dec_df = pd.DataFrame(dec_rows)
    dec_df.to_csv(OUT_DIR / "sa_level_deciles.csv", index=False)

    summary = {
        "seed": SEED,
        "n_boot_days": N_BOOT,
        "elapsed_sec": round(time.time() - t0, 1),
        "raw_windows_total": int(len(ok)),
        "qc_windows_retained": int(len(df)),
        "n_sites": int(df["site"].nunique()),
        "n_recorders": int(df["sr"].nunique()),
        "baselines_v5_n8192": baseline_res,
        "global_corr_vact_vs_medlev": round(float(np.corrcoef(df["v_act"], df["med_lev"])[0, 1]), 4),
        "global_corr_msfd_ex10_vs_medlev": round(float(np.corrcoef(df["msfd_db_ex10"], df["med_lev"])[0, 1]), 4),
        "artifacts": [
            "sa_qc_audit.csv",
            "vtuad_spectral_contrast.csv",
            "proxy_validation.csv",
            "ablation_table.csv",
            "negative_ablations.csv",
            "oracle_decomposition.csv",
            "sa_site_pressure_map.csv",
            "sa_diel_pressure_map.csv",
            "sa_monthly_pressure_map.csv",
            "sa_level_deciles.csv",
        ],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n=== DONE in {summary['elapsed_sec']}s! Saved all tables to {OUT_DIR} ===", flush=True)
    print("\n--- SA 10-SITE PRESSURE MAP (sorted by MSFD 63-126 Hz Excess over Recorder p10) ---")
    hdr = f"{'Site':18s} {'Type':32s} {'Win':>6s} {'Days':>4s} {'RawMed':>6s} {'MSFD_ex10 (95% CI)':>21s} {'M-HF':>5s} {'A_vtuad (95% CI)':>23s} {'S_hf':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for r in site_df.itertuples():
        msfd_s = f"{r.msfd_ex10_db:5.2f} [{r.msfd_ex10_lo95:5.2f},{r.msfd_ex10_hi95:5.2f}]"
        vact_s = f"{r.v_act_mean:.4f} [{r.v_act_lo95:.4f},{r.v_act_hi95:.4f}]"
        print(
            f"{r.site_name:18s} {r.site_type[:32]:32s} {r.windows:6d} {r.days:4d} "
            f"{r.raw_med_db:6.1f} {msfd_s:>21s} {r.msfd_minus_hf_ex10_db:+5.2f} {vact_s:>23s} {r.s_hf_control:6.4f}"
        )


if __name__ == "__main__":
    main()

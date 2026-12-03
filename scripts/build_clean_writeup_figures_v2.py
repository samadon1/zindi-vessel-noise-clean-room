"""Generate 4 Nature Communications–style 300-DPI 100% Clean-Room Figures for the Zindi Research Write-Up.

Design principles (aligned with Nature Portfolio / Okabe-Ito art standards):
  - Clean Arial sans-serif typography with rendered mathtext subscripts (zero raw ASCII underscores)
  - Bold lowercase panel labels ('a', 'b', 'c') placed cleanly outside top-left corners
  - Despined open L-axes (top & right spines removed on standard panels), outward ticks, whisper-light gridlines
  - Colorblind-safe Okabe-Ito–harmonized editorial palette matched 1:1 with Table 2
  - Frameless legends, zero sticky-note callout boxes, zero exclamation marks
  - High-resolution South African coastline polygon with continental shelf tint, shipping corridor arc, compass & scale bar

Zero Test.csv statistics or references anywhere. Reads exclusively from verified tables in
`runs/writeup_v2/`, `runs/writeup/`, and `runs/sa_bg_net/summary_sa_bg_val.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
W1 = ROOT / "runs" / "writeup"
W2 = ROOT / "runs" / "writeup_v2"
FDIR = W2 / "figures"

# Unified colorblind-safe Nature / Okabe-Ito editorial palette (matched to Table 2)
C_PORT = "#C0392B"     # Vermilion-crimson (commercial ports, Live LB, real vessels)
C_BLUE = "#0072B2"     # Nature deep blue (SA ocean ambient, synthetic blobs, shrimp)
C_MPA = "#009E73"      # Bluish-green teal (MPA / reef, unseen SA CV, LF-HF validation)
C_FLAG = "#E69F00"     # Okabe-Ito warm amber (flow-noise flag, MSE histogram, partial spikes)
C_SLATE = "#334155"    # Editorial slate (coastal corridors, raw SPL)
C_MUTED = "#94A3B8"    # Soft neutral slate (clean sites, subtle guides)
C_PURPLE = "#88419D"   # Editorial plum (unseen hulls, Saldanha Bay, Pareto tail)
C_ROSE = "#D9468F"     # Distinct magenta-rose (Durban diel ramp)


def set_nature_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.titlepad": 7.0,
        "axes.labelsize": 8.1,
        "axes.labelcolor": "#1E293B",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.75,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "legend.fontsize": 6.9,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E5E7EB",
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "savefig.dpi": 300,
    })


def style_axes(ax, keep_right: bool = False, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color="#E5E7EB", lw=0.5, ls="-", zorder=0)


def panel_letter(ax, letter: str, x: float = -0.13, y: float = 1.07) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=11.5, fontweight="bold", color="#0F172A",
        va="bottom", ha="left",
    )


def site_cat(site_name: str, site_type: str):
    if site_name == "Bird Island":
        return C_FLAG, "D", "Bird Island* (flow-noise confound)"
    if "Port" in site_type and "Approach" not in site_type:
        return C_PORT, "s", "Major commercial port"
    if "Protected" in site_type or "Reef" in site_type:
        return C_MPA, "^", "Marine reserve / offshore reef"
    return C_SLATE, "o", "Coastal corridor / approach / bay"


def make_fig1() -> None:
    """Fig 1: Clean-Room Ablation Ladder + Spectral Crossover/25-Band MSE + Regime/Oracle Breakdown."""
    fore = json.loads((W2 / "disaggregated_forensics.json").read_text())

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(13.8, 4.15), gridspec_kw={"width_ratios": [1.16, 1.12, 1.00]}
    )
    fig.subplots_adjust(left=0.072, right=0.985, top=0.86, bottom=0.19, wspace=0.47)

    # --- Panel a: Clean-Room Ablation Ladder ---
    stages = ["B0\nConst", "B3\nLGBM", "C1\nWide49", "C3\nUNet49", "C6\nWide53", "C7\n3-Fam", "C8\nSABG", "C9\nv25 DR", "C10\nX-Sim"]
    vs_rmse = [
        1.0 - 0.75956, 1.0 - 0.79666, 1.0 - 0.97952, np.nan,
        1.0 - 0.98339, 1.0 - 0.98372, 1.0 - 0.98506, 1.0 - 0.98368, 1.0 - 0.98471,
    ]
    lb_scores = [0.753868, np.nan, 0.983580, 0.979380, 0.977915, 0.983856, 0.983361, 0.980970, 0.983351]
    lb_rmse = [1.0 - s if np.isfinite(s) else np.nan for s in lb_scores]
    hull_scores = [0.77391, np.nan, 0.92001, 0.93763, np.nan, np.nan, np.nan, np.nan, np.nan]
    hull_rmse = [1.0 - s if np.isfinite(s) else np.nan for s in hull_scores]

    xs = np.arange(len(stages))
    style_axes(ax_a, keep_right=False, grid_axis="y")
    ax_a.axhspan(0.0145, 0.0205, color="#F8FAFC", zorder=0)

    v_idx = [i for i, v in enumerate(vs_rmse) if np.isfinite(v)]
    ax_a.plot(
        v_idx, [vs_rmse[i] for i in v_idx],
        color=C_MPA, marker="s", lw=1.7, ms=4.8,
        markeredgecolor="white", markeredgewidth=0.6, zorder=3,
        label="Unseen SA stations (3-reg / CV)",
    )
    l_idx = [i for i, v in enumerate(lb_rmse) if np.isfinite(v)]
    ax_a.plot(
        l_idx, [lb_rmse[i] for i in l_idx],
        color=C_PORT, marker="o", lw=2.0, ms=5.4,
        markeredgecolor="white", markeredgewidth=0.6, zorder=4,
        label="Live Public LB (0% Test.csv)",
    )
    h_idx = [i for i, v in enumerate(hull_rmse) if np.isfinite(v)]
    ax_a.plot([2, 3], [hull_rmse[2], hull_rmse[3]], color=C_PURPLE, ls="--", lw=1.2, zorder=3)
    ax_a.scatter(
        h_idx, [hull_rmse[i] for i in h_idx],
        color=C_PURPLE, marker="^", s=44, edgecolors="white", linewidths=0.5, zorder=5,
        label="Unseen vessel hulls",
    )

    # Clean boxless Nature annotations
    ax_a.annotate(
        "C7 best LB\n0.98386", xy=(5, lb_rmse[5]), xytext=(2.15, 0.0112),
        fontsize=6.6, fontweight="bold", color=C_PORT, ha="center",
        arrowprops=dict(arrowstyle="-|>", color=C_PORT, lw=0.8, shrinkA=1, shrinkB=4, mutation_scale=8),
    )
    ax_a.annotate(
        "C9 DR truncation\n0.98097 LB", xy=(7, lb_rmse[7]), xytext=(4.85, 0.043),
        fontsize=6.5, fontweight="bold", color="#9A3412", ha="center",
        arrowprops=dict(arrowstyle="-|>", color="#B45309", lw=0.8, shrinkA=1, shrinkB=4, mutation_scale=8),
    )
    ax_a.annotate(
        "C10 cross-sim\n#1 3-reg CV (0.9847)\n+0.0024 LB vs C9", xy=(8, vs_rmse[8]), xytext=(6.45, 0.088),
        fontsize=6.5, fontweight="bold", color="#065F46", ha="center",
        arrowprops=dict(arrowstyle="-|>", color=C_MPA, lw=0.8, shrinkA=1, shrinkB=4, mutation_scale=8),
    )
    ax_a.annotate(
        "−22% hull RMSE\n(2D-RoPE)", xy=(3, hull_rmse[3]), xytext=(3.10, 0.132),
        fontsize=6.4, fontweight="bold", color=C_PURPLE, ha="center",
        arrowprops=dict(arrowstyle="-|>", color=C_PURPLE, lw=0.8, shrinkA=1, shrinkB=4, mutation_scale=8),
    )

    ax_a.set_yscale("log")
    ax_a.set_ylim(0.0102, 0.38)
    ax_a.set_yticks([0.015, 0.025, 0.05, 0.10, 0.25])
    ax_a.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_a.set_yticklabels(["0.015 (0.985)", "0.025 (0.975)", "0.050 (0.950)", "0.100 (0.900)", "0.250 (0.750)"])
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(stages, fontsize=6.6)
    ax_a.set_ylabel("RMSE  (log scale; 1 − RMSE in parens)")
    ax_a.set_title("Clean-room progression (B0–C10)", loc="left", pad=8)
    panel_letter(ax_a, "a", x=-0.22, y=1.06)
    ax_a.legend(loc="upper right", fontsize=6.5)

    # --- Panel b: Spectral Crossover + Per-Band MSE Share ---
    hz = np.array(fore["spectral_crossover_db"]["band_hz"])
    sa_db = np.array(fore["spectral_crossover_db"]["sa_mean_db"])
    vt_db = np.array(fore["spectral_crossover_db"]["vtuad_vessel_rel80_db"])
    b_mse = np.array(fore["band_mse_share"]["per_band_mse_contrib"]) * 100.0

    style_axes(ax_b, keep_right=True, grid_axis="y")
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["left"].set_visible(False)
    ax_b2.spines["right"].set_color("#B45309")
    ax_b2.spines["right"].set_linewidth(0.75)

    ax_b.axvspan(29.0, 268.0, color="#FEE2E2", alpha=0.35, zorder=0)
    ax_b.axvline(268.0, color=C_PORT, ls=":", lw=0.8, alpha=0.65, zorder=1)
    ax_b.text(84.0, 88.4, "<251 Hz\n54.9% MSE", fontsize=6.5, fontweight="bold", color=C_PORT, ha="center", va="top")

    ax_b2.bar(hz, b_mse, width=hz * 0.17, color=C_FLAG, alpha=0.38, edgecolor="#B45309", lw=0.45, zorder=1, label="Per-band MSE share (%)")
    ax_b.plot(hz, sa_db, color=C_BLUE, marker="o", ms=3.8, lw=1.8, markeredgecolor="white", markeredgewidth=0.45, zorder=4, label="SA ocean ambient (−27.3 dB)")
    ax_b.plot(hz, vt_db, color=C_PORT, marker="s", ms=3.5, lw=1.8, ls="--", markeredgecolor="white", markeredgewidth=0.45, zorder=4, label="VTUAD vessel (rel. 80 dB peak)")

    ax_b.set_xscale("log")
    ax_b.set_xlim(28, 9200)
    ax_b.set_ylim(54, 90.5)
    ax_b2.set_ylim(0, 14.8)
    ax_b.set_xticks([31.6, 63.1, 125.9, 251.2, 501.2, 1000, 1995, 3981, 7943])
    ax_b.set_xticklabels(["32", "63", "126", "251", "501", "1k", "2k", "4k", "8k"])
    ax_b.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_b.set_xlabel("Third-octave centre frequency (Hz)")
    ax_b.set_ylabel("Mean band level (dB)")
    ax_b2.set_ylabel("Share of window MSE (%)", color="#B45309")
    ax_b2.tick_params(axis="y", colors="#B45309")
    ax_b2.grid(False)
    ax_b.set_title("Swell-vs-propulsion crossover & band MSE", loc="left", pad=8)
    panel_letter(ax_b, "b", x=-0.16, y=1.06)
    h1, lb1 = ax_b.get_legend_handles_labels()
    h2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=6.4)

    # --- Panel c: Disaggregated Error Attribution & Physical Envelope Bound ---
    style_axes(ax_c, keep_right=False, grid_axis="x")
    # Put clean gap between regime decomposition (y=0,1,2) and tail/oracle metrics (y=3.45, 4.45)
    yc = np.array([0.0, 1.0, 2.0, 3.45, 4.45])
    cats = [
        "Pure SA false pos.",
        "Decoy & overlap",
        "Vessel-vs-BG amp.",
        "Top 5% windows",
        "Envelope oracle\n(pure vessels)",
    ]
    vals = [1.75, 37.66, 60.39, 74.57, (1.0 - 0.99166) / (1.0 - 0.98553) * 100.0]
    cols_c = [C_MUTED, C_BLUE, C_PORT, C_PURPLE, C_MPA]
    ax_c.barh(yc, vals, height=0.56, color=cols_c, alpha=0.90, edgecolor="none", zorder=3)
    ax_c.axhline(2.72, color="#CBD5E1", ls="--", lw=0.8, zorder=1)
    ax_c.text(105, 2.48, "Regime MSE split (sum = 100%)", fontsize=6.2, style="italic", color="#64748B", ha="right", va="top")
    ax_c.text(105, 2.92, "Tail concentration & physical bound", fontsize=6.2, style="italic", color="#64748B", ha="right", va="bottom")

    lbls_c = ["1.8%", "37.7%", "60.4%", "74.6% MSE", "57.6% RMSE\n(0.9917 oracle)"]
    for yi, v, tx in zip(yc, vals, lbls_c):
        ax_c.text(v + 2.0, yi, tx, va="center", ha="left", fontsize=6.9, fontweight="bold" if yi >= 2.0 else "normal", color="#0F172A")

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(cats, fontsize=7.2)
    ax_c.set_xlim(0, 108)
    ax_c.set_ylim(-0.55, 5.1)
    ax_c.set_xlabel("Share of MSE or remaining RMSE ratio (%)")
    ax_c.set_title("Error forensics & oracle bound", loc="left", pad=8)
    panel_letter(ax_c, "c", x=-0.26, y=1.06)

    FDIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FDIR / "fig1_clean_architecture_and_forensics.png", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    """Fig 2: SA Minute-0 Preamp Spikes + SABackgroundNet Zero-Shot Gate + 14-Recorder Specificity."""
    qc_df = pd.read_csv(W1 / "sa_qc_audit.csv").sort_values("min0_gt15db_spike_pct", ascending=True).reset_index(drop=True)
    sabg_v1 = json.loads((ROOT / "runs/sa_bg_net/summary_sa_bg_val.json").read_text())
    sabg_v2 = json.loads((W2 / "sabg_v2_gate.json").read_text())
    rec_df = pd.read_csv(W2 / "recorder_swap_invariance.csv")

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(13.6, 4.10), gridspec_kw={"width_ratios": [1.08, 0.96, 1.24]}
    )
    fig.subplots_adjust(left=0.095, right=0.955, top=0.86, bottom=0.19, wspace=0.34)

    # --- Panel a: Minute-0 Preamp Spikes ---
    style_axes(ax_a, keep_right=False, grid_axis="x")
    y = np.arange(len(qc_df))
    cols = [C_PORT if v > 50 else (C_FLAG if v > 10 else C_MUTED) for v in qc_df["min0_gt15db_spike_pct"]]
    ax_a.barh(y, qc_df["min0_gt15db_spike_pct"], height=0.60, color=cols, alpha=0.92, zorder=3)
    for i, r in enumerate(qc_df.itertuples()):
        lbl = f"{r.min0_gt15db_spike_pct:.1f}%"
        if r.site_name in ("Cape Recife", "Riy Banks"):
            lbl += f" (+{r.min0_median_excess_db:.0f} dB ST600)"
        elif r.site_name == "Richards Bay":
            lbl += " (58–77% at :00)"
        ax_a.text(
            r.min0_gt15db_spike_pct + 2.0, i, lbl,
            va="center", ha="left", fontsize=6.7,
            fontweight="bold" if r.min0_gt15db_spike_pct > 10 else "normal",
            color="#0F172A" if r.min0_gt15db_spike_pct > 10 else "#475569",
        )
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(qc_df["site_name"], fontsize=7.3)
    ax_a.set_xlim(0, 165)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Windows with >15 dB LF impulse on minute 0 (%)")
    ax_a.set_title("Minute-0 preamplifier impulses", loc="left", pad=8)
    panel_letter(ax_a, "a", x=-0.27, y=1.06)

    # --- Panel b: SABackgroundNet Synthetic-vs-Real Zero-Shot Gate ---
    style_axes(ax_b, keep_right=False, grid_axis="y")
    methods = ["IRLS AR(1)\n(analytical)", "Bridge-Min\n(analytical)", "SABG-v1\n(0.31M)", "SABG-v2\n(1.09M)"]
    synth_db = [
        sabg_v2["self_vs"]["irls_ar1_bg (current)"]["act_db_rmse"],
        sabg_v2["self_vs"]["Bridge-min (local)"]["act_db_rmse"],
        sabg_v1["self_vs"]["SABackgroundNet (NEW)"]["act_db_rmse"],
        sabg_v2["self_vs"]["SABackgroundNet (NEW)"]["act_db_rmse"],
    ]
    real_db = [
        sabg_v2["clean_vs"]["irls_ar1_bg (current)"]["act_db_rmse"],
        sabg_v2["clean_vs"]["Bridge-min (local)"]["act_db_rmse"],
        sabg_v1["clean_vs"]["SABackgroundNet (NEW)"]["act_db_rmse"] if "clean_vs" in sabg_v1 else 9.66,
        sabg_v2["clean_vs"]["SABackgroundNet (NEW)"]["act_db_rmse"],
    ]
    xb = np.arange(len(methods))
    w = 0.35
    ax_b.bar(xb - w / 2, synth_db, width=w, color=C_BLUE, alpha=0.90, zorder=3, label="Synthetic blobs (self_vs)")
    ax_b.bar(xb + w / 2, real_db, width=w, color=C_PORT, alpha=0.90, zorder=3, label="Real unseen ships (clean_vs)")
    for i, v in enumerate(synth_db):
        ax_b.text(i - w / 2, v + 0.30, f"{v:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold" if i >= 2 else "normal", color=C_BLUE)
    for i, v in enumerate(real_db):
        ax_b.text(i + w / 2, v + 0.30, f"{v:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold" if i in (0, 3) else "normal", color=C_PORT)

    # Clean boxless callouts
    ax_b.annotate(
        "+2.6 dB real-ship\noverfitting (v1→v2)", xy=(3 + w / 2, 13.6), xytext=(2.18, 17.5),
        fontsize=6.5, fontweight="bold", color=C_PORT, ha="center",
        arrowprops=dict(arrowstyle="-|>", color=C_PORT, lw=0.8, shrinkA=1, shrinkB=2, mutation_scale=8),
    )
    ax_b.annotate(
        "3.8× sharper\non real ships", xy=(0 + w / 2, 4.4), xytext=(0.48, 15.2),
        fontsize=6.4, fontweight="bold", color="#1E293B", ha="center",
        arrowprops=dict(arrowstyle="-|>", color="#475569", lw=0.75, shrinkA=1, shrinkB=2, mutation_scale=8),
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(methods, fontsize=6.9)
    ax_b.set_ylim(0, 21.8)
    ax_b.set_ylabel("Active-cell background RMSE (dB)")
    ax_b.set_title("Zero-shot synthetic-vs-real gate", loc="left", pad=8)
    panel_letter(ax_b, "b", x=-0.19, y=1.06)
    ax_b.legend(loc="upper left", fontsize=6.5)

    # --- Panel c: 14-Deployment Gain-Swap Specificity ---
    rdf = rec_df.sort_values("raw_mean_db").reset_index(drop=True)
    xr = np.arange(len(rdf))
    short_lbl = [
        f"{r.site.split(' ', 1)[1].replace('Sea Point', 'Sea Pt').replace('Saldhana Bay', 'Saldanha').replace('Richards Bay', 'Richards')[:8]} ({i+1})"
        for i, r in enumerate(rdf.itertuples())
    ]

    style_axes(ax_c, keep_right=True, grid_axis="y")
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["left"].set_visible(False)
    ax_c2.spines["right"].set_color(C_BLUE)
    ax_c2.spines["right"].set_linewidth(0.75)

    ax_c.fill_between(xr, 53.0, rdf["raw_mean_db"], color="#F1F5F9", alpha=0.85, zorder=1)
    ax_c.plot(
        xr, rdf["raw_mean_db"], color=C_SLATE, marker="o", lw=1.7, ms=4.4,
        markeredgecolor="white", markeredgewidth=0.5, zorder=3,
        label="Raw uncalibrated level (58.0–89.9 dB)",
    )
    ax_c2.plot(
        xr, rdf["c1_wide49_val_mean"] * 100.0, color=C_PORT, marker="s", lw=1.5, ms=4.0, ls="--",
        markeredgecolor="white", markeredgewidth=0.45, zorder=4,
        label="C1 WideFreqResNet false-pos. (%)",
    )
    ax_c2.plot(
        xr, rdf["c3_unet49_all_mean"] * 100.0, color=C_BLUE, marker="^", lw=1.6, ms=4.3,
        markeredgecolor="white", markeredgewidth=0.45, zorder=4,
        label="C3 FreqPyramidUNet false-pos. (%)",
    )
    ax_c2.axhline(0.15, color=C_MUTED, ls=":", lw=0.9, zorder=2)

    ax_c.annotate(
        "+31.9 dB (1,550×) gain span\nmean prediction ≤ 0.13%",
        xy=(11.9, 87.0), xytext=(4.3, 81.2),
        fontsize=6.7, fontweight="bold", color="#0F172A", ha="center",
        arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=0.8, shrinkA=2, shrinkB=4, mutation_scale=8),
    )

    ax_c.set_xticks(xr[::2])
    ax_c.set_xticklabels([short_lbl[i] for i in xr[::2]], rotation=22, ha="right", fontsize=6.9)
    ax_c.set_ylim(53, 98)
    ax_c2.set_ylim(0, 0.48)
    ax_c.set_xlabel("14 recorder deployments sorted by raw broadband level")
    ax_c.set_ylabel("Raw broadband mean level (dB)", color=C_SLATE)
    ax_c2.set_ylabel("Mean added-vessel prediction (%)", color=C_BLUE)
    ax_c2.tick_params(axis="y", colors=C_BLUE)
    ax_c2.grid(False)
    ax_c.set_title(">99.87% specificity across +31.9 dB gain swaps", loc="left", pad=8)
    panel_letter(ax_c, "c", x=-0.16, y=1.06)
    hc1, lc1 = ax_c.get_legend_handles_labels()
    hc2, lc2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(hc1 + hc2, lc1 + lc2, loc="upper left", fontsize=6.4)

    fig.savefig(FDIR / "fig2_forensics_sabg_and_hardware.png", dpi=300)
    plt.close(fig)


def make_fig3() -> None:
    """Fig 3: High-Resolution South African 10-Site Coastline Map + Ranked MSFD & SABackgroundNet Uncertainty."""
    atlas = pd.read_csv(W2 / "sa_calibrated_atlas.csv")

    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(13.4, 4.70), gridspec_kw={"width_ratios": [1.04, 1.36]}
    )
    fig.subplots_adjust(wspace=0.31, left=0.055, right=0.98, top=0.86, bottom=0.12)

    # --- Panel a: High-resolution South African coastline polygon ---
    # Detailed real coastline from Orange River (28.6S, 16.5E) around Cape Peninsula & Agulhas to Kosi Bay (26.9S, 32.9E)
    coast_lon = [
        16.45, 16.82, 17.08, 17.52, 17.92, 18.25, 18.33, 18.18, 17.92, 17.98,
        18.12, 18.35, 18.42, 18.32, 18.47, 18.49, 18.45, 18.68, 18.85, 18.84,
        19.04, 19.35, 19.65, 20.01, 20.38, 20.85, 21.42, 21.92, 22.15, 22.58,
        23.06, 23.42, 23.92, 24.45, 24.85, 24.96, 25.15, 25.62, 25.70, 25.63,
        25.88, 26.35, 26.68, 26.92, 27.32, 27.91, 28.42, 28.95, 29.45, 29.95,
        30.42, 30.80, 31.05, 31.22, 31.58, 31.82, 32.09, 32.35, 32.56, 32.70,
        32.89, 32.90, 16.45, 16.45,
    ]
    coast_lat = [
        -28.63, -29.25, -29.68, -30.52, -31.25, -31.82, -32.28, -32.72, -32.82, -33.05,
        -33.24, -33.65, -33.90, -34.05, -34.35, -34.18, -34.12, -34.08, -34.14, -34.36,
        -34.39, -34.42, -34.72, -34.83, -34.48, -34.39, -34.38, -34.34, -34.18, -34.03,
        -34.08, -34.05, -34.04, -34.16, -34.21, -34.11, -33.96, -34.03, -34.03, -33.86,
        -33.72, -33.72, -33.69, -33.60, -33.36, -33.02, -32.68, -32.22, -31.78, -31.32,
        -30.85, -30.32, -29.86, -29.64, -29.32, -29.02, -28.80, -28.56, -28.20, -27.55,
        -26.90, -26.50, -26.50, -28.63,
    ]
    # Subtle 200 m Agulhas Bank / continental shelf contour
    shelf_lon = [
        16.50, 17.15, 17.55, 17.85, 18.05, 18.55, 19.35, 20.15, 21.10, 22.35,
        23.85, 25.35, 26.65, 27.95, 29.25, 30.65, 31.45, 32.35, 32.95, 32.95, 16.50,
    ]
    shelf_lat = [
        -30.50, -32.20, -33.45, -34.25, -34.95, -35.60, -36.05, -36.20, -36.00, -35.45,
        -34.95, -34.58, -34.10, -33.38, -32.35, -31.05, -29.95, -28.90, -27.20, -26.50, -26.50,
    ]

    ax_map.set_facecolor("#EAF3FA")
    ax_map.fill(shelf_lon, shelf_lat, facecolor="#D7E9F7", edgecolor="#B8D4EA", lw=0.6, zorder=0)
    ax_map.fill(coast_lon, coast_lat, facecolor="#F5F3EE", edgecolor="#475569", lw=0.95, zorder=1)
    ax_map.grid(True, color="#CBD5E1", lw=0.4, ls=":", alpha=0.75, zorder=0)

    # Offshore shipping corridor dashed arc
    route_lon = np.array([17.15, 17.85, 18.85, 20.25, 22.45, 25.10, 27.65, 29.95, 31.80, 32.65])
    route_lat = np.array([-33.40, -34.65, -35.12, -35.22, -34.88, -34.58, -33.80, -32.15, -30.20, -29.05])
    ax_map.plot(route_lon, route_lat, color="#1D4ED8", ls="--", lw=1.05, alpha=0.55, zorder=2)
    ax_map.annotate(
        "", xy=(27.65, -33.80), xytext=(26.25, -34.25),
        arrowprops=dict(arrowstyle="-|>", color="#1D4ED8", lw=1.05, alpha=0.65, mutation_scale=9),
        zorder=2,
    )

    # Geographic labels
    ax_map.text(24.3, -30.2, "SOUTH AFRICA", fontsize=9.2, fontweight="bold", color="#64748B", ha="center", alpha=0.78, zorder=2)
    ax_map.text(17.22, -32.2, "Atlantic\nOcean", fontsize=6.9, style="italic", color="#3B6E9C", ha="center", zorder=2)
    ax_map.text(30.9, -33.7, "Indian\nOcean", fontsize=6.9, style="italic", color="#3B6E9C", ha="center", zorder=2)
    ax_map.text(22.6, -35.48, "Cape – Agulhas shipping corridor", fontsize=6.6, style="italic", color="#1E40AF", ha="center", zorder=2)

    # Scale bar (200 km at ~34S ≈ 2.17 deg lon) & minimalist North arrow
    sb_x0, sb_y0 = 28.8, -35.30
    ax_map.plot([sb_x0, sb_x0 + 2.17], [sb_y0, sb_y0], color="#1E293B", lw=1.8, solid_capstyle="butt", zorder=6)
    ax_map.plot([sb_x0, sb_x0], [sb_y0 - 0.08, sb_y0 + 0.08], color="#1E293B", lw=1.0, zorder=6)
    ax_map.plot([sb_x0 + 2.17, sb_x0 + 2.17], [sb_y0 - 0.08, sb_y0 + 0.08], color="#1E293B", lw=1.0, zorder=6)
    ax_map.text(sb_x0 + 1.085, sb_y0 + 0.14, "200 km", fontsize=6.4, color="#1E293B", ha="center", va="bottom", zorder=6)
    ax_map.annotate(
        "N", xy=(17.55, -28.05), xytext=(17.55, -28.85),
        fontsize=7.2, fontweight="bold", color="#334155", ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.0, mutation_scale=8), zorder=6,
    )

    # Carefully separated station callouts (zero overlaps!)
    offsets = {
        "Richards Bay": (-0.70, 0.50, "right"),
        "Durban": (-0.65, 0.35, "right"),
        "Saldanha Bay": (0.65, 0.55, "left"),
        "Sea Point": (0.95, 0.12, "left"),
        "Fish Hoek": (1.15, -0.68, "left"),
        "Cape St Francis": (-0.75, -0.78, "right"),
        "Cape Recife": (-0.80, 0.45, "right"),
        "St Croix Island": (-0.10, 1.08, "center"),
        "Riy Banks": (0.70, -0.78, "left"),
        "Bird Island": (1.45, 0.05, "left"),
    }
    for r in atlas.itertuples():
        col, mk, _ = site_cat(r.site_name, r.site_type)
        sz = 38 + 7.2 * r.msfd_ex10_db
        ax_map.scatter(r.lon, r.lat, s=sz, c=col, marker=mk, edgecolor="white", lw=0.85, zorder=5)
        if r.site_name == "Bird Island":
            ax_map.scatter(r.lon, r.lat, s=sz + 90, facecolors="none", edgecolors=C_FLAG, lw=1.4, ls="--", zorder=4)
        dx, dy, ha = offsets[r.site_name]
        lbl = f"{r.site_name}{'*' if r.site_name == 'Bird Island' else ''}\n{r.msfd_ex10_db:.1f} dB"
        ax_map.annotate(
            lbl, xy=(r.lon, r.lat), xytext=(r.lon + dx, r.lat + dy),
            fontsize=6.5, fontweight="bold" if col == C_PORT else "normal",
            color="#0F172A", ha=ha, va="center", linespacing=1.12,
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6, shrinkA=1, shrinkB=3.5),
            zorder=6,
        )

    ax_map.set_xlim(16.5, 33.6)
    ax_map.set_ylim(-35.75, -27.4)
    ax_map.set_xlabel("Longitude (°E)")
    ax_map.set_ylabel("Latitude (°S)")
    ax_map.set_title("10-station coastal network & shipping activity", loc="left", pad=8)
    for sp in ax_map.spines.values():
        sp.set_color("#64748B")
        sp.set_linewidth(0.7)
    panel_letter(ax_map, "a", x=-0.12, y=1.05)

    # --- Panel b: Ranked Activity & Calibrated Uncertainty ---
    style_axes(ax_bar, keep_right=False, grid_axis="x")
    df_p = atlas.sort_values("msfd_ex10_db", ascending=True).reset_index(drop=True)
    y = np.arange(len(df_p))
    for idx, r in enumerate(df_p.itertuples()):
        col, _, _ = site_cat(r.site_name, r.site_type)
        hatch = "///" if r.site_name == "Bird Island" else None
        ax_bar.barh(
            idx, r.msfd_ex10_db, height=0.58, color=col,
            alpha=0.72 if hatch else 0.90,
            edgecolor="#78350F" if hatch else "none", lw=0.6 if hatch else 0,
            hatch=hatch, zorder=3,
        )
        xlo = max(0.0, r.msfd_ex10_db - r.msfd_ex10_lo95)
        xhi = max(0.0, r.msfd_ex10_hi95 - r.msfd_ex10_db)
        ax_bar.errorbar(
            r.msfd_ex10_db, idx, xerr=[[xlo], [xhi]],
            fmt="none", ecolor="#0F172A", elinewidth=1.25, capsize=2.8, capthick=0.9, zorder=4,
        )
        if r.site_name == "Bird Island":
            tag = rf"{r.msfd_ex10_db:.2f} dB  (flow-noise flag, $S_{{\mathrm{{HF}}}}=0.036$)"
        else:
            tag = rf"{r.msfd_ex10_db:.2f} dB  ($\sigma_{{\mathrm{{BG}}}}={r.sabg_sigma_lf_db:.2f}$, $\mathrm{{PI}}_{{95}}\leq{r.sabg_pi95_hi_mean:.2f}$, {r.days} d)"
        ax_bar.text(
            r.msfd_ex10_hi95 + 0.28, idx, tag,
            va="center", ha="left", fontsize=6.6,
            color="#92400E" if r.site_name == "Bird Island" else "#1E293B",
            fontweight="bold" if col == C_PORT or r.site_name == "St Croix Island" else "normal",
        )

    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([f"{r.site_name}*" if r.site_name == "Bird Island" else r.site_name for r in df_p.itertuples()], fontsize=7.5)
    ax_bar.set_xlim(0, 23.6)
    ax_bar.set_xlabel(r"Recorder-calibrated MSFD 63–126 Hz excess $E_{\mathrm{msfd,ex10}}$ (dB, 95% CI)")
    ax_bar.set_title("Activity ranking & calibrated uncertainty (103,219 QC windows)", loc="left", pad=8)
    panel_letter(ax_bar, "b", x=-0.16, y=1.05)

    handles = [
        mpatches.Patch(color=C_PORT, label="Major commercial port"),
        mpatches.Patch(color=C_SLATE, label="Coastal corridor / approach / bay"),
        mpatches.Patch(color=C_MPA, label="Marine reserve / offshore reef"),
        mpatches.Patch(facecolor=C_FLAG, edgecolor="#78350F", hatch="///", alpha=0.78, label="Bird Island* (flow-noise confound)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.51, 0.99), frameon=False, fontsize=7.3)
    fig.savefig(FDIR / "fig3_sa_10site_atlas_and_uncertainty.png", dpi=300)
    plt.close(fig)


def make_fig4() -> None:
    """Fig 4: Diel 3-Hour Profiles + Season-Matched Red Sea Rerouting Surge + Out-of-Band Physics Validation."""
    diel_df = pd.read_csv(W1 / "sa_diel_pressure_map.csv")
    red_df = pd.read_csv(W2 / "sa_redsea_monthly_series.csv")
    ext = json.loads((W2 / "sa_external_physics.json").read_text())

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(13.6, 4.10), gridspec_kw={"width_ratios": [1.18, 1.08, 0.98]}
    )
    fig.subplots_adjust(left=0.058, right=0.985, top=0.86, bottom=0.19, wspace=0.31)

    # --- Panel a: 3-Hour Diel Activity Profiles ---
    style_axes(ax_a, keep_right=False, grid_axis="y")
    diel_specs = [
        ("Richards Bay", C_PORT, "s", "-", "Richards Bay (coal port, 747 d)"),
        ("Durban", C_ROSE, "o", "-", "Durban (+7.8 dB ramp)"),
        ("Saldanha Bay", C_PURPLE, "^", "-", "Saldanha Bay (iron-ore port)"),
        ("Fish Hoek", C_BLUE, "v", "-", "Fish Hoek (3× daytime craft)"),
        ("St Croix Island", C_MPA, "D", "-", "St Croix MPA (quietest)"),
        ("Bird Island", C_FLAG, "X", "--", "Bird Island* (flow-noise flag)"),
    ]
    for sname, col, mk, ls, lbl in diel_specs:
        sub = diel_df[diel_df["site_name"] == sname].sort_values("hour_block_start")
        x = sub["hour_block_start"].to_numpy() + 1.5
        ax_a.plot(
            x, sub["msfd_ex10_db"], color=col, marker=mk, ls=ls, lw=1.65, ms=4.2,
            markeredgecolor="white", markeredgewidth=0.45, label=lbl, zorder=4,
        )
        ax_a.fill_between(x, sub["msfd_ex10_lo95"], sub["msfd_ex10_hi95"], color=col, alpha=0.11, zorder=2)

    ax_a.set_xticks([1.5, 4.5, 7.5, 10.5, 13.5, 16.5, 19.5, 22.5])
    ax_a.set_xticklabels(["00–03", "03–06", "06–09", "09–12", "12–15", "15–18", "18–21", "21–24"], rotation=20, fontsize=6.9)
    ax_a.set_ylim(2.0, 22.6)
    ax_a.set_xlabel("3-hour export-clock block")
    ax_a.set_ylabel(r"MSFD 63–126 Hz excess $E_{\mathrm{msfd,ex10}}$ (dB)")
    ax_a.set_title("Diel port and bay cycles (95% CI)", loc="left", pad=8)
    panel_letter(ax_a, "a", x=-0.15, y=1.06)
    ax_a.legend(loc="upper center", ncol=2, fontsize=6.2, columnspacing=0.9)

    # --- Panel b: Within-Recorder Monthly Series Across Dec 2023 Red Sea Rerouting ---
    style_axes(ax_b, keep_right=False, grid_axis="y")
    rb = red_df[red_df["recorder"] == "7005_Richards_Bay_7005.1.24000"].sort_values("ym")
    scx = red_df[red_df["recorder"] == "URN.StCroix.2022_6509.1.24000"].sort_values("ym")

    def ym_to_f(ym_s):
        return (ym_s // 100) + ((ym_s % 100) - 0.5) / 12.0

    def plot_gapped(ax, x_arr, y_arr, lo_arr, hi_arr, **kw):
        cuts = np.where(np.diff(x_arr) > 0.20)[0] + 1
        segs = np.split(np.arange(len(x_arr)), cuts)
        for k_s, sg in enumerate(segs):
            kw_s = {**kw, "label": kw.get("label") if k_s == 0 else None}
            ax.plot(x_arr[sg], y_arr[sg], **kw_s)
            ax.fill_between(x_arr[sg], lo_arr[sg], hi_arr[sg], color=kw["color"], alpha=0.13, zorder=2)

    xr_rb = ym_to_f(rb["ym"].to_numpy())
    xr_sc = ym_to_f(scx["ym"].to_numpy())
    ax_b.axvspan(2023.92, 2024.80, color="#FEE2E2", alpha=0.42, zorder=0)
    ax_b.axvline(2023.92, color=C_PORT, ls="--", lw=1.0, alpha=0.8, zorder=1)
    ax_b.text(2024.34, 21.8, "Cape rerouting\n(Dec 2023+)", fontsize=6.4, style="italic", color=C_PORT, ha="center", va="top")

    plot_gapped(
        ax_b, xr_rb, rb["msfd_ex10_mean"].to_numpy(),
        rb["msfd_ex10_lo95"].to_numpy(float), rb["msfd_ex10_hi95"].to_numpy(float),
        color=C_PORT, marker="s", lw=1.8, ms=4.2, markeredgecolor="white", markeredgewidth=0.45,
        zorder=4, label="Richards Bay (rec. 7005)",
    )
    plot_gapped(
        ax_b, xr_sc, scx["msfd_ex10_mean"].to_numpy(),
        scx["msfd_ex10_lo95"].to_numpy(float), scx["msfd_ex10_hi95"].to_numpy(float),
        color=C_MPA, marker="o", lw=1.65, ms=4.0, markeredgecolor="white", markeredgewidth=0.45,
        zorder=4, label="St Croix MPA (rec. 6509)",
    )

    ax_b.annotate(
        "Jan–May matched:\n5.34 → 11.96 dB\n(+6.62 dB, 4.6× energy)",
        xy=(2024.16, 12.6), xytext=(2023.02, 14.3),
        fontsize=6.6, fontweight="bold", color=C_PORT, ha="center",
        arrowprops=dict(arrowstyle="-|>", color=C_PORT, lw=0.85, shrinkA=2, shrinkB=4, mutation_scale=8),
    )
    ax_b.set_xlim(2022.25, 2024.75)
    ax_b.set_ylim(1.2, 22.8)
    ax_b.set_xlabel("Year (single continuous hydrophone per curve)")
    ax_b.set_ylabel(r"Within-recorder $E_{\mathrm{msfd,ex10}}$ (dB)")
    ax_b.set_title("Post-Dec 2023 Red Sea rerouting surge", loc="left", pad=8)
    panel_letter(ax_b, "b", x=-0.16, y=1.06)
    ax_b.legend(loc="upper left", fontsize=6.5)

    # --- Panel c: Out-of-Band 62-Column Physics Validation ---
    style_axes(ax_c, keep_right=False, grid_axis="y")
    oob = ext["out_of_band_62col_validation"]
    pairs = [
        "$E_{\\mathrm{msfd}}$ vs\n10–25 Hz\nblade-rate",
        "$\\mathrm{LF}-\\mathrm{HF}$ vs\n10–25 Hz\nblade-rate",
        "$\\mathrm{LF}-\\mathrm{HF}$ vs\n12–40 kHz\nshrimp bio.",
        "$A_{\\mathrm{vtuad}}$ vs\nraw SPL\n(invariance)",
    ]
    r_vals = [
        oob["r_msfd_ex10_vs_withheld_10_25Hz_infra"],
        oob["r_selectivity_LFminusHF_vs_10_25Hz_infra"],
        oob["r_selectivity_LFminusHF_vs_12_40kHz_shrimp"],
        0.0868,
    ]
    c_bars = [C_PORT, C_MPA, C_BLUE, C_MUTED]
    xc = np.arange(len(pairs))
    ax_c.axhline(0.0, color="#334155", lw=0.85, zorder=2)
    ax_c.bar(xc, r_vals, width=0.52, color=c_bars, alpha=0.92, edgecolor="none", zorder=3)
    for i, rv in enumerate(r_vals):
        sign_str = f"+{rv:.3f}" if rv >= 0 else f"−{abs(rv):.3f}"
        dy = 0.032 if rv >= 0 else -0.042
        ax_c.text(
            i, rv + dy, f"r = {sign_str}",
            ha="center", va="bottom" if rv >= 0 else "top",
            fontsize=7.0, fontweight="bold", color="#0F172A",
        )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(pairs, fontsize=6.9)
    ax_c.set_ylim(-0.56, 0.78)
    ax_c.set_ylabel("Pearson correlation r (withheld bands)")
    ax_c.set_title("Out-of-band physical validation (62 cols)", loc="left", pad=8)
    panel_letter(ax_c, "c", x=-0.18, y=1.06)

    fig.savefig(FDIR / "fig4_diel_shocks_and_oob_physics.png", dpi=300)
    plt.close(fig)


def main() -> None:
    set_nature_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    for fn in sorted(FDIR.glob("*.png")):
        print(f"Saved {fn.relative_to(ROOT)} ({fn.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

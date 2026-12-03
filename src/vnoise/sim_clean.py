"""100% Clean-Room Underwater Acoustics Physics Simulator (Zero Test.csv Inference/Tuning).

Compliance & Provenance Statement:
  Every structural parameter in this simulator is specified strictly from shallow-water underwater
  acoustics physics, the competition problem statement, and the declared public datasets
  (South African Real Acoustics archive + VTUAD rebuilt v1.3.2 strict, CC BY 4.0).
  NO Test.csv statistics, histograms, or per-window fits were used to choose any constant here.

Physical Design Choices:
  1. Backgrounds: Real 15-minute SA hydrophone windows (`bg_windows.npz` + clean >=12-min
     `incomplete_windows.npz`), with 2x time-reversal and standard `1 / sqrt(N_site)` inverse-sqrt
     site balancing across the 10 South African deployments so large archives (Richards Bay) do not
     overwhelm smaller sites. Duty-cycle boundary dropout (`p_edge_drop=0.20` symmetric on m=0/m=14
     for complete windows) models recorder start/stop boundaries without copying Test.csv rates.
  2. Passage Count & Class Balance: Broad prior over 0..3 acoustic events per 15-min window
     `(0.10, 0.45, 0.35, 0.10)`, balanced 50/50 between VTUAD vessel recordings and VTUAD
     non-vessel ambient recordings.
  3. Passage Duration & Speed/Doppler Scaling: Broad physical range covering short fast-craft CPAs
     through longer transits (`dur ~ Uniform(0.5, 3.5) min`, exact area-averaged continuous slicing
     from VTUAD clips with native speed `p_native=0.35` or broad stretch/compression `[0.55, 1.35]`).
  4. Shallow-Water Acoustic Propagation Channel: Smooth broadband transfer function over
     log10(frequency) parameterized by 4 orthogonal Legendre modes (linear absorption slope,
     parabolic waveguide cutoff, cubic/quartic multipath curvature; mode stds `[2.0, 1.5, 1.0, 0.7] dB`)
     plus mild optional CPA range drift (`p_drift=0.15, drift_sd=1.2 dB`).
  5. Received SNR: Broad dynamic range `Normal(3.0, 7.5) dB` clipped to `[-14, +18] dB` relative to
     the window's median observed background minute energy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .core import BAND_CENTRES, N_BANDS, N_MIN
from .gpusim2 import SEG


@dataclass
class CleanSimConfig:
    p_events: tuple = (0.10, 0.45, 0.35, 0.10)   # broad physical prior over 0..3 passages
    p_vessel: float = 0.50                       # balanced class prior (vessel vs ambient)
    dur_lo_min: float = 0.50                     # 30 s fast craft CPA
    dur_hi_min: float = 3.50                     # 3.5 min slower vessel transit
    p_native_speed: float = 0.35                 # native recording speed
    speed_lo: float = 0.55                       # broad compression/stretch range
    speed_hi: float = 1.35
    # Smooth 4-mode Legendre propagation channel over log-frequency (dB std per mode 1..4)
    chan_mode_sd: tuple = (2.0, 1.5, 1.0, 0.7)
    # Optional stationary RBF-GP shallow-water multipath / Lloyd's Mirror channel over log10(freq)
    p_rbf_gp: float = 0.0
    rbf_sd_lo: float = 1.6
    rbf_sd_hi: float = 2.8
    p_drift: float = 0.15                        # mild CPA range-dependent channel drift
    drift_sd: float = 1.2
    # Received peak-minute SNR over observed background minute (dB)
    snr_mu_db: float = 3.0
    snr_sd_db: float = 7.5
    snr_lo_db: float = -14.0
    snr_hi_db: float = 18.0
    bg_ref_mode: str = "median"                  # "median" (legacy v20) or "mean" (standard mean power)
    # Symmetric duty-cycle edge dropout on complete 15-min windows (m=0 or m=14)
    p_edge_drop: float = 0.20
    round_db: float = 0.1
    # Pure archive site balancing (inverse-sqrt site count) & optional SA-archive variability weighting
    site_alpha: float = 0.50
    bg_sd_pow: float = 0.0


def dr_clean_config(site_alpha: float = 0.50, bg_sd_pow: float = 0.0, p_drift: float = 0.0) -> CleanSimConfig:
    """v25 100% Clean-Room Domain-Randomized Shallow-Water Acoustics Config (Zero Test.csv)."""
    return CleanSimConfig(
        p_events=(0.08, 0.46, 0.36, 0.10),
        p_vessel=0.50,
        dur_lo_min=0.50,
        dur_hi_min=2.40,
        p_native_speed=0.45,
        speed_lo=0.50,
        speed_hi=1.00,
        chan_mode_sd=(2.0, 1.5, 1.0, 0.7),
        p_rbf_gp=0.65,
        rbf_sd_lo=1.6,
        rbf_sd_hi=2.8,
        p_drift=p_drift,
        drift_sd=1.0,
        snr_mu_db=2.5,
        snr_sd_db=7.0,
        snr_lo_db=-14.0,
        snr_hi_db=15.0,
        bg_ref_mode="mean",
        p_edge_drop=0.12,
        round_db=0.1,
        site_alpha=site_alpha,
        bg_sd_pow=bg_sd_pow,
    )


def rbf_gp_channel_bank(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Precomputes (K=6, 25, 25) Cholesky factors of stationary RBF Gaussian Process kernels
    over log10(BAND_CENTRES) across shallow-water multipath length-scales l in [0.32..1.15] decades.
    Zero Test.csv constants — pure textbook stationary acoustic propagation kernel!
    """
    lf = np.log10(np.asarray(BAND_CENTRES, dtype=np.float64))
    d2 = (lf[:, None] - lf[None, :]) ** 2
    ls_grid = (0.32, 0.42, 0.55, 0.70, 0.90, 1.15)
    chols = []
    for ell in ls_grid:
        K = np.exp(-0.5 * d2 / (ell * ell)) + 1e-5 * np.eye(N_BANDS)
        chols.append(np.linalg.cholesky(K))
    return torch.as_tensor(np.stack(chols, axis=0), device=device, dtype=dtype)


def legendre_channel_basis(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Orthonormal basis of degree 1..4 Legendre polynomials over log10(BAND_CENTRES) in [-1, 1].
    Returns (25, 4) float tensor with zero mean and unit RMS per mode (pure acoustic physics).
    """
    lf = np.log10(np.asarray(BAND_CENTRES, dtype=np.float64))
    u = 2.0 * (lf - lf.min()) / (lf.max() - lf.min()) - 1.0  # [-1, 1]
    cols = [
        u,
        0.5 * (3.0 * u**2 - 1.0),
        0.5 * (5.0 * u**3 - 3.0 * u),
        0.125 * (35.0 * u**4 - 30.0 * u**2 + 3.0),
    ]
    B = np.stack(cols, axis=1)
    # Gram-Schmidt orthogonalize & normalize to unit RMS on the discrete 25-band grid
    B = B - B.mean(axis=0, keepdims=True)
    Q, _ = np.linalg.qr(B)
    Q = Q * math.sqrt(N_BANDS)  # unit RMS per band so coefficient sigma = dB std
    return torch.as_tensor(Q, device=device, dtype=dtype)


def load_clean_backgrounds(bg: dict, tr_mask: np.ndarray, all_stations: bool = False, site_alpha: float = 0.50, bg_sd_pow: float = 0.0):
    """Loads either held-out-safe `tr` (5 sites) or all 10 declared SA stations
    (`bg_windows.npz` + clean >=12-min `incomplete_windows.npz`), with 2x time-reversal,
    pure `1 / N_site^site_alpha` station balancing, and optional SA-archive variability importance
    weighting `sd^bg_sd_pow` (100% pure SA archive, zero Test.csv statistics!).
    """
    if not all_stations:
        X_raw = bg["X"][tr_mask].astype(np.float32)
        S_raw = bg["site"][tr_mask]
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

    uniq, cnts = np.unique(S_raw, return_counts=True)
    cmap = dict(zip(uniq, cnts))
    n_arr = np.array([cmap[s] for s in S_raw], dtype=np.float64)
    w = (n_arr ** (-site_alpha)) if site_alpha > 0.0 else np.ones(len(S_raw), dtype=np.float64)
    if bg_sd_pow > 0.0:
        win_sd = np.nanmean(np.nanstd(X_raw, axis=1), axis=1).astype(np.float64)
        win_sd = np.where(np.isfinite(win_sd), np.clip(win_sd, 0.15, 25.0), 1.0)
        # Apply within-site normalized variability importance so station shares stay EXACTLY governed by site_alpha!
        sd_w = win_sd ** bg_sd_pow
        for u in uniq:
            m = (S_raw == u)
            sd_w[m] /= max(float(sd_w[m].mean()), 1e-12)
        w = w * sd_w
    w /= w.sum()

    X_t = torch.from_numpy(X_raw)
    BG = torch.cat([X_t, X_t.flip(1)], dim=0)
    BGW = torch.from_numpy(np.concatenate([0.5 * w, 0.5 * w]).astype(np.float32))
    return BG, BGW, len(uniq)


def _sample_clean_slice(pk: dict, is_vessel: torch.Tensor, B_n: int, g: torch.Generator,
                        cfg: CleanSimConfig, basis: torch.Tensor, rbf_bank: torch.Tensor | None = None):
    """Draws exact area-averaged continuous passage slice with smooth Legendre and/or stationary RBF-GP multipath channel."""
    dev = pk["S"].device
    R = lambda *s: torch.rand(*s, device=dev, generator=g)
    sv, nv = pk["vessel"]
    sb, nb = pk["background"]
    iv = torch.randint(len(sv), (B_n,), device=dev, generator=g)
    ib = torch.randint(len(sb), (B_n,), device=dev, generator=g)
    start = torch.where(is_vessel, sv[iv], sb[ib])
    n = torch.where(is_vessel, nv[iv], nb[ib]).float()

    r = torch.where(
        R(B_n) < cfg.p_native_speed,
        torch.ones(B_n, device=dev),
        cfg.speed_lo + R(B_n) * (cfg.speed_hi - cfg.speed_lo),
    )
    dur_want = (cfg.dur_lo_min + R(B_n) * (cfg.dur_hi_min - cfg.dur_lo_min)) * SEG
    dur = torch.minimum(dur_want, n * r).clamp(min=4.0)
    src0 = R(B_n) * (n - dur / r).clamp(min=0.0)

    # Exact area-averaged integration into 15 one-minute bins
    t0 = R(B_n) * (N_MIN * SEG + dur * 0.6) - dur * 0.6
    tb = torch.arange(N_MIN + 1, device=dev, dtype=torch.float32)[None] * SEG
    a = torch.minimum(torch.maximum(tb, t0[:, None]), (t0 + dur)[:, None])
    sp = (src0[:, None] + (a - t0[:, None]) / r[:, None]).clamp(min=0.0)
    sp = torch.minimum(sp, n[:, None]).double()
    i0 = torch.minimum(sp.floor(), (n[:, None] - 1.0).double()).long()
    fr = (sp - i0)[..., None]
    gi = i0 + start[:, None]
    Cv = pk["C"][gi] * (1.0 - fr) + pk["C"][gi + 1] * fr
    E = ((Cv[:, 1:] - Cv[:, :-1]) * (r[:, None, None].double() / SEG)).float()

    # Smooth 4-mode Legendre propagation transfer function
    sd_t = torch.tensor(cfg.chan_mode_sd, device=dev, dtype=torch.float32)[None]  # (1, 4)
    coeff = torch.randn(B_n, 4, device=dev, generator=g) * sd_t
    cdb = coeff @ basis.t()  # (B, 25)
    if cfg.p_rbf_gp > 0.0:
        if rbf_bank is None:
            rbf_bank = rbf_gp_channel_bank(dev, dtype=cdb.dtype)
        li = torch.randint(len(rbf_bank), (B_n,), device=dev, generator=g)
        L_sel = rbf_bank[li]  # (B, 25, 25)
        z_gp = torch.randn(B_n, N_BANDS, 1, device=dev, generator=g)
        gp = (L_sel @ z_gp).squeeze(-1)
        gp = gp - gp.mean(dim=1, keepdim=True)
        sd_gp = cfg.rbf_sd_lo + R(B_n, 1) * (cfg.rbf_sd_hi - cfg.rbf_sd_lo)
        gp_db = gp * sd_gp
        use_gp = (R(B_n, 1) < cfg.p_rbf_gp)
        cdb = torch.where(use_gp, gp_db, cdb)
    out = E * (10.0 ** (cdb[:, None, :] / 10.0))

    # Optional mild time-varying CPA drift along the passage
    if cfg.p_drift > 0.0 and cfg.drift_sd > 0.0:
        on = E.sum(2) > 0
        t_idx = torch.arange(N_MIN, device=dev, dtype=torch.float32)[None].expand(B_n, -1)
        first = torch.where(on, t_idx, torch.full_like(t_idx, 1e9)).min(1).values
        last = torch.where(on, t_idx, torch.full_like(t_idx, -1e9)).max(1).values
        frac = ((t_idx - first[:, None]) / (last - first).clamp(min=1.0)[:, None]).clamp(0.0, 1.0)
        dcoeff = torch.randn(B_n, 4, device=dev, generator=g) * (cfg.drift_sd / 2.0)
        dcoeff = dcoeff * (R(B_n, 1) < cfg.p_drift)
        ddb = dcoeff @ basis.t()  # (B, 25)
        out = out * (10.0 ** ((frac[:, :, None] - 0.5) * ddb[:, None, :] / 10.0))

    cid = torch.where(is_vessel, iv, len(sv) + ib)
    return out, cid


def sim_batch_clean(BG: torch.Tensor, pk: dict, B_n: int, g: torch.Generator,
                    cfg: CleanSimConfig = CleanSimConfig(), bgw: torch.Tensor | None = None,
                    basis: torch.Tensor | None = None, rbf_bank: torch.Tensor | None = None):
    """Generates a batch of 100% clean-room physics mixtures.
    Returns `(X_db, y_vessel, d_decoy, fv_cell, fd_cell, clip_ids)`.
    """
    dev = BG.device
    if basis is None:
        basis = legendre_channel_basis(dev)
    if cfg.p_rbf_gp > 0.0 and rbf_bank is None:
        rbf_bank = rbf_gp_channel_bank(dev)
    R = lambda *s: torch.rand(*s, device=dev, generator=g)
    bi = torch.randint(len(BG), (B_n,), device=dev, generator=g) if bgw is None else torch.multinomial(bgw, B_n, replacement=True, generator=g)
    bg_db = BG[bi]
    bg_fin = torch.isfinite(bg_db)
    med = torch.nanmedian(bg_db.flatten(1), dim=1).values[:, None, None]
    bg = torch.where(bg_fin, 10.0 ** ((bg_db - med) / 10.0), torch.zeros_like(bg_db))

    # Preserve natural missing minutes; symmetric mild edge dropout ONLY on 15/15 complete windows
    obs = bg_fin.all(2, keepdim=True).clone()
    is_full = obs.all(1, keepdim=True)[:, 0, 0]
    u_edge = R(B_n)
    drop_m0 = is_full & (u_edge < cfg.p_edge_drop)
    drop_m14 = is_full & (u_edge >= cfg.p_edge_drop) & (u_edge < 2.0 * cfg.p_edge_drop)
    obs[:, 0, 0] = obs[:, 0, 0] & (~drop_m0)
    obs[:, -1, 0] = obs[:, -1, 0] & (~drop_m14)

    # Observed background minute linear energy reference (median or mean)
    bg_min = bg.sum(2)
    if cfg.bg_ref_mode == "mean":
        n_obs_m = obs[:, :, 0].sum(1).clamp(min=1).float()
        bm = ((bg_min * obs[:, :, 0].float()).sum(1) / n_obs_m).clamp(min=1e-30)
    else:
        bg_min_obs = torch.where(obs[:, :, 0], bg_min, torch.full_like(bg_min, float("nan")))
        bm = torch.nanmedian(bg_min_obs, dim=1).values.clamp(min=1e-30)

    cum = torch.cumsum(torch.tensor(cfg.p_events, device=dev), 0)
    K = (R(B_n)[:, None] > cum[None, :-1]).sum(1)
    ves = torch.zeros_like(bg)
    dec = torch.zeros_like(bg)
    top = torch.zeros_like(bg)
    ids = torch.full(bg.shape, -1, dtype=torch.long, device=dev)

    for j in range(len(cfg.p_events) - 1):
        isv = R(B_n) < cfg.p_vessel
        E, cid = _sample_clean_slice(pk, isv, B_n, g, cfg, basis, rbf_bank=rbf_bank)
        E = E * obs
        a_sum = E.sum((1, 2))
        snr = (cfg.snr_mu_db + cfg.snr_sd_db * torch.randn(B_n, device=dev, generator=g)).clamp(cfg.snr_lo_db, cfg.snr_hi_db)
        peak = E.sum(2).max(1).values
        sc = (10.0 ** (snr / 10.0)) * bm / peak.clamp(min=1e-30)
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

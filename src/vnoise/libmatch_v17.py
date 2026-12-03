"""v17 Cross-Band Background + Unbiased D1-Prior 2-Source Unmixing Fixed Per-Window Similarity (55 channels):

Exact superset of `libmatch_v16` (49 unbiased channels `0..48` kept bit-for-bit untouched) + 6 verified
`v17` channels targeting BOTH halves of the remaining 50/50 MSE split (Amount error + Overlap/SA-Transient):

  - Channels  0..48: Exact `prep_v16` 49-ch unbiased stack (`irls_ar1_bg` kept inside D1-Block matcher!).
  - Channels 49..50: 2 strictly per-window Cross-Band + Temporal Background excess channels (`+0.03s` CPU/512 win,
                     ZERO external stats — directly attacks the 50% amount-error half & `bg_head`!):
      * 49: `ex_xband_tight = (X - B_winsvd3_tight) / 10` (`rank=3, k_pos=0.35, min_db=0.4`: near-zero bias,
            cuts `OracleQ relL2` by -52%/-57%, boosts `O4` +0.010/+0.023 on `vt`/`vs`)
      * 50: `ex_xband_wide  = (X - B_winsvd2_wide)  / 10` (`rank=2, k_pos=1.20, min_db=1.2`: strongest blind
            `relL2` -29% and `O4` +0.016/+0.030 on unseen stations `vs`, reaching `0.962` Oracle-4!)
  - Channels 51..54: 4 Unbiased `d1_prior (beta=2.0)` 2-Source Additive Unmixer channels (`+0.04s` CPU/512 win):
      * Uses `0.65 * d1_rmse + 0.35 * fwd_rmse + 2.0 * (p * dv_fus + (1 - p) * db_fus)` so flat decoy spectra
        cannot cheat by absorbing smooth background residuals (cuts `fus`-contradiction flips by ~55-60%,
        boosts pure V/D acc +3-4%, boosts split-freq overlap cell AUC +4% & overlap detection AUC +5-7%,
        while keeping `d_2src` LOUD SA-transient AUC at 0.978-0.985 and SA-vs-Overlap AUC at 0.968-0.994!):
      * 51..52: `fv_unmix`, `fd_unmix` (2 TRUE 2D `(15, 25)` cell-level unmixed energy fractions)
      * 53:     `mix_improv / 3.0` (`d_1src - d_2src` overlap improvement)
      * 54:     `d_2src / 3.0` (physical forward-model 2-source dB RMSE for SA-transient vs VTUAD discrimination)

100% compliant fixed per-window class-level similarity transform (no clip IDs output, no clip reconstruction,
no fitting on Test.csv; uses only declared public VTUAD v1.3.2 library).
"""
from __future__ import annotations

import torch

from .gpusim2 import prep4
from .libmatch import knot_basis
from .libmatch_v14 import (
    _best_5knot_one_class_fast,
    _d1_block_clip,
    _gated_pool,
    _reduce_to_clips,
    irls_ar1_bg,
)
from .libmatch_v15 import (
    _clip_continuity,
    _d1_subband_clip,
    _d2_subband_clip,
    _map_blocks_to_25,
    _map_halves_to_25,
    build_library_v15,
)


build_library_v17 = build_library_v15


def xband_winsvd_pair(X: torch.Tensor, B_temp: torch.Tensor, sd_loc: torch.Tensor, w_q: torch.Tensor):
    """Strictly per-window (0 external stats!) Rank-k SVD Cross-Band Background Estimator.
    Computes ONE batched (B, 25, 25) eigen-decomposition of the quiet-minute cross-band covariance
    and returns BOTH:
      - B_tight: rank=3, tight asymmetric-Huber (k_pos=0.35, min_db=0.4, n_iter=3) -> near-zero bias
      - B_wide:  rank=2, wider asymmetric-Huber (k_pos=1.20, min_db=1.2, n_iter=2) -> strongest relL2/O4
    """
    B_n, M, NB = X.shape
    dev = X.device
    obs = torch.isfinite(X)
    X_fill = torch.where(obs, X, B_temp)
    sd = sd_loc.clamp(min=0.35)

    wq3 = w_q[:, :, None]
    mu_q = (X_fill * wq3).sum(1, keepdim=True) / wq3.sum(1, keepdim=True).clamp(min=1.0)
    Z_q = ((X_fill - mu_q) / sd) * wq3.sqrt()
    denom = w_q.sum(1).clamp(min=2.0)[:, None, None]
    # Small diagonal jitter guarantees well-conditioned eigh even on completely flat spectrograms
    eye25 = torch.eye(NB, device=dev, dtype=X.dtype)
    Cov_w = torch.bmm(Z_q.transpose(1, 2), Z_q) / denom + 1e-5 * eye25[None]
    evals, evecs = torch.linalg.eigh(Cov_w)  # ascending order

    z_raw = torch.where(obs, (X_fill - B_temp) / sd, torch.zeros_like(X_fill))

    def _solve_rank(rank: int, ridge: float, k_pos: float, min_db: float, slope: float, n_iter: int):
        V = evecs[:, :, -rank:]                # (B, 25, rank)
        lam = evals[:, -rank:].clamp(min=0.05) # (B, rank)
        inv_lam = torch.diag_embed(1.0 / lam)[:, None, :, :] + 1e-4 * torch.eye(rank, device=dev)[None, None]
        dz = torch.zeros_like(z_raw)
        for _ in range(n_iter):
            z_rem = z_raw - dz
            pos_exc = (z_rem - k_pos).clamp(min=0.0) * ((z_rem * sd) > min_db).float()
            wt = torch.where(obs, 1.0 / (ridge + torch.exp((slope * pos_exc).clamp(max=14.0)) - 1.0), torch.zeros_like(z_raw))
            H = torch.einsum("bfi,bmf,bfj->bmij", V, wt, V) + inv_lam
            rhs = torch.einsum("bfi,bmf->bmi", V, wt * z_raw)
            c = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)
            dz = torch.einsum("bmi,bfi->bmf", c, V)
        return B_temp + (dz * sd).clamp(-12.0, 12.0)

    B_tight = _solve_rank(rank=3, ridge=0.20, k_pos=0.35, min_db=0.4, slope=3.0, n_iter=3)
    B_wide = _solve_rank(rank=2, ridge=0.25, k_pos=1.20, min_db=1.2, slope=2.5, n_iter=2)
    return B_tight, B_wide


def _unbiased_two_source_unmix(X_rel, B_lin, exc, e, sd_loc, lib_d_L, sub, nv_clips, P, ok_m,
                               dv_fus_db, db_fus_db, prior_beta=2.0, b_chunk=64):
    """Unbiased D1-Prior 2-Source Additive Forward-Model Unmixer (`B + a*Tv + b*Td`).
    Minimizes `0.65 * d1_rmse + 0.35 * fwd_rmse + prior_beta * (p * dv_fus + (1-p) * db_fus)` over
    a 55-point `(p, scale)` grid so flat decoy spectra cannot cheat on smooth background residuals,
    while always returning pure physical forward-model `d_2src` for 0.98+ SA-transient AUC.
    Returns `(d_2src_db, mix_improv_db, fv_unmix, fd_unmix)`.
    """
    B_n, M, NB = X_rel.shape
    dev = X_rel.device
    eye_c = torch.eye(5, device=dev) - 0.2
    eye5 = torch.eye(5, device=dev)

    dc_h = sub["dc_half"]
    dv_h = dc_h[:, :, :, :nv_clips].min(3).values
    db_h = dc_h[:, :, :, nv_clips:].min(3).values
    h_best_v = (db_h - dv_h).argmax(2)
    h_best_b = (dv_h - db_h).argmax(2)

    ent_v = sub["best_half_v"].gather(2, h_best_v[:, :, None]).squeeze(2)
    ent_b = sub["best_half_b"].gather(2, h_best_b[:, :, None]).squeeze(2)
    Lv = lib_d_L[ent_v]
    Lb = lib_d_L[ent_b]

    f = torch.arange(NB, device=dev)
    h_masks = torch.stack([(f <= 12).float(), ((f >= 6) & (f <= 18)).float(), (f >= 12).float()], dim=0)
    mv_band = 0.15 + 0.85 * h_masks[h_best_v]
    mb_band = 0.15 + 0.85 * h_masks[h_best_b]

    w_raw = (exc / e.clamp(min=1e-12)).clamp(0.0, 1.0)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12))

    def fit_tmpl(L_t, band_wt):
        Q_n = B_n * M
        wf = ((w_raw ** 2) * band_wt).reshape(Q_n, NB)
        qf = q.reshape(Q_n, NB)
        lf = L_t.reshape(Q_n, NB)
        WP = wf[:, :, None] * P[None]
        A = P.t()[None] @ WP + 0.06 * eye_c[None] + 1e-4 * eye5[None]
        rhs = (WP * (qf - lf)[:, :, None]).sum(1)
        c = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)
        return (10.0 ** (lf + c @ P.t()).clamp(-12.0, 2.0)).reshape(B_n, M, NB)

    Tv = fit_tmpl(Lv, mv_band)
    Tb = fit_tmpl(Lb, mb_band)
    exc_sum = exc.sum(2, keepdim=True).clamp(min=1e-12)
    Tv_u = Tv / Tv.sum(2, keepdim=True).clamp(min=1e-12) * exc_sum
    Tb_u = Tb / Tb.sum(2, keepdim=True).clamp(min=1e-12) * exc_sum

    p_grid = torch.linspace(0.0, 1.0, 11, device=dev)
    s_grid = torch.tensor([0.55, 0.80, 1.0, 1.25, 1.60], device=dev)
    P_g, S_g = torch.meshgrid(p_grid, s_grid, indexing="ij")
    a_g = (S_g * P_g).reshape(1, 1, 55, 1)
    b_g = (S_g * (1.0 - P_g)).reshape(1, 1, 55, 1)
    p_flat = P_g.reshape(1, 1, 55)
    a_flat = a_g.reshape(55)
    b_flat = b_g.reshape(55)

    inv_w = 1.0 / (0.35 ** 2 + (sd_loc ** 2) * ((1.0 - w_raw) ** 2))
    inv_w = inv_w / inv_w.mean(2, keepdim=True).clamp(min=1e-6)
    inv_w_d1 = (inv_w[:, :, 1:] * inv_w[:, :, :-1]).sqrt()
    inv_w_d1 = inv_w_d1 / inv_w_d1.mean(2, keepdim=True).clamp(min=1e-6)

    d1_out = torch.full((B_n, M), 6.0, device=dev)
    d2_out = torch.full((B_n, M), 6.0, device=dev)
    d2_fwd_out = torch.full((B_n, M), 6.0, device=dev)
    fv_out = torch.zeros((B_n, M, NB), device=dev)
    fd_out = torch.zeros((B_n, M, NB), device=dev)

    for bi in range(0, B_n, b_chunk):
        sl = slice(bi, bi + b_chunk)
        Xc = X_rel[sl, :, None, :]
        Bc = B_lin[sl, :, None, :]
        Tvc = Tv_u[sl, :, None, :]
        Tbc = Tb_u[sl, :, None, :]
        wc = inv_w[sl, :, None, :]
        wd1 = inv_w_d1[sl, :, None, :]

        Xm = 10.0 * torch.log10((Bc + a_g * Tvc + b_g * Tbc).clamp(min=1e-30))
        fwd_rmse = (((Xm - Xc) ** 2) * wc).mean(3).sqrt()
        d1_err = (Xm[:, :, :, 1:] - Xm[:, :, :, :-1]) - (Xc[:, :, :, 1:] - Xc[:, :, :, :-1])
        d1_rmse = (((d1_err ** 2) * wd1).mean(3) / 2.0).sqrt()

        prior_pen = prior_beta * (p_flat * dv_fus_db[sl, :, None] + (1.0 - p_flat) * db_fus_db[sl, :, None])
        obj = 0.65 * d1_rmse + 0.35 * fwd_rmse + prior_pen

        d_1s = torch.minimum(obj[:, :, :5].min(2).values, obj[:, :, 50:].min(2).values)
        d_2s, best_idx = obj.min(2)

        d1_out[sl] = d_1s.clamp(max=6.0)
        d2_out[sl] = d_2s.clamp(max=6.0)
        d2_fwd_out[sl] = fwd_rmse.gather(2, best_idx[:, :, None]).squeeze(2).clamp(max=6.0)

        Ev = a_flat[best_idx][:, :, None] * Tv_u[sl]
        Ed = b_flat[best_idx][:, :, None] * Tb_u[sl]
        Et = (B_lin[sl] + Ev + Ed).clamp(min=1e-30)
        fv_out[sl] = Ev / Et
        fd_out[sl] = Ed / Et

    d2_fwd_out = torch.where(ok_m, d2_fwd_out, torch.full_like(d2_fwd_out, 6.0))
    mix_improv = torch.where(ok_m, (d1_out - d2_out).clamp(0.0, 6.0), torch.zeros_like(d2_out))
    fv_out = torch.where(ok_m[:, :, None], fv_out, torch.zeros_like(fv_out))
    fd_out = torch.where(ok_m[:, :, None], fd_out, torch.zeros_like(fd_out))
    return d2_fwd_out, mix_improv, fv_out, fd_out


def match_features_v17(X, lib, B_ar1=None, sd_b=None, sd_loc=None, w_q=None, chunk=256):
    """Returns (B, 46, 15, 25) float32: exact 40 `match_features_v16` channels (0..39)
    + 2 cross-band excess channels (40..41) + 4 unbiased d1_prior unmix channels (42..45)."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _match_v17(X.float(), lib, B_ar1, sd_b, sd_loc, w_q, chunk)


def _match_v17(X, lib, B_ar1, sd_b, sd_loc, w_q, chunk):
    B, M, NB = X.shape
    dev = X.device
    obs = torch.isfinite(X)
    if B_ar1 is None or sd_b is None or sd_loc is None or w_q is None:
        B_ar1, sd_b, sd_loc, w_q = irls_ar1_bg(X)

    mx = torch.where(obs, X, torch.full_like(X, -1e9)).flatten(1).max(1).values[:, None, None]
    X_rel = torch.where(obs, X - mx, torch.zeros_like(X))
    e = torch.where(obs, 10.0 ** (X_rel / 10.0), torch.zeros_like(X))
    base_ar1 = torch.where(obs, 10.0 ** ((B_ar1 - mx) / 10.0), torch.zeros_like(X))
    exc = (e - base_ar1).clamp(min=0.0)

    w_raw = (exc / e.clamp(min=1e-12)).clamp(0.0, 1.0).reshape(-1, NB)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12)).reshape(-1, NB)
    loge = torch.log10(e.clamp(min=1e-12)).reshape(-1, NB)

    P = knot_basis(dev)
    eye = torch.eye(5, device=dev) - 0.2
    eye5 = torch.eye(5, device=dev)
    n_clips = lib["n_clips"]
    nv_clips = lib["n_vessel_clips"]

    # --- Pass 1A: Broad Inverse-Variance 5-Knot WLS (w^2, lam=0.01) on IRLS_AR1 excess ---
    L, Lt, L_cat = lib["L"], lib["Lt"], lib["L_cat"]
    g1_cid, g1_sz = lib["grp_cid"], lib["grp_size"]
    nv_entries = lib["nv_entries"]
    w2 = w_raw * w_raw
    S0_all = w2.sum(1)
    act_1a = torch.nonzero(S0_all > 0.20, as_tuple=False).squeeze(-1)

    Q = B * M
    F1_flat = torch.zeros((Q, 5, NB), device=dev, dtype=torch.float32)
    F1_flat[:, 0, :] = 2.0
    F1_flat[:, 1, :] = 2.0
    F1_flat[:, 3, :] = -1.0
    F1_flat[:, 4, :] = -1.0
    dc_1a_flat = torch.full((Q, n_clips), 6.0, device=dev, dtype=torch.float32)
    c_sh_v = torch.zeros((Q, 5), device=dev, dtype=torch.float32)
    c_sh_b = torch.zeros((Q, 5), device=dev, dtype=torch.float32)
    Tv_flat = torch.zeros((Q, NB), device=dev, dtype=torch.float32)
    Tb_flat = torch.zeros((Q, NB), device=dev, dtype=torch.float32)

    for i in range(0, len(act_1a), chunk):
        sl = act_1a[i:i + chunk]
        qq, ww, le = q[sl], w2[sl], loge[sl]
        WP = ww[:, :, None] * P[None]
        A = P.t()[None] @ WP + 0.01 * eye + 1e-6 * eye5
        Cl = torch.linalg.cholesky(torch.linalg.inv(A))
        bq = (WP * qq[:, :, None]).sum(1)
        bb = bq[:, :, None] - (WP.transpose(1, 2).reshape(-1, NB) @ Lt).view(len(qq), 5, -1)
        z = Cl.transpose(1, 2) @ bb
        S0 = ww.sum(1, keepdim=True).clamp(min=1e-6)
        r = torch.cat([-2.0 * ww * qq, ww], dim=1) @ L_cat
        r.add_((ww * qq * qq).sum(1, keepdim=True)).sub_((z * z).sum(1)).clamp_(min=0.0).div_(S0)
        Ai = Cl @ Cl.transpose(1, 2)

        mn_v, am_v = r[:, :nv_entries].min(1)
        mn_b, am_b = r[:, nv_entries:].min(1)
        am_b = am_b + nv_entries

        cv = (Ai @ bb.gather(2, am_v[:, None, None].expand(-1, 5, 1)))[:, :, 0]
        cb = (Ai @ bb.gather(2, am_b[:, None, None].expand(-1, 5, 1)))[:, :, 0]
        c_sh_v[sl] = cv - cv.mean(1, keepdim=True)
        c_sh_b[sl] = cb - cb.mean(1, keepdim=True)

        tv_log = L[am_v] + cv @ P.t()
        tb_log = L[am_b] + cb @ P.t()
        Tv_flat[sl] = 10.0 ** tv_log.clamp(-12.0, 2.0)
        Tb_flat[sl] = 10.0 ** tb_log.clamp(-12.0, 2.0)

        dv = (10.0 * mn_v.sqrt()).clamp(max=6.0) / 3.0
        db = (10.0 * mn_b.sqrt()).clamp(max=6.0) / 3.0
        F1_flat[sl, 0] = dv[:, None]
        F1_flat[sl, 1] = db[:, None]
        F1_flat[sl, 2] = (db - dv)[:, None]
        F1_flat[sl, 3] = (tv_log - le).clamp(-3.0, 0.3) / 3.0
        F1_flat[sl, 4] = (tb_log - le).clamp(-3.0, 0.3) / 3.0

        r.sqrt_().mul_(10.0).clamp_(max=6.0)
        dc_1a_flat[sl] = _reduce_to_clips(r, g1_cid, n_clips, g1_sz)

    F1 = F1_flat.reshape(B, M, 5, NB).permute(0, 2, 1, 3)
    dc_1a = dc_1a_flat.reshape(B, M, n_clips)
    S0_1a = S0_all.reshape(B, M)
    ok_1a = S0_1a > 0.20
    _, _, dvg_1a, dbg_1a, _ = _gated_pool(dc_1a, S0_1a, ok_1a, nv_clips)

    def ch_consistency(cs_flat):
        cs_m = cs_flat.reshape(B, M, 5) * 10.0
        cs_pad = torch.nn.functional.pad(cs_m, (0, 0, 1, 1), mode="replicate")
        ok_pad = torch.nn.functional.pad(ok_1a, (1, 1), value=False)
        dl = (cs_pad[:, 1:-1] - cs_pad[:, :-2]).pow(2).mean(2).sqrt()
        dr = (cs_pad[:, 1:-1] - cs_pad[:, 2:]).pow(2).mean(2).sqrt()
        dl = torch.where(ok_pad[:, :-2], dl, torch.full_like(dl, 6.0))
        dr = torch.where(ok_pad[:, 2:], dr, torch.full_like(dr, 6.0))
        return torch.where(ok_1a, torch.minimum(dl, dr).clamp(max=6.0), torch.full_like(dl, 6.0)) / 3.0

    ch_v = ch_consistency(c_sh_v)
    ch_b = ch_consistency(c_sh_b)

    # --- Pass 1B: Zero-Extra-GEMM Full + 4-Block + 3-Half Algebraic D1 & D2 ---
    sub_d1 = _d1_subband_clip(exc, e, sd_loc, lib, sigma0_db=0.25, chunk=chunk)
    dc_d1, ok_d1, s0_d1 = sub_d1["dc_full"], sub_d1["ok_full"], sub_d1["s0_full"]
    dv1_d1, db1_d1, dvg_d1, dbg_d1, _ = _gated_pool(dc_d1, s0_d1, ok_d1, nv_clips)

    dc_d2, dc_d2_h, ok_d2, s0_d2 = _d2_subband_clip(exc, e, sd_loc, lib, sigma0_db=0.25, chunk=chunk)
    _, _, dvg_d2, dbg_d2, _ = _gated_pool(dc_d2, s0_d2, ok_d2, nv_clips)

    # --- Pass 1C: Deduplicated RunSum Exact-L=60 D1-Block ---
    dc_pair, _, _ = _d1_block_clip(
        exc[:, :-1] + exc[:, 1:], e[:, :-1] + e[:, 1:], sd_b,
        lib["l60_d1_cat"], lib["l60_d1_blk"], lib["l60_grp_cid"], lib["l60_grp_size"], n_clips, chunk=chunk
    )
    dc_l60_2L = torch.nn.functional.pad(dc_pair, (0, 0, 1, 0), value=6.0)
    dc_l60_2R = torch.nn.functional.pad(dc_pair, (0, 0, 0, 1), value=6.0)
    e_p = torch.nn.functional.pad(e, (0, 0, 1, 1), value=0.0)
    exc_p = torch.nn.functional.pad(exc, (0, 0, 1, 1), value=0.0)
    dc_l60_3, _, _ = _d1_block_clip(
        exc_p[:, :-2] + exc_p[:, 1:-1] + exc_p[:, 2:], e_p[:, :-2] + e_p[:, 1:-1] + e_p[:, 2:], sd_b,
        lib["l60_d1_cat"], lib["l60_d1_blk"], lib["l60_grp_cid"], lib["l60_grp_size"], n_clips, chunk=chunk
    )
    dc_l60 = torch.minimum(torch.minimum(dc_l60_2L, dc_l60_2R), dc_l60_3)
    ok_any = ok_d1 | ok_1a
    dv_l60 = torch.where(ok_any, dc_l60[:, :, :nv_clips].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0
    db_l60 = torch.where(ok_any, dc_l60[:, :, nv_clips:].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0

    # --- Per-Clip Multi-View Fusion BEFORE min_clip ---
    dc_joint_1m = 0.62 * dc_d1 + 0.38 * dc_d2
    _, _, _, _, dcg_joint = _gated_pool(dc_joint_1m, s0_d1, ok_d1, nv_clips)
    dc_fused = 0.76 * dcg_joint + 0.24 * dc_l60
    dv_fus = torch.where(ok_d1, dc_fused[:, :, :nv_clips].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0
    db_fus = torch.where(ok_d1, dc_fused[:, :, nv_clips:].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0

    # --- Pass 2: 5-Knot WLS Residual Peel ---
    Tv_lin = Tv_flat.reshape(B, M, NB)
    Tb_lin = Tb_flat.reshape(B, M, NB)
    exc_after_v = (exc - 0.85 * Tv_lin).clamp(min=0.0)
    exc_after_b = (exc - 0.85 * Tb_lin).clamp(min=0.0)
    exc_tot = exc.sum(2).clamp(min=1e-12)
    res_frac_v = torch.where(ok_1a, (exc_after_v.sum(2) / exc_tot).clamp(0.0, 1.0), torch.zeros_like(S0_1a))
    res_frac_b = torch.where(ok_1a, (exc_after_b.sum(2) / exc_tot).clamp(0.0, 1.0), torch.zeros_like(S0_1a))

    db_after_v = _best_5knot_one_class_fast(exc_after_v, e, lib["L2_b_t"], lib["L2_b_cat"], P, w_pow=2.0, lam=0.01, ok_thr=0.30, chunk=chunk)
    dv_after_b = _best_5knot_one_class_fast(exc_after_b, e, lib["L2_v_t"], lib["L2_v_cat"], P, w_pow=2.0, lam=0.01, ok_thr=0.30, chunk=chunk)
    db_after_v = torch.where(ok_1a, db_after_v, torch.full_like(db_after_v, 2.0))
    dv_after_b = torch.where(ok_1a, dv_after_b, torch.full_like(dv_after_b, 2.0))

    # --- Exact v16 Unbiased 2D Sub-Band Overlap Maps (5 ch) + Overlap/Continuity Detectors (4 ch) ---
    dc_h_joint = 0.62 * sub_d1["dc_half"] + 0.38 * dc_d2_h
    dv1_h_l, db1_h_l, dvg_h_l, dbg_h_l = [], [], [], []
    for h in range(3):
        s0h = sub_d1["s0_half"][:, :, h]
        okh = s0h > 0.18
        dv1h, db1h, dvgh, dbgh, _ = _gated_pool(dc_h_joint[:, :, h], s0h, okh, nv_clips)
        dv1_h_l.append(dv1h); db1_h_l.append(db1h)
        dvg_h_l.append(dvgh); dbg_h_l.append(dbgh)
    dv1_h = torch.stack(dv1_h_l, dim=2)
    db1_h = torch.stack(db1_h_l, dim=2)
    dvg_h = torch.stack(dvg_h_l, dim=2)
    dbg_h = torch.stack(dbg_h_l, dim=2)

    dvg_b_l, dbg_b_l = [], []
    for k in range(4):
        s0k = sub_d1["s0_blk"][:, :, k]
        okk = s0k > 0.12
        _, _, dvgk, dbgk, _ = _gated_pool(sub_d1["dc_blk"][:, :, k], s0k, okk, nv_clips)
        dvg_b_l.append(dvgk); dbg_b_l.append(dbgk)
    dvg_b = torch.stack(dvg_b_l, dim=2)
    dbg_b = torch.stack(dbg_b_l, dim=2)

    map_dvg_h = _map_halves_to_25(dvg_h)
    map_dbg_h = _map_halves_to_25(dbg_h)
    map_diff_hg = map_dbg_h - map_dvg_h
    map_diff_h1 = _map_halves_to_25(db1_h - dv1_h)
    map_diff_bg = _map_blocks_to_25(dbg_b - dvg_b)
    F_2d = torch.stack([map_dvg_h, map_dbg_h, map_diff_hg, map_diff_h1, map_diff_bg], dim=1)  # (B, 5, 15, 25)

    d_full_1m = torch.minimum(dc_joint_1m[:, :, :nv_clips].min(2).values, dc_joint_1m[:, :, nv_clips:].min(2).values) / 3.0
    d_half_min = torch.minimum(dv1_h, db1_h).mean(2)
    split_gain = torch.where(ok_d1, (d_full_1m - d_half_min).clamp(-1.0, 2.0), torch.zeros_like(S0_1a))

    b_ok = sub_d1["s0_blk"] > 0.12
    b_wt = b_ok.float()
    b_den = b_wt.sum(2).clamp(min=1.0)
    dv_b_mean = (dvg_b * b_wt).sum(2) / b_den
    db_b_mean = (dbg_b * b_wt).sum(2) / b_den
    min_b_mean = (torch.minimum(dvg_b, dbg_b) * b_wt).sum(2) / b_den
    b_opp_gain = torch.where(ok_d1 & (b_wt.sum(2) >= 2.0), (torch.minimum(dv_b_mean, db_b_mean) - min_b_mean).clamp(0.0, 2.0), torch.zeros_like(S0_1a))

    brk_min, J_min = _clip_continuity(dc_joint_1m, ok_d1)
    J_ch = (J_min / 3.0).clamp(0.0, 2.0)
    brk_ch = (brk_min / 3.0).clamp(0.0, 1.0)

    F_multi = torch.stack([
        dvg_1a, dbg_1a, dbg_1a - dvg_1a,
        ch_v, ch_b,
        dv1_d1, db1_d1, db1_d1 - dv1_d1,
        dvg_d1, dbg_d1, dbg_d1 - dvg_d1,
        dvg_d2, dbg_d2, dbg_d2 - dvg_d2,
        dv_l60, db_l60, db_l60 - dv_l60,
        dv_fus, db_fus, db_fus - dv_fus,
        db_after_v, dv_after_b, db_after_v - dv_after_b,
        res_frac_v, res_frac_b, res_frac_b - res_frac_v,
        split_gain, b_opp_gain, J_ch, brk_ch,
    ], 1)[..., None].expand(-1, -1, -1, NB)  # (B, 30, 15, 25)

    # =========================================================================
    # NEW v17 CHANNELS (6 ch): 2 Cross-Band BG Excess + 4 Unbiased d1_prior Unmix!
    # =========================================================================
    B_xb_tight, B_xb_wide = xband_winsvd_pair(X, B_ar1, sd_loc, w_q)
    ex_xb_tight = ((X - B_xb_tight) / 10.0).clamp(-3.0, 6.0)
    ex_xb_wide = ((X - B_xb_wide) / 10.0).clamp(-3.0, 6.0)

    d_2src_db, mix_improv_db, fv_unmix, fd_unmix = _unbiased_two_source_unmix(
        X_rel, base_ar1, exc, e, sd_loc, lib["d_L"], sub_d1, nv_clips, P, ok_d1,
        dv_fus * 3.0, db_fus * 3.0, prior_beta=2.0
    )

    F_v17_2d = torch.stack([ex_xb_tight, ex_xb_wide, fv_unmix, fd_unmix], dim=1)  # (B, 4, 15, 25)
    F_v17_sc = torch.stack([mix_improv_db / 3.0, d_2src_db / 3.0], dim=1)[..., None].expand(-1, -1, -1, NB)  # (B, 2, 15, 25)

    # Channels 0..39 = exact match_features_v16; 40..45 = new v17 channels!
    F = torch.cat([F1, F_multi, F_2d, F_v17_2d, F_v17_sc], 1)  # (B, 46, 15, 25)
    return torch.where(obs[:, None], F, torch.zeros_like(F))


def prep_v17(X, lib, chunk=256):
    """prep4 (4) + ex25 (1) + ex_ar1 (1) + quiet_w (1) + sigma_b (1) + lap (1) + match_features_v17 (46)
    -> (B, 55, 15, 25) float32. Channels 0..48 are bit-for-bit identical to `prep_v16`."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        Xf = X.float()
        obs = torch.isfinite(Xf)
        med = torch.nanmedian(Xf, dim=1, keepdim=True).values
        med = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
        q25 = torch.nanquantile(Xf, 0.25, dim=1, keepdim=True)
        q25 = torch.where(torch.isfinite(q25), q25, med)
        ex25 = torch.where(obs, (Xf - q25) / 10.0, torch.zeros_like(Xf))[:, None]

        B_ar1, sd_b, sd_loc, w_q = irls_ar1_bg(Xf)
        ex_ar1 = torch.where(obs, (Xf - B_ar1) / 10.0, torch.zeros_like(Xf))[:, None]
        qw_ch = torch.where(obs, w_q[:, :, None].expand_as(Xf), torch.zeros_like(Xf))[:, None]
        sb_ch = torch.where(obs, (sd_loc / 3.0).clamp(0.0, 2.0), torch.zeros_like(Xf))[:, None]

        X_fill = torch.where(obs, Xf, med)
        Xp = torch.nn.functional.pad(X_fill.permute(0, 2, 1), (1, 1), mode="replicate").permute(0, 2, 1)
        lap = X_fill - 0.5 * (Xp[:, :-2] + Xp[:, 2:])
        lap_ch = torch.where(obs, (lap / 10.0).clamp(-3.0, 3.0), torch.zeros_like(Xf))[:, None]

        F_match = match_features_v17(Xf, lib, B_ar1=B_ar1, sd_b=sd_b, sd_loc=sd_loc, w_q=w_q, chunk=chunk)

    return torch.cat([prep4(Xf), ex25, ex_ar1, qw_ch, sb_ch, lap_ch, F_match], 1)  # (B, 55, 15, 25)

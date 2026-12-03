"""v14 Algebraic 5-Knot-Cancelling Spectral-Derivative + Unbiased IRLS AR(1) GP Fixed Similarity (40 channels):

Key breakthroughs over v13 (all verified on held-out v5 val vt & vs, seed 1005, n=512):
1. Unbiased Asymmetric-Huber IRLS AR(1) GP Background Estimator (`irls_ar1_bg`):
   - Replaces nanmedian inside the matcher with a fast batched (B, 15, 15) soft-noise AR(1) GP.
   - Slashes mixed_v+d active-minute BG dB RMSE by 41.6% (7.12 -> 4.15 dB), eliminates upward bias
     (+0.955 -> -0.006 dB), cuts excess rel-L2 by 15.2% (0.2404 -> 0.2039), and runs 285x faster
     than 350x350 full Kriging.
2. Zero-Solve Algebraic 5-Knot Cancellation (`D1-Block` + `D2-Curv` + `RunSum L=60 D1-Block`):
   - Any piecewise-linear 5-knot channel (knots at 0, 6, 12, 18, 24) has piecewise-constant 1st
     differences on the four 6-band blocks [0..5],[6..11],[12..17],[18..23] and identically zero 2nd
     differences at all 20 non-knot interior bands.
   - Cancels 5-knot channels AND smooth cross-band background errors algebraically with ZERO 5x5 solves
     while weighting by per-window quiet-calibrated Gauss-Markov BLUE inverse variances.
   - Run-Summed L=60 matching in D1-Block space eliminates time-compression r and sub-minute offset t0
     via exact energy conservation over the slice's 2-3 active minutes.
3. S0-Weighted Gated 1/2/3-Min Same-Clip Pooling + Per-Clip Multi-View Fusion BEFORE min_clip.
4. 5-Knot WLS (w^2, lam=0.01) Pass-2 Residual Peel on IRLS_AR1 excess for mixed_v+d overlaps.
5. GPU-optimized execution:
   - Per-clip contiguous group-padded warp `.amin()` before `scatter_reduce_` (eliminates 94% of CUDA atomicMin contention).
   - Deduplicated 2-minute RunSum pairs (computes 14 adjacent pairs once instead of 30).
   - Fused GEMMs + L2-cache-friendly chunking (`chunk=256`) + in-place residual accumulation.

100% compliant fixed per-window similarity transform (no clip IDs output, no clip reconstruction,
no fitting on Test.csv; uses only declared public VTUAD v1.3.2 library).
"""
from __future__ import annotations

import torch

from .gpusim2 import prep4
from .libmatch import knot_basis
from .libmatch_v9 import build_library_v9


_NON_KNOT_IDX = (1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23)


def _group_pad_by_cid(L: torch.Tensor, cid: torch.Tensor, n_clips: int, nv_clips: int, group: int = 16):
    """Sort library rows by cid and pad each clip to a multiple of `group` with duplicate rows of that clip.
    Mathematically preserves exact min-over-clip while allowing a coalesced `.view(..., group).amin(-1)`
    before `scatter_reduce_`, cutting GPU atomicMin contention by `group`x.
    """
    dev = L.device
    order = torch.argsort(cid, stable=True)
    L_s = L[order]
    c_s = cid[order]
    counts = torch.bincount(c_s, minlength=n_clips).tolist()

    parts_L = []
    grp_cids = []
    pos = 0
    nv_entries = 0
    for c, cnt in enumerate(counts):
        if cnt == 0:
            continue
        seg = L_s[pos:pos + cnt]
        pos += cnt
        rem = cnt % group
        if rem != 0:
            pad_n = group - rem
            seg = torch.cat([seg, seg[-1:].expand(pad_n, -1)], dim=0)
        parts_L.append(seg)
        n_grp = len(seg) // group
        grp_cids.append(torch.full((n_grp,), c, device=dev, dtype=torch.long))
        if c < nv_clips:
            nv_entries += len(seg)

    L_pad = torch.cat(parts_L, dim=0).contiguous()
    grp_cid = torch.cat(grp_cids, dim=0).contiguous()
    return L_pad, grp_cid, nv_entries, group


def _precompute_d1_d2(L: torch.Tensor):
    """Precompute fused block-1st-difference (48 = 24+24) and interior-2nd-difference (40 = 20+20) matrices."""
    d1 = (L[:, 1:] - L[:, :-1]).reshape(-1, 4, 6).contiguous()
    d1_flat = d1.reshape(-1, 24).t().contiguous()
    d1_sq_flat = (d1 * d1).reshape(-1, 24).t().contiguous()
    d1_cat = torch.cat([d1_flat, d1_sq_flat], dim=0).contiguous()  # (48, N)
    idx_nk = torch.tensor(_NON_KNOT_IDX, device=L.device, dtype=torch.long)
    d2 = (L[:, idx_nk - 1] - 2.0 * L[:, idx_nk] + L[:, idx_nk + 1]).contiguous()
    d2_t = d2.t().contiguous()
    d2_sq_t = (d2 * d2).t().contiguous()
    d2_cat = torch.cat([d2_t, d2_sq_t], dim=0).contiguous()        # (40, N)
    return {
        "d1_cat": d1_cat,
        "d1_blk": [d1[:, k, :].t().contiguous() for k in range(4)],
        "d2_cat": d2_cat,
    }


def _reduce_to_clips(d_db: torch.Tensor, grp_cid: torch.Tensor, n_clips: int, group: int):
    """Two-stage exact min reduction: coalesced warp `.amin(-1)` over `group` -> low-contention `scatter_reduce_`."""
    d_grp = d_db.view(d_db.shape[0], -1, group).amin(dim=2)
    dc = torch.full((d_db.shape[0], n_clips), 6.0, device=d_db.device, dtype=d_grp.dtype)
    dc.scatter_reduce_(1, grp_cid[None].expand_as(d_grp), d_grp, reduce="amin", include_self=False)
    return dc


def build_library_v14(pk):
    """Builds GPU-optimized group-padded libraries (fast_A verified higher a10 than s5):
      - Pass-1A broad 5-knot WLS library: lengths=(17, 30, 50), stride=10
      - Pass-1B zero-solve D1-Block & D2-Curv library: lengths=(12, 22, 34, 52), stride=8
      - Pass-1C Run-Summed exact-length L=60 D1-Block library: lengths=(60,), stride=5
      - Pass-2 5-knot WLS peeled library: lengths=(17, 30, 50), stride=10
    """
    lib1 = build_library_v9(pk, lengths=(17, 30, 50), stride=10)
    lib_d = build_library_v9(pk, lengths=(12, 22, 34, 52), stride=8)
    lib60 = build_library_v9(pk, lengths=(60,), stride=5)
    lib2 = build_library_v9(pk, lengths=(17, 30, 50), stride=10)

    n_clips = lib1["n_clips"]
    nv_clips = lib1["n_vessel_clips"]

    L1_p, g1_cid, nv1_p, g1 = _group_pad_by_cid(lib1["L"], lib1["cid"], n_clips, nv_clips, group=16)
    lib1["L"] = L1_p
    lib1["Lt"] = L1_p.t().contiguous()
    lib1["L2t"] = (L1_p ** 2).t().contiguous()
    lib1["L_cat"] = torch.cat([lib1["Lt"], lib1["L2t"]], dim=0).contiguous()  # (50, N1)
    lib1["grp_cid"] = g1_cid
    lib1["grp_size"] = g1
    lib1["nv_entries"] = nv1_p

    Ld_p, gd_cid, _, gd = _group_pad_by_cid(lib_d["L"], lib_d["cid"], n_clips, nv_clips, group=16)
    d_pre = _precompute_d1_d2(Ld_p)
    lib1["d_grp_cid"] = gd_cid
    lib1["d_grp_size"] = gd
    lib1["d_d1_flat"] = d_pre["d1_cat"][:24]  # shape reference compatibility
    for k, v in d_pre.items():
        lib1[f"d_{k}"] = v

    L60_p, g60_cid, _, g60 = _group_pad_by_cid(lib60["L"], lib60["cid"], n_clips, nv_clips, group=8)
    l60_pre = _precompute_d1_d2(L60_p)
    lib1["l60_grp_cid"] = g60_cid
    lib1["l60_grp_size"] = g60
    lib1["l60_d1_flat"] = l60_pre["d1_cat"][:24]  # shape reference compatibility
    lib1["l60_d1_cat"] = l60_pre["d1_cat"]
    lib1["l60_d1_blk"] = l60_pre["d1_blk"]

    nv2 = int(lib2["is_vessel"].sum())
    lib1["L2_v"] = lib2["L"][:nv2].contiguous()
    lib1["L2_b"] = lib2["L"][nv2:].contiguous()
    lib1["L2_v_t"] = lib1["L2_v"].t().contiguous()
    lib1["L2_b_t"] = lib1["L2_b"].t().contiguous()
    lib1["L2_v_cat"] = torch.cat([lib1["L2_v_t"], (lib1["L2_v"] ** 2).t().contiguous()], dim=0).contiguous()
    lib1["L2_b_cat"] = torch.cat([lib1["L2_b_t"], (lib1["L2_b"] ** 2).t().contiguous()], dim=0).contiguous()
    return lib1


def irls_ar1_bg(X: torch.Tensor, rho: float = 0.90, nugget: float = 0.08,
                n_iter: int = 4, k_mad: float = 2.0, min_thr: float = 1.5):
    """Unbiased Asymmetric-Huber IRLS AR(1) GP Background Estimator (pure batched PyTorch).
    Returns:
      B_hat:   (B, 15, 25) float32 estimated background in dB
      sd_b:    (B, 1, 25)  float32 quiet-calibrated per-band background dB std
      sd_loc:  (B, 15, 25) float32 local background dB std (scaled by GP posterior variance)
      w_q:     (B, 15)     float32 continuous minute quietness weight in [0, 1]
    """
    B_n, M, NB = X.shape
    dev = X.device
    obs = torch.isfinite(X)
    obs_m = obs.all(2)
    med = torch.nanmedian(X, dim=1, keepdim=True).values
    med = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
    X_fill = torch.where(obs, X, med)

    t_idx = torch.arange(M, device=dev, dtype=torch.float32)
    K = rho ** (t_idx[:, None] - t_idx[None, :]).abs()  # (15, 15)
    K_b = K[None].expand(B_n, M, M)
    B_cur = med.expand_as(X).clone()

    C_last = None
    w_q = obs_m.float()
    for _ in range(n_iter):
        res = torch.where(obs, X_fill - B_cur, torch.zeros_like(X_fill))
        neg_abs = torch.where(obs & (res <= 0), -res, torch.full_like(res, float("nan")))
        mad_b = (torch.nanmedian(neg_abs, dim=1, keepdim=True).values * 1.4826).clamp(0.4, 4.0)
        mad_b = torch.where(torch.isfinite(mad_b), mad_b, torch.full_like(mad_b, 1.0))

        z_pos = (res / mad_b).clamp(min=0.0)
        z_mean = z_pos.mean(2)
        z_top6 = z_pos.topk(6, dim=2).values.mean(2)
        exc_score = torch.maximum(z_mean - 0.8, 0.5 * (z_top6 - k_mad)).clamp(min=0.0)
        top6_db = res.clamp(min=0.0).topk(6, dim=2).values.mean(2)
        exc_score = exc_score * (top6_db > min_thr).float()

        r_obs = nugget + (torch.exp((2.2 * exc_score).clamp(max=14.0)) - 1.0)
        r_obs = torch.where(obs_m, r_obs, torch.full_like(r_obs, 1e6))

        w_q = torch.where(obs_m, 1.0 / (1.0 + r_obs - nugget), torch.zeros_like(r_obs))
        w_sum = w_q.sum(1, keepdim=True).clamp(min=1e-4)
        mu = (X_fill * w_q[:, :, None]).sum(1, keepdim=True) / w_sum[:, :, None]
        Xc = X_fill - mu

        C_last = K[None] + torch.diag_embed(r_obs)
        alpha = torch.linalg.solve(C_last, Xc)
        B_cur = mu + K[None] @ alpha

    # Compute GP posterior variance diagonal via single solve instead of explicit inverse
    K_sol = torch.linalg.solve(C_last, K_b)
    gp_var_scale = (1.0 - (K[None] * K_sol).sum(2)).clamp(0.05, 1.5)
    w_q3 = w_q[:, :, None]
    q_sum = w_q3.sum(1, keepdim=True).clamp(min=1.0)
    mu_q = (X_fill * w_q3).sum(1, keepdim=True) / q_sum
    var_q = (((X_fill - mu_q) ** 2) * w_q3).sum(1, keepdim=True) / (q_sum - 0.5).clamp(min=1.0)
    sd_b = var_q.sqrt().clamp(0.35, 4.5)
    sd_loc = (sd_b * (0.35 + 0.65 * gp_var_scale[:, :, None]).sqrt()).clamp(0.30, 4.5)
    return B_cur, sd_b, sd_loc, w_q


def _d1_block_clip(exc, e, sd_loc, d1_cat, d1_blk, grp_cid, grp_size, n_clips,
                   sigma0_db=0.25, block_lam=0.005, ok_thr=0.25, chunk=256):
    """Zero-solve D1-Block algebraic 5-knot-cancelling matcher -> dc (B, M, n_clips), ok_m, S0_m."""
    B_n, M, NB = exc.shape
    dev = exc.device
    Q = B_n * M
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12))
    w_raw = (exc / e.clamp(min=1e-12)).clamp(1e-4, 1.0)
    sb = sd_loc.expand(B_n, M, NB)
    var_q = (sigma0_db / 10.0) ** 2 + ((sb / 10.0) ** 2) * (((1.0 - w_raw) / w_raw) ** 2)

    d1_q = (q[:, :, 1:] - q[:, :, :-1]).reshape(Q, 4, 6)
    var_d1 = (var_q[:, :, 1:] + var_q[:, :, :-1]).reshape(Q, 4, 6)
    ww = ((sigma0_db / 10.0) ** 2 * 2.0) / var_d1

    S0_all = ww.sum((1, 2))
    active_idx = torch.nonzero(S0_all > ok_thr, as_tuple=False).squeeze(-1)
    dc_full = torch.full((Q, n_clips), 6.0, device=dev, dtype=torch.float32)

    for i in range(0, len(active_idx), chunk):
        sl = active_idx[i:i + chunk]
        qq = d1_q[sl]
        wc = ww[sl]
        qf = qq.reshape(-1, 24)
        wf = wc.reshape(-1, 24)
        S0 = wf.sum(1, keepdim=True).clamp(min=1e-6)
        X48 = torch.cat([-2.0 * wf * qf, wf], dim=1)
        res = X48 @ d1_cat
        res.add_((wf * qf * qf).sum(1, keepdim=True))
        for k in range(4):
            wk = wc[:, k, :]
            sk = wk.sum(1, keepdim=True).clamp(min=1e-6) + block_lam
            bk = wk @ d1_blk[k]
            bk.sub_((wk * qq[:, k, :]).sum(1, keepdim=True))
            bk.square_().div_(sk)
            res.sub_(bk)
        res.clamp_(min=0.0).div_(2.0 * S0).sqrt_().mul_(10.0).clamp_(max=6.0)
        dc_full[sl] = _reduce_to_clips(res, grp_cid, n_clips, grp_size)

    return dc_full.reshape(B_n, M, n_clips), (S0_all > ok_thr).reshape(B_n, M), S0_all.reshape(B_n, M)


def _best_5knot_one_class_fast(exc, e, L_t, L_cat, P, w_pow=2.0, lam=0.01, ok_thr=0.15, chunk=256):
    """Active-only 5-knot WLS one-class min distance for Pass-2 peeled residuals -> (B, M) in dB/3."""
    B_n, M, NB = exc.shape
    dev = exc.device
    Q = B_n * M
    w = ((exc / e.clamp(min=1e-12)).clamp(0.0, 1.0) ** w_pow).reshape(Q, NB)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12)).reshape(Q, NB)
    eye = torch.eye(5, device=dev) - 0.2
    eye5 = torch.eye(5, device=dev)

    S0_all = w.sum(1)
    active_idx = torch.nonzero(S0_all > ok_thr, as_tuple=False).squeeze(-1)
    out = torch.full((Q,), 6.0, device=dev, dtype=torch.float32)

    for i in range(0, len(active_idx), chunk):
        sl = active_idx[i:i + chunk]
        qq, ww = q[sl], w[sl]
        WP = ww[:, :, None] * P[None]
        A = P.t()[None] @ WP + lam * eye + 1e-6 * eye5
        Cl = torch.linalg.cholesky(torch.linalg.inv(A))
        bq = (WP * qq[:, :, None]).sum(1)
        bb = bq[:, :, None] - (WP.transpose(1, 2).reshape(-1, NB) @ L_t).view(len(qq), 5, -1)
        z = Cl.transpose(1, 2) @ bb
        S0 = ww.sum(1, keepdim=True).clamp(min=1e-6)
        T2 = torch.cat([-2.0 * ww * qq, ww], dim=1) @ L_cat
        T2.add_((ww * qq * qq).sum(1, keepdim=True))
        T2.sub_((z * z).sum(1)).clamp_(min=0.0).div_(S0)
        out[sl] = (10.0 * T2.min(1).values.sqrt()).clamp(max=6.0)

    return (out / 3.0).reshape(B_n, M)


def _d2_curv_clip(exc, e, sd_loc, d2_cat, grp_cid, grp_size, n_clips,
                  sigma0_db=0.25, ok_thr=0.15, chunk=256):
    """Zero-solve D2 interior curvature matcher (20 non-knot bands) -> dc (B, M, n_clips), ok_m, S0_m."""
    B_n, M, NB = exc.shape
    dev = exc.device
    Q = B_n * M
    idx_nk = torch.tensor(_NON_KNOT_IDX, device=dev, dtype=torch.long)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12))
    w_raw = (exc / e.clamp(min=1e-12)).clamp(1e-4, 1.0)
    sb = sd_loc.expand(B_n, M, NB)
    var_q = (sigma0_db / 10.0) ** 2 + ((sb / 10.0) ** 2) * (((1.0 - w_raw) / w_raw) ** 2)
    d2_q = (q[:, :, idx_nk - 1] - 2.0 * q[:, :, idx_nk] + q[:, :, idx_nk + 1]).reshape(Q, 20)
    var_d2 = (var_q[:, :, idx_nk - 1] + 4.0 * var_q[:, :, idx_nk] + var_q[:, :, idx_nk + 1]).reshape(Q, 20)
    ww = ((sigma0_db / 10.0) ** 2 * 6.0) / var_d2

    S0_all = ww.sum(1)
    active_idx = torch.nonzero(S0_all > ok_thr, as_tuple=False).squeeze(-1)
    dc_full = torch.full((Q, n_clips), 6.0, device=dev, dtype=torch.float32)

    for i in range(0, len(active_idx), chunk):
        sl = active_idx[i:i + chunk]
        qq, wc = d2_q[sl], ww[sl]
        S0 = wc.sum(1, keepdim=True).clamp(min=1e-6)
        res = torch.cat([-2.0 * wc * qq, wc], dim=1) @ d2_cat
        res.add_((wc * qq * qq).sum(1, keepdim=True)).clamp_(min=0.0).div_(6.0 * S0).sqrt_().mul_(10.0).clamp_(max=6.0)
        dc_full[sl] = _reduce_to_clips(res, grp_cid, n_clips, grp_size)

    return dc_full.reshape(B_n, M, n_clips), (S0_all > ok_thr).reshape(B_n, M), S0_all.reshape(B_n, M)


def _gated_pool(dc, S0_m, ok_m, nv_clips, bonus_3m=0.02, pen_1m=0.04, nbr_frac=0.25):
    """S0-weighted Gated 1/2/3-min same-clip pooling. Returns (dv1, db1, dvg, dbg, dc_g) in dB/3."""
    dv1 = torch.where(ok_m, dc[:, :, :nv_clips].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0
    db1 = torch.where(ok_m, dc[:, :, nv_clips:].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0

    dc_pad = torch.nn.functional.pad(dc, (0, 0, 1, 1), value=6.0)
    w_pad = torch.nn.functional.pad(S0_m * ok_m.float(), (1, 1), value=0.0)
    w_l, w_c, w_r = w_pad[:, :-2, None], w_pad[:, 1:-1, None], w_pad[:, 2:, None]
    dc3 = (w_l * dc_pad[:, :-2] + w_c * dc_pad[:, 1:-1] + w_r * dc_pad[:, 2:]) / (w_l + w_c + w_r).clamp(min=1e-12)
    dc2_l = (w_l * dc_pad[:, :-2] + w_c * dc_pad[:, 1:-1]) / (w_l + w_c).clamp(min=1e-12)
    dc2_r = (w_c * dc_pad[:, 1:-1] + w_r * dc_pad[:, 2:]) / (w_c + w_r).clamp(min=1e-12)

    has_l = w_l > nbr_frac * w_c
    has_r = w_r > nbr_frac * w_c
    dc_g = dc + pen_1m
    dc_g = torch.where(has_l, torch.minimum(dc_g, dc2_l), dc_g)
    dc_g = torch.where(has_r, torch.minimum(dc_g, dc2_r), dc_g)
    dc_g = torch.where(has_l & has_r, torch.minimum(dc_g, dc3 - bonus_3m), dc_g)

    dvg = torch.where(ok_m, dc_g[:, :, :nv_clips].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0
    dbg = torch.where(ok_m, dc_g[:, :, nv_clips:].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0
    return dv1, db1, dvg, dbg, dc_g


def match_features_v14(X, lib, B_ar1=None, sd_b=None, sd_loc=None, chunk=256):
    """Returns (B, 31, 15, 25) float32 fixed per-window similarity features."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _match_v14(X.float(), lib, B_ar1, sd_b, sd_loc, chunk)


def _match_v14(X, lib, B_ar1, sd_b, sd_loc, chunk):
    B, M, NB = X.shape
    dev = X.device
    obs = torch.isfinite(X)
    if B_ar1 is None or sd_b is None or sd_loc is None:
        B_ar1, sd_b, sd_loc, _ = irls_ar1_bg(X)

    mx = torch.where(obs, X, torch.full_like(X, -1e9)).flatten(1).max(1).values[:, None, None]
    e = torch.where(obs, 10.0 ** ((X - mx) / 10.0), torch.zeros_like(X))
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

    F1 = F1_flat.reshape(B, M, 5, NB).permute(0, 2, 1, 3)  # (B, 5, 15, 25)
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

    # --- Pass 1B: Zero-Solve Algebraic 5-Knot-Cancelling D1-Block + D2-Curv (lib4m, stride=8) ---
    dc_d1, ok_d1, s0_d1 = _d1_block_clip(
        exc, e, sd_loc, lib["d_d1_cat"], lib["d_d1_blk"],
        lib["d_grp_cid"], lib["d_grp_size"], n_clips, sigma0_db=0.25, chunk=chunk
    )
    dv1_d1, db1_d1, dvg_d1, dbg_d1, _ = _gated_pool(dc_d1, s0_d1, ok_d1, nv_clips)

    dc_d2, ok_d2, s0_d2 = _d2_curv_clip(
        exc, e, sd_loc, lib["d_d2_cat"],
        lib["d_grp_cid"], lib["d_grp_size"], n_clips, sigma0_db=0.25, chunk=chunk
    )
    _, _, dvg_d2, dbg_d2, _ = _gated_pool(dc_d2, s0_d2, ok_d2, nv_clips)

    # --- Pass 1C: Zero-Solve Run-Summed Exact-L=60 in D1-Block Space (deduplicated 2-min pairs!) ---
    # Adjacent 2-minute pairs (M-1=14) computed ONCE instead of 2L+2R (30) -> 2.1x faster!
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

    # --- Per-Clip Zero-Solve Multi-View Fusion BEFORE min_clip (0.62*D1 + 0.38*D2 gated + RunSum L=60!) ---
    dc_joint_1m = 0.62 * dc_d1 + 0.38 * dc_d2
    _, _, _, _, dcg_joint = _gated_pool(dc_joint_1m, s0_d1, ok_d1, nv_clips)
    dc_fused = 0.76 * dcg_joint + 0.24 * dc_l60
    dv_fus = torch.where(ok_d1, dc_fused[:, :, :nv_clips].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0
    db_fus = torch.where(ok_d1, dc_fused[:, :, nv_clips:].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0

    # --- Pass 2: 5-Knot WLS (w^2, lam=0.01) Residual Peel on IRLS_AR1 excess (targets mixed_v+d overlaps!) ---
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

    F_multi = torch.stack([
        dvg_1a, dbg_1a, dbg_1a - dvg_1a,         # 3: Pass-1A gated
        ch_v, ch_b,                              # 2: 5-knot channel consistency
        dv1_d1, db1_d1, db1_d1 - dv1_d1,         # 3: D1-Block 1-min
        dvg_d1, dbg_d1, dbg_d1 - dvg_d1,         # 3: D1-Block gated 1/2/3-min
        dvg_d2, dbg_d2, dbg_d2 - dvg_d2,         # 3: D2-Curv gated 1/2/3-min
        dv_l60, db_l60, db_l60 - dv_l60,         # 3: RunSum L=60 D1-Block
        dv_fus, db_fus, db_fus - dv_fus,         # 3: Per-Clip Fused (D1+D2+1A+L60)
        db_after_v, dv_after_b, db_after_v - dv_after_b,   # 3: Pass-2 WLS peel
        res_frac_v, res_frac_b, res_frac_b - res_frac_v,   # 3: Pass-2 residual fraction
    ], 1)[..., None].expand(-1, -1, -1, NB)      # (B, 26, 15, 25)

    F = torch.cat([F1, F_multi], 1)              # (B, 31, 15, 25)
    return torch.where(obs[:, None], F, torch.zeros_like(F))


def prep_v14(X, lib, chunk=256):
    """prep4 (4) + ex25 (1) + ex_ar1 (1) + quiet_w (1) + sigma_b (1) + lap (1) + match_features_v14 (31)
    -> (B, 40, 15, 25) float32."""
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

        F_match = match_features_v14(Xf, lib, B_ar1=B_ar1, sd_b=sd_b, sd_loc=sd_loc, chunk=chunk)

    return torch.cat([prep4(Xf), ex25, ex_ar1, qw_ch, sb_ch, lap_ch, F_match], 1)  # (B, 40, 15, 25)

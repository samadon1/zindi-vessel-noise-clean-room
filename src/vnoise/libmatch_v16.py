"""v16 Clean Unbiased Overlap-Aware + SA-Continuity Fixed Per-Window Similarity (49 channels):
Drops v15's biased `_two_source_unmix` (which favored flatter decoy spectra under background noise)
while keeping 100% of the zero-extra-GEMM, strictly symmetric & unbiased gains:
  - Channels  0..39: Exact GPU-optimized `prep_v14` 40-ch stack (IRLS AR(1) GP + Pass-1A + D1-Block
                     + D2-Curv + RunSum L=60 D1-Block + Per-Clip Fusion + Pass-2 WLS Peel)
  - Channels 40..44: 5 TRUE 2D (15, 25) frequency-resolved overlap maps (3-Half D1+D2 gated dvg/dbg/margin,
                     3-Half 1-min margin, 4-Block D1 gated margin) — ZERO extra GEMMs, ZERO class bias!
  - Channels 45..46: 2 unbiased simultaneous overlap detectors (`split_gain`, `b_opp_gain`)
  - Channels 47..48: 2 unbiased SA-transient vs VTUAD inter-minute continuity detectors (`J_min`, `brk_min`)

100% compliant fixed per-window class-level similarity transform (no clip IDs output, no clip
reconstruction, no fitting on Test.csv; uses only declared public VTUAD v1.3.2 library).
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


build_library_v16 = build_library_v15


def match_features_v16(X, lib, B_ar1=None, sd_b=None, sd_loc=None, chunk=256):
    """Returns (B, 40, 15, 25) float32 unbiased fixed per-window similarity features (31 v14 + 9 unbiased v16)."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _match_v16(X.float(), lib, B_ar1, sd_b, sd_loc, chunk)


def _match_v16(X, lib, B_ar1, sd_b, sd_loc, chunk):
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

    # --- v16 Unbiased 2D Sub-Band Overlap Maps (5 channels) + Overlap/Continuity Detectors (4 channels) ---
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

    # 5 TRUE 2D (B, M, 25) frequency-resolved overlap maps
    map_dvg_h = _map_halves_to_25(dvg_h)
    map_dbg_h = _map_halves_to_25(dbg_h)
    map_diff_hg = map_dbg_h - map_dvg_h
    map_diff_h1 = _map_halves_to_25(db1_h - dv1_h)
    map_diff_bg = _map_blocks_to_25(dbg_b - dvg_b)
    F_2d = torch.stack([map_dvg_h, map_dbg_h, map_diff_hg, map_diff_h1, map_diff_bg], dim=1)  # (B, 5, 15, 25)

    # 2 Unbiased overlap detectors: split_gain & b_opp_gain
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

    # 2 Unbiased SA-transient vs VTUAD inter-minute continuity detectors
    brk_min, J_min = _clip_continuity(dc_joint_1m, ok_d1)
    J_ch = (J_min / 3.0).clamp(0.0, 2.0)
    brk_ch = (brk_min / 3.0).clamp(0.0, 1.0)

    F_multi = torch.stack([
        dvg_1a, dbg_1a, dbg_1a - dvg_1a,                   # 3: Pass-1A gated
        ch_v, ch_b,                                        # 2: 5-knot channel consistency
        dv1_d1, db1_d1, db1_d1 - dv1_d1,                   # 3: D1-Block 1-min
        dvg_d1, dbg_d1, dbg_d1 - dvg_d1,                   # 3: D1-Block gated
        dvg_d2, dbg_d2, dbg_d2 - dvg_d2,                   # 3: D2-Curv gated
        dv_l60, db_l60, db_l60 - dv_l60,                   # 3: RunSum L=60 D1-Block
        dv_fus, db_fus, db_fus - dv_fus,                   # 3: Per-Clip Fused
        db_after_v, dv_after_b, db_after_v - dv_after_b,   # 3: Pass-2 WLS peel
        res_frac_v, res_frac_b, res_frac_b - res_frac_v,   # 3: Pass-2 residual fraction
        split_gain, b_opp_gain, J_ch, brk_ch,              # 4: Unbiased overlap + SA-continuity
    ], 1)[..., None].expand(-1, -1, -1, NB)                # (B, 30, 15, 25)

    F = torch.cat([F1, F_multi, F_2d], 1)                  # (B, 40, 15, 25)
    return torch.where(obs[:, None], F, torch.zeros_like(F))


def prep_v16(X, lib, chunk=256):
    """prep4 (4) + ex25 (1) + ex_ar1 (1) + quiet_w (1) + sigma_b (1) + lap (1) + match_features_v16 (40)
    -> (B, 49, 15, 25) float32."""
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

        F_match = match_features_v16(Xf, lib, B_ar1=B_ar1, sd_b=sd_b, sd_loc=sd_loc, chunk=chunk)

    return torch.cat([prep4(Xf), ex25, ex_ar1, qw_ch, sb_ch, lap_ch, F_match], 1)  # (B, 49, 15, 25)

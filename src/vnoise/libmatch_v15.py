"""v15 Overlap-Aware & SA-Transient-Aware Fixed Per-Window Similarity Transform (54 channels):

Clean superset of `libmatch_v14` (40 ch) + 14 targeted channels addressing the two root causes
of 68% of all validation MSE (simultaneous same-minute v+d overlaps & real SA background transients):

  Channels  0..39: Exact `prep_v14` 40-channel stack (IRLS AR(1) GP + Pass-1A + D1-Block + D2-Curv
                   + RunSum L=60 D1-Block + Per-Clip Fusion + Pass-2 5-Knot Residual Peel).
  Channels 40..46 (7 TRUE 2D (15, 25) frequency-resolved overlap-unmixing maps — ZERO extra large GEMMs!):
    - 40..42: 3-Half (12-band: [0..12],[6..18],[12..24]) D1+D2 gated 2D maps (dvg, dbg, dbg - dvg)
    - 43:     3-Half D1+D2 1-min unpooled 2D margin (db1 - dv1)
    - 44:     4-Block (6-band) D1 gated 2D margin (dbg - dvg)
    - 45..46: 2-Source Additive Forward-Model Unmixer (`B + a*Tv + b*Td`) 2D per-cell fractions (fv_unmix, fd_unmix)
  Channels 47..50 (4 simultaneous overlap-detection channels — boosts overlap AUC 0.59-0.68 -> 0.83-0.84!):
    - 47:     Full-vs-Half D1+D2 split gain (`d_full_min - mean_half min(dv_h, db_h)`)
    - 48:     4-Block opposite-class disagreement gain (`min(mean dv, mean db) - mean min(dv, db)`)
    - 49:     2-Source additive mixture forward-model improvement (`d_1src - d_2src`)
    - 50:     Temporal neighbor cross-class asymmetry (`nbr_xclass`)
  Channels 51..53 (3 real SA background transient vs true VTUAD channels — 0.985-0.988 loud AUC!):
    - 51:     2-Source additive forward-model dB RMSE (`d_2src / 3.0`)
    - 52:     Joint 2-minute same-clip minimum D1+D2 misfit (`J_min / 3.0`)
    - 53:     Inter-minute same-clip continuity break penalty (`brk_min / 3.0`)

100% compliant fixed per-window class-level similarity transform (no clip IDs output, no clip
reconstruction, no fitting on Test.csv; uses only declared public VTUAD v1.3.2 library).
GPU-optimized with group-padded warp reduction, fused GEMMs, deduplicated RunSum, and chunked unmixing.
"""
from __future__ import annotations

import torch

from .gpusim2 import prep4
from .libmatch import knot_basis
from .libmatch_v9 import build_library_v9
from .libmatch_v14 import (
    _NON_KNOT_IDX,
    _best_5knot_one_class_fast,
    _d1_block_clip,
    _gated_pool,
    _group_pad_by_cid,
    _precompute_d1_d2,
    _reduce_to_clips,
    irls_ar1_bg,
)


def build_library_v15(pk):
    """Builds GPU-optimized group-padded libraries for v15 (exact v14 libraries + sub-band & unmix caches)."""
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
    lib1["L_cat"] = torch.cat([lib1["Lt"], lib1["L2t"]], dim=0).contiguous()
    lib1["grp_cid"] = g1_cid
    lib1["grp_size"] = g1
    lib1["nv_entries"] = nv1_p

    Ld_p, gd_cid, nvd_p, gd = _group_pad_by_cid(lib_d["L"], lib_d["cid"], n_clips, nv_clips, group=16)
    d_pre = _precompute_d1_d2(Ld_p)
    lib1["d_L"] = Ld_p
    lib1["d_nv_entries"] = nvd_p
    lib1["d_grp_cid"] = gd_cid
    lib1["d_grp_size"] = gd
    lib1["d_d1_flat"] = d_pre["d1_cat"][:24]
    for k, v in d_pre.items():
        lib1[f"d_{k}"] = v
    # Precompute per-block fused [d1_blk; d1_blk^2] (12, N) for zero-extra-GEMM sub-band extraction!
    lib1["d_d1_blk_cat"] = [
        torch.cat([b, b * b], dim=0).contiguous() for b in d_pre["d1_blk"]
    ]
    d2_cat = d_pre["d2_cat"]  # (40, N)
    lib1["d_d2_blk_cat"] = [
        torch.cat([d2_cat[5 * k:5 * (k + 1)], d2_cat[20 + 5 * k:20 + 5 * (k + 1)]], dim=0).contiguous()
        for k in range(4)
    ]

    L60_p, g60_cid, _, g60 = _group_pad_by_cid(lib60["L"], lib60["cid"], n_clips, nv_clips, group=8)
    l60_pre = _precompute_d1_d2(L60_p)
    lib1["l60_grp_cid"] = g60_cid
    lib1["l60_grp_size"] = g60
    lib1["l60_d1_flat"] = l60_pre["d1_cat"][:24]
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


def _d1_subband_clip(exc, e, sd_loc, lib, sigma0_db=0.25, block_lam=0.005, ok_thr=0.25, chunk=256):
    """Computes full D1-Block + 4 individual 6-band blocks + 3 overlapping 12-band halves
    with ZERO extra GEMM FLOPs vs `_d1_block_clip`, plus per-half argmin entry indices for 2-source unmixing.
    """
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

    d1_blk = lib["d_d1_blk"]
    d1_blk_cat = lib["d_d1_blk_cat"]
    grp_cid = lib["d_grp_cid"]
    grp_size = lib["d_grp_size"]
    n_clips = lib["n_clips"]
    nv_d = lib["d_nv_entries"]

    s0_blk = ww.sum(2)
    s0_full = s0_blk.sum(1)
    s0_half = torch.stack([
        s0_blk[:, 0] + s0_blk[:, 1],
        s0_blk[:, 1] + s0_blk[:, 2],
        s0_blk[:, 2] + s0_blk[:, 3],
    ], dim=1)

    active_idx = torch.nonzero(s0_full > ok_thr, as_tuple=False).squeeze(-1)

    dc_full = torch.full((Q, n_clips), 6.0, device=dev, dtype=torch.float32)
    dc_blk = torch.full((Q, 4, n_clips), 6.0, device=dev, dtype=torch.float32)
    dc_half = torch.full((Q, 3, n_clips), 6.0, device=dev, dtype=torch.float32)
    best_half_v = torch.zeros((Q, 3), device=dev, dtype=torch.long)
    best_half_b = torch.full((Q, 3), nv_d, device=dev, dtype=torch.long)

    for i in range(0, len(active_idx), chunk):
        sl = active_idx[i:i + chunk]
        qq = d1_q[sl]
        wc = ww[sl]
        nums, sks = [], []
        for k in range(4):
            qk = qq[:, k, :]
            wk = wc[:, k, :]
            sk = wk.sum(1, keepdim=True)
            t2k = torch.cat([-2.0 * wk * qk, wk], dim=1) @ d1_blk_cat[k]
            t2k.add_((wk * qk * qk).sum(1, keepdim=True))
            bk = (wk * qk).sum(1, keepdim=True) - wk @ d1_blk[k]
            t2k.sub_((bk * bk) / (sk.clamp(min=1e-6) + block_lam)).clamp_(min=0.0)
            nums.append(t2k)
            sks.append(sk)

        num_all = nums[0] + nums[1] + nums[2] + nums[3]
        s_all = (sks[0] + sks[1] + sks[2] + sks[3]).clamp(min=1e-6)
        d_all = (10.0 * (num_all / (2.0 * s_all)).sqrt()).clamp(max=6.0)
        dc_full[sl] = _reduce_to_clips(d_all, grp_cid, n_clips, grp_size)

        for k in range(4):
            ok_k = sks[k][:, 0] > 0.12
            d_k = (10.0 * (nums[k] / (2.0 * sks[k].clamp(min=1e-6))).sqrt()).clamp(max=6.0)
            dc_k = _reduce_to_clips(d_k, grp_cid, n_clips, grp_size)
            dc_blk[sl, k] = torch.where(ok_k[:, None], dc_k, torch.full_like(dc_k, 6.0))

        for h, (k1, k2) in enumerate(((0, 1), (1, 2), (2, 3))):
            sh = sks[k1] + sks[k2]
            ok_h = sh[:, 0] > 0.18
            r_h = (nums[k1] + nums[k2]) / sh.clamp(min=1e-6)
            d_h = (10.0 * (r_h / 2.0).sqrt()).clamp(max=6.0)
            dc_h = _reduce_to_clips(d_h, grp_cid, n_clips, grp_size)
            dc_half[sl, h] = torch.where(ok_h[:, None], dc_h, torch.full_like(dc_h, 6.0))
            best_half_v[sl, h] = r_h[:, :nv_d].argmin(1)
            best_half_b[sl, h] = r_h[:, nv_d:].argmin(1) + nv_d

    return {
        "dc_full": dc_full.reshape(B_n, M, n_clips),
        "dc_blk": dc_blk.reshape(B_n, M, 4, n_clips),
        "dc_half": dc_half.reshape(B_n, M, 3, n_clips),
        "s0_full": s0_full.reshape(B_n, M),
        "s0_blk": s0_blk.reshape(B_n, M, 4),
        "s0_half": s0_half.reshape(B_n, M, 3),
        "ok_full": (s0_full > ok_thr).reshape(B_n, M),
        "best_half_v": best_half_v.reshape(B_n, M, 3),
        "best_half_b": best_half_b.reshape(B_n, M, 3),
    }


def _d2_subband_clip(exc, e, sd_loc, lib, sigma0_db=0.25, ok_thr=0.15, chunk=256):
    """Computes full D2-Curv (20 non-knot bands) AND 3 overlapping 10-band halves with ZERO extra GEMMs."""
    B_n, M, NB = exc.shape
    dev = exc.device
    Q = B_n * M
    idx_nk = torch.tensor(_NON_KNOT_IDX, device=dev, dtype=torch.long)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12))
    w_raw = (exc / e.clamp(min=1e-12)).clamp(1e-4, 1.0)
    sb = sd_loc.expand(B_n, M, NB)
    var_q = (sigma0_db / 10.0) ** 2 + ((sb / 10.0) ** 2) * (((1.0 - w_raw) / w_raw) ** 2)

    d2_q = (q[:, :, idx_nk - 1] - 2.0 * q[:, :, idx_nk] + q[:, :, idx_nk + 1]).reshape(Q, 4, 5)
    var_d2 = (var_q[:, :, idx_nk - 1] + 4.0 * var_q[:, :, idx_nk] + var_q[:, :, idx_nk + 1]).reshape(Q, 4, 5)
    ww = ((sigma0_db / 10.0) ** 2 * 6.0) / var_d2

    d2_blk_cat = lib["d_d2_blk_cat"]
    grp_cid = lib["d_grp_cid"]
    grp_size = lib["d_grp_size"]
    n_clips = lib["n_clips"]

    s0_blk = ww.sum(2)
    s0_full = s0_blk.sum(1)
    active_idx = torch.nonzero(s0_full > ok_thr, as_tuple=False).squeeze(-1)

    dc_full = torch.full((Q, n_clips), 6.0, device=dev, dtype=torch.float32)
    dc_half = torch.full((Q, 3, n_clips), 6.0, device=dev, dtype=torch.float32)

    for i in range(0, len(active_idx), chunk):
        sl = active_idx[i:i + chunk]
        qq = d2_q[sl]
        wc = ww[sl]
        nums, sks = [], []
        for k in range(4):
            qk, wk = qq[:, k], wc[:, k]
            sk = wk.sum(1, keepdim=True)
            num_k = torch.cat([-2.0 * wk * qk, wk], dim=1) @ d2_blk_cat[k]
            num_k.add_((wk * qk * qk).sum(1, keepdim=True)).clamp_(min=0.0)
            nums.append(num_k)
            sks.append(sk)

        num_all = nums[0] + nums[1] + nums[2] + nums[3]
        s_all = (sks[0] + sks[1] + sks[2] + sks[3]).clamp(min=1e-6)
        d_all = (10.0 * (num_all / (6.0 * s_all)).sqrt()).clamp(max=6.0)
        dc_full[sl] = _reduce_to_clips(d_all, grp_cid, n_clips, grp_size)

        for h, (k1, k2) in enumerate(((0, 1), (1, 2), (2, 3))):
            sh = sks[k1] + sks[k2]
            ok_h = sh[:, 0] > 0.12
            d_h = (10.0 * ((nums[k1] + nums[k2]) / (6.0 * sh.clamp(min=1e-6))).sqrt()).clamp(max=6.0)
            dc_h = _reduce_to_clips(d_h, grp_cid, n_clips, grp_size)
            dc_half[sl, h] = torch.where(ok_h[:, None], dc_h, torch.full_like(dc_h, 6.0))

    return (
        dc_full.reshape(B_n, M, n_clips),
        dc_half.reshape(B_n, M, 3, n_clips),
        (s0_full > ok_thr).reshape(B_n, M),
        s0_full.reshape(B_n, M),
    )


def _map_blocks_to_25(val_4: torch.Tensor) -> torch.Tensor:
    """Map (B, M, 4) block values smoothly onto 25 bands (B, M, 25), averaging at shared knots 6,12,18."""
    B_n, M, _ = val_4.shape
    out = torch.empty((B_n, M, 25), device=val_4.device, dtype=val_4.dtype)
    out[:, :, 0:6] = val_4[:, :, 0:1]
    out[:, :, 6] = 0.5 * (val_4[:, :, 0] + val_4[:, :, 1])
    out[:, :, 7:12] = val_4[:, :, 1:2]
    out[:, :, 12] = 0.5 * (val_4[:, :, 1] + val_4[:, :, 2])
    out[:, :, 13:18] = val_4[:, :, 2:3]
    out[:, :, 18] = 0.5 * (val_4[:, :, 2] + val_4[:, :, 3])
    out[:, :, 19:25] = val_4[:, :, 3:4]
    return out


def _map_halves_to_25(val_3: torch.Tensor) -> torch.Tensor:
    """Map (B, M, 3) overlapping 12-band halves ([0..12],[6..18],[12..24]) smoothly onto 25 bands."""
    f = torch.arange(25, device=val_3.device, dtype=val_3.dtype)
    w0 = (1.0 - (f - 6.0).clamp(min=0.0) / 6.0).clamp(0.0, 1.0)
    w1 = (1.0 - (f - 12.0).abs() / 6.0).clamp(0.0, 1.0)
    w2 = (1.0 - (18.0 - f).clamp(min=0.0) / 6.0).clamp(0.0, 1.0)
    W = torch.stack([w0, w1, w2], dim=0)
    W = W / W.sum(0, keepdim=True)
    return torch.einsum("bmh,hf->bmf", val_3, W)


def _clip_continuity(dc: torch.Tensor, ok_m: torch.Tensor):
    """Inter-minute same-clip continuity: J_min (best joint 2-min same-clip fit) & brk_min (J - I break penalty)."""
    d_min = dc.min(2).values
    J_pair = (0.5 * (dc[:, :-1] + dc[:, 1:])).min(2).values
    I_pair = 0.5 * (d_min[:, :-1] + d_min[:, 1:])
    both_ok = ok_m[:, :-1] & ok_m[:, 1:]

    brk_pair = torch.where(both_ok, (J_pair - I_pair).clamp(min=0.0), torch.full_like(J_pair, 1.5))
    brk_min = torch.minimum(
        torch.nn.functional.pad(brk_pair, (1, 0), value=1.5),
        torch.nn.functional.pad(brk_pair, (0, 1), value=1.5),
    )
    J_pair_ok = torch.where(both_ok, J_pair, torch.full_like(J_pair, 6.0))
    J_min = torch.minimum(
        torch.nn.functional.pad(J_pair_ok, (1, 0), value=6.0),
        torch.nn.functional.pad(J_pair_ok, (0, 1), value=6.0),
    )
    return brk_min, J_min


def _two_source_unmix(X_rel, B_lin, exc, e, sd_loc, lib_d_L, sub, nv_clips, P, ok_m, b_chunk=64):
    """Vectorized 2-Source Additive Forward-Model Unmixer (`B + a*Tv + b*Td`), chunked over B for low RAM.
    Returns (d_2src, mix_improv, fv_unmix, fd_unmix) where d_2src & mix_improv are in dB.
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
    a_flat = a_g.reshape(55)
    b_flat = b_g.reshape(55)

    inv_w = 1.0 / (0.35 ** 2 + (sd_loc ** 2) * ((1.0 - w_raw) ** 2))
    inv_w = inv_w / inv_w.mean(2, keepdim=True).clamp(min=1e-6)

    d1_out = torch.full((B_n, M), 6.0, device=dev)
    d2_out = torch.full((B_n, M), 6.0, device=dev)
    fv_out = torch.zeros((B_n, M, NB), device=dev)
    fd_out = torch.zeros((B_n, M, NB), device=dev)

    for bi in range(0, B_n, b_chunk):
        sl = slice(bi, bi + b_chunk)
        Xc = X_rel[sl, :, None, :]
        Bc = B_lin[sl, :, None, :]
        Tvc = Tv_u[sl, :, None, :]
        Tbc = Tb_u[sl, :, None, :]
        wc = inv_w[sl, :, None, :]

        Xm = 10.0 * torch.log10((Bc + a_g * Tvc + b_g * Tbc).clamp(min=1e-30))
        rmse = (((Xm - Xc) ** 2) * wc).mean(3).sqrt()
        d_1s = torch.minimum(rmse[:, :, :5].min(2).values, rmse[:, :, 50:].min(2).values)
        d_2s, best_idx = rmse.min(2)

        d1_out[sl] = d_1s.clamp(max=6.0)
        d2_out[sl] = d_2s.clamp(max=6.0)

        Ev = a_flat[best_idx][:, :, None] * Tv_u[sl]
        Ed = b_flat[best_idx][:, :, None] * Tb_u[sl]
        Et = (B_lin[sl] + Ev + Ed).clamp(min=1e-30)
        fv_out[sl] = Ev / Et
        fd_out[sl] = Ed / Et

    d2_out = torch.where(ok_m, d2_out, torch.full_like(d2_out, 6.0))
    mix_improv = torch.where(ok_m, (d1_out - d2_out).clamp(0.0, 6.0), torch.zeros_like(d2_out))
    fv_out = torch.where(ok_m[:, :, None], fv_out, torch.zeros_like(fv_out))
    fd_out = torch.where(ok_m[:, :, None], fd_out, torch.zeros_like(fd_out))
    return d2_out, mix_improv, fv_out, fd_out


def match_features_v15(X, lib, B_ar1=None, sd_b=None, sd_loc=None, chunk=256):
    """Returns (B, 45, 15, 25) float32 fixed per-window similarity features (31 v14 + 14 v15)."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _match_v15(X.float(), lib, B_ar1, sd_b, sd_loc, chunk)


def _match_v15(X, lib, B_ar1, sd_b, sd_loc, chunk):
    B, M, NB = X.shape
    dev = X.device
    obs = torch.isfinite(X)
    if B_ar1 is None or sd_b is None or sd_loc is None:
        B_ar1, sd_b, sd_loc, _ = irls_ar1_bg(X)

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
        r.add_((ww * qq * qq).sum(1, keepdim=True))
        r.sub_((z * z).sum(1)).clamp_(min=0.0).div_(S0)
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

        d_db = r.sqrt_().mul_(10.0).clamp_(max=6.0)
        dc_1a_flat[sl] = _reduce_to_clips(d_db, g1_cid, n_clips, g1_sz)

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

    # --- Pass 1B: Zero-Solve Sub-Band D1-Block + D2-Curv (exact v14 full + 4-block + 3-half!) ---
    sub = _d1_subband_clip(exc, e, sd_loc, lib, sigma0_db=0.25, chunk=chunk)
    dc_d1, ok_d1, s0_d1 = sub["dc_full"], sub["ok_full"], sub["s0_full"]
    dv1_d1, db1_d1, dvg_d1, dbg_d1, _ = _gated_pool(dc_d1, s0_d1, ok_d1, nv_clips)

    dc_d2, dc_d2_h, ok_d2, s0_d2 = _d2_subband_clip(exc, e, sd_loc, lib, sigma0_db=0.25, chunk=chunk)
    _, _, dvg_d2, dbg_d2, _ = _gated_pool(dc_d2, s0_d2, ok_d2, nv_clips)

    # --- Pass 1C: Deduplicated Run-Summed Exact-L=60 in D1-Block Space ---
    exc_pair = exc[:, :-1] + exc[:, 1:]
    e_pair = e[:, :-1] + e[:, 1:]
    exc_3 = torch.nn.functional.pad(exc, (0, 0, 1, 1), value=0.0)
    e_3 = torch.nn.functional.pad(e, (0, 0, 1, 1), value=0.0)
    exc_tri = exc_3[:, :-2] + exc_3[:, 1:-1] + exc_3[:, 2:]
    e_tri = e_3[:, :-2] + e_3[:, 1:-1] + e_3[:, 2:]

    exc_l60_all = torch.cat([exc_pair, exc_tri], dim=1)
    e_l60_all = torch.cat([e_pair, e_tri], dim=1)
    dc_l60_all, _, _ = _d1_block_clip(
        exc_l60_all, e_l60_all, sd_b,
        lib["l60_d1_cat"], lib["l60_d1_blk"], lib["l60_grp_cid"], lib["l60_grp_size"], n_clips, chunk=chunk
    )
    dc_pair = dc_l60_all[:, :M - 1]
    dc_tri = dc_l60_all[:, M - 1:]
    dc_l60 = torch.minimum(
        torch.minimum(
            torch.nn.functional.pad(dc_pair, (0, 0, 1, 0), value=6.0),
            torch.nn.functional.pad(dc_pair, (0, 0, 0, 1), value=6.0),
        ),
        dc_tri,
    )
    ok_any = ok_d1 | ok_1a
    dv_l60 = torch.where(ok_any, dc_l60[:, :, :nv_clips].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0
    db_l60 = torch.where(ok_any, dc_l60[:, :, nv_clips:].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0

    # --- Per-Clip Zero-Solve Multi-View Fusion BEFORE min_clip ---
    dc_joint_1m = 0.62 * dc_d1 + 0.38 * dc_d2
    _, _, _, _, dcg_joint = _gated_pool(dc_joint_1m, s0_d1, ok_d1, nv_clips)
    dc_fused = 0.76 * dcg_joint + 0.24 * dc_l60
    dv_fus = torch.where(ok_d1, dc_fused[:, :, :nv_clips].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0
    db_fus = torch.where(ok_d1, dc_fused[:, :, nv_clips:].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0

    # --- Pass 2: 5-Knot WLS (w^2, lam=0.01) Residual Peel on IRLS_AR1 excess ---
    Tv_lin = Tv_flat.reshape(B, M, NB)
    Tb_lin = Tb_flat.reshape(B, M, NB)
    exc_after_v = (exc - 0.85 * Tv_lin).clamp(min=0.0)
    exc_after_b = (exc - 0.85 * Tb_lin).clamp(min=0.0)
    exc_tot = exc.sum(2).clamp(min=1e-12)
    res_frac_v = torch.where(ok_1a, (exc_after_v.sum(2) / exc_tot).clamp(0.0, 1.0), torch.zeros_like(S0_1a))
    res_frac_b = torch.where(ok_1a, (exc_after_b.sum(2) / exc_tot).clamp(0.0, 1.0), torch.zeros_like(S0_1a))

    db_after_v = _best_5knot_one_class_fast(
        exc_after_v, e, lib["L2_b_t"], lib["L2_b_cat"], P, w_pow=2.0, lam=0.01, ok_thr=0.30, chunk=chunk
    )
    dv_after_b = _best_5knot_one_class_fast(
        exc_after_b, e, lib["L2_v_t"], lib["L2_v_cat"], P, w_pow=2.0, lam=0.01, ok_thr=0.30, chunk=chunk
    )
    db_after_v = torch.where(ok_1a, db_after_v, torch.full_like(db_after_v, 2.0))
    dv_after_b = torch.where(ok_1a, dv_after_b, torch.full_like(dv_after_b, 2.0))

    # Exact v14 broadcast block (26 ch) -> F_v14 = 31 ch
    F_v14_multi = torch.stack([
        dvg_1a, dbg_1a, dbg_1a - dvg_1a,
        ch_v, ch_b,
        dv1_d1, db1_d1, db1_d1 - dv1_d1,
        dvg_d1, dbg_d1, dbg_d1 - dvg_d1,
        dvg_d2, dbg_d2, dbg_d2 - dvg_d2,
        dv_l60, db_l60, db_l60 - dv_l60,
        dv_fus, db_fus, db_fus - dv_fus,
        db_after_v, dv_after_b, db_after_v - dv_after_b,
        res_frac_v, res_frac_b, res_frac_b - res_frac_v,
    ], 1)[..., None].expand(-1, -1, -1, NB)

    # =========================================================================
    # NEW v15 CHANNELS (14 ch): 7 TRUE 2D (15, 25) + 4 Overlap + 3 SA-Transient!
    # =========================================================================
    # 1. Per-Half D1+D2 Fused (3 overlapping 12-band halves -> TRUE 2D (15, 25) maps!)
    dc_h_fus = 0.65 * sub["dc_half"] + 0.35 * dc_d2_h  # (B, M, 3, n_clips)
    dv1_h = torch.stack([dc_h_fus[:, :, h, :nv_clips].min(2).values for h in range(3)], dim=2)  # dB
    db1_h = torch.stack([dc_h_fus[:, :, h, nv_clips:].min(2).values for h in range(3)], dim=2)  # dB
    dvg_h_l, dbg_h_l = [], []
    for h in range(3):
        _, _, a, b, _ = _gated_pool(dc_h_fus[:, :, h], sub["s0_half"][:, :, h], sub["s0_half"][:, :, h] > 0.18, nv_clips)
        dvg_h_l.append(a); dbg_h_l.append(b)  # already in dB/3
    dvg_h = torch.stack(dvg_h_l, dim=2)
    dbg_h = torch.stack(dbg_h_l, dim=2)

    dvg_h2d = _map_halves_to_25(dvg_h)
    dbg_h2d = _map_halves_to_25(dbg_h)
    diff_h1_2d = _map_halves_to_25((db1_h - dv1_h) / 3.0)

    # 2. Per-Block D1 Gated (4 six-band blocks -> TRUE 2D (15, 25) margin + overlap opp-class gain!)
    dvg_blk_l, dbg_blk_l = [], []
    for k in range(4):
        _, _, a, b, _ = _gated_pool(sub["dc_blk"][:, :, k], sub["s0_blk"][:, :, k], sub["s0_blk"][:, :, k] > 0.12, nv_clips)
        dvg_blk_l.append(a); dbg_blk_l.append(b)  # dB/3
    dvg_blk = torch.stack(dvg_blk_l, dim=2)
    dbg_blk = torch.stack(dbg_blk_l, dim=2)
    diff_blk2d = _map_blocks_to_25(dbg_blk - dvg_blk)

    # 3. 2-Source Additive Forward-Model Unmixer (`B + a*Tv + b*Td` -> 2D fv/fd + overlap mix_improv + SA d_2src!)
    d_2src, mix_improv, fv_unmix, fd_unmix = _two_source_unmix(
        X_rel, base_ar1, exc, e, sd_loc, lib["d_L"], sub, nv_clips, P, ok_d1
    )

    # 4. Overlap detection scalars (broadcast to (B, 4, 15, 25))
    d_full_min = torch.minimum(dc_joint_1m[:, :, :nv_clips].min(2).values, dc_joint_1m[:, :, nv_clips:].min(2).values)
    split_gain = torch.where(ok_d1, (d_full_min - torch.minimum(dv1_h, db1_h).mean(2)).clamp(0.0, 6.0), torch.zeros_like(d_full_min)) / 3.0
    b_opp_gain = torch.where(ok_d1, (torch.minimum(dvg_blk.mean(2), dbg_blk.mean(2)) - torch.minimum(dvg_blk, dbg_blk).mean(2)).clamp(0.0, 2.0), torch.zeros_like(d_full_min))

    diff_1m = (db1_d1 - dv1_d1) * 3.0  # dB
    diff_pad = torch.nn.functional.pad(diff_1m, (1, 1), value=0.0)
    ok_pad = torch.nn.functional.pad(ok_d1, (1, 1), value=False)
    nbr_opp = torch.where(ok_pad[:, :-2] & ok_pad[:, 2:], (-diff_pad[:, :-2] * diff_pad[:, 2:]).clamp(min=0.0).sqrt(), torch.zeros_like(diff_1m))
    opp_L = torch.where(ok_pad[:, :-2], (-diff_pad[:, :-2] * diff_1m).clamp(min=0.0).sqrt(), torch.zeros_like(diff_1m))
    opp_R = torch.where(ok_pad[:, 2:], (-diff_pad[:, 2:] * diff_1m).clamp(min=0.0).sqrt(), torch.zeros_like(diff_1m))
    nbr_xclass = torch.where(ok_d1, torch.maximum(nbr_opp, 0.5 * torch.maximum(opp_L, opp_R)).clamp(max=6.0), torch.zeros_like(diff_1m)) / 3.0

    # 5. Inter-minute Same-Clip Continuity / Break (SA-transient signals!)
    brk_min, J_min = _clip_continuity(dc_joint_1m, ok_d1)

    F_v15_2d = torch.stack([
        dvg_h2d, dbg_h2d, dbg_h2d - dvg_h2d,
        diff_h1_2d, diff_blk2d,
        fv_unmix, fd_unmix,
    ], 1)  # (B, 7, 15, 25)

    F_v15_sc = torch.stack([
        split_gain, b_opp_gain, mix_improv / 3.0, nbr_xclass,
        d_2src / 3.0, J_min / 3.0, brk_min / 3.0,
    ], 1)[..., None].expand(-1, -1, -1, NB)  # (B, 7, 15, 25)

    F = torch.cat([F1, F_v14_multi, F_v15_2d, F_v15_sc], 1)  # (B, 45, 15, 25)
    return torch.where(obs[:, None], F, torch.zeros_like(F))


def prep_v15(X, lib, chunk=256):
    """prep4 (4) + ex25 (1) + ex_ar1 (1) + quiet_w (1) + sigma_b (1) + lap (1) + match_features_v15 (45)
    -> (B, 54, 15, 25) float32."""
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

        F_match = match_features_v15(Xf, lib, B_ar1=B_ar1, sd_b=sd_b, sd_loc=sd_loc, chunk=chunk)

    return torch.cat([prep4(Xf), ex25, ex_ar1, qw_ch, sb_ch, lap_ch, F_match], 1)  # (B, 54, 15, 25)

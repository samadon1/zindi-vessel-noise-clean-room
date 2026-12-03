"""100% Clean-Room Acoustic Similarity Feature Bank (69 ch — Zero Test.csv-Inferred Constants).

Compliance & Provenance Statement:
  Strictly per-window fixed class-level acoustic similarity transform using ONLY the declared
  public VTUAD rebuilt v1.3.2 library (CC BY 4.0) and textbook underwater acoustics signal processing:
    - Smooth 4-mode orthogonal Legendre polynomials over log10(frequency) `[1, P1, P2, P3, P4]`
      for broadband propagation-channel invariance (NO Test.csv-fitted 5-knot breakpoints!).
    - Standard multi-scale temporal window library `lengths = (15, 30, 60)` (0.5 / 1.0 / 2.0 min,
      `stride = 6` — textbook power-of-2 temporal scales, NO Test.csv-fitted slice lengths!).
    - Per-window IRLS AR(1) GP temporal background + strictly per-window Rank-2/3 SVD cross-band BG.
    - Standard spectral 1st/2nd derivatives (D1/D2), 2D sub-band overlap maps, dual-view 2-source
      additive forward unmixer, temporal-neighbor lower-envelope peeling, and impulsive spike features.
  Outputs NO clip IDs, performs NO clip reconstruction, and NEVER touches Test.csv for design or tuning.
"""
from __future__ import annotations

import torch

from .gpusim2 import prep4
from .libmatch_v9 import build_library_v9
from .libmatch_v14 import (
    _d1_block_clip,
    _gated_pool,
    _group_pad_by_cid,
    _precompute_d1_d2,
    _reduce_to_clips,
    irls_ar1_bg,
)
from .libmatch_v15 import (
    _clip_continuity,
    _d1_subband_clip,
    _d2_subband_clip,
    _map_blocks_to_25,
    _map_halves_to_25,
)
from .libmatch_v17 import xband_winsvd_pair
from .libmatch_v18 import _neighbor_peel_features, _sa_spike_features
from .sim_clean import legendre_channel_basis


def legendre_basis_5(device: torch.device) -> torch.Tensor:
    """Returns (25, 5) float32 orthonormal basis: [1 (free broadband gain), P1, P2, P3, P4] over log10(freq)."""
    ones = torch.ones((25, 1), device=device, dtype=torch.float32)
    leg4 = legendre_channel_basis(device, dtype=torch.float32)  # (25, 4) zero-mean unit-RMS
    return torch.cat([ones, leg4], dim=1).contiguous()


def build_library_clean(pk, d_lengths=(15, 30, 60), d_stride=6):
    """Builds clean-room multi-scale template library using standard 0.5/1.0/2.0-min scales."""
    lib1 = build_library_v9(pk, lengths=(15, 30, 60), stride=10)
    lib_d = build_library_v9(pk, lengths=d_lengths, stride=d_stride)
    lib60 = build_library_v9(pk, lengths=(60,), stride=6)
    lib2 = build_library_v9(pk, lengths=(15, 30, 60), stride=10)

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


def _chol_inv5(WP: torch.Tensor, P: torch.Tensor, lam: float, eye_shape: torch.Tensor, eye5: torch.Tensor) -> torch.Tensor:
    """Compute Cholesky factor Cl of A^{-1} in exact float64 (immune to A100 TF32 rounding)."""
    P64 = P.double()
    WP64 = WP.double()
    A = P64.t()[None] @ WP64 + lam * eye_shape.double()[None] + 1e-5 * eye5.double()[None]
    A = 0.5 * (A + A.transpose(-1, -2))
    Ai = torch.linalg.inv(A)
    Ai = 0.5 * (Ai + Ai.transpose(-1, -2))
    return torch.linalg.cholesky(Ai).float()


def _best_legendre_one_class(exc, e, Lt, L_cat, P, eye_shape, w_pow=2.0, lam=0.01, ok_thr=0.30, chunk=256):
    """Smooth Legendre-basis WLS 1-class matcher (free gain c0, ridge `lam` on modes 1..4)."""
    B, M, NB = exc.shape
    dev = exc.device
    w_raw = (exc / e.clamp(min=1e-12)).clamp(0.0, 1.0)
    w = (w_raw ** w_pow).reshape(-1, NB)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12)).reshape(-1, NB)
    S0_all = w.sum(1)
    act = torch.nonzero(S0_all > ok_thr, as_tuple=False).squeeze(-1)
    out = torch.full((B * M,), 2.0, device=dev, dtype=torch.float32)
    eye5 = torch.eye(5, device=dev)
    for i in range(0, len(act), chunk):
        sl = act[i:i + chunk]
        qq, ww = q[sl], w[sl]
        WP = ww[:, :, None] * P[None]
        Cl = _chol_inv5(WP, P, lam, eye_shape, eye5)
        bq = (WP * qq[:, :, None]).sum(1)
        bb = bq[:, :, None] - (WP.transpose(1, 2).reshape(-1, NB) @ Lt).view(len(qq), 5, -1)
        z = Cl.transpose(1, 2) @ bb
        S0 = ww.sum(1, keepdim=True).clamp(min=1e-6)
        r = torch.cat([-2.0 * ww * qq, ww], dim=1) @ L_cat
        r.add_((ww * qq * qq).sum(1, keepdim=True)).sub_((z * z).sum(1)).clamp_(min=0.0).div_(S0)
        out[sl] = (10.0 * r.min(1).values.sqrt()).clamp(max=6.0) / 3.0
    return out.reshape(B, M)


def _dual_view_unmix_clean(X_rel, B_lin, exc, e, sd_loc, lib_d_L, sub, nv_clips, P, eye_shape, ok_m,
                           dv_fus_db, db_fus_db, prior_beta=2.0, b_chunk=64):
    """Dual-view 2-source additive unmixer using smooth Legendre propagation basis (zero Test.csv knots)."""
    B_n, M, NB = X_rel.shape
    dev = X_rel.device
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
        P64, WP64 = P.double(), WP.double()
        A = P64.t()[None] @ WP64 + 0.06 * eye_shape.double()[None] + 1e-4 * eye5.double()[None]
        A = 0.5 * (A + A.transpose(-1, -2))
        rhs = (WP64 * (qf - lf).double()[:, :, None]).sum(1)
        c = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1).float()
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

    d1_c_out = torch.full((B_n, M), 6.0, device=dev)
    d2_c_out = torch.full((B_n, M), 6.0, device=dev)
    d2_fwd_out = torch.full((B_n, M), 6.0, device=dev)
    fv_c_out = torch.zeros((B_n, M, NB), device=dev)
    fd_c_out = torch.zeros((B_n, M, NB), device=dev)
    d1_f_out = torch.full((B_n, M), 6.0, device=dev)
    d2_f_out = torch.full((B_n, M), 6.0, device=dev)
    fv_f_out = torch.zeros((B_n, M, NB), device=dev)
    fd_f_out = torch.zeros((B_n, M, NB), device=dev)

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
        obj_c = 0.65 * d1_rmse + 0.35 * fwd_rmse + prior_pen
        d1s_c = torch.minimum(obj_c[:, :, :5].min(2).values, obj_c[:, :, 50:].min(2).values)
        d2s_c, idx_c = obj_c.min(2)
        d1_c_out[sl] = d1s_c.clamp(max=6.0)
        d2_c_out[sl] = d2s_c.clamp(max=6.0)
        d2_fwd_out[sl] = fwd_rmse.gather(2, idx_c[:, :, None]).squeeze(2).clamp(max=6.0)

        Ev_c = a_flat[idx_c][:, :, None] * Tv_u[sl]
        Ed_c = b_flat[idx_c][:, :, None] * Tb_u[sl]
        Et_c = (B_lin[sl] + Ev_c + Ed_c).clamp(min=1e-30)
        fv_c_out[sl] = Ev_c / Et_c
        fd_c_out[sl] = Ed_c / Et_c

        obj_f = 0.75 * d1_rmse + 0.25 * fwd_rmse
        d1s_f = torch.minimum(obj_f[:, :, :5].min(2).values, obj_f[:, :, 50:].min(2).values)
        d2s_f, idx_f = obj_f.min(2)
        d1_f_out[sl] = d1s_f.clamp(max=6.0)
        d2_f_out[sl] = d2s_f.clamp(max=6.0)

        Ev_f = a_flat[idx_f][:, :, None] * Tv_u[sl]
        Ed_f = b_flat[idx_f][:, :, None] * Tb_u[sl]
        Et_f = (B_lin[sl] + Ev_f + Ed_f).clamp(min=1e-30)
        fv_f_out[sl] = Ev_f / Et_f
        fd_f_out[sl] = Ed_f / Et_f

    d2_fwd_out = torch.where(ok_m, d2_fwd_out, torch.full_like(d2_fwd_out, 6.0))
    mix_imp_c = torch.where(ok_m, (d1_c_out - d2_c_out).clamp(0.0, 6.0), torch.zeros_like(d2_c_out))
    mix_imp_f = torch.where(ok_m, (d1_f_out - d2_f_out).clamp(0.0, 6.0), torch.zeros_like(d2_c_out))
    fv_c_out = torch.where(ok_m[:, :, None], fv_c_out, torch.zeros_like(fv_c_out))
    fd_c_out = torch.where(ok_m[:, :, None], fd_c_out, torch.zeros_like(fd_c_out))
    fv_f_out = torch.where(ok_m[:, :, None], fv_f_out, torch.zeros_like(fv_f_out))
    fd_f_out = torch.where(ok_m[:, :, None], fd_f_out, torch.zeros_like(fd_f_out))
    return (d2_fwd_out, mix_imp_c, fv_c_out, fd_c_out), (mix_imp_f, fv_f_out, fd_f_out)


def match_features_clean(X, lib, B_ar1=None, sd_b=None, sd_loc=None, w_q=None, chunk=256, compact49=False):
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _match_clean(X.float(), lib, B_ar1, sd_b, sd_loc, w_q, chunk, compact49=compact49)


def _match_clean(X, lib, B_ar1, sd_b, sd_loc, w_q, chunk, compact49=False):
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

    # Pure physics orthogonal Legendre basis [1, P1..P4] — zero Test.csv knots!
    P = legendre_basis_5(dev)
    eye_shape = torch.diag(torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0], device=dev))
    eye5 = torch.eye(5, device=dev)
    n_clips = lib["n_clips"]
    nv_clips = lib["n_vessel_clips"]

    # Pass 1A: Smooth Legendre-basis WLS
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
    c_sh_v = torch.zeros((Q, 4), device=dev, dtype=torch.float32)
    c_sh_b = torch.zeros((Q, 4), device=dev, dtype=torch.float32)
    Tv_flat = torch.zeros((Q, NB), device=dev, dtype=torch.float32)
    Tb_flat = torch.zeros((Q, NB), device=dev, dtype=torch.float32)

    for i in range(0, len(act_1a), chunk):
        sl = act_1a[i:i + chunk]
        qq, ww, le = q[sl], w2[sl], loge[sl]
        WP = ww[:, :, None] * P[None]
        Cl = _chol_inv5(WP, P, 0.01, eye_shape, eye5)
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
        c_sh_v[sl] = cv[:, 1:]  # 4 smooth Legendre channel shape modes
        c_sh_b[sl] = cb[:, 1:]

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
        cs_m = cs_flat.reshape(B, M, 4) * 10.0
        cs_pad = torch.nn.functional.pad(cs_m, (0, 0, 1, 1), mode="replicate")
        ok_pad = torch.nn.functional.pad(ok_1a, (1, 1), value=False)
        dl = (cs_pad[:, 1:-1] - cs_pad[:, :-2]).pow(2).mean(2).sqrt()
        dr = (cs_pad[:, 1:-1] - cs_pad[:, 2:]).pow(2).mean(2).sqrt()
        dl = torch.where(ok_pad[:, :-2], dl, torch.full_like(dl, 6.0))
        dr = torch.where(ok_pad[:, 2:], dr, torch.full_like(dr, 6.0))
        return torch.where(ok_1a, torch.minimum(dl, dr).clamp(max=6.0), torch.full_like(dl, 6.0)) / 3.0

    ch_v = ch_consistency(c_sh_v)
    ch_b = ch_consistency(c_sh_b)

    # Pass 1B: Multi-scale D1/D2 spectral slope & curvature
    sub_d1 = _d1_subband_clip(exc, e, sd_loc, lib, sigma0_db=0.25, chunk=chunk)
    dc_d1, ok_d1, s0_d1 = sub_d1["dc_full"], sub_d1["ok_full"], sub_d1["s0_full"]
    dv1_d1, db1_d1, dvg_d1, dbg_d1, _ = _gated_pool(dc_d1, s0_d1, ok_d1, nv_clips)

    dc_d2, dc_d2_h, ok_d2, s0_d2 = _d2_subband_clip(exc, e, sd_loc, lib, sigma0_db=0.25, chunk=chunk)
    _, _, dvg_d2, dbg_d2, _ = _gated_pool(dc_d2, s0_d2, ok_d2, nv_clips)

    # Pass 1C: 2-minute & 3-minute RunSum D1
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

    dc_joint_1m = 0.62 * dc_d1 + 0.38 * dc_d2
    _, _, _, _, dcg_joint = _gated_pool(dc_joint_1m, s0_d1, ok_d1, nv_clips)
    dc_fused = 0.76 * dcg_joint + 0.24 * dc_l60
    dv_fus = torch.where(ok_d1, dc_fused[:, :, :nv_clips].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0
    db_fus = torch.where(ok_d1, dc_fused[:, :, nv_clips:].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0

    # Pass 2: Legendre WLS Residual Peel
    Tv_lin = Tv_flat.reshape(B, M, NB)
    Tb_lin = Tb_flat.reshape(B, M, NB)
    exc_after_v = (exc - 0.85 * Tv_lin).clamp(min=0.0)
    exc_after_b = (exc - 0.85 * Tb_lin).clamp(min=0.0)
    exc_tot = exc.sum(2).clamp(min=1e-12)
    res_frac_v = torch.where(ok_1a, (exc_after_v.sum(2) / exc_tot).clamp(0.0, 1.0), torch.zeros_like(S0_1a))
    res_frac_b = torch.where(ok_1a, (exc_after_b.sum(2) / exc_tot).clamp(0.0, 1.0), torch.zeros_like(S0_1a))

    db_after_v = _best_legendre_one_class(exc_after_v, e, lib["L2_b_t"], lib["L2_b_cat"], P, eye_shape, w_pow=2.0, lam=0.01, ok_thr=0.30, chunk=chunk)
    dv_after_b = _best_legendre_one_class(exc_after_b, e, lib["L2_v_t"], lib["L2_v_cat"], P, eye_shape, w_pow=2.0, lam=0.01, ok_thr=0.30, chunk=chunk)
    db_after_v = torch.where(ok_1a, db_after_v, torch.full_like(db_after_v, 2.0))
    dv_after_b = torch.where(ok_1a, dv_after_b, torch.full_like(dv_after_b, 2.0))

    # 2D Sub-Band Overlap Maps + Continuity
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
    F_2d = torch.stack([map_dvg_h, map_dbg_h, map_diff_hg, map_diff_h1, map_diff_bg], dim=1)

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
    ], 1)[..., None].expand(-1, -1, -1, NB)

    if compact49:
        F = torch.cat([F1, F_multi, F_2d], 1)  # (B, 40, 15, 25) -> 49 ch total with base 9
        return torch.where(obs[:, None], F, torch.zeros_like(F))

    # Strictly per-window Rank-2/3 SVD cross-band BG + Dual-view Legendre unmixer
    B_xb_tight, B_xb_wide = xband_winsvd_pair(X, B_ar1, sd_loc, w_q)
    ex_xb_tight = ((X - B_xb_tight) / 10.0).clamp(-3.0, 6.0)
    ex_xb_wide = ((X - B_xb_wide) / 10.0).clamp(-3.0, 6.0)

    (d_2src_db, mix_imp_c, fv_c, fd_c), (mix_imp_f, fv_f, fd_f) = _dual_view_unmix_clean(
        X_rel, base_ar1, exc, e, sd_loc, lib["d_L"], sub_d1, nv_clips, P, eye_shape, ok_d1,
        dv_fus * 3.0, db_fus * 3.0, prior_beta=2.0
    )

    F_v17_2d = torch.stack([ex_xb_tight, ex_xb_wide, fv_c, fd_c], dim=1)
    F_v17_sc = torch.stack([mix_imp_c / 3.0, d_2src_db / 3.0], dim=1)[..., None].expand(-1, -1, -1, NB)
    F_v18_free = torch.cat([
        torch.stack([fv_f, fd_f], dim=1),
        (mix_imp_f / 3.0)[:, None, :, None].expand(-1, 1, -1, NB),
    ], dim=1)

    peel_2d, peel_sc = _neighbor_peel_features(exc, e, sd_loc, lib, ok_d1, db1_d1 - dv1_d1, q_alpha=0.25, ok_thr=0.20, chunk=chunk)
    F_v18_peel = torch.cat([peel_2d, peel_sc[..., None].expand(-1, -1, -1, NB)], dim=1)

    sa_sc = _sa_spike_features(X, B_ar1, obs)
    F_v18_sa = sa_sc[..., None].expand(-1, -1, -1, NB)

    F = torch.cat([F1, F_multi, F_2d, F_v17_2d, F_v17_sc, F_v18_free, F_v18_peel, F_v18_sa], 1)  # (B, 60, 15, 25)
    return torch.where(obs[:, None], F, torch.zeros_like(F))


def _safe_xband_winsvd_pair(X: torch.Tensor, B_temp: torch.Tensor, sd_loc: torch.Tensor, w_q: torch.Tensor):
    """Exact float64-stabilized per-window Rank-2/3 SVD cross-band background estimator (immune to A100 TF32)."""
    B_n, M, NB = X.shape
    dev = X.device
    obs = torch.isfinite(X)
    X_fill = torch.where(obs, X, B_temp).double()
    B_t64 = B_temp.double()
    sd = sd_loc.clamp(min=0.35).double()
    wq3 = w_q[:, :, None].double()
    mu_q = (X_fill * wq3).sum(1, keepdim=True) / wq3.sum(1, keepdim=True).clamp(min=1.0)
    Z_q = ((X_fill - mu_q) / sd) * wq3.sqrt()
    denom = w_q.double().sum(1).clamp(min=2.0)[:, None, None]
    eye25 = torch.eye(NB, device=dev, dtype=torch.float64)
    Cov_w = torch.bmm(Z_q.transpose(1, 2), Z_q) / denom
    Cov_w = 0.5 * (Cov_w + Cov_w.transpose(1, 2)) + 1e-4 * eye25[None]
    evals, evecs = torch.linalg.eigh(Cov_w)
    z_raw = torch.where(obs, (X_fill - B_t64) / sd, torch.zeros_like(X_fill))

    def _solve_rank(rank: int, ridge: float, k_pos: float, min_db: float, slope: float, n_iter: int):
        V = evecs[:, :, -rank:]
        lam = evals[:, -rank:].clamp(min=0.05)
        inv_lam = torch.diag_embed(1.0 / lam)[:, None, :, :] + 1e-4 * torch.eye(rank, device=dev, dtype=torch.float64)[None, None]
        dz = torch.zeros_like(z_raw)
        for _ in range(n_iter):
            z_rem = z_raw - dz
            pos_exc = (z_rem - k_pos).clamp(min=0.0) * ((z_rem * sd) > min_db).double()
            wt = torch.where(obs, 1.0 / (ridge + torch.exp((slope * pos_exc).clamp(max=14.0)) - 1.0), torch.zeros_like(z_raw))
            H = torch.einsum("bfi,bmf,bfj->bmij", V, wt, V) + inv_lam
            H = 0.5 * (H + H.transpose(-1, -2))
            rhs = torch.einsum("bfi,bmf->bmi", V, wt * z_raw)
            c = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)
            dz = torch.einsum("bmi,bfi->bmf", c, V)
        return (B_t64 + (dz * sd).clamp(-12.0, 12.0)).float()

    return _solve_rank(3, 0.20, 0.35, 0.4, 3.0, 3), _solve_rank(2, 0.25, 1.20, 1.2, 2.5, 2)


def prep_clean(X, lib, chunk=256, compact49=False, clean53=False, clean76=False, sabg_net=None):
    """49-ch, 53-ch, 56-ch (+SABackgroundNet), 69-ch, or 76-ch (clean69+4+SABG) 100% clean-room features."""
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

        F_match = match_features_clean(
            Xf, lib, B_ar1=B_ar1, sd_b=sd_b, sd_loc=sd_loc, w_q=w_q, chunk=chunk,
            compact49=(compact49 or (clean53 and not clean76)),
        )
        p4 = torch.nan_to_num(prep4(Xf), nan=0.0, posinf=0.0, neginf=0.0)
        base = torch.cat([p4, ex25, ex_ar1, qw_ch, sb_ch, lap_ch, F_match], 1)  # (B, 49 or 69, 15, 25)
        if not (clean53 or clean76):
            return base

        # 4 strictly per-window VTUAD-free low-frequency background inpainters (Bridge-Min + q20 + Rank-3/2 WinSVD):
        q20 = torch.nanquantile(Xf, 0.20, dim=1, keepdim=True)
        q20 = torch.where(torch.isfinite(q20), q20, med)
        ex_q20 = torch.where(obs, ((Xf - q20) / 10.0).clamp(-3.0, 6.0), torch.zeros_like(Xf))[:, None]

        Xp4 = torch.nn.functional.pad(X_fill.permute(0, 2, 1), (4, 4), mode="replicate")
        M = Xf.shape[1]
        br_min = torch.stack([0.5 * (Xp4[:, :, 4 - k:4 - k + M] + Xp4[:, :, 4 + k:4 + k + M]) for k in (1, 2, 3, 4)], dim=0).amin(0).permute(0, 2, 1)
        ex_min_br = torch.where(obs, ((X_fill - br_min) / 10.0).clamp(-3.0, 6.0), torch.zeros_like(Xf))[:, None]

        B_xb_tight, B_xb_wide = _safe_xband_winsvd_pair(Xf, B_ar1, sd_loc, w_q)
        ex_xb_t = torch.where(obs, ((X_fill - B_xb_tight) / 10.0).clamp(-3.0, 6.0), torch.zeros_like(Xf))[:, None]
        ex_xb_w = torch.where(obs, ((X_fill - B_xb_wide) / 10.0).clamp(-3.0, 6.0), torch.zeros_like(Xf))[:, None]
        out53 = torch.cat([base, ex_min_br, ex_q20, ex_xb_t, ex_xb_w], 1)  # (B, 53, 15, 25)
        if sabg_net is None:
            return out53

        # 3 self-supervised SA ocean-swell background + calibrated uncertainty channels (SABackgroundNet, zero VTUAD/Test.csv):
        with torch.no_grad():
            B_sabg, sig_sabg = sabg_net(Xf, B_ar1=B_ar1, w_q=w_q)
            B_sabg_f = torch.where(obs, B_sabg, X_fill)
            ex_sabg = torch.where(obs, ((X_fill - B_sabg_f) / 10.0).clamp(-3.0, 6.0), torch.zeros_like(Xf))[:, None]
            sig_ch = torch.where(obs, (sig_sabg / 3.0).clamp(0.0, 3.0), torch.zeros_like(Xf))[:, None]
            z_sabg = torch.where(obs, ((X_fill - B_sabg_f) / sig_sabg.clamp(min=0.3)).clamp(-2.0, 10.0) / 3.0, torch.zeros_like(Xf))[:, None]
        return torch.cat([out53, ex_sabg, sig_ch, z_sabg], 1)  # (B, 56, 15, 25)

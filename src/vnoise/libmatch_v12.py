"""v12 fixed per-window similarity features (26 channels):
- 18 ch from v9 (prep4, ex25, 1-min 5-knot, 3-min & 2-min same-clip 5-knot, cross-min channel consistency)
- 2 ch from v11 (flanking-quiet-background excess, temporal boxcar-edge Laplacian)
- 6 NEW ch: Pass-2 Two-Source Residual-Peeled Fixed Similarity (directly targets mixed_v+d overlap windows!)

100% compliant fixed per-window similarity transform (no clip IDs output, no source reconstruction,
no fitting on Test.csv; uses only declared public VTUAD v1.3.2 library).
"""
from __future__ import annotations

import torch

from .gpusim2 import prep4
from .libmatch import knot_basis
from .libmatch_v9 import build_library_v9


def build_library_v12(pk):
    """Builds full Pass-1 library (stride=5) + compact Pass-2 peeled library (stride=12)."""
    lib1 = build_library_v9(pk, lengths=(17, 30, 50), stride=5)
    lib2 = build_library_v9(pk, lengths=(17, 30, 50), stride=12)
    nv2 = int(lib2["is_vessel"].sum())
    lib1["L2_v"] = lib2["L"][:nv2].contiguous()
    lib1["L2_b"] = lib2["L"][nv2:].contiguous()
    lib1["L2_v_sq_t"] = (lib1["L2_v"] ** 2).t().contiguous()
    lib1["L2_b_sq_t"] = (lib1["L2_b"] ** 2).t().contiguous()
    return lib1


def _best_5knot_dist_one_class(exc, e, L_cls, L_sq_t, P, lam=0.04, chunk=1024):
    """Given residual excess exc (B, 15, 25) and total e (B, 15, 25), return best 5-knot dB misfit (B, 15)."""
    B, M, NB = exc.shape
    dev = exc.device
    w = (exc / e.clamp(min=1e-12)).clamp(0.0, 1.0).reshape(-1, NB)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12)).reshape(-1, NB)
    eye = torch.eye(5, device=dev) - 0.2
    Lt = L_cls.t().contiguous()
    out = []
    for i in range(0, len(q), chunk):
        qq, ww = q[i:i + chunk], w[i:i + chunk]
        WP = ww[:, :, None] * P[None]
        A = P.t()[None] @ WP + lam * eye + 1e-6 * torch.eye(5, device=dev)
        Cl = torch.linalg.cholesky(torch.linalg.inv(A))
        bq = (WP * qq[:, :, None]).sum(1)
        bb = bq[:, :, None] - (WP.transpose(1, 2).reshape(-1, NB) @ Lt).view(len(qq), 5, -1)
        z = Cl.transpose(1, 2) @ bb
        S0 = ww.sum(1, keepdim=True)
        T2 = (ww * qq * qq).sum(1, keepdim=True) - 2 * (ww * qq) @ Lt + ww @ L_sq_t
        r = (T2 - (z * z).sum(1)).clamp(min=0) / S0.clamp(min=1e-6)
        mn = r.min(1).values
        ok = S0[:, 0] > 0.35
        d_db = torch.where(ok, (10.0 * mn.sqrt()).clamp(max=6.0), torch.full_like(mn, 6.0)) / 3.0
        out.append(d_db)
    return torch.cat(out).reshape(B, M)


def match_features_v12(X, lib, knot_prior=0.04, chunk=1024):
    """Returns (B, 19, 15, 25): 13 Pass-1 channels + 6 Pass-2 two-source peeled channels."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _match_v12(X.float(), lib, knot_prior, chunk)


def _match_v12(X, lib, lam, chunk):
    B, M, NB = X.shape
    dev = X.device
    obs = torch.isfinite(X)
    mx = torch.where(obs, X, torch.full_like(X, -1e9)).flatten(1).max(1).values[:, None, None]
    e = torch.where(obs, 10.0 ** ((X - mx) / 10.0), torch.zeros_like(X))
    base = 10.0 ** ((torch.nanmedian(X, dim=1, keepdim=True).values - mx) / 10.0)
    exc = (e - base).clamp(min=0)
    w = (exc / e.clamp(min=1e-12)).reshape(-1, NB)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12)).reshape(-1, NB)
    loge = torch.log10(e.clamp(min=1e-12)).reshape(-1, NB)

    P = knot_basis(dev)
    L = lib["L"]
    isv = lib["is_vessel"]
    cid = lib["cid"]
    nv_entries = int(isv.sum())
    nv_clips = lib["n_vessel_clips"]
    n_clips = lib["n_clips"]
    L2t = (L * L).t().contiguous()
    eye = torch.eye(5, device=dev) - 0.2

    res_1m = []
    d_clip_chunks = []
    s0_chunks = []
    c_shape_v_chunks = []
    c_shape_b_chunks = []
    tv_lin_chunks = []
    tb_lin_chunks = []

    for i in range(0, len(q), chunk):
        qq, ww, le = q[i:i + chunk], w[i:i + chunk], loge[i:i + chunk]
        WP = ww[:, :, None] * P[None]
        A = P.t()[None] @ WP + lam * eye + 1e-6 * torch.eye(5, device=dev)
        Cl = torch.linalg.cholesky(torch.linalg.inv(A))
        bq = (WP * qq[:, :, None]).sum(1)
        bb = bq[:, :, None] - (WP.transpose(1, 2).reshape(-1, NB) @ L.t()).view(len(qq), 5, -1)
        z = Cl.transpose(1, 2) @ bb
        S0 = ww.sum(1, keepdim=True)
        T2 = (ww * qq * qq).sum(1, keepdim=True) - 2 * (ww * qq) @ L.t() + ww @ L2t
        r = (T2 - (z * z).sum(1)).clamp(min=0) / S0.clamp(min=1e-6)
        Ai = Cl @ Cl.transpose(1, 2)

        feats = []
        c_shapes = []
        tmpls_log = []
        for flag in (True, False):
            mn, am = (r[:, :nv_entries] if flag else r[:, nv_entries:]).min(1)
            if not flag:
                am = am + nv_entries
            c = (Ai @ bb.gather(2, am[:, None, None].expand(-1, 5, 1)))[:, :, 0]
            c_shapes.append(c - c.mean(1, keepdim=True))
            tmpl = L[am] + c @ P.t()
            tmpls_log.append(tmpl)
            feats.append((10.0 * mn.sqrt(), (tmpl - le).clamp(-3.0, 0.3) / 3.0))
        c_shape_v_chunks.append(c_shapes[0])
        c_shape_b_chunks.append(c_shapes[1])
        tv_lin_chunks.append(10.0 ** tmpls_log[0].clamp(-12.0, 2.0))
        tb_lin_chunks.append(10.0 ** tmpls_log[1].clamp(-12.0, 2.0))

        ok = S0[:, 0] > 0.5
        dv = torch.where(ok, feats[0][0].clamp(max=6.0), torch.full_like(feats[0][0], 6.0)) / 3.0
        db = torch.where(ok, feats[1][0].clamp(max=6.0), torch.full_like(feats[1][0], 6.0)) / 3.0
        one = torch.ones(len(qq), NB, device=dev)
        res_1m.append(torch.stack([
            dv[:, None] * one,
            db[:, None] * one,
            (db - dv)[:, None] * one,
            torch.where(ok[:, None], feats[0][1], -one),
            torch.where(ok[:, None], feats[1][1], -one),
        ], 1))

        d_db = (10.0 * r.sqrt()).clamp(max=6.0)
        dc = torch.full((len(qq), n_clips), 6.0, device=dev, dtype=d_db.dtype)
        dc.scatter_reduce_(1, cid[None].expand_as(d_db), d_db, reduce="amin", include_self=False)
        d_clip_chunks.append(dc)
        s0_chunks.append(S0[:, 0])

    F1 = torch.cat(res_1m).reshape(B, M, 5, NB).permute(0, 2, 1, 3)
    d_clip = torch.cat(d_clip_chunks).reshape(B, M, n_clips)
    S0_m = torch.cat(s0_chunks).reshape(B, M)
    ok_m = S0_m > 0.5
    exc_w = exc.sum(2) * ok_m.float()

    dc_pad = torch.nn.functional.pad(d_clip, (0, 0, 1, 1), value=6.0)
    w_pad = torch.nn.functional.pad(exc_w, (1, 1), value=0.0)

    w_l, w_c, w_r = w_pad[:, :-2, None], w_pad[:, 1:-1, None], w_pad[:, 2:, None]
    dc3 = (w_l * dc_pad[:, :-2] + w_c * dc_pad[:, 1:-1] + w_r * dc_pad[:, 2:]) / (w_l + w_c + w_r).clamp(min=1e-12)
    dv3 = torch.where(ok_m, dc3[:, :, :nv_clips].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0
    db3 = torch.where(ok_m, dc3[:, :, nv_clips:].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0

    dc2_l = (w_l * dc_pad[:, :-2] + w_c * dc_pad[:, 1:-1]) / (w_l + w_c).clamp(min=1e-12)
    dc2_r = (w_c * dc_pad[:, 1:-1] + w_r * dc_pad[:, 2:]) / (w_c + w_r).clamp(min=1e-12)
    dc2 = torch.minimum(dc2_l, dc2_r)
    dv2 = torch.where(ok_m, dc2[:, :, :nv_clips].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0
    db2 = torch.where(ok_m, dc2[:, :, nv_clips:].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0

    def ch_consistency(c_chunks):
        cs_m = torch.cat(c_chunks).reshape(B, M, 5) * 10.0
        cs_pad = torch.nn.functional.pad(cs_m, (0, 0, 1, 1), mode="replicate")
        ok_pad = torch.nn.functional.pad(ok_m, (1, 1), value=False)
        dl = (cs_pad[:, 1:-1] - cs_pad[:, :-2]).pow(2).mean(2).sqrt()
        dr = (cs_pad[:, 1:-1] - cs_pad[:, 2:]).pow(2).mean(2).sqrt()
        dl = torch.where(ok_pad[:, :-2], dl, torch.full_like(dl, 6.0))
        dr = torch.where(ok_pad[:, 2:], dr, torch.full_like(dr, 6.0))
        return torch.where(ok_m, torch.minimum(dl, dr).clamp(max=6.0), torch.full_like(dl, 6.0)) / 3.0

    ch_v = ch_consistency(c_shape_v_chunks)
    ch_b = ch_consistency(c_shape_b_chunks)

    # Pass 2: Two-Source Residual-Peeled Fixed Similarity (targets overlapping mixed_v+d minutes!)
    Tv_lin = torch.cat(tv_lin_chunks).reshape(B, M, NB)
    Tb_lin = torch.cat(tb_lin_chunks).reshape(B, M, NB)
    exc_after_v = (exc - 0.75 * Tv_lin).clamp(min=0.0)
    exc_after_b = (exc - 0.75 * Tb_lin).clamp(min=0.0)
    exc_tot = exc.sum(2).clamp(min=1e-12)
    res_frac_v = torch.where(ok_m, (exc_after_v.sum(2) / exc_tot).clamp(0.0, 1.0), torch.zeros_like(S0_m))
    res_frac_b = torch.where(ok_m, (exc_after_b.sum(2) / exc_tot).clamp(0.0, 1.0), torch.zeros_like(S0_m))

    db_after_v = _best_5knot_dist_one_class(exc_after_v, e, lib["L2_b"], lib["L2_b_sq_t"], P, lam=lam, chunk=chunk)
    dv_after_b = _best_5knot_dist_one_class(exc_after_b, e, lib["L2_v"], lib["L2_v_sq_t"], P, lam=lam, chunk=chunk)
    db_after_v = torch.where(ok_m, db_after_v, torch.full_like(db_after_v, 2.0))
    dv_after_b = torch.where(ok_m, dv_after_b, torch.full_like(dv_after_b, 2.0))

    F_multi = torch.stack([
        dv3, db3, db3 - dv3,
        dv2, db2, db2 - dv2,
        ch_v, ch_b,
        db_after_v, dv_after_b, db_after_v - dv_after_b,
        res_frac_v, res_frac_b, res_frac_b - res_frac_v,
    ], 1)[..., None].expand(-1, -1, -1, NB)
    F = torch.cat([F1, F_multi], 1)  # (B, 19, 15, 25)
    return torch.where(obs[:, None], F, torch.zeros_like(F))


def prep_v12(X, lib):
    """prep4 (4) + ex25 (1) + ex_flank (1) + lap (1) + match_features_v12 (19) -> (B, 26, 15, 25)."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        Xf = X.float()
        obs = torch.isfinite(Xf)
        med = torch.nanmedian(Xf, dim=1, keepdim=True).values
        q25 = torch.nanquantile(Xf, 0.25, dim=1, keepdim=True)
        ex25 = torch.where(obs, (Xf - q25) / 10.0, torch.zeros_like(Xf))[:, None]

        X_fill = torch.where(obs, Xf, med)
        ex_med = (X_fill - med).clamp(min=0.0).mean(2)
        w_q = obs.all(2).float() * torch.exp(-0.5 * ex_med)
        t_idx = torch.arange(Xf.shape[1], device=Xf.device)
        dist = (t_idx[:, None] - t_idx[None, :]).abs().float()
        K = torch.where((dist > 0) & (dist <= 4.0), torch.exp(-dist / 2.5), torch.zeros_like(dist))
        W = K[None] * w_q[:, None, :]
        B_flank = torch.where(W.sum(2, keepdim=True) > 1e-4, (W @ X_fill) / W.sum(2, keepdim=True).clamp(min=1e-6), med)
        ex_flank = torch.where(obs, (Xf - B_flank) / 10.0, torch.zeros_like(Xf))[:, None]

        Xp = torch.nn.functional.pad(X_fill.permute(0, 2, 1), (1, 1), mode="replicate").permute(0, 2, 1)
        lap = X_fill - 0.5 * (Xp[:, :-2] + Xp[:, 2:])
        lap_ch = torch.where(obs, (lap / 10.0).clamp(-3.0, 3.0), torch.zeros_like(Xf))[:, None]

    return torch.cat([prep4(X), ex25, ex_flank, lap_ch, match_features_v12(X, lib)], 1)  # (B, 26, 15, 25)

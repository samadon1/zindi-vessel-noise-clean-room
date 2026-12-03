"""Upgraded v9 library-match features: 1-minute + multi-minute SAME-CLIP 5-knot matching.

Fixed per-window transform using only the public VTUAD library (no fitting on Test.csv).
Builds on libmatch.py's batched Cholesky 5-knot matcher by retaining clip identities before
taking the minimum, then pooling per-clip misfits across adjacent active minutes (2-min and
3-min neighborhoods) for the SAME clip.
"""
from __future__ import annotations

import torch

from .gpusim2 import prep4
from .libmatch import knot_basis


def build_library_v9(pk, lengths=(17, 30, 50), stride=5):
    """pk from gpusim2.pack_segments -> dict with L (N,25) log10 mean spectra,
    is_vessel (N,) bool, cid (N,) long clip id, n_vessel_clips int, n_clips int."""
    S = pk["S"]
    cs = torch.cat([torch.zeros(1, S.shape[1], device=S.device, dtype=torch.float64), S.double().cumsum(0)])
    out, cls_l, cid_l = [], [], []
    clip_offset = 0
    n_vessel_clips = 0
    for name, flag in (("vessel", True), ("background", False)):
        starts, ns = pk[name]
        if flag:
            n_vessel_clips = len(starts)
        for L in lengths:
            idx_a, lens_a, cids_a = [], [], []
            for ci, (s, n) in enumerate(zip(starts.tolist(), ns.tolist())):
                Lc = min(L, n)
                ar = torch.arange(s, s + n - Lc + 1, stride, device=S.device) if n > Lc else torch.tensor([s], device=S.device)
                idx_a.append(ar)
                lens_a.append(torch.full((len(ar),), Lc, device=S.device))
                cids_a.append(torch.full((len(ar),), clip_offset + ci, device=S.device))
            i0 = torch.cat(idx_a)
            lens = torch.cat(lens_a)
            cids = torch.cat(cids_a)
            m = (cs[i0 + lens] - cs[i0]) / lens[:, None]
            out.append(torch.log10(m.clamp(min=1e-30)).float())
            cls_l.append(torch.full((len(i0),), flag, device=S.device))
            cid_l.append(cids)
        clip_offset += len(starts)
    return {
        "L": torch.cat(out),
        "is_vessel": torch.cat(cls_l),
        "cid": torch.cat(cid_l),
        "n_vessel_clips": n_vessel_clips,
        "n_clips": clip_offset,
    }


def match_features_v9(X, lib, knot_prior=0.04, chunk=1024):
    """Always float32: returns (B, 11, 15, 25):
      0..4: v8k 1-min features (dv1, db1, db1-dv1, tmpl_v, tmpl_b)
      5..7: 3-min same-clip pooled (dv3, db3, db3-dv3)
      8..10: best 2-min (left/right) same-clip pooled (dv2, db2, db2-dv2)
    """
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _match_v9(X.float(), lib, knot_prior, chunk)


def _match_v9(X, lib, lam, chunk):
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

        # Per-minute 1-min features (identical to libmatch_v8) + centered 5-knot shapes
        feats = []
        c_shapes = []
        for flag in (True, False):
            mn, am = (r[:, :nv_entries] if flag else r[:, nv_entries:]).min(1)
            if not flag:
                am = am + nv_entries
            c = (Ai @ bb.gather(2, am[:, None, None].expand(-1, 5, 1)))[:, :, 0]  # (Q_chunk, 5)
            c_shapes.append(c - c.mean(1, keepdim=True))
            tmpl = L[am] + c @ P.t()
            feats.append((10.0 * mn.sqrt(), (tmpl - le).clamp(-3.0, 0.3) / 3.0))
        c_shape_v_chunks.append(c_shapes[0])
        c_shape_b_chunks.append(c_shapes[1])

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

        # Per-clip minimum misfit (dB): (Q_chunk, n_clips)
        d_db = (10.0 * r.sqrt()).clamp(max=6.0)
        dc = torch.full((len(qq), n_clips), 6.0, device=dev, dtype=d_db.dtype)
        dc.scatter_reduce_(1, cid[None].expand_as(d_db), d_db, reduce="amin", include_self=False)
        d_clip_chunks.append(dc)
        s0_chunks.append(S0[:, 0])

    F1 = torch.cat(res_1m).reshape(B, M, 5, NB).permute(0, 2, 1, 3)  # (B, 5, 15, 25)
    d_clip = torch.cat(d_clip_chunks).reshape(B, M, n_clips)        # (B, 15, 525)
    S0_m = torch.cat(s0_chunks).reshape(B, M)                       # (B, 15)
    ok_m = S0_m > 0.5
    exc_w = exc.sum(2) * ok_m.float()                               # (B, 15)

    # Pad along time for clean 3-min [t-1, t, t+1] and 2-min [t-1, t] / [t, t+1] same-clip pooling
    dc_pad = torch.nn.functional.pad(d_clip, (0, 0, 1, 1), value=6.0)  # (B, 17, 525)
    w_pad = torch.nn.functional.pad(exc_w, (1, 1), value=0.0)          # (B, 17)

    # 3-min same-clip excess-weighted average
    w_l, w_c, w_r = w_pad[:, :-2, None], w_pad[:, 1:-1, None], w_pad[:, 2:, None]
    w3_sum = (w_l + w_c + w_r).clamp(min=1e-12)
    dc3 = (w_l * dc_pad[:, :-2] + w_c * dc_pad[:, 1:-1] + w_r * dc_pad[:, 2:]) / w3_sum
    dv3 = torch.where(ok_m, dc3[:, :, :nv_clips].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0
    db3 = torch.where(ok_m, dc3[:, :, nv_clips:].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0

    # 2-min same-clip (best of left [t-1, t] and right [t, t+1] per clip)
    w2l_sum = (w_l + w_c).clamp(min=1e-12)
    w2r_sum = (w_c + w_r).clamp(min=1e-12)
    dc2_l = (w_l * dc_pad[:, :-2] + w_c * dc_pad[:, 1:-1]) / w2l_sum
    dc2_r = (w_c * dc_pad[:, 1:-1] + w_r * dc_pad[:, 2:]) / w2r_sum
    dc2 = torch.minimum(dc2_l, dc2_r)
    dv2 = torch.where(ok_m, dc2[:, :, :nv_clips].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0
    db2 = torch.where(ok_m, dc2[:, :, nv_clips:].min(2).values, torch.full_like(S0_m, 6.0)) / 3.0

    # Cross-minute 5-knot channel-shape consistency: min L2 drift to left/right active neighbor (in dB / 3)
    def ch_consistency(c_chunks):
        cs_m = torch.cat(c_chunks).reshape(B, M, 5) * 10.0  # dB
        cs_pad = torch.nn.functional.pad(cs_m, (0, 0, 1, 1), mode="replicate")
        ok_pad = torch.nn.functional.pad(ok_m, (1, 1), value=False)
        dl = (cs_pad[:, 1:-1] - cs_pad[:, :-2]).pow(2).mean(2).sqrt()
        dr = (cs_pad[:, 1:-1] - cs_pad[:, 2:]).pow(2).mean(2).sqrt()
        dl = torch.where(ok_pad[:, :-2], dl, torch.full_like(dl, 6.0))
        dr = torch.where(ok_pad[:, 2:], dr, torch.full_like(dr, 6.0))
        return torch.where(ok_m, torch.minimum(dl, dr).clamp(max=6.0), torch.full_like(dl, 6.0)) / 3.0

    ch_v = ch_consistency(c_shape_v_chunks)
    ch_b = ch_consistency(c_shape_b_chunks)

    F_multi = torch.stack([dv3, db3, db3 - dv3, dv2, db2, db2 - dv2, ch_v, ch_b], 1)[..., None].expand(-1, -1, -1, NB)
    F = torch.cat([F1, F_multi], 1)  # (B, 13, 15, 25)
    return torch.where(obs[:, None], F, torch.zeros_like(F))


def prep_v9(X, lib):
    """prep4 (4) + excess-over-q25 (1) + match_features_v9 (13) -> (B, 18, 15, 25)."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        Xf = X.float()
        obs = torch.isfinite(Xf)
        q25 = torch.nanquantile(Xf, 0.25, dim=1, keepdim=True)
        ex25 = torch.where(obs, (Xf - q25) / 10.0, torch.zeros_like(Xf))[:, None]
    return torch.cat([prep4(X), ex25, match_features_v9(X, lib)], 1)

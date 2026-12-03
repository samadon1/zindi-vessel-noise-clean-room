"""Library-match features: a fixed per-window transform that compares every minute of a window with the
public VTUAD library (vessel-class and background-class recordings) and reports how well each class explains
the energy in excess of the window's own per-band baseline.

For a minute with excess log-spectrum q (25 bands) and weights w (share of each cell that is excess), and a
library entry l (log mean spectrum of a stretch of one recording), the misfit is the weighted least-squares
residual of q - l after fitting a free gain and a (lightly penalised) spectral tilt. The transform returns,
per minute: the smallest misfit over vessel entries, over background-class entries, their difference, and per
band how much of the cell the best template of each class would explain.

Nothing here is fitted to the windows it is applied to; the library comes from the public dataset only.
"""
from __future__ import annotations

import torch

from .core import BAND_CENTRES
from .gpusim2 import prep4


def build_library(pk, lengths=(17, 30, 50), stride=5):
    """pk from gpusim2.pack_segments -> dict(L (N,25) log10 mean spectra, is_vessel (N,) bool)."""
    S = pk["S"]; cs = torch.cat([torch.zeros(1, S.shape[1], device=S.device, dtype=torch.float64), S.double().cumsum(0)])
    out, cls = [], []
    for name, flag in (("vessel", True), ("background", False)):
        starts, ns = pk[name]
        for L in lengths:
            idx = []
            for s, n in zip(starts.tolist(), ns.tolist()):
                Lc = min(L, n)
                idx.append(torch.arange(s, s + n - Lc + 1, stride, device=S.device) if n > Lc else torch.tensor([s], device=S.device))
            lens = torch.cat([torch.full((len(i),), min(L, n), device=S.device) for i, n in zip(idx, ns.tolist())])
            i0 = torch.cat(idx)
            m = (cs[i0 + lens] - cs[i0]) / lens[:, None]
            out.append(torch.log10(m.clamp(min=1e-30)).float()); cls.append(torch.full((len(i0),), flag, device=S.device))
    return {"L": torch.cat(out), "is_vessel": torch.cat(cls)}


def match_features(X, lib, tilt_prior=0.25, chunk=2048):
    """Always in float32: the misfit is a difference of large sums and is destroyed by half precision."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _match_features(X.float(), lib, tilt_prior, chunk)


def _match_features(X, lib, tilt_prior=0.25, chunk=2048):
    """X (B,15,25) dB with NaN -> (B,5,15,25) float32: misfit to vessel library, to background-class library,
    their difference (all in dB rms / 3, clipped), and log10 share of each cell explained by the best vessel
    template and by the best background-class template (/3, clipped)."""
    B, M, NB = X.shape; dev = X.device
    obs = torch.isfinite(X)
    mx = torch.where(obs, X, torch.full_like(X, -1e9)).flatten(1).max(1).values[:, None, None]
    e = torch.where(obs, 10.0 ** ((X - mx) / 10.0), torch.zeros_like(X))
    base = 10.0 ** ((torch.nanmedian(X, dim=1, keepdim=True).values - mx) / 10.0)
    exc = (e - base).clamp(min=0)
    w = (exc / e.clamp(min=1e-12)).reshape(-1, NB)                       # (Q,25) in [0,1)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12)).reshape(-1, NB)
    loge = torch.log10(e.clamp(min=1e-12)).reshape(-1, NB)
    lf = torch.log10(torch.as_tensor(BAND_CENTRES, device=dev, dtype=torch.float32) / 1000.0)
    L = lib["L"]; isv = lib["is_vessel"]; Lt = L.t().contiguous(); L2t = (L * L).t().contiguous()
    big = torch.finfo(torch.float32).max
    res = []
    for i in range(0, len(q), chunk):
        qq, ww, le = q[i:i + chunk], w[i:i + chunk], loge[i:i + chunk]
        S0 = ww.sum(1, keepdim=True); S1 = (ww * lf).sum(1, keepdim=True); S2 = (ww * lf * lf).sum(1, keepdim=True) + tilt_prior
        T0 = (ww * qq).sum(1, keepdim=True) - ww @ Lt
        T1 = (ww * lf * qq).sum(1, keepdim=True) - (ww * lf) @ Lt
        T2 = (ww * qq * qq).sum(1, keepdim=True) - 2 * (ww * qq) @ Lt + ww @ L2t
        det = (S0 * S2 - S1 * S1).clamp(min=1e-9)
        r = (T2 - (S2 * T0 * T0 - 2 * S1 * T0 * T1 + S0 * T1 * T1) / det).clamp(min=0) / S0.clamp(min=1e-6)   # (Q,N) mean sq misfit
        feats = []
        for flag in (True, False):
            rr = torch.where(isv[None, :] == flag, r, torch.full_like(r, big))
            mn, am = rr.min(1)
            t0 = T0.gather(1, am[:, None]); t1 = T1.gather(1, am[:, None])
            c = (S2 * t0 - S1 * t1) / det; s = (S0 * t1 - S1 * t0) / det           # gain and tilt of the best template
            tmpl = L[am] + c + s * lf                                              # its log spectrum on the window's scale
            feats.append((10.0 * mn.sqrt(), (tmpl - le).clamp(-3.0, 0.3) / 3.0))
        ok = (S0[:, 0] > 0.5)                                                      # enough excess to say anything
        dv = torch.where(ok, feats[0][0].clamp(max=6.0), torch.full_like(feats[0][0], 6.0)) / 3.0
        db = torch.where(ok, feats[1][0].clamp(max=6.0), torch.full_like(feats[1][0], 6.0)) / 3.0
        one = torch.ones(len(qq), NB, device=dev)
        res.append(torch.stack([dv[:, None] * one, db[:, None] * one, (db - dv)[:, None] * one,
                                torch.where(ok[:, None], feats[0][1], -one), torch.where(ok[:, None], feats[1][1], -one)], 1))
    F = torch.cat(res).reshape(B, M, 5, NB).permute(0, 2, 1, 3)
    return torch.where(obs[:, None], F, torch.zeros_like(F))


_KN = (0, 6, 12, 18, 24)


def knot_basis(dev):
    """(25,5) piecewise-linear hat functions over band index with knots at bands 0, 6, 12, 18, 24."""
    import numpy as np
    P = np.stack([np.interp(np.arange(25), _KN, np.eye(5)[j]) for j in range(5)], 1)
    return torch.as_tensor(P, device=dev, dtype=torch.float32)


def match_features_knot(X, lib, knot_prior=0.04, chunk=1024):
    """Same outputs as match_features, but the free channel is the organisers' 5-knot piecewise-linear dB curve
    (log10 units, ridge prior knot_prior on each knot, about 2 dB sd) instead of gain plus tilt."""
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _match_knot(X.float(), lib, knot_prior, chunk)


def _match_knot(X, lib, lam, chunk):
    B, M, NB = X.shape; dev = X.device
    obs = torch.isfinite(X)
    mx = torch.where(obs, X, torch.full_like(X, -1e9)).flatten(1).max(1).values[:, None, None]
    e = torch.where(obs, 10.0 ** ((X - mx) / 10.0), torch.zeros_like(X))
    base = 10.0 ** ((torch.nanmedian(X, dim=1, keepdim=True).values - mx) / 10.0)
    exc = (e - base).clamp(min=0)
    w = (exc / e.clamp(min=1e-12)).reshape(-1, NB)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12)).reshape(-1, NB)
    loge = torch.log10(e.clamp(min=1e-12)).reshape(-1, NB)
    P = knot_basis(dev)                                                      # (25,5)
    L = lib["L"]; isv = lib["is_vessel"]; L2t = (L * L).t().contiguous()
    big = torch.finfo(torch.float32).max; eye = torch.eye(5, device=dev) - 0.2   # penalise knot shape only, gain free
    nv = int(isv.sum()); assert bool(isv[:nv].all()) and not bool(isv[nv:].any()), "library must list vessel entries first"
    res = []
    for i in range(0, len(q), chunk):
        qq, ww, le = q[i:i + chunk], w[i:i + chunk], loge[i:i + chunk]
        WP = ww[:, :, None] * P[None]                                        # (Q,25,5)
        A = P.t()[None] @ WP + lam * eye + 1e-6 * torch.eye(5, device=dev)  # (Q,5,5)
        Cl = torch.linalg.cholesky(torch.linalg.inv(A))                      # A^-1 = Cl Cl^T
        bq = (WP * qq[:, :, None]).sum(1)                                    # (Q,5)
        bb = bq[:, :, None] - (WP.transpose(1, 2).reshape(-1, NB) @ L.t()).view(len(qq), 5, -1)   # (Q,5,N) = P^T W (q - l)
        z = Cl.transpose(1, 2) @ bb                                          # one batched GEMM
        S0 = ww.sum(1, keepdim=True)
        T2 = (ww * qq * qq).sum(1, keepdim=True) - 2 * (ww * qq) @ L.t() + ww @ L2t
        r = (T2 - (z * z).sum(1)).clamp(min=0) / S0.clamp(min=1e-6)
        Ai = Cl @ Cl.transpose(1, 2)
        feats = []
        for flag in (True, False):
            mn, am = (r[:, :nv] if flag else r[:, nv:]).min(1)
            if not flag: am = am + nv
            c = (Ai @ bb.gather(2, am[:, None, None].expand(-1, 5, 1)))[:, :, 0]   # knot values of the best
            tmpl = L[am] + c @ P.t()
            feats.append((10.0 * mn.sqrt(), (tmpl - le).clamp(-3.0, 0.3) / 3.0))
        ok = (S0[:, 0] > 0.5)
        dv = torch.where(ok, feats[0][0].clamp(max=6.0), torch.full_like(feats[0][0], 6.0)) / 3.0
        db = torch.where(ok, feats[1][0].clamp(max=6.0), torch.full_like(feats[1][0], 6.0)) / 3.0
        one = torch.ones(len(qq), NB, device=dev)
        res.append(torch.stack([dv[:, None] * one, db[:, None] * one, (db - dv)[:, None] * one,
                                torch.where(ok[:, None], feats[0][1], -one), torch.where(ok[:, None], feats[1][1], -one)], 1))
    F = torch.cat(res).reshape(B, M, 5, NB).permute(0, 2, 1, 3)
    return torch.where(obs[:, None], F, torch.zeros_like(F))


def prep9k(X, lib):
    """prep4 plus the five 5-knot library-match channels -> (B,9,15,25)."""
    return torch.cat([prep4(X), match_features_knot(X, lib)], 1)


def prep9(X, lib):
    """prep4 plus the five library-match channels -> (B,9,15,25)."""
    return torch.cat([prep4(X), match_features(X, lib)], 1)

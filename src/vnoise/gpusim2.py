"""Simulator v2: background window + up to three pasted VTUAD slices, vessel or non-vessel.

Structure (13 Nov 2026): the test additions are short slices of VTUAD recordings with
sharp edges at arbitrary sub-minute offsets, sometimes several per window, and a share of
them come from VTUAD's background-class recordings. Only vessel-class slices count toward
the target; non-vessel slices raise the mixture energy but not the numerator.

Clips are held at 2 s resolution so a slice can start anywhere, be time-stretched, and
then be averaged into the window's minutes exactly as the reference conversion would.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .core import BAND_CENTRES, N_BANDS, N_MIN

SEG = 30                     # 2 s segments per minute


@dataclass
class Sim2Config:
    p_events: tuple = (0.20, 0.50, 0.25, 0.05)   # 0..3 pasted slices
    p_vessel: float = 0.5                        # each slice: vessel clip, else background-class clip
    dur_lo: float = 0.4                          # slice duration in minutes
    dur_hi: float = 2.8
    stretch_lo: float = 0.6                      # time-stretch factor (output length / source length)
    stretch_hi: float = 1.8
    u_lo: float = 0.01                           # share the slice would have if it were alone
    u_hi: float = 0.90
    tilt_sd: float = 1.5                         # channel tilt, dB per decade
    ripple_sd: float = 0.5                       # channel ripple, dB
    p_envelope: float = 0.3                      # smooth gain envelope over the slice
    p_miss_first: float = 0.4
    p_miss_last: float = 0.07
    round_db: float = 0.1
    # v3 priors (0 / empty = off, i.e. the v2 behaviour above)
    u_mu_db: float = 0.0                         # if u_sd_db > 0: 10*log10(u/(1-u)) ~ Normal(u_mu_db, u_sd_db) instead of uniform u
    u_sd_db: float = 0.0
    p_long: float = 0.0                          # share of slices whose duration is drawn from [long_lo, long_hi] minutes
    long_lo: float = 1.6
    long_hi: float = 2.4
    snr_mu_db: float = 0.0                       # if snr_sd_db > 0: the slice's loudest minute sits Normal(snr_mu_db, snr_sd_db) dB above
    snr_sd_db: float = 0.0                       # the background's mean minute, clipped to [snr_lo_db, snr_hi_db]; replaces u
    snr_lo_db: float = -14.0
    snr_hi_db: float = 17.0
    # v4 recipe (found 14 Nov by fitting loud test slices): a fixed-length source section, compressed in time or not,
    # flat gain, and a channel that is piecewise linear in dB over the band index with knots at bands 0, 6, 12, 18, 24
    src_seg: float = 0.0                         # if > 0: source section length in 2 s segments (60 = two minutes); replaces dur_*/stretch_*
    p_r1: float = 0.45                           # share of slices played at original speed
    r_lo: float = 0.5                            # otherwise output length / source length ~ Uniform(r_lo, r_hi)
    r_hi: float = 1.0
    exact: float = 0.0                           # if > 0 (with src_seg): continuous offsets and exact area-averaged time compression
    knot_sd: float = 0.0                         # if > 0: sd in dB of each of the 5 channel knots (replaces tilt and ripple)
    p_drift: float = 0.0                         # share of slices whose 5-knot channel drifts linearly from start to end shape
    drift_sd: float = 2.5                        # sd in dB of each knot's change between the slice's first and last minute
    bg_lev_tilt: float = 0.0                     # background sampling weight: exp(bg_lev_tilt * (median level - mean)/10 dB)
    bg_sd_pow: float = 0.0                       # ... times (minute-to-minute sd)^bg_sd_pow


def pack_segments(S, index, device):
    """S (n_seg,25) linear, index rows (cls, n_seg, start) -> dict of tensors per class."""
    out = {"S": torch.as_tensor(S, dtype=torch.float32, device=device)}
    C = torch.as_tensor(S, dtype=torch.float64, device=device).cumsum(0)       # C[i] = energy of segments [0, i)
    out["C"] = torch.cat([torch.zeros(1, C.shape[1], dtype=torch.float64, device=device), C])
    for c in ("vessel", "background"):
        d = index[index.cls == c]
        out[c] = (torch.as_tensor(d.start.to_numpy(), device=device), torch.as_tensor(d.n_seg.to_numpy(), device=device))
    return out


def prep(X):
    """Fixed per-window transform -> (B,3,15,25): level-normalised dB/10, excess over the band's
    own median across minutes /10, observed mask."""
    m = torch.isfinite(X)
    med = torch.nanmedian(X.flatten(1), dim=1).values[:, None, None]
    bmed = torch.nanmedian(X, dim=1, keepdim=True).values
    z = torch.zeros_like(X)
    return torch.stack([torch.where(m, (X - med) / 10.0, z), torch.where(m, (X - bmed) / 10.0, z), m.float()], 1)


def cell_energy(X):
    """Each observed cell's share of the window's total energy, (B,15,25); missing cells 0. Sums to 1."""
    m = torch.isfinite(X)
    mx = torch.where(m, X, torch.full_like(X, -1e9)).flatten(1).max(1).values[:, None, None]
    e = torch.where(m, 10.0 ** ((X - mx) / 10.0), torch.zeros_like(X))
    return e / e.sum((1, 2), keepdim=True)


def prep4(X):
    """prep() plus a fourth channel: log10 of the cell's share of window energy (scaled)."""
    w = cell_energy(X)
    return torch.cat([prep(X), (torch.log10(w.clamp(min=1e-8)) / 4.0 + 1.0)[:, None]], 1)


def _channel(B, g, cfg, dev):
    """Per-band channel gain (B,25), linear: tilt + ripple (v2) and/or the 5-knot piecewise-linear shape (v4)."""
    lf = torch.log10(torch.as_tensor(BAND_CENTRES, device=dev, dtype=torch.float32) / 1000.0)
    rip = torch.randn(B, N_BANDS + 4, device=dev, generator=g) * cfg.ripple_sd
    rip = rip.unfold(1, 5, 1).mean(2) * math.sqrt(5)
    cdb = torch.randn(B, 1, device=dev, generator=g) * cfg.tilt_sd * lf[None] + rip
    if cfg.knot_sd > 0:
        kn = torch.randn(B, 5, device=dev, generator=g) * cfg.knot_sd           # knot values at bands 0, 6, 12, 18, 24
        pos = torch.arange(N_BANDS, device=dev, dtype=torch.float32) / 6.0; i0 = pos.floor().clamp(max=3).long(); fr = pos - i0
        cdb = cdb + kn[:, i0] * (1 - fr) + kn[:, i0 + 1] * fr
    chan = 10.0 ** (cdb / 10.0)
    return chan


def _apply_channel(E, B, g, cfg, dev):
    """E (B,15,25) linear -> E times the channel; on a share p_drift of slices the 5 knots move linearly
    (in dB) from the slice's first to its last occupied minute."""
    out = E * _channel(B, g, cfg, dev)[:, None, :]
    if cfg.p_drift <= 0 or cfg.knot_sd <= 0:
        return out
    on = E.sum(2) > 0                                                           # (B,15) minutes the slice touches
    t = torch.arange(E.shape[1], device=dev, dtype=torch.float32)[None].expand(B, -1)
    first = torch.where(on, t, torch.full_like(t, 1e9)).min(1).values; last = torch.where(on, t, torch.full_like(t, -1e9)).max(1).values
    frac = ((t - first[:, None]) / (last - first).clamp(min=1.0)[:, None]).clamp(0, 1)       # 0 at first minute, 1 at last
    dk = torch.randn(B, 5, device=dev, generator=g) * cfg.drift_sd
    dk = dk * (torch.rand(B, 1, device=dev, generator=g) < cfg.p_drift)
    pos = torch.arange(N_BANDS, device=dev, dtype=torch.float32) / 6.0; i0 = pos.floor().clamp(max=3).long(); fr = pos - i0
    ddb = dk[:, i0] * (1 - fr) + dk[:, i0 + 1] * fr                             # (B,25) end-minus-start shape, dB
    return out * 10.0 ** ((frac[:, :, None] - 0.5) * ddb[:, None, :] / 10.0)    # centred so the mid-slice channel is unchanged


def _slice(pk, cls_is_vessel, B, g, cfg):
    """One slice per example -> (B,15,25) linear energy per window minute (unit-mean spectrum scale)."""
    dev = pk["S"].device
    R = lambda *s: torch.rand(*s, device=dev, generator=g)
    sv, nv = pk["vessel"]; sb, nb = pk["background"]
    iv = torch.randint(len(sv), (B,), device=dev, generator=g); ib = torch.randint(len(sb), (B,), device=dev, generator=g)
    start = torch.where(cls_is_vessel, sv[iv], sb[ib]); n = torch.where(cls_is_vessel, nv[iv], nb[ib]).float()
    r = cfg.stretch_lo + R(B) * (cfg.stretch_hi - cfg.stretch_lo)
    dur = (cfg.dur_lo + R(B) * (cfg.dur_hi - cfg.dur_lo)) * SEG                 # output segments wanted
    if cfg.p_long > 0:
        dur = torch.where(R(B) < cfg.p_long, (cfg.long_lo + R(B) * (cfg.long_hi - cfg.long_lo)) * SEG, dur)
    dur = torch.minimum(dur, n * r).clamp(min=4.0)                              # cannot exceed the stretched clip
    if cfg.src_seg > 0:
        Ls = torch.minimum(torch.full_like(n, cfg.src_seg), n)                  # whole clip when it is no longer than the section
        r = torch.where(R(B) < cfg.p_r1, torch.ones_like(n), cfg.r_lo + R(B) * (cfg.r_hi - cfg.r_lo))
        dur = (Ls * r).clamp(min=4.0)
    src0 = R(B) * (n - dur / r).clamp(min=0)                                    # where the slice starts in the clip
    if cfg.exact > 0 and cfg.src_seg > 0:
        # exact recipe: the minute's energy is the source energy over the mapped source interval, times r/30
        t0 = R(B) * (N_MIN * SEG + dur * 0.6) - dur * 0.6                       # continuous start, in 2 s units
        tb = torch.arange(N_MIN + 1, device=dev, dtype=torch.float32)[None] * SEG
        a = torch.minimum(torch.maximum(tb, t0[:, None]), (t0 + dur)[:, None])
        sp = (src0[:, None] + (a - t0[:, None]) / r[:, None]).clamp(min=0); sp = torch.minimum(sp, n[:, None]).double()
        i0 = torch.minimum(sp.floor(), (n[:, None] - 1).double()).long(); fr = (sp - i0)[..., None]; gi = i0 + start[:, None]
        Cv = pk["C"][gi] * (1 - fr) + pk["C"][gi + 1] * fr                       # (B,16,25) cumulative energy at minute edges
        E = ((Cv[:, 1:] - Cv[:, :-1]) * (r[:, None, None].double() / SEG)).float()
        return _apply_channel(E, B, g, cfg, dev), torch.where(cls_is_vessel, iv, len(sv) + ib)
    t0 = torch.floor(R(B) * (N_MIN * SEG + dur * 0.6) - dur * 0.6)              # slot where it starts in the window
    slot = torch.arange(N_MIN * SEG, device=dev)[None, :].float()
    u = slot - t0[:, None]
    valid = (u >= 0) & (u < dur[:, None])
    si = (src0[:, None] + u / r[:, None]).clamp(min=0)
    si = torch.minimum(si, (n - 1)[:, None]).long() + start[:, None]
    E = pk["S"][si] * valid[..., None]                                          # (B,450,25)
    env = torch.ones_like(u)
    tc = R(B) * dur; wd = (0.3 + R(B)) * dur; k = 0.5 + 1.5 * R(B)
    e2 = (1.0 + ((u - tc[:, None]) / wd[:, None]) ** 2) ** (-k[:, None])
    env = torch.where((R(B) < cfg.p_envelope)[:, None], e2, env)
    E = (E * env[..., None]).view(B, N_MIN, SEG, N_BANDS).mean(2)
    return _apply_channel(E, B, g, cfg, dev), torch.where(cls_is_vessel, iv, len(sv) + ib)


def bg_weights(BG, cfg):
    """Sampling weights over background windows (N,15,25 dB): tilt towards louder and more variable windows."""
    lev = BG.flatten(1).median(1).values; sd = BG.std(1).mean(1)
    w = torch.exp(cfg.bg_lev_tilt * (lev - lev.mean()) / 10.0) * sd.clamp(min=0.05) ** cfg.bg_sd_pow
    return w / w.sum()


def sim_batch2(BG, pk, B, g, cfg=Sim2Config(), maps=False, with_ids=False, bgw=None):
    """Returns mixture dB with NaN (B,15,25), vessel share (B,), non-vessel added share (B,).
    bgw: optional sampling weights over BG rows (see bg_weights)."""
    dev = BG.device
    R = lambda *s: torch.rand(*s, device=dev, generator=g)
    bi = torch.randint(len(BG), (B,), device=dev, generator=g) if bgw is None else torch.multinomial(bgw, B, replacement=True, generator=g)
    bg_db = BG[bi]
    med = bg_db.flatten(1).median(1).values[:, None, None]
    bg = 10.0 ** ((bg_db - med) / 10.0)
    obs = torch.ones(B, N_MIN, 1, device=dev, dtype=torch.bool)
    obs[:, 0, 0] = R(B) >= cfg.p_miss_first
    obs[:, -1, 0] = R(B) >= cfg.p_miss_last
    b = (bg * obs).sum((1, 2))
    cum = torch.cumsum(torch.tensor(cfg.p_events, device=dev), 0)
    K = (R(B)[:, None] > cum[None, :-1]).sum(1)                                 # number of slices 0..3
    ves = torch.zeros_like(bg); dec = torch.zeros_like(bg)
    top = torch.zeros_like(bg); ids = torch.full(bg.shape, -1, dtype=torch.long, device=dev)   # strongest slice per cell
    for j in range(len(cfg.p_events) - 1):
        isv = R(B) < cfg.p_vessel
        E, cid = _slice(pk, isv, B, g, cfg)
        E = E * obs
        a = E.sum((1, 2))
        u = cfg.u_lo + R(B) * (cfg.u_hi - cfg.u_lo)
        if cfg.u_sd_db > 0:
            u = torch.sigmoid((cfg.u_mu_db + cfg.u_sd_db * torch.randn(B, device=dev, generator=g)) * (math.log(10.0) / 10.0)).clamp(0.002, cfg.u_hi)
        u = torch.where((K > j) & (a > 0), u, torch.zeros_like(u))
        if cfg.snr_sd_db > 0:
            snr = (cfg.snr_mu_db + cfg.snr_sd_db * torch.randn(B, device=dev, generator=g)).clamp(cfg.snr_lo_db, cfg.snr_hi_db)
            peak = E.sum(2).max(1).values; bm = b / obs.sum((1, 2)).clamp(min=1)          # loudest slice minute; mean background minute
            sc = 10.0 ** (snr / 10.0) * bm / peak.clamp(min=1e-30)
            E = E * torch.where((K > j) & (a > 0), sc, torch.zeros_like(sc))[:, None, None]
        else:
            E = E * (u * b / ((1 - u) * a.clamp(min=1e-30)))[:, None, None]
        ids = torch.where(E > top, cid[:, None, None].expand_as(ids), ids); top = torch.maximum(top, E)
        ves = ves + torch.where(isv[:, None, None], E, torch.zeros_like(E))
        dec = dec + torch.where(isv[:, None, None], torch.zeros_like(E), E)
    total = bg + ves + dec
    den = (total * obs).sum((1, 2))
    X = 10.0 * torch.log10(total) + med
    if cfg.round_db:
        X = torch.round(X / cfg.round_db) * cfg.round_db
    X = torch.where(obs, X, torch.full_like(X, float("nan")))
    if with_ids:   # also: which library recording dominates each cell (-1 where the background does)
        ids = torch.where(top > bg, ids, torch.full_like(ids, -1))
        return X, ves.sum((1, 2)) / den, dec.sum((1, 2)) / den, ves / total, dec / total, ids
    if maps:   # per-cell fractions of the mixture energy: vessel-added, non-vessel-added
        return X, ves.sum((1, 2)) / den, dec.sum((1, 2)) / den, ves / total, dec / total
    return X, ves.sum((1, 2)) / den, dec.sum((1, 2)) / den

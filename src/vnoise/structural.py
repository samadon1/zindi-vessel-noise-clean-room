"""Structural share estimator: no training, a fixed per-window transform.

Minutes whose levels sit clearly above the window's own per-band baseline across
many bands are treated as passage minutes; the background in those minutes is
taken from the other minutes of the same window, band by band.
"""
import numpy as np


def structural_share(X, thr_db=3.0, min_frac_bands=0.5, return_mask=False):
    """X (n,15,25) dB with NaN. Returns share estimate (n,) in [0,1]."""
    X = np.asarray(X, np.float64)
    lin = 10.0 ** (X / 10.0)
    base = np.nanmedian(X, axis=1, keepdims=True)                 # per-band dB baseline
    ex = X - base
    frac = np.nanmean(ex > thr_db, axis=2)                        # share of bands raised, per minute
    on = frac >= min_frac_bands                                   # passage minutes
    on &= np.isfinite(X).any(2)
    off = ~on & np.isfinite(X).any(2)
    off3 = off[:, :, None] & np.isfinite(X)
    bg = np.where(off3, lin, 0.0).sum(1) / np.maximum(off3.sum(1), 1)   # linear mean of quiet minutes per band
    bg = np.where(off3.sum(1) > 0, bg, 10.0 ** (base[:, 0] / 10.0))
    add = np.where(on[:, :, None], np.maximum(np.nan_to_num(lin) - bg[:, None, :], 0.0), 0.0)
    tot = np.nansum(lin, axis=(1, 2))
    s = np.clip(add.sum((1, 2)) / np.maximum(tot, 1e-300), 0, 1)
    return (s, on) if return_mask else s

"""Cut 15-minute background windows from the released South African archive."""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from .core import BAND_CENTRES, N_MIN

SA_DIR = Path("data/sa/acoustics")
CACHE = Path("data/cache/bg_windows.npz")


def band_columns(test_csv=None):
    """Use the published 25-band grid; an explicit CSV still supports custom input schemas."""
    if test_csv is None:
        return [f"TOL_{round(float(hz), 1):g}" for hz in BAND_CENTRES]
    cols = pd.read_csv(test_csv, nrows=0).columns[1:26]
    return [c.split("_", 1)[1] for c in cols]          # 'TOL_31.6' ...


def build(stride=15, min_finite_minutes=15):
    """Windows of 15 consecutive one-minute rows (60 s steps) from one recorder at one site.

    Rows shorter than 55 s are kept in place but set to NaN (not observed).
    Returns dict of arrays: X (n, 15, 25) dB float32, site, recorder, t0.
    """
    bands = band_columns()
    X, site, rec, t0 = [], [], [], []
    for p in sorted(glob.glob(str(SA_DIR / "*.parquet"))):
        d = pd.read_parquet(p, columns=["site", "recorder", "t", "dur"] + bands)
        for (s, r), g in d.groupby(["site", "recorder"], sort=True):
            g = g.sort_values("t").drop_duplicates("t")
            t = g["t"].to_numpy("datetime64[s]").astype("int64")
            x = g[bands].to_numpy(np.float32).copy()
            x[g["dur"].to_numpy() < 55] = np.nan
            # snap to the minute grid (some files start at hh:mm:02)
            step = np.diff(np.round(t / 60.0).astype("int64"))
            run_id = np.concatenate([[0], np.cumsum(step != 1)])
            starts = np.flatnonzero(np.concatenate([[True], run_id[1:] != run_id[:-1]]))
            ends = np.concatenate([starts[1:], [len(t)]])
            for a, b in zip(starts, ends):
                for i in range(a, b - N_MIN + 1, stride):
                    w = x[i:i + N_MIN]
                    if np.isfinite(w).all(axis=1).sum() >= min_finite_minutes:
                        X.append(w); site.append(s); rec.append(r); t0.append(t[i])
    return dict(X=np.stack(X), site=np.array(site), recorder=np.array(rec),
                t0=np.array(t0, dtype="int64"))


def load(rebuild=False):
    if CACHE.exists() and not rebuild:
        z = np.load(CACHE, allow_pickle=False)
        return {k: z[k] for k in z.files}
    out = build()
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    return out


# Held-out stations never seen in training or tuning; the rest is split by time.
HOLDOUT_SITES = ("2 Durban", "13 Saldhana Bay", "4 Bird Island")


def split(bg, time_frac=0.2):
    """Returns boolean masks (train, val_time, val_station).

    val_station: every window from HOLDOUT_SITES.
    val_time: the last `time_frac` of each remaining recorder's windows by time.
    """
    n = len(bg["t0"])
    val_station = np.isin(bg["site"], HOLDOUT_SITES)
    val_time = np.zeros(n, bool)
    key = np.char.add(np.char.add(bg["site"], "|"), bg["recorder"])
    for k in np.unique(key[~val_station]):
        idx = np.flatnonzero((key == k) & ~val_station)
        idx = idx[np.argsort(bg["t0"][idx])]
        val_time[idx[int(len(idx) * (1 - time_frac)):]] = True
    return ~(val_station | val_time), val_time, val_station

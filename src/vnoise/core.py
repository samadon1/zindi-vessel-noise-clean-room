"""Core pieces shared by the simulator, validation and inference.

Everything here follows the competition Info/Data pages (read 12 Nov 2026):
- 25 deci-decade (third-octave, base-10) bands, centres 31.6 Hz .. 7.94 kHz
- a test window is 15 minutes x 25 bands of dB levels, NaN = not observed
- target = sum(added energy) / sum(mixture energy) over observed cells, linear units
- score = 1 - RMSE on that target
"""
from __future__ import annotations

import numpy as np

N_MIN = 15
N_BANDS = 25
BAND_INDEX = np.arange(15, 40)                 # 10**(15/10) = 31.6 Hz .. 10**(39/10) = 7943 Hz
BAND_CENTRES = 10.0 ** (BAND_INDEX / 10.0)
BAND_LO = BAND_CENTRES * 10.0 ** (-0.05)
BAND_HI = BAND_CENTRES * 10.0 ** (0.05)


def db_to_lin(db):
    return 10.0 ** (np.asarray(db, dtype=np.float64) / 10.0)


def lin_to_db(lin):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(np.asarray(lin, dtype=np.float64))


def audio_to_minute_bands(x, sr, seg_s=2.0):
    """Waveform -> (n_minutes, 25) band mean-square values in linear input units.

    Mirrors the starter notebook's reference conversion as described on the Data
    page: non-overlapping 2 s segments, mean removed, one-sided Hann PSD,
    integrated per band, 30 segments averaged per complete minute. Bands above
    Nyquist are NaN. A trailing incomplete minute is dropped.
    """
    x = np.asarray(x, dtype=np.float64)
    n = int(round(seg_s * sr))
    per_min = int(round(60.0 / seg_s))
    n_seg = len(x) // n
    n_minutes = n_seg // per_min
    if n_minutes == 0:
        return np.empty((0, N_BANDS))
    seg = x[: n_minutes * per_min * n].reshape(-1, n)
    seg = seg - seg.mean(axis=1, keepdims=True)
    w = np.hanning(n + 1)[:-1]                  # periodic Hann
    spec = np.fft.rfft(seg * w, axis=1)
    psd = (np.abs(spec) ** 2) / (sr * np.sum(w ** 2))
    psd[:, 1:-1] *= 2.0                         # one-sided
    f = np.fft.rfftfreq(n, 1.0 / sr)
    df = f[1] - f[0]
    out = np.full((seg.shape[0], N_BANDS), np.nan)
    for b in range(N_BANDS):
        if BAND_HI[b] > sr / 2:
            continue
        sel = (f >= BAND_LO[b]) & (f < BAND_HI[b])
        out[:, b] = psd[:, sel].sum(axis=1) * df
    return out.reshape(n_minutes, per_min, N_BANDS).mean(axis=1)


def mix(background_db, added_lin):
    """Add a linear-energy component to a dB background window.

    background_db: (15, 25) dB, NaN where not observed.
    added_lin:     (15, 25) linear energy in the background's units, >= 0.
    Returns (mixture_db, share). Cells missing in the background stay missing and
    are left out of both sums, as the Info page defines the target.
    """
    bg = db_to_lin(background_db)
    obs = np.isfinite(bg)
    add = np.where(obs, np.nan_to_num(added_lin, nan=0.0), 0.0)
    total = np.where(obs, bg + add, np.nan)
    denom = np.nansum(total)
    share = float(add.sum() / denom) if denom > 0 else 0.0
    return lin_to_db(total), share


def scale_to_share(background_db, added_lin, share):
    """Rescale `added_lin` so that mixing it gives exactly `share` (0 <= share < 1)."""
    obs = np.isfinite(background_db)
    b = db_to_lin(background_db)[obs].sum()
    a = np.nan_to_num(added_lin, nan=0.0)[obs].sum()
    if share <= 0 or a <= 0:
        return np.zeros_like(added_lin, dtype=np.float64)
    return added_lin * (share * b / ((1.0 - share) * a))


def score(y_true, y_pred):
    """Leaderboard metric: 1 - RMSE on share_added_vessel."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, 1.0)
    return 1.0 - float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

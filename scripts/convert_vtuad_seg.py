"""VTUAD v1.3.2 strict-interval WAVs -> band energy per 2-second segment.

Same reference conversion as the starter notebook, but the 30 segments of each minute
are kept apart so that a slice can start at any 2 s offset and be time-stretched before
it is averaged to minutes. Writes data/cache/vtuad_seg.npz (S float32 (n_seg,25)) and
data/cache/vtuad_seg_index.csv (name, cls, n_seg, start). Low memory: one minute at a time.
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
sys.path.insert(0, "src")
from vnoise.core import BAND_HI, BAND_LO, N_BANDS

V = Path("data/vtuad"); out, rows, pos = [], [], 0
for zname, c in [("vtuad_strict_wav_vessel.zip", "vessel"), ("vtuad_strict_wav_background.zip", "background")]:
    with zipfile.ZipFile(V / zname) as z:
        for n in [n for n in z.namelist() if n.lower().endswith(".wav")]:
            with sf.SoundFile(io.BytesIO(z.read(n))) as f:
                sr = f.samplerate; seg = 2 * sr
                w = np.hanning(seg + 1)[:-1]; fr = np.fft.rfftfreq(seg, 1.0 / sr); df = fr[1] - fr[0]
                sel = [(fr >= BAND_LO[b]) & (fr < BAND_HI[b]) for b in range(N_BANDS)]
                parts = []
                while True:
                    x = f.read(30 * seg, dtype="float32", always_2d=True)[:, 0]
                    k = len(x) // seg
                    if k == 0: break
                    s = x[:k * seg].astype(np.float64).reshape(k, seg); s -= s.mean(1, keepdims=True)
                    psd = np.abs(np.fft.rfft(s * w, axis=1)) ** 2 / (sr * np.sum(w ** 2)); psd[:, 1:-1] *= 2
                    parts.append(np.stack([psd[:, m].sum(1) * df for m in sel], 1))
                    if k < 30: break
            if not parts: continue
            p = np.concatenate(parts).astype(np.float32)
            rows.append(dict(name=n, cls=c, n_seg=len(p), start=pos)); pos += len(p); out.append(p)
    print(zname, "done", pos, flush=True)
np.savez_compressed("data/cache/vtuad_seg.npz", S=np.concatenate(out))
pd.DataFrame(rows).to_csv("data/cache/vtuad_seg_index.csv", index=False)
print(pd.DataFrame(rows).groupby("cls").n_seg.agg(["size", "sum"]))

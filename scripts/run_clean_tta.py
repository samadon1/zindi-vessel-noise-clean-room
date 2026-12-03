"""Inference-Only Exact Time-Reversal TTA (`0.5 * (f(X) + f(X.flip(1)))`) for Clean-Room Models.

Because `share_added_vessel` is strictly invariant to reversing the 15-minute time axis and every
clean-room model was trained on 2x time-reversed SA backgrounds, averaging forward and reverse
passes reduces prediction variance with zero retraining and zero Test.csv fitting.
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from vnoise.gpusim2 import cell_energy, pack_segments
from vnoise.libmatch_clean import build_library_clean, prep_clean
from vnoise.sa_bg_net import SABackgroundNet
from eval_v22_clean_ensemble import load_model, predict_split


TARGETS = [
    ("v20_wide49_val",  "runs/v20_clean_wide49_colab/results/best_v20_clean_wide49_val_ema.pt",     "res_wide",     49, False, "runs/v20_clean_wide49_colab/results/sub_v20_clean_wide49_val_best_ema_tta.csv"),
    ("v22_wide53_val",  "runs/v22_clean_wide53_val_colab/results/best_v22_clean_wide53_val_ema.pt", "res_wide",     53, False, "runs/v22_clean_wide53_val_colab/results/sub_v22_clean_wide53_val_best_ema_tta.csv"),
    ("v22_axial53_val", "runs/v22_clean_axial53_val_colab/results/best_v22_clean_axial53_val_ema.pt","ms_axial",    53, False, "runs/v22_clean_axial53_val_colab/results/sub_v22_clean_axial53_val_best_ema_tta.csv"),
    ("v22_unet53_all",  "runs/v22_clean_unet53_all_colab/results/best_v22_clean_unet53_all_ema.pt", "pyramid_unet", 53, False, "runs/v22_clean_unet53_all_colab/results/sub_v22_clean_unet53_all_best_ema_tta.csv"),
    ("v23_wide53_a50",  "runs/v23_clean_wide53_a50_colab/results/best_v23_clean_wide53_a50_ema.pt", "res_wide",     53, False, "runs/v23_clean_wide53_a50_colab/results/sub_v23_clean_wide53_a50_best_ema_tta.csv"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    dev = torch.device(a.device)

    todo = [
        t for t in TARGETS
        if Path(t[1]).is_file()
        and (a.models is None or t[0] in a.models)
        and (a.force or not Path(t[5]).is_file())
    ]
    if not todo:
        print("Nothing to run (all TTA CSVs already exist or checkpoints missing).", flush=True)
        return

    t0 = time.time()
    S = np.load("data/cache/vtuad_seg.npz")["S"]
    idx = pd.read_csv("data/cache/vtuad_seg_index.csv")
    pk = pack_segments(S, idx, dev)
    lib = build_library_clean(pk)

    te = pd.read_csv("data/raw/Test.csv", dtype={"ID": str}).set_index("ID")
    samp = pd.read_csv("data/raw/sample_submission.csv", dtype={"ID": str}).set_index("ID")
    Xt = torch.from_numpy(te.loc[samp.index].to_numpy(np.float32).reshape(-1, 15, 25)).to(dev)

    def precomp(X):
        outs, ws = [], []
        with torch.no_grad():
            for i in range(0, len(X), 64):
                xb = X[i:i + 64]
                outs.append(prep_clean(xb, lib, clean53=True).cpu())
                ws.append(cell_energy(xb).cpu())
        return torch.cat(outs), torch.cat(ws)

    Tf, Wf = precomp(Xt)
    Tr, Wr = precomp(Xt.flip(1))
    print(f"Precomputed fwd+rev clean53 test features in {time.time()-t0:.1f}s", flush=True)

    for nm, pt, arch, cin, phys, out_csv in todo:
        t1 = time.time()
        net = load_model(pt, arch, cin, phys, len(idx), dev)
        pf = predict_split(net, Tf, Wf, cin, dev)
        pr = predict_split(net, Tr, Wr, cin, dev)
        p = np.clip(0.5 * (pf + pr), 0.0, 1.0).astype(np.float64)
        assert len(p) == 1500 and np.isfinite(p).all()
        sub = samp.copy()
        sub["share_added_vessel"] = p
        sub["score_added_vessel"] = p
        out_p = Path(out_csv)
        sub.to_csv(out_p)
        diff = float(np.sqrt(np.mean((pf - pr) ** 2)))
        print(f"  OK {nm:16s} -> {out_p.name} ({out_p.stat().st_size}B, mean={p.mean():.5f}, fwd-rev RMSD={diff:.5f}, {time.time()-t1:.1f}s)", flush=True)
        del net


if __name__ == "__main__":
    main()

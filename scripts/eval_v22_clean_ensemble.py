"""Strictly Held-Out Clean-Room Validation & Simplex Ensemble Evaluator (Zero Test.csv).

Generates exact `clean_vs` (p_drift=0.15, site_alpha=0.50) and `stat_vs` (p_drift=0.0, site_alpha=0.0)
unseen-station validation sets (Bird Island, Durban, Saldanha Bay, seed 2026), computes `clean53`
features once (slicing `[:, :49]` for `clean49` models), caches per-model predictions to `.npz`,
solves non-negative simplex weights on held-out validation, and optionally writes verified submission CSVs.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from vnoise import backgrounds as B
from vnoise.arch_v18 import build_arch_v18
from vnoise.core import score
from vnoise.gpusim2 import cell_energy, pack_segments
from vnoise.libmatch_clean import build_library_clean, prep_clean
from vnoise.sa_bg_net import SABackgroundNet
from vnoise.sim_clean import CleanSimConfig, legendre_channel_basis, sim_batch_clean
from train_v12 import shares
from train_v19_all import ConvBackboneV19


def proj_simplex(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    return np.maximum(v - theta, 0.0)


def fit_simplex(preds_dict, y_true):
    names = list(preds_dict.keys())
    P = np.stack([preds_dict[k] for k in names], axis=1).astype(np.float64)
    y = y_true.astype(np.float64)
    w = np.ones(len(names), dtype=np.float64) / len(names)
    G = (P.T @ P) / len(y)
    b = (P.T @ y) / len(y)
    step = 1.0 / (float(np.linalg.eigvalsh(G).max()) + 1e-12)
    for _ in range(4000):
        w = proj_simplex(w - step * (G @ w - b))
    return dict(zip(names, [round(float(x), 4) for x in w])), float(score(y, P @ w))


def inv_mse_weights(preds_dict, y_true):
    names = list(preds_dict.keys())
    mses = {k: float(np.mean((preds_dict[k] - y_true) ** 2)) for k in names}
    inv = {k: 1.0 / max(v, 1e-12) for k, v in mses.items()}
    s = sum(inv.values())
    w = {k: round(inv[k] / s, 4) for k in names}
    p = sum(w[k] * preds_dict[k] for k in names)
    return w, float(score(y_true, p))


MODEL_SPECS = [
    ("v24_wide76_a50",  "runs/v24_clean_wide76_a50_colab/results/best_v24_clean_wide76_a50_ema.pt",  "res_wide",     76, False, "runs/v24_clean_wide76_a50_colab/results/sub_v24_clean_wide76_a50_final_ema_tta.csv"),
    ("v24_axial76_a50", "runs/v24_clean_axial76_a50_colab/results/best_v24_clean_axial76_a50_ema.pt","ms_axial",     76, False, "runs/v24_clean_axial76_a50_colab/results/sub_v24_clean_axial76_a50_final_ema.csv"),
    ("v24_unet76_all",  "runs/v24_clean_unet76_all_colab/results/best_v24_clean_unet76_all_ema.pt",  "pyramid_unet", 76, False, "runs/v24_clean_unet76_all_colab/results/sub_v24_clean_unet76_all_final_ema.csv"),
    ("v23_wide53_a50",  "runs/v23_clean_wide53_a50_colab/results/best_v23_clean_wide53_a50_ema.pt",  "res_wide",     53, False, "runs/v23_clean_wide53_a50_colab/results/sub_v23_clean_wide53_a50_best_ema_tta.csv"),
    ("v22_wide69_val",  "runs/v22_clean_wide69_val_colab/results/best_v22_clean_wide69_val_ema.pt",  "res_wide",     69, False, "runs/v22_clean_wide69_val_colab/results/sub_v22_clean_wide69_val_final_ema.csv"),
    ("v22_wide53_val",  "runs/v22_clean_wide53_val_colab/results/best_v22_clean_wide53_val_ema.pt",  "res_wide",     53, False, "runs/v22_clean_wide53_val_colab/results/sub_v22_clean_wide53_val_best_ema_tta.csv"),
    ("v22_axial53_val", "runs/v22_clean_axial53_val_colab/results/best_v22_clean_axial53_val_ema.pt","ms_axial",     53, False, "runs/v22_clean_axial53_val_colab/results/sub_v22_clean_axial53_val_final_ema.csv"),
    ("v22_unet53_all",  "runs/v22_clean_unet53_all_colab/results/best_v22_clean_unet53_all_ema.pt",  "pyramid_unet", 53, False, "runs/v22_clean_unet53_all_colab/results/sub_v22_clean_unet53_all_final_ema.csv"),
    ("v20_wide49_val",  "runs/v20_clean_wide49_colab/results/best_v20_clean_wide49_val_ema.pt",      "res_wide",     49, False, "runs/v20_clean_wide49_colab/results/sub_v20_clean_wide49_val_best_ema_tta.csv"),
    ("v20_unet49_all",  "runs/v20_clean_unet49_all_colab/results/best_v20_clean_unet49_all_ema.pt",  "pyramid_unet", 49, False, "runs/v20_clean_unet49_all_colab/results/sub_v20_clean_unet49_all_final_ema.csv"),
    ("v20_unet49_val",  "runs/v20_clean_unet49_val_colab/results/best_v20_clean_unet49_val_ema.pt",  "pyramid_unet", 49, False, "runs/v20_clean_unet49_val_colab/results/sub_v20_clean_unet49_val_final_ema.csv"),
]


def _slice_feat(T_full, cin):
    if T_full.shape[1] == cin:
        return T_full
    if cin == 49:
        return T_full[:, :49]
    if cin == 69:
        return T_full[:, :69]
    if T_full.shape[1] == 76:
        if cin == 53:
            return torch.cat([T_full[:, :49], T_full[:, 69:73]], dim=1)
        if cin == 56:
            return torch.cat([T_full[:, :49], T_full[:, 69:76]], dim=1)
    return T_full[:, :cin]


def load_model(pt_path, arch, cin, use_phys_refiner, n_ids, dev):
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    if arch in ("res_wide", "ms_axial"):
        def_w = 320 if arch == "res_wide" else 288
        def_d = 14 if arch == "res_wide" else 12
        net = ConvBackboneV19(
            arch=arch, width=def_w, depth=def_d, n_ids=n_ids, cin=cin, use_phys_refiner=use_phys_refiner
        ).to(dev)
    else:
        net = build_arch_v18(
            arch=arch, width=None, depth=None, n_ids=n_ids, cin=cin, use_phys_refiner=use_phys_refiner
        ).to(dev)
    net.load_state_dict(sd)
    net.eval()
    return net


def predict_split(net, T_full, W, cin, dev, batch=64):
    outs = []
    with torch.no_grad():
        for i in range(0, len(T_full), batch):
            xb = _slice_feat(T_full[i:i + batch], cin).to(dev, dtype=torch.float32)
            wb = W[i:i + batch].to(dev, dtype=torch.float32)
            sv, _, _ = shares(net(xb), wb)
            outs.append(sv.float().cpu().numpy())
    return np.concatenate(outs)


def write_verified_sub(csv_map, weights, out_path):
    dfs = {k: pd.read_csv(csv_map[k], dtype={"ID": str}).set_index("ID") for k in weights if weights[k] > 0}
    ref_idx = next(iter(dfs.values())).index
    pred = np.zeros(len(ref_idx), dtype=np.float64)
    w_sum = 0.0
    for k, w in weights.items():
        if w <= 0:
            continue
        assert (dfs[k].index == ref_idx).all(), f"ID mismatch in {k}"
        pred += w * dfs[k]["share_added_vessel"].to_numpy(np.float64)
        w_sum += w
    pred = np.clip(pred / w_sum, 0.0, 1.0)
    assert np.isfinite(pred).all() and len(pred) == 1500
    out_df = pd.DataFrame({"ID": ref_idx, "share_added_vessel": pred, "score_added_vessel": pred})
    out_df.to_csv(out_path, index=False)
    print(f"WROTE VERIFIED SUB: {out_path} ({out_path.stat().st_size} bytes, mean={pred.mean():.5f}, std={pred.std():.5f})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-val", type=int, default=2048)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("runs/eval_v22"))
    ap.add_argument("--write-sub", type=Path, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)

    specs = [s for s in MODEL_SPECS if Path(s[1]).is_file() and (a.models is None or s[0] in a.models)]
    print(f"Found {len(specs)} checkpoints: {[s[0] for s in specs]}", flush=True)

    cache_y = a.out / f"val_targets_n{a.n_val}.npz"
    need_feats = any(not (a.out / f"val_pred_{s[0]}_n{a.n_val}.npz").is_file() for s in specs) or not cache_y.is_file()

    splits_data = {}
    n_ids = 0
    if need_feats:
        t0 = time.time()
        S = np.load("data/cache/vtuad_seg.npz")["S"]
        idx = pd.read_csv("data/cache/vtuad_seg_index.csv")
        n_ids = len(idx)
        pk = pack_segments(S, idx, dev)
        lib = build_library_clean(pk)
        bg = B.load()
        _, _, vs = B.split(bg)
        val_cfg = CleanSimConfig(site_alpha=0.50, p_drift=0.15)
        stat_cfg = CleanSimConfig(site_alpha=0.0, p_drift=0.0)
        leg_basis = legendre_channel_basis(dev)
        sabg_net = SABackgroundNet().to(dev).eval()
        sabg_net.load_state_dict(torch.load("runs/sa_bg_net/sa_bg_val_ema.pt", map_location=dev, weights_only=True))
        gv = torch.Generator(device=dev)
        gv.manual_seed(2026)

        with torch.no_grad():
            Bv = torch.from_numpy(bg["X"][vs]).to(dev)
            y_dict = {}
            for nm, vcfg in (("clean_vs", val_cfg), ("stat_vs", stat_cfg)):
                Xv, yv, _, _, _, _ = sim_batch_clean(Bv, pk, a.n_val, gv, vcfg, basis=leg_basis)
                outs, ws = [], []
                for i in range(0, len(Xv), 64):
                    x = Xv[i:i + 64]
                    outs.append(prep_clean(x, lib, compact49=False, clean53=False, clean76=True, sabg_net=sabg_net).cpu())
                    ws.append(cell_energy(x).cpu())
                T76 = torch.cat(outs)
                Wv = torch.cat(ws)
                splits_data[nm] = (T76, Wv, yv.cpu().numpy())
                y_dict[nm] = yv.cpu().numpy()
                del Xv
            np.savez_compressed(cache_y, **y_dict)
        print(f"Precomputed clean76 held-out splits (n={a.n_val}) in {time.time()-t0:.1f}s", flush=True)
    else:
        idx = pd.read_csv("data/cache/vtuad_seg_index.csv")
        n_ids = len(idx)
        y_npz = np.load(cache_y)
        for nm in ("clean_vs", "stat_vs"):
            splits_data[nm] = (None, None, y_npz[nm])

    preds = {"clean_vs": {}, "stat_vs": {}}
    csv_map = {s[0]: s[5] for s in specs}

    for nm, pt, arch, cin, phys, _ in specs:
        p_file = a.out / f"val_pred_{nm}_n{a.n_val}.npz"
        if p_file.is_file():
            z = np.load(p_file)
            preds["clean_vs"][nm] = z["clean_vs"]
            preds["stat_vs"][nm] = z["stat_vs"]
            print(f"  [cached] {nm:16s} | clean_vs={score(splits_data['clean_vs'][2], z['clean_vs']):.5f} | stat_vs={score(splits_data['stat_vs'][2], z['stat_vs']):.5f}", flush=True)
        else:
            t1 = time.time()
            net = load_model(pt, arch, cin, phys, n_ids, dev)
            p_c = predict_split(net, splits_data["clean_vs"][0], splits_data["clean_vs"][1], cin, dev)
            p_s = predict_split(net, splits_data["stat_vs"][0], splits_data["stat_vs"][1], cin, dev)
            np.savez_compressed(p_file, clean_vs=p_c, stat_vs=p_s)
            preds["clean_vs"][nm] = p_c
            preds["stat_vs"][nm] = p_s
            print(f"  [eval  ] {nm:16s} | clean_vs={score(splits_data['clean_vs'][2], p_c):.5f} | stat_vs={score(splits_data['stat_vs'][2], p_s):.5f} ({time.time()-t1:.1f}s)", flush=True)
            del net

    summary = {"n_val": a.n_val, "singles": {}, "ensembles": {}}
    for sp in ("clean_vs", "stat_vs"):
        y = splits_data[sp][2]
        summary["singles"][sp] = {k: round(float(score(y, v)), 5) for k, v in preds[sp].items()}
        w_sim, s_sim = fit_simplex(preds[sp], y)
        w_inv, s_inv = inv_mse_weights(preds[sp], y)
        summary["ensembles"][sp] = {
            "all_simplex": {"weights": w_sim, "score": round(s_sim, 5)},
            "all_inv_mse": {"weights": w_inv, "score": round(s_inv, 5)},
        }
        print(f"\n=== {sp} (n={a.n_val}) ===", flush=True)
        print(f"  Simplex ALL : {s_sim:.5f} | weights={w_sim}", flush=True)
        print(f"  Inv-MSE ALL : {s_inv:.5f} | weights={w_inv}", flush=True)
        if "v22_wide53_val" in preds[sp] and "v22_axial53_val" in preds[sp]:
            sub2 = {k: preds[sp][k] for k in ("v22_wide53_val", "v22_axial53_val")}
            w2, s2 = fit_simplex(sub2, y)
            w2i, s2i = inv_mse_weights(sub2, y)
            summary["ensembles"][sp]["v22_2fam_simplex"] = {"weights": w2, "score": round(s2, 5)}
            summary["ensembles"][sp]["v22_2fam_inv_mse"] = {"weights": w2i, "score": round(s2i, 5)}
            print(f"  v22 2-Fam Simplex: {s2:.5f} | weights={w2}", flush=True)
            print(f"  v22 2-Fam Inv-MSE: {s2i:.5f} | weights={w2i}", flush=True)

    # Combined unseen-station objective (50% clean_vs + 50% stat_vs)
    y_comb = np.concatenate([splits_data["clean_vs"][2], splits_data["stat_vs"][2]])
    p_comb = {k: np.concatenate([preds["clean_vs"][k], preds["stat_vs"][k]]) for k in preds["clean_vs"]}
    w_comb, s_comb = fit_simplex(p_comb, y_comb)
    summary["ensembles"]["combined_vs_simplex"] = {"weights": w_comb, "score": round(s_comb, 5)}
    print(f"\n=== COMBINED clean_vs + stat_vs (n={len(y_comb)}) ===", flush=True)
    print(f"  Simplex ALL      : {s_comb:.5f} | weights={w_comb}", flush=True)
    p_val_only = {k: v for k, v in p_comb.items() if not k.endswith("_all")}
    if len(p_val_only) >= 2:
        w_vo, s_vo = fit_simplex(p_val_only, y_comb)
        w_vo_c, s_vo_c = fit_simplex({k: preds["clean_vs"][k] for k in p_val_only}, splits_data["clean_vs"][2])
        summary["ensembles"]["val_only_combined_simplex"] = {"weights": w_vo, "score": round(s_vo, 5)}
        summary["ensembles"]["val_only_clean_vs_simplex"] = {"weights": w_vo_c, "score": round(s_vo_c, 5)}
        print(f"  VAL-ONLY Comb    : {s_vo:.5f} | weights={w_vo}", flush=True)
        print(f"  VAL-ONLY clean_vs: {s_vo_c:.5f} | weights={w_vo_c}", flush=True)

    (a.out / f"summary_n{a.n_val}.json").write_text(json.dumps(summary, indent=2))
    if a.write_sub is not None:
        write_verified_sub(csv_map, w_vo if len(p_val_only) >= 2 else w_comb, a.write_sub)


if __name__ == "__main__":
    main()

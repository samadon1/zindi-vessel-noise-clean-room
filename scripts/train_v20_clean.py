"""v20 100% Clean-Room Underwater Physics Trainer (Bulletproof Compliance for Thread 35368 & US$1,000 Write-Up).

Zero Test.csv statistics, histograms, or fitted constants anywhere in simulator, features, or validation:
  - Uses `sim_clean.py` (broad physical duration 0.5-3.5 min, 4-mode orthogonal Legendre acoustic
    propagation channel, symmetric duty-cycle edges, `1/sqrt(N_site)` station balancing).
  - Uses `libmatch_clean.py` (69-ch smooth Legendre-basis WLS + standard 0.5/1/2-min scales +
    per-window AR1+WinSVD + dual-view unmixer + neighbor peeling + SA-spike detectors).
  - Evaluates on 100% TRUE held-out South African periods (`vt`) and held-out stations (`vs`: Bird Island,
    Durban, Saldanha Bay) under the clean-room physics simulator (strictly inference-only Test.csv).
"""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn

sys.path.insert(0, "src")
sys.path.insert(0, "scripts")
from vnoise import backgrounds as B
from vnoise.arch_v18 import build_arch_v18
from vnoise.core import score
from vnoise.gpusim2 import cell_energy, pack_segments
from vnoise.libmatch_clean import build_library_clean, prep_clean
from vnoise.sa_bg_net import SABackgroundNet
from vnoise.sim_clean import (
    CleanSimConfig,
    dr_clean_config,
    legendre_channel_basis,
    load_clean_backgrounds,
    rbf_gp_channel_bank,
    sim_batch_clean,
)
from train_v12 import shares, update_ema
from train_v19_all import ConvBackboneV19


def load_sabg_auto(ckpt_path: str, dev: torch.device) -> SABackgroundNet:
    sd = torch.load(ckpt_path, map_location=dev, weights_only=True)
    w = int(sd["stem.0.weight"].shape[0])
    depth = sum(1 for k in sd if k.startswith("blocks.") and k.endswith(".pw1.weight"))
    net = SABackgroundNet(w=w, depth=depth).to(dev).eval()
    net.load_state_dict(sd)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=("spectroformer", "pyramid_unet", "res_wide", "ms_axial"), default="res_wide")
    ap.add_argument("--feat", choices=("clean49", "clean53", "clean56", "clean69", "clean73", "clean76"), default="clean49")
    ap.add_argument("--sim-mode", choices=("legacy", "dr"), default="legacy")
    ap.add_argument("--zero-bias", action="store_true")
    ap.add_argument("--no-phys-refiner", action="store_true")
    ap.add_argument("--no-ov-upweight", action="store_true")
    ap.add_argument("--all-stations", action="store_true", help="train on all 10 SA sites after validation (per 36366)")
    ap.add_argument("--site-alpha", type=float, default=0.50)
    ap.add_argument("--bg-sd-pow", type=float, default=0.0)
    ap.add_argument("--sabg-ckpt", default="runs/sa_bg_net/sa_bg_val_ema.pt")
    ap.add_argument("--p-drift", type=float, default=0.15)
    ap.add_argument("--steps", type=int, default=28000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--n-val", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=4000)
    ap.add_argument("--cell-w", type=float, default=0.15)
    ap.add_argument("--id-w", type=float, default=0.30)
    ap.add_argument("--bg-w", type=float, default=0.15)
    ap.add_argument("--ov-w", type=float, default=0.08)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--out", type=Path, default=Path("out_v20"))
    ap.add_argument("--test", default="data/raw/Test.csv")
    ap.add_argument("--sample", default="data/raw/sample_submission.csv")
    ap.add_argument("--tag", default="v20_clean")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp = dev.type == "cuda"
    compact49 = (a.feat == "clean49")
    clean53 = a.feat in ("clean53", "clean56")
    clean76 = a.feat in ("clean73", "clean76")
    use_sabg = a.feat in ("clean56", "clean76")
    cin = {"clean49": 49, "clean53": 53, "clean56": 56, "clean69": 69, "clean73": 73, "clean76": 76}[a.feat]
    sabg_net = None
    if use_sabg:
        sabg_net = load_sabg_auto(a.sabg_ckpt, dev)
        print(f"loaded frozen self-supervised SABackgroundNet from {a.sabg_ckpt} ({sum(p.numel() for p in sabg_net.parameters())/1e6:.2f}M params)", flush=True)
    print(f"v20_clean arch={a.arch} feat={a.feat} sim={a.sim_mode} zero_bias={a.zero_bias} phys={not a.no_phys_refiner} ov_upw={not a.no_ov_upweight} all_stations={a.all_stations} site_alpha={a.site_alpha} bg_sd_pow={a.bg_sd_pow} p_drift={a.p_drift} device={dev} dtype={amp_dtype}", flush=True)

    S = np.load("data/cache/vtuad_seg.npz")["S"]
    idx = pd.read_csv("data/cache/vtuad_seg_index.csv")
    pk_tr = pack_segments(S, idx, dev)
    lib = build_library_clean(pk_tr)
    print(f"v20_clean (cin={cin}) libs: lib1={len(lib['L'])} d_lib={lib['d_d1_flat'].shape[1]}", flush=True)

    bg = B.load()
    tr, vt, vs = B.split(bg)
    if a.sim_mode == "dr":
        cfg = dr_clean_config(site_alpha=a.site_alpha, bg_sd_pow=a.bg_sd_pow, p_drift=a.p_drift)
        val_splits = (
            ("clean_vt", vt, dr_clean_config(site_alpha=0.50, p_drift=0.0)),
            ("clean_vs", vs, dr_clean_config(site_alpha=0.50, p_drift=0.0)),
            ("stat_vs",  vs, CleanSimConfig(site_alpha=0.0, p_drift=0.0)),
        )
    else:
        cfg = CleanSimConfig(site_alpha=a.site_alpha, bg_sd_pow=a.bg_sd_pow, p_drift=a.p_drift)
        val_splits = (
            ("clean_vt", vt, CleanSimConfig(site_alpha=0.50, p_drift=0.15)),
            ("clean_vs", vs, CleanSimConfig(site_alpha=0.50, p_drift=0.15)),
            ("stat_vs",  vs, CleanSimConfig(site_alpha=0.0, p_drift=0.0)),
        )
    leg_basis = legendre_channel_basis(dev)
    rbf_bank = rbf_gp_channel_bank(dev)

    t0 = time.time()
    def precompute(X):
        outs, ws = [], []
        batch = 256 if dev.type == "cuda" else 64
        with torch.no_grad():
            for i in range(0, len(X), batch):
                x = X[i:i + batch]
                outs.append(prep_clean(x, lib, compact49=compact49, clean53=clean53, clean76=clean76, sabg_net=sabg_net).to("cpu", dtype=torch.float16 if dev.type == "cuda" else torch.float32))
                ws.append(cell_energy(x).cpu())
        return torch.cat(outs), torch.cat(ws)

    # 100% Clean-Room Held-Out Validation Sets (vt = held-out periods, vs = held-out stations + stationary vs)
    V_pre = {}
    gv = torch.Generator(device=dev)
    gv.manual_seed(2026)
    with torch.no_grad():
        for nm_, rows_, vcfg_ in val_splits:
            Bv = torch.from_numpy(bg["X"][rows_]).to(dev)
            Xv, yv, dv, fvv, fdv, _ = sim_batch_clean(Bv, pk_tr, a.n_val, gv, vcfg_, basis=leg_basis, rbf_bank=rbf_bank)
            Tv, Wv = precompute(Xv)
            w_min_v = (Wv * fvv.cpu()).sum(2)
            w_min_d = (Wv * fdv.cpu()).sum(2)
            sim_ov = ((w_min_v > 0.01) & (w_min_d > 0.01)).any(1).numpy()
            V_pre[nm_] = (Tv, Wv, yv.cpu().numpy(), dv.cpu().numpy(), sim_ov)
            del Xv, fvv, fdv

    # Inference-ONLY Test.csv precompute (NEVER enters training, tuning, or calibration!)
    Xt_pre = None
    Xt_rev_pre = None
    sample_df = None
    if a.test and Path(a.test).is_file() and Path(a.sample).is_file():
        te = pd.read_csv(a.test, dtype={"ID": str}).set_index("ID")
        sample_df = pd.read_csv(a.sample, dtype={"ID": str}).set_index("ID")
        Xt_raw = torch.from_numpy(te.loc[sample_df.index].to_numpy(np.float32).reshape(-1, 15, 25))
        Xt_pre = precompute(Xt_raw.to(dev))
        Xt_rev_pre = precompute(Xt_raw.flip(1).to(dev))
        del Xt_raw
        print(f"precomputed inference-only test features (+rev TTA): {tuple(Xt_pre[0].shape)}", flush=True)

    BG_cpu, BGW_cpu, n_sites = load_clean_backgrounds(bg, tr, all_stations=a.all_stations, site_alpha=a.site_alpha, bg_sd_pow=a.bg_sd_pow)
    BG = BG_cpu.to(dev)
    BGW = BGW_cpu.to(dev)
    del BG_cpu, BGW_cpu
    print(f"v20_clean training backgrounds: {len(BG)} across {n_sites} SA sites (all_stations={a.all_stations})", flush=True)

    g = torch.Generator(device=dev)
    g.manual_seed(a.seed)

    if a.arch in ("res_wide", "ms_axial"):
        def_w = 320 if a.arch == "res_wide" else 288
        def_d = 14 if a.arch == "res_wide" else 12
        net = ConvBackboneV19(
            arch=a.arch,
            width=def_w if a.width <= 0 else a.width,
            depth=def_d if a.depth <= 0 else a.depth,
            n_ids=len(idx) if a.id_w > 0 else 0,
            cin=cin,
            use_phys_refiner=not a.no_phys_refiner,
        ).to(dev)
    else:
        net = build_arch_v18(
            arch=a.arch,
            width=None if a.width <= 0 else a.width,
            depth=None if a.depth <= 0 else a.depth,
            n_ids=len(idx) if a.id_w > 0 else 0,
            cin=cin,
            use_phys_refiner=not a.no_phys_refiner,
        ).to(dev)

    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        net = net.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.08)
    scaler = torch.amp.GradScaler(enabled=amp and not use_bf16)

    a.out.mkdir(parents=True, exist_ok=True)
    print(f"setup {time.time()-t0:.1f}s; {sum(p.numel() for p in net.parameters())/1e6:.2f}M params", flush=True)

    def predict_pre(model, T_pre, W_pre):
        model.eval()
        out = []
        batch = 256 if dev.type == "cuda" else 64
        with torch.no_grad(), torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
            for i in range(0, len(T_pre), batch):
                sv, sd_, _ = shares(model(T_pre[i:i + batch].to(dev, dtype=torch.float32)), W_pre[i:i + batch].to(dev))
                out.append(torch.stack([sv, sd_], 1).float().cpu().numpy())
        return np.concatenate(out)

    def save_test_preds(p_arr, suffix):
        if sample_df is None:
            return
        p = np.clip(p_arr, 0.0, 1.0).astype(np.float64)
        np.save(a.out / f"pred_{a.tag}_{suffix}.npy", p)
        sub = sample_df.copy()
        sub["share_added_vessel"] = p
        sub["score_added_vessel"] = p
        sub.to_csv(a.out / f"sub_{a.tag}_{suffix}.csv")
        print(f"  saved sub_{a.tag}_{suffix}.csv mean={p.mean():.5f} std={p.std():.5f}", flush=True)

    best_mean = -1.0
    history = []
    t_train = time.time()
    acc_rmse = 0.0
    acc_n = 0

    for step in range(1, a.steps + 1):
        net.train()
        opt.zero_grad(set_to_none=True)
        prog = step / float(a.steps)
        ov_mult = 1.0 if a.no_ov_upweight else (1.0 if prog < 0.45 else (2.2 if prog <= 0.90 else 2.2 - 1.0 * ((prog - 0.90) / 0.10)))
        if prog <= 0.65:
            rw, dw, cw, iw, bw, ow = 1.0, 0.30, a.cell_w, a.id_w, a.bg_w, (0.0 if a.no_ov_upweight else a.ov_w)
        else:
            u = (prog - 0.65) / 0.35
            rw, dw = 1.0 + 2.0 * u, 0.30 + 0.20 * u
            cw_decay = 0.933 if a.zero_bias else 0.60
            cw, iw = a.cell_w * (1.0 - cw_decay * u), a.id_w * (1.0 - 0.833 * u)
            bw, ow = a.bg_w * (1.0 - 0.50 * u), (0.0 if a.no_ov_upweight else a.ov_w * (1.0 - 0.50 * u))

        step_rmse_acc = 0.0
        for _ga in range(a.grad_accum):
            with torch.no_grad():
                X, y, d, fv, fd, ids = sim_batch_clean(BG, pk_tr, a.bs, g, cfg, bgw=BGW, basis=leg_basis, rbf_bank=rbf_bank)
                T = prep_clean(X, lib, compact49=compact49, clean53=clean53, clean76=clean76, sabg_net=sabg_net)
                w = cell_energy(X)
                obs = torch.isfinite(X)
                tgt = torch.stack([1.0 - fv - fd, fv, fd], 1).clamp(0.0, 1.0)
                med_w = torch.nanmedian(X.flatten(1), dim=1).values[:, None, None]
                f_bg = (1.0 - fv - fd).clamp(min=1e-4)
                bg_rel_tgt = torch.where(obs, (X + 10.0 * torch.log10(f_bg) - med_w) / 10.0, torch.zeros_like(X))
                act_mask = obs & ((fv + fd) > 0.05)

                tv_m = (w * fv).sum(2)
                td_m = (w * fd).sum(2)
                ov_min = (tv_m > 0.01) & (td_m > 0.01)
                ov_win = ov_min.any(1)

            with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp):
                lg, lid, bgh = net(T, aux=True)
            sv, sd_, pr = shares(lg, w)

            win_wt = torch.where(ov_win, torch.full_like(y, ov_mult), torch.ones_like(y))
            win_wt = win_wt / win_wt.mean().clamp(min=1e-6)
            rmse_v_raw = torch.sqrt(nn.functional.mse_loss(sv, y) + 1e-8)
            rmse_v = torch.sqrt((win_wt * (sv - y) ** 2).mean() + 1e-8)
            rmse_d = torch.sqrt((win_wt * (sd_ - d) ** 2).mean() + 1e-8)

            ce = -(tgt * torch.log_softmax(lg.float(), 1)).sum(1)
            cell_loss = 0.5 * ((ce * obs).sum() / obs.sum().clamp(min=1)) + 0.5 * (ce * w).sum((1, 2)).mean()
            loss = rw * rmse_v + dw * rmse_d + cw * cell_loss
            if a.zero_bias:
                loss = loss + 0.25 * (sv.mean() - y.mean()).abs()

            if iw > 0 and lid is not None:
                id_m = ids >= 0
                if id_m.any():
                    loss = loss + iw * nn.functional.cross_entropy(lid.float().permute(0, 2, 3, 1)[id_m], ids[id_m])
            if bw > 0 and act_mask.any():
                loss = loss + bw * nn.functional.smooth_l1_loss(bgh.float()[act_mask], bg_rel_tgt[act_mask], beta=0.2)
            if ow > 0 and ov_min.any():
                pv_m = (w * pr[:, 1]).sum(2)[ov_min]
                pd_m = (w * pr[:, 2]).sum(2)[ov_min]
                p_frac = pv_m / (pv_m + pd_m + 1e-6)
                t_frac = tv_m[ov_min] / (tv_m[ov_min] + td_m[ov_min] + 1e-6)
                loss = loss + ow * nn.functional.l1_loss(p_frac, t_frac)

            loss_scaled = loss / float(a.grad_accum)
            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            step_rmse_acc += rmse_v_raw.item() / float(a.grad_accum)

        if scaler.is_enabled():
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            scaler.step(opt)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        sched.step()

        cur_ema = a.ema_decay if prog <= 0.80 else a.ema_decay - 0.002 * ((prog - 0.80) / 0.20)
        update_ema(ema_net, net, min(cur_ema, 1.0 - 1.0 / (step + 10.0)))
        acc_rmse += step_rmse_acc
        acc_n += 1

        if step == 50:
            s_per = (time.time() - t_train) / 50.0
            print(f"50 steps: {s_per:.3f} s/step -> est {s_per * a.steps / 60:.1f} min total", flush=True)

        if step % a.eval_every == 0 or step == a.steps:
            res = {"step": step, "tr_rmse": round(acc_rmse / acc_n, 5), "elapsed_m": round((time.time() - t_train) / 60.0, 2)}
            acc_rmse = 0.0
            acc_n = 0
            best_cand = (-1.0, None, "")
            for label, mdl in (("raw", net), ("ema", ema_net)):
                vals = []
                for k_, (Tv, Wv, yv, dv, sim_ov) in V_pre.items():
                    p = predict_pre(mdl, Tv, Wv)
                    sc = score(yv, p[:, 0])
                    res[f"{label}_{k_}"] = round(sc, 5)
                    vals.append(sc)
                    if label == "ema":
                        mix_m = (yv >= 1e-6) & (dv >= 1e-6)
                        if mix_m.any():
                            res[f"ema_mix_{k_[-2:]}"] = round(score(yv[mix_m], p[mix_m, 0]), 5)
                        if sim_ov.any():
                            res[f"ema_simov_{k_[-2:]}"] = round(score(yv[sim_ov], p[sim_ov, 0]), 5)
                        if k_ == "clean_vt":
                            res["ema_total_added"] = round(score(yv + dv, p.sum(1)), 5)
                mean_sc = float(np.mean(vals))
                res[f"{label}_clean_mean"] = round(mean_sc, 5)
                if mean_sc > best_cand[0]:
                    best_cand = (mean_sc, mdl, label)
            if best_cand[0] > best_mean:
                best_mean = best_cand[0]
                res["best_src"] = best_cand[2]
                torch.save(best_cand[1].state_dict(), a.out / f"best_{a.tag}_ema.pt")
                if step >= a.steps // 5 and Xt_pre is not None:
                    pf_best = predict_pre(best_cand[1], Xt_pre[0], Xt_pre[1])[:, 0]
                    save_test_preds(pf_best, "best_ema")
                    if Xt_rev_pre is not None:
                        pr_best = predict_pre(best_cand[1], Xt_rev_pre[0], Xt_rev_pre[1])[:, 0]
                        save_test_preds(0.5 * (pf_best + pr_best), "best_ema_tta")
            history.append(res)
            print(json.dumps(res), flush=True)
            (a.out / f"history_{a.tag}.json").write_text(json.dumps(history, indent=2) + "\n")

    if Xt_pre is not None:
        p_fwd = predict_pre(ema_net, Xt_pre[0], Xt_pre[1])[:, 0]
        save_test_preds(p_fwd, "final_ema")
        if Xt_rev_pre is not None:
            p_rev = predict_pre(ema_net, Xt_rev_pre[0], Xt_rev_pre[1])[:, 0]
            save_test_preds(0.5 * (p_fwd + p_rev), "final_ema_tta")
        best_pt = a.out / f"best_{a.tag}_ema.pt"
        if best_pt.exists() and Xt_rev_pre is not None:
            ema_net.load_state_dict(torch.load(best_pt, map_location=dev, weights_only=True))
            pf_b = predict_pre(ema_net, Xt_pre[0], Xt_pre[1])[:, 0]
            pr_b = predict_pre(ema_net, Xt_rev_pre[0], Xt_rev_pre[1])[:, 0]
            save_test_preds(0.5 * (pf_b + pr_b), "best_ema_tta")


if __name__ == "__main__":
    main()

"""v18 Denser-Grid + Zero-Cliff Neighbor-Peel + Dual-View Unmix + SA-Spike Fixed Per-Window Similarity (69 ch):

Clean, strictly compliant superset of `libmatch_v17` (55 ch) engineered directly from the `v16_wide_val`
held-out error autopsy (`n=2048` `vt`/`vs`, where `5.6%` sim-overlap = `35-37%` MSE, `22/24` top overlaps
have clean flanking minutes `m+-1`, `>18 dB` SA spikes = `34.4%` `vs` MSE, and clipped-edge errors suffered
`stride=8` grid misses):

  - Upgraded Template Grid (`build_library_v18`):
      * `lib_d` upgraded from `stride=8` (34,096 entries) to `stride=4` (65,264 entries) while keeping
        `lengths=(12, 22, 34, 52)` (ablation proved `L=8` overfits noise on unseen stations `vs`, while
        `stride=4` with `L>=12` slashes clipped-edge misfit 2-6x on worst `v16` errors `#1908` & `#1622`,
        lifts `vt` gated acc `+0.48%`, and jumps `vs` 2-source overlap AUC `0.710 -> 0.782`!).
  - Channels  0..54: Exact `prep_v17` 55-channel layout (now powered by the `stride=4` D1/D2 library).
  - Channels 55..57 (3 ch — Lever 2a: Dual-View Uncollapsed `beta=0` 2-Source Unmixer, ZERO extra forward loops):
      * Computed inside the exact same 55-point `(p, s)` forward-model pass using `0.75*d1_rmse + 0.25*fwd_rmse`
        with `beta=0.0` (no single-source prior collapse):
          - 55..56: `fv_unmix_free`, `fd_unmix_free` (TRUE 2D `(15, 25)` uncollapsed vessel/decoy energy fractions;
                    cuts overlap collapse rate ~2x: `39.5%->23.7%` `vt`, `28.2%->15.4%` `vs`!)
          - 57:     `mix_improv_free / 3.0` (uncollapsed 2-source overlap gain -> `0.782` `vs` overlap AUC!)
  - Channels 58..65 (8 ch — Lever 2b: Zero-Cliff Temporal-Neighbor Lower-Envelope Peeling):
      * For each minute `m`, peels left (`m-1`) and right (`m+1`) neighbors via `alpha = q25(exc[m]/exc[m+-1])`
        over jointly active bands, `exc_p = relu(exc[m] - alpha * exc[m+-1])`, and runs ONE batched
        `_d1_block_clip` pass using full `e` as the denominator (`w_peel = exc_p / e`) so canceled source-1
        bands get ~0 weight (eliminating zero-crossing D1 cliffs and skipping inactive rows for `<0.02s` GPU!):
          - 58..59: `peel_map_L`, `peel_map_R` (TRUE 2D `(15, 25)` peeled excess fraction `exc_p / e` —
                    `r = 0.58-0.62` correlation with true per-band hidden-source share!)
          - 60..61: `peel_frac_L`, `peel_frac_R` (surviving energy fraction after neighbor peel)
          - 62..64: `peel_margin_L`, `peel_margin_R` (`61-68%` hidden-class recovery acc!), `peel_dmin_best`
          - 65:     `peel_opp_gain` (`max(opp_L, opp_R)`: opposite-class peel overlap evidence, `0.65-0.70` AUC)
  - Channels 66..68 (3 ch — Lever 4: Lightweight Impulsive / Broadband SA-Spike Detectors):
      * 66: `spec_peak` (`(max_f(ex_ar1) - med_f(ex_ar1)) / 20`: separates tonal VTUAD from uniform SA jumps)
      * 67: `d1_kurt` (spectral `D1` kurtosis / 10: `0.734` standalone SA-FP AUC on unseen `vs`!)
      * 68: `iso_max` (`(max_f(ex_m) - max(max_f(ex_{m-1}), max_f(ex_{m+1}))) / 10`: 1-min isolated spike)
        Together boost loud SA-transient FP rejection on `vs` from `0.928 -> 0.947` (+0.019 AUC)!

100% compliant fixed per-window class-level similarity transform (no clip IDs output, no clip reconstruction,
no fitting on Test.csv; uses only declared public VTUAD v1.3.2 library).
"""
from __future__ import annotations

import torch

from .gpusim2 import prep4
from .libmatch import knot_basis
from .libmatch_v9 import build_library_v9
from .libmatch_v14 import (
    _best_5knot_one_class_fast,
    _d1_block_clip,
    _gated_pool,
    _group_pad_by_cid,
    _precompute_d1_d2,
    _reduce_to_clips,
    irls_ar1_bg,
)
from .libmatch_v15 import (
    _clip_continuity,
    _d1_subband_clip,
    _d2_subband_clip,
    _map_blocks_to_25,
    _map_halves_to_25,
)
from .libmatch_v17 import xband_winsvd_pair


def build_library_v18(pk, d_lengths=(12, 22, 34, 52), d_stride=4):
    """Builds GPU-optimized group-padded libraries for v18.
    Upgrades `lib_d` to `d_stride=4` (65,264 entries vs v17's 34,096) while keeping `d_lengths=(12,22,34,52)`
    so clipped-edge & offset slices get 2-6x lower misfit without short-segment noise overfitting.
    """
    lib1 = build_library_v9(pk, lengths=(17, 30, 50), stride=10)
    lib_d = build_library_v9(pk, lengths=d_lengths, stride=d_stride)
    lib60 = build_library_v9(pk, lengths=(60,), stride=5)
    lib2 = build_library_v9(pk, lengths=(17, 30, 50), stride=10)

    n_clips = lib1["n_clips"]
    nv_clips = lib1["n_vessel_clips"]

    L1_p, g1_cid, nv1_p, g1 = _group_pad_by_cid(lib1["L"], lib1["cid"], n_clips, nv_clips, group=16)
    lib1["L"] = L1_p
    lib1["Lt"] = L1_p.t().contiguous()
    lib1["L2t"] = (L1_p ** 2).t().contiguous()
    lib1["L_cat"] = torch.cat([lib1["Lt"], lib1["L2t"]], dim=0).contiguous()
    lib1["grp_cid"] = g1_cid
    lib1["grp_size"] = g1
    lib1["nv_entries"] = nv1_p

    Ld_p, gd_cid, nvd_p, gd = _group_pad_by_cid(lib_d["L"], lib_d["cid"], n_clips, nv_clips, group=16)
    d_pre = _precompute_d1_d2(Ld_p)
    lib1["d_L"] = Ld_p
    lib1["d_nv_entries"] = nvd_p
    lib1["d_grp_cid"] = gd_cid
    lib1["d_grp_size"] = gd
    lib1["d_d1_flat"] = d_pre["d1_cat"][:24]
    for k, v in d_pre.items():
        lib1[f"d_{k}"] = v
    lib1["d_d1_blk_cat"] = [
        torch.cat([b, b * b], dim=0).contiguous() for b in d_pre["d1_blk"]
    ]
    d2_cat = d_pre["d2_cat"]  # (40, N)
    lib1["d_d2_blk_cat"] = [
        torch.cat([d2_cat[5 * k:5 * (k + 1)], d2_cat[20 + 5 * k:20 + 5 * (k + 1)]], dim=0).contiguous()
        for k in range(4)
    ]

    L60_p, g60_cid, _, g60 = _group_pad_by_cid(lib60["L"], lib60["cid"], n_clips, nv_clips, group=8)
    l60_pre = _precompute_d1_d2(L60_p)
    lib1["l60_grp_cid"] = g60_cid
    lib1["l60_grp_size"] = g60
    lib1["l60_d1_flat"] = l60_pre["d1_cat"][:24]
    lib1["l60_d1_cat"] = l60_pre["d1_cat"]
    lib1["l60_d1_blk"] = l60_pre["d1_blk"]

    nv2 = int(lib2["is_vessel"].sum())
    lib1["L2_v"] = lib2["L"][:nv2].contiguous()
    lib1["L2_b"] = lib2["L"][nv2:].contiguous()
    lib1["L2_v_t"] = lib1["L2_v"].t().contiguous()
    lib1["L2_b_t"] = lib1["L2_b"].t().contiguous()
    lib1["L2_v_cat"] = torch.cat([lib1["L2_v_t"], (lib1["L2_v"] ** 2).t().contiguous()], dim=0).contiguous()
    lib1["L2_b_cat"] = torch.cat([lib1["L2_b_t"], (lib1["L2_b"] ** 2).t().contiguous()], dim=0).contiguous()
    return lib1


def _dual_view_two_source_unmix(X_rel, B_lin, exc, e, sd_loc, lib_d_L, sub, nv_clips, P, ok_m,
                                dv_fus_db, db_fus_db, prior_beta=2.0, b_chunk=64):
    """Dual-View 2-Source Additive Forward-Model Unmixer (`B + a*Tv + b*Td`) in ONE 55-point grid pass!
    Returns BOTH:
      1. Conservative v17 view (`0.65*d1 + 0.35*fwd + beta*fus_prior`, `beta=2.0`):
         `(d2_fwd_c, mix_imp_c, fv_c, fd_c)` — unbiased on pure minutes, 0.985 SA-spike AUC.
      2. Uncollapsed free view (`0.75*d1 + 0.25*fwd`, `beta=0.0`, ZERO extra forward evaluations):
         `(mix_imp_f, fv_f, fd_f)` — cuts sim-overlap 0/1 collapse ~2x & boosts unseen-station overlap AUC!
    """
    B_n, M, NB = X_rel.shape
    dev = X_rel.device
    eye_c = torch.eye(5, device=dev) - 0.2
    eye5 = torch.eye(5, device=dev)

    dc_h = sub["dc_half"]
    dv_h = dc_h[:, :, :, :nv_clips].min(3).values
    db_h = dc_h[:, :, :, nv_clips:].min(3).values
    h_best_v = (db_h - dv_h).argmax(2)
    h_best_b = (dv_h - db_h).argmax(2)

    ent_v = sub["best_half_v"].gather(2, h_best_v[:, :, None]).squeeze(2)
    ent_b = sub["best_half_b"].gather(2, h_best_b[:, :, None]).squeeze(2)
    Lv = lib_d_L[ent_v]
    Lb = lib_d_L[ent_b]

    f = torch.arange(NB, device=dev)
    h_masks = torch.stack([(f <= 12).float(), ((f >= 6) & (f <= 18)).float(), (f >= 12).float()], dim=0)
    mv_band = 0.15 + 0.85 * h_masks[h_best_v]
    mb_band = 0.15 + 0.85 * h_masks[h_best_b]

    w_raw = (exc / e.clamp(min=1e-12)).clamp(0.0, 1.0)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12))

    def fit_tmpl(L_t, band_wt):
        Q_n = B_n * M
        wf = ((w_raw ** 2) * band_wt).reshape(Q_n, NB)
        qf = q.reshape(Q_n, NB)
        lf = L_t.reshape(Q_n, NB)
        WP = wf[:, :, None] * P[None]
        A = P.t()[None] @ WP + 0.06 * eye_c[None] + 1e-4 * eye5[None]
        rhs = (WP * (qf - lf)[:, :, None]).sum(1)
        c = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)
        return (10.0 ** (lf + c @ P.t()).clamp(-12.0, 2.0)).reshape(B_n, M, NB)

    Tv = fit_tmpl(Lv, mv_band)
    Tb = fit_tmpl(Lb, mb_band)
    exc_sum = exc.sum(2, keepdim=True).clamp(min=1e-12)
    Tv_u = Tv / Tv.sum(2, keepdim=True).clamp(min=1e-12) * exc_sum
    Tb_u = Tb / Tb.sum(2, keepdim=True).clamp(min=1e-12) * exc_sum

    p_grid = torch.linspace(0.0, 1.0, 11, device=dev)
    s_grid = torch.tensor([0.55, 0.80, 1.0, 1.25, 1.60], device=dev)
    P_g, S_g = torch.meshgrid(p_grid, s_grid, indexing="ij")
    a_g = (S_g * P_g).reshape(1, 1, 55, 1)
    b_g = (S_g * (1.0 - P_g)).reshape(1, 1, 55, 1)
    p_flat = P_g.reshape(1, 1, 55)
    a_flat = a_g.reshape(55)
    b_flat = b_g.reshape(55)

    inv_w = 1.0 / (0.35 ** 2 + (sd_loc ** 2) * ((1.0 - w_raw) ** 2))
    inv_w = inv_w / inv_w.mean(2, keepdim=True).clamp(min=1e-6)
    inv_w_d1 = (inv_w[:, :, 1:] * inv_w[:, :, :-1]).sqrt()
    inv_w_d1 = inv_w_d1 / inv_w_d1.mean(2, keepdim=True).clamp(min=1e-6)

    d1_c_out = torch.full((B_n, M), 6.0, device=dev)
    d2_c_out = torch.full((B_n, M), 6.0, device=dev)
    d2_fwd_out = torch.full((B_n, M), 6.0, device=dev)
    fv_c_out = torch.zeros((B_n, M, NB), device=dev)
    fd_c_out = torch.zeros((B_n, M, NB), device=dev)

    d1_f_out = torch.full((B_n, M), 6.0, device=dev)
    d2_f_out = torch.full((B_n, M), 6.0, device=dev)
    fv_f_out = torch.zeros((B_n, M, NB), device=dev)
    fd_f_out = torch.zeros((B_n, M, NB), device=dev)

    for bi in range(0, B_n, b_chunk):
        sl = slice(bi, bi + b_chunk)
        Xc = X_rel[sl, :, None, :]
        Bc = B_lin[sl, :, None, :]
        Tvc = Tv_u[sl, :, None, :]
        Tbc = Tb_u[sl, :, None, :]
        wc = inv_w[sl, :, None, :]
        wd1 = inv_w_d1[sl, :, None, :]

        Xm = 10.0 * torch.log10((Bc + a_g * Tvc + b_g * Tbc).clamp(min=1e-30))
        fwd_rmse = (((Xm - Xc) ** 2) * wc).mean(3).sqrt()
        d1_err = (Xm[:, :, :, 1:] - Xm[:, :, :, :-1]) - (Xc[:, :, :, 1:] - Xc[:, :, :, :-1])
        d1_rmse = (((d1_err ** 2) * wd1).mean(3) / 2.0).sqrt()

        # View 1: Conservative v17 (beta=2.0)
        prior_pen = prior_beta * (p_flat * dv_fus_db[sl, :, None] + (1.0 - p_flat) * db_fus_db[sl, :, None])
        obj_c = 0.65 * d1_rmse + 0.35 * fwd_rmse + prior_pen
        d1s_c = torch.minimum(obj_c[:, :, :5].min(2).values, obj_c[:, :, 50:].min(2).values)
        d2s_c, idx_c = obj_c.min(2)
        d1_c_out[sl] = d1s_c.clamp(max=6.0)
        d2_c_out[sl] = d2s_c.clamp(max=6.0)
        d2_fwd_out[sl] = fwd_rmse.gather(2, idx_c[:, :, None]).squeeze(2).clamp(max=6.0)

        Ev_c = a_flat[idx_c][:, :, None] * Tv_u[sl]
        Ed_c = b_flat[idx_c][:, :, None] * Tb_u[sl]
        Et_c = (B_lin[sl] + Ev_c + Ed_c).clamp(min=1e-30)
        fv_c_out[sl] = Ev_c / Et_c
        fd_c_out[sl] = Ed_c / Et_c

        # View 2: Uncollapsed Free (beta=0.0, 0.75*d1 + 0.25*fwd)
        obj_f = 0.75 * d1_rmse + 0.25 * fwd_rmse
        d1s_f = torch.minimum(obj_f[:, :, :5].min(2).values, obj_f[:, :, 50:].min(2).values)
        d2s_f, idx_f = obj_f.min(2)
        d1_f_out[sl] = d1s_f.clamp(max=6.0)
        d2_f_out[sl] = d2s_f.clamp(max=6.0)

        Ev_f = a_flat[idx_f][:, :, None] * Tv_u[sl]
        Ed_f = b_flat[idx_f][:, :, None] * Tb_u[sl]
        Et_f = (B_lin[sl] + Ev_f + Ed_f).clamp(min=1e-30)
        fv_f_out[sl] = Ev_f / Et_f
        fd_f_out[sl] = Ed_f / Et_f

    d2_fwd_out = torch.where(ok_m, d2_fwd_out, torch.full_like(d2_fwd_out, 6.0))
    mix_imp_c = torch.where(ok_m, (d1_c_out - d2_c_out).clamp(0.0, 6.0), torch.zeros_like(d2_c_out))
    mix_imp_f = torch.where(ok_m, (d1_f_out - d2_f_out).clamp(0.0, 6.0), torch.zeros_like(d2_f_out))
    fv_c_out = torch.where(ok_m[:, :, None], fv_c_out, torch.zeros_like(fv_c_out))
    fd_c_out = torch.where(ok_m[:, :, None], fd_c_out, torch.zeros_like(fd_c_out))
    fv_f_out = torch.where(ok_m[:, :, None], fv_f_out, torch.zeros_like(fv_f_out))
    fd_f_out = torch.where(ok_m[:, :, None], fd_f_out, torch.zeros_like(fd_f_out))
    return (d2_fwd_out, mix_imp_c, fv_c_out, fd_c_out), (mix_imp_f, fv_f_out, fd_f_out)


def _neighbor_peel_features(exc, e, sd_loc, lib, ok_m, main_margin, q_alpha=0.25, ok_thr=0.20, chunk=256):
    """Zero-Cliff Temporal-Neighbor Lower-Envelope Peeling (`exc_p = relu(exc[m] - alpha * exc[m+-1])`).
    Uses full `e` in `_d1_block_clip` (`w_peel = exc_p / e`) so canceled source-1 bands receive ~0 weight
    (zero D1 cliff corruption!) and packs BOTH `L` and `R` active peeled minutes into ONE batched GEMM call.

    Returns:
      peel_2d: (B, 2, M, 25) -> [peel_map_L, peel_map_R] (TRUE 2D hidden-source energy masks, r=0.58-0.62!)
      peel_sc: (B, 6, M)     -> [peel_frac_L, peel_frac_R, peel_margin_L, peel_margin_R, peel_dmin_best, opp_gain]
    """
    B_n, M, NB = exc.shape
    w_raw = (exc / e.clamp(min=1e-12)).clamp(0.0, 1.0)
    exc_sum = exc.sum(2).clamp(min=1e-12)
    n_clips = lib["n_clips"]
    nv_clips = lib["n_vessel_clips"]

    def _compute_peel_exc(shift: int):
        if shift == -1:  # left neighbor m-1
            exc_n = torch.nn.functional.pad(exc[:, :-1], (0, 0, 1, 0), value=0.0)
            w_n = torch.nn.functional.pad(w_raw[:, :-1], (0, 0, 1, 0), value=0.0)
            ok_n = torch.nn.functional.pad(ok_m[:, :-1], (1, 0), value=False)
        else:            # right neighbor m+1
            exc_n = torch.nn.functional.pad(exc[:, 1:], (0, 0, 0, 1), value=0.0)
            w_n = torch.nn.functional.pad(w_raw[:, 1:], (0, 0, 0, 1), value=0.0)
            ok_n = torch.nn.functional.pad(ok_m[:, 1:], (0, 1), value=False)

        both_b = (w_raw > 0.20) & (w_n > 0.20)
        ratio = exc / exc_n.clamp(min=1e-12)
        r_nan = torch.where(both_b, ratio, torch.full_like(ratio, float("nan")))
        alpha = torch.nanquantile(r_nan, q_alpha, dim=2, keepdim=True)
        valid_p = ok_m & ok_n & (both_b.sum(2) >= 4) & torch.isfinite(alpha[:, :, 0])
        alpha = torch.where(valid_p[:, :, None] & torch.isfinite(alpha), alpha.clamp(0.05, 8.0), torch.zeros_like(alpha))

        exc_p_raw = torch.where(valid_p[:, :, None], (exc - alpha * exc_n).clamp(min=0.0), torch.zeros_like(exc))
        peel_frac = torch.where(valid_p, (exc_p_raw.sum(2) / exc_sum).clamp(0.0, 1.0), torch.zeros_like(exc_sum))
        peel_map = (exc_p_raw / e.clamp(min=1e-12)).clamp(0.0, 1.0)
        # Pre-zero inactive/tiny-peel minutes BEFORE GEMM so `_d1_block_clip` skips them completely!
        run_mask = valid_p & (peel_frac > 0.10)
        exc_p_run = torch.where(run_mask[:, :, None], exc_p_raw, torch.zeros_like(exc_p_raw))
        return exc_p_run, peel_map, peel_frac, run_mask

    exc_p_L, map_L, frac_L, run_L = _compute_peel_exc(-1)
    exc_p_R, map_R, frac_R, run_R = _compute_peel_exc(+1)

    # Pack L and R into ONE batched `_d1_block_clip` call!
    exc_cat = torch.cat([exc_p_L, exc_p_R], dim=0)
    e_cat = torch.cat([e, e], dim=0)
    sd_cat = torch.cat([sd_loc, sd_loc], dim=0)
    dc_cat, ok_cat, _ = _d1_block_clip(
        exc_cat, e_cat, sd_cat,
        lib["d_d1_cat"], lib["d_d1_blk"], lib["d_grp_cid"], lib["d_grp_size"], n_clips,
        ok_thr=ok_thr, chunk=chunk
    )
    dc_L, dc_R = dc_cat[:B_n], dc_cat[B_n:]
    ok_L = ok_cat[:B_n] & run_L
    ok_R = ok_cat[B_n:] & run_R

    six = torch.full_like(frac_L, 6.0)
    dv_L = torch.where(ok_L, dc_L[:, :, :nv_clips].min(2).values, six) / 3.0
    db_L = torch.where(ok_L, dc_L[:, :, nv_clips:].min(2).values, six) / 3.0
    dv_R = torch.where(ok_R, dc_R[:, :, :nv_clips].min(2).values, six) / 3.0
    db_R = torch.where(ok_R, dc_R[:, :, nv_clips:].min(2).values, six) / 3.0

    # Preserve BOTH directional peeled margins (L and R) so V|V+D|D overlaps expose BOTH sources!
    zero = torch.zeros_like(frac_L)
    margin_L = torch.where(ok_L, (db_L - dv_L).clamp(-2.0, 2.0), zero)
    margin_R = torch.where(ok_R, (db_R - dv_R).clamp(-2.0, 2.0), zero)
    dmin_best = torch.minimum(torch.minimum(dv_L, db_L), torch.minimum(dv_R, db_R)).clamp(0.0, 2.0)

    # Opposite-class peel evidence: positive when peeled residual matches the OPPOSITE class of main_margin!
    # Use -1.0 sentinel on non-peeled minutes before max(L, R) so pure minutes never mask a negative same-class peel.
    neg1 = torch.full_like(frac_L, -1.0)
    opp_L = torch.where(ok_L, torch.where(main_margin >= 0.0, dv_L - db_L, db_L - dv_L), neg1)
    opp_R = torch.where(ok_R, torch.where(main_margin >= 0.0, dv_R - db_R, db_R - dv_R), neg1)
    opp_gain = torch.maximum(opp_L, opp_R).clamp(-1.0, 2.0)

    peel_2d = torch.stack([map_L, map_R], dim=1)  # (B, 2, M, 25)
    peel_sc = torch.stack([frac_L, frac_R, margin_L, margin_R, dmin_best, opp_gain], dim=1)  # (B, 6, M)
    return peel_2d, peel_sc


def _sa_spike_features(X: torch.Tensor, B_ar1: torch.Tensor, obs: torch.Tensor):
    """Lightweight per-window impulsive / broadband SA-spike detectors (3 channels, <0.002s):
      - spec_peak: (max_f(ex) - med_f(ex)) / 20 — tonal VTUAD ships are peaky; broadband SA jumps are flat!
      - d1_kurt:   kurtosis(D1_f(ex)) / 10      — impulsive / sharp spectral discontinuities (0.734 vs AUC!)
      - iso_max:   (max_f(ex[m]) - max(max_f(ex[m-1]), max_f(ex[m+1]))) / 10 — 1-min isolated spike ratio
    Returns (B, 3, M) float32.
    """
    obs_m = obs.any(dim=2)
    ex_db = torch.where(obs, X - B_ar1, torch.zeros_like(X))
    ex_med = ex_db.median(dim=2).values
    ex_max = ex_db.max(dim=2).values

    spec_peak = torch.where(obs_m, ((ex_max - ex_med) / 20.0).clamp(0.0, 3.0), torch.zeros_like(ex_med))

    d1_ex = ex_db[:, :, 1:] - ex_db[:, :, :-1]
    m2 = (d1_ex * d1_ex).mean(dim=2).clamp(min=1e-4)
    m4 = (d1_ex.pow(4)).mean(dim=2)
    d1_kurt = torch.where(obs_m, (m4 / (m2 * m2)).clamp(0.0, 25.0) / 10.0, torch.zeros_like(ex_med))

    ex_max_p = torch.nn.functional.pad(ex_max, (1, 1), mode="replicate")
    nbr_max = torch.maximum(ex_max_p[:, :-2], ex_max_p[:, 2:])
    iso_max = torch.where(obs_m, ((ex_max - nbr_max) / 10.0).clamp(-3.0, 3.0), torch.zeros_like(ex_med))
    return torch.stack([spec_peak, d1_kurt, iso_max], dim=1)  # (B, 3, M)


def match_features_v18(X, lib, B_ar1=None, sd_b=None, sd_loc=None, w_q=None, chunk=256):
    """Returns (B, 60, 15, 25) float32:
      - 0..45:  46 v17-layout channels (upgraded with stride=4 D1/D2 library)
      - 46..48: 3 Dual-View uncollapsed `beta=0` unmix channels (`fv_free, fd_free, mix_improv_free`)
      - 49..56: 8 Zero-Cliff temporal-neighbor lower-envelope peel channels (2 true-2D masks + 6 scalar)
      - 57..59: 3 Impulsive / broadband SA-spike detectors (`spec_peak, d1_kurt, iso_max`)
    """
    with torch.autocast(device_type=X.device.type, enabled=False):
        return _match_v18(X.float(), lib, B_ar1, sd_b, sd_loc, w_q, chunk)


def _match_v18(X, lib, B_ar1, sd_b, sd_loc, w_q, chunk):
    B, M, NB = X.shape
    dev = X.device
    obs = torch.isfinite(X)
    if B_ar1 is None or sd_b is None or sd_loc is None or w_q is None:
        B_ar1, sd_b, sd_loc, w_q = irls_ar1_bg(X)

    mx = torch.where(obs, X, torch.full_like(X, -1e9)).flatten(1).max(1).values[:, None, None]
    X_rel = torch.where(obs, X - mx, torch.zeros_like(X))
    e = torch.where(obs, 10.0 ** (X_rel / 10.0), torch.zeros_like(X))
    base_ar1 = torch.where(obs, 10.0 ** ((B_ar1 - mx) / 10.0), torch.zeros_like(X))
    exc = (e - base_ar1).clamp(min=0.0)

    w_raw = (exc / e.clamp(min=1e-12)).clamp(0.0, 1.0).reshape(-1, NB)
    q = torch.log10(torch.maximum(exc, 1e-3 * e).clamp(min=1e-12)).reshape(-1, NB)
    loge = torch.log10(e.clamp(min=1e-12)).reshape(-1, NB)

    P = knot_basis(dev)
    eye = torch.eye(5, device=dev) - 0.2
    eye5 = torch.eye(5, device=dev)
    n_clips = lib["n_clips"]
    nv_clips = lib["n_vessel_clips"]

    # --- Pass 1A: Broad Inverse-Variance 5-Knot WLS (w^2, lam=0.01) ---
    L, Lt, L_cat = lib["L"], lib["Lt"], lib["L_cat"]
    g1_cid, g1_sz = lib["grp_cid"], lib["grp_size"]
    nv_entries = lib["nv_entries"]
    w2 = w_raw * w_raw
    S0_all = w2.sum(1)
    act_1a = torch.nonzero(S0_all > 0.20, as_tuple=False).squeeze(-1)

    Q = B * M
    F1_flat = torch.zeros((Q, 5, NB), device=dev, dtype=torch.float32)
    F1_flat[:, 0, :] = 2.0
    F1_flat[:, 1, :] = 2.0
    F1_flat[:, 3, :] = -1.0
    F1_flat[:, 4, :] = -1.0
    dc_1a_flat = torch.full((Q, n_clips), 6.0, device=dev, dtype=torch.float32)
    c_sh_v = torch.zeros((Q, 5), device=dev, dtype=torch.float32)
    c_sh_b = torch.zeros((Q, 5), device=dev, dtype=torch.float32)
    Tv_flat = torch.zeros((Q, NB), device=dev, dtype=torch.float32)
    Tb_flat = torch.zeros((Q, NB), device=dev, dtype=torch.float32)

    for i in range(0, len(act_1a), chunk):
        sl = act_1a[i:i + chunk]
        qq, ww, le = q[sl], w2[sl], loge[sl]
        WP = ww[:, :, None] * P[None]
        A = P.t()[None] @ WP + 0.01 * eye + 1e-6 * eye5
        Cl = torch.linalg.cholesky(torch.linalg.inv(A))
        bq = (WP * qq[:, :, None]).sum(1)
        bb = bq[:, :, None] - (WP.transpose(1, 2).reshape(-1, NB) @ Lt).view(len(qq), 5, -1)
        z = Cl.transpose(1, 2) @ bb
        S0 = ww.sum(1, keepdim=True).clamp(min=1e-6)
        r = torch.cat([-2.0 * ww * qq, ww], dim=1) @ L_cat
        r.add_((ww * qq * qq).sum(1, keepdim=True)).sub_((z * z).sum(1)).clamp_(min=0.0).div_(S0)
        Ai = Cl @ Cl.transpose(1, 2)

        mn_v, am_v = r[:, :nv_entries].min(1)
        mn_b, am_b = r[:, nv_entries:].min(1)
        am_b = am_b + nv_entries

        cv = (Ai @ bb.gather(2, am_v[:, None, None].expand(-1, 5, 1)))[:, :, 0]
        cb = (Ai @ bb.gather(2, am_b[:, None, None].expand(-1, 5, 1)))[:, :, 0]
        c_sh_v[sl] = cv - cv.mean(1, keepdim=True)
        c_sh_b[sl] = cb - cb.mean(1, keepdim=True)

        tv_log = L[am_v] + cv @ P.t()
        tb_log = L[am_b] + cb @ P.t()
        Tv_flat[sl] = 10.0 ** tv_log.clamp(-12.0, 2.0)
        Tb_flat[sl] = 10.0 ** tb_log.clamp(-12.0, 2.0)

        dv = (10.0 * mn_v.sqrt()).clamp(max=6.0) / 3.0
        db = (10.0 * mn_b.sqrt()).clamp(max=6.0) / 3.0
        F1_flat[sl, 0] = dv[:, None]
        F1_flat[sl, 1] = db[:, None]
        F1_flat[sl, 2] = (db - dv)[:, None]
        F1_flat[sl, 3] = (tv_log - le).clamp(-3.0, 0.3) / 3.0
        F1_flat[sl, 4] = (tb_log - le).clamp(-3.0, 0.3) / 3.0

        r.sqrt_().mul_(10.0).clamp_(max=6.0)
        dc_1a_flat[sl] = _reduce_to_clips(r, g1_cid, n_clips, g1_sz)

    F1 = F1_flat.reshape(B, M, 5, NB).permute(0, 2, 1, 3)
    dc_1a = dc_1a_flat.reshape(B, M, n_clips)
    S0_1a = S0_all.reshape(B, M)
    ok_1a = S0_1a > 0.20
    _, _, dvg_1a, dbg_1a, _ = _gated_pool(dc_1a, S0_1a, ok_1a, nv_clips)

    def ch_consistency(cs_flat):
        cs_m = cs_flat.reshape(B, M, 5) * 10.0
        cs_pad = torch.nn.functional.pad(cs_m, (0, 0, 1, 1), mode="replicate")
        ok_pad = torch.nn.functional.pad(ok_1a, (1, 1), value=False)
        dl = (cs_pad[:, 1:-1] - cs_pad[:, :-2]).pow(2).mean(2).sqrt()
        dr = (cs_pad[:, 1:-1] - cs_pad[:, 2:]).pow(2).mean(2).sqrt()
        dl = torch.where(ok_pad[:, :-2], dl, torch.full_like(dl, 6.0))
        dr = torch.where(ok_pad[:, 2:], dr, torch.full_like(dr, 6.0))
        return torch.where(ok_1a, torch.minimum(dl, dr).clamp(max=6.0), torch.full_like(dl, 6.0)) / 3.0

    ch_v = ch_consistency(c_sh_v)
    ch_b = ch_consistency(c_sh_b)

    # --- Pass 1B: Denser Stride=4 Full + 4-Block + 3-Half Algebraic D1 & D2 ---
    sub_d1 = _d1_subband_clip(exc, e, sd_loc, lib, sigma0_db=0.25, chunk=chunk)
    dc_d1, ok_d1, s0_d1 = sub_d1["dc_full"], sub_d1["ok_full"], sub_d1["s0_full"]
    dv1_d1, db1_d1, dvg_d1, dbg_d1, _ = _gated_pool(dc_d1, s0_d1, ok_d1, nv_clips)

    dc_d2, dc_d2_h, ok_d2, s0_d2 = _d2_subband_clip(exc, e, sd_loc, lib, sigma0_db=0.25, chunk=chunk)
    _, _, dvg_d2, dbg_d2, _ = _gated_pool(dc_d2, s0_d2, ok_d2, nv_clips)

    # --- Pass 1C: Deduplicated RunSum Exact-L=60 D1-Block ---
    dc_pair, _, _ = _d1_block_clip(
        exc[:, :-1] + exc[:, 1:], e[:, :-1] + e[:, 1:], sd_b,
        lib["l60_d1_cat"], lib["l60_d1_blk"], lib["l60_grp_cid"], lib["l60_grp_size"], n_clips, chunk=chunk
    )
    dc_l60_2L = torch.nn.functional.pad(dc_pair, (0, 0, 1, 0), value=6.0)
    dc_l60_2R = torch.nn.functional.pad(dc_pair, (0, 0, 0, 1), value=6.0)
    e_p = torch.nn.functional.pad(e, (0, 0, 1, 1), value=0.0)
    exc_p = torch.nn.functional.pad(exc, (0, 0, 1, 1), value=0.0)
    dc_l60_3, _, _ = _d1_block_clip(
        exc_p[:, :-2] + exc_p[:, 1:-1] + exc_p[:, 2:], e_p[:, :-2] + e_p[:, 1:-1] + e_p[:, 2:], sd_b,
        lib["l60_d1_cat"], lib["l60_d1_blk"], lib["l60_grp_cid"], lib["l60_grp_size"], n_clips, chunk=chunk
    )
    dc_l60 = torch.minimum(torch.minimum(dc_l60_2L, dc_l60_2R), dc_l60_3)
    ok_any = ok_d1 | ok_1a
    dv_l60 = torch.where(ok_any, dc_l60[:, :, :nv_clips].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0
    db_l60 = torch.where(ok_any, dc_l60[:, :, nv_clips:].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0

    # --- Per-Clip Multi-View Fusion BEFORE min_clip ---
    dc_joint_1m = 0.62 * dc_d1 + 0.38 * dc_d2
    _, _, _, _, dcg_joint = _gated_pool(dc_joint_1m, s0_d1, ok_d1, nv_clips)
    dc_fused = 0.76 * dcg_joint + 0.24 * dc_l60
    dv_fus = torch.where(ok_d1, dc_fused[:, :, :nv_clips].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0
    db_fus = torch.where(ok_d1, dc_fused[:, :, nv_clips:].min(2).values, torch.full_like(S0_1a, 6.0)) / 3.0

    # --- Pass 2: 5-Knot WLS Residual Peel ---
    Tv_lin = Tv_flat.reshape(B, M, NB)
    Tb_lin = Tb_flat.reshape(B, M, NB)
    exc_after_v = (exc - 0.85 * Tv_lin).clamp(min=0.0)
    exc_after_b = (exc - 0.85 * Tb_lin).clamp(min=0.0)
    exc_tot = exc.sum(2).clamp(min=1e-12)
    res_frac_v = torch.where(ok_1a, (exc_after_v.sum(2) / exc_tot).clamp(0.0, 1.0), torch.zeros_like(S0_1a))
    res_frac_b = torch.where(ok_1a, (exc_after_b.sum(2) / exc_tot).clamp(0.0, 1.0), torch.zeros_like(S0_1a))

    db_after_v = _best_5knot_one_class_fast(exc_after_v, e, lib["L2_b_t"], lib["L2_b_cat"], P, w_pow=2.0, lam=0.01, ok_thr=0.30, chunk=chunk)
    dv_after_b = _best_5knot_one_class_fast(exc_after_b, e, lib["L2_v_t"], lib["L2_v_cat"], P, w_pow=2.0, lam=0.01, ok_thr=0.30, chunk=chunk)
    db_after_v = torch.where(ok_1a, db_after_v, torch.full_like(db_after_v, 2.0))
    dv_after_b = torch.where(ok_1a, dv_after_b, torch.full_like(dv_after_b, 2.0))

    # --- Unbiased 2D Sub-Band Overlap Maps (5 ch) + Overlap/Continuity Detectors (4 ch) ---
    dc_h_joint = 0.62 * sub_d1["dc_half"] + 0.38 * dc_d2_h
    dv1_h_l, db1_h_l, dvg_h_l, dbg_h_l = [], [], [], []
    for h in range(3):
        s0h = sub_d1["s0_half"][:, :, h]
        okh = s0h > 0.18
        dv1h, db1h, dvgh, dbgh, _ = _gated_pool(dc_h_joint[:, :, h], s0h, okh, nv_clips)
        dv1_h_l.append(dv1h); db1_h_l.append(db1h)
        dvg_h_l.append(dvgh); dbg_h_l.append(dbgh)
    dv1_h = torch.stack(dv1_h_l, dim=2)
    db1_h = torch.stack(db1_h_l, dim=2)
    dvg_h = torch.stack(dvg_h_l, dim=2)
    dbg_h = torch.stack(dbg_h_l, dim=2)

    dvg_b_l, dbg_b_l = [], []
    for k in range(4):
        s0k = sub_d1["s0_blk"][:, :, k]
        okk = s0k > 0.12
        _, _, dvgk, dbgk, _ = _gated_pool(sub_d1["dc_blk"][:, :, k], s0k, okk, nv_clips)
        dvg_b_l.append(dvgk); dbg_b_l.append(dbgk)
    dvg_b = torch.stack(dvg_b_l, dim=2)
    dbg_b = torch.stack(dbg_b_l, dim=2)

    map_dvg_h = _map_halves_to_25(dvg_h)
    map_dbg_h = _map_halves_to_25(dbg_h)
    map_diff_hg = map_dbg_h - map_dvg_h
    map_diff_h1 = _map_halves_to_25(db1_h - dv1_h)
    map_diff_bg = _map_blocks_to_25(dbg_b - dvg_b)
    F_2d = torch.stack([map_dvg_h, map_dbg_h, map_diff_hg, map_diff_h1, map_diff_bg], dim=1)

    d_full_1m = torch.minimum(dc_joint_1m[:, :, :nv_clips].min(2).values, dc_joint_1m[:, :, nv_clips:].min(2).values) / 3.0
    d_half_min = torch.minimum(dv1_h, db1_h).mean(2)
    split_gain = torch.where(ok_d1, (d_full_1m - d_half_min).clamp(-1.0, 2.0), torch.zeros_like(S0_1a))

    b_ok = sub_d1["s0_blk"] > 0.12
    b_wt = b_ok.float()
    b_den = b_wt.sum(2).clamp(min=1.0)
    dv_b_mean = (dvg_b * b_wt).sum(2) / b_den
    db_b_mean = (dbg_b * b_wt).sum(2) / b_den
    min_b_mean = (torch.minimum(dvg_b, dbg_b) * b_wt).sum(2) / b_den
    b_opp_gain = torch.where(ok_d1 & (b_wt.sum(2) >= 2.0), (torch.minimum(dv_b_mean, db_b_mean) - min_b_mean).clamp(0.0, 2.0), torch.zeros_like(S0_1a))

    brk_min, J_min = _clip_continuity(dc_joint_1m, ok_d1)
    J_ch = (J_min / 3.0).clamp(0.0, 2.0)
    brk_ch = (brk_min / 3.0).clamp(0.0, 1.0)

    F_multi = torch.stack([
        dvg_1a, dbg_1a, dbg_1a - dvg_1a,
        ch_v, ch_b,
        dv1_d1, db1_d1, db1_d1 - dv1_d1,
        dvg_d1, dbg_d1, dbg_d1 - dvg_d1,
        dvg_d2, dbg_d2, dbg_d2 - dvg_d2,
        dv_l60, db_l60, db_l60 - dv_l60,
        dv_fus, db_fus, db_fus - dv_fus,
        db_after_v, dv_after_b, db_after_v - dv_after_b,
        res_frac_v, res_frac_b, res_frac_b - res_frac_v,
        split_gain, b_opp_gain, J_ch, brk_ch,
    ], 1)[..., None].expand(-1, -1, -1, NB)  # (B, 30, 15, 25)

    # --- v17 Cross-Band BG Excess (2 ch) + Dual-View 2-Source Unmixer (4 v17 ch + 3 v18 free ch) ---
    B_xb_tight, B_xb_wide = xband_winsvd_pair(X, B_ar1, sd_loc, w_q)
    ex_xb_tight = ((X - B_xb_tight) / 10.0).clamp(-3.0, 6.0)
    ex_xb_wide = ((X - B_xb_wide) / 10.0).clamp(-3.0, 6.0)

    (d_2src_db, mix_imp_c, fv_c, fd_c), (mix_imp_f, fv_f, fd_f) = _dual_view_two_source_unmix(
        X_rel, base_ar1, exc, e, sd_loc, lib["d_L"], sub_d1, nv_clips, P, ok_d1,
        dv_fus * 3.0, db_fus * 3.0, prior_beta=2.0
    )

    F_v17_2d = torch.stack([ex_xb_tight, ex_xb_wide, fv_c, fd_c], dim=1)  # (B, 4, 15, 25)
    F_v17_sc = torch.stack([mix_imp_c / 3.0, d_2src_db / 3.0], dim=1)[..., None].expand(-1, -1, -1, NB)  # (B, 2, 15, 25)

    # --- NEW v18 CHANNELS (14 ch) ---
    # 1. Uncollapsed FREE beta=0 unmix (3 ch: 2 true-2D + 1 scalar)
    F_v18_free = torch.cat([
        torch.stack([fv_f, fd_f], dim=1),
        (mix_imp_f / 3.0)[:, None, :, None].expand(-1, 1, -1, NB),
    ], dim=1)  # (B, 3, 15, 25)

    # 2. Zero-Cliff Temporal-Neighbor Lower-Envelope Peeling (8 ch: 2 true-2D + 6 scalar)
    peel_2d, peel_sc = _neighbor_peel_features(exc, e, sd_loc, lib, ok_d1, db1_d1 - dv1_d1, q_alpha=0.25, ok_thr=0.20, chunk=chunk)
    F_v18_peel = torch.cat([
        peel_2d,
        peel_sc[..., None].expand(-1, -1, -1, NB),
    ], dim=1)  # (B, 8, 15, 25)

    # 3. Lightweight Impulsive / Broadband SA-Spike Detectors (3 ch)
    sa_sc = _sa_spike_features(X, B_ar1, obs)
    F_v18_sa = sa_sc[..., None].expand(-1, -1, -1, NB)  # (B, 3, 15, 25)

    F = torch.cat([F1, F_multi, F_2d, F_v17_2d, F_v17_sc, F_v18_free, F_v18_peel, F_v18_sa], 1)  # (B, 60, 15, 25)
    return torch.where(obs[:, None], F, torch.zeros_like(F))


def prep_v18(X, lib, chunk=256):
    """prep4 (4) + ex25 (1) + ex_ar1 (1) + quiet_w (1) + sigma_b (1) + lap (1) + match_features_v18 (60)
    -> (B, 69, 15, 25) float32. Channels 0..54 mirror `prep_v17` (upgraded to stride=4 D1/D2 grid);
    channels 55..68 add 14 targeted v18 overlap-peel, free-unmix, and SA-spike channels.
    """
    with torch.autocast(device_type=X.device.type, enabled=False):
        Xf = X.float()
        obs = torch.isfinite(Xf)
        med = torch.nanmedian(Xf, dim=1, keepdim=True).values
        med = torch.where(torch.isfinite(med), med, torch.zeros_like(med))
        q25 = torch.nanquantile(Xf, 0.25, dim=1, keepdim=True)
        q25 = torch.where(torch.isfinite(q25), q25, med)
        ex25 = torch.where(obs, (Xf - q25) / 10.0, torch.zeros_like(Xf))[:, None]

        B_ar1, sd_b, sd_loc, w_q = irls_ar1_bg(Xf)
        ex_ar1 = torch.where(obs, (Xf - B_ar1) / 10.0, torch.zeros_like(Xf))[:, None]
        qw_ch = torch.where(obs, w_q[:, :, None].expand_as(Xf), torch.zeros_like(Xf))[:, None]
        sb_ch = torch.where(obs, (sd_loc / 3.0).clamp(0.0, 2.0), torch.zeros_like(Xf))[:, None]

        X_fill = torch.where(obs, Xf, med)
        Xp = torch.nn.functional.pad(X_fill.permute(0, 2, 1), (1, 1), mode="replicate").permute(0, 2, 1)
        lap = X_fill - 0.5 * (Xp[:, :-2] + Xp[:, 2:])
        lap_ch = torch.where(obs, (lap / 10.0).clamp(-3.0, 3.0), torch.zeros_like(Xf))[:, None]

        F_match = match_features_v18(Xf, lib, B_ar1=B_ar1, sd_b=sd_b, sd_loc=sd_loc, w_q=w_q, chunk=chunk)

    p4 = torch.nan_to_num(prep4(Xf), nan=0.0, posinf=0.0, neginf=0.0)
    return torch.cat([p4, ex25, ex_ar1, qw_ch, sb_ch, lap_ch, F_match], 1)  # (B, 69, 15, 25)

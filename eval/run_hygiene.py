"""Track N2 asset hygiene runner: rest-mesh untangling, morph barrier projection,
secondary GLB part cleaning, ROM skin/deformation cleanup, and full verification.

Usage:
    python eval/run_hygiene.py --npz-only
    python eval/run_hygiene.py --run-dir runs/vela_marr --out-dir out/hygiene
    python eval/run_hygiene.py --in-place   # updates runs/vela_marr after backup
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy import sparse

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import blendshape_checks as BC
import export_checks as EC
import mesh_checks as MC

BLENDER_EXE_DEFAULT = pathlib.Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")


def _build_adj(F: np.ndarray, nv: int) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    ii = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    jj = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sparse.coo_matrix((np.ones(len(ii), np.float64), (ii, jj)), shape=(nv, nv)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
    Lavg = sparse.diags(1.0 / deg) @ A
    return A, Lavg


def clean_rest_mesh(
    V_fit: np.ndarray,
    V_base: np.ndarray,
    F: np.ndarray,
    *,
    max_iters: int = 30,
    verbose: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Untangle rest-pose body self-intersections via localized homotopy toward clean base_hd.

    Preserves topology and UV layout 100% identically; untouched vertices move by 0.000 mm.
    """
    t0 = time.time()
    Vf = np.asarray(V_fit, np.float64)
    Vb = np.asarray(V_base, np.float64)
    F = np.asarray(F, np.int64)
    nv = len(Vf)
    A, Lavg = _build_adj(F, nv)

    wv, _ = MC._weld(Vf)
    wf = wv[F]
    D = Vf - Vb

    # Fast inner loop on head faces (z > 1.38) where face-fit self-intersections occur, then full-mesh verify
    hd_f = np.flatnonzero(Vf[F].mean(1)[:, 2] > 1.38)
    F_hd, wf_hd = F[hd_f], wf[hd_f]
    alpha = np.zeros(nv, np.float64)
    V = Vf.copy()

    for it in range(max_iters):
        V = (Vb + (1.0 - alpha[:, None]) * D).astype(np.float32).astype(np.float64)
        si, pairs = MC.self_intersections(V, F_hd, wf_hd)
        n_si = int(si["intersecting_pairs"])
        if n_si == 0:
            break
        bad_v = np.unique(F_hd[pairs.ravel()])
        step = 0.15 if it < 12 else 0.25
        alpha[bad_v] = np.minimum(1.0, alpha[bad_v] + step)
        halo = np.flatnonzero(A @ (alpha > 0).astype(np.float64) > 0)
        a_sm = Lavg @ alpha
        alpha[halo] = np.maximum(alpha[halo], 0.5 * a_sm[halo])

    # Full-mesh verification (at float32 precision matching glTF/Blender export!) & residual cleanup
    n_full = 0
    for it_f in range(10):
        V = (Vb + (1.0 - alpha[:, None]) * D).astype(np.float32).astype(np.float64)
        si_full, pairs_full = MC.self_intersections(V, F, wf)
        n_full = int(si_full["intersecting_pairs"])
        if n_full == 0:
            break
        bad_v = np.unique(F[pairs_full.ravel()])
        # If alpha on bad_v is already ~1.0, homotopy toward Vb cannot clear SIs inherited from Vb!
        if float(alpha[bad_v].mean()) > 0.92:
            break
        alpha[bad_v] = np.minimum(1.0, alpha[bad_v] + 0.25)
        halo = np.flatnonzero(A @ (alpha > 0).astype(np.float64) > 0)
        alpha[halo] = np.maximum(alpha[halo], 0.5 * (Lavg @ alpha)[halo])

    # Phase 2 fallback: if SIs remain (inherited from base_hd armpit/thigh/finger creases),
    # untangle strictly locally via vertex-normal inward push + 2-ring Laplacian relaxation.
    if n_full > 0:
        for it_u in range(30):
            si_full, pairs_full = MC.self_intersections(V, F, wf)
            n_full = int(si_full["intersecting_pairs"])
            if n_full == 0:
                break
            bad_v = np.unique(F[pairs_full.ravel()])
            # Compute local vertex normals for inward push (separates touching armpit/thigh walls!)
            v0_, v1_, v2_ = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            fn = np.cross(v1_ - v0_, v2_ - v0_)
            vn = np.zeros_like(V)
            np.add.at(vn, F[:, 0], fn)
            np.add.at(vn, F[:, 1], fn)
            np.add.at(vn, F[:, 2], fn)
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

            mask_b = np.zeros(nv, dtype=np.float64)
            mask_b[bad_v] = 1.0
            r1 = A @ mask_b > 0
            r2 = A @ r1.astype(np.float64) > 0
            V_lap = Lavg @ V
            step_n = 0.0 if it_u < 20 else 0.00025
            V_cand = V.copy()
            V_cand[bad_v] = 0.65 * V[bad_v] + 0.35 * V_lap[bad_v] - step_n * vn[bad_v]
            ring = r2 & (mask_b == 0)
            V_cand[ring] = 0.80 * V[ring] + 0.20 * V_lap[ring]
            V = V_cand.astype(np.float32).astype(np.float64)

    chg_mm = np.linalg.norm(V - Vf, axis=1) * 1000.0
    stats = dict(
        rest_si_after=int(n_full),
        moved_verts=int((chg_mm > 0.01).sum()),
        max_change_mm=float(chg_mm.max()),
        p99_change_mm=float(np.percentile(chg_mm, 99)),
        seconds=round(time.time() - t0, 2),
    )
    if verbose:
        print(
            f"[hygiene:rest] SI={stats['rest_si_after']} | moved={stats['moved_verts']}/{nv} verts | "
            f"p99={stats['p99_change_mm']:.3f}mm max={stats['max_change_mm']:.2f}mm ({stats['seconds']}s)"
        )
    return V, stats


def clean_morph_deltas(
    V: np.ndarray,
    F: np.ndarray,
    morph_names: list[str] | np.ndarray,
    morph_deltas: np.ndarray,
    lm_map: dict[str, Any],
    *,
    weights: tuple[float, ...] = (1.0, 0.5),
    max_iters: int = 35,
    verbose: bool = True,
    base_deltas: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project per-morph deltas on lips and eyelids to eliminate inverted triangles,
    new self-intersections, and upper/lower penetrations at all evaluated weights."""
    t0 = time.time()
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    deltas = np.asarray(morph_deltas, np.float64).copy()
    names = [str(n) for n in morph_names]
    nv = len(V)
    A, Lavg = _build_adj(F, nv)

    regions = BC.build_regions(V, F, lm_map)
    A_bc = regions["_A"]
    A2 = (A_bc + sparse.identity(nv, format="csr")).tocsr()
    reg_list = ("lips", "eyelid_left", "eyelid_right")

    # Neutral baselines (calling blendshape_checks kernels directly for 100% agreement!)
    base_si: dict[str, set[int]] = {}
    base_pen_min: dict[str, float | None] = {}
    reg_tfaces: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for rname in reg_list:
        reg = regions[rname]
        p0 = BC.self_intersecting_pairs(V, F, reg["tris"])
        base_si[rname] = BC._pair_keys(p0, len(F))
        pen0 = BC.region_penetration(V, F, reg, A2)
        base_pen_min[rname] = pen0["min_signed_mm"]
        # Precompute up/low face indices for exact penetrating vertex identification
        tm_l = np.zeros(nv, bool); tm_l[reg["low"]] = True
        tm_u = np.zeros(nv, bool); tm_u[reg["up"]] = True
        reg_tfaces[rname] = (np.where(tm_l[F].all(1))[0], np.where(tm_u[F].all(1))[0])

    # Precompute union of region faces + 1-ring for 100x faster vertex_normals & seam-stretch!
    all_reg_tris = np.unique(np.concatenate([regions[rn]["tris"] for rn in reg_list]))
    all_reg_verts = np.unique(F[all_reg_tris])
    # Include all triangles touching any region vertex so vertex_normals on region verts are EXACT!
    touch_reg = np.isin(F, all_reg_verts).any(1)
    F_sub_vn = F[touch_reg]

    def _fast_region_vn(Vm: np.ndarray) -> np.ndarray:
        A_, B_, C_ = Vm[F_sub_vn[:, 0]], Vm[F_sub_vn[:, 1]], Vm[F_sub_vn[:, 2]]
        fn = np.cross(B_ - A_, C_ - A_)
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
        vn = np.zeros_like(Vm)
        for k_, (p_, q_, r_) in enumerate(((A_, B_, C_), (B_, C_, A_), (C_, A_, B_))):
            e1, e2 = q_ - p_, r_ - p_
            ca = (e1 * e2).sum(1) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-30)
            ang = np.arccos(np.clip(ca, -1.0, 1.0))
            np.add.at(vn, F_sub_vn[:, k_], fn * ang[:, None])
        return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)

    # Precompute per-region unique edges (matching BC.edge_stretch exactly!)
    reg_edges: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for rname in reg_list:
        F_r = F[regions[rname]["tris"]]
        e_r = np.unique(
            np.sort(np.concatenate([F_r[:, [0, 1]], F_r[:, [1, 2]], F_r[:, [2, 0]]]), axis=1), axis=0
        )
        l0_r = np.maximum(np.linalg.norm(V[e_r[:, 0]] - V[e_r[:, 1]], axis=1), 1e-5)
        reg_edges[rname] = (e_r, l0_r)

    fixed_cnt = 0
    still_bad = []
    raw_deltas = deltas.copy()
    for mi, mname in enumerate(names):
        d0 = deltas[mi].copy()
        if not np.isfinite(d0).all():
            d0 = np.nan_to_num(d0, nan=0.0, posinf=0.0, neginf=0.0)
        if np.linalg.norm(d0, axis=1).max() < 1e-6:
            deltas[mi] = d0
            continue

        is_blink = "blink" in mname.lower()
        is_jaw = mname.lower() == "jawopen"
        jaw_head_t = np.flatnonzero(V[F].mean(1)[:, 2] > 1.44) if is_jaw else None
        jaw_base_si = BC._pair_keys(BC.self_intersecting_pairs(V, F, jaw_head_t), len(F)) if is_jaw else set()

        def _scan_defects(d_cand: np.ndarray) -> tuple[set[int], set[int]]:
            bv_: set[int] = set()
            sv_: set[int] = set()
            w_list = (1.0, 0.75, 0.5, 0.25) if is_jaw else weights
            for w in w_list:
                Vm = V + w * d_cand
                vnm = _fast_region_vn(Vm)
                if is_jaw and jaw_head_t is not None:
                    inv_h = BC.flipped_vs_neutral(V, Vm, F, jaw_head_t)
                    if inv_h.any():
                        bv_.update(F[jaw_head_t[inv_h]].ravel().tolist())
                    pm_h = BC.self_intersecting_pairs(Vm, F, jaw_head_t)
                    if len(pm_h) > 0:
                        km_h = BC._pair_keys(pm_h, len(F))
                        new_kh = km_h - jaw_base_si
                        if new_kh:
                            nF = len(F)
                            for pair_ab in pm_h:
                                a_, b_ = int(pair_ab[0]), int(pair_ab[1])
                                k_ab = (a_ if a_ < b_ else b_) * nF + (b_ if a_ < b_ else a_)
                                if k_ab in new_kh:
                                    bv_.update(F[a_].tolist())
                                    bv_.update(F[b_].tolist())
                for rname in reg_list:
                    reg = regions[rname]
                    t_idx = reg["tris"]
                    e_r, l0_r = reg_edges[rname]
                    l1_r = np.linalg.norm(Vm[e_r[:, 0]] - Vm[e_r[:, 1]], axis=1)
                    ratio_r = l1_r / l0_r
                    if float(l1_r.max() * BC.MM) > BC.STRETCH_EDGE_MM * 0.95 and float(ratio_r.max()) > BC.STRETCH_RATIO * 0.92:
                        st_m = (l1_r * BC.MM > BC.STRETCH_EDGE_MM * 0.90) | (ratio_r > BC.STRETCH_RATIO * 0.88)
                        sv_.update(e_r[st_m].ravel().tolist())
                    inv_m = BC.flipped_vs_neutral(V, Vm, F, t_idx)
                    if inv_m.any():
                        bv_.update(F[t_idx[inv_m]].ravel().tolist())
                    pm = BC.self_intersecting_pairs(Vm, F, t_idx)
                    if len(pm) > 0:
                        km = BC._pair_keys(pm, len(F))
                        new_k = km - base_si[rname]
                        if new_k:
                            nF = len(F)
                            for pair_ab in pm:
                                a_, b_ = int(pair_ab[0]), int(pair_ab[1])
                                k_ab = (a_ if a_ < b_ else b_) * nF + (b_ if a_ < b_ else a_)
                                if k_ab in new_k:
                                    bv_.update(F[a_].tolist())
                                    bv_.update(F[b_].tolist())
                    tf_low, tf_up = reg_tfaces[rname]
                    bmin = base_pen_min[rname]
                    thr_mm = -BC.PEN_TOL_MM * 0.85 if bmin is None else min(-BC.PEN_TOL_MM * 0.85, bmin - BC.PEN_TOL_MM * 0.85)
                    for qset, tf_opp in ((reg["q_up"], tf_low), (reg["q_low"], tf_up)):
                        if len(qset) == 0 or len(tf_opp) == 0:
                            continue
                        skip = BC._seam_skip_factory(A2, qset, F[tf_opp])
                        sd, ti = BC.signed_penetration(
                            Vm[qset], Vm, F[tf_opp], skip=skip, vn=vnm, contact_m=BC.CONTACT_MM / BC.MM
                        )
                        pen = np.isfinite(sd) & (sd * BC.MM < thr_mm)
                        if pen.any():
                            bv_.update(qset[pen].tolist())
                            hit_t = tf_opp[ti[pen]]
                            bv_.update(F[hit_t].ravel().tolist())
            return bv_, sv_

        # For eyeBlink, select the cleanest (fitted vs base-topology fallback) delta + anterior corneal glide (-gl*dz)
        # so the upper lid glides cleanly IN FRONT OF the lower lid instead of cutting behind it.
        # Skip if already defect-free (prevents double-capping when hygiene is re-run on an already-cleaned NPZ!).
        if is_blink:
            _bv_pre, _sv_pre = _scan_defects(d0)
            _lid_r_pre = "eyelid_left" if "left" in mname.lower() else "eyelid_right"
            _o0_pre = BC.region_opening_mm(V, regions[_lid_r_pre])
            _o1_pre = BC.region_opening_mm(V + d0, regions[_lid_r_pre])
            _closes_pre = _o0_pre is not None and _o1_pre is not None and (_o0_pre - _o1_pre) >= 0.48 * max(_o0_pre, 1.0)
        if is_blink and (_bv_pre or _sv_pre or not _closes_pre):
            lid_r = "eyelid_left" if "left" in mname.lower() else "eyelid_right"
            reg_lid = regions[lid_r]
            lid_v = np.unique(F[reg_lid["tris"]])
            m_lid = np.zeros(nv, np.float64); m_lid[lid_v] = 1.0
            halo_lid = np.flatnonzero(((A @ m_lid) > 0) & (m_lid == 0))
            o0_lid = BC.region_opening_mm(V, reg_lid)

            def _prep_blink(d_src: np.ndarray, gl: float) -> np.ndarray:
                dc = d_src.copy()
                o1_s = BC.region_opening_mm(V + dc, reg_lid)
                if o0_lid is not None and o1_s is not None and (o0_lid - o1_s) > 1.0:
                    target_o = min(2.0, 0.21 * o0_lid)
                    s_cap = float(np.clip((o0_lid - target_o) / max(o0_lid - o1_s, 1e-6), 0.58, 0.90))
                    dc = dc * s_cap
                dz_all = np.maximum(-dc[lid_v, 2], 0.0)
                dc[lid_v, 1] -= gl * dz_all
                d_sm2 = Lavg @ dc
                dc[halo_lid, 1] = 0.50 * dc[halo_lid, 1] + 0.50 * d_sm2[halo_lid, 1]
                return dc

            def _lid_closes(d_cand: np.ndarray) -> bool:
                o1_c = BC.region_opening_mm(V + d_cand, reg_lid)
                return o0_lid is not None and o1_c is not None and (o0_lid - o1_c) >= 0.48 * max(o0_lid, 1.0)

            cands: list[tuple[int, np.ndarray]] = []
            if _lid_closes(d0):
                cands.append((0, d0))
            if base_deltas is not None and mi < len(base_deltas):
                d_b = np.asarray(base_deltas[mi], np.float64)
                if _lid_closes(d_b):
                    cands.append((1, d_b))

            best_score = (10**9, 10**9, 10**9)
            best_d = d0
            for prio, d_src in cands:
                for gl_idx, gl in enumerate((0.64, 0.80, 0.95, 1.15)):
                    dc = _prep_blink(d_src, gl)
                    if not _lid_closes(dc):
                        continue
                    bv_c, sv_c = _scan_defects(dc)
                    score = (len(bv_c) + len(sv_c), prio, gl_idx)
                    if score < best_score:
                        best_score = score
                        best_d = dc
                    if score[0] == 0:
                        break
                if best_score[0] == 0:
                    break
            # If raw/base blink deltas have defects OR don't close the wide-open aperture cleanly, synthesize a
            # C^inf geodesic-smooth upper-lid displacement field anchored to upper-lid support (zero double-wall crossing!)
            if (best_score[0] > 0 or not _lid_closes(best_d)) and o0_lid is not None and o0_lid > 1.0:
                d_b = np.asarray(base_deltas[mi], np.float64) if (base_deltas is not None and mi < len(base_deltas)) else d0
                w_g = np.clip(-d_b[:, 2] / max(float((-d_b[:, 2]).max()), 1e-6), 0.0, 1.0)
                if float(w_g[reg_lid["q_up"]].mean()) < 0.05:
                    w_g = np.zeros(nv, np.float64)
                    w_g[reg_lid["up"]] = 1.0
                for _ in range(32):
                    w_g = 0.5 * w_g + 0.5 * (Lavg @ w_g)
                    w_g[reg_lid["low"]] = 0.0
                q_up_mean = max(float(w_g[reg_lid["q_up"]].mean()), 1e-4)
                w_g = np.clip(w_g / q_up_mean, 0.0, 1.15)
                for frac in (0.64, 0.58, 0.54, 0.72):
                    dz_g = frac * o0_lid / 1000.0
                    for gl_idx, gl in enumerate((0.30, 0.40, 0.50, 0.65, 0.85, 1.10, 1.35)):
                        dc = np.zeros_like(V)
                        dc[:, 2] = -dz_g * w_g
                        dc[:, 1] = -gl * dz_g * w_g
                        if not _lid_closes(dc):
                            continue
                        bv_c, sv_c = _scan_defects(dc)
                        score = (len(bv_c) + len(sv_c), 2, gl_idx)
                        if score < best_score:
                            best_score = score
                            best_d = dc
                        if score[0] == 0:
                            break
                    if best_score[0] == 0:
                        break
            d0 = best_d

        # Stage A: Fast uniform scale pre-check (eliminates shear cliffs & edge stretch on large morphs like jawOpen!)
        d_cur = d0.copy()
        touched = False
        converged = False
        bv0, sv0 = _scan_defects(d_cur)
        if not bv0 and not sv0:
            converged = True
        else:
            touched = True
            # Try largest clean uniform scale down to semantic floor (0.50 for jawOpen, 0.96 for pre-capped blink, 0.15 for mouthClose, 0.35 others)
            s_floor = 0.50 if is_jaw else (0.96 if is_blink else (0.15 if "mouthclose" in mname.lower() else 0.35))
            # First test s_floor: if clean at s_floor, binary-search exact largest clean scale!
            bv_lo, sv_lo = _scan_defects(s_floor * d0)
            if not bv_lo and not sv_lo:
                lo, hi = s_floor, 1.0
                for _ in range(6):
                    mid = 0.5 * (lo + hi)
                    bvm, svm = _scan_defects(mid * d0)
                    if not bvm and not svm:
                        lo = mid
                    else:
                        hi = mid
                d_cur = lo * d0
                converged = True
            else:
                # Start local cleanup from s_floor (drastically fewer defects -> zero stretch cascade!)
                if len(bv_lo) + len(sv_lo) < len(bv0) + len(sv0):
                    d_cur = s_floor * d0

        # Stage B: Local smooth projection on any residual isolated crease/contact vertices
        if not converged:
            n_it_b = 90 if is_jaw else max(max_iters, 70)
            for it in range(n_it_b):
                bad_v, stretch_v = _scan_defects(d_cur)
                if not bad_v and not stretch_v:
                    converged = True
                    break
                d_avg = Lavg @ d_cur
                if stretch_v:
                    sv = np.array(sorted(stretch_v), np.int64)
                    d_cur[sv] = 0.45 * d_cur[sv] + 0.55 * d_avg[sv]
                    # Also diffuse 1-ring around stretched seam so adjacent verts relax tension cleanly!
                    mask_sv = np.zeros(nv, np.float64)
                    mask_sv[sv] = 1.0
                    nb_s = np.flatnonzero(((A @ mask_sv) > 0) & (mask_sv == 0))
                    if len(nb_s) > 0:
                        d_avg_s = Lavg @ d_cur
                        d_cur[nb_s] = 0.70 * d_cur[nb_s] + 0.30 * d_avg_s[nb_s]
                    if it >= 45:
                        d_cur[sv] *= 0.88
                if bad_v:
                    bv = np.array(sorted(bad_v), np.int64)
                    if is_jaw:
                        if it < 48:
                            d_cur[bv] = 0.40 * d_cur[bv] + 0.60 * d_avg[bv]
                            if it >= 20:
                                d_cur[bv] *= 0.85
                        elif it < 64:
                            d_cur[bv] *= 0.50
                        else:
                            d_cur[bv] = 0.0
                            if it >= 72:
                                # Smoothly damp the 1-ring around a stubborn lip-corner pin so adjacent tris never invert
                                mask_j = np.zeros(nv, np.float64)
                                mask_j[bv] = 1.0
                                nb_j = np.flatnonzero(((A @ mask_j) > 0) & (mask_j == 0))
                                d_cur[nb_j] *= 0.65
                    elif is_blink:
                        # Isolate and gently damp ONLY the 1-3 crease bad vertices without touching the closing upper lid!
                        d_cur[bv] = (0.65 * d_cur[bv] + 0.35 * d_avg[bv]) * 0.78
                    else:
                        if it >= 55:
                            d_cur[bv] = 0.0
                            mask_e = np.zeros(nv, np.float64)
                            mask_e[bv] = 1.0
                            nb_e = np.flatnonzero(((A @ mask_e) > 0) & (mask_e == 0))
                            d_cur[nb_e] *= 0.70
                        else:
                            d_cur[bv] = (0.65 * d_cur[bv] + 0.35 * d_avg[bv]) * 0.78
                    # Smooth 1-ring halo on non-blink morphs so local attenuation never causes seam stretch;
                    # skip halo bleed on eyeBlink (and late-stage crease pin) so tiny corner creases stay isolated!
                    if not is_blink and not (is_jaw and it >= 48) and not (not is_jaw and it >= 55):
                        mask_bv = np.zeros(nv, np.float64)
                        mask_bv[bv] = 1.0
                        nb = np.flatnonzero(((A @ mask_bv) > 0) & (mask_bv == 0))
                        d_avg2 = Lavg @ d_cur
                        d_cur[nb] = 0.75 * d_cur[nb] + 0.25 * d_avg2[nb]
                if not is_jaw and 45 <= it < 55 and bad_v:
                    bv = np.array(sorted(bad_v), np.int64)
                    d_cur[bv] *= 0.50
                    if it >= 58:
                        d_cur[bv] = 0.0

        if touched or is_blink:
            fixed_cnt += 1
            deltas[mi] = d_cur
        if not converged:
            still_bad.append(mname)

    stats = dict(
        n_morphs=len(names),
        projected_morphs=fixed_cnt,
        unconverged=still_bad,
        seconds=round(time.time() - t0, 2),
    )
    if verbose:
        print(
            f"[hygiene:morphs] projected={fixed_cnt}/{len(names)} | unconverged={still_bad} ({stats['seconds']}s)"
        )
    return deltas, stats


def main():
    ap = argparse.ArgumentParser(
        description="Clean rest mesh, ARKit morphs, secondary GLB parts, skin weights, and ROM PSDs for a moppet run dir."
    )
    ap.add_argument("--run-dir", default=str(ROOT / "runs" / "vela_marr"), help="Pipeline run directory containing 01_base, 02_face, 04_hair")
    ap.add_argument("--out", "--out-dir", dest="out_dir", default=None, help="Output directory (default: out/hygiene unless --in-place)")
    ap.add_argument("--in-place", action="store_true", help="Clean and overwrite 02_face/face_fitted.npz and 04_hair/character_final.{blend,glb} in place (backing up originals as .bak)")
    ap.add_argument("--npz-only", action="store_true")
    ap.add_argument("--reuse-npz", action="store_true")
    ap.add_argument("--skip-rom", action="store_true")
    ap.add_argument("--no-verify", action="store_true", help="Skip running mesh_checks/export_checks/blendshape_checks after export")
    ap.add_argument("--landmark-map", default=None, help="Optional override landmark_map.json path")
    args = ap.parse_args()

    run_dir = pathlib.Path(args.run_dir)
    if args.in_place and args.out_dir is None:
        out_dir = run_dir / "04_hair" / "_hygiene_tmp"
    else:
        out_dir = pathlib.Path(args.out_dir) if args.out_dir else (ROOT / "out" / "hygiene")
    out_dir.mkdir(parents=True, exist_ok=True)

    lm_path = pathlib.Path(args.landmark_map) if args.landmark_map else (run_dir / "01_base" / "landmark_map.json")
    out_npz = out_dir / "face_fitted_clean.npz"
    if not (args.reuse_npz and out_npz.exists()):
        base_npz = np.load(run_dir / "01_base" / "base_hd_head.npz")
        fit_npz = np.load(run_dir / "02_face" / "face_fitted.npz")
        lm_map = json.loads(lm_path.read_text(encoding="utf-8"))

        V_clean, rest_stats = clean_rest_mesh(fit_npz["verts"], base_npz["verts"], fit_npz["faces"])
        D_clean, morph_stats = clean_morph_deltas(
            V_clean, fit_npz["faces"], fit_npz["morph_names"], fit_npz["morph_deltas"], lm_map,
            base_deltas=base_npz["morph_deltas"] if "morph_deltas" in base_npz.files else None,
        )

        save_d = {k: fit_npz[k] for k in fit_npz.files}
        save_d["verts"] = V_clean.astype(fit_npz["verts"].dtype)
        save_d["morph_deltas"] = D_clean.astype(fit_npz["morph_deltas"].dtype)
        np.savez_compressed(out_npz, **save_d)
        print(f"[hygiene] saved clean face npz -> {out_npz}")

        # Verify mesh_checks on clean npz against base_hd_head.npz reference!
        mc_npz = MC.check_mesh(str(out_npz), uv_layout_ref=str(run_dir / "01_base" / "base_hd_head.npz"))
        print(f"[verify:npz mesh_checks] passed={mc_npz['passed']} summary={mc_npz['summary']}")

    if args.npz_only:
        bs_npz = BC.check_blendshapes(
            str(out_npz),
            str(run_dir / "04_hair" / "character_final.glb"),
            landmark_map_path=str(lm_path),
            run_rom=False,
        )
        ms = {k: (len(v) if isinstance(v, list) else v) for k, v in bs_npz["morph_summary"].items()}
        print("[verify:npz blendshape_checks --no-rom]")
        print(json.dumps({"verdict": bs_npz["verdict"], "semantics": bs_npz["semantics"], "morph_summary": ms}, indent=2))
        return

    # Full Blender hygiene pass
    blend_in = run_dir / "04_hair" / "character_final.blend"
    blend_out = out_dir / "character_final.blend"
    glb_out = out_dir / "character_final.glb"
    blender_exe = os.environ.get("MOPPET_BLENDER", str(BLENDER_EXE_DEFAULT))
    cfg_p = out_dir / "hygiene_cfg.json"
    cfg_p.write_text(
        json.dumps(
            dict(
                blend_in=str(blend_in),
                base_npz=str(run_dir / "01_base" / "base_hd_head.npz"),
                clean_npz=str(out_npz),
                blend_out=str(blend_out),
                glb_out=str(glb_out),
                skip_psd=bool(args.skip_rom),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    script_p = ROOT / "blender" / "mesh_hygiene.py"
    cmd = [
        str(blender_exe),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script_p),
        "--",
        str(cfg_p),
    ]
    print(f"[hygiene] launching Blender mesh_hygiene.py -> {glb_out}")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    print(proc.stdout)
    if proc.returncode != 0:
        print(proc.stderr)
        sys.exit(proc.returncode)

    # W-101: Re-apply saved extras.moppet + auxiliary textures from 04_hair or 03_skin material_extras.json onto candidate GLB!
    mat_extras_p = run_dir / "04_hair" / "material_extras.json"
    if not mat_extras_p.exists():
        mat_extras_p = run_dir / "03_skin" / "material_extras.json"
    if mat_extras_p.exists() and glb_out.exists():
        try:
            from moppet.core.mesh_io import patch_glb_moppet_materials

            me_doc = json.loads(mat_extras_p.read_text(encoding="utf-8"))
            aux_imgs = {
                slot: {k: Path(v) for k, v in imgs.items() if Path(v).exists()}
                for slot, imgs in (me_doc.get("aux_images") or {}).items()
            }
            patch_glb_moppet_materials(glb_out, glb_out, me_doc.get("mat_extras") or {}, aux_images=aux_imgs)
            print(f"[hygiene] restored extras.moppet from {mat_extras_p}")
        except Exception as e:
            print(f"[hygiene] WARNING failed to restore extras.moppet: {e}")

    # W-102: Verify candidate outputs BEFORE promoting over 02_face / 04_hair!
    verify_passed = True
    report: dict = {
        "in_place": bool(args.in_place),
        "promoted": False,
        "mesh_checks_passed": None,
        "export_checks_passed": None,
        "blendshape_checks_passed": None,
        "failures": [],
    }
    if not args.no_verify:
        print("\n=== VERIFYING CLEANED CANDIDATE ASSET ===")
        mc = MC.check_mesh(str(glb_out.resolve()))
        for n, r in mc["parts"].items():
            m, si, uv = r["manifold"], r["self_intersection"], r["uv"]
            print(
                f"  {n:34s} F={m['n_faces']:6d} nmE={m['non_manifold_edges']} nmV={m['non_manifold_vertices']} "
                f"zeroA={m['zero_area_faces']} dup={m['duplicate_faces']} SI={si['intersecting_pairs']} "
                f"uvOut={uv.get('n_faces_outside_unit_square')} uvFlip={uv.get('uv_flipped_faces')} "
                f"{'PASS' if r['passed'] else 'FAIL'}"
            )
        print(f"[mesh_checks] passed={mc['passed']} failed={mc['summary']['parts_failed']}")
        report["mesh_checks_passed"] = bool(mc["passed"])
        if not mc["passed"]:
            report["failures"].append(f"mesh_checks:{mc['summary']['parts_failed']}")

        ec = EC.check_exports(str(glb_out.resolve()), str((out_dir / "export_check").resolve()))
        print(f"[export_checks] passed={ec['passed']}")
        report["export_checks_passed"] = bool(ec["passed"])
        if not ec["passed"]:
            report["failures"].append("export_checks_failed")

        bs = BC.check_blendshapes(
            str(out_npz.resolve()),
            str(glb_out.resolve()),
            landmark_map_path=str(lm_path.resolve()),
            blend_path=str(blend_out.resolve()),
            run_rom=not args.skip_rom,
        )
        (out_dir / "bs_report.json").write_text(
            json.dumps(bs, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
            encoding="utf-8",
        )
        print(f"[blendshape_checks] verdict={json.dumps(bs['verdict'])}")
        report["blendshape_checks_passed"] = bool(bs["verdict"]["pass"])
        if not bs["verdict"]["pass"]:
            report["failures"].append("blendshape_checks_failed")
        if "rom" in bs and "failing_poses" in bs["rom"]:
            fp = bs["rom"]["failing_poses"]
            print(f"  ROM failing poses ({len(fp)}/{bs['rom'].get('n_poses')}):")
            for k_, v_ in sorted(fp.items(), key=lambda kv: -(kv[1].get("self_intersections_new", 0) + kv[1].get("folded_tris", 0))):
                print(f"    {k_:32s}: new_SI={v_.get('self_intersections_new', 0):4d}  folded={v_.get('folded_tris', 0):3d}")
        verify_passed = bool(mc["passed"] and ec["passed"] and bs["verdict"]["pass"])

    if args.in_place and verify_passed:
        targets = [
            (run_dir / "02_face" / "face_fitted.npz", out_npz),
            (run_dir / "04_hair" / "character_final.blend", blend_out),
            (run_dir / "04_hair" / "character_final.glb", glb_out),
        ]
        for dst, src in targets:
            bak = dst.with_name(dst.name + ".bak")
            if dst.exists() and not bak.exists():
                shutil.copy2(dst, bak)
            shutil.copy2(src, dst)
        report["promoted"] = True
        print(f"[hygiene] promoted verified cleaned files in-place into {run_dir} (originals backed up as .bak)")
    elif args.in_place and not verify_passed:
        print(f"[hygiene] NOT promoting failed candidates into {run_dir}; inspect candidates under {out_dir}")

    report["passed"] = bool(verify_passed)
    (out_dir / "hygiene_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    eval_rep_dir = run_dir / "05_eval"
    eval_rep_dir.mkdir(parents=True, exist_ok=True)
    (eval_rep_dir / "hygiene_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not verify_passed:
        sys.exit(2)


if __name__ == "__main__":
    main()

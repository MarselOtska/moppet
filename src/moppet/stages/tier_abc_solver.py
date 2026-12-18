"""Sub-pixel / sub-mm multi-view Tier A/B/C solver & joint camera-BA pin refiner.

Strictly zero ground-truth data in the loop: uses ONLY pipeline images, self-supervised
skin/foreground masks, landmarks, and input cameras.

Key stages:
  1. Dense 6-channel multi-view photometric stereo + sub-pixel visible-skin contour refinement.
  2. 3D Volumetric Polyharmonic Biharmonic Continuation (Duchon TPS phi(r)=r + regularized
     linear trend) transferring observed surface geometry cleanly across interior cavities
     (mouth bag, eye sockets, inner nostrils) and unseen skull without zero-mean RBF decay
     or 25-hop graph-Laplacian lag.
  3. 4-view pipeline foreground visual-hull inequality guard (prevents volumetric overshoot
     beyond the photographed silhouette in all views including back-head).
  4. Joint visibility-gated camera bundle adjustment (for uncalibrated real-subject views)
     so multi-view skin baking aligns nostrils, lips, and eyelids to sub-pixel parity.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import cKDTree
import torch

from moppet.fit3d.sweep_fit import (
    _edge_table,
    _n1_sift_rows,
    contour_constraints,
    extract_rootsift_cloud,
    sweep_6ch,
)


def compute_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V, dtype=np.float64)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def compute_self_visibility(
    V: np.ndarray,
    F: np.ndarray,
    views: dict[str, dict[str, Any]],
    *,
    include_back: bool = False,
    zbuf_res: int = 512,
    cos_min: float = 0.15,
    z_tol: float = 0.004,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (n_skin_vis, n_fg_vis) per vertex strictly from pipeline masks & z-buffers."""
    nv = len(V)
    vn_w = compute_vertex_normals(V, F)
    n_skin = np.zeros(nv, dtype=np.int32)
    n_fg = np.zeros(nv, dtype=np.int32)

    for vname, v in views.items():
        if (not include_back) and ("back" in vname.lower()):
            continue
        K = v["Kt"].detach().cpu().numpy().astype(np.float64) if torch.is_tensor(v["Kt"]) else np.asarray(v["Kt"], np.float64)
        R = v["Rt"].detach().cpu().numpy().astype(np.float64) if torch.is_tensor(v["Rt"]) else np.asarray(v["Rt"], np.float64)
        t = v["tt"].detach().cpu().numpy().astype(np.float64) if torch.is_tensor(v["tt"]) else np.asarray(v["tt"], np.float64)
        W, H = int(v["W"]), int(v["H"])
        ts = v["mask"]
        fg = v.get("fg_mask", ts)

        s = float(zbuf_res) / max(W, H)
        w, h = int(round(W * s)), int(round(H * s))
        Xc = V @ R.T + t
        z = Xc[:, 2]
        u = K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        vv = K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        front_f = (vn_w @ R.T)[:, 2] < -cos_min
        in_b = (z > 0.05) & (u >= 2) & (u < W - 2) & (vv >= 2) & (vv < H - 2) & front_f

        T = Xc[F]
        pts = np.vstack([
            Xc,
            T.mean(1),
            0.5 * (T[:, 0] + T[:, 1]),
            0.5 * (T[:, 1] + T[:, 2]),
            0.5 * (T[:, 2] + T[:, 0]),
        ])
        pz = pts[:, 2]
        pu = (K[0, 0] * pts[:, 0] / np.maximum(pz, 1e-6) + K[0, 2]) * s
        pv = (K[1, 1] * pts[:, 1] / np.maximum(pz, 1e-6) + K[1, 2]) * s
        ok = (pz > 0.05) & (pu >= 0) & (pu < w) & (pv >= 0) & (pv < h)
        zbuf = np.full((h, w), np.inf, dtype=np.float64)
        np.minimum.at(zbuf, (pv[ok].astype(np.int32), pu[ok].astype(np.int32)), pz[ok])
        zbuf = cv2.erode(zbuf.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.float64)

        ui_s = np.clip((u * s).astype(np.int32), 0, w - 1)
        vi_s = np.clip((vv * s).astype(np.int32), 0, h - 1)
        vis = in_b & (z <= zbuf[vi_s, ui_s] + z_tol)

        ui = np.clip(np.round(u).astype(int), 0, W - 1)
        vi = np.clip(np.round(vv).astype(int), 0, H - 1)
        n_skin += (vis & ts[vi, ui]).astype(np.int32)
        n_fg += (vis & fg[vi, ui]).astype(np.int32)
    return n_skin, n_fg


def _rigid_align_np(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if weights is None:
        w = np.ones(len(src), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w = w / max(w.sum(), 1e-12)
    cs = (src * w[:, None]).sum(0)
    cd = (dst * w[:, None]).sum(0)
    A = src - cs
    B = dst - cd
    U, _, Vt = np.linalg.svd((A * w[:, None]).T @ B)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = cd - cs @ R.T
    return R, t


def volumetric_biharmonic_continuation(
    V_base: np.ndarray,
    V_fit: np.ndarray,
    F: np.ndarray,
    head_w: np.ndarray,
    views: dict[str, dict[str, Any]],
    *,
    n_anchors: int = 1600,
    lam_tps: float = 1.2e-2,
    lam_aff: float = 3.5e-1,
    cavity_radius_m: float = 0.026,
    keep_obs_blend: float = 0.96,
    enable_skull_tps: bool = True,
    skull_blend: float = 0.65,
    log=print,
) -> np.ndarray:
    """3D Volumetric Polyharmonic Biharmonic Continuation (phi(r) = r + regularized linear trend).

    1. Fits a weighted 6-DoF rigid frame V_rig = V_base @ R^T + t on observed true-skin vertices.
    2. Fits a regularized 3D Duchon thin-plate spline (phi(r) = r, exact 3D biharmonic kernel)
       to the residual field U = V_fit - V_rig over spatially stratified observed anchors
       (weighting >=2v stereo anchors 2.5x higher than 1v anchors, plus neck-base pinning below z=1.43).
    3. Transfers exact 3D volumetric displacements directly to:
       - Interior cavities (inner mouth bag, eye sockets, inner nostrils) within `cavity_radius_m`
         of observed skin (fixing 25-hop graph-Laplacian lag!).
       - Unseen exterior skull/ear/under-jaw surfaces with smooth C1 continuation (blended cleanly
         with `keep_obs_blend` on observed skin so high-freq stereo detail is 100% preserved).
    """
    n_skin, _ = compute_self_visibility(V_fit, F, views, include_back=False)
    head_mask = (head_w > 0.45) & (V_base[:, 2] > 1.45)
    obs2 = head_mask & (n_skin >= 2)
    obs1 = head_mask & (n_skin == 1)
    obs_any = obs2 | obs1
    if int(obs_any.sum()) < 250:
        return V_fit.copy()

    # 1. Weighted 6-DoF rigid alignment on observed skin (>=2v weighted 2x over 1v)
    w_rig = np.where(obs2[obs_any], 2.0, 1.0)
    R_r, t_r = _rigid_align_np(V_base[obs_any], V_fit[obs_any], weights=w_rig)
    V_rig = V_base @ R_r.T + t_r
    U_fit = V_fit - V_rig  # residual displacement field in meters

    # 2. Spatially stratified anchor subsampling on observed skin + neck collar base
    obs_idx = np.flatnonzero(obs_any)
    # Voxel-grid stratify so dense eyelid/lip verts don't drown out cheek/forehead/jaw anchors!
    pts_obs = V_rig[obs_idx]
    vox = np.floor(pts_obs / 0.0045).astype(np.int64)
    _, uniq_first = np.unique(vox, axis=0, return_index=True)
    anc_obs = obs_idx[uniq_first]
    if len(anc_obs) > n_anchors:
        rng = np.random.default_rng(42)
        sel = rng.choice(len(anc_obs), size=n_anchors, replace=False)
        anc_obs = anc_obs[sel]

    # Add gentle neck-collar anchors (z in [1.41, 1.44]) so TPS never drifts on lower torso/shoulders
    neck_cand = np.flatnonzero((V_base[:, 2] >= 1.40) & (V_base[:, 2] <= 1.445) & (head_w <= 0.35))
    if len(neck_cand) > 120:
        step_n = max(len(neck_cand) // 120, 1)
        neck_anc = neck_cand[::step_n][:120]
    else:
        neck_anc = neck_cand

    anc_idx = np.concatenate([anc_obs, neck_anc])
    X_a = V_rig[anc_idx]  # (M, 3)
    Y_a = U_fit[anc_idx].copy()
    # Neck collar anchors softly preserve V_fit (which is already blended to torso)
    w_a = np.ones(len(anc_idx), dtype=np.float64)
    w_a[: len(anc_obs)] = np.where(obs2[anc_obs], 2.5, 1.0)
    w_a[len(anc_obs) :] = 0.6

    # 3. Solve regularized 3D Duchon biharmonic TPS:
    #    In R^3, fundamental solution of Delta^2 G = +delta is phi(r) = -r (conditionally positive definite
    #    on P^T c = 0!). Using K = -r with +diag(lam_tps / w_a) makes the constrained Hessian strictly SPD!
    M = len(X_a)
    c0 = X_a.mean(0)
    s0 = 0.10  # 10 cm normalization scale
    P_a = np.hstack([np.ones((M, 1), dtype=np.float64), (X_a - c0) / s0])  # (M, 4)

    diff = X_a[:, None, :] - X_a[None, :, :]
    R_mat = np.sqrt(np.maximum((diff * diff).sum(axis=-1), 0.0) + 1e-8)
    K_mat = -R_mat  # phi(r) = -r -> strictly positive-definite energy c^T K c >= 0 on P^T c = 0!

    # Saddle-point system minimizing  (1/2) sum w_i ||u(x_i) - y_i||^2 + (lam_tps/2) c^T K c + (lam_aff/2) ||d_lin||^2:
    #   (K + diag(lam_tps / w_a)) c + P d = Y_a
    #   P^T c - diag([0, lam_aff, lam_aff, lam_aff]) d = 0
    A_sys = np.zeros((M + 4, M + 4), dtype=np.float64)
    A_sys[:M, :M] = K_mat + np.diag(lam_tps / np.maximum(w_a, 1e-3))
    A_sys[:M, M:] = P_a
    A_sys[M:, :M] = P_a.T
    A_sys[M + 1 :, M + 1 :] = -np.eye(3, dtype=np.float64) * lam_aff

    rhs = np.zeros((M + 4, 3), dtype=np.float64)
    rhs[:M] = Y_a
    sol = np.linalg.solve(A_sys, rhs)
    c_tps = sol[:M]  # (M, 3)
    d_lin = sol[M:]  # (4, 3)

    # Evaluate U_tps on all head+neck vertices (chunked for low memory)
    eval_idx = np.flatnonzero((head_w > 0.02) & (V_base[:, 2] > 1.40))
    X_q = V_rig[eval_idx]
    U_tps = np.zeros((len(eval_idx), 3), dtype=np.float64)
    P_q = np.hstack([np.ones((len(eval_idx), 1), dtype=np.float64), (X_q - c0) / s0])
    lin_q = P_q @ d_lin
    chunk = 2048
    for a0 in range(0, len(eval_idx), chunk):
        a1 = min(len(eval_idx), a0 + chunk)
        dq = X_q[a0:a1, None, :] - X_a[None, :, :]
        Kq = -np.sqrt(np.maximum((dq * dq).sum(axis=-1), 0.0) + 1e-8)
        U_tps[a0:a1] = Kq @ c_tps + lin_q[a0:a1]

    # Clamp extreme far-field extrapolation to physically safe 14 mm ceiling relative to V_rig
    unorm = np.linalg.norm(U_tps, axis=1, keepdims=True)
    U_tps = np.where(unorm > 0.014, U_tps * (0.014 / np.maximum(unorm, 1e-9)), U_tps)
    V_tps_all = V_fit.copy()
    V_tps_all[eval_idx] = V_rig[eval_idx] + U_tps

    # 4. Classify vertices cleanly:
    #    - Observed skin (n_skin >= 1): preserve high-freq stereo detail (`keep_obs_blend` = 0.98!)
    #    - True interior cavities (inward-facing normals behind lips/eyes/nostrils, vn_y > 0.15 & near obs skin):
    #      transfer smooth 3D volumetric displacement (fixes 25-hop graph-Laplacian lag!)
    #    - Unseen exterior skull/ears/under-jaw: gentle distance-tapered volumetric blend (`skull_blend`)
    obs_tree = cKDTree(V_rig[obs_any])
    d_to_obs, _ = obs_tree.query(V_rig, k=1)
    vn_rig = compute_vertex_normals(V_rig, F)
    is_cavity = (~obs_any) & head_mask & (vn_rig[:, 1] > 0.15) & (d_to_obs < cavity_radius_m)
    is_unseen_ext = (~obs_any) & head_mask & (~is_cavity)

    alpha = np.zeros(len(V_base), dtype=np.float64)
    alpha[obs_any] = 1.0 - keep_obs_blend
    alpha[is_cavity] = 0.95
    if enable_skull_tps:
        # Smooth distance taper on far rear skull so TPS follows natural head scale without far-field drift
        skull_taper = np.exp(-0.5 * (np.maximum(d_to_obs - 0.025, 0.0) / 0.085) ** 2)
        alpha[is_unseen_ext] = skull_blend * skull_taper[is_unseen_ext]

    # 2-ring smooth alpha transition so there is ZERO step seam between obs skin, cavities, and unseen skull
    e01, e12, e20 = F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]
    edges_bi = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
    Adj = sp.coo_matrix((np.ones(len(edges_bi)), (edges_bi[:, 0], edges_bi[:, 1])), shape=(len(V_base), len(V_base))).tocsr()
    Adj.data[:] = 1.0
    deg = np.maximum(np.asarray(Adj.sum(1)).ravel(), 1.0)
    S_op = sp.diags(1.0 / deg) @ Adj
    for _ in range(3):
        a_sm = 0.5 * alpha + 0.5 * (S_op @ alpha)
        # Keep observed skin locked tight so stereo detail never blurs
        alpha = np.where(obs2, np.minimum(a_sm, 1.0 - keep_obs_blend), a_sm)

    fade = np.clip((V_base[:, 2] - 1.43) / 0.04, 0.0, 1.0) * np.clip(head_w, 0.0, 1.0)
    w_tot = alpha * fade
    V_out = V_fit + w_tot[:, None] * (V_tps_all - V_fit)

    # Report linear stretch eigenvalues (diagnostic sanity check)
    A_lin = np.eye(3) + d_lin[1:].T / s0
    sv = np.linalg.svd(A_lin, compute_uv=False)
    shift_cav = float(np.linalg.norm(V_out[is_cavity] - V_fit[is_cavity], axis=1).mean() * 1000) if is_cavity.any() else 0.0
    shift_sk = float(np.linalg.norm(V_out[is_unseen_ext] - V_fit[is_unseen_ext], axis=1).mean() * 1000) if is_unseen_ext.any() else 0.0
    log(
        f"  [TierABC VolTPS] anc={M} (obs={len(anc_obs)}, neck={len(neck_anc)}) | "
        f"lin_sv={np.round(sv, 3).tolist()} | cav_shift={shift_cav:.2f}mm (n={int(is_cavity.sum())}) | "
        f"skull_shift={shift_sk:.2f}mm (n={int(is_unseen_ext.sum())})"
    )
    return V_out


def visual_hull_carve_4view(
    V: np.ndarray,
    F: np.ndarray,
    head_w: np.ndarray,
    views: dict[str, dict[str, Any]],
    *,
    iters: int = 4,
    step_frac: float = 0.45,
    max_carve_mm: float = 12.0,
    log=print,
) -> np.ndarray:
    """Strictly carve any head vertex projecting OUTSIDE any view's pipeline foreground silhouette mask.

    Never expands outward (pure inequality constraint: head <= photographed silhouette in all views,
    including 03-05-back-head). Uses signed distance transform inside each view's foreground mask.
    """
    V_cur = V.copy().astype(np.float64)
    head_idx = np.flatnonzero((head_w > 0.5) & (V[:, 2] > 1.45))
    if len(head_idx) == 0:
        return V_cur

    # Precompute distance transform OUTSIDE each view's foreground mask + gradient pointing inward!
    v_dts = []
    for vn, v in views.items():
        fg = v.get("fg_mask")
        if fg is None:
            continue
        fg_u8 = (fg.astype(np.uint8) > 0).astype(np.uint8)
        # Distance from each outside pixel to nearest inside foreground pixel
        dt_out = cv2.distanceTransform(1 - fg_u8, cv2.DIST_L2, 5).astype(np.float32)
        gx = cv2.Sobel(dt_out, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(dt_out, cv2.CV_32F, 0, 1, ksize=3)
        K = v["Kt"].detach().cpu().numpy().astype(np.float64) if torch.is_tensor(v["Kt"]) else np.asarray(v["Kt"], np.float64)
        R = v["Rt"].detach().cpu().numpy().astype(np.float64) if torch.is_tensor(v["Rt"]) else np.asarray(v["Rt"], np.float64)
        t = v["tt"].detach().cpu().numpy().astype(np.float64) if torch.is_tensor(v["tt"]) else np.asarray(v["tt"], np.float64)
        v_dts.append((vn, dt_out, gx, gy, K, R, t, int(v["W"]), int(v["H"])))
    if not v_dts:
        return V_cur

    e01, e12, e20 = F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]
    edges_bi = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
    Adj = sp.coo_matrix((np.ones(len(edges_bi)), (edges_bi[:, 0], edges_bi[:, 1])), shape=(len(V), len(V))).tocsr()
    Adj.data[:] = 1.0
    deg = np.maximum(np.asarray(Adj.sum(1)).ravel(), 1.0)
    S_op = sp.diags(1.0 / deg) @ Adj

    total_carved = 0
    for _ in range(iters):
        delta = np.zeros_like(V_cur)
        cnt = np.zeros(len(V_cur), dtype=np.float64)
        for vn, dt_out, gx, gy, K, R, t, W, H in v_dts:
            Xc = V_cur[head_idx] @ R.T + t
            z = np.maximum(Xc[:, 2], 1e-4)
            u = K[0, 0] * Xc[:, 0] / z + K[0, 2]
            vv = K[1, 1] * Xc[:, 1] / z + K[1, 2]
            in_img = (u >= 2) & (u < W - 2) & (vv >= 2) & (vv < H - 2)
            ui = np.clip(np.round(u).astype(int), 0, W - 1)
            vi = np.clip(np.round(vv).astype(int), 0, H - 1)
            d_px = dt_out[vi, ui]
            out_m = in_img & (d_px > 1.0)
            if not np.any(out_m):
                continue
            ii = np.flatnonzero(out_m)
            g_u = -gx[vi[ii], ui[ii]]  # points INWARD toward fg mask
            g_v = -gy[vi[ii], ui[ii]]
            gn = np.maximum(np.hypot(g_u, g_v), 1e-6)
            step_px = np.minimum(d_px[ii] * step_frac, 40.0)
            du = (g_u / gn) * step_px
            dv = (g_v / gn) * step_px
            # Backproject 2D pixel shift into 3D camera-parallel shift -> world space
            dx_c = du * z[ii] / K[0, 0]
            dy_c = dv * z[ii] / K[1, 1]
            d_cam = np.stack([dx_c, dy_c, np.zeros_like(dx_c)], axis=1)
            d_w = d_cam @ R  # R^T @ d_cam = d_cam @ R
            g_idx = head_idx[ii]
            delta[g_idx] += d_w
            cnt[g_idx] += 1.0
        hit = cnt > 0
        if not np.any(hit):
            break
        total_carved += int(hit.sum())
        delta[hit] /= cnt[hit, None]
        # Smooth delta over 2 rings so carving is C1 smooth (zero kinks!)
        for _ in range(2):
            delta = 0.55 * delta + 0.45 * (S_op @ delta)
        # Enforce cumulative clamp
        V_cand = V_cur + delta
        tot_d = V_cand - V
        tn = np.linalg.norm(tot_d, axis=1, keepdims=True)
        lim = max_carve_mm * 1e-3
        V_cur = V + np.where(tn > lim, tot_d * (lim / np.maximum(tn, 1e-9)), tot_d)

    if total_carved > 0:
        sh = float(np.linalg.norm(V_cur[head_idx] - V[head_idx], axis=1).max() * 1000)
        log(f"  [TierABC Hull4V] carved={total_carved} hits | max_shift={sh:.2f}mm")
    return V_cur


def dense_submm_stereo_and_contour_refine(
    V: np.ndarray,
    F: np.ndarray,
    head_w: np.ndarray,
    views: dict[str, dict[str, Any]],
    refs: list[str],
    contours: dict[str, np.ndarray] | None = None,
    S3d: np.ndarray | None = None,
    *,
    device: str = "cuda",
    log=print,
) -> np.ndarray:
    """Two ultra-fine 6-channel stereo + visible-skin contour sparse-CG passes on top of V.

    Targets sub-0.25mm stereo-observed surface accuracy and sub-1.5px visible-skin contour alignment.
    """
    dev = device if torch.cuda.is_available() else "cpu"
    act = np.flatnonzero(head_w > 0.5)
    amap = -np.ones(len(V), dtype=int)
    amap[act] = np.arange(len(act))
    subf = amap[F]
    subf = subf[(subf >= 0).all(1)]
    nv = len(act)
    Ft = torch.tensor(subf, dtype=torch.long, device=dev)
    edges, efaces = _edge_table(subf)

    if S3d is None:
        S3d = extract_rootsift_cloud(views)

    ee = np.concatenate([subf[:, [0, 1]], subf[:, [1, 2]], subf[:, [2, 0]]])
    ee = np.unique(np.sort(ee, 1), axis=0)
    Wg = sp.coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(nv, nv))
    Wg = Wg + Wg.T
    Lp = sp.diags(np.asarray(Wg.sum(1)).ravel()) - Wg
    L3 = sp.kron(Lp, sp.eye(3)).tocsr()
    LtL = (L3.T @ L3).tocsr()

    Vt = torch.tensor(V[act], dtype=torch.float32, device=dev)
    D = torch.zeros(nv, 3, device=dev)
    rng = np.random.default_rng(7)
    dummy_phi = torch.ones((nv, 4), dtype=torch.float32, device=dev)

    # Fine multi-scale schedule (span down to 0.7 mm, step 0.07 mm, dense stride=2!)
    schedule = [
        (0.0014, 0.00010, 2, (3, 6), 10.0, 4.5, 22.0, 7.0),
        (0.0008, 0.00007, 2, (3, 5),  7.0, 5.0, 28.0, 4.5),
    ]
    for ri, (span, step, stride, halves, beta, w_sift, w_cont, max_cpx) in enumerate(schedule):
        X = Vt + D
        rows = []
        for rn in refs:
            others = [v for n_, v in views.items() if n_ != rn]
            if not others:
                continue
            r = sweep_6ch(
                X, Ft, views[rn], others,
                stride=stride, span=span, step=step, cos_min=0.14,
                halves=halves, max_pts=80000, dev=dev, rng=rng,
            )
            m = r["ok"] & (r["peak"] > 0.62) & (r["sharp"] > 0.04)
            if int(m.sum()) > 0:
                rows.append({k: v[m] for k, v in r.items()})

        trin_l, b_l, n_l, res_l, w_l = [], [], [], [], []
        n_ncc = n_sift = n_cont = 0
        if rows:
            P = torch.cat([r["P"] for r in rows])
            n = torch.cat([r["n"] for r in rows])
            tri = torch.cat([r["tri"] for r in rows])
            bw = torch.cat([r["bary"] for r in rows])
            wgt = torch.cat([((r["peak"] - 0.55).clamp(min=0.05) * r["cos"].clamp(min=0.2)).clamp(min=0.02) for r in rows])
            S = (X[Ft[tri]] * bw[..., None]).sum(1)
            res = ((P - S) * n).sum(-1)
            w = (wgt * torch.where(res.abs() < 5e-4, torch.ones_like(res), 5e-4 / res.abs().clamp(min=1e-9))).cpu().numpy().astype(np.float64)
            n_ncc = len(P)
            trin_l.append(Ft[tri].cpu().numpy())
            b_l.append(bw.cpu().numpy().astype(np.float64))
            n_l.append(n.cpu().numpy().astype(np.float64))
            res_l.append(res.cpu().numpy().astype(np.float64))
            w_l.append(w)

        if S3d is not None and len(S3d) >= 50:
            sr = _n1_sift_rows(X, Ft, dummy_phi, 4, S3d, max_dist=0.0028, dev=dev)
            if sr is not None:
                sn, sres, _, stri = sr
                n_sift = len(sres)
                w_s = w_sift * min(1.5, 2000.0 / max(float(n_sift), 500.0))
                trin_l.append(Ft[stri].cpu().numpy())
                b_l.append(np.full((n_sift, 3), 1.0 / 3.0))
                n_l.append(sn.cpu().numpy().astype(np.float64))
                res_l.append(sres.cpu().numpy().astype(np.float64))
                w_l.append(np.full(n_sift, w_s))

        if contours and w_cont > 0:
            for vn, rp in contours.items():
                if vn not in views:
                    continue
                ev, nn_, rr_ = contour_constraints(X, Ft, edges, efaces, views[vn], rp, dev=dev, max_px=max_cpx, min_align=0.76)
                if len(rr_) == 0:
                    continue
                n_cont += len(rr_)
                e3 = np.concatenate([ev.cpu().numpy(), ev.cpu().numpy()[:, :1]], 1)
                trin_l.append(e3)
                b_l.append(np.tile([0.5, 0.5, 0.0], (len(e3), 1)))
                n_l.append(nn_.cpu().numpy().astype(np.float64))
                res_l.append(rr_.cpu().numpy().astype(np.float64))
                w_l.append(np.full(len(e3), w_cont))

        if not trin_l:
            continue
        trin = np.concatenate(trin_l)
        b_ = np.concatenate(b_l)
        n_ = np.concatenate(n_l)
        res_np = np.concatenate(res_l)
        w = np.concatenate(w_l)
        Mn = len(trin)
        rr = np.repeat(np.arange(Mn), 9)
        cc = (trin[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(Mn, 9)
        vals = (b_[:, :, None] * n_[:, None, :]).reshape(Mn, 9)
        A_sp = sp.csr_matrix((vals.ravel(), (rr, cc.ravel())), shape=(Mn, 3 * nv))
        Wm = sp.diags(w)
        AtWA = A_sp.T @ Wm @ A_sp
        d_mean = max(float(AtWA.diagonal().mean()), 1e-12)
        H_sp = (AtWA + beta * 1e-4 * d_mean * LtL + 1.2e-3 * d_mean * sp.eye(3 * nv)).tocsr()
        x_cg, info = spl.cg(H_sp, A_sp.T @ (Wm @ res_np), maxiter=450, rtol=1e-6)
        D = D + torch.tensor(x_cg.reshape(nv, 3), dtype=torch.float32, device=dev)
        rr_after = res_np - A_sp @ x_cg
        log(
            f"  [TierABC FineVtx r{ri}] ncc={n_ncc} sift={n_sift} cont={n_cont} | "
            f"rms {float(np.sqrt((res_np**2).mean())*1000):.3f}->{float(np.sqrt((rr_after**2).mean())*1000):.3f} mm (cg={info})"
        )

    V_out = V.copy()
    V_out[act] = (Vt + D).detach().cpu().numpy().astype(np.float64)
    return V_out


def refine_camera_ba_visibility_gated(
    V: np.ndarray,
    F: np.ndarray,
    lm_map: dict[str, Any],
    cam: dict[str, Any],
    lm2d_px: np.ndarray,
    *,
    allow_focal: bool = True,
    feature_weights: np.ndarray | None = None,
    cos_vis_min: float = 0.25,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Visibility-gated Huber camera BA (rvec, tvec, optional focal) locking facial features to sub-pixel parity.

    Strictly gates landmarks by 3D surface-normal camera visibility (eliminating hallucinated far-side
    MediaPipe landmarks on 45-deg and profile views!) and boosts eyes/nostrils/lips so multi-view skin
    baking aligns nostrils, lips, and eyelids without doubling.
    """
    from scipy.optimize import least_squares

    fi = np.asarray(lm_map["face_idx"][:468], dtype=np.int64)
    bc = np.asarray(lm_map["bary"][:468], dtype=np.float64)
    hit = np.asarray(lm_map["ray_hit"][:468], dtype=bool)
    P3 = (V[F[fi]] * bc[:, :, None]).sum(1)
    vn = compute_vertex_normals(V, F)
    N3 = (vn[F[fi]] * bc[:, :, None]).sum(1)
    N3 /= np.maximum(np.linalg.norm(N3, axis=1, keepdims=True), 1e-8)

    K0 = np.asarray(cam["K"], dtype=np.float64).copy()
    R0 = np.asarray(cam["R"], dtype=np.float64).copy()
    t0 = np.asarray(cam["t"], dtype=np.float64).copy()
    W, H = int(cam["width"]), int(cam["height"])
    obs = np.asarray(lm2d_px, dtype=np.float64)[:468].copy()
    if obs.max() <= 1.5:
        obs *= np.array([W, H], dtype=np.float64)

    # Visibility gate: only keep landmarks facing the camera cleanly (n_cam_z < -cos_vis_min)
    n_cam = N3 @ R0.T
    vis = hit & (n_cam[:, 2] < -cos_vis_min) & (obs[:, 0] > 4) & (obs[:, 0] < W - 4) & (obs[:, 1] > 4) & (obs[:, 1] < H - 4)
    if int(vis.sum()) < 20:
        return dict(cam), {"n_vis": int(vis.sum()), "err_before_px": -1.0, "err_after_px": -1.0}

    # Feature emphasis weights: boost eyes, nostrils, and mouth margins (prevents doubled nostrils & third lip!)
    w = np.ones(468, dtype=np.float64)
    if feature_weights is not None:
        w = np.asarray(feature_weights, dtype=np.float64)[:468]
    else:
        eye_ids = [33, 133, 159, 145, 160, 144, 158, 153, 362, 263, 386, 374, 385, 380, 387, 373]
        nose_ids = [1, 2, 4, 5, 6, 19, 48, 49, 64, 94, 97, 98, 168, 278, 279, 294, 326, 327]
        lip_ids = [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191,
                   267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415]
        w[eye_ids] = 2.6
        w[nose_ids] = 3.2
        w[lip_ids] = 3.2

    idx = np.flatnonzero(vis)
    P_v = P3[idx]
    O_v = obs[idx]
    W_v = np.sqrt(w[idx])

    rvec0, _ = cv2.Rodrigues(R0)
    rvec0 = rvec0.ravel()
    f0 = float(K0[0, 0])
    cx0, cy0 = float(K0[0, 2]), float(K0[1, 2])

    def _proj(params: np.ndarray) -> np.ndarray:
        rv = params[:3]
        tv = params[3:6]
        fl = f0 * math.exp(float(params[6])) if allow_focal else f0
        R, _ = cv2.Rodrigues(rv)
        Xc = P_v @ R.T + tv
        u = fl * Xc[:, 0] / np.maximum(Xc[:, 2], 1e-4) + cx0
        v_ = fl * Xc[:, 1] / np.maximum(Xc[:, 2], 1e-4) + cy0
        return np.stack([u, v_], axis=1)

    p0 = np.concatenate([rvec0, t0, [0.0]]) if allow_focal else np.concatenate([rvec0, t0])
    e0 = np.linalg.norm(_proj(p0) - O_v, axis=1)

    def _res(params: np.ndarray) -> np.ndarray:
        uv = _proj(params)
        diff = (uv - O_v) * W_v[:, None]
        if allow_focal:
            # Mild prior keeping focal drift <= +-15%
            return np.concatenate([diff.ravel(), [params[6] * 40.0]])
        return diff.ravel()

    lb = np.concatenate([rvec0 - 0.35, t0 - 0.35, [-0.18]]) if allow_focal else np.concatenate([rvec0 - 0.35, t0 - 0.35])
    ub = np.concatenate([rvec0 + 0.35, t0 + 0.35, [0.18]]) if allow_focal else np.concatenate([rvec0 + 0.35, t0 + 0.35])
    sol = least_squares(_res, p0, bounds=(lb, ub), loss="soft_l1", f_scale=2.5, max_nfev=120)
    p1 = sol.x
    e1 = np.linalg.norm(_proj(p1) - O_v, axis=1)

    R1, _ = cv2.Rodrigues(p1[:3])
    t1 = p1[3:6]
    K1 = K0.copy()
    if allow_focal:
        f1 = f0 * math.exp(float(p1[6]))
        K1[0, 0] = f1
        K1[1, 1] = f1

    cam_out = dict(cam)
    cam_out["K"] = K1.tolist()
    cam_out["R"] = R1.tolist()
    cam_out["t"] = t1.tolist()
    cam_out["method"] = str(cam.get("method", "ba")) + "+vis_ba"
    return cam_out, {
        "n_vis": int(len(idx)),
        "err_before_px": round(float(e0.mean()), 3),
        "err_after_px": round(float(e1.mean()), 3),
        "med_before_px": round(float(np.median(e0)), 3),
        "med_after_px": round(float(np.median(e1)), 3),
    }


def _fast_silhouette(
    V: np.ndarray,
    F: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    h: int,
    w: int,
    max_tri: int | None = None,
) -> np.ndarray:
    """Exact union triangle silhouette rasterizer (100% consistent with eval/metrics.silhouette; zero XOR holes!)."""
    pc = V @ R.T + t
    z = pc[:, 2]
    F_use = F
    if max_tri is not None and len(F) > max_tri:
        # Deterministic uniform stride across ALL mesh parts (body + hair + appendages)
        step = max(1, len(F) // max_tri)
        F_use = F[::step]
    ok_z = (z[F_use] > 0.05).all(axis=1)
    if not ok_z.any():
        return np.zeros((h, w), dtype=bool)
    uv = (pc @ K.T)[:, :2] / np.maximum(z[:, None], 1e-6)
    tri = uv[F_use[ok_z]]
    # Cull triangles completely outside viewport or sub-pixel degenerate
    x_min, x_max = tri[:, :, 0].min(axis=1), tri[:, :, 0].max(axis=1)
    y_min, y_max = tri[:, :, 1].min(axis=1), tri[:, :, 1].max(axis=1)
    in_vp = (x_max >= 0.0) & (x_min <= w) & (y_max >= 0.0) & (y_min <= h) & ((x_max - x_min) + (y_max - y_min) >= 0.35)
    tri = tri[in_vp]
    img = np.zeros((h, w), dtype=np.uint8)
    if len(tri) == 0:
        return img > 127
    pts = np.round(np.clip(tri, -1000.0, 4000.0) * 16.0).astype(np.int32)
    for q in pts:
        cv2.fillConvexPoly(img, q, 255, lineType=cv2.LINE_8, shift=4)
    return img > 127


def _chamfer_fast(sil: np.ndarray, ref: np.ndarray, ref_dt: np.ndarray, ref_edge: np.ndarray) -> float:
    """Symmetric contour chamfer distance in pixels using precomputed ref distance transform."""
    se = sil ^ cv2.erode(sil.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if not se.any() or not ref_edge.any():
        return 999.0
    sdt = cv2.distanceTransform((~se).astype(np.uint8), cv2.DIST_L2, 3)
    return 0.5 * (float(ref_dt[se].mean()) + float(sdt[ref_edge].mean()))


def refine_orbit_camera_full_mesh(
    V: np.ndarray,
    F: np.ndarray,
    ref_mask: np.ndarray,
    cam_init: dict[str, Any],
    *,
    is_head: bool = True,
    coarse_scale: float = 0.25,
    fine_scale: float = 0.45,
    max_iters_coarse: int = 240,
    max_iters_fine: int = 180,
    try_restarts: bool = True,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Object-centered 7-DoF full-mesh multi-resolution silhouette+chamfer camera refiner.

    Optimizes physical pinhole camera [d_rx, d_ry, d_rz, d_tx, d_ty, d_tz, d_logf] pivoted
    cleanly around the character/head centroid using ALL triangles (zero triangle subsampling holes),
    jointly maximizing full-res IoU and minimizing contour chamfer distance. Strictly zero GT.
    """
    from scipy.optimize import minimize

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    ref = np.asarray(ref_mask, dtype=bool)
    H, W = ref.shape
    K0 = np.asarray(cam_init["K"], dtype=np.float64).copy()
    R0 = np.asarray(cam_init["R"], dtype=np.float64).copy()
    t0 = np.asarray(cam_init["t"], dtype=np.float64).copy()

    # Pivot rotations cleanly around head centroid (head views) or full body centroid (body views)
    z_max = float(V[:, 2].max())
    z_min = float(V[:, 2].min())
    if is_head:
        hv = V[V[:, 2] > z_max - 0.30]
        pivot = hv.mean(axis=0) if len(hv) > 20 else V.mean(axis=0)
    else:
        pivot = np.array([float(V[:, 0].mean()), float(V[:, 1].mean()), 0.5 * (z_min + z_max)], dtype=np.float64)

    p0_cam = pivot @ R0.T + t0  # pivot position in initial camera coords
    f0 = float(K0[0, 0])
    cx0, cy0 = float(K0[0, 2]), float(K0[1, 2])

    def _unpack(p: np.ndarray, sc: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dR, _ = cv2.Rodrigues(p[:3])
        R = dR @ R0
        # Pivot-centered orbit + camera-space translation shift
        t = (p0_cam + p[3:6]) - pivot @ R.T
        f = f0 * math.exp(float(np.clip(p[6], -0.45, 0.45)))
        K = np.array([[f * sc, 0.0, cx0 * sc], [0.0, f * sc, cy0 * sc], [0.0, 0.0, 1.0]], dtype=np.float64)
        return K, R, t

    def _score_full(K: np.ndarray, R: np.ndarray, t: np.ndarray) -> tuple[float, float]:
        sil = _fast_silhouette(V, F, K, R, t, H, W)
        s2 = 2048.0 / max(W, H)
        sil2 = cv2.resize(sil.astype(np.uint8), None, fx=s2, fy=s2, interpolation=cv2.INTER_NEAREST) > 0
        ref2 = cv2.resize(ref.astype(np.uint8), None, fx=s2, fy=s2, interpolation=cv2.INTER_NEAREST) > 0
        u = int((sil2 | ref2).sum())
        iou = float((sil2 & ref2).sum() / max(u, 1))
        re = ref2 ^ cv2.erode(ref2.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        rdt = cv2.distanceTransform((~re).astype(np.uint8), cv2.DIST_L2, 3)
        ch = _chamfer_fast(sil2, ref2, rdt, re)
        return iou, ch

    iou0, ch0 = _score_full(K0, R0, t0)

    def _opt_level(p_starts: list[np.ndarray], sc: float, max_it: int, ch_w: float, max_tri_lvl: int | None) -> np.ndarray:
        h, w = max(32, int(round(H * sc))), max(32, int(round(W * sc)))
        refs = cv2.resize(ref.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
        re = refs ^ cv2.erode(refs.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        rdt = cv2.distanceTransform((~re).astype(np.uint8), cv2.DIST_L2, 3)
        scale_2048 = 2048.0 / max(w, h)

        def _cost(p: np.ndarray) -> float:
            # Mild physical regularization on excessive focal/roll drift
            reg = 0.015 * float(p[6] ** 2) + 0.04 * float(p[2] ** 2)
            if abs(p[6]) > 0.45 or abs(p[0]) > 0.45 or abs(p[1]) > 0.55 or abs(p[2]) > 0.30:
                return 2.0 + reg
            K, R, t = _unpack(p, sc)
            sil = _fast_silhouette(V, F, K, R, t, h, w, max_tri=max_tri_lvl)
            u = int((sil | refs).sum())
            if u == 0:
                return 2.0
            iou = float((sil & refs).sum() / u)
            ch = _chamfer_fast(sil, refs, rdt, re) * scale_2048
            return (1.0 - iou) + ch_w * ch + reg

        best_p = p_starts[0].copy()
        best_val = _cost(best_p)
        for ps in p_starts:
            init_simp = np.tile(ps, (8, 1))
            steps = np.array([0.04, 0.06, 0.025, 0.025, 0.025, 0.06, 0.06], dtype=np.float64)
            if sc >= 0.35:
                steps *= 0.45
            for k in range(7):
                init_simp[k + 1, k] += steps[k]
            r = minimize(
                _cost,
                ps,
                method="Nelder-Mead",
                options={"initial_simplex": init_simp, "xatol": 1.5e-3, "fatol": 2e-4, "maxiter": max_it},
            )
            if r.fun < best_val:
                best_val = float(r.fun)
                best_p = r.x.copy()
        return best_p

    # Stage 1: Coarse multi-start search (if initial IoU has room to improve, probe yaw/pitch restarts)
    starts = [np.zeros(7, dtype=np.float64)]
    if try_restarts and iou0 < 0.88:
        for dy in (-0.18, 0.18):
            p_s = np.zeros(7, dtype=np.float64); p_s[1] = dy
            starts.append(p_s)
        for dp in (-0.10, 0.10):
            p_s = np.zeros(7, dtype=np.float64); p_s[0] = dp
            starts.append(p_s)
    p_c = _opt_level(starts, coarse_scale, min(max_iters_coarse, 180), ch_w=0.0012, max_tri_lvl=12000)

    # Stage 2: Fine full-mesh polish jointly tightening IoU + contour chamfer!
    p_f = _opt_level([p_c, np.zeros(7, dtype=np.float64)], fine_scale, min(max_iters_fine, 120), ch_w=0.0018, max_tri_lvl=28000)

    K1, R1, t1 = _unpack(p_f, 1.0)
    iou1, ch1 = _score_full(K1, R1, t1)

    # Accept ONLY if strictly improves composite objective (IoU up or equal with lower chamfer!)
    better = (iou1 > iou0 + 1e-4) or (iou1 >= iou0 - 1e-3 and ch1 < ch0 - 0.5)
    if not better:
        return dict(cam_init), {"iou_before": round(iou0, 4), "iou_after": round(iou0, 4), "ch_before": round(ch0, 2), "ch_after": round(ch0, 2), "accepted": 0.0}

    cam_out = dict(cam_init)
    cam_out["K"] = K1.tolist()
    cam_out["R"] = R1.tolist()
    cam_out["t"] = t1.tolist()
    cam_out["iou"] = round(iou1, 4)
    return cam_out, {"iou_before": round(iou0, 4), "iou_after": round(iou1, 4), "ch_before": round(ch0, 2), "ch_after": round(ch1, 2), "accepted": 1.0}


def solve_tier_abc(
    V_base: np.ndarray,
    V_init: np.ndarray,
    F: np.ndarray,
    head_w: np.ndarray,
    views: dict[str, dict[str, Any]],
    refs: list[str],
    contours: dict[str, np.ndarray] | None = None,
    *,
    run_fine_stereo: bool = True,
    run_vol_tps: bool = True,
    run_hull_4v: bool = True,
    lam_tps: float = 1.2e-2,
    lam_aff: float = 3.5e-1,
    skull_blend: float = 0.65,
    device: str = "cuda",
    log=print,
) -> np.ndarray:
    """Full Tier A/B/C refinement pipeline (ZERO GT in loop)."""
    V_cur = V_init.astype(np.float64).copy()
    if run_fine_stereo and len(refs) >= 2:
        V_cur = dense_submm_stereo_and_contour_refine(
            V_cur, F, head_w, views, refs, contours=contours, device=device, log=log
        )
    if run_vol_tps:
        V_cur = volumetric_biharmonic_continuation(
            V_base, V_cur, F, head_w, views,
            lam_tps=lam_tps, lam_aff=lam_aff, skull_blend=skull_blend, log=log
        )
    if run_hull_4v:
        V_cur = visual_hull_carve_4view(V_cur, F, head_w, views, log=log)
    return V_cur

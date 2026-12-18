"""Parametric photo-to-body regressor with joint camera refinement and auto-re-rigging.

Clean-room CPU optimization over parametric CC0 body morphs + per-view focal scale and
camera distance (`delta_z`) against multi-view body silhouettes (continuous edge-sliced
width-at-height envelopes + vertical extent) and optional 2D pose keypoints. Automatically
recomputes the skeleton via `joint_from_vert.recompute_rig_from_mesh` when a regressor is supplied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy.optimize import least_squares

from moppet.base.morph_bank import MorphBank
from moppet.rig.joint_from_vert import (
    JointRegressor,
    JointSpec,
    UpdatedRig,
    recompute_rig_from_mesh,
)
from moppet.rig.rust_ops import eval_sparse_joint_regressor, project_points_pinhole


@dataclass
class BodyRegressorConfig:
    """Hyperparameters controlling `solve_parametric_body()`."""

    max_iters: int = 30
    optimize_focal: bool = True
    optimize_distance: bool = True
    reg_lambda: float = 0.05
    keypoint_weight: float = 1.0
    silhouette_weight: float = 1.5
    n_height_slices: int = 36
    max_focal_scale_delta: float = 0.25
    max_distance_delta_m: float = 1.0


@dataclass
class BodyViewObservation:
    """Calibrated multi-view body silhouette and optional 2D pose keypoint observation."""

    view_name: str
    silhouette_mask: np.ndarray  # (H, W) bool or uint8 > 0
    K: np.ndarray  # (3, 3)
    R: np.ndarray  # (3, 3) world -> cam
    t: np.ndarray  # (3,) world -> cam
    pose_keypoints_2d: np.ndarray | None = None  # (K_kp, 2)
    pose_conf: np.ndarray | None = None  # (K_kp,)
    pose_joint_indices: np.ndarray | None = None  # optional (K_kp,) indices into joint_regressor

    def __post_init__(self) -> None:
        m = np.asarray(self.silhouette_mask)
        if m.ndim == 3:
            m = m[..., 0]
        self.silhouette_mask = (m > 0)
        self.K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3)
        if self.pose_keypoints_2d is not None:
            self.pose_keypoints_2d = np.asarray(self.pose_keypoints_2d, dtype=np.float64).reshape(-1, 2)
        if self.pose_conf is not None:
            self.pose_conf = np.asarray(self.pose_conf, dtype=np.float64).ravel()
        if self.pose_joint_indices is not None:
            self.pose_joint_indices = np.asarray(self.pose_joint_indices, dtype=np.int64).ravel()


@dataclass
class BodyFitResult:
    """Output of `solve_parametric_body()`."""

    verts: np.ndarray  # (V, 3) float32
    morph_weights: dict[str, float]
    updated_cameras: dict[str, dict[str, Any]]
    iou_before: float
    iou_after: float
    updated_rig: UpdatedRig | None = None
    per_view_iou_before: dict[str, float] = field(default_factory=dict)
    per_view_iou_after: dict[str, float] = field(default_factory=dict)


def rasterize_silhouette_mask(
    verts: np.ndarray,
    faces: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    height: int,
    width: int,
    *,
    force_numpy: bool = False,
) -> np.ndarray:
    """Rasterize a closed binary silhouette `(height, width)` bool mask via `project_points_pinhole`."""
    uv, depth = project_points_pinhole(verts, K, R, t, force_numpy=force_numpy)
    f = np.asarray(faces, dtype=np.int64)
    ok = (depth[f[:, 0]] > 0.05) & (depth[f[:, 1]] > 0.05) & (depth[f[:, 2]] > 0.05)
    img = np.zeros((int(height), int(width)), dtype=np.uint8)
    if np.any(ok):
        tris = np.round(uv[f[ok]] * 16.0).astype(np.int32)
        for tri in tris:
            cv2.fillConvexPoly(img, tri, 255, lineType=cv2.LINE_8, shift=4)
    return img > 127


def _mask_iou(pred: np.ndarray, ref: np.ndarray) -> float:
    inter = int(np.logical_and(pred, ref).sum())
    union = int(np.logical_or(pred, ref).sum())
    return float(inter / union) if union > 0 else 0.0


def _extract_unique_edges(faces: np.ndarray) -> np.ndarray:
    f = np.asarray(faces, dtype=np.int64)
    e01 = f[:, [0, 1]]
    e12 = f[:, [1, 2]]
    e20 = f[:, [2, 0]]
    edges = np.vstack([e01, e12, e20])
    edges = np.sort(edges, axis=1)
    # Deduplicate fast via 64-bit packed edge keys
    keys = (edges[:, 0].astype(np.int64) << 32) | edges[:, 1].astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    return edges[uniq_idx]


def _extract_ref_silhouette_slices(
    ref_mask: np.ndarray,
    n_slices: int,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(y_min, y_max, slice_ys, x_left_ref, x_right_ref)` from a binary body silhouette."""
    ys, xs = np.nonzero(ref_mask)
    if len(ys) < 16:
        raise ValueError("Reference silhouette mask has fewer than 16 foreground pixels")
    y_min = float(ys.min())
    y_max = float(ys.max())
    # Sample interior rows strictly within [y_min + 2%, y_max - 2%] so edges are well-defined
    span = max(y_max - y_min, 4.0)
    raw_ys = np.linspace(y_min + 0.02 * span, y_max - 0.02 * span, max(int(n_slices), 6))
    valid_ys: list[float] = []
    xl: list[float] = []
    xr: list[float] = []
    H = ref_mask.shape[0]
    for yf in raw_ys:
        yi = int(np.clip(round(float(yf)), 0, H - 1))
        cols = np.nonzero(ref_mask[yi])[0]
        if len(cols) >= 2:
            valid_ys.append(float(yi))
            xl.append(float(cols[0]))
            xr.append(float(cols[-1]))
    return (
        y_min,
        y_max,
        np.asarray(valid_ys, dtype=np.float64),
        np.asarray(xl, dtype=np.float64),
        np.asarray(xr, dtype=np.float64),
    )


def _eval_mesh_slice_envelope(
    uv: np.ndarray,
    depth: np.ndarray,
    edges: np.ndarray,
    slice_ys: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute sub-pixel continuous `(y_min, y_max, x_left, x_right)` of a projected mesh at `slice_ys`."""
    uv64 = uv.astype(np.float64, copy=False)
    valid_v = depth > 0.05
    if not np.any(valid_v):
        n_s = len(slice_ys)
        return 0.0, 0.0, np.zeros(n_s, dtype=np.float64), np.zeros(n_s, dtype=np.float64)

    y_min = float(uv64[valid_v, 1].min())
    y_max = float(uv64[valid_v, 1].max())

    # Intersect all in-front edges with horizontal scanlines `slice_ys`
    e_ok = valid_v[edges[:, 0]] & valid_v[edges[:, 1]]
    e_sub = edges[e_ok]
    p0 = uv64[e_sub[:, 0]]  # (E, 2)
    p1 = uv64[e_sub[:, 1]]  # (E, 2)
    y0 = p0[:, 1]
    y1 = p1[:, 1]
    ymin_e = np.minimum(y0, y1)
    ymax_e = np.maximum(y0, y1)
    dy_e = y1 - y0
    dx_e = p1[:, 0] - p0[:, 0]

    n_s = len(slice_ys)
    x_left = np.empty((n_s,), dtype=np.float64)
    x_right = np.empty((n_s,), dtype=np.float64)
    x_mid_fallback = float(np.median(uv64[valid_v, 0]))

    for s_i, ys in enumerate(slice_ys):
        hits = (ymin_e <= ys) & (ymax_e >= ys)
        if np.any(hits):
            dy_h = dy_e[hits]
            # Handle horizontal edges cleanly by taking both endpoints
            non_horz = np.abs(dy_h) > 1e-6
            xs_parts: list[np.ndarray] = []
            if np.any(non_horz):
                t = (ys - y0[hits][non_horz]) / dy_h[non_horz]
                xs_parts.append(p0[hits, 0][non_horz] + t * dx_e[hits][non_horz])
            if np.any(~non_horz):
                xs_parts.append(p0[hits, 0][~non_horz])
                xs_parts.append(p1[hits, 0][~non_horz])
            xs_all = np.concatenate(xs_parts)
            x_left[s_i] = float(xs_all.min())
            x_right[s_i] = float(xs_all.max())
        else:
            # Smooth fallback to nearest vertical vertices when a slice falls outside projected figure
            nearest = np.argsort(np.abs(uv64[valid_v, 1] - ys))[: min(8, int(valid_v.sum()))]
            xn = uv64[valid_v, 0][nearest]
            x_left[s_i] = float(xn.min()) if len(xn) else x_mid_fallback
            x_right[s_i] = float(xn.max()) if len(xn) else x_mid_fallback

    return y_min, y_max, x_left, x_right


def _prepare_morph_basis(
    base_verts: np.ndarray,
    body_morph_deltas: Mapping[str, np.ndarray] | MorphBank,
    morph_bounds: Mapping[str, tuple[float, float]] | None,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Normalize morph inputs into `(names, basis [M, V, 3], lo [M], hi [M])`."""
    n_v = len(base_verts)
    names: list[str] = []
    deltas: list[np.ndarray] = []
    lo_list: list[float] = []
    hi_list: list[float] = []
    bnds = morph_bounds or {}

    if isinstance(body_morph_deltas, MorphBank):
        for name in body_morph_deltas.names():
            entry = body_morph_deltas[name]
            d = body_morph_deltas.get_dense_delta(name, vertex_count=n_v).astype(np.float64)
            names.append(name)
            deltas.append(d)
            lo, hi = bnds.get(name, (entry.min_val, entry.max_val))
            lo_list.append(float(lo))
            hi_list.append(float(hi))
    else:
        for name in sorted(body_morph_deltas.keys()):
            d = np.asarray(body_morph_deltas[name], dtype=np.float64)
            if d.shape != (n_v, 3):
                raise ValueError(f"Body morph '{name}' has shape {d.shape}, expected {(n_v, 3)}")
            names.append(str(name))
            deltas.append(d)
            lo, hi = bnds.get(name, (-1.5, 1.5))
            lo_list.append(float(lo))
            hi_list.append(float(hi))

    if not names:
        return [], np.zeros((0, n_v, 3), dtype=np.float64), np.zeros(0), np.zeros(0)
    return (
        names,
        np.stack(deltas, axis=0),
        np.asarray(lo_list, dtype=np.float64),
        np.asarray(hi_list, dtype=np.float64),
    )


def solve_parametric_body(
    base_verts: np.ndarray,
    faces: np.ndarray,
    body_morph_deltas: Mapping[str, np.ndarray] | MorphBank,
    views: Sequence[BodyViewObservation],
    *,
    joint_regressor: JointRegressor | None = None,
    rest_joints: Sequence[JointSpec] | None = None,
    morph_bounds: Mapping[str, tuple[float, float]] | None = None,
    config: BodyRegressorConfig | None = None,
    force_numpy: bool = False,
) -> BodyFitResult:
    """Jointly optimize parametric CC0 body morphs + per-view camera focal/distance against silhouettes.

    Args:
        base_verts: `(V, 3)` neutral body mesh vertices (Z-up meters).
        faces: `(F, 3)` triangle indices.
        body_morph_deltas: Dict `{morph_name: (V, 3) delta}` or a `MorphBank`.
        views: List of `BodyViewObservation` (front, profile, 3/4, etc.).
        joint_regressor: Optional `JointRegressor` (used for 2D pose keypoint supervision and auto-re-rigging).
        rest_joints: Optional `Sequence[JointSpec]`; when paired with `joint_regressor`, automatically
            computes `UpdatedRig` on the solved body mesh.
        morph_bounds: Optional `{morph_name: (min_w, max_w)}`.
        config: Optional `BodyRegressorConfig`.
        force_numpy: Force pure-NumPy fallback inside `rust_ops` calls.

    Returns:
        `BodyFitResult` with solved vertices, morph weights, refined cameras, silhouette IoUs, and `updated_rig`.
    """
    cfg = config or BodyRegressorConfig()
    v0 = np.asarray(base_verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if v0.ndim != 2 or v0.shape[1] != 3:
        raise ValueError(f"base_verts must have shape (V, 3), got {v0.shape}")
    if f_arr.ndim != 2 or f_arr.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {f_arr.shape}")
    if not views:
        raise ValueError("views sequence must be non-empty")

    morph_names, morph_basis, m_lo, m_hi = _prepare_morph_basis(v0, body_morph_deltas, morph_bounds)
    n_m = len(morph_names)
    edges = _extract_unique_edges(f_arr)

    # Precompute reference silhouette slices and initial IoU for each view
    view_slices: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, float]] = []
    per_view_iou_before: dict[str, float] = {}
    for vw in views:
        H, W = vw.silhouette_mask.shape
        y_min_r, y_max_r, sy, xl_r, xr_r = _extract_ref_silhouette_slices(
            vw.silhouette_mask, cfg.n_height_slices
        )
        fig_h = max(y_max_r - y_min_r, 8.0)
        view_slices.append((y_min_r, y_max_r, sy, xl_r, xr_r, fig_h))

        sil0 = rasterize_silhouette_mask(v0, f_arr, vw.K, vw.R, vw.t, H, W, force_numpy=force_numpy)
        per_view_iou_before[vw.view_name] = _mask_iou(sil0, vw.silhouette_mask)

    iou_before = float(np.mean(list(per_view_iou_before.values())))

    # Assemble bounded parameter vector: [morph_weights..., (log_focal_v, delta_z_v) per view]
    x0_parts: list[float] = [0.0] * n_m
    lb_parts: list[float] = m_lo.tolist()
    ub_parts: list[float] = m_hi.tolist()

    # Track per-view parameter offsets
    cam_param_offsets: list[tuple[int | None, int | None]] = []
    f_lo = math.log(max(1.0 - float(cfg.max_focal_scale_delta), 0.25))
    f_hi = math.log(1.0 + float(cfg.max_focal_scale_delta))
    dz_lim = max(float(cfg.max_distance_delta_m), 0.01)

    for _vw in views:
        f_idx: int | None = None
        dz_idx: int | None = None
        if cfg.optimize_focal:
            f_idx = len(x0_parts)
            x0_parts.append(0.0)
            lb_parts.append(f_lo)
            ub_parts.append(f_hi)
        if cfg.optimize_distance:
            dz_idx = len(x0_parts)
            x0_parts.append(0.0)
            lb_parts.append(-dz_lim)
            ub_parts.append(dz_lim)
        cam_param_offsets.append((f_idx, dz_idx))

    x0 = np.asarray(x0_parts, dtype=np.float64)
    lb = np.asarray(lb_parts, dtype=np.float64)
    ub = np.asarray(ub_parts, dtype=np.float64)
    # Clamp initial 0.0 inside bounds if a morph's bounds are e.g. [0.2, 1.0]
    x0 = np.clip(x0, lb, ub)

    def _unpack_verts(x: np.ndarray) -> np.ndarray:
        if n_m == 0:
            return v0
        return v0 + np.tensordot(x[:n_m], morph_basis, axes=([0], [0]))

    def _unpack_cam(x: np.ndarray, vi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        vw = views[vi]
        f_idx, dz_idx = cam_param_offsets[vi]
        f_scale = math.exp(float(x[f_idx])) if f_idx is not None else 1.0
        dz = float(x[dz_idx]) if dz_idx is not None else 0.0
        K_new = vw.K.copy()
        K_new[0, 0] *= f_scale
        K_new[1, 1] *= f_scale
        t_new = vw.t.copy()
        t_new[2] += dz
        return K_new, vw.R, t_new, f_scale, dz

    w_sil = math.sqrt(max(float(cfg.silhouette_weight), 0.0))
    w_kp = math.sqrt(max(float(cfg.keypoint_weight), 0.0))
    w_reg = math.sqrt(max(float(cfg.reg_lambda), 0.0))

    def _residuals(x: np.ndarray) -> np.ndarray:
        V = _unpack_verts(x)
        res_parts: list[np.ndarray] = []

        # Evaluate joints once if any view has 2D pose keypoints and joint_regressor is provided
        joints_3d: np.ndarray | None = None
        if joint_regressor is not None and any(vw.pose_keypoints_2d is not None for vw in views):
            joints_3d = eval_sparse_joint_regressor(
                joint_regressor.row_ptr,
                joint_regressor.col_idx,
                joint_regressor.weights,
                V.astype(np.float32),
                offsets=joint_regressor.offsets,
                force_numpy=force_numpy,
            ).astype(np.float64)

        for vi, vw in enumerate(views):
            K_c, R_c, t_c, f_scale, _dz = _unpack_cam(x, vi)
            y_min_r, y_max_r, sy, xl_r, xr_r, fig_h = view_slices[vi]
            uv, depth = project_points_pinhole(V, K_c, R_c, t_c, force_numpy=force_numpy)
            y_min_p, y_max_p, xl_p, xr_p = _eval_mesh_slice_envelope(uv, depth, edges, sy)

            inv_h = 1.0 / fig_h
            # Weight vertical bounds strongly to nail height + distance/focal cleanly
            v_scale = w_sil * 2.0 * inv_h
            s_scale = w_sil * (inv_h / math.sqrt(max(len(sy), 1)))
            res_parts.append(np.array([(y_min_p - y_min_r) * v_scale, (y_max_p - y_max_r) * v_scale], dtype=np.float64))
            res_parts.append((xl_p - xl_r) * s_scale)
            res_parts.append((xr_p - xr_r) * s_scale)

            # Optional 2D pose keypoint supervision
            if vw.pose_keypoints_2d is not None and joints_3d is not None and w_kp > 0.0:
                kp = vw.pose_keypoints_2d
                if vw.pose_joint_indices is not None:
                    j_idx = vw.pose_joint_indices
                else:
                    j_idx = np.arange(min(len(kp), len(joints_3d)), dtype=np.int64)
                k_use = min(len(kp), len(j_idx))
                if k_use > 0:
                    j_uv, j_d = project_points_pinhole(joints_3d[j_idx[:k_use]], K_c, R_c, t_c, force_numpy=force_numpy)
                    conf = (
                        np.clip(vw.pose_conf[:k_use], 0.0, 1.0)
                        if vw.pose_conf is not None
                        else np.ones(k_use, dtype=np.float64)
                    )
                    conf = np.where(j_d > 0.05, conf, 0.0)
                    kp_err = (j_uv.astype(np.float64) - kp[:k_use]) * (
                        (w_kp * inv_h / math.sqrt(max(k_use, 1))) * np.sqrt(conf)[:, None]
                    )
                    res_parts.append(kp_err.ravel())

            # Gentle focal-length prior breaks focal-vs-distance weak-perspective ambiguity cleanly
            if cfg.optimize_focal:
                res_parts.append(np.array([0.04 * math.log(max(f_scale, 1e-4))], dtype=np.float64))

        # Light morph weight regularization (scaled to fractional silhouette units so observed morphs aren't damped)
        if n_m > 0 and w_reg > 0.0:
            res_parts.append((0.02 * w_reg / math.sqrt(n_m)) * x[:n_m])

        return np.concatenate(res_parts)

    def _jacobian(x: np.ndarray) -> np.ndarray:
        """Bound-aware finite-difference Jacobian with step h=2e-3 (safe for float32 projection)."""
        r0 = _residuals(x)
        n_res = len(r0)
        n_p = len(x)
        J = np.empty((n_res, n_p), dtype=np.float64)
        h_base = 2e-3
        for j in range(n_p):
            step = min(h_base, 0.25 * max(ub[j] - lb[j], 1e-6))
            if x[j] + step <= ub[j]:
                xp = x.copy()
                xp[j] += step
                J[:, j] = (_residuals(xp) - r0) / step
            else:
                xm = x.copy()
                xm[j] -= step
                J[:, j] = (r0 - _residuals(xm)) / step
        return J

    if len(x0) > 0:
        max_nfev = max(int(cfg.max_iters) * (len(x0) + 1), 60)
        opt = least_squares(
            _residuals,
            x0,
            jac=_jacobian,
            bounds=(lb, ub),
            method="trf",
            xtol=1e-4,
            ftol=1e-4,
            gtol=1e-4,
            max_nfev=max_nfev,
        )
        x_sol = np.clip(opt.x, lb, ub)
    else:
        x_sol = x0

    v_sol = _unpack_verts(x_sol)
    updated_cameras: dict[str, dict[str, Any]] = {}
    per_view_iou_after: dict[str, float] = {}
    for vi, vw in enumerate(views):
        K_c, R_c, t_c, f_scale, dz = _unpack_cam(x_sol, vi)
        H, W = vw.silhouette_mask.shape
        sil_after = rasterize_silhouette_mask(v_sol, f_arr, K_c, R_c, t_c, H, W, force_numpy=force_numpy)
        per_view_iou_after[vw.view_name] = _mask_iou(sil_after, vw.silhouette_mask)
        updated_cameras[vw.view_name] = {
            "K": K_c,
            "R": R_c,
            "t": t_c,
            "focal_scale": float(f_scale),
            "delta_z": float(dz),
        }

    iou_after = float(np.mean(list(per_view_iou_after.values())))
    morph_weights = {name: float(val) for name, val in zip(morph_names, x_sol[:n_m])}

    # Keep initial solution only if optimization degraded silhouette IoU noticeably
    if iou_after < iou_before - 1e-3:
        v_sol = v0.copy()
        morph_weights = {name: 0.0 for name in morph_names}
        updated_cameras = {
            vw.view_name: {"K": vw.K.copy(), "R": vw.R.copy(), "t": vw.t.copy(), "focal_scale": 1.0, "delta_z": 0.0}
            for vw in views
        }
        per_view_iou_after = dict(per_view_iou_before)
        iou_after = iou_before

    updated_rig: UpdatedRig | None = None
    if joint_regressor is not None and rest_joints is not None:
        updated_rig = recompute_rig_from_mesh(
            v_sol.astype(np.float32),
            joint_regressor,
            rest_joints,
            force_numpy=force_numpy,
        )

    return BodyFitResult(
        verts=v_sol.astype(np.float32),
        morph_weights=morph_weights,
        updated_cameras=updated_cameras,
        iou_before=iou_before,
        iou_after=iou_after,
        updated_rig=updated_rig,
        per_view_iou_before=per_view_iou_before,
        per_view_iou_after=per_view_iou_after,
    )

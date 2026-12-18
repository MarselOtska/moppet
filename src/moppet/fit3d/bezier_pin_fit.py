"""Stage-2 interactive Bezier contour pinning & fast localized UV texture reprojection.

Clean-room architectural equivalent of Stage-2 contour-pin refinement: accepts sparse 2D
Bezier contours pinned onto calibrated reference views, solves ridge-regularized morph weights
(when a `MorphBank` is supplied) followed by multi-core Wendland-C2 RBF residual polishing
with optional sagittal symmetry and strict manifold quality checks, plus localized UV patch
reprojection so edits update textures in seconds without rebuilding from scratch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from moppet.base.morph_bank import MorphBank
from moppet.rig.rust_ops import (
    mesh_edge_quality,
    project_points_pinhole,
    rbf_bezier_displace,
)


@dataclass
class BezierContourPin:
    """2D Bezier contour pin binding a subset of mesh vertices to a reference-view curve."""

    view_name: str
    feature_id: str
    control_pts_px: np.ndarray  # (K, 2) pixel control points (K >= 2)
    mesh_vert_indices: Sequence[int] | np.ndarray
    weight: float = 1.0
    support_radius_m: float = 0.025
    symmetric: bool = False

    def __post_init__(self) -> None:
        self.control_pts_px = np.asarray(self.control_pts_px, dtype=np.float64).reshape(-1, 2)
        if len(self.control_pts_px) < 2:
            raise ValueError(f"BezierContourPin '{self.feature_id}' requires >= 2 control points")
        self.mesh_vert_indices = np.asarray(list(self.mesh_vert_indices), dtype=np.int64).ravel()
        if len(self.mesh_vert_indices) == 0:
            raise ValueError(f"BezierContourPin '{self.feature_id}' requires >= 1 mesh vertex index")
        self.weight = float(self.weight)
        self.support_radius_m = max(float(self.support_radius_m), 1e-4)


@dataclass
class BezierFitResult:
    """Output of `solve_bezier_pin_deformation()`."""

    deformed_verts: np.ndarray  # (V, 3) float32
    morph_weights: dict[str, float]
    rms_px_before: float
    rms_px_after: float
    quality_report: dict[str, float | int]
    per_pin_rms_before: dict[str, float] = field(default_factory=dict)
    per_pin_rms_after: dict[str, float] = field(default_factory=dict)


def _eval_cubic_segment(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, ts: np.ndarray) -> np.ndarray:
    u = 1.0 - ts
    return (
        (u ** 3)[:, None] * p0
        + (3.0 * (u ** 2) * ts)[:, None] * p1
        + (3.0 * u * (ts ** 2))[:, None] * p2
        + (ts ** 3)[:, None] * p3
    )


def sample_cubic_bezier(control_pts: np.ndarray | Sequence[Sequence[float]], n_samples: int = 16) -> np.ndarray:
    """Sample a 2-pt line, 3-pt quadratic, 4-pt cubic, or piecewise multi-segment cubic Bezier curve.

    Args:
        control_pts: `(K, 2)` control points (`K >= 2`). When `(K - 1) % 3 == 0` (`K = 4, 7, 10, ...`),
            evaluated as exact chained cubic Bezier segments `[3s : 3s + 4]`. For other `K > 4`,
            evaluated as a smooth Catmull-Rom-to-cubic-Bezier spline passing through all control points.
        n_samples: Total number of output samples (`>= 2`), including exact start and end points.

    Returns:
        `(n_samples, 2)` float32 sampled contour points.
    """
    pts = np.asarray(control_pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
        raise ValueError(f"control_pts must have shape (K, 2) with K >= 2, got {pts.shape}")
    n_out = max(2, int(n_samples))
    k = len(pts)

    if k == 2:
        t = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
        out = (1.0 - t)[:, None] * pts[0] + t[:, None] * pts[1]
        return out.astype(np.float32)

    if k == 3:
        t = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
        u = 1.0 - t
        out = (u ** 2)[:, None] * pts[0] + (2.0 * u * t)[:, None] * pts[1] + (t ** 2)[:, None] * pts[2]
        return out.astype(np.float32)

    if k == 4:
        t = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
        return _eval_cubic_segment(pts[0], pts[1], pts[2], pts[3], t).astype(np.float32)

    # Piecewise cubic Bezier spline
    segments: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    if (k - 1) % 3 == 0:
        n_seg = (k - 1) // 3
        for s in range(n_seg):
            i = 3 * s
            segments.append((pts[i], pts[i + 1], pts[i + 2], pts[i + 3]))
    else:
        # Smooth Catmull-Rom conversion to cubic Bezier segments interpolating all control points
        for i in range(k - 1):
            p_prev = pts[max(0, i - 1)]
            p0 = pts[i]
            p3 = pts[i + 1]
            p_next = pts[min(k - 1, i + 2)]
            c1 = p0 + (p3 - p_prev) / 6.0
            c2 = p3 - (p_next - p0) / 6.0
            segments.append((p0, c1, c2, p3))

    # Sample densely and resample at uniform arc-length parameters for clean spacing
    dense_parts: list[np.ndarray] = []
    per_seg = max(16, (n_out * 4) // max(len(segments), 1))
    for s_idx, (p0, p1, p2, p3) in enumerate(segments):
        ts = np.linspace(0.0, 1.0, per_seg, endpoint=(s_idx == len(segments) - 1), dtype=np.float64)
        dense_parts.append(_eval_cubic_segment(p0, p1, p2, p3, ts))
    dense = np.concatenate(dense_parts, axis=0)

    seg_lens = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len < 1e-9:
        return np.repeat(pts[:1], n_out, axis=0).astype(np.float32)

    target_s = np.linspace(0.0, total_len, n_out, dtype=np.float64)
    ox = np.interp(target_s, cum, dense[:, 0])
    oy = np.interp(target_s, cum, dense[:, 1])
    return np.stack([ox, oy], axis=-1).astype(np.float32)


def _closest_points_on_polyline(query_pts: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Compute exact closest point on piecewise-linear `polyline (S, 2)` for each `query_pts (M, 2)`."""
    q = np.asarray(query_pts, dtype=np.float64)  # (M, 2)
    a = np.asarray(polyline[:-1], dtype=np.float64)  # (S-1, 2)
    b = np.asarray(polyline[1:], dtype=np.float64)  # (S-1, 2)
    ab = b - a  # (S-1, 2)
    ab2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)  # (S-1,)

    # Broadcast (M, S-1, 2)
    aq = q[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(aq * ab[None, :, :], axis=-1) / ab2[None, :], 0.0, 1.0)  # (M, S-1)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]  # (M, S-1, 2)
    d2 = np.sum((proj - q[:, None, :]) ** 2, axis=-1)  # (M, S-1)
    best_seg = np.argmin(d2, axis=1)
    return proj[np.arange(len(q)), best_seg]


def _extract_cam_mats(cam: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = np.asarray(cam["K"], dtype=np.float64).reshape(3, 3)
    R = np.asarray(cam["R"], dtype=np.float64).reshape(3, 3)
    t = np.asarray(cam["t"], dtype=np.float64).reshape(3)
    return K, R, t


def _evaluate_pins_rms(
    verts: np.ndarray,
    pins: Sequence[BezierContourPin],
    cameras: Mapping[str, Mapping[str, Any]],
    sampled_curves: Sequence[np.ndarray],
    *,
    force_numpy: bool = False,
) -> tuple[float, dict[str, float]]:
    sq_errs: list[np.ndarray] = []
    per_pin: dict[str, float] = {}
    for pin, curve in zip(pins, sampled_curves):
        if pin.view_name not in cameras:
            continue
        K, R, t = _extract_cam_mats(cameras[pin.view_name])
        sub_v = verts[pin.mesh_vert_indices]
        uv, depth = project_points_pinhole(sub_v, K, R, t, force_numpy=force_numpy)
        valid = depth > 1e-4
        if not np.any(valid):
            continue
        uv_v = uv[valid].astype(np.float64)
        closest = _closest_points_on_polyline(uv_v, curve)
        d2 = np.sum((closest - uv_v) ** 2, axis=1)
        pin_key = f"{pin.view_name}:{pin.feature_id}"
        per_pin[pin_key] = float(np.sqrt(np.mean(d2)))
        sq_errs.append(d2)
    if not sq_errs:
        return 0.0, per_pin
    all_d2 = np.concatenate(sq_errs)
    return float(np.sqrt(np.mean(all_d2))), per_pin


def _solve_morph_bank_init(
    rest_verts: np.ndarray,
    pins: Sequence[BezierContourPin],
    cameras: Mapping[str, Mapping[str, Any]],
    sampled_curves: Sequence[np.ndarray],
    morph_bank: MorphBank,
    *,
    reg_lambda: float = 0.15,
    force_numpy: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Solve ridge-regularized morph weights from `morph_bank` against 2D Bezier pin residuals."""
    n_v = len(rest_verts)
    # Collect all pinned vertex indices and evaluate current 2D residuals + Jacobians
    all_pin_v = np.unique(np.concatenate([p.mesh_vert_indices for p in pins]))
    candidate_names: list[str] = []
    candidate_deltas: list[np.ndarray] = []
    for name in morph_bank.names():
        try:
            d = morph_bank.get_dense_delta(name, vertex_count=n_v)
        except Exception:
            continue
        if len(d) != n_v:
            continue
        # Only include morphs that actually move at least one pinned vertex meaningfully
        if float(np.max(np.abs(d[all_pin_v]))) > 1e-6:
            candidate_names.append(name)
            candidate_deltas.append(d.astype(np.float64))

    if not candidate_names:
        return rest_verts.copy(), {}

    n_m = len(candidate_names)
    rows_J: list[np.ndarray] = []
    rows_r: list[np.ndarray] = []

    for pin, curve in zip(pins, sampled_curves):
        if pin.view_name not in cameras:
            continue
        K, R, t = _extract_cam_mats(cameras[pin.view_name])
        v_idx = pin.mesh_vert_indices
        sub_v = rest_verts[v_idx].astype(np.float64)
        uv, depth = project_points_pinhole(sub_v, K, R, t, force_numpy=force_numpy)
        valid = depth > 1e-4
        if not np.any(valid):
            continue
        v_idx = v_idx[valid]
        sub_v = sub_v[valid]
        uv_v = uv[valid].astype(np.float64)
        closest = _closest_points_on_polyline(uv_v, curve)
        res = (closest - uv_v)  # (K_p, 2): desired +duv

        # Analytic pinhole derivative d(uv)/d(X_world) of shape (K_p, 2, 3)
        p_cam = sub_v @ R.T + t[None, :]
        proj = p_cam @ K.T
        pz = np.maximum(proj[:, 2:3], 1e-6)
        uv_p = proj[:, :2] / pz  # (K_p, 2)
        KR = K @ R  # (3, 3)
        J_xyz = np.empty((len(v_idx), 2, 3), dtype=np.float64)
        J_xyz[:, 0, :] = (KR[0][None, :] - uv_p[:, 0:1] * KR[2][None, :]) / pz
        J_xyz[:, 1, :] = (KR[1][None, :] - uv_p[:, 1:2] * KR[2][None, :]) / pz

        # Project morph deltas through J_xyz -> (2*K_p, n_m)
        w_sqrt = float(np.sqrt(max(pin.weight, 1e-6)))
        J_pin = np.empty((len(v_idx) * 2, n_m), dtype=np.float64)
        for m_i, d_m in enumerate(candidate_deltas):
            dm_sub = d_m[v_idx]  # (K_p, 3)
            duv_m = np.einsum("kab,kb->ka", J_xyz, dm_sub)  # (K_p, 2)
            J_pin[:, m_i] = duv_m.ravel() * w_sqrt

        rows_J.append(J_pin)
        rows_r.append(res.ravel() * w_sqrt)

    if not rows_J:
        return rest_verts.copy(), {}

    J = np.vstack(rows_J)
    r = np.concatenate(rows_r)
    G = J.T @ J
    scale = max(float(np.trace(G)) / max(n_m, 1), 1.0)
    lam = max(float(reg_lambda), 1e-4) * scale
    try:
        w_vec = np.linalg.solve(G + lam * np.eye(n_m, dtype=np.float64), J.T @ r)
    except np.linalg.LinAlgError:
        return rest_verts.copy(), {}

    raw_weights = {name: float(val) for name, val in zip(candidate_names, w_vec) if abs(val) > 1e-5}
    clamped = morph_bank.clamp_weights(raw_weights)
    if not clamped:
        return rest_verts.copy(), {}
    deformed = morph_bank.apply_morphs(rest_verts, clamped, clamp=True)
    return deformed, clamped


def solve_bezier_pin_deformation(
    verts: np.ndarray,
    faces: np.ndarray,
    pins: Sequence[BezierContourPin],
    cameras: Mapping[str, Mapping[str, Any]],
    *,
    stiffness_mask: np.ndarray | None = None,
    morph_bank: MorphBank | None = None,
    max_disp_m: float = 0.015,
    n_iters: int = 6,
    reg_lambda: float = 0.15,
    n_curve_samples: int = 48,
    force_numpy: bool = False,
) -> BezierFitResult:
    """Deform a 3D mesh to match 2D Bezier contour pins across one or more calibrated views.

    Pipeline:
      1. Optional ridge-regularized `morph_bank` pre-solve for anatomical movement.
      2. Iterative back-projected Wendland-C2 RBF residual deformation (`rust_ops.rbf_bezier_displace`)
         with optional X-mirror symmetry (`pin.symmetric=True`), total displacement clamp `max_disp_m`,
         and `stiffness_mask` protection (`0.0 = free`, `1.0 = frozen`, matching `moppet` convention).
      3. Strict manifold verification via `rust_ops.mesh_edge_quality` with automatic step backtracking
         if any degenerate or flipped triangle would be introduced.
    """
    rest_v = np.asarray(verts, dtype=np.float32)
    if rest_v.ndim != 2 or rest_v.shape[1] != 3:
        raise ValueError(f"verts must have shape (V, 3), got {rest_v.shape}")
    f_arr = np.asarray(faces, dtype=np.uint32)
    if f_arr.ndim != 2 or f_arr.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {f_arr.shape}")

    active_pins = [p for p in pins if p.view_name in cameras]
    sampled_curves = [sample_cubic_bezier(p.control_pts_px, n_samples=max(n_curve_samples, 24)) for p in active_pins]

    rms_before, per_pin_before = _evaluate_pins_rms(rest_v, active_pins, cameras, sampled_curves, force_numpy=force_numpy)
    if not active_pins:
        q_init = mesh_edge_quality(rest_v, rest_v, f_arr, force_numpy=force_numpy)
        return BezierFitResult(
            deformed_verts=rest_v.copy(),
            morph_weights={},
            rms_px_before=rms_before,
            rms_px_after=rms_before,
            quality_report=q_init,
            per_pin_rms_before=per_pin_before,
            per_pin_rms_after=dict(per_pin_before),
        )

    # Convert moppet stiffness_mask (0=free, 1=frozen) to Rust mobility multiplier (1=free, 0=frozen)
    mobility: np.ndarray | None = None
    if stiffness_mask is not None:
        sm = np.asarray(stiffness_mask, dtype=np.float32).ravel()
        if sm.size != len(rest_v):
            raise ValueError(f"stiffness_mask length ({sm.size}) != n_verts ({len(rest_v)})")
        mobility = np.clip(1.0 - sm, 0.0, 1.0).astype(np.float32)

    cur_v = rest_v.copy()
    morph_weights: dict[str, float] = {}
    best_rms = rms_before
    best_v = cur_v.copy()
    best_per_pin = dict(per_pin_before)

    # Stage 1: optional anatomical morph-bank pre-solve
    if morph_bank is not None and len(morph_bank) > 0:
        cand_m, cand_w = _solve_morph_bank_init(
            rest_v,
            active_pins,
            cameras,
            sampled_curves,
            morph_bank,
            reg_lambda=reg_lambda,
            force_numpy=force_numpy,
        )
        if cand_w:
            q_m = mesh_edge_quality(rest_v, cand_m, f_arr, force_numpy=force_numpy)
            rms_m, pp_m = _evaluate_pins_rms(cand_m, active_pins, cameras, sampled_curves, force_numpy=force_numpy)
            if q_m["degenerate_count"] == 0 and q_m["flipped_count"] == 0 and rms_m < best_rms:
                cur_v = cand_m.astype(np.float32)
                morph_weights = cand_w
                best_rms = rms_m
                best_v = cur_v.copy()
                best_per_pin = pp_m

    # Stage 2: iterative Wendland-C2 RBF residual polishing
    base_damping = 1.0 / (1.0 + max(float(reg_lambda), 0.0))
    max_d = max(float(max_disp_m), 0.0)

    for _it in range(max(int(n_iters), 0)):
        anc_list: list[np.ndarray] = []
        dlt_list: list[np.ndarray] = []
        rad_list: list[np.ndarray] = []

        for pin, curve in zip(active_pins, sampled_curves):
            K, R, t = _extract_cam_mats(cameras[pin.view_name])
            K_inv = np.linalg.inv(K)
            v_idx = pin.mesh_vert_indices
            sub_v = cur_v[v_idx].astype(np.float64)
            uv, depth = project_points_pinhole(sub_v, K, R, t, force_numpy=force_numpy)
            valid = depth > 1e-4
            if not np.any(valid):
                continue

            sub_v = sub_v[valid]
            uv_v = uv[valid].astype(np.float64)
            z_v = depth[valid].astype(np.float64)

            closest = _closest_points_on_polyline(uv_v, curve)
            duv = closest - uv_v  # (K_p, 2)

            # Exact back-projection of 2D pixel delta at vertex depth z_v (image-plane parallel in camera space)
            # Note: K @ (p_cam + d_cam) = [u*z + du*z, v*z + dv*z, z] => d_cam = K_inv @ [du*z, dv*z, 0]
            rhs_cam = np.stack([duv[:, 0] * z_v, duv[:, 1] * z_v, np.zeros_like(z_v)], axis=-1)
            d_cam = rhs_cam @ K_inv.T
            d_world = (d_cam @ R) * (base_damping * min(max(pin.weight, 0.0), 1.5))

            anc_list.append(sub_v)
            dlt_list.append(d_world)
            rad_list.append(np.full((len(sub_v),), pin.support_radius_m, dtype=np.float64))

            if pin.symmetric:
                mir_anc = sub_v.copy()
                mir_anc[:, 0] *= -1.0
                mir_dlt = d_world.copy()
                mir_dlt[:, 0] *= -1.0
                anc_list.append(mir_anc)
                dlt_list.append(mir_dlt)
                rad_list.append(np.full((len(sub_v),), pin.support_radius_m, dtype=np.float64))

        if not anc_list:
            break

        anchors = np.concatenate(anc_list, axis=0).astype(np.float32)
        deltas = np.concatenate(dlt_list, axis=0).astype(np.float32)
        radii = np.concatenate(rad_list, axis=0).astype(np.float32)

        # Backtracking line search to guarantee manifold safety and monotonic RMS progress
        step_scale = 1.0
        accepted = False
        for _bt in range(5):
            cand = rbf_bezier_displace(
                cur_v,
                anchors,
                deltas * step_scale,
                radii,
                stiffness=mobility,
                max_disp=max_d,
                kernel="wendland_c2",
                force_numpy=force_numpy,
            )
            # Enforce cumulative displacement bound relative to rest_v
            if max_d > 0.0:
                tot = cand.astype(np.float64) - rest_v.astype(np.float64)
                mag = np.linalg.norm(tot, axis=1)
                over = mag > max_d
                if np.any(over):
                    tot[over] *= (max_d / np.maximum(mag[over], 1e-12))[:, None]
                    cand = (rest_v.astype(np.float64) + tot).astype(np.float32)

            q = mesh_edge_quality(rest_v, cand, f_arr, force_numpy=force_numpy)
            if q["degenerate_count"] == 0 and q["flipped_count"] == 0:
                rms_c, pp_c = _evaluate_pins_rms(cand, active_pins, cameras, sampled_curves, force_numpy=force_numpy)
                if rms_c <= best_rms + 1e-4:
                    cur_v = cand
                    if rms_c < best_rms:
                        best_rms = rms_c
                        best_v = cand.copy()
                        best_per_pin = pp_c
                    accepted = True
                    break
            step_scale *= 0.5

        if not accepted or best_rms < 0.25:
            break

    final_q = mesh_edge_quality(rest_v, best_v, f_arr, force_numpy=force_numpy)
    return BezierFitResult(
        deformed_verts=best_v.astype(np.float32),
        morph_weights=morph_weights,
        rms_px_before=float(rms_before),
        rms_px_after=float(best_rms),
        quality_report=final_q,
        per_pin_rms_before=per_pin_before,
        per_pin_rms_after=best_per_pin,
    )


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = verts.astype(np.float64)
    f = faces.astype(np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(norms, 1e-9)).astype(np.float64)


def fast_reproject_uv_patch(
    deformed_verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    cameras: Mapping[str, Mapping[str, Any]],
    view_images: Mapping[str, np.ndarray],
    base_albedo_rgb: np.ndarray,
    *,
    changed_vert_mask: np.ndarray | None = None,
    tex_size: int = 1024,
    grazing_cutoff: float = 0.20,
    feather_px: int = 5,
    force_numpy: bool = False,
) -> np.ndarray:
    """Fast localized UV texture reprojection for Stage-2 Bezier contour edits.

    Rasterizes only triangles touching `changed_vert_mask` (or all faces if None) into UV space,
    projects their 3D surface positions into all available calibrated views weighted by
    `max(0, dot(N, V) - grazing_cutoff)^3`, and feather-blends the updated patch into `base_albedo_rgb`.
    """
    verts = np.asarray(deformed_verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    uv_arr = np.asarray(uvs, dtype=np.float64)
    ts = int(tex_size)

    # Normalize base_albedo_rgb to float32 [0, 1] at (ts, ts, 3) while remembering output dtype
    base_in = np.asarray(base_albedo_rgb)
    is_uint8 = base_in.dtype == np.uint8
    base_f = (base_in.astype(np.float32) / 255.0) if is_uint8 else np.clip(base_in.astype(np.float32), 0.0, 1.0)
    if base_f.shape[0] != ts or base_f.shape[1] != ts:
        base_f = cv2.resize(base_f, (ts, ts), interpolation=cv2.INTER_LINEAR)
    out_f = base_f.copy()

    # Resolve per-face corner UVs (F, 3, 2) from either (V, 2) or (F, 3, 2)
    if uv_arr.ndim == 2 and uv_arr.shape == (len(verts), 2):
        tri_uvs = uv_arr[f_arr]  # (F, 3, 2)
    elif uv_arr.ndim == 3 and uv_arr.shape == (len(f_arr), 3, 2):
        tri_uvs = uv_arr
    else:
        raise ValueError(f"uvs must have shape (V, 2) or (F, 3, 2), got {uv_arr.shape}")

    if changed_vert_mask is not None:
        cm = np.asarray(changed_vert_mask, dtype=bool).ravel()
        if cm.size != len(verts):
            raise ValueError(f"changed_vert_mask length ({cm.size}) != n_verts ({len(verts)})")
        active_faces = np.nonzero(cm[f_arr[:, 0]] | cm[f_arr[:, 1]] | cm[f_arr[:, 2]])[0]
    else:
        active_faces = np.arange(len(f_arr), dtype=np.int64)

    usable_views = [vn for vn in view_images.keys() if vn in cameras]
    if len(active_faces) == 0 or not usable_views:
        return (np.clip(out_f * 255.0, 0, 255).astype(np.uint8) if is_uint8 else out_f)

    v_normals = _compute_vertex_normals(verts, f_arr)

    # Rasterize active triangles in UV pixel space -> (face_id, bary)
    face_id = np.full((ts, ts), -1, dtype=np.int32)
    bary_buf = np.zeros((ts, ts, 3), dtype=np.float32)

    # UV convention: u in [0, 1] -> x in [0, ts-1], v in [0, 1] -> y = (1 - v) * (ts - 1)
    uv_px_x = tri_uvs[active_faces, :, 0] * (ts - 1)
    uv_px_y = (1.0 - tri_uvs[active_faces, :, 1]) * (ts - 1)

    for local_idx, fi in enumerate(active_faces):
        ax, bx, cx = float(uv_px_x[local_idx, 0]), float(uv_px_x[local_idx, 1]), float(uv_px_x[local_idx, 2])
        ay, by, cy = float(uv_px_y[local_idx, 0]), float(uv_px_y[local_idx, 1]), float(uv_px_y[local_idx, 2])
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-6:
            continue
        x0 = max(0, int(np.floor(min(ax, bx, cx))))
        x1 = min(ts - 1, int(np.ceil(max(ax, bx, cx))))
        y0 = max(0, int(np.floor(min(ay, by, cy))))
        y1 = min(ts - 1, int(np.ceil(max(ay, by, cy))))
        if x0 > x1 or y0 > y1:
            continue

        xs = np.arange(x0, x1 + 1, dtype=np.float64)
        ys = np.arange(y0, y1 + 1, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        inv_a = 1.0 / area
        w0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) * inv_a
        w1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue

        sub_f = face_id[y0 : y1 + 1, x0 : x1 + 1]
        sub_b = bary_buf[y0 : y1 + 1, x0 : x1 + 1]
        sub_f[inside] = int(fi)
        sub_b[inside, 0] = np.clip(w0[inside], 0.0, 1.0).astype(np.float32)
        sub_b[inside, 1] = np.clip(w1[inside], 0.0, 1.0).astype(np.float32)
        sub_b[inside, 2] = np.clip(w2[inside], 0.0, 1.0).astype(np.float32)

    covered_ys, covered_xs = np.nonzero(face_id >= 0)
    if len(covered_ys) == 0:
        return (np.clip(out_f * 255.0, 0, 255).astype(np.uint8) if is_uint8 else out_f)

    cf = face_id[covered_ys, covered_xs]
    cb = bary_buf[covered_ys, covered_xs].astype(np.float64)
    cb /= np.maximum(cb.sum(axis=1, keepdims=True), 1e-8)

    tri_v = f_arr[cf]  # (P, 3)
    pts_3d = (
        cb[:, 0:1] * verts[tri_v[:, 0]]
        + cb[:, 1:2] * verts[tri_v[:, 1]]
        + cb[:, 2:3] * verts[tri_v[:, 2]]
    )
    nrm_3d = (
        cb[:, 0:1] * v_normals[tri_v[:, 0]]
        + cb[:, 1:2] * v_normals[tri_v[:, 1]]
        + cb[:, 2:3] * v_normals[tri_v[:, 2]]
    )
    nrm_3d /= np.maximum(np.linalg.norm(nrm_3d, axis=1, keepdims=True), 1e-8)

    acc_rgb = np.zeros((len(covered_ys), 3), dtype=np.float64)
    acc_w = np.zeros((len(covered_ys),), dtype=np.float64)

    for vname in usable_views:
        K, R, t = _extract_cam_mats(cameras[vname])
        img_raw = np.asarray(view_images[vname])
        img_f = (img_raw.astype(np.float32) / 255.0) if img_raw.dtype == np.uint8 else np.clip(img_raw.astype(np.float32), 0.0, 1.0)
        H_v, W_v = img_f.shape[:2]

        uv_proj, depth = project_points_pinhole(pts_3d, K, R, t, force_numpy=force_numpy)
        cam_origin = -R.T @ t
        view_dir = cam_origin[None, :] - pts_3d
        view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)
        cos_nv = np.sum(nrm_3d * view_dir, axis=1)

        in_bounds = (
            (depth > 1e-3)
            & (uv_proj[:, 0] >= 0.0)
            & (uv_proj[:, 0] <= float(W_v - 1))
            & (uv_proj[:, 1] >= 0.0)
            & (uv_proj[:, 1] <= float(H_v - 1))
            & (cos_nv > float(grazing_cutoff))
        )
        if not np.any(in_bounds):
            continue

        w_v = np.where(in_bounds, np.maximum(cos_nv - float(grazing_cutoff), 0.0) ** 3, 0.0)
        map_x = uv_proj[:, 0].astype(np.float32).reshape(-1, 1)
        map_y = uv_proj[:, 1].astype(np.float32).reshape(-1, 1)
        sampled = cv2.remap(
            img_f[:, :, :3],
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).reshape(-1, 3)

        acc_rgb += sampled * w_v[:, None]
        acc_w += w_v

    valid_tex = acc_w > 1e-6
    if not np.any(valid_tex):
        return (np.clip(out_f * 255.0, 0, 255).astype(np.uint8) if is_uint8 else out_f)

    patch_rgb = out_f.copy()
    patch_mask = np.zeros((ts, ts), dtype=np.float32)
    vy = covered_ys[valid_tex]
    vx = covered_xs[valid_tex]
    patch_rgb[vy, vx] = (acc_rgb[valid_tex] / acc_w[valid_tex, None]).astype(np.float32)
    patch_mask[vy, vx] = 1.0

    # Feather patch boundary smoothly when updating a localized subset of vertices
    if changed_vert_mask is not None and feather_px > 0:
        k = int(feather_px) * 2 + 1
        alpha = cv2.GaussianBlur(patch_mask, (k, k), sigmaX=float(feather_px) * 0.6)
        alpha = np.minimum(alpha, patch_mask)
        out_f = out_f * (1.0 - alpha[..., None]) + patch_rgb * alpha[..., None]
    else:
        out_f[vy, vx] = patch_rgb[vy, vx]

    out_f = np.clip(out_f, 0.0, 1.0).astype(np.float32)
    return (np.round(out_f * 255.0).astype(np.uint8) if is_uint8 else out_f)

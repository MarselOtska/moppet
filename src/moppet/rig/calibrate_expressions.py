"""Per-character expression & viseme sheet calibration with bounded corrective morphs.

Clean-room Subsystem 9a implementation:
Given a neutral head mesh, ARKit-52 blendshape deltas, a calibrated camera, and target 2D
expression/viseme landmarks (e.g. from character reference sheets `04-02-Face-smiling.png`,
`04-04-surprised.png`, `05-01-AH.png`..`05-05-MBP.png`):
  1. Solves bounded `[0, 1]` ARKit expression/viseme weights via non-negative bounded
     least-squares (`scipy.optimize.lsq_linear`) with Tikhonov sparsity regularization.
  2. Learns small smooth per-character corrective morph deltas (clamped to `max_corrective_mm`)
     to close remaining identity-specific crease/lip/lid silhouette gaps.
  3. Validates & enforces lip and eyelid non-interpenetration so corrective shapes never
     poke upper lips through lower lips or upper eyelids through lower eyelids.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree

from moppet.anim.rust_ops import pointmap_sculpt_step
from moppet.rig.rust_ops import mesh_edge_quality, project_points_pinhole


@dataclass
class ExpressionTargetSpec:
    """Target 2D landmark observation for one expression or viseme reference sheet."""

    name: str
    target_landmarks_2d: np.ndarray  # (K, 2) float64 pixel coordinates
    landmark_vert_indices: np.ndarray  # (K,) int64 mesh vertex indices
    weights: np.ndarray | None = None  # optional (K,) per-landmark confidence weights
    view_name: str = "front"

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.target_landmarks_2d = np.asarray(self.target_landmarks_2d, dtype=np.float64).reshape(-1, 2)
        self.landmark_vert_indices = np.asarray(self.landmark_vert_indices, dtype=np.int64).ravel()
        if len(self.target_landmarks_2d) != len(self.landmark_vert_indices) or len(self.landmark_vert_indices) == 0:
            raise ValueError(
                f"ExpressionTargetSpec '{self.name}': landmark coords ({len(self.target_landmarks_2d)}) "
                f"must match landmark_vert_indices ({len(self.landmark_vert_indices)}) and be non-empty"
            )
        if self.weights is not None:
            self.weights = np.asarray(self.weights, dtype=np.float64).ravel()
            if len(self.weights) != len(self.landmark_vert_indices):
                raise ValueError("weights length must match landmark count")


@dataclass
class CalibratedExpressionResult:
    """Result of solving ARKit weights + bounded corrective delta for an expression/viseme target."""

    name: str
    arkit_weights: dict[str, float]
    corrective_delta: np.ndarray  # (V, 3) float32
    deformed_verts: np.ndarray  # (V, 3) float32
    rms_px_before: float
    rms_px_after_weights: float
    rms_px_after_corrective: float
    max_corrective_mm_applied: float
    lip_min_gap_mm: float | None = None
    eyelid_min_gap_mm: float | None = None
    interpenetration_free: bool = True
    quality_report: dict[str, float | int] = field(default_factory=dict)


def _extract_cam(cam: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray(cam["K"], dtype=np.float64).reshape(3, 3),
        np.asarray(cam["R"], dtype=np.float64).reshape(3, 3),
        np.asarray(cam["t"], dtype=np.float64).reshape(3),
    )


def _min_vertical_clearance_mm(
    verts: np.ndarray,
    upper_indices: Sequence[int] | np.ndarray,
    lower_indices: Sequence[int] | np.ndarray,
    *,
    up_axis: int = 2,
) -> float:
    u_idx = np.asarray(list(upper_indices), dtype=np.int64).ravel()
    l_idx = np.asarray(list(lower_indices), dtype=np.int64).ravel()
    if u_idx.size == 0 or l_idx.size == 0:
        return 0.0
    horiz = [ax for ax in (0, 1, 2) if ax != up_axis]
    l_pts = verts[l_idx]
    u_pts = verts[u_idx]
    tree = cKDTree(l_pts[:, horiz])
    _, nn = tree.query(u_pts[:, horiz], k=1)
    gaps = u_pts[:, up_axis] - l_pts[nn, up_axis]
    return float(np.min(gaps) * 1000.0)


def _enforce_pair_non_interpenetration(
    base_after_weights: np.ndarray,
    corrective: np.ndarray,
    upper_indices: Sequence[int] | np.ndarray | None,
    lower_indices: Sequence[int] | np.ndarray | None,
    *,
    min_clearance_m: float = 0.0001,
    up_axis: int = 2,
) -> tuple[np.ndarray, float | None]:
    """Ensure `base_after_weights + corrective` never pushes upper margin below lower margin."""
    if upper_indices is None or lower_indices is None:
        return corrective, None
    u_idx = np.unique(np.asarray(list(upper_indices), dtype=np.int64).ravel())
    l_idx = np.unique(np.asarray(list(lower_indices), dtype=np.int64).ravel())
    if u_idx.size == 0 or l_idx.size == 0:
        return corrective, None

    corr = corrective.copy()
    v_tot = base_after_weights + corr
    horiz = [ax for ax in (0, 1, 2) if ax != up_axis]
    tree = cKDTree(v_tot[l_idx][:, horiz])
    _, nn = tree.query(v_tot[u_idx][:, horiz], k=1)
    gaps = v_tot[u_idx, up_axis] - v_tot[l_idx[nn], up_axis]
    bad = gaps < min_clearance_m
    if np.any(bad):
        # Push upper/lower corrective apart symmetrically so penetration is strictly eliminated
        fix = (min_clearance_m - gaps[bad]) * 0.5
        corr[u_idx[bad], up_axis] += fix
        # Gather unique lower indices needing matching push-down
        for k_loc, bi in enumerate(np.flatnonzero(bad)):
            li = int(l_idx[nn[bi]])
            corr[li, up_axis] = min(corr[li, up_axis], corr[li, up_axis] - fix[k_loc])

    v_final = base_after_weights + corr
    min_gap_mm = _min_vertical_clearance_mm(v_final, u_idx, l_idx, up_axis=up_axis)
    return corr, min_gap_mm


def calibrate_expression_sheet(
    neutral_verts: np.ndarray,
    faces: np.ndarray,
    morph_deltas: Mapping[str, np.ndarray],
    target_spec: ExpressionTargetSpec,
    camera: Mapping[str, Any],
    *,
    reg_lambda: float = 0.05,
    max_corrective_mm: float = 4.0,
    corrective_radius_m: float = 0.025,
    corrective_iters: int = 3,
    upper_lip_indices: Sequence[int] | np.ndarray | None = None,
    lower_lip_indices: Sequence[int] | np.ndarray | None = None,
    upper_lid_indices: Sequence[int] | np.ndarray | None = None,
    lower_lid_indices: Sequence[int] | np.ndarray | None = None,
    up_axis: int = 2,
    force_numpy: bool = False,
) -> CalibratedExpressionResult:
    """Calibrate bounded `[0, 1]` ARKit weights + smooth clamped corrective delta against 2D landmarks.

    Args:
        neutral_verts: `(V, 3)` neutral head vertices.
        faces: `(F, 3)` head mesh triangle indices.
        morph_deltas: Mapping `{arkit_name: (V, 3) delta_m}` of available ARKit-52 / viseme morphs.
        target_spec: Target 2D landmarks (`ExpressionTargetSpec`).
        camera: Camera dict `{K, R, t}`.
        reg_lambda: L2 ridge regularization keeping unused ARKit blendshapes sparse near 0.
        max_corrective_mm: Hard L2 ceiling (millimeters) on per-character corrective displacement.
        corrective_radius_m: Wendland-C2 RBF support radius for smooth corrective delta field.
        upper_lip_indices / lower_lip_indices: Optional lip vertex sets for non-interpenetration check.
        upper_lid_indices / lower_lid_indices: Optional eyelid vertex sets for non-interpenetration check.
        up_axis: Vertical world axis (`2` = +Z in moppet).
        force_numpy: Bypass Rust kernels when True.
    """
    v0 = np.asarray(neutral_verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.uint32)
    if v0.ndim != 2 or v0.shape[1] != 3 or len(v0) == 0:
        raise ValueError(f"neutral_verts must have shape (V, 3), got {v0.shape}")
    n_v = len(v0)

    k_mat, r_mat, t_vec = _extract_cam(camera)
    k_inv = np.linalg.inv(k_mat)

    lm_idx = target_spec.landmark_vert_indices
    tgt_uv = target_spec.target_landmarks_2d
    w_lm = (
        np.ones((len(lm_idx),), dtype=np.float64)
        if target_spec.weights is None
        else np.maximum(target_spec.weights, 0.0)
    )
    w_sqrt = np.sqrt(np.maximum(w_lm, 1e-8))

    uv0, z0 = project_points_pinhole(v0[lm_idx], k_mat, r_mat, t_vec, force_numpy=force_numpy)
    uv0 = uv0.astype(np.float64)
    z0 = z0.astype(np.float64)
    rms_before = float(np.sqrt(np.mean(np.sum((tgt_uv - uv0) ** 2, axis=1))))

    # Stage 1: Exact pinhole Jacobian + bounded [0, 1] linear least squares for ARKit weights
    morph_names = sorted(morph_deltas.keys())
    deltas_list: list[np.ndarray] = []
    valid_names: list[str] = []
    for mname in morph_names:
        d = np.asarray(morph_deltas[mname], dtype=np.float64)
        if d.shape == (n_v, 3):
            valid_names.append(mname)
            deltas_list.append(d)

    solved_weights: dict[str, float] = {}
    v_after_w = v0.copy()

    if valid_names:
        # Analytic Jacobian d(uv)/d(X_world) at neutral landmark vertices
        p_cam = v0[lm_idx] @ r_mat.T + t_vec[None, :]
        proj = p_cam @ k_mat.T
        pz = np.maximum(proj[:, 2:3], 1e-6)
        uv_p = proj[:, :2] / pz
        kr = k_mat @ r_mat
        j_xyz = np.empty((len(lm_idx), 2, 3), dtype=np.float64)
        j_xyz[:, 0, :] = (kr[0][None, :] - uv_p[:, 0:1] * kr[2][None, :]) / pz
        j_xyz[:, 1, :] = (kr[1][None, :] - uv_p[:, 1:2] * kr[2][None, :]) / pz

        n_m = len(valid_names)
        a_mat = np.empty((len(lm_idx) * 2, n_m), dtype=np.float64)
        for mi, d_m in enumerate(deltas_list):
            duv_m = np.einsum("kab,kb->ka", j_xyz, d_m[lm_idx])
            a_mat[:, mi] = (duv_m * w_sqrt[:, None]).ravel()

        b_vec = ((tgt_uv - uv0) * w_sqrt[:, None]).ravel()

        # Append Tikhonov ridge rows so correlated/unused morphs stay clean and sparse
        scale = max(float(np.linalg.norm(a_mat, ord="fro")) / max(np.sqrt(n_m), 1.0), 1.0)
        lam_s = float(np.sqrt(max(float(reg_lambda), 1e-8))) * scale * 0.1
        a_aug = np.vstack([a_mat, lam_s * np.eye(n_m, dtype=np.float64)])
        b_aug = np.concatenate([b_vec, np.zeros((n_m,), dtype=np.float64)])

        res = lsq_linear(a_aug, b_aug, bounds=(0.0, 1.0), method="trf")
        w_sol = np.clip(res.x, 0.0, 1.0)

        for mname, wv, d_m in zip(valid_names, w_sol, deltas_list):
            if float(wv) > 1e-4:
                solved_weights[mname] = float(wv)
                v_after_w += float(wv) * d_m
            else:
                solved_weights[mname] = 0.0

    uv_w, _ = project_points_pinhole(v_after_w[lm_idx], k_mat, r_mat, t_vec, force_numpy=force_numpy)
    rms_after_w = float(np.sqrt(np.mean(np.sum((tgt_uv - uv_w.astype(np.float64)) ** 2, axis=1))))

    # Stage 2: Smooth bounded per-character corrective morph delta (clamped to max_corrective_mm)
    cap_m = max(float(max_corrective_mm), 0.0) / 1000.0
    v_cur = v_after_w.copy()
    if cap_m > 1e-6 and rms_after_w > 0.25:
        for _it in range(max(1, int(corrective_iters))):
            uv_c, z_c = project_points_pinhole(v_cur[lm_idx], k_mat, r_mat, t_vec, force_numpy=force_numpy)
            duv = tgt_uv - uv_c.astype(np.float64)
            z64 = np.maximum(z_c.astype(np.float64), 1e-4)
            rhs_cam = np.stack([duv[:, 0] * z64, duv[:, 1] * z64, np.zeros_like(z64)], axis=-1)
            d_world = (rhs_cam @ k_inv.T) @ r_mat

            cand = pointmap_sculpt_step(
                v_cur.astype(np.float32),
                v_cur[lm_idx].astype(np.float32),
                (d_world * 0.75).astype(np.float32),
                anchor_radius=float(corrective_radius_m),
                anchor_weight=w_lm.astype(np.float32),
                max_step_m=cap_m,
                force_numpy=force_numpy,
            ).astype(np.float64)

            # Enforce total corrective norm <= max_corrective_mm relative to v_after_w
            tot_corr = cand - v_after_w
            norms = np.linalg.norm(tot_corr, axis=1)
            over = norms > cap_m
            if np.any(over):
                tot_corr[over] *= (cap_m / np.maximum(norms[over], 1e-12))[:, None]
                cand = v_after_w + tot_corr

            q = mesh_edge_quality(v0.astype(np.float32), cand.astype(np.float32), f_arr, force_numpy=force_numpy)
            if q["degenerate_count"] == 0 and q["flipped_count"] == 0:
                v_cur = cand
            else:
                break

    corrective = v_cur - v_after_w

    # Stage 3: Lip & eyelid non-interpenetration enforcement
    corrective, lip_gap_mm = _enforce_pair_non_interpenetration(
        v_after_w, corrective, upper_lip_indices, lower_lip_indices, min_clearance_m=0.0001, up_axis=up_axis
    )
    corrective, lid_gap_mm = _enforce_pair_non_interpenetration(
        v_after_w, corrective, upper_lid_indices, lower_lid_indices, min_clearance_m=0.0001, up_axis=up_axis
    )

    # Re-clamp final corrective magnitude strictly to cap_m
    if cap_m > 0.0:
        cnorms = np.linalg.norm(corrective, axis=1)
        over = cnorms > cap_m
        if np.any(over):
            corrective[over] *= (cap_m / np.maximum(cnorms[over], 1e-12))[:, None]

    v_final = v_after_w + corrective
    uv_f, _ = project_points_pinhole(v_final[lm_idx], k_mat, r_mat, t_vec, force_numpy=force_numpy)
    rms_after_c = float(np.sqrt(np.mean(np.sum((tgt_uv - uv_f.astype(np.float64)) ** 2, axis=1))))

    # Re-verify clearances after final clamp
    if upper_lip_indices is not None and lower_lip_indices is not None:
        lip_gap_mm = _min_vertical_clearance_mm(v_final, upper_lip_indices, lower_lip_indices, up_axis=up_axis)
    if upper_lid_indices is not None and lower_lid_indices is not None:
        lid_gap_mm = _min_vertical_clearance_mm(v_final, upper_lid_indices, lower_lid_indices, up_axis=up_axis)

    interpen_free = True
    if lip_gap_mm is not None and lip_gap_mm < -0.05:
        interpen_free = False
    if lid_gap_mm is not None and lid_gap_mm < -0.05:
        interpen_free = False

    max_corr_mm = float(np.max(np.linalg.norm(corrective, axis=1)) * 1000.0) if len(corrective) else 0.0
    final_q = mesh_edge_quality(v0.astype(np.float32), v_final.astype(np.float32), f_arr, force_numpy=force_numpy)

    return CalibratedExpressionResult(
        name=target_spec.name,
        arkit_weights=solved_weights,
        corrective_delta=corrective.astype(np.float32),
        deformed_verts=v_final.astype(np.float32),
        rms_px_before=rms_before,
        rms_px_after_weights=rms_after_w,
        rms_px_after_corrective=rms_after_c,
        max_corrective_mm_applied=max_corr_mm,
        lip_min_gap_mm=lip_gap_mm,
        eyelid_min_gap_mm=lid_gap_mm,
        interpenetration_free=interpen_free,
        quality_report=final_q,
    )

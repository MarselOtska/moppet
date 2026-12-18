"""Smooth bilateral 3D ear pinna registration warp (rigid pinna core + C-infinity skin falloff).

MediaPipe 468 landmarks contain zero ear landmarks, so Stage 2B face fitting leaves the base
mesh's ears at template height/depth. This helper moves both ears symmetrically by exact
`(shift_x_mm, shift_y_mm, shift_z_mm)` plus optional `(scale_y, scale_z)` and upper-helix flare
while preserving ear micro-anatomy (zero folds/creases) and strictly locking interior facial landmarks.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def extract_ear_pinna_core_mask(
    verts: np.ndarray,
    ear_region_ids: np.ndarray | list[int],
    *,
    head_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Identify the true protruding bilateral ear pinna vertices inside `region_masks['ears']`."""
    v = np.asarray(verts, dtype=np.float64)
    ear_ids = np.asarray(ear_region_ids, dtype=np.int64)
    mask = np.zeros(len(v), dtype=bool)
    if len(ear_ids) < 20:
        return mask

    # Estimate lateral cranial half-width directly below/above the ear band to isolate true protruding pinna
    ev = v[ear_ids]
    ax = np.abs(ev[:, 0])
    # Top 75% lateral extent of the ear region contains the entire pinna (helix -> tragus -> lobule)
    # Exclude sparse upper-temple vertices above the dense pinna vertex-density band
    z_vals = ev[:, 2]
    # True pinna has high vertex density (>1000 verts packed in ~60 mm height); compute dense core via IQR!
    q25, q50, q75 = np.percentile(z_vals, [25.0, 50.0, 75.0])
    # Pinna Z-span is ~58-68 mm centered right around the dense median of ear_ids
    z_lo = q50 - 0.040
    z_hi = q50 + 0.040
    x_thr = float(np.percentile(ax[(z_vals >= z_lo) & (z_vals <= z_hi)], 8.0))

    in_pinna = (ax >= max(x_thr, 0.062)) & (z_vals >= z_lo) & (z_vals <= z_hi)
    if head_weight is not None:
        in_pinna = in_pinna & (np.asarray(head_weight)[ear_ids] > 0.35)
    mask[ear_ids[in_pinna]] = True
    return mask


def apply_bilateral_ear_registration_warp(
    verts: np.ndarray,
    ear_region_ids: np.ndarray | list[int],
    *,
    shift_x_mm: float = 0.0,
    shift_y_mm: float = 0.0,
    shift_z_mm: float = 0.0,
    scale_y: float = 1.0,
    scale_z: float = 1.0,
    upper_helix_out_mm: float = 0.0,
    falloff_sigma_m: float = 0.016,
    lock_pts: np.ndarray | None = None,
    lock_radius_m: float = 0.018,
    head_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply a smooth symmetric 3D ear position/scale warp with zero folds and locked interior landmarks.

    Coordinate convention (moppet world meters):
      +X = anatomical left, -X = anatomical right
      -Y = anterior (toward face), +Y = posterior (toward occiput)
      +Z = superior (upward)
    """
    v = np.asarray(verts, dtype=np.float64).copy()
    pinna_mask = extract_ear_pinna_core_mask(v, ear_region_ids, head_weight=head_weight)
    if int(pinna_mask.sum()) < 20:
        return v.astype(verts.dtype), {"ear_verts": 0, "max_move_mm": 0.0}

    # Optional strict face-landmark zero-displacement shield
    if lock_pts is not None and len(lock_pts) > 0:
        d_lk, _ = cKDTree(np.asarray(lock_pts, dtype=np.float64)).query(v, k=1)
        t_lk = np.clip((d_lk - float(lock_radius_m)) / 0.018, 0.0, 1.0)
        w_shield = 0.5 - 0.5 * np.cos(np.pi * t_lk)
    else:
        w_shield = np.ones(len(v), dtype=np.float64)

    hw = np.asarray(head_weight, dtype=np.float64) if head_weight is not None else np.ones(len(v), dtype=np.float64)
    disp = np.zeros_like(v)

    for sign_x in (-1.0, 1.0):
        side_mask = pinna_mask & ((v[:, 0] * sign_x) > 0.0)
        if int(side_mask.sum()) < 10:
            continue
        p_side = v[side_mask]
        cen = np.array([
            float(np.median(p_side[:, 0])),
            float(np.median(p_side[:, 1])),
            float(np.median(p_side[:, 2])),
        ], dtype=np.float64)
        z_span = max(float(p_side[:, 2].max() - p_side[:, 2].min()), 0.03)

        # Rigid core (d == 0 -> w = 1.0) + smooth Gaussian transition into surrounding mastoid/temple skin
        d_ear, _ = cKDTree(p_side).query(v, k=1)
        w = np.exp(-((d_ear / max(float(falloff_sigma_m), 1e-4)) ** 2))
        w = w * w_shield * np.clip(hw, 0.0, 1.0)
        # Keep sides decoupled across midline
        w = w * ((v[:, 0] * sign_x) > 0.01).astype(np.float64)

        rel = v - cen[None, :]
        # Local scale around ear centroid + rigid translation
        dx = sign_x * (float(shift_x_mm) * 1e-3)
        if abs(float(upper_helix_out_mm)) > 1e-6:
            # Smoothly flare only the upper half of the helix (rel_z > 0)
            u_top = np.clip(rel[:, 2] / (0.5 * z_span), 0.0, 1.0)
            dx = dx + sign_x * (float(upper_helix_out_mm) * 1e-3) * (u_top ** 1.3)
        dy = (float(scale_y) - 1.0) * rel[:, 1] + (float(shift_y_mm) * 1e-3)
        dz = (float(scale_z) - 1.0) * rel[:, 2] + (float(shift_z_mm) * 1e-3)

        disp[:, 0] += w * dx
        disp[:, 1] += w * dy
        disp[:, 2] += w * dz

    v_out = v + disp
    max_mm = float(np.linalg.norm(disp, axis=1).max() * 1000.0)
    return v_out.astype(verts.dtype), {
        "ear_verts": int(pinna_mask.sum()),
        "max_move_mm": round(max_mm, 3),
        "shift_xyz_mm": [round(float(shift_x_mm), 2), round(float(shift_y_mm), 2), round(float(shift_z_mm), 2)],
    }

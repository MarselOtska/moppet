"""Unit tests for moppet.stages.tier_abc_solver (zero-GT silhouette rasterizer, 7-DoF orbit refiner, visibility-gated BA)."""
from __future__ import annotations

import cv2
import numpy as np

from moppet.stages.tier_abc_solver import (
    _fast_silhouette,
    refine_camera_ba_visibility_gated,
    refine_orbit_camera_full_mesh,
)


def _make_octahedron(center=(0.0, 0.0, 1.6), radius=0.12):
    cx, cy, cz = center
    r = radius
    V = np.array([
        [cx + r, cy, cz],
        [cx - r, cy, cz],
        [cx, cy + r, cz],
        [cx, cy - r, cz],
        [cx, cy, cz + r * 1.3],
        [cx, cy, cz - r * 1.3],
    ], dtype=np.float64)
    F = np.array([
        [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
        [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
    ], dtype=np.int64)
    return V, F


def test_fast_silhouette_union_no_xor_holes():
    """Overlapping front & back faces of a closed solid must rasterize as a solid union (no even-odd XOR holes)."""
    V, F = _make_octahedron()
    H, W = 256, 256
    K = np.array([[420.0, 0.0, 128.0], [0.0, 420.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera looking along +Y from (0, -1.0, 1.6)
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    t = -R @ np.array([0.0, -1.0, 1.6], dtype=np.float64)
    sil = _fast_silhouette(V, F, K, R, t, H, W)
    # Center pixel (128, 128) is covered by BOTH front and back triangles -> MUST be True!
    assert bool(sil[128, 128]) is True
    assert int(sil.sum()) > 1800


def test_refine_orbit_camera_full_mesh_recovers_perturbed_pose():
    """7-DoF object-pivoted orbit refiner recovers a perturbed camera back to high IoU and lower chamfer."""
    V, F = _make_octahedron()
    H, W = 256, 256
    K_gt = np.array([[420.0, 0.0, 128.0], [0.0, 420.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_gt = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    t_gt = -R_gt @ np.array([0.0, -1.0, 1.6], dtype=np.float64)
    ref = _fast_silhouette(V, F, K_gt, R_gt, t_gt, H, W)

    # Perturb camera translation, yaw, and focal length
    dR, _ = cv2.Rodrigues(np.array([0.04, -0.08, 0.03], dtype=np.float64))
    R0 = dR @ R_gt
    t0 = t_gt + np.array([0.025, -0.020, 0.08], dtype=np.float64)
    K0 = np.array([[390.0, 0.0, 128.0], [0.0, 390.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam0 = {"K": K0.tolist(), "R": R0.tolist(), "t": t0.tolist(), "width": W, "height": H}

    cam1, info = refine_orbit_camera_full_mesh(
        V, F, ref, cam0, is_head=True, coarse_scale=0.5, fine_scale=1.0, max_iters_coarse=140, max_iters_fine=120, try_restarts=False
    )
    assert info["accepted"] == 1.0
    assert info["iou_after"] > info["iou_before"] + 0.10
    assert info["iou_after"] > 0.94
    assert info["ch_after"] < info["ch_before"]


def test_refine_camera_ba_visibility_gated_reduces_error():
    """Visibility-gated Huber camera BA aligns front-facing landmarks cleanly while ignoring back-facing ones."""
    # Build a small icosphere-like grid of front+back faces
    V, F = _make_octahedron(radius=0.10)
    H, W = 512, 512
    K_gt = np.array([[900.0, 0.0, 256.0], [0.0, 900.0, 256.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_gt = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    t_gt = -R_gt @ np.array([0.0, -0.85, 1.6], dtype=np.float64)

    # Create 468 synthetic barycentric landmarks spread over the 8 faces
    rng = np.random.default_rng(7)
    fi = rng.integers(0, len(F), size=468)
    raw = rng.uniform(0.1, 1.0, size=(468, 3))
    bc = raw / raw.sum(axis=1, keepdims=True)
    lm_map = {"face_idx": fi.tolist(), "bary": bc.tolist(), "ray_hit": [True] * 468}
    P3 = (V[F[fi]] * bc[:, :, None]).sum(axis=1)
    Xc = P3 @ R_gt.T + t_gt
    uv_gt = (Xc @ K_gt.T)[:, :2] / Xc[:, 2:3]

    dR, _ = cv2.Rodrigues(np.array([0.05, -0.06, 0.02], dtype=np.float64))
    cam0 = {
        "K": np.array([[860.0, 0.0, 256.0], [0.0, 860.0, 256.0], [0.0, 0.0, 1.0]]).tolist(),
        "R": (dR @ R_gt).tolist(),
        "t": (t_gt + np.array([0.015, -0.012, 0.03])).tolist(),
        "width": W,
        "height": H,
        "method": "pnp_landmarks",
    }
    cam1, info = refine_camera_ba_visibility_gated(V, F, lm_map, cam0, uv_gt, allow_focal=True, cos_vis_min=0.15)
    assert info["n_vis"] >= 50
    assert info["err_after_px"] < 0.25
    assert info["err_after_px"] < info["err_before_px"] * 0.05

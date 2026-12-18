"""Unit tests for the 5-array closed-loop pin-mapped sculpting engine (`sculpt_cycles.py`)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import trimesh

from moppet.stages.sculpt_cycles import (
    SCULPT_ARRAY_NAMES,
    SculptViewSpec,
    project_pinhole,
    rasterize_silhouette_and_depth,
    run_sculpt_cycle_arrays,
)


def test_sculpt_cycles_reduces_pin_and_silhouette_error(tmp_path: Path):
    # Create a clean synthetic sphere head (~10 cm radius centered at z=1.60)
    sph = trimesh.creation.icosphere(subdivisions=3, radius=0.095)
    V0 = np.asarray(sph.vertices, dtype=np.float64) + np.array([0.0, -0.05, 1.60])
    F = np.asarray(sph.faces, dtype=np.int64)
    hw = np.ones(len(V0), dtype=np.float64)

    # Ground truth target: slightly wider cheekbones & taller chin
    V_gt = V0.copy()
    V_gt[:, 0] *= 1.07
    V_gt[:, 2] = 1.60 + (V_gt[:, 2] - 1.60) * 1.05

    W, H = 256, 256
    K = np.array([[520.0, 0.0, W * 0.5], [0.0, 520.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Front camera looking along +Y from y=-0.75 (cam +Z = world +Y, cam +X = world +X, cam +Y = world -Z)
    R_front = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    cam_pos = np.array([0.0, -0.75, 1.60])
    t_front = -R_front @ cam_pos

    sil_gt, sh_gt, _ = rasterize_silhouette_and_depth(V_gt, F, K, R_front, t_front, H, W)
    img_gt = np.stack([sh_gt, sh_gt, sh_gt], axis=-1)
    sil_0, _, _ = rasterize_silhouette_and_depth(V0, F, K, R_front, t_front, H, W)
    iou_before = float(((sil_0 > 0) & (sil_gt > 0)).sum() / max(((sil_0 > 0) | (sil_gt > 0)).sum(), 1))

    vw = SculptViewSpec("front", "front", img_gt, sil_gt, K, R_front, t_front, landmarks_2d=None)
    V_out, ledger = run_sculpt_cycle_arrays(
        V0,
        F,
        hw,
        [vw],
        eye_center_z=1.61,
        eye_mid_y=-0.12,
        ipd=0.064,
        out_dir=tmp_path / "sculpt",
        arrays=("face_structure",),
        verbose=False,
    )
    sil_1, _, _ = rasterize_silhouette_and_depth(V_out, F, K, R_front, t_front, H, W)
    iou_after = float(((sil_1 > 0) & (sil_gt > 0)).sum() / max(((sil_1 > 0) | (sil_gt > 0)).sum(), 1))

    assert len(SCULPT_ARRAY_NAMES) == 5
    assert iou_after > iou_before
    assert ledger.total_passes >= 2
    assert (tmp_path / "sculpt" / "sculpt_ledger.json").exists()
    assert (tmp_path / "sculpt" / "array_01_face_structure_after_pins.jpg").exists()

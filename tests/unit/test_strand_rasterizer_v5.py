"""Goal 29 unit tests: Analytic line-filtered strand rasterizer, motion vectors, temporal reprojection & adaptive LOD."""
from __future__ import annotations

import numpy as np
import torch

from moppet.hair.strand_rasterizer_v5 import (
    build_lock_aware_adaptive_lod_v5,
    render_line_filtered_strands_v5,
    temporal_reproject_hair_v5,
)


def test_analytic_line_rasterizer_temporal_reprojection_and_adaptive_lod() -> None:
    """Verify analytic sub-pixel line coverage, motion vectors, disocclusion-safe temporal reprojection & lock-aware LOD."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(2029)
    N, P = 1024, 12
    x = rng.uniform(-0.08, 0.08, size=(N, 1)).astype(np.float32)
    t = np.linspace(0.0, 1.0, P, dtype=np.float32)[None, :]
    y = np.full((N, P), -0.09, dtype=np.float32)
    z = 1.65 - 0.14 * t + rng.uniform(-0.004, 0.004, size=(N, 1)).astype(np.float32)
    st = np.stack([np.broadcast_to(x, (N, P)), y, z], axis=-1).astype(np.float32)
    alb = np.full((N, P, 3), 0.58, dtype=np.float32)
    rad = np.full(N, 0.000032, dtype=np.float32)
    sub = (np.arange(N, dtype=np.int32) // 16)

    # 1. Adaptive projected-width lock-aware LOD progression
    l0 = build_lock_aware_adaptive_lod_v5(st, alb, rad, sub, camera_dist_m=0.65)
    l1 = build_lock_aware_adaptive_lod_v5(st, alb, rad, sub, camera_dist_m=1.50)
    l2 = build_lock_aware_adaptive_lod_v5(st, alb, rad, sub, camera_dist_m=2.80)
    l3 = build_lock_aware_adaptive_lod_v5(st, alb, rad, sub, camera_dist_m=4.50)
    assert l0["lod_level"] == 0 and l1["lod_level"] == 1 and l2["lod_level"] == 2 and l3["lod_level"] == 3
    assert l0["n_segments"] > l1["n_segments"] > l2["n_segments"] > l3["n_segments"]
    assert l3["radius_scale"] > l2["radius_scale"] > l1["radius_scale"] > l0["radius_scale"]

    # 2. Analytic line-filtered rasterizer + screen-space motion vectors + temporal reprojection
    H, W = 128, 128
    K = torch.tensor([[280.0, 0.0, 64.0], [0.0, 280.0, 64.0], [0.0, 0.0, 1.0]], device=dev)
    R = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], device=dev)
    t_cam = -(R @ torch.tensor([0.0, -0.70, 1.58], device=dev))
    hd = torch.full((H, W), 10.0, device=dev)
    bg = torch.full((H, W, 3), 0.15, device=dev)

    st_t = torch.as_tensor(st, device=dev)
    st_prev = st_t.clone()
    st_prev[..., 0] -= 0.004  # 4mm lateral motion
    rad_t = torch.as_tensor(rad, device=dev)
    col_seg = torch.full((N * (P - 1), 3), 0.55, device=dev)

    r_prev = render_line_filtered_strands_v5(st_prev, col_seg, rad_t, K, R, t_cam, hd, bg)
    r_cur = render_line_filtered_strands_v5(st_t, col_seg, rad_t, K, R, t_cam, hd, bg, prev_strands_world=st_prev)
    assert torch.isfinite(r_cur["img_lin"]).all() and float(r_cur["alpha"].max().item()) > 0.2
    # Motion vectors must reflect positive +X pixel motion!
    hm = r_cur["alpha"] > 0.25
    assert float(r_cur["motion_vectors_px"][hm, 0].mean().item()) > 0.5

    acc, disocc_pct = temporal_reproject_hair_v5(
        r_cur["img_lin"], r_prev["img_lin"], r_cur["motion_vectors_px"], r_cur["hair_depth_m"], r_prev["hair_depth_m"],
    )
    assert torch.isfinite(acc).all() and 0.0 <= disocc_pct <= 100.0

"""Unit test for Goal 55 fixed hair-mask disocclusion rejection in `temporal_reproject_hair_v5`."""
from __future__ import annotations

import torch

from moppet.hair.strand_rasterizer_v5 import temporal_reproject_hair_v5


def test_v6_temporal_reproject_hair_mask_and_scene_cut() -> None:
    """Verify hair-mask denominator rejects empty-sky false disocclusions while catching real scene cuts."""
    H, W = 32, 32
    cur_lin = torch.full((H, W, 3), 0.6, dtype=torch.float32)
    prev_lin = torch.full((H, W, 3), 0.5, dtype=torch.float32)
    mv = torch.zeros((H, W, 2), dtype=torch.float32)

    # Hair occupies central 12x12 patch at depth 0.85m; background is at 10.0m
    cur_depth = torch.full((H, W), 10.0, dtype=torch.float32)
    prev_depth = torch.full((H, W), 10.0, dtype=torch.float32)
    cur_alpha = torch.zeros((H, W), dtype=torch.float32)
    prev_alpha = torch.zeros((H, W), dtype=torch.float32)

    cur_depth[10:22, 10:22] = 0.85
    prev_depth[10:22, 10:22] = 0.855  # 5mm smooth orbit shift (within 25mm threshold!)
    cur_alpha[10:22, 10:22] = 0.90
    prev_alpha[10:22, 10:22] = 0.90

    # Smooth orbit: 0% hair disocclusion!
    out_smooth, dis_smooth = temporal_reproject_hair_v5(
        cur_lin, prev_lin, mv, cur_depth, prev_depth,
        blend_alpha=0.25, disocclusion_thresh_m=0.025, cur_alpha=cur_alpha, prev_alpha=prev_alpha,
    )
    assert dis_smooth == 0.0
    assert torch.isfinite(out_smooth).all()

    # Abrupt scene cut (previous hair shifted far off-patch -> newly revealed hair = 100% disoccluded!)
    prev_alpha_cut = torch.zeros((H, W), dtype=torch.float32)
    prev_depth_cut = torch.full((H, W), 10.0, dtype=torch.float32)
    out_cut, dis_cut = temporal_reproject_hair_v5(
        cur_lin, prev_lin, mv, cur_depth, prev_depth_cut,
        blend_alpha=0.25, disocclusion_thresh_m=0.025, cur_alpha=cur_alpha, prev_alpha=prev_alpha_cut,
    )
    assert dis_cut == 100.0
    # Disoccluded pixels must reset cleanly to 100% current frame (zero ghosting!)
    assert float((out_cut[10:22, 10:22] - cur_lin[10:22, 10:22]).abs().max().item()) < 1e-5

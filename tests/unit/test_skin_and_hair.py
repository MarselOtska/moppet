"""Unit tests for Stage 3 (SkinGen PBR baker) and Stage 4 (Two-Track Hair Engine)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from moppet.stages.bake_skin_pbr import (
    generate_cc0_micro_pore_normal_tile,
    project_multiview_skin_uv,
    ratio_delight_image,
    rnm_blend,
)
from moppet.stages.hair_archetypes import ARCHETYPE_NAMES, generate_hair_archetype
from moppet.stages.hair_atlas import bake_hair_strand_atlas
from moppet.stages.hair_fit import tps_cage_wrap_hair
from moppet.stages.ingest import compute_gabor_orientation_field


def test_ratio_delight_preserves_lavender_chroma_and_strips_shading():
    """Verify ratio de-lighting removes low-frequency lighting gradient while preserving lavender hue."""
    h, w = 128, 128
    base_lavender = np.array([0.56, 0.54, 0.76], dtype=np.float32)
    true_albedo = np.broadcast_to(base_lavender, (h, w, 3)).copy()

    # Apply directional left-to-right shading ramp (0.65 -> 1.25)
    ramp = np.linspace(0.65, 1.25, w, dtype=np.float32)[None, :, None]
    lit_photo = np.clip(true_albedo * ramp, 0.0, 1.0)
    # Simulate Marigold bleached albedo (higher brightness, washed-out chroma)
    marigold_bleached = np.full((h, w, 3), 0.85, dtype=np.float32)
    mask = np.full((h, w), 255, dtype=np.uint8)

    delit = ratio_delight_image(lit_photo, marigold_bleached, mask, strength=0.9, blur_sigma_px=12.0, specular_suppress=0.0)

    # 1. Left vs right brightness gap must shrink dramatically
    orig_gap = abs(float(lit_photo[:, 10:25].mean() - lit_photo[:, 100:115].mean()))
    delit_gap = abs(float(delit[:, 10:25].mean() - delit[:, 100:115].mean()))
    assert delit_gap < orig_gap * 0.45

    # 2. Lavender chroma (B > R) MUST be preserved (not bleached to grey/white!)
    med = np.median(delit.reshape(-1, 3), axis=0)
    assert med[2] - med[0] > 0.14, f"Lavender hue was washed out: {med}"


def test_grazing_angle_and_zbuffer_reject_nostril_and_occlusion():
    """Verify dot(N, V)^4 > 0.35 rejects grazing nostril rims and z-buffer rejects occluded skin."""
    tex = 32
    uv_pos = np.zeros((tex, tex, 3), dtype=np.float32)
    uv_pos[..., 2] = 1.0  # 1m in front of camera
    uv_norm = np.zeros((tex, tex, 3), dtype=np.float32)
    uv_norm[..., 2] = -1.0  # facing camera at origin looking down +Z

    # Left quadrant: grazing normal (dot(N, V) = 0.2 < 0.35) -> must NOT be covered
    uv_norm[:16, :16] = np.array([0.98, 0.0, -0.20], dtype=np.float32)
    # Bottom-right quadrant: behind z-buffer (z = 1.05 vs depth_buf = 1.00) -> must NOT be covered
    uv_pos[16:, 16:, 2] = 1.05

    uv_valid = np.ones((tex, tex), dtype=bool)
    front_lock = np.ones((tex, tex), dtype=np.float32)
    cavity = np.zeros((tex, tex), dtype=np.float32)

    img = np.full((64, 64, 3), [0.8, 0.4, 0.4], dtype=np.float32)
    depth_buf = np.full((64, 64), 1.0, dtype=np.float32)
    K = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]])
    view = {
        "name": "front",
        "kind": "front",
        "K": K,
        "R": np.eye(3),
        "t": np.zeros(3),
        "albedo": img,
        "depth_buf": depth_buf,
    }
    _, _, covered = project_multiview_skin_uv(
        uv_pos, uv_norm, uv_valid, [view], front_lock, cavity, grazing_cutoff=0.35, visibility_eps_m=0.005
    )
    assert not covered[8, 8], "Grazing nostril texel should be rejected"
    assert not covered[24, 24], "Occluded behind-z-buffer texel should be rejected"
    assert covered[8, 24], "Clean front-facing visible texel should be covered"


def test_rnm_and_micro_pore_tile_unit_normals():
    tile = generate_cc0_micro_pore_normal_tile(128)
    lens = np.linalg.norm(tile, axis=-1)
    assert np.allclose(lens, 1.0, atol=1e-4)
    flat = np.zeros_like(tile)
    flat[..., 2] = 1.0
    blended = rnm_blend(flat, tile, np.full((128, 128), 0.5, dtype=np.float32))
    assert np.allclose(np.linalg.norm(blended, axis=-1), 1.0, atol=1e-4)


def test_gabor_part_line_divergence_detects_split():
    """Synthetic image with left-swept and right-swept diagonal stripes should show divergence at center."""
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    left = np.sin(0.55 * (xx + yy))
    right = np.sin(0.55 * (xx - yy))
    img = np.where(xx < w // 2, left, right)
    rgb = np.stack([((img * 0.5 + 0.5) * 255).astype(np.uint8)] * 3, axis=-1)
    mask = np.ones((h, w), dtype=np.float32)
    tangent, coh, part = compute_gabor_orientation_field(rgb, mask, n_orientations=18)
    assert tangent.shape == (h, w, 2)
    # Center seam (x around 48) should have higher part divergence than uniform left/right interiors
    seam = part[20:76, 42:54].mean()
    interior = 0.5 * (part[20:76, 12:30].mean() + part[20:76, 66:84].mean())
    assert seam > interior * 1.4


def test_all_four_hair_archetypes_budget_and_tps_root_lock():
    """Verify all 4 CC0 archetypes stay within <= 25k tris and TPS cage wrap locks scalp roots."""
    # Synthetic head point cloud (~22cm skull)
    rng = np.random.default_rng(12)
    u = rng.normal(size=(500, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    head_pts = u * np.array([0.08, 0.095, 0.11]) + np.array([0.0, 0.0, 1.62])

    for name in ARCHETYPE_NAMES:
        hm = generate_hair_archetype(name, head_pts)
        assert 4000 <= len(hm.faces) <= 25000, f"{name} tris={len(hm.faces)} out of budget"
        assert np.all(hm.uvs >= 0.0) and np.all(hm.uvs <= 1.0)
        assert hm.is_root.any()

        # TPS wrap onto slightly expanded outer hair volume
        target_vol = hm.verts[~hm.is_root] + np.array([0.015, 0.0, -0.010], dtype=np.float32)
        warped = tps_cage_wrap_hair(hm, target_vol, smoothing=0.002)
        # Scalp roots MUST remain strictly locked (0.0 mm drift)
        root_drift = np.max(np.abs(warped[hm.is_root] - hm.verts[hm.is_root]))
        assert root_drift < 1e-6, f"Roots drifted by {root_drift}"
        # Non-root outer cards MUST deform noticeably toward target volume
        outer_move = np.mean(np.linalg.norm(warped[~hm.is_root] - hm.verts[~hm.is_root], axis=1))
        assert outer_move > 0.0035


def test_hair_strand_atlas_baker_outputs(tmp_path: Path):
    paths = bake_hair_strand_atlas(tmp_path, size=512)
    for key in ("rgba", "normal", "flow_id_rt", "depth_ao"):
        assert Path(paths[key]).exists()

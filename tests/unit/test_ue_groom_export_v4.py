"""Unit tests for Goal 15 — Unreal Engine 5.9 Groom Alembic Export (multi-group, diameter semantics, melanin, handedness)."""
from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

from moppet.hair.scalp_rectified_flow import export_ue_groom_alembic


def test_export_ue_groom_alembic_multigroup_diameter_and_melanin(tmp_path: Path):
    rng = np.random.default_rng(15)
    # 16 guides (8 scalp group=0, 8 beard group=1) + 64 render strands (32 group=0, 32 group=1..5)
    g_pts = rng.uniform(-0.1, 0.1, size=(16, 8, 3)).astype(np.float32)
    g_pts[..., 2] += 1.60
    r_pts = rng.uniform(-0.1, 0.1, size=(64, 8, 3)).astype(np.float32)
    r_pts[..., 2] += 1.60

    g_grp = np.array([0] * 8 + [1] * 8, dtype=np.int32)
    r_grp = np.array([0] * 32 + [1] * 12 + [2] * 10 + [3] * 10, dtype=np.int32)
    # Pass physical fiber RADIUS (45 um) with width_is_diameter=False -> MUST export as 90 um = 0.009 cm diameter!
    g_rad = np.full((16,), 4.5e-5, dtype=np.float32)
    r_rad = np.full((64,), 4.5e-5, dtype=np.float32)
    g_mel = np.linspace(0.05, 0.85, 16, dtype=np.float32)
    r_mel = np.linspace(0.05, 0.85, 64, dtype=np.float32)

    abc_p = tmp_path / "test_multigroup.abc"
    res = export_ue_groom_alembic(
        abc_p,
        g_pts,
        r_pts,
        guide_uv=rng.uniform(0, 1, size=(16, 2)).astype(np.float32),
        render_uv=rng.uniform(0, 1, size=(64, 2)).astype(np.float32),
        guide_rgb=rng.uniform(0, 1, size=(16, 8, 3)).astype(np.float32),
        render_rgb=rng.uniform(0, 1, size=(64, 8, 3)).astype(np.float32),
        guide_group_id=g_grp,
        render_group_id=r_grp,
        guide_width_m=g_rad,
        render_width_m=r_rad,
        guide_melanin=g_mel,
        render_melanin=r_mel,
        guide_redness=np.full((16,), 0.35, dtype=np.float32),
        render_redness=np.full((64,), 0.35, dtype=np.float32),
        width_is_diameter=False,
    )
    assert abc_p.exists()
    raw = abc_p.read_bytes()
    assert raw[:5] == b"Ogawa"
    # Verify exact UE5 Groom attribute headers present in Ogawa archive
    for attr in (b"groom_guide", b"groom_group_id", b"groom_root_uv", b"groom_width", b"groom_color", b"groom_melanin", b"groom_redness", b"groom_version_major"):
        assert attr in raw, f"Missing {attr!r} in exported Alembic"
    assert res["guide_count"] == 16
    assert res["render_strand_count"] == 64
    assert res["group_ids"] == [0, 1, 2, 3]
    assert res["width_semantics"] == "diameter_cm"
    assert res["has_melanin_attr"] is True
    # Max diameter at root MUST be 2 * 45 um = 90 um = 0.0090 cm (not 0.0045 cm!)
    assert abs(res["width_cm_min_max"][1] - 0.009) < 1e-4

    # Determinism check: second export produces identical SHA-256 bytes!
    abc_p2 = tmp_path / "test_multigroup_2.abc"
    export_ue_groom_alembic(
        abc_p2, g_pts, r_pts,
        guide_group_id=g_grp, render_group_id=r_grp,
        guide_width_m=g_rad, render_width_m=r_rad, width_is_diameter=False,
    )
    abc_p3 = tmp_path / "test_multigroup_3.abc"
    export_ue_groom_alembic(
        abc_p3, g_pts, r_pts,
        guide_group_id=g_grp, render_group_id=r_grp,
        guide_width_m=g_rad, render_width_m=r_rad, width_is_diameter=False,
    )
    assert abc_p2.read_bytes() == abc_p3.read_bytes()


def test_ue5_coordinate_transform_det_and_scale(tmp_path: Path):
    """Verify Blender RH (-Y fwd, +Z up, meters) -> UE5 LH (+X fwd, +Y right, +Z up, cm) matches exact bounds."""
    # Single straight vertical strand from (x=0.05m, y=-0.10m, z=1.50m) to (x=0.05m, y=-0.10m, z=1.70m)
    st = np.array([[[0.05, -0.10, 1.50], [0.05, -0.10, 1.70]]], dtype=np.float32)
    abc_p = tmp_path / "coord_check.abc"
    export_ue_groom_alembic(abc_p, st)
    raw = abc_p.read_bytes()
    # Expected UE5 coords: (-y, -x, z)*100 = (+10.0, -5.0, 150.0) and (+10.0, -5.0, 170.0)
    expected_p = struct.pack("<6f", 10.0, -5.0, 150.0, 10.0, -5.0, 170.0)
    assert expected_p in raw

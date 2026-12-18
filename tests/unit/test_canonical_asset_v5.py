"""Goal 25 unit tests: Reusable `.cbhair` v3 canonical asset, v2->v3 migration, binding separation & semantic edits."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from moppet.hair.canonical_asset_v5 import (
    CanonicalGroomV5,
    CharacterGroomBinding,
    build_orthonormal_root_frames,
    comb_groom_zone,
    compute_mesh_topology_hash,
    edit_groom_color_material,
    edit_groom_part,
    edit_groom_zone_density,
    edit_groom_zone_length,
    load_canonical_groom_v3,
    load_character_binding,
    local_frames_to_world_curves,
    migrate_cbhair_v2_to_v3,
    save_canonical_groom_v3,
    save_character_binding,
    set_groom_simulation_weight,
    split_or_merge_groom_lock,
    trim_groom_hem,
    world_curves_to_local_frames,
)
from moppet.hair.hybrid_coupling import save_unified_cbhair_v2
from moppet.hair.physical_material import HairMaterialV5


def _make_sample_groom(G: int = 128, K: int = 8) -> CanonicalGroomV5:
    rng = np.random.default_rng(42)
    az = rng.uniform(-np.pi, np.pi, size=G).astype(np.float32)
    el = rng.uniform(0.1, 1.3, size=G).astype(np.float32)
    hc = np.array([0.0, -0.05, 1.58], dtype=np.float32)
    r = 0.095
    normals = np.stack([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)], axis=-1).astype(np.float32)
    roots = hc[None, :] + r * normals
    t = np.linspace(0.0, 1.0, K, dtype=np.float32)[None, :, None]
    # Smooth curved downward draped guides
    curves_w = roots[:, None, :] + 0.015 * normals[:, None, :] * t + np.array([0.0, 0.0, -0.14], np.float32) * (t ** 1.2)
    curves_w[:, 0, :] = roots
    frames = build_orthonormal_root_frames(roots, normals, hc)
    loc = world_curves_to_local_frames(curves_w, roots, frames)
    # Verify exact local <-> world roundtrip
    recon = local_frames_to_world_curves(loc, roots, frames)
    assert float(np.max(np.abs(recon - curves_w))) < 1e-5

    rest_len = np.linalg.norm(curves_w[:, 1:, :] - curves_w[:, :-1, :], axis=-1).sum(axis=-1).astype(np.float32)
    uv = np.stack([(az + np.pi) / (2.0 * np.pi), el / 1.5], axis=-1).astype(np.float32)
    zones = np.where(el > 0.9, 1, np.where(roots[:, 1] < hc[1] - 0.02, 0, 4)).astype(np.uint8)
    locks = (np.arange(G, dtype=np.int32) // 8).astype(np.int32)
    p_side = np.where(roots[:, 0] >= 0.0, 1, -1).astype(np.int8)

    return CanonicalGroomV5(
        style_name="test_bob_v5",
        archetype="draped",
        guide_id=np.arange(G, dtype=np.int32),
        guide_scalp_uv=uv,
        guide_anatomical_zone=zones,
        guide_primary_lock_id=locks,
        guide_part_side=p_side,
        guide_curves_local=loc,
        guide_rest_length_m=rest_len,
        guide_diameter_um=np.full(G, 64.0, dtype=np.float32),
        guide_curvature=np.full(G, 1.5, dtype=np.float32),
        guide_albedo_lin=np.full((G, 3), [0.58, 0.52, 0.42], dtype=np.float32),
        guide_roughness=np.full(G, 0.25, dtype=np.float32),
        guide_sim_stiffness=np.full(G, 0.45, dtype=np.float32),
        guide_sim_damping=np.full(G, 0.18, dtype=np.float32),
        guide_sim_weight=np.ones(G, dtype=np.float32),
        ref_guide_roots=roots,
        ref_guide_normals=normals,
        ref_head_center=hc,
        part_x_norm=0.22,
        has_part=True,
        part_type="left_side",
        material=HairMaterialV5(bsdf_model="CHIANG", melanin=0.07, mean_diameter_um=64.0),
    )


def test_cbhair_v3_roundtrip_migration_binding_invalidation_and_semantic_edits(tmp_path: Path) -> None:
    """Verify .cbhair v3 lossless roundtrip, v2->v3 migration, stale binding invalidation & all 8 semantic edits."""
    g = _make_sample_groom()
    v3_path = tmp_path / "style.cbhair"
    info = save_canonical_groom_v3(v3_path, g)
    assert info["n_guides"] == 128 and info["size_kb"] > 1.0

    g2 = load_canonical_groom_v3(v3_path)
    assert g2.compute_asset_hash() == g.compute_asset_hash()
    assert float(np.max(np.abs(g2.guide_curves_local - g.guide_curves_local))) == 0.0
    assert np.array_equal(g2.guide_primary_lock_id, g.guide_primary_lock_id)
    assert g2.material.bsdf_model == "CHIANG"

    # Legacy .cbhair v2 -> v3 migration & transparent load
    v2_path = tmp_path / "legacy_v2.cbhair"
    assert g.ref_guide_roots is not None and g.ref_guide_normals is not None and g.ref_head_center is not None
    frames = build_orthonormal_root_frames(g.ref_guide_roots, g.ref_guide_normals, g.ref_head_center)
    world_c = local_frames_to_world_curves(g.guide_curves_local, g.ref_guide_roots, frames)
    save_unified_cbhair_v2(
        v2_path,
        guide_ctrl=world_c,
        guide_roots=g.ref_guide_roots,
        guide_normals=g.ref_guide_normals,
        guide_uv=g.guide_scalp_uv,
        guide_albedo_lin=g.guide_albedo_lin,
        guide_roughness=g.guide_roughness,
        head_center=g.ref_head_center,
        part_x_m=0.02,
    )
    migrated_path = tmp_path / "migrated_v3.cbhair"
    migrate_cbhair_v2_to_v3(v2_path, migrated_path)
    gm = load_canonical_groom_v3(migrated_path)
    gm_auto = load_canonical_groom_v3(v2_path)
    assert len(gm.guide_id) == 128 and len(gm_auto.guide_id) == 128
    assert float(np.abs(gm.guide_rest_length_m - g.guide_rest_length_m).max()) < 1e-4

    # CharacterGroomBinding separation + automatic invalidation on groom edit OR topology change!
    faces_a = np.array([[0, 1, 2], [2, 3, 0]], dtype=np.int32)
    faces_b = np.array([[0, 1, 3], [1, 2, 3]], dtype=np.int32)
    bind = CharacterGroomBinding(
        character_id="target_A",
        asset_style_name=g.style_name,
        asset_hash=g.compute_asset_hash(),
        target_mesh_topology_hash=compute_mesh_topology_hash(faces_a, 4),
        target_n_verts=4,
        target_n_faces=2,
        guide_tri_idx=np.zeros(128, dtype=np.int32),
        guide_bary=np.tile(np.array([[1 / 3, 1 / 3, 1 / 3]], np.float32), (128, 1)),
        guide_rest_roots_world=g.ref_guide_roots,
        guide_rest_frames=frames,
        guide_retargeted_world=world_c,
    )
    b_path = tmp_path / "target_A.cbbind"
    save_character_binding(b_path, bind)
    bind_ld = load_character_binding(b_path)
    ok, _ = bind_ld.is_valid_for(g2, faces_a, 4)
    assert ok
    ok_topo, why_topo = bind_ld.is_valid_for(g2, faces_b, 4)
    assert not ok_topo and "topology_hash_mismatch" in why_topo

    # All 8 semantic authoring edits operate cleanly & invalidate old binding automatically!
    g_part = edit_groom_part(g2, -0.35)
    assert g_part.part_type == "right_side"
    ok_edit, why_edit = bind_ld.is_valid_for(g_part, faces_a, 4)
    assert not ok_edit and "asset_hash_mismatch" in why_edit

    g_len = edit_groom_zone_length(g2, [1], 1.25)
    m_crown = g2.guide_anatomical_zone == 1
    assert float(g_len.guide_rest_length_m[m_crown].mean()) > float(g2.guide_rest_length_m[m_crown].mean()) * 1.20

    g_den = edit_groom_zone_density(g2, [0], 0.5)
    assert float(g_den.regional_density_uv.min()) <= 0.55

    g_col = edit_groom_color_material(g2, melanin=0.78, roughness=0.33)
    assert g_col.material.bsdf_model == "HUANG" and abs(g_col.material.roughness - 0.33) < 1e-4

    g_comb = comb_groom_zone(g2, [4], (1.0, 0.0, 0.0), strength=0.30)
    # Comb MUST preserve exact arc length!
    assert float(np.abs(np.linalg.norm(np.diff(g_comb.guide_curves_local, axis=1), axis=-1).sum(-1) - g2.guide_rest_length_m).max()) < 1e-4

    g_trim = trim_groom_hem(g2, 0.025)
    assert float(g_trim.guide_rest_length_m.mean()) < float(g2.guide_rest_length_m.mean()) - 0.015

    n_locks_0 = len(np.unique(g2.guide_primary_lock_id))
    g_split = split_or_merge_groom_lock(g2, 0, op="split")
    assert len(np.unique(g_split.guide_primary_lock_id)) == n_locks_0 + 1
    g_merge = split_or_merge_groom_lock(g2, 0, op="merge", merge_target_id=1)
    assert len(np.unique(g_merge.guide_primary_lock_id)) == n_locks_0 - 1

    g_sim = set_groom_simulation_weight(g2, [1], stiffness=0.90, damping=0.30, sim_weight=0.50)
    assert abs(float(g_sim.guide_sim_stiffness[m_crown].mean()) - 0.90) < 1e-4

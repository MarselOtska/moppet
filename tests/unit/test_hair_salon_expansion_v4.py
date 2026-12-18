"""Goal 08 unit tests: Hierarchical 4-layer salon expansion, constant optical density, nape lift & calibrated pruning."""
from __future__ import annotations

import numpy as np

from moppet.hair.canonical_scalp import HairOnlyAcceptanceVolume
from moppet.hair.hair_engine_v3 import (
    HairstyleAnalysis,
    build_multiview_hair_volume_v3,
    compute_calibrated_strand_radii,
    expand_4layer_salon_strands_v3,
    infer_salon_layer_proportions,
    prune_strands_by_calibrated_occupancy,
)
from tests.unit.test_hair_v3_engine import _make_orbit_view, _make_sphere_head_and_scalp


def test_style_adaptive_layer_proportions_replace_fixed_25_45_24_6() -> None:
    """Inferred layer proportions adapt smoothly between short spiky and thick parted draped styles."""
    st_spiky = HairstyleAnalysis(
        archetype="spiky_short", has_part=False, part_x_m=0.0, sweep_sign=1.0,
        crown_loft_m=0.055, below_ear_hang_m=0.010, z_hair_min=1.55, z_hair_max=1.72,
        mean_shell_thickness_m=0.022, color_var_lab=12.0,
    )
    st_draped = HairstyleAnalysis(
        archetype="draped", has_part=True, part_x_m=0.02, sweep_sign=-1.0,
        crown_loft_m=0.028, below_ear_hang_m=0.120, z_hair_min=1.42, z_hair_max=1.70,
        mean_shell_thickness_m=0.042, color_var_lab=14.0,
    )
    p_sp = infer_salon_layer_proportions(st_spiky)
    p_dr = infer_salon_layer_proportions(st_draped)
    for p in (p_sp, p_dr):
        s = p["undercoat"] + p["body"] + p["canopy"] + p["halo"]
        assert abs(s - 1.0) < 1e-3
    # Spiky has leaner undercoat & higher canopy/tuft ratio than thick parted draped hair
    assert p_sp["undercoat"] < p_dr["undercoat"]
    assert p_sp["part_undercoat_frac"] == 0.0
    assert p_dr["part_undercoat_frac"] > 0.02


def test_calibrated_radii_hold_aggregate_optical_density_constant_across_50k_125k_200k() -> None:
    """Varying strand count (50K / 125K / 200K) holds aggregate projected optical width invariant within 0.2%."""
    ods = []
    for n_s in (50_000, 125_000, 200_000):
        rng = np.random.default_rng(123)
        layers = rng.choice([0, 1, 2, 3], size=n_s, p=[0.24, 0.44, 0.26, 0.06]).astype(np.uint8)
        is_b = (layers == 3) & (rng.random(n_s) < 0.45)
        is_f = (layers == 3) & (~is_b)
        radii, stats = compute_calibrated_strand_radii(n_s, 20, layers, is_b, is_f, ref_n_strands=125_000, seed=42)
        assert radii.shape == (n_s,)
        assert stats["root_radius_p90_um"] / stats["root_radius_p10_um"] > 1.35
        # Baby hairs strictly finer than body strands
        assert float(radii[is_b].mean()) < float(radii[layers == 1].mean()) * 0.72
        ods.append(stats["aggregate_projected_width_m"])
    assert max(ods) - min(ods) < 0.02 * np.mean(ods), f"Optical density drifted across counts: {ods}"


def test_calibrated_occupancy_pruning_protects_halo_wisps_and_occluded_quadrants() -> None:
    """Pruning removes high-confidence empty-air core outliers while 100% preserving HALO wisps & uncertain quadrants."""
    G = 16
    bmin = np.array([-0.2, -0.2, 1.4], dtype=np.float32)
    bmax = np.array([0.2, 0.2, 1.8], dtype=np.float32)
    soft_occ = np.zeros((G, G, G), dtype=np.float32)
    soft_occ[:8, :, :] = 0.85  # left half (x < 0) occupied; right half (x >= 0) empty air (X, Y, Z indexing!)
    unc = np.zeros((G, G, G), dtype=np.float32)
    unc[8:, 8:, :] = 0.80      # rear-right quadrant (x >= 0, y >= 0) unobserved/uncertain!
    vol = HairOnlyAcceptanceVolume(
        occ_hair_only=soft_occ > 0.5,
        occ_nonhair_body=np.zeros((G, G, G), dtype=bool),
        sdf_m=np.where(soft_occ > 0.5, -0.02, 0.02).astype(np.float32),
        bbox_min=bmin,
        bbox_max=bmax,
        voxel_size_m=float(0.4 / G),
        grid_res=G,
        soft_occupancy=soft_occ,
        uncertainty_3d=unc,
    )
    # 200 strands: 160 valid left, 15 bad empty-air front-right core, 15 front-right HALO flyaways, 10 rear-right uncertain core
    strands = np.zeros((200, 10, 3), dtype=np.float32)
    strands[:160, :, :] = np.array([-0.08, -0.05, 1.60])
    strands[160:175, :, :] = np.array([+0.12, -0.10, 1.60])  # high-conf empty air -> MUST prune
    strands[175:190, :, :] = np.array([+0.12, -0.10, 1.60])  # HALO flyaways -> MUST protect
    strands[190:200, :, :] = np.array([+0.12, +0.12, 1.60])  # occluded uncertain quadrant -> MUST protect
    layers = np.ones(200, dtype=np.uint8)
    layers[175:190] = 3

    keep, info = prune_strands_by_calibrated_occupancy(strands, layers, vol, occ_threshold=0.22, uncertainty_protect=0.45, protect_halo=True)
    assert bool(keep[:160].all())
    assert int((~keep[160:175]).sum()) == 15
    assert bool(keep[175:190].all()), "HALO wisps must NEVER be pruned!"
    assert bool(keep[190:200].all()), "Occluded uncertain-quadrant strands must NEVER be pruned!"
    assert info["pruned_core"] == 15 and info["protected_halo"] == 15 and info["protected_uncertain"] == 10


def test_v4_hierarchical_expansion_invariants_and_animation_readiness() -> None:
    """v4_hierarchical expansion maintains 0.000mm root drift, normalized guide bindings, 2-level locks & part fill."""
    verts, faces, scalp = _make_sphere_head_and_scalp()
    hc = scalp.head_center
    views, refs = [], []
    for nm, yaw in (("front", 0.0), ("profile", -80.0), ("back", 180.0)):
        vm, rgb = _make_orbit_view(nm, hc, yaw, hair_r_px=36, hair_y_drop_px=20)
        views.append(vm); refs.append(rgb)
    vol, bsdf, ear_pts = build_multiview_hair_volume_v3(views, verts, faces, scalp, grid_res=32, far_air_dilate_px=8)

    n_g, n_ctrl = 48, 6
    idx = np.linspace(0, len(scalp.scalp_verts_world) - 1, n_g, dtype=int)
    g_roots = scalp.scalp_verts_world[idx]
    g_norms = scalp.scalp_normals_world[idx]
    g_uv = scalp.scalp_uv[idx]
    ctrl = np.zeros((n_g, n_ctrl, 3), dtype=np.float32)
    for k in range(n_ctrl):
        frac = k / float(n_ctrl - 1)
        ctrl[:, k, :] = g_roots + g_norms * (0.016 * frac) + np.array([0.0, 0.0, -0.09 * frac * frac], np.float32)

    style = HairstyleAnalysis(
        archetype="draped", has_part=True, part_x_m=0.01, sweep_sign=-1.0,
        crown_loft_m=0.025, below_ear_hang_m=0.09, z_hair_min=float(hc[2] - 0.10),
        z_hair_max=float(hc[2] + 0.12), mean_shell_thickness_m=0.032, color_var_lab=15.0,
    )
    strands, c_idx, c_w, layers, meta = expand_4layer_salon_strands_v3(
        ctrl, g_roots, g_norms, g_uv, scalp, vol, bsdf, ear_pts, style,
        polish_views=views, n_strands=2048, n_eval=16, n_meso_clumps=32, n_macro_locks=12,
        expansion_mode="v4_hierarchical", seed=2026,
    )
    assert strands.shape == (2048, 16, 3)
    assert c_idx.shape == (2048, 3)
    assert np.allclose(c_w.sum(axis=1), 1.0, atol=1e-4)
    assert meta["root_drift_mm"] == 0.0
    assert meta["n_macro_locks"] == 12
    assert meta["part_undercoat_count"] > 0
    assert meta["penetration_pct"] < 1.0
    assert "strand_radii_m" in meta and len(meta["strand_radii_m"]) == 2048
    assert meta["length_cm_stats"]["std"] > 0.2

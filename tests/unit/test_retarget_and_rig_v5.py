"""Goals 26 & 27 unit tests: Cross-topology scalp registration, constrained retargeting, anatomy rejection & rig/facial deformation."""
from __future__ import annotations

import numpy as np
import pytest

from moppet.hair.canonical_asset_v5 import (
    CanonicalGroomV5,
    build_orthonormal_root_frames,
    world_curves_to_local_frames,
)
from moppet.hair.physical_material import HairMaterialV5
from moppet.hair.retarget_groom import (
    IncompatibleAnatomyError,
    bind_points_to_mesh_barycentric,
    extract_anatomical_head_landmarks,
    retarget_canonical_groom_to_target,
)
from moppet.hair.rig_deformation import (
    apply_procedural_facial_and_skeletal_pose,
    bind_facial_hair_to_mesh,
    build_bone_chain_proxy_rig,
    deform_child_strands_from_guides,
    deform_facial_hair_expression,
    deform_guides_surface_bound,
)


def _build_uv_ellipsoid_head(
    n_lat: int,
    n_lon: int,
    *,
    rx: float = 0.082,
    ry: float = 0.098,
    rz: float = 0.112,
    center: tuple[float, float, float] = (0.0, -0.04, 1.58),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight clean-room cranial ellipsoid mesh with arbitrary `(n_lat, n_lon)` topology."""
    cx, cy, cz = center
    lats = np.linspace(-0.48 * np.pi, 0.48 * np.pi, n_lat)
    lons = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    verts = []
    for lat in lats:
        cl, sl = np.cos(lat), np.sin(lat)
        for lon in lons:
            verts.append([cx + rx * cl * np.sin(lon), cy - ry * cl * np.cos(lon), cz + rz * sl])
    # Add exact north/south pole caps
    idx_south = len(verts); verts.append([cx, cy, cz - rz])
    idx_north = len(verts); verts.append([cx, cy, cz + rz])
    v = np.asarray(verts, dtype=np.float32)

    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j; b = i * n_lon + jn
            c = (i + 1) * n_lon + jn; d = (i + 1) * n_lon + j
            faces.append([a, b, c])
            faces.append([a, c, d])
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([idx_south, jn, j])
        top0 = (n_lat - 1) * n_lon
        faces.append([idx_north, top0 + j, top0 + jn])
    f = np.asarray(faces, dtype=np.int32)
    hw = np.ones(len(v), dtype=np.float32)
    return v, f, hw


def _make_canonical_bob(G: int = 192, K: int = 8) -> CanonicalGroomV5:
    rng = np.random.default_rng(123)
    # Uniform scalp UV distribution over canonical dome
    u = rng.uniform(0.08, 0.92, size=G).astype(np.float32)
    v = rng.uniform(0.12, 0.92, size=G).astype(np.float32)
    az = (u - 0.5) * 2.0 * np.pi
    el = (v - 0.1) * 1.35
    hc = np.array([0.0, -0.04, 1.58], dtype=np.float32)
    norms = np.stack([np.cos(el) * np.sin(az), -np.cos(el) * np.cos(az), np.sin(el)], axis=-1).astype(np.float32)
    roots = hc[None, :] + 0.095 * norms
    t = np.linspace(0.0, 1.0, K, dtype=np.float32)[None, :, None]
    curves_w = roots[:, None, :] + 0.018 * norms[:, None, :] * t + np.array([0.0, 0.0, -0.13], np.float32) * (t ** 1.15)
    curves_w[:, 0, :] = roots
    frames = build_orthonormal_root_frames(roots, norms, hc)
    loc = world_curves_to_local_frames(curves_w, roots, frames)
    rlen = np.linalg.norm(curves_w[:, 1:, :] - curves_w[:, :-1, :], axis=-1).sum(axis=-1).astype(np.float32)
    return CanonicalGroomV5(
        style_name="unit_bob",
        archetype="draped",
        guide_id=np.arange(G, dtype=np.int32),
        guide_scalp_uv=np.stack([u, v], axis=-1),
        guide_anatomical_zone=np.ones(G, dtype=np.uint8),
        guide_primary_lock_id=(np.arange(G, dtype=np.int32) // 12),
        guide_part_side=np.where(u >= 0.55, 1, -1).astype(np.int8),
        guide_curves_local=loc,
        guide_rest_length_m=rlen,
        guide_diameter_um=np.full(G, 65.0, dtype=np.float32),
        guide_curvature=np.full(G, 1.2, dtype=np.float32),
        guide_albedo_lin=np.full((G, 3), [0.58, 0.52, 0.42], dtype=np.float32),
        guide_roughness=np.full(G, 0.25, dtype=np.float32),
        guide_sim_stiffness=np.full(G, 0.45, dtype=np.float32),
        guide_sim_damping=np.full(G, 0.18, dtype=np.float32),
        guide_sim_weight=np.ones(G, dtype=np.float32),
        has_part=True,
        part_type="left_side",
        part_x_norm=0.10,
        material=HairMaterialV5(bsdf_model="CHIANG", melanin=0.08, mean_diameter_um=65.0),
    )


def test_cross_topology_retargeting_anatomy_rejection_and_rig_deformation() -> None:
    """Goals 26 & 27: Cross-topology transfer (<=0.1mm root, <=2% P95 length), extreme rejection, skeletal + jaw/smile beard rig."""
    # 1. Explicit rejection of extreme non-humanoid geometry (flat pancake / giant sphere!)
    v_bad, f_bad, _ = _build_uv_ellipsoid_head(16, 24, rx=0.35, ry=0.06, rz=0.09)
    with pytest.raises(IncompatibleAnatomyError):
        extract_anatomical_head_landmarks(v_bad, f_bad)

    # 2. Cross-topology retargeting onto a DIFFERENT mesh topology & shape (wider, taller skull, shifted origin!)
    groom = _make_canonical_bob()
    v_tgt, f_tgt, hw_tgt = _build_uv_ellipsoid_head(28, 44, rx=0.092, ry=0.105, rz=0.122, center=(0.05, 0.02, 1.66))
    res = retarget_canonical_groom_to_target(
        groom, character_id="target_diff_topo", target_verts=v_tgt, target_faces=f_tgt,
        target_head_weight=hw_tgt, source_topology_hash="other_topo_hash", n_child_strands=2048, seed=7,
    )
    aud = res["audit"]
    bind = res["binding"]
    assert aud["registration_method"] == "cross_topology_landmark_uv"
    assert aud["max_root_error_mm"] <= 0.1
    assert aud["p95_length_error_pct"] <= 2.0
    assert aud["guide_interior_penetrations"] == 0

    # 3. Goal 27: Skeletal head turn + tilt + jaw-open + smile deformation on retargeted scalp groom!
    hc_t = res["landmarks"].head_center
    v_pose = apply_procedural_facial_and_skeletal_pose(
        v_tgt, hc_t, head_yaw_deg=35.0, head_pitch_deg=-12.0, head_roll_deg=8.0,
        jaw_open_deg=18.0, smile_weight=0.8, cheek_stretch=0.5, head_weight=hw_tgt,
    )
    anim_g, anim_r, dR, g_aud = deform_guides_surface_bound(
        bind.guide_retargeted_world, v_tgt, v_pose, f_tgt, bind.guide_tri_idx, bind.guide_bary,
    )
    assert g_aud["root_drift_max_mm"] <= 0.05
    assert g_aud["length_drift_max_pct"] <= 0.1
    assert g_aud["min_frame_det"] > 0.99

    g_exp = res["groom_expanded"]
    assert bind.strand_tri_idx is not None and bind.strand_bary is not None
    anim_s, s_aud = deform_child_strands_from_guides(
        g_exp["strands"], bind.guide_retargeted_world, anim_g,
        g_exp["child_guide_idx"], g_exp["child_guide_w"],
        v_tgt, v_pose, f_tgt, bind.strand_tri_idx, bind.strand_bary, guide_delta_rot=dR,
    )
    assert s_aud["child_root_drift_max_mm"] <= 0.05
    assert np.isfinite(anim_s).all()

    # 4. Separate facial hair (beard) rig binding across jaw-open & smile (0 mouth cavity crossings!)
    rng = np.random.default_rng(99)
    # Place 256 whiskers on lower anterior jaw/cheek of v_tgt
    jaw_mask = (v_tgt[:, 1] < hc_t[1] - 0.03) & (v_tgt[:, 2] < hc_t[2] - 0.03) & (v_tgt[:, 2] > hc_t[2] - 0.10)
    j_pts = v_tgt[jaw_mask]
    sel = j_pts[rng.integers(0, len(j_pts), size=256)]
    out_j = sel - hc_t[None, :]
    out_j /= np.maximum(np.linalg.norm(out_j, axis=-1, keepdims=True), 1e-6)
    t_b = np.linspace(0.0, 1.0, 6, dtype=np.float32)[None, :, None]
    beard_st = sel[:, None, :] + 0.014 * out_j[:, None, :] * t_b + np.array([0.0, 0.0, -0.008], np.float32) * t_b
    f_bind, _, _ = bind_facial_hair_to_mesh(beard_st, v_tgt, f_tgt, character_id="target_diff_topo", region_name="beard")
    mouth_c = hc_t + np.array([0.0, -0.095, -0.052], dtype=np.float32)
    anim_beard, b_aud = deform_facial_hair_expression(
        f_bind, v_tgt, v_pose, f_tgt, mouth_center_world=mouth_c, mouth_opening_radius_m=0.018,
    )
    assert b_aud["root_drift_max_mm"] <= 0.05
    assert b_aud["mouth_cavity_crossings"] == 0
    assert np.isfinite(anim_beard).all()

    # 5. Optional bone-chain proxy rig for bone-only / hair-card runtimes
    proxy = build_bone_chain_proxy_rig(bind.guide_retargeted_world, groom.guide_primary_lock_id, n_chains=12, joints_per_chain=5)
    assert proxy["n_chains"] == 12 and proxy["total_bones"] == 60


def test_bind_points_to_mesh_barycentric_fine_scale_and_collinear_triangles() -> None:
    """Regression for issue #1: fine-scale triangles (< 1 mm) and collinear triangles must not collapse to vertex A."""
    import itertools

    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    _, bary, pt, _ = bind_points_to_mesh_barycentric(np.array([[1.0, 1.0, 2.0]]) / 8192.0, v / 2048.0, faces)
    np.testing.assert_array_equal(bary, [[0.5, 0.25, 0.25]])
    np.testing.assert_array_equal(pt, np.array([[1.0, 1.0, 0.0]]) / 8192.0)

    # Full exact dyadic grid across fine scales 2^-8 .. 2^-13, all 6 winding/vertex orders, and plane offsets
    w = np.array([(i, j, 16 - i - j) for i in range(17) for j in range(17 - i)]) / 16.0
    for n, order, z in itertools.product(range(8, 14), itertools.permutations(range(3)), (-1, 0, 1)):
        s = 2.0 ** -n
        target = w @ (v * s)
        _, weights, pts, _ = bind_points_to_mesh_barycentric(target + [0.0, 0.0, z * s], v * s, np.array([order], dtype=np.int32))
        np.testing.assert_array_equal(pts, target.astype(np.float32))
        np.testing.assert_array_equal(weights, w[:, order].astype(np.float32))

    # Collinear degenerate triangle should project onto its edge instead of collapsing to vertex A
    v_col = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    _, b_col, p_col, _ = bind_points_to_mesh_barycentric(np.array([[1.5, 0.25, 0.0]]), v_col, faces)
    np.testing.assert_allclose(p_col, [[1.5, 0.0, 0.0]], atol=1e-6)
    assert np.isclose(b_col.sum(), 1.0, atol=1e-6) and np.all(b_col >= 0.0)

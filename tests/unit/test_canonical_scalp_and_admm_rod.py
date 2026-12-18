"""Clean-room unit tests for Canonical Scalp UV, 3D Hair-Only Volume, HAAR Clumping, SAFE-Hair Decoding, and Sag-Free ADMM Cosserat Rods."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from moppet.hair.admm_cosserat_rod import (
    CosseratHairConfig,
    augmented_darboux_torch,
    build_disjoint_mate_pairs,
    compute_bishop_frames_torch,
    initialize_sag_free_cosserat_rods,
    measure_motion_realism_metrics,
    project_capsule_coulomb_friction_torch,
    simulate_admm_cosserat_guides_torch,
)
from moppet.hair.canonical_scalp import (
    CalibratedViewMask,
    build_canonical_scalp_map,
    build_hair_only_acceptance_volume,
    cranial_points_to_canonical_uv,
    extract_topological_ear_pinna,
    load_canonical_scalp_template_v2,
    point_to_scalp_surface_distance,
    rasterize_mesh_region_mask,
    refine_hair_skin_masks_from_rgb,
    refine_hair_skin_masks_v2,
    sample_canonical_follicles,
    save_canonical_scalp_template_v2,
)
from moppet.hair.hair_mesh import (
    build_compact_hair_mesh,
    build_scalp_child_binding,
    compute_haar_tangent_alpha,
    compute_safe_hair_validity_priors_torch,
    decode_safe_hair_follicle_strands_torch,
    expand_guides_to_strands_torch,
)
from moppet.hair.physics_teacher import synthesize_head_motion_clip


def _make_synthetic_head_sphere(n_lat: int = 24, n_lon: int = 36) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight cranial ellipsoid (Z-up, -Y front, +X left) centered at (0, -0.06, 1.58)."""
    center = np.array([0.0, -0.06, 1.58], dtype=np.float32)
    radii = np.array([0.082, 0.100, 0.108], dtype=np.float32)
    verts = []
    for i in range(n_lat):
        theta = math.pi * (i + 0.5) / n_lat  # (0, pi)
        for j in range(n_lon):
            phi = 2.0 * math.pi * j / n_lon
            x = math.sin(theta) * math.cos(phi) * radii[0]
            y = math.sin(theta) * math.sin(phi) * radii[1]
            z = math.cos(theta) * radii[2]
            verts.append(center + np.array([x, y, z], dtype=np.float32))
    verts_arr = np.asarray(verts, dtype=np.float32)
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            faces.append([a, c, b])
            faces.append([b, c, d])
    faces_arr = np.asarray(faces, dtype=np.int32)
    head_w = np.ones(len(verts_arr), dtype=np.float32)
    return verts_arr, faces_arr, head_w


def _make_synthetic_bob_guides(n_guides: int = 24, k_pts: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Build curved head-local guide strands around a synthetic head sphere."""
    rng = np.random.default_rng(7)
    guides = np.zeros((n_guides, k_pts, 3), dtype=np.float32)
    sides = np.zeros(n_guides, dtype=np.int8)
    for i in range(n_guides):
        az = (2.0 * math.pi * i) / n_guides
        el = 0.55 + 0.25 * math.sin(i * 1.7)
        r0 = np.array([0.085 * math.cos(el) * math.sin(az), 0.095 * math.cos(el) * math.cos(az), 0.095 * math.sin(el)])
        guides[i, 0] = r0
        sides[i] = 1 if r0[0] >= 0 else -1
        for k in range(1, k_pts):
            t = k / float(k_pts - 1)
            # Curve outward slightly then hang cleanly downward under gravity
            out_r = 0.015 * math.sin(min(t * 2.2, math.pi * 0.5))
            rad_dir = np.array([math.sin(az), math.cos(az), 0.0])
            guides[i, k] = r0 + rad_dir * (out_r + 0.012 * t) + np.array([0.0, 0.0, -0.16 * t])
    return guides, sides


def test_canonical_scalp_uv_and_follicle_sampling() -> None:
    verts, faces, hw = _make_synthetic_head_sphere()
    scalp = build_canonical_scalp_map(verts, faces, hw, views=None, uv_resolution=64, symmetry=True)

    assert len(scalp.scalp_verts_world) > 100
    assert len(scalp.scalp_faces) > 100
    assert scalp.uv_occupancy_grid.shape == (64, 64)
    assert scalp.scalp_uv.min() >= 0.0 and scalp.scalp_uv.max() <= 1.0
    assert scalp.scalp_surface_area_cm2 > 150.0

    # Front face (y < -0.12, z < 1.58) must NEVER be included in canonical scalp!
    front_face_pts = scalp.scalp_verts_world[
        (scalp.scalp_verts_world[:, 1] < -0.12) & (scalp.scalp_verts_world[:, 2] < 1.58)
    ]
    assert len(front_face_pts) == 0

    # Stratified guide follicle sampling stays strictly on scalp triangles (d_head == 0)
    roots, norms, uvs = sample_canonical_follicles(scalp, 64, seed=42, stratified_guides=True)
    assert roots.shape == (64, 3)
    assert norms.shape == (64, 3)
    assert uvs.shape == (64, 2)
    assert np.allclose(np.linalg.norm(norms, axis=1), 1.0, atol=1e-4)

    # Lambert azimuthal projection maps crown zenith (+Z) to UV center (0.5, 0.5)
    zenith_uv = cranial_points_to_canonical_uv(np.array([[0.0, -0.06, 1.70]]), np.array([0.0, -0.06, 1.58]))
    assert np.allclose(zenith_uv[0], [0.5, 0.5], atol=1e-3)


def test_hair_only_volume_visibility_aware_carving_and_sdf_grad() -> None:
    verts, faces, hw = _make_synthetic_head_sphere()
    scalp = build_canonical_scalp_map(verts, faces, hw, views=None, uv_resolution=32)

    # Create a front camera looking from y = -1.0 toward +Y (head center at [0, -0.06, 1.58])
    W, H = 96, 96
    K = np.array([[260.0, 0.0, 48.0], [0.0, 260.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera looks along +Y in world -> cam Z = +Y_world, cam X = +X_world, cam Y = -Z_world
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    cam_pos = np.array([0.0, -0.85, 1.58], dtype=np.float64)
    t = -R @ cam_pos

    # Hair mask covers upper half + sides; center lower face is skin only; bare_depth = 0.72m at center (occluding back!)
    yy, xx = np.mgrid[0:H, 0:W]
    hair_mask = ((yy < 44) | (np.abs(xx - 48) > 16)).astype(np.float32)
    skin_mask = ((yy >= 44) & (np.abs(xx - 48) <= 16)).astype(np.float32)
    bare_depth = np.full((H, W), 10.0, dtype=np.float32)
    bare_depth[(np.abs(xx - 48) <= 22) & (np.abs(yy - 48) <= 28)] = 0.72  # head front at y=-0.13 => z_cam=0.72

    vw = CalibratedViewMask(
        name="front", K=K, R=R, t=t, width=W, height=H,
        hair_mask=hair_mask, skin_mask=skin_mask, bare_depth=bare_depth,
    )
    vol = build_hair_only_acceptance_volume([vw], verts, faces, scalp, grid_res=32)
    assert vol.occ_hair_only.sum() > 50

    # Pure-NumPy Surface Nets extracts a clean non-empty triangle mesh without skimage!
    mc_v, mc_f = vol.extract_isosurface_mesh(level_m=0.0, smooth_iters=2)
    assert len(mc_v) > 50 and len(mc_f) > 50

    # Differentiable SDF query produces finite gradients w.r.t. 3D query points
    q = torch.tensor([[0.0, -0.06, 1.72], [0.0, -0.18, 1.55]], dtype=torch.float32, requires_grad=True)
    s = vol.signed_distance_torch(q)
    s.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert float(q.grad.norm()) > 0.0


def test_haar_clumping_parallel_transport_and_safe_hair_decoding() -> None:
    verts, faces, hw = _make_synthetic_head_sphere()
    scalp = build_canonical_scalp_map(verts, faces, hw, views=None, uv_resolution=32)
    guides_loc, sides = _make_synthetic_bob_guides(n_guides=24, k_pts=12)
    hc = np.array([0.0, -0.06, 1.58], dtype=np.float32)

    # HAAR Eq. (4) check: identical parallel guides -> low alpha (smooth blend); diverging guides -> high alpha (lock isolation!)
    g_left = guides_loc[0].copy()
    g_right = guides_loc[0].copy()
    g_left[:, 0] += np.linspace(0.0, 0.12, len(g_left))
    g_right[:, 0] -= np.linspace(0.0, 0.12, len(g_right))
    g_pair = np.stack([g_left, g_left, g_right], axis=0)
    a_parallel = compute_haar_tangent_alpha(g_pair, np.array([[0, 1]]))
    a_diverging = compute_haar_tangent_alpha(g_pair, np.array([[0, 2]]))
    assert a_parallel[0] < 0.05
    assert a_diverging[0] > 0.55

    # CompactHairMesh + HAAR binding + parallel-transported swing-quaternion dynamic expansion
    mesh = build_compact_hair_mesh(
        guides_loc + hc[None, None, :], hc, scalp.scalp_verts_world, scalp.scalp_faces,
        guide_side=sides, scalp_weights=scalp.scalp_tri_weights, n_guide_pts=12, default_n_strands=500,
    )
    binding = build_scalp_child_binding(mesh, n_strands=500, device="cpu", use_haar_clumping=True)
    assert binding.haar_alpha is not None and binding.follicle_id is not None

    g_rest_t = torch.from_numpy(mesh.guide_rest)
    g_bent_t = g_rest_t.clone()
    g_bent_t[:, 1:, 0] += 0.04 * torch.linspace(0.0, 1.0, 11).view(1, -1)
    strands_dyn, rr, rt = expand_guides_to_strands_torch(
        g_bent_t, binding, head_center=hc, rest_guides_local=g_rest_t, n_pts=16,
    )
    assert strands_dyn.shape == (500, 16, 3)
    assert torch.isfinite(strands_dyn).all()
    # Exact 0.000mm root pin!
    expected_roots = binding.child_roots_local + torch.from_numpy(hc).view(1, 3)
    assert torch.allclose(strands_dyn[:, 0, :], expected_roots, atol=1e-5)

    # SAFE-Hair Eq. (7-8) forward-integrated persistent follicle decoder + validity priors
    roots = torch.from_numpy(mesh.guide_rest[:, 0, :])
    l_raw = torch.zeros(24, requires_grad=True)
    a_log = torch.zeros(24, 11, requires_grad=True)
    d_raw = torch.randn(24, 11, 3, requires_grad=True)
    pts, u_dirs, tot_len = decode_safe_hair_follicle_strands_torch(roots, l_raw, a_log, d_raw)
    assert torch.allclose(pts[:, 0, :], roots, atol=1e-6)
    assert torch.allclose(torch.linalg.norm(u_dirs, dim=-1), torch.ones(24, 11), atol=1e-5)
    priors = compute_safe_hair_validity_priors_torch(pts, u_dirs, torch.nn.functional.normalize(roots, dim=-1))
    (priors["loss_attach"] + priors["loss_bend"] + pts.pow(2).mean()).backward()
    assert l_raw.grad is not None and a_log.grad is not None and d_raw.grad is not None


def test_sag_free_admm_cosserat_rod_zero_sag_and_lock_separation() -> None:
    guides_loc, sides = _make_synthetic_bob_guides(n_guides=24, k_pts=12)
    hc = np.array([0.0, -0.06, 1.58], dtype=np.float32)
    cfg = CosseratHairConfig(fps=60.0, substeps=3, admm_iters=4)

    # 1. Disjoint paired mates have degree <= 1 (never couple whole scalp into a rigid slab!)
    ma, mb, gaps = build_disjoint_mate_pairs(guides_loc, sides, max_root_gap_m=0.06, min_tangent_cos=0.5)
    if len(ma) > 0:
        all_paired = np.concatenate([ma, mb])
        assert len(all_paired) == len(np.unique(all_paired)), "Mates must be strictly disjoint!"

    # 2. Sag-Free Initialization + Bishop Augmented Darboux check
    sf = initialize_sag_free_cosserat_rods(guides_loc, cfg, device="cpu")
    assert sf.omega0_rest.shape == (24, 10, 4)
    q_b = compute_bishop_frames_torch(torch.from_numpy(guides_loc))
    om_b = augmented_darboux_torch(q_b, sf.rest_lens)
    assert torch.isfinite(om_b).all()

    # 3. Full simulation: rest clip + wind clip with ZERO world springs!
    cl_rest = synthesize_head_motion_clip("rest", n_frames=20, fps=60.0, seed=0)
    cl_wind = synthesize_head_motion_clip("wind_gust", n_frames=20, fps=60.0, seed=5, intensity=1.2)
    pos_hist, vel_hist, _ = simulate_admm_cosserat_guides_torch(
        guides_loc, [cl_rest, cl_wind], head_center=hc, guide_side=sides, cfg=cfg, device="cpu",
    )
    assert torch.isfinite(pos_hist).all() and torch.isfinite(vel_hist).all()

    metrics = measure_motion_realism_metrics(guides_loc, pos_hist[0].numpy(), pos_hist[1].numpy())
    assert metrics["root_drift_mm"] < 1e-4, f"Root drifted: {metrics}"
    assert metrics["static_rest_sag_mean_mm"] < 0.5, f"Sag-free rest sagged: {metrics}"
    assert metrics["mean_stretch_err_pct"] < 0.5, f"Stretch error too high: {metrics}"
    assert metrics["mean_tip_sway_mm"] > 2.0, f"Hair did not move in wind: {metrics}"
    assert metrics["lock_separation_index"] > 0.25, f"Locks moved as rigid block: {metrics}"

    # 4. Coulomb friction capsule collision pushout guarantees 0.0mm skull penetration
    pts_in = torch.tensor([[[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]]], dtype=torch.float32)
    cap_a = torch.tensor([[0.0, 0.0, -0.05]], dtype=torch.float32)
    cap_b = torch.tensor([[0.0, 0.0, 0.05]], dtype=torch.float32)
    cap_r = torch.tensor([0.08], dtype=torch.float32)
    pts_out = project_capsule_coulomb_friction_torch(pts_in, pts_in, cap_a, cap_b, cap_r, margin_m=0.002, mu=0.2)
    assert float(torch.linalg.norm(pts_out[0, 1])) >= 0.0815


def test_mask_chroma_refinement_and_scalp_surface_distance() -> None:
    # Synthetic alien lavender skin + champagne blonde hair where raw face parser over-labels forehead as hair
    H, W = 128, 128
    rgb = np.full((H, W, 3), 100, dtype=np.uint8)
    rgb[10:45, 20:108] = [195, 180, 175]   # true warm blonde hair (rows 10..44)
    rgb[45:115, 25:103] = [155, 160, 200]  # true lavender forehead+face skin (rows 45..114)

    raw_hair = np.zeros((H, W), dtype=np.float32)
    raw_skin = np.zeros((H, W), dtype=np.float32)
    raw_hair[10:68, 20:108] = 1.0  # BiSeNet wrongly extends hair 23px down onto bare forehead (rows 45..67)!
    raw_skin[68:115, 25:103] = 1.0

    ref_h, ref_s, rep = refine_hair_skin_masks_from_rgb(rgb, raw_hair, raw_skin)
    assert rep["applied"] == 1.0 and rep["chroma_sep"] > 10.0 and rep["reclaimed_pct"] > 10.0
    # Upper blonde hair stays hair; bare lavender forehead (rows 48..66) is reclaimed back to skin!
    assert float(ref_h[20:40, 40:88].mean()) > 0.95
    assert float(ref_h[50:66, 40:88].mean()) < 0.05
    assert float(ref_s[50:66, 40:88].mean()) > 0.95

    # Exact point-to-scalp-surface distance returns 0.000mm for barycentric triangle centroids!
    sv = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0]], dtype=np.float32)
    sf = np.array([[0, 1, 2]], dtype=np.int32)
    pts = np.array([[0.006, 0.006, 0.0], [0.006, 0.006, 0.003]], dtype=np.float32)
    d = point_to_scalp_surface_distance(pts, sv, sf)
    assert abs(float(d[0])) < 1e-5
    assert abs(float(d[1]) - 0.003) < 1e-5


def test_phase1_v2_topological_ear_6zone_template_and_ear_veto_mask(tmp_path) -> None:
    # 1. Synthetic head ellipsoid WITH protruding symmetric left/right ear bumps -> topological EarPinna_Exclude
    verts, faces, hw = _make_synthetic_head_sphere(n_lat=36, n_lon=72)
    c = np.array([0.0, -0.06, 1.58], dtype=np.float32)
    e = np.array([0.082, 0.098, 0.110], dtype=np.float32)
    dn = (verts - c[None, :]) / e[None, :]
    ear_bump = np.exp(-((dn[:, 1] - 0.15) / 0.11) ** 2 - ((dn[:, 2] + 0.08) / 0.14) ** 2) * (np.abs(dn[:, 0]) > 0.75)
    verts_ear = verts.copy()
    verts_ear[:, 0] += np.sign(verts_ear[:, 0]) * (0.016 * ear_bump).astype(np.float32)

    ear_mask, ear_lm = extract_topological_ear_pinna(verts_ear, faces, hw)
    assert ear_lm["has_topological_ears"] is True
    assert int(ear_mask.sum()) >= 20
    assert int((ear_mask & (verts_ear[:, 0] > 0)).sum()) == int((ear_mask & (verts_ear[:, 0] < 0)).sum())

    # 2. Female vs Male 6-zone canonical scalp templates: strictly 0 ear overlap + round-trip persistence!
    sf_fem = build_canonical_scalp_map(verts_ear, faces, hw, gender="female", ear_pinna_mask=ear_mask, uv_resolution=32)
    sf_male = build_canonical_scalp_map(verts_ear, faces, hw, gender="male", ear_pinna_mask=ear_mask, uv_resolution=32)
    assert int((sf_fem.full_vert_is_scalp & ear_mask).sum()) == 0
    assert int((sf_male.full_vert_is_scalp & ear_mask).sum()) == 0
    assert sf_fem.hairline_feather is not None and len(sf_fem.hairline_feather) == len(sf_fem.scalp_verts_world)

    tpl_p = tmp_path / "scalp_fem_v2.npz"
    save_canonical_scalp_template_v2(tpl_p, sf_fem, gender="female", spline_params={"front_mid_zn": 0.44}, ear_landmarks=ear_lm)
    loaded = load_canonical_scalp_template_v2(tpl_p)
    assert loaded["gender"] == "female" and int(loaded["ear_pinna_mask"].sum()) == int(ear_mask.sum())

    # 3. 3D Ear Pinna projection + refine_hair_skin_masks_v2 hard-vetoes ear pixels & restores lateral-neck hair!
    H, W = 128, 128
    rgb = np.full((H, W, 3), 100, dtype=np.uint8)
    rgb[12:96, 16:112] = [195, 180, 175]   # warm blonde bob hair curtain
    rgb[44:112, 34:94] = [155, 160, 200]   # lavender face + neck skin
    rgb[54:72, 22:32] = [122, 124, 140]    # shadowed protruding left ear (detached from face skin seed)

    raw_hair = np.zeros((H, W), dtype=np.float32)
    raw_skin = np.zeros((H, W), dtype=np.float32)
    fg = np.zeros((H, W), dtype=np.float32)
    fg[12:112, 16:112] = 1.0
    raw_hair[12:96, 16:112] = 1.0
    raw_hair[44:112, 34:94] = 0.0
    raw_hair[44:62, 34:94] = 1.0           # BiSeNet forehead over-label
    raw_hair[75:92, 22:34] = 0.0           # Missing lateral-neck hair curtain gap!
    raw_skin[62:112, 34:94] = 1.0
    bare_depth = np.full((H, W), 10.0, dtype=np.float32)
    bare_depth[44:112, 34:94] = 0.72
    bare_depth[54:72, 22:32] = 0.74
    ear_2d = np.zeros((H, W), dtype=np.float32)
    ear_2d[54:72, 22:32] = 1.0

    hm_v2, sm_v2, hm_soft, rep = refine_hair_skin_masks_v2(
        rgb, raw_hair, raw_skin, fg, bare_depth=bare_depth, ear_mask_2d=ear_2d,
    )
    assert rep["ear_vetoed_px"] > 50 and float(hm_v2[56:70, 24:30].mean()) < 0.05  # 0% ear overlap!
    assert float(hm_v2[46:60, 44:84].mean()) < 0.05                               # forehead reclaimed!
    assert rep["neck_restored_px"] > 50 and float(hm_v2[78:90, 24:32].mean()) > 0.85  # lateral neck hair restored!
    assert hm_soft.shape == (H, W) and float(hm_soft.max()) <= 1.0

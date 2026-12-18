"""Clean-room unit tests for Goal 04: Canonical Scalp Zones, Hairline, Parting, Roots & Morphology Transfer."""
from __future__ import annotations

import math

import cv2
import numpy as np

from moppet.hair.canonical_scalp import (
    CalibratedViewMask,
    audit_canonical_scalp_uv_distortion,
    bind_roots_to_head_mesh,
    build_canonical_scalp_map,
    extract_topological_ear_pinna,
    infer_continuous_parting_and_whorl,
    point_to_scalp_surface_distance,
    sample_canonical_follicles,
    transfer_scalp_roots_morphology,
    validate_roots_and_anatomy,
)
from moppet.hair.hair_engine_v3 import (
    HairstyleAnalysis,
    build_multiview_hair_volume_v3,
    trace_guides_from_strand_field_v3,
)


def _make_head_with_ears(
    radii: tuple[float, float, float] = (0.082, 0.100, 0.108),
    n_lat: int = 48,
    n_lon: int = 72,
    with_ears: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic cranial ellipsoid (Z-up, -Y front, +X left) with protruding bilateral ear pinnae."""
    center = np.array([0.0, -0.06, 1.58], dtype=np.float64)
    rx, ry, rz = radii
    verts = []
    for i in range(n_lat):
        theta = math.pi * (i + 0.5) / n_lat
        for j in range(n_lon):
            phi = 2.0 * math.pi * j / n_lon
            sx = math.sin(theta) * math.cos(phi)
            sy = math.sin(theta) * math.sin(phi)
            sz = math.cos(theta)
            x = sx * rx
            y = sy * ry
            z = sz * rz
            # Add bilateral protruding ear pinnae near y_n ~ 0.16, z_n ~ -0.06, |x_n| > 0.78
            if with_ears and abs(sx) > 0.72 and -0.04 < sy < 0.38 and -0.36 < sz < 0.24:
                bump = math.exp(-(((sy - 0.17) / 0.11) ** 2 + ((sz + 0.06) / 0.15) ** 2))
                x += math.copysign(0.018 * bump, sx)
            verts.append(center + np.array([x, y, z]))
    v = np.asarray(verts, dtype=np.float32)
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b = i * n_lon + j, i * n_lon + jn
            c, d = (i + 1) * n_lon + j, (i + 1) * n_lon + jn
            faces.append([a, c, b])
            faces.append([b, c, d])
    return v, np.asarray(faces, dtype=np.int32), np.ones(len(v), dtype=np.float32)


def _make_front_camera(center: np.ndarray, W: int = 160, H: int = 160) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = np.array([[420.0, 0.0, W * 0.5], [0.0, 420.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    cam_pos = np.asarray(center, dtype=np.float64) + np.array([0.0, -0.82, 0.02], dtype=np.float64)
    t = -R @ cam_pos
    return K, R, t


def test_uv_distortion_audit_and_area_density_sampling() -> None:
    """Adaptive cranial UV reduces distortion on elongated heads & sampling respects sparse hairline ramp."""
    verts, faces, hw = _make_head_with_ears(radii=(0.072, 0.118, 0.112), with_ears=True)
    scalp_fixed = build_canonical_scalp_map(
        verts, faces, hw, views=None, uv_resolution=64, adaptive_ellipsoid_uv=False, density_floor=0.25,
    )
    scalp_adapt = build_canonical_scalp_map(
        verts, faces, hw, views=None, uv_resolution=64, adaptive_ellipsoid_uv=True, density_floor=0.08,
    )
    audit_fixed = audit_canonical_scalp_uv_distortion(scalp_fixed)
    audit_adapt = audit_canonical_scalp_uv_distortion(scalp_adapt)
    assert audit_adapt["n_faces"] > 100
    assert "crown" in audit_adapt["zones"]
    assert audit_adapt["p95_over_p05"] <= audit_fixed["p95_over_p05"] + 0.05

    # Sparse hairline rim must have lower density & shorter baby-hair length scale than interior crown
    roots, norms, uvs, meta = sample_canonical_follicles(
        scalp_adapt, 2000, seed=42, stratified_guides=False, use_inferred_density=True, return_metadata=True,
    )
    assert roots.shape == (2000, 3)
    assert meta["root_density"].min() < 0.40
    assert meta["root_density"].max() > 0.90
    # Crown roots near zenith should have significantly higher density & length scale than outer rim roots
    z_hi = roots[:, 2] > float(np.percentile(roots[:, 2], 75.0))
    z_lo = roots[:, 2] < float(np.percentile(roots[:, 2], 15.0))
    assert float(meta["root_density"][z_hi].mean()) > float(meta["root_density"][z_lo].mean())
    assert float(meta["root_length_scale"][z_hi].mean()) >= float(meta["root_length_scale"][z_lo].mean())

    # Exact root binding: zero detached roots and zero forbidden ear-pinna roots!
    audit = validate_roots_and_anatomy(roots, scalp_adapt, verts, faces)
    assert audit["detached_roots_gt_0p1mm"] == 0
    assert audit["max_root_drift_mm"] < 0.02
    assert audit["forbidden_ear_pinna_roots"] == 0


def test_shadow_vs_visible_scalp_separation() -> None:
    """Dark forehead cast shadow must not pull scalp roots onto bare skin, while exposed part scalp is detected."""
    verts, faces, hw = _make_head_with_ears(with_ears=True)
    center = np.array([0.0, -0.06, 1.58], dtype=np.float64)
    W, H = 160, 160
    K, R, t = _make_front_camera(center, W=W, H=H)

    yy, xx = np.mgrid[0:H, 0:W]
    # True hair is upper rows [18..58], bare forehead skin starts at y >= 58,
    # BUT a noisy parser mislabels a 12px cast-shadow band [58..70] on bare skin as hair!
    hair_mask = ((yy >= 18) & (yy < 70) & (np.abs(xx - 80) <= 56)).astype(np.float32)
    skin_mask = ((yy >= 70) & (yy < 130) & (np.abs(xx - 80) <= 44)).astype(np.float32)
    # Realistic depth buffer for the front hemisphere of the cranial ellipsoid (center z_cam = 0.82m)
    bare_depth = np.full((H, W), 10.0, dtype=np.float32)
    bare_depth[(np.abs(xx - 80) <= 48) & (yy >= 18) & (yy < 138)] = 0.82

    # Build RGB: warm golden-blonde hair [210, 175, 110], rosy skin [225, 178, 165],
    # shadowed forehead strip [165, 128, 118] (same rosy skin chroma, lower L*!),
    # plus a narrow exposed rosy scalp part strip at x in [92..96], y in [26..56]!
    rgb = np.full((H, W, 3), 120, dtype=np.uint8)
    rgb[hair_mask > 0.5] = np.array([210, 175, 110], dtype=np.uint8)
    rgb[skin_mask > 0.5] = np.array([225, 178, 165], dtype=np.uint8)
    # Cast shadow on bare forehead band y in [58..70]
    rgb[(yy >= 58) & (yy < 70) & (np.abs(xx - 80) <= 44)] = np.array([165, 128, 118], dtype=np.uint8)
    # Exposed scalp part strip inside hair mass at x in [92..96]
    rgb[(yy >= 26) & (yy < 56) & (xx >= 92) & (xx <= 96)] = np.array([212, 168, 156], dtype=np.uint8)

    vw = CalibratedViewMask(
        name="cam_00", K=K, R=R, t=t, width=W, height=H,
        hair_mask=hair_mask, skin_mask=skin_mask, bare_depth=bare_depth,
    )
    scalp_no_rgb = build_canonical_scalp_map(verts, faces, hw, views=[vw], ref_rgbs=None, uv_resolution=64)
    scalp_rgb = build_canonical_scalp_map(verts, faces, hw, views=[vw], ref_rgbs=[rgb], uv_resolution=64)

    assert scalp_rgb.shadow_map is not None and scalp_rgb.scalp_exposure_map is not None
    assert float(scalp_rgb.shadow_map.max()) > 0.10, "Cast forehead shadow should be detected!"
    assert float(scalp_rgb.scalp_exposure_map.max()) > 0.15, "Exposed crown part scalp should be detected!"
    # Shadow suppression keeps the anterior midline hairline from dropping onto bare shadowed forehead
    assert scalp_rgb.hairline_z_front >= scalp_no_rgb.hairline_z_front - 0.002


def test_continuous_multi_hypothesis_parting_and_whorl() -> None:
    """Multi-hypothesis parting recovers left vs right vs spiky/no-part purely from camera geometry."""
    verts, faces, hw = _make_head_with_ears(with_ears=True)
    scalp = build_canonical_scalp_map(verts, faces, hw, views=None, uv_resolution=64)
    center = np.array([0.0, -0.06, 1.58], dtype=np.float64)
    W, H = 160, 160
    K, R, t = _make_front_camera(center, W=W, H=H)

    yy, xx = np.mgrid[0:H, 0:W]
    hair_mask = ((yy >= 16) & (yy < 68) & (np.abs(xx - 80) <= 56)).astype(np.float32)
    skin_mask = ((yy >= 68) & (yy < 130) & (np.abs(xx - 80) <= 42)).astype(np.float32)
    bare_depth = np.full((H, W), 10.0, dtype=np.float32)
    bare_depth[(np.abs(xx - 80) <= 46) & (yy >= 24) & (yy < 135)] = 0.72
    # Deliberately opaque view name (not "front") to prove camera-geometry selection!
    vw = CalibratedViewMask(
        name="view_alpha_01", K=K, R=R, t=t, width=W, height=H,
        hair_mask=hair_mask, skin_mask=skin_mask, bare_depth=bare_depth,
    )

    # Case A: Strong left-side part (+2.5 cm in world X -> u ~ 94 px in front camera)
    u_part = 94
    rgb_l = np.full((H, W, 3), 180, dtype=np.uint8)
    rgb_l[skin_mask > 0.5] = np.array([220, 180, 165], dtype=np.uint8)
    rgb_l[(yy >= 24) & (yy < 62) & (np.abs(xx - u_part) <= 3)] = np.array([80, 60, 48], dtype=np.uint8)
    g_ori = np.zeros((H, W, 2), dtype=np.float32)
    # Left of part sweeps toward -u; right of part sweeps toward +u (downward +v)
    g_ori[:, :u_part, 0] = -0.7071; g_ori[:, :u_part, 1] = 0.7071
    g_ori[:, u_part:, 0] = 0.7071; g_ori[:, u_part:, 1] = 0.7071
    g_cf = (hair_mask > 0.3).astype(np.float32)

    res_l = infer_continuous_parting_and_whorl(scalp, [vw], [rgb_l], [g_ori], [g_cf], archetype="draped")
    assert res_l["has_part"] is True
    assert res_l["best_hypothesis"] == "left_side_part"
    assert res_l["part_x_m"] > 0.012
    assert len(res_l["hypotheses"]) == 4
    assert abs(sum(h["confidence"] for h in res_l["hypotheses"]) - 1.0) < 1e-3
    assert res_l["part_curve_uv"].shape == (17, 2)
    assert res_l["root_dir_world"].shape == scalp.scalp_verts_world.shape
    # Root directions must have unit length and positive outward component along scalp normal
    ndot = np.sum(res_l["root_dir_world"] * scalp.scalp_normals_world, axis=1)
    assert float(ndot.min()) >= 0.15

    # Case B: Spiky short crop with vertical/upward flow and no part crease selects swept_no_part
    rgb_s = np.full((H, W, 3), 140, dtype=np.uint8)
    rgb_s[skin_mask > 0.5] = np.array([220, 180, 165], dtype=np.uint8)
    g_ori_s = np.zeros((H, W, 2), dtype=np.float32)
    g_ori_s[..., 1] = 1.0
    res_s = infer_continuous_parting_and_whorl(scalp, [vw], [rgb_s], [g_ori_s], [g_cf], archetype="spiky_short")
    assert res_s["has_part"] is False
    assert res_s["best_hypothesis"] == "swept_no_part"


def test_over_ear_drape_permitted_without_penetration() -> None:
    """Over-ear draped style glides cleanly laterally outside ears without pinna follicles or penetration."""
    verts, faces, hw = _make_head_with_ears(with_ears=True)
    ear_mask, _ = extract_topological_ear_pinna(verts, faces, hw)
    assert int(ear_mask.sum()) > 10
    scalp = build_canonical_scalp_map(verts, faces, hw, views=None, uv_resolution=64, ear_pinna_mask=ear_mask)

    # Create synthetic hair volume wrapping laterally over both ears
    center = np.array([0.0, -0.06, 1.58], dtype=np.float64)
    W, H = 96, 96
    K, R, t = _make_front_camera(center, W=W, H=H)
    yy, xx = np.mgrid[0:H, 0:W]
    # Full curtain covering sides down below ears while leaving central face skin exposed
    hm = (((yy >= 10) & (yy < 84) & (np.abs(xx - 48) <= 38)) & ~((yy >= 36) & (yy < 74) & (np.abs(xx - 48) <= 14))).astype(np.float32)
    sm = ((yy >= 36) & (yy < 74) & (np.abs(xx - 48) <= 14)).astype(np.float32)
    bd = np.full((H, W), 10.0, dtype=np.float32)
    bd[(np.abs(xx - 48) <= 26) & (yy >= 18) & (yy < 80)] = 0.72
    vw = CalibratedViewMask(name="front", K=K, R=R, t=t, width=W, height=H, hair_mask=hm, skin_mask=sm, bare_depth=bd)
    vol, body_sdf, ear_front_pts = build_multiview_hair_volume_v3([vw], verts, faces, scalp, grid_res=48)

    orient_3d = np.zeros((24, 24, 24, 3), dtype=np.float32)
    orient_3d[..., 2] = -1.0
    conf_3d = np.ones((24, 24, 24), dtype=np.float32)

    style_draped = HairstyleAnalysis(
        archetype="draped", has_part=True, part_x_m=0.0, sweep_sign=-1.0,
        crown_loft_m=0.03, below_ear_hang_m=0.08, z_hair_min=1.42, z_hair_max=1.72,
        mean_shell_thickness_m=0.025, color_var_lab=10.0,
        ear_draped_left=0.90, ear_draped_right=0.90,
    )
    ctrl, roots, _, _, meta = trace_guides_from_strand_field_v3(
        scalp, vol, body_sdf, orient_3d, conf_3d, style_draped, ear_front_pts,
        n_guides=128, n_ctrl=8, n_eval=16, seed=7, use_goal04_roots=True,
    )
    audit = validate_roots_and_anatomy(roots, scalp, verts, faces, strands_world=ctrl)
    assert audit["detached_roots_gt_0p1mm"] == 0
    assert audit["forbidden_ear_pinna_roots"] == 0
    assert audit["strand_ear_penetration_pct"] < 1.0
    assert meta["ear_draped_left"] > 0.8


def test_head_morphology_transfer_updates_root_frames() -> None:
    """Morphing head mesh (scale + brow bulge + rotation) keeps 0.000mm root drift and rotates launch frames."""
    verts, faces, hw = _make_head_with_ears(with_ears=True)
    scalp = build_canonical_scalp_map(verts, faces, hw, views=None, uv_resolution=48)
    roots, norms, uvs, meta = sample_canonical_follicles(
        scalp, 256, seed=11, stratified_guides=False, return_metadata=True,
    )
    # Give non-normal tangent-tilted launch vectors so we verify full 3D Darboux frame rotation!
    launch = norms + 0.45 * np.array([1.0, 0.3, -0.2], dtype=np.float32)[None, :]
    launch /= np.linalg.norm(launch, axis=1, keepdims=True)

    binding = bind_roots_to_head_mesh(
        roots, launch, verts, faces,
        valid_face_mask=scalp.full_face_is_scalp,
        root_uv=uvs,
        root_density=meta["root_density"],
        root_length_scale=meta["root_length_scale"],
    )

    # Apply combined non-uniform morphology deformation + 25 deg yaw rotation + translation!
    theta = math.radians(25.0)
    R_yaw = np.array([
        [math.cos(theta), -math.sin(theta), 0.0],
        [math.sin(theta), math.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    center = verts.mean(axis=0).astype(np.float64)
    rel = verts.astype(np.float64) - center[None, :]
    # Anisotropic cranial stretch + smooth brow/occiput morph
    rel_morph = rel * np.array([1.12, 0.94, 1.08])[None, :]
    rel_morph[:, 1] -= 0.008 * np.exp(-((rel[:, 2] - 0.05) / 0.04) ** 2)
    verts_morphed = (rel_morph @ R_yaw.T + center[None, :] + np.array([0.05, -0.02, 0.03])).astype(np.float32)

    r_new, n_new, d_new = transfer_scalp_roots_morphology(binding, verts_morphed, faces)
    assert r_new.shape == roots.shape
    assert d_new.shape == launch.shape

    # Exact 0.000mm surface attachment on morphed scalp mesh!
    scalp_faces_morphed = faces[scalp.full_face_is_scalp]
    d_drift_mm = point_to_scalp_surface_distance(r_new, verts_morphed, scalp_faces_morphed) * 1000.0
    assert float(d_drift_mm.max()) < 0.01, f"Expected ~0mm drift after morphology transfer, got {d_drift_mm.max():.4f}mm"

    # Under pure rigid rotation, launch directions must rotate identically to R_yaw!
    verts_rot = ((verts.astype(np.float64) - center[None, :]) @ R_yaw.T + center[None, :]).astype(np.float32)
    _, _, d_rot = transfer_scalp_roots_morphology(binding, verts_rot, faces)
    expected_d = (launch.astype(np.float64) @ R_yaw.T).astype(np.float32)
    cos_align = np.sum(d_rot * expected_d, axis=1)
    assert float(cos_align.min()) > 0.9999, f"Darboux frame rigid rotation error: min cos={cos_align.min():.6f}"

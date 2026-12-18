"""Phase 3 unit tests: surface-barycentric eye/lash/blink/teeth alignment, 5-cycle
render-to-reference pointmap sculpting + V+H verification, dynamic 3-region expression
wrinkles, expression/viseme calibration, diphone co-articulated lip-sync, LiveLink CSV &
BVH retargeting, learned DINOv2 morph regressor, protected-crevice BodyWrap, ActorMIXER,
4x skin super-res & micro-PBR synth, and Rust-vs-NumPy parity for all 4 `sculpt_anim` kernels.
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from moppet.anim.lipsync import (
    CANONICAL_VISEMES_15,
    DIPHONE_COARTICULATION_PAIRS,
    VISEME_TO_ARKIT,
    generate_lipsync_track,
)
from moppet.anim.retarget import (
    ARKIT_52,
    MOPPET_GAME_53_BONES,
    load_bvh_and_retarget,
    load_livelink_csv,
)
from moppet.anim.rust_ops import (
    blend_wrinkle_maps,
    eval_bary_attach,
    has_sculpt_anim_rust_ops,
    mixer_blend_morphs,
    pointmap_sculpt_step,
)
from moppet.fit3d.body_cam import look_at
from moppet.fit3d.sculpt_cycles import (
    SCULPT_CYCLES,
    PointmapCorrespondence,
    compute_vh_pointmap_error,
    run_sculpt_cycles,
)
from moppet.mix.mixer import ActorMixer, CharacterProfile
from moppet.priors.body_wrap import PROTECTED_CREVICE_NAMES, body_wrap_mesh
from moppet.priors.morph_regressor import (
    MorphRegressorNet,
    SyntheticMorphDatasetSpec,
    extract_dinov2_embeddings,
    load_morph_regressor_checkpoint,
    predict_morph_weights,
    save_morph_regressor_checkpoint,
    train_morph_regressor_step,
)
from moppet.rig.calibrate_expressions import (
    ExpressionTargetSpec,
    calibrate_expression_sheet,
)
from moppet.rig.eye_attach_align import (
    align_blink_closure,
    align_teeth_to_mouth,
    apply_attachment_alignment,
    bind_attachment_to_surface,
    load_bary_binding,
    save_bary_binding,
)
from moppet.rig.joint_from_vert import JointSpec, build_joint_regressor_from_mesh
from moppet.rig.rust_ops import project_points_pinhole
from moppet.rig.wrinkles import (
    WRINKLE_SET_NAMES,
    compute_wrinkle_region_weights,
    evaluate_dynamic_wrinkles,
    synthesize_procedural_wrinkle_maps,
)
from moppet.skin.pbr_synth import synthesize_micro_pbr_from_albedo, upscale_skin_4x


# ---------------------------------------------------------------------------
# Synthetic geometry & camera helpers
# ---------------------------------------------------------------------------


def _make_curved_face_patch(nx: int = 21, nz: int = 21, width: float = 0.16, height: float = 0.20):
    """Build a front-facing (-Y) curved triangulated face surface mesh centered at origin."""
    xs = np.linspace(-width * 0.5, width * 0.5, nx, dtype=np.float64)
    zs = np.linspace(-height * 0.5, height * 0.5, nz, dtype=np.float64)
    gx, gz = np.meshgrid(xs, zs)  # (nz, nx)
    # Gentle cylindrical/ellipsoidal anterior curvature (-Y is front of face)
    gy = -0.04 * np.cos((gx / (width * 0.5)) * (math.pi * 0.45)) * np.cos((gz / (height * 0.5)) * (math.pi * 0.35))
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)

    faces = []
    for r in range(nz - 1):
        for c in range(nx - 1):
            a = r * nx + c
            b = a + 1
            d = a + nx
            e = d + 1
            # Winding with outward normal pointing toward -Y (front)
            faces.append((a, b, e))
            faces.append((a, e, d))
    return verts, np.asarray(faces, dtype=np.uint32)


def _make_front_camera(w: int = 640, h: int = 640, dist_m: float = 0.85, fx: float = 1100.0):
    K = np.array([[fx, 0.0, w * 0.5], [0.0, fx, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    R, t = look_at(np.array([0.0, -dist_m, 0.0], dtype=np.float64), np.array([0.0, 0.0, 0.0], dtype=np.float64))
    return {"K": K, "R": R, "t": t, "width": w, "height": h}


def _rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Surface-Barycentric Eye, Eyelash, Tearline, Blink & Teeth Alignment
# ---------------------------------------------------------------------------


def test_eye_attach_align_lashes_tearline_occlusion_stay_flush(tmp_path: Path):
    host_v, host_f = _make_curved_face_patch(nx=15, nz=15, width=0.06, height=0.05)

    # Synthetic eyelashes (roots flush ~0.15 mm + tips ~3 mm out), tearline (0.1 mm), eye occlusion (0.8 mm)
    # Build points directly above curved surface along approximate outward normal (-Y)
    rng = np.random.default_rng(7)
    sample_idx = np.linspace(35, len(host_v) - 36, 24, dtype=np.int64)
    lash_roots = host_v[sample_idx[:12]] + np.array([0.0, -0.00015, 0.0001], dtype=np.float32)
    lash_tips = host_v[sample_idx[:12]] + np.array([0.0, -0.0032, 0.0008], dtype=np.float32)
    lashes = np.vstack([lash_roots, lash_tips])
    tearline = host_v[sample_idx[12:18]] + np.array([0.0, -0.0001, 0.0], dtype=np.float32)
    occlusion = host_v[sample_idx[18:24]] + np.array([0.0, -0.0008, 0.0], dtype=np.float32)

    b_lash = bind_attachment_to_surface(host_v, host_f, lashes, name="upper_lashes")
    b_tear = bind_attachment_to_surface(host_v, host_f, tearline, name="tearline")
    b_occ = bind_attachment_to_surface(host_v, host_f, occlusion, name="eye_occlusion")

    # Exact rest reconstruction (< 1e-6 m)
    recon_lash = apply_attachment_alignment(host_v, host_f, b_lash)
    recon_tear = apply_attachment_alignment(host_v, host_f, b_tear)
    assert float(np.max(np.linalg.norm(recon_lash - lashes, axis=1))) < 1e-6
    assert float(np.max(np.linalg.norm(recon_tear - tearline, axis=1))) < 1e-6

    # Save/load round-trip (both NPZ and JSON)
    npz_p = save_bary_binding(b_lash, tmp_path / "lashes.npz")
    json_p = save_bary_binding(b_tear, tmp_path / "tearline.json")
    b_lash_rt = load_bary_binding(npz_p)
    b_tear_rt = load_bary_binding(json_p)
    assert b_lash_rt.name == "upper_lashes"
    assert np.allclose(b_lash_rt.local_offsets, b_lash.local_offsets, atol=1e-7)
    assert np.allclose(b_tear_rt.bary, b_tear.bary, atol=1e-6)

    # Rigidly rotate head + shift eyelid upward/outward: rotation-invariant local frame must match exactly!
    R_head = _rot_z(28.0) @ _rot_x(-17.0)
    shift = np.array([0.004, -0.006, 0.009], dtype=np.float64)
    host_rot = (host_v.astype(np.float64) @ R_head.T + shift[None, :]).astype(np.float32)
    lashes_expected = (lashes.astype(np.float64) @ R_head.T + shift[None, :]).astype(np.float32)
    tear_expected = (tearline.astype(np.float64) @ R_head.T + shift[None, :]).astype(np.float32)

    lashes_after = apply_attachment_alignment(host_rot, host_f, b_lash_rt)
    tear_after = apply_attachment_alignment(host_rot, host_f, b_tear_rt)
    assert float(np.max(np.linalg.norm(lashes_after - lashes_expected, axis=1))) < 1e-4
    assert float(np.max(np.linalg.norm(tear_after - tear_expected, axis=1))) < 1e-4

    # Non-rigid eyelid bulge + flush clamp on roots (never floats above 0.5 mm!)
    bulge = np.zeros_like(host_v)
    bulge[:, 1] -= 0.005 * np.exp(-((host_v[:, 0] / 0.02) ** 2 + (host_v[:, 2] / 0.015) ** 2))
    bulge[:, 2] += 0.003 * np.exp(-((host_v[:, 0] / 0.02) ** 2))
    host_def = host_v + bulge
    # Test flush_max_offset_m clamping on eye occlusion and roots
    occ_pulled = apply_attachment_alignment(host_def, host_f, b_occ, pull_scale=0.5)
    occ_full = apply_attachment_alignment(host_def, host_f, b_occ, pull_scale=1.0)
    # Pulling with pull_scale=0.5 moves occlusion strictly closer to deformed host surface
    d_full = np.min(np.linalg.norm(occ_full[:, None, :] - host_def[None, :, :], axis=2), axis=1)
    d_pull = np.min(np.linalg.norm(occ_pulled[:, None, :] - host_def[None, :, :], axis=2), axis=1)
    assert float(np.mean(d_pull)) < float(np.mean(d_full))

    # Roots clamped with flush_max_offset_m=0.0005 stay within <= 0.6 mm of deformed skin triangles
    root_binding = bind_attachment_to_surface(host_v, host_f, lash_roots + np.array([0.0, -0.004, 0.0], dtype=np.float32))
    roots_clamped = apply_attachment_alignment(host_def, host_f, root_binding, flush_max_offset_m=0.0005)
    roots_surf = apply_attachment_alignment(host_def, host_f, root_binding, pull_scale=0.0)
    assert float(np.max(np.linalg.norm(roots_clamped - roots_surf, axis=1))) <= 0.00055


def test_align_blink_closure_and_teeth_alignment():
    # Build synthetic upper & lower eyelid margin curves (12 vertices each) + extra cheek vertices
    xs = np.linspace(-0.015, 0.015, 12, dtype=np.float32)
    y_curve = -0.05 + 0.004 * (xs / 0.015) ** 2
    z_upper = 0.006 - 0.002 * (xs / 0.015) ** 2
    z_lower = -0.004 + 0.0015 * (xs / 0.015) ** 2
    upper = np.stack([xs, y_curve, z_upper], axis=-1)
    lower = np.stack([xs, y_curve, z_lower], axis=-1)
    extra = np.array([[0.0, -0.04, 0.02], [0.0, -0.04, -0.02]], dtype=np.float32)
    verts = np.vstack([upper, lower, extra])
    u_idx = np.arange(0, 12)
    l_idx = np.arange(12, 24)

    # Case A: under-closed blink leaving ~3 mm gap
    bad_blink_gap = np.zeros_like(verts)
    bad_blink_gap[u_idx, 2] = -0.005  # still ~3-5 mm open
    fixed_a, max_gap_a = align_blink_closure(verts, u_idx, l_idx, blink_delta=bad_blink_gap, target_gap_m=0.0002)
    closed_a = verts + fixed_a
    gaps_a = closed_a[u_idx, 2] - closed_a[l_idx, 2]
    assert max_gap_a < 0.0005  # < 0.5 mm
    assert float(np.min(gaps_a)) > 0.0  # ZERO poke-through!

    # Case B: over-closed blink with severe -3 mm poke-through!
    bad_blink_poke = np.zeros_like(verts)
    bad_blink_poke[u_idx, 2] = -0.014  # upper lid plunges 4 mm below lower lid
    fixed_b, max_gap_b = align_blink_closure(verts, u_idx, l_idx, blink_delta=bad_blink_poke, target_gap_m=0.0002)
    closed_b = verts + fixed_b
    gaps_b = closed_b[u_idx, 2] - closed_b[l_idx, 2]
    assert max_gap_b < 0.0005
    assert float(np.min(gaps_b)) > 0.0

    # Teeth Procrustes alignment under jaw translation + rotation + slight width stretch
    ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    mouth_ring = np.stack([0.024 * np.cos(ang), -0.045 + 0.006 * np.cos(2 * ang), -0.04 + 0.010 * np.sin(ang)], axis=-1)
    rest_head = np.vstack([mouth_ring, np.array([[0.0, 0.0, 0.05], [0.0, 0.0, -0.08]])]).astype(np.float32)
    teeth_rest = np.stack(
        [0.016 * np.cos(ang[:10]), np.full(10, -0.039), -0.04 + 0.004 * np.sin(ang[:10])], axis=-1
    ).astype(np.float32)

    R_jaw = _rot_x(12.0) @ _rot_z(-8.0)
    jaw_shift = np.array([0.003, -0.004, -0.008], dtype=np.float64)
    c_mouth = mouth_ring.mean(axis=0)
    def_head = rest_head.astype(np.float64).copy()
    def_head[:16] = ((mouth_ring - c_mouth) @ R_jaw.T) * np.array([1.12, 1.0, 1.08]) + c_mouth + jaw_shift

    teeth_aligned = align_teeth_to_mouth(def_head, np.arange(16), rest_head, teeth_rest)
    teeth_expected = ((teeth_rest.astype(np.float64) - c_mouth) @ R_jaw.T) * np.array([1.12, 1.0, 1.08]) + c_mouth + jaw_shift
    assert float(np.max(np.linalg.norm(teeth_aligned - teeth_expected, axis=1))) < 1e-4


# ---------------------------------------------------------------------------
# 2. 5-Cycle Iterative Pointmap Sculpting & V+H Verification
# ---------------------------------------------------------------------------


def test_5_cycle_pointmap_sculpting_vh_convergence_and_auto_updates():
    verts, faces = _make_curved_face_patch(nx=21, nz=21, width=0.16, height=0.20)
    cam = _make_front_camera(w=640, h=640, dist_m=0.80, fx=1150.0)
    cameras = {"front": cam}

    # Partition face patch into the 5 anatomical regions
    x, z = verts[:, 0], verts[:, 2]
    region_masks = {
        "face_structure": (np.abs(x) >= 0.035) | (z >= 0.055) | (z <= -0.055),
        "nose_structure": (np.abs(x) <= 0.022) & (z >= -0.018) & (z <= 0.022),
        "eye_shape": (np.abs(x) >= 0.020) & (np.abs(x) <= 0.055) & (z >= 0.020) & (z <= 0.050),
        "ear_shape": (np.abs(x) >= 0.062) & (z >= -0.025) & (z <= 0.035),
        "lips": (np.abs(x) <= 0.030) & (z >= -0.055) & (z <= -0.024),
    }

    # Ground-truth sculpted target mesh with explicit horizontal (X) AND vertical (Z) shifts per region
    target_v = verts.copy()
    shifts = {
        "face_structure": np.array([0.005, 0.0, 0.004], dtype=np.float32),
        "nose_structure": np.array([0.004, 0.0, -0.005], dtype=np.float32),
        "eye_shape": np.array([-0.004, 0.0, 0.005], dtype=np.float32),
        "ear_shape": np.array([0.006, 0.0, -0.004], dtype=np.float32),
        "lips": np.array([-0.004, 0.0, -0.005], dtype=np.float32),
    }
    correspondences: list[PointmapCorrespondence] = []
    for cyc in SCULPT_CYCLES:
        idxs = np.flatnonzero(region_masks[cyc])
        assert len(idxs) >= 4
        target_v[idxs] += shifts[cyc]
        # Pick 5 well-spread anchor vertices per cycle
        pick = idxs[np.linspace(0, len(idxs) - 1, min(6, len(idxs)), dtype=np.int64)]
        uv_cur, _ = project_points_pinhole(verts[pick], cam["K"], cam["R"], cam["t"])
        uv_ref, _ = project_points_pinhole(target_v[pick], cam["K"], cam["R"], cam["t"])
        for vi, uc, ur in zip(pick, uv_cur, uv_ref):
            correspondences.append(
                PointmapCorrespondence(
                    view_name="front",
                    region=cyc,
                    mesh_vert_idx=int(vi),
                    rendered_px=(float(uc[0]), float(uc[1])),
                    reference_px=(float(ur[0]), float(ur[1])),
                    weight=1.0,
                    support_radius_m=0.026,
                )
            )

    # Bind synthetic eyelashes on the eye region + build a JointRegressor with an eye joint
    eye_verts_idx = np.flatnonzero(region_masks["eye_shape"])
    lash_pts = verts[eye_verts_idx[:8]] + np.array([0.0, -0.0003, 0.0], dtype=np.float32)
    lash_binding = bind_attachment_to_surface(verts, faces, lash_pts, name="lashes_l")

    eye_c = tuple(verts[eye_verts_idx].mean(axis=0).tolist())
    rest_joints = [
        JointSpec("head", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.08)),
        JointSpec("eye_l", "head", eye_c, (eye_c[0], eye_c[1] - 0.02, eye_c[2])),
    ]
    jreg = build_joint_regressor_from_mesh(verts, rest_joints, eye_socket_verts={"left": eye_verts_idx.tolist()})

    res = run_sculpt_cycles(
        verts,
        faces,
        correspondences,
        cameras,
        region_masks=region_masks,
        cycles=SCULPT_CYCLES,
        passes_per_cycle=5,
        tol_px=1.0,
        max_step_m=0.006,
        eye_bindings={"lashes_l": lash_binding},
        joint_regressor=jreg,
        rest_joints=rest_joints,
    )

    # Verify BOTH horizontal (dx) AND vertical (dy) AND overall RMS drop by > 65%
    assert res.initial_report.mean_dx_px > 3.0
    assert res.initial_report.mean_dy_px > 3.0
    assert res.final_report.mean_dx_px < res.initial_report.mean_dx_px * 0.35
    assert res.final_report.mean_dy_px < res.initial_report.mean_dy_px * 0.35
    assert res.final_report.rms_px < res.initial_report.rms_px * 0.35
    assert res.final_report.rms_mm < res.initial_report.rms_mm * 0.35

    # Every cycle executed and improved or converged
    for cyc in SCULPT_CYCLES:
        assert res.cycle_reports_after[cyc].rms_px < res.cycle_reports_before[cyc].rms_px

    # Strict manifold guarantee
    assert res.quality_report["degenerate_count"] == 0
    assert res.quality_report["flipped_count"] == 0

    # Attached eyelashes updated automatically and moved with the sculpted eyelids
    assert "lashes_l" in res.updated_attachments
    lash_moved = float(np.mean(np.linalg.norm(res.updated_attachments["lashes_l"] - lash_pts, axis=1)))
    assert lash_moved > 0.0015

    # Joint regressor updated automatically and eye_l joint moved with sculpted eye_shape region
    assert res.updated_rig is not None
    eye_joint_disp = float(np.linalg.norm(res.updated_rig.heads[1] - np.asarray(eye_c)))
    assert eye_joint_disp > 0.0015


# ---------------------------------------------------------------------------
# 3. Dynamic 3-Region Expression Wrinkles
# ---------------------------------------------------------------------------


def test_dynamic_expression_wrinkles_region_activation_and_unit_normals():
    wrinkle_sets, region_mask = synthesize_procedural_wrinkle_maps(size=64)
    assert set(wrinkle_sets.keys()) == set(WRINKLE_SET_NAMES)
    assert region_mask.shape == (64, 64, 3)

    base_n = np.zeros((64, 64, 3), dtype=np.float32)
    base_n[..., 2] = 1.0
    base_r = np.full((64, 64), 0.52, dtype=np.float32)

    # Neutral -> unchanged normals & roughness
    n0, r0, w0 = evaluate_dynamic_wrinkles(base_n, base_r, wrinkle_sets, region_mask, {})
    assert w0 == (0.0, 0.0, 0.0)
    assert np.allclose(n0, base_n, atol=1e-6)
    assert np.allclose(r0, base_r, atol=1e-6)

    # Brow furrow activates set1 (R) only
    w_furrow = compute_wrinkle_region_weights({"browDownLeft": 1.0, "browDownRight": 1.0})
    assert w_furrow[0] > 0.9 and w_furrow[1] == 0.0 and w_furrow[2] == 0.0

    # Brow raise activates set2 (G) only
    w_raise = compute_wrinkle_region_weights({"browInnerUp": 1.0, "browOuterUpLeft": 0.7})
    assert w_raise[1] > 0.9 and w_raise[0] == 0.0 and w_raise[2] == 0.0

    # Smile activates set3 (B) only
    n_sm, r_sm, w_sm = evaluate_dynamic_wrinkles(
        base_n,
        base_r,
        wrinkle_sets,
        region_mask,
        {"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0, "cheekSquintLeft": 0.7},
        strength=1.0,
    )
    assert w_sm[2] > 0.9 and w_sm[0] == 0.0 and w_sm[1] == 0.0
    # Unit normals everywhere
    norms = np.linalg.norm(n_sm, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # Nasolabial (B) pixels changed noticeably; forehead-only (G > 0.5, B < 0.05) pixels stayed neutral
    naso_mask = region_mask[..., 2] > 0.5
    fore_only = (region_mask[..., 1] > 0.5) & (region_mask[..., 2] < 0.05)
    assert float(np.max(np.abs(n_sm[naso_mask] - base_n[naso_mask]))) > 0.05
    assert float(np.max(np.abs(n_sm[fore_only] - base_n[fore_only]))) < 1e-4
    # Subtle roughness modulation on activated nasolabial zone
    assert float(np.mean(r_sm[naso_mask])) < float(np.mean(base_r[naso_mask])) - 0.01


# ---------------------------------------------------------------------------
# 4. Expression / Viseme Sheet Calibration
# ---------------------------------------------------------------------------


def test_calibrate_expression_sheet_recovers_weights_and_prevents_lip_penetration():
    verts, faces = _make_curved_face_patch(nx=15, nz=15, width=0.14, height=0.16)
    cam = _make_front_camera(w=640, h=640, dist_m=0.80, fx=1150.0)

    # Identify synthetic upper/lower lip & brow vertices
    x, z = verts[:, 0], verts[:, 2]
    upper_lip = np.flatnonzero((np.abs(x) <= 0.032) & (z >= -0.025) & (z <= -0.005))
    lower_lip = np.flatnonzero((np.abs(x) <= 0.032) & (z >= -0.050) & (z <= -0.028))
    brows = np.flatnonzero((np.abs(x) <= 0.045) & (z >= 0.035) & (z <= 0.060))
    lm_idx = np.unique(np.concatenate([upper_lip[:6], lower_lip[:6], brows[:6]]))

    # Synthetic ARKit-52 morph basis
    d_smile_l = np.zeros_like(verts)
    d_smile_l[x > 0.0] = np.array([0.006, 0.0, 0.005], dtype=np.float32) * np.exp(-((z[x > 0.0] + 0.03) / 0.025) ** 2)[:, None]
    d_smile_r = np.zeros_like(verts)
    d_smile_r[x < 0.0] = np.array([-0.006, 0.0, 0.005], dtype=np.float32) * np.exp(-((z[x < 0.0] + 0.03) / 0.025) ** 2)[:, None]
    d_jaw = np.zeros_like(verts)
    d_jaw[lower_lip, 2] = -0.016
    d_brow = np.zeros_like(verts)
    d_brow[brows, 2] = 0.009

    morphs = {
        "mouthSmileLeft": d_smile_l,
        "mouthSmileRight": d_smile_r,
        "jawOpen": d_jaw,
        "browInnerUp": d_brow,
    }

    # Ground-truth smile + slight jaw open + 1.5 mm character-specific extra corner lift
    gt_v = verts + 0.75 * d_smile_l + 0.75 * d_smile_r + 0.45 * d_jaw
    gt_v[upper_lip[:2], 2] += 0.0018
    tgt_uv, _ = project_points_pinhole(gt_v[lm_idx], cam["K"], cam["R"], cam["t"])

    spec = ExpressionTargetSpec(name="smile_ah", target_landmarks_2d=tgt_uv, landmark_vert_indices=lm_idx)
    res = calibrate_expression_sheet(
        verts,
        faces,
        morphs,
        spec,
        cam,
        reg_lambda=0.02,
        max_corrective_mm=4.0,
        upper_lip_indices=upper_lip,
        lower_lip_indices=lower_lip,
    )

    assert 0.55 <= res.arkit_weights["mouthSmileLeft"] <= 0.95
    assert 0.55 <= res.arkit_weights["mouthSmileRight"] <= 0.95
    assert 0.30 <= res.arkit_weights["jawOpen"] <= 0.65
    assert res.arkit_weights["browInnerUp"] < 0.15
    assert res.rms_px_after_weights < res.rms_px_before * 0.25
    assert res.rms_px_after_corrective <= res.rms_px_after_weights + 0.05
    assert res.max_corrective_mm_applied <= 4.01
    assert res.interpenetration_free
    assert res.lip_min_gap_mm is not None and res.lip_min_gap_mm >= 0.0

    # Hostile lip-crossing target: corrective guard must keep lips non-interpenetrating
    crossing_v = verts.copy()
    crossing_v[upper_lip, 2] -= 0.020
    crossing_v[lower_lip, 2] += 0.020
    bad_uv, _ = project_points_pinhole(crossing_v[lm_idx], cam["K"], cam["R"], cam["t"])
    res_safe = calibrate_expression_sheet(
        verts,
        faces,
        morphs,
        ExpressionTargetSpec("hostile_lip_press", bad_uv, lm_idx),
        cam,
        max_corrective_mm=4.0,
        upper_lip_indices=upper_lip,
        lower_lip_indices=lower_lip,
    )
    assert res_safe.interpenetration_free
    assert res_safe.lip_min_gap_mm is not None and res_safe.lip_min_gap_mm >= 0.0


# ---------------------------------------------------------------------------
# 5. Diphone Co-Articulated Lip-Sync, LiveLink CSV & BVH Retargeting
# ---------------------------------------------------------------------------


def test_lipsync_diphone_coarticulation_and_wav_audio(tmp_path: Path):
    assert len(CANONICAL_VISEMES_15) == 15
    assert set(VISEME_TO_ARKIT.keys()) == set(CANONICAL_VISEMES_15)
    assert ("PP", "aa") in DIPHONE_COARTICULATION_PAIRS

    # Synthetic spoken-like modulated audio waveform saved to a real WAV file
    sr = 16000
    dur = 2.4
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    env = 0.5 * (1.0 + np.sin(2.0 * math.pi * 2.5 * t)) * (t > 0.15) * (t < 2.25)
    audio = (0.4 * env * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)

    wav_path = tmp_path / "speech.wav"
    pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())

    track = generate_lipsync_track(
        audio_path=wav_path,
        transcript="Hello world, please show our smooth vocal motion!",
        fps=30.0,
        blink_interval_s=1.2,
    )
    assert track.n_frames >= 70
    assert track.viseme_weights.shape == (track.n_frames, 15)
    assert float(track.arkit_curves["jawOpen"].max()) > 0.25
    assert float(track.arkit_curves["mouthPucker"].max()) > 0.15
    assert float(track.arkit_curves["eyeBlinkLeft"].max()) > 0.70

    # Verify smooth diphone transitions (no single-frame 0->1 hard snap)
    max_step = float(np.max(np.abs(np.diff(track.viseme_weights[:, 1:], axis=0))))
    assert max_step < 0.75

    # Audio-only energy+ZCR fallback (no transcript)
    track_audio = generate_lipsync_track(audio_samples=audio, sample_rate=sr, fps=30.0)
    assert track_audio.backend == "audio_energy_zcr"
    assert float(track_audio.arkit_curves["jawOpen"].max()) > 0.15

    # JSON & glTF export round-trip
    out_json = track.save_json(tmp_path / "lipsync.json")
    assert out_json.is_file()
    gltf_anim = track.to_gltf_animation(target_node_index=2)
    assert gltf_anim["channels"][0]["target"]["path"] == "weights"
    assert len(gltf_anim["samplers"][0]["input_times_s"]) == track.n_frames


def test_livelink_csv_and_bvh_retarget_to_game53(tmp_path: Path):
    # 1. Synthetic Apple LiveLink Face 52-column CSV (PascalCase headers + clamping check)
    pascal_cols = [name[0].upper() + name[1:] for name in ARKIT_52]
    header = ["Timecode", "BlendShapeCount"] + pascal_cols + ["HeadYaw", "HeadPitch", "HeadRoll"]
    rows = []
    for f in range(5):
        vals = [0.0] * 52
        vals[ARKIT_52.index("eyeBlinkLeft")] = 0.25 * f
        vals[ARKIT_52.index("jawOpen")] = 1.4 if f == 4 else 0.2 * f  # >1.0 tests clamping!
        vals[ARKIT_52.index("mouthSmileLeft")] = -0.2 if f == 0 else 0.15 * f  # <0.0 tests clamping!
        rows.append([f"00:00:00:{f:02d}.000", "52"] + [f"{v:.4f}" for v in vals] + ["0.1", "-0.05", "0.02"])

    csv_path = tmp_path / "livelink_take.csv"
    csv_path.write_text("\n".join([",".join(header)] + [",".join(r) for r in rows]), encoding="utf-8")

    clip = load_livelink_csv(csv_path, fps=60.0)
    assert clip.n_frames == 5
    assert len(clip.curves) == 52
    assert set(clip.curves.keys()) == set(ARKIT_52)
    assert float(clip.curves["jawOpen"][4]) == pytest.approx(1.0)
    assert float(clip.curves["mouthSmileLeft"][0]) == pytest.approx(0.0)
    assert float(clip.curves["eyeBlinkLeft"][2]) == pytest.approx(0.5)
    assert clip.head_rotation_rad is not None and clip.head_rotation_rad.shape == (5, 3)

    # 2. Synthetic Mixamo-named BVH retargeted to moppet_game_53
    bvh_text = """HIERARCHY
ROOT mixamorig:Hips
{
    OFFSET 0.00 95.00 0.00
    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    JOINT mixamorig:Spine
    {
        OFFSET 0.00 10.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT mixamorig:Spine1
        {
            OFFSET 0.00 12.00 0.00
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT mixamorig:Neck
            {
                OFFSET 0.00 18.00 0.00
                CHANNELS 3 Zrotation Xrotation Yrotation
                JOINT mixamorig:Head
                {
                    OFFSET 0.00 10.00 0.00
                    CHANNELS 3 Zrotation Xrotation Yrotation
                    End Site
                    {
                        OFFSET 0.00 15.00 0.00
                    }
                }
            }
            JOINT mixamorig:LeftShoulder
            {
                OFFSET 5.00 14.00 0.00
                CHANNELS 3 Zrotation Xrotation Yrotation
                JOINT mixamorig:LeftArm
                {
                    OFFSET 12.00 0.00 0.00
                    CHANNELS 3 Zrotation Xrotation Yrotation
                    JOINT mixamorig:LeftForeArm
                    {
                        OFFSET 25.00 0.00 0.00
                        CHANNELS 3 Zrotation Xrotation Yrotation
                        End Site
                        {
                            OFFSET 24.00 0.00 0.00
                        }
                    }
                }
            }
        }
    }
    JOINT mixamorig:LeftUpLeg
    {
        OFFSET 9.00 -4.00 0.00
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT mixamorig:LeftLeg
        {
            OFFSET 0.00 -42.00 0.00
            CHANNELS 3 Zrotation Xrotation Yrotation
            End Site
            {
                OFFSET 0.00 -42.00 0.00
            }
        }
    }
}
MOTION
Frames: 3
Frame Time: 0.0333333
0.0 95.0 0.0  0.0 0.0 0.0  5.0 0.0 0.0  0.0 2.0 0.0  0.0 0.0 10.0  0.0 15.0 0.0  0.0 0.0 0.0  0.0 0.0 -30.0  0.0 45.0 0.0  0.0 10.0 0.0  0.0 -20.0 0.0
10.0 96.0 5.0 0.0 5.0 0.0  6.0 0.0 0.0  0.0 4.0 0.0  0.0 0.0 20.0  0.0 20.0 0.0  0.0 0.0 0.0  0.0 0.0 -45.0  0.0 60.0 0.0  0.0 20.0 0.0  0.0 -35.0 0.0
20.0 95.0 10.0 0.0 10.0 0.0 4.0 0.0 0.0 0.0 6.0 0.0  0.0 0.0 30.0  0.0 25.0 0.0  0.0 0.0 0.0  0.0 0.0 -60.0  0.0 75.0 0.0  0.0 30.0 0.0  0.0 -50.0 0.0
"""
    bvh_path = tmp_path / "walk.bvh"
    bvh_path.write_text(bvh_text, encoding="utf-8")

    body_clip = load_bvh_and_retarget(bvh_path, target_skeleton="moppet_game_53")
    assert body_clip.n_frames == 3
    assert body_clip.fps == pytest.approx(30.0, rel=1e-2)
    expected_bones = {"pelvis", "spine_01", "spine_02", "neck_01", "head", "clavicle_l", "upperarm_l", "lowerarm_l", "thigh_l", "calf_l"}
    assert expected_bones.issubset(set(body_clip.bone_names))
    assert set(body_clip.bone_names).issubset(set(MOPPET_GAME_53_BONES))
    # Root translation converted cm -> m (0..20 cm -> 0..0.20 m)
    assert np.allclose(body_clip.root_translation[2], [0.20, 0.95, 0.10], atol=1e-4)
    # All quaternions are unit length
    for bname, quats in body_clip.rotations_quat_xyzw.items():
        assert quats.shape == (3, 4)
        assert np.allclose(np.linalg.norm(quats, axis=1), 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 6. Learned Photo->Morph Regressor, BodyWrap, ActorMIXER & 4x Micro-PBR Synth
# ---------------------------------------------------------------------------


def test_morph_regressor_training_checkpoint_and_embeddings(tmp_path: Path):
    torch.manual_seed(123)
    morph_names = ["nose_width", "jaw_taper", "cheek_prominence", "lip_fullness", "eye_tilt", "chin_proj"]
    spec = SyntheticMorphDatasetSpec(morph_names=morph_names, seed=11)
    y_batch = spec.sample_random_morph_batch(8)
    assert y_batch.shape == (8, len(morph_names))
    assert float(y_batch.min()) >= -1.0 and float(y_batch.max()) <= 1.0

    # Synthetic multi-view DINOv2-shaped (B=8, V=3, D=1024) embeddings linearly correlated with targets
    rng = np.random.default_rng(19)
    proj = rng.standard_normal((len(morph_names), 1024)).astype(np.float32) * 0.35
    base_emb = y_batch @ proj  # (8, 1024)
    mv_emb = np.stack(
        [
            base_emb + rng.normal(0.0, 0.05, size=base_emb.shape).astype(np.float32),
            base_emb + rng.normal(0.0, 0.05, size=base_emb.shape).astype(np.float32),
            base_emb + rng.normal(0.0, 0.05, size=base_emb.shape).astype(np.float32),
        ],
        axis=1,
    )
    vm = np.ones((8, 3), dtype=bool)
    vm[:, 2] = False  # verify masked view support

    model = MorphRegressorNet(n_morphs=len(morph_names), embed_dim=1024, hidden_dim=128, n_res_blocks=2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    first = train_morph_regressor_step(model, opt, mv_emb, y_batch, view_mask=vm)
    last = first
    for _ in range(18):
        last = train_morph_regressor_step(model, opt, mv_emb, y_batch, view_mask=vm)
    assert last["loss"] < first["loss"] * 0.5

    # Checkpoint round-trip gives identical predictions
    pred_before = predict_morph_weights(mv_emb[0], model, morph_names, view_mask=vm[0])
    ckpt_p = save_morph_regressor_checkpoint(model, morph_names, tmp_path / "morph_reg.pt")
    model_rt, names_rt, _ = load_morph_regressor_checkpoint(ckpt_p)
    pred_after = predict_morph_weights(mv_emb[0], model_rt, names_rt, view_mask=vm[0])
    assert names_rt == morph_names
    for k in morph_names:
        assert -1.0 <= pred_after[k] <= 1.0
        assert pred_after[k] == pytest.approx(pred_before[k], abs=1e-5)

    # Offline embedding extraction fallback returns deterministic unit-norm (2, 1024) vectors
    imgs = [rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8) for _ in range(2)]
    embs, backend = extract_dinov2_embeddings(imgs, local_files_only=True, allow_fallback=True)
    assert embs.shape == (2, 1024)
    assert np.allclose(np.linalg.norm(embs, axis=1), 1.0, atol=1e-5)
    assert backend in ("dinov2_local", "deterministic_dct_fallback")


def test_body_wrap_converges_while_protecting_crevices():
    assert set(PROTECTED_CREVICE_NAMES) == {"eye_sockets", "underarms", "between_fingers", "between_toes"}

    # Source mesh with a recessed anatomical crevice in the center (like between_fingers / eye_sockets)
    src_v, src_f = _make_curved_face_patch(nx=17, nz=17, width=0.20, height=0.20)
    r_center = np.hypot(src_v[:, 0], src_v[:, 2])
    crevice_mask = r_center < 0.028
    # Carve a clean 12 mm recessed pocket into the source crevice
    pocket_depth = 0.012 * np.exp(-((r_center / 0.018) ** 2))
    src_v[:, 1] += pocket_depth.astype(np.float32)  # +Y is recessed inward

    # Target scan is shifted & gently curved outward (-Y by 14 mm) WITHOUT the fine recessed pocket
    tgt_v, tgt_f = _make_curved_face_patch(nx=17, nz=17, width=0.20, height=0.20)
    tgt_v[:, 1] -= 0.014

    # Wrap WITH crevice protection vs WITHOUT crevice protection
    res_prot = body_wrap_mesh(
        src_v,
        src_f,
        tgt_v,
        tgt_f,
        protected_crevice_masks={"between_fingers": crevice_mask},
        n_iters=6,
        max_disp_m=0.05,
        laplacian_weight=1.5,
    )
    res_unprot = body_wrap_mesh(
        src_v,
        src_f,
        tgt_v,
        tgt_f,
        protected_crevice_masks=None,
        n_iters=6,
        max_disp_m=0.05,
        laplacian_weight=0.5,
    )

    # Non-protected outer body converges tightly (< 1.5 mm) onto target scan
    assert res_prot.mean_surface_dist_mm < 1.5
    assert res_prot.protected_vert_count == int(np.sum(crevice_mask))
    assert res_prot.quality_report["degenerate_count"] == 0
    assert res_prot.quality_report["flipped_count"] == 0

    # Protected crevice retains its recessed pocket depth relative to both the surrounding rim
    # and the target scan surface, whereas unprotected shrink-wrap collapses it onto the target!
    rim_mask = (r_center >= 0.032) & (r_center <= 0.055)
    center_idx = int(np.argmin(r_center))
    orig_recess_mm = (float(src_v[center_idx, 1]) - float(np.mean(src_v[rim_mask, 1]))) * 1000.0
    prot_recess_mm = (float(res_prot.wrapped_verts[center_idx, 1]) - float(np.mean(res_prot.wrapped_verts[rim_mask, 1]))) * 1000.0
    prot_depth_vs_tgt_mm = (float(res_prot.wrapped_verts[center_idx, 1]) - float(tgt_v[center_idx, 1])) * 1000.0
    unprot_depth_vs_tgt_mm = (float(res_unprot.wrapped_verts[center_idx, 1]) - float(tgt_v[center_idx, 1])) * 1000.0
    assert abs(prot_recess_mm - orig_recess_mm) < 1.5
    assert prot_depth_vs_tgt_mm > 9.0
    assert unprot_depth_vs_tgt_mm < 2.5


def test_actor_mixer_blend_regional_randomize_and_json(tmp_path: Path):
    p_a = CharacterProfile(
        name="hero_a",
        morph_weights={"nose_width": 0.8, "eye_tilt": 0.6, "lip_fullness": 0.2, "torso_width": 0.9},
        skin_srgb=(0.82, 0.66, 0.58),
        hair_root_srgb=(0.20, 0.14, 0.10),
        hair_tip_srgb=(0.45, 0.35, 0.25),
    )
    p_b = CharacterProfile(
        name="hero_b",
        morph_weights={"nose_width": -0.4, "eye_tilt": -0.2, "lip_fullness": 0.8, "torso_width": -0.3},
        skin_srgb=(0.48, 0.51, 0.64),  # stylized lavender-blue skin!
        hair_root_srgb=(0.65, 0.62, 0.58),
        hair_tip_srgb=(0.90, 0.88, 0.84),
    )
    mixer = ActorMixer(
        presets={"hero_a": p_a, "hero_b": p_b},
        morph_bounds={"nose_width": (-0.6, 0.6), "torso_width": (-0.5, 0.7)},
    )

    # Global 50/50 blend (with bounds clamping respected)
    mid = mixer.blend({"hero_a": 1.0, "hero_b": 1.0})
    assert mid.morph_weights["nose_width"] == pytest.approx(0.2, abs=1e-5)
    assert mid.morph_weights["eye_tilt"] == pytest.approx(0.2, abs=1e-5)
    assert mid.morph_weights["lip_fullness"] == pytest.approx(0.5, abs=1e-5)
    # OKLab mid-skin stays strictly between warm & cool inputs
    assert 0.50 < mid.skin_srgb[0] < 0.80
    assert 0.55 < mid.skin_srgb[2] < 0.63

    # Regional sub-mix: 100% hero_a base, but 100% hero_b nose & mouth
    reg = mixer.blend_regional(
        {"hero_a": 1.0},
        {"nose": {"hero_b": 1.0}, "mouth": {"hero_b": 1.0}},
    )
    assert reg.morph_weights["nose_width"] == pytest.approx(-0.4, abs=1e-5)
    assert reg.morph_weights["lip_fullness"] == pytest.approx(0.8, abs=1e-5)
    assert reg.morph_weights["eye_tilt"] == pytest.approx(0.6, abs=1e-5)
    assert reg.morph_weights["torso_width"] == pytest.approx(0.7, abs=1e-5)  # clamped to max bound 0.7!

    # Deterministic bounded randomization
    r1 = mixer.randomize(seed=42, amount=0.6)
    r2 = mixer.randomize(seed=42, amount=0.6)
    assert r1.morph_weights == r2.morph_weights
    assert -0.6 <= r1.morph_weights["nose_width"] <= 0.6
    assert -0.5 <= r1.morph_weights["torso_width"] <= 0.7

    # Preset library JSON round-trip
    lib_p = mixer.save_presets_json(tmp_path / "mixer_presets.json")
    mixer_rt = ActorMixer.load_presets_json(lib_p)
    assert mixer_rt.list_presets() == ["hero_a", "hero_b"]
    mid_rt = mixer_rt.blend({"hero_a": 1.0, "hero_b": 1.0})
    assert mid_rt.morph_weights == pytest.approx(mid.morph_weights, abs=1e-6)


def test_pbr_synth_4x_upscale_and_micro_pbr():
    # Synthetic skin texture with fine periodic pore pattern
    yy, xx = np.mgrid[0:32, 0:32].astype(np.float32)
    pores = 0.04 * np.sin(xx * 1.4) * np.sin(yy * 1.4)
    alb_f = np.stack(
        [
            np.clip(0.74 + pores, 0.0, 1.0),
            np.clip(0.58 + pores * 0.9, 0.0, 1.0),
            np.clip(0.51 + pores * 0.8, 0.0, 1.0),
        ],
        axis=-1,
    ).astype(np.float32)
    alb_u8 = np.round(alb_f * 255.0).astype(np.uint8)

    up_u8 = upscale_skin_4x(alb_u8)
    up_f = upscale_skin_4x(alb_f)
    assert up_u8.shape == (128, 128, 3) and up_u8.dtype == np.uint8
    assert up_f.shape == (128, 128, 3) and up_f.dtype == np.float32
    assert float(up_f.min()) >= 0.0 and float(up_f.max()) <= 1.0

    # Micro-PBR synthesis with tilted macro normal
    macro_n = np.tile(np.array([0.2, -0.15, 0.9682458], dtype=np.float32), (128, 128, 1))
    pbr = synthesize_micro_pbr_from_albedo(up_f, macro_normal=macro_n, pore_strength=0.5, roughness_base=0.52)
    assert pbr["normal"].shape == (128, 128, 3)
    assert pbr["micro_normal"].shape == (128, 128, 3)
    assert pbr["roughness"].shape == (128, 128)
    assert pbr["cavity"].shape == (128, 128)
    assert np.allclose(np.linalg.norm(pbr["normal"], axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(pbr["micro_normal"], axis=-1), 1.0, atol=1e-5)
    assert float(pbr["roughness"].min()) >= 0.08 and float(pbr["roughness"].max()) <= 0.96
    assert abs(float(np.mean(pbr["roughness"])) - 0.52) < 0.08
    assert float(pbr["cavity"].min()) >= 0.15 and float(pbr["cavity"].max()) <= 1.0
    # Pore variation produced non-flat micro-normals and non-constant roughness
    assert float(np.std(pbr["micro_normal"][..., 0])) > 1e-3
    assert float(np.std(pbr["roughness"])) > 1e-3


# ---------------------------------------------------------------------------
# 7. Rust-vs-NumPy Parity for All 4 Phase 3 `sculpt_anim` Kernels
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not has_sculpt_anim_rust_ops(),
    reason="moppet_core shared library does not yet export Phase 3 sculpt_anim symbols (awaiting coordinator rebuild)",
)
def test_sculpt_anim_rust_vs_numpy_parity():
    rng = np.random.default_rng(2026)

    # 1. cb_eval_bary_attach_f32
    hv, hf = _make_curved_face_patch(nx=10, nz=10)
    n_att = 64
    ti = rng.integers(0, len(hf), size=n_att, dtype=np.uint32)
    raw_b = rng.random((n_att, 3), dtype=np.float32)
    bary = raw_b / raw_b.sum(axis=1, keepdims=True)
    offs = rng.normal(0.0, 0.005, size=(n_att, 3)).astype(np.float32)
    out_r = eval_bary_attach(hv, hf, ti, bary, offs, pull_scale=0.85, force_numpy=False)
    out_n = eval_bary_attach(hv, hf, ti, bary, offs, pull_scale=0.85, force_numpy=True)
    assert np.allclose(out_r, out_n, atol=1e-4)

    # 2. cb_blend_wrinkle_maps_f32
    w_sets, r_mask = synthesize_procedural_wrinkle_maps(size=32)
    bn = np.zeros((32, 32, 3), dtype=np.float32)
    bn[..., 0] = 0.1
    bn[..., 2] = 0.9949874
    br = np.full((32, 32), 0.50, dtype=np.float32)
    nr, rr = blend_wrinkle_maps(
        bn,
        br,
        w_sets[WRINKLE_SET_NAMES[0]],
        w_sets[WRINKLE_SET_NAMES[1]],
        w_sets[WRINKLE_SET_NAMES[2]],
        r_mask,
        (0.7, 0.4, 0.9),
        (-0.03, -0.02, -0.04),
        force_numpy=False,
    )
    nn, rn = blend_wrinkle_maps(
        bn,
        br,
        w_sets[WRINKLE_SET_NAMES[0]],
        w_sets[WRINKLE_SET_NAMES[1]],
        w_sets[WRINKLE_SET_NAMES[2]],
        r_mask,
        (0.7, 0.4, 0.9),
        (-0.03, -0.02, -0.04),
        force_numpy=True,
    )
    assert np.allclose(nr, nn, atol=1e-4)
    assert np.allclose(rr, rn, atol=1e-4)

    # 3. cb_mixer_blend_morphs_f32
    mat = rng.uniform(-1.0, 1.0, size=(5, 40)).astype(np.float32)
    mix = np.array([0.4, 0.2, 0.8, 0.1, 0.5], dtype=np.float32)
    lo = np.full(40, -0.6, dtype=np.float32)
    hi = np.full(40, 0.6, dtype=np.float32)
    mr = mixer_blend_morphs(mat, mix, min_bounds=lo, max_bounds=hi, normalize_sum=True, force_numpy=False)
    mn = mixer_blend_morphs(mat, mix, min_bounds=lo, max_bounds=hi, normalize_sum=True, force_numpy=True)
    assert np.allclose(mr, mn, atol=1e-4)

    # 4. cb_pointmap_sculpt_step_f32
    a_pos = hv[rng.choice(len(hv), size=12, replace=False)]
    a_dlt = rng.normal(0.0, 0.008, size=(12, 3)).astype(np.float32)
    a_rad = rng.uniform(0.02, 0.06, size=12).astype(np.float32)
    a_wt = rng.uniform(0.3, 1.2, size=12).astype(np.float32)
    rmask = rng.uniform(0.0, 1.0, size=len(hv)).astype(np.float32)
    sr = pointmap_sculpt_step(hv, a_pos, a_dlt, a_rad, a_wt, region_mask=rmask, max_step_m=0.005, force_numpy=False)
    sn = pointmap_sculpt_step(hv, a_pos, a_dlt, a_rad, a_wt, region_mask=rmask, max_step_m=0.005, force_numpy=True)
    assert np.allclose(sr, sn, atol=1e-4)

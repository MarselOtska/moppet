"""Unit tests verifying Deep CC5 Audit & Folder-by-Folder Audit enhancements (#16-#31).

Covers:
  - #16 Modular composable hair elements (bangs, ponytail, bun, beard, 3D brows)
  - #17 16-bit high-frequency displacement maps (micro-pore PBR + 3-region wrinkles)
  - #18 Sub-dermal capillary redness SkinGen layer + dynamic wrinkle blood-flow tint
  - #20 MorphBank regional exclusion (`exclude_nails`) & co-deformation hook tracking (`eyes`/`teeth`)
  - #21 Automatic foot grounding (`ground_character_feet` -> Z=0.0) & `reset_bone_scales`
  - #23 Tangent-preserving Delta-Mush smoothing & neck-seam stabilization
  - #27 Eye-Look-to-Brow sympathetic sync, multiplicative corrective combos & 4-track timeline
  - #29 Full SkinGen procedural archetypes (`acne`, `scales`, `liquid_sweat`) + side-UV skin sampling + melanin/redness curve
  - #31 Closed-blink eyelash clearance (`correct_blink_eyelash_pose`)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from moppet.anim.retarget import (
    CALIBRATION_5TRACK_QA_SPEC,
    FACIAL_TIMELINE_TRACKS_4,
    apply_eye_look_brow_sync,
    evaluate_corrective_combos,
)
from moppet.base.morph_bank import MorphBank
from moppet.mix.mixer import apply_delta_mush, stabilize_neck_seam
from moppet.rig.eye_attach_align import correct_blink_eyelash_pose
from moppet.rig.joint_from_vert import (
    JointSpec,
    build_joint_regressor_from_mesh,
    ground_character_feet,
    recompute_rig_from_mesh,
    reset_bone_scales,
)
from moppet.rig.wrinkles import (
    evaluate_wrinkle_blood_flow,
    synthesize_procedural_wrinkle_maps,
    synthesize_wrinkle_displacement_maps,
)
from moppet.skin.pbr_synth import save_displacement_16bit_png, synthesize_micro_pbr_from_albedo
from moppet.skin.skingen import (
    SkinLayer,
    apply_melanin_redness_curve,
    apply_skingen_stack,
    sample_clean_skin_uv,
)
from moppet.stages.hair_archetypes import (
    MODULAR_HAIR_ELEMENT_KINDS,
    compose_modular_hair,
    generate_hair_archetype,
    generate_modular_hair_element,
)


def _make_sphere_mesh(n_lat: int = 12, n_lon: int = 16, radius: float = 0.11, center=(0.0, 0.0, 1.62)):
    verts = []
    for i in range(n_lat + 1):
        phi = np.pi * i / n_lat
        for j in range(n_lon):
            theta = 2.0 * np.pi * j / n_lon
            x = center[0] + radius * np.sin(phi) * np.cos(theta)
            y = center[1] + radius * np.sin(phi) * np.sin(theta)
            z = center[2] + radius * np.cos(phi)
            verts.append([x, y, z])
    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + jn
            d = (i + 1) * n_lon + j
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def test_modular_hair_elements_and_composition() -> None:
    head_v, _ = _make_sphere_mesh()
    base = generate_hair_archetype("side_part_bob", head_v, seed=11)
    elems = [generate_modular_hair_element(k, head_v, seed=20 + i) for i, k in enumerate(MODULAR_HAIR_ELEMENT_KINDS)]
    for el, k in zip(elems, MODULAR_HAIR_ELEMENT_KINDS):
        assert el.archetype == k
        assert len(el.verts) > 0 and len(el.faces) > 0
        assert int(el.faces.max()) < len(el.verts)
        assert el.normals is not None and el.tangents is not None
    composed = compose_modular_hair(base, [elems[0], elems[-1]])
    assert len(composed.verts) == len(base.verts) + len(elems[0].verts) + len(elems[-1].verts)
    assert len(composed.faces) == len(base.faces) + len(elems[0].faces) + len(elems[-1].faces)
    assert int(composed.faces.max()) < len(composed.verts)


def test_skingen_extended_layers_sampling_and_tonal_curve() -> None:
    h, w = 128, 128
    alb = np.full((h, w, 3), [0.48, 0.51, 0.64], dtype=np.float32)  # Vela Marr #7B82A3
    rgh = np.full((h, w), 0.52, dtype=np.float32)
    nrm = np.zeros((h, w, 3), dtype=np.float32)
    nrm[..., 2] = 1.0

    layers = [
        SkinLayer(name="cap_red", kind="capillary_redness", color_srgb="#B05860", opacity=0.22, blend_mode="soft_light"),
        SkinLayer(name="sweat", kind="liquid_sweat", color_srgb="#FFFFFF", opacity=0.08, roughness_delta=-0.18),
        SkinLayer(name="scales", kind="scales", color_srgb="#8C96B8", opacity=0.25, normal_strength=0.4),
        SkinLayer(name="acne", kind="acne", color_srgb="#8A4A52", opacity=0.20, seed=7),
    ]
    out_alb, out_rgh, out_nrm = apply_skingen_stack(alb, rgh, nrm, layers)
    assert out_alb.shape == alb.shape
    assert float(np.max(np.abs(out_alb - alb))) > 0.01
    assert float(out_rgh.min()) < 0.50
    assert float(np.abs(out_nrm[..., :2]).max()) > 0.01

    stats = sample_clean_skin_uv(alb)
    assert stats["pixel_count"] > 0
    assert np.allclose(stats["median_srgb"], [0.48, 0.51, 0.64], atol=1e-3)

    darker = apply_melanin_redness_curve(alb, melanin=0.5, redness=0.3, yellowness=0.2)
    assert float(darker.mean()) < float(alb.mean())


def test_morph_exclusion_masks_and_codeformation_hooks() -> None:
    v0 = np.zeros((20, 3), dtype=np.float32)
    d_arm = np.ones((20, 3), dtype=np.float32) * 0.02
    d_eye = np.ones((20, 3), dtype=np.float32) * 0.01
    d_mouth = np.ones((20, 3), dtype=np.float32) * 0.01
    bank = MorphBank.from_arrays({"arm_thick": d_arm, "eye_size": d_eye, "mouth_width": d_mouth})
    nails = [16, 17, 18, 19]

    v_def, hooks = bank.apply_morphs_with_masks(
        v0,
        {"arm_thick": 1.0, "eye_size": 0.5, "mouth_width": 0.5},
        nail_vertex_indices=nails,
        exclude_nails=True,
    )
    assert "eye_size" in hooks["eyes"]
    assert "mouth_width" in hooks["teeth"]
    # Nail vertices did NOT receive arm_thick delta (only eye + mouth deltas = 0.01)
    assert np.allclose(v_def[nails], 0.01, atol=1e-6)
    assert np.allclose(v_def[0], 0.03, atol=1e-6)


def test_foot_grounding_and_reset_bone_scales() -> None:
    verts, _ = _make_sphere_mesh(center=(0.0, 0.0, 0.55))
    joints = [
        JointSpec("root", None, (0.0, 0.0, 0.45), (0.0, 0.0, 0.55)),
        JointSpec("spine", "root", (0.0, 0.0, 0.55), (0.0, 0.0, 0.65)),
    ]
    reg = build_joint_regressor_from_mesh(verts, joints, k_neighbors=8)
    rig = recompute_rig_from_mesh(verts, reg, joints)
    # Introduce synthetic scale shear on world transform to verify reset_bone_scales strips it
    rig.world_transforms_4x4[:, :3, :3] *= 1.35
    clean_rig = reset_bone_scales(rig, joints)
    for i in range(len(joints)):
        r = clean_rig.world_transforms_4x4[i, :3, :3]
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-5)
        assert abs(float(np.linalg.det(r)) - 1.0) < 1e-5

    v_g, dz, rig_g = ground_character_feet(verts, clean_rig, target_z=0.0, heel_offset_m=0.025)
    assert abs(float(v_g[:, 2].min()) - 0.025) < 1e-4
    assert rig_g is not None
    assert np.allclose(rig_g.heads[:, 2], clean_rig.heads[:, 2] + dz, atol=1e-5)


def test_delta_mush_neck_seam_and_blink_eyelash_clearance() -> None:
    rest_v, faces = _make_sphere_mesh(n_lat=10, n_lon=14)
    # Inject a harsh pinch on one ring of deformed vertices
    def_v = rest_v.copy()
    pinch_idx = np.arange(14 * 4, 14 * 5)
    def_v[pinch_idx, 0] *= 0.65
    def_v[pinch_idx, 2] += 0.022
    smoothed = stabilize_neck_seam(rest_v, def_v, faces, pinch_idx, iterations=12, strength=0.4)
    # Distance to rest ring should strictly decrease after neck Delta-Mush stabilization
    err_before = float(np.linalg.norm(def_v[pinch_idx] - rest_v[pinch_idx], axis=1).mean())
    err_after = float(np.linalg.norm(smoothed[pinch_idx] - rest_v[pinch_idx], axis=1).mean())
    assert err_after < err_before

    dm = apply_delta_mush(rest_v, def_v, faces, iterations=8, strength=0.3)
    assert dm.shape == rest_v.shape and np.all(np.isfinite(dm))

    # Blink eyelash clearance check: penetrating lashes pushed strictly >= 0.4 mm clear of lower lid
    lower_lid = np.array([[x, -0.08, 1.60] for x in np.linspace(-0.02, 0.02, 12)], dtype=np.float32)
    upper_lash = lower_lid.copy()
    upper_lash[:, 2] -= 0.0015  # 1.5mm poke-through
    fixed_lash, min_gap = correct_blink_eyelash_pose(upper_lash, lower_lid, blink_weight=1.0, min_clearance_m=0.0005)
    assert min_gap >= 0.00049
    assert float(fixed_lash[:, 1].mean()) < float(upper_lash[:, 1].mean())  # subtle anterior outward curl


def test_displacement_16bit_wrinkle_flow_and_eye_brow_sync(tmp_path: Path) -> None:
    alb = np.full((64, 64, 3), 0.65, dtype=np.float32)
    alb[16:48, 16:48] += 0.05 * np.sin(np.linspace(0, 12, 32))[None, :, None]
    pbr = synthesize_micro_pbr_from_albedo(alb)
    assert pbr["displacement_u16"].dtype == np.uint16
    out_png = save_displacement_16bit_png(pbr["displacement_u16"], tmp_path / "disp16.png")
    loaded = cv2.imread(str(out_png), cv2.IMREAD_UNCHANGED)
    assert loaded is not None and loaded.dtype == np.uint16 and loaded.shape == (64, 64)

    w_disp = synthesize_wrinkle_displacement_maps(size=64)
    assert len(w_disp) == 3 and all(arr.dtype == np.uint16 for arr in w_disp.values())

    _, reg_mask = synthesize_procedural_wrinkle_maps(size=64)
    flushed = evaluate_wrinkle_blood_flow(alb, reg_mask, (0.9, 0.0, 0.8), strength=0.20)
    assert flushed.shape == alb.shape and float(np.max(np.abs(flushed - alb))) > 0.01

    synced = apply_eye_look_brow_sync({"eyeLookUpLeft": 1.0, "eyeLookDownRight": 0.5})
    assert synced["browInnerUp"] >= 0.25
    assert synced["browOuterUpLeft"] >= 0.20
    assert synced["browDownRight"] >= 0.07

    combos = evaluate_corrective_combos({"eyeBlinkLeft": 0.8, "cheekSquintLeft": 0.5, "jawOpen": 0.6, "mouthSmileLeft": 0.5})
    assert abs(combos["C_BlinkL_CheekSquintL"] - 0.4) < 1e-6
    assert abs(combos["C_JawOpen_SmileL"] - 0.3) < 1e-6
    assert set(FACIAL_TIMELINE_TRACKS_4.keys()) == {"muscle", "eye_blink", "eye", "head"}
    assert len(CALIBRATION_5TRACK_QA_SPEC) == 5


def test_phase4_audit_bone_lod_atlas_subd_pinweights_filmback_and_hidegroups() -> None:
    from moppet.eval.render_passes import CAMERA_FILM_BACK_PRESETS, focal_mm_to_vfov_deg
    from moppet.export.lod_baker import (
        MATERIALX_USD_BINDINGS,
        apply_subd_volume_compensation,
        pack_single_uv_atlas,
        reduce_skeleton_lod,
    )
    from moppet.rig.collision_shapes import BAKE_POSE_PRESETS, HAND_FINGER_PUPPET_PRESETS, SPRING_BONE_PRESETS
    from moppet.wardrobe.conform import generate_softcloth_pin_weights
    from moppet.wardrobe.cull_body import AUTO_HIDE_BODY_GROUPS_11, classify_body_hide_groups

    # #19 Soft-cloth pin weight map: pinned at top (0.0), free at bottom hem (1.0)
    garment_v = np.array([[0.0, 0.0, z] for z in np.linspace(0.6, 1.4, 20)], dtype=np.float32)
    pin_w = generate_softcloth_pin_weights(garment_v, garment_kind="jacket")
    assert float(pin_w[-1]) == 0.0 and float(pin_w[0]) == 1.0
    assert np.all(generate_softcloth_pin_weights(garment_v, garment_kind="boots") == 0.0)

    # #26 11-region anatomical auto-hide matrix
    body_v = np.array(
        [[x, 0.0, z] for z in np.linspace(0.0, 1.72, 18) for x in (-0.35, 0.0, 0.35)],
        dtype=np.float32,
    )
    groups = classify_body_hide_groups(body_v)
    assert tuple(groups.keys()) == AUTO_HIDE_BODY_GROUPS_11
    assert int(groups["head"].sum()) > 0 and int(groups["torso"].sum()) > 0

    # #24 Hierarchical bone-LOD reduction (fingers/eye/jaw/ball collapse to hand/head/foot with sum(w)==1)
    bones = ["root", "pelvis", "head", "eye_l", "jaw", "hand_l", "index_01_l", "foot_l", "ball_l"]
    skin_idx = np.array([[3, 4, 6, 8], [2, 5, 7, 0]], dtype=np.int32)
    skin_w = np.array([[0.25, 0.25, 0.30, 0.20], [0.40, 0.30, 0.20, 0.10]], dtype=np.float32)
    kept_b, red_idx, red_w = reduce_skeleton_lod(bones, skin_idx, skin_w, role="crowd")
    assert len(kept_b) < len(bones)
    assert "index_01_l" not in kept_b and "eye_l" not in kept_b and "ball_l" not in kept_b
    assert "head" in kept_b and "hand_l" in kept_b and "foot_l" in kept_b
    assert np.allclose(red_w.sum(axis=1), 1.0, atol=1e-5)
    assert int(red_idx.max()) < len(kept_b)

    # #22 Single-atlas UV packer
    u1 = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    packed, rects = pack_single_uv_atlas([u1, u1, u1, u1], gutter_uv=0.01)
    assert len(packed) == 4 and len(rects) == 4
    assert float(packed[0][:, 0].max()) < float(packed[1][:, 0].min())  # strictly non-overlapping

    # #25 SubD volume compensation pushes convex sphere subtly outward
    sv, sf = _make_sphere_mesh(radius=0.10, center=(0.0, 0.0, 0.0))
    comp = apply_subd_volume_compensation(sv, sf, subd_level=1, strength=0.2)
    assert float(np.linalg.norm(comp, axis=1).mean()) > float(np.linalg.norm(sv, axis=1).mean())

    # #28 Film-back presets, #30 MaterialX/USD bindings, #31 Bake/Spring/Hand presets
    assert "full_frame_35mm" in CAMERA_FILM_BACK_PRESETS and "arri_alexa" in CAMERA_FILM_BACK_PRESETS
    vfov50 = focal_mm_to_vfov_deg(50.0, "full_frame_35mm")
    assert 26.0 < vfov50 < 28.0
    assert "skin" in MATERIALX_USD_BINDINGS and "hair_card" in MATERIALX_USD_BINDINGS
    assert "neutral_bake_full" in BAKE_POSE_PRESETS
    assert "hair_ponytail" in SPRING_BONE_PRESETS
    assert "fist_down" in HAND_FINGER_PUPPET_PRESETS

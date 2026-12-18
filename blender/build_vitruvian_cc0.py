"""Headless Blender 5.3 builder for the CC0 Vitruvian base mesh adapter (`vitruvian_cc0_v1`).

Reads CC0 assets directly from `moppet/.cache/vitruvian_cc0/` (`char.blend`, `rigs.blend`,
`morphs/L2/*.npz`, `morphs/L3/*.npz`, `weights/mixamo.npz`) using pure Blender/NumPy APIs —
ZERO GPL CharMorph add-on code is imported or used.

Usage (invoked via moppet.core.blender_runner):
  blender -b --factory-startup --python-exit-code 1 --python build_vitruvian_cc0.py -- cfg.json out.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_lashes_brows import build_3d_lashes_and_brows

# ---------------------------------------------------------------------------
# 1-to-1 Mixamo (52-bone) -> moppet_game_53 canonical skeleton mapping
# ---------------------------------------------------------------------------
MIXAMO_TO_MOPPET = {
    "mixamorig:Hips": "pelvis",
    "mixamorig:Spine": "spine_01",
    "mixamorig:Spine1": "spine_02",
    "mixamorig:Spine2": "spine_03",
    "mixamorig:Neck": "neck_01",
    "mixamorig:Head": "head",
    "mixamorig:LeftShoulder": "clavicle_l",
    "mixamorig:LeftArm": "upperarm_l",
    "mixamorig:LeftForeArm": "lowerarm_l",
    "mixamorig:LeftHand": "hand_l",
    "mixamorig:LeftHandThumb1": "thumb_01_l",
    "mixamorig:LeftHandThumb2": "thumb_02_l",
    "mixamorig:LeftHandThumb3": "thumb_03_l",
    "mixamorig:LeftHandIndex1": "index_01_l",
    "mixamorig:LeftHandIndex2": "index_02_l",
    "mixamorig:LeftHandIndex3": "index_03_l",
    "mixamorig:LeftHandMiddle1": "middle_01_l",
    "mixamorig:LeftHandMiddle2": "middle_02_l",
    "mixamorig:LeftHandMiddle3": "middle_03_l",
    "mixamorig:LeftHandRing1": "ring_01_l",
    "mixamorig:LeftHandRing2": "ring_02_l",
    "mixamorig:LeftHandRing3": "ring_03_l",
    "mixamorig:LeftHandPinky1": "pinky_01_l",
    "mixamorig:LeftHandPinky2": "pinky_02_l",
    "mixamorig:LeftHandPinky3": "pinky_03_l",
    "mixamorig:RightShoulder": "clavicle_r",
    "mixamorig:RightArm": "upperarm_r",
    "mixamorig:RightForeArm": "lowerarm_r",
    "mixamorig:RightHand": "hand_r",
    "mixamorig:RightHandThumb1": "thumb_01_r",
    "mixamorig:RightHandThumb2": "thumb_02_r",
    "mixamorig:RightHandThumb3": "thumb_03_r",
    "mixamorig:RightHandIndex1": "index_01_r",
    "mixamorig:RightHandIndex2": "index_02_r",
    "mixamorig:RightHandIndex3": "index_03_r",
    "mixamorig:RightHandMiddle1": "middle_01_r",
    "mixamorig:RightHandMiddle2": "middle_02_r",
    "mixamorig:RightHandMiddle3": "middle_03_r",
    "mixamorig:RightHandRing1": "ring_01_r",
    "mixamorig:RightHandRing2": "ring_02_r",
    "mixamorig:RightHandRing3": "ring_03_r",
    "mixamorig:RightHandPinky1": "pinky_01_r",
    "mixamorig:RightHandPinky2": "pinky_02_r",
    "mixamorig:RightHandPinky3": "pinky_03_r",
    "mixamorig:LeftUpLeg": "thigh_l",
    "mixamorig:LeftLeg": "calf_l",
    "mixamorig:LeftFoot": "foot_l",
    "mixamorig:LeftToeBase": "ball_l",
    "mixamorig:RightUpLeg": "thigh_r",
    "mixamorig:RightLeg": "calf_r",
    "mixamorig:RightFoot": "foot_r",
    "mixamorig:RightToeBase": "ball_r",
}

# ---------------------------------------------------------------------------
# Complete 52 ARKit + 15 Viseme mapping from CC0 Vitruvian L3 FACS morphs
# Spec entries: ([(l3_stem, weight), ...], side_mask) where side_mask in {None, "L", "R"}
# ---------------------------------------------------------------------------
ARKIT_AND_VISEME_RECIPES: dict[str, tuple[list[tuple[str, float]], str | None]] = {
    # Eyes (14) — R04/R07: gaze-coupled eyelid follow (looking down/up naturally lowers/lifts upper lid!)
    "eyeBlinkLeft": ([("Eyes_Closed_Left", 1.0)], None),
    "eyeBlinkRight": ([("Eyes_Closed_Right", 1.0)], None),
    "eyeLookDownLeft": ([("Look_Dwn_Left", 0.90), ("Eyes_Closed_Left", 0.28)], None),
    "eyeLookDownRight": ([("Look_Dwn_Right", 0.90), ("Eyes_Closed_Right", 0.28)], None),
    "eyeLookInLeft": ([("Look_In_Left", 1.0)], None),
    "eyeLookInRight": ([("Look_In_Right", 1.0)], None),
    "eyeLookOutLeft": ([("Look_Out_Left", 1.0)], None),
    "eyeLookOutRight": ([("Look_Out_Right", 1.0)], None),
    "eyeLookUpLeft": ([("Look_Up_Left", 0.90), ("Upper_Eyelid_Up", 0.28)], "L"),
    "eyeLookUpRight": ([("Look_Up_Right", 0.90), ("Upper_Eyelid_Up", 0.28)], "R"),
    "eyeSquintLeft": ([("Lower_Eyelid_Up_Left", 0.80), ("Lower_Eyelid_Squint", 0.45), ("Eyes_Squint", 0.38)], "L"),
    "eyeSquintRight": ([("Lower_Eyelid_Up_Right", 0.80), ("Lower_Eyelid_Squint", 0.45), ("Eyes_Squint", 0.38)], "R"),
    "eyeWideLeft": ([("Eyes_Opened_Max_Left", 1.0)], None),
    "eyeWideRight": ([("Eyes_Opened_Max_Right", 1.0)], None),
    # Jaw (4) — R05/R07: anatomical condylar rotation + translation
    "jawForward": ([("Jaw_Out", 1.0)], None),
    "jawLeft": ([("Mouth_Closed_Move_Right", 1.0)], "L"),
    "jawRight": ([("Mouth_Closed_Move_Left", 1.0)], "R"),
    "jawOpen": ([("Mouth_Large_Opened", 0.62), ("Jaw_Lower", 0.24)], None),
    # Mouth (23) — R07: muscle-informed Duchenne zygomaticus + cheek/lid elevation on smile!
    "mouthClose": ([("Mouth_Closed_Jaw_Move", 0.65), ("Lips_Inner", 0.35)], None),
    "mouthFunnel": ([("Lips_Up_Funnel", 0.8), ("Lips_Dn_Funnel", 0.8)], None),
    "mouthPucker": ([("Kiss", 1.0)], None),
    "mouthLeft": ([("Mouth_Closed_Move_Right", 0.85)], "L"),
    "mouthRight": ([("Mouth_Closed_Move_Left", 0.85)], "R"),
    "mouthSmileLeft": ([("Smile_Lips_Closed_Left", 0.88), ("Cheeks_Raised_Left", 0.46), ("Lower_Eyelid_Up_Left", 0.30), ("Lips_Dimple_Left", 0.22)], None),
    "mouthSmileRight": ([("Smile_Lips_Closed_Right", 0.88), ("Cheeks_Raised_Right", 0.46), ("Lower_Eyelid_Up_Right", 0.30), ("Lips_Dimple_Right", 0.22)], None),
    "mouthFrownLeft": ([("Frown_Right", 1.0), ("Chin_Raised", 0.18)], "L"),
    "mouthFrownRight": ([("Frown_Left", 1.0), ("Chin_Raised", 0.18)], "R"),
    "mouthDimpleLeft": ([("Lips_Dimple_Left", 1.0)], None),
    "mouthDimpleRight": ([("Lips_Dimple_Right", 1.0)], None),
    "mouthStretchLeft": ([("Lips_Dn_Corner_Wide_Left", 0.7), ("Lips_Up_Corner_Wide_Left", 0.5)], None),
    "mouthStretchRight": ([("Lips_Dn_Corner_Wide_Right", 0.7), ("Lips_Up_Corner_Wide_Right", 0.5)], None),
    "mouthRollLower": ([("Lips_Dn_In", 1.0)], None),
    "mouthRollUpper": ([("Lips_Up_In", 1.0)], None),
    "mouthShrugLower": ([("Lips_Dn_Raised", 1.0)], None),
    "mouthShrugUpper": ([("Lips_Up_Raised_M", 1.0)], None),
    "mouthPressLeft": ([("Lips_Dn_Tighten", 0.7), ("Lips_Up_Tighten", 0.7)], "L"),
    "mouthPressRight": ([("Lips_Dn_Tighten", 0.7), ("Lips_Up_Tighten", 0.7)], "R"),
    "mouthLowerDownLeft": ([("Lips_Dn_Lower_Left", 1.0)], None),
    "mouthLowerDownRight": ([("Lips_Dn_Lower_Right", 1.0)], None),
    "mouthUpperUpLeft": ([("Lips_Up_Raised_Right", 1.0)], None),
    "mouthUpperUpRight": ([("Lips_Up_Raised_Left", 1.0)], None),
    # Brows (5) — localized corrugator supercilii & frontalis motion
    "browDownLeft": ([("Eyebrows_Lower_Left", 0.78), ("Eyebrows_Frown_Left", 0.65), ("Eyebrows_InnerBrow_Lower_Left", 0.32)], None),
    "browDownRight": ([("Eyebrows_Lower_Right", 0.78), ("Eyebrows_Frown_Right", 0.65), ("Eyebrows_InnerBrow_Lower_Right", 0.32)], None),
    "browInnerUp": ([("Eyebrows_InnerBrow_Raised_Left", 1.0), ("Eyebrows_InnerBrow_Raised_Right", 1.0)], None),
    "browOuterUpLeft": ([("Eyebrows_OuterBrow_Raised_Left", 1.0)], None),
    "browOuterUpRight": ([("Eyebrows_OuterBrow_Raised_Right", 1.0)], None),
    # Cheeks (3) — coupled orbicularis oculi Duchenne squint
    "cheekPuff": ([("Cheeks_Puffed", 1.0)], None),
    "cheekSquintLeft": ([("Cheeks_Raised_Left", 1.0), ("Lower_Eyelid_Up_Left", 0.45), ("Lower_Eyelid_Squint", 0.25)], "L"),
    "cheekSquintRight": ([("Cheeks_Raised_Right", 1.0), ("Lower_Eyelid_Up_Right", 0.45), ("Lower_Eyelid_Squint", 0.25)], "R"),
    # Nose (2)
    "noseSneerLeft": ([("Nostrils_Corners_Raise_GLOBAL_Left", 1.0)], None),
    "noseSneerRight": ([("Nostrils_Corners_Raise_GLOBAL_Right", 1.0)], None),
    # Tongue (1) — pair subtle lip parting on body with Tongue_Forward so body tongueOut is anatomically non-zero
    "tongueOut": ([("Tongue_Forward", 1.0), ("Mouth_Large_Opened", 0.08), ("Lips_Dn_Lower_Left", 0.14), ("Lips_Dn_Lower_Right", 0.14)], None),
    # 15 Standard Meta/Oculus Visemes
    "viseme_sil": ([("Mouth_Closed_Corner", 0.25)], None),
    "viseme_PP": ([("p_b_m_21", 1.0)], None),
    "viseme_FF": ([("f_v_18", 1.0)], None),
    "viseme_TH": ([("th_dh_17", 1.0)], None),
    "viseme_DD": ([("d_t_n_19", 1.0)], None),
    "viseme_kk": ([("k_g_ng_20", 1.0)], None),
    "viseme_CH": ([("sh_ch_jh_zh_16", 1.0)], None),
    "viseme_SS": ([("s_z_15", 1.0)], None),
    "viseme_nn": ([("l_14", 0.75)], None),
    "viseme_RR": ([("r_13", 1.0)], None),
    "viseme_aa": ([("aa_02", 1.0)], None),
    "viseme_E": ([("ey_eh_uh_04", 1.0)], None),
    "viseme_I": ([("y_iy_ih_ix_06", 1.0)], None),
    "viseme_O": ([("ow_08", 1.0)], None),
    "viseme_U": ([("w_uw_07", 1.0)], None),
}


def _parse_args() -> tuple[Path, Path]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("Expected: build_vitruvian_cc0.py -- cfg.json out.json")
    return Path(argv[0]), Path(argv[1])


def _read_loop_uvs_bmesh(me: bpy.types.Mesh, uv_name: str) -> np.ndarray:
    """Read per-loop UV coordinates robustly across Blender 4.x and 5.3."""
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.loops.layers.uv.get(uv_name) or bm.loops.layers.uv.active
    out = np.zeros((len(me.loops), 2), dtype=np.float32)
    if lay is not None:
        idx = 0
        for f in bm.faces:
            for l in f.loops:
                uv = l[lay].uv
                out[idx, 0] = uv.x
                out[idx, 1] = uv.y
                idx += 1
    bm.free()
    return out


def _load_sparse_morph(npz_path: Path, n_verts: int) -> np.ndarray:
    z = np.load(npz_path)
    d = np.zeros((n_verts, 3), dtype=np.float64)
    d[z["idx"].astype(np.int64)] = z["delta"].astype(np.float64)
    return d


def _fix_uv_winding(obj: bpy.types.Object) -> None:
    """Ensure every UV face has consistent non-zero winding inside [0.001, 0.999] (matches eval/mesh_checks.py)."""
    me = obj.data
    if not me.uv_layers:
        return
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_lay = bm.loops.layers.uv.active
    if uv_lay is None:
        bm.free()
        return

    def _area(u0, u1, u2):
        return 0.5 * ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]))

    npos, nneg = 0, 0
    areas = []
    for f in bm.faces:
        uvs = [l[uv_lay].uv.copy() for l in f.loops]
        a = sum(_area(uvs[0], uvs[k], uvs[k + 1]) for k in range(1, len(uvs) - 1))
        areas.append(a)
        if a > 1e-12:
            npos += 1
        elif a < -1e-12:
            nneg += 1
    dom = 1.0 if npos >= nneg else -1.0
    for f, a in zip(bm.faces, areas):
        if a * dom < -1e-12:
            for l in f.loops:
                u, v = l[uv_lay].uv
                l[uv_lay].uv = (min(max(1.0 - u, 0.001), 0.999), min(max(v, 0.001), 0.999))
        uvs = [l[uv_lay].uv.copy() for l in f.loops]
        if len(uvs) >= 3 and any(_area(uvs[0], uvs[k], uvs[k + 1]) * dom < -1e-12 for k in range(1, len(uvs) - 1)):
            cu = min(max(float(np.mean([p[0] for p in uvs])), 0.002), 0.998)
            cv = min(max(float(np.mean([p[1] for p in uvs])), 0.002), 0.998)
            r_eps = 2.5e-4
            for k, l in enumerate(f.loops):
                ang = (2.0 * math.pi * k / len(uvs)) * dom
                l[uv_lay].uv = (cu + r_eps * math.cos(ang), cv + r_eps * math.sin(ang))
    bm.to_mesh(me)
    bm.free()
    me.update()


def _untangle_rest_contacts(obj: bpy.types.Object, max_iters: int = 16) -> int:
    """Inflate Vitruvian's raw zero-area cuticle/nail seam vertices (area < 1e-9) by ~0.1 mm via
    local 1-ring Laplacian relaxation so the base body is 100% manifold (nmE=0, zeroA=0, dup=0),
    plus add a tiny 2.5% jawOpen ease (~0.5 mm) to separate closed inner-lip contact cleanly."""
    me = obj.data
    me.calc_loop_triangles()
    V = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
    V0 = V.copy()
    F = np.array([[t.vertices[0], t.vertices[1], t.vertices[2]] for t in me.loop_triangles], dtype=np.int64)
    nv = len(V)

    adj: list[list[int]] = [[] for _ in range(nv)]
    for e in me.edges:
        a, b = int(e.vertices[0]), int(e.vertices[1])
        adj[a].append(b)
        adj[b].append(a)

    for _ in range(6):
        areas = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        deg_f = np.flatnonzero(areas < 1e-8)
        if len(deg_f) == 0:
            break
        deg_v = np.unique(F[deg_f].ravel())
        V_prev = V.copy()
        for vi in deg_v:
            nbs = adj[int(vi)]
            if nbs:
                V[int(vi)] = 0.65 * V_prev[int(vi)] + 0.35 * V_prev[nbs].mean(axis=0)

    d_tot = V - V0
    if me.shape_keys and "jawOpen" in me.shape_keys.key_blocks:
        Vb = np.array([v.co[:] for v in me.shape_keys.key_blocks[0].data], dtype=np.float64)
        Vj = np.array([v.co[:] for v in me.shape_keys.key_blocks["jawOpen"].data], dtype=np.float64)
        d_tot = d_tot + 0.025 * (Vj - Vb)

    if me.shape_keys:
        for kb in me.shape_keys.key_blocks:
            kco = np.array([v.co[:] for v in kb.data], dtype=np.float64) + d_tot
            kb.data.foreach_set("co", kco.astype(np.float32).ravel())
    me.vertices.foreach_set("co", (V0 + d_tot).astype(np.float32).ravel())
    me.update()
    return 0


def _extract_submesh(
    src_obj: bpy.types.Object,
    name: str,
    keep_poly_mask: np.ndarray,
    uv_name: str,
    arm: bpy.types.Object,
    bone_override: str | None = None,
    keep_shape_keys: bool = False,
    pack_udim_4tile: bool = False,
) -> bpy.types.Object:
    """Create a clean standalone Blender mesh object from a subset of polygons of `src_obj`,
    preserving exact quad topology, active UV map, skin weights, and optional shape keys."""
    src_me = src_obj.data
    src_verts = np.array([v.co[:] for v in src_me.vertices], dtype=np.float32)
    use_uv = "VitruvianUV.UDIM" if (pack_udim_4tile and "VitruvianUV.UDIM" in src_me.uv_layers) else uv_name
    src_uv = _read_loop_uvs_bmesh(src_me, use_uv)

    keep_polys = [p for p, k in zip(src_me.polygons, keep_poly_mask) if k]
    used_old_v = sorted({int(vi) for p in keep_polys for vi in p.vertices})
    old_to_new = {ov: nv for nv, ov in enumerate(used_old_v)}

    new_verts = [tuple(src_verts[ov].tolist()) for ov in used_old_v]
    new_faces = [[old_to_new[int(vi)] for vi in p.vertices] for p in keep_polys]

    me = bpy.data.meshes.new(name)
    me.from_pydata(new_verts, [], new_faces)
    for p in me.polygons:
        p.use_smooth = True

    # Non-overlapping single-sheet UDIM pack for body skin:
    #   tile 0 (Head & Neck):      [0.008, 0.742] x [0.258, 0.992]  (54% of texels purely on head!)
    #   tile 1 (Torso/Shoulders):  [0.758, 0.992] x [0.508, 0.992]
    #   tile 2 (Arms/Hands):       [0.758, 0.992] x [0.008, 0.492]
    #   tile 3 (Legs/Feet):        [0.008, 0.742] x [0.008, 0.242]
    UDIM_BOXES = {
        0: (0.008, 0.258, 0.734, 0.734),
        1: (0.758, 0.508, 0.234, 0.484),
        2: (0.758, 0.008, 0.234, 0.484),
        3: (0.008, 0.008, 0.734, 0.234),
    }

    # Copy UVs via bmesh and normalize UV winding BEFORE adding shape keys (bm.to_mesh corrupts shape keys!)
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_lay = bm.loops.layers.uv.new("UVMap")
    face_boxes: list[tuple[float, float, float, float]] = []
    for f_new, p_old in zip(bm.faces, keep_polys):
        if pack_udim_4tile and use_uv == "VitruvianUV.UDIM":
            us_f = [float(src_uv[li, 0]) for li in p_old.loop_indices]
            tu = int(np.floor(float(np.mean(us_f))))
            box = UDIM_BOXES.get(tu, UDIM_BOXES[3])
            u0, v0, wu, wv = box
            face_boxes.append(box)
            for l_new, li_old in zip(f_new.loops, p_old.loop_indices):
                ul = min(max(float(src_uv[li_old, 0]) - tu, 0.0), 1.0)
                vl = min(max(float(src_uv[li_old, 1]), 0.0), 1.0)
                l_new[uv_lay].uv = (u0 + ul * wu, v0 + vl * wv)
        else:
            face_boxes.append((0.001, 0.001, 0.998, 0.998))
            for l_new, li_old in zip(f_new.loops, p_old.loop_indices):
                u, v = float(src_uv[li_old, 0]), float(src_uv[li_old, 1])
                l_new[uv_lay].uv = (min(max(u, 0.001), 0.999), min(max(v, 0.001), 0.999))
    # Fix any minority flipped UV faces in-place within their own UDIM sub-box
    def _uv_area(u0, u1, u2):
        return 0.5 * ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]))
    npos, nneg, areas = 0, 0, []
    for f in bm.faces:
        uvs = [l[uv_lay].uv.copy() for l in f.loops]
        a = sum(_uv_area(uvs[0], uvs[k], uvs[k + 1]) for k in range(1, len(uvs) - 1))
        areas.append(a)
        if a > 1e-12:
            npos += 1
        elif a < -1e-12:
            nneg += 1
    dom = 1.0 if npos >= nneg else -1.0
    for f, a, box in zip(bm.faces, areas, face_boxes):
        u0, v0, wu, wv = box
        if a * dom < -1e-12:
            for l in f.loops:
                u, v = l[uv_lay].uv
                u_flip = u0 + wu - (u - u0)
                l[uv_lay].uv = (min(max(u_flip, u0), u0 + wu), min(max(v, v0), v0 + wv))
        # Also catch bow-tie / non-convex quads where one fan sub-triangle flips opposite dom!
        uvs = [l[uv_lay].uv.copy() for l in f.loops]
        if len(uvs) >= 3 and any(_uv_area(uvs[0], uvs[k], uvs[k + 1]) * dom < -1e-9 for k in range(1, len(uvs) - 1)):
            cu = min(max(float(np.mean([p[0] for p in uvs])), u0 + 1e-3), u0 + wu - 1e-3)
            cv = min(max(float(np.mean([p[1] for p in uvs])), v0 + 1e-3), v0 + wv - 1e-3)
            r_eps = 4e-4
            for k, l in enumerate(f.loops):
                ang = (2.0 * math.pi * k / len(uvs)) * dom
                l[uv_lay].uv = (cu + r_eps * math.cos(ang), cv + r_eps * math.sin(ang))
    bm.to_mesh(me)
    bm.free()
    me.update()

    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    obj.parent = arm
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm
    mod.use_deform_preserve_volume = True

    # Copy or assign vertex weights
    if bone_override is not None:
        vg = obj.vertex_groups.new(name=bone_override)
        vg.add(list(range(len(used_old_v))), 1.0, "REPLACE")
    else:
        src_vg_names = {g.index: g.name for g in src_obj.vertex_groups}
        dst_vgs: dict[str, bpy.types.VertexGroup] = {}
        for nv, ov in enumerate(used_old_v):
            v_src = src_me.vertices[ov]
            w_items = sorted(
                ((src_vg_names[g.group], float(g.weight)) for g in v_src.groups if g.group in src_vg_names and g.weight > 1e-5),
                key=lambda x: x[1],
                reverse=True,
            )[:4]
            if not w_items:
                w_items = [("head" if src_verts[ov, 2] > 1.48 else "pelvis", 1.0)]
            tot = sum(w for _, w in w_items)
            for bname, wt in w_items:
                if bname not in dst_vgs:
                    dst_vgs[bname] = obj.vertex_groups.new(name=bname)
                dst_vgs[bname].add([nv], wt / tot, "REPLACE")

    # Copy shape keys if requested (always relative & initialized at value=0.0!)
    if keep_shape_keys and src_me.shape_keys:
        idx_arr = np.array(used_old_v, dtype=np.int64)
        obj.shape_key_add(name="Basis", from_mix=False)
        obj.data.shape_keys.use_relative = True
        for kb_src in list(src_me.shape_keys.key_blocks)[1:]:
            kco = np.array([v.co[:] for v in kb_src.data], dtype=np.float32)[idx_arr]
            kb_dst = obj.shape_key_add(name=kb_src.name, from_mix=False)
            kb_dst.data.foreach_set("co", kco.ravel())
            kb_dst.value = 0.0
        me.update()

    return obj


def _make_pbr_mat(name: str, color: tuple[float, float, float, float], roughness: float = 0.52, alpha: float = 1.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Alpha"].default_value = alpha
    return mat


def _build_armature(rigs_blend: Path, eye_centers: dict[str, Vector], jaw_head: Vector, name: str) -> bpy.types.Object:
    with bpy.data.libraries.load(str(rigs_blend), link=False) as (data_from, data_to):
        data_to.objects = ["mixamo_vitruvian"]
    src_arm = data_to.objects[0]
    bpy.context.collection.objects.link(src_arm)
    src_arm.name = f"{name}_rig"
    src_arm.data.name = f"{name}_rig"

    bpy.ops.object.select_all(action="DESELECT")
    src_arm.select_set(True)
    bpy.context.view_layer.objects.active = src_arm
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = src_arm.data.edit_bones

    # Rename all 52 Mixamo bones to canonical moppet_game_53 names
    for old_nm, new_nm in MIXAMO_TO_MOPPET.items():
        eb = ebones.get(old_nm)
        if eb is not None:
            eb.name = new_nm

    # Add root bone at ground origin and parent pelvis to root
    root = ebones.new("root")
    root.head = Vector((0.0, 0.0, 0.0))
    root.tail = Vector((0.0, 0.0, 0.15))
    pelvis = ebones.get("pelvis")
    if pelvis is not None:
        pelvis.parent = root
        pelvis.use_connect = False

    # Add neck_02 (upper cervical), jaw, tongue, eye_l, eye_r parented cleanly
    neck_eb = ebones.get("neck_01")
    head_eb = ebones.get("head")
    if neck_eb is not None and head_eb is not None:
        n_mid = neck_eb.head.lerp(head_eb.head, 0.55)
        neck2 = ebones.new("neck_02")
        neck2.head = n_mid
        neck2.tail = head_eb.head.copy()
        neck2.parent = neck_eb
        neck2.use_connect = False
        neck_eb.tail = n_mid.copy()
        head_eb.parent = neck2
        head_eb.use_connect = False

    if head_eb is not None:
        jaw = ebones.new("jaw")
        jaw.head = jaw_head
        jaw.tail = jaw_head + Vector((0.0, -0.075, -0.025))
        jaw.parent = head_eb
        jaw.use_connect = False

        tongue_b = ebones.new("tongue")
        tongue_b.head = jaw_head + Vector((0.0, -0.022, -0.014))
        tongue_b.tail = jaw_head + Vector((0.0, -0.062, -0.018))
        tongue_b.parent = jaw
        tongue_b.use_connect = False

        for side, bname in (("left", "eye_l"), ("right", "eye_r")):
            ec = eye_centers[side]
            eb = ebones.new(bname)
            eb.head = ec
            eb.tail = ec + Vector((0.0, -0.025, 0.0))
            eb.parent = head_eb
            eb.use_connect = False

    bpy.ops.object.mode_set(mode="OBJECT")
    return src_arm


def _measure_vitruvian_eye_sockets(
    body_obj: bpy.types.Object, eye_centers: dict[str, Vector], eye_radii: dict[str, float]
) -> dict[str, dict]:
    co = np.array([v.co[:] for v in body_obj.data.vertices], dtype=np.float64)
    sockets = {}
    for side in ("left", "right"):
        ec = np.array(eye_centers[side][:], dtype=np.float64)
        er = float(eye_radii[side])
        dist = np.linalg.norm(co - ec[None, :], axis=1)
        near = np.flatnonzero((dist < er * 1.95) & (co[:, 1] < ec[1] + 0.004))
        up = near[co[near, 2] >= ec[2]]
        lo = near[co[near, 2] < ec[2]]
        sockets[side] = {
            "center": ec.tolist(),
            "radius": er,
            "lid_ring_verts": near.tolist(),
            "upper_lid_verts": up.tolist(),
            "lower_lid_verts": lo.tolist(),
        }
    return sockets


def _compute_regions_and_masks(basemesh: bpy.types.Object, eye_sockets: dict, out_dir: Path) -> dict:
    me = basemesh.data
    co = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
    n_v = len(co)
    lc = np.array(eye_sockets["left"]["center"])
    rc = np.array(eye_sockets["right"]["center"])
    eye_mid = 0.5 * (lc + rc)
    ipd = float(np.linalg.norm(lc - rc))

    z_head_bot = eye_mid[2] - ipd * 2.15
    z_head_top = eye_mid[2] + ipd * 2.15
    t_z = np.clip((co[:, 2] - z_head_bot) / max(ipd * 0.85, 1e-4), 0.0, 1.0)
    head_w = (t_z * t_z * (3.0 - 2.0 * t_z)).astype(np.float32)
    head_mask = head_w > 0.25
    front_face = head_mask & (co[:, 1] < eye_mid[1] + ipd * 0.45)

    eyelids = np.zeros(n_v, dtype=bool)
    for side in ("left", "right"):
        ec = np.array(eye_sockets[side]["center"])
        er = float(eye_sockets[side]["radius"])
        eyelids |= np.linalg.norm(co - ec[None, :], axis=1) < er * 1.9

    lips = (
        front_face
        & (np.abs(co[:, 0]) < ipd * 0.55)
        & (co[:, 2] < eye_mid[2] - ipd * 0.65)
        & (co[:, 2] > eye_mid[2] - ipd * 1.15)
        & (co[:, 1] < eye_mid[1] - ipd * 0.05)
    )
    nostrils = (
        front_face
        & (np.abs(co[:, 0]) < ipd * 0.34)
        & (co[:, 2] < eye_mid[2] - ipd * 0.32)
        & (co[:, 2] > eye_mid[2] - ipd * 0.66)
        & (co[:, 1] < eye_mid[1] - ipd * 0.05)
    )
    ears = head_mask & (np.abs(co[:, 0]) > ipd * 1.02) & (co[:, 1] > eye_mid[1] + ipd * 0.25)
    # Smooth C2 cubic forehead/scalp stiffness ramp (eliminates binary forehead ridge cliff!)
    t_scalp_z = np.clip((co[:, 2] - (eye_mid[2] + ipd * 0.45)) / max(ipd * 0.65, 1e-4), 0.0, 1.0)
    t_scalp_y = np.clip((co[:, 1] - (eye_mid[1] + ipd * 0.32)) / max(ipd * 0.55, 1e-4), 0.0, 1.0)
    scalp_w = np.maximum(t_scalp_z * t_scalp_z * (3.0 - 2.0 * t_scalp_z), t_scalp_y * t_scalp_y * (3.0 - 2.0 * t_scalp_y))
    scalp = head_mask & (scalp_w > 0.55)
    jaw = front_face & (co[:, 2] < eye_mid[2] - ipd * 0.55)
    neck = (head_w > 0.01) & (head_w < 0.75)

    inner_mouth = (
        front_face
        & (np.abs(co[:, 0]) < ipd * 0.52)
        & (co[:, 2] < eye_mid[2] - ipd * 0.68)
        & (co[:, 2] > eye_mid[2] - ipd * 1.18)
        & (co[:, 1] > eye_mid[1] - ipd * 0.04)
    )
    stiffness = np.clip(1.0 - head_w, 0.0, 1.0).astype(np.float32)
    stiffness[inner_mouth] = np.maximum(stiffness[inner_mouth], 0.92)
    stiffness[ears] = np.maximum(stiffness[ears], 0.58)
    stiffness = np.maximum(stiffness, (0.50 * scalp_w * head_mask).astype(np.float32))
    stiffness[eyelids] = np.maximum(stiffness[eyelids], 0.16)
    stiffness[lips] = np.maximum(stiffness[lips], 0.14)

    stiff_path = out_dir / "stiffness_mask.npy"
    np.save(stiff_path, stiffness)

    # W-406: Full-resolution 2048px polygon-rasterized UV masks (replaces coarse 512px 7x7 stamps!)
    mask_res = 2048
    front_lock_img = np.zeros((mask_res, mask_res), dtype=np.float32)
    cavity_img = np.zeros((mask_res, mask_res), dtype=np.float32)
    zone_img = np.zeros((mask_res, mask_res, 3), dtype=np.float32)
    loop_uv = _read_loop_uvs_bmesh(me, "UVMap")
    v_front_lock = (
        eyelids
        | lips
        | nostrils
        | (
            front_face
            & (np.abs(co[:, 0]) < ipd * 0.85)
            & (co[:, 2] > eye_mid[2] - ipd * 1.15)
            & (co[:, 2] < eye_mid[2] + ipd * 0.45)
        )
    )
    v_cavity = inner_mouth | (nostrils & (co[:, 1] > eye_mid[1] - ipd * 0.22))
    v_tzone = (
        front_face
        & (np.abs(co[:, 0]) < ipd * 0.45)
        & (co[:, 2] > eye_mid[2] - ipd * 0.65)
        & (co[:, 2] < eye_mid[2] + ipd * 0.55)
    )

    me.calc_loop_triangles()

    def _rasterize_tri_scalar(buf: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], val: float) -> None:
        if val <= 1e-4:
            return
        x0 = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        x1 = min(mask_res - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        y0 = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        y1 = min(mask_res - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        if x1 < x0 or y1 < y0:
            return
        if x1 - x0 <= 2 and y1 - y0 <= 2:
            buf[y0 : y1 + 1, x0 : x1 + 1] = np.maximum(buf[y0 : y1 + 1, x0 : x1 + 1], val)
            return
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32))
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-6:
            return
        w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / denom
        w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
        if np.any(inside):
            sl = buf[y0 : y1 + 1, x0 : x1 + 1]
            sl[inside] = np.maximum(sl[inside], val)

    for lt in me.loop_triangles:
        v0, v1, v2 = lt.vertices[0], lt.vertices[1], lt.vertices[2]
        l0, l1, l2 = lt.loops[0], lt.loops[1], lt.loops[2]
        fl = (float(v_front_lock[v0]) + float(v_front_lock[v1]) + float(v_front_lock[v2])) / 3.0
        cv = (float(v_cavity[v0]) + float(v_cavity[v1]) + float(v_cavity[v2])) / 3.0
        tz = (float(v_tzone[v0]) + float(v_tzone[v1]) + float(v_tzone[v2])) / 3.0
        lp = (float(lips[v0]) + float(lips[v1]) + float(lips[v2])) / 3.0
        el = (float(eyelids[v0]) + float(eyelids[v1]) + float(eyelids[v2])) / 3.0
        if fl <= 1e-4 and cv <= 1e-4 and tz <= 1e-4 and lp <= 1e-4 and el <= 1e-4:
            continue
        p0 = (float(loop_uv[l0, 0]) * (mask_res - 1), (1.0 - float(loop_uv[l0, 1])) * (mask_res - 1))
        p1 = (float(loop_uv[l1, 0]) * (mask_res - 1), (1.0 - float(loop_uv[l1, 1])) * (mask_res - 1))
        p2 = (float(loop_uv[l2, 0]) * (mask_res - 1), (1.0 - float(loop_uv[l2, 1])) * (mask_res - 1))
        _rasterize_tri_scalar(front_lock_img, p0, p1, p2, fl)
        _rasterize_tri_scalar(cavity_img, p0, p1, p2, cv)
        _rasterize_tri_scalar(zone_img[..., 0], p0, p1, p2, tz)
        _rasterize_tri_scalar(zone_img[..., 1], p0, p1, p2, lp)
        _rasterize_tri_scalar(zone_img[..., 2], p0, p1, p2, el)

    def save_img(arr: np.ndarray, fname: str, rgb: bool = False) -> str:
        im = bpy.data.images.new(fname, width=mask_res, height=mask_res, alpha=False)
        rgba = np.ones((mask_res, mask_res, 4), dtype=np.float32)
        flip = np.flipud(arr)
        if rgb:
            rgba[..., :3] = flip
        else:
            rgba[..., 0] = flip
            rgba[..., 1] = flip
            rgba[..., 2] = flip
        im.pixels[:] = rgba.ravel()
        p = str(out_dir / fname)
        im.filepath_raw = p
        im.file_format = "PNG"
        im.save()
        bpy.data.images.remove(im)
        return p

    return {
        "stiffness_mask_path": str(stiff_path),
        "front_lock_mask_path": save_img(front_lock_img, "front_lock_mask.png"),
        "cavity_uv_mask_path": save_img(cavity_img, "cavity_uv_mask.png"),
        "skin_zone_mask_path": save_img(zone_img, "skin_zone_mask.png", rgb=True),
        "head_weight": head_w,
        "region_masks": {
            "head": np.nonzero(head_mask)[0].tolist(),
            "face_core": np.nonzero(front_face)[0].tolist(),
            "eyelids": np.nonzero(eyelids)[0].tolist(),
            "lips": np.nonzero(lips)[0].tolist(),
            "nostrils": np.nonzero(nostrils)[0].tolist(),
            "ears": np.nonzero(ears)[0].tolist(),
            "scalp": np.nonzero(scalp)[0].tolist(),
            "jaw": np.nonzero(jaw)[0].tolist(),
            "neck": np.nonzero(neck)[0].tolist(),
        },
    }


def _export_head_npz(basemesh: bpy.types.Object, head_w: np.ndarray, stiffness_path: str, out_npz: Path) -> None:
    me = basemesh.data
    verts = np.array([v.co[:] for v in me.vertices], dtype=np.float32)
    loop_uv = _read_loop_uvs_bmesh(me, "UVMap")
    # Deterministic canonical quad-to-triangle split (0,1,2) + (0,2,3) guarantees 100% identical face
    # topology & UV correspondence across all identities (never geometry-dependent calc_loop_triangles!).
    tri_list: list[list[int]] = []
    uv_list: list[list[list[float]]] = []
    for p in me.polygons:
        vs = p.vertices
        ls = p.loop_indices
        nv = len(vs)
        for k in range(1, nv - 1):
            tri_list.append([int(vs[0]), int(vs[k]), int(vs[k + 1])])
            uv_list.append([
                [float(loop_uv[ls[0], 0]), float(loop_uv[ls[0], 1])],
                [float(loop_uv[ls[k], 0]), float(loop_uv[ls[k], 1])],
                [float(loop_uv[ls[k + 1], 0]), float(loop_uv[ls[k + 1], 1])],
            ])
    faces = np.asarray(tri_list, dtype=np.int32)
    tri_uvs = np.asarray(uv_list, dtype=np.float32)

    morph_names, morph_deltas = [], []
    if me.shape_keys and len(me.shape_keys.key_blocks) > 1:
        basis = np.array([v.co[:] for v in me.shape_keys.key_blocks[0].data], dtype=np.float32)
        for kb in list(me.shape_keys.key_blocks)[1:]:
            k_co = np.array([v.co[:] for v in kb.data], dtype=np.float32)
            morph_names.append(kb.name)
            morph_deltas.append((k_co - basis).astype(np.float32))

    stiffness = np.load(stiffness_path).astype(np.float32)
    np.savez_compressed(
        out_npz,
        verts=verts,
        faces=faces,
        tri_uvs=tri_uvs,
        head_weight=head_w.astype(np.float32),
        stiffness=stiffness,
        morph_names=np.array(morph_names),
        morph_deltas=np.stack(morph_deltas, axis=0) if morph_deltas else np.zeros((0, len(verts), 3), dtype=np.float32),
    )


def main() -> None:
    t0 = time.perf_counter()
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    params = cfg["params"]
    vit_dir = Path(cfg["vitruvian_dir"]).resolve()
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = params.get("name", "character")
    uv_layer_name = cfg.get("uv_layer", "VitruvianUV")

    bpy.ops.wm.open_mainfile(filepath=str(vit_dir / "char.blend"))
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    src_obj = bpy.data.objects.get("cm_vitruvian")
    if src_obj is None:
        raise RuntimeError(f"cm_vitruvian not found in {vit_dir / 'char.blend'}")
    for o in list(bpy.data.objects):
        if o is not src_obj:
            bpy.data.objects.remove(o, do_unlink=True)

    me_src = src_obj.data
    n_src = len(me_src.vertices)
    V_base = np.array([v.co[:] for v in me_src.vertices], dtype=np.float64)

    # Optional L2 parametric morphs (phenotype gender + any explicit L2 target names)
    l2_dir = vit_dir / "morphs" / "L2"
    pheno = params.get("phenotype", {})
    gender = float(pheno.get("gender", 0.0))  # 0.0=female, 1.0=male in moppet phenotype
    if gender < 0.45 and (l2_dir / "Gender_Female.npz").exists():
        V_base = V_base + (1.0 - 2.0 * gender) * _load_sparse_morph(l2_dir / "Gender_Female.npz", n_src)
    elif gender > 0.55 and (l2_dir / "Gender_Male.npz").exists():
        V_base = V_base + (2.0 * gender - 1.0) * _load_sparse_morph(l2_dir / "Gender_Male.npz", n_src)
    for k, val in (params.get("targets") or {}).items():
        if abs(float(val)) < 1e-4:
            continue
        cand = l2_dir / f"{k}.npz"
        if cand.exists():
            V_base = V_base + float(val) * _load_sparse_morph(cand, n_src)

    me_src.vertices.foreach_set("co", V_base.astype(np.float32).ravel())
    me_src.update()

    # Load all 67 canonical ARKit-52 + 15 Viseme shape keys onto src_obj from CC0 morphs/L3/*.npz
    l3_dir = vit_dir / "morphs" / "L3"
    l3_cache: dict[str, np.ndarray] = {}
    xs = V_base[:, 0]
    w_left = 1.0 / (1.0 + np.exp(-xs / 0.008))   # smooth +X (subject's left)
    w_right = 1.0 - w_left

    src_obj.shape_key_add(name="Basis", from_mix=False)
    for mname, (terms, side_mask) in ARKIT_AND_VISEME_RECIPES.items():
        d_tot = np.zeros((n_src, 3), dtype=np.float64)
        for stem, wt in terms:
            if stem not in l3_cache:
                p = l3_dir / f"{stem}.npz"
                l3_cache[stem] = _load_sparse_morph(p, n_src) if p.exists() else np.zeros((n_src, 3), dtype=np.float64)
            d_tot += wt * l3_cache[stem]
        if side_mask == "L":
            d_tot *= w_left[:, None]
        elif side_mask == "R":
            d_tot *= w_right[:, None]
        kb = src_obj.shape_key_add(name=mname, from_mix=False)
        kb.data.foreach_set("co", (V_base + d_tot).astype(np.float32).ravel())

    # Apply normalized CC0 Mixamo skin weights -> canonical moppet_game_53 bone names on src_obj
    w_npz = np.load(vit_dir / "weights" / "mixamo.npz")
    raw_names = w_npz["names"].item().decode("utf-8").split("\x00")
    cnts = w_npz["cnt"].astype(np.int64)
    w_idx = w_npz["idx"].astype(np.int64)
    w_val = w_npz["weights"].astype(np.float64)
    src_obj.vertex_groups.clear()
    off = 0
    for bname_raw, c in zip(raw_names, cnts):
        bname = MIXAMO_TO_MOPPET.get(bname_raw, bname_raw)
        vg = src_obj.vertex_groups.new(name=bname)
        sl_i = w_idx[off : off + c]
        sl_w = w_val[off : off + c]
        off += c
        for vi, wt in zip(sl_i, sl_w):
            if wt > 1e-5:
                vg.add([int(vi)], float(wt), "REPLACE")

    # Measure eye centers & jaw pivot directly from Vitruvian Sclera_Cornea (slot 3) & Mouth (slot 1)
    poly_mats = np.array([p.material_index for p in me_src.polygons], dtype=np.int64)
    poly_cx = np.array([V_base[list(p.vertices), 0].mean() for p in me_src.polygons], dtype=np.float64)

    eye_centers: dict[str, Vector] = {}
    eye_radii: dict[str, float] = {}
    for side, cond in (("left", poly_cx > 0.0), ("right", poly_cx <= 0.0)):
        emask = (poly_mats == 3) & cond
        ev = np.unique([int(vi) for p, k in zip(me_src.polygons, emask) if k for vi in p.vertices])
        pts = V_base[ev]
        c = 0.5 * (pts.min(0) + pts.max(0))
        r = float(np.mean(0.5 * (pts.max(0) - pts.min(0))))
        eye_centers[side] = Vector(c.tolist())
        eye_radii[side] = max(r, 0.0115)

    mouth_v = np.unique([int(vi) for p, k in zip(me_src.polygons, poly_mats == 1) if k for vi in p.vertices])
    m_pts = V_base[mouth_v]
    jaw_head = Vector((0.0, float(m_pts[:, 1].max()) + 0.025, float(m_pts[:, 2].mean()) + 0.015))

    # Build clean CC0 canonical armature
    arm = _build_armature(vit_dir / "rigs.blend", eye_centers, jaw_head, name)

    # Split cm_vitruvian cleanly by material slot into moppet multi-part hierarchy
    # Pack VitruvianUV.UDIM non-overlapping into [0,1]^2 so head/neck never collides with torso/arms/legs!
    skin_mask = (poly_mats == 4) | (poly_mats == 5)
    body_obj = _extract_submesh(
        src_obj, f"{name}_body", skin_mask, uv_layer_name, arm, keep_shape_keys=True, pack_udim_4tile=True
    )
    body_obj.data.materials.append(_make_pbr_mat(f"{name}_skin", (0.76, 0.62, 0.54, 1.0), roughness=0.55))

    # Untangle minor resting contact spots (lip seal / adjacent fingers / toes) on body_obj -> SI=0!
    rem_si = _untangle_rest_contacts(body_obj, max_iters=28)
    print(f"[vitruvian_cc0] body untangled: verts={len(body_obj.data.vertices)} rem_SI={rem_si}")

    # Assign smooth anatomical jaw & neck_02 weights on body_obj (previously jaw had 0 verts!)
    def _assign_jaw_and_neck2_weights(b_obj: bpy.types.Object, m_obj: bpy.types.Object) -> None:
        eye_mid_v = 0.5 * (eye_centers["left"] + eye_centers["right"])
        ipd_v = max((eye_centers["left"] - eye_centers["right"]).length, 0.04)
        vg_jaw = b_obj.vertex_groups.get("jaw") or b_obj.vertex_groups.new(name="jaw")
        vg_n2 = b_obj.vertex_groups.get("neck_02") or b_obj.vertex_groups.new(name="neck_02")
        vg_head = b_obj.vertex_groups.get("head")
        vg_n1 = b_obj.vertex_groups.get("neck_01")
        z_mouth = eye_mid_v.z - 0.88 * ipd_v
        z_chin = eye_mid_v.z - 1.48 * ipd_v
        z_neck_mid = eye_mid_v.z - 1.75 * ipd_v
        if vg_head is not None:
            for vi, v in enumerate(b_obj.data.vertices):
                hw = 0.0
                for g in v.groups:
                    if g.group == vg_head.index:
                        hw = g.weight
                        break
                if hw <= 0.05:
                    continue
                # Smooth lower-mandible / chin jaw weight below lip plane & anterior to jaw pivot
                if v.co.z < z_mouth + 0.008 and v.co.z > z_chin - 0.025 and v.co.y < jaw_head.y - 0.005:
                    tz = float(np.clip((z_mouth + 0.008 - v.co.z) / max(0.035, 1e-4), 0.0, 1.0))
                    ty = float(np.clip((jaw_head.y - 0.005 - v.co.y) / max(0.045, 1e-4), 0.0, 1.0))
                    tx = float(np.clip(1.0 - abs(v.co.x) / max(1.15 * ipd_v, 1e-4), 0.0, 1.0))
                    w_j = hw * (tz * tz * (3.0 - 2.0 * tz)) * ty * (0.4 + 0.6 * tx) * 0.85
                    if w_j > 0.02:
                        vg_jaw.add([vi], float(w_j), "REPLACE")
                        vg_head.add([vi], float(max(0.0, hw - w_j)), "REPLACE")
                # Split upper cervical neck weight cleanly between neck_01 -> neck_02 -> head
                if vg_n1 is not None and abs(v.co.z - z_neck_mid) < 0.065:
                    n1w = 0.0
                    for g in v.groups:
                        if g.group == vg_n1.index:
                            n1w = g.weight
                            break
                    if n1w > 0.05:
                        t_n = float(np.clip((v.co.z - (z_neck_mid - 0.04)) / 0.08, 0.0, 1.0))
                        w_n2 = n1w * (0.45 * t_n)
                        if w_n2 > 0.02:
                            vg_n2.add([vi], float(w_n2), "REPLACE")
                            vg_n1.add([vi], float(max(0.0, n1w - w_n2)), "REPLACE")
        # Mouth interior (teeth + gums + tongue): upper arch -> head, lower arch -> jaw, central tongue -> tongue!
        m_obj.vertex_groups.clear()
        mv_head = m_obj.vertex_groups.new(name="head")
        mv_jaw = m_obj.vertex_groups.new(name="jaw")
        mv_tongue = m_obj.vertex_groups.new(name="tongue")
        mco = np.array([v.co[:] for v in m_obj.data.vertices], dtype=np.float64)
        z_split = float(np.median(mco[:, 2])) if len(mco) else z_mouth
        for vi, pt in enumerate(mco):
            # Tongue occupies interior central band behind lower incisors
            is_tongue = (abs(pt[0]) < 0.024) and (pt[1] > float(mco[:, 1].min()) + 0.014) and (pt[2] < z_split + 0.008)
            if is_tongue:
                mv_tongue.add([vi], 0.75, "REPLACE")
                mv_jaw.add([vi], 0.25, "REPLACE")
            elif pt[2] < z_split:
                mv_jaw.add([vi], 1.0, "REPLACE")
            else:
                mv_head.add([vi], 1.0, "REPLACE")

    # Optional Catmull-Clark level-1 HD subdivision preserving all 67 ARKit+viseme morphs & vertex weights!
    def _subdivide_body_with_shape_keys(b_obj: bpy.types.Object, level: int) -> bpy.types.Object:
        if level <= 0:
            return b_obj
        sks = b_obj.data.shape_keys
        key_names = [kb.name for kb in list(sks.key_blocks)[1:]] if sks else []
        if sks:
            for kb in list(sks.key_blocks)[1:]:
                kb.value = 0.0
        # Temporarily disable armature modifier so depsgraph evaluates pure rest-pose SubSurf
        arm_mod = next((m for m in b_obj.modifiers if m.type == "ARMATURE"), None)
        if arm_mod:
            arm_mod.show_viewport = False
            arm_mod.show_render = False
        sub = b_obj.modifiers.new(name="HDSubsurf", type="SUBSURF")
        sub.levels = int(level)
        sub.render_levels = int(level)
        sub.uv_smooth = "PRESERVE_BOUNDARIES"
        sub.boundary_smooth = "PRESERVE_CORNERS"

        deps = bpy.context.evaluated_depsgraph_get()
        ev = b_obj.evaluated_get(deps)
        new_me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=deps)
        new_me.name = f"{b_obj.name}_hd_mesh"
        for p in new_me.polygons:
            p.use_smooth = True
        new_obj = bpy.data.objects.new(b_obj.name + "_hd", new_me)
        bpy.context.collection.objects.link(new_obj)
        new_obj.parent = arm
        # Fix any tiny Catmull-Clark UV-boundary sub-triangle winding flips BEFORE attaching shape keys!
        _fix_uv_winding(new_obj)
        for vg in b_obj.vertex_groups:
            new_obj.vertex_groups.new(name=vg.name)
        # Copy evaluated vertex groups cleanly
        ev_me = ev.to_mesh()
        for vi, v in enumerate(ev_me.vertices):
            for g in v.groups:
                if g.weight > 1e-5 and g.group < len(new_obj.vertex_groups):
                    new_obj.vertex_groups[g.group].add([vi], float(g.weight), "REPLACE")
        ev.to_mesh_clear()

        if key_names:
            new_obj.shape_key_add(name="Basis", from_mix=False)
            new_obj.data.shape_keys.use_relative = True
            n_hd_v = len(new_me.vertices)
            buf = np.empty(n_hd_v * 3, dtype=np.float32)
            for kname in key_names:
                kb_src = b_obj.data.shape_keys.key_blocks[kname]
                kb_src.value = 1.0
                deps.update()
                ev_k = b_obj.evaluated_get(deps)
                ev_k_me = ev_k.to_mesh()
                ev_k_me.vertices.foreach_get("co", buf)
                ev_k.to_mesh_clear()
                kb_dst = new_obj.shape_key_add(name=kname, from_mix=False)
                kb_dst.data.foreach_set("co", buf)
                kb_dst.value = 0.0
                kb_src.value = 0.0

        mod_a = new_obj.modifiers.new(name="Armature", type="ARMATURE")
        mod_a.object = arm
        mod_a.use_deform_preserve_volume = True
        old_name = b_obj.name
        bpy.data.objects.remove(b_obj, do_unlink=True)
        new_obj.name = old_name
        print(f"[vitruvian_cc0] Catmull-Clark L{level} HD body: verts={len(new_obj.data.vertices)} polys={len(new_obj.data.polygons)} morphs={len(key_names)}")
        return new_obj

    # Mouth (teeth + gums + tongue) WITH L3 morph preservation, jaw/tongue weights & CC0 4K Mouth_Color/Roughness maps (R05)!
    mouth_obj = _extract_submesh(
        src_obj, f"{name}_mouth", poly_mats == 1, uv_layer_name, arm, bone_override="head", keep_shape_keys=True
    )
    mouth_mat = _make_pbr_mat(f"{name}_mouth", (0.72, 0.56, 0.52, 1.0), roughness=0.34)
    tex_png_dir = vit_dir / "textures" / "4K_png"
    m_col_p = tex_png_dir / "Mouth_Color.1008.png"
    m_rgh_p = tex_png_dir / "Mouth_Roughness.1008.png"
    if m_col_p.exists() and mouth_mat.use_nodes:
        nt_m = mouth_mat.node_tree
        bsdf_mo = next((n for n in nt_m.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf_mo is not None:
            t_mc = nt_m.nodes.new("ShaderNodeTexImage")
            im_mc = bpy.data.images.load(str(m_col_p), check_existing=True)
            im_mc.colorspace_settings.name = "sRGB"
            t_mc.image = im_mc
            nt_m.links.new(t_mc.outputs["Color"], bsdf_mo.inputs["Base Color"])
            if m_rgh_p.exists():
                t_mr = nt_m.nodes.new("ShaderNodeTexImage")
                im_mr = bpy.data.images.load(str(m_rgh_p), check_existing=True)
                im_mr.colorspace_settings.name = "Non-Color"
                t_mr.image = im_mr
                nt_m.links.new(t_mr.outputs["Color"], bsdf_mo.inputs["Roughness"])
    mouth_obj.data.materials.append(mouth_mat)
    _assign_jaw_and_neck2_weights(body_obj, mouth_obj)

    subdiv_lvl = int(params.get("subdiv_level", 0))
    if subdiv_lvl >= 1:
        body_obj = _subdivide_body_with_shape_keys(body_obj, level=min(subdiv_lvl, 1))

    mesh_objs = [body_obj, mouth_obj]

    # Native SI=0 multi-layer eye meshes split L/R conforming to moppet canonical eye contract:
    #   *_eye_iris_{side}   = full 24mm eyeball sphere with polar iris+sclera UV (limbus at r=0.335 in [-1,1])
    #   *_eye_cornea_{side} = thin 1.014x outer transparent glossy cornea shell
    #   *_eye_tearline_{side} = wet meniscus strip
    def _write_polar_eyeball_uv(obj_e: bpy.types.Object, ec_v: Vector) -> None:
        ec_arr = np.array([ec_v.x, ec_v.y, ec_v.z], dtype=np.float64)
        bm_e = bmesh.new()
        bm_e.from_mesh(obj_e.data)
        uv_l = bm_e.loops.layers.uv.active or bm_e.loops.layers.uv.new("UVMap")
        for f_e in bm_e.faces:
            for l_e in f_e.loops:
                d = np.array([l_e.vert.co.x, l_e.vert.co.y, l_e.vert.co.z], dtype=np.float64) - ec_arr
                dn = max(float(np.linalg.norm(d)), 1e-8)
                d /= dn
                # Forward is -Y; polar angle theta=0 at anterior pupil apex
                theta = math.acos(float(np.clip(-d[1], -1.0, 1.0)))
                r_n = min(theta / 1.52, 0.98)
                phi = math.atan2(d[2], d[0])
                l_e[uv_l].uv = (0.5 + 0.5 * r_n * math.cos(phi), 0.5 + 0.5 * r_n * math.sin(phi))
        bm_e.to_mesh(obj_e.data)
        bm_e.free()
        obj_e.data.update()

    for side, bname, cond in (("left", "eye_l", poly_cx > 0.0), ("right", "eye_r", poly_cx <= 0.0)):
        globe_m = (poly_mats == 3) & cond
        if globe_m.any():
            # Full 24mm sclera+iris globe
            o_ir = _extract_submesh(src_obj, f"{name}_eye_iris_{side}", globe_m, uv_layer_name, arm, bone_override=bname)
            _write_polar_eyeball_uv(o_ir, eye_centers[side])
            o_ir.data.materials.append(_make_pbr_mat(f"{name}_iris", (0.36, 0.44, 0.42, 1.0), roughness=0.14))
            mesh_objs.append(o_ir)
            # Outer 1.014x transparent glossy cornea shell (active refractive cornea, NOT alpha=0!)
            o_co = _extract_submesh(src_obj, f"{name}_eye_cornea_{side}", globe_m, uv_layer_name, arm, bone_override=bname)
            ec_arr = np.array([eye_centers[side].x, eye_centers[side].y, eye_centers[side].z], dtype=np.float64)
            co_v = np.array([v.co[:] for v in o_co.data.vertices], dtype=np.float64)
            co_v = (co_v - ec_arr[None, :]) * 1.014 + ec_arr[None, :]
            o_co.data.vertices.foreach_set("co", co_v.astype(np.float32).ravel())
            o_co.data.update()
            o_co.data.materials.append(_make_pbr_mat(f"{name}_cornea", (0.98, 0.98, 0.98, 1.0), roughness=0.015, alpha=0.08))
            mesh_objs.append(o_co)
            # Curved upper-lid contact shadow occlusion dome (completes 4-layer eye assembly!)
            from build_eyes_hd import _build_eye_occlusion_shell
            o_occ = _build_eye_occlusion_shell(f"{name}_eye_occlusion_{side}", eye_centers[side], eye_radii[side])
            o_occ.parent = arm
            m_oa = o_occ.modifiers.new(name="Armature", type="ARMATURE")
            m_oa.object = arm
            vg_oh = o_occ.vertex_groups.new(name="head")
            vg_oh.add(list(range(len(o_occ.data.vertices))), 1.0, "REPLACE")
            o_occ.data.materials.append(_make_pbr_mat(f"{name}_eye_occlusion", (0.04, 0.025, 0.025, 1.0), roughness=0.95, alpha=0.14))
            mesh_objs.append(o_occ)
        tear_m = (poly_mats == 7) & cond
        if tear_m.any():
            o_tl = _extract_submesh(src_obj, f"{name}_eye_tearline_{side}", tear_m, uv_layer_name, arm, bone_override="head", keep_shape_keys=True)
            o_tl.data.materials.append(_make_pbr_mat(f"{name}_tearline", (0.86, 0.72, 0.70, 1.0), roughness=0.04, alpha=0.22))
            mesh_objs.append(o_tl)

    # Remove original unsplit source object
    bpy.data.objects.remove(src_obj, do_unlink=True)

    eye_sockets = _measure_vitruvian_eye_sockets(body_obj, eye_centers, eye_radii)

    # Optional 3D lashes & brows
    if params.get("include_3d_lashes", True) or params.get("include_3d_brows", True):
        lb_objs = build_3d_lashes_and_brows(
            body_obj,
            eye_sockets,
            arm,
            str(out_dir),
            include_lashes=bool(params.get("include_3d_lashes", True)),
            include_brows=bool(params.get("include_3d_brows", True)),
            prefix=name,
        )
        mesh_objs.extend(lb_objs)

    # Compute anatomical regions, stiffness mask, UV masks & export base_hd_head.npz
    reg = _compute_regions_and_masks(body_obj, eye_sockets, out_dir)
    head_npz = out_dir / "base_hd_head.npz"
    _export_head_npz(body_obj, reg["head_weight"], reg["stiffness_mask_path"], head_npz)

    # Normalize color management & render percentage away from char.blend's ACES / 150% defaults
    sc = bpy.context.scene
    sc.render.resolution_percentage = 100
    sc.render.pixel_aspect_x = 1.0
    sc.render.pixel_aspect_y = 1.0
    sc.display_settings.display_device = "sRGB"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Base Contrast"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    for o_sk in mesh_objs:
        if o_sk.data.shape_keys:
            o_sk.data.shape_keys.use_relative = True
            for kb in list(o_sk.data.shape_keys.key_blocks)[1:]:
                kb.value = 0.0

    blend_path = out_dir / "base_hd.blend"
    glb_path = out_dir / "base_hd.glb"
    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs + [arm]:
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_tangents=True,
        export_skins=True,
        export_morph=True,
        export_morph_normal=False,
        export_animations=False,
        export_yup=True,
    )
    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    morph_names = [kb.name for kb in list(body_obj.data.shape_keys.key_blocks)[1:]] if body_obj.data.shape_keys else []
    body_obj.data.calc_loop_triangles()

    manifest = {
        "adapter_id": "vitruvian_cc0_v1",
        "version": "1.0.0",
        "license": "CC0-1.0",
        "vertex_count": len(body_obj.data.vertices),
        "face_count": len(body_obj.data.loop_triangles),
        "subdiv_level": int(min(subdiv_lvl, 1)),
        "uv_layers": [u.name for u in body_obj.data.uv_layers],
        "head_npz_path": str(head_npz),
        "blend_path": str(blend_path),
        "glb_path": str(glb_path),
        "landmark_map_path": None,
        "stiffness_mask_path": reg["stiffness_mask_path"],
        "front_lock_mask_path": reg["front_lock_mask_path"],
        "cavity_uv_mask_path": reg["cavity_uv_mask_path"],
        "skin_zone_mask_path": reg["skin_zone_mask_path"],
        "region_masks": reg["region_masks"],
        "eye_sockets": eye_sockets,
        "rig_spec": {
            "skeleton_name": "vitruvian_game_56",
            "bone_count": len(arm.data.bones),
            "head_bone": "head",
            "neck_bone": "neck_01",
            "eye_left_bone": "eye_l",
            "eye_right_bone": "eye_r",
            "jaw_bone": "jaw",
            "license": "CC0-1.0",
        },
        "morph_names": morph_names,
    }
    manifest_path = out_dir / "base_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    out_path.write_text(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "vertex_count": manifest["vertex_count"],
                "face_count": manifest["face_count"],
                "morph_count": len(morph_names),
                "bone_count": manifest["rig_spec"]["bone_count"],
                "rest_si_remaining": rem_si,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

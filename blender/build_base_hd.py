"""Headless Blender builder for the upgraded CC0 MPFB2 HD base mesh.

Usage (invoked via moppet.core.blender_runner):
  blender -b --python-exit-code 1 --python build_base_hd.py -- cfg.json out.json

Produces:
  - base_hd.blend (rigged, Level-1 subdivided body/head with all 67 morphs + 4-layer eyes + 3D lashes/brows)
  - base_hd.glb   (glTF 2.0 ready for Workbench Three.js viewer)
  - base_hd_head.npz (vertices, faces, UVs, head mask, shape key deltas, stiffness mask)
  - stiffness_mask.npy, front_lock_mask.png, cavity_uv_mask.png, skin_zone_mask.png
  - base_manifest.json (BaseTopologyManifest)
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path

import addon_utils
import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from build_eyes_hd import build_4layer_eyes
from build_lashes_brows import build_3d_lashes_and_brows


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 2:
        raise SystemExit("Expected: build_base_hd.py -- cfg.json out.json")
    return Path(argv[0]), Path(argv[1])


def _enable_mpfb():
    mod = None
    for m in addon_utils.modules():
        if m.__name__.endswith(".mpfb"):
            mod = m
            break
    if mod is None:
        raise RuntimeError("MPFB2 Blender extension not found. Install blender_org.mpfb first.")
    if not bpy.context.preferences.addons.get(mod.__name__):
        addon_utils.enable(mod.__name__, default_set=True)
    return mod.__name__


def _hex2rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)


def _subdivide_preserving_shape_keys(obj: bpy.types.Object, level: int) -> bpy.types.Object:
    """Subdivide a mesh with Catmull-Clark level while preserving ALL shape keys & vertex weights."""
    if level <= 0:
        return obj

    has_keys = obj.data.shape_keys is not None and len(obj.data.shape_keys.key_blocks) > 0
    key_names = [kb.name for kb in obj.data.shape_keys.key_blocks] if has_keys else []
    orig_co_by_key: list[np.ndarray] = []
    if has_keys:
        for kb in obj.data.shape_keys.key_blocks:
            orig_co_by_key.append(np.array([v.co[:] for v in kb.data], dtype=np.float32))

    def _remove_all_shape_keys_keeping_basis(target_obj: bpy.types.Object, basis_coords: np.ndarray) -> None:
        """Remove shape keys in reverse order so Blender NEVER bakes the last viseme/morph into the mesh."""
        if target_obj.data.shape_keys:
            for kb in reversed(list(target_obj.data.shape_keys.key_blocks)):
                target_obj.shape_key_remove(kb)
        target_obj.data.vertices.foreach_set("co", basis_coords.ravel())
        target_obj.data.update()

    # Build a clean temporary copy without shape keys so SUBSURF modifier evaluates cleanly per key
    base_data = obj.data
    arm_mod_obj = next((m.object for m in obj.modifiers if m.type == "ARMATURE"), None)
    basis_src = orig_co_by_key[0] if has_keys else np.array([v.co[:] for v in base_data.vertices], dtype=np.float32)

    # Fast helper for shape keys 0..N (only needs geometry, evaluated in identical vertex order)
    key_sub_coords: list[np.ndarray] = []
    tmp_me = base_data.copy()
    tmp_obj = bpy.data.objects.new("_tmp_sk_eval", tmp_me)
    bpy.context.collection.objects.link(tmp_obj)
    _remove_all_shape_keys_keeping_basis(tmp_obj, basis_src)
    sub = tmp_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    sub.levels = level
    sub.render_levels = level
    sub.uv_smooth = "PRESERVE_BOUNDARIES"
    sub.boundary_smooth = "PRESERVE_CORNERS"

    src_list = orig_co_by_key if has_keys else [basis_src]
    for k_co in src_list:
        tmp_me.vertices.foreach_set("co", k_co.ravel())
        tmp_me.update()
        dg = bpy.context.evaluated_depsgraph_get()
        ev = tmp_obj.evaluated_get(dg)
        ev_me = ev.to_mesh()
        arr = np.empty(len(ev_me.vertices) * 3, dtype=np.float32)
        ev_me.vertices.foreach_get("co", arr)
        ev.to_mesh_clear()
        key_sub_coords.append(arr.reshape(-1, 3))

    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_me, do_unlink=True)
    n_sub_v = len(key_sub_coords[0])

    # Replace object data + preserve vertex groups via single applied subsurf on clean Basis
    old_name = obj.name
    old_parent = obj.parent
    old_mats = list(obj.data.materials)

    wt_obj = obj.copy()
    wt_obj.data = obj.data.copy()
    bpy.context.collection.objects.link(wt_obj)
    _remove_all_shape_keys_keeping_basis(wt_obj, basis_src)
    for m in list(wt_obj.modifiers):
        if m.type == "ARMATURE":
            wt_obj.modifiers.remove(m)
    sub_m = wt_obj.modifiers.new(name="Subsurf", type="SUBSURF")
    sub_m.levels = level
    sub_m.render_levels = level
    sub_m.uv_smooth = "PRESERVE_BOUNDARIES"
    sub_m.boundary_smooth = "PRESERVE_CORNERS"
    bpy.ops.object.select_all(action="DESELECT")
    wt_obj.select_set(True)
    bpy.context.view_layer.objects.active = wt_obj
    bpy.ops.object.modifier_apply(modifier=sub_m.name)

    # Re-attach shape keys onto wt_obj with all values strictly 0.0 and Basis active
    if has_keys and len(wt_obj.data.vertices) == n_sub_v:
        for kname, kcoords in zip(key_names, key_sub_coords):
            kb = wt_obj.shape_key_add(name=kname, from_mix=False)
            kb.data.foreach_set("co", kcoords.ravel())
            kb.value = 0.0
        wt_obj.active_shape_key_index = 0
        wt_obj.use_shape_key_edit_mode = False

    wt_obj.data.materials.clear()
    for m in old_mats:
        wt_obj.data.materials.append(m)
    if arm_mod_obj:
        wt_obj.parent = old_parent
        am = wt_obj.modifiers.new(name="Armature", type="ARMATURE")
        am.object = arm_mod_obj

    bpy.data.objects.remove(obj, do_unlink=True)
    wt_obj.name = old_name
    for p in wt_obj.data.polygons:
        p.use_smooth = True
    return wt_obj


def _rebuild_clean_cc0_armature(orig_arm: bpy.types.Object | None, name: str) -> bpy.types.Object | None:
    """Create a fresh, self-contained CC0 armature copying only joint coordinates & names."""
    if orig_arm is None:
        return None
    bone_defs = []
    for b in orig_arm.data.bones:
        bone_defs.append(
            {
                "name": b.name,
                "parent": b.parent.name if b.parent else None,
                "head": tuple(b.head_local[:]),
                "tail": tuple(b.tail_local[:]),
                "roll": 0.0,
            }
        )
    # Capture edit-bone rolls cleanly
    bpy.ops.object.select_all(action="DESELECT")
    orig_arm.select_set(True)
    bpy.context.view_layer.objects.active = orig_arm
    bpy.ops.object.mode_set(mode="EDIT")
    roll_map = {eb.name: float(eb.roll) for eb in orig_arm.data.edit_bones}
    bpy.ops.object.mode_set(mode="OBJECT")
    for bd in bone_defs:
        bd["roll"] = roll_map.get(bd["name"], 0.0)

    arm_data = bpy.data.armatures.new(name=f"{name}_rig")
    arm_obj = bpy.data.objects.new(name=f"{name}_armature", object_data=arm_data)
    bpy.context.collection.objects.link(arm_obj)
    arm_obj["license"] = "CC0-1.0"

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb_map = {}
    for bd in bone_defs:
        eb = arm_data.edit_bones.new(bd["name"])
        eb.head = Vector(bd["head"])
        eb.tail = Vector(bd["tail"])
        eb.roll = bd["roll"]
        eb_map[bd["name"]] = eb
    for bd in bone_defs:
        if bd["parent"] and bd["parent"] in eb_map:
            eb_map[bd["name"]].parent = eb_map[bd["parent"]]
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _measure_eye_sockets(basemesh: bpy.types.Object, mpfb_eye_obj: bpy.types.Object | None) -> dict:
    """Measure left/right eye socket centers, radii, and upper/lower lid margin vertex rings."""
    verts_co = np.array([v.co[:] for v in basemesh.data.vertices], dtype=np.float64)
    sockets = {}

    if mpfb_eye_obj is not None:
        eye_co = np.array([mpfb_eye_obj.matrix_world @ v.co for v in mpfb_eye_obj.data.vertices], dtype=np.float64)
        left_pts = eye_co[eye_co[:, 0] > 0.0]
        right_pts = eye_co[eye_co[:, 0] < 0.0]
        for side, pts in (("left", left_pts), ("right", right_pts)):
            c = pts.mean(axis=0)
            r = float(np.median(np.linalg.norm(pts - c[None, :], axis=1)))
            sockets[side] = {"center": c, "radius": max(r, 0.0115)}
    else:
        head_z = float(verts_co[:, 2].max())
        sockets["left"] = {"center": np.array([0.032, -0.075, head_z - 0.115]), "radius": 0.012}
        sockets["right"] = {"center": np.array([-0.032, -0.075, head_z - 0.115]), "radius": 0.012}

    # Find eyelid ring vertices around each eyeball center (front-facing skin within 1.15..1.85*r)
    out = {}
    for side in ("left", "right"):
        c = sockets[side]["center"]
        r = sockets[side]["radius"]
        rel = verts_co - c[None, :]
        dist = np.linalg.norm(rel, axis=1)
        # Lid margin is in front of center (rel_y < -0.35*r), within horizontal span
        in_ring = (dist >= r * 1.02) & (dist <= r * 1.75) & (rel[:, 1] < -r * 0.45) & (np.abs(rel[:, 2]) < r * 0.72)
        ring_idx = np.nonzero(in_ring)[0]
        upper_idx = ring_idx[rel[ring_idx, 2] >= 0.0]
        lower_idx = ring_idx[rel[ring_idx, 2] < 0.0]
        # Keep closest 18 vertices to lid crease line for crisp lash/tearline strips
        upper_coords = verts_co[upper_idx].tolist()[:48]
        lower_coords = verts_co[lower_idx].tolist()[:48]
        out[side] = {
            "center": [float(x) for x in c],
            "radius": float(r),
            "lid_ring_verts": [int(i) for i in ring_idx[:128]],
            "upper_lid_verts": [int(i) for i in upper_idx[:64]],
            "lower_lid_verts": [int(i) for i in lower_idx[:64]],
            "upper_lid_coords": upper_coords,
            "lower_lid_coords": lower_coords,
        }
    return out


def _compute_regions_and_masks(basemesh: bpy.types.Object, eye_sockets: dict, out_dir: Path) -> dict:
    """Compute anatomical vertex regions, per-vertex stiffness mask, and 2D UV masks."""
    co = np.array([v.co[:] for v in basemesh.data.vertices], dtype=np.float64)
    n_v = len(co)

    # Head weight lookup
    head_vg = basemesh.vertex_groups.get("head")
    head_w = np.zeros(n_v, dtype=np.float32)
    if head_vg is not None:
        h_idx = head_vg.index
        for v in basemesh.data.vertices:
            for g in v.groups:
                if g.group == h_idx:
                    head_w[v.index] = g.weight
                    break
    else:
        z_max = co[:, 2].max()
        head_w = np.clip((co[:, 2] - (z_max - 0.28)) / 0.06, 0.0, 1.0).astype(np.float32)

    eye_l = np.array(eye_sockets["left"]["center"])
    eye_r = np.array(eye_sockets["right"]["center"])
    eye_mid = 0.5 * (eye_l + eye_r)
    ipd = float(np.linalg.norm(eye_l - eye_r))

    # Region classification
    head_mask = head_w > 0.05
    front_face = head_mask & (co[:, 1] < eye_mid[1] + ipd * 0.45) & (np.abs(co[:, 0]) < ipd * 1.45)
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
    scalp = head_mask & ((co[:, 2] > eye_mid[2] + ipd * 0.62) | (co[:, 1] > eye_mid[1] + ipd * 0.55))
    jaw = front_face & (co[:, 2] < eye_mid[2] - ipd * 0.55)
    neck = (head_w > 0.01) & (head_w < 0.75)

    # Stiffness mask: 1.0 = locked (body, neck seam, inner cavities), 0.0 = fully free (cheeks, jaw, nose)
    stiffness = np.ones(n_v, dtype=np.float32)
    # Free the head smoothly by head weight
    stiffness = np.clip(1.0 - head_w, 0.0, 1.0)
    # Keep inner eye sockets & deep mouth cavity stiffer so nothing collapses
    inner_mouth = (
        front_face
        & (np.abs(co[:, 0]) < ipd * 0.52)
        & (co[:, 2] < eye_mid[2] - ipd * 0.68)
        & (co[:, 2] > eye_mid[2] - ipd * 1.18)
        & (co[:, 1] > eye_mid[1] - ipd * 0.04)
    )
    stiffness[inner_mouth] = np.maximum(stiffness[inner_mouth], 0.92)
    stiffness[ears] = np.maximum(stiffness[ears], 0.65)
    # Smoothly ramp scalp stiffness over a wide ~55mm forehead-to-crown transition (NEVER a hard
    # binary step at z = eye_mid + 0.62*ipd, which otherwise creates a brow/forehead shelf!)
    tz_sc = np.clip((co[:, 2] - (eye_mid[2] + ipd * 0.36)) / max(ipd * 0.92, 0.045), 0.0, 1.0)
    ty_sc = np.clip((co[:, 1] - (eye_mid[1] + ipd * 0.22)) / max(ipd * 0.65, 0.035), 0.0, 1.0)
    sc_smooth = np.maximum(tz_sc * tz_sc * (3.0 - 2.0 * tz_sc), ty_sc * ty_sc * (3.0 - 2.0 * ty_sc))
    stiffness = np.maximum(stiffness, (0.55 * sc_smooth * head_mask.astype(np.float64)).astype(np.float32))
    # Eyelids & lips get gentle stiffness (0.20) so differentiable normal+landmark opt CAN shape them cleanly
    stiffness[eyelids] = np.maximum(stiffness[eyelids], 0.18)
    stiffness[lips] = np.maximum(stiffness[lips], 0.15)

    stiff_path = out_dir / "stiffness_mask.npy"
    np.save(stiff_path, stiffness)

    # Bake 512x512 UV masks (front_lock_mask, cavity_uv_mask, skin_zone_mask) directly from vertex classifications
    mask_res = 512
    front_lock_img = np.zeros((mask_res, mask_res), dtype=np.float32)
    cavity_img = np.zeros((mask_res, mask_res), dtype=np.float32)
    # skin_zone_mask RGB: R=T-zone/nose, G=lips, B=eyelids/brows
    zone_img = np.zeros((mask_res, mask_res, 3), dtype=np.float32)

    uv_layer = basemesh.data.uv_layers.active
    if uv_layer is not None:
        v_front_lock = (eyelids | lips | nostrils | (
            front_face & (np.abs(co[:, 0]) < ipd * 0.85) & (co[:, 2] > eye_mid[2] - ipd * 1.15) & (co[:, 2] < eye_mid[2] + ipd * 0.45)
        ))
        v_cavity = inner_mouth | (nostrils & (co[:, 1] > eye_mid[1] - ipd * 0.22))
        v_tzone = front_face & (np.abs(co[:, 0]) < ipd * 0.45) & (co[:, 2] > eye_mid[2] - ipd * 0.65) & (co[:, 2] < eye_mid[2] + ipd * 0.55)

        for poly in basemesh.data.polygons:
            us, vs = [], []
            fl, cv, tz, lp, el = 0.0, 0.0, 0.0, 0.0, 0.0
            for li in poly.loop_indices:
                uv = uv_layer.data[li].uv
                vi = basemesh.data.loops[li].vertex_index
                us.append(uv.x)
                vs.append(1.0 - uv.y)
                fl += float(v_front_lock[vi])
                cv += float(v_cavity[vi])
                tz += float(v_tzone[vi])
                lp += float(lips[vi])
                el += float(eyelids[vi])
            n_l = max(len(us), 1)
            px = int(np.clip(np.mean(us) * (mask_res - 1), 0, mask_res - 1))
            py = int(np.clip(np.mean(vs) * (mask_res - 1), 0, mask_res - 1))
            r_px = 3
            y0, y1 = max(0, py - r_px), min(mask_res, py + r_px + 1)
            x0, x1 = max(0, px - r_px), min(mask_res, px + r_px + 1)
            front_lock_img[y0:y1, x0:x1] = np.maximum(front_lock_img[y0:y1, x0:x1], fl / n_l)
            cavity_img[y0:y1, x0:x1] = np.maximum(cavity_img[y0:y1, x0:x1], cv / n_l)
            zone_img[y0:y1, x0:x1, 0] = np.maximum(zone_img[y0:y1, x0:x1, 0], tz / n_l)
            zone_img[y0:y1, x0:x1, 1] = np.maximum(zone_img[y0:y1, x0:x1, 1], lp / n_l)
            zone_img[y0:y1, x0:x1, 2] = np.maximum(zone_img[y0:y1, x0:x1, 2], el / n_l)

    def save_gray(arr: np.ndarray, fname: str) -> str:
        im = bpy.data.images.new(fname, width=mask_res, height=mask_res, alpha=False)
        rgba = np.ones((mask_res, mask_res, 4), dtype=np.float32)
        flip = np.flipud(arr)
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

    def save_rgb(arr: np.ndarray, fname: str) -> str:
        im = bpy.data.images.new(fname, width=mask_res, height=mask_res, alpha=False)
        rgba = np.ones((mask_res, mask_res, 4), dtype=np.float32)
        rgba[..., :3] = np.flipud(arr)
        im.pixels[:] = rgba.ravel()
        p = str(out_dir / fname)
        im.filepath_raw = p
        im.file_format = "PNG"
        im.save()
        bpy.data.images.remove(im)
        return p

    return {
        "stiffness_mask_path": str(stiff_path),
        "front_lock_mask_path": save_gray(front_lock_img, "front_lock_mask.png"),
        "cavity_uv_mask_path": save_gray(cavity_img, "cavity_uv_mask.png"),
        "skin_zone_mask_path": save_rgb(zone_img, "skin_zone_mask.png"),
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


def _export_head_npz(basemesh: bpy.types.Object, head_w: np.ndarray, stiffness_path: str, out_npz: Path):
    """Export triangulated mesh + per-vertex UVs + shape key coordinates to NPZ for fast Python stages."""
    me = basemesh.data
    me.calc_loop_triangles()
    verts = np.array([v.co[:] for v in me.vertices], dtype=np.float32)
    faces = np.array([[lt.vertices[0], lt.vertices[1], lt.vertices[2]] for lt in me.loop_triangles], dtype=np.int32)

    uv_layer = me.uv_layers.active
    tri_uvs = np.zeros((len(faces), 3, 2), dtype=np.float32)
    if uv_layer is not None:
        for i, lt in enumerate(me.loop_triangles):
            for c in range(3):
                uv = uv_layer.data[lt.loops[c]].uv
                tri_uvs[i, c, 0] = uv.x
                tri_uvs[i, c, 1] = uv.y

    morph_names = []
    morph_deltas = []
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


def main():
    t0 = time.perf_counter()
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    params = cfg["params"]
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = params.get("name", "character")

    source_blend = params.get("source_blend_path")
    if source_blend and Path(source_blend).exists():
        pheno = params.get("phenotype") or {}
        if pheno:
            print(
                f"[build_base_hd] NOTE: source_blend_path='{source_blend}' loads a prebuilt body mesh and "
                f"bypasses MPFB2 phenotype macro generation (phenotype keys={sorted(pheno.keys())}). "
                f"Neck/shoulder proportions will be adapted to the front reference during Stage 2 when face.fit_neck_shoulders=True.",
                flush=True,
            )
        bpy.ops.wm.open_mainfile(filepath=str(Path(source_blend).resolve()))
        orig_arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
        mesh_list = [o for o in bpy.data.objects if o.type == "MESH"]
        # Pick the primary body mesh (most vertices with shape keys)
        basemesh = max(
            mesh_list,
            key=lambda o: (len(o.data.shape_keys.key_blocks) if o.data.shape_keys else 0, len(o.data.vertices)),
        )
        children = [o for o in mesh_list if o is not basemesh]
        # Drop any stock MPFB hair/eyebrows/eyelashes so moppet builds clean HD replacements
        drop_tokens = ("hair", "bob", "eyebrow", "eyelash")
        kept_children = []
        for c in children:
            cname = c.name.lower()
            if any(tok in cname for tok in drop_tokens):
                bpy.data.objects.remove(c, do_unlink=True)
            else:
                kept_children.append(c)
        children = kept_children
        mpfb_eyes = next((c for c in children if "high-poly" in c.name.lower() or "eye" in c.name.lower()), None)
    else:
        pkg = _enable_mpfb()
        HumanService = importlib.import_module(pkg + ".services.humanservice").HumanService
        TargetService = importlib.import_module(pkg + ".services.targetservice").TargetService
        FaceService = importlib.import_module(pkg + ".services.faceservice").FaceService

        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o, do_unlink=True)

        human_info = HumanService._create_default_human_info_dict()
        human_info["name"] = name
        human_info["phenotype"] = params["phenotype"]
        human_info["targets"] = [{"target": k, "value": v} for k, v in params.get("targets", {}).items() if v]
        human_info["rig"] = "game_engine"
        human_info["eyes"] = "high-poly/high-poly.mhclo"
        human_info["teeth"] = "teeth_base/teeth_base.mhclo"
        human_info["tongue"] = "tongue01/tongue01.mhclo"
        human_info["skin_mhmat"] = "young_caucasian_female/young_caucasian_female.mhmat"
        human_info["skin_material_type"] = "GAMEENGINE"
        human_info["eyes_material_type"] = "GAMEENGINE"
        human_info["clothes_material_type"] = "GAMEENGINE"

        settings = HumanService.get_default_deserialization_settings()
        settings["subdiv_levels"] = 0
        settings["detailed_helpers"] = True
        basemesh = HumanService.deserialize_from_dict(human_info, settings)

        orig_arm = basemesh.parent if basemesh.parent and basemesh.parent.type == "ARMATURE" else next(
            (o for o in bpy.data.objects if o.type == "ARMATURE"), None
        )
        children = [o for o in bpy.data.objects if o.type == "MESH" and o is not basemesh]
        mpfb_eyes = next((c for c in children if "high-poly" in c.name.lower() or "eye" in c.name.lower()), None)

        bpy.context.view_layer.objects.active = basemesh
        TargetService.bake_targets(basemesh)
        FaceService.load_targets(
            basemesh,
            load_microsoft_visemes=False,
            load_meta_visemes=True,
            load_arkit_faceunits=True,
        )
        try:
            FaceService.interpolate_targets(basemesh)
        except Exception:
            pass

        # Delete MPFB helper geometry while Basis is active
        keep = None
        for m in basemesh.modifiers:
            if m.type == "MASK":
                vg = basemesh.vertex_groups.get(m.vertex_group)
                if vg is None:
                    continue
                idx = vg.index
                inside = np.zeros(len(basemesh.data.vertices), bool)
                for v in basemesh.data.vertices:
                    for g in v.groups:
                        if g.group == idx and g.weight > 0.5:
                            inside[v.index] = True
                k = ~inside if m.invert_vertex_group else inside
                keep = k if keep is None else (keep & k)
        if keep is not None:
            basemesh.active_shape_key_index = 0
            basemesh.use_shape_key_edit_mode = False
            bpy.ops.object.select_all(action="DESELECT")
            basemesh.select_set(True)
            bpy.context.view_layer.objects.active = basemesh
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="DESELECT")
            bpy.ops.object.mode_set(mode="OBJECT")
            for v in basemesh.data.vertices:
                v.select = not keep[v.index]
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.delete(type="VERT")
            bpy.ops.object.mode_set(mode="OBJECT")

    for o in [basemesh] + children:
        for m in list(o.modifiers):
            if m.type in ("MASK", "SUBSURF"):
                o.modifiers.remove(m)

    # Rebuild clean CC0 53-bone armature and rebind meshes
    clean_arm = _rebuild_clean_cc0_armature(orig_arm, name)
    for o in [basemesh] + children:
        o.parent = clean_arm
        for m in o.modifiers:
            if m.type == "ARMATURE":
                m.object = clean_arm
    if orig_arm is not None:
        bpy.data.objects.remove(orig_arm, do_unlink=True)

    # Level-1 morph-preserving Catmull-Clark subdivision on body/head mesh
    subdiv_level = int(params.get("subdiv_level", 1))
    basemesh = _subdivide_preserving_shape_keys(basemesh, subdiv_level)
    basemesh.name = f"{name}_body"

    # Optional smooth side-view torso depth correction (fixes abnormal inward curve in profile without altering front X width)
    torso_corr = float(params.get("torso_side_depth_correction", 0.0))
    if abs(torso_corr) > 1e-4:
        b_co = np.array([v.co[:] for v in basemesh.data.vertices], dtype=np.float64)
        z_min, z_max = float(b_co[:, 2].min()), float(b_co[:, 2].max())
        h_tot = max(z_max - z_min, 1.0)
        z_norm = (b_co[:, 2] - z_min) / h_tot
        # Smooth Gaussian band centered on waist / lower ribcage (0.56..0.77 of body height), restricted to torso X
        band_z = np.exp(-0.5 * ((z_norm - 0.655) / 0.068) ** 2)
        in_torso_x = np.exp(-0.5 * (b_co[:, 0] / 0.19) ** 2)
        w_torso = band_z * in_torso_x
        # Find local torso spine Y center in that band and expand anterior-posterior (Y) depth smoothly
        band_pts = b_co[band_z > 0.5]
        y_center = float(np.median(band_pts[:, 1])) if len(band_pts) else 0.0
        # Bias slightly more toward anterior (-Y abdomen/ribcage) where torso caved inward
        rel_y = b_co[:, 1] - y_center
        ant_boost = np.where(rel_y < 0.0, 1.35, 0.75)
        dy = rel_y * torso_corr * w_torso * ant_boost
        if basemesh.data.shape_keys:
            for kb in basemesh.data.shape_keys.key_blocks:
                kco = np.array([v.co[:] for v in kb.data], dtype=np.float64)
                kco[:, 1] += dy
                kb.data.foreach_set("co", kco.astype(np.float32).ravel())
        b_co[:, 1] += dy
        basemesh.data.vertices.foreach_set("co", b_co.astype(np.float32).ravel())
        basemesh.data.update()

    # Measure eye sockets on the HD subdivided mesh before removing stock flat MPFB eyes
    eye_sockets = _measure_eye_sockets(basemesh, mpfb_eyes)

    # Rename skin material cleanly to "{name}_skin" and apply clean opaque shading
    for slot in basemesh.material_slots:
        mat = slot.material
        if mat is None:
            continue
        mat.name = f"{name}_skin"
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            for l in list(bsdf.inputs["Alpha"].links):
                mat.node_tree.links.remove(l)
            bsdf.inputs["Alpha"].default_value = 1.0
            bsdf.inputs["Roughness"].default_value = 0.56
            if hasattr(mat, "blend_method"):
                mat.blend_method = "OPAQUE"

    # Replace flat MPFB eyes with custom CC0 4-layer eye rig & fix any missing tooth/tongue image links
    mesh_objs = [basemesh]
    for c in children:
        if c is mpfb_eyes and params.get("include_4layer_eyes", True):
            bpy.data.objects.remove(c, do_unlink=True)
            continue
        cname = c.name.lower()
        if "teeth" in cname or "tongue" in cname:
            for slot in c.material_slots:
                mat = slot.material
                if mat and mat.use_nodes:
                    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    has_missing = any(
                        n.type == "TEX_IMAGE" and (n.image is None or (not n.image.packed_file and not os.path.exists(bpy.path.abspath(n.image.filepath))))
                        for n in mat.node_tree.nodes
                    )
                    if bsdf and has_missing:
                        for l in list(bsdf.inputs["Base Color"].links):
                            mat.node_tree.links.remove(l)
                        bsdf.inputs["Base Color"].default_value = (
                            (0.86, 0.83, 0.76, 1.0) if "teeth" in cname else (0.58, 0.24, 0.28, 1.0)
                        )
                        bsdf.inputs["Roughness"].default_value = 0.22 if "teeth" in cname else 0.35
        mesh_objs.append(c)

    if params.get("include_4layer_eyes", True):
        eye_objs = build_4layer_eyes(eye_sockets, clean_arm, str(out_dir), prefix=name)
        mesh_objs.extend(eye_objs)

    # Add curved 3D eyelashes & brow cards bound to subdivided lid/brow morphs
    if params.get("include_3d_lashes", True) or params.get("include_3d_brows", True):
        lb_objs = build_3d_lashes_and_brows(
            basemesh,
            eye_sockets,
            clean_arm,
            str(out_dir),
            include_lashes=bool(params.get("include_3d_lashes", True)),
            include_brows=bool(params.get("include_3d_brows", True)),
            prefix=name,
        )
        mesh_objs.extend(lb_objs)

    # Compute anatomical regions, stiffness mask & UV masks
    reg = _compute_regions_and_masks(basemesh, eye_sockets, out_dir)
    head_npz = out_dir / "base_hd_head.npz"
    _export_head_npz(basemesh, reg["head_weight"], reg["stiffness_mask_path"], head_npz)

    # Export base_hd.blend and base_hd.glb
    blend_path = out_dir / "base_hd.blend"
    glb_path = out_dir / "base_hd.glb"
    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs + ([clean_arm] if clean_arm else []):
        o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        use_selection=True,
        export_apply=False,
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
    Path(str(blend_path) + "1").unlink(missing_ok=True)

    morph_names = (
        [kb.name for kb in list(basemesh.data.shape_keys.key_blocks)[1:]]
        if basemesh.data.shape_keys
        else []
    )
    basemesh.data.calc_loop_triangles()

    manifest = {
        "adapter_id": "mpfb2_hd_v1",
        "version": "1.0.0",
        "license": "CC0-1.0",
        "vertex_count": len(basemesh.data.vertices),
        "face_count": len(basemesh.data.loop_triangles),
        "subdiv_level": subdiv_level,
        "uv_layers": [u.name for u in basemesh.data.uv_layers],
        "head_npz_path": str(head_npz),
        "blend_path": str(blend_path),
        "glb_path": str(glb_path),
        "landmark_map_path": None,
        "stiffness_mask_path": reg["stiffness_mask_path"],
        "front_lock_mask_path": reg["front_lock_mask_path"],
        "cavity_uv_mask_path": reg["cavity_uv_mask_path"],
        "skin_zone_mask_path": reg["skin_zone_mask_path"],
        "region_masks": reg["region_masks"],
        "eye_sockets": {
            s: {
                "center": eye_sockets[s]["center"],
                "radius": eye_sockets[s]["radius"],
                "lid_ring_verts": eye_sockets[s]["lid_ring_verts"],
                "upper_lid_verts": eye_sockets[s]["upper_lid_verts"],
                "lower_lid_verts": eye_sockets[s]["lower_lid_verts"],
            }
            for s in ("left", "right")
        },
        "rig_spec": {
            "skeleton_name": "moppet_game_53",
            "bone_count": len(clean_arm.data.bones) if clean_arm else 0,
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
                "elapsed_s": round(time.perf_counter() - t0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

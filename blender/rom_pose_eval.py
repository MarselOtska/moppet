"""Headless Blender: pose the armature through the ROM table, dump the evaluated body mesh per pose, and report
skin-weight statistics.  Used by eval/blendshape_checks.py.

cfg json: {"model": .blend|.glb|.gltf, "poses": [...see rom_pose_table()], "out_npz": path}
out json: {"bone_count", "skin": {...}, "body": name, "n_verts"}
npz: rest (V,3), faces (F,3), pose_names (P,), poses (P,V,3)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:]
    return Path(argv[0]), Path(argv[1])


def _load(model: str):
    if model.lower().endswith(".blend"):
        bpy.ops.wm.open_mainfile(filepath=model)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=model)


def _skin_stats(obj, bone_names):
    me = obj.data
    gidx = {g.index: g.name for g in obj.vertex_groups if g.name in bone_names}
    nv = len(me.vertices)
    sums = np.zeros(nv)
    ninf = np.zeros(nv, int)
    for v in me.vertices:
        s = 0.0
        n = 0
        for g in v.groups:
            if g.group in gidx and g.weight > 1e-6:
                s += g.weight
                n += 1
        sums[v.index] = s
        ninf[v.index] = n
    unweighted = int((sums <= 1e-6).sum())
    return {
        "object": obj.name, "n_verts": nv, "n_bone_groups": len(gidx),
        "weights_min_sum": float(sums.min()), "weights_max_sum": float(sums.max()),
        "n_verts_sum_off_1_by_gt_1e-3": int((np.abs(sums - 1.0) > 1e-3).sum()),
        "n_verts_unweighted": unweighted,
        "max_influences": int(ninf.max()),
        "n_verts_over_4_influences": int((ninf > 4).sum()),
        "weights_sum_to_one": bool((np.abs(sums - 1.0) <= 1e-3).all()),
    }


def _eval_verts(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    out = co.reshape(-1, 3).copy()
    ev.to_mesh_clear()
    return out @ np.array(obj.matrix_world.to_3x3()).T + np.array(obj.matrix_world.translation)


def main():
    cfg_p, out_p = _args()
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    _load(cfg["model"])
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if arm is None:
        out_p.write_text(json.dumps({"bone_count": 0, "skin": None, "error": "no armature"}))
        return
    bone_names = {b.name for b in arm.data.bones}
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers)]
    body = max(meshes, key=lambda o: len(o.data.vertices))
    skin = _skin_stats(body, bone_names)
    # aggregated over all skinned meshes as well
    all_skin = [_skin_stats(o, bone_names) for o in meshes]
    skin["all_meshes_sum_to_one"] = all(s["weights_sum_to_one"] for s in all_skin)
    skin["all_meshes_max_influences"] = max(s["max_influences"] for s in all_skin)
    skin["unweighted_meshes"] = [s["object"] for s in all_skin if s["n_verts_unweighted"] > 0]
    skin["per_mesh"] = {s["object"]: {k: s[k] for k in ("n_verts", "weights_sum_to_one", "max_influences", "n_verts_unweighted")} for s in all_skin}

    arm.data.pose_position = "POSE"
    pbones = arm.pose.bones
    for pb in pbones:
        pb.rotation_mode = "QUATERNION"
    keys = body.data.shape_keys.key_blocks if body.data.shape_keys else None

    def reset():
        for pb in pbones:
            pb.matrix_basis = Matrix.Identity(4)
        if keys:
            for k in keys:
                if k.name != keys[0].name:
                    k.value = 0.0
        bpy.context.view_layer.update()

    reset()
    rest = _eval_verts(body)
    faces = np.array([list(p.vertices) for p in body.data.polygons if len(p.vertices) == 3], np.int64)
    if len(faces) != len(body.data.polygons):  # triangulate quads/ngons
        body.data.calc_loop_triangles()
        faces = np.array([list(t.vertices) for t in body.data.loop_triangles], np.int64)

    def bone_axes(b):
        rest_rot = b.bone.matrix_local.to_3x3()
        v = (b.bone.tail_local - b.bone.head_local).normalized()
        return rest_rot, v

    results = []
    names = []
    missing = []
    for pose in cfg["poses"]:
        reset()
        ok = True
        for r in pose["rot"]:
            pb = pbones.get(r["bone"])
            if pb is None:
                missing.append(r["bone"])
                ok = False
                continue
            rest_rot, v = bone_axes(pb)
            ax = r["axis"]
            if "world" in ax:
                axis = Vector(ax["world"])
            elif "hinge" in ax:
                axis = v.cross(Vector(ax["hinge"]))
            else:
                axis = v
            if axis.length < 1e-9:
                missing.append(f"{r['bone']}:degenerate-axis")
                continue
            axis.normalize()
            R = Matrix.Rotation(math.radians(r["deg"]), 3, axis)
            local = rest_rot.inverted() @ R @ rest_rot
            # compose onto any rotation already applied to this bone in this pose
            pb.rotation_quaternion = (local.to_quaternion() @ pb.rotation_quaternion)
        for k, val in pose.get("keys", {}).items():
            if keys and k in keys:
                keys[k].value = val
            else:
                missing.append(f"shape_key:{k}")
        bpy.context.view_layer.update()
        results.append(_eval_verts(body))
        names.append(pose["name"])
    reset()
    # W-202: Uncompressed .npz avoids slow zlib compress + immediate decompress for transient ROM pose arrays
    np.savez(cfg["out_npz"], rest=rest, faces=faces, pose_names=np.array(names), poses=np.array(results))
    out_p.write_text(json.dumps({"bone_count": len(bone_names), "bones": sorted(bone_names), "skin": skin,
                                 "body": body.name, "n_verts": len(rest), "missing": sorted(set(missing)),
                                 "has_jaw_bone": any("jaw" in b.lower() for b in bone_names)}), encoding="utf-8")


main()

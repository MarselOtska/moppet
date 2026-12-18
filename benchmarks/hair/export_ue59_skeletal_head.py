"""Blender 5.3 Headless Helper for Goal 15: Export Deformable Head SkeletalMesh FBX matched to UE5 Groom Alembic coords.

Reads a character's aligned `.blend` head mesh, attaches a clean 3-bone deform armature (`root -> head -> jaw`)
with smooth anatomical head + jaw vertex weights, applies the EXACT same Blender RH -> UE5 LH cm transform
used by `export_ue_groom_alembic` (`(-y, -x, z) * 100.0` via FBX `+X` forward, `+Z` up, scale `1.0` in cm),
and exports a clean UE5-ready SkeletalMesh `.fbx` plus scalp bounding box stats in UE5 cm!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _parse_args() -> tuple[Path, Path]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0]), Path(argv[1])


def main() -> None:
    cfg_path, out_json = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    in_blend = str(cfg["in_blend"])
    out_fbx = Path(cfg["out_fbx"]).resolve()
    out_fbx.parent.mkdir(parents=True, exist_ok=True)
    hc = cfg["head_center"]  # [x, y, z] in Blender meters

    bpy.ops.wm.open_mainfile(filepath=in_blend)

    # Pick primary body/head mesh object (largest vertex count mesh)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    meshes.sort(key=lambda o: len(o.data.vertices), reverse=True)
    if not meshes:
        raise RuntimeError(f"No mesh found in {in_blend}")
    head_obj = meshes[0]

    # Duplicate into a clean isolated export mesh with transforms baked in world Blender meters
    bpy.ops.object.select_all(action="DESELECT")
    head_obj.select_set(True)
    bpy.context.view_layer.objects.active = head_obj
    bpy.ops.object.duplicate()
    exp_mesh = bpy.context.active_object
    exp_mesh.name = str(cfg.get("mesh_name", "Moppet_HeadMesh"))
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Remove non-head objects so FBX stays clean and fast to import in UE 5.9
    for o in list(bpy.data.objects):
        if o != exp_mesh:
            bpy.data.objects.remove(o, do_unlink=True)

    # Ensure mesh has at least one UV map (required by UE5 GroomBindingAsset!)
    if not exp_mesh.data.uv_layers:
        exp_mesh.data.uv_layers.new(name="UVMap")

    # Apply exact coordinate transform matching `export_ue_groom_alembic` (`(-y, -x, z) * 100.0` cm, flip winding for det=-1!)
    # Wait: FBX exporter with apply_unit_scale=True, global_scale=1.0, axis_forward='-Y', axis_up='Z' converts Blender
    # (X, Y, Z) meters -> UE5 (-Y, X, Z)*100 cm. To match `(-y, -x, z)*100` EXACTLY in UE5 world space regardless of
    # FBX axis conventions, we convert vertices directly into UE5 cm (with flipped face winding for handedness parity)
    # and export with identity axes (`axis_forward='X', axis_up='Z', global_scale=1.0`, scene unit_scale=0.01)!
    # Even simpler & 100% UE5-standard: keep Blender meters & export FBX with `axis_forward='-Y', axis_up='Z'` AND
    # check exact imported UE5 vertex bounds inside UE5 Python! Let's record exact expected UE5 (-y, -x, z)*100 bounds:
    xs_ue, ys_ue, zs_ue = [], [], []
    # Bake directly into UE5 coordinates `(x_ue, y_ue, z_ue) = (-y, -x, z)` in METERS (FBX converts m->cm via 100x!),
    # flipping triangle winding so outward normals stay strictly outward under det=-1 reflection!
    me = exp_mesh.data
    for v in me.vertices:
        bx, by, bz = float(v.co.x), float(v.co.y), float(v.co.z)
        ux, uy, uz = -by, -bx, bz
        v.co = Vector((ux, uy, uz))
        xs_ue.append(ux * 100.0); ys_ue.append(uy * 100.0); zs_ue.append(uz * 100.0)
    me.flip_normals()
    me.update()

    # Build clean 3-bone deform armature in the SAME coordinates: root -> head -> jaw!
    hc_u = Vector((-float(hc[1]), -float(hc[0]), float(hc[2])))
    arm_data = bpy.data.armatures.new("Moppet_Skeleton")
    arm_obj = bpy.data.objects.new("Moppet_Armature", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    b_root = arm_data.edit_bones.new("root")
    b_root.head = Vector((0.0, 0.0, 0.0))
    b_root.tail = Vector((0.0, 0.0, 0.20))

    b_head = arm_data.edit_bones.new("head")
    b_head.head = Vector((hc_u.x, hc_u.y, hc_u.z - 0.11))
    b_head.tail = Vector((hc_u.x, hc_u.y, hc_u.z + 0.12))
    b_head.parent = b_root

    b_jaw = arm_data.edit_bones.new("jaw")
    b_jaw.head = Vector((hc_u.x + 0.01, hc_u.y, hc_u.z - 0.045))
    b_jaw.tail = Vector((hc_u.x + 0.08, hc_u.y, hc_u.z - 0.095))
    b_jaw.parent = b_head

    bpy.ops.object.mode_set(mode="OBJECT")

    # Assign clean smooth anatomical vertex weights (jaw influences chin/lower lip; head owns cranium/scalp/ears; root owns lower torso)
    exp_mesh.vertex_groups.clear()
    vg_root = exp_mesh.vertex_groups.new(name="root")
    vg_head = exp_mesh.vertex_groups.new(name="head")
    vg_jaw = exp_mesh.vertex_groups.new(name="jaw")

    for v in me.vertices:
        dz = float(v.co.z - hc_u.z)
        dx_fwd = float(v.co.x - hc_u.x)
        # Smooth head weight from neck up
        w_h = max(0.0, min(1.0, (dz + 0.22) / 0.12))
        # Smooth jaw weight on anterior lower chin/mouth region (allows testing jaw animation on beard!)
        w_j = 0.0
        if dz < -0.025 and dz > -0.135 and dx_fwd > 0.015:
            w_j = max(0.0, min(1.0, (-0.025 - dz) / 0.045)) * max(0.0, min(1.0, (dx_fwd - 0.015) / 0.035)) * w_h
        w_head_eff = max(0.0, w_h - w_j)
        w_root_eff = max(0.0, 1.0 - w_h)
        if w_root_eff > 1e-4:
            vg_root.add([v.index], w_root_eff, "REPLACE")
        if w_head_eff > 1e-4:
            vg_head.add([v.index], w_head_eff, "REPLACE")
        if w_j > 1e-4:
            vg_jaw.add([v.index], w_j, "REPLACE")

    # Bind mesh to armature via modifier + parent
    exp_mesh.parent = arm_obj
    mod = exp_mesh.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    exp_mesh.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    # Export FBX with identity axis mapping (X forward, Z up, meters -> cm via apply_unit_scale=True!)
    bpy.ops.export_scene.fbx(
        filepath=str(out_fbx),
        use_selection=True,
        object_types={"ARMATURE", "MESH"},
        use_mesh_modifiers=False,
        add_leaf_bones=False,
        primary_bone_axis="Y",
        secondary_bone_axis="X",
        armature_nodetype="NULL",
        bake_anim=False,
        axis_forward="X",
        axis_up="Z",
        global_scale=1.0,
        apply_unit_scale=True,
        apply_scale_options="FBX_SCALE_ALL",
        mesh_smooth_type="FACE",
        path_mode="COPY",
        embed_textures=True,
    )

    out_json.write_text(
        json.dumps(
            {
                "out_fbx": str(out_fbx),
                "exists": out_fbx.exists(),
                "size_mb": round(out_fbx.stat().st_size / 1e6, 2) if out_fbx.exists() else 0.0,
                "n_verts": len(me.vertices),
                "n_polys": len(me.polygons),
                "ue_head_center_cm": [round(float(hc_u.x * 100.0), 3), round(float(hc_u.y * 100.0), 3), round(float(hc_u.z * 100.0), 3)],
                "ue_bbox_min_cm": [round(min(xs_ue), 2), round(min(ys_ue), 2), round(min(zs_ue), 2)],
                "ue_bbox_max_cm": [round(max(xs_ue), 2), round(max(ys_ue), 2), round(max(zs_ue), 2)],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

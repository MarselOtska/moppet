"""Render 1:1 calibrated camera views (from cameras.json), Portrait Studio turnaround, body profile & normal pass."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0]), Path(argv[1])


def _setup_portrait_lights(head_c: Vector):
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o, do_unlink=True)

    world = bpy.context.scene.world or bpy.data.worlds.new("PortraitWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
        bg.inputs["Strength"].default_value = 0.35

    for lname, offset, energy, size in (
        ("Key", Vector((0.55, -0.80, 0.35)), 22.0, 0.65),
        ("Fill", Vector((-0.65, -0.65, 0.12)), 9.0, 0.85),
        ("Rim", Vector((0.0, 0.72, 0.45)), 12.0, 0.55),
    ):
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = head_c + offset
        lo.rotation_euler = (head_c - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()


def _apply_opencv_camera(cam_obj: bpy.types.Object, cam_dict: dict, render_res: int) -> None:
    """Position a Blender camera to match an OpenCV (K, R_w2c, t_w2c) camera 1:1 pixel-for-pixel."""
    K = np.asarray(cam_dict["K"], dtype=np.float64)
    R_w2c = np.asarray(cam_dict["R"], dtype=np.float64)
    t_w2c = np.asarray(cam_dict["t"], dtype=np.float64)
    iw = float(cam_dict["width"])
    ih = float(cam_dict["height"])

    # Convert OpenCV world->cam to Blender cam->world (OpenCV +Z fwd/+Y down -> Blender -Z fwd/+Y up)
    R_cv_c2w = R_w2c.T
    t_c2w = -R_cv_c2w @ t_w2c
    flip = np.diag([1.0, -1.0, -1.0])
    R_bl_c2w = R_cv_c2w @ flip

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = R_bl_c2w
    mat[:3, 3] = t_c2w
    cam_obj.matrix_world = Matrix(mat.tolist())

    cam_data = cam_obj.data
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = float(K[0, 0] * cam_data.sensor_width / iw)
    cam_data.shift_x = float((iw * 0.5 - K[0, 2]) / iw)
    cam_data.shift_y = float((K[1, 2] - ih * 0.5) / iw)

    scene = bpy.context.scene
    scene.render.resolution_x = render_res
    scene.render.resolution_y = max(64, int(round(render_res * ih / iw)))


def _make_normal_override_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("MoppetNormalPass")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vtx = nt.nodes.new("ShaderNodeVectorTransform")
    vtx.vector_type = "NORMAL"
    vtx.convert_from = "WORLD"
    vtx.convert_to = "CAMERA"
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = (0.5, 0.5, -0.5)
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geo.outputs["Normal"], vtx.inputs["Vector"])
    nt.links.new(vtx.outputs["Vector"], mul.inputs[0])
    nt.links.new(mul.outputs["Vector"], add.inputs[0])
    nt.links.new(add.outputs["Vector"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out_n.inputs["Surface"])
    return mat


def _render_to(path_str: str) -> str:
    p = Path(path_str)
    if p.exists():
        p.unlink()
    bpy.context.scene.render.filepath = str(p)
    bpy.ops.render.render(write_still=True)
    return str(p)


def main():
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = int(cfg.get("resolution", 640))

    cameras_by_kind: dict[str, dict] = {}
    camera_names_by_kind: dict[str, str] = {}
    cam_json = cfg.get("cameras_json")
    if cam_json and Path(cam_json).exists():
        raw_cams = json.loads(Path(cam_json).read_text(encoding="utf-8"))
        for cname, c in raw_cams.items():
            low_n = cname.lower()
            if low_n.startswith("02-") or any(t in low_n for t in ("body", "standing", "leaving", " - copy")):
                continue
            # Overwrite so the canonical head turnaround (e.g. 03-01/03-02/03-03) matches score.py's ref_by_kind!
            prev = cameras_by_kind.get(c["kind"])
            if prev is None or c.get("method") == "pnp_landmarks" or prev.get("method") != "pnp_landmarks":
                cameras_by_kind[c["kind"]] = c
                camera_names_by_kind[c["kind"]] = cname

    bpy.ops.wm.open_mainfile(filepath=cfg["blend_path"])
    body = next(o for o in bpy.data.objects if o.type == "MESH" and "_body" in o.name.lower())
    co = np.array([body.matrix_world @ v.co for v in body.data.vertices], dtype=np.float64)
    z_min, z_max = float(co[:, 2].min()), float(co[:, 2].max())
    head_c = Vector((0.0, float(co[co[:, 2] > z_max - 0.24, 1].mean()), z_max - 0.125))
    body_c = Vector((0.0, float(np.median(co[:, 1])), 0.5 * (z_min + z_max)))

    _setup_portrait_lights(head_c)

    scene = bpy.context.scene
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    cam_data = bpy.data.cameras.new("EvalCam")
    cam_data.lens = 85.0
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("EvalCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    renders: dict[str, str] = {}
    calibrated_flags: dict[str, bool] = {}
    matched_view_names: dict[str, str] = {}

    # 1. Head turnaround views (preferring exact 1:1 solved cameras from cameras.json!)
    head_views = [
        ("front", ["front"], 0.0, 0.72),
        ("three_quarter", ["three_quarter_right", "three_quarter_left"], -38.0, 0.72),
        ("profile", ["profile_right", "profile_left"], -90.0, 0.72),
        ("back", ["back"], 180.0, 0.72),
    ]
    for vname, kinds, fallback_yaw, dist in head_views:
        matched_kind = next((k for k in kinds if k in cameras_by_kind), None)
        matched_cam = cameras_by_kind[matched_kind] if matched_kind is not None else None
        if matched_cam is not None:
            _apply_opencv_camera(cam_obj, matched_cam, res)
            calibrated_flags[vname] = True
            matched_view_names[vname] = camera_names_by_kind[matched_kind]
        else:
            scene.render.resolution_x = res
            scene.render.resolution_y = res
            cam_data.lens = 85.0
            cam_data.shift_x = 0.0
            cam_data.shift_y = 0.0
            ang = math.radians(fallback_yaw)
            cam_obj.location = head_c + Vector((math.sin(ang) * dist, -math.cos(ang) * dist, 0.0))
            cam_obj.rotation_euler = (head_c - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
            calibrated_flags[vname] = False
        renders[vname] = _render_to(str(out_dir / f"eval_{vname}.png"))

    # 2. Close-up eyes & part view + full-body front & profile torso check views
    extra_views = [
        ("crop_eyes_part", head_c + Vector((0.0, 0.0, 0.035)), -10.0, 0.44, 110.0),
        ("body_front", body_c, 0.0, 4.2, 85.0),
        ("body_profile", body_c, -90.0, 4.2, 85.0),
    ]
    for vname, tgt, yaw_deg, dist, lens in extra_views:
        scene.render.resolution_x = res
        scene.render.resolution_y = res
        cam_data.lens = lens
        cam_data.shift_x = 0.0
        cam_data.shift_y = 0.0
        ang = math.radians(yaw_deg)
        cam_obj.location = tgt + Vector((math.sin(ang) * dist, -math.cos(ang) * dist, 0.0))
        cam_obj.rotation_euler = (tgt - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
        renders[vname] = _render_to(str(out_dir / f"eval_{vname}.png"))

    # 3. Pure front screen-space normal map on body skin (using exact front calibrated camera if present!)
    n_mat = _make_normal_override_material()
    orig_mats = list(body.data.materials)
    body.data.materials.clear()
    body.data.materials.append(n_mat)
    # W-114: Hide ALL non-body meshes (hair, eyelashes, brows, eyes, teeth) so only pure body skin normals render!
    hidden = []
    for o in bpy.data.objects:
        if o.type == "MESH" and o is not body and not o.hide_render:
            o.hide_render = True
            hidden.append(o)

    if "front" in cameras_by_kind:
        _apply_opencv_camera(cam_obj, cameras_by_kind["front"], res)
    else:
        scene.render.resolution_x = res
        scene.render.resolution_y = res
        cam_data.lens = 85.0
        cam_data.shift_x = 0.0
        cam_data.shift_y = 0.0
        cam_obj.location = head_c + Vector((0.0, -0.72, 0.0))
        cam_obj.rotation_euler = (head_c - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.view_settings.view_transform = "Raw"
    renders["front_normal"] = _render_to(str(out_dir / "eval_front_normal.png"))

    body.data.materials.clear()
    for m in orig_mats:
        body.data.materials.append(m)
    for o in hidden:
        o.hide_render = False

    out_path.write_text(
        json.dumps(
            {"renders": renders, "calibrated": calibrated_flags, "view_names": matched_view_names},
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

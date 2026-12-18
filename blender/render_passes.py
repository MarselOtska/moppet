"""Headless Blender 5.3 companion script for aligned multi-pass rendering (beauty, normal, depth16, material_id).

Invoked via `moppet.core.blender_runner.run_blender_script("render_passes.py", cfg, out_dir)`
with `-- <in_config.json> <out_payload.json>`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

_MATERIAL_ID_PALETTE = (
    (0.90, 0.33, 0.33, 1.0),
    (0.29, 0.76, 0.45, 1.0),
    (0.29, 0.53, 0.92, 1.0),
    (0.92, 0.75, 0.25, 1.0),
    (0.76, 0.37, 0.88, 1.0),
    (0.25, 0.80, 0.82, 1.0),
    (0.94, 0.53, 0.24, 1.0),
    (0.59, 0.84, 0.27, 1.0),
)


def _parse_args() -> tuple[Path, Path]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0]), Path(argv[1])


def _load_asset(asset_path: Path) -> None:
    ext = asset_path.suffix.lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(asset_path))
    elif ext in (".glb", ".gltf"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(asset_path))
    else:
        raise ValueError(f"Unsupported asset format for render_passes.py: {asset_path}")


def _setup_studio_lights(center: Vector) -> None:
    for obj in list(bpy.data.objects):
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj, do_unlink=True)

    world = bpy.context.scene.world or bpy.data.worlds.new("PassStudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
        bg.inputs["Strength"].default_value = 0.35

    for lname, off, energy, size in (
        ("Key", Vector((0.55, -0.85, 0.40)), 24.0, 0.70),
        ("Fill", Vector((-0.70, -0.65, 0.15)), 10.0, 0.90),
        ("Rim", Vector((0.05, 0.75, 0.50)), 14.0, 0.55),
    ):
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = energy
        ld.size = size
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.scene.collection.objects.link(lo)
        lo.location = center + off
        lo.rotation_euler = (center - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()


def _apply_opencv_camera(cam_obj: bpy.types.Object, cam_dict: dict, res_wh: tuple[int, int]) -> None:
    K = np.asarray(cam_dict["K"], dtype=np.float64).reshape(3, 3)
    R_w2c = np.asarray(cam_dict["R"], dtype=np.float64).reshape(3, 3)
    t_w2c = np.asarray(cam_dict["t"], dtype=np.float64).ravel()[:3]
    iw = float(cam_dict.get("width", res_wh[0]))
    ih = float(cam_dict.get("height", res_wh[1]))

    R_cv_c2w = R_w2c.T
    t_c2w = -R_cv_c2w @ t_w2c
    R_bl_c2w = R_cv_c2w @ np.diag([1.0, -1.0, -1.0])

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = R_bl_c2w
    mat[:3, 3] = t_c2w
    cam_obj.matrix_world = Matrix(mat.tolist())

    cd = cam_obj.data
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.lens = float(K[0, 0] * cd.sensor_width / max(iw, 1.0))
    cd.shift_x = float((iw * 0.5 - K[0, 2]) / max(iw, 1.0))
    cd.shift_y = float((K[1, 2] - ih * 0.5) / max(iw, 1.0))

    scene = bpy.context.scene
    scene.render.resolution_x = int(res_wh[0])
    scene.render.resolution_y = int(res_wh[1])


def _make_normal_override_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("CB_PassNormal")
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
    mul.inputs[1].default_value = (0.5, 0.5, 0.5)
    add = nt.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.inputs[1].default_value = (0.5, 0.5, 0.5)
    nt.links.new(geo.outputs["Normal"], vtx.inputs["Vector"])
    nt.links.new(vtx.outputs["Vector"], mul.inputs[0])
    nt.links.new(mul.outputs["Vector"], add.inputs[0])
    nt.links.new(add.outputs["Vector"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out_n.inputs["Surface"])
    return mat


def _make_depth_override_mat(z_near: float, z_far: float) -> bpy.types.Material:
    mat = bpy.data.materials.new("CB_PassDepth")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    cam_data = nt.nodes.new("ShaderNodeCameraData")
    map_r = nt.nodes.new("ShaderNodeMapRange")
    map_r.clamp = True
    map_r.inputs["From Min"].default_value = float(z_near)
    map_r.inputs["From Max"].default_value = float(max(z_far, z_near + 0.05))
    map_r.inputs["To Min"].default_value = 1.0
    map_r.inputs["To Max"].default_value = 0.125
    nt.links.new(cam_data.outputs["View Z Depth"], map_r.inputs["Value"])
    nt.links.new(map_r.outputs["Result"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out_n.inputs["Surface"])
    return mat


def _make_flat_color_mat(name: str, rgba: tuple[float, float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = rgba
    nt.links.new(emit.outputs["Emission"], out_n.inputs["Surface"])
    return mat


def _render_file(out_file: Path, *, color_mode: str = "RGBA", color_depth: str = "8") -> str:
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = color_mode
    scene.render.image_settings.color_depth = color_depth
    if out_file.exists():
        out_file.unlink()
    scene.render.filepath = str(out_file)
    bpy.ops.render.render(write_still=True)
    return str(out_file)


def main() -> None:
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    asset_path = Path(cfg["asset_path"]).resolve()
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_wh = (int(cfg.get("resolution", [512, 512])[0]), int(cfg.get("resolution", [512, 512])[1]))
    req_passes = [str(p).lower() for p in cfg.get("passes", ["beauty", "normal", "depth16", "material_id"])]

    _load_asset(asset_path)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    all_pts = [o.matrix_world @ v.co for o in meshes for v in o.data.vertices]
    if all_pts:
        arr = np.array([[p.x, p.y, p.z] for p in all_pts], dtype=np.float64)
        center = Vector(arr.mean(axis=0).tolist())
        radius = float(np.linalg.norm(arr.max(axis=0) - arr.min(axis=0))) * 0.5
    else:
        center = Vector((0.0, 0.0, 1.0))
        radius = 1.0

    _setup_studio_lights(center)

    scene = bpy.context.scene
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    req_engine = str(cfg.get("engine", "EEVEE")).upper()
    if req_engine == "CYCLES" and "CYCLES" in engines:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 24
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    scene.render.film_transparent = True

    cam_data = bpy.data.cameras.new("PassCamera")
    cam_obj = bpy.data.objects.new("PassCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Snapshot original mesh material assignments
    orig_mats: dict[str, list] = {o.name: list(o.data.materials) for o in meshes}
    normal_mat = _make_normal_override_mat()

    # Build unique flat ID override materials
    unique_mat_names = sorted({m.name for o in meshes for m in o.data.materials if m is not None})
    id_mats = {
        mname: _make_flat_color_mat(f"CB_ID_{idx}", _MATERIAL_ID_PALETTE[idx % len(_MATERIAL_ID_PALETTE)])
        for idx, mname in enumerate(unique_mat_names)
    }
    fallback_id_mat = _make_flat_color_mat("CB_ID_Default", _MATERIAL_ID_PALETTE[0])

    payload = {"backend": f"blender_{scene.render.engine}", "resolution": list(res_wh), "views": {}}

    for view_name, cam_dict in cfg.get("cameras", {}).items():
        vdir = out_dir / view_name
        vdir.mkdir(parents=True, exist_ok=True)
        _apply_opencv_camera(cam_obj, cam_dict, res_wh)
        view_out = {"passes": {}}

        if "beauty" in req_passes:
            scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Standard"
            for o in meshes:
                o.data.materials.clear()
                for m in orig_mats[o.name]:
                    o.data.materials.append(m)
            view_out["passes"]["beauty"] = _render_file(vdir / "beauty.png", color_mode="RGBA", color_depth="8")

        # Raw/Standard view transform for data passes (normal, depth16, material_id)
        scene.view_settings.view_transform = "Standard"
        if "normal" in req_passes:
            for o in meshes:
                o.data.materials.clear()
                o.data.materials.append(normal_mat)
            view_out["passes"]["normal"] = _render_file(vdir / "normal.png", color_mode="RGB", color_depth="8")

        if "depth16" in req_passes:
            dist = max((cam_obj.location - center).length, 0.2)
            depth_mat = _make_depth_override_mat(max(0.05, dist - radius * 1.2), dist + radius * 1.2)
            for o in meshes:
                o.data.materials.clear()
                o.data.materials.append(depth_mat)
            view_out["passes"]["depth16"] = _render_file(vdir / "depth16.png", color_mode="BW", color_depth="16")

        if "material_id" in req_passes:
            for o in meshes:
                o.data.materials.clear()
                if orig_mats[o.name]:
                    for m in orig_mats[o.name]:
                        o.data.materials.append(id_mats.get(m.name, fallback_id_mat) if m else fallback_id_mat)
                else:
                    o.data.materials.append(fallback_id_mat)
            view_out["passes"]["material_id"] = _render_file(vdir / "material_id.png", color_mode="RGB", color_depth="8")

        payload["views"][view_name] = view_out

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

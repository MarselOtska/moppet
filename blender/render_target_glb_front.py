"""Render a Pixal3D/TRELLIS.2 head GLB from a clean front camera for MediaPipe 478 landmark alignment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def _parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0]), Path(argv[1])


def main():
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    res = int(cfg.get("resolution", 768))

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    bpy.ops.import_scene.gltf(filepath=cfg["glb_path"])
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    all_pts = np.vstack([
        np.array([o.matrix_world @ v.co for v in o.data.vertices], dtype=np.float64)
        for o in meshes
    ])
    c = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
    span = float(np.max(all_pts.max(axis=0) - all_pts.min(axis=0)))
    center = Vector(c.tolist())

    scene = bpy.context.scene
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    if Path(cfg["out_image"]).exists():
        Path(cfg["out_image"]).unlink()
    scene.render.filepath = cfg["out_image"]

    world = scene.world or bpy.data.worlds.new("W")
    scene.world = world
    world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Color"].default_value = (0.35, 0.35, 0.35, 1.0)
        bg.inputs["Strength"].default_value = 0.8

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 85.0
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    dist = max(span * 2.4, 0.6)
    cam_obj.location = center + Vector((0.0, -dist, 0.0))
    cam_obj.rotation_euler = (center - cam_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    ld = bpy.data.lights.new("Key", type="AREA")
    ld.energy = 35.0
    ld.size = 1.0
    lo = bpy.data.objects.new("Key", ld)
    bpy.context.collection.objects.link(lo)
    lo.location = center + Vector((0.4 * dist, -dist, 0.3 * dist))
    lo.rotation_euler = (center - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()

    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)

    fx = (cam_data.lens / cam_data.sensor_width) * res
    K = [[fx, 0.0, res * 0.5], [0.0, fx, res * 0.5], [0.0, 0.0, 1.0]]
    M_c2w = np.array(cam_obj.matrix_world, dtype=np.float64)
    flip = np.diag([1.0, -1.0, -1.0])
    R_w2c = (M_c2w[:3, :3] @ flip).T
    t_w2c = -R_w2c @ M_c2w[:3, 3]

    out_path.write_text(
        json.dumps({"K": K, "R_world_to_cam": R_w2c.tolist(), "t_world_to_cam": t_w2c.tolist()}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

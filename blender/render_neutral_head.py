"""Render neutral base head from a calibrated front perspective camera & emit OpenCV K, R, t."""

from __future__ import annotations

import json
import math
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
    bpy.ops.wm.open_mainfile(filepath=cfg["blend_path"])

    body = next(o for o in bpy.data.objects if o.type == "MESH" and "_body" in o.name.lower())
    co = np.array([body.matrix_world @ v.co for v in body.data.vertices], dtype=np.float64)
    z_max = float(co[:, 2].max())
    head_center = Vector((0.0, float(co[co[:, 2] > z_max - 0.24, 1].mean()), z_max - 0.125))

    res = int(cfg.get("resolution", 1024))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys() else "BLENDER_EEVEE"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = cfg["out_image"]

    # Clean 3-point soft portrait lighting
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o, do_unlink=True)

    cam_data = bpy.data.cameras.new("FrontCam")
    cam_data.lens = 85.0
    cam_data.sensor_width = 36.0
    cam_obj = bpy.data.objects.new("FrontCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_pos = head_center + Vector((0.0, -0.78, 0.0))
    cam_obj.location = cam_pos
    direction = (head_center - cam_pos).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    for lname, loc, energy in (
        ("Key", head_center + Vector((0.45, -0.85, 0.35)), 45.0),
        ("Fill", head_center + Vector((-0.55, -0.75, 0.10)), 22.0),
        ("Rim", head_center + Vector((0.0, 0.65, 0.45)), 18.0),
    ):
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = energy
        ld.size = 0.6
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (head_center - loc).normalized().to_track_quat("-Z", "Y").to_euler()

    bpy.context.view_layer.update()
    bpy.ops.render.render(write_still=True)

    # Compute exact OpenCV K, R_world_to_cam, t_world_to_cam
    fx = (cam_data.lens / cam_data.sensor_width) * res
    fy = fx
    cx = res * 0.5
    cy = res * 0.5
    K = [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]

    # Blender camera looks along -Z with +Y up; OpenCV looks along +Z with -Y up
    M_c2w = np.array(cam_obj.matrix_world, dtype=np.float64)
    R_bl_c2w = M_c2w[:3, :3]
    t_bl_c2w = M_c2w[:3, 3]
    flip = np.diag([1.0, -1.0, -1.0])
    R_cv_c2w = R_bl_c2w @ flip
    R_w2c = R_cv_c2w.T
    t_w2c = -R_w2c @ t_bl_c2w

    out_path.write_text(
        json.dumps(
            {
                "K": K,
                "R_world_to_cam": R_w2c.tolist(),
                "t_world_to_cam": t_w2c.tolist(),
                "image_path": cfg["out_image"],
                "resolution": res,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

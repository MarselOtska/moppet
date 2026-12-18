"""Fast Cycles CUDA 3-view G14 evaluator (neutral_front, hard_side, backlight) — zero OptiX cache stall."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def _read_args() -> tuple[dict, str | None]:
    argv = sys.argv
    if "--" in argv:
        idx = argv.index("--") + 1
        cfg = json.loads(Path(argv[idx]).read_text(encoding="utf-8"))
        out_j = argv[idx + 1] if idx + 1 < len(argv) else None
        return cfg, out_j
    raise RuntimeError("Pass config JSON after --")


def main() -> None:
    cfg, out_json = _read_args()
    blend_path = Path(cfg["blend_path"]).resolve()
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = int(cfg.get("res", 512))
    samples = int(cfg.get("samples", 20))

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type == "CUDA"]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == "CUDA"
            scene.cycles.device = "GPU"
        else:
            scene.cycles.device = "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - None"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0

    # Remove existing lights & cameras
    for o in list(bpy.data.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)

    # Compute head center from eye_iris objects or body top
    eye_cs = []
    body = None
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        nl = o.name.lower()
        if "_body" in nl:
            body = o
        elif "iris" in nl and "occ" not in nl:
            bb = [o.matrix_world @ Vector(c) for c in o.bound_box]
            eye_cs.append(sum(bb, Vector((0, 0, 0))) / 8.0)
    if len(eye_cs) >= 2:
        mid = sum(eye_cs, Vector((0, 0, 0))) / len(eye_cs)
        hc = Vector((mid.x, mid.y + 0.03, mid.z - 0.015))
    elif body is not None:
        bb = [body.matrix_world @ Vector(c) for c in body.bound_box]
        zmax = max(v.z for v in bb)
        hc = Vector((0.0, 0.0, zmax - 0.12))
    else:
        hc = Vector((0.0, 0.0, 1.62))

    cam_d = bpy.data.cameras.new("G14Cam")
    cam_d.lens = 85.0
    cam_o = bpy.data.objects.new("G14Cam", cam_d)
    scene.collection.objects.link(cam_o)
    cam_o.location = hc + Vector((0.0, -0.78, 0.0))
    cam_o.rotation_euler = (hc - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_o

    world = scene.world or bpy.data.worlds.new("G14World")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")

    def add_area(name: str, off: tuple[float, float, float], energy: float, size: float, col=(1.0, 0.98, 0.96)):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = col
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = hc + Vector(off)
        lo.rotation_euler = (hc - lo.location).to_track_quat("-Z", "Y").to_euler()
        return lo

    outputs = {}
    # 1. Neutral front (matched to canonical G00 studio diffuse exposure)
    if bg:
        bg.inputs["Color"].default_value = (0.18, 0.185, 0.195, 1.0)
        bg.inputs["Strength"].default_value = 0.45
    ls = [
        add_area("Key", (0.75, -1.15, 0.55), 24.0, 0.9),
        add_area("Fill", (-0.95, -1.05, 0.20), 14.0, 1.1, (0.95, 0.97, 1.0)),
        add_area("Rim", (0.0, 0.95, 0.70), 14.0, 0.8),
    ]
    p_front = out_dir / "angle_front.png"
    scene.render.filepath = str(p_front)
    bpy.ops.render.render(write_still=True)
    outputs["angle_front"] = str(p_front)
    for l in ls:
        bpy.data.objects.remove(l, do_unlink=True)

    # 2. Hard side (relighting test)
    if bg:
        bg.inputs["Color"].default_value = (0.03, 0.032, 0.038, 1.0)
        bg.inputs["Strength"].default_value = 0.20
    ls = [add_area("HardKey", (1.35, -0.25, 0.25), 115.0, 0.18, (1.0, 0.95, 0.88))]
    p_side = out_dir / "light_hard_side.png"
    scene.render.filepath = str(p_side)
    bpy.ops.render.render(write_still=True)
    outputs["light_hard_side"] = str(p_side)
    for l in ls:
        bpy.data.objects.remove(l, do_unlink=True)

    # 3. Backlight (ear SSS test)
    ls = [
        add_area("BackL", (0.55, 0.95, 0.15), 130.0, 0.35, (1.0, 0.92, 0.82)),
        add_area("BackR", (-0.55, 0.95, 0.15), 130.0, 0.35, (1.0, 0.92, 0.82)),
        add_area("SoftFront", (0.0, -1.25, 0.15), 12.0, 1.0, (0.92, 0.95, 1.0)),
    ]
    p_back = out_dir / "light_backlight.png"
    scene.render.filepath = str(p_back)
    bpy.ops.render.render(write_still=True)
    outputs["light_backlight"] = str(p_back)

    if out_json:
        Path(out_json).write_text(json.dumps({"outputs": outputs}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

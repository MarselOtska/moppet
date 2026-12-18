"""Turntable render of a character glb: N frames around the vertical axis, full body + a head close-up strip, Eevee, studio lights.
Usage: blender -b --factory-startup --python blender/render_turntable.py -- cfg.json res.json   (cfg: glb, out_dir, frames=24, res=512)"""
import sys, json, math
from pathlib import Path
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.load(open(argv[0])); res_path = argv[1] if len(argv) > 1 else None
out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
N = int(cfg.get("frames", 24)); RES = int(cfg.get("res", 512))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(cfg["glb"]))
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
body = max(meshes, key=lambda o: len(o.data.vertices))       # the body mesh defines the framing (loose helper geometry must not change it)
pts = [body.matrix_world @ Vector(c) for c in body.bound_box]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))); hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
sc = bpy.context.scene
engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
for vt in ("AgX", "Filmic", "Standard"):
    try:
        sc.view_settings.view_transform = vt
        break
    except Exception:
        pass
sc.render.resolution_x = RES; sc.render.resolution_y = RES; sc.render.film_transparent = False
world = bpy.data.worlds.new("W"); sc.world = world; world.use_nodes = True
bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND"); bg.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1); bg.inputs["Strength"].default_value = 0.32
cx, cy = (lo.x + hi.x) / 2, (lo.y + hi.y) / 2; H = hi.z - lo.z
rig = bpy.data.objects.new("rig", None); bpy.context.collection.objects.link(rig); rig.location = (cx, cy, 0)           # everything (camera, lights) parented to a turntable pivot
def light(name, loc, energy, size):
    ld = bpy.data.lights.new(name, "AREA"); ld.energy = energy; ld.size = size; lo_ = bpy.data.objects.new(name, ld); bpy.context.collection.objects.link(lo_)
    lo_.parent = rig; lo_.location = loc; lo_.rotation_euler = (Vector((0, 0, H * 0.55)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
light("Key", (1.6, -2.2, H * 0.8), 115, 1.5); light("Fill", (-1.9, -1.8, H * 0.5), 42, 1.8); light("Rim", (0.0, 2.4, H * 0.9), 65, 1.3)
cam_d = bpy.data.cameras.new("cam"); cam_d.lens = 50; cam_d.sensor_width = 36; cam = bpy.data.objects.new("cam", cam_d); bpy.context.collection.objects.link(cam); sc.camera = cam
cam.parent = rig
def frame(dist, z):
    cam.location = (0, -dist, z); cam.rotation_euler = (Vector((0, 0, z)) - Vector((0, -dist, z)) + Vector((0, 0, 0))).to_track_quat("-Z", "Y").to_euler()
    # camera looks along +Y in the pivot frame
written = []
for part, (dist, z) in (("body", (H * 1.55, H * 0.5)), ("head", (0.9, hi.z - 0.10))):
    frame(dist, z)
    for i in range(N):
        rig.rotation_euler = (0, 0, 2 * math.pi * i / N)
        sc.render.filepath = str(out_dir / f"turntable_{part}_{i:03d}.png"); bpy.ops.render.render(write_still=True); written.append(sc.render.filepath)
if res_path: json.dump({"ok": True, "frames": written}, open(res_path, "w"))
print("render_turntable: done", len(written))

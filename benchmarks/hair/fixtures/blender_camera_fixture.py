"""Blender side of the camera fixture: render small emissive spheres through the project's own camera setup.

Run by tests/unit/test_hairbench_blender_camera.py:
    blender -b --factory-startup --python blender_camera_fixture.py -- <in.json> <out.png>
The camera is configured by ``apply_opencv_camera`` from blender/render_studio_bald.py, the function every
Blender render of the hair pipeline uses, so the test measures the real mapping.
"""

import importlib.util
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(open(argv[0], encoding="utf-8").read())
out_png = argv[1]

spec = importlib.util.spec_from_file_location("studio_bald", cfg["studio_bald_script"])
studio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(studio)

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
sc = bpy.context.scene

mat = bpy.data.materials.new("Emit")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
em.inputs["Strength"].default_value = 1.0
nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

for p in cfg["points"]:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=cfg["radius"], location=tuple(p))
    bpy.context.object.data.materials.append(mat)

world = bpy.data.worlds.new("Black")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
sc.world = world

cam_data = bpy.data.cameras.new("FixtureCam")
cam = bpy.data.objects.new("FixtureCam", cam_data)
sc.collection.objects.link(cam)
sc.camera = cam
studio.apply_opencv_camera(cam, cfg["camera"], int(cfg["camera"]["width"]))

sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 64
sc.cycles.use_denoising = False
sc.cycles.max_bounces = 0
sc.view_settings.view_transform = "Raw"
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "BW"
sc.render.filepath = out_png
bpy.ops.render.render(write_still=True)
print("FIXTURE_RENDERED", sc.render.resolution_x, sc.render.resolution_y, flush=True)

"""Blender side of the strand-coverage oracle: unlit coverage of explicit strands through Cycles curves.

    blender -b --factory-startup --python blender_strand_coverage_fixture.py -- <in.json> <out.png>

Strands are built by ``create_curves_hair_object`` from blender/render_studio_hair_cycles.py and the camera by
``apply_opencv_camera`` from blender/render_studio_bald.py: the functions the hair pipeline itself uses. The
material is pure white emission on a black world with the Raw view transform, so a pixel's value is the
fraction of it covered by hair. Curve settings (thick curves, 3 subdivisions) match the production script.
"""

import importlib.util
import json
import sys
from pathlib import Path

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(open(argv[0], encoding="utf-8").read())
out_png = argv[1]

sys.path.insert(0, str(Path(cfg["hair_cycles_script"]).parent))
spec = importlib.util.spec_from_file_location("hair_cycles", cfg["hair_cycles_script"])
hair_cycles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hair_cycles)

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
sc = bpy.context.scene

strands = np.load(cfg["strands_npy"]).astype(np.float32)
obj = hair_cycles.create_curves_hair_object("OracleHair", strands, root_radius_m=cfg["root_radius_m"], tip_radius_m=cfg["tip_radius_m"])
mat = bpy.data.materials.new("Emit")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
em.inputs["Strength"].default_value = 1.0
nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
obj.data.materials.append(mat)

world = bpy.data.worlds.new("Black")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
sc.world = world

cam_data = bpy.data.cameras.new("OracleCam")
cam = bpy.data.objects.new("OracleCam", cam_data)
sc.collection.objects.link(cam)
sc.camera = cam
hair_cycles.apply_opencv_camera(cam, cfg["camera"], int(cfg["camera"]["width"]))

sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = int(cfg.get("samples", 256))
sc.cycles.use_denoising = False
sc.cycles.max_bounces = 0
sc.cycles_curves.shape = "THICK"
sc.cycles_curves.subdivisions = 3
sc.view_settings.view_transform = "Raw"
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "BW"
sc.render.image_settings.color_depth = "16"
sc.render.filepath = out_png
bpy.ops.render.render(write_still=True)
print("ORACLE_RENDERED", sc.render.resolution_x, sc.render.resolution_y, flush=True)

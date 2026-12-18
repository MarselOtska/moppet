# SPDX-License-Identifier: MIT
"""Run inside Blender on a saved pre-render .blend file, without saving the scene."""

import json
import sys
from pathlib import Path

import bpy

scene = bpy.context.scene
keys = (
    "samples",
    "max_bounces",
    "diffuse_bounces",
    "glossy_bounces",
    "transmission_bounces",
    "transparent_max_bounces",
    "sample_clamp_indirect",
    "use_denoising",
    "seed",
)
settings = {k: getattr(scene.cycles, k) for k in keys}
settings.update(
    curve_shape=scene.cycles_curves.shape,
    curve_subdivisions=scene.cycles_curves.subdivisions,
    exposure=scene.view_settings.exposure,
    view_transform=scene.view_settings.view_transform,
    scene=bpy.data.filepath,
    blender=bpy.app.version_string,
)
path = Path(sys.argv[sys.argv.index("--") + 1])
with path.open("x", encoding="utf-8") as stream:
    json.dump(settings, stream, indent=2)

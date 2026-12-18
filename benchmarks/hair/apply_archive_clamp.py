# SPDX-License-Identifier: MIT
"""Blender bootstrap for the goal 00 historical-settings control."""

import json
import sys
from pathlib import Path

import bpy
from bpy.app.handlers import persistent

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_bytes())


@persistent
def set_clamp(scene, *_):
    scene.cycles.sample_clamp_indirect = cfg["archive_sample_clamp_indirect"]


bpy.app.handlers.render_pre.append(set_clamp)

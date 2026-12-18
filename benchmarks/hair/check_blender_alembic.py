# SPDX-License-Identifier: MIT
"""Time an actual Blender Alembic readback of a development groom."""

import json
import sys
import time
from pathlib import Path

import bpy

source, output = map(Path, sys.argv[sys.argv.index("--") + 1 :])
bpy.ops.wm.read_factory_settings(use_empty=True)
start = time.perf_counter()
status = bpy.ops.wm.alembic_import(
    filepath=str(source.resolve()), as_background_job=False
)
elapsed = time.perf_counter() - start
if "FINISHED" not in status:
    raise RuntimeError(str(status))
groups = {
    obj.name: {"curves": len(obj.data.curves), "points": len(obj.data.points)}
    for obj in bpy.context.scene.objects
    if obj.type == "CURVES"
}
with output.open("x", encoding="utf-8") as f:
    json.dump(
        {
            "reader": bpy.app.version_string,
            "source": str(source),
            "groups": groups,
            "elapsed_s": elapsed,
        },
        f,
        indent=2,
    )
if sorted(v["curves"] for v in groups.values()) != [2048, 125000]:
    raise ValueError(f"Unexpected group counts: {groups}")

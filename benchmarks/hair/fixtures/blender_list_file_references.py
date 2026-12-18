"""Blender script: list every external file the opened .blend refers to. Usage: blender -b file.blend --python this -- out.json"""

import json
import sys

import bpy

out_path = sys.argv[sys.argv.index("--") + 1]
rows = []
for kind in ("images", "libraries", "movieclips", "sounds", "fonts", "cache_files", "volumes", "texts"):
    for block in getattr(bpy.data, kind, []):
        filepath = getattr(block, "filepath", "") or ""
        if not filepath or filepath == "<builtin>":
            continue
        rows.append({
            "kind": kind,
            "name": block.name,
            "filepath": filepath,
            "abspath": bpy.path.abspath(filepath, library=getattr(block, "library", None)),
            "packed": bool(getattr(block, "packed_file", None)),
        })
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=1)

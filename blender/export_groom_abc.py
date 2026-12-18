"""Export 3D hair strand curves as an Unreal Engine 5.9-compatible Ogawa Alembic (.abc) Groom via Blender."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy
import numpy as np


def _parse_args() -> tuple[Path, Path]:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    return Path(argv[0]), Path(argv[1])


def main() -> None:
    cfg_path, out_path = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    npz_data = np.load(cfg["strands_npz"])
    points = np.asarray(npz_data["points"], dtype=np.float32)  # (P, 3) Z-up meters
    counts = np.asarray(npz_data["counts"], dtype=np.int32)    # (N,)

    prim_name = str(cfg.get("prim_name", "MoppetHairGroom"))
    root_radius_m = float(cfg.get("root_radius_m", 0.00009))
    tip_radius_m = float(cfg.get("tip_radius_m", 0.00002))
    scale = float(cfg.get("global_scale", 100.0))  # 100.0 = meters -> Unreal centimeters

    curve_data = bpy.data.curves.new(prim_name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.0

    offset = 0
    exported = 0
    for c_len in counts.tolist():
        c_len = int(c_len)
        if c_len < 2 or offset + c_len > len(points):
            offset += max(c_len, 0)
            continue
        seg = points[offset : offset + c_len]
        offset += c_len
        sp = curve_data.splines.new("POLY")
        sp.points.add(c_len - 1)
        for i in range(c_len):
            t = i / float(max(c_len - 1, 1))
            rad = root_radius_m * (1.0 - t) + tip_radius_m * t
            sp.points[i].co = (float(seg[i, 0]), float(seg[i, 1]), float(seg[i, 2]), 1.0)
            sp.points[i].radius = float(rad)
        exported += 1

    obj = bpy.data.objects.new(prim_name, curve_data)
    bpy.context.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    out_abc = Path(cfg["out_abc"]).resolve()
    out_abc.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.alembic_export(
        filepath=str(out_abc),
        selected=True,
        start=1,
        end=1,
        curves_as_mesh=False,
        export_hair=True,
        export_custom_properties=True,
        global_scale=scale,
        as_background_job=False,
    )

    out_path.write_text(
        json.dumps(
            {
                "out_abc": str(out_abc),
                "exists": out_abc.exists(),
                "size_bytes": out_abc.stat().st_size if out_abc.exists() else 0,
                "strands_exported": exported,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

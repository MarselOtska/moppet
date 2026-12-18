"""R00 Blender geometry & material-slot audit for Vitruvian char.blend and Rex skin_baked.blend."""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import bpy
import numpy as np


def _connected_components_by_poly(me: bpy.types.Mesh, poly_mask: np.ndarray) -> list[dict]:
    """Find connected polygon components within `poly_mask` and report bounding boxes & centroids."""
    keep_idx = np.flatnonzero(poly_mask)
    if len(keep_idx) == 0:
        return []
    keep_set = set(int(i) for i in keep_idx)
    vert_to_polys: dict[int, list[int]] = {}
    for pi in keep_idx:
        for vi in me.polygons[int(pi)].vertices:
            vert_to_polys.setdefault(int(vi), []).append(int(pi))
    visited: set[int] = set()
    comps = []
    V = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
    for start in keep_idx:
        s = int(start)
        if s in visited:
            continue
        q = deque([s])
        visited.add(s)
        comp_polys = []
        comp_verts = set()
        while q:
            cur = q.popleft()
            comp_polys.append(cur)
            for vi in me.polygons[cur].vertices:
                iv = int(vi)
                comp_verts.add(iv)
                for nb in vert_to_polys.get(iv, ()):
                    if nb not in visited and nb in keep_set:
                        visited.add(nb)
                        q.append(nb)
        pts = V[sorted(comp_verts)]
        comps.append({
            "polys": len(comp_polys),
            "verts": len(comp_verts),
            "bbox_min": np.round(pts.min(0), 5).tolist(),
            "bbox_max": np.round(pts.max(0), 5).tolist(),
            "centroid": np.round(pts.mean(0), 5).tolist(),
        })
    comps.sort(key=lambda c: -c["polys"])
    return comps


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out_path = Path(argv[1])

    report = {}

    # 1. Inspect Vitruvian char.blend material slots & mouth/tearline components
    bpy.ops.wm.open_mainfile(filepath=cfg["vitruvian_blend"])
    src = bpy.data.objects.get("cm_vitruvian")
    me = src.data
    pmats = np.array([p.material_index for p in me.polygons], dtype=np.int64)
    slots = []
    for idx, slot in enumerate(src.material_slots):
        m_mask = pmats == idx
        slots.append({
            "slot": idx,
            "name": slot.material.name if slot.material else None,
            "polys": int(m_mask.sum()),
            "components": _connected_components_by_poly(me, m_mask) if idx in (1, 3, 6, 7, 8) else [],
        })
    report["vitruvian_slots"] = slots

    # 2. Inspect Rex skin_baked.blend meshes, eye sub-meshes, mouth, lashes, brows
    bpy.ops.wm.open_mainfile(filepath=cfg["rex_blend"])
    rex_objs = []
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        V = np.array([v.co[:] for v in o.data.vertices], dtype=np.float64)
        uv_range = None
        if o.data.uv_layers:
            uvs = np.array([d.uv[:] for d in o.data.uv_layers.active.data], dtype=np.float64)
            if len(uvs):
                uv_range = [np.round(uvs.min(0), 4).tolist(), np.round(uvs.max(0), 4).tolist()]
        rex_objs.append({
            "name": o.name,
            "verts": len(V),
            "polys": len(o.data.polygons),
            "bbox_min": np.round(V.min(0), 5).tolist() if len(V) else None,
            "bbox_max": np.round(V.max(0), 5).tolist() if len(V) else None,
            "uv_range": uv_range,
            "mats": [s.material.name if s.material else None for s in o.material_slots],
            "shape_keys": len(o.data.shape_keys.key_blocks) - 1 if o.data.shape_keys else 0,
        })
    report["rex_objects"] = rex_objs
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

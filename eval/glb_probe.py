"""Describe a GLB as JSON, and compare two GLBs.

    python eval/glb_probe.py <a.glb>                 describe one file
    python eval/glb_probe.py <before.glb> <after.glb>  describe both and list what changed
    python eval/glb_probe.py <before.glb> <after.glb> --fail-on-loss
                                                     exit 1 when the second file lost triangles,
                                                     morph targets, bones, material extras or images

Standard library only. It reads the JSON chunk and the image headers; it does not decode geometry.
The bounding box comes from the POSITION accessors' min and max, in mesh-local coordinates. glTF is
Y up, so the lowest point of a Z-up asset is the minimum of glTF Y. Mesh nodes that carry their own
transform are listed, because the bounding box ignores them.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

_JSON, _BIN = 0x4E4F534A, 0x004E4942


def _read(path: Path) -> tuple[dict, bytes, bytes]:
    raw = path.read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError(f"{path} is not a binary glTF file")
    off, doc, blob = 12, None, b""
    while off + 8 <= len(raw):
        length, kind = struct.unpack_from("<II", raw, off)
        off += 8
        chunk = raw[off:off + length]
        off += length
        if kind == _JSON:
            doc = json.loads(chunk.decode("utf-8"))
        elif kind == _BIN:
            blob = chunk
    if doc is None:
        raise ValueError(f"{path} has no JSON chunk")
    return doc, blob, raw


def _image_info(data: bytes) -> tuple[str, int, int]:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack_from(">II", data, 16)
        return "png", width, height
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                height, width = struct.unpack_from(">HH", data, i + 5)
                return "jpeg", width, height
            i += 2 + struct.unpack_from(">H", data, i + 2)[0]
        return "jpeg", 0, 0
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp", 0, 0
    if data[:12] == b"\xabKTX 20\xbb\r\n\x1a\n":
        width, height = struct.unpack_from("<II", data, 20)
        return "ktx2", width, height
    return "unknown", 0, 0


def probe(path: str | Path) -> dict:
    path = Path(path)
    doc, blob, raw = _read(path)
    accessors = doc.get("accessors", [])
    views = doc.get("bufferViews", [])

    meshes, lo, hi = [], [float("inf")] * 3, [float("-inf")] * 3
    for mesh in doc.get("meshes", []):
        triangles = vertices = targets = 0
        z_lo, z_hi = float("inf"), float("-inf")
        for prim in mesh.get("primitives", []):
            pos = prim.get("attributes", {}).get("POSITION")
            if pos is not None:
                acc = accessors[pos]
                vertices += acc["count"]
                if "min" in acc and "max" in acc:
                    lo = [min(a, b) for a, b in zip(lo, acc["min"])]
                    hi = [max(a, b) for a, b in zip(hi, acc["max"])]
                    z_lo, z_hi = min(z_lo, acc["min"][1]), max(z_hi, acc["max"][1])
            if prim.get("mode", 4) == 4:
                count = accessors[prim["indices"]]["count"] if "indices" in prim else (accessors[pos]["count"] if pos is not None else 0)
                triangles += count // 3
            targets = max(targets, len(prim.get("targets", [])))
        meshes.append({"name": mesh.get("name", ""), "triangles": triangles, "vertices": vertices, "morph_targets": targets,
                       "z_range_m": [round(z_lo, 5), round(z_hi, 5)] if z_lo != float("inf") else None})

    materials = []
    for mat in doc.get("materials", []):
        extras = mat.get("extras") or {}
        pbr = mat.get("pbrMetallicRoughness") or {}
        materials.append({
            "name": mat.get("name", ""),
            "alphaMode": mat.get("alphaMode", "OPAQUE"),
            "alphaCutoff": mat.get("alphaCutoff", 0.5) if mat.get("alphaMode") == "MASK" else None,
            "doubleSided": bool(mat.get("doubleSided", False)),
            "baseColorAlpha": (pbr.get("baseColorFactor") or [1, 1, 1, 1])[3],
            "moppet_extras": "moppet" in extras,
            "extensions": sorted((mat.get("extensions") or {}).keys()),
        })

    images, image_bytes = [], 0
    for img in doc.get("images", []):
        if "bufferView" not in img:
            images.append({"name": img.get("name", ""), "format": "external", "uri": img.get("uri", ""), "bytes": 0})
            continue
        view = views[img["bufferView"]]
        start = view.get("byteOffset", 0)
        data = blob[start:start + view["byteLength"]]
        kind, width, height = _image_info(data)
        image_bytes += len(data)
        images.append({"name": img.get("name", ""), "format": kind, "width": width, "height": height,
                       "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()[:16]})

    skins = doc.get("skins", [])
    moved = [n.get("name", "") for n in doc.get("nodes", [])
             if "mesh" in n and any(k in n for k in ("translation", "rotation", "scale", "matrix"))]
    has_box = lo[0] != float("inf")
    return {
        "file": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "generator": doc.get("asset", {}).get("generator", ""),
        "extensionsUsed": doc.get("extensionsUsed", []),
        "totals": {
            "triangles": sum(m["triangles"] for m in meshes),
            "vertices": sum(m["vertices"] for m in meshes),
            "meshes": len(meshes),
            "materials": len(materials),
            "materials_with_moppet_extras": sum(m["moppet_extras"] for m in materials),
            "materials_double_sided": sum(m["doubleSided"] for m in materials),
            "images": len(images),
            "image_bytes": image_bytes,
            "skins": len(skins),
            "bones": max((len(s.get("joints", [])) for s in skins), default=0),
            "max_morph_targets": max((m["morph_targets"] for m in meshes), default=0),
            "animations": len(doc.get("animations", [])),
        },
        # glTF axes are (x, y up, z); the asset's Z-up frame is (x, -z, y).
        "bbox_zup": {
            "min": [round(lo[0], 5), round(-hi[2], 5), round(lo[1], 5)],
            "max": [round(hi[0], 5), round(-lo[2], 5), round(hi[1], 5)],
            "lowest_z_m": round(lo[1], 5),
            "height_m": round(hi[1] - lo[1], 5),
        } if has_box else None,
        "mesh_nodes_with_transform": moved,
        "meshes": meshes,
        "materials": materials,
        "images": images,
    }


def compare(before: dict, after: dict) -> dict:
    """List what the second file lost or gained against the first."""
    b_mesh = {m["name"]: m for m in before["meshes"]}
    a_mesh = {m["name"]: m for m in after["meshes"]}
    mesh_changes = []
    for name in sorted(set(b_mesh) | set(a_mesh)):
        b, a = b_mesh.get(name), a_mesh.get(name)
        if b is None or a is None:
            mesh_changes.append({"name": name, "change": "added" if b is None else "removed"})
        elif (b["triangles"], b["morph_targets"]) != (a["triangles"], a["morph_targets"]):
            mesh_changes.append({"name": name, "triangles": [b["triangles"], a["triangles"]],
                                 "morph_targets": [b["morph_targets"], a["morph_targets"]]})
    b_ext = {m["name"] for m in before["materials"] if m["moppet_extras"]}
    a_ext = {m["name"] for m in after["materials"] if m["moppet_extras"]}
    b_img = {i["name"] for i in before["images"]}
    a_img = {i["name"] for i in after["images"]}
    material_changes = []
    b_mat = {m["name"]: m for m in before["materials"]}
    for mat in after["materials"]:
        old = b_mat.get(mat["name"])
        if old and (old["alphaMode"], old["doubleSided"]) != (mat["alphaMode"], mat["doubleSided"]):
            material_changes.append({"name": mat["name"], "alphaMode": [old["alphaMode"], mat["alphaMode"]],
                                     "doubleSided": [old["doubleSided"], mat["doubleSided"]]})
    bt, at = before["totals"], after["totals"]
    lost = []
    for key in ("triangles", "bones", "max_morph_targets", "materials_with_moppet_extras", "images"):
        if at[key] < bt[key]:
            lost.append(f"{key}: {bt[key]} -> {at[key]}")
    for change in mesh_changes:
        if "morph_targets" in change and change["morph_targets"][1] < change["morph_targets"][0]:
            lost.append(f"morph targets of {change['name']}: {change['morph_targets'][0]} -> {change['morph_targets'][1]}")
        if "triangles" in change and change["triangles"][1] < change["triangles"][0]:
            lost.append(f"triangles of {change['name']}: {change['triangles'][0]} -> {change['triangles'][1]}")
    return {
        "meshes_changed": mesh_changes,
        "materials_changed": material_changes,
        "extras_lost": sorted(b_ext - a_ext),
        "extras_gained": sorted(a_ext - b_ext),
        "images_lost": sorted(b_img - a_img),
        "images_gained": sorted(a_img - b_img),
        "lowest_z_m": [(before["bbox_zup"] or {}).get("lowest_z_m"), (after["bbox_zup"] or {}).get("lowest_z_m")],
        "lost": lost,
    }


def main(argv: list[str]) -> int:
    fail_on_loss = "--fail-on-loss" in argv
    paths = [a for a in argv if not a.startswith("--")]
    if len(paths) not in (1, 2):
        print(__doc__)
        return 2
    reports = [probe(p) for p in paths]
    out: dict = {"files": reports}
    if len(reports) == 2:
        out["compare"] = compare(reports[0], reports[1])
    print(json.dumps(out, indent=2))
    if fail_on_loss and len(reports) == 2 and out["compare"]["lost"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

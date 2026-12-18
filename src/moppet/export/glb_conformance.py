"""Check Moppet's GLB delivery invariants independently of the export writer.

This is a read-only guard for single-BIN character assets. Run Khronos validation
separately for general glTF compliance. Comparing two files allows container
repacking, corrected bounds, removal of ancillary PNG colour metadata and
promotion of skinned leaves through static identity parents. Changes to shader
inputs, morph payloads, rig topology or scene membership fail the comparison.

PNG equivalence assumes the renderer uses the material slot's colour space
and ignores ancillary image profiles. A colour-managed decoder that honours
the removed chunks can display different colours. Review the removal list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

_INDEX = {5121: "u1", 5123: "<u2", 5125: "<u4"}
_ANCILLARY = {b"iCCP", b"gAMA", b"cHRM", b"sRGB", b"pHYs"}


def _digest(data: bytes | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def _index(value: int, count: int) -> int:
    if type(value) is not int or not 0 <= value < count:
        raise ValueError(f"Invalid index {value} for {count} entries")
    return value


def _read(raw: bytes) -> tuple[dict[str, Any], memoryview]:
    magic, version, size, n, tag = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, size, tag) != (b"glTF", 2, len(raw), b"JSON") or n % 4:
        raise ValueError("Invalid GLB header or JSON chunk")
    doc = json.loads(raw[20:20 + n])
    length, tag = struct.unpack_from("<I4s", raw, 20 + n)
    data = memoryview(raw)[28 + n:]
    if tag != b"BIN\0" or length != len(data) or length % 4:
        raise ValueError("Expected a single complete BIN chunk")
    buffers = doc["buffers"]
    if len(buffers) != 1 or "uri" in buffers[0]:
        raise ValueError("Expected a single embedded buffer")
    used = buffers[0]["byteLength"]
    if not 0 <= length - used <= 3 or used < 0 or any(data[used:]):
        raise ValueError("Invalid BIN padding or declared buffer length")
    return doc, data[:used]


def _image(data: memoryview, mime: str) -> tuple[str, list[str]]:
    """Fingerprint the complete encoded image except explicitly tracked PNG metadata."""
    if mime != "image/png":
        return _digest(data), []
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    h = hashlib.sha256(data[:8])
    metadata = []
    pos = 8
    while pos < len(data):
        length, tag = struct.unpack_from(">I4s", data, pos)
        end = pos + length + 12
        if end > len(data) or zlib.crc32(data[pos + 4:end - 4]) != struct.unpack_from(">I", data, end - 4)[0]:
            raise ValueError("Bad PNG chunk length or CRC")
        if tag in _ANCILLARY:
            metadata.append(tag.decode("ascii") + "/" + _digest(data[pos:end]))
        else:
            h.update(data[pos:end])
        pos = end
        if tag == b"IEND" and length == 0 and pos == len(data):
            return h.hexdigest(), metadata
    raise ValueError("Missing PNG terminator")


class _Document:
    def __init__(self, path: Path) -> None:
        raw = path.read_bytes()
        self.sha = _digest(raw)
        self.doc, data = _read(raw)
        if {"KHR_draco_mesh_compression", "EXT_meshopt_compression"} & set(self.doc.get("extensionsUsed", [])):
            raise ValueError("Compressed geometry requires an independent decoder")
        self.views = self.doc["bufferViews"]
        self.parts = []
        self.issues: list[str] = []
        for view in self.views:
            start = view.get("byteOffset", 0)
            size = view["byteLength"]
            if view["buffer"] != 0 or start < 0 or size <= 0 or start + size > len(data):
                raise ValueError("Invalid embedded bufferView range")
            self.parts.append(data[start:start + size])

    def array(self, source: dict[str, Any], n: int, components: int, fmt: str, *, packed: bool) -> np.ndarray:
        i = _index(source["bufferView"], len(self.views))
        offset = source.get("byteOffset", 0)
        dtype = np.dtype(fmt)
        unit = dtype.itemsize
        row = components * unit
        stride = self.views[i].get("byteStride", row)
        if offset < 0 or n < 1 or offset % unit or (self.views[i].get("byteOffset", 0) + offset) % unit:
            raise ValueError("Invalid or misaligned accessor")
        if stride < row or stride % unit or (packed and "byteStride" in self.views[i]):
            raise ValueError("Invalid element stride")
        if offset + stride * (n - 1) + row > len(self.parts[i]):
            raise ValueError("Accessor exceeds bufferView")
        return np.ndarray((n, components), dtype, self.parts[i], offset, (stride, unit))

    def bounds(self) -> None:
        """Compare encoded float32 extrema. Unstored sparse rows contribute zero."""
        required = set()
        for mesh in self.doc.get("meshes", []):
            for prim in mesh["primitives"]:
                required.add(prim["attributes"]["POSITION"])
                required.update(t["POSITION"] for t in prim.get("targets", []) if "POSITION" in t)
        for clip in self.doc.get("animations", []):
            required.update(s["input"] for s in clip["samplers"])
        accessors = self.doc["accessors"]
        for i in required:
            _index(i, len(accessors))
        for i, acc in enumerate(accessors):
            if i not in required and "min" not in acc and "max" not in acc and "sparse" not in acc:
                continue
            if acc["componentType"] != 5126:
                if i in required:
                    raise ValueError(f"Cannot verify quantized POSITION/time at accessor {i}")
                continue
            n = acc["count"]
            cols = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
            if n <= 0:
                raise ValueError("Empty accessor")
            values = self.array(acc, n, cols, "<f4", packed=False) if "bufferView" in acc else None
            sparse = acc.get("sparse")
            include_zero = values is None
            if sparse is not None:
                m = sparse["count"]
                if not 0 < m <= n:
                    raise ValueError(f"Invalid sparse count at accessor {i}")
                ids = sparse["indices"]
                idx = self.array(ids, m, 1, _INDEX[ids["componentType"]], packed=True)[:, 0]
                if idx[-1] >= n or np.any(idx[1:] <= idx[:-1]):
                    raise ValueError(f"Invalid sparse indices at accessor {i}")
                patch = self.array(sparse["values"], m, cols, "<f4", packed=True)
                if values is None:
                    values = patch
                    include_zero = m < n
                else:
                    values = values.copy()
                    values[idx] = patch
            if values is None:
                values = np.zeros((1, cols), dtype="<f4")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Non-finite values at accessor {i}")
            for field, reduce, merge in (("min", np.min, np.minimum), ("max", np.max, np.maximum)):
                if i not in required and field not in acc:
                    continue
                expected = reduce(values, axis=0)
                if include_zero:
                    expected = merge(expected, 0.0)
                actual = np.asarray(acc.get(field, []), dtype="<f4")
                name = f"accessors/{i}/{field}"
                if actual.shape != expected.shape:
                    self.issues.append(f"{name} expected {cols} components, got {actual.shape}")
                    continue
                # Khronos emits one mismatch per component, even if all three
                # entries describe the same omitted sparse row.
                for j in np.flatnonzero(expected != actual):
                    self.issues.append(f"{name}/{j} declared {actual[j]} stored {expected[j]}")

    def payload(self) -> tuple[dict[str, Any], list[list[str]]]:
        """Canonicalize backing view indices only. Retain all shader and morph channels."""
        doc = self.doc
        metadata = []
        for image in doc.get("images", []):
            i = _index(image.pop("bufferView"), len(self.parts))
            image["bufferView"], changes = _image(self.parts[i], image["mimeType"])
            metadata.append(changes)
        hashes: dict[int, Any] = {}

        def identify(obj: dict[str, Any]) -> None:
            if "bufferView" not in obj:
                return
            i = _index(obj["bufferView"], len(self.parts))
            if i not in hashes:
                view = {k: v for k, v in self.views[i].items() if k not in {"byteOffset", "target"}}
                hashes[i] = (view, _digest(self.parts[i]))
            obj["bufferView"] = hashes[i]

        for acc in doc["accessors"]:
            if acc["componentType"] == 5126:
                acc.pop("min", None)
                acc.pop("max", None)
            identify(acc)
            if "sparse" in acc:
                identify(acc["sparse"]["indices"])
                identify(acc["sparse"]["values"])
        doc.pop("bufferViews")
        doc["buffers"][0].pop("byteLength")
        return doc, metadata


def _identity(node: dict[str, Any]) -> bool:
    return (
        node.get("translation", [0, 0, 0]) == [0, 0, 0]
        and node.get("scale", [1, 1, 1]) == [1, 1, 1]
        and node.get("rotation", [0, 0, 0, 1]) in ([0, 0, 0, 1], [0, 0, 0, -1])
        and ("matrix" not in node or node["matrix"] == np.eye(4).ravel().tolist())
        and not node.get("extensions")
    )


def _layout(doc: dict[str, Any], issues: list[str]) -> None:
    """Compare scene reachability and all edges except safe mesh promotions.

    Only erase a parent link in this in-memory comparison if every ancestor
    is static identity. Record exactly which scene(s) contained each mesh.
    Neither moving skeleton joints nor changing animated ancestry is allowed.
    """
    nodes = doc["nodes"]
    parents = {}
    for i, node in enumerate(nodes):
        for j in node.get("children", []):
            _index(j, len(nodes))
            if j in parents:
                raise ValueError(f"Multiple parents for node {j}")
            parents[j] = i
    driven = {
        ch["target"]["node"] for clip in doc.get("animations", []) for ch in clip["channels"]
        if "node" in ch["target"] and ch["target"]["path"] != "weights"
    }
    joints = {j for skin in doc.get("skins", []) for j in skin["joints"]}
    joints.update(s["skeleton"] for s in doc.get("skins", []) if "skeleton" in s)
    roots = []
    for idx, scene in enumerate(doc["scenes"]):
        ids = scene.get("nodes", [])
        if len(ids) != len(set(ids)) or any(_index(j, len(nodes)) in parents for j in ids):
            raise ValueError(f"Invalid scene roots in scene {idx}")
        roots.append(set(ids))
    leaves: dict[int, list[int]] = {}
    for i, node in enumerate(nodes):
        if "skin" not in node:
            continue
        _index(node["skin"], len(doc["skins"]))
        _index(node["mesh"], len(doc["meshes"]))
        if i in parents:
            issues.append(f"NODE_SKINNED_MESH_NON_ROOT nodes/{i} parent {parents[i]}")
        top = i
        chain: set[int] = set()
        while top in parents:
            if top in chain:
                raise ValueError("Cyclic skin ancestor")
            top = parents[top]
            chain.add(top)
        membership = [s for s, ids in enumerate(roots) if top in ids]
        if not membership:
            issues.append(f"Unreachable skin node {i}")
        if i in joints or node.get("children") or i in driven or not _identity(node):
            continue
        if chain & (driven | joints) or not all(_identity(nodes[j]) for j in chain):
            continue
        leaves[i] = membership
    for records, field in ((nodes, "children"), (doc["scenes"], "nodes")):
        for record in records:
            if field in record:
                record[field] = [j for j in record[field] if j not in leaves]
                if not record[field]:
                    del record[field]
    doc["_skin_membership"] = leaves


def _snapshot(path: Path) -> tuple[dict[str, Any], list[list[str]], dict[str, Any]]:
    asset = _Document(path)
    asset.bounds()
    doc, metadata = asset.payload()
    _layout(doc, asset.issues)
    receipt = {
        "sha256": asset.sha,
        "issues": asset.issues,
        "skinned_nodes": sum("skin" in n for n in doc["nodes"]),
        "accessors": len(doc["accessors"]),
        "images": len(metadata),
    }
    return doc, metadata, receipt


def check_glb(path: Path, *, reference: Path | None = None) -> dict[str, Any]:
    """Check bounds and skin placement, plus byte-level preservation when given a reference.

    This guard deliberately requires stable accessor slots. A re-export that
    reorders channels needs separate review. The receipt includes issues,
    payload_changes and removed_png_metadata. Malformed layout or non-finite
    coordinates raise ValueError before a receipt is returned. The CLI writes
    a failure object with ok=False and an issues list in that case.
    """
    try:
        current, after, report = _snapshot(path)
        changes = []
        removed = []
        if reference is not None:
            old, before, original = _snapshot(reference)
            report["reference"] = original
            for key in sorted(set(old) | set(current)):
                if key not in old or key not in current or old[key] != current[key]:
                    changes.append(key)
            for i, (old_tags, new_tags) in enumerate(zip(before, after)):
                retained = list(old_tags)
                for tag in new_tags:
                    if tag not in retained:
                        changes.append(f"images/{i}/metadata")
                        break
                    retained.remove(tag)
                if retained:
                    removed.append({"image": i, "chunks": retained})
        report["payload_changes"] = changes
        report["removed_png_metadata"] = removed
        report["ok"] = not report["issues"] and not changes
        return report
    except (KeyError, TypeError, IndexError, OverflowError, AttributeError, struct.error) as exc:
        raise ValueError(f"Unsupported or malformed character GLB: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    try:
        result = check_glb(args.asset, reference=args.reference)
    except (OSError, ValueError) as exc:
        result = {"ok": False, "issues": [str(exc)]}
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

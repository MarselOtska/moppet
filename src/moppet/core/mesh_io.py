"""Zero-external-dependency glTF 2.0 (.glb) JSON/binary patcher & NPZ mesh utilities."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

GLB_MAGIC = b"glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_DROP_COLOR_CHUNKS = frozenset({b"iCCP", b"gAMA", b"cHRM", b"sRGB"})

_FLOAT_TYPE_NCOMP: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
}
_SPARSE_INDEX_DTYPES: dict[int, str] = {
    5121: "<u1",
    5123: "<u2",
    5125: "<u4",
}
_GLTF_TARGET_ARRAY_BUFFER = 34962
_GLTF_TARGET_ELEMENT_ARRAY_BUFFER = 34963


def strip_png_ancillary_color_chunks(png_bytes: bytes) -> bytes:
    """Drop PNG color-profile/non-square-pHYs chunks rejected by glTF 2.0 validators.

    Drops ancillary chunks in ``{iCCP, gAMA, cHRM, sRGB}``, and drops ``pHYs`` only when
    ``ppu_x != ppu_y`` (non-square pixels). Critical and remaining chunks (``IHDR``,
    ``PLTE``, ``tRNS``, ``IDAT``, ``IEND``, etc.) are preserved bit-identically.
    Non-PNG or truncated inputs are returned unchanged.
    """
    if len(png_bytes) < 8 or png_bytes[:8] != _PNG_SIGNATURE:
        return png_bytes

    total_len = len(png_bytes)
    offset = 8
    kept_chunks: list[bytes] = [_PNG_SIGNATURE]
    dropped_any = False
    saw_ihdr = False
    saw_iend = False

    while offset < total_len:
        if offset + 12 > total_len:
            return png_bytes
        chunk_len, chunk_type = struct.unpack_from(">I4s", png_bytes, offset)
        chunk_end = offset + 12 + chunk_len
        if chunk_end > total_len:
            return png_bytes

        if offset == 8:
            if chunk_type != b"IHDR":
                return png_bytes
            saw_ihdr = True

        drop_chunk = False
        if chunk_type in _PNG_DROP_COLOR_CHUNKS:
            drop_chunk = True
        elif chunk_type == b"pHYs" and chunk_len == 9:
            ppu_x, ppu_y, _unit = struct.unpack_from(">IIB", png_bytes, offset + 8)
            if ppu_x != ppu_y:
                drop_chunk = True

        if drop_chunk:
            dropped_any = True
        else:
            kept_chunks.append(png_bytes[offset:chunk_end])

        offset = chunk_end
        if chunk_type == b"IEND":
            saw_iend = True
            break

    if not saw_ihdr or not saw_iend:
        return png_bytes
    if not dropped_any:
        return png_bytes
    return b"".join(kept_chunks)


def read_glb(path: str | Path) -> tuple[dict[str, Any], bytes]:
    """Read a binary glTF (.glb) into (gltf_json_dict, bin_chunk_bytes)."""
    raw = Path(path).read_bytes()
    if len(raw) < 20 or raw[:4] != GLB_MAGIC:
        raise ValueError(f"Not a valid GLB file: {path}")
    version, _total_len = struct.unpack_from("<II", raw, 4)
    if version != 2:
        raise ValueError(f"Unsupported glTF version {version}: {path}")

    offset = 12
    gltf_json: dict[str, Any] = {}
    bin_bytes = b""
    while offset < len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_data = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == CHUNK_JSON:
            gltf_json = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == CHUNK_BIN:
            bin_bytes = chunk_data
    return gltf_json, bin_bytes


def write_glb(path: str | Path, gltf_json: dict[str, Any], bin_bytes: bytes) -> Path:
    """Write (gltf_json_dict, bin_chunk_bytes) cleanly with 4-byte glTF chunk padding."""
    json_bytes = json.dumps(gltf_json, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad

    bin_pad = (4 - (len(bin_bytes) % 4)) % 4
    bin_padded = bin_bytes + (b"\x00" * bin_pad)

    total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_padded) if bin_padded else 0)
    header = struct.pack("<4sII", GLB_MAGIC, 2, total_len)
    parts = [header, struct.pack("<II", len(json_bytes), CHUNK_JSON), json_bytes]
    if bin_padded:
        parts.extend([struct.pack("<II", len(bin_padded), CHUNK_BIN), bin_padded])

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"".join(parts))
    return out


def embed_image_in_glb(
    gltf_json: dict[str, Any],
    bin_buf: bytearray,
    image_path: str | Path,
    mime_type: str = "image/png",
    name: str | None = None,
) -> int:
    """Append an image file to the GLB BIN buffer and return its texture index."""
    img_bytes = Path(image_path).read_bytes()
    if mime_type == "image/png":
        img_bytes = strip_png_ancillary_color_chunks(img_bytes)
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    byte_offset = len(bin_buf)
    bin_buf.extend(img_bytes)

    buffer_views = gltf_json.setdefault("bufferViews", [])
    bv_idx = len(buffer_views)
    buffer_views.append(
        {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(img_bytes),
        }
    )

    images = gltf_json.setdefault("images", [])
    img_idx = len(images)
    img_entry: dict[str, Any] = {"bufferView": bv_idx, "mimeType": mime_type}
    if name:
        img_entry["name"] = name
    images.append(img_entry)

    textures = gltf_json.setdefault("textures", [])
    tex_idx = len(textures)
    textures.append({"source": img_idx})

    if gltf_json.get("buffers"):
        gltf_json["buffers"][0]["byteLength"] = len(bin_buf)
    else:
        gltf_json["buffers"] = [{"byteLength": len(bin_buf)}]
    return tex_idx


def _node_has_identity_trs(node: dict[str, Any], tol: float = 1e-6) -> bool:
    """Return True if a glTF node has no matrix and only default/identity TRS."""
    if "matrix" in node:
        return False
    translation = node.get("translation")
    if translation is not None and any(abs(float(v)) > tol for v in translation):
        return False
    rotation = node.get("rotation")
    if rotation is not None:
        if len(rotation) != 4:
            return False
        qx, qy, qz, qw = (float(v) for v in rotation)
        if abs(qx) > tol or abs(qy) > tol or abs(qz) > tol or abs(abs(qw) - 1.0) > tol:
            return False
    scale = node.get("scale")
    return not (scale is not None and any(abs(float(v) - 1.0) > tol for v in scale))


def _material_uses_normals(mat: dict[str, Any]) -> bool:
    """Return True if a glTF material consumes tangent-space normal maps."""
    if "normalTexture" in mat:
        return True
    clearcoat = mat.get("extensions", {}).get("KHR_materials_clearcoat")
    if isinstance(clearcoat, dict) and "clearcoatNormalTexture" in clearcoat:
        return True
    aux = mat.get("extras", {}).get("moppet", {}).get("aux_texture_indices")
    return isinstance(aux, dict) and any("normal" in str(k).lower() for k in aux)


def _decode_float32_accessor(
    accessor: dict[str, Any],
    buffer_views: list[dict[str, Any]],
    bin_data: bytes | bytearray,
) -> np.ndarray:
    """Decode a float32 glTF accessor (dense, strided, and/or sparse) as shape (count, ncomp)."""
    ncomp = _FLOAT_TYPE_NCOMP[accessor["type"]]
    count = int(accessor["count"])
    if "bufferView" in accessor:
        bv = buffer_views[accessor["bufferView"]]
        offset = int(bv.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
        item_bytes = ncomp * 4
        stride = int(bv.get("byteStride", item_bytes))
        if stride == item_bytes:
            arr = (
                np.frombuffer(bin_data, dtype="<f4", count=count * ncomp, offset=offset)
                .reshape(count, ncomp)
                .copy()
            )
        else:
            span = stride * (count - 1) + item_bytes
            raw = np.frombuffer(bin_data, dtype=np.uint8, count=span, offset=offset)
            strided = np.lib.stride_tricks.as_strided(
                raw, shape=(count, item_bytes), strides=(stride, 1)
            ).copy()
            arr = strided.view("<f4").reshape(count, ncomp)
    else:
        arr = np.zeros((count, ncomp), dtype=np.float32)

    sparse = accessor.get("sparse")
    if sparse:
        sp_count = int(sparse["count"])
        if sp_count > 0:
            sp_idx_cfg = sparse["indices"]
            sp_val_cfg = sparse["values"]
            idx_dtype = _SPARSE_INDEX_DTYPES[int(sp_idx_cfg["componentType"])]
            idx_bv = buffer_views[sp_idx_cfg["bufferView"]]
            val_bv = buffer_views[sp_val_cfg["bufferView"]]
            idx_off = int(idx_bv.get("byteOffset", 0)) + int(sp_idx_cfg.get("byteOffset", 0))
            val_off = int(val_bv.get("byteOffset", 0)) + int(sp_val_cfg.get("byteOffset", 0))
            s_idx = np.frombuffer(
                bin_data, dtype=idx_dtype, count=sp_count, offset=idx_off
            ).astype(np.int64)
            s_vals = np.frombuffer(
                bin_data, dtype="<f4", count=sp_count * ncomp, offset=val_off
            ).reshape(sp_count, ncomp)
            arr[s_idx] = s_vals

    return arr


def _clean_float_bounds(vals: np.ndarray) -> list[float]:
    """Convert float32 min/max vector to clean JSON floats, normalizing -0.0 to 0.0."""
    out: list[float] = []
    for v in vals:
        f = float(v)
        if f == 0.0:
            f = 0.0
        out.append(f)
    return out


def _bounds_differ(old: list[Any] | None, new: list[float]) -> bool:
    if old is None or len(old) != len(new):
        return True
    return any(float(o) != n for o, n in zip(old, new, strict=True))


def _sanitize_gltf_in_place(
    gltf: dict[str, Any],
    bin_buf: bytearray,
    *,
    drop_unused_tangents: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Apply strict Khronos glTF 2.0 compliance passes in memory and return (bin_bytes, summary)."""
    skinned_nodes_promoted = 0
    accessor_minmax_fixed = 0
    png_images_cleaned = 0
    unused_tangents_dropped = 0
    buffer_view_targets_set = 0

    # (a) Promote identity-parented skinned mesh nodes to scene root (glTF 2.0 §3.7.3.2)
    nodes = gltf.get("nodes") or []
    scenes = gltf.get("scenes") or []
    if nodes:
        parents: dict[int, int] = {}
        for pi, node in enumerate(nodes):
            for child_idx in node.get("children", []):
                parents[int(child_idx)] = pi

        default_scene_idx = int(gltf.get("scene", 0))
        for ni, node in enumerate(nodes):
            if "skin" not in node or ni not in parents:
                continue
            ancestors: list[int] = []
            cur = ni
            seen: set[int] = {ni}
            valid_chain = True
            while cur in parents:
                par = parents[cur]
                if par in seen:
                    valid_chain = False
                    break
                seen.add(par)
                ancestors.append(par)
                cur = par
            if not valid_chain or not ancestors:
                continue
            if not all(_node_has_identity_trs(nodes[a]) for a in ancestors):
                continue

            direct_parent = parents[ni]
            top_root = ancestors[-1]
            parent_children = nodes[direct_parent].get("children", [])
            if ni in parent_children:
                parent_children.remove(ni)
            if not parent_children:
                nodes[direct_parent].pop("children", None)
            del parents[ni]

            if scenes:
                matched_scenes = [s for s in scenes if top_root in s.get("nodes", [])]
                if not matched_scenes:
                    idx = default_scene_idx if 0 <= default_scene_idx < len(scenes) else 0
                    matched_scenes = [scenes[idx]]
                for scene_obj in matched_scenes:
                    s_nodes = scene_obj.setdefault("nodes", [])
                    if ni not in s_nodes:
                        s_nodes.append(ni)

            skinned_nodes_promoted += 1

    # (c) Strip unsupported PNG ancillary color/non-square-pHYs chunks on embedded PNG images
    images = gltf.get("images") or []
    buffer_views = gltf.get("bufferViews") or []
    if images and buffer_views:
        cleaned_bv_cache: dict[int, int] = {}
        for im in images:
            if "bufferView" not in im or im.get("mimeType") != "image/png":
                continue
            old_bv_idx = int(im["bufferView"])
            if old_bv_idx in cleaned_bv_cache:
                im["bufferView"] = cleaned_bv_cache[old_bv_idx]
                png_images_cleaned += 1
                continue
            bv = buffer_views[old_bv_idx]
            if int(bv.get("buffer", 0)) != 0:
                continue
            off = int(bv.get("byteOffset", 0))
            ln = int(bv["byteLength"])
            raw_png = bytes(bin_buf[off : off + ln])
            cleaned_png = strip_png_ancillary_color_chunks(raw_png)
            if cleaned_png != raw_png:
                while len(bin_buf) % 4 != 0:
                    bin_buf.append(0)
                new_off = len(bin_buf)
                bin_buf.extend(cleaned_png)
                new_bv_idx = len(buffer_views)
                buffer_views.append(
                    {
                        "buffer": 0,
                        "byteOffset": new_off,
                        "byteLength": len(cleaned_png),
                    }
                )
                im["bufferView"] = new_bv_idx
                cleaned_bv_cache[old_bv_idx] = new_bv_idx
                png_images_cleaned += 1

    # (d) Optionally drop TANGENT on primitives whose material uses no normal maps (never TEXCOORD_0)
    if drop_unused_tangents:
        materials = gltf.get("materials") or []
        for mesh in gltf.get("meshes") or []:
            for prim in mesh.get("primitives") or []:
                mat_idx = prim.get("material")
                mat = (
                    materials[mat_idx]
                    if mat_idx is not None and 0 <= int(mat_idx) < len(materials)
                    else {}
                )
                if _material_uses_normals(mat):
                    continue
                attrs = prim.get("attributes")
                if isinstance(attrs, dict) and "TANGENT" in attrs:
                    del attrs["TANGENT"]
                    unused_tangents_dropped += 1
                for target in prim.get("targets") or []:
                    if isinstance(target, dict) and "TANGENT" in target:
                        del target["TANGENT"]

    # (e) Compact unused accessors and bufferViews, and assign strict glTF 2.0 bufferView.target
    accessors = gltf.get("accessors") or []
    used_accessors: set[int] = set()
    for mesh in gltf.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            for ai in (prim.get("attributes") or {}).values():
                used_accessors.add(int(ai))
            if "indices" in prim:
                used_accessors.add(int(prim["indices"]))
            for target in prim.get("targets") or []:
                for ai in target.values():
                    used_accessors.add(int(ai))
    for skin in gltf.get("skins") or []:
        if "inverseBindMatrices" in skin:
            used_accessors.add(int(skin["inverseBindMatrices"]))
    for anim in gltf.get("animations") or []:
        for sampler in anim.get("samplers") or []:
            if "input" in sampler:
                used_accessors.add(int(sampler["input"]))
            if "output" in sampler:
                used_accessors.add(int(sampler["output"]))
    for node in nodes:
        inst_attrs = (
            node.get("extensions", {}).get("EXT_mesh_gpu_instancing", {}).get("attributes")
        )
        if isinstance(inst_attrs, dict):
            for ai in inst_attrs.values():
                used_accessors.add(int(ai))

    if accessors:
        acc_remap: dict[int, int] = {}
        new_accessors: list[dict[str, Any]] = []
        for old_ai, acc in enumerate(accessors):
            if old_ai in used_accessors:
                acc_remap[old_ai] = len(new_accessors)
                new_accessors.append(acc)

        for mesh in gltf.get("meshes") or []:
            for prim in mesh.get("primitives") or []:
                attrs = prim.get("attributes")
                if isinstance(attrs, dict):
                    for k in list(attrs.keys()):
                        attrs[k] = acc_remap[int(attrs[k])]
                if "indices" in prim:
                    prim["indices"] = acc_remap[int(prim["indices"])]
                for target in prim.get("targets") or []:
                    for k in list(target.keys()):
                        target[k] = acc_remap[int(target[k])]
        for skin in gltf.get("skins") or []:
            if "inverseBindMatrices" in skin:
                skin["inverseBindMatrices"] = acc_remap[int(skin["inverseBindMatrices"])]
        for anim in gltf.get("animations") or []:
            for sampler in anim.get("samplers") or []:
                if "input" in sampler:
                    sampler["input"] = acc_remap[int(sampler["input"])]
                if "output" in sampler:
                    sampler["output"] = acc_remap[int(sampler["output"])]
        for node in nodes:
            inst_attrs = (
                node.get("extensions", {}).get("EXT_mesh_gpu_instancing", {}).get("attributes")
            )
            if isinstance(inst_attrs, dict):
                for k in list(inst_attrs.keys()):
                    inst_attrs[k] = acc_remap[int(inst_attrs[k])]

        if new_accessors:
            gltf["accessors"] = new_accessors
        else:
            gltf.pop("accessors", None)
        accessors = new_accessors

    out_bin_bytes: bytes
    if buffer_views:
        used_bvs: set[int] = set()
        for acc in accessors:
            if "bufferView" in acc:
                used_bvs.add(int(acc["bufferView"]))
            sparse = acc.get("sparse")
            if sparse:
                used_bvs.add(int(sparse["indices"]["bufferView"]))
                used_bvs.add(int(sparse["values"]["bufferView"]))
        for im in images:
            if "bufferView" in im:
                used_bvs.add(int(im["bufferView"]))
        for mesh in gltf.get("meshes") or []:
            for prim in mesh.get("primitives") or []:
                draco = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
                if isinstance(draco, dict) and "bufferView" in draco:
                    used_bvs.add(int(draco["bufferView"]))

        bv_remap: dict[int, int] = {}
        new_bvs: list[dict[str, Any]] = []
        out_bin = bytearray()
        for old_bvi, bv in enumerate(buffer_views):
            if old_bvi not in used_bvs:
                continue
            bv_copy = dict(bv)
            if int(bv_copy.get("buffer", 0)) == 0:
                while len(out_bin) % 4 != 0:
                    out_bin.append(0)
                old_off = int(bv_copy.get("byteOffset", 0))
                old_len = int(bv_copy["byteLength"])
                new_off = len(out_bin)
                out_bin.extend(bin_buf[old_off : old_off + old_len])
                bv_copy["buffer"] = 0
                bv_copy["byteOffset"] = new_off
                bv_copy["byteLength"] = old_len
            bv_remap[old_bvi] = len(new_bvs)
            new_bvs.append(bv_copy)

        for acc in accessors:
            if "bufferView" in acc:
                acc["bufferView"] = bv_remap[int(acc["bufferView"])]
            sparse = acc.get("sparse")
            if sparse:
                sparse["indices"]["bufferView"] = bv_remap[int(sparse["indices"]["bufferView"])]
                sparse["values"]["bufferView"] = bv_remap[int(sparse["values"]["bufferView"])]
        for im in images:
            if "bufferView" in im:
                im["bufferView"] = bv_remap[int(im["bufferView"])]
        for mesh in gltf.get("meshes") or []:
            for prim in mesh.get("primitives") or []:
                draco = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
                if isinstance(draco, dict) and "bufferView" in draco:
                    draco["bufferView"] = bv_remap[int(draco["bufferView"])]

        if new_bvs:
            gltf["bufferViews"] = new_bvs
        else:
            gltf.pop("bufferViews", None)
        buffer_views = new_bvs

        if out_bin:
            while len(out_bin) % 4 != 0:
                out_bin.append(0)
            buffers = gltf.get("buffers")
            if buffers:
                buffers[0]["byteLength"] = len(out_bin)
            else:
                gltf["buffers"] = [{"byteLength": len(out_bin)}]
        else:
            buffers = gltf.get("buffers")
            if buffers and "uri" not in buffers[0] and len(buffers) == 1:
                gltf.pop("buffers", None)
        out_bin_bytes = bytes(out_bin)

        # Classify remaining bufferViews for strict glTF 2.0 §3.6.2.2 target assignment
        acc_roles: dict[int, set[str]] = {}
        for mesh in gltf.get("meshes") or []:
            for prim in mesh.get("primitives") or []:
                for ai in (prim.get("attributes") or {}).values():
                    acc_roles.setdefault(int(ai), set()).add("attr")
                if "indices" in prim:
                    acc_roles.setdefault(int(prim["indices"]), set()).add("idx")
                for target in prim.get("targets") or []:
                    for ai in target.values():
                        acc_roles.setdefault(int(ai), set()).add("target")
        for skin in gltf.get("skins") or []:
            if "inverseBindMatrices" in skin:
                acc_roles.setdefault(int(skin["inverseBindMatrices"]), set()).add("ibm")
        for anim in gltf.get("animations") or []:
            for sampler in anim.get("samplers") or []:
                if "input" in sampler:
                    acc_roles.setdefault(int(sampler["input"]), set()).add("anim")
                if "output" in sampler:
                    acc_roles.setdefault(int(sampler["output"]), set()).add("anim")
        for node in nodes:
            inst_attrs = (
                node.get("extensions", {}).get("EXT_mesh_gpu_instancing", {}).get("attributes")
            )
            if isinstance(inst_attrs, dict):
                for ai in inst_attrs.values():
                    acc_roles.setdefault(int(ai), set()).add("instancing")

        bv_roles: dict[int, set[str]] = {}
        for ai, acc in enumerate(accessors):
            roles = acc_roles.get(ai, set())
            if "bufferView" in acc:
                bv_roles.setdefault(int(acc["bufferView"]), set()).update(roles)
            sparse = acc.get("sparse")
            if sparse:
                bv_roles.setdefault(int(sparse["indices"]["bufferView"]), set()).add("sparse")
                bv_roles.setdefault(int(sparse["values"]["bufferView"]), set()).add("sparse")
        for im in images:
            if "bufferView" in im:
                bv_roles.setdefault(int(im["bufferView"]), set()).add("image")
        for mesh in gltf.get("meshes") or []:
            for prim in mesh.get("primitives") or []:
                draco = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
                if isinstance(draco, dict) and "bufferView" in draco:
                    bv_roles.setdefault(int(draco["bufferView"]), set()).add("draco")

        for bvi, bv in enumerate(buffer_views):
            roles = bv_roles.get(bvi, set())
            if roles and roles <= {"attr", "target"}:
                if bv.get("target") != _GLTF_TARGET_ARRAY_BUFFER:
                    bv["target"] = _GLTF_TARGET_ARRAY_BUFFER
                    buffer_view_targets_set += 1
            elif roles == {"idx"}:
                if bv.get("target") != _GLTF_TARGET_ELEMENT_ARRAY_BUFFER:
                    bv["target"] = _GLTF_TARGET_ELEMENT_ARRAY_BUFFER
                    buffer_view_targets_set += 1
            else:
                bv.pop("target", None)
    else:
        out_bin_bytes = bytes(bin_buf)

    # (b) Recompute exact float32 min/max on POSITION, morph POSITION, anim input, and existing min/max accessors
    required_minmax: set[int] = set()
    for mesh in gltf.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            pos_ai = (prim.get("attributes") or {}).get("POSITION")
            if pos_ai is not None:
                required_minmax.add(int(pos_ai))
            for target in prim.get("targets") or []:
                t_pos_ai = target.get("POSITION")
                if t_pos_ai is not None:
                    required_minmax.add(int(t_pos_ai))
    for anim in gltf.get("animations") or []:
        for sampler in anim.get("samplers") or []:
            if "input" in sampler:
                required_minmax.add(int(sampler["input"]))

    for ai, acc in enumerate(accessors):
        if int(acc.get("componentType", 0)) != 5126:
            continue
        if acc.get("type") not in _FLOAT_TYPE_NCOMP:
            continue
        if ai not in required_minmax and "min" not in acc and "max" not in acc:
            continue
        if int(acc.get("count", 0)) <= 0:
            continue
        if "bufferView" in acc and int(buffer_views[int(acc["bufferView"])].get("buffer", 0)) != 0:
            continue

        arr = _decode_float32_accessor(acc, buffer_views, out_bin_bytes)
        if not np.all(np.isfinite(arr)):
            continue
        new_min = _clean_float_bounds(arr.min(axis=0))
        new_max = _clean_float_bounds(arr.max(axis=0))
        changed = _bounds_differ(acc.get("min"), new_min) or _bounds_differ(acc.get("max"), new_max)
        acc["min"] = new_min
        acc["max"] = new_max
        if changed:
            accessor_minmax_fixed += 1

    summary: dict[str, Any] = {
        "skinned_nodes_promoted": skinned_nodes_promoted,
        "accessor_minmax_fixed": accessor_minmax_fixed,
        "png_images_cleaned": png_images_cleaned,
        "unused_tangents_dropped": unused_tangents_dropped,
        "buffer_view_targets_set": buffer_view_targets_set,
    }
    return out_bin_bytes, summary


def sanitize_glb_gltf2_compliance(
    in_glb: str | Path,
    out_glb: str | Path,
    *,
    drop_unused_tangents: bool = False,
) -> dict[str, Any]:
    """Sanitize a GLB file to strict Khronos glTF 2.0 compliance and return a summary dict.

    Preserves all vertex attributes (including ``TANGENT`` and ``TEXCOORD_0``) by default so
    anisotropic/custom WebGPU shaders remain intact while targeting 0 errors, 0 warnings, and
    0 hints. Pass ``drop_unused_tangents=True`` to opt into stripping ``TANGENT`` on materials
    without normal maps.
    """
    in_path = Path(in_glb)
    size_before = in_path.stat().st_size
    gltf, bin_bytes = read_glb(in_path)
    out_bin, summary = _sanitize_gltf_in_place(
        gltf,
        bytearray(bin_bytes),
        drop_unused_tangents=drop_unused_tangents,
    )
    out_path = write_glb(out_glb, gltf, out_bin)
    summary["size_before_bytes"] = size_before
    summary["size_after_bytes"] = out_path.stat().st_size
    return summary


def patch_glb_moppet_materials(
    in_glb: str | Path,
    out_glb: str | Path,
    material_extras: dict[str, dict[str, Any]],
    aux_images: dict[str, dict[str, str | Path]] | None = None,
    sanitize_gltf2: bool = True,
    *,
    drop_unused_tangents: bool = False,
) -> Path:
    """Attach extras.moppet metadata (and optional auxiliary PBR textures) onto named GLB materials."""
    gltf, bin_bytes = read_glb(in_glb)
    bin_buf = bytearray(bin_bytes)

    materials = gltf.get("materials", [])
    aux_images = aux_images or {}

    for mat in materials:
        mname = mat.get("name", "")
        matched_key = None
        if mname in material_extras:
            matched_key = mname
        else:
            for k in material_extras:
                if k.lower() in mname.lower():
                    matched_key = k
                    break
        if matched_key is None:
            continue

        cfg = dict(material_extras[matched_key])
        if matched_key in aux_images:
            tex_map: dict[str, int] = {}
            for slot_name, img_path in aux_images[matched_key].items():
                if Path(img_path).exists():
                    tex_map[slot_name] = embed_image_in_glb(
                        gltf, bin_buf, img_path, name=f"{mname}_{slot_name}"
                    )
            cfg["aux_texture_indices"] = tex_map

        extras = mat.setdefault("extras", {})
        extras["moppet"] = cfg

    if sanitize_gltf2:
        out_bin, _ = _sanitize_gltf_in_place(
            gltf,
            bin_buf,
            drop_unused_tangents=drop_unused_tangents,
        )
    else:
        out_bin = bytes(bin_buf)

    return write_glb(out_glb, gltf, out_bin)


def glb_stats(path: str | Path) -> dict[str, Any]:
    """Return fast structural summary of a GLB: triangle count, bones, morph targets, materials."""
    gltf, _ = read_glb(path)
    accessors = gltf.get("accessors", [])
    meshes = gltf.get("meshes", [])
    total_tris = 0
    max_morphs = 0
    per_mesh: dict[str, dict[str, int]] = {}
    for m in meshes:
        m_tris = 0
        m_morphs = 0
        for prim in m.get("primitives", []):
            if "indices" in prim:
                m_tris += accessors[prim["indices"]]["count"] // 3
            elif "POSITION" in prim.get("attributes", {}):
                m_tris += accessors[prim["attributes"]["POSITION"]]["count"] // 3
            m_morphs = max(m_morphs, len(prim.get("targets", [])))
        total_tris += m_tris
        max_morphs = max(max_morphs, m_morphs)
        per_mesh[m.get("name", "unnamed")] = {"triangles": m_tris, "morphs": m_morphs}

    skins = gltf.get("skins", [])
    bone_count = max((len(s.get("joints", [])) for s in skins), default=0)
    return {
        "total_triangles": total_tris,
        "bone_count": bone_count,
        "max_morph_targets": max_morphs,
        "mesh_count": len(meshes),
        "material_count": len(gltf.get("materials", [])),
        "per_mesh": per_mesh,
    }


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals (N, 3) from (V, F) triangle mesh."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(lens, 1e-12)).astype(verts.dtype)


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sanitize a GLB file to strict Khronos glTF 2.0 compliance."
    )
    parser.add_argument("in_glb", type=Path, help="Input GLB path.")
    parser.add_argument("out_glb", type=Path, help="Output sanitized GLB path.")
    parser.add_argument(
        "--drop-unused-tangents",
        action="store_true",
        help="Opt-in: strip TANGENT attributes on materials without normal maps.",
    )
    args = parser.parse_args(argv)
    summary = sanitize_glb_gltf2_compliance(
        args.in_glb,
        args.out_glb,
        drop_unused_tangents=args.drop_unused_tangents,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

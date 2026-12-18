"""Independent "exports and loads without errors" checks for a finished character.

Public API:  check_exports(glb_path, out_dir) -> dict

Brief: "Exports: glTF and FBX or USD, loading without errors in the target"
(target = Blender headless for eval, glTF/.glb for Three.js WebGPU).

Checks (each reports ``ok`` plus the exact error text):
  1. ``gltf_spec``  - strict, dependency-free glTF 2.0 validator (own GLB chunk parser, numpy).
  2. ``three``      - load the .glb in Node with three's GLTFLoader (vendored three in the
                      Workbench). Skipped (ok=None) when Node or three is not found.
  3. ``blender_import`` - import the .glb in headless Blender, inventory the scene.
  4. ``fbx`` / ``usd``  - export from Blender into out_dir, then RE-IMPORT the file in a fresh
                      headless Blender session and compare counts with the source import.

Nothing is installed; only the stdlib, numpy and PIL are used.
CLI:  python eval/export_checks.py <glb> <out_dir>
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------------------
# 1. glTF 2.0 strict validator
# --------------------------------------------------------------------------------------

_COMP = {5120: ("i1", 1), 5121: ("u1", 1), 5122: ("i2", 2), 5123: ("u2", 2), 5125: ("u4", 4), 5126: ("f4", 4)}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_KNOWN_EXT = {
    "KHR_draco_mesh_compression", "KHR_lights_punctual", "KHR_materials_anisotropy", "KHR_materials_clearcoat",
    "KHR_materials_dispersion", "KHR_materials_emissive_strength", "KHR_materials_ior", "KHR_materials_iridescence",
    "KHR_materials_pbrSpecularGlossiness", "KHR_materials_sheen", "KHR_materials_specular",
    "KHR_materials_transmission", "KHR_materials_unlit", "KHR_materials_variants", "KHR_materials_volume",
    "KHR_mesh_quantization", "KHR_texture_basisu", "KHR_texture_transform", "KHR_xmp_json_ld",
    "EXT_mesh_gpu_instancing", "EXT_meshopt_compression", "EXT_texture_webp", "EXT_texture_avif",
    "EXT_lights_image_based", "EXT_mesh_features", "EXT_structural_metadata", "KHR_animation_pointer",
    "KHR_materials_diffuse_transmission", "KHR_materials_subsurface", "KHR_node_visibility",
    "KHR_materials_pbrSpecularGlossiness", "KHR_accessor_float64", "KHR_gaussian_splatting",
}


def _collect_extension_names(node: Any, out: set[str]) -> None:
    if isinstance(node, dict):
        ext = node.get("extensions")
        if isinstance(ext, dict):
            out.update(ext.keys())
        for k, v in node.items():
            if k == "extras":
                continue
            _collect_extension_names(v, out)
    elif isinstance(node, list):
        for v in node:
            _collect_extension_names(v, out)


def parse_glb(path: Path) -> tuple[dict, bytes | None, list[str]]:
    """Parse the GLB container. Returns (json, bin_chunk, errors)."""
    errors: list[str] = []
    data = Path(path).read_bytes()
    if len(data) < 20:
        raise ValueError(f"file too small to be a GLB ({len(data)} bytes)")
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"bad GLB magic {magic!r} (expected b'glTF')")
    if version != 2:
        errors.append(f"GLB container version {version}, expected 2")
    if length != len(data):
        errors.append(f"GLB header length {length} != file size {len(data)}")
    off = 12
    jsn: dict | None = None
    binchunk: bytes | None = None
    idx = 0
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        off += 8
        if off + clen > len(data):
            errors.append(f"chunk {idx} length {clen} runs past end of file")
            clen = len(data) - off
        body = data[off: off + clen]
        if clen % 4:
            errors.append(f"chunk {idx} length {clen} is not 4-byte aligned")
        if ctype == 0x4E4F534A:  # JSON
            if idx != 0:
                errors.append("JSON chunk is not first")
            if jsn is not None:
                errors.append("more than one JSON chunk")
            else:
                try:
                    jsn = json.loads(body.decode("utf-8"))
                except Exception as e:  # noqa: BLE001
                    raise ValueError(f"JSON chunk does not parse: {e}") from e
        elif ctype == 0x004E4942:  # BIN
            if idx != 1:
                errors.append("BIN chunk is not second")
            if binchunk is None:
                binchunk = bytes(body)
            else:
                errors.append("more than one BIN chunk")
        off += clen
        idx += 1
    if off != len(data):
        errors.append(f"{len(data) - off} trailing bytes after last chunk")
    if jsn is None:
        raise ValueError("no JSON chunk")
    return jsn, binchunk, errors


class _Validator:
    MAX_ERR = 60

    def __init__(self, glb_path: Path):
        self.path = Path(glb_path)
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.stats: dict[str, Any] = {}
        self.j: dict = {}
        self.buffers: list[bytes | None] = []
        self._acc_cache: dict[int, np.ndarray | None] = {}

    def err(self, msg: str) -> None:
        if len(self.errors) < self.MAX_ERR:
            self.errors.append(msg)
        elif len(self.errors) == self.MAX_ERR:
            self.errors.append("... further errors suppressed")

    def warn(self, msg: str) -> None:
        if len(self.warnings) < 40:
            self.warnings.append(msg)

    # ---- helpers
    def _idx(self, arr_name: str, i: Any, where: str) -> bool:
        arr = self.j.get(arr_name, [])
        if not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(arr):
            self.err(f"{where}: index {i!r} not in {arr_name}[0..{len(arr) - 1}]")
            return False
        return True

    def run(self) -> dict:
        try:
            self.j, binchunk, cerrs = parse_glb(self.path)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "errors": [f"{type(e).__name__}: {e}"], "warnings": [], "stats": {}}
        self.errors.extend(cerrs)
        j = self.j
        a = j.get("asset")
        if not isinstance(a, dict) or a.get("version") != "2.0":
            self.err(f"asset.version must be '2.0', got {a!r}")
        self._check_extensions()
        self._load_buffers(binchunk)
        self._check_buffer_views()
        self._check_accessors()
        self._check_images_textures_materials()
        self._check_meshes()
        self._check_nodes_scenes_skins()
        self._check_animations()
        self.stats.update(
            {k: len(j.get(k, [])) for k in
             ("scenes", "nodes", "meshes", "materials", "textures", "images", "samplers", "skins",
              "animations", "accessors", "bufferViews", "buffers")}
        )
        return {"ok": not self.errors, "errors": self.errors, "warnings": self.warnings, "stats": self.stats}

    # ---- extensions
    def _check_extensions(self) -> None:
        j = self.j
        used = j.get("extensionsUsed", [])
        req = j.get("extensionsRequired", [])
        found: set[str] = set()
        _collect_extension_names(j, found)
        for e in sorted(found - set(used)):
            self.err(f"extension {e} is used in the file but not declared in extensionsUsed")
        for e in req:
            if e not in used:
                self.err(f"extensionsRequired lists {e} which is not in extensionsUsed")
        for e in used:
            if e not in found:
                self.warn(f"extensionsUsed declares {e} but nothing uses it")
            if e not in _KNOWN_EXT:
                self.warn(f"extension {e} is not a registered/known extension (validator cannot check it)")
        self.stats["extensionsUsed"] = list(used)
        self.stats["extensionsRequired"] = list(req)
        self.compressed = bool({"KHR_draco_mesh_compression", "EXT_meshopt_compression"} & set(used))

    # ---- buffers
    def _load_buffers(self, binchunk: bytes | None) -> None:
        for i, b in enumerate(self.j.get("buffers", [])):
            bl = b.get("byteLength")
            if not isinstance(bl, int) or bl < 1:
                self.err(f"buffers[{i}].byteLength invalid: {bl!r}")
                self.buffers.append(None)
                continue
            uri = b.get("uri")
            data: bytes | None
            if uri is None:
                if i != 0:
                    self.err(f"buffers[{i}] has no uri but only buffer 0 may use the GLB BIN chunk")
                    data = None
                elif binchunk is None:
                    self.err("buffers[0] has no uri but the GLB has no BIN chunk")
                    data = None
                else:
                    data = binchunk
            elif uri.startswith("data:"):
                try:
                    data = base64.b64decode(uri.split(",", 1)[1])
                except Exception as e:  # noqa: BLE001
                    self.err(f"buffers[{i}] data URI does not decode: {e}")
                    data = None
            else:
                p = self.path.parent / uri
                if not p.exists():
                    self.err(f"buffers[{i}] external file missing: {uri}")
                    data = None
                else:
                    data = p.read_bytes()
            if data is not None:
                if len(data) < bl:
                    self.err(f"buffers[{i}].byteLength {bl} > data available {len(data)}")
                    data = None
                elif len(data) - bl >= 4 and i == 0 and uri is None:
                    self.err(f"BIN chunk {len(data)} bytes but buffers[0].byteLength {bl} (>=4 bytes of slack)")
                    data = data[:bl]
                else:
                    data = data[:bl]
            self.buffers.append(data)

    def _check_buffer_views(self) -> None:
        for i, bv in enumerate(self.j.get("bufferViews", [])):
            w = f"bufferViews[{i}]"
            if not self._idx("buffers", bv.get("buffer"), w + ".buffer"):
                continue
            off = bv.get("byteOffset", 0)
            ln = bv.get("byteLength")
            if not isinstance(ln, int) or ln < 1:
                self.err(f"{w}.byteLength invalid: {ln!r}")
                continue
            blen = self.j["buffers"][bv["buffer"]].get("byteLength", 0)
            if off < 0 or off + ln > blen:
                self.err(f"{w}: range [{off}, {off + ln}) exceeds buffer {bv['buffer']} length {blen}")
            st = bv.get("byteStride")
            if st is not None and (not (4 <= st <= 252) or st % 4):
                self.err(f"{w}.byteStride {st} must be a multiple of 4 in [4, 252]")
            tg = bv.get("target")
            if tg is not None and tg not in (34962, 34963):
                self.err(f"{w}.target {tg} is not 34962/34963")

    # ---- accessors
    def _check_accessors(self) -> None:
        for i, ac in enumerate(self.j.get("accessors", [])):
            arr = self.read_accessor(i)
            if arr is None:
                continue
            w = f"accessors[{i}]"
            if arr.dtype.kind == "f" and arr.size:
                nbad = int((~np.isfinite(arr)).sum())
                if nbad:
                    self.err(f"{w}: {nbad} NaN/Inf values")
                    continue
            self._check_minmax(i, ac, arr)

    def _check_minmax(self, i: int, ac: dict, arr: np.ndarray) -> None:
        w = f"accessors[{i}]"
        for key, fn in (("min", np.min), ("max", np.max)):
            declared = ac.get(key)
            if declared is None or arr.size == 0:
                continue
            if len(declared) != arr.shape[-1] if arr.ndim > 1 else len(declared) != 1:
                self.err(f"{w}.{key} has {len(declared)} entries, accessor has {arr.shape[-1]} components")
                continue
            actual = fn(arr.reshape(-1, arr.shape[-1]).astype(np.float64), axis=0)
            tol = 1e-5 + 1e-5 * np.abs(actual)
            if ac.get("componentType") != 5126:
                tol = 0
            bad = np.abs(np.asarray(declared, dtype=np.float64) - actual) > tol
            if bad.any():
                self.err(f"{w}.{key} {list(declared)} does not match data {actual.tolist()}")

    def read_accessor(self, i: int) -> np.ndarray | None:
        if i in self._acc_cache:
            return self._acc_cache[i]
        self._acc_cache[i] = None
        accs = self.j.get("accessors", [])
        if i < 0 or i >= len(accs):
            return None
        ac = accs[i]
        w = f"accessors[{i}]"
        ct, typ, cnt = ac.get("componentType"), ac.get("type"), ac.get("count")
        if ct not in _COMP:
            self.err(f"{w}.componentType {ct!r} invalid")
            return None
        if typ not in _NCOMP:
            self.err(f"{w}.type {typ!r} invalid")
            return None
        if not isinstance(cnt, int) or cnt < 1:
            self.err(f"{w}.count {cnt!r} must be >= 1")
            return None
        if ac.get("normalized") and ct in (5125, 5126):
            self.err(f"{w}.normalized is not allowed for componentType {ct}")
        code, csz = _COMP[ct]
        nc = _NCOMP[typ]
        esize = csz * nc
        if "bufferView" not in ac:
            if "sparse" not in ac:
                if not self.compressed:
                    self.warn(f"{w} has neither bufferView nor sparse (all zeros per spec)")
            base = np.zeros((cnt, nc), dtype="<" + code)
        else:
            if not self._idx("bufferViews", ac["bufferView"], w + ".bufferView"):
                return None
            bv = self.j["bufferViews"][ac["bufferView"]]
            buf = self.buffers[bv["buffer"]] if bv.get("buffer", -1) < len(self.buffers) else None
            if buf is None:
                return None
            stride = bv.get("byteStride") or esize
            if bv.get("byteStride") is not None and stride < esize:
                self.err(f"{w}: bufferView byteStride {stride} < element size {esize}")
                return None
            off = ac.get("byteOffset", 0)
            if off % csz:
                self.err(f"{w}.byteOffset {off} not a multiple of component size {csz}")
            need = off + stride * (cnt - 1) + esize
            if need > bv["byteLength"]:
                self.err(f"{w}: needs {need} bytes but bufferView[{ac['bufferView']}] has {bv['byteLength']}")
                return None
            start = bv.get("byteOffset", 0) + off
            raw = np.frombuffer(buf, dtype=np.uint8, count=stride * (cnt - 1) + esize, offset=start)
            if stride == esize:
                base = raw.view("<" + code).reshape(cnt, nc).copy()
            else:
                pad = np.zeros(stride * cnt, dtype=np.uint8)
                pad[: raw.size] = raw
                base = pad.reshape(cnt, stride)[:, :esize].copy().view("<" + code).reshape(cnt, nc)
        sp = ac.get("sparse")
        if sp:
            try:
                sc = sp["count"]
                ib, vb = sp["indices"], sp["values"]
                ict = ib["componentType"]
                if ict not in (5121, 5123, 5125):
                    self.err(f"{w}.sparse.indices.componentType {ict} invalid")
                else:
                    ibv, vbv = self.j["bufferViews"][ib["bufferView"]], self.j["bufferViews"][vb["bufferView"]]
                    icode, isz = _COMP[ict]
                    ia = np.frombuffer(self.buffers[ibv["buffer"]], dtype="<" + icode, count=sc,
                                       offset=ibv.get("byteOffset", 0) + ib.get("byteOffset", 0))
                    va = np.frombuffer(self.buffers[vbv["buffer"]], dtype="<" + code, count=sc * nc,
                                       offset=vbv.get("byteOffset", 0) + vb.get("byteOffset", 0)).reshape(sc, nc)
                    if sc and (ia.max() >= cnt):
                        self.err(f"{w}.sparse index {int(ia.max())} >= count {cnt}")
                    elif sc and np.any(np.diff(ia.astype(np.int64)) <= 0):
                        self.err(f"{w}.sparse indices are not strictly increasing")
                    else:
                        base[ia] = va
            except Exception as e:  # noqa: BLE001
                self.err(f"{w}.sparse invalid: {type(e).__name__}: {e}")
        self._acc_cache[i] = base
        return base

    # ---- images / textures / materials
    def _check_images_textures_materials(self) -> None:
        j = self.j
        for i, im in enumerate(j.get("images", [])):
            w = f"images[{i}]"
            has_bv, has_uri = "bufferView" in im, "uri" in im
            if has_bv == has_uri:
                self.err(f"{w}: exactly one of uri / bufferView required")
                continue
            blob: bytes | None = None
            if has_bv:
                if not self._idx("bufferViews", im["bufferView"], w + ".bufferView"):
                    continue
                if "mimeType" not in im:
                    self.err(f"{w}: mimeType required with bufferView")
                bv = j["bufferViews"][im["bufferView"]]
                buf = self.buffers[bv["buffer"]]
                if buf is not None:
                    o = bv.get("byteOffset", 0)
                    blob = buf[o: o + bv["byteLength"]]
            elif im["uri"].startswith("data:"):
                try:
                    blob = base64.b64decode(im["uri"].split(",", 1)[1])
                except Exception as e:  # noqa: BLE001
                    self.err(f"{w} data URI does not decode: {e}")
            else:
                p = self.path.parent / im["uri"]
                if p.exists():
                    blob = p.read_bytes()
                else:
                    self.err(f"{w} external file missing: {im['uri']}")
            if blob is not None:
                mt = im.get("mimeType")
                sig = "png" if blob[:8] == b"\x89PNG\r\n\x1a\n" else "jpeg" if blob[:3] == b"\xff\xd8\xff" else \
                    "webp" if blob[:4] == b"RIFF" and blob[8:12] == b"WEBP" else "ktx2" if blob[:4] == b"\xabKTX" else "?"
                if mt and {"image/png": "png", "image/jpeg": "jpeg", "image/webp": "webp",
                           "image/ktx2": "ktx2"}.get(mt, "?") != sig:
                    self.err(f"{w}: mimeType {mt} does not match image data signature ({sig})")
                if sig in ("png", "jpeg", "webp"):
                    try:
                        import io
                        from PIL import Image
                        with Image.open(io.BytesIO(blob)) as pim:
                            pim.load()
                            self.stats.setdefault("image_sizes", []).append(list(pim.size))
                    except Exception as e:  # noqa: BLE001
                        self.err(f"{w}: image does not decode: {type(e).__name__}: {e}")
                elif sig == "?":
                    self.err(f"{w}: unrecognised image data")
        for i, t in enumerate(j.get("textures", [])):
            w = f"textures[{i}]"
            src = t.get("source")
            exts = t.get("extensions", {})
            ext_src = [e.get("source") for e in exts.values() if isinstance(e, dict) and "source" in e]
            if src is None and not ext_src:
                self.warn(f"{w} has no source")
            for s in ([src] if src is not None else []) + ext_src:
                self._idx("images", s, w + ".source")
            if "sampler" in t:
                self._idx("samplers", t["sampler"], w + ".sampler")
        for i, m in enumerate(j.get("materials", [])):
            w = f"materials[{i}]({m.get('name', '')})"

            def tex(info: Any, wh: str) -> None:
                if not isinstance(info, dict):
                    return
                if self._idx("textures", info.get("index"), wh + ".index"):
                    pass
                if info.get("texCoord", 0) < 0:
                    self.err(f"{wh}.texCoord negative")

            pbr = m.get("pbrMetallicRoughness", {})
            tex(pbr.get("baseColorTexture"), w + ".baseColorTexture")
            tex(pbr.get("metallicRoughnessTexture"), w + ".metallicRoughnessTexture")
            tex(m.get("normalTexture"), w + ".normalTexture")
            tex(m.get("occlusionTexture"), w + ".occlusionTexture")
            tex(m.get("emissiveTexture"), w + ".emissiveTexture")
            for en, ev in m.get("extensions", {}).items():
                if isinstance(ev, dict):
                    for k, v in ev.items():
                        if k.endswith("Texture") and isinstance(v, dict) and "index" in v:
                            tex(v, f"{w}.extensions.{en}.{k}")
            if m.get("alphaMode", "OPAQUE") not in ("OPAQUE", "MASK", "BLEND"):
                self.err(f"{w}.alphaMode {m.get('alphaMode')!r} invalid")
            for k in ("baseColorFactor",):
                v = pbr.get(k)
                if v is not None and (len(v) != 4 or any(not (0 <= x <= 1) for x in v)):
                    self.err(f"{w}.{k} must be 4 values in [0,1]: {v}")
            for k in ("metallicFactor", "roughnessFactor"):
                v = pbr.get(k)
                if v is not None and not (0 <= v <= 1):
                    self.err(f"{w}.{k} {v} outside [0,1]")

    # ---- meshes
    def _check_meshes(self) -> None:
        j = self.j
        self.mesh_targets: dict[int, int] = {}
        self.mesh_max_joint: dict[int, int] = {}
        tot_v = tot_t = 0
        for mi, mesh in enumerate(j.get("meshes", [])):
            nprims = mesh.get("primitives", [])
            if not nprims:
                self.err(f"meshes[{mi}] has no primitives")
            ntarg_all = {len(p.get("targets", [])) for p in nprims}
            if len(ntarg_all) > 1:
                self.err(f"meshes[{mi}] primitives have differing morph target counts {sorted(ntarg_all)}")
            self.mesh_targets[mi] = max(ntarg_all) if ntarg_all else 0
            if "weights" in mesh and len(mesh["weights"]) != self.mesh_targets[mi]:
                self.err(f"meshes[{mi}].weights has {len(mesh['weights'])} entries, {self.mesh_targets[mi]} targets")
            maxj = -1
            for pi, p in enumerate(nprims):
                w = f"meshes[{mi}].primitives[{pi}]"
                attrs = p.get("attributes", {})
                if "POSITION" not in attrs:
                    self.err(f"{w} has no POSITION")
                mode = p.get("mode", 4)
                counts = {}
                for name, ai in attrs.items():
                    if not self._idx("accessors", ai, f"{w}.attributes.{name}"):
                        continue
                    ac = j["accessors"][ai]
                    counts[name] = ac.get("count")
                    typ = ac.get("type")
                    want = {"POSITION": "VEC3", "NORMAL": "VEC3", "TANGENT": "VEC4"}.get(name)
                    if want is None:
                        if re.fullmatch(r"TEXCOORD_\d+", name):
                            want = "VEC2"
                        elif re.fullmatch(r"(JOINTS|WEIGHTS)_\d+", name):
                            want = "VEC4"
                    if want and typ != want:
                        self.err(f"{w}.{name} accessor type {typ} must be {want}")
                    if name == "POSITION" and ("min" not in ac or "max" not in ac):
                        self.err(f"{w}.POSITION accessor {ai} must define min and max")
                    if name.startswith(("NORMAL", "TANGENT")) or name.startswith("POSITION"):
                        if ac.get("componentType") != 5126 and "KHR_mesh_quantization" not in j.get("extensionsUsed", []):
                            self.err(f"{w}.{name} must be FLOAT without KHR_mesh_quantization")
                    if name.startswith("JOINTS_") and ac.get("componentType") not in (5121, 5123):
                        self.err(f"{w}.{name} componentType must be UNSIGNED_BYTE/SHORT")
                if len(set(c for c in counts.values() if c)) > 1:
                    self.err(f"{w}: attribute counts differ {counts}")
                vcount = counts.get("POSITION") or 0
                tot_v += vcount
                # normals
                if "NORMAL" in attrs:
                    n = self.read_accessor(attrs["NORMAL"])
                    if n is not None and n.dtype.kind == "f" and n.size:
                        ln = np.linalg.norm(n.astype(np.float64), axis=1)
                        bad = int((np.abs(ln - 1) > 0.01).sum())
                        if bad:
                            self.warn(f"{w}: {bad} NORMAL vectors are not unit length (|n-1|>0.01)")
                # indices
                if "indices" in p:
                    if self._idx("accessors", p["indices"], w + ".indices"):
                        ia = j["accessors"][p["indices"]]
                        if ia.get("type") != "SCALAR" or ia.get("componentType") not in (5121, 5123, 5125):
                            self.err(f"{w}.indices must be SCALAR unsigned byte/short/int")
                        idx = self.read_accessor(p["indices"])
                        if idx is not None and idx.size and vcount:
                            mx = int(idx.max())
                            if mx >= vcount:
                                self.err(f"{w}: index {mx} >= vertex count {vcount}")
                            if ia.get("componentType") == 5125 and mx == 4294967295:
                                self.err(f"{w}: primitive restart index 0xFFFFFFFF used")
                            if ia.get("componentType") == 5121 and mx == 255 or \
                               ia.get("componentType") == 5123 and mx == 65535:
                                self.err(f"{w}: primitive restart index used")
                        n_el = ia.get("count", 0)
                    else:
                        n_el = 0
                else:
                    n_el = vcount
                if mode == 4:
                    if n_el % 3:
                        self.err(f"{w}: TRIANGLES element count {n_el} not divisible by 3")
                    tot_t += n_el // 3
                    if "indices" in p and n_el and vcount:
                        ix = self.read_accessor(p["indices"])
                        if ix is not None:
                            t = ix.reshape(-1, 3)[: n_el // 3]
                            degen = int(((t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | (t[:, 0] == t[:, 2])).sum())
                            if degen:
                                self.warn(f"{w}: {degen} degenerate triangles")
                            unused = vcount - np.unique(ix).size
                            if unused > 0:
                                self.warn(f"{w}: {unused} vertices are never referenced by indices")
                elif mode not in (0, 1, 2, 3, 5, 6):
                    self.err(f"{w}.mode {mode} invalid")
                if "material" in p:
                    self._idx("materials", p["material"], w + ".material")
                # skinning attributes
                self._check_skin_attrs(w, attrs, vcount, mi)
                # morph targets
                for ti, tg in enumerate(p.get("targets", [])):
                    for name, ai in tg.items():
                        if self._idx("accessors", ai, f"{w}.targets[{ti}].{name}"):
                            if j["accessors"][ai].get("count") != vcount:
                                self.err(f"{w}.targets[{ti}].{name} count {j['accessors'][ai].get('count')} != {vcount}")
                            if name not in attrs:
                                self.err(f"{w}.targets[{ti}].{name} is not an attribute of the base primitive")
                maxj = max(maxj, self.mesh_max_joint.get(mi, -1))
            names = mesh.get("extras", {}).get("targetNames") if isinstance(mesh.get("extras"), dict) else None
            if names is not None and len(names) != self.mesh_targets[mi]:
                self.warn(f"meshes[{mi}].extras.targetNames has {len(names)} names for {self.mesh_targets[mi]} targets")
        self.stats["vertices"] = tot_v
        self.stats["triangles"] = tot_t
        self.stats["morph_targets_total"] = sum(self.mesh_targets.values())

    def _check_skin_attrs(self, w: str, attrs: dict, vcount: int, mi: int) -> None:
        sets_j = sorted(int(k.split("_")[1]) for k in attrs if k.startswith("JOINTS_"))
        sets_w = sorted(int(k.split("_")[1]) for k in attrs if k.startswith("WEIGHTS_"))
        if sets_j != sets_w:
            self.err(f"{w}: JOINTS_n sets {sets_j} do not match WEIGHTS_n sets {sets_w}")
            return
        if not sets_j:
            return
        if sets_j != list(range(len(sets_j))):
            self.err(f"{w}: JOINTS/WEIGHTS set numbers {sets_j} are not contiguous from 0")
        total = np.zeros(vcount, dtype=np.float64)
        maxj = -1
        for s in sets_j:
            wa = self.read_accessor(attrs[f"WEIGHTS_{s}"])
            ja = self.read_accessor(attrs[f"JOINTS_{s}"])
            wacc = self.j["accessors"][attrs[f"WEIGHTS_{s}"]]
            if wa is None or ja is None:
                return
            wf = wa.astype(np.float64)
            ct = wacc.get("componentType")
            if ct == 5121:
                wf /= 255.0
            elif ct == 5123:
                wf /= 65535.0
            elif ct != 5126:
                self.err(f"{w}.WEIGHTS_{s} componentType {ct} invalid")
                return
            if ct in (5121, 5123) and not wacc.get("normalized"):
                self.err(f"{w}.WEIGHTS_{s} integer weights must be normalized:true")
            if (wf < -1e-6).any():
                self.err(f"{w}.WEIGHTS_{s} has negative weights")
            total += wf.sum(axis=1)
            maxj = max(maxj, int(ja.max()) if ja.size else -1)
        # 8-bit normalized weights quantise: allow 4/255 slack, 16-bit ~1e-4, float 1e-3
        ct0 = self.j["accessors"][attrs["WEIGHTS_0"]].get("componentType")
        tol = {5121: 4 / 255.0, 5123: 4 / 65535.0}.get(ct0, 1e-3)
        dev = np.abs(total - 1.0)
        bad = dev > tol
        nbad = int(bad.sum())
        if nbad:
            worst = int(dev.argmax())
            nz = int((total < 1e-6).sum())
            self.err(f"{w}: {nbad}/{vcount} vertices have joint weights not summing to 1 "
                     f"(tol {tol:.4g}; worst vertex {worst}: sum={total[worst]:.6f}; {nz} with zero total)")
        self.stats.setdefault("max_weight_sum_dev", 0.0)
        self.stats["max_weight_sum_dev"] = max(self.stats["max_weight_sum_dev"], float(dev.max()) if dev.size else 0)
        self.mesh_max_joint[mi] = max(self.mesh_max_joint.get(mi, -1), maxj)

    # ---- nodes, scenes, skins
    def _check_nodes_scenes_skins(self) -> None:
        j = self.j
        nodes = j.get("nodes", [])
        parent: dict[int, int] = {}
        for i, n in enumerate(nodes):
            w = f"nodes[{i}]({n.get('name', '')})"
            for c in n.get("children", []):
                if self._idx("nodes", c, w + ".children"):
                    if c in parent:
                        self.err(f"{w}: child {c} already has parent {parent[c]}")
                    parent[c] = i
            if "mesh" in n:
                self._idx("meshes", n["mesh"], w + ".mesh")
            if "skin" in n:
                if self._idx("skins", n["skin"], w + ".skin") and "mesh" not in n:
                    self.err(f"{w} has skin but no mesh")
            if "camera" in n:
                self._idx("cameras", n["camera"], w + ".camera")
            if "matrix" in n and ("translation" in n or "rotation" in n or "scale" in n):
                self.err(f"{w}: matrix and TRS both present")
            for k, ln in (("matrix", 16), ("translation", 3), ("rotation", 4), ("scale", 3)):
                v = n.get(k)
                if v is not None:
                    if len(v) != ln:
                        self.err(f"{w}.{k} has {len(v)} values, expected {ln}")
                    elif any(not math.isfinite(x) for x in v):
                        self.err(f"{w}.{k} contains NaN/Inf")
            r = n.get("rotation")
            if r and len(r) == 4 and abs(math.sqrt(sum(x * x for x in r)) - 1) > 1e-3:
                self.err(f"{w}.rotation quaternion not unit length: {r}")
            if "weights" in n and "mesh" in n and 0 <= n["mesh"] < len(j.get("meshes", [])):
                if len(n["weights"]) != self.mesh_targets.get(n["mesh"], 0):
                    self.err(f"{w}.weights length {len(n['weights'])} != mesh morph targets {self.mesh_targets.get(n['mesh'], 0)}")
        # cycles
        for i in range(len(nodes)):
            seen, k = set(), i
            while k in parent:
                if k in seen:
                    self.err(f"node hierarchy cycle through node {i}")
                    break
                seen.add(k)
                k = parent[k]
        scenes = j.get("scenes", [])
        if "scene" in j:
            self._idx("scenes", j["scene"], "scene")
        for i, s in enumerate(scenes):
            for nd in s.get("nodes", []):
                if self._idx("nodes", nd, f"scenes[{i}].nodes") and nd in parent:
                    self.err(f"scenes[{i}] root node {nd} also has a parent")
        reach: set[int] = set()
        stack = [n for s in scenes for n in s.get("nodes", []) if 0 <= n < len(nodes)]
        while stack:
            k = stack.pop()
            if k in reach:
                continue
            reach.add(k)
            stack.extend(c for c in nodes[k].get("children", []) if 0 <= c < len(nodes))
        orphan = len(nodes) - len(reach)
        if orphan:
            self.warn(f"{orphan} nodes are not reachable from any scene")
        maxjoints = 0
        for i, s in enumerate(j.get("skins", [])):
            w = f"skins[{i}]({s.get('name', '')})"
            joints = s.get("joints", [])
            if not joints:
                self.err(f"{w}.joints empty")
            maxjoints = max(maxjoints, len(joints))
            if len(set(joints)) != len(joints):
                self.err(f"{w}.joints has duplicates")
            for jn in joints:
                self._idx("nodes", jn, w + ".joints")
            if "skeleton" in s:
                self._idx("nodes", s["skeleton"], w + ".skeleton")
            if "inverseBindMatrices" in s:
                if self._idx("accessors", s["inverseBindMatrices"], w + ".inverseBindMatrices"):
                    ia = j["accessors"][s["inverseBindMatrices"]]
                    if ia.get("type") != "MAT4" or ia.get("componentType") != 5126:
                        self.err(f"{w}.inverseBindMatrices must be MAT4 FLOAT")
                    if ia.get("count") != len(joints):
                        self.err(f"{w}.inverseBindMatrices count {ia.get('count')} != joints {len(joints)}")
                    ibm = self.read_accessor(s["inverseBindMatrices"])
                    if ibm is not None and ibm.size:
                        m = ibm.reshape(-1, 4, 4)
                        if np.abs(m[:, :, 3] - np.array([0, 0, 0, 1])).max() > 1e-4:
                            self.err(f"{w}.inverseBindMatrices have a non-affine bottom row")
                        det = np.linalg.det(m[:, :3, :3].astype(np.float64))
                        if (np.abs(det) < 1e-12).any():
                            self.err(f"{w}.inverseBindMatrices contain singular matrices")
        # JOINTS indices vs skin of the nodes that use the mesh
        for ni, n in enumerate(nodes):
            if "mesh" in n and "skin" in n and 0 <= n["skin"] < len(j.get("skins", [])) and \
                    0 <= n["mesh"] < len(j.get("meshes", [])):
                nj = len(j["skins"][n["skin"]].get("joints", []))
                mx = self.mesh_max_joint.get(n["mesh"], -1)
                if mx >= nj:
                    self.err(f"nodes[{ni}]: mesh {n['mesh']} references joint index {mx} but skin {n['skin']} has {nj} joints")
        for ni, n in enumerate(nodes):
            if "mesh" in n and "skin" not in n and self.mesh_max_joint.get(n["mesh"], -1) >= 0:
                self.warn(f"nodes[{ni}]: mesh has JOINTS_0 but node has no skin (attributes ignored)")
        self.stats["max_joints_per_skin"] = maxjoints

    # ---- animations
    def _check_animations(self) -> None:
        j = self.j
        for ai, an in enumerate(j.get("animations", [])):
            w = f"animations[{ai}]({an.get('name', '')})"
            samplers = an.get("samplers", [])
            if not an.get("channels"):
                self.err(f"{w} has no channels")
            for si, s in enumerate(samplers):
                interp = s.get("interpolation", "LINEAR")
                if interp not in ("LINEAR", "STEP", "CUBICSPLINE"):
                    self.err(f"{w}.samplers[{si}].interpolation {interp!r} invalid")
                ok = self._idx("accessors", s.get("input"), f"{w}.samplers[{si}].input") & \
                    self._idx("accessors", s.get("output"), f"{w}.samplers[{si}].output")
                if not ok:
                    continue
                ia = j["accessors"][s["input"]]
                if ia.get("type") != "SCALAR" or ia.get("componentType") != 5126:
                    self.err(f"{w}.samplers[{si}].input must be SCALAR FLOAT")
                if "min" not in ia or "max" not in ia:
                    self.err(f"{w}.samplers[{si}].input accessor must define min/max")
                t = self.read_accessor(s["input"])
                if t is not None and t.size:
                    tv = t.reshape(-1)
                    if tv[0] < 0:
                        self.err(f"{w}.samplers[{si}] first keyframe time {tv[0]} < 0")
                    if np.any(np.diff(tv) <= 0):
                        self.err(f"{w}.samplers[{si}] keyframe times not strictly increasing")
                oc = j["accessors"][s["output"]].get("count", 0)
                need = ia.get("count", 0) * (3 if interp == "CUBICSPLINE" else 1)
                for ch in an.get("channels", []):
                    if ch.get("sampler") == si:
                        path = ch.get("target", {}).get("path")
                        if path == "weights":
                            nd = ch["target"].get("node")
                            if isinstance(nd, int) and 0 <= nd < len(j.get("nodes", [])) and "mesh" in j["nodes"][nd]:
                                nt = self.mesh_targets.get(j["nodes"][nd]["mesh"], 0)
                                need_w = need * nt
                                if oc != need_w:
                                    self.err(f"{w}.samplers[{si}] weights output count {oc} != {need_w} "
                                             f"(keys*targets, {interp})")
                            break
                        if oc != need:
                            self.err(f"{w}.samplers[{si}] output count {oc} != {need} (input count, {interp})")
                        break
            for ci, ch in enumerate(an.get("channels", [])):
                cw = f"{w}.channels[{ci}]"
                sa = ch.get("sampler")
                if not isinstance(sa, int) or not (0 <= sa < len(samplers)):
                    self.err(f"{cw}.sampler {sa!r} not in samplers[0..{len(samplers) - 1}]")
                tg = ch.get("target", {})
                if tg.get("path") not in ("translation", "rotation", "scale", "weights", "pointer"):
                    self.err(f"{cw}.target.path {tg.get('path')!r} invalid")
                if tg.get("path") != "pointer" and "node" in tg:
                    self._idx("nodes", tg["node"], cw + ".target.node")
                elif tg.get("path") != "pointer":
                    self.err(f"{cw}.target.node missing")
            keys = [(c.get("target", {}).get("node"), c.get("target", {}).get("path")) for c in an.get("channels", [])]
            if len(keys) != len(set(keys)):
                self.err(f"{w}: two channels target the same node+path")


def validate_glb(glb_path: str | Path) -> dict:
    """Strict standalone glTF 2.0 validation of a .glb. Returns {ok, errors, warnings, stats}."""
    return _Validator(Path(glb_path)).run()


# --------------------------------------------------------------------------------------
# 2. Node + three.js GLTFLoader
# --------------------------------------------------------------------------------------

_THREE_JS = r"""
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';
import { register } from 'node:module';
const [,, threeDir, glb] = process.argv;
const warnings = [];
const origWarn = console.warn, origErr = console.error;
console.warn = (...a) => warnings.push(a.map(String).join(' '));
console.error = (...a) => warnings.push('console.error: ' + a.map(String).join(' '));
// --- minimal browser shims (three's GLTFLoader needs FileReader/createImageBitmap for textures)
globalThis.self = globalThis;
if (typeof globalThis.createImageBitmap === 'undefined') {
  globalThis.createImageBitmap = async (blob) => ({ width: 1, height: 1, close() {} });
  globalThis.__shimmedBitmap = true;
}
if (typeof globalThis.FileReader === 'undefined') {
  globalThis.FileReader = class {
    readAsArrayBuffer(b) { b.arrayBuffer().then(r => { this.result = r; this.onloadend && this.onloadend({target: this}); this.onload && this.onload({target: this}); }); }
    readAsDataURL(b) { b.arrayBuffer().then(r => { this.result = 'data:' + (b.type||'') + ';base64,' + Buffer.from(r).toString('base64'); this.onloadend && this.onloadend({target: this}); this.onload && this.onload({target: this}); }); }
  };
}
const out = { ok: false, errors: [], warnings, stats: {} };
try {
  // GLTFLoader imports the bare specifier 'three': map it to the vendored build (no import map in Node).
  const hooks = "export async function resolve(s, c, n) { if (s === 'three') return { url: " +
    JSON.stringify(pathToFileURL(threeDir + '/build/three.module.js').href) + ", shortCircuit: true }; return n(s, c); }";
  register('data:text/javascript,' + encodeURIComponent(hooks), import.meta.url);
  const T = await import(pathToFileURL(threeDir + '/build/three.module.js').href);
  const { GLTFLoader } = await import(pathToFileURL(threeDir + '/examples/jsm/loaders/GLTFLoader.js').href);
  out.stats.three_revision = T.REVISION;
  const buf = fs.readFileSync(glb);
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  const loader = new GLTFLoader();
  const gltf = await new Promise((res, rej) => loader.parse(ab, '', res, e => rej(e instanceof Error ? e : new Error(String(e && e.message || e)))));
  let meshes = 0, skinned = 0, morphMeshes = 0, morphTargets = 0, tris = 0, verts = 0, bones = 0;
  const mats = new Set(), texs = new Set();
  gltf.scene.traverse(o => {
    if (o.isBone) bones++;
    if (o.isMesh) {
      meshes++; if (o.isSkinnedMesh) skinned++;
      const g = o.geometry;
      verts += g.attributes.position.count;
      tris += (g.index ? g.index.count : g.attributes.position.count) / 3;
      if (o.morphTargetInfluences && o.morphTargetInfluences.length) { morphMeshes++; morphTargets += o.morphTargetInfluences.length; }
      for (const m of [].concat(o.material)) { mats.add(m.uuid); for (const k in m) if (m[k] && m[k].isTexture) texs.add(m[k].uuid); }
      for (const k in g.attributes) { const a = g.attributes[k].array; for (let i = 0; i < a.length; i++) if (!Number.isFinite(a[i])) { out.errors.push('non-finite value in geometry attribute ' + k); break; } }
    }
  });
  const j = gltf.parser.json;
  Object.assign(out.stats, { meshes, skinned_meshes: skinned, morph_meshes: morphMeshes, morph_targets_total: morphTargets,
    materials: mats.size, textures_used: texs.size, skins: (j.skins||[]).length, bones, vertices: verts, triangles: tris,
    animations: gltf.animations.length, scenes: gltf.scenes.length, image_decoding: 'shimmed (1x1 bitmap): texture pixels not decoded in Node' });
  out.ok = out.errors.length === 0;
} catch (e) {
  out.errors.push(String(e && e.stack ? e.stack.split('\n').slice(0, 4).join(' | ') : e));
}
process.stdout.write('\n@@RESULT@@' + JSON.stringify(out) + '\n');
"""


def _find_three() -> Path | None:
    here = Path(__file__).resolve()
    roots = [here.parents[2] / "Workbench" / "node_modules" / "three",
             here.parents[2] / "Workbench" / "vendor",
             here.parents[1] / "web" / "node_modules" / "three"]
    for r in roots:
        if (r / "build" / "three.module.js").exists() and (r / "examples/jsm/loaders/GLTFLoader.js").exists():
            return r
        if r.is_dir():
            for c in sorted(r.glob("three*"), reverse=True):
                if (c / "build" / "three.module.js").exists() and (c / "examples/jsm/loaders/GLTFLoader.js").exists():
                    return c
    return None


def check_three(glb_path: Path, out_dir: Path, timeout_s: int = 180) -> dict:
    node = shutil.which("node")
    three = _find_three()
    if not node or not three:
        return {"ok": None, "skipped": True,
                "errors": [], "reason": f"node={node!r} three={three!r} not found"}
    script = out_dir / "_three_load.mjs"
    script.write_text(_THREE_JS, encoding="utf-8")
    try:
        p = subprocess.run([node, str(script), str(three), str(glb_path)], capture_output=True, text=True,
                           timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return {"ok": False, "errors": [f"node timed out after {timeout_s}s"]}
    m = re.search(r"@@RESULT@@(.*)", p.stdout)
    if not m:
        return {"ok": False, "errors": [f"node produced no result (exit {p.returncode}): {(p.stderr or p.stdout)[-600:]}"]}
    res = json.loads(m.group(1))
    res["three_path"] = str(three)
    return res


# --------------------------------------------------------------------------------------
# 3. Blender import / export / re-import
# --------------------------------------------------------------------------------------

_BLENDER_PY = r'''
import bpy, sys, json, os, traceback
import numpy as np
argv = sys.argv[sys.argv.index("--") + 1:]
mode, src, outjson = argv[0], argv[1], argv[2]
exports = argv[3:]  # fbx path, usd path (mode == import_export)
res = {"errors": [], "ops": {}}

def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def do_import(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        r = bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx":
        r = bpy.ops.wm.fbx_import(filepath=path) if hasattr(bpy.ops.wm, "fbx_import") else bpy.ops.import_scene.fbx(filepath=path)
    elif ext in (".usd", ".usdc", ".usda", ".usdz"):
        r = bpy.ops.wm.usd_import(filepath=path)
    else:
        raise RuntimeError("unknown extension " + ext)
    return sorted(r)

def inventory():
    objs = list(bpy.data.objects)
    inv = {"objects": len(objs), "by_type": {}}
    for o in objs:
        inv["by_type"][o.type] = inv["by_type"].get(o.type, 0) + 1
    # Blender's glTF importer adds a helper mesh (bone custom shape "icosphere") that is not part of the asset
    helpers = {pb.custom_shape.name for o in objs if o.type == "ARMATURE" for pb in o.pose.bones if pb.custom_shape}
    inv["importer_helper_meshes_ignored"] = sorted(helpers)
    meshes = [o for o in objs if o.type == "MESH" and o.name not in helpers]
    arms = [o for o in objs if o.type == "ARMATURE"]
    verts = faces = tris = skey = vgroups = 0
    uv_layers = 0
    mats = set()
    keynames = []
    mins = np.array([1e18]*3); maxs = np.array([-1e18]*3)
    seen = set()
    skinned_meshes = 0
    weighted = 0
    for o in meshes:
        me = o.data
        verts += len(me.vertices); faces += len(me.polygons)
        me.calc_loop_triangles(); tris += len(me.loop_triangles)
        uv_layers += len(me.uv_layers)
        if me.shape_keys:
            skey += max(0, len(me.shape_keys.key_blocks) - 1)  # exclude Basis
            keynames += [k.name for k in me.shape_keys.key_blocks[1:]]
        vgroups += len(o.vertex_groups)
        weighted += sum(1 for v in me.vertices if any(g.weight > 0 for g in v.groups))
        if any(m.type == "ARMATURE" for m in o.modifiers) or o.parent in arms:
            skinned_meshes += 1
        for s in o.material_slots:
            if s.material: mats.add(s.material.name)
        if len(me.vertices):
            co = np.empty(len(me.vertices) * 3, dtype=np.float32); me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            M = np.array(o.matrix_world)
            w = co @ M[:3, :3].T + M[:3, 3]
            mins = np.minimum(mins, w.min(axis=0)); maxs = np.maximum(maxs, w.max(axis=0))
    bones = sum(len(a.data.bones) for a in arms)
    inv.update({
        "meshes": len(meshes), "armatures": len(arms), "bones": bones, "vertices": verts, "faces": faces,
        "triangles": tris, "shape_keys": skey, "shape_key_unique_names": len(set(keynames)),
        "materials": len(mats), "material_names": sorted(mats), "vertex_groups": vgroups, "uv_layers": uv_layers,
        "skinned_meshes": skinned_meshes, "weighted_vertices": weighted,
        "images": len([i for i in bpy.data.images if i.name != "Render Result"]),
        "actions": len(bpy.data.actions),
        "bbox_min": [round(float(x), 4) for x in mins] if verts else None,
        "bbox_max": [round(float(x), 4) for x in maxs] if verts else None,
    })
    return inv

try:
    reset()
    res["ops"]["import"] = do_import(src)
    res["inventory"] = inventory()
    inv_helpers = res["inventory"]["importer_helper_meshes_ignored"]
    if mode == "import_export":
        fbx_path, usd_path = exports
        # drop the importer's bone-shape helper mesh so only asset content is exported
        for o in list(bpy.data.objects):
            if o.type == "ARMATURE":
                for pb in o.pose.bones: pb.custom_shape = None
        for n in inv_helpers:
            ob = bpy.data.objects.get(n)
            if ob: bpy.data.objects.remove(ob, do_unlink=True)
        res["exports"] = {}
        for kind, path in (("fbx", fbx_path), ("usd", usd_path)):
            try:
                if os.path.exists(path): os.remove(path)
                if kind == "fbx":
                    r = bpy.ops.export_scene.fbx(filepath=path, use_selection=False, add_leaf_bones=False,
                                                 path_mode="COPY", embed_textures=True, bake_anim=True)
                else:
                    r = bpy.ops.wm.usd_export(filepath=path, export_animation=True, export_armatures=True,
                                              export_shapekeys=True, export_materials=True, export_textures_mode="NEW",
                                              overwrite_textures=True, generate_preview_surface=True)
                res["exports"][kind] = {"ops": sorted(r), "exists": os.path.exists(path),
                                        "bytes": os.path.getsize(path) if os.path.exists(path) else 0}
            except Exception as e:
                res["exports"][kind] = {"error": "%s: %s" % (type(e).__name__, e), "exists": False}
except Exception as e:
    res["errors"].append("%s: %s" % (type(e).__name__, e))
    res["traceback"] = traceback.format_exc()[-1500:]
with open(outjson, "w") as f:
    json.dump(res, f, indent=1)
'''


def _find_blender() -> str | None:
    for var in ("MOPPET_BLENDER", "BLENDER_BIN"):
        v = os.environ.get(var)
        if v and Path(v).exists():
            return v
    w = shutil.which("blender")
    if w:
        return w
    base = Path(r"C:\Program Files\Blender Foundation")
    if base.exists():
        c = sorted(base.glob("Blender */blender.exe"), reverse=True)
        if c:
            return str(c[0])
    return None


def _run_blender(exe: str, script: Path, args: list[str], timeout_s: int = 900) -> tuple[dict, str]:
    cmd = [exe, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script), "--"] + args
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    outjson = Path(args[2])
    log = (p.stdout or "") + (p.stderr or "")
    if not outjson.exists():
        return {"errors": [f"Blender exit {p.returncode}, no result file: {log[-800:]}"]}, log
    res = json.loads(outjson.read_text())
    if p.returncode != 0:
        res.setdefault("errors", []).append(f"Blender exit code {p.returncode}: {log[-500:]}")
    return res, log


_COMPARE_KEYS = ("meshes", "vertices", "faces", "bones", "shape_keys", "materials", "weighted_vertices")

_DROPS = {
    "fbx": "FBX: no glTF/PBR material model (Principled BSDF is approximated; clearcoat/sheen/specular extensions are not "
           "round-tripped); glTF extras/extensions (e.g. extras.moppet) lost; unweighted vertex groups are pruned "
           "(measured on Vela: 795 -> 67 groups, weighted vertex count unchanged); shape keys kept as blend-shape "
           "deformers; bone rolls re-derived; embedded textures can be merged (measured: one image fewer); "
           "leaf bones not added (add_leaf_bones=False).",
    "usd": "USD: materials become UsdPreviewSurface (Principled BSDF clearcoat/sheen/SSS collapse); glTF "
           "extras/extensions and custom properties lost; unweighted vertex groups pruned (measured on Vela: 795 -> 69); "
           "shape keys round-trip via UsdSkel blend shapes, and Blender creates extra Actions on re-import "
           "(measured: 5) to animate them; textures are re-written next to the file.",
}


def _compare(src: dict, dst: dict) -> tuple[bool, dict, list[str]]:
    deltas, errs = {}, []
    for k in _COMPARE_KEYS:
        a, b = src.get(k), dst.get(k)
        deltas[k] = {"source": a, "reimported": b, "match": a == b}
        if a != b:
            errs.append(f"{k}: source {a} != re-imported {b}")
    return not errs, deltas, errs


def check_blender(glb_path: Path, out_dir: Path) -> dict:
    exe = _find_blender()
    if not exe:
        return {"blender_import": {"ok": False, "errors": ["Blender executable not found"]}}
    script = out_dir / "_blender_probe.py"
    script.write_text(_BLENDER_PY, encoding="utf-8")
    fbx, usd = out_dir / "export_check.fbx", out_dir / "export_check.usdc"
    t0 = time.time()
    res, log = _run_blender(exe, script, ["import_export", str(glb_path), str(out_dir / "_blender_src.json"),
                                          str(fbx), str(usd)])
    out: dict[str, Any] = {}
    errs = list(res.get("errors", []))
    inv = res.get("inventory", {})
    if inv and (not inv.get("meshes")):
        errs.append("Blender import produced no mesh objects")
    out["blender_import"] = {"ok": not errs, "errors": errs, "inventory": inv, "operators": res.get("ops"),
                             "blender": exe, "seconds": round(time.time() - t0, 1)}
    if errs:
        out["fbx"] = {"ok": False, "errors": ["skipped: source import failed"]}
        out["usd"] = {"ok": False, "errors": ["skipped: source import failed"]}
        return out
    for kind, path in (("fbx", fbx), ("usd", usd)):
        ex = res.get("exports", {}).get(kind, {})
        entry: dict[str, Any] = {"ok": False, "errors": [], "file": str(path), "bytes": ex.get("bytes", 0),
                                 "dropped_or_changed": _DROPS[kind]}
        if "error" in ex:
            entry["errors"].append(f"export failed: {ex['error']}")
        elif "FINISHED" not in ex.get("ops", []) or not ex.get("exists") or ex.get("bytes", 0) < 100:
            entry["errors"].append(f"export did not finish: {ex}")
        else:
            t1 = time.time()
            rres, _ = _run_blender(exe, script, ["import", str(path), str(out_dir / f"_blender_{kind}.json")])
            entry["reimport_seconds"] = round(time.time() - t1, 1)
            entry["errors"].extend(rres.get("errors", []))
            rinv = rres.get("inventory")
            if rinv:
                entry["reimported_inventory"] = rinv
                same, deltas, derrs = _compare(inv, rinv)
                entry["comparison"] = deltas
                entry["errors"].extend(derrs)
                entry["extra_diffs"] = {k: {"source": inv.get(k), "reimported": rinv.get(k)}
                                        for k in ("triangles", "armatures", "vertex_groups", "uv_layers", "images",
                                                  "actions", "bbox_min", "bbox_max") if inv.get(k) != rinv.get(k)}
        entry["ok"] = not entry["errors"]
        out[kind] = entry
    return out


# --------------------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------------------

def check_exports(glb_path: str | Path, out_dir: str | Path, *, keep_exports: bool = False) -> dict:
    """Run all export/load checks on a .glb. Returns a JSON-serialisable dict.

    {"passed": bool, "checks": {"gltf_spec": {ok, errors, ...}, "three": {...}, "blender_import": {...},
     "fbx": {...}, "usd": {...}}, "failures": [str], "seconds": float}
    ``three.ok`` is None (skipped, not a failure) only when Node or three is not available.
    Set ``keep_exports=True`` (e.g. from make_deliverables) to keep the generated FBX/USD files;
    otherwise temporary round-trip exports (~96 MB/run) are cleaned up after verification (W-305).
    """
    t0 = time.time()
    glb, out = Path(glb_path), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks: dict[str, Any] = {}
    if not glb.exists():
        checks["gltf_spec"] = {"ok": False, "errors": [f"file not found: {glb}"]}
    else:
        t = time.time()
        checks["gltf_spec"] = validate_glb(glb)
        checks["gltf_spec"]["seconds"] = round(time.time() - t, 1)
    if glb.exists():
        t = time.time()
        checks["three"] = check_three(glb, out)
        checks["three"]["seconds"] = round(time.time() - t, 1)
        checks.update(check_blender(glb, out))
        if not keep_exports:
            import shutil as _shutil
            for fname in ("export_check.fbx", "export_check.usdc", "_export_check.py", "_import_check.py"):
                p = out / fname
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            tex_d = out / "textures"
            if tex_d.exists() and tex_d.is_dir():
                _shutil.rmtree(tex_d, ignore_errors=True)
    else:
        for k in ("three", "blender_import", "fbx", "usd"):
            checks[k] = {"ok": False, "errors": ["skipped: input file missing"]}
    failures = [f"{k}: {e}" for k, v in checks.items() if v.get("ok") is False for e in (v.get("errors") or ["failed"])]
    return {"passed": not failures, "checks": checks, "failures": failures,
            "input": str(glb), "out_dir": str(out), "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    r = check_exports(sys.argv[1], sys.argv[2])
    (Path(sys.argv[2]) / "export_checks.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(json.dumps({"passed": r["passed"], "seconds": r["seconds"],
                      "checks": {k: v.get("ok") for k, v in r["checks"].items()}, "failures": r["failures"]}, indent=2))
    sys.exit(0 if r["passed"] else 1)

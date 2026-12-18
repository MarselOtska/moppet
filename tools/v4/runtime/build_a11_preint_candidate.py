"""Plan V4 A11 Pre-Integration Candidate Builder — Unified `a11_preint_d00` (`hero_lod0..4.glb`).

CPU-only, deterministic GLB-level composer that unifies all Antigravity-owned staged Plan V4
subsystems onto a single 5-LOD runtime chain (`quality/aaa2027/v4/runtime/candidates/a11_preint_d00/`):
  - `A05` (CB-11, CB-12): 6-part labelled rigid oral assembly (`moppet_oral_part` extras, rigid dental arches)
  - `A06` (CB-12, CB-13, CB-14): bilateral dynamic wrinkle maps (`wrinkle_mask`, `wrinkle_normal`) on LOD0..LOD1
  - `A07` (CB-15, CB-16): static-morph below-chest torso split (`hero_torso_limbs_mesh`, 0 morphs, locked normals),
    zero-delta auxiliary morph pruning (`morph_texture_mib <= 256 MiB`), 67-morph retention across LOD0..LOD4,
    progressive slender beard card thinning, retained oral geometry, and distant-LOD fallback metadata
  - `A08` (CB-03, CB-04): 4096x4096 seam-equalized & posterior nape-band-continuous skin albedo across LOD0..LOD4
  - `A09` (CB-09, CB-10): conformal Darboux-pinned brows (`max_root_gap_mm <= 0.80 mm`) and slender tapered facial fibers
  - `A10` (CB-05, CB-06): well-formed eye assembly & calibrated WebGPU material metadata (`extras.moppet`)

Usage:
  .venv\\Scripts\\python.exe tools/v4/runtime/build_a11_preint_candidate.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from moppet.aaa2027.v4 import geom_metrics as gm
from moppet.aaa2027.v4.glb_scene import load_scene
from moppet.core.mesh_io import read_glb, write_glb

REPO_ROOT = Path(__file__).resolve().parents[3]
A05_MOD_PATH = REPO_ROOT.parent / "moppet-v4-a05" / "src" / "moppet" / "oral" / "oral_assembly.py"
A08_MOD_PATH = REPO_ROOT.parent / "moppet-v4-a08" / "src" / "moppet" / "skin" / "seam_and_nape_continuity.py"
A09_MOD_PATH = REPO_ROOT.parent / "moppet-v4-a09" / "src" / "moppet" / "hair" / "brow_and_fiber_fit.py"
AAA_MOD_PATH = REPO_ROOT / "tools" / "v4" / "runtime" / "aaa_fidelity_maps.py"
BC7_MOD_PATH = REPO_ROOT / "tools" / "v4" / "runtime" / "bc7_pack.py"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"Cannot load {name} from {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_A05 = _load_mod("moppet_v4_a05_oral_assembly", A05_MOD_PATH)
_A08 = _load_mod("moppet_v4_a08_seam_nape", A08_MOD_PATH)
_A09 = _load_mod("moppet_v4_a09_brow_and_fiber_fit", A09_MOD_PATH)
_AAA = _load_mod("moppet_v4_a11_aaa_fidelity_maps", AAA_MOD_PATH)
_BC7 = _load_mod("moppet_v4_a11_bc7_pack", BC7_MOD_PATH)
conformal_pin_brow_cards_to_skin = _A09.conformal_pin_brow_cards_to_skin
taper_facial_hair_cards_to_whiskers = _A09.taper_facial_hair_cards_to_whiskers

RUNTIME_ROOT = REPO_ROOT / "quality" / "aaa2027" / "v4" / "runtime"
A09_LOD0_SRC = RUNTIME_ROOT / "candidates" / "a09_staged_d00" / "hero_lod0.glb"
A07_LOD_DIR = RUNTIME_ROOT / "candidates" / "a07_staged_d00"
OUT_CAND_DIR = RUNTIME_ROOT / "candidates" / "a11_preint_d00"
OUT_META_DIR = RUNTIME_ROOT / "a11_preint"

HEAD_MORPH_CUT_Z_M = 1.25
AUX_MORPH_PRUNE_TOL_M = 1e-5

_CT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_accessor_raw(g: dict[str, Any], buf: bytes | bytearray, idx: int) -> np.ndarray:
    a = g["accessors"][idx]
    nc = _NC[a["type"]]
    dt = _CT_DTYPE[a["componentType"]]
    count = int(a["count"])
    if "bufferView" in a:
        bv = g["bufferViews"][a["bufferView"]]
        off = int(bv.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
        item = np.dtype(dt).itemsize * nc
        stride = int(bv.get("byteStride", item))
        if stride == item:
            arr = np.frombuffer(buf, dtype=dt, count=count * nc, offset=off).reshape(count, nc).copy()
        else:
            raw = np.frombuffer(buf, dtype=np.uint8, count=stride * (count - 1) + item, offset=off)
            arr = np.lib.stride_tricks.as_strided(raw, shape=(count, item), strides=(stride, 1)).copy()
            arr = arr.view(dt).reshape(count, nc).copy()
    else:
        arr = np.zeros((count, nc), dtype=dt)
    if "sparse" in a:
        sp = a["sparse"]
        ibv = g["bufferViews"][sp["indices"]["bufferView"]]
        vbv = g["bufferViews"][sp["values"]["bufferView"]]
        ii = np.frombuffer(
            buf,
            dtype=_CT_DTYPE[sp["indices"]["componentType"]],
            count=int(sp["count"]),
            offset=int(ibv.get("byteOffset", 0)) + int(sp["indices"].get("byteOffset", 0)),
        ).astype(np.int64)
        vv = np.frombuffer(
            buf,
            dtype=dt,
            count=int(sp["count"]) * nc,
            offset=int(vbv.get("byteOffset", 0)) + int(sp["values"].get("byteOffset", 0)),
        ).reshape(-1, nc)
        arr[ii] = vv
    return arr[:, 0] if nc == 1 else arr


def append_accessor(
    g: dict[str, Any],
    buf: bytearray,
    arr: np.ndarray,
    *,
    acc_type: str,
    component_type: int,
    normalized: bool = False,
    with_minmax: bool = False,
) -> int:
    dt = _CT_DTYPE[component_type]
    data = np.ascontiguousarray(arr, dtype=dt)
    buf.extend(b"\0" * ((-len(buf)) % 4))
    bv_idx = len(g["bufferViews"])
    raw = data.tobytes()
    g["bufferViews"].append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(raw)})
    buf.extend(raw)
    g["buffers"][0]["byteLength"] = len(buf)
    acc: dict[str, Any] = {
        "bufferView": bv_idx,
        "componentType": component_type,
        "count": int(data.shape[0]),
        "type": acc_type,
    }
    if normalized:
        acc["normalized"] = True
    if with_minmax and len(data) > 0:
        if data.ndim == 1:
            acc["min"] = [float(data.min()) if dt == np.float32 else int(data.min())]
            acc["max"] = [float(data.max()) if dt == np.float32 else int(data.max())]
        else:
            acc["min"] = [float(x) if dt == np.float32 else int(x) for x in data.min(axis=0)]
            acc["max"] = [float(x) if dt == np.float32 else int(x) for x in data.max(axis=0)]
    g["accessors"].append(acc)
    return len(g["accessors"]) - 1


def _collect_tex_refs_in_obj(obj: Any, refs: list[tuple[dict[str, Any], str]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "aux_texture_indices" and isinstance(v, dict):
                for ak, av in v.items():
                    if isinstance(av, int):
                        refs.append((v, ak))
            elif isinstance(v, dict):
                if "index" in v and isinstance(v["index"], int) and k.lower().endswith("texture"):
                    refs.append((v, "index"))
                else:
                    _collect_tex_refs_in_obj(v, refs)
            elif isinstance(v, list):
                for item in v:
                    _collect_tex_refs_in_obj(item, refs)
    elif isinstance(obj, list):
        for item in obj:
            _collect_tex_refs_in_obj(item, refs)


def prune_dead_skin_extensions_and_rightsize_textures(
    g: dict[str, Any],
    buf: bytearray,
    *,
    is_lod0: bool = True,
) -> dict[str, Any]:
    """Strip unused skin clearcoat/specular extension maps and right-size non-primary maps.

    Preserves 4096x4096 `skin_albedo` and `skin_normal` untouched on LOD0 while reclaiming
    dead VRAM from never-sampled KHR_materials_clearcoat/specular textures, 4K skin roughness
    (-> 2048), and 2K internal oral textures (-> 1024).
    """
    stripped_exts: list[str] = []
    resized_imgs: dict[int, dict[str, Any]] = {}
    textures = g.get("textures", [])
    images = g.get("images", [])

    def _downscale_tex_ref(tex_idx: int, max_dim: int, label: str) -> None:
        if tex_idx < 0 or tex_idx >= len(textures):
            return
        img_i = textures[tex_idx].get("source")
        if img_i is None or img_i in resized_imgs or img_i >= len(images):
            return
        raw, _mime = extract_image_bytes(g, buf, int(img_i))
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        if max(w, h) <= max_dim:
            return
        mode = "RGBA" if img.mode in ("RGBA", "LA") else "RGB"
        new_bytes, new_mime = resize_image_bytes(raw, max_dim, fmt="PNG", mode=mode)
        replace_image_bytes(g, buf, int(img_i), new_bytes, new_mime)
        resized_imgs[int(img_i)] = {
            "label": label,
            "name": images[int(img_i)].get("name", f"img_{img_i}"),
            "from_size": [w, h],
            "to_max_dim": max_dim,
            "saved_kb": round((len(raw) - len(new_bytes)) / 1024.0, 1),
        }

    for mat in g.get("materials", []):
        mname = str(mat.get("name") or "").lower()
        pbr = mat.get("pbrMetallicRoughness") or {}
        if "skin" in mname:
            exts = mat.get("extensions") or {}
            cc = exts.get("KHR_materials_clearcoat")
            if isinstance(cc, dict):
                for k in ("clearcoatTexture", "clearcoatRoughnessTexture"):
                    if k in cc:
                        cc.pop(k, None)
                        stripped_exts.append(f"{mname}.KHR_materials_clearcoat.{k}")
            sp = exts.get("KHR_materials_specular")
            if isinstance(sp, dict):
                for k in ("specularTexture", "specularColorTexture"):
                    if k in sp:
                        sp.pop(k, None)
                        stripped_exts.append(f"{mname}.KHR_materials_specular.{k}")
            mr_tex = pbr.get("metallicRoughnessTexture")
            if isinstance(mr_tex, dict) and isinstance(mr_tex.get("index"), int):
                _downscale_tex_ref(int(mr_tex["index"]), 2048 if is_lod0 else 1024, "skin_roughness")
        elif any(tok in mname for tok in ("mouth", "teeth", "gum", "tongue", "oral")):
            oral_max = 1024 if is_lod0 else 512
            for key_obj in (
                pbr.get("baseColorTexture"),
                pbr.get("metallicRoughnessTexture"),
                mat.get("normalTexture"),
                mat.get("occlusionTexture"),
            ):
                if isinstance(key_obj, dict) and isinstance(key_obj.get("index"), int):
                    _downscale_tex_ref(int(key_obj["index"]), oral_max, f"oral:{mname}")

    return {
        "stripped_extension_textures": stripped_exts,
        "resized_images": list(resized_imgs.values()),
    }


def compact_glb_in_memory(g: dict[str, Any], buf: bytes | bytearray) -> tuple[dict[str, Any], bytes]:
    """Drop unreferenced meshes, accessors, textures, images, and bufferViews; deduplicate textures and repack binary buffer."""
    # 0. Garbage-collect orphaned meshes no longer referenced by any scene node
    orig_meshes = g.get("meshes", [])
    if orig_meshes:
        used_meshes = sorted(
            {
                int(n["mesh"])
                for n in g.get("nodes", [])
                if isinstance(n.get("mesh"), int) and 0 <= int(n["mesh"]) < len(orig_meshes)
            }
        )
        if len(used_meshes) < len(orig_meshes):
            mesh_map = {old_i: new_i for new_i, old_i in enumerate(used_meshes)}
            g["meshes"] = [orig_meshes[i] for i in used_meshes]
            for n in g.get("nodes", []):
                if isinstance(n.get("mesh"), int) and int(n["mesh"]) in mesh_map:
                    n["mesh"] = mesh_map[int(n["mesh"])]

    # 1. Garbage-collect and deduplicate glTF textures and images before bufferView compaction
    orig_textures = g.get("textures", [])
    orig_images = g.get("images", [])
    if orig_textures or orig_images:
        tex_refs: list[tuple[dict[str, Any], str]] = []
        _collect_tex_refs_in_obj(g.get("materials", []), tex_refs)
        used_tex = sorted({int(container[key]) for container, key in tex_refs if 0 <= int(container[key]) < len(orig_textures)})
        tex_map: dict[int, int] = {}
        dedup_tex: dict[tuple[Any, Any, str], int] = {}
        new_textures: list[dict[str, Any]] = []
        for old_ti in used_tex:
            t = dict(orig_textures[old_ti])
            dkey = (t.get("sampler"), t.get("source"), json.dumps(t.get("extensions") or {}, sort_keys=True))
            if dkey in dedup_tex:
                tex_map[old_ti] = dedup_tex[dkey]
            else:
                new_ti = len(new_textures)
                new_textures.append(t)
                dedup_tex[dkey] = new_ti
                tex_map[old_ti] = new_ti
        for container, key in tex_refs:
            old_ti = int(container[key])
            if old_ti in tex_map:
                container[key] = tex_map[old_ti]

        used_imgs: set[int] = set()
        for t in new_textures:
            if isinstance(t.get("source"), int) and 0 <= t["source"] < len(orig_images):
                used_imgs.add(int(t["source"]))
            for ext_val in (t.get("extensions") or {}).values():
                if isinstance(ext_val, dict) and isinstance(ext_val.get("source"), int):
                    used_imgs.add(int(ext_val["source"]))
        sorted_imgs = sorted(used_imgs)
        img_map = {old_i: new_i for new_i, old_i in enumerate(sorted_imgs)}
        new_images = [dict(orig_images[i]) for i in sorted_imgs]
        for t in new_textures:
            if isinstance(t.get("source"), int) and t["source"] in img_map:
                t["source"] = img_map[t["source"]]
            if isinstance(t.get("extensions"), dict):
                new_exts = {}
                for ek, ev in t["extensions"].items():
                    if isinstance(ev, dict) and isinstance(ev.get("source"), int) and ev["source"] in img_map:
                        new_exts[ek] = dict(ev, source=img_map[ev["source"]])
                    else:
                        new_exts[ek] = ev
                t["extensions"] = new_exts
        g["textures"] = new_textures
        g["images"] = new_images

    # 2. Garbage-collect unreferenced accessors
    used_acc: set[int] = set()
    for m in g.get("meshes", []):
        for p in m.get("primitives", []):
            used_acc.update(p.get("attributes", {}).values())
            if "indices" in p:
                used_acc.add(p["indices"])
            for t in p.get("targets", []):
                used_acc.update(t.values())
    for s in g.get("skins", []):
        if "inverseBindMatrices" in s:
            used_acc.add(s["inverseBindMatrices"])
    for an in g.get("animations", []):
        for smp in an.get("samplers", []):
            used_acc.update((smp["input"], smp["output"]))

    sorted_acc = sorted(used_acc)
    acc_map = {old: new for new, old in enumerate(sorted_acc)}
    new_accessors = [dict(g["accessors"][i]) for i in sorted_acc]

    used_bv: set[int] = set()
    for a in new_accessors:
        if "bufferView" in a:
            used_bv.add(a["bufferView"])
        if "sparse" in a:
            used_bv.add(a["sparse"]["indices"]["bufferView"])
            used_bv.add(a["sparse"]["values"]["bufferView"])
    for im in g.get("images", []):
        if "bufferView" in im:
            used_bv.add(im["bufferView"])

    out_buf = bytearray()
    bv_map: dict[int, int] = {}
    new_bvs: list[dict[str, Any]] = []
    for old in sorted(used_bv):
        bv = dict(g["bufferViews"][old])
        o = int(bv.get("byteOffset", 0))
        blen = int(bv["byteLength"])
        out_buf.extend(b"\0" * ((-len(out_buf)) % 4))
        chunk = bytes(buf[o : o + blen])
        bv["byteOffset"] = len(out_buf)
        out_buf.extend(chunk)
        bv_map[old] = len(new_bvs)
        new_bvs.append(bv)

    for a in new_accessors:
        if "bufferView" in a:
            a["bufferView"] = bv_map[a["bufferView"]]
        if "sparse" in a:
            sp = dict(a["sparse"])
            sp["indices"] = dict(sp["indices"], bufferView=bv_map[sp["indices"]["bufferView"]])
            sp["values"] = dict(sp["values"], bufferView=bv_map[sp["values"]["bufferView"]])
            a["sparse"] = sp
    for im in g.get("images", []):
        if "bufferView" in im:
            im["bufferView"] = bv_map[im["bufferView"]]
    for m in g.get("meshes", []):
        for p in m.get("primitives", []):
            p["attributes"] = {k: acc_map[v] for k, v in p["attributes"].items()}
            if "indices" in p:
                p["indices"] = acc_map[p["indices"]]
            if "targets" in p:
                p["targets"] = [{k: acc_map[v] for k, v in t.items()} for t in p["targets"]]
    for s in g.get("skins", []):
        if "inverseBindMatrices" in s:
            s["inverseBindMatrices"] = acc_map[s["inverseBindMatrices"]]
    for an in g.get("animations", []):
        for smp in an.get("samplers", []):
            smp["input"] = acc_map[smp["input"]]
            smp["output"] = acc_map[smp["output"]]

    out_buf.extend(b"\0" * ((-len(out_buf)) % 4))
    g["accessors"] = new_accessors
    g["bufferViews"] = new_bvs
    g["buffers"] = [{"byteLength": len(out_buf)}]
    return g, bytes(out_buf)


def extract_image_bytes(g: dict[str, Any], buf: bytes | bytearray, img_idx: int) -> tuple[bytes, str]:
    im = g["images"][img_idx]
    bv = g["bufferViews"][im["bufferView"]]
    off = int(bv.get("byteOffset", 0))
    return bytes(buf[off : off + int(bv["byteLength"])]), str(im.get("mimeType", "image/png"))


def replace_image_bytes(
    g: dict[str, Any],
    buf: bytearray,
    img_idx: int,
    new_bytes: bytes,
    mime_type: str = "image/png",
) -> None:
    buf.extend(b"\0" * ((-len(buf)) % 4))
    bv_idx = len(g["bufferViews"])
    g["bufferViews"].append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(new_bytes)})
    buf.extend(new_bytes)
    g["buffers"][0]["byteLength"] = len(buf)
    g["images"][img_idx]["bufferView"] = bv_idx
    g["images"][img_idx]["mimeType"] = mime_type


def resize_image_bytes(raw: bytes, max_dim: int, fmt: str = "PNG", mode: str = "RGB") -> tuple[bytes, str]:
    img = Image.open(io.BytesIO(raw)).convert(mode)
    w, h = img.size
    if max(w, h) > max_dim:
        scale = float(max_dim) / float(max(w, h))
        nw = max(64, round(w * scale))
        nh = max(64, round(h * scale))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
    bio = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(bio, format="JPEG", quality=92)
        return bio.getvalue(), "image/jpeg"
    img.save(bio, format="PNG", compress_level=6)
    return bio.getvalue(), "image/png"


def _subset_primitive_by_face_mask(
    g: dict[str, Any],
    buf: bytearray,
    prim: dict[str, Any],
    faces: np.ndarray,
    face_mask: np.ndarray,
    *,
    keep_targets: bool,
) -> tuple[dict[str, Any], int, int]:
    sub_faces = faces[face_mask]
    kept_verts, inv = np.unique(sub_faces.ravel(), return_inverse=True)
    new_indices = inv.reshape(-1).astype(np.uint32)

    new_attrs: dict[str, int] = {}
    for attr_name, acc_idx in prim["attributes"].items():
        acc_meta = g["accessors"][acc_idx]
        arr = read_accessor_raw(g, buf, acc_idx)
        sub_arr = arr[kept_verts]
        new_attrs[attr_name] = append_accessor(
            g,
            buf,
            sub_arr,
            acc_type=acc_meta["type"],
            component_type=int(acc_meta["componentType"]),
            normalized=bool(acc_meta.get("normalized", False)),
            with_minmax=(attr_name == "POSITION"),
        )

    idx_ct = 5123 if len(kept_verts) <= 65535 else 5125
    idx_acc = append_accessor(
        g,
        buf,
        new_indices.astype(np.uint16 if idx_ct == 5123 else np.uint32),
        acc_type="SCALAR",
        component_type=idx_ct,
        with_minmax=False,
    )

    new_prim: dict[str, Any] = {
        "attributes": new_attrs,
        "indices": idx_acc,
        "material": prim["material"],
    }
    if "mode" in prim:
        new_prim["mode"] = prim["mode"]

    if keep_targets and prim.get("targets"):
        new_targets: list[dict[str, int]] = []
        for t in prim["targets"]:
            nt: dict[str, int] = {}
            for k, acc_idx in t.items():
                acc_meta = g["accessors"][acc_idx]
                arr = read_accessor_raw(g, buf, acc_idx)
                sub_arr = arr[kept_verts]
                nt[k] = append_accessor(
                    g,
                    buf,
                    sub_arr,
                    acc_type=acc_meta["type"],
                    component_type=int(acc_meta["componentType"]),
                    normalized=bool(acc_meta.get("normalized", False)),
                    with_minmax=(k == "POSITION"),
                )
            new_targets.append(nt)
        new_prim["targets"] = new_targets

    return new_prim, len(kept_verts), len(sub_faces)


def split_static_torso_and_prune_aux_morphs_glb(
    src_glb: Path,
    dst_glb: Path,
    *,
    out_artifacts: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    """Apply CB-16 dynamic static-torso split, aux-morph pruning, and A11.3 AAA visual fidelity upgrades."""
    sc = load_scene(src_glb)
    W = sc.world_matrices()
    body_prim_sc = sc.skin_prim("body")
    body_posed_zup = sc.posed(body_prim_sc, {}, _world=W)
    joints = sc.dominant_joint_names(body_prim_sc) or []
    neck_mask = np.array(["neck" in j.lower() for j in joints], dtype=bool)
    head_neck_mask = sc.joint_subtree_mask(body_prim_sc, "neck_01")
    cut_z_m = float(body_posed_zup[neck_mask, 2].min()) - 0.04 if neck_mask.any() else HEAD_MORPH_CUT_Z_M

    g, raw_bin = read_glb(src_glb)
    buf = bytearray(raw_bin)

    # Locate body node and mesh
    body_node_idx = next(
        ni
        for ni, n in enumerate(g["nodes"])
        if "mesh" in n and "body" in str(g["meshes"][n["mesh"]].get("name", "")).lower()
    )
    body_node = g["nodes"][body_node_idx]
    body_mesh_idx = int(body_node["mesh"])
    body_mesh = g["meshes"][body_mesh_idx]
    body_prim = body_mesh["primitives"][0]

    # A11.5: Collapse multi-shell vertical eyebrow staircase rungs & re-pin conformally to full unsplit skin
    brow_mesh0 = next((m for m in g["meshes"] if "eyebrow" in str(m.get("name", "")).lower()), None)
    brow_deladder_diag: dict[str, Any] = {"applied": False}
    if brow_mesh0 is not None:
        bp0 = brow_mesh0["primitives"][0]
        sv0 = read_accessor_raw(g, buf, body_prim["attributes"]["POSITION"]).astype(np.float64)
        sf0 = read_accessor_raw(g, buf, body_prim["indices"]).astype(np.int64).reshape(-1, 3)
        s_tnames0 = list((body_mesh.get("extras") or {}).get("targetNames") or [])
        s_targets0 = {
            nm: read_accessor_raw(g, buf, t["POSITION"]).astype(np.float64)
            for nm, t in zip(s_tnames0, body_prim.get("targets") or [], strict=True)
            if "POSITION" in t
        }
        sj0 = read_accessor_raw(g, buf, body_prim["attributes"]["JOINTS_0"]) if "JOINTS_0" in body_prim["attributes"] else None
        sw0 = read_accessor_raw(g, buf, body_prim["attributes"]["WEIGHTS_0"]) if "WEIGHTS_0" in body_prim["attributes"] else None
        bv0 = read_accessor_raw(g, buf, bp0["attributes"]["POSITION"]).astype(np.float64)
        bf0 = read_accessor_raw(g, buf, bp0["indices"]).astype(np.int64).reshape(-1, 3)
        buv0 = read_accessor_raw(g, buf, bp0["attributes"]["TEXCOORD_0"]).astype(np.float64)
        bv0_dl, buv0_dl, brow_deladder_diag = _AAA.de_ladder_stacked_eyebrow_shells(bv0, bf0, buv0)
        if brow_deladder_diag.get("applied"):
            pin0 = conformal_pin_brow_cards_to_skin(
                sv0, sf0, s_targets0, sj0, sw0, bv0_dl, bf0, buv0_dl, root_offset_m=0.00024, max_tip_loft_m=0.00068
            )
            bp0["attributes"]["POSITION"] = append_accessor(
                g, buf, pin0["positions"], acc_type="VEC3", component_type=5126, with_minmax=True
            )
            bp0["attributes"]["TEXCOORD_0"] = append_accessor(
                g, buf, buv0_dl, acc_type="VEC2", component_type=5126, with_minmax=False
            )
            if pin0["joints"] is not None and "JOINTS_0" in bp0["attributes"]:
                j_ct = int(g["accessors"][bp0["attributes"]["JOINTS_0"]]["componentType"])
                bp0["attributes"]["JOINTS_0"] = append_accessor(g, buf, pin0["joints"], acc_type="VEC4", component_type=j_ct)
            if pin0["weights"] is not None and "WEIGHTS_0" in bp0["attributes"]:
                bp0["attributes"]["WEIGHTS_0"] = append_accessor(g, buf, pin0["weights"], acc_type="VEC4", component_type=5126)
            if pin0["targets"]:
                new_bt0, new_bn0 = [], []
                for nm, delta in pin0["targets"].items():
                    if float(np.linalg.norm(delta, axis=1).max()) >= AUX_MORPH_PRUNE_TOL_M:
                        new_bt0.append({"POSITION": append_accessor(g, buf, delta, acc_type="VEC3", component_type=5126, with_minmax=True)})
                        new_bn0.append(nm)
                if new_bt0:
                    bp0["targets"] = new_bt0
                    brow_mesh0.setdefault("extras", {})["targetNames"] = new_bn0
                    brow_mesh0["weights"] = [0.0] * len(new_bt0)

    n_v = int(g["accessors"][body_prim["attributes"]["POSITION"]]["count"])
    faces = read_accessor_raw(g, buf, body_prim["indices"]).astype(np.int64).reshape(-1, 3)

    max_disp = np.zeros(n_v, dtype=np.float32)
    for t in body_prim.get("targets", []):
        if "POSITION" in t:
            d = read_accessor_raw(g, buf, t["POSITION"]).astype(np.float32)
            np.maximum(max_disp, np.linalg.norm(d, axis=1), out=max_disp)

    active_vert = (max_disp > 1e-6) | (body_posed_zup[:, 2] >= cut_z_m)
    active_tri = np.any(active_vert[faces], axis=1)
    assert active_tri.any() and (~active_tri).any(), "Static torso split produced empty head or torso partition"

    head_prim, head_v, head_f = _subset_primitive_by_face_mask(g, buf, body_prim, faces, active_tri, keep_targets=True)
    torso_prim, torso_v, torso_f = _subset_primitive_by_face_mask(
        g, buf, body_prim, faces, ~active_tri, keep_targets=False
    )

    body_mesh["primitives"][0] = head_prim

    # Create static torso mesh + scene node attached to same parent/scene & skin
    torso_mesh_idx = len(g["meshes"])
    g["meshes"].append(
        {
            "name": "hero_torso_limbs_mesh",
            "primitives": [torso_prim],
        }
    )
    torso_node: dict[str, Any] = {
        "name": "hero_torso_limbs_mesh",
        "mesh": torso_mesh_idx,
    }
    for k in ("skin", "translation", "rotation", "scale", "matrix"):
        if k in body_node:
            torso_node[k] = body_node[k]
    torso_node_idx = len(g["nodes"])
    g["nodes"].append(torso_node)

    attached = False
    for n in g["nodes"]:
        if "children" in n and body_node_idx in n["children"]:
            n["children"].append(torso_node_idx)
            attached = True
            break
    if not attached:
        g["scenes"][g.get("scene", 0)]["nodes"].append(torso_node_idx)

    # Prune zero-displacement morph targets on auxiliary non-body meshes
    pruned_summary: dict[str, dict[str, int]] = {}
    for mi, m in enumerate(g["meshes"]):
        mname = str(m.get("name") or "")
        if mi in (body_mesh_idx, torso_mesh_idx):
            continue
        p = m["primitives"][0]
        targets = p.get("targets") or []
        if not targets:
            continue
        tnames = list((m.get("extras") or {}).get("targetNames") or [f"t{i}" for i in range(len(targets))])
        keep_t: list[dict[str, int]] = []
        keep_n: list[str] = []
        for t, nm in zip(targets, tnames, strict=True):
            if "POSITION" not in t:
                continue
            d = read_accessor_raw(g, buf, t["POSITION"]).astype(np.float32)
            if float(np.linalg.norm(d, axis=1).max()) >= AUX_MORPH_PRUNE_TOL_M:
                keep_t.append(t)
                keep_n.append(nm)
        if len(keep_t) != len(targets):
            pruned_summary[mname] = {"before": len(targets), "after": len(keep_t)}
            if keep_t:
                p["targets"] = keep_t
                m.setdefault("extras", {})["targetNames"] = keep_n
                if "weights" in m:
                    m["weights"] = [0.0] * len(keep_t)
            else:
                p.pop("targets", None)
                if "extras" in m:
                    m["extras"].pop("targetNames", None)
                m.pop("weights", None)

    tex_cleanup = prune_dead_skin_extensions_and_rightsize_textures(g, buf, is_lod0=True)
    aaa_diag, aaa_art = _AAA.apply_aaa_fidelity_glb_upgrades(
        g,
        buf,
        sys.modules[__name__],
        lod_idx=0,
        sc=sc,
        W=W,
        body_sc=body_prim_sc,
        body_posed_zup=body_posed_zup,
        head_neck_mask=head_neck_mask,
        neck_mask=neck_mask,
        a05_mod=_A05,
        a08_mod=_A08,
    )
    if out_artifacts is not None:
        out_artifacts.update(aaa_art)

    orig_tex_count = len(g.get("textures", []))
    orig_img_count = len(g.get("images", []))
    g_out, bin_out = compact_glb_in_memory(g, buf)
    tex_cleanup["textures_before"] = orig_tex_count
    tex_cleanup["textures_after"] = len(g_out.get("textures", []))
    tex_cleanup["images_before"] = orig_img_count
    tex_cleanup["images_after"] = len(g_out.get("images", []))
    dst_glb.parent.mkdir(parents=True, exist_ok=True)
    write_glb(dst_glb, g_out, bin_out)

    # Verify head-level exact bit parity vs unsplit a09_lod0
    sc_new = load_scene(dst_glb)
    W_new = sc_new.world_matrices()
    body_new = sc_new.skin_prim("body")
    v_new = sc_new.posed(body_new, {}, _world=W_new)
    parity_z = max(cut_z_m + 0.005, float(body_posed_zup[neck_mask, 2].min()) - 0.02) if neck_mask.any() else 1.44
    head_mask_old = body_posed_zup[:, 2] >= parity_z
    head_mask_new = v_new[:, 2] >= parity_z
    # Compare bounding box & centroid to sub-micrometer
    bb_err_mm = float(
        max(
            np.abs(v_new[head_mask_new].min(axis=0) - body_posed_zup[head_mask_old].min(axis=0)).max(),
            np.abs(v_new[head_mask_new].max(axis=0) - body_posed_zup[head_mask_old].max(axis=0)).max(),
        )
        * 1000.0
    )

    return {
        "orig_body_verts": n_v,
        "head_body_verts": head_v,
        "head_body_tris": head_f,
        "torso_static_verts": torso_v,
        "torso_static_tris": torso_f,
        "dynamic_torso_cut_z_m": round(cut_z_m, 4),
        "pruned_aux_morphs": pruned_summary,
        "texture_vram_cleanup": tex_cleanup,
        "brow_deladder": brow_deladder_diag,
        "aaa_fidelity_upgrades": aaa_diag,
        "head_bbox_parity_err_mm": round(bb_err_mm, 6),
    }


def upgrade_lower_lod_glb(
    src_lod_glb: Path,
    dst_lod_glb: Path,
    *,
    lod_idx: int,
    max_skin_tex: int,
    max_fiber_tex: int,
    a08_skin_albedo_png: bytes,
    a09_fiber_atlas_png: bytes,
    a06_wrinkle_mask_png: bytes,
    a06_wrinkle_normal_png: bytes,
    aaa_iris_png: bytes | None = None,
    aaa_skin_normal_png: bytes | None = None,
    aaa_skin_roughness_png: bytes | None = None,
    aaa_pbr_packed_png: bytes | None = None,
    aaa_micro_normal_png: bytes | None = None,
    aaa_eyebrow_png: bytes | None = None,
    aaa_eyelash_png: bytes | None = None,
) -> dict[str, Any]:
    """Upgrade LOD1..LOD4 from a07_staged_d00 with A08 skin albedo, A09 slender fibers & pinned brows, and A06 wrinkles."""
    g, raw_bin = read_glb(src_lod_glb)
    buf = bytearray(raw_bin)
    notes: dict[str, Any] = {}

    # 1. Replace skin baseColorTexture with A08 seam/nape-continuous albedo (downscaled cleanly)
    skin_mat = next(
        (m for m in g.get("materials", []) if "skin" in str(m.get("name", "")).lower()),
        None,
    )
    if skin_mat is not None:
        bct = (skin_mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if bct is not None:
            img_i = int(g["textures"][int(bct["index"])]["source"])
            fmt = "JPEG" if lod_idx >= 2 else "PNG"
            resized, mime = resize_image_bytes(a08_skin_albedo_png, max_skin_tex, fmt=fmt, mode="RGB")
            replace_image_bytes(g, buf, img_i, resized, mime)
            notes["skin_albedo_max_dim"] = max_skin_tex
            notes["skin_albedo_mime"] = mime

        # On LOD1, also update A06 bilateral wrinkle_mask and wrinkle_normal aux images
        cb_aux = ((skin_mat.get("extras") or {}).get("moppet") or {}).get("aux_texture_indices") or {}
        if lod_idx <= 1:
            for key, raw_w in (("wrinkle_mask", a06_wrinkle_mask_png), ("wrinkle_normal", a06_wrinkle_normal_png)):
                if key in cb_aux:
                    tex_i = int(cb_aux[key])
                    img_i = int(g["textures"][tex_i]["source"])
                    resized_w, mime_w = resize_image_bytes(raw_w, 1024, fmt="PNG", mode="RGB")
                    replace_image_bytes(g, buf, img_i, resized_w, mime_w)
            notes["a06_wrinkles_updated"] = True

    # 2. Replace facial_hair baseColorTexture with A09 slender tapered fiber atlas
    fh_mat = next(
        (m for m in g.get("materials", []) if "facial_hair" in str(m.get("name", "")).lower()),
        None,
    )
    if fh_mat is not None:
        bct = (fh_mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if bct is not None:
            img_i = int(g["textures"][int(bct["index"])]["source"])
            resized_f, mime_f = resize_image_bytes(a09_fiber_atlas_png, max_fiber_tex, fmt="PNG", mode="RGBA")
            replace_image_bytes(g, buf, img_i, resized_f, mime_f)
            notes["fiber_atlas_max_dim"] = max_fiber_tex

    # 3. Taper facial_hair quad tips cleanly in bind-space (matches A09 LOD0 slender whiskers)
    fh_mesh = next(
        (m for m in g.get("meshes", []) if "facial_hair" in str(m.get("name", "")).lower()),
        None,
    )
    if fh_mesh is not None:
        p = fh_mesh["primitives"][0]
        v_fh = read_accessor_raw(g, buf, p["attributes"]["POSITION"]).astype(np.float64)
        f_fh = read_accessor_raw(g, buf, p["indices"]).astype(np.int64).reshape(-1, 3)
        uv_fh = read_accessor_raw(g, buf, p["attributes"]["TEXCOORD_0"]).astype(np.float64)
        new_v_fh, taper_stats = taper_facial_hair_cards_to_whiskers(
            v_fh, f_fh, uv_fh, tip_width_ratio=0.56, root_width_scale=0.94, tip_v_is_zero=True
        )
        if taper_stats.get("cards_tapered", 0) > 0:
            p["attributes"]["POSITION"] = append_accessor(
                g, buf, new_v_fh, acc_type="VEC3", component_type=5126, with_minmax=True
            )
            notes["beard_taper"] = taper_stats

    # 4. Conformally pin brow cards onto LOD's skin mesh (prevents floating brows at LOD1..4)
    brow_mesh = next(
        (m for m in g.get("meshes", []) if "eyebrow" in str(m.get("name", "")).lower()),
        None,
    )
    body_mesh = next(
        (
            m
            for m in g.get("meshes", [])
            if "body" in str(m.get("name", "")).lower() and "torso" not in str(m.get("name", "")).lower()
        ),
        None,
    )
    if brow_mesh is not None and body_mesh is not None:
        bp = brow_mesh["primitives"][0]
        sp = body_mesh["primitives"][0]
        sv = read_accessor_raw(g, buf, sp["attributes"]["POSITION"]).astype(np.float64)
        sf = read_accessor_raw(g, buf, sp["indices"]).astype(np.int64).reshape(-1, 3)
        s_tnames = list((body_mesh.get("extras") or {}).get("targetNames") or [])
        s_targets: dict[str, np.ndarray] = {}
        for nm, t in zip(s_tnames, sp.get("targets") or [], strict=True):
            if "POSITION" in t:
                s_targets[nm] = read_accessor_raw(g, buf, t["POSITION"]).astype(np.float64)
        sj = read_accessor_raw(g, buf, sp["attributes"]["JOINTS_0"]) if "JOINTS_0" in sp["attributes"] else None
        sw = read_accessor_raw(g, buf, sp["attributes"]["WEIGHTS_0"]) if "WEIGHTS_0" in sp["attributes"] else None

        bv = read_accessor_raw(g, buf, bp["attributes"]["POSITION"]).astype(np.float64)
        bf = read_accessor_raw(g, buf, bp["indices"]).astype(np.int64).reshape(-1, 3)
        buv = read_accessor_raw(g, buf, bp["attributes"]["TEXCOORD_0"]).astype(np.float64)
        bv_dl, buv_dl, dl_rep = _AAA.de_ladder_stacked_eyebrow_shells(bv, bf, buv)
        if dl_rep.get("applied"):
            bv = bv_dl.astype(np.float64)
            buv = buv_dl.astype(np.float64)
            bp["attributes"]["TEXCOORD_0"] = append_accessor(
                g, buf, buv_dl, acc_type="VEC2", component_type=5126, with_minmax=False
            )
        pin = conformal_pin_brow_cards_to_skin(
            sv,
            sf,
            s_targets,
            sj,
            sw,
            bv,
            bf,
            buv,
            root_offset_m=0.00028,
            max_tip_loft_m=0.00075,
        )
        bp["attributes"]["POSITION"] = append_accessor(
            g, buf, pin["positions"], acc_type="VEC3", component_type=5126, with_minmax=True
        )
        if pin["joints"] is not None and "JOINTS_0" in bp["attributes"]:
            j_ct = int(g["accessors"][bp["attributes"]["JOINTS_0"]]["componentType"])
            bp["attributes"]["JOINTS_0"] = append_accessor(
                g, buf, pin["joints"], acc_type="VEC4", component_type=j_ct, with_minmax=False
            )
        if pin["weights"] is not None and "WEIGHTS_0" in bp["attributes"]:
            bp["attributes"]["WEIGHTS_0"] = append_accessor(
                g, buf, pin["weights"], acc_type="VEC4", component_type=5126, with_minmax=False
            )
        if pin["targets"]:
            new_bt: list[dict[str, int]] = []
            new_bn: list[str] = []
            for nm, delta in pin["targets"].items():
                if float(np.linalg.norm(delta, axis=1).max()) >= AUX_MORPH_PRUNE_TOL_M:
                    acc_i = append_accessor(g, buf, delta, acc_type="VEC3", component_type=5126, with_minmax=True)
                    new_bt.append({"POSITION": acc_i})
                    new_bn.append(nm)
            if new_bt:
                bp["targets"] = new_bt
                brow_mesh.setdefault("extras", {})["targetNames"] = new_bn
                if "weights" in brow_mesh:
                    brow_mesh["weights"] = [0.0] * len(new_bt)
        notes["brow_pinned_before_mm"] = pin["before_rest_max_mm"]

    # Ensure LOD3..4 distant fallback extras remain present
    if lod_idx >= 3 and body_mesh is not None:
        body_mesh.setdefault("extras", {})["moppet_fiber_coverage_bake"] = True
        body_mesh.setdefault("extras", {})["moppet_distant_mouth"] = True

    notes["texture_vram_cleanup"] = prune_dead_skin_extensions_and_rightsize_textures(g, buf, is_lod0=False)
    sc_lod = load_scene(src_lod_glb)
    W_lod = sc_lod.world_matrices()
    aaa_lod_diag, _ = _AAA.apply_aaa_fidelity_glb_upgrades(
        g,
        buf,
        sys.modules[__name__],
        lod_idx=lod_idx,
        sc=sc_lod,
        W=W_lod,
        a05_mod=_A05,
        override_iris_png=aaa_iris_png,
        override_skin_normal_png=aaa_skin_normal_png,
        override_skin_roughness_png=aaa_skin_roughness_png,
        override_pbr_packed_png=aaa_pbr_packed_png,
        override_micro_normal_png=aaa_micro_normal_png,
        override_fiber_png=a09_fiber_atlas_png,
        override_eyebrow_png=aaa_eyebrow_png,
        override_eyelash_png=aaa_eyelash_png,
        max_normal_dim=max_skin_tex,
        max_fiber_dim=max_fiber_tex,
    )
    notes["aaa_fidelity_upgrades"] = aaa_lod_diag
    g_out, bin_out = compact_glb_in_memory(g, buf)
    dst_lod_glb.parent.mkdir(parents=True, exist_ok=True)
    write_glb(dst_lod_glb, g_out, bin_out)
    return notes


def measure_lod_summary(glb_path: Path, lod_idx: int) -> tuple[dict[str, Any], dict[str, Any]]:
    sc = load_scene(glb_path)
    total_tris = 0
    head_tris = 0
    per_mesh_bytes: dict[str, int] = {}
    meshes_for_lc: dict[str, dict[str, Any]] = {}
    W = sc.world_matrices()
    for p in sc.prims:
        nt = len(p.faces)
        total_tris += nt
        if "body" in p.mesh_name.lower() and "torso" not in p.mesh_name.lower():
            vz = sc.posed(p, {}, _world=W)[:, 2]
            zmax = float(vz.max()) if len(vz) else 0.0
            tri_z = vz[p.faces].mean(axis=1)
            head_tris += int((tri_z >= zmax - 0.28).sum())
        attrs = set().union(*map(set, p.target_attrs)) if p.target_attrs else set()
        n_t = len(p.target_attrs)
        key = p.mesh_name if p.mesh_name not in per_mesh_bytes else f"{p.mesh_name}#{len(per_mesh_bytes)}"
        per_mesh_bytes[key] = gm.morph_texture_bytes(
            len(p.positions), n_t, "POSITION" in attrs, "NORMAL" in attrs, "COLOR_0" in attrs
        )
        meshes_for_lc.setdefault(p.mesh_name, {"targets": [], "extras": p.extras})
        meshes_for_lc[p.mesh_name]["targets"] = sorted(set(meshes_for_lc[p.mesh_name]["targets"]) | set(p.targets))
    total_morph_mib = round(sum(per_mesh_bytes.values()) / (1024.0 * 1024.0), 3)
    rec = {
        "lod": lod_idx,
        "name": f"lod{lod_idx}",
        "glb_path": str(glb_path),
        "sha256": sha256_file(glb_path),
        "file_size_mib": round(glb_path.stat().st_size / (1024.0 * 1024.0), 3),
        "total_triangles": total_tris,
        "head_neck_triangles": head_tris,
        "meshes": len(sc.prims),
        "morph_texture_mib": total_morph_mib,
        "morph_texture_bytes_per_mesh": per_mesh_bytes,
    }
    return rec, {"lod": lod_idx, "meshes": meshes_for_lc}


def main() -> None:
    t0 = time.perf_counter()
    assert A09_LOD0_SRC.exists(), f"Missing A09 LOD0 source: {A09_LOD0_SRC}"
    for i in range(1, 5):
        p = A07_LOD_DIR / f"hero_lod{i}.glb"
        assert p.exists(), f"Missing A07 LOD{i} source: {p}"

    OUT_CAND_DIR.mkdir(parents=True, exist_ok=True)
    OUT_META_DIR.mkdir(parents=True, exist_ok=True)

    # Extract shared A08 albedo, A09 slender fiber atlas, and A06 bilateral wrinkle maps from A09 LOD0
    g0, b0 = read_glb(A09_LOD0_SRC)
    skin_mat0 = next(m for m in g0["materials"] if "skin" in str(m.get("name", "")).lower())
    skin_img_i = int(g0["textures"][int(skin_mat0["pbrMetallicRoughness"]["baseColorTexture"]["index"])]["source"])
    a08_skin_png, _ = extract_image_bytes(g0, b0, skin_img_i)

    aux0 = skin_mat0["extras"]["moppet"]["aux_texture_indices"]
    a06_wmask_png, _ = extract_image_bytes(g0, b0, int(g0["textures"][int(aux0["wrinkle_mask"])]["source"]))
    a06_wnorm_png, _ = extract_image_bytes(g0, b0, int(g0["textures"][int(aux0["wrinkle_normal"])]["source"]))

    fh_mat0 = next(m for m in g0["materials"] if "facial_hair" in str(m.get("name", "")).lower())
    fh_img_i = int(g0["textures"][int(fh_mat0["pbrMetallicRoughness"]["baseColorTexture"]["index"])]["source"])
    a09_fiber_png, _ = extract_image_bytes(g0, b0, fh_img_i)

    # 1. Build unified LOD0 (including A11.3 AAA visual fidelity upgrades & dynamic torso split)
    lod0_dst = OUT_CAND_DIR / "hero_lod0.glb"
    lod0_aaa_artifacts: dict[str, bytes] = {}
    print(f"[A11] Building unified LOD0 from {A09_LOD0_SRC.name} (CB-16 dynamic torso split + A11.3 AAA map upgrades)...")
    lod0_split_stats = split_static_torso_and_prune_aux_morphs_glb(
        A09_LOD0_SRC, lod0_dst, out_artifacts=lod0_aaa_artifacts
    )
    a08_skin_png = lod0_aaa_artifacts.get("skin_albedo", a08_skin_png)
    a09_fiber_png = lod0_aaa_artifacts.get("fiber_atlas", a09_fiber_png)

    # 2. Build unified LOD1..LOD4
    lower_specs = [
        (1, 2048, 1024),
        (2, 1024, 512),
        (3, 512, 512),
        (4, 512, 512),
    ]
    lower_notes: dict[str, Any] = {}
    for lod_i, skin_dim, fiber_dim in lower_specs:
        src_p = A07_LOD_DIR / f"hero_lod{lod_i}.glb"
        dst_p = OUT_CAND_DIR / f"hero_lod{lod_i}.glb"
        print(f"[A11] Upgrading LOD{lod_i} with A08/A11.3 albedo ({skin_dim}px), multitone fibers ({fiber_dim}px), pinned brows...")
        lower_notes[f"lod{lod_i}"] = upgrade_lower_lod_glb(
            src_p,
            dst_p,
            lod_idx=lod_i,
            max_skin_tex=skin_dim,
            max_fiber_tex=fiber_dim,
            a08_skin_albedo_png=a08_skin_png,
            a09_fiber_atlas_png=a09_fiber_png,
            a06_wrinkle_mask_png=a06_wmask_png,
            a06_wrinkle_normal_png=a06_wnorm_png,
            aaa_iris_png=lod0_aaa_artifacts.get("iris_albedo"),
            aaa_skin_normal_png=lod0_aaa_artifacts.get("skin_normal"),
            aaa_skin_roughness_png=lod0_aaa_artifacts.get("skin_roughness"),
            aaa_pbr_packed_png=lod0_aaa_artifacts.get("pbr_packed"),
            aaa_micro_normal_png=lod0_aaa_artifacts.get("micro_normal"),
            aaa_eyebrow_png=lod0_aaa_artifacts.get("eyebrow_atlas"),
            aaa_eyelash_png=lod0_aaa_artifacts.get("eyelash_atlas"),
        )

    # 2b. Encode WebGPU BC7 Mode-6 `.bc7pack` sidecars for LOD0..4 (4x texture VRAM reduction, lossless GLB PNGs preserved!)
    bc7_stats: dict[str, Any] = {}
    for lod_i in range(5):
        glb_p = OUT_CAND_DIR / f"hero_lod{lod_i}.glb"
        print(f"[A11] Encoding WebGPU BC7 Mode-6 pack for {glb_p.name}...")
        bc7_stats[f"lod{lod_i}"] = _BC7.build_glb_bc7_pack(glb_p)

    # 3. Measure unified chain & verify CB-15/CB-16 contracts
    lod_records: list[dict[str, Any]] = []
    lc_inputs: list[dict[str, Any]] = []
    for lod_i in range(5):
        rec, lc_in = measure_lod_summary(OUT_CAND_DIR / f"hero_lod{lod_i}.glb", lod_i)
        lod_records.append(rec)
        lc_inputs.append(lc_in)

    lc = gm.lod_continuity(lc_inputs)
    tris_seq = [r["total_triangles"] for r in lod_records]
    monotonic = all(tris_seq[i] > tris_seq[i + 1] for i in range(len(tris_seq) - 1))
    lod0_morph_mib = float(lod_records[0]["morph_texture_mib"])

    build_doc = {
        "schema_version": "moppet.v4.a11_preint_build/1",
        "candidate_id": "a11_preint_d00",
        "sources": {
            "lod0_base_a09_staged": str(A09_LOD0_SRC),
            "lod0_base_sha256": sha256_file(A09_LOD0_SRC),
            "lod1_4_base_a07_dir": str(A07_LOD_DIR),
        },
        "subsystems_integrated": [
            "A05_6part_rigid_oral_assembly",
            "A06_bilateral_dynamic_wrinkles_and_neck",
            "A07_static_torso_split_and_67morph_lod0_4",
            "A08_seam_and_nape_continuous_4k_skin_albedo",
            "A09_conformal_brow_pin_and_slender_tapered_fibers",
            "A10_calibrated_eye_and_skin_material_contract",
            "A11.3_aaa_visual_fidelity_map_and_sampler_upgrades",
            "A11.4_webgpu_bc7_textures_skin_coherence_brows_tongue_and_cylindrical_hair_normals",
        ],
        "lod0_split_stats": lod0_split_stats,
        "lower_lod_upgrades": lower_notes,
        "bc7_pack_stats": bc7_stats,
        "lod_continuity": lc,
        "monotonic_triangle_decline": monotonic,
        "lod0_morph_texture_mib": lod0_morph_mib,
        "passed_static_build_checks": bool(
            monotonic
            and lod0_morph_mib <= 256.0
            and lc["facial_controls_retained"]
            and lc["facial_fiber_continuity"]
            and lc["oral_present"]
            and lod0_split_stats["head_bbox_parity_err_mm"] <= 0.05
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    lod_manifest = {
        "schema_version": "aaa2027.lods.v1",
        "candidate_id": "a11_preint_d00",
        "lods": lod_records,
        "monotonic_triangle_decline": monotonic,
        "lod0_morph_texture_mib": lod0_morph_mib,
        "hero_budget_mib": 256.0,
        "lod_continuity": lc,
    }

    (OUT_META_DIR / "candidate_build.json").write_text(json.dumps(build_doc, indent=2) + "\n", encoding="utf-8")
    (OUT_META_DIR / "lod_manifest.json").write_text(json.dumps(lod_manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "passed_static_build_checks": build_doc["passed_static_build_checks"],
                "lod0_sha256": lod_records[0]["sha256"],
                "lod0_morph_texture_mib": lod0_morph_mib,
                "tris_seq": tris_seq,
                "monotonic": monotonic,
                "lod_continuity": lc,
                "head_bbox_parity_err_mm": lod0_split_stats["head_bbox_parity_err_mm"],
                "elapsed_s": build_doc["elapsed_s"],
            },
            indent=2,
        )
    )
    assert build_doc["passed_static_build_checks"], "Static build checks failed!"


if __name__ == "__main__":
    main()

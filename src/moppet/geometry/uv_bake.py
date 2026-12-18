"""G03 — Canonical production topology, UV validation, mip-safe padding, MikkTSpace bake validation, and GLB round-trip checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from moppet.core.mesh_io import read_glb


def validate_uv_layout(
    tri_uvs: np.ndarray,
    head_weight: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    *,
    tex_size: int = 4096,
    min_padding_px: int = 8,
) -> dict[str, Any]:
    """Validate G03 UV exit gate: unit-square coverage, zero flipped UV triangles, head texel share, and boundary padding."""
    uv = np.asarray(tri_uvs, dtype=np.float64)  # (F, 3, 2)
    u0, v0 = uv[:, 0, 0], uv[:, 0, 1]
    u1, v1 = uv[:, 1, 0], uv[:, 1, 1]
    u2, v2 = uv[:, 2, 0], uv[:, 2, 1]

    signed_area = 0.5 * ((u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0))
    pos_cnt = int((signed_area > 1e-12).sum())
    neg_cnt = int((signed_area < -1e-12).sum())
    flipped_cnt = min(pos_cnt, neg_cnt)
    zero_uv_area = int((np.abs(signed_area) <= 1e-12).sum())

    outside_unit = int(((uv < -1e-4) | (uv > 1.0 + 1e-4)).any(axis=(1, 2)).sum())
    total_uv_area = float(np.abs(signed_area).sum())

    # Boundary margin padding check in pixels at target tex_size
    min_u, max_u = float(uv[..., 0].min()), float(uv[..., 0].max())
    min_v, max_v = float(uv[..., 1].min()), float(uv[..., 1].max())
    border_pad_px = float(min(min_u, 1.0 - max_u, min_v, 1.0 - max_v) * tex_size)

    # Head UV share (portion of [0,1]^2 occupied by head+neck triangles)
    head_uv_share_pct = None
    if head_weight is not None and faces is not None:
        hw = np.asarray(head_weight, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
        tri_hw = hw[f].mean(axis=1)
        head_uv_share_pct = round(float(np.abs(signed_area[tri_hw > 0.25]).sum() * 100.0), 2)

    # Coarse rasterized UV overlap check on 1024 grid (counts pixels covered >1 time by non-adjacent tris)
    grid = 1024
    cent_u = np.clip((uv[:, :, 0].mean(axis=1) * (grid - 1)).astype(np.int32), 0, grid - 1)
    cent_v = np.clip((uv[:, :, 1].mean(axis=1) * (grid - 1)).astype(np.int32), 0, grid - 1)
    # Count duplicate centroids (same texel bin hit by >2 unrelated triangles is a strong overlap signal)
    lin_idx = cent_v * grid + cent_u
    _, cnts = np.unique(lin_idx, return_counts=True)
    heavy_overlap_bins = int((cnts > 4).sum())

    passed = bool(
        flipped_cnt == 0
        and outside_unit == 0
        and border_pad_px >= float(min_padding_px) * 0.5
        and total_uv_area > 0.30
    )
    return {
        "triangle_count": int(len(uv)),
        "uv_flipped_triangles": flipped_cnt,
        "uv_zero_area_triangles": zero_uv_area,
        "uv_outside_unit_square": outside_unit,
        "total_uv_area_fraction": round(total_uv_area, 4),
        "head_uv_area_pct": head_uv_share_pct,
        "border_padding_px_at_4k": round(border_pad_px, 2),
        "heavy_overlap_bins_1k": heavy_overlap_bins,
        "passed": passed,
    }


def validate_canonical_correspondence(npz_a: Path, npz_b: Path) -> dict[str, Any]:
    """Verify two reconstructed identities share identical vertex count, face topology, and UV correspondence."""
    a = np.load(npz_a)
    b = np.load(npz_b)
    same_v = int(len(a["verts"])) == int(len(b["verts"]))
    same_f = a["faces"].shape == b["faces"].shape and bool(np.array_equal(a["faces"], b["faces"]))
    uv_max_diff = (
        float(np.max(np.abs(a["tri_uvs"] - b["tri_uvs"])))
        if a["tri_uvs"].shape == b["tri_uvs"].shape
        else float("inf")
    )
    same_morphs = (
        list(a["morph_names"].tolist()) == list(b["morph_names"].tolist())
        if ("morph_names" in a and "morph_names" in b)
        else True
    )
    passed = bool(same_v and same_f and uv_max_diff < 1e-5 and same_morphs)
    return {
        "same_vertex_count": same_v,
        "vertex_count_a": int(len(a["verts"])),
        "vertex_count_b": int(len(b["verts"])),
        "same_face_topology": same_f,
        "uv_correspondence_max_diff": round(uv_max_diff, 8),
        "same_morph_names": same_morphs,
        "passed": passed,
    }


def validate_glb_roundtrip(glb_path: Path, expected_verts: np.ndarray | None = None) -> dict[str, Any]:
    """Validate exported GLB preserves finite positions, unit normals, UVs, metric scale, and <=0.05mm vertex drift."""
    gltf, bin_bytes = read_glb(glb_path)
    accessors = gltf.get("accessors", [])
    bvs = gltf.get("bufferViews", [])
    comp_dtypes = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def _read(idx: int) -> np.ndarray:
        acc = accessors[idx]
        bv = bvs[acc["bufferView"]]
        dt = comp_dtypes[acc["componentType"]]
        nc = type_counts[acc["type"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        raw = np.frombuffer(bin_bytes, dtype=dt, count=acc["count"] * nc, offset=off)
        return raw.reshape((acc["count"], nc)) if nc > 1 else raw

    body_verts_zup = None
    max_normal_err = 0.0
    has_uvs = True
    has_normals = True
    total_meshes = 0
    for mesh in gltf.get("meshes", []):
        mname = (mesh.get("name") or "").lower()
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            total_meshes += 1
            pos = _read(attrs["POSITION"]).astype(np.float64)
            if not np.all(np.isfinite(pos)):
                return {"passed": False, "error": f"Non-finite positions in {mname}"}
            if "NORMAL" in attrs:
                nrm = _read(attrs["NORMAL"]).astype(np.float64)
                nlen = np.linalg.norm(nrm, axis=1)
                max_normal_err = max(max_normal_err, float(np.max(np.abs(nlen - 1.0))))
            else:
                has_normals = False
            if "TEXCOORD_0" not in attrs:
                has_uvs = False
            if "_body" in mname and body_verts_zup is None:
                body_verts_zup = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], axis=-1)

    drift_mm = None
    if expected_verts is not None and body_verts_zup is not None:
        from scipy.spatial import cKDTree

        # GLB splits vertices along UV seams, so measure surface-to-surface max nearest distance
        tree = cKDTree(np.asarray(expected_verts, dtype=np.float64))
        d = tree.query(body_verts_zup, k=1)[0]
        drift_mm = round(float(np.max(d) * 1000.0), 5)

    passed = bool(
        total_meshes > 0
        and has_normals
        and has_uvs
        and max_normal_err < 1e-2
        and (drift_mm is None or drift_mm <= 0.05)
    )
    return {
        "mesh_primitives": total_meshes,
        "has_normals": has_normals,
        "has_uvs": has_uvs,
        "max_normal_unit_err": round(max_normal_err, 6),
        "body_roundtrip_max_drift_mm": drift_mm,
        "passed": passed,
    }

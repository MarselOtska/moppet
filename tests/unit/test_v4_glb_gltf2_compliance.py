"""Unit and real-GLB parity tests for Khronos glTF 2.0 compliance sanitization."""

from __future__ import annotations

import io
import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from moppet.aaa2027.v4 import glb_scene
from moppet.core.mesh_io import (
    _main,
    embed_image_in_glb,
    patch_glb_moppet_materials,
    read_glb,
    sanitize_glb_gltf2_compliance,
    strip_png_ancillary_color_chunks,
    write_glb,
)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I4s", len(data), chunk_type) + data + struct.pack(">I", crc)


def _make_png_with_chunks(
    extra_chunks: list[tuple[bytes, bytes]],
    *,
    color: tuple[int, int, int] = (90, 140, 200),
) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((4, 4, 3), color, dtype=np.uint8)).save(buf, format="PNG")
    base = buf.getvalue()
    assert base[:8] == b"\x89PNG\r\n\x1a\n"
    ihdr_len = struct.unpack_from(">I", base, 8)[0]
    ihdr_end = 8 + 12 + ihdr_len
    injected = b"".join(_png_chunk(ct, data) for ct, data in extra_chunks)
    return base[:ihdr_end] + injected + base[ihdr_end:]


def _list_png_chunk_types(png_bytes: bytes) -> list[bytes]:
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    out: list[bytes] = []
    off = 8
    while off + 12 <= len(png_bytes):
        ln, ct = struct.unpack_from(">I4s", png_bytes, off)
        out.append(ct)
        off += 12 + ln
    return out


def _append_bv(
    gltf: dict[str, Any],
    bin_buf: bytearray,
    raw: bytes,
    *,
    target: int | None = None,
    byte_stride: int | None = None,
) -> int:
    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)
    off = len(bin_buf)
    bin_buf.extend(raw)
    bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
    if target is not None:
        bv["target"] = target
    if byte_stride is not None:
        bv["byteStride"] = byte_stride
    bvs = gltf.setdefault("bufferViews", [])
    idx = len(bvs)
    bvs.append(bv)
    gltf["buffers"] = [{"byteLength": len(bin_buf)}]
    return idx


def _append_acc(gltf: dict[str, Any], acc: dict[str, Any]) -> int:
    accs = gltf.setdefault("accessors", [])
    idx = len(accs)
    accs.append(acc)
    return idx


def _make_minimal_triangle_mesh(
    gltf: dict[str, Any],
    bin_buf: bytearray,
    *,
    material_index: int | None = None,
    with_tangent: bool = True,
    with_morph_tangent: bool = False,
    with_skin_attrs: bool = False,
    omit_targets: bool = True,
) -> int:
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f4")
    nrm = np.array([[0.0, 0.0, 1.0]] * 3, dtype="<f4")
    uv0 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype="<f4")
    idx = np.array([0, 1, 2], dtype="<u2")

    bv_pos = _append_bv(gltf, bin_buf, pos.tobytes(), target=None if omit_targets else 34962)
    bv_nrm = _append_bv(gltf, bin_buf, nrm.tobytes(), target=None if omit_targets else 34962)
    bv_uv0 = _append_bv(gltf, bin_buf, uv0.tobytes(), target=None if omit_targets else 34962)
    bv_idx = _append_bv(gltf, bin_buf, idx.tobytes(), target=None if omit_targets else 34963)

    acc_pos = _append_acc(
        gltf,
        {
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": 3,
            "type": "VEC3",
            "min": [0.0, 0.0, 0.0],
            "max": [1.0, 1.0, 0.0],
        },
    )
    acc_nrm = _append_acc(
        gltf,
        {"bufferView": bv_nrm, "componentType": 5126, "count": 3, "type": "VEC3"},
    )
    acc_uv0 = _append_acc(
        gltf,
        {"bufferView": bv_uv0, "componentType": 5126, "count": 3, "type": "VEC2"},
    )
    acc_idx = _append_acc(
        gltf,
        {"bufferView": bv_idx, "componentType": 5123, "count": 3, "type": "SCALAR"},
    )

    attrs: dict[str, int] = {
        "POSITION": acc_pos,
        "NORMAL": acc_nrm,
        "TEXCOORD_0": acc_uv0,
    }
    if with_tangent:
        tan = np.array([[1.0, 0.0, 0.0, 1.0]] * 3, dtype="<f4")
        bv_tan = _append_bv(gltf, bin_buf, tan.tobytes(), target=None if omit_targets else 34962)
        attrs["TANGENT"] = _append_acc(
            gltf,
            {"bufferView": bv_tan, "componentType": 5126, "count": 3, "type": "VEC4"},
        )
    if with_skin_attrs:
        joints = np.zeros((3, 4), dtype="<u2")
        weights = np.array([[1.0, 0.0, 0.0, 0.0]] * 3, dtype="<f4")
        bv_j = _append_bv(gltf, bin_buf, joints.tobytes(), target=None if omit_targets else 34962)
        bv_w = _append_bv(gltf, bin_buf, weights.tobytes(), target=None if omit_targets else 34962)
        attrs["JOINTS_0"] = _append_acc(
            gltf,
            {"bufferView": bv_j, "componentType": 5123, "count": 3, "type": "VEC4"},
        )
        attrs["WEIGHTS_0"] = _append_acc(
            gltf,
            {"bufferView": bv_w, "componentType": 5126, "count": 3, "type": "VEC4"},
        )

    prim: dict[str, Any] = {"attributes": attrs, "indices": acc_idx}
    if material_index is not None:
        prim["material"] = material_index
    if with_morph_tangent:
        dpos = np.array([[0.0, 0.0, 0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype="<f4")
        dtan = np.array([[0.0, 0.1, 0.0]] * 3, dtype="<f4")
        bv_dp = _append_bv(gltf, bin_buf, dpos.tobytes())
        bv_dt = _append_bv(gltf, bin_buf, dtan.tobytes())
        prim["targets"] = [
            {
                "POSITION": _append_acc(
                    gltf,
                    {
                        "bufferView": bv_dp,
                        "componentType": 5126,
                        "count": 3,
                        "type": "VEC3",
                        "min": [0.0, 0.0, 0.0],
                        "max": [0.0, 0.0, 0.1],
                    },
                ),
                "TANGENT": _append_acc(
                    gltf,
                    {"bufferView": bv_dt, "componentType": 5126, "count": 3, "type": "VEC3"},
                ),
            }
        ]

    meshes = gltf.setdefault("meshes", [])
    m_idx = len(meshes)
    meshes.append({"name": f"mesh_{m_idx}", "primitives": [prim]})
    return m_idx


def test_strip_png_ancillary_color_chunks_and_phys_rules():
    png_dirty = _make_png_with_chunks(
        [
            (b"iCCP", b"ICC\x00\x00" + zlib.compress(b"dummy_icc_profile")),
            (b"gAMA", struct.pack(">I", 45455)),
            (b"cHRM", struct.pack(">8I", 31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000)),
            (b"sRGB", b"\x00"),
            (b"pHYs", struct.pack(">IIB", 1000, 2000, 1)),  # non-square -> drop
            (b"tEXt", b"Author\x00Moppet"),  # unrelated ancillary -> keep
        ]
    )
    cleaned = strip_png_ancillary_color_chunks(png_dirty)
    types = _list_png_chunk_types(cleaned)
    for forbidden in (b"iCCP", b"gAMA", b"cHRM", b"sRGB", b"pHYs"):
        assert forbidden not in types
    assert b"IHDR" in types
    assert b"tEXt" in types
    assert b"IDAT" in types
    assert types[-1] == b"IEND"

    # Pixels remain identical
    orig_px = np.asarray(Image.open(io.BytesIO(png_dirty)))
    clean_px = np.asarray(Image.open(io.BytesIO(cleaned)))
    assert np.array_equal(orig_px, clean_px)

    # Square pHYs is preserved bit-identically
    png_square = _make_png_with_chunks([(b"pHYs", struct.pack(">IIB", 2835, 2835, 1))])
    cleaned_square = strip_png_ancillary_color_chunks(png_square)
    assert cleaned_square == png_square
    assert b"pHYs" in _list_png_chunk_types(cleaned_square)

    # Non-PNG or truncated bytes returned unchanged
    jpeg_like = b"\xff\xd8\xff\xe0\x00\x10JFIF"
    assert strip_png_ancillary_color_chunks(jpeg_like) == jpeg_like
    truncated = png_dirty[:24]
    assert strip_png_ancillary_color_chunks(truncated) == truncated


def test_embed_image_in_glb_strips_png_color_chunks(tmp_path: Path):
    png_path = tmp_path / "mouth_cal.png"
    png_bytes = _make_png_with_chunks([(b"iCCP", b"ICC\x00\x00" + zlib.compress(b"profile"))])
    png_path.write_bytes(png_bytes)

    gltf: dict[str, Any] = {"asset": {"version": "2.0"}}
    bin_buf = bytearray()
    tex_idx = embed_image_in_glb(gltf, bin_buf, png_path, mime_type="image/png", name="mouth")
    assert tex_idx == 0
    bv = gltf["bufferViews"][gltf["images"][0]["bufferView"]]
    embedded = bytes(bin_buf[bv["byteOffset"] : bv["byteOffset"] + bv["byteLength"]])
    assert b"iCCP" not in _list_png_chunk_types(embedded)
    assert "target" not in bv
    assert np.array_equal(
        np.asarray(Image.open(io.BytesIO(png_bytes))),
        np.asarray(Image.open(io.BytesIO(embedded))),
    )


def test_sanitize_fixes_sparse_and_strided_accessor_minmax_and_neg_zero(tmp_path: Path):
    gltf: dict[str, Any] = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}]}
    bin_buf = bytearray()

    # Base positions with -0.0 and intentionally wrong declared min/max
    pos = np.array([[-0.0, 0.5, -1.25], [2.0, -0.0, 0.25], [0.5, 1.5, 0.0]], dtype="<f4")
    bv_pos = _append_bv(gltf, bin_buf, pos.tobytes())
    acc_pos = _append_acc(
        gltf,
        {
            "bufferView": bv_pos,
            "componentType": 5126,
            "count": 3,
            "type": "VEC3",
            "min": [-9.0, -9.0, -9.0],
            "max": [9.0, 9.0, 9.0],
        },
    )

    # Sparse morph target (no base bufferView -> implicit 0.0) with uint16 indices and wrong tiny min/max
    sp_idx = np.array([1], dtype="<u2")
    sp_val = np.array([[0.25, -0.5, 0.0]], dtype="<f4")
    bv_sp_idx = _append_bv(gltf, bin_buf, sp_idx.tobytes(), target=34962)  # invalid target -> stripped
    bv_sp_val = _append_bv(gltf, bin_buf, sp_val.tobytes(), target=34962)  # invalid target -> stripped
    acc_sparse = _append_acc(
        gltf,
        {
            "componentType": 5126,
            "count": 3,
            "type": "VEC3",
            "min": [-3.9e-11, -0.5, -1.2e-10],
            "max": [0.25, 3.98e-10, 2.5e-10],
            "sparse": {
                "count": 1,
                "indices": {"bufferView": bv_sp_idx, "componentType": 5123},
                "values": {"bufferView": bv_sp_val},
            },
        },
    )

    # Strided VEC3 attribute (byteStride = 16) with wrong min/max
    interleaved = np.zeros((3, 4), dtype="<f4")
    interleaved[:, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype="<f4")
    bv_strided = _append_bv(gltf, bin_buf, interleaved.tobytes(), byte_stride=16)
    acc_strided = _append_acc(
        gltf,
        {
            "bufferView": bv_strided,
            "componentType": 5126,
            "count": 3,
            "type": "VEC3",
            "min": [-1.0, -1.0, -1.0],
            "max": [2.0, 2.0, 2.0],
        },
    )

    gltf["meshes"] = [
        {
            "name": "sparse_test",
            "primitives": [
                {
                    "attributes": {"POSITION": acc_pos, "NORMAL": acc_strided},
                    "targets": [{"POSITION": acc_sparse}],
                }
            ],
        }
    ]
    gltf["nodes"] = [{"name": "m", "mesh": 0}]

    in_glb = tmp_path / "in_sparse.glb"
    out_glb = tmp_path / "out_sparse.glb"
    write_glb(in_glb, gltf, bytes(bin_buf))

    summary = sanitize_glb_gltf2_compliance(in_glb, out_glb)
    assert summary["accessor_minmax_fixed"] == 3

    out_g, _ = read_glb(out_glb)
    out_pos_acc = out_g["accessors"][out_g["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    assert out_pos_acc["min"] == [0.0, 0.0, -1.25]
    assert out_pos_acc["max"] == [2.0, 1.5, 0.25]
    # Verify -0.0 normalized to +0.0
    for v in out_pos_acc["min"] + out_pos_acc["max"]:
        if v == 0.0:
            assert math.copysign(1.0, v) > 0.0

    out_sp_acc = out_g["accessors"][out_g["meshes"][0]["primitives"][0]["targets"][0]["POSITION"]]
    assert out_sp_acc["min"] == [0.0, -0.5, 0.0]
    assert out_sp_acc["max"] == [0.25, 0.0, 0.0]
    # Sparse bufferViews MUST NOT have target
    assert "target" not in out_g["bufferViews"][out_sp_acc["sparse"]["indices"]["bufferView"]]
    assert "target" not in out_g["bufferViews"][out_sp_acc["sparse"]["values"]["bufferView"]]

    out_strided_acc = out_g["accessors"][out_g["meshes"][0]["primitives"][0]["attributes"]["NORMAL"]]
    assert out_strided_acc["min"] == [0.0, 0.0, 0.0]
    assert out_strided_acc["max"] == [1.0, 1.0, 1.0]


def test_sanitize_promotes_identity_parented_skinned_nodes_only(tmp_path: Path):
    gltf: dict[str, Any] = {"asset": {"version": "2.0"}, "scene": 0}
    bin_buf = bytearray()
    mesh_idx = _make_minimal_triangle_mesh(gltf, bin_buf, with_tangent=False, with_skin_attrs=True)
    ibm = np.eye(4, dtype="<f4").reshape(1, 16)
    bv_ibm = _append_bv(gltf, bin_buf, ibm.tobytes())
    acc_ibm = _append_acc(
        gltf,
        {"bufferView": bv_ibm, "componentType": 5126, "count": 1, "type": "MAT4"},
    )
    gltf["skins"] = [{"joints": [0], "inverseBindMatrices": acc_ibm}]
    gltf["nodes"] = [
        {"name": "root_joint"},  # 0
        {"name": "skinned_direct", "mesh": mesh_idx, "skin": 0},  # 1 -> promoted
        {"name": "identity_group", "translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0], "children": [3]},  # 2
        {"name": "skinned_nested", "mesh": mesh_idx, "skin": 0},  # 3 -> promoted
        {"name": "rig_root", "children": [0, 1, 2]},  # 4
        {"name": "shifted_parent", "translation": [0.0, 1.0, 0.0], "children": [6]},  # 5
        {"name": "skinned_shifted", "mesh": mesh_idx, "skin": 0},  # 6 -> NOT promoted
    ]
    gltf["scenes"] = [{"name": "Scene", "nodes": [4, 5]}]

    in_glb = tmp_path / "in_skin.glb"
    out_glb = tmp_path / "out_skin.glb"
    write_glb(in_glb, gltf, bytes(bin_buf))

    summary = sanitize_glb_gltf2_compliance(in_glb, out_glb)
    assert summary["skinned_nodes_promoted"] == 2

    out_g, _ = read_glb(out_glb)
    scene_roots = out_g["scenes"][0]["nodes"]
    assert 1 in scene_roots
    assert 3 in scene_roots
    assert 6 not in scene_roots
    assert out_g["nodes"][4]["children"] == [0, 2]
    assert "children" not in out_g["nodes"][2]
    assert out_g["nodes"][5]["children"] == [6]


def test_sanitize_cleans_embedded_png_iccp_and_reclaims_bytes(tmp_path: Path):
    gltf: dict[str, Any] = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}]}
    bin_buf = bytearray()
    mesh_idx = _make_minimal_triangle_mesh(gltf, bin_buf, material_index=0, with_tangent=False)
    dirty_png = _make_png_with_chunks(
        [
            (b"iCCP", b"ICC\x00\x00" + zlib.compress(b"x" * 1024)),
            (b"gAMA", struct.pack(">I", 45455)),
            (b"pHYs", struct.pack(">IIB", 100, 200, 1)),
        ]
    )
    bv_img = _append_bv(gltf, bin_buf, dirty_png, target=34962)  # invalid target -> removed
    gltf["images"] = [{"bufferView": bv_img, "mimeType": "image/png", "name": "mouth_albedo"}]
    gltf["textures"] = [{"source": 0}]
    gltf["materials"] = [
        {"name": "mouth", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
    ]
    gltf["nodes"] = [{"name": "mouth_node", "mesh": mesh_idx}]

    in_glb = tmp_path / "in_png.glb"
    out_glb = tmp_path / "out_png.glb"
    write_glb(in_glb, gltf, bytes(bin_buf))

    summary = sanitize_glb_gltf2_compliance(in_glb, out_glb)
    assert summary["png_images_cleaned"] == 1
    assert summary["size_after_bytes"] < summary["size_before_bytes"]

    out_g, out_bin = read_glb(out_glb)
    im_bv = out_g["bufferViews"][out_g["images"][0]["bufferView"]]
    assert "target" not in im_bv
    cleaned_png = out_bin[im_bv["byteOffset"] : im_bv["byteOffset"] + im_bv["byteLength"]]
    types = _list_png_chunk_types(cleaned_png)
    assert b"iCCP" not in types
    assert b"gAMA" not in types
    assert b"pHYs" not in types
    assert np.array_equal(
        np.asarray(Image.open(io.BytesIO(dirty_png))),
        np.asarray(Image.open(io.BytesIO(cleaned_png))),
    )


def test_sanitize_preserves_tangents_and_texcoord0_by_default_and_optin_drop(tmp_path: Path):
    gltf: dict[str, Any] = {"asset": {"version": "2.0"}, "scene": 0}
    bin_buf = bytearray()

    png_ok = _make_png_with_chunks([])
    bv_tex = _append_bv(gltf, bin_buf, png_ok)
    gltf["images"] = [{"bufferView": bv_tex, "mimeType": "image/png", "name": "nrm"}]
    gltf["textures"] = [{"source": 0}]
    gltf["materials"] = [
        {"name": "eye_occlusion"},  # 0: no normals
        {"name": "skin_pbr", "normalTexture": {"index": 0}},  # 1: normalTexture
        {
            "name": "skin_aux_nrm",
            "extras": {"moppet": {"aux_texture_indices": {"micro_normal": 0}}},
        },  # 2: aux normal
        {
            "name": "skin_aux_sss_only",
            "extras": {"moppet": {"aux_texture_indices": {"sss_thickness": 0}}},
        },  # 3: no normal aux
    ]

    m0 = _make_minimal_triangle_mesh(
        gltf, bin_buf, material_index=0, with_tangent=True, with_morph_tangent=True
    )
    m1 = _make_minimal_triangle_mesh(gltf, bin_buf, material_index=1, with_tangent=True)
    m2 = _make_minimal_triangle_mesh(gltf, bin_buf, material_index=2, with_tangent=True)
    m3 = _make_minimal_triangle_mesh(gltf, bin_buf, material_index=3, with_tangent=True)
    gltf["nodes"] = [
        {"name": "n0", "mesh": m0},
        {"name": "n1", "mesh": m1},
        {"name": "n2", "mesh": m2},
        {"name": "n3", "mesh": m3},
    ]
    gltf["scenes"] = [{"nodes": [0, 1, 2, 3]}]

    in_glb = tmp_path / "in_tan.glb"
    out_default = tmp_path / "out_default.glb"
    out_drop = tmp_path / "out_drop.glb"
    write_glb(in_glb, gltf, bytes(bin_buf))

    orig_acc_count = len(gltf["accessors"])

    # Default mode MUST preserve ALL TANGENT and TEXCOORD_0 attributes (for anisotropic/custom shaders)
    summary_default = sanitize_glb_gltf2_compliance(in_glb, out_default)
    assert summary_default["unused_tangents_dropped"] == 0
    def_g, _ = read_glb(out_default)
    assert len(def_g["accessors"]) == orig_acc_count
    for mi in range(4):
        attrs = def_g["meshes"][mi]["primitives"][0]["attributes"]
        assert "TANGENT" in attrs
        assert "TEXCOORD_0" in attrs
    assert "TANGENT" in def_g["meshes"][0]["primitives"][0]["targets"][0]

    # Explicit opt-in drop_unused_tangents=True drops only non-normal TANGENT, NEVER TEXCOORD_0
    summary_drop = sanitize_glb_gltf2_compliance(in_glb, out_drop, drop_unused_tangents=True)
    assert summary_drop["unused_tangents_dropped"] == 2

    out_g, _ = read_glb(out_drop)
    assert len(out_g["accessors"]) == orig_acc_count - 3

    p0 = out_g["meshes"][0]["primitives"][0]
    p1 = out_g["meshes"][1]["primitives"][0]
    p2 = out_g["meshes"][2]["primitives"][0]
    p3 = out_g["meshes"][3]["primitives"][0]

    assert "TANGENT" not in p0["attributes"]
    assert "TANGENT" not in p0["targets"][0]
    assert "TEXCOORD_0" in p0["attributes"]

    assert "TANGENT" in p1["attributes"]
    assert "TEXCOORD_0" in p1["attributes"]

    assert "TANGENT" in p2["attributes"]
    assert "TEXCOORD_0" in p2["attributes"]

    assert "TANGENT" not in p3["attributes"]
    assert "TEXCOORD_0" in p3["attributes"]


def test_sanitize_assigns_strict_buffer_view_targets(tmp_path: Path):
    gltf: dict[str, Any] = {"asset": {"version": "2.0"}, "scene": 0}
    bin_buf = bytearray()

    m0 = _make_minimal_triangle_mesh(
        gltf,
        bin_buf,
        with_tangent=False,
        with_morph_tangent=False,
        with_skin_attrs=True,
        omit_targets=True,
    )
    # Dense morph target POSITION without target
    dpos = np.array([[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.0]], dtype="<f4")
    bv_morph = _append_bv(gltf, bin_buf, dpos.tobytes())
    acc_morph = _append_acc(
        gltf,
        {
            "bufferView": bv_morph,
            "componentType": 5126,
            "count": 3,
            "type": "VEC3",
            "min": [0.0, 0.0, 0.0],
            "max": [0.0, 0.1, 0.0],
        },
    )
    gltf["meshes"][m0]["primitives"][0]["targets"] = [{"POSITION": acc_morph}]

    # Skin IBM (erroneously given target -> must be removed)
    ibm = np.eye(4, dtype="<f4").reshape(1, 16)
    bv_ibm = _append_bv(gltf, bin_buf, ibm.tobytes(), target=34962)
    acc_ibm = _append_acc(
        gltf, {"bufferView": bv_ibm, "componentType": 5126, "count": 1, "type": "MAT4"}
    )
    gltf["skins"] = [{"joints": [0], "inverseBindMatrices": acc_ibm}]

    # Animation sampler (erroneously given target -> must be removed)
    t_in = np.array([0.0, 1.0], dtype="<f4")
    t_out = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="<f4")
    bv_ain = _append_bv(gltf, bin_buf, t_in.tobytes(), target=34962)
    bv_aout = _append_bv(gltf, bin_buf, t_out.tobytes(), target=34962)
    acc_ain = _append_acc(
        gltf,
        {"bufferView": bv_ain, "componentType": 5126, "count": 2, "type": "SCALAR"},
    )
    acc_aout = _append_acc(
        gltf,
        {"bufferView": bv_aout, "componentType": 5126, "count": 2, "type": "VEC3"},
    )
    gltf["animations"] = [
        {
            "samplers": [{"input": acc_ain, "output": acc_aout}],
            "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
        }
    ]

    gltf["nodes"] = [{"name": "joint0"}, {"name": "mesh0", "mesh": m0, "skin": 0}]
    gltf["scenes"] = [{"nodes": [0, 1]}]

    in_glb = tmp_path / "in_targets.glb"
    out_glb = tmp_path / "out_targets.glb"
    write_glb(in_glb, gltf, bytes(bin_buf))

    summary = sanitize_glb_gltf2_compliance(in_glb, out_glb)
    # 5 vertex attrs + 1 morph target + 1 index = 7 targets set
    assert summary["buffer_view_targets_set"] == 7

    out_g, _ = read_glb(out_glb)
    bvs = out_g["bufferViews"]
    accs = out_g["accessors"]
    prim = out_g["meshes"][0]["primitives"][0]
    for ai in prim["attributes"].values():
        assert bvs[accs[ai]["bufferView"]].get("target") == 34962
    assert bvs[accs[prim["targets"][0]["POSITION"]]["bufferView"]].get("target") == 34962
    assert bvs[accs[prim["indices"]]["bufferView"]].get("target") == 34963
    assert "target" not in bvs[accs[out_g["skins"][0]["inverseBindMatrices"]]["bufferView"]]
    anim_s = out_g["animations"][0]["samplers"][0]
    assert "target" not in bvs[accs[anim_s["input"]]["bufferView"]]
    assert "target" not in bvs[accs[anim_s["output"]]["bufferView"]]
    # Animation input min/max was also populated
    assert accs[anim_s["input"]]["min"] == [0.0]
    assert accs[anim_s["input"]]["max"] == [1.0]


def test_patch_glb_moppet_materials_sanitizes_and_cli_runs(tmp_path: Path):
    gltf: dict[str, Any] = {"asset": {"version": "2.0"}, "scene": 0}
    bin_buf = bytearray()
    gltf["materials"] = [{"name": "hero_skin"}]
    m0 = _make_minimal_triangle_mesh(
        gltf, bin_buf, material_index=0, with_tangent=True, with_skin_attrs=True, omit_targets=True
    )
    ibm = np.eye(4, dtype="<f4").reshape(1, 16)
    bv_ibm = _append_bv(gltf, bin_buf, ibm.tobytes())
    acc_ibm = _append_acc(
        gltf, {"bufferView": bv_ibm, "componentType": 5126, "count": 1, "type": "MAT4"}
    )
    gltf["skins"] = [{"joints": [0], "inverseBindMatrices": acc_ibm}]
    gltf["nodes"] = [
        {"name": "joint0"},
        {"name": "body", "mesh": m0, "skin": 0},
        {"name": "rig", "children": [0, 1]},
    ]
    gltf["scenes"] = [{"nodes": [2]}]

    in_glb = tmp_path / "in_patch.glb"
    out_glb = tmp_path / "out_patch.glb"
    cli_glb = tmp_path / "out_cli.glb"
    aux_png = tmp_path / "micro_normal.png"
    aux_png.write_bytes(
        _make_png_with_chunks([(b"iCCP", b"ICC\x00\x00" + zlib.compress(b"icc_bytes"))])
    )
    write_glb(in_glb, gltf, bytes(bin_buf))

    patch_glb_moppet_materials(
        in_glb,
        out_glb,
        {"skin": {"shader": "skin"}},
        aux_images={"skin": {"micro_normal": aux_png}},
    )
    out_g, out_bin = read_glb(out_glb)
    # Skinned node promoted to scene root
    assert 1 in out_g["scenes"][0]["nodes"]
    # TANGENT preserved because micro_normal aux map was attached!
    assert "TANGENT" in out_g["meshes"][0]["primitives"][0]["attributes"]
    # Aux PNG iCCP stripped
    im_bv = out_g["bufferViews"][out_g["images"][0]["bufferView"]]
    embedded = out_bin[im_bv["byteOffset"] : im_bv["byteOffset"] + im_bv["byteLength"]]
    assert b"iCCP" not in _list_png_chunk_types(embedded)

    # CLI entry point succeeds and preserves TANGENT + TEXCOORD_0 + accessor count by default
    assert _main([str(in_glb), str(cli_glb)]) == 0
    assert cli_glb.exists()
    cli_g, _ = read_glb(cli_glb)
    assert len(cli_g["accessors"]) == len(gltf["accessors"])
    assert "TANGENT" in cli_g["meshes"][0]["primitives"][0]["attributes"]
    assert "TEXCOORD_0" in cli_g["meshes"][0]["primitives"][0]["attributes"]

    # patch_glb_moppet_materials without normal maps also preserves TANGENT + TEXCOORD_0 by default
    out_no_aux = tmp_path / "out_no_aux.glb"
    patch_glb_moppet_materials(in_glb, out_no_aux, {"skin": {"shader": "skin"}})
    no_aux_g, _ = read_glb(out_no_aux)
    assert len(no_aux_g["accessors"]) == len(gltf["accessors"])
    assert "TANGENT" in no_aux_g["meshes"][0]["primitives"][0]["attributes"]
    assert "TEXCOORD_0" in no_aux_g["meshes"][0]["primitives"][0]["attributes"]


def _assert_real_glb_roundtrip_parity(
    src: Path,
    dst: Path,
    *,
    expected_min_tangents: int,
) -> None:
    if not src.exists():
        pytest.skip(f"Real GLB fixture not present: {src}")

    summary = sanitize_glb_gltf2_compliance(src, dst)
    assert summary["skinned_nodes_promoted"] >= expected_min_tangents
    assert summary["unused_tangents_dropped"] == 0

    sc_orig = glb_scene.load_scene(src)
    sc_clean = glb_scene.load_scene(dst)
    assert len(sc_orig.prims) == len(sc_clean.prims)

    # Verify 100% preservation of accessors, skins/joints, materials, morph targets, and vertex attributes (incl. TANGENT & TEXCOORD_0)
    orig_g, orig_bin = read_glb(src)
    clean_g, clean_bin = read_glb(dst)
    assert len(orig_g.get("accessors", [])) == len(clean_g.get("accessors", []))
    assert len(orig_g.get("materials", [])) == len(clean_g.get("materials", []))
    assert [m.get("name") for m in orig_g.get("materials", [])] == [
        m.get("name") for m in clean_g.get("materials", [])
    ]
    assert len(orig_g.get("skins", [])) == len(clean_g.get("skins", []))
    for s_orig, s_clean in zip(orig_g.get("skins", []), clean_g.get("skins", []), strict=True):
        assert s_orig["joints"] == s_clean["joints"]
        ibm_orig = glb_scene._accessor(orig_g, orig_bin, s_orig["inverseBindMatrices"])
        ibm_clean = glb_scene._accessor(clean_g, clean_bin, s_clean["inverseBindMatrices"])
        assert np.array_equal(ibm_orig, ibm_clean)

    orig_tangent_count = 0
    clean_tangent_count = 0
    for m_orig, m_clean in zip(orig_g.get("meshes", []), clean_g.get("meshes", []), strict=True):
        assert m_orig.get("name") == m_clean.get("name")
        assert m_orig.get("extras", {}).get("targetNames") == m_clean.get("extras", {}).get(
            "targetNames"
        )
        for pr_o, pr_c in zip(m_orig["primitives"], m_clean["primitives"], strict=True):
            assert sorted(pr_o["attributes"].keys()) == sorted(pr_c["attributes"].keys())
            if "TANGENT" in pr_o["attributes"]:
                orig_tangent_count += 1
            if "TANGENT" in pr_c["attributes"]:
                clean_tangent_count += 1
            assert "TEXCOORD_0" in pr_c["attributes"]
            for attr_name in pr_o["attributes"]:
                arr_o = glb_scene._accessor(orig_g, orig_bin, pr_o["attributes"][attr_name])
                arr_c = glb_scene._accessor(clean_g, clean_bin, pr_c["attributes"][attr_name])
                assert np.array_equal(arr_o, arr_c), f"Attribute {attr_name} diverged!"
            assert len(pr_o.get("targets", [])) == len(pr_c.get("targets", []))

    assert orig_tangent_count == expected_min_tangents
    assert clean_tangent_count == orig_tangent_count

    pose = {"jawOpen": 0.7, "eyeBlinkLeft": 1.0, "mouthSmileLeft": 0.8}
    w_orig = sc_orig.world_matrices()
    w_clean = sc_clean.world_matrices()

    max_rest_mm = 0.0
    max_posed_mm = 0.0
    for p_orig, p_clean in zip(sc_orig.prims, sc_clean.prims, strict=True):
        assert p_orig.mesh_name == p_clean.mesh_name
        v_orig_rest = sc_orig.posed(p_orig, weights=None, _world=w_orig)
        v_clean_rest = sc_clean.posed(p_clean, weights=None, _world=w_clean)
        max_rest_mm = max(
            max_rest_mm,
            float(np.max(np.linalg.norm(v_orig_rest - v_clean_rest, axis=1)) * 1000.0),
        )

        v_orig_pose = sc_orig.posed(p_orig, weights=pose, _world=w_orig)
        v_clean_pose = sc_clean.posed(p_clean, weights=pose, _world=w_clean)
        max_posed_mm = max(
            max_posed_mm,
            float(np.max(np.linalg.norm(v_orig_pose - v_clean_pose, axis=1)) * 1000.0),
        )

        if p_orig.uv0 is not None:
            assert p_clean.uv0 is not None
            assert np.array_equal(p_orig.uv0, p_clean.uv0)

    assert max_rest_mm == 0.0
    assert max_posed_mm == 0.0

    # Verify all skinned mesh nodes are root nodes in scenes[0]
    scene_roots = set(clean_g["scenes"][0]["nodes"])
    for ni, node in enumerate(clean_g["nodes"]):
        if "skin" in node:
            assert ni in scene_roots
            assert ni not in sc_clean.parents


def test_real_glb_roundtrip_parity_bind08_det5_rex(tmp_path: Path):
    src = (
        Path(__file__).resolve().parents[2]
        / "out"
        / "v4_dev"
        / "bind08_det5"
        / "rex05"
        / "hero_lod0.glb"
    )
    _assert_real_glb_roundtrip_parity(
        src,
        tmp_path / "bind08_det5_rex_sanitized.glb",
        expected_min_tangents=12,
    )


def test_real_glb_roundtrip_parity_bind08_det5_vela(tmp_path: Path):
    src = (
        Path(__file__).resolve().parents[2]
        / "out"
        / "v4_dev"
        / "bind08_det5"
        / "vela05"
        / "hero_lod0.glb"
    )
    _assert_real_glb_roundtrip_parity(
        src,
        tmp_path / "bind08_det5_vela_sanitized.glb",
        expected_min_tangents=13,
    )

"""Read-only regression fixtures for the GLB handoff. No Blender or network."""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from moppet.export.glb_conformance import check_glb


def _character(
    *, nested: bool = False, stale: bool = False, profile: bool = False, color: int = 60,
) -> tuple[dict[str, Any], bytearray]:
    payload = bytearray()
    views = []

    def append(data: bytes, **kw: int) -> int:
        payload.extend(bytes(-len(payload) % 4))
        views.append(dict(buffer=0, byteOffset=len(payload), byteLength=len(data), **kw))
        payload.extend(data)
        return len(views) - 1

    def attr(view: int, kind: str, code: int = 5126, **kw: Any) -> dict[str, Any]:
        return dict(bufferView=view, componentType=code, type=kind, count=3, **kw)

    # A strided VEC3 with non-zero offsets and sentinel padding outside the bounds.
    positions = append(np.array([[9, 0, 0, 0], [9, 1, 0, 0], [9, 0, 1, 0]], '<f4').tobytes(), byteStride=16)
    ids = append(bytes([1, 2]))
    change = append(np.array([[1, 0, 1], [2, 0, 0]], '<f4').tobytes())
    tangent = append(struct.pack("<4f", 1, 0, 0, 1) * 3)
    tex = append(struct.pack("<6f", 0, 0, 1, 0, 0, 1))
    joints = append(bytes(12))
    weights = append(struct.pack("<4f", 1, 0, 0, 0) * 3)
    im = io.BytesIO()
    info = PngInfo()
    if profile:
        info.add(b"gAMA", struct.pack(">I", 45455))
    Image.new("RGB", (2, 2), (color, 30, 10)).save(im, format="PNG", pnginfo=info)
    png = append(im.getvalue())
    shape = {
        "componentType": 5126,
        "count": 3,
        "type": "VEC3",
        "min": [-1e-19 if stale else 0, 0, 0],
        "max": [2, 0, 1],
        "sparse": {
            "count": 2,
            "indices": {"bufferView": ids, "componentType": 5121},
            "values": {"bufferView": change},
        },
    }
    return {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(payload)}],
        "bufferViews": views,
        "accessors": [
            attr(positions, "VEC3", byteOffset=4, min=[0, 0, 0], max=[1, 1, 0]), shape,
            attr(tangent, "VEC4"), attr(tex, "VEC2"), attr(joints, "VEC4", 5121), attr(weights, "VEC4"),
        ],
        "images": [{"bufferView": png, "mimeType": "image/png"}],
        "materials": [{"name": "tearline"}],
        "meshes": [{
            "weights": [0.0],
            "extras": {"targetNames": ["eyeLookDownLeft"]},
            "primitives": [{
                "attributes": {"POSITION": 0, "TANGENT": 2, "TEXCOORD_0": 3, "JOINTS_0": 4, "WEIGHTS_0": 5},
                "material": 0,
                "targets": [{"POSITION": 1}],
            }],
        }],
        "nodes": [{"children": [1, 2] if nested else [1]}, {"name": "head"}, {"mesh": 0, "skin": 0}],
        "skins": [{"joints": [1]}],
        "scenes": [{"nodes": [0] if nested else [0, 2]}],
        "scene": 0,
    }, payload


def _save(path: Path, doc: dict[str, Any], data: bytearray) -> Path:
    j = json.dumps(doc, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    binary = data + bytes(-len(data) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(j) + len(binary), len(j), b"JSON")
                     + j + struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return path


def test_sparse_and_parented_to_root_without_any_payload_changes(tmp_path: Path) -> None:
    original = _save(tmp_path / "old.glb", *_character(nested=True, profile=True, stale=True))
    normalized = _save(tmp_path / "new.glb", *_character())
    before = [p.read_bytes() for p in (original, normalized)]
    result = check_glb(normalized, reference=original)
    assert result["ok"]
    assert not check_glb(original)["ok"]
    issues = result["reference"]["issues"]
    assert len(issues) == 2 and "accessors/1/min" in issues[0] and "NON_ROOT" in issues[1]
    assert result["removed_png_metadata"][0]["chunks"][0].startswith("gAMA/")
    assert before == [p.read_bytes() for p in (original, normalized)]


@pytest.mark.parametrize("slot", [0, 2, 3, 4, 5, 6])
def test_reject_silent_vertex_morph_uv_or_joint_data_loss(tmp_path: Path, slot: int) -> None:
    d, data = _character()
    original = _save(tmp_path / "old.glb", d, data)
    data[d["bufferViews"][slot]["byteOffset"] + (4 if slot == 0 else 0)] ^= 1
    result = check_glb(_save(tmp_path / "new.glb", d, data), reference=original)
    assert "accessors" in result["payload_changes"] and not result["ok"]


@pytest.mark.parametrize("attribute", ["TANGENT", "TEXCOORD_0"])
def test_preserve_procedural_shader_inputs(tmp_path: Path, attribute: str) -> None:
    d, data = _character()
    original = _save(tmp_path / "old.glb", d, data)
    del d["meshes"][0]["primitives"][0]["attributes"][attribute]
    assert "meshes" in check_glb(_save(tmp_path / "new.glb", d, data), reference=original)["payload_changes"]


def test_png_pixels_and_color_metadata_substitution_are_detected(tmp_path: Path) -> None:
    old = _save(tmp_path / "old.glb", *_character())
    for i, source in enumerate((_character(color=61), _character(profile=True))):
        after = check_glb(_save(tmp_path / f"{i}.glb", *source), reference=old)
        assert not after["ok"] and after["payload_changes"][0].startswith("images")


@pytest.mark.parametrize("issue", ["transform", "animated", "scene", "node", "material", "target", "descendant"])
def test_sensitive_hierarchy_and_binding_changes_are_blocking(tmp_path: Path, issue: str) -> None:
    d, data = _character(nested=True)
    if issue == "transform":
        d["nodes"][0]["translation"] = [0, 0, 1]
    elif issue == "animated":
        d["animations"] = [{"channels": [{"target": {"node": 0, "path": "rotation"}}], "samplers": []}]
    elif issue == "descendant":
        d["nodes"].append({"name": "marker"})
        d["nodes"][2]["children"] = [3]
    old = _save(tmp_path / "old.glb", d, data)
    d["nodes"][0]["children"] = [1]
    d["scenes"][0]["nodes"].append(2)
    if issue == "scene":
        d["scenes"].append({"nodes": [2]})
    if issue == "node":
        d["skins"][0]["joints"] = [0]
    if issue == "material":
        d["materials"][0]["name"] = "changed"
    if issue == "target":
        d["meshes"][0]["extras"]["targetNames"] = ["other"]
    assert not check_glb(_save(tmp_path / "new.glb", d, data), reference=old)["ok"]


@pytest.mark.parametrize("issue", ["short", "offset", "index", "duplicate", "reversed", "stride", "crc", "cycle"])
def test_reject_corrupt_data(tmp_path: Path, issue: str) -> None:
    d, data = _character()
    if issue == "offset":
        d["accessors"][0]["byteOffset"] = 8
    if issue == "stride":
        d["bufferViews"][2]["byteStride"] = 12
    if issue in ("index", "duplicate", "reversed"):
        j = d["bufferViews"][1]["byteOffset"]
        data[j:j + 2] = {"index": b"\x01\x03", "duplicate": b"\x01\x01", "reversed": b"\x02\x01"}[issue]
    if issue == "crc":
        data[-3] ^= 1
    if issue == "cycle":
        d["nodes"][2]["children"] = [2]
    p = _save(tmp_path / "bad.glb", d, data)
    if issue == "short":
        p.write_bytes(p.read_bytes()[:-2])
    with pytest.raises(ValueError):
        check_glb(p)


def test_dense_sparse_overrides_replace_extrema_and_all_rows_can_be_nonzero(tmp_path: Path) -> None:
    d, data = _character()
    a = d["accessors"][1]
    a.update(bufferView=0, byteOffset=4)
    # Remove both non-zero extrema of the base and recompute from overrides.
    assert check_glb(_save(tmp_path / "dense.glb", d, data))["ok"]
    del a["bufferView"], a["byteOffset"]
    a.update(min=[1, 0, 0])
    a["sparse"]["count"] = 3
    i = d["bufferViews"][1]["byteOffset"]
    data[i:i + 3] = b"\x00\x01\x02"
    d["bufferViews"][1]["byteLength"] = 3
    extra = struct.pack("<3f", 1, 0, 0)
    j = d["bufferViews"][2]["byteOffset"]
    data[j:j] = extra
    d["bufferViews"][2]["byteLength"] += len(extra)
    for view in d["bufferViews"][3:]:
        view["byteOffset"] += len(extra)
    d["buffers"][0]["byteLength"] = len(data)
    assert check_glb(_save(tmp_path / "all.glb", d, data))["ok"]


@pytest.mark.parametrize("relation", ["joint", "skeleton"])
def test_parent_may_be_a_runtime_driver_even_without_an_animation(tmp_path: Path, relation: str) -> None:
    d, data = _character(nested=True)
    if relation == "joint":
        d["skins"][0]["joints"] = [0]
    else:
        d["skins"][0]["skeleton"] = 0
    old = _save(tmp_path / "old.glb", d, data)
    d["nodes"][0]["children"] = [1]
    d["scenes"][0]["nodes"].append(2)
    result = check_glb(_save(tmp_path / "new.glb", d, data), reference=old)
    assert "nodes" in result["payload_changes"] and not result["ok"]


@pytest.mark.parametrize("field, wrong", [("min", [-1e-22, 0, 0]), ("max", [2, 1e-20, 1])])
def test_sub_epsilon_dropped_rows_require_exact_float32_bounds(
    tmp_path: Path, field: str, wrong: list[float],
) -> None:
    d, data = _character()
    d["accessors"][1][field] = wrong
    result = check_glb(_save(tmp_path / "tiny.glb", d, data))
    assert len(result["issues"]) == 1
    assert f"accessors/1/{field}" in result["issues"][0]


def test_fully_implicit_zero_and_missing_bound(tmp_path: Path) -> None:
    d, data = _character()
    a = d["accessors"][1]
    del a["sparse"]
    a["max"] = [0, 0, 0]
    assert check_glb(_save(tmp_path / "zero.glb", d, data))["ok"]
    del a["min"]
    assert not check_glb(_save(tmp_path / "missing.glb", d, data))["ok"]


def test_check_animation_time_bounds_and_retain_sampler_data(tmp_path: Path) -> None:
    d, data = _character()
    i = len(d["accessors"])
    # Read the sentinel column as a strided animation test track.
    d["accessors"].append({
        "bufferView": 0, "count": 3, "componentType": 5126, "type": "SCALAR", "min": [0], "max": [2],
    })
    for t in range(3):
        struct.pack_into("<f", data, 16 * t, t)
    d["animations"] = [{
        "channels": [{"sampler": 0, "target": {"node": 2, "path": "weights"}}],
        "samplers": [{"input": i, "output": i}],
    }]
    old = _save(tmp_path / "old.glb", d, data)
    assert check_glb(old)["ok"]
    d["accessors"][i]["max"] = [3]
    d["animations"][0]["samplers"][0]["interpolation"] = "STEP"
    report = check_glb(_save(tmp_path / "new.glb", d, data), reference=old)
    assert "animations" in report["payload_changes"] and f"accessors/{i}/max" in report["issues"][0]


@pytest.mark.parametrize("extension", ["EXT_meshopt_compression", "KHR_draco_mesh_compression"])
def test_never_certify_undecoded_geometry(tmp_path: Path, extension: str) -> None:
    d, data = _character()
    d["extensionsUsed"] = [extension]
    with pytest.raises(ValueError, match="decoder"):
        check_glb(_save(tmp_path / "compressed.glb", d, data))


def test_report_each_wrong_component_including_signed_tiny_values(tmp_path: Path) -> None:
    d, data = _character()
    d["accessors"][1]["min"] = [-2.05e-18, -3.91e-11, -2.98e-18]
    report = check_glb(_save(tmp_path / "all_extrema.glb", d, data))
    assert [issue.split(" ")[0] for issue in report["issues"]] == [f"accessors/1/min/{i}" for i in range(3)]


def test_round_bounds_to_the_same_float32_as_the_viewer_validator(tmp_path: Path) -> None:
    d, data = _character()
    # Half a ULP above 1.0 rounds back to 1.0 (ties to even).
    d["accessors"][0]["max"][0] = 1 + 2**-24
    assert check_glb(_save(tmp_path / "rounded.glb", d, data))["ok"]
    for step in (2**-23, -(2**-24)):
        d["accessors"][0]["max"][0] = 1 + step
        assert not check_glb(_save(tmp_path / "different.glb", d, data))["ok"]

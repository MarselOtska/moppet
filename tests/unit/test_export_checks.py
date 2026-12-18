"""Tests for eval/export_checks.py (glTF validation + Node/three + Blender FBX/USD round trips)."""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "export_checks", Path(__file__).resolve().parents[2] / "eval" / "export_checks.py")
ec = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ec)


def make_cube_glb(path: Path, mutate=None) -> Path:
    """A tiny valid skinned cube: positions, normals, indices, 1 material, 1 skin with 2 joints, 1 morph target."""
    p = np.array([[x, y, z] for z in (0, 1) for y in (-.5, .5) for x in (-.5, .5)], dtype="<f4")
    idx = np.array([0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
                    2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5], dtype="<u2")
    n = (p - np.array([0, 0, .5], dtype="<f4"))
    n = (n / np.linalg.norm(n, axis=1, keepdims=True)).astype("<f4")
    joints = np.zeros((8, 4), dtype="<u1")
    joints[:, 0] = np.where(p[:, 2] > .5, 1, 0)
    weights = np.zeros((8, 4), dtype="<f4")
    weights[:, 0] = 1.0
    ibm = np.tile(np.eye(4, dtype="<f4"), (2, 1, 1)).reshape(2, 16)
    morph = (p * 0.1).astype("<f4")
    chunks = [p, n, idx, joints, weights, ibm, morph]
    blob, views, accs = b"", [], []
    for a in chunks:
        raw = a.tobytes()
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)})
        blob += raw + b"\0" * (-len(raw) % 4)

    def acc(bv, ct, cnt, typ, **kw):
        accs.append({"bufferView": bv, "componentType": ct, "count": cnt, "type": typ, **kw})

    acc(0, 5126, 8, "VEC3", min=p.min(0).tolist(), max=p.max(0).tolist())
    acc(1, 5126, 8, "VEC3")
    acc(2, 5123, len(idx), "SCALAR")
    acc(3, 5121, 8, "VEC4")
    acc(4, 5126, 8, "VEC4")
    acc(5, 5126, 2, "MAT4")
    acc(6, 5126, 8, "VEC3", min=morph.min(0).tolist(), max=morph.max(0).tolist())
    j = {
        "asset": {"version": "2.0", "generator": "test"},
        "scene": 0, "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"name": "cube", "mesh": 0, "skin": 0}, {"name": "root", "children": [2]}, {"name": "bone"}],
        "meshes": [{"name": "cube", "primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 3, "WEIGHTS_0": 4}, "indices": 2, "material": 0,
            "targets": [{"POSITION": 6}]}], "weights": [0.0], "extras": {"targetNames": ["puff"]}}],
        "skins": [{"joints": [1, 2], "inverseBindMatrices": 5}],
        "materials": [{"name": "m", "pbrMetallicRoughness": {"baseColorFactor": [.8, .2, .2, 1], "metallicFactor": 0,
                                                              "roughnessFactor": .6}}],
        "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accs,
    }
    if mutate:
        blob = mutate(j, blob) or blob
        j["buffers"][0]["byteLength"] = len(blob)
    js = json.dumps(j).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return path


@pytest.fixture(scope="module")
def cube_result(tmp_path_factory):
    d = tmp_path_factory.mktemp("cube")
    glb = make_cube_glb(d / "cube.glb")
    return ec.check_exports(glb, d / "out")


def test_cube_validates_clean(tmp_path):
    r = ec.validate_glb(make_cube_glb(tmp_path / "c.glb"))
    assert r["ok"], r["errors"]
    assert r["stats"]["vertices"] == 8 and r["stats"]["triangles"] == 12 and r["stats"]["morph_targets_total"] == 1


def test_cube_full_pass(cube_result):
    r = cube_result
    assert r["passed"], r["failures"]
    assert r["checks"]["gltf_spec"]["ok"] and r["checks"]["blender_import"]["ok"]
    assert r["checks"]["fbx"]["ok"] and r["checks"]["usd"]["ok"]
    assert r["checks"]["three"]["ok"] in (True, None)
    inv = r["checks"]["blender_import"]["inventory"]
    assert inv["meshes"] == 1 and inv["armatures"] == 1 and inv["shape_keys"] == 1 and inv["vertices"] == 8
    # W-305: temporary round-trip FBX/USD cleaned up by default when keep_exports=False
    assert not (Path(r["out_dir"]) / "export_check.fbx").exists()


def test_corrupted_glb_fails(tmp_path):
    glb = make_cube_glb(tmp_path / "c.glb")
    bad = tmp_path / "bad.glb"
    bad.write_bytes(glb.read_bytes()[:200])
    r = ec.check_exports(bad, tmp_path / "out")
    assert not r["passed"]
    assert r["checks"]["gltf_spec"]["ok"] is False and r["checks"]["gltf_spec"]["errors"]
    assert any(f.startswith("gltf_spec:") for f in r["failures"])


def test_garbage_magic_fails(tmp_path):
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"NOPE" + b"\0" * 64)
    r = ec.validate_glb(bad)
    assert not r["ok"] and "magic" in r["errors"][0]


def _fails(tmp_path, mutate, needle):
    r = ec.validate_glb(make_cube_glb(tmp_path / "m.glb", mutate))
    assert not r["ok"], "mutation was not detected"
    assert any(needle in e for e in r["errors"]), r["errors"]


def test_index_out_of_range(tmp_path):
    def m(j, blob):
        off = j["bufferViews"][2]["byteOffset"]
        return blob[:off] + struct.pack("<H", 99) + blob[off + 2:]
    _fails(tmp_path, m, "index 99 >= vertex count")


def test_weights_not_normalised(tmp_path):
    def m(j, blob):
        off = j["bufferViews"][4]["byteOffset"]
        return blob[:off] + struct.pack("<f", 0.5) + blob[off + 4:]
    _fails(tmp_path, m, "weights not summing to 1")


def test_nan_position(tmp_path):
    def m(j, blob):
        off = j["bufferViews"][0]["byteOffset"]
        return blob[:off] + struct.pack("<f", float("nan")) + blob[off + 4:]
    _fails(tmp_path, m, "NaN")


def test_bad_minmax(tmp_path):
    def m(j, blob):
        j["accessors"][0]["max"] = [9, 9, 9]
    _fails(tmp_path, m, ".max")


def test_missing_references(tmp_path):
    def m(j, blob):
        j["meshes"][0]["primitives"][0]["material"] = 5
        j["skins"][0]["joints"] = [1, 77]
    r = ec.validate_glb(make_cube_glb(tmp_path / "m.glb", m))
    assert any("materials" in e for e in r["errors"]) and any("nodes" in e for e in r["errors"])


def test_undeclared_extension(tmp_path):
    def m(j, blob):
        j["materials"][0]["extensions"] = {"KHR_materials_sheen": {"sheenRoughnessFactor": .3}}
    _fails(tmp_path, m, "not declared in extensionsUsed")


def test_joint_index_beyond_skin(tmp_path):
    def m(j, blob):
        off = j["bufferViews"][3]["byteOffset"]
        return blob[:off] + bytes([5]) + blob[off + 1:]
    _fails(tmp_path, m, "joint index 5")


def test_bufferview_overrun(tmp_path):
    def m(j, blob):
        j["bufferViews"][0]["byteLength"] = 10_000
    _fails(tmp_path, m, "exceeds buffer")

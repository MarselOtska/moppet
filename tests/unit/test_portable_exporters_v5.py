"""Goal 30 unit tests: Clean-room OpenUSD `BasisCurves` (`.usda`) & glTF 2.0 rigged hair cards (`.glb`) exporters."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from moppet.hair.portable_exporters import (
    export_gltf2_rigged_hair_cards_glb,
    export_usd_basis_curves_usda,
)


def test_usd_basis_curves_and_gltf2_rigged_cards_exporters(tmp_path: Path) -> None:
    """Verify valid USDA BasisCurves (static + timeSamples) and binary glTF 2.0 GLB with skins & animations."""
    rng = np.random.default_rng(2030)
    N, P = 64, 8
    t = np.linspace(0.0, 1.0, P, dtype=np.float32)[None, :, None]
    roots = rng.uniform(-0.08, 0.08, size=(N, 1, 3)).astype(np.float32)
    roots[..., 2] += 1.60
    st0 = roots + np.array([0.0, 0.0, -0.14], np.float32) * t
    st1 = st0 + np.array([0.02, 0.0, 0.0], np.float32) * (t ** 1.5)
    rad = np.full(N, 0.000034, dtype=np.float32)
    rgb = np.full((N, 3), [0.60, 0.54, 0.44], dtype=np.float32)
    uv = rng.uniform(0.0, 1.0, size=(N, 2)).astype(np.float32)
    lid = (np.arange(N, dtype=np.int32) // 8)

    # 1. Animated USDA BasisCurves
    usd_p = tmp_path / "groom_anim.usda"
    uinfo = export_usd_basis_curves_usda(
        usd_p, st0, radii_m=rad, rgb_lin=rgb, root_uv=uv, lock_id=lid,
        time_samples={0: st0, 12: st1}, max_curves=64,
    )
    assert uinfo["n_curves"] == 64 and uinfo["has_time_samples"] and abs(uinfo["mean_width_um"] - 68.0) < 0.5
    txt = usd_p.read_text(encoding="utf-8")
    assert txt.startswith("#usda 1.0") and 'def BasisCurves "Strands"' in txt and "points.timeSamples" in txt

    # 2. Skinned & Animated glTF 2.0 GLB Hair Cards
    glb_p = tmp_path / "cards_rigged.glb"
    ginfo = export_gltf2_rigged_hair_cards_glb(glb_p, st0, lid, rgb, n_cards=32, n_bones=8)
    assert ginfo["n_cards"] == 32 and ginfo["n_joints"] == 9 and ginfo["n_animations"] == 1
    raw = glb_p.read_bytes()
    magic, ver, total_len = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and ver == 2 and total_len == len(raw)
    j_len, j_type = struct.unpack("<II", raw[12:20])
    assert j_type == 0x4E4F534A
    gltf = json.loads(raw[20: 20 + j_len].decode("utf-8"))
    assert len(gltf["skins"]) == 1 and len(gltf["animations"]) == 1
    prim_attr = gltf["meshes"][0]["primitives"][0]["attributes"]
    assert "JOINTS_0" in prim_attr and "WEIGHTS_0" in prim_attr

    # Regression for issue #2: glTF 2.0 requires zero-weight skinning slots to use joint index 0.
    def _read_vec4(attr_name: str, expected_comp: int, dtype: str) -> np.ndarray:
        acc = gltf["accessors"][prim_attr[attr_name]]
        bv = gltf["bufferViews"][acc["bufferView"]]
        assert acc["type"] == "VEC4" and acc["componentType"] == expected_comp
        offset = 28 + j_len + bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.frombuffer(raw, dtype=dtype, count=4 * acc["count"], offset=offset)

    j_arr = _read_vec4("JOINTS_0", 5121, "u1")
    w_arr = _read_vec4("WEIGHTS_0", 5126, "<f4")
    assert np.all(j_arr[w_arr == 0.0] == 0)

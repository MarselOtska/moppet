"""Unit tests for schemas, pluggable BaseMeshAdapter registry, GpuGuard, and GLB extras patching."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from moppet.base.manifest import AdapterRegistry, CustomBaseMeshAdapter
from moppet.core.gpu_guard import GpuBusyError, GpuGuard, GpuStatus
from moppet.core.mesh_io import patch_glb_moppet_materials, read_glb, write_glb
from moppet.schema import (
    BaseParams,
    BaseTopologyManifest,
    MoppetMaterialExtras,
    CharacterRecipe,
    RigSpec,
    save_json,
)


def test_pluggable_custom_base_mesh_adapter(tmp_path: Path):
    npz_p = tmp_path / "custom_head.npz"
    glb_p = tmp_path / "custom.glb"
    np.savez(npz_p, verts=np.zeros((4, 3), np.float32), faces=np.array([[0, 1, 2]], np.int32))
    write_glb(glb_p, {"asset": {"version": "2.0"}}, b"")

    manifest = BaseTopologyManifest(
        adapter_id="custom_cc5_v1",
        vertex_count=4,
        face_count=1,
        head_npz_path=str(npz_p),
        blend_path=str(tmp_path / "custom.blend"),
        glb_path=str(glb_p),
        rig_spec=RigSpec(bone_count=53),
        morph_names=["eyeBlinkLeft", "jawOpen"],
    )
    m_path = save_json(manifest, tmp_path / "custom_manifest.json")

    reg = AdapterRegistry()
    adapter = reg.create(str(m_path))
    assert isinstance(adapter, CustomBaseMeshAdapter)
    loaded = adapter.build(BaseParams(), tmp_path)
    assert loaded.adapter_id == "custom_cc5_v1"
    assert loaded.morph_names == ["eyeBlinkLeft", "jawOpen"]


def test_gpu_guard_fail_fast_when_comfy_busy():
    busy = GpuStatus(
        cuda_available=True,
        vram_free_mb=18000,
        vram_total_mb=24564,
        comfy_queue_running=1,
        comfy_queue_pending=0,
    )
    with patch("moppet.core.gpu_guard.get_gpu_status", return_value=busy):
        with pytest.raises(GpuBusyError, match="ComfyUI busy"):
            with GpuGuard(policy="fail_fast"):
                pass


def test_glb_extras_moppet_roundtrip_with_aux_texture(tmp_path: Path):
    in_glb = tmp_path / "in.glb"
    out_glb = tmp_path / "out.glb"
    aux_png = tmp_path / "sss.png"
    Image.fromarray(np.full((16, 16, 3), 128, dtype=np.uint8)).save(aux_png)

    write_glb(
        in_glb,
        {
            "asset": {"version": "2.0"},
            "materials": [{"name": "vela_skin"}, {"name": "moppet_hair_cards"}],
        },
        b"\x00\x00\x00\x00",
    )

    patch_glb_moppet_materials(
        in_glb,
        out_glb,
        {
            "skin": MoppetMaterialExtras(shader="skin", sss_strength=0.42).model_dump(),
            "hair_cards": MoppetMaterialExtras(shader="hair_card", two_pass_alpha=True).model_dump(),
        },
        aux_images={"skin": {"sss_thickness": aux_png}},
    )

    gltf, bin_bytes = read_glb(out_glb)
    assert len(bin_bytes) > 4
    skin_mat = gltf["materials"][0]
    hair_mat = gltf["materials"][1]
    assert skin_mat["extras"]["moppet"]["shader"] == "skin"
    assert "sss_thickness" in skin_mat["extras"]["moppet"]["aux_texture_indices"]
    assert hair_mat["extras"]["moppet"]["shader"] == "hair_card"
    assert hair_mat["extras"]["moppet"]["two_pass_alpha"] is True


def test_recipe_bounds_validation():
    r = CharacterRecipe(name="test", refs_dir=".")
    assert r.skin.grazing_cutoff == 0.35
    assert r.hair.max_triangles == 25000
    with pytest.raises(Exception):
        r.face.model_copy(update={"jaw_taper_mm": 999.0})
        CharacterRecipe(name="test", refs_dir=".", face={"jaw_taper_mm": 999.0})


def test_find_angelo_env_override(tmp_path: Path, monkeypatch):
    from moppet.core.paths import find_angelo

    fake_exe = tmp_path / "Angelo.exe"
    fake_exe.write_bytes(b"")
    monkeypatch.setenv("MOPPET_ANGELO", str(fake_exe))
    assert find_angelo() == fake_exe

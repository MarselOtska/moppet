"""Unit tests for Goal 16 — Canonical-Derived Hair Cards & Native WebGPU Hair Splat Packing."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np

from moppet.hair.canonical_cards import derive_canonical_hair_cards, pack_webgpu_hair_splat_bundle

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_derive_canonical_hair_cards_geometry_uvs_and_tip_taper():
    rng = np.random.default_rng(16)
    n_g, P = 64, 12
    az = np.linspace(0.0, 2.0 * np.pi, n_g, endpoint=False)
    el = rng.uniform(0.3, 1.2, size=n_g)
    hc = np.array([0.0, -0.06, 1.58], dtype=np.float32)
    roots = hc[None, :] + np.stack([0.08 * np.cos(el) * np.cos(az), 0.09 * np.cos(el) * np.sin(az), 0.10 * np.sin(el)], axis=-1).astype(np.float32)
    t = np.linspace(0.0, 1.0, P, dtype=np.float32)[None, :, None]
    guides = roots[:, None, :] + np.array([[[0.0, 0.0, -0.18]]], dtype=np.float32) * t
    layers = rng.integers(0, 4, size=n_g, dtype=np.int32)
    alb = np.full((n_g, 3), [0.35, 0.30, 0.26], dtype=np.float32)

    cards = derive_canonical_hair_cards(guides, guide_albedo_lin=alb, guide_layer=layers, head_center=hc, n_cards=48, seed=16)
    assert cards["stats"]["n_cards"] == 48
    assert cards["stats"]["derived_from_canonical"] is True
    assert np.isfinite(cards["verts"]).all()
    assert np.isfinite(cards["normals"]).all()
    assert np.isfinite(cards["tangents"]).all()
    assert cards["uvs"].min() >= 0.0 and cards["uvs"].max() <= 1.0
    # Verify tips are strictly narrower than mid-shaft (pointed tapered tips, zero blunt quads!)
    S = cards["stats"]["stations_per_card"]
    v_cards = cards["verts"].reshape(48, S, 3, 3)
    mid_w = np.linalg.norm(v_cards[:, S // 2, 2, :] - v_cards[:, S // 2, 0, :], axis=-1).mean()
    tip_w = np.linalg.norm(v_cards[:, -1, 2, :] - v_cards[:, -1, 0, :], axis=-1).mean()
    assert tip_w < mid_w * 0.25


def test_pack_webgpu_hair_splat_bundle_alignment_and_od_conservation(tmp_path: Path):
    rng = np.random.default_rng(161)
    strands = rng.uniform(-0.1, 0.1, size=(1000, 16, 3)).astype(np.float32)
    strands[..., 2] += 1.60
    rad = np.full((1000,), 4.5e-5, dtype=np.float32)
    alb = np.full((1000, 16, 3), 0.30, dtype=np.float32)

    m_hero = pack_webgpu_hair_splat_bundle(tmp_path / "hero", strands, rad, alb, max_strands=1000, target_knots=10)
    m_game = pack_webgpu_hair_splat_bundle(tmp_path / "game", strands, rad, alb, max_strands=250, target_knots=10)
    assert m_hero["stride_bytes"] == 48
    assert m_hero["n_splats"] == 1000 * 9
    assert (tmp_path / "hero.bin").stat().st_size == m_hero["n_splats"] * 48
    # Subsampling 4x scales interior optical-density width by 4^0.38 (~1.693) with damped outer halo!
    assert abs(m_game["optical_density_width_scale"] - (4.0 ** 0.38)) < 1e-2

    # Verify JS modules exist and contain required WebGPU WGSL + device.lost fallback hooks
    js_splat = (REPO_ROOT / "web" / "moppet-hair-webgpu.js").read_text(encoding="utf-8")
    js_mat = (REPO_ROOT / "web" / "moppet-materials-webgpu.js").read_text(encoding="utf-8")
    for token in ("WGSL_HAIR_SPLAT_SHADER", "marschnerHairShade", "device.lost", "maxStorageBufferBindingSize", "selectHybridLOD", "canvas2d_cards_fallback"):
        assert token in js_splat
    assert "shader === 'hair_card'" in js_mat

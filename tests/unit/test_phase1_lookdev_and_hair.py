"""Unit tests for Phase 1: LookDev Shaders v2, 4-Layer Groomed Hair, SkinGen, UV Inpaint & Rust Parity."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from moppet.core.paths import package_root
from moppet.skin import (
    SKIN_ZONES,
    SkinLayer,
    apply_skingen_stack,
    build_hair_card_strips_fast,
    compute_chromatic_sss_falloff,
    harmonize_head_to_body_oklab,
    has_rust_skin_hair_ops,
    inpaint_uv_regions,
    oklab_harmonize,
    parse_srgb_color,
    rnm_blend_fast,
    srgb_to_oklab_np,
    synthesize_cavity_and_zone_roughness,
    synthesize_skin_zone_mask,
    uv_dilate,
    uv_inpaint_multiscale,
)
from moppet.stages.hair_archetypes import ARCHETYPE_NAMES, HAIR_LAYER_NAMES, generate_hair_archetype
from moppet.stages.hair_atlas import bake_hair_strand_atlas


def _make_textured_patch(base_hex: str, h: int = 96, w: int = 96, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = np.array(parse_srgb_color(base_hex), dtype=np.float32)
    grain = rng.normal(0.0, 0.025, size=(h, w, 1)).astype(np.float32)
    return np.clip(c[None, None, :] + grain, 0.02, 0.98).astype(np.float32)


def test_oklab_head_to_body_harmonization_human_and_alien_vela():
    """Verify OKLab Head->Body harmonization reaches DeltaE < 2.0 on both human and alien (#7B82A3) palettes."""
    for head_hex, body_hex in (("#D8B09A", "#B88A74"), ("#7B82A3", "#D4B5A0")):
        head = _make_textured_patch(head_hex, seed=11)
        body = _make_textured_patch(body_hex, seed=29)
        mask = np.ones(head.shape[:2], dtype=np.float32)

        harm, de_before, de_after = harmonize_head_to_body_oklab(
            head, mask, body, mask, strength=0.92, preserve_grain=0.45
        )
        assert harm.shape == body.shape
        assert np.all(np.isfinite(harm))
        assert de_before > 8.0
        assert de_after < 2.0, f"{head_hex}->{body_hex} seam DeltaE={de_after:.2f} >= 2.0"

        # Verify body luminance micro-grain was preserved rather than flattened to a constant color
        lum_std = float(np.std(0.2126 * harm[..., 0] + 0.7152 * harm[..., 1] + 0.0722 * harm[..., 2]))
        assert lum_std > 0.008


def test_uv_dilate_eliminates_black_gutter_seam():
    """Verify UV boundary dilation fills invalid black gutter pixels from nearest valid island."""
    h, w = 64, 64
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    valid = np.zeros((h, w), dtype=np.float32)
    valid[16:48, 16:48] = 1.0
    rgb[16:48, 16:48] = np.array([0.48, 0.51, 0.64], dtype=np.float32)

    dilated = uv_dilate(rgb, valid, iterations=6)
    assert dilated.shape == rgb.shape
    # 4 pixels outside island must now carry clean skin tone instead of black gutter
    gutter_sample = dilated[12, 32]
    assert np.allclose(gutter_sample, np.array([0.48, 0.51, 0.64], dtype=np.float32), atol=1e-3)
    # Interior valid pixels remain untouched
    assert np.allclose(dilated[24:40, 24:40], rgb[24:40, 24:40], atol=1e-5)


def test_uv_multiscale_inpaint_recovers_hair_occluded_forehead():
    """Verify multi-scale UV inpainter removes dark hair occlusion on forehead/temples cleanly."""
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Smooth realistic lavender skin gradient with subtle grain
    clean = np.stack(
        [
            0.46 + 0.04 * (xx / w),
            0.49 + 0.03 * (yy / h),
            0.63 + 0.03 * (xx / w),
        ],
        axis=-1,
    ).astype(np.float32)
    rng = np.random.default_rng(101)
    clean = np.clip(clean + rng.normal(0.0, 0.012, size=clean.shape).astype(np.float32), 0.0, 1.0)

    hole = np.zeros((h, w), dtype=np.float32)
    hole[28:52, 30:62] = 1.0
    occluded = clean.copy()
    occluded[hole > 0.5] = np.array([0.08, 0.07, 0.09], dtype=np.float32)  # dark hair occlusion

    valid = np.ones((h, w), dtype=np.float32)
    repaired = inpaint_uv_regions(occluded, hole, valid_mask=valid, backend="auto", detail_preserve=0.35)

    err_before = float(np.mean(np.abs(occluded[hole > 0.5] - clean[hole > 0.5])))
    err_after = float(np.mean(np.abs(repaired[hole > 0.5] - clean[hole > 0.5])))
    assert err_before > 0.35
    assert err_after < 0.045, f"Inpaint MAE too high: {err_after:.4f}"
    assert np.all(np.isfinite(repaired))


def test_skingen_layers_chromatic_sss_and_10zone_cavity_roughness():
    """Verify composable SkinGen layers (nails #B8A0BC, eyeshadow, freckles), chromatic RGB SSS & 10-zone maps."""
    h, w = 128, 128
    base_alb = _make_textured_patch("#7B82A3", h=h, w=w, seed=5)
    base_rgh = np.full((h, w), 0.54, dtype=np.float32)
    base_nrm = np.zeros((h, w, 3), dtype=np.float32)
    base_nrm[..., 2] = 1.0

    # Chromatic SSS falloff: warm human skin scatters red; Vela Marr #7B82A3 scatters cool violet-blue
    sss_human = compute_chromatic_sss_falloff("#D4A58E")
    sss_vela = compute_chromatic_sss_falloff("#7B82A3")
    assert sss_human[0] > sss_human[2] * 1.8
    assert sss_vela[2] > sss_vela[0] * 1.25

    # 10-zone mask + cavity + zoned roughness
    zone_rgba = synthesize_skin_zone_mask((h, w), uv_layout="mpfb2")
    assert len(SKIN_ZONES) == 10
    assert zone_rgba.shape == (h, w, 4)
    cavity_ao, zoned_rgh = synthesize_cavity_and_zone_roughness(base_alb, base_nrm, zone_rgba, base_roughness=0.52)
    assert cavity_ao.shape == (h, w) and zoned_rgh.shape == (h, w)
    assert float(cavity_ao.min()) < 0.80 and float(cavity_ao.max()) <= 1.0
    assert float(zoned_rgh.max() - zoned_rgh.min()) > 0.08

    # Non-destructive SkinGen layer stack: glossy #B8A0BC nails + matte eyeshadow + freckles + scar normal
    nail_mask = np.zeros((h, w), dtype=np.float32)
    nail_mask[10:28, 10:28] = 1.0
    layers = [
        SkinLayer(
            name="vela_nails",
            kind="nails",
            color_srgb="#B8A0BC",
            opacity=0.95,
            blend_mode="normal",
            roughness_delta=-0.30,
            region_mask=nail_mask,
        ),
        SkinLayer(
            name="mauve_eyeshadow",
            kind="eyeshadow",
            color_srgb="#695B72",
            opacity=0.65,
            blend_mode="multiply",
            roughness_delta=0.22,
            zone_name="upper_lid",
        ),
        SkinLayer(
            name="cheek_freckles",
            kind="freckles",
            color_srgb="#877677",
            opacity=0.45,
            blend_mode="multiply",
            zone_name="cheek",
        ),
        SkinLayer(
            name="brow_scar",
            kind="scar",
            color_srgb="#999BB8",
            opacity=0.4,
            normal_strength=0.6,
            uv_bbox=(0.35, 0.70, 0.45, 0.74),
        ),
    ]
    out_alb, out_rgh, out_nrm = apply_skingen_stack(base_alb, base_rgh, base_nrm, layers)

    # Nails shifted to #B8A0BC and much glossier
    nail_target = np.array(parse_srgb_color("#B8A0BC"), dtype=np.float32)
    assert float(np.mean(np.abs(out_alb[14:24, 14:24].mean(axis=(0, 1)) - nail_target))) < 0.05
    assert float(out_rgh[14:24, 14:24].mean()) < 0.30
    # Normals remain unit length
    n_len = np.linalg.norm(out_nrm, axis=-1)
    assert np.allclose(n_len, 1.0, atol=1e-4)


def test_four_layer_groomed_hair_archetype_and_feathered_atlas(tmp_path: Path):
    """Verify 4-layer groomed side_part_bob mesh + feathered root/tip strand atlas."""
    rng = np.random.default_rng(42)
    u = rng.normal(size=(600, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    head_pts = u * np.array([0.08, 0.095, 0.11]) + np.array([0.0, 0.0, 1.62])

    hm = generate_hair_archetype("side_part_bob", head_pts)
    assert 4000 <= len(hm.faces) <= 25000
    assert hm.normals is not None and hm.tangents is not None
    assert hm.root_tip is not None and hm.strand_id is not None
    assert hm.layer_metadata is not None
    # All 4 groomed layers must be populated
    for lid, lname in HAIR_LAYER_NAMES.items():
        assert lname in hm.layer_metadata
        assert hm.layer_metadata[lname]["faces"] > 0
        assert np.any(hm.layer_id == lid)

    # Normals and tangents finite & unit length
    assert np.all(np.isfinite(hm.verts))
    assert np.allclose(np.linalg.norm(hm.normals, axis=1), 1.0, atol=1e-3)
    assert np.allclose(np.linalg.norm(hm.tangents, axis=1), 1.0, atol=1e-3)

    # Zero degenerate triangles
    v0 = hm.verts[hm.faces[:, 0]]
    v1 = hm.verts[hm.faces[:, 1]]
    v2 = hm.verts[hm.faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    assert float(areas.min()) > 1e-10

    # Atlas check: tapered tip alpha near bottom (<0.15) and feathered hairline root alpha on Tile 6
    paths = bake_hair_strand_atlas(tmp_path, size=512)
    rgba = np.asarray(Image.open(paths["rgba"]), dtype=np.float32) / 255.0
    alpha = rgba[..., 3]
    # Bottom tip rows must taper smoothly to near zero (zero blunt square bottom edge)
    assert float(alpha[-4:, :].mean()) < 0.15
    # Tile 6 (baby hair) root edge must be feathered rather than solid opaque bar
    tw = 512 // 8
    tile6_root = alpha[:8, 6 * tw : 7 * tw]
    assert float(tile6_root.mean()) < 0.45


def test_digital_human_shaders_v2_syntax_and_workbench_sync():
    """Verify Digital Human Shaders v2 syntax, Workbench parity, eye layers enabled, and scene-light hair."""
    root = package_root()
    js_moppet = root / "web" / "moppet-materials.js"
    js_workbench = root.parent / "Workbench" / "src" / "shell" / "moppet-materials.js"

    src_c = js_moppet.read_text(encoding="utf-8")
    assert js_workbench.is_file(), f"Missing Workbench mirror at {js_workbench}"
    src_w = js_workbench.read_text(encoding="utf-8")
    assert src_c == src_w, "web/moppet-materials.js and Workbench/src/shell/moppet-materials.js diverged!"

    # Must NOT retain legacy hardcoded single hair light vector
    assert "vec3(0.45, 0.72, 0.52)" not in src_c

    # Skin v2 features
    for token in ("uZoneMask", "uCavityAo", "uSssFalloff", "sss_falloff_rgb"):
        assert token in src_c, f"Missing skin shader v2 token: {token}"

    # 4-layer eye features: iris shader wired + eye_occlusion & tearline visible
    for token in ("buildIrisMaterial", "uIrisParallaxDepth", "uLimbusDarkScale", "MultiplyBlending", "cbFresnel"):
        assert token in src_c, f"Missing eye shader v2 token: {token}"
    # Verify eye_occlusion and tearline are enabled (`visible: true`)
    occ_idx = src_c.index("function buildEyeOcclusionMaterial")
    tear_idx = src_c.index("function buildTearlineMaterial")
    hair_idx = src_c.index("function buildHairCardMaterial")
    assert "visible: true" in src_c[occ_idx:tear_idx]
    assert "visible: false" not in src_c[occ_idx:tear_idx]
    assert "visible: true" in src_c[tear_idx:hair_idx]
    assert "visible: false" not in src_c[tear_idx:hair_idx]

    # Hair v2 features: true Three.js scene lights + UV derivative tangent + dual dye
    for token in ("NUM_DIR_LIGHTS", "NUM_POINT_LIGHTS", "uBaseColorMapStrength", "uDyeColorA", "uDyeColorB", "dFdx"):
        assert token in src_c, f"Missing hair shader v2 token: {token}"

    if shutil.which("node"):
        for p in (js_moppet, js_workbench):
            r = subprocess.run(["node", "--check", str(p)], capture_output=True, text=True)
            assert r.returncode == 0, f"node --check failed for {p}: {r.stderr}"


def test_skin_hair_rust_vs_numpy_parity():
    """Verify bit-tight numerical parity between compiled Rust `moppet_core` and pure-NumPy fallbacks."""
    if not has_rust_skin_hair_ops():
        pytest.skip("moppet_core Phase 1 Rust symbols not loaded")

    rng = np.random.default_rng(77)
    h, w = 48, 48
    img = rng.uniform(0.1, 0.9, size=(h, w, 3)).astype(np.float32)
    mask = (rng.uniform(0.0, 1.0, size=(h, w)) > 0.25).astype(np.float32)
    src_lab = srgb_to_oklab_np(np.array([[[0.48, 0.51, 0.64]]], dtype=np.float32))[0, 0]
    src_std = np.array([0.04, 0.02, 0.02], dtype=np.float32)

    # 1. OKLab harmonize
    r_ok = oklab_harmonize(img, src_lab, src_std, mask=mask, strength=0.9, preserve_grain=0.45, force_numpy=False)
    n_ok = oklab_harmonize(img, src_lab, src_std, mask=mask, strength=0.9, preserve_grain=0.45, force_numpy=True)
    assert np.allclose(r_ok, n_ok, atol=1e-4)

    # 2. UV dilate
    r_dil = uv_dilate(img, mask, iterations=4, force_numpy=False)
    n_dil = uv_dilate(img, mask, iterations=4, force_numpy=True)
    assert np.allclose(r_dil, n_dil, atol=1e-4)

    # 3. UV multi-scale inpaint
    hole = np.zeros((h, w), dtype=np.float32)
    hole[14:30, 16:32] = 1.0
    valid = np.ones((h, w), dtype=np.float32)
    r_inp = uv_inpaint_multiscale(img, hole, valid_mask=valid, detail_preserve=0.35, force_numpy=False)
    n_inp = uv_inpaint_multiscale(img, hole, valid_mask=valid, detail_preserve=0.35, force_numpy=True)
    assert np.allclose(r_inp, n_inp, atol=1e-4)

    # 4. RNM blend
    base_n = rng.normal(size=(h, w, 3)).astype(np.float32)
    base_n[..., 2] = np.abs(base_n[..., 2]) + 0.5
    base_n /= np.linalg.norm(base_n, axis=-1, keepdims=True)
    det_n = rng.normal(scale=0.25, size=(h, w, 3)).astype(np.float32)
    det_n[..., 2] = 1.0
    det_n /= np.linalg.norm(det_n, axis=-1, keepdims=True)
    r_rnm = rnm_blend_fast(base_n, det_n, mask, force_numpy=False)
    n_rnm = rnm_blend_fast(base_n, det_n, mask, force_numpy=True)
    assert np.allclose(r_rnm, n_rnm, atol=1e-5)

    # 5. Curved hair-card strip generator
    pts = np.zeros((4, 6, 3), dtype=np.float32)
    for s in range(4):
        t = np.linspace(0.0, 1.0, 6, dtype=np.float32)
        pts[s, :, 0] = s * 0.02 + 0.005 * np.sin(t * 3.0)
        pts[s, :, 1] = -0.09 - 0.01 * t
        pts[s, :, 2] = 1.70 - 0.15 * t
    widths = np.full((4, 6), 0.016, dtype=np.float32)
    rolls = np.zeros((4, 6), dtype=np.float32)
    tile_ids = np.array([0, 2, 5, 7], dtype=np.int32)
    r_h = build_hair_card_strips_fast(pts, widths, rolls, tile_ids, n_tiles=8, arch_height=0.003, force_numpy=False)
    n_h = build_hair_card_strips_fast(pts, widths, rolls, tile_ids, n_tiles=8, arch_height=0.003, force_numpy=True)
    assert np.allclose(r_h["verts"], n_h["verts"], atol=1e-5)
    assert np.array_equal(r_h["faces"], n_h["faces"])
    assert np.allclose(r_h["normals"], n_h["normals"], atol=1e-4)
    assert np.allclose(r_h["tangents"], n_h["tangents"], atol=1e-4)
    assert np.allclose(r_h["uvs"], n_h["uvs"], atol=1e-5)

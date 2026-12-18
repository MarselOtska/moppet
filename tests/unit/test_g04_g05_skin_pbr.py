"""Unit tests for G04 (relightable PBR maps) & G05 (physically based multilayer skin shader & Fitzpatrick SSS)."""

from __future__ import annotations

import numpy as np

from moppet.skin.pbr_maps_aaa2027 import (
    compute_fitzpatrick_sss_radius_mm,
    compute_geometric_thickness_uv,
    synthesize_dielectric_specular_f0,
    synthesize_macro_relief_and_displacement,
    synthesize_regional_anisotropic_pore_normal,
    validate_pbr_material_package,
)


def test_g05_fitzpatrick_sss_calibration_red_dominant_across_all_human_tones() -> None:
    tones = [
        ("fitz_I", (0.88, 0.74, 0.66)),
        ("fitz_III", (0.76, 0.57, 0.46)),
        ("fitz_V", (0.46, 0.30, 0.21)),
        ("fitz_VI", (0.24, 0.14, 0.10)),
    ]
    prev_scale = 1.0
    for name, rgb in tones:
        cal = compute_fitzpatrick_sss_radius_mm(rgb)
        r, g, b = cal["sss_radius_rgb"]
        # Human dermis scattering MUST be strictly red-dominant (NEVER lavender B > R!)
        assert r > g > b > 0.0, f"{name} violated R > G > B: {cal}"
        assert cal["sss_scale_m"] <= prev_scale + 1e-6, "Melanin increase must not increase scattering MFP"
        prev_scale = cal["sss_scale_m"]

    # Non-human cool lavender skin keeps cool hue without forcing pink
    cool = compute_fitzpatrick_sss_radius_mm((0.68, 0.56, 0.78))
    assert cool["skin_class"] == "stylized_cool_nonhuman"
    assert cool["sss_radius_rgb"][2] > cool["sss_radius_rgb"][0]


def test_g04_macro_relief_gates_freckles_and_extracts_folds() -> None:
    h = w = 256
    albedo = np.full((h, w, 3), (0.72, 0.56, 0.48), dtype=np.float32)
    # Add a luminance-only skin crease (nasolabial fold) on left half
    yy, xx = np.mgrid[0:h, 0:w]
    crease = np.exp(-0.5 * ((xx - 80) / 3.0) ** 2) * ((yy > 40) & (yy < 210))
    albedo -= crease[..., None] * 0.14
    # Add a saturated chroma freckle spot on right half
    freckle = np.exp(-0.5 * (((xx - 180) ** 2 + (yy - 128) ** 2) / 9.0))
    albedo[..., 0] = np.clip(albedo[..., 0] + freckle * 0.08, 0.0, 1.0)
    albedo[..., 2] = np.clip(albedo[..., 2] - freckle * 0.22, 0.0, 1.0)

    covered = np.ones((h, w), dtype=bool)
    zone = np.zeros((h, w, 3), dtype=np.float32)
    nrm, disp = synthesize_macro_relief_and_displacement(albedo, covered, zone, macro_strength=0.7)
    assert disp.dtype == np.uint16
    assert nrm.shape == (h, w, 3)
    # Crease produces stronger normal relief than neutral background
    crease_grad = float(np.mean(np.abs(nrm[60:190, 74:86, 0])))
    flat_grad = float(np.mean(np.abs(nrm[60:190, 120:140, 0])))
    assert crease_grad > flat_grad * 4.0


def test_g04_g05_pbr_package_energy_conservation_and_anisotropic_pores() -> None:
    s = 256
    zone = np.zeros((s, s, 3), dtype=np.float32)
    zone[:128, :128, 0] = 1.0  # T-zone
    zone[128:, :128, 1] = 1.0  # Lips (vertical pleats)
    zone[:128, 128:, 2] = 1.0  # Eyelids

    pores = synthesize_regional_anisotropic_pore_normal(s, zone, seed=2027, strength=0.65)
    # Lip region must show stronger horizontal normal derivative (vertical pleats) than vertical derivative
    lip_nx = float(np.std(pores[140:240, 12:116, 0]))
    lip_ny = float(np.std(pores[140:240, 12:116, 1]))
    assert lip_nx > lip_ny * 1.3

    albedo = np.full((s, s, 3), (0.74, 0.58, 0.50), dtype=np.float32)
    rough = np.full((s, s), 0.46, dtype=np.float32)
    cavity = np.full((s, s), 0.90, dtype=np.float32)
    spec_f0 = synthesize_dielectric_specular_f0(zone, cavity)
    thick = np.full((s, s), 0.35, dtype=np.float32)
    val = validate_pbr_material_package(albedo, pores, rough, spec_f0, thick, cavity, [0.95, 0.34, 0.19])
    assert val["passed"] is True
    assert val["energy_conserved"] is True
    assert val["metallic"] == 0.0
    assert val["max_dielectric_f0"] <= 0.06

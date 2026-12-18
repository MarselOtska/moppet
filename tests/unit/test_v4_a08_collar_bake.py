"""Unit tests for A08.2 upstream 03_skin collar/shoulder continuity, neck stubble cleanup, and slab uv_dilate."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from moppet.core import paths as paths_mod
from moppet.skin.collar_continuity import (
    build_smooth_collar_head_weight,
    equalize_mesh_uv_seams_pbr,
    harmonize_and_blend_collar_multiband,
    measure_collar_diagonal_step_de,
    rasterize_full_mesh_uv_island_mask,
    suppress_baked_eyebrows_uv,
    suppress_baked_eyelid_lashes_and_aperture_uv,
    synthesize_clean_body_prior_rgb,
)
from moppet.skin.facial_hair_decomp import decompose_and_remove_facial_hair_uv
from moppet.skin.rust_ops import uv_dilate
from moppet.skin.skingen import harmonize_head_to_body_oklab


def _reference_full_frame_uv_dilate(img: np.ndarray, valid_mask: np.ndarray, iterations: int) -> np.ndarray:
    """Reference full-frame Jacobi 8-connected UV dilation for exact equivalence testing."""
    arr = np.ascontiguousarray(img, dtype=np.float32)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[..., None]
    h, w, _ = arr.shape
    cur = arr.copy()
    cur_v = np.isfinite(valid_mask) & (valid_mask > 0.5)
    diag_w = float(1.0 / math.sqrt(2.0))
    offsets = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, diag_w),
        (-1, 1, diag_w),
        (1, -1, diag_w),
        (1, 1, diag_w),
    )
    for _ in range(iterations):
        need = ~cur_v
        if not np.any(need):
            break
        acc = np.zeros_like(cur)
        wsum = np.zeros((h, w), dtype=np.float32)
        for oy, ox, ow in offsets:
            y0_d, y1_d = max(0, -oy), min(h, h - oy)
            x0_d, x1_d = max(0, -ox), min(w, w - ox)
            y0_s, y1_s = max(0, oy), min(h, h + oy)
            x0_s, x1_s = max(0, ox), min(w, w + ox)
            nv = cur_v[y0_s:y1_s, x0_s:x1_s]
            wf = np.where(nv, ow, 0.0).astype(np.float32)
            wsum[y0_d:y1_d, x0_d:x1_d] += wf
            acc[y0_d:y1_d, x0_d:x1_d] += cur[y0_s:y1_s, x0_s:x1_s] * wf[..., None]
        fill_mask = need & (wsum > 0.0)
        if not np.any(fill_mask):
            break
        cur = np.where(fill_mask[..., None], acc / np.maximum(wsum[..., None], 1e-8), cur)
        cur_v = cur_v | fill_mask
    return cur[..., 0] if squeeze else cur


def test_uv_dilate_slab_matches_reference_exact() -> None:
    rng = np.random.default_rng(1337)
    # Choose H=157 (> 2 * slab_rows=64, non-multiple) to exercise top/middle/bottom slab halos!
    h, w = 157, 139
    img_rgb = rng.uniform(0.05, 0.95, size=(h, w, 3)).astype(np.float32)
    img_2d = rng.uniform(0.05, 0.95, size=(h, w)).astype(np.float32)

    valid = np.zeros((h, w), dtype=np.float32)
    valid[10:66, 12:70] = 1.0  # crosses slab 0 -> slab 1 boundary (row 64)
    valid[62:132, 60:128] = 1.0  # crosses slab 1 -> slab 2 boundary (row 128)
    # Zero out outside valid to make bleed obvious
    img_rgb[valid < 0.5] = 0.0
    img_2d[valid < 0.5] = 0.0

    got_rgb = uv_dilate(img_rgb, valid, iterations=8, force_numpy=True)
    ref_rgb = _reference_full_frame_uv_dilate(img_rgb, valid, iterations=8)
    assert float(np.max(np.abs(got_rgb - ref_rgb))) == 0.0

    got_2d = uv_dilate(img_2d, valid, iterations=8, force_numpy=True)
    ref_2d = _reference_full_frame_uv_dilate(img_2d, valid, iterations=8)
    assert float(np.max(np.abs(got_2d - ref_2d))) == 0.0


def test_find_vitruvian_cc0_dir_hermetic_validation_and_provenance(tmp_path: Path, monkeypatch) -> None:
    import pytest

    # 1. Explicit env override with validated PNGs + deterministic SHA-256 provenance
    env_vit = tmp_path / "env_vit"
    env_png = env_vit / "textures" / "4K_png"
    env_png.mkdir(parents=True)
    (env_png / "Sclera_Color.1005.png").write_bytes(b"PNG_SCLERA_V1")
    (env_png / "Light_Skin_Color.1001.png").write_bytes(b"PNG_SKIN_V1")
    monkeypatch.setenv("MOPPET_VITRUVIAN_DIR", str(env_vit))
    assert paths_mod.find_vitruvian_cc0_dir() == env_vit.resolve()
    prov1 = paths_mod.resolve_vitruvian_cc0_provenance()
    assert prov1["found"] is True
    assert prov1["source"] == "env"
    assert "Sclera_Color.1005.png" in prov1["files"]
    assert "Light_Skin_Color.1001.png" in prov1["files"]

    # Mutating a consumed PNG changes bundle_sha256 immediately (mtime+size keyed cache)
    (env_png / "Sclera_Color.1005.png").write_bytes(b"PNG_SCLERA_V2_EDITED")
    prov2 = paths_mod.resolve_vitruvian_cc0_provenance()
    assert prov2["bundle_sha256"] != prov1["bundle_sha256"]

    # 2. Invalid existing directory in MOPPET_VITRUVIAN_DIR raises FileNotFoundError (never silently passes)
    empty_dir = tmp_path / "invalid_env_dir"
    empty_dir.mkdir()
    monkeypatch.setenv("MOPPET_VITRUVIAN_DIR", str(empty_dir))
    with pytest.raises(FileNotFoundError, match="MOPPET_VITRUVIAN_DIR"):
        paths_mod.resolve_vitruvian_cc0_provenance()

    # 3. Explicit disable keyword returns deterministic disabled provenance
    monkeypatch.setenv("MOPPET_VITRUVIAN_DIR", "disable")
    prov_dis = paths_mod.resolve_vitruvian_cc0_provenance()
    assert prov_dis["found"] is False
    assert prov_dis["source"] == "disabled"
    assert prov_dis["bundle_sha256"] == "disabled"
    assert paths_mod.find_vitruvian_cc0_dir() is None

    # 4. Linked git worktree `.git` pointer file -> main repo `.cache/vitruvian_cc0`
    monkeypatch.delenv("MOPPET_VITRUVIAN_DIR", raising=False)
    main_repo = tmp_path / "main_repo"
    wt_repo = tmp_path / "wt_repo"
    main_png = main_repo / ".cache" / "vitruvian_cc0" / "textures" / "4K_png"
    main_png.mkdir(parents=True)
    (main_png / "Sclera_Color.1005.png").write_bytes(b"WT_SCLERA")
    wt_gitdir = main_repo / ".git" / "worktrees" / "wt1"
    wt_gitdir.mkdir(parents=True)
    (wt_gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    wt_repo.mkdir()
    (wt_repo / ".git").write_text(f"gitdir: {wt_gitdir}\n", encoding="utf-8")
    monkeypatch.setattr(paths_mod, "package_root", lambda: wt_repo)
    prov_wt = paths_mod.resolve_vitruvian_cc0_provenance()
    assert prov_wt["found"] is True
    assert prov_wt["source"] == "git_commondir"
    assert paths_mod.find_vitruvian_cc0_dir() == (main_repo / ".cache" / "vitruvian_cc0").resolve()

    # 5. Unbounded ancestor directory must NOT be silently picked up in an isolated sandbox
    anc_root = tmp_path / "outer_anc"
    anc_png = anc_root / ".cache" / "vitruvian_cc0" / "textures" / "4K_png"
    anc_png.mkdir(parents=True)
    (anc_png / "Sclera_Color.1005.png").write_bytes(b"OUTER_ANC")
    isolated_pkg = anc_root / "nested" / "isolated_pkg"
    isolated_pkg.mkdir(parents=True)
    monkeypatch.setattr(paths_mod, "package_root", lambda: isolated_pkg)
    prov_iso = paths_mod.resolve_vitruvian_cc0_provenance()
    assert prov_iso["found"] is False
    assert prov_iso["source"] == "missing"
    assert paths_mod.find_vitruvian_cc0_dir() is None


def _make_diagonal_collar_mesh(grid_n: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a triangulated collar patch whose `head_weight` ramps diagonally across `tri_hw = 0.005`."""
    us = np.linspace(0.10, 0.90, grid_n, dtype=np.float32)
    vs = np.linspace(0.10, 0.90, grid_n, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)
    verts = np.stack([uu - 0.5, np.zeros_like(uu), vv - 0.5], axis=-1).reshape(-1, 3).astype(np.float32)
    uvs_v = np.stack([uu, vv], axis=-1).reshape(-1, 2).astype(np.float32)
    # Diagonal ramp across the grid: upper-right is head (hw=1), lower-left is shoulder/chest (hw=0)
    diag = (0.65 * (vv - 0.10) + 0.35 * (uu - 0.10)) / 0.80
    head_weight = np.clip((diag - 0.35) / 0.45, 0.0, 1.0).reshape(-1).astype(np.float32)

    faces_list: list[tuple[int, int, int]] = []
    for j in range(grid_n - 1):
        for i in range(grid_n - 1):
            v00 = j * grid_n + i
            v10 = v00 + 1
            v01 = v00 + grid_n
            v11 = v01 + 1
            faces_list.append((v00, v10, v11))
            faces_list.append((v00, v11, v01))
    faces = np.asarray(faces_list, dtype=np.int32)
    tri_uvs = uvs_v[faces]
    return verts, faces, tri_uvs, head_weight


def test_collar_diagonal_step_de_negative_and_positive_controls() -> None:
    tex = 256
    verts, faces, tri_uvs, head_weight = _make_diagonal_collar_mesh(grid_n=28)

    # Rasterize UV head_weight and legacy sawtooth `head_uv_valid` (`tri_hw > 0.005`)
    yy, xx = np.mgrid[0:tex, 0:tex].astype(np.float32)
    u = xx / (tex - 1)
    v = 1.0 - yy / (tex - 1)
    in_patch = (u >= 0.10) & (u <= 0.90) & (v >= 0.10) & (v <= 0.90)
    diag = (0.65 * (v - 0.10) + 0.35 * (u - 0.10)) / 0.80
    uv_hw = np.where(in_patch, np.clip((diag - 0.35) / 0.45, 0.0, 1.0), 0.0).astype(np.float32)
    head_uv_valid = in_patch & (uv_hw > 0.005)

    # Negative control: sharp step at `tri_hw = 0.005` (dark/grey shoulder band vs warm neck)
    broken_albedo = np.full((tex, tex, 3), [0.35, 0.34, 0.38], dtype=np.float32)
    broken_albedo[head_uv_valid] = np.array([0.74, 0.56, 0.46], dtype=np.float32)
    neg = measure_collar_diagonal_step_de(verts, faces, tri_uvs, head_weight, broken_albedo)
    assert neg["straddle_005_pair_count"] > 10
    assert neg["straddle_005_de_max"] > 12.0
    assert neg["collar_adj_tri_de_p99"] > 12.0

    # Positive control: A08.2 full-island mask + C² collar weight + clean body prior + 4-level Laplacian blend
    uv_island_valid = rasterize_full_mesh_uv_island_mask(tri_uvs, tex, head_uv_valid)
    assert int(uv_island_valid.sum()) > int(head_uv_valid.sum()) + 500
    w_collar = build_smooth_collar_head_weight(uv_hw, head_uv_valid, uv_island_valid, tex)
    # w_collar must reach strictly 0.0 well before the sawtooth boundary (`~head_uv_valid`)
    assert float(w_collar[~head_uv_valid].max()) == 0.0
    assert float(w_collar[head_uv_valid & (uv_hw > 0.60)].min()) > 0.99

    # Synthesize realistic post-finish head skin with a slight lower-neck shift
    head_albedo = np.full((tex, tex, 3), [0.74, 0.56, 0.46], dtype=np.float32)
    # Put an ugly dark stain ONLY below hw=0.18 to verify `w_collar` cuts it out before `tri_hw = 0.005`
    head_albedo[uv_hw < 0.14] = np.array([0.28, 0.20, 0.18], dtype=np.float32)
    clean_ref = head_uv_valid & (w_collar >= 0.45)

    body_prior = synthesize_clean_body_prior_rgb(head_albedo, clean_ref, tex, seed=2027)
    # Must NEVER return self-copied dark stain!
    assert float(np.mean(body_prior[uv_hw < 0.14])) > 0.45

    blended, _, _, de_after = harmonize_and_blend_collar_multiband(
        head_albedo,
        body_prior,
        clean_ref,
        w_collar,
        uv_island_valid,
        strength=0.96,
        preserve_grain=0.88,
        levels=4,
    )
    blended = uv_dilate(blended, uv_island_valid.astype(np.float32), iterations=8, force_numpy=True)
    pos = measure_collar_diagonal_step_de(verts, faces, tri_uvs, head_weight, blended)
    assert de_after < 1.0
    assert pos["straddle_005_de_max"] < 1.5
    assert pos["collar_adj_tri_de_p95"] < 1.5


def _make_synthetic_face_uv(
    tex: int,
    *,
    skin_rgb: tuple[float, float, float],
    with_beard: bool,
    with_neck_stubble: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, list[float]]]]:
    """Create a synthetic UV face + throat layout for testing facial_hair_decomp."""
    yy, xx = np.mgrid[0:tex, 0:tex].astype(np.float32)
    u = xx / (tex - 1)
    v = 1.0 - yy / (tex - 1)  # 1 at top (forehead), 0 at bottom (lower throat)

    ipd = 0.064
    eye_z = 1.66
    # Map u in [0.1, 0.9] -> x in [-1.6*ipd, +1.6*ipd], v in [0.05, 0.95] -> dz in [-3.4*ipd, +1.2*ipd]
    x = (u - 0.5) * (4.0 * ipd)
    dz = -3.4 * ipd + (v - 0.05) / 0.90 * (4.6 * ipd)
    y = np.full_like(x, -0.02) + 0.04 * np.abs(u - 0.5)
    uv_pos = np.stack([x, y, eye_z + dz], axis=-1).astype(np.float32)

    uv_valid = (u >= 0.08) & (u <= 0.92) & (v >= 0.05) & (v <= 0.95)
    # Head weight ramps smoothly from 1.0 on face down to 0.12 on lower throat
    uv_hw = np.where(uv_valid, np.clip((dz - (-3.5 * ipd)) / (2.0 * ipd), 0.10, 1.0), 0.0).astype(np.float32)
    covered = uv_valid.copy()
    zone_mask = np.zeros((tex, tex, 3), dtype=np.float32)

    rng = np.random.default_rng(42)
    albedo = np.broadcast_to(np.array(skin_rgb, dtype=np.float32)[None, None, :], (tex, tex, 3)).copy()
    # Add light natural cheek micro-grain
    albedo = np.clip(albedo + rng.normal(0.0, 0.008, size=albedo.shape).astype(np.float32), 0.0, 1.0)

    if with_beard:
        # Core beard across chin/jaw/mustache (`uv_hw > 0.45`, `dz in [-2.0*ipd .. -0.6*ipd]`)
        beard_mask = uv_valid & (np.abs(x) < 1.0 * ipd) & (dz < -0.65 * ipd) & (dz > -2.05 * ipd)
        bristle = rng.uniform(0.0, 1.0, size=(tex, tex)).astype(np.float32)
        dark_fiber = np.where(bristle > 0.35, 0.16, 0.42).astype(np.float32)
        albedo[beard_mask] = np.clip(
            albedo[beard_mask] * dark_fiber[beard_mask, None]
            + np.array([0.06, 0.05, 0.05], dtype=np.float32) * (1.0 - dark_fiber[beard_mask, None]),
            0.0,
            1.0,
        )
    if with_neck_stubble:
        # Throat/lower-neck projected stubble at `uv_hw ~ 0.22..0.38` (`dz in [-3.0*ipd .. -2.15*ipd]`)
        neck_mask = uv_valid & (np.abs(x) < 1.05 * ipd) & (dz <= -2.15 * ipd) & (dz > -3.05 * ipd)
        bristle_n = rng.uniform(0.0, 1.0, size=(tex, tex)).astype(np.float32)
        dark_n = np.where(bristle_n > 0.30, 0.20, 0.48).astype(np.float32)
        albedo[neck_mask] = np.clip(
            albedo[neck_mask] * dark_n[neck_mask, None]
            + np.array([0.08, 0.07, 0.07], dtype=np.float32) * (1.0 - dark_n[neck_mask, None]),
            0.0,
            1.0,
        )

    eye_sockets = {
        "left": {"center": [0.5 * ipd, -0.02, eye_z]},
        "right": {"center": [-0.5 * ipd, -0.02, eye_z]},
    }
    return albedo, uv_pos, uv_hw, uv_valid, covered, zone_mask, eye_sockets


def test_facial_hair_decomp_cleans_neck_stubble_without_spawning_cards(tmp_path: Path) -> None:
    tex = 256
    skin_rgb = (0.76, 0.56, 0.46)
    albedo, uv_pos, uv_hw, uv_valid, covered, zone_mask, eye_sockets = _make_synthetic_face_uv(
        tex, skin_rgb=skin_rgb, with_beard=True, with_neck_stubble=True
    )
    ipd = 0.064
    dz = uv_pos[..., 2] - 1.66
    neck_eval = uv_valid & (np.abs(uv_pos[..., 0]) < 0.8 * ipd) & (dz < -2.30 * ipd) & (dz > -2.90 * ipd) & (uv_hw < 0.38)
    assert int(neck_eval.sum()) > 100

    lum_before = float(np.mean(0.2126 * albedo[neck_eval, 0] + 0.7152 * albedo[neck_eval, 1] + 0.0722 * albedo[neck_eval, 2]))
    cleaned, rep = decompose_and_remove_facial_hair_uv(
        albedo,
        uv_pos,
        uv_hw,
        uv_valid,
        covered,
        zone_mask,
        tmp_path,
        eye_sockets=eye_sockets,
        follicle_undertone=0.22,
    )
    assert rep["detected"] is True
    assert rep["neck_cleaned_area_pct"] > 10.0
    assert rep["spawn_max_below_jaw_hw"] <= 0.01

    lum_after = float(np.mean(0.2126 * cleaned[neck_eval, 0] + 0.7152 * cleaned[neck_eval, 1] + 0.0722 * cleaned[neck_eval, 2]))
    skin_lum = 0.2126 * skin_rgb[0] + 0.7152 * skin_rgb[1] + 0.0722 * skin_rgb[2]
    assert lum_before < skin_lum - 0.25
    assert abs(lum_after - skin_lum) < 0.05

    # Verify saved beard_density_uv.png spawns ZERO cards below anatomical jaw line (uv_hw <= 0.38)
    dens_img = np.asarray(Image.open(tmp_path / "beard_obs" / "beard_density_uv.png"), dtype=np.float32) / 255.0
    assert dens_img.shape == (tex, tex)
    assert float(dens_img[uv_hw <= 0.38].max()) <= 0.01
    assert float(dens_img[uv_hw > 0.55].max()) > 0.50


def test_facial_hair_decomp_clean_shaven_untouched(tmp_path: Path) -> None:
    tex = 256
    # Cool lavender clean-shaven skin (Vela-like palette)
    albedo, uv_pos, uv_hw, uv_valid, covered, zone_mask, eye_sockets = _make_synthetic_face_uv(
        tex, skin_rgb=(0.68, 0.71, 0.84), with_beard=False, with_neck_stubble=False
    )
    cleaned, rep = decompose_and_remove_facial_hair_uv(
        albedo,
        uv_pos,
        uv_hw,
        uv_valid,
        covered,
        zone_mask,
        tmp_path,
        eye_sockets=eye_sockets,
        follicle_undertone=0.22,
    )
    assert rep["detected"] is False
    assert np.array_equal(cleaned, albedo)


def test_baked_eyebrow_suppression_mpfb2_chromatic_and_eyeshadow_safe() -> None:
    tex = 256
    lavender_skin = (0.553, 0.576, 0.698)
    albedo, uv_pos, uv_hw, uv_valid, covered, zone_mask, eye_sockets = _make_synthetic_face_uv(
        tex, skin_rgb=lavender_skin, with_beard=False, with_neck_stubble=False
    )
    ipd = 0.064
    adx = np.abs(uv_pos[..., 0])
    dz = uv_pos[..., 2] - 1.66

    # Replicate MPFB2 Vela layout where `zone_mask[..., 2] == 1.0` across BOTH eyeshadow and brow ridge!
    zone_mask[(dz > 0.10 * ipd) & (dz < 0.55 * ipd), 2] = 1.0

    # Paint violet upper-lid eyeshadow at `dz in [0.12..0.23 * ipd]`
    eyeshadow_mask = uv_valid & (adx > 0.16 * ipd) & (adx < 0.85 * ipd) & (dz >= 0.12 * ipd) & (dz <= 0.23 * ipd)
    violet_shadow = np.array([0.45, 0.42, 0.56], dtype=np.float32)
    albedo[eyeshadow_mask] = violet_shadow

    # Paint a warm tan ghost eyebrow arch at `dz in [0.35..0.48 * ipd]` (matching Vela's measured p90_tan=+0.207!)
    brow_mask = uv_valid & (adx > 0.20 * ipd) & (adx < 0.82 * ipd) & (dz >= 0.35 * ipd) & (dz <= 0.48 * ipd)
    tan_brow = np.array([0.52, 0.49, 0.50], dtype=np.float32)
    albedo[brow_mask] = tan_brow

    fm = np.array(lavender_skin, dtype=np.float32)
    tan_before = float(
        np.percentile((albedo[brow_mask, 0] - albedo[brow_mask, 2]) - (fm[0] - fm[2]), 90)
    )
    assert tan_before > 0.14

    out_rgb, rep = suppress_baked_eyebrows_uv(
        albedo,
        uv_pos,
        uv_hw,
        uv_valid,
        covered,
        eye_sockets,
        suppression_strength=0.75,
        has_3d_brows=True,
    )
    assert rep["applied"] is True
    assert rep["suppressed_texels_gt30_work"] > 100

    tan_after = float(
        np.percentile((out_rgb[brow_mask, 0] - out_rgb[brow_mask, 2]) - (fm[0] - fm[2]), 90)
    )
    # > 80% of the tan painted brow shift must be suppressed
    assert tan_after < tan_before * 0.20
    # Violet eyeshadow at dz <= 0.23*ipd must remain untouched (< 0.015 sRGB)
    eyeshadow_diff = float(np.max(np.abs(out_rgb[eyeshadow_mask] - albedo[eyeshadow_mask])))
    assert eyeshadow_diff < 0.015


def test_4k_oklab_harmonize_no_float32_mantissa_overflow() -> None:
    """Regression test: 4096x4096 = 2^24 pixels previously saturated float32 np.mean (>3 DeltaE error)."""
    head = np.full((4096, 4096, 3), [0.55, 0.58, 0.70], dtype=np.float32)
    body = np.full((4096, 4096, 3), [0.58, 0.60, 0.73], dtype=np.float32)
    mask = np.ones((4096, 4096), dtype=np.float32)
    _, de_before, de_after = harmonize_head_to_body_oklab(
        head,
        mask,
        body,
        mask,
        strength=0.92,
        preserve_grain=0.88,
    )
    assert de_before > 1.5
    assert de_after < 0.5


def test_equalize_mesh_uv_seams_pbr_eliminates_sagittal_albedo_and_roughness_step() -> None:
    """Two 3D-adjacent patches meeting at x=0 with split UVs (u=0.02 vs u=0.74) equalize smoothly."""
    tex = 256
    # Build two quads sharing the 3D midline edge x=0, z in [0, 1], with split UVs
    verts = np.array(
        [
            [-0.1, 0.0, 0.0],  # 0 left-bot
            [0.0, 0.0, 0.0],   # 1 mid-bot
            [0.0, 0.0, 1.0],   # 2 mid-top
            [-0.1, 0.0, 1.0],  # 3 left-top
            [0.1, 0.0, 0.0],   # 4 right-bot
            [0.1, 0.0, 1.0],   # 5 right-top
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [1, 4, 5],
            [1, 5, 2],
        ],
        dtype=np.int32,
    )
    # Left quad maps x=0 -> u=0.05 (island [0.05..0.25]), right quad maps x=0 -> u=0.74 (island [0.54..0.74])
    tri_uvs = np.array(
        [
            [[0.25, 0.20], [0.05, 0.20], [0.05, 0.80]],
            [[0.25, 0.20], [0.05, 0.80], [0.25, 0.80]],
            [[0.74, 0.20], [0.54, 0.20], [0.54, 0.80]],
            [[0.74, 0.20], [0.54, 0.80], [0.74, 0.80]],
        ],
        dtype=np.float32,
    )
    island = rasterize_full_mesh_uv_island_mask(tri_uvs, tex, np.zeros((tex, tex), dtype=bool))
    albedo = np.full((tex, tex, 3), [0.68, 0.52, 0.44], dtype=np.float32)
    albedo[:, : tex // 2] = np.array([0.74, 0.57, 0.48], dtype=np.float32)
    albedo[:, tex // 2 :] = np.array([0.62, 0.46, 0.39], dtype=np.float32)
    rough = np.full((tex, tex), 0.54, dtype=np.float32)
    rough[:, : tex // 2] = 0.46
    rough[:, tex // 2 :] = 0.62
    normal = np.zeros((tex, tex, 3), dtype=np.float32)
    normal[..., 0] = 0.25
    normal[..., 2] = 0.968

    alb_eq, rgh_eq, nrm_eq, rep = equalize_mesh_uv_seams_pbr(
        verts, faces, tri_uvs, albedo, rough, normal, island, work_res=256
    )
    assert rep["applied"] is True
    assert rep["seam_edge_pairs"] >= 1
    assert rep["seam_de_p99_before"] > 5.0
    assert rep["seam_de_p99_after"] < 1.2
    assert rep["seam_dr_p99_before"] > 0.14
    assert rep["seam_dr_p99_after"] < 0.025
    assert np.all(np.isfinite(alb_eq)) and np.all(np.isfinite(rgh_eq)) and np.all(np.isfinite(nrm_eq))


def test_rasterize_full_mesh_uv_island_mask_zero_gutter_overhang_at_4k() -> None:
    """Regression lock: 4K UV island mask must NOT overhang by 4 px into sagittal seam UV gutters."""
    tex = 4096
    u0, u1 = 38.0 / (tex - 1), 3034.0 / (tex - 1)
    tri_uvs = np.array(
        [
            [[u0, 0.25], [u1, 0.25], [u1, 0.75]],
            [[u0, 0.25], [u1, 0.75], [u0, 0.75]],
        ],
        dtype=np.float32,
    )
    head_valid = np.zeros((tex, tex), dtype=bool)
    head_valid[1024:3072, 38:3035] = True
    island = rasterize_full_mesh_uv_island_mask(tri_uvs, tex, head_valid)
    # Interior is covered
    assert bool(island[2000, 38]) is True
    assert bool(island[2000, 3034]) is True
    # Immediate sagittal UV gutters (x<=36 and x>=3036) must stay strictly False (zero 4-px pale stripe!)
    assert bool(np.any(island[1500:2500, :37])) is False
    assert bool(np.any(island[1500:2500, 3036:])) is False


def test_rasterize_full_mesh_uv_island_mask_body_tri_mask_prevents_head_seam_border_overhang() -> None:
    """When `body_tri_mask` excludes head triangles (`tri_hw > 0.005`), `cv2.fillConvexPoly` adds ZERO
    1-px border overhang (`~head_uv_valid & uv_island_valid`) along head UV seams while still covering body triangles."""
    tex = 512
    # Head quad sits at u=[0.08..0.60], v=[0.30..0.80]; fractional vertex at x=40.6 rounds to 41 via rint
    # while strict pixel-center rasterizer marks [42..306]. Body quad sits in separate tile u=[0.78..0.96], v=[0.10..0.45].
    u_head_l = 40.6 / (tex - 1)
    u_head_r = 307.4 / (tex - 1)
    tri_uvs = np.array(
        [
            [[u_head_l, 0.30], [u_head_r, 0.30], [u_head_r, 0.80]],
            [[u_head_l, 0.30], [u_head_r, 0.80], [u_head_l, 0.80]],
            [[0.78, 0.10], [0.96, 0.10], [0.96, 0.45]],
            [[0.78, 0.10], [0.96, 0.45], [0.78, 0.45]],
        ],
        dtype=np.float32,
    )
    head_valid = np.zeros((tex, tex), dtype=bool)
    head_valid[103:358, 42:307] = True
    body_tri_mask = np.array([False, False, True, True], dtype=bool)

    island = rasterize_full_mesh_uv_island_mask(tri_uvs, tex, head_valid, body_tri_mask=body_tri_mask)
    # Zero ghost (~head_valid & island) pixels anywhere in the head UV box [0..360]
    head_box_ghosts = int((island[:, :360] & ~head_valid[:, :360]).sum())
    assert head_box_ghosts == 0
    # Body shoulder tile is still fully rasterized
    assert int(island[300:420, 410:480].sum()) > 5000


def test_suppress_baked_eyelid_lashes_adjacent_to_eye_socket_uv_hole() -> None:
    """Regression lock for Codex 052225Z: angular dark lash stamp bordering the eye-socket UV hole
    (`~uv_valid`) must be suppressed >88% without erasing smooth upper-lid eyeshadow."""
    tex = 256
    skin_rgb = (0.68, 0.50, 0.41)
    albedo, uv_pos, _uv_hw, uv_valid, _covered, _zone_mask, eye_sockets = _make_synthetic_face_uv(
        tex, skin_rgb=skin_rgb, with_beard=False, with_neck_stubble=False
    )
    ipd = 0.064
    cr = np.asarray(eye_sockets["right"]["center"], dtype=np.float32)
    dx = (uv_pos[..., 0] - cr[0]) / ipd
    dz = (uv_pos[..., 2] - cr[2]) / ipd

    # Carve a dark eye-socket UV hole right inside the right eye opening (`uv_valid = False`, black RGB)
    eye_hole = (np.abs(dx) < 0.16) & (dz > -0.05) & (dz < 0.04)
    uv_valid_hole = uv_valid & (~eye_hole)
    albedo[eye_hole] = np.array([0.02, 0.02, 0.02], dtype=np.float32)

    # Stamp a sharp angular dark lash strip directly on the 1-px upper border of the eye-socket UV hole!
    lash_stamp = uv_valid_hole & (dx > -0.14) & (dx < 0.14) & (dz >= 0.04) & (dz <= 0.095)
    assert int(lash_stamp.sum()) >= 20
    albedo[lash_stamp] = np.array([0.08, 0.06, 0.05], dtype=np.float32)

    lum_skin = 0.2126 * skin_rgb[0] + 0.7152 * skin_rgb[1] + 0.0722 * skin_rgb[2]
    lum_before = float(
        np.mean(0.2126 * albedo[lash_stamp, 0] + 0.7152 * albedo[lash_stamp, 1] + 0.0722 * albedo[lash_stamp, 2])
    )
    deficit_before = lum_skin - lum_before
    assert deficit_before > 0.40

    out_rgb, rep = suppress_baked_eyelid_lashes_and_aperture_uv(albedo, uv_pos, uv_valid_hole, eye_sockets)
    assert rep["applied"] is True
    assert rep["repaired_texels_gt12"] >= int(lash_stamp.sum())

    lum_after = float(
        np.mean(0.2126 * out_rgb[lash_stamp, 0] + 0.7152 * out_rgb[lash_stamp, 1] + 0.0722 * out_rgb[lash_stamp, 2])
    )
    deficit_after = abs(lum_skin - lum_after)
    assert deficit_after < deficit_before * 0.12


def test_a08_5_physical_regional_skin_relief_scale_and_sebum_contrast() -> None:
    """A08.5 lock (Codex 054146Z / 055118Z): physical-scale skin relief must deliver 45-115 um
    P90-P10 displacement, 0.075-0.16 median normal XY tilt, and >= 0.09 cheek/face roughness contrast
    while passing dielectric energy conservation and rejecting chromatic freckle embossing."""
    from moppet.skin.pbr_maps_aaa2027 import (
        synthesize_dielectric_specular_f0,
        synthesize_physical_regional_skin_relief,
        validate_pbr_material_package,
    )

    tex = 512
    albedo, uv_pos, uv_hw, uv_valid, covered, zone_mask, eye_sockets = _make_synthetic_face_uv(
        tex, skin_rgb=(0.66, 0.44, 0.35), with_beard=False, with_neck_stubble=False
    )
    # Paint a bold high-chroma freckle spot on the cheek — must NOT emboss as a giant displacement spike!
    freckle_mask = np.zeros((tex, tex), dtype=bool)
    freckle_mask[240:254, 150:164] = True
    albedo_freckle = albedo.copy()
    albedo_freckle[freckle_mask] = np.array([0.42, 0.22, 0.14], dtype=np.float32)

    nrm_clean, disp_clean, cav_clean, rgh_clean, diag_clean = synthesize_physical_regional_skin_relief(
        albedo,
        covered,
        zone_mask,
        uv_pos=uv_pos,
        uv_hw=uv_hw,
        uv_valid=uv_valid,
        eye_sockets=eye_sockets,
        disp_full_scale_um=140.0,
        age_factor=0.55,
        seed=2027,
    )
    _nrm_frk, disp_frk, _cav_frk, _rgh_frk, _diag_frk = synthesize_physical_regional_skin_relief(
        albedo_freckle,
        covered,
        zone_mask,
        uv_pos=uv_pos,
        uv_hw=uv_hw,
        uv_valid=uv_valid,
        eye_sockets=eye_sockets,
        disp_full_scale_um=140.0,
        age_factor=0.55,
        seed=2027,
    )

    assert diag_clean["used_3d_anatomical_zones"] is True
    assert 45.0 <= diag_clean["height_relief_p90_p10_um"] <= 115.0, diag_clean
    assert 0.075 <= diag_clean["normal_xy_p10_p50_p90"][1] <= 0.18, diag_clean
    assert diag_clean["roughness_p90_p10_spread"] >= 0.09, diag_clean
    assert np.all(np.isfinite(nrm_clean)) and np.all(np.isfinite(rgh_clean)) and np.all(np.isfinite(cav_clean))

    # Chromatic freckle edge must NOT produce a strong height step vs clean skin
    freckle_disp_diff_um = float(
        np.abs(disp_frk[freckle_mask].astype(np.float32) - disp_clean[freckle_mask].astype(np.float32)).mean()
        / 65535.0
        * 140.0
    )
    assert freckle_disp_diff_um < 6.0, f"Freckle embossed by {freckle_disp_diff_um:.2f} um!"

    # Regional sebum ordering: nasal T-zone is oilier (lower roughness) than cheek/neck
    ipd = 0.064
    adx = np.abs(uv_pos[..., 0]) / ipd
    dz = (uv_pos[..., 2] - 1.66) / ipd
    nose_m = uv_valid & (adx < 0.25) & (dz > -0.55) & (dz < -0.10)
    cheek_m = uv_valid & (adx > 0.45) & (adx < 0.90) & (dz > -0.75) & (dz < -0.25)
    assert float(np.median(rgh_clean[nose_m])) < float(np.median(rgh_clean[cheek_m])) - 0.04

    spec_f0 = synthesize_dielectric_specular_f0(zone_mask, np.clip(0.62 + 0.38 * cav_clean, 0.62, 1.0))
    val = validate_pbr_material_package(
        albedo,
        nrm_clean,
        rgh_clean,
        spec_f0,
        np.full((tex, tex), 0.25, dtype=np.float32),
        np.clip(0.62 + 0.38 * cav_clean, 0.62, 1.0),
        (0.92, 0.32, 0.17),
    )
    assert val["passed"] is True, val


def test_mask_refine_leaves_ingest_immutable_and_writes_under_skin_out(tmp_path: Path) -> None:
    """A01/A08 lock: `refine_head_masks_with_geometry` must never mutate `00_ingest/` masks on disk."""
    import hashlib

    import cv2
    import trimesh

    from moppet.fit3d.profile_cam import build_orbit_camera
    from moppet.schema import IngestAudit, ReferenceView
    from moppet.skin.mask_refine import (
        _read_heuristic_mask_with_sha,
        refine_head_masks_with_geometry,
        resolve_refined_or_ingest_masks_dir,
    )
    from moppet.stages.diff_raster import rasterize_zbuffer_np

    # Build lightweight synthetic head+neck+shoulders mesh + 478 landmark map
    head = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    hv = np.asarray(head.vertices, dtype=np.float64)
    hv[:, 0] *= 0.082
    hv[:, 1] *= 0.098
    hv[:, 2] *= 0.115
    hv += np.array([0.0, -0.02, 1.60])
    hf = np.asarray(head.faces, dtype=np.int64)

    neck = trimesh.creation.cylinder(radius=0.052, height=0.14, sections=24)
    nv = np.asarray(neck.vertices, dtype=np.float64) + np.array([0.0, -0.03, 1.44])
    nf = np.asarray(neck.faces, dtype=np.int64) + len(hv)

    V = np.vstack([hv, nv])
    F = np.vstack([hf, nf])
    hw = np.zeros(len(V), dtype=np.float64)
    hw[: len(hv)] = 1.0
    hw[len(hv) :] = np.clip((nv[:, 2] - 1.47) / 0.04, 0.0, 0.35)

    tri_c = V[F[: len(hf)]].mean(axis=1)
    anchors = {
        10: [0.0, -0.095, 1.685],
        13: [0.0, -0.118, 1.552],
        152: [0.0, -0.105, 1.490],
        33: [-0.044, -0.098, 1.612],
        105: [-0.030, -0.104, 1.636],
        234: [-0.078, -0.032, 1.595],
        263: [0.044, -0.098, 1.612],
        334: [0.030, -0.104, 1.636],
        454: [0.078, -0.032, 1.595],
    }
    default_f = int(np.argmin(np.linalg.norm(tri_c - np.array([[0.0, -0.115, 1.60]]), axis=1)))
    face_idx = np.full(478, default_f, dtype=np.int64)
    for k, pt in anchors.items():
        face_idx[k] = int(np.argmin(np.linalg.norm(tri_c - np.asarray(pt)[None, :], axis=1)))
    lmap = {"count": 478, "face_idx": face_idx.tolist(), "bary": np.full((478, 3), 1.0 / 3.0).tolist()}

    W = H = 256
    hc = V[hw > 0.4].mean(axis=0)
    R, t = build_orbit_camera(hc, side=1.0, yaw_deg=0.0, elev_deg=0.0, roll_deg=0.0, dist_m=0.80, shift_x=0.0, shift_y=0.0)
    K = np.array([[512.0, 0.0, W * 0.5], [0.0, 512.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    fidx, _, _ = rasterize_zbuffer_np(V, F, K, R, t, H, W)
    sil = fidx >= 0

    # Project 3D landmarks to 2D for front view Gaussian sampling
    L3 = V[F[face_idx]].mean(axis=1)
    L_cam = (L3 @ R.T) + t[None, :]
    L_proj = L_cam @ K.T
    lm2d = (L_proj[:, :2] / np.maximum(L_cam[:, 2:3], 1e-6)).astype(np.float32)

    bgr = np.full((H, W, 3), 110, dtype=np.uint8)
    bgr[sil] = (115, 145, 190)  # warm tan BGR skin
    hair0 = np.zeros((H, W), dtype=bool)
    hair0[: int(0.32 * H), :] = sil[: int(0.32 * H), :]
    bgr[hair0] = (35, 42, 55)  # dark brown hair
    # Stray forehead wisp mislabeled as skin + false upper-throat shirt pixels above clavicle
    wisp = sil & (np.arange(H)[:, None] >= int(0.32 * H)) & (np.arange(H)[:, None] < int(0.38 * H)) & (np.abs(np.arange(W)[None, :] - W // 2) < 16)
    bgr[wisp] = (35, 42, 55)
    shirt0 = sil & (np.arange(H)[:, None] >= int(0.72 * H))
    skin0 = sil & (~hair0) & (~shirt0)

    view_name = "03-01-front"
    ingest_view_dir = tmp_path / "00_ingest" / view_name
    ingest_masks_dir = ingest_view_dir / "masks"
    ingest_masks_dir.mkdir(parents=True)
    img_path = ingest_view_dir / "view.png"
    lm_path = ingest_view_dir / "landmarks.npy"
    cv2.imwrite(str(img_path), bgr)
    np.save(lm_path, lm2d)
    cv2.imwrite(str(ingest_masks_dir / "skin.png"), skin0.astype(np.uint8) * 255)
    cv2.imwrite(str(ingest_masks_dir / "hair.png"), hair0.astype(np.uint8) * 255)
    cv2.imwrite(str(ingest_masks_dir / "shirt.png"), shirt0.astype(np.uint8) * 255)
    cv2.imwrite(str(ingest_masks_dir / "head_silhouette.png"), sil.astype(np.uint8) * 255)

    tracked = ("skin.png", "hair.png", "shirt.png", "head_silhouette.png")
    sha_before = {fn: hashlib.sha256((ingest_masks_dir / fn).read_bytes()).hexdigest() for fn in tracked}
    files_before = sorted(p.name for p in ingest_masks_dir.iterdir())

    audit = IngestAudit(
        refs_dir=str(tmp_path),
        views=[
            ReferenceView(
                name=view_name,
                image_path=str(img_path),
                kind="front",
                width=W,
                height=H,
                masks_dir=str(ingest_masks_dir),
                landmarks_path=str(lm_path),
            )
        ],
    )
    cameras = {
        view_name: {
            "kind": "front",
            "method": "pnp_landmarks",
            "K": K.tolist(),
            "R": R.tolist(),
            "t": t.tolist(),
            "image_path": str(img_path),
            "masks_dir": str(ingest_masks_dir),
        }
    }

    skin_out = tmp_path / "03_skin"
    refined_root = skin_out / "refined_masks"
    rep = refine_head_masks_with_geometry(
        audit,
        cameras,
        V,
        F,
        hw,
        lmap,
        out_masks_root=refined_root,
    )
    assert rep["skipped"] is False
    assert rep["refined_masks_root"] == str(refined_root)

    # 1. `00_ingest/` masks MUST be 100% byte-identical and free of newly created `*.heuristic.png` files
    sha_after = {fn: hashlib.sha256((ingest_masks_dir / fn).read_bytes()).hexdigest() for fn in tracked}
    files_after = sorted(p.name for p in ingest_masks_dir.iterdir())
    assert sha_after == sha_before
    assert files_after == files_before

    # 2. Refined masks and origin SHA-256 manifest live under `03_skin/refined_masks/`
    dest_dir = refined_root / view_name / "masks"
    assert rep["refined_masks_dirs"][view_name] == str(dest_dir)
    assert rep["origin_mask_sha256"][view_name] == sha_before
    for fn in tracked:
        assert (dest_dir / fn).is_file()
    # Confirm refinement actually changed skin/hair masks in `03_skin/refined_masks/`
    ref_skin = cv2.imread(str(dest_dir / "skin.png"), cv2.IMREAD_GRAYSCALE)
    assert ref_skin is not None and not np.array_equal(ref_skin > 127, skin0)

    # 3. Resolver prefers refined dir when present and falls back to ingest dir otherwise
    assert resolve_refined_or_ingest_masks_dir(view_name, ingest_masks_dir, skin_out) == dest_dir
    assert resolve_refined_or_ingest_masks_dir("03-99-other", ingest_masks_dir, skin_out) == ingest_masks_dir

    # 4. Legacy `*.heuristic.png` backup is read strictly read-only without mutating `mdir`
    legacy_dir = tmp_path / "legacy_masks"
    legacy_dir.mkdir()
    cv2.imwrite(str(legacy_dir / "skin.png"), np.zeros((16, 16), dtype=np.uint8))
    cv2.imwrite(str(legacy_dir / "skin.heuristic.png"), np.full((16, 16), 255, dtype=np.uint8))
    legacy_mask, legacy_sha, legacy_src = _read_heuristic_mask_with_sha(legacy_dir, "skin.png")
    assert legacy_mask is not None and bool(legacy_mask.all()) is True
    assert legacy_src == "skin.heuristic.png"
    assert legacy_sha == hashlib.sha256((legacy_dir / "skin.heuristic.png").read_bytes()).hexdigest()


def test_locate_iris_pupil_and_limbus_ignores_lateral_eyelash_decoy_and_rejects_teeth(tmp_path: Path) -> None:
    """Regression lock for Vela eye crop (Codex 174116Z): ignore larger dark lateral eyelash decoy
    on cool lavender skin, snap onto concentric pupil+iris with bilateral sclera, and reject teeth/mouth views."""
    from types import SimpleNamespace

    from moppet.stages.bake_skin_pbr import (
        is_valid_eye_closeup_view,
        locate_iris_pupil_and_limbus,
        select_best_eye_closeup_view,
    )

    # 1. Name/kind filter must reject teeth/mouth/non-eye views even if misclassified as `eye_closeup`
    assert is_valid_eye_closeup_view("06-05-teeth-and-mouth-interior", "eye_closeup") is False
    assert is_valid_eye_closeup_view("06-05-teeth-and-mouth-interior", "other") is False
    assert is_valid_eye_closeup_view("06-01-hands-palm", "eye_closeup") is False
    assert is_valid_eye_closeup_view("04-08-eyes-closed", "eye_closeup") is False
    assert is_valid_eye_closeup_view("03-02-profile-left", "profile_left") is False
    assert is_valid_eye_closeup_view("06-04-lef eye", "eye_closeup") is True
    assert is_valid_eye_closeup_view("06-04-right eye", "eye_closeup") is True
    assert is_valid_eye_closeup_view("06-04-left-eye", "other") is True
    assert is_valid_eye_closeup_view("06-05-right-eye", "other") is True

    # 2. Synthetic cool-lavender eye close-up (R < B skin!) with a LARGER dark lateral eyelash decoy
    h, w = 512, 768
    cx_gt, cy_gt, r_p_gt, r_i_gt = 384.0, 268.0, 24.0, 82.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot(xx - cx_gt, yy - cy_gt)

    img = np.full((h, w, 3), [158, 152, 198], dtype=np.float32)  # lavender skin (R < B)
    # Bilateral bright white sclera flanking both sides of the iris
    img[((xx - cx_gt) / 195.0) ** 2 + ((yy - cy_gt) / 88.0) ** 2 < 1.0] = [220, 218, 222]
    # Pale green-grey iris + dark limbal ring + jet-black pupil + central specular catchlight
    img[rr <= r_i_gt] = [105, 132, 126]
    img[(rr > r_i_gt - 6.0) & (rr <= r_i_gt)] = [40, 48, 46]
    img[rr < r_p_gt] = [10, 10, 12]
    img[rr < 9.0] = [252, 252, 252]
    # Elongated dark upper lash strip
    img[(np.abs(xx - cx_gt) < 160) & (yy > cy_gt - r_i_gt - 18) & (yy < cy_gt - r_i_gt + 4)] = [14, 12, 16]
    # Huge dark lateral eyelash/makeup decoy at outer corner (nearly 4x pupil area, sclera on one side only!)
    img[np.hypot(xx - 605.0, yy - 275.0) < 46.0] = [12, 10, 14]

    loc = locate_iris_pupil_and_limbus(img / 255.0)
    err_r = math.hypot(loc["cx"] - cx_gt, loc["cy"] - cy_gt) / r_i_gt
    assert err_r <= 0.10, f"Detector drifted to decoy: loc={loc}, err_r={err_r:.3f}"
    assert abs(loc["r_iris"] - r_i_gt) / r_i_gt <= 0.12, f"Bad r_iris: {loc}"
    assert loc["sclera_bilateral"] > 0.30
    assert loc["confidence"] > 0.05

    # 3. `select_best_eye_closeup_view` ignores teeth view and chooses highest-confidence eye view
    good_eye_p = tmp_path / "good_eye.png"
    blur_eye_p = tmp_path / "flat_eye.png"
    teeth_p = tmp_path / "teeth.png"
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(good_eye_p)
    Image.fromarray(np.full((h, w, 3), 130, dtype=np.uint8)).save(blur_eye_p)
    Image.fromarray(np.full((h, w, 3), 240, dtype=np.uint8)).save(teeth_p)

    picked = select_best_eye_closeup_view(
        [
            SimpleNamespace(name="06-05-teeth-and-mouth-interior", kind="eye_closeup", image_path=str(teeth_p)),
            SimpleNamespace(name="06-04-right eye", kind="eye_closeup", image_path=str(blur_eye_p)),
            SimpleNamespace(name="06-04-lef eye", kind="eye_closeup", image_path=str(good_eye_p)),
        ]
    )
    assert picked is not None
    assert picked.name == "06-04-lef eye"


def test_a08_6_eccentric_polar_iris_removes_cyan_glare_lid_bleed_and_12_6_fallback(tmp_path: Path) -> None:
    """A08.6 regression: eccentric-annulus polar iris eliminates offset-pupil notches, cyan sky wedges,
    12/6-o'clock overhanging warm eyelid bleed, and supplies real horizontal fibers via rot90/rot270."""
    from moppet.stages.bake_skin_pbr import extract_deglared_iris

    h, w = 512, 768
    cx_iris_gt, cy_gt, r_i_gt = 388.0, 264.0, 96.0
    cx_pupil_gt, r_p_gt = 382.0, 24.0  # 6 px nasal pupil offset relative to limbus!
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr_i = np.hypot(xx - cx_iris_gt, yy - cy_gt)
    rr_p = np.hypot(xx - cx_pupil_gt, yy - cy_gt)
    th_i = np.arctan2(yy - cy_gt, xx - cx_iris_gt)

    img = np.full((h, w, 3), [176, 134, 114], dtype=np.float32)  # warm eyelid skin
    # Bilateral bright sclera flanking iris horizontally
    img[((xx - cx_iris_gt) / 215.0) ** 2 + ((yy - cy_gt) / 94.0) ** 2 < 1.0] = [226, 224, 222]

    # Textured blue-grey radial iris stroma + dark limbal ring + jet-black offset pupil
    stroma = (
        0.55 * np.sin(th_i * 38.0 + rr_i * 0.14)
        + 0.30 * np.cos(th_i * 77.0 - rr_i * 0.22)
        + 0.15 * np.sin(th_i * 124.0)
    )
    iris_rgb = np.stack(
        [
            84.0 + 18.0 * stroma,
            104.0 + 20.0 * stroma,
            116.0 + 22.0 * stroma,
        ],
        axis=-1,
    )
    in_iris = rr_i <= r_i_gt
    img[in_iris] = np.clip(iris_rgb[in_iris], 20.0, 220.0)
    img[(rr_i > r_i_gt - 7.0) & (rr_i <= r_i_gt)] = [32, 38, 44]
    img[rr_p < r_p_gt] = [10, 11, 13]

    # 1-3 o'clock cyan sky window catchlight wedge right outside pupil
    cyan_wedge = (rr_i >= r_p_gt * 1.15) & (rr_i <= r_i_gt * 0.68) & (th_i >= -0.75) & (th_i <= 0.25)
    img[cyan_wedge] = [155, 220, 248]
    # Dark upper-eyelid shadow & overhanging warm lid skin caps at 12 & 6 o'clock (u > 0.72)
    upper_lid_cap = (yy < cy_gt - 0.70 * r_i_gt) & (rr_i <= r_i_gt * 1.05)
    lower_lid_cap = (yy > cy_gt + 0.76 * r_i_gt) & (rr_i <= r_i_gt * 1.05)
    img[upper_lid_cap] = [165, 118, 96]
    img[lower_lid_cap] = [168, 122, 98]
    upper_shadow = (yy >= cy_gt - 0.70 * r_i_gt) & (yy < cy_gt - 0.35 * r_i_gt) & in_iris & (~cyan_wedge)
    img[upper_shadow] *= 0.45

    eye_p = tmp_path / "synthetic_rex_eye.png"
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(eye_p)

    iris_v2, diag_v2 = extract_deglared_iris(eye_p, size=512, mode="polar_v2", return_diag=True)
    iris_old, _ = extract_deglared_iris(eye_p, size=512, mode="legacy_a08_5", return_diag=True)

    assert iris_v2.shape == (512, 512, 3)
    assert diag_v2["mode"] == "polar_v2"
    # Adding rot90/rot270 supplies real horizontal stroma fibers to 12/6-o'clock caps (<2.5% fallback even at 39% occ)
    assert float(diag_v2["fallback_donor_frac"]) < 0.025, diag_v2

    yy_o, xx_o = np.mgrid[0:512, 0:512].astype(np.float32)
    u_o = (xx_o / 511.0) * 2.0 - 1.0
    v_o = (yy_o / 511.0) * 2.0 - 1.0
    r_o = np.hypot(u_o, v_o)
    ann = (r_o >= 0.11) & (r_o <= 0.305)
    outer_caps = (r_o >= 0.26) & (r_o <= 0.31) & (np.abs(v_o) > 0.21)

    def _metrics(arr: np.ndarray) -> dict[str, float]:
        lum = (0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]) * 255.0
        bmr = (arr[..., 2] - arr[..., 0]) * 255.0
        rmb = (arr[..., 0] - arr[..., 2]) * 255.0
        rq = ann & (u_o > 0.04) & (np.abs(v_o) < 0.14)
        lq = ann & (u_o < -0.04) & (np.abs(v_o) < 0.14)
        top_cap = (r_o >= 0.25) & (r_o <= 0.30) & (v_o < -0.22)
        return {
            "cyan_pct": float(((bmr > 55.0) & (lum > 155.0) & ann).mean() * 100.0),
            "brown_cap_pct": float(((rmb > 35.0) & outer_caps).mean() * 100.0),
            "horiz_p90_diff": abs(float(np.percentile(lum[rq], 90)) - float(np.percentile(lum[lq], 90))),
            "top_cap_fiber_std": float(np.std(lum[top_cap])),
            "pupil_notch_dark_pct": float(((r_o >= 0.115) & (r_o <= 0.155) & (lum < 25.0)).mean() * 100.0),
        }

    m_v2 = _metrics(iris_v2)
    m_old = _metrics(iris_old)
    assert m_v2["cyan_pct"] == 0.0, f"Cyan glare remained: {m_v2} vs old={m_old}"
    assert m_v2["brown_cap_pct"] == 0.0, f"Warm lid rim bleed remained: {m_v2} vs old={m_old}"
    assert m_v2["pupil_notch_dark_pct"] == 0.0, f"Offset pupil dark notch leaked: {m_v2}"
    assert m_v2["horiz_p90_diff"] < min(5.0, m_old["horiz_p90_diff"]), f"Asymmetry not reduced: {m_v2} vs {m_old}"
    assert m_v2["top_cap_fiber_std"] > 3.5, f"12-o'clock outer cap collapsed to smooth flat fallback: {m_v2}"


def test_a08_6_metric_pitch_poisson_pores_eliminate_coarse_voronoi_grid() -> None:
    """A08.6 regression: metric-pitch Poisson micro-pores eliminate coarse 2-5.5 mm Voronoi crackle
    on coarse-UV meshes (0.26 mm/texel) and gate synthetic forehead rhytids on smooth foreheads."""
    import cv2

    from moppet.skin.pbr_maps_aaa2027 import (
        synthesize_dielectric_specular_f0,
        synthesize_physical_regional_skin_relief,
        validate_pbr_material_package,
    )

    tex = 2048
    # Uniform smooth cheek/forehead albedo (zero photographed wrinkles)
    albedo = np.full((tex, tex, 3), [0.76, 0.64, 0.58], dtype=np.float32)
    covered = np.ones((tex, tex), dtype=bool)
    zone_soft = np.zeros((tex, tex, 3), dtype=np.float32)

    yy, xx = np.mgrid[0:tex, 0:tex].astype(np.float32)
    ipd = 0.060
    em = np.array([0.0, -0.08, 1.60], dtype=np.float32)
    uv_pos = np.zeros((tex, tex, 3), dtype=np.float32)
    uv_pos[..., 0] = em[0] + ((xx / (tex - 1)) * 2.0 - 1.0) * 1.15 * ipd
    uv_pos[..., 1] = em[1] - 0.25 * ipd
    uv_pos[..., 2] = em[2] + (1.0 - (yy / (tex - 1)) * 2.0) * 1.15 * ipd
    uv_hw = np.ones((tex, tex), dtype=np.float32)
    uv_valid = np.ones((tex, tex), dtype=bool)
    eye_sockets = {
        "left": {"center": [em[0] + 0.5 * ipd, em[1], em[2]]},
        "right": {"center": [em[0] - 0.5 * ipd, em[1], em[2]]},
    }

    for pitch in (0.13, 0.26):
        n_v2, d_v2, c_v2, r_v2, diag_v2 = synthesize_physical_regional_skin_relief(
            albedo,
            covered,
            zone_soft,
            uv_pos=uv_pos,
            uv_hw=uv_hw,
            uv_valid=uv_valid,
            eye_sockets=eye_sockets,
            mm_per_texel=pitch,
            relief_mode="metric_v2",
            seed=2027,
        )
        _n_old, d_old, _, _, _ = synthesize_physical_regional_skin_relief(
            albedo,
            covered,
            zone_soft,
            uv_pos=uv_pos,
            uv_hw=uv_hw,
            uv_valid=uv_valid,
            eye_sockets=eye_sockets,
            relief_mode="legacy_a08_5",
            seed=2027,
        )
        assert d_v2.dtype == np.uint16
        assert diag_v2["relief_mode"] == "metric_v2"
        assert diag_v2["rhytid_rms_forehead_um"] < 0.25, f"Smooth forehead received synthetic waffle rhytids: {diag_v2}"

        spec_f0 = synthesize_dielectric_specular_f0(zone_soft, np.clip(0.62 + 0.38 * c_v2, 0.62, 1.0))
        val = validate_pbr_material_package(
            albedo,
            n_v2,
            r_v2,
            spec_f0,
            np.full((tex, tex), 0.25, dtype=np.float32),
            np.clip(0.62 + 0.38 * c_v2, 0.62, 1.0),
            (0.92, 0.32, 0.17),
        )
        assert val["passed"] is True, val

        # Measure coarse 2.0..5.5 mm Voronoi crackle band RMS in physical height relief (um) on medial malar cheek core
        dx_c = np.abs(uv_pos[..., 0] - em[0]) / ipd
        dz_c = (uv_pos[..., 2] - em[2]) / ipd
        cheek_core = (dx_c > 0.32) & (dx_c < 0.62) & (dz_c < -0.25) & (dz_c > -0.65)
        s_lo = max(0.5, (2.0 / pitch) / 2.8)
        s_hi = max(s_lo + 0.5, (5.5 / pitch) / 2.8)
        h_v2 = (d_v2.astype(np.float32) / 65535.0 - 0.5) * 140.0
        h_old = (d_old.astype(np.float32) / 65535.0 - 0.5) * 140.0
        crackle_h_v2 = float(
            np.sqrt(np.mean((cv2.GaussianBlur(h_v2, (0, 0), sigmaX=s_lo) - cv2.GaussianBlur(h_v2, (0, 0), sigmaX=s_hi))[cheek_core] ** 2))
        )
        crackle_h_old = float(
            np.sqrt(np.mean((cv2.GaussianBlur(h_old, (0, 0), sigmaX=s_lo) - cv2.GaussianBlur(h_old, (0, 0), sigmaX=s_hi))[cheek_core] ** 2))
        )
        assert crackle_h_v2 < crackle_h_old * 0.55, (
            f"pitch={pitch}: crackle_h_v2={crackle_h_v2:.4f} um not < 0.55*crackle_h_old={crackle_h_old:.4f} um"
        )
        # Ensure Voronoi suppression does NOT collapse physical dermal normal relief (guards against A08.6 over-smoothing)
        nxy_rms_v2 = float(np.sqrt(np.mean(np.hypot(n_v2[cheek_core, 0], n_v2[cheek_core, 1]) ** 2)))
        assert nxy_rms_v2 >= 0.075, f"pitch={pitch}: cheek dermal normal relief collapsed: {nxy_rms_v2:.5f}"


def test_a08_6_true_vermilion_mask_eliminates_cutaneous_philtrum_stripes_and_wet_coat() -> None:
    """A08.6 regression for Codex `b24a/naked_skin` white vertical stripes above Rex's mouth:
    when `skin_zone_mask.png` G spans the oversized Vitruvian/MPFB2 mouth+mustache box (`dz in [-1.18..-0.60]`),
    `build_true_vermilion_uv_mask` confines lip pleats, wet roughness, boosted F0, and lip clearcoat strictly
    to the 3D MediaPipe vermilion lip polygon, leaving cutaneous upper-lip/philtrum skin matte and stripe-free."""
    from moppet.skin.pbr_maps_aaa2027 import (
        synthesize_dielectric_specular_f0,
        synthesize_physical_regional_skin_relief,
    )
    from moppet.skin.uv_inpaint import synthesize_skin_zone_mask
    from moppet.stages.bake_skin_pbr import (
        _OUTER_VERMILION_MP_INDICES,
        build_true_vermilion_uv_mask,
        suppress_cutaneous_mouth_coat_in_zone_rgba,
    )

    tex = 512
    ipd = 0.067
    em = np.array([0.0, -0.09, 1.66], dtype=np.float32)
    yy, xx = np.mgrid[0:tex, 0:tex].astype(np.float32)
    dx_g = ((xx / (tex - 1)) * 2.0 - 1.0) * 0.80  # in IPD
    dz_g = -0.50 - (yy / (tex - 1)) * 0.90  # dz in [-1.40 .. -0.50] IPD
    uv_pos = np.zeros((tex, tex, 3), dtype=np.float32)
    uv_pos[..., 0] = em[0] + dx_g * ipd
    uv_pos[..., 1] = em[1] - 0.35 * ipd
    uv_pos[..., 2] = em[2] + dz_g * ipd
    uv_valid = np.ones((tex, tex), dtype=bool)
    uv_hw = np.ones((tex, tex), dtype=np.float32)
    eye_sockets = {
        "left": {"center": [em[0] + 0.5 * ipd, em[1], em[2]]},
        "right": {"center": [em[0] - 0.5 * ipd, em[1], em[2]]},
    }

    # Construct 3D MediaPipe outer vermilion contour (Rex proportions: dz in [-1.22..-0.99], |dx| <= 0.39)
    n_lip = len(_OUTER_VERMILION_MP_INDICES)
    angles = np.linspace(math.pi, -math.pi, n_lip, endpoint=False)
    lip_x = em[0] + 0.39 * ipd * np.cos(angles)
    lip_z = em[2] + (-1.105 + 0.115 * np.sin(angles)) * ipd
    lip_y = np.full(n_lip, em[1] - 0.36 * ipd, dtype=np.float64)

    verts = np.zeros((n_lip + 3, 3), dtype=np.float32)
    verts[:n_lip, 0] = lip_x
    verts[:n_lip, 1] = lip_y
    verts[:n_lip, 2] = lip_z
    faces = np.array([[i, i, i] for i in range(n_lip)], dtype=np.int64)
    face_idx = [0] * 478
    bary = [[1.0, 0.0, 0.0]] * 478
    for k, mp_i in enumerate(_OUTER_VERMILION_MP_INDICES):
        face_idx[mp_i] = k
    lmap = {"count": 478, "face_idx": face_idx, "bary": bary}

    # Oversized Vitruvian/MPFB2 raw lip zone box covering entire cutaneous philtrum/mustache up to nostrils!
    raw_lip = ((np.abs(dx_g) <= 0.55) & (dz_g >= -1.18) & (dz_g <= -0.64)).astype(np.float32)

    w_verm, diag_v = build_true_vermilion_uv_mask(
        uv_pos,
        uv_valid,
        uv_hw,
        raw_lip,
        verts=verts,
        faces=faces,
        landmark_map=lmap,
        eye_sockets=eye_sockets,
    )
    assert diag_v["method"] == "mediapipe_3d_outer_vermilion_sdf"
    assert diag_v["cutaneous_philtrum_leak_before_px"] > 1000
    assert diag_v["cutaneous_philtrum_leak_after_px"] == 0

    albedo = np.full((tex, tex, 3), [0.74, 0.58, 0.51], dtype=np.float32)
    covered = np.ones((tex, tex), dtype=bool)
    zone_v2 = np.zeros((tex, tex, 3), dtype=np.float32)
    zone_v2[..., 1] = w_verm
    zone_old = np.zeros((tex, tex, 3), dtype=np.float32)
    zone_old[..., 1] = raw_lip

    n_v2, _, cav_v2, r_v2, _ = synthesize_physical_regional_skin_relief(
        albedo,
        covered,
        zone_v2,
        uv_pos=uv_pos,
        uv_hw=uv_hw,
        uv_valid=uv_valid,
        eye_sockets=eye_sockets,
        mm_per_texel=0.13,
        relief_mode="metric_v2",
        vermilion_already_refined=True,
        seed=2027,
    )
    n_old, _, _cav_old, r_old, _ = synthesize_physical_regional_skin_relief(
        albedo,
        covered,
        zone_old,
        uv_pos=uv_pos,
        uv_hw=uv_hw,
        uv_valid=uv_valid,
        eye_sockets=eye_sockets,
        relief_mode="legacy_a08_5",
        seed=2027,
    )

    sz_v2 = synthesize_skin_zone_mask(tex, uv_layout="vitruvian_cc0_v1", legacy_zone_rgb=zone_v2)
    sz_v2 = suppress_cutaneous_mouth_coat_in_zone_rgba(
        sz_v2,
        uv_pos,
        uv_valid,
        uv_hw,
        w_verm,
        eye_sockets,
    )
    f0_v2 = synthesize_dielectric_specular_f0(zone_v2, np.clip(0.62 + 0.38 * cav_v2, 0.62, 1.0))

    philtrum_roi = (np.abs(dx_g) <= 0.32) & (dz_g >= -0.90) & (dz_g <= -0.70)
    vermilion_roi = (np.abs(dx_g) <= 0.22) & (dz_g >= -1.14) & (dz_g <= -1.06)

    # Cutaneous upper lip / philtrum: ZERO wet coat (`R >= 0.49` -> Coat Weight = 0.0), matte roughness, ZERO stripes!
    assert float(w_verm[philtrum_roi].max()) < 0.01
    assert float(sz_v2[philtrum_roi, 0].min()) >= 0.49, f"Philtrum coat leaked: R_min={sz_v2[philtrum_roi, 0].min():.4f}"
    assert float(r_v2[philtrum_roi].mean()) >= 0.46, f"Philtrum still wet: {r_v2[philtrum_roi].mean():.3f}"
    assert float(r_old[philtrum_roi].mean()) < 0.36, "Expected legacy baseline to reproduce wet philtrum bug"
    assert float(f0_v2[philtrum_roi].mean()) <= 0.40
    # Legacy A08.5 carved strong horizontal-gradient vertical corduroy stripes (`nx` RMS) across the philtrum!
    nx_rms_v2 = float(np.sqrt(np.mean(n_v2[philtrum_roi, 0] ** 2)))
    nx_rms_old = float(np.sqrt(np.mean(n_old[philtrum_roi, 0] ** 2)))
    assert nx_rms_v2 < nx_rms_old * 0.35, f"Vertical stripes remained: nx_rms_v2={nx_rms_v2:.4f} vs old={nx_rms_old:.4f}"

    # True vermilion mucosa still receives moist lip roughness and glossy clearcoat (`R <= 0.43 < 0.48` -> Coat Weight > 0)
    assert float(w_verm[vermilion_roi].mean()) > 0.90
    assert float(r_v2[vermilion_roi].mean()) <= 0.35
    assert float(sz_v2[vermilion_roi, 0].mean()) <= 0.43, f"Vermilion coat lost: R_mean={sz_v2[vermilion_roi, 0].mean():.4f}"


def test_run_bake_skin_pbr_exact_5_arg_public_signature() -> None:
    """Codex 230327Z Item 3: Preserve exact 5-arg public signature under 213748Z with no extra public kwargs."""
    import inspect

    from moppet.stages.bake_skin_pbr import _run_bake_skin_pbr_impl, run_bake_skin_pbr

    sig = inspect.signature(run_bake_skin_pbr)
    assert list(sig.parameters.keys()) == ["manifest", "audit", "face_fit_dir", "params", "out_dir"]
    for p in sig.parameters.values():
        assert p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert "_ablation_overrides" in inspect.signature(_run_bake_skin_pbr_impl).parameters


def test_vermilion_mask_rejects_bad_bary_missed_rays_and_nose_offset_outliers() -> None:
    """Codex 230327Z Item 2 (`mask27.py`): reject bad bary sum, missed rays, nose-tip offset even with ray_hit=True,
    and fail closed when neither landmarks, bounded zone, nor 3D oral fissure exist."""
    import copy

    from moppet.stages.bake_skin_pbr import (
        _OUTER_VERMILION_MP_INDICES,
        build_true_vermilion_uv_mask,
    )

    tex = 256
    ipd = 0.064
    em = np.array([0.0, -0.09, 1.66], dtype=np.float32)
    yy, xx = np.mgrid[0:tex, 0:tex].astype(np.float32)
    dx_g = ((xx / (tex - 1)) * 2.0 - 1.0) * 0.70
    dz_g = -0.45 - (yy / (tex - 1)) * 0.95
    uv_pos = np.zeros((tex, tex, 3), dtype=np.float32)
    uv_pos[..., 0] = em[0] + dx_g * ipd
    uv_pos[..., 1] = em[1] - 0.35 * ipd
    uv_pos[..., 2] = em[2] + dz_g * ipd
    uv_valid = np.ones((tex, tex), dtype=bool)
    uv_hw = np.ones((tex, tex), dtype=np.float32)
    eye_sockets = {
        "left": {"center": [em[0] + 0.5 * ipd, em[1], em[2]]},
        "right": {"center": [em[0] - 0.5 * ipd, em[1], em[2]]},
    }

    n_lip = len(_OUTER_VERMILION_MP_INDICES)
    angles = np.linspace(math.pi, -math.pi, n_lip, endpoint=False)
    lip_x = em[0] + 0.38 * ipd * np.cos(angles)
    lip_z = em[2] + (-1.04 + 0.11 * np.sin(angles)) * ipd
    lip_y = np.full(n_lip, em[1] - 0.36 * ipd, dtype=np.float64)
    # Vertex n_lip sits at the nose tip (20 mm above upper lip!)
    verts = np.zeros((n_lip + 1, 3), dtype=np.float32)
    verts[:n_lip, 0] = lip_x
    verts[:n_lip, 1] = lip_y
    verts[:n_lip, 2] = lip_z
    verts[n_lip] = [em[0], em[1] - 0.55 * ipd, float(lip_z.max()) + 0.022]
    faces = np.array([[i, i, i] for i in range(n_lip + 1)], dtype=np.int64)

    face_idx = [0] * 478
    bary = [[1.0, 0.0, 0.0]] * 478
    ray_hit = [True] * 478
    for k, mp_i in enumerate(_OUTER_VERMILION_MP_INDICES):
        face_idx[mp_i] = k
    face_idx[1] = n_lip  # MP1 = nose tip
    lmap_ok = {"count": 478, "face_idx": face_idx, "bary": bary, "ray_hit": ray_hit}
    raw_lip = ((np.abs(dx_g) <= 0.50) & (dz_g >= -1.20) & (dz_g <= -0.60)).astype(np.float32)

    w_raw, d_raw = build_true_vermilion_uv_mask(
        uv_pos, uv_valid, uv_hw, raw_lip, verts=verts, faces=faces, landmark_map=lmap_ok, eye_sockets=eye_sockets
    )
    assert d_raw["method"] == "mediapipe_3d_outer_vermilion_sdf"
    z_max_gt = float(lip_z.max())
    above_2mm = uv_pos[..., 2] > z_max_gt + 0.002

    # 1. bad_sum (`sum(bary) != 1.0`) must be repaired without dropping > 10% lip texels
    lm_bary = copy.deepcopy(lmap_ok)
    lm_bary["bary"][0] = [0.32, 0.32, 0.32]
    w_bary, d_bary = build_true_vermilion_uv_mask(
        uv_pos, uv_valid, uv_hw, raw_lip, verts=verts, faces=faces, landmark_map=lm_bary, eye_sockets=eye_sockets
    )
    assert d_bary["method"] == "mediapipe_3d_outer_vermilion_sdf_repaired"
    assert int((above_2mm & (w_bary > 0.5)).sum()) == 0
    assert int((w_bary > 0.5).sum()) >= int(0.90 * (w_raw > 0.5).sum())

    # 2. misplaced (ray_hit=False) AND offset (ray_hit=True) pointing MP0 to nose tip must paint 0 texels > 2 mm high
    for hit_flag in (False, True):
        lm_bad = copy.deepcopy(lmap_ok)
        lm_bad["face_idx"][0] = lm_bad["face_idx"][1]
        lm_bad["bary"][0] = lm_bad["bary"][1]
        lm_bad["ray_hit"][0] = hit_flag
        w_bad, d_bad = build_true_vermilion_uv_mask(
            uv_pos, uv_valid, uv_hw, raw_lip, verts=verts, faces=faces, landmark_map=lm_bad, eye_sockets=eye_sockets
        )
        assert d_bad["method"] == "mediapipe_3d_outer_vermilion_sdf_repaired"
        assert int((above_2mm & (w_bad > 0.5)).sum()) == 0, f"hit_flag={hit_flag} leaked above +2mm"

    # 3. three_misses ([0, 37, 267] ray_hit=False) must still have 0 texels > 2 mm high and >= 85% coverage
    lm_miss3 = copy.deepcopy(lmap_ok)
    for mp_i in (0, 37, 267):
        lm_miss3["ray_hit"][mp_i] = False
    w_m3, d_m3 = build_true_vermilion_uv_mask(
        uv_pos, uv_valid, uv_hw, raw_lip, verts=verts, faces=faces, landmark_map=lm_miss3, eye_sockets=eye_sockets
    )
    assert d_m3["method"] == "mediapipe_3d_outer_vermilion_sdf_repaired"
    assert int((above_2mm & (w_m3 > 0.5)).sum()) == 0
    assert int((w_m3 > 0.5).sum()) >= int(0.85 * (w_raw > 0.5).sum())

    # 4. Completely unanchored (no landmarks, no 3D mesh, no raw_lip) must fail closed to zeros (no hardcoded -1.06)
    w_fail, d_fail = build_true_vermilion_uv_mask(
        uv_pos, uv_valid, uv_hw, np.zeros_like(raw_lip), verts=None, faces=None, landmark_map=None, eye_sockets=eye_sockets
    )
    assert d_fail["method"] == "unanchored_fail_closed"
    assert float(w_fail.max()) == 0.0


def test_physical_relief_zero_synthetic_rhytids_at_age_zero_and_has_quiet_skin_regions() -> None:
    """Codex 230327Z/232701Z: `age_factor=0.0` yields zero synthetic forehead rhytids, quiet skin regions
    create measurable spatial variation (no uniform sulci floor), and oscillatory AI-upscaler filigree is suppressed."""
    from moppet.skin.pbr_maps_aaa2027 import synthesize_physical_regional_skin_relief

    tex = 512
    ipd = 0.064
    em = np.array([0.0, -0.09, 1.66], dtype=np.float32)
    yy, xx = np.mgrid[0:tex, 0:tex].astype(np.float32)
    dx_g = ((xx / (tex - 1)) * 2.0 - 1.0) * 1.15
    dz_g = 1.05 - (yy / (tex - 1)) * 2.10
    uv_pos = np.zeros((tex, tex, 3), dtype=np.float32)
    uv_pos[..., 0] = em[0] + dx_g * ipd
    uv_pos[..., 1] = em[1] - 0.35 * ipd
    uv_pos[..., 2] = em[2] + dz_g * ipd
    uv_valid = np.ones((tex, tex), dtype=bool)
    uv_hw = np.ones((tex, tex), dtype=np.float32)
    covered = np.ones((tex, tex), dtype=bool)
    zone = np.zeros((tex, tex, 3), dtype=np.float32)
    eye_sockets = {
        "left": {"center": [em[0] + 0.5 * ipd, em[1], em[2]]},
        "right": {"center": [em[0] - 0.5 * ipd, em[1], em[2]]},
    }

    # Add horizontal creases in albedo so `obs_crease_support` would activate if `age_factor > 0`
    base_alb = np.full((tex, tex, 3), [0.68, 0.56, 0.52], dtype=np.float32)
    fore_crease = np.exp(-(((dz_g - 0.65) / 0.05) ** 2)) * (np.abs(dx_g) < 0.70)
    alb_creased = np.clip(base_alb - 0.14 * fore_crease[..., None], 0.05, 0.98).astype(np.float32)

    n0, _, _, _, diag0 = synthesize_physical_regional_skin_relief(
        alb_creased,
        covered,
        zone,
        uv_pos=uv_pos,
        uv_hw=uv_hw,
        uv_valid=uv_valid,
        eye_sockets=eye_sockets,
        age_factor=0.0,
        mm_per_texel=0.14,
        relief_mode="metric_v2",
        seed=2027,
    )
    assert diag0["age_scale"] == 0.0
    assert diag0["rhytid_rms_forehead_um"] == 0.0
    # Irregular quiet-skin envelope must have genuine low-to-high spatial contrast (`p90 / p10 > 2.2`)
    qp10, qp90 = diag0["quiet_patch_p10_p90"]
    assert qp10 <= 0.35 and qp90 >= 0.80 and (qp90 / max(qp10, 1e-4)) > 2.2

    # Fine oscillatory AI-upscaler filigree (2-px checkerboard-like web on forehead) must trigger filigree veto
    filigree = 0.045 * np.sin(xx * math.pi / 2.2) * np.sin(yy * math.pi / 2.2)
    alb_fil = np.clip(base_alb + filigree[..., None], 0.05, 0.98).astype(np.float32)
    n_fil, _, _, _, diag_fil = synthesize_physical_regional_skin_relief(
        alb_fil,
        covered,
        zone,
        uv_pos=uv_pos,
        uv_hw=uv_hw,
        uv_valid=uv_valid,
        eye_sockets=eye_sockets,
        age_factor=0.55,
        mm_per_texel=0.14,
        relief_mode="metric_v2",
        seed=2027,
    )
    assert diag_fil["filigree_veto_forehead_mean"] < 0.60, diag_fil
    fore_sel = (np.abs(dx_g) < 0.65) & (dz_g > 0.35) & (dz_g < 0.90)
    assert float(np.hypot(n_fil[fore_sel, 0], n_fil[fore_sel, 1]).mean()) < 0.115
    # Verify non-collapsed cheek dermal relief together with quiet-vs-textured spatial contrast
    cheek_sel = (np.abs(dx_g) > 0.30) & (np.abs(dx_g) < 0.88) & (dz_g > -0.72) & (dz_g < -0.18)
    nxy_cheek = np.hypot(n0[cheek_sel, 0], n0[cheek_sel, 1])
    cheek_rms = float(np.sqrt(np.mean(nxy_cheek * nxy_cheek)))
    p10_c, p90_c = [float(x) for x in np.percentile(nxy_cheek, [10, 90])]
    assert 0.065 <= cheek_rms <= 0.185, f"Cheek nxy RMS out of physical range: {cheek_rms:.5f}"
    assert (p90_c / max(p10_c, 1e-4)) >= 2.2, f"Quiet-vs-textured contrast collapsed: p10={p10_c:.5f} p90={p90_c:.5f}"
    assert np.isfinite(n0).all()


def test_isotropic_melanin_freckle_survival_rejects_linear_hair_and_filigree() -> None:
    """Codex 232701Z: True-positive compact isotropic warm melanin freckles survive bilateral smoothing,
    while linear dark hair/lash strokes and oscillatory upscaler filigree are rejected."""
    from moppet.stages.bake_skin_pbr import (
        extract_and_preserve_isotropic_melanin_spots,
    )

    tex = 256
    yy, xx = np.mgrid[0:tex, 0:tex].astype(np.float32)
    uv_pos = np.zeros((tex, tex, 3), dtype=np.float32)
    uv_pos[..., 0] = (xx / tex - 0.5) * 0.10
    uv_pos[..., 1] = -0.10
    uv_pos[..., 2] = 1.60 - (yy / tex - 0.5) * 0.10
    uv_valid = np.ones((tex, tex), dtype=bool)
    uv_hw = np.ones((tex, tex), dtype=np.float32)
    covered = np.ones((tex, tex), dtype=bool)

    # Clean cool-toned skin base (no subject constants — arbitrary base with warm melanocytic spots)
    base = np.full((tex, tex, 3), [0.56, 0.57, 0.68], dtype=np.float32)
    obs = base.copy()

    # 1. True-positive compact circular warm freckles on left half (radius ~4 px = 0.7 mm)
    freckle_mask = np.zeros((tex, tex), dtype=bool)
    for cx, cy in ((50, 70), (74, 92), (62, 130), (88, 160), (54, 185)):
        spot = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * 3.8**2)))
        obs[..., 0] = np.clip(obs[..., 0] - 0.04 * spot, 0.0, 1.0)
        obs[..., 1] = np.clip(obs[..., 1] - 0.11 * spot, 0.0, 1.0)
        obs[..., 2] = np.clip(obs[..., 2] - 0.17 * spot, 0.0, 1.0)
        freckle_mask |= spot > 0.65

    # 2. False-paint linear dark hair/lash strokes on upper-right quadrant (high coherence!)
    line_mask = np.zeros((tex, tex), dtype=bool)
    for y0 in (52, 72, 92):
        stripe = np.exp(-(((yy - y0) / 1.8) ** 2)) * ((xx > 140) & (xx < 235))
        obs = np.clip(obs - 0.24 * stripe[..., None], 0.0, 1.0)
        line_mask |= stripe > 0.65

    # 3. False-paint oscillatory AI-upscaler filigree patch on lower-right quadrant (equal +/- ripple)
    fil_roi = (xx > 145) & (xx < 235) & (yy > 145) & (yy < 225)
    ripple = 0.07 * np.sin(xx * math.pi / 3.0) * np.sin(yy * math.pi / 3.0)
    obs[fil_roi] = np.clip(obs[fil_roi] + ripple[fil_roi, None], 0.0, 1.0)

    # Simulate bilateral symmetry finish wiping everything back to flat `base`
    out, diag = extract_and_preserve_isotropic_melanin_spots(
        obs,
        base.copy(),
        uv_pos,
        uv_hw,
        uv_valid,
        covered,
        eye_sockets=None,
        mm_per_texel=0.18,
        strength=0.85,
    )
    assert diag["applied"] is True
    assert diag["true_positive_spot_px"] > 50

    obs_freckle_drop = float((base[freckle_mask] - obs[freckle_mask]).mean())
    out_freckle_drop = float((base[freckle_mask] - out[freckle_mask]).mean())
    freckle_survival = out_freckle_drop / max(obs_freckle_drop, 1e-5)

    obs_line_drop = float((base[line_mask] - obs[line_mask]).mean())
    out_line_drop = float((base[line_mask] - out[line_mask]).mean())
    line_leak = out_line_drop / max(obs_line_drop, 1e-5)

    fil_out_rms = float(np.sqrt(np.mean((out[fil_roi] - base[fil_roi]) ** 2)))
    fil_obs_rms = float(np.sqrt(np.mean((obs[fil_roi] - base[fil_roi]) ** 2)))
    fil_leak = fil_out_rms / max(fil_obs_rms, 1e-5)

    assert freckle_survival >= 0.60, f"True freckles did not survive: {freckle_survival:.3f}"
    assert line_leak <= 0.15, f"Linear dark strokes leaked: {line_leak:.3f}"
    assert fil_leak <= 0.15, f"Oscillatory filigree leaked: {fil_leak:.3f}"

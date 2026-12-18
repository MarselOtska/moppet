"""Regression tests verifying live fixes for confirmed Code Review 2026-12-09 findings."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

MOPPET_ROOT = Path(__file__).resolve().parents[2]


def test_w301_pore_tile_ceiling_reps_no_12gib_alloc():
    """W-301: Verify pore tiling uses ceiling division instead of `* 8` 12 GiB allocation."""
    src = (MOPPET_ROOT / "src" / "moppet" / "stages" / "bake_skin_pbr.py").read_text(encoding="utf-8")
    assert "max(1, tex_size // 512) * 8" not in src
    assert "-(-tex_size // 512)" in src


def test_w113_patch_recipe_rejects_unknown_and_out_of_range(tmp_path: Path):
    """W-113: patch_recipe and init_recipe validate updates and reject misspelled keys."""
    from moppet.pipeline import MoppetProject

    proj = MoppetProject(tmp_path / "proj")
    proj.init_recipe(tmp_path, name="test_subj")
    with pytest.raises(ValueError, match="Unknown field"):
        proj.patch_recipe("skin", {"nonexistent_typo_key": 123})
    with pytest.raises(Exception):
        proj.patch_recipe("skin", {"texture_size": 999999})
    # Valid patch succeeds and persists
    r = proj.patch_recipe("skin", {"harmonize_body_oklab": False})
    assert r.skin.harmonize_body_oklab is False


def test_w112_wrinkle_tuple_unpacked_correctly():
    """W-112: MCP wrinkle helper unpacks 3-tuple from compute_wrinkle_region_weights instead of falling back."""
    from moppet.mcp_server import _compute_wrinkle_regions_from_arkit
    from moppet.rig.wrinkles import compute_wrinkle_region_weights

    arkit = {"browInnerUp": 0.9, "eyeSquintLeft": 0.7, "mouthSmileLeft": 0.8}
    raw = compute_wrinkle_region_weights(arkit)
    assert isinstance(raw, tuple) and len(raw) == 3
    mapped = _compute_wrinkle_regions_from_arkit(arkit)
    assert abs(mapped["forehead_glabella"] - round(float(raw[0]), 4)) < 1e-4
    assert abs(mapped["periorbital_crowfeet"] - round(float(raw[1]), 4)) < 1e-4
    assert abs(mapped["nasolabial_cheek"] - round(float(raw[2]), 4)) < 1e-4


def test_w109_web_shader_defines_use_uv_and_premultiplied_alpha():
    """W-109: Custom shader materials enable USE_UV and MultiplyBlending sets premultipliedAlpha."""
    js_path = MOPPET_ROOT / "web" / "moppet-materials.js"
    src = js_path.read_text(encoding="utf-8")
    assert src.count("USE_UV: ''") >= 5
    assert "premultipliedAlpha: true" in src
    # Verify byte-identity with Workbench copy if present (Rule 10)
    wb_path = MOPPET_ROOT.parent / "Workbench" / "src" / "shell" / "moppet-materials.js"
    if wb_path.exists():
        assert wb_path.read_bytes() == js_path.read_bytes()


def test_w414_nricp_self_wrap_is_identity():
    """W-414: Wrapping a mesh onto itself preserves its exact geometry (displacement-space Laplacian)."""
    from moppet.stages.nricp_wrap import non_rigid_icp_wrap

    # Small bumpy patch so curvature is non-zero (position Laplacian would flatten it!)
    xs, ys = np.meshgrid(np.linspace(-0.08, 0.08, 9), np.linspace(-0.08, 0.08, 9))
    zs = 0.015 * np.cos(xs * 25.0) * np.cos(ys * 25.0)
    verts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1).astype(np.float32)
    faces = []
    for r in range(8):
        for c in range(8):
            i0 = r * 9 + c
            faces.append([i0, i0 + 1, i0 + 10])
            faces.append([i0, i0 + 10, i0 + 9])
    faces_np = np.asarray(faces, dtype=np.int64)
    hw = np.ones(len(verts), dtype=np.float32)
    stiff = np.full(len(verts), 0.1, dtype=np.float32)

    wrapped = non_rigid_icp_wrap(verts, faces_np, verts.copy(), faces_np.copy(), stiff, hw, iterations=4)
    max_diff = float(np.max(np.abs(wrapped - verts)))
    assert max_diff < 1e-5, f"Self-wrap flattened template curvature by {max_diff:.6f} m"


def test_w422_gabor_part_smoothing_actually_smooths(tmp_path: Path):
    """W-422: GaussianBlur in detect_gabor_part_and_sweep uses horizontal sigmaX, not transposed (1, 31)."""
    src = (MOPPET_ROOT / "src" / "moppet" / "stages" / "hair_gabor_conformed.py").read_text(encoding="utf-8")
    assert "(1, 31)" not in src
    assert "sigmaX=7.0" in src


def test_w423_hair_atlas_neutral_grey_not_yellowed(tmp_path: Path):
    """W-423: Neutral grey/white hair stays neutral (blonde_lift only activates on warm blonde hues)."""
    from moppet.stages.hair_atlas import bake_hair_strand_atlas

    out = bake_hair_strand_atlas(
        tmp_path,
        root_srgb=(0.55, 0.55, 0.55),
        mid_srgb=(0.65, 0.65, 0.65),
        tip_srgb=(0.75, 0.75, 0.75),
        size=256,
    )
    im = cv2.imread(str(out["rgba"]), cv2.IMREAD_UNCHANGED)
    mask = im[:, :, 3] > 200
    rgb = im[mask, :3][:, ::-1].astype(np.float32) / 255.0
    mn = rgb.mean(axis=0)
    assert abs(float(mn[0] - mn[2])) < 0.015, f"Neutral grey hair was yellowed: mean RGB={mn}"


def test_w441_wardrobe_cull_preserves_skin_below_sleeve_hem():
    """W-441: Body faces strictly below a sleeve opening hem are never wrongly culled."""
    from moppet.wardrobe.rust_ops import cull_hidden_body_faces

    th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    zs = np.linspace(0.0, 0.4, 41)
    tv, zv = np.meshgrid(th, zs)
    bv = np.stack([0.05 * np.cos(tv), 0.05 * np.sin(tv), zv], axis=-1).reshape(-1, 3).astype(np.float32)
    faces_c = []
    for iz in range(40):
        for it in range(32):
            i0, i1 = iz * 32 + it, iz * 32 + (it + 1) % 32
            i2, i3 = (iz + 1) * 32 + it, (iz + 1) * 32 + (it + 1) % 32
            faces_c.append([i0, i1, i3])
            faces_c.append([i0, i3, i2])
    bf = np.asarray(faces_c, dtype=np.uint32)

    # Sleeve covers strictly upper half z in [0.20, 0.40] at +6mm offset
    zs_s = np.linspace(0.20, 0.40, 21)
    tvs, zvs = np.meshgrid(th, zs_s)
    gv = np.stack([0.056 * np.cos(tvs), 0.056 * np.sin(tvs), zvs], axis=-1).reshape(-1, 3).astype(np.float32)
    gn = np.stack([np.cos(tvs), np.sin(tvs), np.zeros_like(tvs)], axis=-1).reshape(-1, 3).astype(np.float32)

    keep_rust = cull_hidden_body_faces(bv, bf, gv, gn, margin_m=0.002, force_numpy=False)
    keep_np = cull_hidden_body_faces(bv, bf, gv, gn, margin_m=0.002, force_numpy=True)
    f_z = bv[bf].mean(axis=1)[:, 2]
    below_hem = f_z < 0.195
    assert int((below_hem & (~keep_rust)).sum()) == 0, "Rust path wrongly culled visible skin below sleeve hem"
    assert int((below_hem & (~keep_np)).sum()) == 0, "NumPy path wrongly culled visible skin below sleeve hem"
    # Upper sleeve interior still culls properly!
    deep_under = f_z > 0.24
    assert float((~keep_rust[deep_under]).mean()) > 0.85


def test_w004_glb_probe_module_runs_cleanly(tmp_path: Path):
    """W-004: eval/glb_probe.py describes a valid GLB and compares pairs with --fail-on-loss."""
    spec = importlib.util.spec_from_file_location("glb_probe", MOPPET_ROOT / "eval" / "glb_probe.py")
    gp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gp)

    # Reuse minimal cube GLB helper from test_export_checks
    from test_export_checks import make_cube_glb

    glb = make_cube_glb(tmp_path / "cube.glb")
    info = gp.probe(glb)
    assert info["totals"]["triangles"] == 12
    assert info["totals"]["bones"] == 2
    assert info["totals"]["max_morph_targets"] == 1
    assert gp.main([str(glb), str(glb), "--fail-on-loss"]) == 0


def test_w401_skin_bake_does_not_fade_from_black_outside_head_island():
    """W-401: Invalid/body UV pixels outside the head island default to skin_med before distance fade."""
    src = (MOPPET_ROOT / "src" / "moppet" / "stages" / "bake_skin_pbr.py").read_text(encoding="utf-8")
    assert "diff_small = np.where(small_val[..., None], diff_small, skin_med[None, None, :])" in src


def test_w405_pale_blue_iris_preserves_fibers(tmp_path: Path):
    """W-405: Pale grey-blue irises with brightness > 175 retain fiber variance instead of being wiped by glare inpaint."""
    from moppet.stages.bake_skin_pbr import extract_deglared_iris

    # Synthesize 512x512 eye close-up with dark pupil + bright pale-blue radial iris fibers (~195..220)
    h = w = 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = xx - 256.0, yy - 256.0
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    img = np.full((h, w, 3), [235, 232, 234], dtype=np.float32)  # sclera
    iris_m = (rr >= 32.0) & (rr <= 102.0)
    fibers = 16.0 * np.sin(ang * 28.0) + 8.0 * np.cos(ang * 53.0 + rr * 0.2)
    img[iris_m, 0] = np.clip(182.0 + fibers[iris_m], 0, 255)
    img[iris_m, 1] = np.clip(204.0 + fibers[iris_m], 0, 255)
    img[iris_m, 2] = np.clip(226.0 + fibers[iris_m], 0, 255)
    img[rr < 32.0] = [10, 10, 10]  # jet-black pupil
    # Small white specular catchlight
    img[((dx - 18) ** 2 + (dy + 16) ** 2) < 49.0] = [255, 255, 255]

    eye_p = tmp_path / "pale_eye.png"
    cv2.imwrite(str(eye_p), img[:, :, ::-1].astype(np.uint8))
    out = extract_deglared_iris(eye_p, size=256)
    # Check iris annulus retains strong blue-channel fiber variation (not wiped flat by Telea!)
    y2, x2 = np.mgrid[0:256, 0:256].astype(np.float32)
    r2 = np.sqrt(((x2 - 127.5) / 127.5) ** 2 + ((y2 - 127.5) / 127.5) ** 2)
    ann = (r2 >= 0.12) & (r2 <= 0.28)
    assert float(out[ann, 2].std()) > 0.015, "Pale-blue iris radial fiber detail was wiped out"
    assert float(out[ann, 2].mean()) > float(out[ann, 0].mean()) + 0.03


def test_w438_flipped_uv_mirrors_inside_face_bbox_and_w304_blend1_cleanup():
    """W-438 & W-304: Flipped UV fix mirrors within face UV bbox; blender scripts unlink .blend1."""
    hyg = (MOPPET_ROOT / "blender" / "mesh_hygiene.py").read_text(encoding="utf-8")
    assert "u_sum = min(u_vals) + max(u_vals)" in hyg
    assert "1.0 - u" not in hyg
    assert 'Path(str(cfg["blend_out"]) + "1").unlink(missing_ok=True)' in hyg


def test_w114_eval_normal_pass_hides_all_non_body_meshes():
    """W-114: render_eval_views hides ALL non-body meshes (lashes/brows/eyes/hair) for normal pass."""
    src = (MOPPET_ROOT / "blender" / "render_eval_views.py").read_text(encoding="utf-8")
    assert 'if o.type == "MESH" and o is not body and not o.hide_render:' in src
    assert '"view_names": matched_view_names' in src


def test_w442_lipsync_timestamps_exact_fps_step():
    """W-442: Lipsync frame timestamps advance by exact 1/fps without linspace drift."""
    from moppet.anim.lipsync import generate_lipsync_track

    track = generate_lipsync_track(transcript="hello world", fps=30.0, duration_s=1.05)
    dt = np.diff(track.times_s.astype(np.float64))
    assert np.allclose(dt, 1.0 / 30.0, atol=1e-5), f"Frame steps drifted from 1/30s: {dt[:5]}"


def test_w212_cam_solve_mediapipe_import_and_relative_focal():
    """W-212: cam_solve imports find_mediapipe_face_model and clamps rear focal relative to image size."""
    src = (MOPPET_ROOT / "src" / "moppet" / "fit3d" / "cam_solve.py").read_text(encoding="utf-8")
    assert "find_mediapipe_face_model" in src
    assert "from moppet.core.paths import find_mediapipe_model\n" not in src
    assert "f_lo, f_hi = 0.8 * dim_r, 3.2 * dim_r" in src


def test_w502_layer_collision_pushout_validates_faces_shape_and_bounds():
    """W-502: layer_collision_pushout rejects malformed 1D or out-of-bounds g_faces before FFI."""
    from moppet.wardrobe.rust_ops import layer_collision_pushout

    gv = np.zeros((4, 3), dtype=np.float32)
    cv = np.zeros((4, 3), dtype=np.float32)
    cn = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (4, 1))
    with pytest.raises(ValueError, match="g_faces must have shape"):
        layer_collision_pushout(gv, g_faces=np.array([0, 1, 2], dtype=np.uint32), c_verts=cv, c_normals=cn)
    with pytest.raises(ValueError, match="out of bounds"):
        layer_collision_pushout(gv, g_faces=np.array([[0, 1, 99]], dtype=np.uint32), c_verts=cv, c_normals=cn)


def test_w206_ingest_uses_two_pass_marigold_batch():
    """W-206: ingest runs two-pass Marigold batch loader instead of reloading 2N times per view."""
    from moppet.stages.ingest import _extract_marigold_batch_or_fallback

    imgs = [np.full((64, 64, 3), 140, dtype=np.uint8), np.full((64, 96, 3), 120, dtype=np.uint8)]
    out = _extract_marigold_batch_or_fallback(imgs, use_gpu_marigold=False)
    assert len(out) == 2
    assert out[0][0].shape == (64, 64, 3) and out[1][0].shape == (64, 96, 3)


def test_iris_small_pupil_under_lash_line_is_not_lost_to_a_dark_fleck(tmp_path: Path):
    """Macro eye close-up in bright light: a small pupil a few px under the dark upper lash line.

    The 15 px close used to weld pupil + lash line into one elongated blob (rejected as non-circular), so a stray dark fleck on
    the lower lid was taken for the pupil and the iris texture was cropped from lid skin (near-black, red-smeared eyes).
    """
    from moppet.stages.bake_skin_pbr import extract_deglared_iris

    h, w = 832, 1248
    cx, cy, r_pupil, r_iris = 600.0, 380.0, 27.0, 112.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    ang = np.arctan2(yy - cy, xx - cx)
    img = np.full((h, w, 3), [176, 118, 96], dtype=np.float32)                                   # tanned lid skin
    img[((xx - cx) / 330.0) ** 2 + ((yy - cy) / 150.0) ** 2 < 1.0] = [214, 208, 206]            # sclera
    iris_m = rr <= r_iris
    fib = 14.0 * np.sin(ang * 31.0) + 7.0 * np.cos(ang * 57.0 + rr * 0.15)
    for c, base in enumerate((78.0, 118.0, 132.0)):                                              # blue-green iris
        img[..., c] = np.where(iris_m, np.clip(base + fib, 0, 255), img[..., c])
    img[(rr > r_iris - 9.0) & iris_m] = [34, 40, 44]                                             # dark limbal ring
    img[rr < r_pupil] = [8, 8, 8]                                                                # small pupil
    img[((xx - cx - 12) ** 2 + (yy - cy + 10) ** 2) < 36.0] = [250, 250, 250]                    # catchlight
    img[(np.abs(xx - cx - 30) < 230) & (yy > cy - r_pupil - 34) & (yy < cy - r_pupil - 7)] = [12, 10, 10]   # upper lash line, 7 px above the pupil
    img[(((xx - 680.0) / 8.5) ** 2 + ((yy - 505.0) / 7.5) ** 2) < 1.0] = [10, 8, 8]              # dark fleck on the lower lid

    eye_p = tmp_path / "small_pupil_eye.png"
    cv2.imwrite(str(eye_p), img[:, :, ::-1].astype(np.uint8))
    out = extract_deglared_iris(eye_p, size=256)
    y2, x2 = np.mgrid[0:256, 0:256].astype(np.float32)
    r2 = np.sqrt(((x2 - 127.5) / 127.5) ** 2 + ((y2 - 127.5) / 127.5) ** 2)
    ann = (r2 >= 0.16) & (r2 <= 0.27) & (y2 > 127.5)     # lower iris half (clear of the lash line)
    assert float(out[ann, 2].mean()) > float(out[ann, 0].mean()) + 0.03, "iris texture is not the blue-green iris (wrong pupil picked)"
    assert float(out[r2 < 0.04].mean()) < 0.06, "pupil core is not at the texture centre"

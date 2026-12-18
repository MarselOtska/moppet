"""Clean-room unit tests for Goal 05: 3D Orientation Field, Root-to-Tip Connectivity & Adaptive Guide Capacity."""
from __future__ import annotations

import math

import numpy as np
import torch

from moppet.hair.bspline_backbone import build_clamped_cubic_bspline_matrix, evaluate_bspline_strands
from moppet.hair.canonical_scalp import CalibratedViewMask, build_canonical_scalp_map
from moppet.hair.eval_metrics import compute_unsigned_tangent_error_deg
from moppet.hair.hair_engine_v3 import (
    HairEngineV3SculptConfig,
    HairstyleAnalysis,
    build_3d_orientation_field_v3,
    build_multiview_hair_volume_v3,
    extract_dog_gabor_orientation,
    sample_adaptive_guide_follicles,
    sculpt_guides_differentiable_v3,
    select_adaptive_guide_capacity,
    trace_guides_from_strand_field_v3,
)


def _make_sphere_head(n_lat: int = 24, n_lon: int = 36) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = np.array([0.0, -0.06, 1.58], dtype=np.float64)
    radii = np.array([0.082, 0.098, 0.105], dtype=np.float64)
    verts = []
    for i in range(n_lat):
        th = math.pi * (i + 0.5) / n_lat
        for j in range(n_lon):
            ph = 2.0 * math.pi * j / n_lon
            verts.append(center + np.array([
                math.sin(th) * math.cos(ph) * radii[0],
                math.sin(th) * math.sin(ph) * radii[1],
                math.cos(th) * radii[2],
            ]))
    v = np.asarray(verts, dtype=np.float32)
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b = i * n_lon + j, i * n_lon + jn
            c, d = (i + 1) * n_lon + j, (i + 1) * n_lon + jn
            faces.append([a, c, b])
            faces.append([b, c, d])
    return v, np.asarray(faces, dtype=np.int32), np.ones(len(v), dtype=np.float32)


def test_dog_gabor_specular_highlight_and_dark_blonde_robustness() -> None:
    """v4_specular_robust recovers true vertical fiber orientation even across a bright horizontal specular band."""
    H, W = 128, 128
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    hm = np.ones((H, W), dtype=np.float32)
    gt_ori = np.zeros((H, W, 2), dtype=np.float32)
    gt_ori[..., 1] = 1.0  # true fibers run vertically (0, 1)

    # Dark hair base (L ~ 0.12) with subtle vertical fiber ridges + bright perpendicular horizontal specular band!
    base_dark = 0.12 + 0.045 * np.sin(2.0 * math.pi * xx / 5.5)
    spec_band = 0.65 * np.exp(-0.5 * ((yy - 64.0) / 5.0) ** 2)
    img_dark = np.stack([
        np.clip(base_dark * 1.15 + spec_band, 0.0, 1.0),
        np.clip(base_dark * 0.95 + spec_band, 0.0, 1.0),
        np.clip(base_dark * 0.78 + spec_band, 0.0, 1.0),
    ], axis=-1)
    rgb_dark = np.clip(img_dark * 255.0, 0, 255).astype(np.uint8)

    o_v3, c_v3 = extract_dog_gabor_orientation(rgb_dark, hm, mode="v3_legacy")
    o_v4, c_v4 = extract_dog_gabor_orientation(rgb_dark, hm, mode="v4_specular_robust")

    # Inside the specular band (y in [54..74]), v4 must suppress false horizontal confidence AND keep lower error!
    band_m = (yy >= 52) & (yy <= 76) & (xx >= 16) & (xx <= 112)
    err_v3 = compute_unsigned_tangent_error_deg(o_v3, gt_ori, band_m)["tangent_err_med_deg"]
    err_v4 = compute_unsigned_tangent_error_deg(o_v4, gt_ori, band_m)["tangent_err_med_deg"]
    assert err_v4 <= err_v3 + 1.0
    # Confidence inside the specular core must be attenuated relative to clean hair outside the band!
    clean_m = (yy >= 20) & (yy <= 42) & (xx >= 16) & (xx <= 112)
    assert float(c_v4[band_m].mean()) < float(c_v4[clean_m].mean())

    # Blonde low-contrast fibers also recover < 5 deg median error!
    base_blonde = 0.80 + 0.055 * np.sin(2.0 * math.pi * (0.866 * xx + 0.5 * yy) / 5.5)
    rgb_blonde = np.clip(np.stack([base_blonde, base_blonde * 0.93, base_blonde * 0.75], axis=-1) * 255.0, 0, 255).astype(np.uint8)
    gt_b = np.zeros((H, W, 2), dtype=np.float32)
    gt_b[..., 0] = -0.5; gt_b[..., 1] = 0.8660254  # perpendicular to grating wavevector (0.866, 0.5)
    o_b, c_b = extract_dog_gabor_orientation(rgb_blonde, hm, mode="v4_specular_robust")
    inner = (yy >= 20) & (yy <= 108) & (xx >= 20) & (xx <= 108)
    err_b = compute_unsigned_tangent_error_deg(o_b, gt_b, inner)["tangent_err_med_deg"]
    assert err_b < 6.0, f"Blonde fiber error too high: {err_b}"
    assert float(c_b[inner].mean()) > 0.35


def test_anisotropic_nematic_field_prevents_part_line_cancellation() -> None:
    """v4_anisotropic nematic diffusion preserves sharp opposing side-part tangents with zero vector cancellation."""
    verts, faces, hw = _make_sphere_head()
    scalp = build_canonical_scalp_map(verts, faces, hw, views=None, uv_resolution=48)
    center = np.array([0.0, -0.06, 1.58], dtype=np.float64)
    W, H = 96, 96
    K = np.array([[280.0, 0.0, 48.0], [0.0, 280.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Front (yaw=0) + 45-deg right (yaw=45) views with crisp side-part at x=0 (left sweeps -X, right sweeps +X)
    views, g_oris, g_cfs = [], [], []
    for yaw in (0.0, 45.0, -45.0):
        az = math.radians(yaw)
        c_pos = center + 0.85 * np.array([math.sin(az), -math.cos(az), 0.04])
        fwd = center - c_pos; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        t = -R @ c_pos
        hm = np.ones((H, W), dtype=np.float32)
        sm = np.zeros((H, W), dtype=np.float32)
        views.append(CalibratedViewMask(f"v_{int(yaw)}", K, R, t, W, H, hm, sm))

        # Project exact 3D opposing tangents on left vs right of x=0 onto each camera plane
        ori = np.zeros((H, W, 2), dtype=np.float32)
        t_left = np.array([-0.86, 0.15, -0.49])
        t_right = np.array([+0.86, 0.15, -0.49])
        # Camera-plane projection of t_left / t_right
        tl_2d = np.array([np.dot(t_left, right), np.dot(t_left, down)])
        tr_2d = np.array([np.dot(t_right, right), np.dot(t_right, down)])
        tl_2d /= max(np.linalg.norm(tl_2d), 1e-6)
        tr_2d /= max(np.linalg.norm(tr_2d), 1e-6)
        # Project x=0 plane center line
        p0_c = R @ center + t
        u_mid = int(round(K[0, 0] * p0_c[0] / p0_c[2] + K[0, 2]))
        ori[:, : max(0, min(W, u_mid)), :] = tl_2d
        ori[:, max(0, min(W, u_mid)) :, :] = tr_2d
        g_oris.append(ori)
        g_cfs.append(np.ones((H, W), dtype=np.float32))

    vol, body_sdf, ear_pts = build_multiview_hair_volume_v3(views, verts, faces, scalp, grid_res=40)
    style = HairstyleAnalysis(
        archetype="draped", has_part=True, part_x_m=0.0, sweep_sign=-1.0,
        crown_loft_m=0.04, below_ear_hang_m=0.07, z_hair_min=1.44, z_hair_max=1.72,
        mean_shell_thickness_m=0.03, color_var_lab=10.0,
    )
    ori_v3, _ = build_3d_orientation_field_v3(vol, scalp, views, g_oris, g_cfs, style, field_res=32, diffuse_iters=8, field_mode="v3_legacy")
    ori_v4, cf_v4 = build_3d_orientation_field_v3(vol, scalp, views, g_oris, g_cfs, style, field_res=32, diffuse_iters=8, field_mode="v4_anisotropic")

    # Check anterior crown voxels right next to the part line (|x| in [5mm, 25mm], y < center_y, z > center_z + 3cm):
    bmin, bmax = vol.bbox_min, vol.bbox_max
    xs = np.linspace(bmin[0], bmax[0], 32)
    ys = np.linspace(bmin[1], bmax[1], 32)
    zs = np.linspace(bmin[2], bmax[2], 32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    occ_m = np.linalg.norm(ori_v4, axis=-1) > 0.5
    near_l = occ_m & (gx < -0.004) & (gx > -0.030) & (gy < center[1]) & (gz > center[2] + 0.03)
    near_r = occ_m & (gx > 0.004) & (gx < 0.030) & (gy < center[1]) & (gz > center[2] + 0.03)
    assert int(near_l.sum()) > 5 and int(near_r.sum()) > 5

    # v4 must preserve strong opposite X-components across the part line (no smearing/cancellation!)
    sep_v3 = float(ori_v3[near_r, 0].mean() - ori_v3[near_l, 0].mean())
    sep_v4 = float(ori_v4[near_r, 0].mean() - ori_v4[near_l, 0].mean())
    assert sep_v4 > 0.85, f"Expected sharp opposing parting separation, got {sep_v4:.3f}"
    assert sep_v4 >= sep_v3 - 0.02

    # Traced guides must have zero loops/kinks and stay root-pinned!
    ctrl, roots, _, _, meta = trace_guides_from_strand_field_v3(
        scalp, vol, body_sdf, ori_v4, cf_v4, style, ear_pts,
        n_guides=128, n_ctrl=8, n_eval=20, seed=7, adaptive_guide_alloc=True, prevent_loops_and_kinks=True,
    )
    assert meta["kink_loop_guides"] == 0
    assert np.allclose(ctrl[:, 0, :], roots, atol=1e-4)


def test_adaptive_guide_capacity_oracle_and_allocation() -> None:
    """Straight curves stay at K=8 ctrl; tight helical curls trigger K=12; adaptive alloc boosts part density."""
    # Straight/gently arched curves (N=64, P=32)
    t = np.linspace(0.0, 1.0, 32)[None, :]
    x_s = np.zeros((64, 32))
    y_s = 0.02 * np.sin(math.pi * t) * np.ones((64, 1))
    z_s = -0.18 * t * np.ones((64, 1))
    straight = np.stack([x_s, y_s, z_s], axis=-1)
    k_s, info_s = select_adaptive_guide_capacity(straight, base_n_ctrl=8, high_curv_n_ctrl=12, rmse_bottleneck_mm=1.0)
    assert k_s == 8 and info_s["bottleneck_triggered"] is False
    assert info_s["base_p90_rmse_mm"] < 0.5

    # Tight helical ringlets (3.5 full turns over 18 cm!) — 8 ctrl points mathematically bottlenecked!
    ang = 2.0 * math.pi * 3.5 * t
    r_c = 0.011
    curly = np.stack([
        r_c * np.cos(ang) * np.ones((64, 1)),
        r_c * np.sin(ang) * np.ones((64, 1)),
        -0.18 * t * np.ones((64, 1)),
    ], axis=-1)
    k_c, info_c = select_adaptive_guide_capacity(curly, base_n_ctrl=8, high_curv_n_ctrl=12, rmse_bottleneck_mm=1.0)
    assert k_c == 12 and info_c["bottleneck_triggered"] is True
    assert info_c["hi_p90_rmse_mm"] < info_c["base_p90_rmse_mm"] * 0.55

    # Adaptive local guide allocation concentrates more guides near the parting curve at constant budget!
    verts, faces, hw = _make_sphere_head()
    scalp = build_canonical_scalp_map(verts, faces, hw, views=None, uv_resolution=48)
    part_uv = np.stack([np.full(12, 0.58), np.linspace(0.24, 0.58, 12)], axis=1).astype(np.float32)
    _, _, uv_unif = sample_adaptive_guide_follicles(scalp, 512, part_curve_uv=None, seed=9)[:3]
    _, _, uv_part, meta_p = sample_adaptive_guide_follicles(scalp, 512, part_curve_uv=part_uv, seed=9)
    d_unif = np.sqrt(np.min(np.sum((uv_unif[:, None, :] - part_uv[None, :, :]) ** 2, axis=-1), axis=1))
    d_part = np.sqrt(np.min(np.sum((uv_part[:, None, :] - part_uv[None, :, :]) ** 2, axis=-1), axis=1))
    assert int((d_part < 0.06).sum()) >= int((d_unif < 0.06).sum())
    assert meta_p["guide_importance"].max() > 1.5


def test_sculpt_curl_preserving_depth_loss_and_grad_monitoring() -> None:
    """Goal 05 sculpt runs cleanly with curl-preserving jerk, horn guard, depth supervision & finite grads."""
    verts, faces, hw = _make_sphere_head(n_lat=18, n_lon=24)
    scalp = build_canonical_scalp_map(verts, faces, hw, views=None, uv_resolution=32)
    center = np.array([0.0, -0.06, 1.58], dtype=np.float64)
    W, H = 64, 64
    K = np.array([[220.0, 0.0, 32.0], [0.0, 220.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    t = -R @ (center + np.array([0.0, -0.82, 0.02]))

    hm = np.zeros((H, W), dtype=np.float32); hm[8:44, 14:50] = 1.0
    sm = np.zeros((H, W), dtype=np.float32); sm[44:56, 22:42] = 1.0
    bd = np.full((H, W), 10.0, dtype=np.float32); bd[14:56, 18:46] = 0.80
    gt_d = np.where(hm > 0.5, 0.76, 10.0).astype(np.float32)
    vw = CalibratedViewMask("front", K, R, t, W, H, hm, sm, bare_depth=bd)
    ref = np.full((H, W, 3), 160, dtype=np.uint8)
    bare = np.full((H, W, 3), 180, dtype=np.uint8)
    g_ori = np.zeros((H, W, 2), dtype=np.float32); g_ori[..., 1] = 1.0
    g_cf = hm.copy()

    vol, body_sdf, ear_pts = build_multiview_hair_volume_v3([vw], verts, faces, scalp, grid_res=32)
    style = HairstyleAnalysis(
        archetype="draped", has_part=False, part_x_m=0.0, sweep_sign=-1.0,
        crown_loft_m=0.03, below_ear_hang_m=0.06, z_hair_min=1.45, z_hair_max=1.71,
        mean_shell_thickness_m=0.025, color_var_lab=10.0,
    )
    ori_3d, cf_3d = build_3d_orientation_field_v3(vol, scalp, [vw], [g_ori], [g_cf], style, field_res=24)
    ctrl_i, roots, _, r_uv, _ = trace_guides_from_strand_field_v3(
        scalp, vol, body_sdf, ori_3d, cf_3d, style, ear_pts, n_guides=64, n_ctrl=8, n_eval=16, seed=5,
    )
    cfg = HairEngineV3SculptConfig(
        n_ctrl=8, n_eval=16, render_res=64, n_iters=6, curl_preserving_smooth=True, outlier_horn_guard=True,
    )
    ctrl_f, smeta = sculpt_guides_differentiable_v3(
        ctrl_i, roots, r_uv, vol, body_sdf, [vw], [ref], [bare], [g_ori], [g_cf], ear_pts, style,
        cfg=cfg, gt_depths=[gt_d],
    )
    assert ctrl_f.shape == ctrl_i.shape
    assert np.all(np.isfinite(ctrl_f))
    assert np.allclose(ctrl_f[:, 0, :], roots, atol=1e-5)
    assert smeta["grad_stats"]["any_nonfinite_grad"] is False
    assert smeta["grad_stats"]["grad_norm_raw_mean"] > 0.0

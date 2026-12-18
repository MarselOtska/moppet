"""Goal 01 Unit Tests — Analytic/Synthetic Camera, Colorimetry (CIEDE2000), Visibility, Reconciliation & Splits."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from moppet.hair.canonical_scalp import cranial_points_to_canonical_uv
from moppet.hair.eval_metrics import (
    ALPHA_SENSITIVITY_THRESHOLDS,
    aggregate_hair_metrics,
    alpha_composite_front_to_back,
    ciede2000,
    compute_depth_aware_visible_labels,
    compute_manifest_sha256,
    compute_unsigned_tangent_error_deg,
    crop_and_resize_intrinsics,
    evaluate_hair_view,
    linear_rgb_to_lab,
    linear_to_srgb,
    opencv_to_blender_camera_params,
    project_opencv_exact,
    project_via_blender_camera,
    srgb_to_linear,
    srgb_u8_to_lab,
    validate_reference_consistency,
    validate_split_manifest,
)


def test_srgb_linear_roundtrip_and_d65_white() -> None:
    vals = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    rt = linear_to_srgb(srgb_to_linear(vals))
    assert np.max(np.abs(rt - vals)) < 1e-10
    # IEC piecewise knee check at 0.04045
    assert abs(float(srgb_to_linear(np.array(0.04045))) - 0.04045 / 12.92) < 1e-12
    # Pure white -> L*=100, a*=0, b*=0; Pure black -> L*=0, a*=0, b*=0
    lab_wb = linear_rgb_to_lab(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    assert np.allclose(lab_wb[0], [100.0, 0.0, 0.0], atol=1e-3)
    assert np.allclose(lab_wb[1], [0.0, 0.0, 0.0], atol=1e-6)


def test_ciede2000_sharma_wu_dalal_reference_pairs() -> None:
    """Verify exact Sharma-Wu-Dalal (2005) Table 1 published CIEDE2000 test pairs to 1e-4."""
    pairs = [
        # (L1, a1, b1), (L2, a2, b2), expected dE00
        ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
        ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
        ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
        ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
        ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
        ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
        ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
        ((50.0000, 0.0000, 0.0000), (50.0000, 0.0000, 0.0000), 0.0000),
    ]
    lab1 = np.array([p[0] for p in pairs], dtype=np.float64)
    lab2 = np.array([p[1] for p in pairs], dtype=np.float64)
    exp = np.array([p[2] for p in pairs], dtype=np.float64)
    got = ciede2000(lab1, lab2)
    assert np.allclose(got, exp, atol=2e-4), f"CIEDE2000 mismatch: got={got}, exp={exp}"


def test_opencv_to_blender_camera_exact_projection() -> None:
    """Analytic 3D points must project identically through OpenCV and Blender pinhole math."""
    W, H = 768, 768
    K = np.array([[1344.0, 0.0, 391.5], [0.0, 1344.0, 374.2], [0.0, 0.0, 1.0]], dtype=np.float64)
    yaw = math.radians(-37.0)
    c_pos = np.array([math.sin(yaw) * 0.9, -math.cos(yaw) * 0.9, 1.58], dtype=np.float64)
    target = np.array([0.0, -0.09, 1.56], dtype=np.float64)
    fwd = target - c_pos; fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ c_pos

    rng = np.random.default_rng(7)
    pts = target[None, :] + rng.uniform(-0.12, 0.12, size=(64, 3))
    u_cv, v_cv, z_cv = project_opencv_exact(pts, K, R, t)

    # Pixel-center convention "center" reconciles exact 0.5px offset -> zero subpixel error!
    bl_center = opencv_to_blender_camera_params(K, R, t, W, H, pixel_center_convention="center")
    px_bl, py_bl, z_bl = project_via_blender_camera(pts, bl_center, W, H)
    assert np.allclose(z_bl, z_cv, atol=1e-10)
    assert np.allclose(px_bl, u_cv, atol=1e-9)
    assert np.allclose(py_bl, v_cv, atol=1e-9)

    # Corner convention differs by exact -0.5 px (documented in metric_spec.md)
    bl_corner = opencv_to_blender_camera_params(K, R, t, W, H, pixel_center_convention="corner")
    px_c, py_c, _ = project_via_blender_camera(pts, bl_corner, W, H)
    assert np.allclose(px_c - u_cv, -0.5, atol=1e-9)
    assert np.allclose(py_c - v_cv, -0.5, atol=1e-9)


def test_alpha_compositing_front_to_back_exact() -> None:
    cols = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    alps = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    bg = np.array([0.2, 0.2, 0.2], dtype=np.float64)
    rgb, alpha = alpha_composite_front_to_back(cols, alps, bg)
    # T_final = 0.5^3 = 0.125 -> alpha = 0.875
    assert abs(alpha - 0.875) < 1e-12
    expected = np.array([0.5 + 0.125 * 0.2, 0.25 + 0.125 * 0.2, 0.125 + 0.125 * 0.2])
    assert np.allclose(rgb, expected, atol=1e-12)


def test_manual_pixel_counts_and_weighted_bleed_reconciliation() -> None:
    """Metric outputs MUST agree with exact hand-counted pixels and reconcile per-view -> aggregate."""
    H, W = 64, 64
    # View A: hair block [10:30, 10:30] (400 px), skin block [30:50, 10:30] (400 px)
    gt_hair_a = np.zeros((H, W), np.float32); gt_hair_a[10:30, 10:30] = 1.0
    gt_skin_a = np.zeros((H, W), np.float32); gt_skin_a[30:50, 10:30] = 1.0
    bd_a = np.full((H, W), 10.0, np.float32); bd_a[10:50, 10:30] = 1.0
    # Pred A covers [10:35, 10:30] -> 400 TP, 100 FP on skin (100/400 = 25% bleed), IoU = 400/500 = 0.8
    pred_alpha_a = np.zeros((H, W), np.float32); pred_alpha_a[10:35, 10:30] = 0.9

    # View B: tiny visible skin area [30:35, 10:20] (50 px), hair [10:30, 10:30] (400 px)
    gt_hair_b = np.zeros((H, W), np.float32); gt_hair_b[10:30, 10:30] = 1.0
    gt_skin_b = np.zeros((H, W), np.float32); gt_skin_b[30:35, 10:20] = 1.0
    bd_b = np.full((H, W), 10.0, np.float32); bd_b[10:35, 10:30] = 1.0
    # Pred B covers [10:34, 10:30] -> 400 TP, 40 FP on skin (40/50 = 80% bleed!)
    pred_alpha_b = np.zeros((H, W), np.float32); pred_alpha_b[10:34, 10:30] = 0.9

    rgb_ref = np.full((H, W, 3), 180, np.uint8)
    rgb_pred = np.full((H, W, 3), 180, np.uint8)

    ma = evaluate_hair_view(rgb_pred, rgb_ref, pred_alpha_a, gt_hair_a, gt_skin_a, bare_depth=bd_a)
    mb = evaluate_hair_view(rgb_pred, rgb_ref, pred_alpha_b, gt_hair_b, gt_skin_b, bare_depth=bd_b)

    assert ma["raw_counts"]["hair_tp"] == 400
    assert ma["raw_counts"]["hair_fp"] == 100
    assert ma["raw_counts"]["hair_union"] == 500
    assert abs(ma["hair_iou"] - 0.8) < 1e-4
    assert ma["raw_counts"]["vis_skin_fp"] == 100
    assert ma["raw_counts"]["vis_skin_den"] == 400
    assert abs(ma["skin_bleed_pct"] - 25.0) < 1e-3

    assert mb["raw_counts"]["vis_skin_fp"] == 40
    assert mb["raw_counts"]["vis_skin_den"] == 50
    assert abs(mb["skin_bleed_pct"] - 80.0) < 1e-3
    assert abs(ma["delta_e_2000_med"] - 0.0) < 1e-5
    assert set(ma["alpha_sensitivity_curve"].keys()) == {f"{t:.2f}" for t in ALPHA_SENSITIVITY_THRESHOLDS}

    agg = aggregate_hair_metrics({"A": ma, "B": mb})
    # Unweighted mean bleed = (25 + 80)/2 = 52.5%, weighted aggregate = (100 + 40)/(400 + 50) = 31.111%
    assert abs(agg["skin_bleed_mean_pct"] - 52.5) < 1e-3
    assert abs(agg["skin_bleed_pixel_weighted_pct"] - (140.0 / 450.0 * 100.0)) < 1e-2
    assert agg["skin_bleed_worst_view"] == "B"
    assert agg["raw_totals"]["vis_skin_fp"] == 140
    assert agg["raw_totals"]["vis_skin_den"] == 450


def test_depth_aware_ear_coverage_not_false_positive() -> None:
    """Hair legitimately draping over an ear in GT MUST NOT count as ear contamination."""
    H, W = 64, 64
    ear_2d = np.zeros((H, W), np.float32); ear_2d[20:40, 20:40] = 1.0
    gt_skin = ear_2d.copy()
    # Upper half of ear [20:30, 20:40] is legitimately covered by GT hair; lower half [30:40, 20:40] is bare
    gt_hair = np.zeros((H, W), np.float32); gt_hair[10:30, 15:45] = 1.0
    bd = np.full((H, W), 10.0, np.float32); bd[10:45, 15:45] = 1.0

    labels = compute_depth_aware_visible_labels(gt_hair, gt_skin, bd, ear_pinna_mask_2d=ear_2d)
    assert int(labels["vis_ear_nonhair"].sum()) == 200  # ONLY lower half (10x20)

    # Prediction matches GT hair exactly (covers upper half of ear) -> ZERO ear contamination!
    rgb = np.full((H, W, 3), 120, np.uint8)
    m = evaluate_hair_view(rgb, rgb, gt_hair, gt_hair, gt_skin, bare_depth=bd, ear_pinna_mask_2d=ear_2d)
    assert m["ear_contamination_pct"] == 0.0
    assert m["skin_bleed_pct"] == 0.0


def test_unsigned_tangent_error_antiparallel_invariance() -> None:
    H, W = 32, 32
    gt = np.zeros((H, W, 2), np.float32); gt[..., 0] = 1.0
    # Antiparallel (-1, 0) has 0 deg unsigned error; 30 deg rotated has exact 30.0 deg error
    pred_anti = -gt
    m_anti = compute_unsigned_tangent_error_deg(pred_anti, gt, np.ones((H, W), bool))
    assert m_anti["tangent_err_med_deg"] == 0.0

    ang = math.radians(30.0)
    pred_30 = np.zeros((H, W, 2), np.float32); pred_30[..., 0] = math.cos(ang); pred_30[..., 1] = math.sin(ang)
    m_30 = compute_unsigned_tangent_error_deg(pred_30, gt, np.ones((H, W), bool))
    assert abs(m_30["tangent_err_med_deg"] - 30.0) < 0.05


def test_reference_consistency_detects_corrupted_view() -> None:
    """An inconsistent/contradictory view with shifted camera or fake hair gets flagged & downweighted."""
    W, H = 128, 128
    # Synthetic unit sphere head of radius 0.10m centered at (0, 0, 1.5)
    hc = np.array([0.0, 0.0, 1.5], dtype=np.float64)
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(2000, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    head_verts = hc[None, :] + 0.10 * pts
    hair_pts = hc[None, :] + 0.12 * pts[pts[:, 2] > 0.0]  # upper hemisphere hair cap

    K = np.array([[200.0, 0.0, 64.0], [0.0, 200.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    views = []
    for name, yaw_d in (("front", 0.0), ("right", -90.0), ("back", 180.0), ("corrupt_left", 90.0)):
        az = math.radians(yaw_d)
        c_pos = hc + 0.70 * np.array([math.sin(az), -math.cos(az), 0.0])
        fwd = hc - c_pos; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        t = -R @ c_pos

        hm = np.zeros((H, W), np.float32)
        sm = np.zeros((H, W), np.float32)
        if name == "corrupt_left":
            # Corrupt camera & impossible hair patch in bottom-right corner far off the head!
            hm[100:124, 100:124] = 1.0
            t = t + np.array([0.30, 0.0, 0.0])
        else:
            uh, vh, _ = project_opencv_exact(hair_pts, K, R, t)
            for u, v in zip(uh, vh):
                if 0 <= int(u) < W and 0 <= int(v) < H:
                    hm[int(v), int(u)] = 1.0
            hm = np.clip(hm, 0.0, 1.0)
            import cv2
            hm = cv2.dilate(hm, np.ones((7, 7), np.uint8))
            ub, vb, _ = project_opencv_exact(head_verts, K, R, t)
            for u, v in zip(ub, vb):
                if 0 <= int(u) < W and 0 <= int(v) < H:
                    sm[int(v), int(u)] = 1.0
            sm = cv2.dilate(sm, np.ones((5, 5), np.uint8))
            sm = np.where(hm > 0.5, 0.0, sm)

        views.append({"name": name, "K": K, "R": R, "t": t, "width": W, "height": H, "hair_mask": hm, "skin_mask": sm})

    rep = validate_reference_consistency(views, head_verts, grid_res=40)
    assert rep["per_view"]["front"]["status"] == "VALID"
    assert rep["per_view"]["corrupt_left"]["status"] == "REJECTED"
    assert rep["per_view"]["corrupt_left"]["view_weight"] == 0.0


def test_split_manifest_zero_leakage_and_hash() -> None:
    good = {
        "splits": {
            "dev_identities": ["vela_marr", "rex_thorbo"],
            "sealed_identities": ["synth_sealed_01", "synth_sealed_02"],
            "synthetic_train_families": ["straight_bob", "spiky_short"],
            "synthetic_val_families": ["wavy_layered"],
            "synthetic_sealed_families": ["coily_afro", "asym_undercut"],
        },
        "cases": {
            "vela_4v": {
                "train_views": ["03-01", "03-02", "03-03", "03-05"],
                "dev_val_views": ["03-04"],
                "sealed_views": [],
            }
        },
    }
    good["manifest_sha256"] = compute_manifest_sha256(good)
    assert validate_split_manifest(good)["valid"] is True

    # Inject view leakage & verify rejection
    bad = dict(good)
    bad["cases"] = {"vela_4v": {"train_views": ["03-01", "03-04"], "dev_val_views": ["03-04"], "sealed_views": []}}
    res_bad = validate_split_manifest(bad)
    assert res_bad["valid"] is False
    assert any("View leakage" in e for e in res_bad["errors"])


def test_scale_crop_resize_and_uv_origin_invariants() -> None:
    """Verify meters<->cm scale invariance, crop/resize intrinsics, and canonical scalp UV origin."""
    K = np.array([[1200.0, 0.0, 512.0], [0.0, 1200.0, 512.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = np.eye(3, dtype=np.float64)
    t_m = np.array([0.02, -0.03, 1.25], dtype=np.float64)
    pts_m = np.array([[0.05, 0.04, 0.10], [-0.08, 0.01, -0.05], [0.0, 0.0, 0.0]], dtype=np.float64)

    # 1. Scale invariance: multiplying world points & camera translation by 100 (m -> cm) keeps (u, v) identical!
    u_m, v_m, z_m = project_opencv_exact(pts_m, K, R, t_m)
    u_cm, v_cm, z_cm = project_opencv_exact(pts_m * 100.0, K, R, t_m * 100.0)
    assert np.allclose(u_m, u_cm, atol=1e-10)
    assert np.allclose(v_m, v_cm, atol=1e-10)
    assert np.allclose(z_cm, z_m * 100.0, atol=1e-10)

    # 2. Exact crop & resize intrinsics
    crop_x0, crop_y0, crop_w, crop_h = 128.0, 64.0, 512.0, 512.0
    out_w, out_h = 256, 256
    K_cr = crop_and_resize_intrinsics(K, crop_x0=crop_x0, crop_y0=crop_y0, crop_w=crop_w, crop_h=crop_h, out_w=out_w, out_h=out_h, pixel_center_convention="corner")
    u_cr, v_cr, _ = project_opencv_exact(pts_m, K_cr, R, t_m)
    assert np.allclose(u_cr, (u_m - crop_x0) * (out_w / crop_w), atol=1e-10)
    assert np.allclose(v_cr, (v_m - crop_y0) * (out_h / crop_h), atol=1e-10)

    # 3. Canonical scalp UV origin & quadrant orientation (+Z crown=(0.5,0.5), -Y front -> v<0.5, +Y nape -> v>0.5, +X left -> u>0.5)
    hc = np.array([0.0, 0.0, 1.60], dtype=np.float32)
    probes = np.array([
        hc + [0.0, 0.0, 0.10],   # crown zenith
        hc + [0.0, -0.10, 0.02], # front hairline (-Y)
        hc + [0.0, 0.10, 0.02],  # occipital nape (+Y)
        hc + [0.09, 0.0, 0.02],  # character left (+X)
        hc + [-0.09, 0.0, 0.02], # character right (-X)
    ], dtype=np.float32)
    uv = cranial_points_to_canonical_uv(probes, hc)
    assert np.allclose(uv[0], [0.5, 0.5], atol=1e-5)
    assert uv[1, 1] < 0.35 and abs(uv[1, 0] - 0.5) < 1e-4
    assert uv[2, 1] > 0.65 and abs(uv[2, 0] - 0.5) < 1e-4
    assert uv[3, 0] > 0.65 and abs(uv[3, 1] - 0.5) < 1e-4
    assert uv[4, 0] < 0.35 and abs(uv[4, 1] - 0.5) < 1e-4


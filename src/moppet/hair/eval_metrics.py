"""Goal 01 — Standardized Clean-Room Hair Evaluation, Colorimetry (CIEDE2000), Visibility Labels & Consistency Audits (MIT).

Implements locked-down mathematical definitions for Moppet Hair Fidelity Roadmap:
  1. Color transforms: Exact IEC 61966-2-1 sRGB <-> Linear RGB, Linear sRGB -> CIE XYZ (D65),
     CIE XYZ -> CIE L*a*b*, and exact Sharma-Wu-Dalal (2005) CIEDE2000 (verified to 1e-4 against
     published reference pairs).
  2. Geometry & camera projection fixtures: OpenCV <-> Blender pinhole & pixel-center reconciliation,
     alpha compositing associativity & premultiplied over math.
  3. Depth-aware visible labels: separates scalp hair, facial hair (beard), visible non-hair skin,
     and visible ear pinna so hair legitimately draping in front of ears is never penalized as false
     skin/ear bleed.
  4. Full view metrics + alpha threshold sensitivity curve + boundary F-score + signed silhouette
     distance + unsigned tangent angular error + synthetic visible depth error + eroded common-hair
     CIEDE2000 (mean/median/P90) + PSNR/SSIM/MS-Grad perceptual similarity + raw numerator/denominator
     counts guaranteeing exact reconciliation between per-view and weighted aggregate bleed.
  5. Reference view consistency validator (head projection, landmark reprojection, segmentation
     confidence, multi-view hair silhouette consistency -> uncertainty masks & view downweighting).
  6. Split & manifest leakage verifier (SHA-256 hashing + zero overlap across train/dev_val/sealed).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from scipy import ndimage as ndi

ALPHA_SENSITIVITY_THRESHOLDS: tuple[float, ...] = (0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80)
PRIMARY_ALPHA_THRESHOLD: float = 0.35
PRIMARY_MASK_THRESHOLD: float = 0.50


# ---------------------------------------------------------------------------
# 1. Exact Color Management: IEC 61966-2-1 sRGB <-> Linear -> XYZ (D65) -> Lab -> CIEDE2000
# ---------------------------------------------------------------------------

def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB [0, 1] -> linear RGB [0, 1] (float64)."""
    x = np.clip(np.asarray(srgb, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Exact linear RGB [0, 1] -> IEC 61966-2-1 sRGB [0, 1] (float64)."""
    x = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)


# IEC 61966-2-1 sRGB linear -> CIE XYZ (D65 2-degree observer)
_M_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
_D65_WHITE_XYZ = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)


def linear_rgb_to_lab(rgb_lin: np.ndarray) -> np.ndarray:
    """Convert linear sRGB `(..., 3)` in `[0, 1]` to CIE L*a*b* (D65) in float64."""
    rgb = np.asarray(rgb_lin, dtype=np.float64)
    xyz = np.einsum("...j,ij->...i", rgb, _M_SRGB_TO_XYZ)
    xyz_n = xyz / _D65_WHITE_XYZ
    eps = 216.0 / 24389.0       # (6/29)^3 = 0.008856451679...
    kappa = 24389.0 / 27.0      # (29/3)^3 = 903.296296...
    f = np.where(xyz_n > eps, np.cbrt(np.maximum(xyz_n, 0.0)), (kappa * xyz_n + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def srgb_u8_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB `(..., 3)` to exact float64 CIE L*a*b* (D65)."""
    return linear_rgb_to_lab(srgb_to_linear(np.asarray(rgb_u8, dtype=np.float64) / 255.0))


def ciede2000(
    lab1: np.ndarray,
    lab2: np.ndarray,
    *,
    kL: float = 1.0,
    kC: float = 1.0,
    kH: float = 1.0,
) -> np.ndarray:
    """Exact vectorized Sharma-Wu-Dalal (2005) CIEDE2000 color difference between `(..., 3)` Lab arrays."""
    l1 = np.asarray(lab1, dtype=np.float64)
    l2 = np.asarray(lab2, dtype=np.float64)
    L1, a1, b1 = l1[..., 0], l1[..., 1], l1[..., 2]
    L2, a2, b2 = l2[..., 0], l2[..., 1], l2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = np.power(C_bar, 7.0)
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7)))

    a1_p = (1.0 + G) * a1
    a2_p = (1.0 + G) * a2
    C1_p = np.hypot(a1_p, b1)
    C2_p = np.hypot(a2_p, b2)

    h1_p = np.degrees(np.arctan2(b1, a1_p)) % 360.0
    h2_p = np.degrees(np.arctan2(b2, a2_p)) % 360.0
    h1_p = np.where((C1_p == 0.0), 0.0, h1_p)
    h2_p = np.where((C2_p == 0.0), 0.0, h2_p)

    dL_p = L2 - L1
    dC_p = C2_p - C1_p

    c_prod_zero = (C1_p * C2_p) == 0.0
    dh_raw = h2_p - h1_p
    dh_p = np.where(
        c_prod_zero,
        0.0,
        np.where(
            np.abs(dh_raw) <= 180.0,
            dh_raw,
            np.where(dh_raw > 180.0, dh_raw - 360.0, dh_raw + 360.0),
        ),
    )
    dH_p = 2.0 * np.sqrt(np.maximum(C1_p * C2_p, 0.0)) * np.sin(np.radians(0.5 * dh_p))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1_p + C2_p)

    h_sum = h1_p + h2_p
    h_diff = np.abs(h1_p - h2_p)
    h_bar_p = np.where(
        c_prod_zero,
        h_sum,
        np.where(
            h_diff <= 180.0,
            0.5 * h_sum,
            np.where(h_sum < 360.0, 0.5 * (h_sum + 360.0), 0.5 * (h_sum - 360.0)),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = np.power(C_bar_p, 7.0)
    R_C = 2.0 * np.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))

    L50_sq = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L50_sq) / np.sqrt(20.0 + L50_sq)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -np.sin(np.radians(2.0 * d_theta)) * R_C

    tL = dL_p / (kL * S_L)
    tC = dC_p / (kC * S_C)
    tH = dH_p / (kH * S_H)
    val = tL * tL + tC * tC + tH * tH + R_T * tC * tH
    return np.sqrt(np.maximum(val, 0.0))


# ---------------------------------------------------------------------------
# 2. Analytic Camera Projection & Pixel-Center Utilities
# ---------------------------------------------------------------------------

def project_opencv_exact(
    pts_world: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project `(N, 3)` world points via OpenCV `p_cam = R @ p_w + t`, returning `(u, v, z)`."""
    p = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    Km = np.asarray(K, dtype=np.float64)
    Rm = np.asarray(R, dtype=np.float64)
    tv = np.asarray(t, dtype=np.float64).reshape(3)
    pc = p @ Rm.T + tv[None, :]
    z = pc[:, 2]
    z_safe = np.where(np.abs(z) < 1e-12, 1e-12, z)
    u = Km[0, 0] * (pc[:, 0] / z_safe) + Km[0, 2]
    v = Km[1, 1] * (pc[:, 1] / z_safe) + Km[1, 2]
    return u, v, z


def opencv_to_blender_camera_params(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    width: int,
    height: int,
    *,
    pixel_center_convention: str = "corner",
    sensor_width_mm: float = 36.0,
) -> dict[str, Any]:
    """Convert OpenCV `(K, R, t)` to exact Blender camera matrix_world, lens, shift_x, shift_y.

    Pixel center conventions:
      - `"corner"`: `(0, 0)` is top-left corner of pixel `(0, 0)`; pixel `(px, py)` center is `(px + 0.5, py + 0.5)`.
        Matches Blender Cycles native projection (`shift_x = (W*0.5 - cx)/W`, `shift_y = (cy - H*0.5)/W`).
      - `"center"`: `(0, 0)` is center of pixel `(0, 0)` (OpenCV `cv2.projectPoints` / CUDA `pix_x = px`).
        In Blender's corner-origin sensor space, OpenCV center `cx` sits at `cx + 0.5`, so
        `shift_x = (W*0.5 - (cx + 0.5))/W`, `shift_y = ((cy + 0.5) - H*0.5)/W`.
    """
    Km = np.asarray(K, dtype=np.float64)
    Rm = np.asarray(R, dtype=np.float64)
    tv = np.asarray(t, dtype=np.float64).reshape(3)
    iw, ih = float(width), float(height)

    R_cv_c2w = Rm.T
    t_c2w = -R_cv_c2w @ tv
    R_bl_c2w = R_cv_c2w @ np.diag([1.0, -1.0, -1.0])
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = R_bl_c2w
    mat[:3, 3] = t_c2w

    off = 0.5 if pixel_center_convention == "center" else 0.0
    cx = float(Km[0, 2]) + off
    cy = float(Km[1, 2]) + off
    lens = float(Km[0, 0] * sensor_width_mm / iw)
    shift_x = float((iw * 0.5 - cx) / iw)
    shift_y = float((cy - ih * 0.5) / iw)
    return {
        "matrix_world": mat,
        "lens_mm": lens,
        "sensor_width_mm": float(sensor_width_mm),
        "shift_x": shift_x,
        "shift_y": shift_y,
        "pixel_center_convention": pixel_center_convention,
    }


def project_via_blender_camera(
    pts_world: np.ndarray,
    bl_params: Mapping[str, Any],
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic forward projection replicating Blender Cycles camera ray generation.

    Returns pixel-index coordinates `(px, py, z_cam)` where pixel `(px, py)` center has coordinates
    `(px, py)` matching image array indexing `[py, px]`.
    """
    p = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    mat = np.asarray(bl_params["matrix_world"], dtype=np.float64)
    R_bl_c2w = mat[:3, :3]
    t_c2w = mat[:3, 3]
    p_bl = (p - t_c2w[None, :]) @ R_bl_c2w  # Blender cam space: +X right, +Y up, -Z forward
    z = -p_bl[:, 2]
    z_safe = np.where(np.abs(z) < 1e-12, 1e-12, z)

    sw = float(bl_params["sensor_width_mm"])
    lens = float(bl_params["lens_mm"])
    sx = float(bl_params["shift_x"])
    sy = float(bl_params["shift_y"])
    iw, ih = float(width), float(height)

    # Normalized sensor coords relative to horizontal sensor width
    x_ndc = (p_bl[:, 0] / z_safe) * (lens / sw) - sx
    y_ndc = (p_bl[:, 1] / z_safe) * (lens / sw) - sy
    # Image corner coords in [0, W] x [0, H]
    u_corner = (x_ndc + 0.5) * iw
    v_corner = (0.5 * ih) - (y_ndc * iw)
    # Pixel center index coordinates
    px = u_corner - 0.5
    py = v_corner - 0.5
    return px, py, z


def crop_and_resize_intrinsics(
    K: np.ndarray,
    *,
    crop_x0: float = 0.0,
    crop_y0: float = 0.0,
    crop_w: float,
    crop_h: float,
    out_w: int,
    out_h: int,
    pixel_center_convention: str = "corner",
) -> np.ndarray:
    """Transform camera intrinsics `K` under an exact sub-image crop `[x0, x0+crop_w) x [y0, y0+crop_h)` + resize."""
    Km = np.asarray(K, dtype=np.float64).copy()
    sx = float(out_w) / float(crop_w)
    sy = float(out_h) / float(crop_h)
    off = 0.5 if pixel_center_convention == "center" else 0.0
    Km[0, 0] *= sx
    Km[1, 1] *= sy
    Km[0, 2] = (Km[0, 2] + off - float(crop_x0)) * sx - off
    Km[1, 2] = (Km[1, 2] + off - float(crop_y0)) * sy - off
    return Km


def alpha_composite_front_to_back(
    colors: np.ndarray,
    alphas: np.ndarray,
    bg_color: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Exact analytic front-to-back volumetric alpha compositing reference for unit tests."""
    cols = np.asarray(colors, dtype=np.float64).reshape(-1, 3)
    alps = np.clip(np.asarray(alphas, dtype=np.float64).reshape(-1), 0.0, 1.0)
    bg = np.asarray(bg_color, dtype=np.float64).reshape(3)
    T = 1.0
    C = np.zeros(3, dtype=np.float64)
    for c, a in zip(cols, alps):
        C += (a * T) * c
        T *= (1.0 - a)
    return C + T * bg, 1.0 - T


# ---------------------------------------------------------------------------
# 3. Depth-Aware Visible Skin & Ear Pinna Labels
# ---------------------------------------------------------------------------

def compute_depth_aware_visible_labels(
    gt_hair_mask: np.ndarray,
    gt_skin_mask: np.ndarray,
    bare_depth: np.ndarray | None,
    *,
    gt_beard_mask: np.ndarray | None = None,
    ear_pinna_mask_2d: np.ndarray | None = None,
    hair_depth_gt: np.ndarray | None = None,
    bg_depth_thresh_m: float = 8.5,
    mask_thresh: float = PRIMARY_MASK_THRESHOLD,
) -> dict[str, np.ndarray]:
    """Build exact depth-aware non-hair visible skin & visible ear pinna boolean masks.

    Critical semantic rules:
      - Hair legitimately covering ears or cheeks in ground truth (`gt_hair_mask > mask_thresh`,
        or `hair_depth_gt < bare_depth` on synthetic ground truth) is EXCLUDED from visible non-hair
        skin and visible ear contamination denominators!
      - Beard region (if provided) is cleanly separated from scalp hair and bare skin.
    """
    hm = np.asarray(gt_hair_mask, dtype=np.float32) > mask_thresh
    sm = np.asarray(gt_skin_mask, dtype=np.float32) > mask_thresh
    H, W = hm.shape[:2]

    if gt_beard_mask is not None:
        bm = np.asarray(gt_beard_mask, dtype=np.float32) > mask_thresh
    else:
        bm = np.zeros((H, W), dtype=bool)

    if bare_depth is not None:
        bd = np.asarray(bare_depth, dtype=np.float32)
        if bd.shape[:2] != (H, W):
            bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
        bare_fg = np.isfinite(bd) & (bd > 0.02) & (bd < float(bg_depth_thresh_m))
    else:
        bd = None
        bare_fg = sm.copy()

    # Depth-aware occlusion check when synthetic GT hair depth is available
    hair_in_front = hm.copy()
    if hair_depth_gt is not None and bd is not None:
        hd = np.asarray(hair_depth_gt, dtype=np.float32)
        if hd.shape[:2] != (H, W):
            hd = cv2.resize(hd, (W, H), interpolation=cv2.INTER_NEAREST)
        hair_in_front = hm & (hd <= bd + 0.002)

    any_gt_hair = hair_in_front | bm
    vis_nonhair_skin = sm & (~any_gt_hair) & (bare_fg if bare_depth is not None else True)

    if ear_pinna_mask_2d is not None:
        em = np.asarray(ear_pinna_mask_2d, dtype=np.float32)
        if em.shape[:2] != (H, W):
            em = cv2.resize(em, (W, H), interpolation=cv2.INTER_NEAREST)
        ear_b = em > 0.5
        # Only count ear pixels that are actually visible (NOT covered by GT hair!)
        vis_ear_nonhair = ear_b & (~any_gt_hair) & (bare_fg if bare_depth is not None else True)
    else:
        vis_ear_nonhair = np.zeros((H, W), dtype=bool)

    return {
        "gt_hair": hm,
        "gt_beard": bm,
        "bare_fg": bare_fg,
        "vis_nonhair_skin": vis_nonhair_skin,
        "vis_ear_nonhair": vis_ear_nonhair,
    }


# ---------------------------------------------------------------------------
# 4. Per-View Standardized Evaluation & Exact Raw-Count Reconciliation
# ---------------------------------------------------------------------------

def _extract_boundary(mask_b: np.ndarray) -> np.ndarray:
    m = mask_b.astype(np.uint8)
    er = cv2.erode(m, np.ones((3, 3), np.uint8))
    return (m - er) > 0


def _compute_boundary_and_distance_metrics(pred_b: np.ndarray, gt_b: np.ndarray) -> dict[str, float]:
    cp = _extract_boundary(pred_b)
    cg = _extract_boundary(gt_b)
    if not cp.any() and not cg.any():
        return {
            "boundary_f1_2px": 1.0,
            "boundary_f1_4px": 1.0,
            "chamfer_px": 0.0,
            "signed_sil_dist_mean_px": 0.0,
            "signed_sil_dist_med_px": 0.0,
            "signed_sil_dist_p90_abs_px": 0.0,
        }
    if not cp.any() or not cg.any():
        return {
            "boundary_f1_2px": 0.0,
            "boundary_f1_4px": 0.0,
            "chamfer_px": float("inf"),
            "signed_sil_dist_mean_px": float("inf"),
            "signed_sil_dist_med_px": float("inf"),
            "signed_sil_dist_p90_abs_px": float("inf"),
        }

    dt_to_g = ndi.distance_transform_edt(~cg)
    dt_to_p = ndi.distance_transform_edt(~cp)
    d_p2g = dt_to_g[cp]
    d_g2p = dt_to_p[cg]
    chamfer = float(0.5 * (d_p2g.mean() + d_g2p.mean()))

    out: dict[str, float] = {"chamfer_px": round(chamfer, 3)}
    for tol in (2.0, 4.0):
        prec = float((d_p2g <= tol).mean())
        rec = float((d_g2p <= tol).mean())
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-8 else 0.0
        out[f"boundary_f1_{int(tol)}px"] = round(f1, 4)

    # Signed silhouette distance of predicted contour relative to GT silhouette (+ = outside GT, - = inside GT)
    dt_out = ndi.distance_transform_edt(~gt_b)
    dt_in = ndi.distance_transform_edt(gt_b)
    signed_field = dt_out - dt_in
    sd_p = signed_field[cp]
    out["signed_sil_dist_mean_px"] = round(float(sd_p.mean()), 3)
    out["signed_sil_dist_med_px"] = round(float(np.median(sd_p)), 3)
    out["signed_sil_dist_p90_abs_px"] = round(float(np.percentile(np.abs(sd_p), 90.0)), 3)

    # Metric Spec v2: hole-filled exterior silhouette outlines (eliminates interior strand-pinhole bias while
    # keeping open boundary features such as hair partings intact and reporting interior_hole_share explicitly).
    pred_filled = ndi.binary_fill_holes(pred_b)
    gt_filled = ndi.binary_fill_holes(gt_b)
    pf_area = max(int(pred_filled.sum()), 1)
    gf_area = max(int(gt_filled.sum()), 1)
    out["interior_hole_share_pred"] = round(float((pred_filled & (~pred_b)).sum()) / pf_area, 5)
    out["interior_hole_share_gt"] = round(float((gt_filled & (~gt_b)).sum()) / gf_area, 5)
    cp_v2 = _extract_boundary(pred_filled)
    cg_v2 = _extract_boundary(gt_filled)
    if cp_v2.any() and cg_v2.any():
        dt_to_g2 = ndi.distance_transform_edt(~cg_v2)
        dt_to_p2 = ndi.distance_transform_edt(~cp_v2)
        d_p2g2 = dt_to_g2[cp_v2]
        d_g2p2 = dt_to_p2[cg_v2]
        for tol in (2.0, 4.0):
            prec2 = float((d_p2g2 <= tol).mean())
            rec2 = float((d_g2p2 <= tol).mean())
            f1_2 = (2.0 * prec2 * rec2 / (prec2 + rec2)) if (prec2 + rec2) > 1e-8 else 0.0
            out[f"boundary_f1_{int(tol)}px_v2"] = round(f1_2, 4)
        sd_p2 = (ndi.distance_transform_edt(~gt_filled) - ndi.distance_transform_edt(gt_filled))[cp_v2]
        out["signed_sil_dist_mean_px_v2"] = round(float(sd_p2.mean()), 3)
        out["signed_sil_dist_med_px_v2"] = round(float(np.median(sd_p2)), 3)
    return out


def _compute_masked_ssim_and_grad(
    pred_rgb_u8: np.ndarray,
    ref_rgb_u8: np.ndarray,
    mask_b: np.ndarray,
) -> tuple[float, float]:
    """License-clean MIT masked SSIM + multi-scale Sobel gradient L1 perceptual error."""
    if int(mask_b.sum()) < 25:
        return 0.0, 1.0
    x = pred_rgb_u8.astype(np.float32) / 255.0
    y = ref_rgb_u8.astype(np.float32) / 255.0
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
    sig_x2 = np.maximum(cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x * mu_x, 0.0)
    sig_y2 = np.maximum(cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y * mu_y, 0.0)
    sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x2 + sig_y2 + c2)
    )
    ssim_val = float(ssim_map.mean(axis=-1)[mask_b].mean())

    # Multi-scale luminance gradient L1 (MIT clean-room structural/texture similarity)
    lx = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
    ly = 0.2126 * y[..., 0] + 0.7152 * y[..., 1] + 0.0722 * y[..., 2]
    m_f = mask_b.astype(np.float32)
    grad_errs = []
    for sc in (1, 2, 4):
        if sc > 1:
            nh, nw = max(8, lx.shape[0] // sc), max(8, lx.shape[1] // sc)
            lxs = cv2.resize(lx, (nw, nh), interpolation=cv2.INTER_AREA)
            lys = cv2.resize(ly, (nw, nh), interpolation=cv2.INTER_AREA)
            ms = cv2.resize(m_f, (nw, nh), interpolation=cv2.INTER_AREA) > 0.5
        else:
            lxs, lys, ms = lx, ly, mask_b
        if int(ms.sum()) < 16:
            continue
        gxp = cv2.Sobel(lxs, cv2.CV_32F, 1, 0, ksize=3) / 4.0
        gyp = cv2.Sobel(lxs, cv2.CV_32F, 0, 1, ksize=3) / 4.0
        gxr = cv2.Sobel(lys, cv2.CV_32F, 1, 0, ksize=3) / 4.0
        gyr = cv2.Sobel(lys, cv2.CV_32F, 0, 1, ksize=3) / 4.0
        grad_errs.append(float((np.abs(gxp - gxr) + np.abs(gyp - gyr))[ms].mean()))
    ms_grad = float(np.mean(grad_errs)) if grad_errs else 1.0
    return round(ssim_val, 4), round(ms_grad, 4)


def compute_unsigned_tangent_error_deg(
    pred_orient_xy: np.ndarray,
    gt_orient_xy: np.ndarray,
    valid_mask: np.ndarray,
    *,
    confidence_map: np.ndarray | None = None,
    min_conf: float = 0.25,
) -> dict[str, float]:
    """Compute unsigned angular error in `[0, 90]` degrees between 2D hair tangent fields."""
    po = np.asarray(pred_orient_xy, dtype=np.float64)
    go = np.asarray(gt_orient_xy, dtype=np.float64)
    m = np.asarray(valid_mask, dtype=bool)
    if confidence_map is not None:
        m = m & (np.asarray(confidence_map, dtype=np.float64) >= float(min_conf))
    if int(m.sum()) < 10:
        return {"tangent_err_med_deg": float("nan"), "tangent_err_p90_deg": float("nan"), "tangent_err_mean_deg": float("nan"), "tangent_valid_px": 0}
    pv = po[m]
    gv = go[m]
    pn = np.linalg.norm(pv, axis=-1, keepdims=True)
    gn = np.linalg.norm(gv, axis=-1, keepdims=True)
    ok = (pn[:, 0] > 1e-5) & (gn[:, 0] > 1e-5)
    if int(ok.sum()) < 10:
        return {"tangent_err_med_deg": float("nan"), "tangent_err_p90_deg": float("nan"), "tangent_err_mean_deg": float("nan"), "tangent_valid_px": 0}
    pv = pv[ok] / pn[ok]
    gv = gv[ok] / gn[ok]
    dots = np.clip(np.abs(np.sum(pv * gv, axis=-1)), 0.0, 1.0)
    ang_deg = np.degrees(np.arccos(dots))
    return {
        "tangent_err_med_deg": round(float(np.median(ang_deg)), 2),
        "tangent_err_p90_deg": round(float(np.percentile(ang_deg, 90.0)), 2),
        "tangent_err_mean_deg": round(float(np.mean(ang_deg)), 2),
        "tangent_valid_px": int(ok.sum()),
    }


def evaluate_hair_view(
    pred_rgb_u8: np.ndarray,
    ref_rgb_u8: np.ndarray,
    pred_alpha_f32: np.ndarray,
    gt_hair_mask: np.ndarray,
    gt_skin_mask: np.ndarray,
    gt_fg_mask: np.ndarray | None = None,
    bare_depth: np.ndarray | None = None,
    *,
    alpha_thresh: float = PRIMARY_ALPHA_THRESHOLD,
    mask_thresh: float = PRIMARY_MASK_THRESHOLD,
    pred_beard_alpha: np.ndarray | None = None,
    gt_beard_mask: np.ndarray | None = None,
    ear_pinna_mask_2d: np.ndarray | None = None,
    pred_depth_m: np.ndarray | None = None,
    gt_depth_m: np.ndarray | None = None,
    pred_orient_xy: np.ndarray | None = None,
    gt_orient_xy: np.ndarray | None = None,
    orient_conf: np.ndarray | None = None,
    uncertainty_mask: np.ndarray | None = None,
    color_erode_px: int = 3,
) -> dict[str, Any]:
    """Comprehensive, leak-free, raw-count-reconciled single-view hair evaluation."""
    H, W = gt_hair_mask.shape[:2]
    pr = cv2.resize(pred_rgb_u8, (W, H), interpolation=cv2.INTER_AREA) if pred_rgb_u8.shape[:2] != (H, W) else pred_rgb_u8
    rr = cv2.resize(ref_rgb_u8, (W, H), interpolation=cv2.INTER_AREA) if ref_rgb_u8.shape[:2] != (H, W) else ref_rgb_u8
    pa = cv2.resize(pred_alpha_f32.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) if pred_alpha_f32.shape[:2] != (H, W) else pred_alpha_f32.astype(np.float32)

    labels = compute_depth_aware_visible_labels(
        gt_hair_mask, gt_skin_mask, bare_depth,
        gt_beard_mask=gt_beard_mask, ear_pinna_mask_2d=ear_pinna_mask_2d,
        hair_depth_gt=gt_depth_m, mask_thresh=mask_thresh,
    )
    hb = labels["gt_hair"]
    vis_skin = labels["vis_nonhair_skin"]
    vis_ear = labels["vis_ear_nonhair"]
    bare_fg = labels["bare_fg"]

    pb = pa > float(alpha_thresh)
    fg_ref = ((cv2.resize(gt_fg_mask.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) > mask_thresh) | hb) if gt_fg_mask is not None else (bare_fg | hb)
    fg_pred = bare_fg | pb

    # Exact raw integer counts (guaranteed reconciliation with weighted aggregates)
    hair_tp = int((pb & hb).sum())
    hair_fp = int((pb & (~hb)).sum())
    hair_fn = int(((~pb) & hb).sum())
    hair_union = int((pb | hb).sum())
    hair_gt_px = int(hb.sum())
    hair_pred_px = int(pb.sum())

    fg_inter = int((fg_pred & fg_ref).sum())
    fg_union = int((fg_pred | fg_ref).sum())

    vis_skin_fp = int((pb & vis_skin).sum())
    vis_skin_den = int(vis_skin.sum())
    vis_ear_fp = int((pb & vis_ear).sum())
    vis_ear_den = int(vis_ear.sum())

    hair_iou = float(hair_tp) / float(max(hair_union, 1)) if hair_union > 0 else 1.0
    precision = float(hair_tp) / float(max(hair_pred_px, 1)) if hair_pred_px > 0 else (1.0 if hair_gt_px == 0 else 0.0)
    recall = float(hair_tp) / float(max(hair_gt_px, 1)) if hair_gt_px > 0 else 1.0
    fg_iou = float(fg_inter) / float(max(fg_union, 1)) if fg_union > 0 else 1.0
    skin_bleed_pct = (float(vis_skin_fp) / float(vis_skin_den) * 100.0) if vis_skin_den > 0 else 0.0
    ear_contam_pct = (float(vis_ear_fp) / float(vis_ear_den) * 100.0) if vis_ear_den > 0 else 0.0
    fp_outside_target_pct = (float(hair_fp) / float(max(hair_pred_px, 1)) * 100.0) if hair_pred_px > 0 else 0.0

    # Alpha threshold sensitivity curve
    alpha_curve: dict[str, float] = {}
    for thr in ALPHA_SENSITIVITY_THRESHOLDS:
        p_t = pa > thr
        u_t = int((p_t | hb).sum())
        alpha_curve[f"{thr:.2f}"] = round(float((p_t & hb).sum()) / float(max(u_t, 1)) if u_t > 0 else 1.0, 4)

    # Boundary & silhouette distance metrics
    bmetrics = _compute_boundary_and_distance_metrics(pb, hb)

    # Beard metrics (separated cleanly from scalp hair)
    beard_metrics: dict[str, Any] = {}
    if gt_beard_mask is not None and pred_beard_alpha is not None:
        pba = cv2.resize(pred_beard_alpha.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) if pred_beard_alpha.shape[:2] != (H, W) else pred_beard_alpha.astype(np.float32)
        pbb = pba > float(alpha_thresh)
        gbb = labels["gt_beard"]
        b_tp = int((pbb & gbb).sum())
        b_u = int((pbb | gbb).sum())
        beard_metrics = {
            "beard_iou": round(float(b_tp) / float(max(b_u, 1)) if b_u > 0 else 1.0, 4),
            "beard_tp": b_tp,
            "beard_union": b_u,
            "beard_gt_px": int(gbb.sum()),
        }

    # Exact CIEDE2000 on eroded common hair mask + legacy palette CIE76 traceability
    ov = pb & hb
    if color_erode_px > 0 and int(ov.sum()) > 64:
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * color_erode_px + 1, 2 * color_erode_px + 1))
        ov_ero = cv2.erode(ov.astype(np.uint8), k_er) > 0
        if int(ov_ero.sum()) < 32:
            ov_ero = ov
    else:
        ov_ero = ov

    lab_p = srgb_u8_to_lab(pr)
    lab_r = srgb_u8_to_lab(rr)
    if int(ov_ero.sum()) >= 16:
        de00_ero = ciede2000(lab_p[ov_ero], lab_r[ov_ero])
        de00_mean = float(np.mean(de00_ero))
        de00_med = float(np.median(de00_ero))
        de00_p90 = float(np.percentile(de00_ero, 90.0))
        de76_pal = float(np.linalg.norm(np.median(lab_p[ov], axis=0) - np.median(lab_r[ov], axis=0)))
        de76_pix_med = float(np.median(np.linalg.norm(lab_p[ov] - lab_r[ov], axis=-1)))
        mse_h = float(np.mean(((pr[ov_ero].astype(np.float64) - rr[ov_ero].astype(np.float64)) / 255.0) ** 2))
        psnr_hair = float(-10.0 * math.log10(max(mse_h, 1e-8)))
    else:
        de00_mean, de00_med, de00_p90 = 99.0, 99.0, 99.0
        de76_pal, de76_pix_med, psnr_hair = 99.0, 99.0, 0.0

    mse_full = float(np.mean(((pr.astype(np.float64) - rr.astype(np.float64)) / 255.0) ** 2))
    psnr_full = float(-10.0 * math.log10(max(mse_full, 1e-8)))

    ssim_common, ms_grad_common = _compute_masked_ssim_and_grad(pr, rr, ov)
    bnd_band = cv2.dilate(_extract_boundary(hb).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ssim_boundary, ms_grad_boundary = _compute_masked_ssim_and_grad(pr, rr, bnd_band)

    # Optional tangent & depth accuracy (synthetic / orientation-annotated views)
    tangent_metrics: dict[str, Any] = {}
    if pred_orient_xy is not None and gt_orient_xy is not None:
        tangent_metrics = compute_unsigned_tangent_error_deg(pred_orient_xy, gt_orient_xy, ov_ero, confidence_map=orient_conf)

    depth_metrics: dict[str, Any] = {}
    if pred_depth_m is not None and gt_depth_m is not None:
        pd = cv2.resize(pred_depth_m.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) if pred_depth_m.shape[:2] != (H, W) else pred_depth_m.astype(np.float32)
        gd = cv2.resize(gt_depth_m.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) if gt_depth_m.shape[:2] != (H, W) else gt_depth_m.astype(np.float32)
        dv = ov & np.isfinite(pd) & np.isfinite(gd) & (pd < 8.5) & (gd < 8.5) & (pd > 0.02) & (gd > 0.02)
        if int(dv.sum()) >= 16:
            err_mm = np.abs(pd[dv] - gd[dv]) * 1000.0
            depth_metrics = {
                "depth_err_med_mm": round(float(np.median(err_mm)), 3),
                "depth_err_p95_mm": round(float(np.percentile(err_mm, 95.0)), 3),
                "depth_err_mean_mm": round(float(np.mean(err_mm)), 3),
                "depth_valid_px": int(dv.sum()),
            }

    # Optional confidence-weighted metrics (1 - uncertainty_mask) reported alongside raw metrics
    conf_metrics: dict[str, Any] = {}
    if uncertainty_mask is not None:
        um = cv2.resize(uncertainty_mask.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA) if uncertainty_mask.shape[:2] != (H, W) else uncertainty_mask.astype(np.float32)
        cw = np.clip(1.0 - um, 0.0, 1.0)
        c_tp = float(cw[pb & hb].sum())
        c_u = float(cw[pb | hb].sum())
        c_sfp = float(cw[pb & vis_skin].sum())
        c_sden = float(cw[vis_skin].sum())
        conf_metrics = {
            "conf_weighted_hair_iou": round(c_tp / max(c_u, 1e-6) if c_u > 1e-6 else 1.0, 4),
            "conf_weighted_skin_bleed_pct": round(c_sfp / max(c_sden, 1e-6) * 100.0 if c_sden > 1e-6 else 0.0, 3),
            "mean_confidence": round(float(cw[pb | hb].mean()) if int((pb | hb).sum()) > 0 else 1.0, 4),
        }

    return {
        "hair_iou": round(hair_iou, 4),
        "fg_iou": round(fg_iou, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "skin_bleed_pct": round(skin_bleed_pct, 3),
        "ear_contamination_pct": round(ear_contam_pct, 3),
        "fp_outside_target_pct": round(fp_outside_target_pct, 3),
        "alpha_threshold_used": float(alpha_thresh),
        "alpha_sensitivity_curve": alpha_curve,
        **bmetrics,
        "delta_e_2000_mean": round(de00_mean, 3),
        "delta_e_2000_med": round(de00_med, 3),
        "delta_e_2000_p90": round(de00_p90, 3),
        "legacy_dE76_palette": round(de76_pal, 3),
        "legacy_dE76_pixel_med": round(de76_pix_med, 3),
        "psnr_common_hair": round(psnr_hair, 2),
        "psnr_full": round(psnr_full, 2),
        "ssim_common_hair": ssim_common,
        "ssim_boundary": ssim_boundary,
        "perceptual_ms_grad_common": ms_grad_common,
        "perceptual_ms_grad_boundary": ms_grad_boundary,
        "beard": beard_metrics,
        "tangent": tangent_metrics,
        "depth": depth_metrics,
        "confidence_weighted": conf_metrics,
        "raw_counts": {
            "hair_tp": hair_tp,
            "hair_fp": hair_fp,
            "hair_fn": hair_fn,
            "hair_union": hair_union,
            "hair_gt_px": hair_gt_px,
            "hair_pred_px": hair_pred_px,
            "fg_inter": fg_inter,
            "fg_union": fg_union,
            "vis_skin_fp": vis_skin_fp,
            "vis_skin_den": vis_skin_den,
            "vis_ear_fp": vis_ear_fp,
            "vis_ear_den": vis_ear_den,
            "eroded_common_px": int(ov_ero.sum()),
        },
    }


def aggregate_hair_metrics(
    per_view: Mapping[str, Mapping[str, Any]],
    view_names: Sequence[str] | None = None,
    *,
    view_weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Aggregate per-view metrics with BOTH unweighted mean/worst-view AND exact pixel-weighted totals."""
    names = list(view_names) if view_names is not None else list(per_view.keys())
    if not names:
        return {"n_views": 0}

    ious = [float(per_view[n]["hair_iou"]) for n in names]
    fg_ious = [float(per_view[n]["fg_iou"]) for n in names]
    sbs = [float(per_view[n]["skin_bleed_pct"]) for n in names]
    de00_meds = [float(per_view[n]["delta_e_2000_med"]) for n in names]
    de00_p90s = [float(per_view[n]["delta_e_2000_p90"]) for n in names]
    f1_2 = [float(per_view[n]["boundary_f1_2px"]) for n in names]

    # Exact pixel-weighted reconciliation directly from raw integer counts
    tot_tp = sum(int(per_view[n]["raw_counts"]["hair_tp"]) for n in names)
    tot_union = sum(int(per_view[n]["raw_counts"]["hair_union"]) for n in names)
    tot_sfp = sum(int(per_view[n]["raw_counts"]["vis_skin_fp"]) for n in names)
    tot_sden = sum(int(per_view[n]["raw_counts"]["vis_skin_den"]) for n in names)
    tot_efp = sum(int(per_view[n]["raw_counts"]["vis_ear_fp"]) for n in names)
    tot_eden = sum(int(per_view[n]["raw_counts"]["vis_ear_den"]) for n in names)

    worst_iou_idx = int(np.argmin(ious))
    worst_sb_idx = int(np.argmax(sbs))

    agg: dict[str, Any] = {
        "n_views": len(names),
        "view_names": names,
        "hair_iou_mean": round(float(np.mean(ious)), 4),
        "hair_iou_worst": round(float(ious[worst_iou_idx]), 4),
        "hair_iou_worst_view": names[worst_iou_idx],
        "hair_iou_pixel_weighted": round(float(tot_tp) / float(max(tot_union, 1)) if tot_union > 0 else 1.0, 4),
        "fg_iou_mean": round(float(np.mean(fg_ious)), 4),
        "skin_bleed_mean_pct": round(float(np.mean(sbs)), 3),
        "skin_bleed_worst_pct": round(float(sbs[worst_sb_idx]), 3),
        "skin_bleed_worst_view": names[worst_sb_idx],
        "skin_bleed_pixel_weighted_pct": round(float(tot_sfp) / float(tot_sden) * 100.0 if tot_sden > 0 else 0.0, 3),
        "ear_contamination_pixel_weighted_pct": round(float(tot_efp) / float(tot_eden) * 100.0 if tot_eden > 0 else 0.0, 3),
        "boundary_f1_2px_mean": round(float(np.mean(f1_2)), 4),
        "delta_e_2000_med_mean": round(float(np.mean(de00_meds)), 3),
        "delta_e_2000_p90_mean": round(float(np.mean(de00_p90s)), 3),
        "raw_totals": {
            "hair_tp": tot_tp,
            "hair_union": tot_union,
            "vis_skin_fp": tot_sfp,
            "vis_skin_den": tot_sden,
            "vis_ear_fp": tot_efp,
            "vis_ear_den": tot_eden,
        },
    }

    if view_weights is not None:
        ws = np.array([max(0.0, float(view_weights.get(n, 1.0))) for n in names], dtype=np.float64)
        wsum = float(ws.sum())
        if wsum > 1e-8:
            agg["confidence_weighted_hair_iou_mean"] = round(float(np.sum(ws * np.array(ious)) / wsum), 4)
            agg["confidence_weighted_skin_bleed_mean_pct"] = round(float(np.sum(ws * np.array(sbs)) / wsum), 3)
    return agg


# ---------------------------------------------------------------------------
# 5. Multi-View Reference Consistency & Uncertainty Mask Validator
# ---------------------------------------------------------------------------

def validate_reference_consistency(
    views: Sequence[Mapping[str, Any]],
    head_verts_world: np.ndarray,
    *,
    grid_res: int = 64,
    bbox_pad_m: float = 0.18,
    min_head_containment: float = 0.80,
    min_hull_support: float = 0.55,
    max_landmark_reproj_px: float = 12.0,
) -> dict[str, Any]:
    """Validate multi-view calibration, landmark reprojection, and cross-view hair silhouette consistency.

    Each element of `views` is a dict with:
      - `name`, `K`, `R`, `t`, `width`, `height`
      - `hair_mask` (H,W float in [0,1]), `skin_mask` (H,W float in [0,1]), `fg_mask` (optional)
      - `bare_depth` (optional H,W float32)
      - `landmarks_2d` (optional (L,2) observed 2D landmarks) & `landmarks_3d` (optional (L,3) 3D anchors)

    Returns per-view status (`VALID | DOWNWEIGHTED | REJECTED`), `view_weight` in `[0, 1]`,
    and per-pixel `uncertainty_mask` `(H, W)` in `[0, 1]` marking boundary/unsupported/contradictory regions.
    """
    hv = np.asarray(head_verts_world, dtype=np.float64)
    # Focus voxel grid strictly on the cranial/neck region (top 38 cm of mesh) so full-body meshes don't coarsen voxels!
    z_top = float(hv[:, 2].max())
    hv_head = hv[hv[:, 2] >= z_top - 0.38]
    if len(hv_head) < 50:
        hv_head = hv
    bmin = hv_head.min(axis=0) - float(bbox_pad_m)
    bmax = hv_head.max(axis=0) + float(bbox_pad_m)
    xs = np.linspace(bmin[0], bmax[0], grid_res)
    ys = np.linspace(bmin[1], bmax[1], grid_res)
    zs = np.linspace(bmin[2], bmax[2], grid_res)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts_grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    n_views = len(views)
    # Build leave-one-out multi-view hair visual hull support so we detect single-view hairstyle contradictions!
    in_hair_per_view = np.zeros((n_views, len(pts_grid)), dtype=bool)
    in_frame_per_view = np.zeros((n_views, len(pts_grid)), dtype=bool)
    for vi, vw in enumerate(views):
        H, W = int(vw["height"]), int(vw["width"])
        hm = cv2.resize(np.asarray(vw["hair_mask"], np.float32), (W, H), interpolation=cv2.INTER_AREA)
        hm_dil = cv2.dilate((hm > 0.35).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        u, pv, zc = project_opencv_exact(pts_grid, vw["K"], vw["R"], vw["t"])
        inb = (zc > 0.05) & (u >= 0) & (u < W - 1) & (pv >= 0) & (pv < H - 1)
        in_frame_per_view[vi] = inb
        idx = np.nonzero(inb)[0]
        if len(idx):
            ui = np.clip(np.rint(u[idx]).astype(np.int32), 0, W - 1)
            v_i = np.clip(np.rint(pv[idx]).astype(np.int32), 0, H - 1)
            in_hair_per_view[vi, idx] = hm_dil[v_i, ui]

    per_view_report: dict[str, Any] = {}
    uncertainty_masks: dict[str, np.ndarray] = {}

    for vi, vw in enumerate(views):
        name = str(vw["name"])
        H, W = int(vw["height"]), int(vw["width"])
        hm = cv2.resize(np.asarray(vw["hair_mask"], np.float32), (W, H), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(np.asarray(vw["skin_mask"], np.float32), (W, H), interpolation=cv2.INTER_AREA)
        fg = cv2.resize(np.asarray(vw["fg_mask"], np.float32), (W, H), interpolation=cv2.INTER_AREA) if vw.get("fg_mask") is not None else np.maximum(hm, sm)
        fg_b = (fg > 0.40) | (hm > 0.40) | (sm > 0.40)

        # 1. Head mesh projection containment inside observed foreground (cranial vertices only!)
        uh, vh, zh = project_opencv_exact(hv_head[:: max(1, len(hv_head) // 4000)], vw["K"], vw["R"], vw["t"])
        inb_h = (zh > 0.05) & (uh >= 0) & (uh < W - 1) & (vh >= 0) & (vh < H - 1)
        if np.any(inb_h):
            ui = np.clip(np.rint(uh[inb_h]).astype(np.int32), 0, W - 1)
            v_i = np.clip(np.rint(vh[inb_h]).astype(np.int32), 0, H - 1)
            fg_dil = cv2.dilate(fg_b.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            head_containment = float(fg_dil[v_i, ui].mean())
        else:
            head_containment = 0.0

        # 2. Optional 3D->2D landmark reprojection consistency
        lm_err_px = None
        if vw.get("landmarks_2d") is not None and vw.get("landmarks_3d") is not None:
            l2 = np.asarray(vw["landmarks_2d"], dtype=np.float64)
            l3 = np.asarray(vw["landmarks_3d"], dtype=np.float64)
            ul, vl, zl = project_opencv_exact(l3, vw["K"], vw["R"], vw["t"])
            ok_l = zl > 0.05
            if np.any(ok_l):
                lm_err_px = float(np.median(np.hypot(ul[ok_l] - l2[ok_l, 0], vl[ok_l] - l2[ok_l, 1])))

        # 3. Leave-one-out multi-view hair silhouette support (detects conflicting/impossible hairstyle views)
        hm_b = hm > 0.50
        if n_views >= 2 and int(hm_b.sum()) > 50:
            other_idx = [j for j in range(n_views) if j != vi]
            other_in_frame = in_frame_per_view[other_idx].sum(axis=0)
            other_in_hair = in_hair_per_view[other_idx].sum(axis=0)
            # Voxels supported by >= 1 other view (or >= 2 when 4+ views exist)
            req_other = 2 if len(other_idx) >= 3 else 1
            supported_vox = (other_in_hair >= np.minimum(req_other, np.maximum(1, other_in_frame))) & (other_in_hair >= 1)
            pts_sup = pts_grid[supported_vox]
            # Project supported voxels onto a matching-resolution grid (192px) to eliminate discrete point-splat striping
            proj_s = 192
            sx_p = float(proj_s) / float(W)
            sy_p = float(proj_s) / float(H)
            sup_small = np.zeros((proj_s, proj_s), dtype=np.uint8)
            if len(pts_sup) > 0:
                us, vs, zs_ = project_opencv_exact(pts_sup, vw["K"], vw["R"], vw["t"])
                ok_s = (zs_ > 0.05) & (us >= 0) & (us < W - 1) & (vs >= 0) & (vs < H - 1)
                if np.any(ok_s):
                    ui_s = np.clip(np.rint(us[ok_s] * sx_p).astype(np.int32), 0, proj_s - 1)
                    vi_s = np.clip(np.rint(vs[ok_s] * sy_p).astype(np.int32), 0, proj_s - 1)
                    sup_small[vi_s, ui_s] = 1
                    k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                    sup_small = cv2.morphologyEx(sup_small, cv2.MORPH_CLOSE, k_cl)
                    sup_small = cv2.dilate(sup_small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            sup_proj = cv2.resize(sup_small, (W, H), interpolation=cv2.INTER_NEAREST)
            hull_support = float((hm_b & (sup_proj > 0)).sum()) / float(hm_b.sum())
            unsupported_mask = (hm_b & (sup_proj == 0)).astype(np.float32)
        else:
            hull_support = 1.0
            unsupported_mask = np.zeros((H, W), dtype=np.float32)

        # 4. Segmentation confidence (fraction of hair mask that is crisp vs ambiguous soft alpha [0.15..0.85])
        soft_band = (hm > 0.15) & (hm < 0.85)
        seg_conf = 1.0 - float(soft_band.sum()) / float(max(int((hm > 0.15).sum()), 1))

        # Per-pixel uncertainty in [0, 1]: soft boundary + unsupported hair silhouette + overlap conflict (hair & skin)
        overlap_conflict = np.minimum(hm, sm)
        unc = np.clip(0.55 * unsupported_mask + 0.45 * (1.0 - np.abs(2.0 * hm - 1.0)) * (hm > 0.05) + 0.70 * overlap_conflict, 0.0, 1.0).astype(np.float32)
        uncertainty_masks[name] = unc

        # View status & smooth confidence weight
        reasons: list[str] = []
        w = 1.0
        if head_containment < min_head_containment:
            reasons.append(f"low_head_containment({head_containment:.3f}<{min_head_containment})")
            w *= max(0.0, head_containment / min_head_containment) ** 2
        if hull_support < min_hull_support:
            reasons.append(f"low_multiview_hair_support({hull_support:.3f}<{min_hull_support})")
            w *= max(0.0, hull_support / min_hull_support) ** 2
        if lm_err_px is not None and lm_err_px > max_landmark_reproj_px:
            reasons.append(f"high_landmark_reproj({lm_err_px:.2f}px>{max_landmark_reproj_px}px)")
            w *= max(0.0, max_landmark_reproj_px / lm_err_px) ** 2

        if w < 0.25 or head_containment < 0.55 or (lm_err_px is not None and lm_err_px > 2.5 * max_landmark_reproj_px):
            status = "REJECTED"
            w = 0.0
        elif reasons:
            status = "DOWNWEIGHTED"
        else:
            status = "VALID"

        per_view_report[name] = {
            "status": status,
            "view_weight": round(float(w), 4),
            "head_containment": round(head_containment, 4),
            "multiview_hair_support": round(hull_support, 4),
            "seg_confidence": round(seg_conf, 4),
            "landmark_reproj_med_px": round(lm_err_px, 2) if lm_err_px is not None else None,
            "mean_hair_uncertainty": round(float(unc[hm_b].mean()) if int(hm_b.sum()) > 0 else 0.0, 4),
            "reasons": reasons,
        }

    return {
        "n_views": n_views,
        "valid_views": [k for k, v in per_view_report.items() if v["status"] == "VALID"],
        "downweighted_views": [k for k, v in per_view_report.items() if v["status"] == "DOWNWEIGHTED"],
        "rejected_views": [k for k, v in per_view_report.items() if v["status"] == "REJECTED"],
        "per_view": per_view_report,
        "uncertainty_masks": uncertainty_masks,
    }


# ---------------------------------------------------------------------------
# 6. Fixed Splits & Sealed Manifest Leakage Verification
# ---------------------------------------------------------------------------

def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    """Canonical SHA-256 hash of a split/benchmark manifest (ignoring any existing `manifest_sha256` field)."""
    clean = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    payload = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_split_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Assert zero identity, synthetic-family, or view leakage across train / dev_val / sealed_final splits."""
    errors: list[str] = []
    splits = manifest.get("splits", {})
    train_ids = set(splits.get("dev_identities", []))
    sealed_ids = set(splits.get("sealed_identities", []))
    id_overlap = train_ids & sealed_ids
    if id_overlap:
        errors.append(f"Identity leakage between dev and sealed splits: {sorted(id_overlap)}")

    train_fams = set(splits.get("synthetic_train_families", []))
    val_fams = set(splits.get("synthetic_val_families", []))
    sealed_fams = set(splits.get("synthetic_sealed_families", []))
    for a_name, a, b_name, b in (
        ("synthetic_train_families", train_fams, "synthetic_val_families", val_fams),
        ("synthetic_train_families", train_fams, "synthetic_sealed_families", sealed_fams),
        ("synthetic_val_families", val_fams, "synthetic_sealed_families", sealed_fams),
    ):
        ov = a & b
        if ov:
            errors.append(f"Synthetic family leakage between {a_name} and {b_name}: {sorted(ov)}")

    for case_name, case in manifest.get("cases", {}).items():
        tv = set(case.get("train_views", []))
        vv = set(case.get("dev_val_views", []))
        sv = set(case.get("sealed_views", []))
        if tv & vv:
            errors.append(f"View leakage in case '{case_name}' between train and dev_val: {sorted(tv & vv)}")
        if tv & sv:
            errors.append(f"View leakage in case '{case_name}' between train and sealed: {sorted(tv & sv)}")
        if vv & sv:
            errors.append(f"View leakage in case '{case_name}' between dev_val and sealed: {sorted(vv & sv)}")

    digest = compute_manifest_sha256(manifest)
    declared = manifest.get("manifest_sha256")
    if declared is not None and declared != digest:
        errors.append(f"Manifest hash mismatch: declared={declared}, computed={digest}")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "manifest_sha256": digest,
    }


def compute_source_tree_digest(repo_root: str | Path, subdirs: tuple[str, ...] = ("src/moppet/hair", "blender")) -> dict[str, Any]:
    """Hash every Python/CUDA source file under `subdirs` so benchmark runs detect mid-run edits (`--require-clean`)."""
    root = Path(repo_root).resolve()
    h = hashlib.sha256()
    file_hashes: dict[str, str] = {}
    for sd in subdirs:
        p = root / sd
        if not p.exists():
            continue
        for fp in sorted(p.rglob("*")):
            if fp.is_file() and fp.suffix in (".py", ".cu", ".h", ".js", ".wgsl"):
                rel = fp.relative_to(root).as_posix()
                fh = hashlib.sha256(fp.read_bytes()).hexdigest()
                file_hashes[rel] = fh
                h.update(f"{rel}:{fh}\n".encode("utf-8"))
    return {
        "tree_sha256": h.hexdigest(),
        "n_files": len(file_hashes),
        "files": file_hashes,
    }


def compare_repeat_ranges(
    baseline_repeats: list[float],
    candidate_repeats: list[float],
    *,
    higher_is_better: bool = True,
    min_repeats: int = 3,
) -> dict[str, Any]:
    """Range-separation repeatability comparator guarding against CUDA atomicAdd nondeterminism.

    Calls a change `better` only if EVERY candidate repeat strictly beats EVERY baseline repeat
    (non-overlapping ranges), `worse` if strictly below, else `overlapping` (inconclusive).
    """
    b = [float(x) for x in baseline_repeats if math.isfinite(float(x))]
    c = [float(x) for x in candidate_repeats if math.isfinite(float(x))]
    if len(b) < min_repeats or len(c) < min_repeats:
        return {"verdict": "insufficient_repeats", "n_base": len(b), "n_cand": len(c)}
    b_min, b_max = min(b), max(b)
    c_min, c_max = min(c), max(c)
    if higher_is_better:
        verdict = "better" if c_min > b_max else ("worse" if c_max < b_min else "overlapping")
    else:
        verdict = "better" if c_max < b_min else ("worse" if c_min > b_max else "overlapping")
    return {
        "verdict": verdict,
        "base_range": [round(b_min, 5), round(b_max, 5)],
        "cand_range": [round(c_min, 5), round(c_max, 5)],
        "mean_delta": round(float(np.mean(c) - np.mean(b)), 5),
        "n_base": len(b),
        "n_cand": len(c),
    }


__all__ = [
    "ALPHA_SENSITIVITY_THRESHOLDS",
    "PRIMARY_ALPHA_THRESHOLD",
    "PRIMARY_MASK_THRESHOLD",
    "srgb_to_linear",
    "linear_to_srgb",
    "linear_rgb_to_lab",
    "srgb_u8_to_lab",
    "ciede2000",
    "project_opencv_exact",
    "opencv_to_blender_camera_params",
    "project_via_blender_camera",
    "crop_and_resize_intrinsics",
    "alpha_composite_front_to_back",
    "compute_depth_aware_visible_labels",
    "compute_unsigned_tangent_error_deg",
    "evaluate_hair_view",
    "aggregate_hair_metrics",
    "validate_reference_consistency",
    "compute_manifest_sha256",
    "validate_split_manifest",
    "compute_source_tree_digest",
    "compare_repeat_ranges",
]

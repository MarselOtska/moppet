"""Dual face landmark engine, FFHQ similarity alignment, yaw visibility gating & profile contours.

Clean-room architectural equivalent of separating primary face landmarks (Apache-2.0 YOLOX +
RTMPose-106 ONNX when installed) from eyelid-margin precision (MediaPipe restricted strictly to
its 32 eyelid-margin points on an FFHQ-aligned face crop), with full yaw-angle visibility gating
and foreground silhouette profile landmark extraction so 90-degree profiles never suffer from
occluded far-side hallucinations.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from moppet.core.paths import find_mediapipe_face_model, find_shared_models_dir

# Exact 32 public Apache-2.0 MediaPipe FaceMesh eyelid-margin landmark indices
# (16 subject-right / image-left eye + 16 subject-left / image-right eye).
MEDIAPIPE_EYELID_INDICES: tuple[int, ...] = (
    33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7,
    362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382,
)

# MediaPipe 468/478 canonical sagittal midline indices (stay visible across all yaws)
_MP_MIDLINE_INDICES: frozenset[int] = frozenset({
    10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0,
    11, 12, 13, 14, 15, 16, 17, 18, 200, 199, 175, 152,
})

# High-salience outer cheek / jaw / ear indices (strong lateral coordinate ~ ±0.95)
_MP_RIGHT_OUTER: frozenset[int] = frozenset({
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 127, 162, 21, 54, 103, 67, 109,
    116, 123, 147, 187, 207, 213, 192, 214, 212, 216, 205, 50,
})
_MP_LEFT_OUTER: frozenset[int] = frozenset({
    454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 356, 389, 251, 284, 332, 297, 338,
    345, 352, 376, 411, 427, 433, 416, 434, 432, 436, 425, 280,
})

# Eye, brow, and lip corner sets (lateral coordinate ~ ±0.55..0.65)
_MP_RIGHT_EYE_BROW_LIP: frozenset[int] = frozenset(MEDIAPIPE_EYELID_INDICES[:16]) | frozenset({
    468, 469, 470, 471, 472,  # right iris
    70, 63, 105, 66, 107, 46, 53, 52, 65, 55,  # right brow
    61, 185, 40, 39, 37, 146, 91, 181, 84, 78, 191, 80, 81, 82, 95, 88, 178, 87,  # right lip
})
_MP_LEFT_EYE_BROW_LIP: frozenset[int] = frozenset(MEDIAPIPE_EYELID_INDICES[16:]) | frozenset({
    473, 474, 475, 476, 477,  # left iris
    300, 293, 334, 296, 336, 276, 283, 282, 295, 285,  # left brow
    291, 409, 270, 269, 267, 375, 321, 405, 314, 308, 415, 310, 311, 312, 324, 318, 402, 317,  # left lip
})


@dataclass
class FFHQAlignment:
    """Result of FFHQ canonical similarity face alignment."""

    aligned_rgb: np.ndarray  # (output_size, output_size, 3) uint8
    M_2x3: np.ndarray  # (2, 3) float64 mapping source image -> aligned crop
    M_inv_2x3: np.ndarray  # (2, 3) float64 mapping aligned crop -> source image
    output_size: int
    scale: float
    center_px: tuple[float, float]
    rotation_deg: float


@dataclass
class LandmarkResult:
    """Unified output of `DualLandmarkDetector.detect()`."""

    landmarks_2d: np.ndarray  # (N, 2) float32 in source image pixel coords
    visibility: np.ndarray  # (N,) float32 in [0.0, 1.0]
    yaw_deg: float
    backend: str
    eyelid_only_mediapipe: bool
    eyelid_landmarks_2d: np.ndarray | None = None  # (32, 2) float32 when available
    profile_landmarks: dict[str, tuple[float, float]] = field(default_factory=dict)
    ffhq_alignment: FFHQAlignment | None = None
    view_kind: str = "unknown"


def transform_points(pts: np.ndarray, M_2x3: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine/similarity matrix `M_2x3` to `(N, 2)` 2D points."""
    p = np.asarray(pts, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(1, 2)
    M = np.asarray(M_2x3, dtype=np.float64)
    if M.shape != (2, 3):
        raise ValueError(f"M_2x3 must have shape (2, 3), got {M.shape}")
    out = p @ M[:, :2].T + M[:, 2][None, :]
    return out.astype(np.float64)


def _extract_eye_mouth_anchors(landmarks_or_5pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(eye_left_img, eye_right_img, mouth_center)` from 3, 5, 68, 106, or 468+ landmarks."""
    pts = np.asarray(landmarks_or_5pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"Expected landmarks of shape (N, 2), got {pts.shape}")
    pts = pts[:, :2]
    n = len(pts)

    if n >= 468:
        eye_a = pts[list(MEDIAPIPE_EYELID_INDICES[:16])].mean(axis=0)
        eye_b = pts[list(MEDIAPIPE_EYELID_INDICES[16:])].mean(axis=0)
        mouth_c = 0.5 * (pts[61] + pts[291])
    elif n == 106:
        # Standard 106-pt (WFLW/RTMPose-106): right eye 60..67, left eye 68..75, mouth corners 76, 82
        eye_a = pts[60:68].mean(axis=0)
        eye_b = pts[68:76].mean(axis=0)
        mouth_c = 0.5 * (pts[76] + pts[82])
    elif n == 68:
        eye_a = pts[36:42].mean(axis=0)
        eye_b = pts[42:48].mean(axis=0)
        mouth_c = 0.5 * (pts[48] + pts[54])
    elif n == 5:
        # [left_eye, right_eye, nose, mouth_left, mouth_right]
        eye_a = pts[0]
        eye_b = pts[1]
        mouth_c = 0.5 * (pts[3] + pts[4])
    elif n == 3:
        eye_a = pts[0]
        eye_b = pts[1]
        mouth_c = pts[2]
    else:
        raise ValueError(
            f"Unsupported landmark count {n} for FFHQ alignment; expected 3, 5, 68, 106, or >=468"
        )

    # Ensure left-to-right ordering in image coordinates
    if eye_a[0] <= eye_b[0]:
        return eye_a, eye_b, mouth_c
    return eye_b, eye_a, mouth_c


def align_face_ffhq(
    image_rgb: np.ndarray,
    landmarks_or_5pts: np.ndarray,
    output_size: int = 512,
) -> FFHQAlignment:
    """Compute canonical FFHQ similarity alignment (horizontal eye line, mouth below, balanced headroom).

    Returns an `FFHQAlignment` whose `M_2x3` and `M_inv_2x3` are exact analytic inverses
    (forward/inverse round-trip error < 1e-9 px).
    """
    img = np.asarray(image_rgb)
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {img.shape}")
    out_sz = int(output_size)
    if out_sz < 16:
        raise ValueError(f"output_size must be >= 16, got {out_sz}")

    eye_l, eye_r, mouth_c = _extract_eye_mouth_anchors(landmarks_or_5pts)
    eye_mid = 0.5 * (eye_l + eye_r)
    eye_to_eye = eye_r - eye_l
    eye_to_mouth = mouth_c - eye_mid

    # Orthogonal crop axes (canonical FFHQ geometry: eye-to-eye strictly horizontal, mouth below)
    e2e_norm = float(np.linalg.norm(eye_to_eye))
    if e2e_norm >= 1e-6:
        x_unit = eye_to_eye / e2e_norm
    else:
        # Degenerate eye collapse fallback: perpendicular to eye-to-mouth vector
        x_vec = np.array([eye_to_mouth[1], -eye_to_mouth[0]], dtype=np.float64)
        x_norm = float(np.linalg.norm(x_vec))
        x_unit = (x_vec / x_norm) if x_norm >= 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
    # 90 deg CW in image coords (+X -> +Y downward)
    y_unit = np.array([-x_unit[1], x_unit[0]], dtype=np.float64)

    # Ensure y_unit points from eyes toward mouth
    if float(np.dot(y_unit, eye_to_mouth)) < 0.0:
        x_unit = -x_unit
        y_unit = -y_unit

    half_size = max(
        float(np.linalg.norm(eye_to_eye)) * 2.0,
        float(np.linalg.norm(eye_to_mouth)) * 1.8,
        16.0,
    )
    quad_size = 2.0 * half_size
    center = eye_mid + eye_to_mouth * 0.1

    scale = float(out_sz) / quad_size
    R = np.stack([x_unit, y_unit], axis=0)  # (2, 2), orthonormal, det = +1
    half_out = np.array([out_sz * 0.5, out_sz * 0.5], dtype=np.float64)

    M_lin = scale * R
    M_t = half_out - M_lin @ center
    M_2x3 = np.hstack([M_lin, M_t[:, None]])

    inv_lin = (1.0 / scale) * R.T
    inv_t = center - inv_lin @ half_out
    M_inv_2x3 = np.hstack([inv_lin, inv_t[:, None]])

    aligned = cv2.warpAffine(
        img[:, :, :3],
        M_2x3,
        (out_sz, out_sz),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    rot_deg = float(math.degrees(math.atan2(x_unit[1], x_unit[0])))

    return FFHQAlignment(
        aligned_rgb=aligned,
        M_2x3=M_2x3,
        M_inv_2x3=M_inv_2x3,
        output_size=out_sz,
        scale=scale,
        center_px=(float(center[0]), float(center[1])),
        rotation_deg=rot_deg,
    )


def _view_kind_yaw_hint(view_kind: str) -> float | None:
    vk = (view_kind or "unknown").lower()
    if vk == "profile_right":
        return 90.0
    if vk == "profile_left":
        return -90.0
    if vk == "three_quarter_right":
        return 45.0
    if vk == "three_quarter_left":
        return -45.0
    if vk == "front":
        return 0.0
    return None


def estimate_head_yaw_deg(
    landmarks_2d: np.ndarray | None,
    view_kind: str = "unknown",
) -> float:
    """Estimate head yaw in degrees (`-90..+90`, `+` = subject facing image right).

    Uses projective geometric ratios of nose-tip protrusion against cheek-contour and
    inter-ocular spans (`atan2(nose_offset, projected_half_span)`), falling back cleanly
    to `view_kind` hints (`profile_left`/`profile_right`) when landmarks are absent or degenerate.
    """
    hint = _view_kind_yaw_hint(view_kind)
    if landmarks_2d is None:
        return hint if hint is not None else 0.0

    pts = np.asarray(landmarks_2d, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) < 5 or not np.all(np.isfinite(pts[:, :2])):
        return hint if hint is not None else 0.0
    pts = pts[:, :2]
    n = len(pts)

    # Check degenerate collapse (all points nearly identical)
    span_x = float(pts[:, 0].max() - pts[:, 0].min())
    span_y = float(pts[:, 1].max() - pts[:, 1].min())
    if span_x < 1.0 or span_y < 1.0:
        return hint if hint is not None else 0.0

    estimates: list[tuple[float, float]] = []  # (yaw_deg, weight)

    if n >= 468:
        nose_x = float(pts[1, 0])
        cheek_r_x = float(pts[234, 0])  # subject-right / viewer-left
        cheek_l_x = float(pts[454, 0])  # subject-left / viewer-right
        cheek_mid = 0.5 * (cheek_r_x + cheek_l_x)
        half_cheek = 0.5 * abs(cheek_l_x - cheek_r_x)

        eye_r_x = float(pts[list(MEDIAPIPE_EYELID_INDICES[:16]), 0].mean())
        eye_l_x = float(pts[list(MEDIAPIPE_EYELID_INDICES[16:]), 0].mean())
        eye_mid = 0.5 * (eye_r_x + eye_l_x)
        eye_span = abs(eye_l_x - eye_r_x)

        # Projective cheek-to-nose geometry:
        # nose sits ~1.0 * half_face_width forward of cheek plane => tan(yaw) ≈ (nose - cheek_mid) / half_cheek
        if half_cheek > 1e-3 or abs(nose_x - cheek_mid) > 1e-3:
            yaw_cheek = math.degrees(math.atan2(nose_x - cheek_mid, max(half_cheek, 1e-4)))
            estimates.append((yaw_cheek, 0.65))
        # Eye-plane to nose tip (~0.47 * IPD forward of cornea plane)
        if eye_span > 1e-3 or abs(nose_x - eye_mid) > 1e-3:
            yaw_eye = math.degrees(math.atan2(nose_x - eye_mid, max(0.47 * eye_span, 1e-4)))
            estimates.append((yaw_eye, 0.35))
    elif n == 106:
        nose_x = float(pts[54, 0])
        cheek_r_x = float(pts[0, 0])
        cheek_l_x = float(pts[32, 0])
        cheek_mid = 0.5 * (cheek_r_x + cheek_l_x)
        half_cheek = 0.5 * abs(cheek_l_x - cheek_r_x)
        eye_r_x = float(pts[60:68, 0].mean())
        eye_l_x = float(pts[68:76, 0].mean())
        eye_mid = 0.5 * (eye_r_x + eye_l_x)
        eye_span = abs(eye_l_x - eye_r_x)
        if half_cheek > 1e-3 or abs(nose_x - cheek_mid) > 1e-3:
            estimates.append((math.degrees(math.atan2(nose_x - cheek_mid, max(half_cheek, 1e-4))), 0.65))
        if eye_span > 1e-3 or abs(nose_x - eye_mid) > 1e-3:
            estimates.append((math.degrees(math.atan2(nose_x - eye_mid, max(0.47 * eye_span, 1e-4))), 0.35))
    elif n == 68:
        nose_x = float(pts[30, 0])
        cheek_r_x = float(pts[0, 0])
        cheek_l_x = float(pts[16, 0])
        cheek_mid = 0.5 * (cheek_r_x + cheek_l_x)
        half_cheek = 0.5 * abs(cheek_l_x - cheek_r_x)
        eye_r_x = float(pts[36:42, 0].mean())
        eye_l_x = float(pts[42:48, 0].mean())
        eye_mid = 0.5 * (eye_r_x + eye_l_x)
        eye_span = abs(eye_l_x - eye_r_x)
        if half_cheek > 1e-3 or abs(nose_x - cheek_mid) > 1e-3:
            estimates.append((math.degrees(math.atan2(nose_x - cheek_mid, max(half_cheek, 1e-4))), 0.65))
        if eye_span > 1e-3 or abs(nose_x - eye_mid) > 1e-3:
            estimates.append((math.degrees(math.atan2(nose_x - eye_mid, max(0.47 * eye_span, 1e-4))), 0.35))
    elif n == 5:
        eye_r_x, eye_l_x = float(pts[0, 0]), float(pts[1, 0])
        nose_x = float(pts[2, 0])
        eye_mid = 0.5 * (eye_r_x + eye_l_x)
        eye_span = abs(eye_l_x - eye_r_x)
        if eye_span > 1e-3 or abs(nose_x - eye_mid) > 1e-3:
            estimates.append((math.degrees(math.atan2(nose_x - eye_mid, max(0.47 * eye_span, 1e-4))), 1.0))
    else:
        # Generic fallback: median-x vs bounding center
        mid_x = 0.5 * float(pts[:, 0].min() + pts[:, 0].max())
        asym = (float(np.median(pts[:, 0])) - mid_x) / max(0.5 * span_x, 1e-4)
        estimates.append((float(np.clip(asym, -1.0, 1.0)) * 90.0, 1.0))

    if not estimates:
        return hint if hint is not None else 0.0

    w_tot = sum(w for _, w in estimates)
    yaw = sum(y * w for y, w in estimates) / max(w_tot, 1e-6)
    return float(np.clip(yaw, -90.0, 90.0))


def _canonical_lateral_coords(n: int, landmarks_2d: np.ndarray) -> np.ndarray:
    """Return canonical anatomical lateral coordinate in `[-1.0, +1.0]` per landmark.

    Convention: `-1.0` = subject's right side (viewer's left in front view),
    `0.0` = sagittal midline (nose bridge/tip, chin, lip center),
    `+1.0` = subject's left side (viewer's right in front view).
    """
    lat = np.zeros((n,), dtype=np.float32)

    if n >= 468:
        # MediaPipe FaceMesh topology: indices 3..249 are overwhelmingly subject-right (<0),
        # indices 250..467 are subject-left (>0), with exact overrides for midline & key features.
        for i in range(n):
            if i in _MP_MIDLINE_INDICES:
                lat[i] = 0.0
            elif i in _MP_RIGHT_OUTER:
                lat[i] = -0.95
            elif i in _MP_LEFT_OUTER:
                lat[i] = 0.95
            elif i in _MP_RIGHT_EYE_BROW_LIP:
                lat[i] = -0.60
            elif i in _MP_LEFT_EYE_BROW_LIP:
                lat[i] = 0.60
            elif i >= 468:
                lat[i] = -0.55 if i < 473 else 0.55
            elif i < 250:
                lat[i] = -0.50
            else:
                lat[i] = 0.50
        return lat

    if n == 106:
        # Contour 0..15 right, 16 chin, 17..32 left
        for i in range(16):
            lat[i] = -1.0 + 0.05 * i
        lat[16] = 0.0
        for i in range(17, 33):
            lat[i] = 0.25 + 0.75 * ((i - 17) / 15.0)
        lat[33:42] = -0.60
        lat[42:51] = 0.60
        lat[51:55] = 0.0
        lat[55:57] = -0.25
        lat[57] = 0.0
        lat[58:60] = 0.25
        lat[60:68] = -0.60
        lat[68:76] = 0.60
        # Mouth & pupils
        lat[76] = -0.55
        lat[82] = 0.55
        for i in range(77, 82):
            lat[i] = -0.35 + 0.70 * ((i - 77) / 4.0)
        for i in range(83, 88):
            lat[i] = 0.35 - 0.70 * ((i - 83) / 4.0)
        for i in range(88, 96):
            t = (i - 88) / 7.0
            lat[i] = -0.35 * math.cos(t * math.pi)
        if n > 97:
            lat[96] = -0.60
            lat[97] = 0.60
        for i in range(98, n):
            lat[i] = -0.50 if i % 2 == 0 else 0.50
        return lat

    if n == 68:
        for i in range(8):
            lat[i] = -1.0 + 0.10 * i
        lat[8] = 0.0
        for i in range(9, 17):
            lat[i] = 0.30 + 0.70 * ((i - 9) / 7.0)
        lat[17:22] = -0.60
        lat[22:27] = 0.60
        lat[27:31] = 0.0
        lat[31:33] = -0.25
        lat[33] = 0.0
        lat[34:36] = 0.25
        lat[36:42] = -0.60
        lat[42:48] = 0.60
        for i in (48, 49, 50, 58, 59, 60, 61, 67):
            lat[i] = -0.50
        for i in (52, 53, 54, 55, 56, 63, 64, 65):
            lat[i] = 0.50
        for i in (51, 57, 62, 66):
            lat[i] = 0.0
        return lat

    if n == 5:
        return np.array([-0.60, 0.60, 0.0, -0.50, 0.50], dtype=np.float32)

    # Generic fallback from normalized x coordinate
    xs = landmarks_2d[:, 0].astype(np.float64)
    mid = 0.5 * (xs.min() + xs.max())
    half = max(0.5 * (xs.max() - xs.min()), 1e-4)
    return np.clip((xs - mid) / half, -1.0, 1.0).astype(np.float32)


def compute_landmark_visibility(
    landmarks_2d: np.ndarray,
    yaw_deg: float,
    view_kind: str = "unknown",
) -> np.ndarray:
    """Compute per-landmark visibility confidence in `[0.0, 1.0]` from head yaw & view kind.

    - Front / near-front (`|yaw| <= 30°`): all landmarks active (`1.0`).
    - Beyond `|yaw| > 45°` (and especially profiles `|yaw| >= 70°`): smoothly attenuates and
      zeroes (`0.0`) occluded far-side cheek, far eye, far brow, far jaw, and far lip-corner
      landmarks while keeping near-side and sagittal midline landmarks active (`1.0`).
    """
    pts = np.asarray(landmarks_2d, dtype=np.float64)
    if pts.ndim != 2 or len(pts) == 0:
        return np.zeros((0,), dtype=np.float32)

    n = len(pts)
    eff_yaw = float(yaw_deg)
    vk = (view_kind or "unknown").lower()
    # Profile view hint protects against MediaPipe underestimating yaw due to hallucinated far cheeks
    if vk == "profile_right" and eff_yaw < 75.0:
        eff_yaw = max(eff_yaw, 80.0) if eff_yaw >= -10.0 else 80.0
    elif vk == "profile_left" and eff_yaw > -75.0:
        eff_yaw = min(eff_yaw, -80.0) if eff_yaw <= 10.0 else -80.0

    abs_yaw = abs(eff_yaw)
    if abs_yaw <= 30.0:
        return np.ones((n,), dtype=np.float32)

    lat = _canonical_lateral_coords(n, pts)
    # Positive yaw (facing image right) occludes subject's left side (lat > 0).
    # Negative yaw (facing image left) occludes subject's right side (lat < 0).
    yaw_sign = 1.0 if eff_yaw >= 0.0 else -1.0
    far_amount = yaw_sign * lat  # > 0 on the occluded far side, <= 0 on near side & midline

    vis = np.ones((n,), dtype=np.float32)
    far_mask = far_amount > 0.12
    if np.any(far_mask):
        fa = far_amount[far_mask]
        # Outer cheek/jaw (fa ~ 0.95) starts occluding at 32° and hits 0.0 by ~58°;
        # Far eye/brow/lip (fa ~ 0.55) starts occluding at 38° and hits 0.0 by ~68°;
        # Narrow nose wing (fa ~ 0.25) hits 0.0 by ~76°.
        onset_deg = 44.0 - 12.0 * np.clip(fa, 0.0, 1.0)
        cutoff_deg = 78.0 - 20.0 * np.clip(fa, 0.0, 1.0)
        t = np.clip((abs_yaw - onset_deg) / np.maximum(cutoff_deg - onset_deg, 1.0), 0.0, 1.0)
        # Smoothstep rolloff to exact 0.0 at cutoff_deg
        smooth = 1.0 - t * t * (3.0 - 2.0 * t)
        vis[far_mask] = smooth.astype(np.float32)

    return np.clip(vis, 0.0, 1.0).astype(np.float32)


def extract_profile_silhouette_landmarks(
    foreground_mask: np.ndarray,
    head_bbox: Sequence[int | float],
    side: str = "right",
) -> dict[str, tuple[float, float]]:
    """Extract 8 anatomical profile contour landmarks directly from a foreground silhouette edge.

    Args:
        foreground_mask: `(H, W)` binary/uint8 foreground mask (`> 0` is foreground).
        head_bbox: `(x0, y0, x1, y1)` bounding box enclosing the head region in pixel coordinates.
        side: `"right"` (subject facing `+X`, facial contour on right edge) or `"left"` (facing `-X`).

    Returns:
        Dict mapping: `forehead_glabella`, `nasion`, `nose_tip`, `subnasale`,
        `upper_lip_protrusion`, `lower_lip_protrusion`, `chin_pogonion`, `chin_menton`
        to `(x_px, y_px)` tuples.
    """
    mask = np.asarray(foreground_mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    fg = mask > 0
    H_img, W_img = fg.shape

    bx0, by0, bx1, by1 = [int(round(float(c))) for c in head_bbox]
    x0 = max(0, min(bx0, W_img - 1))
    x1 = max(x0 + 1, min(bx1, W_img))
    y0 = max(0, min(by0, H_img - 1))
    y1 = max(y0 + 1, min(by1, H_img))

    roi = fg[y0:y1, x0:x1]
    row_has_fg = np.any(roi, axis=1)
    fg_rows = np.nonzero(row_has_fg)[0]
    if len(fg_rows) < 12:
        raise ValueError("Foreground mask inside head_bbox has insufficient profile rows (< 12)")

    r_top = int(fg_rows[0])
    r_bot = int(fg_rows[-1])
    ys = np.arange(r_top, r_bot + 1, dtype=np.int32)
    n_rows = len(ys)
    facing_right = str(side).lower().startswith("r")

    edge_x = np.empty((n_rows,), dtype=np.float64)
    for idx, r in enumerate(ys):
        cols = np.nonzero(roi[r])[0]
        if len(cols) == 0:
            edge_x[idx] = edge_x[idx - 1] if idx > 0 else (x1 - x0) * 0.5
        elif facing_right:
            edge_x[idx] = float(x0 + cols[-1])
        else:
            edge_x[idx] = float(x0 + cols[0])

    # Signed protrusion: strictly larger = further forward on face for both left and right profiles
    prot_raw = edge_x if facing_right else -edge_x
    # Light 1D Gaussian smoothing removes 1px staircase jitter without shifting peaks
    sigma = max(0.8, min(2.5, n_rows * 0.006))
    ksize = max(3, int(round(sigma * 6)) | 1)
    prot = cv2.GaussianBlur(prot_raw.reshape(-1, 1), (1, ksize), sigmaY=sigma, sigmaX=0.0).ravel()

    def _pt(local_i: int) -> tuple[float, float]:
        ci = max(0, min(n_rows - 1, int(local_i)))
        return (float(edge_x[ci]), float(y0 + ys[ci]))

    # 1. Nose tip: global protrusion maximum in mid-face band [28% .. 72%]
    n_lo = max(1, int(round(0.28 * n_rows)))
    n_hi = min(n_rows - 2, max(n_lo + 2, int(round(0.72 * n_rows))))
    i_nose = n_lo + int(np.argmax(prot[n_lo:n_hi]))

    # 2. Nasion: inward concavity above nose tip [max(14%, nose - 26%) .. nose - 3%]
    nas_lo = max(1, int(round(max(0.14 * n_rows, i_nose - 0.26 * n_rows))))
    nas_hi = max(nas_lo + 1, i_nose - max(2, int(round(0.03 * n_rows))))
    i_nasion = nas_lo + int(np.argmin(prot[nas_lo:nas_hi]))

    # 3. Forehead glabella: brow/forehead prominence directly above nasion
    glab_lo = max(0, int(round(max(0.08 * n_rows, i_nasion - 0.18 * n_rows))))
    glab_hi = max(glab_lo + 1, i_nasion - max(1, int(round(0.015 * n_rows))))
    i_glabella = glab_lo + int(np.argmax(prot[glab_lo:glab_hi]))

    # 4. Subnasale: inward notch directly below nose tip
    sub_lo = min(n_rows - 2, i_nose + max(2, int(round(0.025 * n_rows))))
    sub_hi = min(n_rows - 1, max(sub_lo + 2, i_nose + int(round(0.15 * n_rows))))
    i_subnasale = sub_lo + int(np.argmin(prot[sub_lo:sub_hi]))

    # 5. Detect anterior chin region (handles both chin-only masks and masks extending into neck)
    chin_search_lo = min(n_rows - 2, i_subnasale + max(4, int(round(0.14 * n_rows))))
    chin_search_hi = min(n_rows, max(chin_search_lo + 2, i_nose + int(round(0.46 * n_rows))))

    # Locate neck start if contour retreats strongly posteriorly in the lower band
    p_nose = float(prot[i_nose])
    p_sub = float(prot[i_subnasale])
    chin_band = prot[chin_search_lo:chin_search_hi]
    if len(chin_band) >= 3:
        # Look for local maxima in chin band; pick the most prominent anterior chin bump
        best_rel = int(np.argmax(chin_band))
        i_pogonion = chin_search_lo + best_rel
    else:
        i_pogonion = min(n_rows - 1, chin_search_lo)

    # 6. Upper lip & lower lip protrusions strictly between subnasale and chin pogonion
    mouth_span = max(i_pogonion - i_subnasale, 4)
    ul_lo = min(n_rows - 1, i_subnasale + max(1, int(round(0.08 * mouth_span))))
    ul_hi = min(n_rows, max(ul_lo + 1, i_subnasale + int(round(0.46 * mouth_span))))
    i_upper_lip = ul_lo + int(np.argmax(prot[ul_lo:ul_hi]))

    ll_lo = min(n_rows - 1, max(i_upper_lip + 2, i_subnasale + int(round(0.42 * mouth_span))))
    ll_hi = min(n_rows, max(ll_lo + 1, i_pogonion - max(2, int(round(0.16 * mouth_span)))))
    if ll_hi <= ll_lo:
        ll_lo = min(n_rows - 1, i_upper_lip + 1)
        ll_hi = min(n_rows, max(ll_lo + 1, i_pogonion))
    i_lower_lip = ll_lo + int(np.argmax(prot[ll_lo:ll_hi]))

    # 7. Chin menton: bottom-most anterior underside of the chin (stops before receding into neck)
    ment_lo = min(n_rows - 1, i_pogonion + 1)
    ment_hi = min(n_rows, i_pogonion + max(3, int(round(0.14 * n_rows))))
    if ment_hi > ment_lo:
        p_pog = float(prot[i_pogonion])
        # Compute first/second derivative below pogonion to find chin-to-neck inflection
        seg = prot[ment_lo:ment_hi]
        drop_thresh = max(4.0, 0.45 * abs(p_nose - p_sub))
        retreated = np.nonzero((p_pog - seg) > drop_thresh)[0]
        if len(retreated) > 0:
            i_menton = ment_lo + max(0, int(retreated[0]) - 1)
        else:
            # If the chin terminates cleanly at the bottom of the mask, use the bottom edge
            i_menton = ment_hi - 1
    else:
        i_menton = i_pogonion

    return {
        "forehead_glabella": _pt(i_glabella),
        "nasion": _pt(i_nasion),
        "nose_tip": _pt(i_nose),
        "subnasale": _pt(i_subnasale),
        "upper_lip_protrusion": _pt(i_upper_lip),
        "lower_lip_protrusion": _pt(i_lower_lip),
        "chin_pogonion": _pt(i_pogonion),
        "chin_menton": _pt(i_menton),
    }


def _resolve_optional_onnx(explicit: str | Path | None, env_var: str, filenames: tuple[str, ...]) -> Path | None:
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_file() else None
    env = os.environ.get(env_var)
    if env:
        p = Path(env)
        if p.is_file():
            return p
    shared = find_shared_models_dir()
    if shared is not None:
        onnx_dir = shared / "onnx"
        if onnx_dir.is_dir():
            for fn in filenames:
                cand = onnx_dir / fn
                if cand.is_file():
                    return cand
    return None


def _run_mediapipe_rgb(image_rgb: np.ndarray, model_path: Path | None) -> np.ndarray | None:
    """Run MediaPipe FaceLandmarker on an in-memory RGB uint8 array; returns `(478, 2)` or None."""
    if model_path is None or not Path(model_path).is_file():
        return None
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            num_faces=1,
        )
        detector = mp_vision.FaceLandmarker.create_from_options(opts)
        rgb_c = np.ascontiguousarray(image_rgb[:, :, :3], dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_c)
        res = detector.detect(mp_img)
        if not res.face_landmarks:
            return None
        h, w = rgb_c.shape[:2]
        pts = np.array([[lm.x * w, lm.y * h] for lm in res.face_landmarks[0]], dtype=np.float32)
        return pts
    except Exception:
        return None


def _run_yolox_face_bbox(image_rgb: np.ndarray, yolox_onnx: Path | None) -> tuple[int, int, int, int] | None:
    """Run optional Apache-2.0 YOLOX face detector ONNX if available; returns `(x0, y0, x1, y1)`."""
    if yolox_onnx is None or not yolox_onnx.is_file():
        return None
    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(yolox_onnx), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        _, _, in_h, in_w = inp.shape
        in_h = int(in_h) if isinstance(in_h, int) else 640
        in_w = int(in_w) if isinstance(in_w, int) else 640
        h, w = image_rgb.shape[:2]
        scale = min(in_w / max(w, 1), in_h / max(h, 1))
        rw, rh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(image_rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        canvas[:rh, :rw] = resized
        blob = np.transpose(canvas.astype(np.float32), (2, 0, 1))[None, ...]
        outs = sess.run(None, {inp.name: blob})
        preds = np.asarray(outs[0])
        if preds.ndim == 3:
            preds = preds[0]
        if preds.ndim != 2 or preds.shape[1] < 5:
            return None
        scores = preds[:, 4] * (preds[:, 5:].max(axis=1) if preds.shape[1] > 5 else 1.0)
        best = int(np.argmax(scores))
        if float(scores[best]) < 0.25:
            return None
        cx, cy, bw, bh = preds[best, :4] / max(scale, 1e-6)
        return (
            int(max(0, cx - 0.5 * bw)),
            int(max(0, cy - 0.5 * bh)),
            int(min(w, cx + 0.5 * bw)),
            int(min(h, cy + 0.5 * bh)),
        )
    except Exception:
        return None


def _run_rtmpose106_onnx(
    image_rgb: np.ndarray,
    rtmpose_onnx: Path,
    bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray | None:
    """Run Apache-2.0 RTMPose-106 ONNX (SimCC 1D x/y decoding) returning `(106, 2)` float32."""
    try:
        import onnxruntime as ort  # type: ignore

        sess = ort.InferenceSession(str(rtmpose_onnx), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        shape = inp.shape
        in_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else 256
        in_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else 256

        h, w = image_rgb.shape[:2]
        if bbox is None:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            bx0, by0, bx1, by1 = bbox
            pad_x = int(0.15 * max(bx1 - bx0, 1))
            pad_y = int(0.15 * max(by1 - by0, 1))
            x0, y0 = max(0, bx0 - pad_x), max(0, by0 - pad_y)
            x1, y1 = min(w, bx1 + pad_x), min(h, by1 + pad_y)

        crop = image_rgb[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        ch, cw = crop.shape[:2]
        resized = cv2.resize(crop, (in_w, in_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        normed = (resized - mean) / std
        blob = np.transpose(normed, (2, 0, 1))[None, ...]

        outs = sess.run(None, {inp.name: blob})
        if len(outs) < 2:
            return None
        simcc_x = np.asarray(outs[0])[0]  # (K, W*split)
        simcc_y = np.asarray(outs[1])[0]  # (K, H*split)
        if simcc_x.ndim != 2 or simcc_y.ndim != 2:
            return None
        split_x = float(simcc_x.shape[1]) / float(in_w)
        split_y = float(simcc_y.shape[1]) / float(in_h)
        kx = np.argmax(simcc_x, axis=1).astype(np.float64) / max(split_x, 1e-6)
        ky = np.argmax(simcc_y, axis=1).astype(np.float64) / max(split_y, 1e-6)

        pts = np.stack([x0 + kx * (cw / float(in_w)), y0 + ky * (ch / float(in_h))], axis=-1)
        return pts.astype(np.float32)
    except Exception:
        return None


def _bbox_from_mask_or_image(
    image_shape: tuple[int, int],
    foreground_mask: np.ndarray | None,
) -> tuple[int, int, int, int]:
    h, w = image_shape
    if foreground_mask is not None:
        fg = np.asarray(foreground_mask)
        if fg.ndim == 3:
            fg = fg[..., 0]
        ys, xs = np.nonzero(fg > 0)
        if len(ys) >= 16:
            return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return (0, 0, w, h)


def _heuristic_5pt_landmarks(
    bbox: tuple[int, int, int, int],
    yaw_hint: float,
) -> np.ndarray:
    """Deterministic 5-point anatomical fallback when neither RTMPose nor MediaPipe produces a face."""
    x0, y0, x1, y1 = bbox
    bw = max(float(x1 - x0), 10.0)
    bh = max(float(y1 - y0), 10.0)
    cx = x0 + 0.5 * bw
    cy = y0 + 0.5 * bh
    rad = math.radians(np.clip(yaw_hint, -85.0, 85.0))
    c, s = math.cos(rad), math.sin(rad)

    eye_dx = 0.17 * bw * c
    eye_shift = 0.14 * bw * s
    eye_y = y0 + 0.42 * bh
    nose_x = cx + 0.28 * bw * s
    nose_y = y0 + 0.56 * bh
    mouth_dx = 0.15 * bw * c
    mouth_shift = 0.16 * bw * s
    mouth_y = y0 + 0.72 * bh
    return np.array(
        [
            [cx + eye_shift - eye_dx, eye_y],
            [cx + eye_shift + eye_dx, eye_y],
            [nose_x, nose_y],
            [cx + mouth_shift - mouth_dx, mouth_y],
            [cx + mouth_shift + mouth_dx, mouth_y],
        ],
        dtype=np.float32,
    )


class DualLandmarkDetector:
    """Unified Phase 2 face landmark engine (RTMPose-106 + 32-pt MediaPipe eyelids, or yaw-gated fallback)."""

    def __init__(
        self,
        *,
        mediapipe_model: str | Path | None = None,
        rtmpose_onnx: str | Path | None = None,
        yolox_onnx: str | Path | None = None,
        ffhq_size: int = 512,
    ) -> None:
        self.mediapipe_model = Path(mediapipe_model) if mediapipe_model is not None else None
        self.rtmpose_onnx = Path(rtmpose_onnx) if rtmpose_onnx is not None else None
        self.yolox_onnx = Path(yolox_onnx) if yolox_onnx is not None else None
        self.ffhq_size = int(ffhq_size)

    def detect(
        self,
        image_rgb: np.ndarray,
        *,
        view_kind: str = "unknown",
        foreground_mask: np.ndarray | None = None,
        mediapipe_model: str | Path | None = None,
        rtmpose_onnx: str | Path | None = None,
        yolox_onnx: str | Path | None = None,
    ) -> LandmarkResult:
        """Detect face landmarks with FFHQ alignment, yaw visibility gating, and profile silhouette extraction."""
        img = np.asarray(image_rgb)
        if img.ndim != 3 or img.shape[2] < 3:
            raise ValueError(f"Expected RGB image (H, W, 3), got {img.shape}")
        h, w = img.shape[:2]

        mp_path = (
            Path(mediapipe_model)
            if mediapipe_model is not None
            else (self.mediapipe_model or find_mediapipe_face_model())
        )
        rtm_path = _resolve_optional_onnx(
            rtmpose_onnx if rtmpose_onnx is not None else self.rtmpose_onnx,
            "MOPPET_RTMPOSE_MODEL",
            ("rtmpose_face106.onnx", "rtmpose-m_face106.onnx", "rtmpose106.onnx"),
        )
        yolox_path = _resolve_optional_onnx(
            yolox_onnx if yolox_onnx is not None else self.yolox_onnx,
            "MOPPET_YOLOX_MODEL",
            ("yolox_face.onnx", "yolox_l.onnx", "yolox_m.onnx"),
        )

        ffhq_align: FFHQAlignment | None = None
        eyelid_pts: np.ndarray | None = None
        lm_pts: np.ndarray | None = None
        backend = "heuristic_yaw_gated"
        eyelid_only_mp = False

        # --- Path A: Apache-2.0 YOLOX + RTMPose-106 + MediaPipe strictly for 32 eyelid points ---
        if rtm_path is not None:
            bbox = _run_yolox_face_bbox(img, yolox_path)
            if bbox is None and foreground_mask is not None:
                bbox = _bbox_from_mask_or_image((h, w), foreground_mask)
            rtm_pts = _run_rtmpose106_onnx(img, rtm_path, bbox=bbox)
            if rtm_pts is not None and len(rtm_pts) >= 98:
                lm_pts = rtm_pts
                backend = "rtmpose106+mediapipe_eyelids"
                eyelid_only_mp = True
                try:
                    ffhq_align = align_face_ffhq(img, rtm_pts, output_size=self.ffhq_size)
                    mp_crop = _run_mediapipe_rgb(ffhq_align.aligned_rgb, mp_path)
                    if mp_crop is not None and len(mp_crop) >= 468:
                        raw_lids = mp_crop[list(MEDIAPIPE_EYELID_INDICES)]
                        eyelid_pts = transform_points(raw_lids, ffhq_align.M_inv_2x3).astype(np.float32)
                except Exception:
                    pass

        # --- Path B: MediaPipe on FFHQ-aligned crop (default when RTMPose ONNX is absent) ---
        if lm_pts is None and mp_path is not None and mp_path.is_file():
            mp_coarse = _run_mediapipe_rgb(img, mp_path)
            if mp_coarse is not None and len(mp_coarse) >= 468:
                backend = "mediapipe_478_ffhq_yaw_gated"
                try:
                    ffhq_align = align_face_ffhq(img, mp_coarse, output_size=self.ffhq_size)
                    mp_refined = _run_mediapipe_rgb(ffhq_align.aligned_rgb, mp_path)
                    if mp_refined is not None and len(mp_refined) >= 468:
                        lm_pts = transform_points(mp_refined, ffhq_align.M_inv_2x3).astype(np.float32)
                    else:
                        lm_pts = mp_coarse.astype(np.float32)
                except Exception:
                    lm_pts = mp_coarse.astype(np.float32)
                eyelid_pts = lm_pts[list(MEDIAPIPE_EYELID_INDICES)].copy()

        # --- Path C: Deterministic fallback when no neural detector fired ---
        bbox_fg = _bbox_from_mask_or_image((h, w), foreground_mask)
        if lm_pts is None:
            hint = _view_kind_yaw_hint(view_kind)
            lm_pts = _heuristic_5pt_landmarks(bbox_fg, hint if hint is not None else 0.0)
            backend = "heuristic_yaw_gated"
            try:
                ffhq_align = align_face_ffhq(img, lm_pts, output_size=self.ffhq_size)
            except Exception:
                ffhq_align = None

        yaw_deg = estimate_head_yaw_deg(lm_pts, view_kind=view_kind)
        visibility = compute_landmark_visibility(lm_pts, yaw_deg, view_kind=view_kind)

        # --- Profile silhouette contour landmarks on |yaw| >= 65° or explicit profile views ---
        profile_lms: dict[str, tuple[float, float]] = {}
        is_profile = abs(yaw_deg) >= 65.0 or (view_kind or "").lower() in ("profile_left", "profile_right")
        if is_profile and foreground_mask is not None:
            vk = (view_kind or "").lower()
            if vk == "profile_left":
                p_side = "left"
            elif vk == "profile_right":
                p_side = "right"
            else:
                p_side = "right" if yaw_deg >= 0.0 else "left"
            try:
                profile_lms = extract_profile_silhouette_landmarks(foreground_mask, bbox_fg, side=p_side)
                # Anchor the nose tip landmark directly to the crisp silhouette nose tip on profiles
                if "nose_tip" in profile_lms:
                    if len(lm_pts) >= 468:
                        lm_pts = lm_pts.copy()
                        lm_pts[1] = np.array(profile_lms["nose_tip"], dtype=np.float32)
                        if "chin_pogonion" in profile_lms:
                            lm_pts[152] = np.array(profile_lms["chin_pogonion"], dtype=np.float32)
                    elif len(lm_pts) == 5:
                        lm_pts = lm_pts.copy()
                        lm_pts[2] = np.array(profile_lms["nose_tip"], dtype=np.float32)
                if backend == "heuristic_yaw_gated":
                    backend = "profile_silhouette_fallback"
            except Exception:
                profile_lms = {}

        return LandmarkResult(
            landmarks_2d=lm_pts.astype(np.float32),
            visibility=visibility.astype(np.float32),
            yaw_deg=float(yaw_deg),
            backend=backend,
            eyelid_only_mediapipe=eyelid_only_mp,
            eyelid_landmarks_2d=eyelid_pts,
            profile_landmarks=profile_lms,
            ffhq_alignment=ffhq_align,
            view_kind=view_kind,
        )

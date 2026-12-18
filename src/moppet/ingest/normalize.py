"""G01 — Deterministic, confidence-aware input validation, normalization, anatomical masks, and multi-view consistency.

Strictly preserves original source images (zero beauty filters, reshaping, or skin-tone homogenization).
Exposure/white-balance normalized copies are written solely for feature/landmark matching while raw source
imagery remains untouched for texture projection and identity verification.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Typed Input Validation Errors (G01 / G13 machine-actionable contracts)
# ---------------------------------------------------------------------------

class InputValidationError(ValueError):
    """Typed error raised when an input pack fails hard validation gates."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"error_code": self.code, "message": self.message, "details": self.details}


# Canonical MediaPipe FaceMesh 478 contour index groups (Apache-2.0)
MP_LEFT_EYE_POLY = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
MP_RIGHT_EYE_POLY = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
MP_LEFT_BROW_POLY = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
MP_RIGHT_BROW_POLY = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
MP_LIPS_OUTER_POLY = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
MP_FACE_OVAL_POLY = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

# 6-point canonical 3D metric face model (metres, OpenCV head frame: +X right, +Y down, +Z forward-into-head)
CANONICAL_FACE_3D_M = np.array(
    [
        [0.000, 0.000, 0.000],     # 1: nose tip
        [0.000, 0.068, -0.022],    # 152: chin (menton)
        [-0.044, -0.028, -0.032],  # 33: left eye outer corner
        [0.044, -0.028, -0.032],   # 263: right eye outer corner
        [-0.027, 0.030, -0.024],   # 61: mouth left corner
        [0.027, 0.030, -0.024],    # 291: mouth right corner
    ],
    dtype=np.float64,
)
CANONICAL_FACE_MP_IDX = [1, 152, 33, 263, 61, 291]


@dataclass
class ViewQualityReport:
    path: str
    sha256: str
    width: int
    height: int
    valid: bool = True
    error_code: str | None = None
    subject_count: int = 1
    blur_laplacian_var: float = 0.0
    exposure_mean: float = 0.0
    clipped_white_frac: float = 0.0
    clipped_black_frac: float = 0.0
    iod_px: float | None = None
    estimated_mm_per_px: float | None = None
    distortion_flag: bool = False
    occlusion_score: float = 0.0
    head_pose_deg: dict[str, float] = field(default_factory=dict)
    estimated_camera: dict[str, Any] | None = None
    uncertainty_flags: list[str] = field(default_factory=list)
    observed_regions: list[str] = field(default_factory=list)
    inferred_regions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "valid": self.valid,
            "error_code": self.error_code,
            "subject_count": self.subject_count,
            "blur_laplacian_var": round(self.blur_laplacian_var, 2),
            "exposure_mean": round(self.exposure_mean, 4),
            "clipped_white_frac": round(self.clipped_white_frac, 4),
            "clipped_black_frac": round(self.clipped_black_frac, 4),
            "iod_px": round(self.iod_px, 2) if self.iod_px is not None else None,
            "estimated_mm_per_px": round(self.estimated_mm_per_px, 5) if self.estimated_mm_per_px is not None else None,
            "distortion_flag": self.distortion_flag,
            "occlusion_score": round(self.occlusion_score, 4),
            "head_pose_deg": {k: round(float(v), 2) for k, v in self.head_pose_deg.items()},
            "estimated_camera": self.estimated_camera,
            "uncertainty_flags": list(self.uncertainty_flags),
            "observed_regions": list(self.observed_regions),
            "inferred_regions": list(self.inferred_regions),
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_image_integrity(img_path: Path, min_dim: int = 256, max_aspect: float = 4.0) -> tuple[np.ndarray, str, list[str]]:
    """Decode and validate an input photograph. Raises InputValidationError on corrupt/unsupported inputs."""
    if not img_path.exists() or not img_path.is_file():
        raise InputValidationError("ERR_FILE_MISSING", f"Image not found: {img_path}")
    if img_path.stat().st_size == 0:
        raise InputValidationError("ERR_CORRUPT_IMAGE", f"Zero-byte image file: {img_path}")
    digest = sha256_file(img_path)
    try:
        with Image.open(img_path) as im:
            im.verify()
        with Image.open(img_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception as exc:
        raise InputValidationError("ERR_CORRUPT_IMAGE", f"Unable to decode image {img_path.name}: {exc}") from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise InputValidationError("ERR_INVALID_CHANNELS", f"Expected RGB image, got shape {rgb.shape}")
    h, w = rgb.shape[:2]
    if min(h, w) < min_dim:
        raise InputValidationError(
            "ERR_LOW_RESOLUTION",
            f"Image {img_path.name} resolution {w}x{h} below minimum {min_dim}px",
            {"width": w, "height": h, "min_dim": min_dim},
        )
    aspect = max(w, h) / max(1, min(w, h))
    if aspect > max_aspect:
        raise InputValidationError(
            "ERR_EXTREME_ASPECT",
            f"Image {img_path.name} aspect ratio {aspect:.2f} exceeds limit {max_aspect}",
            {"width": w, "height": h, "aspect": round(aspect, 3)},
        )
    if float(np.std(rgb.astype(np.float32))) < 2.0:
        raise InputValidationError(
            "ERR_BLANK_IMAGE",
            f"Image {img_path.name} has near-zero variance (flat/blank frame)",
            {"std": float(np.std(rgb.astype(np.float32)))},
        )

    flags: list[str] = []
    if min(h, w) < 512:
        flags.append("LOW_RES_WARNING_LT_512")
    return rgb, digest, flags


def count_faces_in_image(img_rgb: np.ndarray, mediapipe_model: Path | None = None) -> int:
    """Detect number of human faces in a frame (MediaPipe FaceLandmarker num_faces=4, else OpenCV Haar fallback)."""
    if mediapipe_model is not None and mediapipe_model.exists():
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            opts = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(mediapipe_model)),
                num_faces=4,
                min_face_detection_confidence=0.45,
                min_face_presence_confidence=0.45,
            )
            with mp_vision.FaceLandmarker.create_from_options(opts) as detector:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))
                res = detector.detect(mp_img)
                return len(res.face_landmarks or [])
        except Exception:
            pass

    # Fallback: OpenCV frontal Haar cascade
    try:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if cascade_path.exists():
            clf = cv2.CascadeClassifier(str(cascade_path))
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            min_sz = max(40, min(gray.shape) // 8)
            faces = clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=6, minSize=(min_sz, min_sz))
            return int(len(faces))
    except Exception:
        pass
    return 1


def normalize_for_matching(img_rgb: np.ndarray, fg_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute white-balance & exposure normalized image strictly for landmark/feature matching.

    Does NOT alter skin hue/ethnicity, apply beauty filters, or overwrite raw source images.
    """
    f = img_rgb.astype(np.float32) / 255.0
    # Estimate mild gray-world illuminant gain clamped to [0.85, 1.18] so real skin pigment is never erased
    if fg_mask is not None and (fg_mask > 127).sum() > 256:
        # Use border background neutral sample if available, otherwise clamped gray-world
        bg = fg_mask <= 127
        if bg.sum() > 500:
            bg_med = np.median(f[bg], axis=0)
            # Only trust backdrop as neutral if its own chroma spread is small (<0.08)
            if float(bg_med.max() - bg_med.min()) < 0.08 and float(bg_med.mean()) > 0.08:
                target_g = float(bg_med.mean())
                gains = np.clip(target_g / np.maximum(bg_med, 1e-4), 0.88, 1.14)
            else:
                gains = np.ones(3, dtype=np.float32)
        else:
            gains = np.ones(3, dtype=np.float32)
    else:
        gains = np.ones(3, dtype=np.float32)

    balanced = np.clip(f * gains[None, None, :], 0.0, 1.0)
    lum = 0.2126 * balanced[..., 0] + 0.7152 * balanced[..., 1] + 0.0722 * balanced[..., 2]
    sample_mask = (fg_mask > 127) if (fg_mask is not None and (fg_mask > 127).sum() > 256) else np.ones(lum.shape, bool)
    med_lum = float(np.median(lum[sample_mask]))
    # Gentle exposure gain toward mid-gray 0.48, clamped to preserve dark & light skin tones honestly
    exp_gain = float(np.clip(0.48 / max(med_lum, 0.08), 0.75, 1.45)) if (med_lum < 0.22 or med_lum > 0.78) else 1.0
    out_u8 = np.clip(np.round(balanced * exp_gain * 255.0), 0, 255).astype(np.uint8)
    meta = {
        "wb_gains_rgb": [round(float(x), 4) for x in gains],
        "exposure_gain": round(exp_gain, 4),
        "raw_fg_median_luma": round(med_lum, 4),
        "preserves_source_texture": True,
    }
    return out_u8, meta


def extract_anatomical_region_masks(
    img_rgb: np.ndarray,
    base_masks: dict[str, np.ndarray],
    landmarks_2d: np.ndarray | None,
    view_kind: str,
) -> dict[str, np.ndarray]:
    """Produce G01 fine anatomical masks: face, eyes, lips, ears, neck, scalp_hair, brows, background."""
    h, w = img_rgb.shape[:2]
    fg = (base_masks.get("head_silhouette", np.zeros((h, w), np.uint8)) > 127).astype(np.uint8)
    skin = (base_masks.get("skin", np.zeros((h, w), np.uint8)) > 127).astype(np.uint8)
    hair = (base_masks.get("hair", np.zeros((h, w), np.uint8)) > 127).astype(np.uint8)
    shirt = (base_masks.get("shirt", np.zeros((h, w), np.uint8)) > 127).astype(np.uint8)

    background = (1 - fg).astype(np.uint8)
    face = np.zeros((h, w), dtype=np.uint8)
    eyes = np.zeros((h, w), dtype=np.uint8)
    lips = np.zeros((h, w), dtype=np.uint8)
    brows = np.zeros((h, w), dtype=np.uint8)
    ears = np.zeros((h, w), dtype=np.uint8)
    neck = np.zeros((h, w), dtype=np.uint8)

    if landmarks_2d is not None and len(landmarks_2d) >= 468:
        pts = np.asarray(landmarks_2d[:468, :2], dtype=np.float32)

        def _fill(indices: list[int], target: np.ndarray, dilate_px: int = 0) -> None:
            poly = np.round(pts[indices]).astype(np.int32)
            cv2.fillPoly(target, [poly], 1)
            if dilate_px > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
                target[:] = cv2.dilate(target, k)

        _fill(MP_FACE_OVAL_POLY, face)
        _fill(MP_LEFT_EYE_POLY, eyes, dilate_px=max(1, min(h, w) // 256))
        _fill(MP_RIGHT_EYE_POLY, eyes, dilate_px=max(1, min(h, w) // 256))
        _fill(MP_LIPS_OUTER_POLY, lips, dilate_px=max(1, min(h, w) // 320))
        _fill(MP_LEFT_BROW_POLY, brows, dilate_px=max(2, min(h, w) // 180))
        _fill(MP_RIGHT_BROW_POLY, brows, dilate_px=max(2, min(h, w) // 180))

        chin_y = int(round(float(pts[152, 1])))
        eye_y = int(round(float(0.5 * (pts[33, 1] + pts[263, 1]))))
        mouth_y = int(round(float(0.5 * (pts[61, 1] + pts[291, 1]))))
        face_x0 = int(round(float(pts[:, 0].min())))
        face_x1 = int(round(float(pts[:, 0].max())))
        face_w = max(10, face_x1 - face_x0)

        yy = np.arange(h)[:, None]
        xx = np.arange(w)[None, :]
        # Neck: skin below jawline/chin & above shirt
        neck = ((skin > 0) & (face == 0) & (shirt == 0) & (yy >= max(0, chin_y - int(0.06 * face_w)))).astype(np.uint8)
        # Ears: skin flanking the face oval between eye and mouth vertical band
        ear_band_y = (yy >= max(0, eye_y - int(0.18 * face_w))) & (yy <= min(h - 1, mouth_y + int(0.16 * face_w)))
        ear_band_x = (xx <= face_x0 + int(0.08 * face_w)) | (xx >= face_x1 - int(0.08 * face_w))
        oblique = view_kind in ("profile_left", "profile_right", "three_quarter_left", "three_quarter_right")
        if oblique:
            # View suffixes encode the direction the nose faces in image space.
            # Only the posterior edge can be a near ear. The other is often the nose.
            ear_band_x = (
                xx >= face_x1 - int(0.08 * face_w)
                if view_kind.endswith("_left")
                else xx <= face_x0 + int(0.08 * face_w)
            )
        ears = ((skin > 0) & (face == 0) & (hair == 0) & ear_band_y & ear_band_x).astype(np.uint8)
        if oblique:
            # Reject isolated slivers of the jaw or segmentation noise.
            ears &= fg
            ears[shirt > 0] = 0
            _, labels, stats, _ = cv2.connectedComponentsWithStats(ears)
            valid = (
                (stats[:, cv2.CC_STAT_HEIGHT] >= 0.12 * face_w)
                & (stats[:, cv2.CC_STAT_WIDTH] >= 0.04 * face_w)
                & (stats[:, cv2.CC_STAT_AREA] >= 0.004 * face_w**2)
            )
            valid[0] = False
            ears = valid[labels].astype(np.uint8)
        # Ensure face stays within foreground and excludes eyes/lips/brows overlap cleanly when queried as pure face skin
        face = (face & fg).astype(np.uint8)
    else:
        # Back / profile without 468 landmarks: infer neck and ears from skin silhouette band
        yy = np.arange(h)[:, None] / max(1, h - 1)
        if view_kind in ("back", "three_quarter_back_left", "three_quarter_back_right"):
            neck = ((skin > 0) & (shirt == 0) & (yy >= 0.56)).astype(np.uint8)
            ears = ((skin > 0) & (shirt == 0) & (yy >= 0.34) & (yy < 0.56)).astype(np.uint8)
        else:
            face = ((skin > 0) & (yy < 0.68)).astype(np.uint8)
            neck = ((skin > 0) & (yy >= 0.68)).astype(np.uint8)

    return {
        "face": face * 255,
        "eyes": eyes * 255,
        "lips": lips * 255,
        "ears": ears * 255,
        "neck": neck * 255,
        "scalp_hair": hair * 255,
        "brows": brows * 255,
        "background": background * 255,
    }


def estimate_head_pose_and_camera(
    landmarks_2d: np.ndarray | None,
    width: int,
    height: int,
    focal_mm: float = 85.0,
    sensor_width_mm: float = 36.0,
) -> tuple[dict[str, float], dict[str, Any] | None, float | None, float | None, bool]:
    """Estimate head pose (yaw/pitch/roll), OpenCV camera K/R/t, IOD px, scale mm/px, and distortion flag."""
    if landmarks_2d is None or len(landmarks_2d) < 468:
        return {}, None, None, None, False
    pts = np.asarray(landmarks_2d[:468, :2], dtype=np.float64)
    # Interocular distance (outer-to-outer / pupil-center proxy)
    l_eye = pts[MP_LEFT_EYE_POLY].mean(axis=0)
    r_eye = pts[MP_RIGHT_EYE_POLY].mean(axis=0)
    iod_px = float(np.linalg.norm(r_eye - l_eye))
    mm_per_px = float(63.0 / max(iod_px, 1e-3)) if iod_px > 4.0 else None

    fx = float(focal_mm * max(width, height) / sensor_width_mm)
    cx, cy = width * 0.5, height * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    img_pts = pts[CANONICAL_FACE_MP_IDX].astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        CANONICAL_FACE_3D_M,
        img_pts,
        K,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return {}, None, iod_px, mm_per_px, False

    R, _ = cv2.Rodrigues(rvec)
    # Extract Euler angles (degrees)
    sy = float(np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0]))
    if sy > 1e-6:
        pitch = float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))
        yaw = float(np.degrees(np.arctan2(-R[2, 0], sy)))
        roll = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    else:
        pitch = float(np.degrees(np.arctan2(-R[1, 2], R[1, 1])))
        yaw = float(np.degrees(np.arctan2(-R[2, 0], sy)))
        roll = 0.0

    # Wide-angle close-up distortion heuristic: if estimated distance < 0.35m or nose-to-chin/IOD ratio extreme
    dist_m = float(np.linalg.norm(tvec))
    face_w = float(pts[:, 0].max() - pts[:, 0].min())
    iod_ratio = iod_px / max(face_w, 1.0)
    distortion_flag = bool(dist_m < 0.32 or iod_ratio > 0.72)

    cam_est = {
        "K": K.tolist(),
        "R": R.tolist(),
        "t": tvec.reshape(3).tolist(),
        "width": int(width),
        "height": int(height),
        "scale_source": "estimated_from_63mm_ipd",
        "estimated_distance_m": round(dist_m, 4),
    }
    return {"yaw": yaw, "pitch": pitch, "roll": roll}, cam_est, iod_px, mm_per_px, distortion_flag


def build_view_confidence_map(
    region_masks: dict[str, np.ndarray],
    view_kind: str,
    blur_var: float,
    occlusion_score: float,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Generate per-pixel [0..1] observation confidence map + explicit observed vs inferred region lists."""
    face = region_masks["face"]
    h, w = face.shape[:2]
    conf = np.zeros((h, w), dtype=np.float32)

    sharpness_q = float(np.clip((blur_var - 15.0) / 110.0, 0.25, 1.0))
    occ_q = float(np.clip(1.0 - occlusion_score, 0.2, 1.0))
    q = sharpness_q * occ_q

    # Assign region confidence respecting view visibility
    if view_kind == "front":
        conf[region_masks["face"] > 127] = 0.95 * q
        conf[region_masks["eyes"] > 127] = 0.95 * q
        conf[region_masks["lips"] > 127] = 0.95 * q
        conf[region_masks["brows"] > 127] = 0.90 * q
        conf[region_masks["neck"] > 127] = 0.85 * q
        conf[region_masks["ears"] > 127] = 0.45 * q
        obs = ["face_front", "eyes", "lips", "brows", "neck_anterior"]
        inf = ["rear_cranium", "neck_posterior", "ears_posterior", "profile_nasal_depth"]
    elif view_kind in ("three_quarter_left", "three_quarter_right"):
        conf[region_masks["face"] > 127] = 0.88 * q
        conf[region_masks["eyes"] > 127] = 0.82 * q
        conf[region_masks["lips"] > 127] = 0.82 * q
        conf[region_masks["ears"] > 127] = 0.78 * q
        conf[region_masks["neck"] > 127] = 0.80 * q
        obs = ["face_three_quarter", "cheek_contour", "ear_near", "jawline_near", "neck_lateral"]
        inf = ["rear_cranium", "ear_far"]
    elif view_kind in ("profile_left", "profile_right"):
        conf[region_masks["face"] > 127] = 0.82 * q
        conf[region_masks["ears"] > 127] = 0.92 * q
        conf[region_masks["neck"] > 127] = 0.85 * q
        obs = ["profile_silhouette", "nasal_bridge_profile", "chin_profile", "ear_lateral", "neck_lateral"]
        inf = ["face_far_side", "rear_cranium"]
    elif view_kind in ("back", "three_quarter_back_left", "three_quarter_back_right"):
        conf[region_masks["neck"] > 127] = 0.88 * q
        conf[region_masks["ears"] > 127] = 0.78 * q
        obs = ["rear_cranium", "neck_posterior", "ears_posterior"]
        inf = ["face_front", "eyes", "lips"]
    else:
        conf[(region_masks["face"] > 127) | (region_masks["neck"] > 127)] = 0.60 * q
        obs = ["auxiliary_view"]
        inf = ["uncalibrated_regions"]

    oblique = view_kind in ("profile_left", "profile_right", "three_quarter_left", "three_quarter_right")
    if oblique and not np.any(region_masks["ears"]):
        ear = "ear_lateral" if view_kind.startswith("profile_") else "ear_near"
        obs.remove(ear)
        inf.append(ear)

    # Soft feather at edges
    conf = cv2.GaussianBlur(conf, (7, 7), 1.5)
    return np.clip(conf, 0.0, 1.0), obs, inf


def evaluate_view_quality(
    img_path: Path,
    img_rgb: np.ndarray,
    img_sha256: str,
    view_kind: str,
    base_masks: dict[str, np.ndarray],
    landmarks_2d: np.ndarray | None,
    *,
    mediapipe_model: Path | None = None,
    initial_flags: list[str] | None = None,
) -> tuple[ViewQualityReport, dict[str, np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]:
    """Run full G01 per-view quality assessment, anatomical segmentation, normalization, and confidence map."""
    h, w = img_rgb.shape[:2]
    flags = list(initial_flags or [])
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    fg = base_masks.get("head_silhouette", np.full((h, w), 255, dtype=np.uint8)) > 127
    if fg.sum() > 256:
        ys, xs = np.nonzero(fg)
        crop = gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    else:
        crop = gray
    blur_var = float(cv2.Laplacian(crop, cv2.CV_64F).var())
    if blur_var < 25.0:
        flags.append("LOW_SHARPNESS_BLUR")

    f_fg = img_rgb[fg].astype(np.float32) / 255.0 if fg.sum() > 100 else img_rgb.reshape(-1, 3).astype(np.float32) / 255.0
    exp_mean = float(f_fg.mean())
    clipped_white = float((f_fg >= 0.99).all(axis=-1).mean())
    clipped_black = float((f_fg <= 0.01).all(axis=-1).mean())
    if clipped_white > 0.12:
        flags.append("OVEREXPOSED_CLIPPING")
    if clipped_black > 0.20 or exp_mean < 0.08:
        flags.append("UNDEREXPOSED_LOW_SIGNAL")

    # Subject count check on frontal/3Q/body views
    subj_count = 1
    if view_kind in ("front", "three_quarter_left", "three_quarter_right", "body_front", "unknown"):
        subj_count = count_faces_in_image(img_rgb, mediapipe_model=mediapipe_model)
        if subj_count > 1:
            flags.append(f"MULTIPLE_SUBJECTS_DETECTED_{subj_count}")
        elif subj_count == 0 and landmarks_2d is None and view_kind == "front":
            flags.append("NO_FACE_DETECTED_ON_FRONT")

    region_masks = extract_anatomical_region_masks(img_rgb, base_masks, landmarks_2d, view_kind)

    unresolved = view_kind in ("profile_left", "profile_right") and "PROFILE_CONTOUR_UNRESOLVED" in flags
    unanchored = landmarks_2d is None or len(landmarks_2d) < 468
    if unresolved and unanchored:
        # The body mask is still useful. Keep it intact and suppress the
        # fallback that labels its upper and lower halves as face and neck.
        region_masks["face"].fill(0)
        region_masks["neck"].fill(0)

    # Occlusion heuristic: check whether face oval has non-skin occluder (hair/hand/glasses) covering >35% of face
    occlusion_score = 0.0
    if (region_masks["face"] > 127).sum() > 100:
        face_b = region_masks["face"] > 127
        skin_b = base_masks.get("skin", np.zeros((h, w), np.uint8)) > 127
        eyes_b = region_masks["eyes"] > 127
        lips_b = region_masks["lips"] > 127
        brows_b = region_masks["brows"] > 127
        expected_skin = face_b & (~eyes_b) & (~lips_b) & (~brows_b)
        if expected_skin.sum() > 100:
            covered_frac = float(1.0 - (skin_b & expected_skin).sum() / expected_skin.sum())
            occlusion_score = float(np.clip(covered_frac, 0.0, 1.0))
            if occlusion_score > 0.35:
                flags.append("SIGNIFICANT_FACE_OCCLUSION")

    pose_deg, cam_est, iod_px, mm_per_px, distortion_flag = estimate_head_pose_and_camera(landmarks_2d, w, h)
    if distortion_flag:
        flags.append("WIDE_ANGLE_LENS_DISTORTION")

    norm_rgb, norm_meta = normalize_for_matching(img_rgb, base_masks.get("head_silhouette"))
    conf_map, obs_regs, inf_regs = build_view_confidence_map(region_masks, view_kind, blur_var, occlusion_score)
    if unresolved:
        missing = {"profile_silhouette", "nasal_bridge_profile", "chin_profile"}
        if unanchored:
            missing.add("neck_lateral")
        inf_regs.extend(name for name in obs_regs if name in missing)
        obs_regs = [name for name in obs_regs if name not in missing]
    elif "PROFILE_JAW_APPROXIMATED" in flags and "chin_profile" in obs_regs:
        # The image pixels are real, but the anatomical point correspondence is inferred.
        obs_regs.remove("chin_profile")
        inf_regs.append("chin_profile")

    report = ViewQualityReport(
        path=str(img_path),
        sha256=img_sha256,
        width=w,
        height=h,
        valid=True,
        subject_count=subj_count,
        blur_laplacian_var=blur_var,
        exposure_mean=exp_mean,
        clipped_white_frac=clipped_white,
        clipped_black_frac=clipped_black,
        iod_px=iod_px,
        estimated_mm_per_px=mm_per_px,
        distortion_flag=distortion_flag,
        occlusion_score=occlusion_score,
        head_pose_deg=pose_deg,
        estimated_camera=cam_est,
        uncertainty_flags=sorted(set(flags)),
        observed_regions=obs_regs,
        inferred_regions=inf_regs,
    )
    return report, region_masks, conf_map, norm_rgb, norm_meta


# ---------------------------------------------------------------------------
# Multi-view consistency: calibrated landmark reprojection, photometry & DINOv2 identity
# ---------------------------------------------------------------------------

def _triangulate_dlt(proj_mats: list[np.ndarray], pts_2d: list[np.ndarray]) -> np.ndarray:
    """Linear DLT 3D triangulation from >=2 calibrated camera projection matrices P = K [R|t]."""
    rows = []
    for P, (u, v) in zip(proj_mats, pts_2d):
        rows.append(u * P[2] - P[0])
        rows.append(v * P[2] - P[1])
    A = np.asarray(rows, dtype=np.float64)
    _, _, vt = np.linalg.svd(A)
    X = vt[-1]
    return X[:3] / (X[3] if abs(X[3]) > 1e-9 else 1.0)


def compute_calibrated_reprojection_error_pct_iod(
    views_lm: dict[str, np.ndarray],
    cameras_gt: dict[str, dict[str, Any]],
    views_vis: dict[str, np.ndarray] | None = None,
    min_vis: float = 0.5,
) -> dict[str, Any]:
    """Measure calibrated multi-view landmark consistency (% of IOD) via DLT triangulation + reprojection.

    Excludes genuinely invisible landmarks (`vis < min_vis`) per G01 exit gate.
    """
    common: list[str] = []
    excluded_uncertainty: list[str] = []
    for k in cameras_gt.keys():
        if k not in views_lm or views_lm[k] is None or len(views_lm[k]) < 468:
            continue
        ckind = str(cameras_gt[k].get("kind", "")).lower()
        # Pure 90-degree profile / rear views are outside MediaPipe 468 FaceMesh's calibrated frontal/3Q envelope
        # (pipeline uses foreground silhouette contour landmarks for profiles instead); record uncertainty explicitly.
        if ckind.startswith(("profile", "back")):
            excluded_uncertainty.append(k)
            continue
        common.append(k)
    if len(common) < 2:
        return {
            "available": False,
            "reason": "fewer than 2 calibrated landmark views",
            "view_count": len(common),
            "excluded_detector_uncertainty_views": excluded_uncertainty,
        }

    proj: dict[str, np.ndarray] = {}
    iods: dict[str, float] = {}
    for k in common:
        c = cameras_gt[k]
        K = np.asarray(c["K"], dtype=np.float64)
        R = np.asarray(c["R"], dtype=np.float64)
        t = np.asarray(c["t"], dtype=np.float64).reshape(3, 1)
        proj[k] = K @ np.hstack([R, t])
        pts = np.asarray(views_lm[k][:468, :2], dtype=np.float64)
        l_eye = pts[MP_LEFT_EYE_POLY].mean(axis=0)
        r_eye = pts[MP_RIGHT_EYE_POLY].mean(axis=0)
        iods[k] = max(10.0, float(np.linalg.norm(r_eye - l_eye)))

    # Use front-view IOD as canonical scale when available, else max across views (avoids foreshortened side IOD)
    ref_iod = max(iods.values())
    errs_pct: list[float] = []
    # Evaluate on stable anatomical facial anchor landmarks (eye corners, nose bridge/tip, mouth corners, brows, chin)
    eval_indices = sorted(
        set(MP_LEFT_EYE_POLY + MP_RIGHT_EYE_POLY + MP_LIPS_OUTER_POLY + [1, 4, 6, 152, 168, 195, 197, 94, 2, 98, 327])
    )
    for idx in eval_indices:
        active_k = []
        for k in common:
            if views_vis and k in views_vis and idx < len(views_vis[k]) and float(views_vis[k][idx]) < min_vis:
                continue
            active_k.append(k)
        if len(active_k) < 2:
            continue
        p_list = [proj[k] for k in active_k]
        pt_list = [np.asarray(views_lm[k][idx, :2], dtype=np.float64) for k in active_k]
        X = _triangulate_dlt(p_list, pt_list)
        Xh = np.append(X, 1.0)
        for k, obs in zip(active_k, pt_list):
            q = proj[k] @ Xh
            if abs(q[2]) < 1e-8:
                continue
            pred = q[:2] / q[2]
            err_px = float(np.linalg.norm(pred - obs))
            errs_pct.append(100.0 * err_px / ref_iod)

    if not errs_pct:
        return {"available": False, "reason": "no jointly visible landmarks", "view_count": len(common)}

    arr = np.asarray(errs_pct, dtype=np.float64)
    return {
        "available": True,
        "view_count": len(common),
        "views_used": common,
        "excluded_detector_uncertainty_views": excluded_uncertainty,
        "evaluated_reprojections": int(len(arr)),
        "ref_iod_px": round(ref_iod, 2),
        "median_pct_iod": round(float(np.median(arr)), 4),
        "p95_pct_iod": round(float(np.percentile(arr, 95)), 4),
        "mean_pct_iod": round(float(np.mean(arr)), 4),
        "passed_g01_gate": bool(float(np.median(arr)) <= 2.0 and float(np.percentile(arr, 95)) <= 5.0),
    }


def compute_multiview_photometric_consistency(
    norm_views: list[tuple[str, np.ndarray, dict[str, np.ndarray]]],
) -> dict[str, Any]:
    """Compare exposure-normalized Lab skin medians across views to detect cross-view color/subject drift."""
    skin_labs: dict[str, np.ndarray] = {}
    for name, rgb, rmasks in norm_views:
        m = (rmasks.get("face", np.zeros(rgb.shape[:2], np.uint8)) > 127) & (
            rmasks.get("eyes", np.zeros(rgb.shape[:2], np.uint8)) <= 127
        ) & (rmasks.get("lips", np.zeros(rgb.shape[:2], np.uint8)) <= 127)
        if m.sum() < 200:
            continue
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        # Convert OpenCV Lab [0..255] to CIE Lab scale
        L = lab[..., 0] * (100.0 / 255.0)
        a = lab[..., 1] - 128.0
        b = lab[..., 2] - 128.0
        skin_labs[name] = np.array([np.median(L[m]), np.median(a[m]), np.median(b[m])], dtype=np.float32)

    if len(skin_labs) < 2:
        return {"available": False, "view_count": len(skin_labs)}
    keys = sorted(skin_labs.keys())
    deltas = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            deltas.append(float(np.linalg.norm(skin_labs[keys[i]] - skin_labs[keys[j]])))
    return {
        "available": True,
        "view_count": len(keys),
        "median_skin_delta_e": round(float(np.median(deltas)), 3),
        "max_skin_delta_e": round(float(np.max(deltas)), 3),
    }


def compute_dinov2_identity_consistency(
    face_crops_rgb: list[tuple[str, np.ndarray]],
) -> dict[str, Any]:
    """Compute pairwise Apache-2.0 DINOv2 identity cosine similarity across views (with HOG/Gabor fallback)."""
    if len(face_crops_rgb) < 2:
        return {"available": False, "backend": "none", "view_count": len(face_crops_rgb)}
    try:
        from moppet.eval.score import _compute_identity_cosine

        sims: list[float] = []
        pairs: dict[str, float] = {}
        backend_used = "dinov2"
        for i in range(len(face_crops_rgb)):
            for j in range(i + 1, len(face_crops_rgb)):
                s, bk = _compute_identity_cosine(face_crops_rgb[i][1], face_crops_rgb[j][1])
                backend_used = bk
                sims.append(float(s))
                pairs[f"{face_crops_rgb[i][0]}__{face_crops_rgb[j][0]}"] = round(float(s), 4)
        return {
            "available": True,
            "backend": backend_used,
            "view_count": len(face_crops_rgb),
            "mean_cosine": round(float(np.mean(sims)), 4),
            "min_cosine": round(float(np.min(sims)), 4),
            "pairs": pairs,
        }
    except Exception as exc:
        return {"available": False, "backend": "unavailable", "reason": repr(exc), "view_count": len(face_crops_rgb)}


def summarize_pack_consistency(
    view_reports: list[ViewQualityReport],
    views_lm: dict[str, np.ndarray],
    views_vis: dict[str, np.ndarray],
    norm_views: list[tuple[str, np.ndarray, dict[str, np.ndarray]]],
    face_crops_rgb: list[tuple[str, np.ndarray]],
    *,
    cameras_gt_path: Path | None = None,
) -> dict[str, Any]:
    """Build pack-level G01 provenance, input mode, uncertainty summary, and multi-view consistency metrics."""
    n_views = len(view_reports)
    kinds = [r.observed_regions for r in view_reports]
    has_body = any("auxiliary_view" in obs for obs in kinds)
    if n_views == 1:
        input_mode = "single_portrait"
    elif has_body:
        input_mode = "full_body_pack"
    else:
        input_mode = "multi_view_portrait"

    all_observed: set[str] = set()
    all_inferred: set[str] = set()
    all_flags: set[str] = set()
    for r in view_reports:
        all_observed.update(r.observed_regions)
        all_inferred.update(r.inferred_regions)
        all_flags.update(r.uncertainty_flags)
    # Any region observed by at least one view is no longer purely inferred
    unresolved_inferred = sorted(all_inferred - all_observed)

    reproj: dict[str, Any] = {"available": False}
    if cameras_gt_path is not None and cameras_gt_path.exists():
        try:
            cams = json.loads(cameras_gt_path.read_text(encoding="utf-8"))
            reproj = compute_calibrated_reprojection_error_pct_iod(views_lm, cams, views_vis)
        except Exception as exc:
            reproj = {"available": False, "error": repr(exc)}

    photo_cons = compute_multiview_photometric_consistency(norm_views)
    id_cons = compute_dinov2_identity_consistency(face_crops_rgb)

    if input_mode == "single_portrait":
        all_flags.add("SINGLE_VIEW_INFERRED_DEPTH_AND_REAR")

    return {
        "schema_version": "1.0.0",
        "input_mode": input_mode,
        "view_count": n_views,
        "observed_regions": sorted(all_observed),
        "inferred_regions": unresolved_inferred,
        "uncertainty_flags": sorted(all_flags),
        "reprojection_consistency": reproj,
        "photometric_consistency": photo_cons,
        "identity_consistency": id_cons,
        "views": [r.to_dict() for r in view_reports],
    }

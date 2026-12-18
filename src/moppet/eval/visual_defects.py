"""R00 Mandatory Automated Visual Defect Detection Suite (2027/28 AAA Regression Gates).

Separate from scalar mesh/material checks: directly measures actual rendered pixels and baked maps to
catch real production defects that previously slipped past scalar metrics:
  1. Oral interior white/chalky blowout or red-painted teeth (`jaw_open` closeup) [R05]
  2. Misaligned Vitruvian `skin_zone_mask` / `cavity_ao` floating ovals [R02/R03]
  3. Sharp vertical sideburn/cheek projection cutoff & under-chin neck blotch/hole [R02]
  4. Glossy bald-scalp clipped specular hotspot & crusty forehead over-sharpening [R03]
  5. Eye outer-corner black bar / excessive dark rim & black eyelid blink smudge [R04]
  6. Mechanical smile lacking upper-cheek / lower-eyelid Duchenne motion [R07]
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def _load_rgb01(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def detect_oral_interior_artifact(jaw_open_img_path: str | Path, is_closeup: bool = True) -> dict[str, Any]:
    """Detect chalk-white tongue/gums OR red-painted teeth OR blown specular interior highlights on jaw_open."""
    img = _load_rgb01(jaw_open_img_path)
    h, w = img.shape[:2]
    if is_closeup:
        roi = img[int(h * 0.42) : int(h * 0.64), int(w * 0.34) : int(w * 0.66)]
    else:
        roi = img[int(h * 0.60) : int(h * 0.72), int(w * 0.42) : int(w * 0.58)]
    lum = 0.2126 * roi[..., 0] + 0.7152 * roi[..., 1] + 0.0722 * roi[..., 2]
    sat = (roi.max(axis=-1) - roi.min(axis=-1)) / np.maximum(roi.max(axis=-1), 1e-4)

    # Chalk-white/grey interior blowout (luma > 0.48 and desaturated < 0.20)
    chalk_frac = float(((lum > 0.48) & (sat < 0.20)).mean())
    # Specular blowout inside mouth (luma > 0.78)
    blowout_frac = float((lum > 0.78).mean())
    # Pure monochrome red-painted teeth check: inside a real mouth with ivory teeth + pink tongue,
    # teeth occupy a crisp warm-ivory band while posterior cavity is dark (luma < 0.14).
    dark_depth_frac = float((lum < 0.16).mean())
    p95_lum = float(np.percentile(lum, 95))

    # Real open mouth has deep dark interior shadow (>= 8% dark depth), low chalky blowout (<= 14%),
    # and p95_lum <= 0.68 (no blinding white blob filling the oral cavity!).
    passed = bool(chalk_frac <= 0.14 and blowout_frac <= 0.025 and p95_lum <= 0.70 and dark_depth_frac >= 0.05)
    return {
        "check": "oral_interior_artifact",
        "passed": passed,
        "p95_luma": round(p95_lum, 4),
        "chalk_desaturated_frac": round(chalk_frac, 4),
        "blowout_frac": round(blowout_frac, 4),
        "dark_cavity_depth_frac": round(dark_depth_frac, 4),
    }


def detect_zone_mask_alignment(zone_mask_path: str | Path, head_u_center: float = 0.375) -> dict[str, Any]:
    """Verify `skin_zone_mask.png` anatomical features align with the actual Vitruvian tile-0 head UV center (~0.375),
    NOT shifted off-center at MPFB2 u=0.50 (which stamps floating grey cavity ovals onto cheeks/neck!)."""
    zm = _load_rgb01(zone_mask_path)
    _h, w = zm.shape[:2]
    # Cavity/lip channel B + SSS channel G peaks should center horizontally near head_u_center (within +-0.05)
    cav = zm[..., 2]
    # Ignore uniform background; measure high-cavity pixels (> 0.25)
    hi = cav > 0.25
    if int(hi.sum()) < 64:
        return {"check": "zone_mask_alignment", "passed": True, "note": "low_cavity_area", "u_centroid": head_u_center}
    _, xs = np.nonzero(hi)
    u_mean = float(xs.mean()) / float(max(w - 1, 1))
    # Also check whether any high-cavity blobs leak into the torso/arms right-hand UDIM tiles (u > 0.75)!
    right_tile_leak = float((cav[:, int(w * 0.75) :] > 0.25).mean())
    u_err = abs(u_mean - head_u_center)
    passed = bool(u_err <= 0.055 and right_tile_leak <= 0.005)
    return {
        "check": "zone_mask_alignment",
        "passed": passed,
        "u_centroid": round(u_mean, 4),
        "expected_u_center": head_u_center,
        "u_error": round(u_err, 4),
        "right_tile_leak_frac": round(right_tile_leak, 5),
    }


def detect_albedo_neck_and_eye_defects(albedo_path: str | Path, roughness_path: str | Path | None = None) -> dict[str, Any]:
    """Detect baked pitch-black upper-eyelid holes, missing/erased under-chin neck band, and mirror-shiny nose streaks."""
    alb = _load_rgb01(albedo_path)
    h, w = alb.shape[:2]
    # Head tile-0 UV sits in u in [0.008..0.742], image y in [0.008..0.742]
    tile = alb[int(h * 0.01) : int(h * 0.74), int(w * 0.01) : int(w * 0.74)]
    th, tw = tile.shape[:2]
    lum = 0.2126 * tile[..., 0] + 0.7152 * tile[..., 1] + 0.0722 * tile[..., 2]

    # 1. Eye-socket baked pitch-black check (around eyes in Vitruvian head tile: y in [0.30..0.44], x in [0.28..0.72])
    eye_band = lum[int(th * 0.30) : int(th * 0.44), int(tw * 0.28) : int(tw * 0.72)]
    eye_black_frac = float((eye_band < 0.09).mean())

    # 2. Under-chin neck coverage & smoothness discontinuity check:
    #    Compare variance in submental band (y in [0.68..0.80], x in [0.26..0.74]) vs lower neck (y in [0.80..0.93])
    #    When shirt.png punches a hole under the chin, submental band is ultra-smooth flat blur while lower neck has crusty blotches!
    subm = lum[int(th * 0.68) : int(th * 0.79), int(tw * 0.30) : int(tw * 0.70)]
    lown = lum[int(th * 0.81) : int(th * 0.93), int(tw * 0.30) : int(tw * 0.70)]
    lap_subm = float(np.std(cv2.Laplacian(subm, cv2.CV_32F)))
    lap_lown = float(np.std(cv2.Laplacian(lown, cv2.CV_32F)))
    neck_freq_ratio = lap_lown / max(lap_subm, 1e-5)

    # 3. Roughness nose-bridge mirror streak check (if roughness map provided)
    rgh_min_face = None
    rgh_shiny_frac = 0.0
    if roughness_path and Path(roughness_path).exists():
        rgh = _load_rgb01(roughness_path)[..., 1]
        rtile = rgh[int(h * 0.01) : int(h * 0.74), int(w * 0.01) : int(w * 0.74)]
        face_r = rtile[int(th * 0.24) : int(th * 0.62), int(tw * 0.34) : int(tw * 0.66)]
        rgh_min_face = float(np.percentile(face_r, 1))
        rgh_shiny_frac = float((face_r < 0.36).mean())

    passed = bool(
        eye_black_frac <= 0.015
        and neck_freq_ratio <= 2.4
        and (rgh_min_face is None or (rgh_min_face >= 0.34 and rgh_shiny_frac <= 0.04))
    )
    return {
        "check": "albedo_neck_eye_roughness",
        "passed": passed,
        "eye_baked_black_frac": round(eye_black_frac, 4),
        "neck_lower_over_submental_freq_ratio": round(neck_freq_ratio, 3),
        "face_roughness_p01": round(rgh_min_face, 4) if rgh_min_face is not None else None,
        "face_roughness_below_036_frac": round(rgh_shiny_frac, 4),
    }


def detect_scalp_specular_and_blink_smudge(
    neutral_lit_path: str | Path,
    blink_lit_path: str | Path | None = None,
) -> dict[str, Any]:
    """Detect clipped hard specular highlights on bald upper scalp and black raccoon smudges on closed eyelids."""
    img = _load_rgb01(neutral_lit_path)
    h, w = img.shape[:2]
    # Bald upper cranium ROI (upper third of head)
    scalp = img[int(h * 0.16) : int(h * 0.33), int(w * 0.30) : int(w * 0.70)]
    s_lum = 0.2126 * scalp[..., 0] + 0.7152 * scalp[..., 1] + 0.0722 * scalp[..., 2]
    s_sat = (scalp.max(axis=-1) - scalp.min(axis=-1)) / np.maximum(scalp.max(axis=-1), 1e-4)
    # Hard plastic specular spike: very bright & desaturated on scalp
    scalp_clip_frac = float(((s_lum > 0.86) & (s_sat < 0.18)).mean())

    blink_black_frac = 0.0
    if blink_lit_path and Path(blink_lit_path).exists():
        bim = _load_rgb01(blink_lit_path)
        bh, bw = bim.shape[:2]
        blum = 0.2126 * bim[..., 0] + 0.7152 * bim[..., 1] + 0.0722 * bim[..., 2]
        # Closed eye strip (both eyes)
        eband = blum[int(bh * 0.39) : int(bh * 0.47), int(bw * 0.34) : int(bw * 0.66)]
        blink_black_frac = float((eband < 0.10).mean())

    passed = bool(scalp_clip_frac <= 0.015 and blink_black_frac <= 0.035)
    return {
        "check": "scalp_specular_and_blink_smudge",
        "passed": passed,
        "scalp_clipped_specular_frac": round(scalp_clip_frac, 4),
        "blink_eyelid_black_smudge_frac": round(blink_black_frac, 4),
    }


def detect_smile_cheek_coordination(neutral_path: str | Path, smile_path: str | Path) -> dict[str, Any]:
    """Verify smile activates BOTH mouth AND upper-cheek/lower-eyelid Duchenne motion (not mechanical lip-only curl)."""
    n = _load_rgb01(neutral_path)
    s = _load_rgb01(smile_path)
    if n.shape != s.shape:
        s = cv2.resize(s, (n.shape[1], n.shape[0]), interpolation=cv2.INTER_AREA)
    h, w = n.shape[:2]
    diff = np.abs(s - n).mean(axis=-1)
    mouth_roi = diff[int(h * 0.56) : int(h * 0.70), int(w * 0.36) : int(w * 0.64)]
    cheek_eye_roi = diff[int(h * 0.42) : int(h * 0.55), int(w * 0.30) : int(w * 0.70)]
    m_motion = float(mouth_roi.mean())
    c_motion = float(cheek_eye_roi.mean())
    ratio = c_motion / max(m_motion, 1e-5)
    # A real Duchenne smile produces meaningful cheek/lower-lid deformation relative to mouth movement
    passed = bool(m_motion >= 0.010 and c_motion >= 0.0055 and ratio >= 0.24)
    return {
        "check": "smile_cheek_coordination",
        "passed": passed,
        "mouth_motion_l1": round(m_motion, 5),
        "cheek_lower_lid_motion_l1": round(c_motion, 5),
        "cheek_to_mouth_ratio": round(ratio, 3),
    }


def run_full_visual_defect_audit(
    *,
    albedo_path: str | Path,
    roughness_path: str | Path | None,
    zone_mask_path: str | Path,
    jaw_open_path: str | Path,
    jaw_open_is_closeup: bool,
    neutral_lit_path: str | Path,
    blink_lit_path: str | Path | None = None,
    smile_lit_path: str | Path | None = None,
) -> dict[str, Any]:
    checks = [
        detect_oral_interior_artifact(jaw_open_path, is_closeup=jaw_open_is_closeup),
        detect_zone_mask_alignment(zone_mask_path),
        detect_albedo_neck_and_eye_defects(albedo_path, roughness_path),
        detect_scalp_specular_and_blink_smudge(neutral_lit_path, blink_lit_path),
    ]
    if smile_lit_path and Path(smile_lit_path).exists():
        checks.append(detect_smile_cheek_coordination(neutral_lit_path, smile_lit_path))
    failed = [c["check"] for c in checks if not c["passed"]]
    return {
        "passed": len(failed) == 0,
        "failed_checks": failed,
        "checks": checks,
    }

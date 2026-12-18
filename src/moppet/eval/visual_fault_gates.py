"""Next-Iteration Hard Visual & Asset Fault Gates (R00.1 -> R10.1).

Replaces feature-count-only checks with objective defect detectors that FAIL hard even when
polygon/morph counts or aggregate ratings pass. Used by both automated unit fault fixtures
and real candidate validation gates.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def check_webgpu_iris_shader_source(js_source: str) -> dict[str, Any]:
    """Audit WebGPU TSL iris shader math for UV-radius mismatch and black-disc pupil overflow."""
    errors: list[str] = []
    m_ir = re.search(r"iris_radius_uv\s*\?\?\s*([0-9.]+)", js_source)
    iris_r = float(m_ir.group(1)) if m_ir else None
    if iris_r is None:
        errors.append("missing_iris_radius_uv_default")
    elif iris_r > 0.22:
        errors.append(f"iris_radius_uv_2x_mismatch:{iris_r:.4f}>0.22(expected~0.1675_in_0_1_uv)")

    # Check whether max UI pupil slider (0.58) could consume >50% of the actual 0.1675 iris UV radius
    m_mul = re.search(r"pupilR\s*=\s*([^;]+);", js_source)
    max_pupil_ratio_of_true_iris: float | None = None
    if iris_r is not None and m_mul:
        expr = m_mul.group(1)
        m_f = re.search(r"\)\.mul\(([0-9.]+)\)", expr)
        m_hi = re.search(r"clamp\([^,]+,\s*[0-9.]+,\s*([0-9.]+)\)", expr)
        if m_f and m_hi and "mix(" not in expr:
            raw_r = iris_r * float(m_hi.group(1)) * float(m_f.group(1))
            max_pupil_ratio_of_true_iris = raw_r / 0.1675
            if max_pupil_ratio_of_true_iris > 0.48:
                errors.append(
                    f"pupil_black_disc_overflow:ratio={max_pupil_ratio_of_true_iris:.3f}>0.48_at_max_slider"
                )
        elif "mix(" in expr:
            m_mix = re.search(r"mix\(\s*float\(([0-9.]+)\)\s*,\s*float\(([0-9.]+)\)", expr)
            if m_mix:
                hi_phys = float(m_mix.group(2))
                max_pupil_ratio_of_true_iris = (iris_r * hi_phys) / 0.1675
                if max_pupil_ratio_of_true_iris > 0.48:
                    errors.append(f"pupil_max_ratio_exceeds_physical_limit:{max_pupil_ratio_of_true_iris:.3f}")

    return {
        "passed": len(errors) == 0,
        "iris_radius_uv": iris_r,
        "max_pupil_ratio_of_true_iris": round(max_pupil_ratio_of_true_iris, 4) if max_pupil_ratio_of_true_iris is not None else None,
        "errors": errors,
    }


def check_iris_texture_gate(iris_img_or_path: Path | np.ndarray) -> dict[str, Any]:
    """Validate iris_albedo.png: present, non-black iris annulus, legible color, distinct sclera."""
    errors: list[str] = []
    if isinstance(iris_img_or_path, (str, Path)):
        p = Path(iris_img_or_path)
        if not p.exists():
            return {"passed": False, "errors": ["missing_iris_albedo_map"]}
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(iris_img_or_path, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0

    if not np.all(np.isfinite(arr)) or arr.ndim != 3 or arr.shape[2] < 3:
        return {"passed": False, "errors": ["invalid_iris_texture_array"]}

    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xx / max(w - 1, 1)) - 0.5
    v = (yy / max(h - 1, 1)) - 0.5
    r = np.sqrt(u * u + v * v)

    lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    # True iris UV radius = 0.1675; pupil core < 0.055; mid-iris stroma annulus in [0.075, 0.142]; sclera in [0.22, 0.42]
    pupil_m = r < 0.045
    annulus_m = (r >= 0.075) & (r <= 0.142)
    sclera_m = (r >= 0.22) & (r <= 0.42)

    pupil_lum = float(np.median(lum[pupil_m])) if np.any(pupil_m) else 1.0
    ann_lum = float(np.median(lum[annulus_m])) if np.any(annulus_m) else 0.0
    ann_rgb = np.median(arr[annulus_m], axis=0) if np.any(annulus_m) else np.zeros(3, dtype=np.float32)
    sclera_lum = float(np.median(lum[sclera_m])) if np.any(sclera_m) else 0.0

    if pupil_lum > 0.12:
        errors.append(f"pupil_not_dark:{pupil_lum:.3f}>0.12")
    if ann_lum < 0.18:
        errors.append(f"iris_annulus_too_dark_black_disc:{ann_lum:.3f}<0.18")
    if sclera_lum < 0.55:
        errors.append(f"sclera_too_dark:{sclera_lum:.3f}<0.55")
    if sclera_lum - ann_lum < 0.10:
        errors.append(f"low_iris_sclera_contrast:{sclera_lum - ann_lum:.3f}<0.10")

    return {
        "passed": len(errors) == 0,
        "pupil_lum": round(pupil_lum, 4),
        "iris_annulus_lum": round(ann_lum, 4),
        "iris_annulus_rgb": [round(float(x), 4) for x in ann_rgb],
        "sclera_lum": round(sclera_lum, 4),
        "errors": errors,
    }


def check_skin_continuity_gate(skin_albedo: Path | np.ndarray) -> dict[str, Any]:
    """Detect flat constant-color shoulder/torso fill or abrupt neck-to-torso tonal seam on Vitruvian 4-tile UV."""
    errors: list[str] = []
    if isinstance(skin_albedo, (str, Path)):
        p = Path(skin_albedo)
        if not p.exists():
            return {"passed": False, "errors": ["missing_skin_albedo_map"]}
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(skin_albedo, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0

    h, w = arr.shape[:2]
    # Tile 1001 (head+neck) sits in [0.008..0.742] x [0.008..0.742]; Tile 1002 (torso/shoulders) sits in x=[0.77..0.97], y=[0.04..0.46]
    torso_patch = arr[int(h * 0.08) : int(h * 0.42), int(w * 0.78) : int(w * 0.96)]
    head_patch = arr[int(h * 0.22) : int(h * 0.52), int(w * 0.20) : int(w * 0.55)]
    torso_lum = 0.2126 * torso_patch[..., 0] + 0.7152 * torso_patch[..., 1] + 0.0722 * torso_patch[..., 2]
    head_lum = 0.2126 * head_patch[..., 0] + 0.7152 * head_patch[..., 1] + 0.0722 * head_patch[..., 2]

    torso_std = float(np.std(torso_lum))
    head_med = np.median(head_patch.reshape(-1, 3), axis=0)
    torso_med = np.median(torso_patch.reshape(-1, 3), axis=0)
    rgb_delta = float(np.linalg.norm(head_med - torso_med))

    if torso_std < 0.009:
        errors.append(f"flat_plastic_torso_shoulder_fill:std={torso_std:.5f}<0.009")
    if rgb_delta > 0.20:
        errors.append(f"abrupt_head_torso_color_seam:rgb_delta={rgb_delta:.4f}>0.20")

    return {
        "passed": len(errors) == 0,
        "torso_lum_std": round(torso_std, 5),
        "head_torso_rgb_delta": round(rgb_delta, 4),
        "head_lum_med": round(float(np.median(head_lum)), 4),
        "torso_lum_med": round(float(np.median(torso_lum)), 4),
        "errors": errors,
    }


def check_pbr_colorspace_and_channels_gate(
    normal_map: np.ndarray,
    roughness_map: np.ndarray,
    metallic_val: float = 0.0,
) -> dict[str, Any]:
    """Detect wrong normal color space (e.g. sRGB-crushed Z), out-of-range roughness, or metallic skin."""
    errors: list[str] = []
    n = np.asarray(normal_map, dtype=np.float32)
    if n.max() > 1.5:
        n = n / 255.0
    r = np.asarray(roughness_map, dtype=np.float32)
    if r.max() > 1.5:
        r = r / 255.0
    if not (np.all(np.isfinite(n)) and np.all(np.isfinite(r))):
        errors.append("non_finite_pbr_texels")
    else:
        b_med = float(np.median(n[..., 2]))
        if b_med < 0.75:
            errors.append(f"wrong_normal_colorspace_or_inverted_z:b_med={b_med:.3f}<0.75")
        r_med = float(np.median(r))
        if r_med < 0.22 or r_med > 0.90:
            errors.append(f"implausible_skin_roughness:med={r_med:.3f}")
    if metallic_val > 0.02:
        errors.append(f"non_dielectric_skin_metallic:{metallic_val:.3f}>0.02")
    return {"passed": len(errors) == 0, "errors": errors}


def check_runtime_binding_and_lid_gate(
    material_audit: dict[str, Any],
    blink_gap_mm: float,
    disconnected_unlisted_components: int = 0,
) -> dict[str, Any]:
    """Fail if skin/iris/cornea fell back to standard material, blink gap > 0.5 mm, or unexpected fragments exist."""
    errors: list[str] = []
    if blink_gap_mm > 0.50:
        errors.append(f"broken_eyelid_blink_closure:{blink_gap_mm:.3f}mm>0.50mm")
    if disconnected_unlisted_components > 0:
        errors.append(f"unexpected_disconnected_mesh_components:{disconnected_unlisted_components}")
    for row in material_audit.get("materials", []):
        mname = str(row.get("mesh", "")).lower()
        if any(k in mname for k in ("body", "skin", "iris", "cornea")) and row.get("isFallback"):
            errors.append(f"failed_shader_binding_fallback:{row.get('mesh')}")
    if int(material_audit.get("maxSamplersUsed", 0)) > 16:
        errors.append(f"sampler_budget_exceeded:{material_audit.get('maxSamplersUsed')}>16")
    return {"passed": len(errors) == 0, "errors": errors}


def check_certification_gate_honesty(
    goals_state: dict[str, dict[str, Any]],
    hard_defect_count: int,
    aggregate_score: float | None = None,
) -> dict[str, Any]:
    """Enforce that hard defects or blocked/failed mandatory goals ALWAYS block certification regardless of counts/ratings."""
    errors: list[str] = []
    if hard_defect_count > 0:
        errors.append(f"hard_defects_present:{hard_defect_count}")
    for gid, rec in goals_state.items():
        st = str(rec.get("status", "PENDING"))
        if st in ("FAILED", "REGRESSION", "BLOCKED", "PENDING", "IN_PROGRESS"):
            errors.append(f"incomplete_or_blocked_goal:{gid}={st}")
    certified = len(errors) == 0 and (aggregate_score is None or aggregate_score >= 9.0)
    return {
        "certified": certified,
        "disposition": "CERTIFIED" if certified else ("BLOCKED" if hard_defect_count == 0 else "FAILED"),
        "errors": errors,
    }


def check_aov_albedo_not_whiteout_gate(aov_albedo: Path | np.ndarray) -> dict[str, Any]:
    """Fail hard if WebGPU `aov_albedo` renders untextured/blown-out pure white (e.g. missing mat.map in debug override)."""
    errors: list[str] = []
    if isinstance(aov_albedo, (str, Path)):
        p = Path(aov_albedo)
        if not p.exists():
            return {"passed": False, "errors": ["missing_aov_albedo_render"]}
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(aov_albedo, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0

    if not np.all(np.isfinite(arr)) or arr.ndim != 3 or arr.shape[2] < 3:
        return {"passed": False, "errors": ["invalid_aov_albedo_array"]}

    h, w = arr.shape[:2]
    crop = arr[int(h * 0.24) : int(h * 0.72), int(w * 0.32) : int(w * 0.68)]
    lum = 0.2126 * crop[..., 0] + 0.7152 * crop[..., 1] + 0.0722 * crop[..., 2]
    med_lum = float(np.median(lum))
    whiteout_frac = float(np.mean(lum > 0.90))
    rgb_std = float(np.std(crop, axis=(0, 1)).mean())

    if med_lum > 0.85:
        errors.append(f"aov_albedo_whiteout_median:{med_lum:.4f}>0.85")
    if whiteout_frac > 0.45:
        errors.append(f"aov_albedo_whiteout_area:{whiteout_frac:.4f}>0.45")
    if rgb_std < 0.015:
        errors.append(f"aov_albedo_flat_untextured:{rgb_std:.5f}<0.015")

    return {
        "passed": len(errors) == 0,
        "face_med_lum": round(med_lum, 4),
        "whiteout_frac": round(whiteout_frac, 4),
        "face_rgb_std": round(rgb_std, 5),
        "errors": errors,
    }

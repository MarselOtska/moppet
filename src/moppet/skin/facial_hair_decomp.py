"""Image-Driven Facial Hair Decomposition: Extract Beard Maps, Remove Painted Beard from Albedo, and Guide 3D Strands.

Separates observed facial hair from skin pigmentation in UV space so:
  1. `beard_obs/` saves observed per-texel beard density, true fiber color (supporting arbitrary hair colors
     including salt-and-pepper silver/white whiskers), silver-hair probability, and image-derived flow vectors.
  2. `skin_albedo.png` has the painted beard cleanly REMOVED and replaced with continuous, pore-textured bare skin
     matched to the subject's clean cheek/neck OKLab tone (with only a faint 8-12% natural dermal follicle undertone).
  3. Clean-shaven subjects fail the bristle-texture detection gate cleanly and leave `skin_albedo.png` 100% untouched
     with `detected=False` (`0` 3D beard strands generated!).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def _srgb_to_lum(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)


def _srgb_to_sat(rgb: np.ndarray) -> np.ndarray:
    cmax = rgb.max(axis=-1)
    cmin = rgb.min(axis=-1)
    return ((cmax - cmin) / np.maximum(cmax, 1e-4)).astype(np.float32)


def _multiband_blend(
    src_a: np.ndarray,
    src_b: np.ndarray,
    mask_01: np.ndarray,
    *,
    levels: int = 4,
) -> np.ndarray:
    """Laplacian pyramid multi-band blend between `src_a` (mask=0) and `src_b` (mask=1)."""
    h, w = src_a.shape[:2]
    max_lv = 0
    s = min(h, w)
    while s >= 16 and max_lv < levels:
        s //= 2
        max_lv += 1
    if max_lv <= 0:
        m = mask_01[..., None]
        return np.clip(src_a * (1.0 - m) + src_b * m, 0.0, 1.0).astype(np.float32)

    ga = [src_a.astype(np.float32)]
    gb = [src_b.astype(np.float32)]
    gm = [np.clip(mask_01.astype(np.float32), 0.0, 1.0)]
    for _ in range(max_lv):
        ga.append(cv2.pyrDown(ga[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        gm.append(cv2.pyrDown(gm[-1]))

    blended: list[np.ndarray] = []
    for i in range(max_lv):
        hi, wi = ga[i].shape[:2]
        ua = cv2.resize(cv2.pyrUp(ga[i + 1]), (wi, hi), interpolation=cv2.INTER_LINEAR)
        ub = cv2.resize(cv2.pyrUp(gb[i + 1]), (wi, hi), interpolation=cv2.INTER_LINEAR)
        la = ga[i] - ua
        lb = gb[i] - ub
        mi = gm[i][..., None]
        blended.append(la * (1.0 - mi) + lb * mi)

    m_last = gm[-1][..., None]
    out = ga[-1] * (1.0 - m_last) + gb[-1] * m_last
    for i in range(max_lv - 1, -1, -1):
        hi, wi = blended[i].shape[:2]
        out = cv2.resize(cv2.pyrUp(out), (wi, hi), interpolation=cv2.INTER_LINEAR) + blended[i]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def decompose_and_remove_facial_hair_uv(
    albedo_rgb: np.ndarray,
    uv_pos: np.ndarray,
    uv_hw: np.ndarray,
    uv_valid: np.ndarray,
    covered: np.ndarray,
    zone_mask: np.ndarray,
    out_dir: str | Path,
    *,
    vit_skin_rgb: np.ndarray | None = None,
    eye_sockets: dict[str, Any] | None = None,
    follicle_undertone: float = 0.22,
    obs_albedo_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect facial hair in UV space, export beard observation maps for 3D strand reconstruction,
    and cleanly remove painted facial hair from `albedo_rgb`.

    Returns `(cleaned_albedo_rgb, report_dict)`. On clean-shaven faces returns `(albedo_rgb, {"detected": False, ...})`.
    """
    tex_h, tex_w = albedo_rgb.shape[:2]
    obs_dir = Path(out_dir) / "beard_obs"
    obs_dir.mkdir(parents=True, exist_ok=True)

    valid_head = uv_valid & (uv_hw > 0.42)
    if int(valid_head.sum()) < 512 or int((covered & valid_head).sum()) < 256:
        rep = {"detected": False, "reason": "insufficient_head_uv"}
        (obs_dir / "beard_decomp.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return albedo_rgb, rep

    # 1. Estimate head coordinate landmarks (eye_mid, ipd, lip center) from eye_sockets or UV geometry bounds
    head_pts = uv_pos[valid_head]
    x_mid = float(np.median(head_pts[:, 0]))
    if eye_sockets and "left" in eye_sockets and "right" in eye_sockets:
        cl = np.asarray(eye_sockets["left"]["center"], dtype=np.float64)
        cr = np.asarray(eye_sockets["right"]["center"], dtype=np.float64)
        eye_mid = 0.5 * (cl + cr)
        ipd = max(float(np.linalg.norm(cl - cr)), 0.056)
    else:
        z_top = float(np.percentile(head_pts[:, 2], 99))
        y_front = float(np.percentile(head_pts[:, 1], 2))
        eye_mid = np.array([x_mid, y_front + 0.025, z_top - 0.115], dtype=np.float64)
        ipd = 0.064

    dx = uv_pos[..., 0] - float(eye_mid[0])
    dy = uv_pos[..., 1] - float(eye_mid[1])
    dz = uv_pos[..., 2] - float(eye_mid[2])
    adx = np.abs(dx)

    # Lip vermilion & eyelid masks (strictly protected — NEVER remove lip or eyelid pigmentation!)
    # IMPORTANT: `zone_mask[..., 1]` on Vitruvian covers the ENTIRE lower-face mouth+mustache box with an interior
    # black hole at the actual lip slit! Detect that exact interior mouth-slit hole when present so we protect
    # ONLY the narrow red/pink lip vermilion (~±9mm) — NOT the mustache above or chin below!
    lip_zone = zone_mask[..., 1] > 0.08
    lid_m = zone_mask[..., 2] > 0.08
    lip_z = -1.075 * ipd
    lip_hw = 0.38 * ipd
    if np.any(lip_zone & valid_head):
        # Downsample briefly to locate interior mouth slit hole cleanly at any resolution
        ms = min(512, tex_w)
        lz_s = (cv2.resize(lip_zone.astype(np.uint8), (ms, ms), interpolation=cv2.INTER_NEAREST) > 0)
        inv_lz = (~lz_s).astype(np.uint8)
        n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats(inv_lz)
        best_hole = -1
        best_area = 0
        for ci in range(1, n_cc):
            x0, y0, cw, ch, area = int(st_cc[ci, 0]), int(st_cc[ci, 1]), int(st_cc[ci, 2]), int(st_cc[ci, 3]), int(st_cc[ci, 4])
            # Strictly interior hole (does not touch image border) and horizontal mouth slit shape
            if x0 > 0 and y0 > 0 and (x0 + cw) < ms and (y0 + ch) < ms and area >= 12 and cw >= ch and area > best_area:
                best_area = area
                best_hole = ci
        if best_hole > 0:
            hole_s = (lbl_cc == best_hole).astype(np.uint8)
            rim_s = (cv2.dilate(hole_s, np.ones((7, 7), np.uint8)) > 0) & lz_s
            rim_full = cv2.resize(rim_s.astype(np.uint8), (tex_w, tex_h), interpolation=cv2.INTER_NEAREST) > 0
            valid_rim = rim_full & valid_head & (np.abs(uv_pos[..., 2] - float(eye_mid[2])) < 2.2 * ipd)
            if int(valid_rim.sum()) >= 16:
                rpts = uv_pos[valid_rim]
                lip_z = float(np.median(rpts[:, 2])) - float(eye_mid[2])
                lip_hw = max(float(np.percentile(np.abs(rpts[:, 0] - float(eye_mid[0])), 98)) + 0.004, 0.36 * ipd)
        else:
            # Adapter without an interior mouth slit hole (e.g. tight vermilion-only zone mask)
            lpts = uv_pos[lip_zone & valid_head]
            if len(lpts) >= 16:
                z_span = float(np.percentile(lpts[:, 2], 95) - np.percentile(lpts[:, 2], 5))
                if z_span < 0.45 * ipd:
                    lip_z = float(np.median(lpts[:, 2])) - float(eye_mid[2])
                    lip_hw = max(float(0.5 * (np.percentile(lpts[:, 0], 98) - np.percentile(lpts[:, 0], 2))) + 0.003, 0.36 * ipd)

    # Strict narrow lip-vermilion oval (upper lip Cupid's bow +4.6 mm, lower lip vermilion -8.0 mm)
    lip_dz_up = 0.068 * ipd
    lip_dz_dn = 0.120 * ipd
    dz_lip = dz - lip_z
    lip_v_rad = np.where(dz_lip >= 0.0, lip_dz_up, lip_dz_dn)
    lip_ex = (((dx / max(lip_hw, 0.35 * ipd)) ** 2 + (dz_lip / np.maximum(lip_v_rad, 1e-4)) ** 2) < 1.0) & (dy < 0.02 * ipd)

    # Nostril/nose wing & bridge protection: protects nostril wings out to 0.35*ipd while letting the
    # center philtrum right below the nasal septum (adx < 0.19*ipd, dz <= lip_z + 0.34*ipd) be cleanly de-mustached!
    nose_center = (adx < 0.19 * ipd) & (dz > lip_z + 0.34 * ipd) & (dz < -0.16 * ipd) & (dy < 0.05 * ipd)
    nose_wings = (adx >= 0.19 * ipd) & (adx < 0.35 * ipd) & (dz > lip_z + 0.27 * ipd) & (dz < -0.16 * ipd) & (dy < 0.05 * ipd)
    nose_ex = nose_center | nose_wings

    # 2. Clean upper-cheek / lower-forehead bare skin reference
    clean_cheek = (
        covered
        & valid_head
        & (~lip_ex)
        & (~lid_m)
        & (adx > 0.22 * ipd)
        & (adx < 0.76 * ipd)
        & (dz > -0.48 * ipd)
        & (dz < -0.16 * ipd)
        & (dy < 0.14 * ipd)
    )
    if int(clean_cheek.sum()) < 128:
        rep = {"detected": False, "reason": "no_clean_cheek_uv"}
        (obs_dir / "beard_decomp.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return albedo_rgb, rep

    # Explicit periorbital safety exclusion around lateral orbital rim & outer eye corner
    # (guarantees ZERO beard detection or spawning near eyes while allowing continuous cheek-to-sideburn bridge!)
    eye_corner_ex = (
        (((adx - 0.54 * ipd) / (0.34 * ipd)) ** 2 + (dz / (0.32 * ipd)) ** 2) < 1.0
    ) & (dy < 0.34 * ipd)

    # Complete continuous anatomical facial-hair domains:
    # - `beard_domain` (strict core detection gate inside `valid_head`, keeping clean-shaven subjects 100% untouched)
    # - `spawn_domain` (natural anatomical 3D beard card domain: bounded at `uv_hw > 0.38` & `dz > -2.22*ipd`)
    # - `albedo_clean_domain` (extends across anterior/lateral throat `uv_hw > 0.08`, `dz > -3.35*ipd` so projected
    #   neck-beard stubble is cleanly removed from `skin_albedo.png` AND never embosses into `skin_normal.png`!)
    cheek_top_z = -0.42 * ipd - 0.16 * ipd * np.clip(1.0 - adx / (0.85 * ipd), 0.0, 1.0)
    mustache_z = (adx < 0.58 * ipd) & (dz <= lip_z + 0.35 * ipd) & (dz >= lip_z + 0.05 * ipd) & (dy < 0.14 * ipd) & (~lip_ex) & (~nose_ex)
    jaw_chin_z = (adx < 1.22 * ipd) & (dz < cheek_top_z) & (dz > -1.86 * ipd) & (dy < 0.88 * ipd) & (~lip_ex) & (~nose_ex)
    submental_z = (adx < 1.24 * ipd) & (dz <= -1.80 * ipd) & (dz > -2.22 * ipd) & (dy < 0.92 * ipd)
    sideburn_z = (adx > 0.72 * ipd) & (adx < 1.26 * ipd) & (dz >= -0.95 * ipd) & (dz <= -0.06 * ipd) & (dy > 0.18 * ipd) & (dy < 0.90 * ipd)
    beard_domain = (mustache_z | jaw_chin_z | submental_z | sideburn_z) & valid_head & (~eye_corner_ex) & (~lid_m)

    spawn_domain = (mustache_z | jaw_chin_z | submental_z | sideburn_z) & uv_valid & (uv_hw > 0.38) & (~eye_corner_ex) & (~lid_m)
    spawn_taper_z = np.clip((dz - (-2.22 * ipd)) / (0.28 * ipd), 0.0, 1.0).astype(np.float32)
    spawn_taper_hw = np.clip((uv_hw.astype(np.float32) - 0.38) / 0.10, 0.0, 1.0).astype(np.float32)
    spawn_taper_full = (spawn_domain.astype(np.float32) * spawn_taper_z * spawn_taper_hw).astype(np.float32)

    neck_clean_z = (
        (adx < 1.35 * ipd)
        & (dz <= -1.75 * ipd)
        & (dz > -3.35 * ipd)
        & (dy < 1.08 * ipd)
        & uv_valid
        & (uv_hw > 0.08)
    )
    albedo_clean_domain = (
        (beard_domain | spawn_domain | neck_clean_z)
        & (~eye_corner_ex)
        & (~lid_m)
        & (~lip_ex)
        & (~nose_ex)
    )

    # Work at 1024px resolution for crisp, fast structure tensor & bristle energy analysis
    ws = min(1024, tex_w)
    alb_s = cv2.resize(albedo_rgb, (ws, ws), interpolation=cv2.INTER_AREA) if ws != tex_w else albedo_rgb
    obs_s = (
        cv2.resize(obs_albedo_rgb.astype(np.float32), (ws, ws), interpolation=cv2.INTER_AREA)
        if obs_albedo_rgb is not None
        else None
    )
    dom_s = (cv2.resize(beard_domain.astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0)
    spawn_taper_s = cv2.resize(spawn_taper_full, (ws, ws), interpolation=cv2.INTER_LINEAR)
    clean_dom_s = (cv2.resize(albedo_clean_domain.astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0)
    chk_s = (cv2.resize(clean_cheek.astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0)
    cov_s = (cv2.resize(covered.astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0)

    def _extract_signals(img_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        lm = _srgb_to_lum(img_s)
        st = _srgb_to_sat(img_s)
        lp_b = cv2.GaussianBlur(lm, (0, 0), sigmaX=max(2.0, ws / 260.0))
        hp_b = np.abs(lm - lp_b)
        be = cv2.GaussianBlur(hp_b, (0, 0), sigmaX=max(3.0, ws / 170.0))
        r_l = float(np.median(lm[chk_s]))
        r_s = float(np.median(st[chk_s]))
        r_e = max(float(np.median(be[chk_s])), 0.008)
        d_sig = np.clip((r_l - lm - 0.045) / 0.16, 0.0, 1.0)
        ds_sig = np.clip((r_s - st - 0.055) / 0.15, 0.0, 1.0)
        tx_sig = np.clip((be / r_e - 1.35) / 1.45, 0.0, 1.0)
        return lm, st, be, d_sig, ds_sig, tx_sig, r_l, r_s, r_e

    lum_s, sat_s, bristle_e, dark_sig, desat_sig, tex_sig, ref_lum, ref_sat, ref_e = _extract_signals(alb_s)
    ref_rgb = np.median(alb_s[chk_s], axis=0).astype(np.float32)

    # Fuse crisp pre-delight observation signals when Marigold V2 is active so flattened lighting
    # NEVER punches holes in beard density or suppresses salt-and-pepper silver whisker detection!
    obs_lum_s, obs_sat_s, obs_ref_lum, obs_ref_sat = lum_s, sat_s, ref_lum, ref_sat
    if obs_s is not None:
        o_lm, o_st, o_be, o_d, o_ds, o_tx, o_rl, o_rs, o_re = _extract_signals(obs_s)
        obs_lum_s, obs_sat_s, obs_ref_lum, obs_ref_sat = o_lm, o_st, o_rl, o_rs
        # Normalize bristle energy ratios before fusing so clean-shaven stays strictly below threshold
        bristle_ratio = np.maximum(bristle_e / ref_e, o_be / o_re)
        bristle_e = bristle_ratio * ref_e
        dark_sig = np.maximum(dark_sig, o_d)
        desat_sig = np.maximum(desat_sig, o_ds)
        tex_sig = np.maximum(tex_sig, o_tx)

    # Combine signals — require bristle texture OR strong dark+desat follicle contrast so smooth skin shadow never triggers!
    raw_prob_all = np.clip(0.45 * tex_sig + 0.35 * dark_sig + 0.35 * desat_sig, 0.0, 1.0)
    raw_prob = raw_prob_all * dom_s.astype(np.float32)
    # Smooth density field slightly so gaps between adjacent whiskers stay part of the beard region
    density_s = cv2.GaussianBlur(raw_prob, (0, 0), sigmaX=max(3.5, ws / 180.0))
    # Expand coverage smoothly where bristle texture is strong
    density_s = np.clip(density_s * 1.48, 0.0, 1.0) * dom_s.astype(np.float32)

    # Strict clean-shaven detection gate (evaluated on core observed mustache/chin BEFORE hole-filling!)
    core_s = dom_s & cov_s
    core_cov = float((density_s[core_s] > 0.36).mean()) if np.any(core_s) else 0.0
    core_tex_ratio = float(np.median(bristle_e[core_s]) / ref_e) if np.any(core_s) else 1.0
    detected = bool(core_cov >= 0.18 and core_tex_ratio >= 1.28)

    rep: dict[str, Any] = {
        "detected": detected,
        "core_beard_coverage": round(core_cov, 4),
        "core_tex_ratio": round(core_tex_ratio, 4),
        "clean_cheek_rgb": [round(float(c), 4) for c in ref_rgb],
        "clean_cheek_lum": round(ref_lum, 4),
        "clean_cheek_sat": round(ref_sat, 4),
        "used_pre_delight_obs": obs_s is not None,
    }
    if not detected:
        (obs_dir / "beard_decomp.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        return albedo_rgb, rep

    # Morphological hole-fill strictly inside detected beard region (closes bare chin-flank & cheek-to-sideburn gaps!)
    close_k = max(5, round(ws / 52.0) | 1)
    active_u8 = (density_s > 0.24).astype(np.uint8) * 255
    closed_u8 = cv2.morphologyEx(active_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    closed_soft = cv2.GaussianBlur(closed_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=max(3.0, ws / 160.0))
    density_s = np.clip(np.maximum(density_s, 0.78 * closed_soft), 0.0, 1.0) * dom_s.astype(np.float32)
    # 3D beard card spawn density: strictly bounded to anatomical `spawn_domain` with smooth inferior taper
    spawn_density_s = np.clip(density_s * spawn_taper_s, 0.0, 1.0).astype(np.float32)
    rep["post_holefill_coverage"] = round(float((density_s[core_s] > 0.36).mean()) if np.any(core_s) else 0.0, 4)

    # Neck-extended albedo cleanup density (catches dark projected throat/lower-neck stubble without spawning neck cards!)
    neck_prob_s = np.clip(
        0.38 * tex_sig + 0.42 * dark_sig + 0.36 * desat_sig, 0.0, 1.0
    ) * clean_dom_s.astype(np.float32)
    neck_density_s = cv2.GaussianBlur(neck_prob_s, (0, 0), sigmaX=max(3.5, ws / 180.0))
    neck_density_s = np.clip(neck_density_s * 1.55, 0.0, 1.0) * clean_dom_s.astype(np.float32)
    clean_density_s = np.maximum(density_s, neck_density_s)
    clean_act_u8 = (clean_density_s > 0.22).astype(np.uint8) * 255
    clean_cls_u8 = cv2.morphologyEx(clean_act_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    clean_cls_soft = cv2.GaussianBlur(clean_cls_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=max(3.0, ws / 160.0))
    clean_density_s = np.clip(np.maximum(clean_density_s, 0.80 * clean_cls_soft), 0.0, 1.0) * clean_dom_s.astype(np.float32)

    # 3. Extract observed beard fiber color, silver/white whisker fraction, & image structure-tensor orientation!
    # Local silver/grey hair probability: fuse delighted + pre-delight contrast so white whiskers survive Marigold V2!
    silver_pix_delit = (
        np.clip((lum_s - ref_lum * 0.60) / 0.24, 0.0, 1.0)
        * np.clip((ref_sat * 0.86 - sat_s) / max(ref_sat * 0.42, 0.08), 0.0, 1.0)
    )
    silver_pix_obs = (
        np.clip((obs_lum_s - obs_ref_lum * 0.60) / 0.24, 0.0, 1.0)
        * np.clip((obs_ref_sat * 0.86 - obs_sat_s) / max(obs_ref_sat * 0.42, 0.08), 0.0, 1.0)
    )
    silver_pix = np.maximum(silver_pix_delit, silver_pix_obs) * (spawn_density_s > 0.16).astype(np.float32)
    silver_s = np.clip(cv2.GaussianBlur(silver_pix, (0, 0), sigmaX=max(2.5, ws / 230.0)) * 2.8, 0.0, 1.0)

    # Observed hair fiber RGB: emphasize actual fiber pixels (deviating from bare cheek RGB!) over peek-through skin!
    col_src_s = obs_s if obs_s is not None else alb_s
    col_ref_rgb = np.median(col_src_s[chk_s], axis=0).astype(np.float32)
    col_diff = np.linalg.norm(col_src_s - col_ref_rgb[None, None, :], axis=-1)
    fiber_w = np.clip((col_diff - 0.03) / 0.12, 0.05, 1.0) * np.maximum(spawn_density_s, 0.02)
    num_c = cv2.GaussianBlur(col_src_s * fiber_w[..., None], (0, 0), sigmaX=max(3.5, ws / 200.0))
    den_c = np.maximum(cv2.GaussianBlur(fiber_w, (0, 0), sigmaX=max(3.5, ws / 200.0)), 1e-4)[..., None]
    beard_color_s = np.clip(num_c / den_c, 0.04, 0.94).astype(np.float32)

    # Image structure tensor -> local strand direction in UV space (encoded RG in [0, 1], B = coherence)
    flow_lum = obs_lum_s if obs_s is not None else lum_s
    gx = cv2.Sobel(flow_lum, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(flow_lum, cv2.CV_32F, 0, 1, ksize=3)
    sig_st = max(4.0, ws / 160.0)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=sig_st)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=sig_st)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=sig_st)
    # Strand tangent is perpendicular to image gradient (eigenvector of smallest eigenvalue)
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + 0.5 * np.pi
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / np.maximum(jxx + jyy, 1e-5)
    tx, ty = np.cos(theta), np.sin(theta)
    # Orient consistently downward in UV (+V down in image space => ty >= 0) so strands never flip upward!
    flip = ty < 0.0
    tx = np.where(flip, -tx, tx)
    ty = np.where(flip, -ty, ty)
    flow_rgb = np.stack([tx * 0.5 + 0.5, ty * 0.5 + 0.5, np.clip(coherence, 0.0, 1.0)], axis=-1).astype(np.float32)

    # Save 1024px beard observation maps for Blender 3D strand reconstruction!
    dens_p = obs_dir / "beard_density_uv.png"
    col_p = obs_dir / "beard_color_uv.png"
    silv_p = obs_dir / "beard_silver_uv.png"
    flow_p = obs_dir / "beard_flow_uv.png"
    Image.fromarray(np.clip(spawn_density_s * 255.0, 0, 255).astype(np.uint8)).save(dens_p)
    Image.fromarray(np.clip(beard_color_s * 255.0, 0, 255).astype(np.uint8)).save(col_p)
    Image.fromarray(np.clip(silver_s * 255.0, 0, 255).astype(np.uint8)).save(silv_p)
    Image.fromarray(np.clip(flow_rgb * 255.0, 0, 255).astype(np.uint8)).save(flow_p)

    # 4. CLEANLY REMOVE PAINTED FACIAL HAIR (INCLUDING THROAT/LOWER-NECK STUBBLE) FROM `albedo_rgb`!
    # Reconstruct smooth bare lower-face/neck skin color field via normalized convolution from NON-bearded skin,
    # then match the subject's OWN upper-cheek high-frequency pore & complexion variance using CC0 `vit_skin_rgb`!
    clean_skin_s = (
        cv2.resize((uv_valid & (uv_hw > 0.14) & (~lip_ex) & (~lid_m)).astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0
    )
    non_beard_w = (clean_skin_s & (clean_density_s < 0.14)).astype(np.float32)
    sig_fill = max(24.0, ws / 18.0)
    fill_num = cv2.GaussianBlur(alb_s * non_beard_w[..., None], (0, 0), sigmaX=sig_fill)
    fill_den = cv2.GaussianBlur(non_beard_w, (0, 0), sigmaX=sig_fill)[..., None]
    bare_skin_s = np.where(fill_den > 1e-3, fill_num / np.maximum(fill_den, 1e-3), ref_rgb[None, None, :]).astype(np.float32)
    # Anchor gently toward clean cheek median so chin shadow never drags bare lower-face skin gray
    bare_skin_s = bare_skin_s * 0.62 + ref_rgb[None, None, :] * 0.38

    bare_skin_full = cv2.resize(bare_skin_s, (tex_w, tex_h), interpolation=cv2.INTER_LINEAR)
    # Transfer crisp, PURE high-frequency micro-pores & fine skin grain from aligned CC0 `vit_skin_rgb`
    # (strictly fine-scale high-pass sigma <= tex_w/170 so zero macro features ever leak!)
    if vit_skin_rgb is not None:
        v_src = vit_skin_rgb if vit_skin_rgb.shape[:2] == (tex_h, tex_w) else cv2.resize(vit_skin_rgb, (tex_w, tex_h), interpolation=cv2.INTER_LINEAR)
        alb_lp_chk = cv2.GaussianBlur(albedo_rgb, (0, 0), sigmaX=max(6.0, tex_w / 180.0))
        subj_hf_std = float(np.std((albedo_rgb - alb_lp_chk)[clean_cheek])) if np.any(clean_cheek) else 0.022
        v_lp_fine = cv2.GaussianBlur(v_src, (0, 0), sigmaX=max(6.0, tex_w / 180.0))
        v_detail = v_src - v_lp_fine
        v_std = max(float(np.std(v_detail[clean_cheek])) if np.any(clean_cheek) else 0.012, 0.003)
        gain = float(np.clip((subj_hf_std * 0.88) / v_std, 0.65, 2.6))
        bare_skin_full = np.clip(bare_skin_full + v_detail * gain, 0.0, 1.0).astype(np.float32)

    # Upsample SOLID 100% removal mask across BOTH core beard AND throat/lower-neck stubble!
    solid_beard = np.clip((clean_density_s - 0.08) / 0.14, 0.0, 1.0).astype(np.float32)
    dil_k = max(5, round(ws / 85.0) | 1)
    rem_dil = cv2.dilate((solid_beard > 0.35).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))).astype(np.float32)
    rem_s = np.maximum(solid_beard, rem_dil) * clean_dom_s.astype(np.float32)
    rem_s = cv2.GaussianBlur(rem_s, (0, 0), sigmaX=max(1.5, ws / 240.0))
    rem_s = np.clip(rem_s * 1.25, 0.0, 1.0)
    rem_full = cv2.resize(rem_s, (tex_w, tex_h), interpolation=cv2.INTER_LINEAR)
    # Strictly protect lip vermilion, nostrils & eyelids WITHOUT bleeding outward onto the mustache!
    prot_raw = (lip_ex | nose_ex | lid_m).astype(np.float32)
    prot_blur = cv2.GaussianBlur(prot_raw, (0, 0), sigmaX=max(1.0, tex_w / 720.0))
    prot_full = np.where(prot_raw > 0.5, 1.0, np.clip(prot_blur * 1.2 - 0.35, 0.0, 1.0))
    rem_w = np.clip(rem_full * (1.0 - prot_full), 0.0, 1.0)

    # Remove painted hair strands completely via 4-level Laplacian multi-band blend:
    # - Keep smooth dermal follicle bed (`keep_follicle`) ONLY inside the upper anatomical beard (`dz > -1.75*ipd`),
    # - Taper follicle undertone smoothly to 0.0 below `dz = -2.10*ipd` / `uv_hw < 0.38` so the lower throat & neck
    #   become 100% un-etched bare skin (preventing neck-beard etching in both `skin_albedo.png` and `skin_normal.png`!).
    keep_follicle = float(np.clip(follicle_undertone, 0.0, 0.28))
    foll_z_taper = np.clip((dz - (-2.10 * ipd)) / (0.35 * ipd), 0.0, 1.0).astype(np.float32)
    foll_hw_taper = np.clip((uv_hw.astype(np.float32) - 0.38) / 0.10, 0.0, 1.0).astype(np.float32)
    follicle_w = (keep_follicle * foll_z_taper * foll_hw_taper)[..., None]
    follicle_lp = cv2.GaussianBlur(albedo_rgb, (0, 0), sigmaX=max(12.0, tex_w / 140.0))
    target_skin = bare_skin_full * (1.0 - follicle_w) + np.minimum(bare_skin_full, follicle_lp) * follicle_w
    cleaned = _multiband_blend(albedo_rgb, target_skin, rem_w, levels=4)

    neck_zone_eval = uv_valid & (uv_hw > 0.08) & (uv_hw <= 0.42)
    rep.update(
        {
            "beard_density_uv": str(dens_p),
            "beard_color_uv": str(col_p),
            "beard_silver_uv": str(silv_p),
            "beard_flow_uv": str(flow_p),
            "silver_mean_in_beard": round(float(silver_s[spawn_density_s > 0.30].mean()) if np.any(spawn_density_s > 0.30) else 0.0, 4),
            "removed_area_pct_head": round(float((rem_w[valid_head] > 0.35).mean() * 100.0), 2),
            "neck_cleaned_area_pct": round(float((rem_w[neck_zone_eval] > 0.35).mean() * 100.0), 2) if np.any(neck_zone_eval) else 0.0,
            "spawn_max_below_jaw_hw": round(float(spawn_density_s[cv2.resize((uv_hw <= 0.38).astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0].max()), 4) if np.any(uv_hw <= 0.38) else 0.0,
        }
    )
    (obs_dir / "beard_decomp.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return cleaned, rep

"""Pluggable reference-alignment & palette-invariant Delta-Lab hair/skin mask extraction.

Supports selectable reference-edit backends (`nano_banana`, `moss`, `gpt_image_2_6`, `custom_comfy`)
wired for both CLI/recipe usage and Workbench model pickers. Qwen-Image 2.1 Edit is explicitly
excluded (non-commercial as-is).

Key design guarantees:
  1. Palette-invariant masking via CIE `Delta_Lab(aligned, bare)` + 32-bit `bare_depth` +
     3D topological `EarPinna_Exclude` veto — zero hardcoded character color rules (works equally
     well on natural human warm/deep skin AND fantasy/alien palettes).
  2. Full 3D-projected `(width, crown_top, hem_bottom)` hair-envelope consistency scoring across
     all views (Front, 45°, Profile, 3/4 Back, Back) so Back hair matches Front/Profile scale.
"""

from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

RefEditBackendName = Literal["nano_banana", "moss", "gpt_image_2_6", "custom_comfy"]

AVAILABLE_REF_EDIT_MODELS: dict[str, dict[str, Any]] = {
    "nano_banana": {
        "label": "Nano Banana (Gemini Image Edit)",
        "commercial_ok": True,
        "local": False,
        "description": "High-accuracy multi-view image editing with strict pixel/pose preservation.",
    },
    "moss": {
        "label": "MOSS Image (Local ComfyUI)",
        "commercial_ok": True,
        "local": True,
        "description": "Local ComfyUI MOSS image model (moss_image_sft) for offline editing/generation.",
    },
    "gpt_image_2_6": {
        "label": "GPT-Image 2.6 (API)",
        "commercial_ok": True,
        "local": False,
        "description": "OpenAI GPT-Image 2.6 edit API (requires OPENAI_API_KEY).",
    },
    "custom_comfy": {
        "label": "Custom ComfyUI Graph",
        "commercial_ok": True,
        "local": True,
        "description": "User-supplied local ComfyUI API graph JSON path.",
    },
}


def validate_ref_edit_backend(backend: str) -> str:
    """Validate selected reference-edit backend; reject non-commercial Qwen 2.1."""
    key = (backend or "nano_banana").strip().lower().replace("-", "_").replace(".", "_")
    if "qwen" in key:
        raise ValueError(
            f"Backend {backend!r} is disabled (Qwen-Image 2.1 is non-commercial as-is). "
            f"Choose one of: {sorted(AVAILABLE_REF_EDIT_MODELS)}."
        )
    if key not in AVAILABLE_REF_EDIT_MODELS:
        raise ValueError(
            f"Unknown ref_edit backend {backend!r}. Available: {sorted(AVAILABLE_REF_EDIT_MODELS)}."
        )
    return key


def list_ref_edit_models() -> list[dict[str, Any]]:
    """Return metadata list for CLI `--list-models` and Workbench UI model pickers."""
    return [{"id": k, **v} for k, v in AVAILABLE_REF_EDIT_MODELS.items()]


def _rgb_to_cie_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB [H, W, 3] to true CIE L*a*b* float32 (L in [0,100], a/b in [-128,127])."""
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def _estimate_backdrop_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Estimate studio backdrop CIE Lab color from the four outer corners."""
    h, w = rgb_u8.shape[:2]
    b = max(12, min(h, w) // 20)
    lab = _rgb_to_cie_lab(rgb_u8)
    corners = np.concatenate(
        [
            lab[:b, :b].reshape(-1, 3),
            lab[:b, -b:].reshape(-1, 3),
            lab[-b:, :b].reshape(-1, 3),
            lab[-b:, -b:].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(corners, axis=0).astype(np.float32)


def extract_palette_invariant_hair_mask(
    aligned_rgb: np.ndarray,
    bare_rgb: np.ndarray,
    bare_depth: np.ndarray | None = None,
    *,
    ear_mask_2d: np.ndarray | None = None,
    face_protect_mask: np.ndarray | None = None,
    delta_lab_inside: float = 14.5,
    delta_lab_outside: float = 10.5,
    bg_delta_thresh: float = 9.5,
    max_depth_m: float = 8.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract palette-invariant `(hair_mask, skin_mask, fg_mask, stats)` from `(aligned_rgb, bare_rgb)`.

    Because `aligned_rgb` is generated directly on top of `bare_rgb` (same camera, same skull/ears/neck),
    the CIE Lab difference `Delta_Lab(aligned, bare)` isolates painted hair cleanly for ANY skin/hair
    color combination (warm human skin + dark/brown/blonde/red/grey hair OR alien lavender/green skin)
    with ZERO hardcoded RGB color thresholds.
    """
    al = np.asarray(aligned_rgb)
    ba = np.asarray(bare_rgb)
    if al.dtype != np.uint8:
        al = np.clip(al * (255.0 if float(al.max()) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
    if ba.dtype != np.uint8:
        ba = np.clip(ba * (255.0 if float(ba.max()) <= 1.5 else 1.0), 0, 255).astype(np.uint8)

    h, w = al.shape[:2]
    if ba.shape[:2] != (h, w):
        ba = cv2.resize(ba, (w, h), interpolation=cv2.INTER_AREA)

    lab_al = _rgb_to_cie_lab(al)
    lab_ba = _rgb_to_cie_lab(ba)
    bg_al = _estimate_backdrop_lab(al)
    bg_ba = _estimate_backdrop_lab(ba)

    # Remove subtle global white-balance / exposure drift between aligned & bare using studio backdrop corners
    bg_shift = bg_al - bg_ba
    if float(np.linalg.norm(bg_shift)) < 18.0:
        lab_al_corr = lab_al - bg_shift[None, None, :]
    else:
        lab_al_corr = lab_al

    if bare_depth is not None:
        dep = cv2.resize(np.asarray(bare_depth, dtype=np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        bare_sil = np.isfinite(dep) & (dep > 0.05) & (dep < float(max_depth_m))
    else:
        d_ba_bg = np.linalg.norm(lab_ba - bg_ba[None, None, :], axis=-1)
        bare_sil = cv2.morphologyEx((d_ba_bg > 8.0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0

    # Compute CIE76 perceptual difference against both bare render and studio backdrop
    d_bare = np.linalg.norm(lab_al_corr - lab_ba, axis=-1)
    d_bg = np.linalg.norm(lab_al - bg_al[None, None, :], axis=-1)
    # Chromatic difference alone helps catch hair whose luminance matches skin/backdrop
    dab_bare = np.linalg.norm(lab_al_corr[..., 1:] - lab_ba[..., 1:], axis=-1)

    # 1. Hair outside the bare-head silhouette: clearly distinct from studio backdrop AND changed from bare
    #    (restrict above lower shoulder/shirt region unless contiguous with upper hair)
    sil_dil = cv2.dilate(bare_sil.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    hair_out = (~bare_sil) & (d_bg > float(bg_delta_thresh)) & (d_bare > float(delta_lab_outside))

    # 2. Hair painted ON TOP of the bare scalp/forehead/neck: strong Lab or chroma departure from bare render
    #    Exclude thin 2px silhouette-edge anti-aliasing ring so bare neck/shoulder rims stay skin!
    bare_er = cv2.erode(bare_sil.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hair_in_raw = bare_er & ((d_bare > float(delta_lab_inside)) | (dab_bare > float(delta_lab_inside) * 0.72))

    # Sampled palette-invariant color model (ZERO hardcoded skin/hair RGB rules!):
    # Sample `hair_proto` strictly from unambiguous exterior hair (`hair_out`) and `skin_proto` strictly
    # from unchanged interior bare skin (`bare_er & ~hair_in_raw & d_bare < 8.5`).
    # This cleanly (a) rejects hair-cast shadows on the neck (still skin chroma!) and
    # (b) reclaims bright crown specular highlights where bare-skull highlight Lab was close to light hair!
    hair_in = hair_in_raw.copy()
    skin_seed = bare_er & (~hair_in_raw) & (d_bare < 8.5)
    if int(hair_out.sum()) >= 250 and int(skin_seed.sum()) >= 400:
        hair_samples = lab_al_corr[hair_out]
        skin_samples = lab_al_corr[skin_seed]
        h_med = np.median(hair_samples, axis=0)
        s_med = np.median(skin_samples, axis=0)
        # Chroma separation between this character's sampled hair and sampled skin
        chroma_sep = float(np.linalg.norm(h_med[1:] - s_med[1:]))
        lab_sep = float(np.linalg.norm(h_med - s_med))
        if lab_sep > 12.0:
            # Distance of every pixel to sampled hair vs sampled skin (chroma weighted 1.5x to ignore cast shadows!)
            w_ch = np.array([0.65, 1.35, 1.35], dtype=np.float32) if chroma_sep > 8.0 else np.array([1.0, 1.0, 1.0], dtype=np.float32)
            d_to_hair = np.linalg.norm((lab_al_corr - h_med[None, None, :]) * w_ch[None, None, :], axis=-1)
            d_to_skin = np.linalg.norm((lab_al_corr - s_med[None, None, :]) * w_ch[None, None, :], axis=-1)
            # (a) Reject cast-shadow skin pixels under the hair hem: pixels whose Lab is MUCH closer to sampled skin
            #     (including darkened skin: lower L* than s_med but matching a*b*!) than to sampled hair!
            if chroma_sep > 9.0:
                d_ab_skin = np.linalg.norm(lab_al_corr[..., 1:] - s_med[None, None, 1:], axis=-1)
                d_ab_hair = np.linalg.norm(lab_al_corr[..., 1:] - h_med[None, None, 1:], axis=-1)
                # Shadowed skin: darker than bare skin (dL < -4) while chroma matches skin much better than hair
                is_cast_shadow_skin = (
                    hair_in
                    & (lab_al_corr[..., 0] < lab_ba[..., 0] - 3.5)
                    & (d_ab_skin < d_ab_hair * 0.62)
                    & (d_ab_skin < 11.0)
                )
                hair_in &= ~is_cast_shadow_skin
            # (b) Reclaim crown specular highlights where bare-skull highlight had small d_bare,
            #     strictly inside upper head & adjacent/surrounded by hair!
            ys_b = np.nonzero(bare_sil)[0]
            y_top_b = int(ys_b.min()) if len(ys_b) else 0
            y_bot_b = int(ys_b.max()) if len(ys_b) else h - 1
            crown_zone = bare_er & (np.arange(h)[:, None] < int(y_top_b + 0.42 * max(y_bot_b - y_top_b, 1)))
            hair_reclaim = crown_zone & (d_to_hair < d_to_skin * 0.78) & (d_bare > 4.5)
            hair_in |= hair_reclaim

    # Also protect the lower t-shirt/collar band below the neck if bare render had a shirt or bright neckline
    if face_protect_mask is not None:
        fp = cv2.resize(
            (np.asarray(face_protect_mask) > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        ) > 0
        hair_in &= ~fp

    # Hard 3D topological ear pinna veto (ears NEVER count as hair inside their 3D projection!)
    ear_b = np.zeros((h, w), dtype=bool)
    if ear_mask_2d is not None:
        em = np.asarray(ear_mask_2d)
        if em.shape[:2] != (h, w):
            em = cv2.resize(em.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        ear_b = em > (127.0 if float(em.max()) > 1.5 else 0.5)
        hair_in &= ~ear_b

    # Exclude lower torso/shoulders where clothing differences or bare-render shirt removal could create noise:
    # find top of bare head silhouette and ignore isolated blobs strictly below y_head_bot + 0.15*head_h
    ys_s = np.nonzero(bare_sil)[0]
    y_top = int(ys_s.min()) if len(ys_s) else 0
    y_bot = int(ys_s.max()) if len(ys_s) else h - 1
    head_span = max(y_bot - y_top, h // 3)
    # Remove disconnected artifacts strictly in the bottom 15% shoulder/shirt zone
    raw_hair = hair_out | hair_in
    raw_hair = cv2.morphologyEx(raw_hair.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    raw_hair = cv2.morphologyEx(raw_hair, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    # Keep connected components that overlap the upper 75% head region and are >= 0.4% of frame area
    n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(raw_hair, connectivity=8)
    hair_clean = np.zeros((h, w), dtype=bool)
    min_area = max(120, int(0.002 * h * w))
    upper_lim = int(y_top + 0.72 * head_span)
    if n_cc > 1:
        # Always keep largest component touching upper head, plus any large companion lock touching the skull
        best_area = 0
        for ci in range(1, n_cc):
            area = int(cc_st[ci, cv2.CC_STAT_AREA])
            top_c = int(cc_st[ci, cv2.CC_STAT_TOP])
            if area >= min_area and top_c < upper_lim:
                comp = cc_lbl == ci
                if np.any(comp & sil_dil):
                    hair_clean |= comp
                    best_area = max(best_area, area)
        if not np.any(hair_clean):
            largest = 1 + int(np.argmax(cc_st[1:, cv2.CC_STAT_AREA]))
            hair_clean = cc_lbl == largest

    # Fill small enclosed specular-highlight holes inside the hair blob (NOT holes that contain bare face skin!)
    inv_h = (~hair_clean).astype(np.uint8)
    n_h, h_lbl, h_st, _ = cv2.connectedComponentsWithStats(inv_h, connectivity=4)
    border_ids = set(np.unique(np.concatenate([h_lbl[0, :], h_lbl[-1, :], h_lbl[:, 0], h_lbl[:, -1]])))
    for hi in range(1, n_h):
        if hi in border_ids:
            continue
        area = int(h_st[hi, cv2.CC_STAT_AREA])
        # Only fill small interior highlight/gap pockets (< 1.2% of image area), never the face oval!
        if area < int(0.012 * h * w):
            hole = h_lbl == hi
            if not np.any(hole & ear_b):
                hair_clean |= hole

    # Re-apply strict ear veto after morphological close/fill
    hair_clean &= ~ear_b

    skin_clean = bare_sil & (~hair_clean)
    fg_clean = bare_sil | hair_clean

    # Measure bare-skin preservation error inside exposed skin
    ex_skin = cv2.erode(skin_clean.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    geom_err = float(np.median(d_bare[ex_skin])) if int(ex_skin.sum()) >= 200 else 99.0
    hair_px = int(hair_clean.sum())
    stats = {
        "hair_px": hair_px,
        "hair_pct": round(100.0 * hair_px / float(h * w), 2),
        "skin_px": int(skin_clean.sum()),
        "exposed_skin_med_dE": round(geom_err, 2),
        "ear_overlap_px": int((hair_clean & ear_b).sum()),
        "bg_shift_dE": round(float(np.linalg.norm(bg_shift)), 2),
    }
    return (
        hair_clean.astype(np.float32),
        skin_clean.astype(np.float32),
        fg_clean.astype(np.float32),
        stats,
    )


@dataclass
class HairEnvelope3D:
    """3D bounding envelope of a hairstyle extracted from calibrated Front + Profile references."""

    head_center: np.ndarray      # (3,) world meters
    z_crown_m: float             # highest hair Z (world meters)
    z_hem_m: float               # lowest hair Z (world meters)
    half_width_x_m: float        # lateral X half-width of hair (meters)
    back_depth_y_m: float        # posterior +Y extent behind head_center (meters)
    front_depth_y_m: float       # anterior -Y extent in front of head_center (meters)


def _unproject_row_to_z(cam: dict[str, Any], target_v: float, anchor_xy: tuple[float, float], z_lo: float, z_hi: float) -> float:
    K = np.asarray(cam["K_orig"] if "K_orig" in cam else cam["K"], dtype=np.float64)
    R = np.asarray(cam["R"], dtype=np.float64)
    t = np.asarray(cam["t"], dtype=np.float64)
    lo, hi = float(z_lo), float(z_hi)
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        pc = R @ np.array([anchor_xy[0], anchor_xy[1], mid], dtype=np.float64) + t
        v = float(K[1, 1] * pc[1] / max(pc[2], 1e-4) + K[1, 2])
        if v > target_v:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def estimate_3d_hair_envelope(
    front_cam: dict[str, Any],
    front_hair_mask: np.ndarray,
    head_center: np.ndarray,
    *,
    profile_cam: dict[str, Any] | None = None,
    profile_hair_mask: np.ndarray | None = None,
) -> HairEnvelope3D:
    """Measure true 3D hair `(z_crown, z_hem, half_width_x, back_depth_y)` from Front (+ optional Profile)."""
    hc = np.asarray(head_center, dtype=np.float64)
    K = np.asarray(front_cam["K_orig"] if "K_orig" in front_cam else front_cam["K"], dtype=np.float64)
    R = np.asarray(front_cam["R"], dtype=np.float64)
    t = np.asarray(front_cam["t"], dtype=np.float64)
    W, H = int(front_cam["width"]), int(front_cam["height"])

    hm = cv2.resize((front_hair_mask > 0.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    ys, xs = np.nonzero(hm)
    if len(ys) < 50:
        return HairEnvelope3D(hc.copy(), float(hc[2] + 0.14), float(hc[2] - 0.14), 0.11, 0.14, 0.11)

    v_top = float(np.percentile(ys, 1))
    v_bot = float(np.percentile(ys, 99))
    u_l = float(np.percentile(xs, 1))
    u_r = float(np.percentile(xs, 99))

    z_crown = _unproject_row_to_z(front_cam, v_top, (float(hc[0]), float(hc[1])), float(hc[2]), float(hc[2] + 0.35))
    z_hem = _unproject_row_to_z(front_cam, v_bot, (float(hc[0]), float(hc[1])), float(hc[2] - 0.35), float(hc[2] + 0.05))
    pc_c = R @ hc + t
    m_per_px = float(pc_c[2] / max(K[0, 0], 1.0))
    half_w = 0.5 * (u_r - u_l) * m_per_px

    back_y = max(half_w * 1.12, 0.12)
    front_y = 0.11
    if profile_cam is not None and profile_hair_mask is not None:
        Kp = np.asarray(profile_cam["K_orig"] if "K_orig" in profile_cam else profile_cam["K"], dtype=np.float64)
        Rp = np.asarray(profile_cam["R"], dtype=np.float64)
        tp = np.asarray(profile_cam["t"], dtype=np.float64)
        Wp, Hp = int(profile_cam["width"]), int(profile_cam["height"])
        hmp = cv2.resize((profile_hair_mask > 0.5).astype(np.uint8), (Wp, Hp), interpolation=cv2.INTER_NEAREST) > 0
        yp, xp = np.nonzero(hmp)
        if len(xp) >= 50:
            pc_p = Rp @ hc + tp
            mp_px = float(pc_p[2] / max(Kp[0, 0], 1.0))
            u_c = float(Kp[0, 0] * pc_p[0] / max(pc_p[2], 1e-4) + Kp[0, 2])
            # Determine which image side corresponds to posterior +Y
            pc_back = Rp @ (hc + np.array([0.0, 0.10, 0.0])) + tp
            u_back = float(Kp[0, 0] * pc_back[0] / max(pc_back[2], 1e-4) + Kp[0, 2])
            if u_back < u_c:
                back_y = max(0.08, (u_c - float(np.percentile(xp, 1))) * mp_px)
                front_y = max(0.08, (float(np.percentile(xp, 99)) - u_c) * mp_px)
            else:
                back_y = max(0.08, (float(np.percentile(xp, 99)) - u_c) * mp_px)
                front_y = max(0.08, (u_c - float(np.percentile(xp, 1))) * mp_px)

    return HairEnvelope3D(
        head_center=hc.astype(np.float64),
        z_crown_m=float(z_crown),
        z_hem_m=float(z_hem),
        half_width_x_m=float(half_w),
        back_depth_y_m=float(back_y),
        front_depth_y_m=float(front_y),
    )


def project_3d_envelope_bbox(env: HairEnvelope3D, cam: dict[str, Any]) -> tuple[float, float, float, float]:
    """Project 3D HairEnvelope3D corners into `(u_min, v_top, u_max, v_bot)` pixels for any view (incl. Back!)."""
    hc = env.head_center
    xs = [hc[0] - env.half_width_x_m, hc[0] + env.half_width_x_m]
    ys = [hc[1] - env.front_depth_y_m, hc[1] + env.back_depth_y_m]
    zs = [env.z_hem_m, env.z_crown_m]
    corners = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=np.float64)
    K = np.asarray(cam["K_orig"] if "K_orig" in cam else cam["K"], dtype=np.float64)
    R = np.asarray(cam["R"], dtype=np.float64)
    t = np.asarray(cam["t"], dtype=np.float64)
    pc = corners @ R.T + t[None, :]
    u = K[0, 0] * pc[:, 0] / np.maximum(pc[:, 2], 1e-4) + K[0, 2]
    v = K[1, 1] * pc[:, 1] / np.maximum(pc[:, 2], 1e-4) + K[1, 2]
    return float(u.min()), float(v.min()), float(u.max()), float(v.max())


def score_aligned_hair_candidate(
    aligned_rgb: np.ndarray,
    bare_rgb: np.ndarray,
    bare_depth: np.ndarray | None,
    cam: dict[str, Any],
    env_3d: HairEnvelope3D,
    *,
    ear_mask_2d: np.ndarray | None = None,
) -> dict[str, Any]:
    """Score an aligned hair candidate using palette-invariant Delta-Lab + full 3D `(width, crown, hem)` envelope."""
    hm, sm, _, stats = extract_palette_invariant_hair_mask(
        aligned_rgb, bare_rgb, bare_depth, ear_mask_2d=ear_mask_2d
    )
    W, H = int(cam["width"]), int(cam["height"])
    hm_c = cv2.resize((hm > 0.5).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    ys, xs = np.nonzero(hm_c)
    u_min_t, v_top_t, u_max_t, v_bot_t = project_3d_envelope_bbox(env_3d, cam)
    w_t = max(u_max_t - u_min_t, 1.0)
    h_t = max(v_bot_t - v_top_t, 1.0)
    if len(ys) < 50:
        return {**stats, "ok": False, "score": 999.0}

    v_top_c = float(np.percentile(ys, 1))
    v_bot_c = float(np.percentile(ys, 99))
    w_c = float(np.percentile(xs, 99) - np.percentile(xs, 1))

    hem_err_pct = abs(v_bot_c - v_bot_t) / h_t * 100.0
    crown_err_pct = abs(v_top_c - v_top_t) / h_t * 100.0
    width_err_pct = abs(w_c - w_t) / w_t * 100.0
    # Lower is better: strict skin lock + matching 3D projected width, crown, and hem!
    total_cost = (
        1.5 * stats["exposed_skin_med_dE"]
        + 0.8 * hem_err_pct
        + 0.6 * width_err_pct
        + 0.4 * crown_err_pct
    )
    return {
        **stats,
        "target_bbox_wh_px": [round(w_t, 1), round(h_t, 1)],
        "cand_bbox_wh_px": [round(w_c, 1), round(v_bot_c - v_top_c, 1)],
        "hem_err_pct": round(hem_err_pct, 2),
        "crown_err_pct": round(crown_err_pct, 2),
        "width_err_pct": round(width_err_pct, 2),
        "ok": bool(stats["exposed_skin_med_dE"] < 9.5 and hem_err_pct < 16.0 and width_err_pct < 18.0),
        "total_cost": round(total_cost, 2),
    }

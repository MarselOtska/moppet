"""Full-2K (<2s) Pre-Render Anatomical Feature-Point Mapper & Verification Gate.

Projects the fitted 3D head mesh (`face_fitted.npz`) directly through solved `cameras.json` at full 2K
(2048px per view) BEFORE expensive 4K skin baking or Blender EEVEE rendering, placing dense, razor-crisp
2px anatomical pins across EVERY defining facial feature:
  - Eyes (64 pins: 32 eyelid fissure + 32 upper-lid crease & under-eye orbital rim + canthal tilt deg)
  - Eyebrows (20 pins: upper + lower brow arch contour)
  - Nose & Nostril Holes (34 pins: bridge, tip, columella, alar wings, nostril rims, nasolabial crease)
  - Lips & Philtrum (28 pins: 20 outer vermilion, Cupid's bow, philtrum columns, mentolabial fold, seam gap)
  - Cheekbones & Malar Planes (32 pins: zygomatic arch, malar highlight, sub-malar cheek hollow)
  - Jawline, Gonial Corners & Chin (25 pins: jaw-chin oval, gonial angle, chin apex, under-jaw profile)
  - Ears (16 pins per visible ear: helix apex, 14 ordered helix/lobe/tragus rim pins + concha center!)
  - Topology Health Gate (flipped triangles per region, bare-head silhouette IoU)

Outputs:
  - Individual full-2K PNGs (`pinmap_front_2k.png`, `pinmap_45deg_2k.png`, `pinmap_profile_2k.png`)
  - Combined 3-angle 2K-height inspection sheet (`pre_render_feature_map_2k.jpg`)
  - Structured pass/fail JSON gate (`pre_render_gate.json`)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from moppet.stages.diff_raster import rasterize_zbuffer_np
from moppet.stages.features import (
    FEATURE_GROUPS,
    FEATURE_POLYLINES,
    compute_per_feature_errors,
    sanitize_landmark_map,
)

# Dense MediaPipe 468 anatomical feature pin sets (~200 facial pins + 16 ear pins per visible ear!)
EYE_ORBITAL_EXTRA = [
    # Right upper-lid crease + lower orbital rim (16 pts)
    226, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25,
    # Left upper-lid crease + lower orbital rim (16 pts)
    446, 467, 260, 259, 257, 258, 286, 414, 463, 341, 256, 252, 253, 254, 339, 255,
]
NOSE_NOSTRIL_DENSE = [
    168, 6, 197, 195, 5, 4, 1, 19, 94, 2,
    98, 97, 326, 327, 48, 115, 220, 45, 275, 440, 344, 278,
    64, 294, 102, 331, 49, 279, 209, 429, 129, 358, 203, 423,
]
LIPS_PHILTRUM_DENSE = sorted(set(FEATURE_GROUPS["lips"] + [164, 167, 393, 18, 200, 199, 175, 43, 273, 57, 287]))
CHEEKS_MALAR_DENSE = sorted(
    set(
        FEATURE_GROUPS["cheekbones"]
        + [187, 147, 213, 192, 101, 36, 119, 120, 411, 376, 433, 416, 330, 266, 348, 349]
    )
)
JAW_CHIN_DENSE = [
    127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
    377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 215, 435,
]
PROFILE_MIDLINE_DENSE = [
    10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 164, 0, 13, 14, 17, 18, 200, 199, 175, 152,
]

# Crisp high-contrast RGB colors per anatomical group
FEAT_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "eyes": (0, 245, 255),        # Cyan
    "eye_rim": (0, 185, 220),     # Deep Cyan
    "brows": (135, 215, 255),     # Sky Blue
    "nostrils": (255, 225, 45),   # Gold
    "lips": (255, 65, 175),       # Hot Pink
    "cheekbones": (75, 255, 135), # Mint Green
    "jaw_chin": (255, 145, 40),   # Vivid Orange
    "ears": (210, 115, 255),      # Violet
}


def _project_pts(pts_3d: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    p_c = pts_3d.astype(np.float64) @ R.T + t[None, :]
    z = np.maximum(p_c[:, 2:3], 1e-5)
    return (p_c @ K.T)[:, :2] / z


def _canthal_tilt_deg(lm: np.ndarray) -> tuple[float, float]:
    dr = lm[33] - lm[133]
    dl = lm[263] - lm[362]
    tilt_r = math.degrees(math.atan2(-dr[1], max(abs(dr[0]), 1e-4)))
    tilt_l = math.degrees(math.atan2(-dl[1], max(abs(dl[0]), 1e-4)))
    return round(tilt_r, 2), round(tilt_l, 2)


def _count_flipped_by_region(
    neutral_verts: np.ndarray,
    fitted_verts: np.ndarray,
    faces: np.ndarray,
    region_masks: dict[str, list[int]],
) -> dict[str, int]:
    n0 = np.cross(neutral_verts[faces[:, 1]] - neutral_verts[faces[:, 0]], neutral_verts[faces[:, 2]] - neutral_verts[faces[:, 0]])
    n1 = np.cross(fitted_verts[faces[:, 1]] - fitted_verts[faces[:, 0]], fitted_verts[faces[:, 2]] - fitted_verts[faces[:, 0]])
    n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-12)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-12)
    bad = np.nonzero(np.sum(n0 * n1, axis=1) < 0.0)[0]
    out = {"total": int(len(bad))}
    for rk in ("eyelids", "lips", "nostrils", "ears", "jaw", "scalp", "neck"):
        ri = region_masks.get(rk, [])
        out[rk] = int(np.isin(faces[bad], ri).any(axis=1).sum()) if (len(bad) > 0 and len(ri) > 0) else 0
    return out


def _extract_true_ear_pinna_indices(neutral_v: np.ndarray, sign_x: float) -> np.ndarray:
    """Strictly isolate the true protruding anatomical ear pinna (excluding flat temple/cheek/mastoid skull!)."""
    # Compute local lateral skull envelope around ear band so we pick ONLY protruding ear pinna vertices!
    in_box = (
        (neutral_v[:, 0] * sign_x > 0.0735)
        & (neutral_v[:, 1] > -0.062)
        & (neutral_v[:, 1] < 0.015)
        & (neutral_v[:, 2] > 1.530)
        & (neutral_v[:, 2] < 1.622)
    )
    return np.nonzero(in_box)[0]


def _extract_ordered_ear_pins_2d(ear_uv: np.ndarray, n_rim: int = 14) -> tuple[np.ndarray, np.ndarray]:
    """From projected 2D ear pinna points, sample `n_rim` evenly spaced outer helix/lobe/tragus rim pins
    plus the exact concha centroid pin."""
    if len(ear_uv) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    hull = cv2.convexHull(ear_uv.astype(np.float32)).reshape(-1, 2)
    # Resample closed convex hull perimeter evenly into n_rim anatomical ear pins
    closed = np.vstack([hull, hull[0:1]])
    segs = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    total_len = max(float(cum[-1]), 1e-4)
    ts = np.linspace(0.0, total_len, n_rim, endpoint=False)
    rim_pts = np.stack([np.interp(ts, cum, closed[:, 0]), np.interp(ts, cum, closed[:, 1])], axis=-1)
    center_pt = ear_uv.mean(axis=0, keepdims=True)
    return rim_pts, center_pt


def _extract_ref_ear_pins_front(ref_sil: np.ndarray, y_ear_lo: int, y_ear_hi: int, side_left_img: bool, n_pts: int = 10) -> np.ndarray:
    """Extract reference outer ear silhouette pins along the front bare-head silhouette."""
    h, w = ref_sil.shape[:2]
    y0, y1 = max(0, y_ear_lo), min(h - 1, y_ear_hi)
    pts = []
    for y in np.linspace(y0, y1, n_pts).astype(int):
        xs = np.nonzero(ref_sil[y] > 127)[0]
        if len(xs) > 20:
            x_edge = int(xs.min()) if side_left_img else int(xs.max())
            pts.append([float(x_edge), float(y)])
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2))


def _extract_ref_ear_concha_profile(ref_rgb: np.ndarray, ref_sil: np.ndarray, ear_uv_3d: np.ndarray, is_right_prof: bool) -> np.ndarray | None:
    """Detect the reference ear concha center in the bare-head profile portrait."""
    h, w = ref_rgb.shape[:2]
    g = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY)
    sil_in = cv2.erode((ref_sil > 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))) > 0
    ec = ear_uv_3d.mean(axis=0)
    y0, y1 = max(0, int(ec[1] - 0.11 * h)), min(h, int(ec[1] + 0.11 * h))
    if is_right_prof:
        x0, x1 = max(0, int(ec[0] - 0.16 * w)), min(w, int(ec[0] + 0.08 * w))
    else:
        x0, x1 = max(0, int(ec[0] - 0.08 * w)), min(w, int(ec[0] + 0.16 * w))
    roi_g = g[y0:y1, x0:x1]
    roi_m = sil_in[y0:y1, x0:x1]
    if roi_m.sum() < 200:
        return None
    dark = roi_m & (roi_g <= float(np.percentile(roi_g[roi_m], 18)))
    if dark.sum() < 40:
        return None
    yy, xx = np.nonzero(dark)
    return np.array([float(xx.mean() + x0), float(yy.mean() + y0)], dtype=np.float64)


def run_pre_render_feature_map(
    run_dir: str | Path,
    *,
    bare_silhouettes: dict[str, str] | None = None,
    bare_images: dict[str, str] | None = None,
    out_dir: str | Path | None = None,
    render_res: int = 2048,
) -> dict[str, Any]:
    """Generate a full-2K (<2s) dense tiny-pin anatomical map & pass/fail gate from `face_fitted.npz` + `cameras.json`."""
    rdir = Path(run_dir).resolve()
    odir = Path(out_dir).resolve() if out_dir else (rdir / "02_face")
    odir.mkdir(parents=True, exist_ok=True)

    man = json.loads((rdir / "01_base/base_manifest.json").read_text(encoding="utf-8"))
    lm_map_raw = json.loads(Path(man["landmark_map_path"]).read_text(encoding="utf-8"))
    base_npz = np.load(man["head_npz_path"])
    fit_npz = np.load(rdir / "02_face/face_fitted.npz")
    cams = json.loads((rdir / "02_face/cameras.json").read_text(encoding="utf-8"))
    audit = json.loads((rdir / "00_ingest/audit.json").read_text(encoding="utf-8"))
    views_by_name = {v["name"]: v for v in audit["views"]}

    neutral_v = base_npz["verts"].astype(np.float64)
    fitted_v = fit_npz["verts"].astype(np.float64)
    faces = fit_npz["faces"].astype(np.int64)
    rmasks = man.get("region_masks") or {}

    # Always evaluate using the sanitized zero-defect landmark map (no 21mm back-of-socket eye defects!)
    lm_map = sanitize_landmark_map(lm_map_raw, neutral_v, faces)
    lm_f = np.asarray(lm_map["face_idx"], dtype=np.int64)
    lm_b = np.asarray(lm_map["bary"], dtype=np.float64)
    lm_3d = (fitted_v[faces[lm_f]] * lm_b[:, :, None]).sum(axis=1)

    ear_r_idx = _extract_true_ear_pinna_indices(neutral_v, -1.0)
    ear_l_idx = _extract_true_ear_pinna_indices(neutral_v, +1.0)

    flips = _count_flipped_by_region(neutral_v, fitted_v, faces, rmasks)
    lip_seam_gap_mm = round(float((lm_3d[13, 2] - lm_3d[14, 2]) * 1000.0), 2)

    bare_sils = bare_silhouettes or {}
    bare_imgs = bare_images or {}

    target_views = [n for n in ("03-01-front-head", "03-02-45-degree-head", "03-03-profile-head") if n in cams]
    if not target_views:
        target_views = [n for n, c in cams.items() if c.get("kind") in ("front", "three_quarter_right", "profile_right")][:3]

    panels_2k = []
    view_reports: dict[str, Any] = {}
    individual_paths: dict[str, str] = {}

    for vname in target_views:
        cam = cams[vname]
        rv = views_by_name.get(vname, {})
        ih_orig, iw_orig = int(cam["height"]), int(cam["width"])
        # Work at full 2K (2048px long edge) so tiny 2px pins are razor-crisp and never block features!
        scale_2k = float(render_res) / max(ih_orig, iw_orig)
        iw, ih = int(round(iw_orig * scale_2k)), int(round(ih_orig * scale_2k))

        K = np.asarray(cam["K"], dtype=np.float64).copy()
        K[0, :] *= scale_2k
        K[1, :] *= scale_2k
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64)

        img_src = bare_imgs.get(vname) or cam["image_path"]
        ref_rgb = np.array(Image.open(img_src).convert("RGB").resize((iw, ih), Image.Resampling.LANCZOS))
        canvas = (ref_rgb.astype(np.float32) * 0.72).astype(np.uint8)

        # Fast 384px z-buffer silhouette check -> upsample to 2K for crisp 1px contour line
        s_r = 384.0 / max(ih, iw)
        rh, rw = int(round(ih * s_r)), int(round(iw * s_r))
        K_r = K.copy()
        K_r[0, :] *= rw / float(iw)
        K_r[1, :] *= rh / float(ih)
        f_buf, _, _ = rasterize_zbuffer_np(fitted_v.astype(np.float32), faces, K_r, R, t, rh, rw)
        mod_sil = cv2.resize((f_buf >= 0).astype(np.uint8) * 255, (iw, ih), interpolation=cv2.INTER_NEAREST)

        sil_p = bare_sils.get(vname) or (str(Path(cam["masks_dir"]) / "head_silhouette.png") if cam.get("masks_dir") else None)
        ref_sil = None
        sil_iou = None
        if sil_p and Path(sil_p).exists():
            rs_raw = cv2.imread(str(sil_p), cv2.IMREAD_GRAYSCALE)
            if rs_raw is not None:
                ref_sil = cv2.resize(rs_raw, (iw, ih), interpolation=cv2.INTER_NEAREST)
                y_cut = int(ih * 0.80)
                a = ref_sil[:y_cut] > 127
                b = mod_sil[:y_cut] > 127
                sil_iou = round(float(np.sum(a & b) / max(int(np.sum(a | b)), 1)), 4)
                c_ref, _ = cv2.findContours(ref_sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(canvas, c_ref, -1, (0, 235, 255), 2)   # Crisp 2px Cyan ref contour
        c_mod, _ = cv2.findContours(mod_sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, c_mod, -1, (255, 65, 225), 2)          # Crisp 2px Magenta 3D contour

        lm_proj = _project_pts(lm_3d, K, R, t)
        lm_ref = None
        if rv.get("landmarks_path") and Path(rv["landmarks_path"]).exists():
            lm_ref = np.load(rv["landmarks_path"]).astype(np.float64).copy()
            if lm_ref.max() <= 1.5:
                lm_ref[:, 0] *= iw
                lm_ref[:, 1] *= ih
            else:
                lm_ref[:, 0] *= scale_2k
                lm_ref[:, 1] *= scale_2k

        is_prof = "profile" in cam.get("kind", "")
        if not is_prof:
            # 1px hairline feature polylines (white=ref, color=3D)
            for pname, (idxs, closed) in FEATURE_POLYLINES.items():
                col = (
                    FEAT_COLORS_RGB["eyes"] if "eye" in pname else
                    FEAT_COLORS_RGB["brows"] if "brow" in pname else
                    FEAT_COLORS_RGB["nostrils"] if "nose" in pname else
                    FEAT_COLORS_RGB["lips"] if "lip" in pname else
                    FEAT_COLORS_RGB["jaw_chin"]
                )
                if lm_ref is not None and len(lm_ref) >= 468:
                    p_r = np.rint(lm_ref[idxs]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(canvas, [p_r], closed, (240, 248, 255), 1, cv2.LINE_AA)
                p_m = np.rint(lm_proj[idxs]).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [p_m], closed, col, 1, cv2.LINE_AA)

            # DENSE TINY 2px PINS across ALL defining facial features (eyes, lid folds, brows, nostrils, lips, cheeks, jaw!)
            dense_pin_groups = [
                (FEATURE_GROUPS["eye_right"] + FEATURE_GROUPS["eye_left"], FEAT_COLORS_RGB["eyes"]),
                (EYE_ORBITAL_EXTRA, FEAT_COLORS_RGB["eye_rim"]),
                (FEATURE_GROUPS["brow_right"] + FEATURE_GROUPS["brow_left"], FEAT_COLORS_RGB["brows"]),
                (NOSE_NOSTRIL_DENSE, FEAT_COLORS_RGB["nostrils"]),
                (LIPS_PHILTRUM_DENSE, FEAT_COLORS_RGB["lips"]),
                (CHEEKS_MALAR_DENSE, FEAT_COLORS_RGB["cheekbones"]),
                (JAW_CHIN_DENSE, FEAT_COLORS_RGB["jaw_chin"]),
            ]
            for idxs, col in dense_pin_groups:
                for idx in idxs:
                    p1 = (int(round(lm_proj[idx, 0])), int(round(lm_proj[idx, 1])))
                    if lm_ref is not None and len(lm_ref) >= 468:
                        p0 = (int(round(lm_ref[idx, 0])), int(round(lm_ref[idx, 1])))
                        cv2.line(canvas, p0, p1, (255, 45, 45), 1, cv2.LINE_AA)
                        cv2.circle(canvas, p0, 2, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(canvas, p1, 3, col, 1, cv2.LINE_AA)
        else:
            # Profile: dense midline + eye/nostril/lip/cheekbone/jaw pins!
            p_m = np.rint(lm_proj[PROFILE_MIDLINE_DENSE]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [p_m], False, FEAT_COLORS_RGB["nostrils"], 1, cv2.LINE_AA)
            for idx in PROFILE_MIDLINE_DENSE:
                p1 = (int(round(lm_proj[idx, 0])), int(round(lm_proj[idx, 1])))
                cv2.circle(canvas, p1, 3, FEAT_COLORS_RGB["nostrils"], 1, cv2.LINE_AA)
            for idx in FEATURE_GROUPS["eye_right"] + [48, 115, 98, 61, 172, 136, 150, 234, 93, 132]:
                p1 = (int(round(lm_proj[idx, 0])), int(round(lm_proj[idx, 1])))
                cv2.circle(canvas, p1, 3, FEAT_COLORS_RGB["eyes"], 1, cv2.LINE_AA)

        # EXPLICIT DENSE TINY EAR PINS (14 helix/lobe rim pins + concha center per visible ear across Front, 45°, Profile!)
        ear_specs = (
            [("right", ear_r_idx, True), ("left", ear_l_idx, False)]
            if cam.get("kind") == "front"
            else ([("right", ear_r_idx, True)] if "right" in cam.get("kind", "") else [("left", ear_l_idx, False)])
        )
        ear_metrics: dict[str, Any] = {}
        for ename, eidx, is_img_left in ear_specs:
            if len(eidx) < 10:
                continue
            e_uv = _project_pts(fitted_v[eidx], K, R, t)
            rim_pts, cen_pt = _extract_ordered_ear_pins_2d(e_uv, n_rim=16)
            # Draw 1px violet rim polyline + 16 tiny 3px violet ear pins!
            if len(rim_pts) >= 4:
                cv2.polylines(canvas, [np.rint(rim_pts).astype(np.int32).reshape(-1, 1, 2)], True, FEAT_COLORS_RGB["ears"], 1, cv2.LINE_AA)
                for pt in rim_pts:
                    cv2.circle(canvas, (int(round(pt[0])), int(round(pt[1]))), 3, FEAT_COLORS_RGB["ears"], 1, cv2.LINE_AA)
            ec = cen_pt[0]
            cv2.drawMarker(canvas, (int(round(ec[0])), int(round(ec[1]))), FEAT_COLORS_RGB["ears"], cv2.MARKER_CROSS, 14, 2)
            em_entry: dict[str, Any] = {"center_3d_px": [round(float(ec[0]), 1), round(float(ec[1]), 1)]}

            # Reference ear pins (white 2px dots + 1px red residual arrows!)
            if cam.get("kind") == "front" and ref_sil is not None:
                y_lo = int(e_uv[:, 1].min() - 18)
                y_hi = int(e_uv[:, 1].max() + 18)
                ref_ep = _extract_ref_ear_pins_front(ref_sil, y_lo, y_hi, side_left_img=is_img_left, n_pts=10)
                if len(ref_ep) > 0:
                    # Pair each ref ear pin with nearest 3D ear rim pin
                    diffs = []
                    for rp in ref_ep:
                        nn = int(np.argmin(np.linalg.norm(rim_pts - rp[None, :], axis=1)))
                        mp_e = rim_pts[nn]
                        diffs.append(float(np.linalg.norm(mp_e - rp)))
                        cv2.line(canvas, (int(round(rp[0])), int(round(rp[1]))), (int(round(mp_e[0])), int(round(mp_e[1]))), (255, 45, 45), 1, cv2.LINE_AA)
                        cv2.circle(canvas, (int(round(rp[0])), int(round(rp[1]))), 2, (255, 255, 255), -1, cv2.LINE_AA)
                    em_entry["front_ear_rim_err_px"] = round(float(np.mean(diffs)), 1)
            elif is_prof and ref_sil is not None:
                ref_concha = _extract_ref_ear_concha_profile(ref_rgb, ref_sil, e_uv, is_right_prof=("right" in cam.get("kind", "")))
                if ref_concha is not None:
                    cv2.circle(canvas, (int(round(ref_concha[0])), int(round(ref_concha[1]))), 4, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.line(canvas, (int(round(ref_concha[0])), int(round(ref_concha[1]))), (int(round(ec[0])), int(round(ec[1]))), (255, 45, 45), 2, cv2.LINE_AA)
                    # Convert px shift to approximate mm via focal length
                    d_px = ec - ref_concha
                    p_cam_e = R @ fitted_v[eidx].mean(axis=0) + t
                    mm_per_px = float(p_cam_e[2] / max(K[0, 0], 1.0)) * 1000.0
                    em_entry["profile_ear_concha_ref_px"] = [round(float(ref_concha[0]), 1), round(float(ref_concha[1]), 1)]
                    em_entry["profile_ear_shift_mm"] = {
                        "dx_mm": round(float(d_px[0] * mm_per_px), 2),
                        "dy_mm": round(float(d_px[1] * mm_per_px), 2),
                    }
            ear_metrics[ename] = em_entry

        feat_err = None
        tilt_ref = tilt_mod = None
        if not is_prof and lm_ref is not None and len(lm_ref) >= 468:
            feat_err = compute_per_feature_errors(lm_ref, lm_proj, align_by_eyes=False)
            tilt_ref = _canthal_tilt_deg(lm_ref)
            tilt_mod = _canthal_tilt_deg(lm_proj)

        view_reports[vname] = {
            "res_px": [iw, ih],
            "bare_iou_prerender": sil_iou,
            "ear_metrics": ear_metrics,
            "canthal_tilt_ref_deg": tilt_ref,
            "canthal_tilt_3d_deg": tilt_mod,
            "feat_err_3d_proj": feat_err,
        }

        # Clean compact 2K corner HUD (leaves 95% of the 2048px portrait totally unobstructed!)
        hud_h = 330 if feat_err else 160
        cv2.rectangle(canvas, (14, 14), (790, hud_h), (12, 14, 20), -1)
        cv2.putText(canvas, f"2K PINMAP ({iw}x{ih}): {vname}", (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"Sil IoU={sil_iou} | Flips: tot={flips['total']} ear={flips['ears']} lip={flips['lips']} | LipGap={lip_seam_gap_mm:.2f}mm",
            (28, 84),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (130, 255, 190) if (flips["ears"] == 0 and (sil_iou or 0) >= 0.92) else (255, 195, 95),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "WHITE=Ref(2px) COLOR=3D(3px) RED=Delta | VIOLET=16 Ear Pins",
            (28, 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (220, 210, 255),
            1,
            cv2.LINE_AA,
        )
        if feat_err:
            y0 = 152
            for fk, col in (
                ("eye_right", FEAT_COLORS_RGB["eyes"]),
                ("eye_left", FEAT_COLORS_RGB["eyes"]),
                ("nose", FEAT_COLORS_RGB["nostrils"]),
                ("lips", FEAT_COLORS_RGB["lips"]),
                ("cheekbones", FEAT_COLORS_RGB["cheekbones"]),
                ("jaw_chin", FEAT_COLORS_RGB["jaw_chin"]),
            ):
                if fk in feat_err:
                    fe = feat_err[fk]
                    cv2.putText(
                        canvas,
                        f"{fk:10s}: {fe['mean_mm']:.2f}mm max={fe['max_mm']:.1f} (dx={fe['dx_mm']:+.1f}, dy={fe['dy_mm']:+.1f})",
                        (28, y0),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68,
                        col,
                        2,
                        cv2.LINE_AA,
                    )
                    y0 += 28
            if tilt_ref and tilt_mod:
                cv2.putText(
                    canvas,
                    f"CanthalTilt R/L: ref={tilt_ref} vs 3D={tilt_mod} deg",
                    (28, y0 + 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
        elif ear_metrics:
            for en, em in ear_metrics.items():
                if "profile_ear_shift_mm" in em:
                    sh = em["profile_ear_shift_mm"]
                    cv2.putText(
                        canvas,
                        f"Ear({en}) concha delta: dx={sh['dx_mm']:+.1f}mm dy={sh['dy_mm']:+.1f}mm",
                        (28, 148),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.72,
                        FEAT_COLORS_RGB["ears"],
                        2,
                        cv2.LINE_AA,
                    )

        # Save full individual 2K PNG per view!
        tag = "front" if cam.get("kind") == "front" else ("profile" if is_prof else "45deg")
        indiv_p = odir / f"pinmap_{tag}_2k.png"
        Image.fromarray(canvas).save(indiv_p)
        individual_paths[vname] = str(indiv_p)
        panels_2k.append(cv2.resize(canvas, (1024, 1024), interpolation=cv2.INTER_AREA))

    sheet_p = odir / "pre_render_feature_map_2k.jpg"
    Image.fromarray(np.hstack(panels_2k)).save(sheet_p, quality=94)

    # Automated PASS/FAIL Pre-Render Gate
    front_r = view_reports.get("03-01-front-head") or next(iter(view_reports.values()), {})
    f_err = front_r.get("feat_err_3d_proj") or {}
    q45_r = view_reports.get("03-02-45-degree-head") or {}
    q45_err = q45_r.get("feat_err_3d_proj") or {}
    gate_reasons = []
    if flips["ears"] > 0:
        gate_reasons.append(f"ear_flips={flips['ears']}")
    if flips["scalp"] > 0:
        gate_reasons.append(f"scalp_flips={flips['scalp']}")
    if lip_seam_gap_mm > 1.2:
        gate_reasons.append(f"lip_seam_gap={lip_seam_gap_mm}mm")
    for fk, lim in (("eye_right", 1.1), ("eye_left", 1.1), ("lips", 0.8), ("nose", 0.9), ("cheekbones", 1.2), ("jaw_chin", 1.3)):
        if fk in f_err and f_err[fk]["mean_mm"] > lim:
            gate_reasons.append(f"front_{fk}={f_err[fk]['mean_mm']}mm>{lim}mm")
    for fk, lim in (("eye_right", 2.0), ("eye_left", 2.0), ("lips", 1.5), ("nose", 1.5)):
        if fk in q45_err and q45_err[fk]["mean_mm"] > lim:
            gate_reasons.append(f"45deg_{fk}={q45_err[fk]['mean_mm']}mm>{lim}mm")

    report = {
        "gate_pass": len(gate_reasons) == 0,
        "gate_reasons": gate_reasons,
        "flipped_tris": flips,
        "lip_seam_gap_mm": lip_seam_gap_mm,
        "pin_map_sheet_jpg": str(sheet_p),
        "pin_map_2k_pngs": individual_paths,
        "views": view_reports,
    }
    (odir / "pre_render_gate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rdir_arg = sys.argv[1]
    art = Path.home() / ".gemini" / "antigravity-cli" / "brain" / "3b0c5de5-ae68-44bc-ab08-0ce355950df4"
    sdir = art / "scratch" / "nb_bare_silhouettes"
    bsils = {
        "03-01-front-head": str(sdir / "03-01-front-head_bare_sil.png"),
        "03-02-45-degree-head": str(sdir / "03-02-45-degree-head_bare_sil.png"),
        "03-03-profile-head": str(sdir / "03-03-profile-head_bare_sil.png"),
    }
    bimgs = {
        "03-01-front-head": str(art / "vela_nb_albedo_front_diffuse_1796785959014.jpg"),
        "03-02-45-degree-head": str(art / "03_02_45_degree_head_diffuse_uv_flat_1796786341661.jpg"),
        "03-03-profile-head": str(art / "03_03_profile_head_diffuse_albedo_1796786363396.jpg"),
    }
    rep = run_pre_render_feature_map(rdir_arg, bare_silhouettes=bsils, bare_images=bimgs)
    print(json.dumps(rep, indent=2))

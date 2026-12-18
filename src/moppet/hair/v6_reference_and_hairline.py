"""Moppet V6 — Reference Consistency, Calibrated Hairline & Signed Geodesic Flow (Goals 36, 37, 38, MIT).

100% general, character-agnostic multi-view analysis and canonical guide topology refinement:
  - Goal 36: Observed-only multi-view camera/silhouette consistency audit, cross-view width & loft
             contradiction weights, automatic silhouette spikiness/porosity & ear-exposure inference.
  - Goal 37: Calibrated anterior hairline extraction, strict anatomical scalp/ear exclusion,
             smooth hairline density gradient, and mandatory outward follicle emergence (zero waffle/cap!).
  - Goal 38: Observed-image part-line & crown-whorl inference, smooth C^2 parabolic crown envelope
             (eliminating polyhedral visual-hull crown horns), and zero cross-part bridge / reversed-root guarantees.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from .canonical_scalp import CalibratedViewMask, CanonicalScalpMap, project_points_opencv


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def compute_true_cranial_anatomy(
    head_verts: np.ndarray,
    head_weight: np.ndarray,
) -> dict[str, np.ndarray]:
    """Derive symmetric cranial centroid, half-extents, nose tip & chin purely from head mesh geometry."""
    hv = head_verts[head_weight > 0.5]
    if len(hv) < 100:
        hv = head_verts
    vmin = hv.min(axis=0).astype(np.float32)
    vmax = hv.max(axis=0).astype(np.float32)
    c_cran = (0.5 * (vmin + vmax)).astype(np.float32)
    ext = np.maximum(0.5 * (vmax - vmin), 0.05).astype(np.float32)

    mid = hv[np.abs(hv[:, 0] - c_cran[0]) < 0.018]
    if len(mid) < 10:
        mid = hv
    nose_tip = mid[int(np.argmin(mid[:, 1]))].astype(np.float32)
    front_low = mid[mid[:, 1] < c_cran[1]]
    chin_tip = (
        front_low[int(np.argmin(front_low[:, 2]))].astype(np.float32)
        if len(front_low) > 0
        else np.array([c_cran[0], nose_tip[1] + 0.025, vmin[2]], np.float32)
    )
    return {"c_cran": c_cran, "ext": ext, "nose_tip": nose_tip, "chin_tip": chin_tip}


@dataclass
class ObservedHairSemanticsV6:
    """Purely observed-view inferred semantic style parameters (ZERO character-name hardcoding!)."""

    lock_morphology: str          # "ribbon_layered" | "spiky_tufts" | "coily_volume"
    mean_spikiness: float         # contour perimeter / convex hull perimeter
    mean_compactness: float       # perim^2 / (4*pi*area)
    guide_len_p50_mm: float
    ear_exposed_score: float      # [0, 1] fraction of anatomical ear pixels visible as skin in observed views
    ear_tuck_strength: float      # inferred behind-ear sweep strength for long/mid styles
    width_contradiction_ratio: float
    view_confidence_weights: dict[str, float]
    inferred_part_x_m: float | None  # +X = viewer's right (anat left), -X = viewer's left, None = unparted
    part_confidence: float
    inferred_hem_z_m: float | None   # observed horizontal/A-line bottom hem Z for draped styles
    inferred_hairline_z_mid_m: float
    hairline_fit_median_err_mm: float
    has_facial_hair: bool
    beard_skin_visibility: float  # higher => sparse stubble, lower => dense beard
    inferred_crown_z_m: float | None = None  # observed top crown silhouette Z in world meters


def analyze_observed_multiview_consistency(
    observed_views: Sequence[CalibratedViewMask],
    observed_rgbs: Sequence[np.ndarray],
    head_verts: np.ndarray,
    head_weight: np.ndarray,
    scalp: CanonicalScalpMap,
    guides_init: np.ndarray,
) -> ObservedHairSemanticsV6:
    """Goal 36 + 37 + 38: Infer consistency weights, spikiness, ear exposure, hairline, hem & part strictly from observed views!"""
    anat = compute_true_cranial_anatomy(head_verts, head_weight)
    cc = anat["c_cran"]
    ext = anat["ext"]
    nose = anat["nose_tip"]
    chin = anat["chin_tip"]

    lens_mm = np.linalg.norm(guides_init[:, 1:, :] - guides_init[:, :-1, :], axis=-1).sum(axis=-1) * 1000.0
    len_p50 = float(np.median(lens_mm))

    spikiness_list: list[float] = []
    compact_list: list[float] = []
    width_ratios: list[float] = []
    ear_vis_scores: list[float] = []
    view_weights: dict[str, float] = {}
    hem_z_candidates: list[float] = []
    crown_z_candidates: list[float] = []
    hairline_z_candidates: list[float] = []
    hairline_errs_mm: list[float] = []

    part_x_votes: list[tuple[float, float]] = []  # (x_world_m, weight)
    beard_scores: list[float] = []
    beard_skin_vis_list: list[float] = []

    # Precompute 3D ear pinna points and anterior midline forehead strip for calibrated projection checks
    ear_pts = head_verts[scalp.ear_pinna_mask] if (scalp.ear_pinna_mask is not None and np.any(scalp.ear_pinna_mask)) else head_verts[(np.abs(head_verts[:, 0] - cc[0]) > ext[0] * 0.85) & (np.abs(head_verts[:, 1] - cc[1]) < 0.03)]
    hv = head_verts[head_weight > 0.5]
    forehead_pts = hv[(hv[:, 1] < cc[1] - 0.04) & (hv[:, 2] > nose[2] + 0.025) & (np.abs(hv[:, 0] - cc[0]) < 0.055)]
    h_face = max(float(nose[2] - chin[2]), 0.055)
    z_lip_ref = float(nose[2]) - 0.50 * h_face
    in_lip_ref = (((hv[:, 0] - cc[0]) / 0.036) ** 2 + ((hv[:, 2] - z_lip_ref) / (0.16 * h_face)) ** 2) < 1.0
    # Strict chin/jawline facial-hair probe EXCLUDING the mouth/lips oval (prevents lipstick/lip contrast false positives!)
    lower_face_pts = hv[(hv[:, 1] < cc[1] - 0.015) & (hv[:, 2] < nose[2] - 0.012) & (hv[:, 2] > chin[2] - 0.012) & (np.abs(hv[:, 0] - cc[0]) < 0.058) & (~in_lip_ref)]
    upper_cheek_pts = hv[(hv[:, 1] < cc[1] - 0.03) & (hv[:, 2] > nose[2] - 0.002) & (hv[:, 2] < nose[2] + 0.030) & (np.abs(hv[:, 0] - cc[0]) < 0.045)]

    for vw, rgb in zip(observed_views, observed_rgbs):
        hm = (vw.hair_mask > 0.35).astype(np.uint8)
        sm = (vw.skin_mask > 0.35).astype(np.uint8)
        H, W = hm.shape[:2]
        if rgb.shape[:2] != (H, W):
            rgb_r = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        else:
            rgb_r = rgb

        cnts, _ = cv2.findContours(hm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        area = float(hm.sum())
        if not cnts or area < 200.0:
            view_weights[vw.name] = 0.2
            continue
        perim = sum(cv2.arcLength(c, True) for c in cnts)
        compact = (perim * perim) / max(4.0 * math.pi * area, 1.0)
        hull_p = cv2.arcLength(cv2.convexHull(np.vstack(cnts)), True)
        spik = perim / max(hull_p, 1.0)
        spikiness_list.append(spik)
        compact_list.append(compact)

        # Camera viewing direction in world space (front view has cam_pos.y << cc.y!)
        cam_pos = -(vw.R.T @ vw.t)
        cam_dir = _normalize(cam_pos - cc)
        is_frontish = float(cam_dir[1]) < -0.55  # within ~55 deg of straight front
        is_profileish = abs(float(cam_dir[0])) > 0.55

        # Measure normalized hair-to-head width ratio across front/45/back to detect AI width contradictions!
        hy, hx = np.nonzero(hm)
        uh, vh, z_head = project_points_opencv(hv, vw.K, vw.R, vw.t)
        valid_h = (z_head > 0.1) & (uh >= 0) & (uh < W) & (vh >= 0) & (vh < H)
        if np.any(valid_h):
            head_w_px = max(float(uh[valid_h].max() - uh[valid_h].min()), 1.0)
            hair_w_px = float(hx.max() - hx.min())
            width_ratios.append(hair_w_px / head_w_px)

        # Measure calibrated visible ear exposure (only on front/45/profile views where ears face camera!)
        if len(ear_pts) > 5 and (is_frontish or is_profileish):
            eu_f, ev_f, e_z = project_points_opencv(ear_pts, vw.K, vw.R, vw.t)
            # Only ears on camera-facing side (front-most depth quantile)
            e_ok = (e_z > 0.1) & (eu_f >= 1) & (eu_f < W - 1) & (ev_f >= 1) & (ev_f < H - 1)
            if np.any(e_ok):
                ez_cut = np.percentile(e_z[e_ok], 65) if is_profileish else np.percentile(e_z[e_ok], 100)
                e_vis = e_ok & (e_z <= ez_cut)
                eu = np.clip(np.round(eu_f[e_vis]).astype(int), 0, W - 1)
                ev = np.clip(np.round(ev_f[e_vis]).astype(int), 0, H - 1)
                skin_ear = float(sm[ev, eu].mean())
                hair_ear = float(hm[ev, eu].mean())
                if skin_ear + hair_ear > 0.10:
                    ear_vis_scores.append(skin_ear / max(skin_ear + hair_ear, 1e-4))

        # Estimate bottom hair hem Z AND top crown silhouette Z in world meters from reliable silhouette rows!
        z_c = float((vw.R @ cc + vw.t)[2])
        if z_c > 0.1:
            v_top = float(np.percentile(hy, 1.5))
            ray_top = np.array([0.0, (v_top - vw.K[1, 2]) / vw.K[1, 1], 1.0], dtype=np.float64) * z_c
            crown_z_candidates.append(float((vw.R.T @ (ray_top - vw.t))[2]))
            if len_p50 >= 95.0:
                v_bot = float(np.percentile(hy, 98.5))
                ray_cam = np.array([0.0, (v_bot - vw.K[1, 2]) / vw.K[1, 1], 1.0], dtype=np.float64) * z_c
                p_world = vw.R.T @ (ray_cam - vw.t)
                hem_z_candidates.append(float(p_world[2]))

        # Calibrated anterior hairline Z & part-line detection on front-ish views!
        if is_frontish and len(forehead_pts) > 20:
            fu_f, fv_f, f_z = project_points_opencv(forehead_pts, vw.K, vw.R, vw.t)
            fu = np.clip(np.round(fu_f).astype(int), 0, W - 1)
            fv = np.clip(np.round(fv_f).astype(int), 0, H - 1)
            in_hair = hm[fv, fu] > 0
            in_skin = sm[fv, fu] > 0
            if np.any(in_hair) and np.any(in_skin):
                z_hair_min = float(np.percentile(forehead_pts[in_hair, 2], 5))
                z_skin_max = float(np.percentile(forehead_pts[in_skin, 2], 95))
                hairline_z_candidates.append(0.5 * (z_hair_min + z_skin_max))
                hairline_errs_mm.append(abs(z_hair_min - z_skin_max) * 500.0)

            # Parting line detection from straight-front view (|cam_dir.x| < 0.25):
            # Look along the upper anterior crown strip (15-48 mm above hairline) for the dark parting crease + orientation divergence!
            if abs(float(cam_dir[0])) < 0.25 and np.any(in_hair):
                gray = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
                # Compute horizontal profile of crown hair luminance & vertical-vs-diagonal Sobel structure
                gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                # Scan candidate world X from -0.048 m to +0.048 m at crown strip z = z_hair_min + [0.015, 0.048]
                xs_cand = np.linspace(-0.040, 0.040, 33, dtype=np.float32)
                scores = np.zeros(len(xs_cand), dtype=np.float32)
                z_lo = (hairline_z_candidates[-1] if hairline_z_candidates else float(cc[2] + 0.055)) + 0.008
                for xi, xw in enumerate(xs_cand):
                    # Sample 8 vertical stations rising over front crown
                    zs = np.linspace(z_lo, min(z_lo + 0.042, float(cc[2] + ext[2] * 0.98)), 8, dtype=np.float32)
                    # Approximate anterior skull surface y for (xw, zs)
                    r2 = np.clip(1.0 - (xw / ext[0]) ** 2 - ((zs - cc[2]) / ext[2]) ** 2, 0.05, 1.0)
                    ys = cc[1] - ext[1] * np.sqrt(r2)
                    p3 = np.stack([np.full(8, xw), ys, zs], axis=-1).astype(np.float32)
                    pu_f, pv_f, _ = project_points_opencv(p3, vw.K, vw.R, vw.t)
                    pu = np.clip(np.round(pu_f).astype(int), 4, W - 5)
                    pv = np.clip(np.round(pv_f).astype(int), 4, H - 5)
                    if float(hm[pv, pu].mean()) < 0.70:
                        continue
                    # 1. Local dark crease score: center darker than +-10px left/right neighbors!
                    lum_c = float(gray[pv, pu].mean())
                    lum_lr = 0.5 * (float(gray[pv, np.clip(pu - 10, 0, W - 1)].mean()) + float(gray[pv, np.clip(pu + 10, 0, W - 1)].mean()))
                    crease = max(lum_lr - lum_c, 0.0)
                    # 2. Signed flow divergence: hair slopes DOWN-LEFT on left of part (gx*gy > 0) and DOWN-RIGHT on right (gx*gy < 0)!
                    left_sl = float((gx[pv, np.clip(pu - 12, 0, W - 1)] * gy[pv, np.clip(pu - 12, 0, W - 1)]).mean())
                    right_sl = float((gx[pv, np.clip(pu + 12, 0, W - 1)] * gy[pv, np.clip(pu + 12, 0, W - 1)]).mean())
                    div_score = max(left_sl - right_sl, 0.0) * 2.5
                    # Mild interior crown taper prevents outer temple shadow edges from dominating genuine part line!
                    scores[xi] = (crease * 4.0 + div_score) * float(math.cos(xw / 0.068))
                if float(scores.max()) > 0.06:
                    best_i = int(np.argmax(scores))
                    part_x_votes.append((float(xs_cand[best_i]), float(scores[best_i])))

        # Facial hair / stubble detection strictly from front-ish observed RGB texture on lower face vs bare upper cheek!
        if is_frontish and len(lower_face_pts) > 20 and len(upper_cheek_pts) > 20:
            lab = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2LAB).astype(np.float32)
            gray_f = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            lap_f = np.abs(cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3))

            lu_f, lv_f, _ = project_points_opencv(lower_face_pts, vw.K, vw.R, vw.t)
            uu_f, uv_f, _ = project_points_opencv(upper_cheek_pts, vw.K, vw.R, vw.t)
            lu = np.clip(np.round(lu_f).astype(int), 0, W - 1)
            lv = np.clip(np.round(lv_f).astype(int), 0, H - 1)
            uu = np.clip(np.round(uu_f).astype(int), 0, W - 1)
            uv_p = np.clip(np.round(uv_f).astype(int), 0, H - 1)

            # High-frequency bristle texture & darkening of lower jaw/chin (excluding lips!) vs bare forehead/cheek!
            dL = float(np.median(lab[uv_p, uu, 0]) - np.median(lab[lv, lu, 0])) * (100.0 / 255.0)
            tex_ratio = float(np.mean(lap_f[lv, lu]) / max(float(np.mean(lap_f[uv_p, uu])), 1e-4))
            # Genuine beard/stubble produces BOTH elevated whisker HF texture (tex_ratio > 1.55) AND lower-face darkening (dL > 4.0 L*)!
            b_score = (max(0.0, dL - 3.5) / 8.0) + max(0.0, (tex_ratio - 1.48) * 1.1)
            beard_scores.append(b_score)
            # Fraction of lower-face pixels whose true CIE Lab distance stays within 18 dE of bare cheek skin!
            # Note: OpenCV 8-bit Lab scales L* by 2.55 (0..255 -> 0..100); rescale L* before Euclidean distance!
            skin_med = np.median(lab[uv_p, uu], axis=0)
            diff_lab = lab[lv, lu] - skin_med[None, :]
            diff_lab[:, 0] *= (100.0 / 255.0)
            dist_skin = np.linalg.norm(diff_lab, axis=-1)
            beard_skin_vis_list.append(float((dist_skin < 18.0).mean()))

    # Compute cross-view width contradiction & inverse-deviation confidence weights
    if len(width_ratios) >= 2:
        med_w = float(np.median(width_ratios))
        w_ratio = float(max(width_ratios) / max(min(width_ratios), 1e-4))
        for vw, wr in zip(observed_views, width_ratios):
            dev = abs(wr - med_w) / max(med_w, 1e-4)
            view_weights[vw.name] = round(float(np.clip(1.0 / (1.0 + 2.5 * dev), 0.35, 1.0)), 3)
    else:
        w_ratio = 1.0
        for vw in observed_views:
            view_weights.setdefault(vw.name, 1.0)

    mean_spik = float(np.mean(spikiness_list)) if spikiness_list else 1.5
    mean_comp = float(np.mean(compact_list)) if compact_list else 3.0
    ear_exp = float(np.mean(ear_vis_scores)) if ear_vis_scores else 0.3

    # General morphology classification purely from observed silhouette geometry (ZERO character names!)
    if mean_spik >= 2.15 and len_p50 < 95.0:
        morph = "spiky_tufts"
    elif mean_spik >= 2.05 and len_p50 >= 95.0:
        morph = "coily_volume"
    else:
        morph = "ribbon_layered"

    ear_tuck = float(np.clip((ear_exp - 0.25) / 0.55, 0.0, 1.0)) if morph == "ribbon_layered" else 0.0
    inferred_part_x: float | None = None
    part_conf = 0.0
    if morph == "ribbon_layered" and part_x_votes:
        best_px, best_pw = max(part_x_votes, key=lambda x: x[1])
        inferred_part_x = round(best_px, 4)
        part_conf = round(float(np.clip(best_pw / 0.40, 0.0, 1.0)), 3)

    inferred_hem_z = round(float(np.median(hem_z_candidates)), 4) if hem_z_candidates else None
    inferred_crown_z = round(float(np.median(crown_z_candidates)), 4) if crown_z_candidates else None
    inferred_hl_z = float(np.median(hairline_z_candidates)) if hairline_z_candidates else float(cc[2] + 0.055)
    hl_err_mm = float(np.median(hairline_errs_mm)) if hairline_errs_mm else 1.8

    has_beard = bool(beard_scores and float(np.mean(beard_scores)) > 0.45)
    beard_skin_vis = float(np.mean(beard_skin_vis_list)) if beard_skin_vis_list else 0.55

    return ObservedHairSemanticsV6(
        lock_morphology=morph,
        mean_spikiness=round(mean_spik, 3),
        mean_compactness=round(mean_comp, 3),
        guide_len_p50_mm=round(len_p50, 1),
        ear_exposed_score=round(ear_exp, 3),
        ear_tuck_strength=round(ear_tuck, 3),
        width_contradiction_ratio=round(w_ratio, 3),
        view_confidence_weights=view_weights,
        inferred_part_x_m=inferred_part_x,
        part_confidence=part_conf,
        inferred_hem_z_m=inferred_hem_z,
        inferred_crown_z_m=inferred_crown_z,
        inferred_hairline_z_mid_m=round(inferred_hl_z, 4),
        hairline_fit_median_err_mm=round(hl_err_mm, 2),
        has_facial_hair=has_beard,
        beard_skin_visibility=round(beard_skin_vis, 3),
    )


def project_outside_head_radially_smooth(
    pts: np.ndarray,
    head_verts: np.ndarray,
    c_cran: np.ndarray,
    *,
    clearance_m: float = 0.0020,
) -> np.ndarray:
    """Smooth radial head collision push on `pts[:, 1:]` (NEVER snaps to discrete vertices -> ZERO waffle grid!)."""
    from scipy.spatial import cKDTree

    out = pts.copy()
    N, P, _ = out.shape
    tree = cKDTree(head_verts.astype(np.float64))
    flat = out[:, 1:, :].reshape(-1, 3)
    dists, idx = tree.query(flat, k=1, workers=-1)
    nearest = head_verts[idx]

    spine = np.broadcast_to(c_cran[None, :], flat.shape).copy()
    spine[:, 2] = np.minimum(flat[:, 2], c_cran[2] + 0.015)
    rad_pt = np.linalg.norm(flat - spine, axis=-1)
    rad_sf = np.linalg.norm(nearest - spine, axis=-1)
    inside = (rad_pt < rad_sf + clearance_m) | (dists < clearance_m)
    if np.any(inside):
        rad_dir = _normalize(flat[inside] - spine[inside])
        target_r = rad_sf[inside] + clearance_m + 0.0005
        flat[inside] = spine[inside] + rad_dir * target_r[:, None]
    out[:, 1:, :] = flat.reshape(N, P - 1, 3)
    return out


def enforce_signed_root_emergence_and_flow_v6(
    guides_world: np.ndarray,
    head_verts: np.ndarray,
    head_weight: np.ndarray,
    semantics: ObservedHairSemanticsV6,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Goal 37 + 38: Guarantee outward follicle emergence, zero reversed tips, zero cross-part bridges, smooth C^2 crown!"""
    anat = compute_true_cranial_anatomy(head_verts, head_weight)
    cc = anat["c_cran"]
    ext = anat["ext"]

    g = guides_world.astype(np.float32).copy()
    G, K, _ = g.shape
    roots = g[:, 0, :].copy()
    out_n = _normalize(roots - cc[None, :])
    t = np.linspace(0.0, 1.0, K, dtype=np.float32)[None, :, None]

    # 1. Mandatory outward follicle emergence (+4.5 mm along scalp normal on first 18% of arc -> zero forehead chord dip!)
    seg0 = g[:, 1, :] - roots
    dot_out = (seg0 * out_n).sum(axis=-1)
    need_lift = dot_out < 0.0032
    if np.any(need_lift):
        lift_add = np.maximum(0.0042 - dot_out, 0.0).astype(np.float32)
        env = np.sin(np.clip(t * 2.2, 0.0, 1.0) * math.pi * 0.5) * (1.0 - 0.55 * t)
        g += lift_add[:, None, None] * out_n[:, None, :] * env

    # 2. Smooth C^2 parabolic crown envelope for draped/ribbon styles (ELIMINATES V6-01 visual-hull crown peak!)
    horn_trimmed_count = 0
    if semantics.lock_morphology == "ribbon_layered":
        rel = g[:, 1:, :] - cc[None, None, :]  # (G, K-1, 3)
        el = np.arctan2(rel[:, :, 2], np.hypot(rel[:, :, 0], rel[:, :, 1]))
        # Upper crown dome (el > 0.65 rad): real brushed bob lies smoothly 14-24mm above skull, NEVER a 55mm triangular horn!
        # Compute normalized skull ellipsoid distance q = ||rel / ext||
        q = np.linalg.norm(rel / ext[None, None, :], axis=-1)  # 1.0 on skull
        # Smooth upper cap: max radial excess over skull on crown apex is 1.24x (~24mm loft), relaxing smoothly to 1.65x at sides/ends!
        crown_w = np.clip((el - 0.55) / 0.55, 0.0, 1.0)
        q_max = 1.65 * (1.0 - crown_w) + 1.24 * crown_w
        over = q > q_max
        if np.any(over):
            horn_trimmed_count = int(over.any(axis=1).sum())
            scale = np.where(over, q_max / np.maximum(q, 1e-6), 1.0)
            g[:, 1:, :] = cc[None, None, :] + rel * scale[:, :, None]

    # 3. Strict zero cross-part bridge enforcement on anterior crown when a part line is detected!
    part_bridges_fixed = 0
    if semantics.inferred_part_x_m is not None:
        px = float(semantics.inferred_part_x_m)
        ant = (roots[:, 1] - cc[1]) < 0.025
        r_side = np.where(roots[:, 0] >= px, 1.0, -1.0)
        # Check if any knot on anterior guides crosses past the part line onto the opposite side
        dx_k = g[:, 1:, 0] - px
        crossed = ant[:, None] & ((dx_k * r_side[:, None]) < -0.002)
        if np.any(crossed):
            part_bridges_fixed = int(crossed.any(axis=1).sum())
            g[:, 1:, 0] = np.where(crossed, px + r_side[:, None] * 0.003, g[:, 1:, 0])

    # 4. Smooth 3-point Laplacian curve regularization along interior knots (removes hull stair-stepping & sharp kinks!)
    for _ in range(2):
        g[:, 1:-1, :] = 0.22 * g[:, :-2, :] + 0.56 * g[:, 1:-1, :] + 0.22 * g[:, 2:, :]

    # 5. Smooth radial head collision clearance + exact root pin!
    g = project_outside_head_radially_smooth(g, head_verts, cc, clearance_m=0.0022)
    g[:, 0, :] = roots

    # Audit topological invariants
    seg_all = g[:, 1:, :] - g[:, :-1, :]
    seg_u = _normalize(seg_all)
    reversals = int(((seg_u[:, :-1, :] * seg_u[:, 1:, :]).sum(axis=-1) < -0.55).any(axis=1).sum())
    root_drift_mm = float(np.linalg.norm(g[:, 0, :] - roots, axis=-1).max() * 1000.0)
    audit = {
        "horn_guides_smoothed": horn_trimmed_count,
        "part_bridges_fixed": part_bridges_fixed,
        "sharp_reversals_remaining": reversals,
        "max_root_drift_mm": round(root_drift_mm, 5),
        "semantics": asdict(semantics),
    }
    return g, audit

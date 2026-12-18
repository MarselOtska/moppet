"""Automatic Non-Human Base-Head Compatibility Gate (`nonhuman_gate.py`).

Determines quantitatively — with zero character-name hardcoding — whether a subject's
turnaround photographs are structurally compatible with a canonical human base head
template (`human_base_wrap`) or require a dedicated custom non-human clay sculpt
(`custom_nonhuman_clay_sculpt`).

Multi-signal geometric evidence:
  1. MediaPipe 478 human face-landmarker detection & anthropometric ratio sanity
     (inter-pupillary ratios, brow/nose/mouth/chin proportions, eye aspect ratio).
  2. Solid foreground silhouette analysis (morphologically opened to ignore wispy
     human hair strands while preserving solid cranial crests, horns, and ridges):
       - Upper-skull crest/horn peakiness (radial high-frequency contour roughness,
         solid peak count, and convexity defect depth above eye line).
       - Lateral fin / gill / non-human protrusion ratio below ear level (bilateral
         under-cut notches and lower-face-to-neck flare anomalies).
       - Best-fit Sim(2) silhouette IoU against canonical human head priors across
         available views (front, profile, back).
  3. Advisory skin chromaticity telemetry (informational ONLY; weight = 0 so painted
     or non-melanin human characters such as blue-skinned humanoids remain compatible
     when their facial and cranial geometry is human).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize

from moppet.core.paths import find_mediapipe_face_model


@dataclass
class NonHumanGateReport:
    human_base_compatible: bool
    recommended_route: str  # "human_base_wrap" | "custom_nonhuman_clay_sculpt"
    nonhuman_score: float   # 0.0 (clearly human) -> 1.0 (strongly non-human)
    threshold: float
    reasons: list[str] = field(default_factory=list)
    mediapipe: dict[str, Any] = field(default_factory=dict)
    silhouette: dict[str, Any] = field(default_factory=dict)
    skin_chromaticity_advisory: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p


def _load_bgr(img_or_path: str | Path | np.ndarray) -> np.ndarray:
    if isinstance(img_or_path, np.ndarray):
        arr = img_or_path
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        return arr.copy()
    p = Path(img_or_path)
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(f"Could not read image: {p}")
    return im


def _segment_foreground_mask(img_bgr: np.ndarray, dist_thr: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Extract clean largest-component foreground mask from a studio backdrop image."""
    H, W = img_bgr.shape[:2]
    b_top = max(8, int(H * 0.03))
    b_side = max(8, int(W * 0.03))
    border = np.concatenate(
        [
            img_bgr[:b_top, :, :].reshape(-1, 3),
            img_bgr[: int(H * 0.55), :b_side, :].reshape(-1, 3),
            img_bgr[: int(H * 0.55), -b_side:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_bgr = np.median(border, axis=0).astype(np.float32)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg_bgr.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    dist = np.linalg.norm(lab - bg_lab[None, None, :], axis=-1)
    fg = (dist > dist_thr).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n > 1:
        best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        fg = (lbl == best).astype(np.uint8)
    # Fill interior holes so dark eyes/mouth never break outer contour metrics
    inv = 1 - fg
    ni, ilbl, _, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border_ids = set(np.unique(np.concatenate([ilbl[0, :], ilbl[-1, :], ilbl[:, 0], ilbl[:, -1]])))
    for cid in range(1, ni):
        if cid not in border_ids:
            fg[ilbl == cid] = 1
    return fg, lab


def _remove_dark_clothing_below_head(fg: np.ndarray, img_bgr: np.ndarray, lab: np.ndarray, y_hint: int | None = None) -> np.ndarray:
    """Trim dark neutral crew-neck shirts / wide shoulder torso below neck pinch for head-only analysis."""
    H, W = fg.shape
    ys, _ = np.where(fg > 0)
    if len(ys) < 100:
        return fg
    top_y = int(ys.min())
    bot_y = int(ys.max())
    span = max(bot_y - top_y, 1)

    b = img_bgr[:, :, 0].astype(np.float32)
    g = img_bgr[:, :, 1].astype(np.float32)
    r = img_bgr[:, :, 2].astype(np.float32)
    chroma = np.maximum(np.maximum(np.abs(r - g), np.abs(g - b)), np.abs(r - b))

    # Shirt pixels are dark & low-chroma in lower portion of image (below top 42% of foreground)
    y_min_shirt = y_hint if y_hint is not None else int(top_y + 0.45 * span)
    y_grid = np.arange(H)[:, None]
    dark_cloth = (fg > 0) & (lab[:, :, 0] < 122.0) & (chroma < 20.0) & (y_grid >= y_min_shirt)

    row_w = fg.sum(axis=1).astype(np.float32)
    row_cloth_frac = dark_cloth.sum(axis=1) / np.maximum(row_w, 1.0)
    wide_cloth = np.where((row_cloth_frac > 0.45) & (row_w > 0.25 * W))[0]

    out = fg.copy()
    if len(wide_cloth) > 0:
        y_collar = int(wide_cloth[0])
        out = ((out > 0) & (~dark_cloth)).astype(np.uint8)
        out[min(H - 1, y_collar + int(0.05 * span)) :, :] = 0

    # Also detect geometric neck-to-shoulder flare: find narrowest neck row in [45%, 88%] of span,
    # then cut wherever width suddenly flares > 1.38x neck width below it (removes bare/clothed shoulders!).
    y_lo = max(top_y + int(0.45 * span), y_hint - int(0.05 * span) if y_hint is not None else 0)
    y_hi = min(H - 1, top_y + int(0.88 * span))
    if y_hi > y_lo + 10:
        out_w = out.sum(axis=1).astype(np.float32)
        seg_w = out_w[y_lo:y_hi]
        pos = np.where(seg_w > 0.08 * W)[0]
        if len(pos) > 5:
            neck_rel = int(pos[int(np.argmin(seg_w[pos]))])
            neck_y = y_lo + neck_rel
            neck_w = float(out_w[neck_y])
            flare = np.where(out_w[neck_y:] > neck_w * 1.38)[0]
            if len(flare) > 0:
                out[min(H - 1, neck_y + int(flare[0])) :, :] = 0

    if y_hint is not None:
        # Never keep wide torso far below chin
        out[min(H - 1, y_hint + int(0.10 * span)) :, :] = 0

    n, lbl, st, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    if n > 1:
        best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        out = (lbl == best).astype(np.uint8)
    return out


_MP_DETECTORS: dict[str, Any] = {}


def _detect_mediapipe_rgb(img_bgr: np.ndarray, model_path: Path | None = None) -> tuple[bool, np.ndarray | None]:
    """Run MediaPipe FaceLandmarker on an in-memory BGR image. Returns (available, landmarks_478_or_None)."""
    mp_path = model_path or find_mediapipe_face_model()
    if mp_path is None or not Path(mp_path).exists():
        return False, None
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision
    except Exception:
        return False, None

    key = str(Path(mp_path).resolve())
    detector = _MP_DETECTORS.get(key)
    if detector is None:
        base_opts = mp_python.BaseOptions(model_asset_path=key)
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=base_opts,
            num_faces=1,
            min_face_detection_confidence=0.25,
            min_face_presence_confidence=0.25,
        )
        detector = mp_vision.FaceLandmarker.create_from_options(opts)
        _MP_DETECTORS[key] = detector
    rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = detector.detect(mp_img)
    if not res.face_landmarks:
        return True, None
    H, W = rgb.shape[:2]
    lm = np.array([[p.x * W, p.y * H, p.z * W] for p in res.face_landmarks[0]], dtype=np.float64)
    return True, lm


def _evaluate_landmark_sanity(lm: np.ndarray) -> dict[str, Any]:
    """Compute human anthropometric facial ratio consistency from 478 MediaPipe landmarks."""
    el = lm[[33, 133, 159, 145], :2].mean(0)
    er = lm[[263, 362, 386, 374], :2].mean(0)
    ipd = float(np.linalg.norm(er - el))
    if ipd < 8.0:
        return {"valid": False, "anomaly_score": 1.0, "ratios": {}, "anomalies": ["degenerate_ipd"]}

    eye_y = float(0.5 * (el[1] + er[1]))
    brow_y = float(0.5 * (lm[105, 1] + lm[334, 1]))
    nose_tip = lm[4, :2]
    mouth_c = 0.5 * (lm[13, :2] + lm[14, :2])
    chin = lm[152, :2]

    face_w = float(np.linalg.norm(lm[454, :2] - lm[234, :2]))
    face_h = float(np.linalg.norm(lm[152, :2] - lm[10, :2]))
    mouth_w = float(np.linalg.norm(lm[291, :2] - lm[61, :2]))
    eye_h_l = float(np.linalg.norm(lm[159, :2] - lm[145, :2]))
    eye_h_r = float(np.linalg.norm(lm[386, :2] - lm[374, :2]))
    eye_w_l = float(np.linalg.norm(lm[133, :2] - lm[33, :2]))
    eye_w_r = float(np.linalg.norm(lm[362, :2] - lm[263, :2]))
    eye_aspect = 0.5 * (eye_h_l / max(eye_w_l, 1e-6) + eye_h_r / max(eye_w_r, 1e-6))

    ratios = {
        "face_w_over_ipd": round(float(face_w / ipd), 3),
        "face_h_over_ipd": round(float(face_h / ipd), 3),
        "mouth_w_over_ipd": round(float(mouth_w / ipd), 3),
        "brow_gap_over_ipd": round(float((eye_y - brow_y) / ipd), 3),
        "eye_nose_over_ipd": round(float((nose_tip[1] - eye_y) / ipd), 3),
        "nose_mouth_over_ipd": round(float((mouth_c[1] - nose_tip[1]) / ipd), 3),
        "mouth_chin_over_ipd": round(float((chin[1] - mouth_c[1]) / ipd), 3),
        "eye_aspect": round(float(eye_aspect), 3),
    }

    # Broad human anthropometric envelopes (covers wide human age/sex/ethnicity variation)
    bounds = {
        "face_w_over_ipd": (1.65, 2.75),
        "face_h_over_ipd": (1.90, 3.25),
        "mouth_w_over_ipd": (0.55, 1.15),
        "brow_gap_over_ipd": (0.15, 0.70),
        "eye_nose_over_ipd": (0.35, 0.85),
        "nose_mouth_over_ipd": (0.25, 0.80),
        "mouth_chin_over_ipd": (0.30, 1.00),
        "eye_aspect": (0.14, 0.62),
    }
    anomalies: list[str] = []
    penalties = 0.0
    for k, (lo, hi) in bounds.items():
        val = ratios[k]
        if val < lo:
            anomalies.append(f"{k}={val:.2f}<{lo}")
            penalties += min(0.35, (lo - val) / max(hi - lo, 0.1))
        elif val > hi:
            anomalies.append(f"{k}={val:.2f}>{hi}")
            penalties += min(0.35, (val - hi) / max(hi - lo, 0.1))

    return {
        "valid": True,
        "ipd_px": round(ipd, 2),
        "eye_mid_xy": [round(float(0.5 * (el[0] + er[0])), 1), round(eye_y, 1)],
        "chin_y": round(float(chin[1]), 1),
        "ratios": ratios,
        "anomalies": anomalies,
        "anomaly_score": round(float(min(1.0, penalties)), 4),
    }


def _canonical_human_front_mask(H: int, W: int, cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    """Canonical bare human head + neck front silhouette prior."""
    mask = np.zeros((H, W), dtype=np.uint8)
    # Cranium oval + slightly tapered lower jaw + neck cylinder
    cv2.ellipse(mask, (int(round(cx)), int(round(cy - 0.08 * ry))), (max(2, int(round(rx))), max(2, int(round(0.92 * ry)))), 0, 0, 360, 1, -1)
    jaw = np.array(
        [
            [cx - 0.88 * rx, cy + 0.05 * ry],
            [cx - 0.72 * rx, cy + 0.62 * ry],
            [cx - 0.34 * rx, cy + 0.96 * ry],
            [cx, cy + 1.02 * ry],
            [cx + 0.34 * rx, cy + 0.96 * ry],
            [cx + 0.72 * rx, cy + 0.62 * ry],
            [cx + 0.88 * rx, cy + 0.05 * ry],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [jaw], 1)
    # Neck below jaw
    nw = max(2, int(round(0.54 * rx)))
    cv2.rectangle(
        mask,
        (int(round(cx - nw)), int(round(cy + 0.65 * ry))),
        (int(round(cx + nw)), min(H - 1, int(round(cy + 1.45 * ry)))),
        1,
        -1,
    )
    return mask


def _canonical_human_profile_mask(H: int, W: int, cx: float, cy: float, rx: float, ry: float, facing_left: bool = True) -> np.ndarray:
    """Canonical human head + neck profile silhouette prior."""
    mask = np.zeros((H, W), dtype=np.uint8)
    sgn = -1.0 if facing_left else 1.0
    # Rounded cranium dome
    cv2.ellipse(mask, (int(round(cx - sgn * 0.08 * rx)), int(round(cy - 0.14 * ry))), (max(2, int(round(0.95 * rx))), max(2, int(round(0.84 * ry)))), 0, 0, 360, 1, -1)
    # Face/jaw + nose bridge + chin
    face_poly = np.array(
        [
            [cx + sgn * 0.68 * rx, cy - 0.45 * ry],
            [cx + sgn * 0.98 * rx, cy + 0.14 * ry],
            [cx + sgn * 0.86 * rx, cy + 0.30 * ry],
            [cx + sgn * 0.90 * rx, cy + 0.56 * ry],
            [cx + sgn * 0.80 * rx, cy + 0.92 * ry],
            [cx + sgn * 0.10 * rx, cy + 0.96 * ry],
            [cx - sgn * 0.50 * rx, cy + 0.50 * ry],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [face_poly], 1)
    # Neck
    neck = np.array(
        [
            [cx + sgn * 0.30 * rx, cy + 0.82 * ry],
            [cx + sgn * 0.38 * rx, min(H - 1, cy + 1.45 * ry)],
            [cx - sgn * 0.68 * rx, min(H - 1, cy + 1.45 * ry)],
            [cx - sgn * 0.55 * rx, cy + 0.45 * ry],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [neck], 1)
    return mask


def _best_fit_prior_iou(mask: np.ndarray, kind: str = "front") -> float:
    """Fit canonical human silhouette prior via Sim(2) (cx, cy, rx, ry) at 160px and return max IoU."""
    H0, W0 = mask.shape
    sc = 160.0 / max(H0, W0)
    H, W = max(32, int(round(H0 * sc))), max(32, int(round(W0 * sc)))
    m = (cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0)
    ys, xs = np.nonzero(m)
    if len(ys) < 40:
        return 0.0
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    cx0 = 0.5 * (x0 + x1)
    cy0 = y0 + 0.44 * (y1 - y0)
    rx0 = max(6.0, 0.44 * (x1 - x0))
    ry0 = max(6.0, 0.44 * (y1 - y0))

    # Determine facing side for profile by comparing nose-side protrusion in mid band
    facing_left = True
    if kind == "profile":
        mid = m[int(y0 + 0.25 * (y1 - y0)) : int(y0 + 0.65 * (y1 - y0)), :]
        if mid.any():
            _, mxs = np.nonzero(mid)
            facing_left = (cx0 - float(mxs.min())) > (float(mxs.max()) - cx0)

    def _render(p: np.ndarray) -> np.ndarray:
        cx, cy, s, asp = p
        s = float(np.clip(s, 0.5, 1.8))
        asp = float(np.clip(asp, 0.72, 1.38))
        rx = rx0 * s * asp
        ry = ry0 * s
        if kind == "profile":
            pr = _canonical_human_profile_mask(H, W, cx, cy, rx, ry, facing_left=facing_left) > 0
        else:
            pr = _canonical_human_front_mask(H, W, cx, cy, rx, ry) > 0
        # Clip prior at observed bottom of cropped head/neck mask so neck crop length doesn't distort IoU
        pr[min(H, int(y1) + 2) :, :] = False
        return pr

    def _loss(p: np.ndarray) -> float:
        pr = _render(p)
        u = (pr | m).sum()
        return 1.0 - float((pr & m).sum() / u) if u else 1.0

    res = minimize(_loss, np.array([cx0, cy0, 1.0, 1.0]), method="Nelder-Mead", options={"maxiter": 80})
    return round(float(1.0 - res.fun), 4)


def _analyze_solid_head_silhouette(
    head_fg: np.ndarray,
    *,
    eye_mid_xy: tuple[float, float] | None = None,
    chin_y: float | None = None,
    view_kind: str = "front",
) -> dict[str, Any]:
    """Measure solid cranial crest roughness, upper convexity defects, lateral fin flare, and human prior IoU."""
    H, W = head_fg.shape
    ys, xs = np.nonzero(head_fg > 0)
    if len(ys) < 100:
        return {
            "upper_hf_std": 0.0,
            "upper_hf_max": 0.0,
            "upper_solid_peaks": 0,
            "max_upper_defect": 0.0,
            "max_lateral_fin_defect": 0.0,
            "lateral_fin_flare_ratio": 0.0,
            "human_prior_iou": 0.0,
        }

    top_y, bot_y = float(ys.min()), float(ys.max())
    head_h = max(bot_y - top_y, 20.0)

    # Morphological opening with radius ~2.6% of head height removes spiky wispy human hair tufts
    # while keeping rigid solid cranial crests, horns, pointed ears, and webbed gill-fins intact!
    k_rad = max(3, int(round(head_h * 0.026)))
    k_sz = 2 * k_rad + 1
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    solid = cv2.morphologyEx((head_fg > 0).astype(np.uint8), cv2.MORPH_OPEN, kern)
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
    if n > 1:
        solid = (lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))).astype(np.uint8)

    sys_y, sys_x = np.nonzero(solid > 0)
    if len(sys_y) < 100:
        solid = (head_fg > 0).astype(np.uint8)
        sys_y, sys_x = ys, xs

    s_top, s_bot = float(sys_y.min()), float(sys_y.max())
    s_h = max(s_bot - s_top, 20.0)
    if eye_mid_xy is not None:
        cx, cy = float(eye_mid_xy[0]), float(eye_mid_xy[1])
    else:
        cx = float(np.median(sys_x))
        cy = s_top + 0.42 * s_h

    # Restrict contour analysis cleanly above neck/shoulder junction
    y_cut = int(min(H - 1, chin_y + 0.10 * s_h)) if chin_y is not None else int(min(H - 1, s_top + 0.88 * s_h))
    sub = solid.copy()
    sub[y_cut:, :] = 0
    cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {
            "upper_hf_std": 0.0,
            "upper_hf_max": 0.0,
            "upper_solid_peaks": 0,
            "max_upper_defect": 0.0,
            "max_lateral_fin_defect": 0.0,
            "lateral_fin_flare_ratio": 0.0,
            "human_prior_iou": _best_fit_prior_iou(solid, kind=view_kind),
        }

    c = max(cnts, key=cv2.contourArea)
    pts = c.reshape(-1, 2).astype(np.float64)

    # 1) Upper-skull radial contour roughness & crest peak count (angles 15..165 deg above eye line)
    up_pts = pts[pts[:, 1] <= cy]
    hf_std, hf_max, n_peaks = 0.0, 0.0, 0
    if len(up_pts) > 30:
        dx = up_pts[:, 0] - cx
        dy = cy - up_pts[:, 1]
        ang = np.arctan2(dy, dx)
        rad = np.hypot(dx, dy) / s_h
        bins = np.linspace(np.deg2rad(15.0), np.deg2rad(165.0), 61)
        r_prof = []
        for i in range(60):
            m = (ang >= bins[i]) & (ang < bins[i + 1])
            if m.any():
                r_prof.append(float(rad[m].max()))
            elif r_prof:
                r_prof.append(r_prof[-1])
        if len(r_prof) >= 15:
            r_arr = np.asarray(r_prof, dtype=np.float64)
            sm_k = np.ones(9, dtype=np.float64) / 9.0
            r_sm = np.convolve(np.pad(r_arr, 4, mode="edge"), sm_k, mode="valid")
            diff = r_arr - r_sm
            hf_std = float(np.std(diff))
            hf_max = float(np.max(np.abs(diff)))
            n_peaks = int(((r_arr[1:-1] > r_arr[:-2]) & (r_arr[1:-1] > r_arr[2:]) & (diff[1:-1] > 0.008)).sum())

    # 2) Convexity defects on solid contour (separate upper skull vs lateral fin/neck notches)
    hull_idx = cv2.convexHull(c, returnPoints=False)
    defects = cv2.convexityDefects(c, hull_idx)
    max_up_def = 0.0
    lat_fin_defs: list[float] = []
    if defects is not None:
        for d in defects.reshape(-1, 4):
            s_i, e_i, f_i, depth_fp = int(d[0]), int(d[1]), int(d[2]), int(d[3])
            depth_rel = (depth_fp / 256.0) / s_h
            if depth_rel < 0.015:
                continue
            fp = pts[f_i]
            sp, ep = pts[s_i], pts[e_i]
            # Ignore defects touching the artificial horizontal bottom cut line
            if sp[1] >= y_cut - 4 or ep[1] >= y_cut - 4 or fp[1] >= y_cut - 4:
                continue
            if fp[1] < s_top + 0.28 * s_h:
                max_up_def = max(max_up_def, depth_rel)
            elif fp[1] <= cy + 0.48 * s_h:
                # Deep bilateral notch on lateral head/ear-fin junction (e.g. under webbed fins or spiky horns)
                if abs(fp[0] - cx) > 0.14 * s_h:
                    lat_fin_defs.append(depth_rel)
                elif fp[1] < cy:
                    max_up_def = max(max_up_def, depth_rel)

    max_lat_def = max(lat_fin_defs) if lat_fin_defs else 0.0
    # Count symmetric pair of deep lateral notches (e.g. both left and right ear-fins!)
    bilateral_deep_notches = sum(1 for d in lat_fin_defs if d >= 0.075)

    # 3) Lateral protrusion ratio below ear level vs upper-crown / neck width (on raw mask, preserves thin webbed fins!)
    raw_ys, raw_xs = np.nonzero(head_fg > 0)
    crown_band = (raw_ys >= s_top + 0.06 * s_h) & (raw_ys <= s_top + 0.24 * s_h)
    fin_band = (raw_ys >= s_top + 0.44 * s_h) & (raw_ys <= s_top + 0.78 * s_h)
    crown_w = float(raw_xs[crown_band].max() - raw_xs[crown_band].min()) if crown_band.sum() > 20 else 1.0
    fin_w = float(raw_xs[fin_band].max() - raw_xs[fin_band].min()) if fin_band.sum() > 20 else 0.0
    fin_flare = fin_w / max(crown_w, 1.0)

    # Also check convexity defects on the UN-OPENED head mask in the lateral fin band (captures thin translucent fins!)
    sub_raw = (head_fg > 0).astype(np.uint8).copy()
    sub_raw[y_cut:, :] = 0
    cnts_r, _ = cv2.findContours(sub_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    raw_fin_defs: list[float] = []
    if cnts_r:
        cr = max(cnts_r, key=cv2.contourArea)
        ptsr = cr.reshape(-1, 2).astype(np.float64)
        hr = cv2.convexHull(cr, returnPoints=False)
        dr = cv2.convexityDefects(cr, hr)
        if dr is not None:
            for d in dr.reshape(-1, 4):
                s_i, e_i, f_i, depth_fp = int(d[0]), int(d[1]), int(d[2]), int(d[3])
                depth_rel = (depth_fp / 256.0) / s_h
                fp, sp, ep = ptsr[f_i], ptsr[s_i], ptsr[e_i]
                if sp[1] >= y_cut - 4 or ep[1] >= y_cut - 4 or fp[1] >= y_cut - 4:
                    continue
                if depth_rel >= 0.07 and (s_top + 0.28 * s_h <= fp[1] <= cy + 0.48 * s_h):
                    # Verify this notch is on one side of midline cx (lateral fin notch, not symmetric neck bottom!)
                    if (sp[0] - cx) * (ep[0] - cx) > 0 and abs(fp[0] - cx) > 0.14 * s_h:
                        raw_fin_defs.append(depth_rel)

    prior_iou = _best_fit_prior_iou(solid, kind=view_kind)
    return {
        "upper_hf_std": round(hf_std, 4),
        "upper_hf_max": round(hf_max, 4),
        "upper_solid_peaks": int(n_peaks),
        "max_upper_defect": round(max_up_def, 4),
        "max_lateral_fin_defect": round(max(max_lat_def, max(raw_fin_defs) if raw_fin_defs else 0.0), 4),
        "bilateral_fin_notches": int(max(bilateral_deep_notches, len(raw_fin_defs))),
        "lateral_fin_flare_ratio": round(fin_flare, 3),
        "human_prior_iou": round(prior_iou, 4),
    }


def _skin_chromaticity_telemetry(img_bgr: np.ndarray, head_fg: np.ndarray, eye_mid_xy: tuple[float, float] | None) -> dict[str, Any]:
    """Advisory-only facial skin Lab chromaticity stats (weight=0 so painted humans pass cleanly)."""
    H, W = head_fg.shape
    ys, xs = np.nonzero(head_fg > 0)
    if len(ys) < 100:
        return {"advisory_only": True, "unusual_skin_hue": False}
    if eye_mid_xy is not None:
        cx, cy = int(eye_mid_xy[0]), int(eye_mid_xy[1] + 0.14 * (ys.max() - ys.min()))
    else:
        cx, cy = int(np.median(xs)), int(ys.min() + 0.50 * (ys.max() - ys.min()))
    r = max(12, int(0.08 * (ys.max() - ys.min())))
    patch = img_bgr[max(0, cy - r) : min(H, cy + r), max(0, cx - r) : min(W, cx + r)]
    if patch.size == 0:
        return {"advisory_only": True, "unusual_skin_hue": False}
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
    a_med = float(np.median(lab[:, :, 1])) - 128.0
    b_med = float(np.median(lab[:, :, 2])) - 128.0
    # Natural human melanin falls roughly in a* in [+3, +26], b* in [+4, +32]
    unusual = bool((a_med < 1.5) or (b_med < 2.0))
    return {
        "advisory_only": True,
        "median_lab_a": round(a_med, 2),
        "median_lab_b": round(b_med, 2),
        "unusual_skin_hue": unusual,
    }


def assess_human_base_compatibility(
    front_img: str | Path | np.ndarray,
    profile_img: str | Path | np.ndarray | None = None,
    back_img: str | Path | np.ndarray | None = None,
    *,
    mediapipe_model_path: Path | None = None,
    use_mediapipe: bool = True,
    threshold: float = 0.45,
) -> NonHumanGateReport:
    """Assess whether a subject's reference photos are compatible with a human base head wrap.

    Never inspects filenames or character names. Decisions are strictly geometric and landmark-based;
    painted/alien skin colors on human anatomy (e.g. blue skin) still pass as `human_base_compatible=True`.
    """
    front_bgr = _load_bgr(front_img)
    fg_raw, lab_f = _segment_foreground_mask(front_bgr)

    # 1. MediaPipe FaceLandmarker detection + anthropometric sanity
    mp_avail = False
    lm = None
    if use_mediapipe:
        mp_avail, lm = _detect_mediapipe_rgb(front_bgr, model_path=mediapipe_model_path)

    eye_mid_xy: tuple[float, float] | None = None
    chin_y: float | None = None
    mp_info: dict[str, Any] = {"available": mp_avail, "detected": lm is not None}
    mp_score = 0.0
    reasons: list[str] = []

    if lm is not None:
        sanity = _evaluate_landmark_sanity(lm)
        mp_info.update(sanity)
        if sanity.get("valid"):
            eye_mid_xy = (float(sanity["eye_mid_xy"][0]), float(sanity["eye_mid_xy"][1]))
            chin_y = float(sanity["chin_y"])
        mp_score = 0.55 * float(sanity.get("anomaly_score", 0.0))
        if sanity.get("anomalies"):
            reasons.append(f"MediaPipe facial ratio anomalies: {', '.join(sanity['anomalies'])}")
    elif mp_avail:
        # Clear failure of human face landmarker on frontal head portrait!
        mp_score = 0.52
        reasons.append("MediaPipe human face landmarker failed to detect a human face on frontal view")

    # 2. Front solid silhouette analysis (shirt-trimmed)
    y_hint = int(chin_y + 0.18 * (chin_y - eye_mid_xy[1])) if (chin_y is not None and eye_mid_xy is not None) else None
    head_fg = _remove_dark_clothing_below_head(fg_raw, front_bgr, lab_f, y_hint=y_hint)
    front_sil = _analyze_solid_head_silhouette(head_fg, eye_mid_xy=eye_mid_xy, chin_y=chin_y, view_kind="front")

    sil_bundle: dict[str, Any] = {"front": front_sil}

    # Optional profile & back silhouette corroboration
    if profile_img is not None:
        prof_bgr = _load_bgr(profile_img)
        p_fg, p_lab = _segment_foreground_mask(prof_bgr)
        p_head = _remove_dark_clothing_below_head(p_fg, prof_bgr, p_lab)
        sil_bundle["profile"] = _analyze_solid_head_silhouette(p_head, view_kind="profile")

    if back_img is not None:
        back_bgr = _load_bgr(back_img)
        b_fg, b_lab = _segment_foreground_mask(back_bgr)
        b_head = _remove_dark_clothing_below_head(b_fg, back_bgr, b_lab)
        sil_bundle["back"] = _analyze_solid_head_silhouette(b_head, view_kind="front")

    # Aggregate solid cranial crest/horn roughness across available views
    hf_stds = [v["upper_hf_std"] for v in sil_bundle.values()]
    hf_maxs = [v["upper_hf_max"] for v in sil_bundle.values()]
    solid_peaks = [v["upper_solid_peaks"] for v in sil_bundle.values()]
    prior_ious = [v["human_prior_iou"] for v in sil_bundle.values()]

    max_hf_std = max(hf_stds)
    max_hf_max = max(hf_maxs)
    max_peaks = max(solid_peaks)
    mean_prior_iou = float(np.mean(prior_ious))
    min_prior_iou = float(min(prior_ious))

    # Upper-skull solid crest/horn score: solid crests give hf_std > 0.011, peaks >= 3
    crest_score = 0.0
    if max_hf_std > 0.010 or max_peaks >= 3:
        s_std = np.clip((max_hf_std - 0.008) / 0.018, 0.0, 1.0)
        s_pk = np.clip((max_peaks - 1.0) / 4.0, 0.0, 1.0)
        s_mx = np.clip((max_hf_max - 0.022) / 0.035, 0.0, 1.0)
        crest_score = float(0.45 * s_std + 0.30 * s_pk + 0.25 * s_mx)
        if crest_score >= 0.35:
            reasons.append(
                f"Solid cranial crest/horn silhouette protrusions detected (upper_hf_std={max_hf_std:.4f}, "
                f"hf_max={max_hf_max:.4f}, solid_peaks={max_peaks})"
            )

    # Lateral fin / gill protrusion score (primarily front & back where bilateral fins flare cleanly)
    fin_views = [sil_bundle[k] for k in ("front", "back") if k in sil_bundle]
    max_fin_def = max(v["max_lateral_fin_defect"] for v in fin_views)
    max_fin_notches = max(v["bilateral_fin_notches"] for v in fin_views)
    max_fin_flare = max(v["lateral_fin_flare_ratio"] for v in fin_views)
    fin_score = 0.0
    if max_fin_def >= 0.075 and (max_fin_notches >= 2 or max_fin_flare >= 1.05):
        fin_score = float(np.clip((max_fin_def - 0.055) / 0.10, 0.0, 1.0))
        if max_fin_notches >= 2:
            fin_score = float(min(1.0, fin_score + 0.20))
        reasons.append(
            f"Bilateral lateral fin/appendage protrusions below ear level (max_notch_depth={max_fin_def:.3f}, "
            f"notches={max_fin_notches}, flare_ratio={max_fin_flare:.2f})"
        )

    # Human canonical silhouette prior mismatch score
    # Bare/haired human front/profile/back achieve ~0.82-0.94 IoU; finned/crested alien heads drop lower
    prior_mismatch = float(np.clip((0.83 - min_prior_iou) / 0.22, 0.0, 1.0))
    if prior_mismatch >= 0.30:
        reasons.append(
            f"Low Sim(2) silhouette IoU against canonical human head prior (min_iou={min_prior_iou:.3f}, mean_iou={mean_prior_iou:.3f})"
        )

    # Fuse geometric evidence cleanly:
    # - When MediaPipe detects a healthy zero-anomaly human face, spiky hair alone can perturb upper
    #   silhouette slightly; require strong bilateral fin appendages OR extreme combined crest+prior mismatch
    #   to override a verified human face.
    # - When MediaPipe fails (or pure geometry mode without MediaPipe), solid crests + fins + prior mismatch drive decision.
    if mp_avail and lm is not None and mp_info.get("anomaly_score", 1.0) < 0.15:
        nonhuman_score = float(
            np.clip(
                mp_score + 0.18 * crest_score + 0.42 * fin_score + 0.16 * prior_mismatch,
                0.0,
                1.0,
            )
        )
    elif mp_avail:
        nonhuman_score = float(
            np.clip(
                mp_score + 0.35 * crest_score + 0.35 * fin_score + 0.18 * prior_mismatch,
                0.0,
                1.0,
            )
        )
    else:
        nonhuman_score = float(
            np.clip(
                0.45 * crest_score + 0.40 * fin_score + 0.35 * prior_mismatch,
                0.0,
                1.0,
            )
        )

    compatible = bool(nonhuman_score < threshold)
    route = "human_base_wrap" if compatible else "custom_nonhuman_clay_sculpt"
    if compatible and not reasons:
        reasons.append("Human facial landmarks and cranial silhouette fall within human base head envelope")

    skin_info = _skin_chromaticity_telemetry(front_bgr, head_fg, eye_mid_xy)
    sil_bundle["summary"] = {
        "max_upper_hf_std": round(max_hf_std, 4),
        "max_upper_hf_max": round(max_hf_max, 4),
        "max_upper_solid_peaks": int(max_peaks),
        "max_lateral_fin_defect": round(max_fin_def, 4),
        "max_bilateral_fin_notches": int(max_fin_notches),
        "min_human_prior_iou": round(min_prior_iou, 4),
        "mean_human_prior_iou": round(mean_prior_iou, 4),
        "crest_score": round(crest_score, 4),
        "fin_score": round(fin_score, 4),
        "prior_mismatch_score": round(prior_mismatch, 4),
    }

    return NonHumanGateReport(
        human_base_compatible=compatible,
        recommended_route=route,
        nonhuman_score=round(nonhuman_score, 4),
        threshold=float(threshold),
        reasons=reasons,
        mediapipe=mp_info,
        silhouette=sil_bundle,
        skin_chromaticity_advisory=skin_info,
    )

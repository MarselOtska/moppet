"""Self-supervised CIE-Lab skin-vs-hair segmentation + clean skin-against-background contour extraction.

Zero hardcoded colors: learns per-subject skin Lab distribution from inner cheeks/nose (or eroded ingest skin)
and hair Lab distribution from the crown (top 14% of head_silhouette). Works identically on natural human skin
tones (e.g. subj_1003) and stylized/alien skin tones (e.g. Vela / gt_2001..2005).
"""
from __future__ import annotations

import cv2
import numpy as np

LEFT_EYE_RING = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_RING = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
CHEEK_NOSE_SEEDS = [6, 197, 195, 5, 4, 1, 50, 101, 118, 117, 280, 330, 347, 346, 9, 151, 108, 337]


def build_true_skin_mask(
    img_bgr: np.ndarray,
    head_alpha: np.ndarray,
    ingest_skin: np.ndarray | None = None,
    ingest_hair: np.ndarray | None = None,
    lm2d: np.ndarray | None = None,
    is_profile: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (true_skin_bool, hair_only_bool).

    Recovers exposed upper forehead up to the scalp part line and exposed profile face strip while
    excluding hanging hair curtains, hair bangs, specular bang glare (on profile), floating eyelashes,
    and eyeballs.
    """
    H, W = head_alpha.shape
    al = head_alpha.astype(bool)
    if al.sum() < 500:
        return al, np.zeros_like(al)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # 1. Conservative skin seed (inner nose bridge + cheeks, guaranteed exposed skin)
    sk_seed = np.zeros((H, W), bool)
    if lm2d is not None and not is_profile and len(lm2d) >= 468:
        pts = lm2d[CHEEK_NOSE_SEEDS]
        ok_p = (pts[:, 0] >= 10) & (pts[:, 0] < W - 10) & (pts[:, 1] >= 10) & (pts[:, 1] < H - 10)
        if ok_p.sum() >= 6:
            hull = cv2.convexHull(np.round(pts[ok_p]).astype(np.int32))
            tmp = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(tmp, hull, 1)
            sk_seed = (tmp > 0) & al
    if sk_seed.sum() < 300 and ingest_skin is not None:
        sk_in = ingest_skin.astype(bool) & al
        sk_seed = cv2.erode(sk_in.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
        if sk_seed.sum() < 200:
            sk_seed = sk_in

    # 2. Conservative hair seed (crown = top 14% of head_silhouette outside ingest_skin)
    ys, _ = np.nonzero(al)
    y_min, y_max = int(ys.min()), int(ys.max())
    top_cut = y_min + int(0.14 * (y_max - y_min))
    not_sk = (~ingest_skin.astype(bool)) if ingest_skin is not None else np.ones((H, W), bool)
    hr_seed = al & (np.arange(H)[:, None] <= top_cut) & not_sk
    if hr_seed.sum() < 300 and ingest_hair is not None:
        hr_seed = ingest_hair.astype(bool) & al

    if sk_seed.sum() < 150 or hr_seed.sum() < 150:
        fb = al & (~ingest_hair.astype(bool)) if ingest_hair is not None else al
        return fb, al & (~fb)

    # 3. Robust chroma-weighted Lab skin-vs-hair classifier
    s_lab = lab[sk_seed]
    h_lab = lab[hr_seed]
    s_med = np.median(s_lab, axis=0)
    h_med = np.median(h_lab, axis=0)
    sep = float(np.linalg.norm((s_med - h_med) * np.array([0.4, 1.8, 1.8], np.float32)))
    if sep < 6.0:
        fb = al & (~ingest_hair.astype(bool)) if ingest_hair is not None else al
        return fb, al & (~fb)

    if is_profile:
        # Profile views need stricter specular-bang-glare rejection so bright bangs don't hook forehead contour
        w_lab = np.array([0.18, 2.2, 2.2], np.float32)
        ds = np.linalg.norm((lab - s_med) * w_lab, axis=2)
        dh = np.linalg.norm((lab - h_med) * w_lab, axis=2)
        s_rad = max(24.0, float(np.percentile(ds[sk_seed], 98)) * 1.85)
        L_hi = float(np.percentile(s_lab[:, 0], 99.5)) + 6.0
        skin_cls = al & (ds < dh * 0.85) & (ds < s_rad) & (lab[..., 0] <= L_hi)
    else:
        w_lab = np.array([0.35, 1.8, 1.8], np.float32)
        ds = np.linalg.norm((lab - s_med) * w_lab, axis=2)
        dh = np.linalg.norm((lab - h_med) * w_lab, axis=2)
        s_rad = max(22.0, float(np.percentile(ds[sk_seed], 98)) * 1.9)
        skin_cls = al & (ds < dh * 0.92) & (ds < s_rad)

    # Preserve lips/mouth region (lip vermilion differs in chroma from cheek skin)
    if lm2d is not None and not is_profile and len(lm2d) >= 468:
        pts_l = lm2d[LIPS_OUTER]
        if ((pts_l[:, 0] >= 0) & (pts_l[:, 0] < W) & (pts_l[:, 1] >= 0) & (pts_l[:, 1] < H)).sum() >= 10:
            pts_c = np.round(np.clip(pts_l, [0, 0], [W - 1, H - 1])).astype(np.int32)
            m_lip = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m_lip, [pts_c], 1)
            m_lip = cv2.dilate(m_lip, np.ones((15, 15), np.uint8)) > 0
            skin_cls |= (m_lip & al)
    elif is_profile:
        skin_cls = cv2.morphologyEx(skin_cls.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0

    skin_cls = cv2.morphologyEx(skin_cls.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
    skin_cls = cv2.morphologyEx(skin_cls.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)) > 0

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(skin_cls.astype(np.uint8), connectivity=8)
    if n_cc > 1:
        keep_mask = np.zeros((H, W), bool)
        max_a = int(stats[1:, cv2.CC_STAT_AREA].max())
        for ci in range(1, n_cc):
            a = int(stats[ci, cv2.CC_STAT_AREA])
            if a >= max(3000, int(0.04 * max_a)) or (sk_seed & (labels == ci)).any():
                keep_mask |= (labels == ci)
        skin_cls = keep_mask

    # Guard band along hair boundary so stereo patches never straddle hair edges
    hair_approx = al & (~skin_cls)
    hair_dil = cv2.dilate(hair_approx.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    skin_safe = skin_cls & (~hair_dil)

    # Exclude MediaPipe eye openings + floating upper eyelash cards
    if lm2d is not None and not is_profile and len(lm2d) >= 468:
        for ring in (LEFT_EYE_RING, RIGHT_EYE_RING):
            pts = lm2d[ring]
            if ((pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)).all():
                m_eye = np.zeros((H, W), np.uint8)
                cv2.fillPoly(m_eye, [np.round(pts).astype(np.int32)], 1)
                kern = np.zeros((35, 19), np.uint8)
                kern[:27, :] = 1
                m_eye = cv2.dilate(m_eye, kern) > 0
                skin_safe &= (~m_eye)

    dark_eye = al & (lab[..., 0] < max(35.0, float(np.percentile(s_lab[:, 0], 5)) * 0.45))
    skin_safe &= (~cv2.dilate(dark_eye.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool))

    return skin_safe, al & (~skin_cls)


def extract_true_skin_contours(head_alpha: np.ndarray, true_skin: np.ndarray, max_pts: int = 6000) -> np.ndarray:
    """Extract clean skin-against-background occluding contour points (excluding hair & cropped image borders)."""
    al_u8 = (head_alpha.astype(np.uint8)) * 255
    cs, _ = cv2.findContours(al_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2), np.float32)
    pts = np.concatenate([c[:, 0, :] for c in cs], axis=0)
    H, W = head_alpha.shape
    not_border = (pts[:, 0] > 3) & (pts[:, 0] < W - 4) & (pts[:, 1] > 3) & (pts[:, 1] < H - 4)
    pts = pts[not_border]
    if len(pts) == 0:
        return np.zeros((0, 2), np.float32)
    sk_dil = cv2.dilate(true_skin.astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
    pts = pts[sk_dil[pts[:, 1], pts[:, 0]]].astype(np.float32)
    if len(pts) > max_pts:
        step = max(1, len(pts) // max_pts)
        pts = pts[::step]
    return pts

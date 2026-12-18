"""Major facial feature pinpointing, per-feature 1:1 mm diagnostics, and contour/delta overlay drawing."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

# Canonical MediaPipe 478 landmark index groups for major anatomical features
FEATURE_GROUPS: dict[str, list[int]] = {
    "eye_right": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
    "eye_left": [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398],
    "brow_right": [46, 53, 52, 65, 55, 70, 63, 105, 66, 107],
    "brow_left": [276, 283, 282, 295, 285, 300, 293, 334, 296, 336],
    "nose": [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 48, 115, 220, 45, 275, 440, 344, 278],
    "cheekbones": [234, 93, 132, 58, 123, 116, 117, 118, 50, 205, 454, 323, 361, 288, 352, 345, 346, 347, 280, 425],
    "lips": [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146],
    "jaw_chin": [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 93, 132, 58],
}

# Ordered polylines for clean visual contour rendering on overlay sheets
FEATURE_POLYLINES: dict[str, tuple[list[int], bool]] = {
    "eye_right": ([33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], True),
    "eye_left": ([362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382], True),
    "brow_right": ([70, 63, 105, 66, 107], False),
    "brow_left": ([300, 293, 334, 296, 336], False),
    "nose_bridge": ([168, 6, 197, 195, 5, 4, 1, 2], False),
    "nose_base": ([48, 115, 98, 97, 2, 326, 327, 344, 278], False),
    "lips_outer": ([61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146], True),
    "cheek_jaw_oval": ([127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356], False),
}


def feature_landmark_weights(n_landmarks: int = 478) -> np.ndarray:
    """Return per-landmark optimization weights emphasizing exact eye fissure, outer lip vermilion,
    chiseled jawline, brow arch, cheekbones & nose — while zeroing folded interior mouth-bag & iris points."""
    w = np.ones(n_landmarks, dtype=np.float32)
    if n_landmarks < 468:
        return w
    boosts = {
        "eye_left": 5.4,
        "eye_right": 5.4,
        "lips": 5.2,
        "jaw_chin": 6.4,
        "brow_left": 4.2,
        "brow_right": 4.2,
        "cheekbones": 4.4,
        "nose": 4.0,
    }
    for feat, mult in boosts.items():
        for idx in FEATURE_GROUPS[feat]:
            if idx < n_landmarks:
                w[idx] = max(w[idx], mult)
    # Eye canthi & true eyelid-margin anchors (locks wide almond eye opening & exact canthal tilt!)
    for idx in (33, 133, 159, 160, 161, 145, 362, 263, 386, 387, 388, 374):
        if idx < n_landmarks:
            w[idx] = max(w[idx], 7.2)
    # Cupid's bow & mouth corners (locks lip fullness & width cleanly without pinching corners!)
    for idx in (61, 291, 37, 0, 267, 17):
        if idx < n_landmarks:
            w[idx] = max(w[idx], 5.8)
    # Nasal dorsum, tip, subnasale & alar wings (enables crisp nose-shape adaptation across phenotypes!)
    for idx in (168, 6, 197, 195, 5, 4, 1, 2, 98, 327, 48, 278, 115, 344):
        if idx < n_landmarks:
            w[idx] = max(w[idx], 6.2)
    # Gonial jaw corners & chin tip (locks razor-sharp V-jawline!)
    for idx in (172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397):
        if idx < n_landmarks:
            w[idx] = max(w[idx], 6.8)
    # Outer cheek-jaw temple anchors
    for idx in (127, 234, 454, 356):
        if idx < n_landmarks:
            w[idx] = max(w[idx], 4.2)
    # ZERO interior folded mouth-bag landmarks (78..95, 13, 14): pulling inner wet-lip vertices against
    # outer vermilion causes severe lower-lip/chin triangle inversion! Outer lip vermilion drives shape cleanly.
    for idx in _INNER_LIP:
        if idx < n_landmarks:
            w[idx] = 0.0
    # Downweight iris center landmarks inside eyeball socket so gaze doesn't pull eyelid skin
    if n_landmarks >= 478:
        w[468:478] = 0.0
    return w


# Bilateral MediaPipe landmark pairs on the outer cheek/temple/jaw contour that must sit at symmetric depth
_BILATERAL_CONTOUR_PAIRS: list[tuple[int, int]] = [
    (234, 454), (93, 323), (132, 361), (127, 356), (172, 397), (58, 288),
    (136, 365), (150, 379), (149, 378), (176, 400), (148, 377),
    (162, 389), (21, 251), (54, 284), (103, 332), (215, 435), (177, 401),
    (34, 264), (139, 368), (123, 352), (147, 376), (187, 411),
]


# MediaPipe's inner lip loop can project through the mouth to the pharynx.
_INNER_LIP = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)


def _lip_reference(
    points: np.ndarray, hits: list[bool]
) -> tuple[float, np.ndarray] | None:
    """Return span and a supported dry lip ring, or no depth reference."""
    outer = np.asarray(FEATURE_GROUPS["lips"])
    if len(points) <= max(_INNER_LIP) or not hits[61] or not hits[291]:
        return None
    span = abs(points[291, 0] - points[61, 0])
    valid = np.asarray(hits, dtype=bool)[outer] & np.isfinite(points[outer]).all(axis=1)
    if not np.isfinite(span) or span <= 1e-8 or valid.sum() < 6:
        return None
    return float(span), points[outer[valid]]


def _reject_mouth_cavity_hits(points: np.ndarray, hits: list[bool]) -> None:
    """Reject recessed lip rays relative to the *local* dry lip surface.

    Each adapter has a different origin. In the shared frontal frame X is
    lateral and positive Y goes into the face. Interpolate the lip envelope
    from the nearest valid outer samples in X. Use the mouth span to scale
    the depth margin. Neither chin nor jaw samples are mouth rays.
    """
    reference = _lip_reference(points, hits)
    if reference is None:
        return
    span, ring = reference
    outer = FEATURE_GROUPS["lips"]
    for idx in (*_INNER_LIP, *outer):
        if not hits[idx]:
            continue
        x, depth = points[idx, :2]
        if not np.isfinite([x, depth]).all():
            hits[idx] = False
            continue
        # Median of the nearest five resists a stray hit on the outer rim
        # itself. The tolerance admits the wet lip and recessed commissures.
        near = np.argpartition(np.abs(ring[:, 0] - x), 4)[:5]
        if depth - np.median(ring[near, 1]) > 0.30 * span:
            hits[idx] = False


def sanitize_landmark_map(
    landmark_map: dict[str, Any] | None,
    neutral_verts: np.ndarray,
    faces: np.ndarray,
) -> dict[str, Any] | None:
    """Repair ray-through-hole depth defects in canonical MPFB2 landmark_map.json (pure geometry, zero mutation of file):
      1. Re-projects recessed eye-socket outliers (e.g. 161, 246, 388, 466 sitting 21mm inside eye socket) onto
         the true anterior eyelid rim face using their immediate intact eyelid neighbors.
      2. Rejects cavity hits against the local lip envelope, independent of rig origin.
      3. Symmetrizes asymmetric left/right cheek/temple/jaw contour pairs (e.g. 454 sitting 22mm deeper than 234!)
         onto the cleaner anterior mirror face on neutral_verts.
    """
    if landmark_map is None:
        return None
    from scipy.spatial import cKDTree

    out = {
        "count": int(landmark_map["count"]),
        "face_idx": list(landmark_map["face_idx"]),
        "bary": [list(b) for b in landmark_map["bary"]],
        "ray_hit": list(landmark_map.get("ray_hit", [True] * int(landmark_map["count"]))),
    }
    fi = np.asarray(out["face_idx"], dtype=np.int64)
    bc = np.asarray(out["bary"], dtype=np.float64)
    n_lm = min(len(fi), 468)
    pts = (neutral_verts[faces[fi[:n_lm]]].astype(np.float64) * bc[:n_lm, :, None]).sum(axis=1)

    # Precompute face centroids & normals for fast anterior surface re-projection
    v0 = neutral_verts[faces[:, 0]].astype(np.float64)
    v1 = neutral_verts[faces[:, 1]].astype(np.float64)
    v2 = neutral_verts[faces[:, 2]].astype(np.float64)
    f_cent = (v0 + v1 + v2) / 3.0
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    # Anterior/lateral exterior head faces (excluding inner eye sockets & throat cavity!)
    z_top = float(neutral_verts[:, 2].max())
    ext_face_mask = (f_cent[:, 2] > z_top - 0.28) & (fn[:, 1] < 0.35)
    ext_f_idx = np.nonzero(ext_face_mask)[0]
    ext_tree = cKDTree(f_cent[ext_f_idx])

    def _snap_to_face(target_xyz: np.ndarray, y_max_lim: float | None = None) -> tuple[int, list[float]]:
        if y_max_lim is not None:
            sub_m = ext_face_mask & (f_cent[:, 1] < y_max_lim)
            sub_idx = np.nonzero(sub_m)[0]
            if len(sub_idx) > 10:
                d = np.linalg.norm(f_cent[sub_idx] - target_xyz[None, :], axis=1)
                best_f = int(sub_idx[int(np.argmin(d))])
                return best_f, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        _, k = ext_tree.query(target_xyz, k=1)
        best_f = int(ext_f_idx[int(k)])
        return best_f, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]

    # 1. Repair recessed eye-socket outliers AND snap upper/lower eyelid landmarks onto the TRUE physical
    #    eyelid aperture rim! On MPFB2 HD, canonical raycast lands lm159/386 ~1.7mm ABOVE the physical upper lid edge
    #    and lm145/374 ~1.0mm BELOW the lower lid edge (11.0mm vs 8.4mm true opening), causing optimization to
    #    squeeze the physical eye hole almost completely shut! Snapping onto the true lid rim keeps wide open eyes!
    for eye_key, up_ids, lo_ids in (
        ("eye_right", [160, 159, 158], [144, 145, 153]),
        ("eye_left", [387, 386, 385], [373, 374, 380]),
    ):
        ring = FEATURE_POLYLINES[eye_key][0]
        # A failed ray stores a fallback vertex. It must not set the aperture
        # depth, serve as an interpolation neighbour or steer a valid margin.
        live = [i for i in ring if out["ray_hit"][i] and np.isfinite(pts[i]).all()]
        if len(live) < 3:
            continue
        med_y = float(np.median(pts[live, 1]))
        n_r = len(live)
        for pos, idx in enumerate(live):
            if pts[idx, 1] > med_y + 0.008:
                prev_ok = next(
                    (live[pos - k] for k in range(1, n_r) if pts[live[pos - k], 1] <= med_y + 0.006),
                    None,
                )
                next_ok = next(
                    (live[(pos + k) % n_r] for k in range(1, n_r) if pts[live[(pos + k) % n_r], 1] <= med_y + 0.006),
                    None,
                )
                if prev_ok is not None and next_ok is not None:
                    tgt = pts[idx].copy()
                    tgt[1] = 0.5 * (pts[prev_ok, 1] + pts[next_ok, 1])
                    bf, bb = _snap_to_face(tgt, y_max_lim=med_y + 0.006)
                    out["face_idx"][idx] = bf
                    out["bary"][idx] = bb
                    pts[idx] = f_cent[bf]

        # Re-snap upper eyelid margin landmarks onto the true lower anterior edge of the upper eyelid
        # and lower eyelid margin landmarks onto the true upper anterior edge of the lower eyelid!
        if up_ids[1] not in live or lo_ids[1] not in live:
            continue
        z_eye_mid = 0.5 * (float(pts[up_ids[1], 2]) + float(pts[lo_ids[1], 2]))
        for idx in up_ids:
            if idx not in live:
                continue
            px, py, pz = pts[idx]
            # Candidate anterior upper-lid faces at same X, above eye midpoint, below current landmark
            cand = np.nonzero(
                ext_face_mask
                & (np.abs(f_cent[:, 0] - px) < 0.0024)
                & (f_cent[:, 1] < med_y + 0.0045)
                & (f_cent[:, 2] > z_eye_mid + 0.0012)
                & (f_cent[:, 2] <= pz + 0.0010)
            )[0]
            if len(cand) > 0:
                # Lowest Z anterior face at this X is the EXACT physical upper eyelid margin!
                best_f = int(cand[int(np.argmin(f_cent[cand, 2]))])
                out["face_idx"][idx] = best_f
                out["bary"][idx] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
                pts[idx] = f_cent[best_f]
        for idx in lo_ids:
            if idx not in live:
                continue
            px, py, pz = pts[idx]
            cand = np.nonzero(
                ext_face_mask
                & (np.abs(f_cent[:, 0] - px) < 0.0024)
                & (f_cent[:, 1] < med_y + 0.0045)
                & (f_cent[:, 2] < z_eye_mid - 0.0012)
                & (f_cent[:, 2] >= pz - 0.0010)
            )[0]
            if len(cand) > 0:
                # Highest Z anterior face at this X is the EXACT physical lower eyelid margin!
                best_f = int(cand[int(np.argmax(f_cent[cand, 2]))])
                out["face_idx"][idx] = best_f
                out["bary"][idx] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
                pts[idx] = f_cent[best_f]

    # Use the same dry lip reference as identity refinement. Never invalidate the
    # chin, alae or jaw based on the depth of the face in armature coordinates.
    if _lip_reference(pts, out["ray_hit"]) is None:
        # Without a supported dry lip ring the camera cannot distinguish
        # recessed mouth-bag rays from a real closed seam.
        for idx in _INNER_LIP:
            if idx < n_lm:
                out["ray_hit"][idx] = False
    else:
        _reject_mouth_cavity_hits(pts, out["ray_hit"])

    # The canonical head mesh is symmetric about its own midline. Infer that
    # plane from the neutral mesh, independently of a missed or asymmetric ray.
    head_x = neutral_verts[neutral_verts[:, 2] > z_top - 0.28, 0].astype(np.float64)
    mid_x = float(np.median(head_x))
    for r_id, l_id in _BILATERAL_CONTOUR_PAIRS:
        if r_id >= n_lm or l_id >= n_lm:
            continue
        # A cheek fallback can be far more anterior than the actual jaw.
        # Mirroring it would replace the valid contralateral observation.
        if not out["ray_hit"][r_id] or not out["ray_hit"][l_id]:
            continue
        pr, pl = pts[r_id], pts[l_id]
        if abs(pr[1] - pl[1]) > 0.005:
            # More negative Y is more anterior (true facial contour instead of behind-ear temple!)
            if pr[1] < pl[1]:
                tgt = np.array([2 * mid_x - pr[0], pr[1], pr[2]], dtype=np.float64)
                bf, bb = _snap_to_face(tgt)
                out["face_idx"][l_id] = bf
                out["bary"][l_id] = bb
                pts[l_id] = f_cent[bf]
            else:
                tgt = np.array([2 * mid_x - pl[0], pl[1], pl[2]], dtype=np.float64)
                bf, bb = _snap_to_face(tgt)
                out["face_idx"][r_id] = bf
                out["bary"][r_id] = bb
                pts[r_id] = f_cent[bf]

    return out


def compute_per_feature_errors(
    lm_ref: np.ndarray,
    lm_ren: np.ndarray,
    *,
    ipd_mm: float = 63.0,
    align_by_eyes: bool = False,
) -> dict[str, dict[str, float]]:
    """Compute exact per-feature 1:1 millimeter error & directional (dx_mm, dy_mm) shift.

    When `align_by_eyes=False` (true 1:1 calibrated camera render), measures raw pixel-space error
    converted via reference IPD -> mm. Positive dx_mm means model feature is too far RIGHT on screen;
    positive dy_mm means model feature is too far DOWN on screen.
    """
    if len(lm_ref) < 468 or len(lm_ren) < 468:
        return {}

    eye_r_ref = lm_ref[[33, 133]].mean(axis=0)
    eye_l_ref = lm_ref[[362, 263]].mean(axis=0)
    ipd_px = max(float(np.linalg.norm(eye_l_ref - eye_r_ref)), 1.0)
    px_to_mm = ipd_mm / ipd_px

    a = lm_ref[:468].astype(np.float64)
    b = lm_ren[:468].astype(np.float64)
    if align_by_eyes:
        eye_r_ren = lm_ren[[33, 133]].mean(axis=0)
        eye_l_ren = lm_ren[[362, 263]].mean(axis=0)
        ipd_ren = max(float(np.linalg.norm(eye_l_ren - eye_r_ren)), 1.0)
        c_ref = 0.5 * (eye_l_ref + eye_r_ref)
        c_ren = 0.5 * (eye_l_ren + eye_r_ren)
        b = (b - c_ren) * (ipd_px / ipd_ren) + c_ref

    report: dict[str, dict[str, float]] = {}
    for feat, idxs in FEATURE_GROUPS.items():
        diff_mm = (b[idxs] - a[idxs]) * px_to_mm
        dists = np.linalg.norm(diff_mm, axis=1)
        mean_vec = diff_mm.mean(axis=0)
        report[feat] = {
            "mean_mm": round(float(dists.mean()), 2),
            "max_mm": round(float(dists.max()), 2),
            "dx_mm": round(float(mean_vec[0]), 2),
            "dy_mm": round(float(mean_vec[1]), 2),
        }

    # Explicit width & contour diagnostics for cheekbones, jaw, and eyes (left vs right span in mm)
    cheek_ref_w = float(np.linalg.norm(a[454] - a[234])) * px_to_mm
    cheek_ren_w = float(np.linalg.norm(b[454] - b[234])) * px_to_mm
    jaw_ref_w = float(np.linalg.norm(a[397] - a[172])) * px_to_mm
    jaw_ren_w = float(np.linalg.norm(b[397] - b[172])) * px_to_mm
    mouth_ref_w = float(np.linalg.norm(a[291] - a[61])) * px_to_mm
    mouth_ren_w = float(np.linalg.norm(b[291] - b[61])) * px_to_mm
    report["_widths_mm"] = {
        "cheekbone_width_diff_mm": round(cheek_ren_w - cheek_ref_w, 2),
        "jaw_width_diff_mm": round(jaw_ren_w - jaw_ref_w, 2),
        "mouth_width_diff_mm": round(mouth_ren_w - mouth_ref_w, 2),
    }
    return report


def extract_neck_and_ear_contours(skin_mask: np.ndarray) -> list[np.ndarray]:
    """Extract outer skin silhouette polylines (ears, cheek profile, jaw, neck lines)."""
    contours, _ = cv2.findContours((skin_mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv2.contourArea(c) > 250]


def make_alpha_overlay(ref_rgb: np.ndarray, ren_rgba: np.ndarray, alpha: float = 0.50) -> np.ndarray:
    """Blend rendered model directly over the reference photo at 1:1 scale with transparency."""
    h, w = ref_rgb.shape[:2]
    ren_rs = cv2.resize(ren_rgba, (w, h), interpolation=cv2.INTER_AREA)
    ren_rgb = ren_rs[..., :3].astype(np.float32)
    ren_a = (ren_rs[..., 3:4].astype(np.float32) / 255.0) * float(alpha)
    out = ref_rgb.astype(np.float32) * (1.0 - ren_a) + ren_rgb * ren_a
    return np.clip(out, 0, 255).astype(np.uint8)


def make_feature_delta_map(
    ref_rgb: np.ndarray,
    ren_rgba: np.ndarray,
    lm_ref: np.ndarray | None,
    lm_ren: np.ndarray | None,
    ref_skin_mask: np.ndarray | None = None,
    feature_errors: dict[str, Any] | None = None,
) -> np.ndarray:
    """Create a 1:1 diagnostic overlay:
      - Dimmed reference backdrop
      - CYAN: reference silhouette / neck lines / ear contour + MediaPipe facial features
      - MAGENTA: rendered model silhouette / neck lines + MediaPipe facial features
      - RED: residual vectors pointing from reference -> model feature points
      - HUD legend listing exact per-feature millimeter errors
    """
    h, w = ref_rgb.shape[:2]
    canvas = (ref_rgb.astype(np.float32) * 0.45).astype(np.uint8)

    # 1. Draw outer skin/head & neck silhouettes: CYAN = reference, MAGENTA = render
    if ref_skin_mask is not None:
        rm = cv2.resize(ref_skin_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        for c in extract_neck_and_ear_contours(rm):
            cv2.drawContours(canvas, [c], -1, (0, 220, 255), 2)  # Cyan in RGB

    ren_rs = cv2.resize(ren_rgba, (w, h), interpolation=cv2.INTER_AREA)
    ren_mask = (ren_rs[..., 3] > 30).astype(np.uint8) * 255
    for c in extract_neck_and_ear_contours(ren_mask):
        cv2.drawContours(canvas, [c], -1, (255, 60, 220), 2)  # Magenta in RGB

    # 2. Draw MediaPipe major feature polylines & red delta vectors
    if lm_ref is not None and len(lm_ref) >= 468:
        for _, (idxs, closed) in FEATURE_POLYLINES.items():
            pts = np.rint(lm_ref[idxs]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], closed, (0, 245, 255), 2, cv2.LINE_AA)

    if lm_ren is not None and len(lm_ren) >= 468:
        # Scale lm_ren to reference image resolution if render was smaller
        for _, (idxs, closed) in FEATURE_POLYLINES.items():
            pts = np.rint(lm_ren[idxs]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts], closed, (255, 70, 235), 2, cv2.LINE_AA)

        if lm_ref is not None and len(lm_ref) >= 468:
            # Draw red residual vectors on key cheek, jaw, nose, lip, eye landmarks
            key_pts = sorted(set(sum(FEATURE_GROUPS.values(), [])))[::3]
            for idx in key_pts:
                p0 = tuple(np.rint(lm_ref[idx]).astype(int))
                p1 = tuple(np.rint(lm_ren[idx]).astype(int))
                cv2.line(canvas, p0, p1, (255, 40, 40), 2, cv2.LINE_AA)

    # 3. Compact HUD legend in top-left corner
    y_txt = 28
    cv2.putText(canvas, "CYAN=Ref  MAGENTA=Model  RED=Delta", (12, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 245, 255), 2, cv2.LINE_AA)
    if feature_errors:
        for k, v in feature_errors.items():
            y_txt += 22
            if k == "_widths_mm":
                txt = f"width_diff: cheek={v['cheekbone_width_diff_mm']:+.1f}mm jaw={v['jaw_width_diff_mm']:+.1f}mm mouth={v['mouth_width_diff_mm']:+.1f}mm"
            else:
                txt = f"{k}: {v['mean_mm']:.1f}mm (dx={v['dx_mm']:+.1f}, dy={v['dy_mm']:+.1f})"
            cv2.putText(canvas, txt, (12, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 235, 180), 1, cv2.LINE_AA)

    return canvas

"""Vertical + Horizontal multi-view alignment & verification before Pixal3D / TRELLIS.2 MV.

Eliminates BOTH vertical framing drift (which causes double brows/noses/lips) AND
horizontal rotation-axis / roll / symmetry drift across Front, Right, Left, and Back views.
Supports:
  - Human/humanoid bare or haired heads (MediaPipe + silhouette contour fusion)
  - Non-humanoid / alien heads (e.g. Thessk Vor: pure silhouette/contour V+H alignment fallback)
  - Full-body turnarounds (crown-to-sole vertical + torso/pelvis centerline horizontal alignment)
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


@dataclass
class ViewVHMetrics:
    name: str
    kind: str
    roll_deg: float
    crown_y: float
    bottom_y: float
    height_px: float
    midline_x: float
    left_x: float
    right_x: float
    width_px: float
    h_center_err_px: float
    h_symmetry_err_px: float
    anchors_y: dict[str, float]
    anchors_x: dict[str, float]


@dataclass
class MVAlignReport:
    canvas_size: int
    mode: str
    y_cut: int | None
    v_max_resid_px: float
    h_max_center_err_px: float
    h_max_symmetry_err_px: float
    h_profile_mirror_err_px: float
    passed_vh_gate: bool
    views: dict[str, dict]
    verify_image: str


def segment_foreground(
    img_bgr: np.ndarray,
    *,
    exclude_dark_shirt_below_frac: float | None = None,
    dist_thr: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Segment foreground subject from uniform studio background using border median Lab distance."""
    H, W = img_bgr.shape[:2]
    border = np.concatenate(
        [
            img_bgr[: max(12, int(H * 0.03)), :, :].reshape(-1, 3),
            img_bgr[: int(H * 0.65), : max(12, int(W * 0.03)), :].reshape(-1, 3),
            img_bgr[: int(H * 0.65), -max(12, int(W * 0.03)) :, :].reshape(-1, 3),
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

    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = (labels == best).astype(np.uint8)

    if exclude_dark_shirt_below_frac is not None:
        b = img_bgr[:, :, 0].astype(np.float32)
        r = img_bgr[:, :, 2].astype(np.float32)
        y_idx = np.arange(H)[:, None]
        shirt = (fg > 0) & (lab[:, :, 0] < 118.0) & (np.abs(b - r) < 16.0) & (y_idx > H * exclude_dark_shirt_below_frac)
        # Dilate shirt mask slightly so 1-2px anti-aliased shirt outlines never linger as ghost loops!
        shirt_dil = cv2.dilate(shirt.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
        fg = ((fg > 0) & (~shirt_dil)).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        num2, lab2, st2, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if num2 > 1:
            best2 = 1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA]))
            fg = (lab2 == best2).astype(np.uint8)

    return fg, bg_bgr


def _try_mediapipe(img_path: Path) -> np.ndarray | None:
    try:
        from moppet.base.landmark_map import detect_mediapipe_landmarks_2d
        from moppet.core.paths import find_mediapipe_face_model

        mp_p = find_mediapipe_face_model()
        lm = detect_mediapipe_landmarks_2d(img_path, mp_p)
        if lm is not None and len(lm) >= 468:
            return np.asarray(lm, dtype=np.float64)
    except Exception:
        pass
    return None


def _measure_view_vh(
    img_bgr: np.ndarray,
    fg: np.ndarray,
    kind: str,
    *,
    img_path: Path | None = None,
    use_mediapipe: bool = True,
) -> dict[str, float | dict[str, float]]:
    """Measure both vertical and horizontal anatomical anchors for a single view."""
    H, W = img_bgr.shape[:2]
    ys, xs = np.where(fg > 0)
    if len(ys) < 50:
        raise ValueError(f"Empty foreground mask for view kind={kind}")
    crown_y = float(ys.min())
    bottom_y = float(ys.max())
    left_x = float(xs.min())
    right_x = float(xs.max())
    roll_deg = 0.0
    anchors_y: dict[str, float] = {"crown_y": crown_y, "bottom_y": bottom_y}
    anchors_x: dict[str, float] = {"left_x": left_x, "right_x": right_x}

    lm = _try_mediapipe(img_path) if (use_mediapipe and img_path is not None and kind == "front") else None
    if lm is not None and kind == "front":
        eye_l = np.mean(lm[[33, 133, 159, 145]], axis=0)
        eye_r = np.mean(lm[[263, 362, 386, 374]], axis=0)
        dx_e, dy_e = float(eye_r[0] - eye_l[0]), float(eye_r[1] - eye_l[1])
        roll_deg = math.degrees(math.atan2(dy_e, max(abs(dx_e), 1e-6)))
        eye_y = float(0.5 * (eye_l[1] + eye_r[1]))
        brow_y = float(0.5 * (lm[105, 1] + lm[334, 1]))
        nose_y = float(lm[4, 1])
        mouth_y = float(0.5 * (lm[13, 1] + lm[14, 1]))
        chin_y = float(lm[152, 1])
        midline_x = float(np.median([0.5 * (eye_l[0] + eye_r[0]), lm[4, 0], lm[152, 0]]))
        # Measure ear/head outer horizontal span at eye-to-nose vertical band
        ear_band = (ys >= eye_y - 0.04 * H) & (ys <= mouth_y)
        ex = xs[ear_band] if ear_band.any() else xs
        ear_l_x, ear_r_x = float(ex.min()), float(ex.max())
        anchors_y.update(
            brow_y=brow_y,
            eye_y=eye_y,
            nose_y=nose_y,
            mouth_y=mouth_y,
            chin_y=chin_y,
        )
        anchors_x.update(
            midline_x=midline_x,
            eye_l_x=float(eye_l[0]),
            eye_r_x=float(eye_r[0]),
            ear_l_x=ear_l_x,
            ear_r_x=ear_r_x,
        )
        h_sym = abs((midline_x - ear_l_x) - (ear_r_x - midline_x))
        return {
            "roll_deg": roll_deg,
            "midline_x": midline_x,
            "h_symmetry_err_px": float(h_sym),
            "anchors_y": anchors_y,
            "anchors_x": anchors_x,
        }

    # Silhouette / contour-based V+H anchors (works for profiles, back, full-body, and non-humanoids!)
    if kind in ("right", "left"):
        # Right-facing profile has nose on max-X; left-facing has nose on min-X
        x_front = np.full(H, -1.0, dtype=np.float64)
        x_back = np.full(H, -1.0, dtype=np.float64)
        for y in range(int(crown_y), int(min(H - 1, bottom_y))):
            rx = np.where(fg[y] > 0)[0]
            if len(rx) > 8:
                if kind == "right":
                    x_front[y], x_back[y] = float(rx.max()), float(rx.min())
                else:
                    x_front[y], x_back[y] = float(rx.min()), float(rx.max())

        h_span = max(bottom_y - crown_y, 1.0)
        n_lo = int(crown_y + 0.30 * h_span)
        n_hi = int(min(H - 1, crown_y + 0.68 * h_span))
        valid = np.where(x_front[n_lo:n_hi] > 0)[0]
        if len(valid):
            if kind == "right":
                nose_y = float(n_lo + valid[int(np.argmax(x_front[n_lo + valid]))])
            else:
                nose_y = float(n_lo + valid[int(np.argmin(x_front[n_lo + valid]))])
            nose_x = float(x_front[int(nose_y)])
            back_x = float(np.median(x_back[max(int(crown_y + 0.25 * h_span), 0) : max(int(crown_y + 0.55 * h_span), 1)]))
        else:
            nose_y = crown_y + 0.50 * h_span
            nose_x = right_x if kind == "right" else left_x
            back_x = left_x if kind == "right" else right_x

        # Neck axis X (below chin/jaw, bottom 15% of foreground) gives true vertical turntable axis!
        nk_band = ys > (crown_y + 0.80 * h_span)
        neck_x = float(np.median(xs[nk_band])) if nk_band.sum() > 20 else float(0.5 * (left_x + right_x))
        # Also blend 50/50 with head bbox midpoint so extreme snouts don't drift off canvas
        head_band = ys < (crown_y + 0.78 * h_span)
        h_xs = xs[head_band] if head_band.any() else xs
        bbox_cx = float(0.5 * (h_xs.min() + h_xs.max()))
        midline_x = 0.60 * bbox_cx + 0.40 * neck_x

        anchors_y.update(nose_y=nose_y)
        anchors_x.update(midline_x=midline_x, nose_x=nose_x, back_x=back_x, neck_x=neck_x)
        return {
            "roll_deg": 0.0,
            "midline_x": midline_x,
            "h_symmetry_err_px": 0.0,
            "anchors_y": anchors_y,
            "anchors_x": anchors_x,
        }

    # Back view or full-body front/back
    midline_x = float(np.median(xs))
    # Horizontal symmetry across torso/head bands
    q_y = np.linspace(crown_y + 0.15 * (bottom_y - crown_y), crown_y + 0.75 * (bottom_y - crown_y), 7)
    sym_errs = []
    for yq in q_y:
        rx = np.where(fg[int(np.clip(yq, 0, H - 1))] > 0)[0]
        if len(rx) > 10:
            sym_errs.append(abs((midline_x - float(rx.min())) - (float(rx.max()) - midline_x)))
    h_sym = float(np.median(sym_errs)) if sym_errs else 0.0
    anchors_x.update(midline_x=midline_x)
    return {
        "roll_deg": 0.0,
        "midline_x": midline_x,
        "h_symmetry_err_px": h_sym,
        "anchors_y": anchors_y,
        "anchors_x": anchors_x,
    }


def _apply_affine_clean(
    img_bgr: np.ndarray,
    fg: np.ndarray,
    M: np.ndarray,
    canvas_size: int,
    bg_bgr: np.ndarray,
    y_cut: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    W = H = int(canvas_size)
    bg_tup = tuple(float(c) for c in bg_bgr)
    warped = cv2.warpAffine(img_bgr, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=bg_tup)
    fg_w = cv2.warpAffine(fg, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    alpha = cv2.GaussianBlur(cv2.dilate(fg_w, k, iterations=1).astype(np.float32), (5, 5), 1.0)
    if y_cut is not None:
        y_grid = np.arange(H, dtype=np.float32)[:, None]
        alpha *= np.clip((float(y_cut) - y_grid) / 4.0, 0.0, 1.0)
        fg_w[int(y_cut) :, :] = 0
    bg_canvas = np.full_like(warped, bg_bgr[None, None, :], dtype=np.float32)
    comp = warped.astype(np.float32) * alpha[:, :, None] + bg_canvas * (1.0 - alpha[:, :, None])
    return np.clip(comp, 0, 255).astype(np.uint8), fg_w


def align_multiview_vh(
    view_paths: dict[str, Path],
    out_dir: Path,
    *,
    mode: Literal["head_bare", "head_hair", "head_nonhuman", "full_body"] = "head_bare",
    canvas_size: int = 1024,
    mirror_left_from_right: bool = False,
    target_fill_frac: float = 0.80,
    y_cut_below_chin_frac: float | None = 0.11,
    exclude_dark_shirt_below_frac: float | None = None,
    dist_thr: float = 10.0,
) -> MVAlignReport:
    """Align all views both vertically AND horizontally onto a uniform `canvas_size` frame and
    write aligned PNGs + a visual Vertical+Horizontal verification grid (`align_vh_verify.jpg`).

    `view_paths` keys should include `'front'` and any subset of `'right'`, `'left'`, `'back'`.
    """
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    S = int(canvas_size)

    raw_imgs: dict[str, np.ndarray] = {}
    raw_fgs: dict[str, np.ndarray] = {}
    bgs: list[np.ndarray] = []
    use_mp = mode in ("head_bare", "head_hair")
    exclude_shirt = (
        exclude_dark_shirt_below_frac
        if exclude_dark_shirt_below_frac is not None
        else (0.72 if mode == "head_bare" else None)
    )

    for kind, p in view_paths.items():
        im = cv2.imread(str(p))
        if im is None:
            raise FileNotFoundError(f"Could not read view '{kind}': {p}")
        fg, bg = segment_foreground(im, exclude_dark_shirt_below_frac=exclude_shirt, dist_thr=dist_thr)
        raw_imgs[kind] = im
        raw_fgs[kind] = fg
        bgs.append(bg)

    unified_bg = np.median(np.stack(bgs, axis=0), axis=0).astype(np.float32)

    # Measure raw V+H anchors on Front first (reference frame!)
    if "front" not in raw_imgs:
        raise ValueError("view_paths must include 'front'")
    f_raw = _measure_view_vh(raw_imgs["front"], raw_fgs["front"], "front", img_path=view_paths["front"], use_mediapipe=use_mp)
    f_ay = f_raw["anchors_y"]
    f_h = max(float(f_ay["bottom_y"] - f_ay["crown_y"]), 1.0)
    if mode == "head_bare" and "chin_y" in f_ay and y_cut_below_chin_frac is not None:
        head_h = float(f_ay["chin_y"] - f_ay["crown_y"])
        f_bot_ref = min(float(f_ay["bottom_y"]), float(f_ay["chin_y"]) + y_cut_below_chin_frac * head_h)
    else:
        f_bot_ref = float(f_ay["bottom_y"])

    span_ref = max(f_bot_ref - float(f_ay["crown_y"]), 1.0)
    s_front = (S * target_fill_frac) / span_ref
    top_margin = S * (0.5 * (1.0 - target_fill_frac))

    # Deskew front roll + scale + center midline_x at exactly S/2 and crown at top_margin!
    roll_f = float(f_raw["roll_deg"]) if abs(float(f_raw["roll_deg"])) < 12.0 else 0.0
    cx_f = float(f_raw["midline_x"])
    cy_f = float(f_ay["crown_y"])
    ang = math.radians(-roll_f)
    ca, sa = math.cos(ang) * s_front, math.sin(ang) * s_front
    M_front = np.array(
        [
            [ca, -sa, (S * 0.5) - (ca * cx_f - sa * cy_f)],
            [sa, ca, top_margin - (sa * cx_f + ca * cy_f)],
        ],
        dtype=np.float64,
    )
    y_cut_canvas = int(round(top_margin + s_front * span_ref)) if (mode == "head_bare" or exclude_shirt is not None) else None

    aligned_imgs: dict[str, np.ndarray] = {}
    aligned_fgs: dict[str, np.ndarray] = {}
    aligned_imgs["front"], aligned_fgs["front"] = _apply_affine_clean(
        raw_imgs["front"], raw_fgs["front"], M_front, S, unified_bg, y_cut=y_cut_canvas
    )
    p_front_out = out_dir / "front_aligned.png"
    cv2.imwrite(str(p_front_out), aligned_imgs["front"])
    f_post = _measure_view_vh(aligned_imgs["front"], aligned_fgs["front"], "front", img_path=p_front_out, use_mediapipe=use_mp)
    f_ay_post = f_post["anchors_y"]

    # Align every other view (right, left, back) to exact front crown/bottom (+ nose when available) vertically
    # AND exact horizontal rotation axis at S/2!
    for kind in [k for k in view_paths if k != "front"]:
        m_raw = _measure_view_vh(raw_imgs[kind], raw_fgs[kind], kind, img_path=view_paths[kind], use_mediapipe=False)
        ay = m_raw["anchors_y"]

        # Fit vertical scale + ty using shared anchors (crown + nose if available + bottom)
        src_pts, dst_pts = [float(ay["crown_y"])], [float(f_ay_post["crown_y"])]
        if "nose_y" in ay and "nose_y" in f_ay_post:
            src_pts.append(float(ay["nose_y"]))
            dst_pts.append(float(f_ay_post["nose_y"]))
        # Bottom reference for non-bare modes (full_body / head_hair / head_nonhuman)
        if mode != "head_bare":
            src_pts.append(float(ay["bottom_y"]))
            dst_pts.append(float(f_ay_post["bottom_y"]))
        else:
            # For bare heads with potentially cropped neck, crown+nose sets exact head scale
            if len(src_pts) < 2:
                src_pts.append(float(ay["bottom_y"]))
                dst_pts.append(float(f_ay_post["bottom_y"]))

        src_arr = np.array(src_pts, dtype=np.float64)
        dst_arr = np.array(dst_pts, dtype=np.float64)
        A = np.stack([src_arr, np.ones_like(src_arr)], axis=1)
        sol, _, _, _ = np.linalg.lstsq(A, dst_arr, rcond=None)
        s_v, ty_v = float(sol[0]), float(sol[1])
        tx_v = (S * 0.5) - s_v * float(m_raw["midline_x"])
        M_v = np.array([[s_v, 0.0, tx_v], [0.0, s_v, ty_v]], dtype=np.float64)

        aligned_imgs[kind], aligned_fgs[kind] = _apply_affine_clean(
            raw_imgs[kind], raw_fgs[kind], M_v, S, unified_bg, y_cut=y_cut_canvas
        )
        # Pass 2 (post-cut horizontal centering): re-measure midline_x AFTER y_cut removes shoulders so
        # profile turntable axis lands within < 1 px of canvas centerline S/2!
        pm2 = _measure_view_vh(aligned_imgs[kind], aligned_fgs[kind], kind, use_mediapipe=False)
        dx_corr = (S * 0.5) - float(pm2["midline_x"])
        if abs(dx_corr) > 0.5:
            M_v[0, 2] += dx_corr
            aligned_imgs[kind], aligned_fgs[kind] = _apply_affine_clean(
                raw_imgs[kind], raw_fgs[kind], M_v, S, unified_bg, y_cut=y_cut_canvas
            )
        cv2.imwrite(str(out_dir / f"{kind}_aligned.png"), aligned_imgs[kind])

    if mirror_left_from_right and "right" in aligned_imgs and "left" not in aligned_imgs:
        aligned_imgs["left"] = cv2.flip(aligned_imgs["right"], 1)
        aligned_fgs["left"] = cv2.flip(aligned_fgs["right"], 1)
        cv2.imwrite(str(out_dir / "left_aligned.png"), aligned_imgs["left"])

    # Measure POST-alignment V+H verification metrics on every output view!
    post_metrics: dict[str, ViewVHMetrics] = {}
    v_resids = []
    for kind, im in aligned_imgs.items():
        fg = aligned_fgs[kind]
        mp_p = out_dir / f"{kind}_aligned.png"
        pm = _measure_view_vh(im, fg, kind, img_path=mp_p, use_mediapipe=(use_mp and kind == "front"))
        ys, xs = np.where(fg > 0)
        ay = pm["anchors_y"]
        ax = pm["anchors_x"]
        mid_x = float(pm["midline_x"])
        vm = ViewVHMetrics(
            name=f"{kind}_aligned.png",
            kind=kind,
            roll_deg=round(float(pm["roll_deg"]), 3),
            crown_y=round(float(ay["crown_y"]), 2),
            bottom_y=round(float(ay["bottom_y"]), 2),
            height_px=round(float(ay["bottom_y"] - ay["crown_y"]), 2),
            midline_x=round(mid_x, 2),
            left_x=round(float(xs.min()), 2),
            right_x=round(float(xs.max()), 2),
            width_px=round(float(xs.max() - xs.min()), 2),
            h_center_err_px=round(abs(mid_x - S * 0.5), 2),
            h_symmetry_err_px=round(float(pm["h_symmetry_err_px"]), 2),
            anchors_y={k: round(float(v), 2) for k, v in ay.items()},
            anchors_x={k: round(float(v), 2) for k, v in ax.items()},
        )
        post_metrics[kind] = vm
        if kind != "front":
            v_resids.append(abs(vm.crown_y - post_metrics["front"].crown_y))
            if "nose_y" in ay and "nose_y" in post_metrics["front"].anchors_y:
                v_resids.append(abs(ay["nose_y"] - post_metrics["front"].anchors_y["nose_y"]))

    # Profile horizontal mirror consistency check (left vs right anterior-posterior depth & nose mirror symmetry)
    h_prof_mirror_err = 0.0
    if "left" in post_metrics and "right" in post_metrics:
        lm_m, rm_m = post_metrics["left"], post_metrics["right"]
        h_prof_mirror_err = max(
            abs(lm_m.width_px - rm_m.width_px),
            abs((lm_m.left_x + rm_m.right_x) - S),
            abs((lm_m.right_x + rm_m.left_x) - S),
        )

    v_max_res = round(max(v_resids) if v_resids else 0.0, 2)
    h_max_ctr = round(max(m.h_center_err_px for m in post_metrics.values()), 2)
    h_max_sym = round(max(m.h_symmetry_err_px for m in post_metrics.values()), 2)
    passed = (v_max_res <= 6.0) and (h_max_ctr <= 4.0)

    # Render combined Vertical + Horizontal verification grid strip!
    order = [k for k in ("left", "front", "right", "back") if k in aligned_imgs]
    tiles = []
    for kind in order:
        tile = aligned_imgs[kind].copy()
        vm = post_metrics[kind]
        # Vertical guidelines (Horizontal verification!)
        cx_c = S // 2
        cv2.line(tile, (cx_c, 0), (cx_c, S - 1), (0, 255, 180), 2)          # exact canvas centerline W/2
        cv2.line(tile, (int(round(vm.left_x)), 0), (int(round(vm.left_x)), S - 1), (255, 180, 0), 1)
        cv2.line(tile, (int(round(vm.right_x)), 0), (int(round(vm.right_x)), S - 1), (255, 180, 0), 1)
        if "ear_l_x" in vm.anchors_x and "ear_r_x" in vm.anchors_x:
            cv2.line(tile, (int(vm.anchors_x["ear_l_x"]), 0), (int(vm.anchors_x["ear_l_x"]), S - 1), (255, 100, 255), 1)
            cv2.line(tile, (int(vm.anchors_x["ear_r_x"]), 0), (int(vm.anchors_x["ear_r_x"]), S - 1), (255, 100, 255), 1)
        if "neck_x" in vm.anchors_x:
            cv2.line(tile, (int(vm.anchors_x["neck_x"]), 0), (int(vm.anchors_x["neck_x"]), S - 1), (100, 200, 255), 1)

        # Label banner
        cv2.rectangle(tile, (8, 8), (S - 8, 56), (18, 22, 28), -1)
        cv2.putText(
            tile,
            f"{kind.upper()} | H_ctr={vm.h_center_err_px:.1f}px W={vm.width_px:.0f}px roll={vm.roll_deg:+.2f}d",
            (18, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (240, 248, 255),
            2,
        )
        tiles.append(tile)

    strip = np.concatenate(tiles, axis=1)
    # Horizontal guidelines across ALL tiles (Vertical verification!)
    h_cols = {
        "crown_y": (0, 255, 255),
        "brow_y": (255, 200, 0),
        "eye_y": (0, 255, 0),
        "nose_y": (0, 140, 255),
        "mouth_y": (255, 0, 255),
        "chin_y": (255, 255, 0),
        "bottom_y": (0, 0, 255),
    }
    for ak, col in h_cols.items():
        if ak in post_metrics["front"].anchors_y:
            yl = int(round(post_metrics["front"].anchors_y[ak]))
            cv2.line(strip, (0, yl), (strip.shape[1] - 1, yl), col, 2)
            cv2.putText(strip, f"{ak}={yl}", (14, max(78, yl - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

    verify_p = out_dir / "align_vh_verify.jpg"
    scale_out = min(1.0, 2200.0 / strip.shape[1])
    out_im = cv2.resize(strip, (int(strip.shape[1] * scale_out), int(strip.shape[0] * scale_out)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(verify_p), out_im, [cv2.IMWRITE_JPEG_QUALITY, 92])

    rep = MVAlignReport(
        canvas_size=S,
        mode=mode,
        y_cut=y_cut_canvas,
        v_max_resid_px=v_max_res,
        h_max_center_err_px=h_max_ctr,
        h_max_symmetry_err_px=h_max_sym,
        h_profile_mirror_err_px=round(h_prof_mirror_err, 2),
        passed_vh_gate=passed,
        views={k: asdict(v) for k, v in post_metrics.items()},
        verify_image=str(verify_p),
    )
    (out_dir / "align_vh_report.json").write_text(json.dumps(asdict(rep), indent=2), encoding="utf-8")
    return rep

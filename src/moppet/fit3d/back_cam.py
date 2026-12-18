"""Fast OpenCV-accelerated back turnaround camera calibration against lower neck + shoulder silhouette.

Calibrates the Back camera at the Front camera's focal length against the hair-free lower neck and
shoulder silhouette (`y >= 0.64 * H`, additionally excluding any hanging back hair) using fast
OpenCV `cv2.fillConvexPoly` triangle rasterization (~2-4 seconds total vs >90 min with pure-Python
CPU z-buffer rasterization).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize

from moppet.fit3d.body_cam import _sil


def _build_back_camera(
    anchor: np.ndarray,
    yaw_deg: float,
    elev_deg: float,
    dist_m: float,
    shift_x: float,
    shift_y: float,
    focal_px: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OpenCV `(K, R, t)` for a back-side orbit camera (`yaw_deg ~ 180°`)."""
    yr = np.radians(float(yaw_deg))
    er = np.radians(float(elev_deg))
    c_pos = anchor + float(dist_m) * np.array(
        [np.sin(yr) * np.cos(er), -np.cos(yr) * np.cos(er), np.sin(er)],
        dtype=np.float64,
    )
    fwd = anchor - c_pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-12)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ c_pos + np.array([float(shift_x), float(shift_y), 0.0], dtype=np.float64)
    K = np.array(
        [[float(focal_px), 0.0, float(width) * 0.5], [0.0, float(focal_px), float(height) * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return K, R, t


def calibrate_back_camera(
    verts: np.ndarray,
    faces: np.ndarray,
    head_weight: np.ndarray,
    *,
    width: int,
    height: int,
    fg_mask: np.ndarray,
    hair_mask: np.ndarray | None = None,
    focal_px: float,
    y_min_frac: float = 0.64,
    init_dist_m: float | None = None,
    view_name: str = "back",
    image_path: str | None = None,
    masks_dir: str | None = None,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """Calibrate Back turnaround camera against lower neck + shoulder silhouette (`y >= y_min_frac`).

    Runs coarse grid + Nelder-Mead polish at low res (192px) on subsampled upper-body triangles,
    then evaluates exact IoU at full/half resolution. Typically completes in < 3 seconds.
    """
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    hw = np.asarray(head_weight, dtype=np.float64)
    W, H = int(width), int(height)

    fg_u8 = np.asarray(fg_mask)
    if fg_u8.shape[:2] != (H, W):
        fg_u8 = cv2.resize(fg_u8.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    fg_full = fg_u8 > 127 if fg_u8.dtype != bool else fg_u8

    if hair_mask is not None:
        hm_u8 = np.asarray(hair_mask)
        if hm_u8.shape[:2] != (H, W):
            hm_u8 = cv2.resize(hm_u8.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        hm_b = hm_u8 > 127 if hm_u8.dtype != bool else hm_u8
        hair_dil = cv2.dilate(hm_b.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    else:
        hair_dil = np.zeros((H, W), dtype=bool)

    head_v = V[hw > 0.3] if np.any(hw > 0.3) else V
    anchor = head_v.mean(axis=0)
    z_head_min = float(head_v[:, 2].min())
    crown_pt = np.array([float(anchor[0]), float(anchor[1]), float(head_v[:, 2].max())], dtype=np.float64)

    # Restrict to upper body triangles visible in head+shoulders turnaround (huge speedup!)
    tri_z_min = V[F, 2].min(axis=1)
    upper_faces = F[tri_z_min > (z_head_min - 0.45)]
    if len(upper_faces) < 200:
        upper_faces = F

    rng = np.random.default_rng(42)
    max_tri_fast = 4500
    F_fast = upper_faces[rng.permutation(len(upper_faces))[:max_tri_fast]] if len(upper_faces) > max_tri_fast else upper_faces

    # Working resolution for optimization (~192px)
    s_opt = 192.0 / float(max(H, W))
    wh = max(64, int(round(H * s_opt)))
    ww = max(64, int(round(W * s_opt)))
    f_opt = float(focal_px) * (float(ww) / float(W))

    fg_s = cv2.resize(fg_full.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_AREA) > 0
    hr_s = cv2.resize(hair_dil.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0
    r0_s = int(round(float(y_min_frac) * wh))

    # Build evaluation region: rows y >= y_min_frac, excluding hair-occluded pixels (fallback to all y>=r0 if tiny)
    roi_s = np.zeros((wh, ww), dtype=bool)
    roi_s[r0_s:, :] = True
    roi_nohair = roi_s & (~hr_s)
    eval_mask_s = roi_nohair if int((fg_s & roi_nohair).sum()) >= 120 else roi_s
    ref_eval_s = fg_s & eval_mask_s

    has_dist_prior = init_dist_m is not None and 0.35 <= float(init_dist_m) <= 3.0
    d_init = float(init_dist_m) if has_dist_prior else 0.85
    d_lo = max(0.45, d_init * 0.72) if has_dist_prior else 0.45
    d_hi = min(2.40, d_init * 1.38) if has_dist_prior else 2.20

    def _iou_s(params: np.ndarray, tri_use: np.ndarray) -> float:
        yaw_d, elev_d, dist_m, sx, sy = params
        if (
            dist_m < d_lo
            or dist_m > d_hi
            or abs(yaw_d - 180.0) > 15.0
            or abs(elev_d) > 12.0
            or abs(sx) > 0.10
            or abs(sy) > 0.065
        ):
            return 0.0
        K, R, t = _build_back_camera(anchor, yaw_d, elev_d, dist_m, sx, sy, f_opt, ww, wh)
        # Head crown must stay in the upper third of the frame (blocks degenerate head-as-shoulder drop!)
        pc_cr = R @ crown_pt + t
        if pc_cr[2] <= 0.1:
            return 0.0
        v_cr = (K[1, 1] * pc_cr[1] / pc_cr[2]) + K[1, 2]
        if v_cr < 0.03 * wh or v_cr > 0.30 * wh:
            return 0.0
        sil = _sil(V, tri_use, K, R, t, wh, ww)
        a = sil & eval_mask_s
        u = int((a | ref_eval_s).sum())
        return float((a & ref_eval_s).sum()) / float(max(u, 1))

    # 1. Fast coarse grid search over distance (around Front distance) and vertical shift (sy)
    best_iou = -1.0
    best_p = np.array([180.0, 0.0, d_init, 0.0, 0.0], dtype=np.float64)
    for d_cand in np.linspace(max(d_lo, d_init * 0.78), min(d_hi, d_init * 1.28), 9):
        for sy_cand in np.linspace(-0.055, 0.055, 9):
            p = np.array([180.0, 0.0, float(d_cand), 0.0, float(sy_cand)], dtype=np.float64)
            v = _iou_s(p, F_fast)
            if v > best_iou:
                best_iou = v
                best_p = p

    # 2. Multi-start Nelder-Mead refinement (5-DoF: yaw, elev, dist, sx, sy)
    def _obj(x: np.ndarray, tri_use: np.ndarray) -> float:
        iou = _iou_s(x, tri_use)
        reg = 3e-4 * (x[0] - 180.0) ** 2 + 4e-4 * (x[1] ** 2)
        if has_dist_prior:
            reg += 0.04 * ((x[2] - d_init) / max(d_init, 0.5)) ** 2
        return (1.0 - iou) + reg

    steps = np.array([2.5, 2.5, 0.03, 0.012, 0.012], dtype=np.float64)
    best_opt = best_p.copy()
    best_val = _obj(best_p, F_fast)
    for dy_s in (-3.0, 0.0, 3.0):
        p0 = best_p.copy()
        p0[0] += dy_s
        simplex = np.vstack([p0] + [p0 + np.eye(5)[i] * steps[i] for i in range(5)])
        r = minimize(
            lambda x: _obj(x, F_fast),
            p0,
            method="Nelder-Mead",
            options={"xatol": 1e-3, "fatol": 1e-4, "maxiter": 260, "initial_simplex": simplex},
        )
        if float(r.fun) < best_val:
            best_val = float(r.fun)
            best_opt = r.x.copy()

    # 3. Fine polish on full upper-body triangles
    steps_fine = np.array([1.0, 1.0, 0.012, 0.005, 0.005], dtype=np.float64)
    simplex_f = np.vstack([best_opt] + [best_opt + np.eye(5)[i] * steps_fine[i] for i in range(5)])
    r_f = minimize(
        lambda x: _obj(x, upper_faces),
        best_opt,
        method="Nelder-Mead",
        options={"xatol": 5e-4, "fatol": 5e-5, "maxiter": 180, "initial_simplex": simplex_f},
    )
    yaw_f, elev_f, dist_f, sx_f, sy_f = [float(x) for x in r_f.x]
    K_full, R_full, t_full = _build_back_camera(anchor, yaw_f, elev_f, dist_f, sx_f, sy_f, float(focal_px), W, H)

    # Evaluate final IoU at half-res (fast & exact)
    s_ev = min(1.0, 512.0 / float(max(H, W)))
    eh, ew = int(round(H * s_ev)), int(round(W * s_ev))
    K_ev = K_full.copy()
    K_ev[0, :] *= ew / float(W)
    K_ev[1, :] *= eh / float(H)
    sil_ev = _sil(V, upper_faces, K_ev, R_full, t_full, eh, ew)
    fg_ev = cv2.resize(fg_full.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_AREA) > 0
    hr_ev = cv2.resize(hair_dil.astype(np.uint8), (ew, eh), interpolation=cv2.INTER_NEAREST) > 0
    r0_ev = int(round(float(y_min_frac) * eh))
    roi_ev = np.zeros((eh, ew), dtype=bool)
    roi_ev[r0_ev:, :] = True
    eval_ev = (roi_ev & (~hr_ev)) if int((fg_ev & roi_ev & (~hr_ev)).sum()) >= 200 else roi_ev
    a_ev = sil_ev & eval_ev
    b_ev = fg_ev & eval_ev
    final_iou = float((a_ev & b_ev).sum()) / float(max((a_ev | b_ev).sum(), 1))

    result = {
        "name": view_name,
        "kind": "back",
        "image_path": image_path,
        "masks_dir": masks_dir,
        "width": W,
        "height": H,
        "K": K_full.tolist(),
        "R": R_full.tolist(),
        "t": t_full.tolist(),
        "method": "back_shoulder_silhouette_calibrated",
        "calibration": {
            "yaw_deg": round(yaw_f, 2),
            "elev_deg": round(elev_f, 2),
            "dist_m": round(dist_f, 4),
            "shift_m": [round(sx_f, 5), round(sy_f, 5)],
            "focal_px": round(float(focal_px), 2),
            "y_min_frac": float(y_min_frac),
            "lower_silhouette_iou": round(final_iou, 4),
        },
    }
    if out_json is not None:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[back_cam] calibrated {view_name}: IoU={final_iou:.4f} (y>={y_min_frac:.2f}), "
        f"yaw={yaw_f:.1f} elev={elev_f:.1f} dist={dist_f:.3f}m f={focal_px:.0f}px",
        flush=True,
    )
    return result

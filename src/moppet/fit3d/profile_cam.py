"""Silhouette-orbit + near-side landmark camera solver for profile / near-profile head views.

Why: Reference turnaround "profile" portraits are frequently shot at 50–82° yaw with a few degrees of
head roll rather than an exact 90° orthogonal side profile. A fixed canonical 90° camera misprojects
the ear, temple, and cheek onto the wrong UV coordinates during Stage 3 skin baking and doubles the
ear in QA overlays, while full-478 landmark PnP is biased by MediaPipe's hallucinated far-side mesh.

How: Scans yaw across [42°, 92°], optimizing elevation, roll, distance, and image shift so that:
  1. The mesh's outermost projected face profile (forehead -> nose -> lips -> chin) aligns with the
     reference's exposed skin-vs-backdrop silhouette (skipping hair wisps and beard tufts), and
  2. Visible near-side landmarks (eye corners, brow, mouth corner, nose ala, cheek edge) reproject
     onto the MediaPipe 2D landmarks (gracefully downweighting the inner eye corner above 76° yaw).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import minimize

METHOD_NAME = "silhouette_orbit+landmarks"
METHOD_DETAIL = "silhouette_orbit+near_side_landmarks"


def _smoothstep(x: float) -> float:
    t = min(max(float(x), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def build_orbit_camera(
    head_center: np.ndarray,
    side: float,
    yaw_deg: float,
    elev_deg: float,
    roll_deg: float,
    dist_m: float,
    shift_x: float,
    shift_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct OpenCV world-to-camera (R, t) for an orbit camera around `head_center`.

    `side = +1.0` places the camera on the subject's left (+X), so the face looks image-left.
    `side = -1.0` places the camera on the subject's right (-X), so the face looks image-right.
    """
    yr = np.radians(float(yaw_deg))
    er = np.radians(float(elev_deg))
    c_pos = head_center + float(dist_m) * np.array(
        [side * np.sin(yr) * np.cos(er), -np.cos(yr) * np.cos(er), np.sin(er)],
        dtype=np.float64,
    )
    fwd = head_center - c_pos
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-12)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    r = np.radians(float(roll_deg))
    Rz = np.array(
        [[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    R = Rz @ R
    t = -R @ c_pos + np.array([float(shift_x), float(shift_y), 0.0], dtype=np.float64)
    return R, t


def solve_profile_camera(
    verts: np.ndarray,
    faces: np.ndarray,
    head_weight: np.ndarray,
    landmark_map: dict[str, Any],
    *,
    width: int,
    height: int,
    landmarks_2d: np.ndarray,
    fg_mask: np.ndarray,
    skin_mask: np.ndarray,
    init_cam: dict[str, Any],
    focal_override: float | None = None,
    yaw_min_deg: float = 42.0,
    yaw_max_deg: float = 92.0,
    yaw_step_deg: float = 4.0,
    out_json: str | Path | None = None,
) -> dict[str, Any] | None:
    """Solve camera extrinsics (yaw, elevation, roll, distance, shift) for a profile / near-profile view.

    Returns an updated camera dict (preserving `init_cam` metadata and adding `solve` diagnostics and
    `suggested_kind`), or `None` if insufficient clean skin silhouette rows exist.
    """
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    hw = np.asarray(head_weight, dtype=np.float64)
    W, H = int(width), int(height)

    lm = np.asarray(landmarks_2d, dtype=np.float64).copy()
    if lm.ndim != 2 or len(lm) < 460:
        return None
    if float(lm.max()) <= 1.5:
        lm[:, 0] *= float(W)
        lm[:, 1] *= float(H)

    fg = np.asarray(fg_mask)
    skin = np.asarray(skin_mask)
    if fg.shape[:2] != (H, W):
        fg = cv2.resize(fg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    if skin.shape[:2] != (H, W):
        skin = cv2.resize(skin.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    fg_b = fg > 127 if fg.dtype != bool else fg
    skin_b = skin > 127 if skin.dtype != bool else skin

    lm_f = np.asarray(landmark_map["face_idx"], dtype=np.int64)
    lm_b = np.asarray(landmark_map["bary"], dtype=np.float64)
    L3 = (V[F[lm_f]] * lm_b[:, :, None]).sum(axis=1)

    hc = V[hw > 0.4].mean(axis=0) if np.any(hw > 0.4) else V.mean(axis=0)
    R0 = np.asarray(init_cam["R"], dtype=np.float64)
    t0 = np.asarray(init_cam["t"], dtype=np.float64)
    C0 = -R0.T @ t0
    f = float(focal_override) if (focal_override is not None and focal_override > 10.0) else float(init_cam["K"][0][0])

    # Determine which side the camera sits on (+1 = subject's left/+X -> looks image-left)
    if abs(C0[0] - hc[0]) > 1e-3:
        side = 1.0 if (C0[0] - hc[0]) > 0.0 else -1.0
    else:
        side = 1.0 if str(init_cam.get("kind", "")).endswith("left") else -1.0

    yaw0 = float(np.degrees(np.arctan2(abs(C0[0] - hc[0]), -(C0[1] - hc[1]))))
    dist0 = float(np.clip(np.linalg.norm(C0 - hc), 0.35, 3.0))

    # Front-half head vertices define the facial profile silhouette
    HV = V[(hw > 0.5) & (V[:, 1] < float(hc[1]) + 0.04)]
    if len(HV) < 100:
        HV = V[hw > 0.3]
    z_chin = float(L3[152, 2])
    z_top = float(L3[10, 2]) + 0.010

    # Near-side landmarks: [outer eye, inner eye, mouth corner, outer brow, lower brow, nose ala, cheek edge]
    # Index 6 (cheek/ear edge 454/234) provides depth baseline during yaw search; indices 0..5 check MediaPipe sanity.
    KP = [263, 362, 291, 300, 276, 358, 454] if side > 0 else [33, 133, 61, 70, 46, 129, 234]
    MID_KP = [4, 6, 13, 152]  # nose tip, nose bridge, upper lip, chin

    # Reference skin-vs-backdrop face silhouette per row
    xs_ref = np.full(H, -1.0, dtype=np.float64)
    for y in range(H):
        row_fg = fg_b[y]
        if not row_fg.any():
            continue
        x = int(np.argmax(row_fg)) if side > 0 else int(W - 1 - np.argmax(row_fg[::-1]))
        seg = skin_b[y, x + 2 : x + 7] if side > 0 else skin_b[y, max(x - 6, 0) : max(x - 1, 0)]
        if seg.size >= 3 and seg.all():
            xs_ref[y] = float(x)

    usable_rows = int((xs_ref >= 0).sum())
    if usable_rows < 16:
        return None

    row_step = max(1, int(round(H / 256.0)))
    n_bins = max(16, H // row_step)
    mid_probe = np.array([[float(hc[0]), float(L3[4, 1]), z_top], [float(hc[0]), float(L3[4, 1]), z_chin]], dtype=np.float64)

    def proj(P: np.ndarray, Rm: np.ndarray, t: np.ndarray) -> np.ndarray:
        pc = P @ Rm.T + t
        z_safe = np.maximum(pc[:, 2], 1e-4)
        return np.stack([f * pc[:, 0] / z_safe + W * 0.5, f * pc[:, 1] / z_safe + H * 0.5], axis=1)

    def cost(prm: np.ndarray, yaw: float, parts: bool = False, robust: bool = True):
        elev, roll, dist, sx, sy = prm
        if dist < 0.25 or dist > 4.0 or abs(elev) > 35.0 or abs(roll) > 28.0:
            return (1e4, 1e4, np.full(len(KP), 1e4), 0) if parts else 1e4
        Rm, t = build_orbit_camera(hc, side, yaw, elev, roll, dist, sx, sy)
        p = proj(HV, Rm, t)
        yb = np.clip(np.round(p[:, 1] / row_step).astype(np.int64), 0, n_bins - 1)
        if side > 0:
            xs = np.full(n_bins, np.inf, dtype=np.float64)
            np.minimum.at(xs, yb, p[:, 0])
        else:
            xs = np.full(n_bins, -np.inf, dtype=np.float64)
            np.maximum.at(xs, yb, p[:, 0])

        pz = proj(mid_probe, Rm, t)
        y_lo = max(int(pz[0, 1] / row_step) + 1, 0)
        y_hi = min(int(pz[1, 1] / row_step) - 1, n_bins - 1)
        yy = np.arange(y_lo, y_hi)

        kp = np.linalg.norm(proj(L3[KP], Rm, t) - lm[KP], axis=1)
        kp_w = np.ones(len(KP), dtype=np.float64)
        # Inner eye corner (index 1 in KP) becomes occluded above ~76 deg yaw
        kp_w[1] = 1.0 - _smoothstep((yaw - 76.0) / 8.0)
        kp_vals = np.minimum(kp, 40.0) if robust else kp
        c_kp = float(np.sum(kp_vals * kp_w) / max(float(kp_w.sum()), 1e-6))

        # Above 76 deg yaw, gently include nose tip & chin midline landmarks to stabilize true profiles
        w_mid = 0.25 * _smoothstep((yaw - 74.0) / 8.0)
        if w_mid > 1e-4:
            mk = np.linalg.norm(proj(L3[MID_KP], Rm, t) - lm[MID_KP], axis=1)
            mk_vals = np.minimum(mk, 40.0) if robust else mk
            c_kp = (c_kp + w_mid * float(np.mean(mk_vals))) / (1.0 + w_mid)

        c_cont, n_ok = 25.0, 0
        if len(yy) >= 8:
            ref_idx = np.clip(yy * row_step + row_step // 2, 0, H - 1)
            ref = xs_ref[ref_idx]
            ours = xs[yy]
            ok = np.isfinite(ours) & (ref >= 0.0)
            n_ok = int(ok.sum())
            if n_ok >= 8:
                c_cont = float(np.mean(np.minimum(np.abs(ours[ok] - ref[ok]), 25.0)))
        if parts:
            return c_cont, c_kp, kp, n_ok
        return c_cont + 0.5 * c_kp

    def fit_at_yaw(yaw: float, x0: list[float], *, robust: bool = True, full_restarts: bool = True):
        best = None
        de_list = (-5.0, 0.0, 5.0) if full_restarts else (0.0,)
        dr_list = (-3.0, 0.0, 3.0) if full_restarts else (0.0,)
        steps = (2.0, 2.0, 0.03, 0.005, 0.005)
        for de in de_list:
            for dr in dr_list:
                xs = np.array(x0, dtype=np.float64)
                xs[0] += de
                xs[1] += dr
                simplex = np.vstack([xs] + [xs + np.eye(5)[i] * st for i, st in enumerate(steps)])
                r = minimize(
                    cost,
                    xs,
                    args=(yaw, False, robust),
                    method="Nelder-Mead",
                    options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 2500 if full_restarts else 1500, "initial_simplex": simplex},
                )
                if best is None or r.fun < best.fun:
                    best = r
        return best

    # 1. Coarse placement from landmarks + contour without clamping so far starts converge cleanly
    y_start = float(np.clip(yaw0, yaw_min_deg, yaw_max_deg)) if init_cam.get("method") == "pnp_landmarks" else 60.0
    x_init = list(map(float, fit_at_yaw(y_start, [2.0, 0.0, dist0, 0.0, 0.0], robust=False, full_restarts=True).x))

    # 2. Coarse yaw scan over [yaw_min_deg, yaw_max_deg]
    scan: dict[float, tuple[float, list[float]]] = {}
    y_grid = np.arange(yaw_min_deg, yaw_max_deg + 0.01, yaw_step_deg)
    for yaw_v in y_grid:
        b = fit_at_yaw(float(yaw_v), x_init, robust=True, full_restarts=False)
        scan[float(yaw_v)] = (float(b.fun), list(map(float, b.x)))

    # 3. Full-restart polish around best 2 coarse yaws and their midpoints
    top_yaws = sorted(scan, key=lambda k: scan[k][0])[:2]
    refine_yaws = set(top_yaws)
    y_best0 = top_yaws[0]
    half_s = yaw_step_deg * 0.5
    if y_best0 - half_s >= yaw_min_deg - 1.0:
        refine_yaws.add(float(y_best0 - half_s))
    if y_best0 + half_s <= yaw_max_deg + 1.0:
        refine_yaws.add(float(y_best0 + half_s))
    for yaw_v in sorted(refine_yaws):
        seed_x = scan[y_best0][1] if yaw_v not in scan else scan[yaw_v][1]
        b = fit_at_yaw(float(yaw_v), seed_x, robust=True, full_restarts=True)
        if yaw_v not in scan or float(b.fun) < scan[yaw_v][0]:
            scan[float(yaw_v)] = (float(b.fun), list(map(float, b.x)))

    ys = np.array(sorted(scan.keys()), dtype=np.float64)
    cs = np.array([scan[k][0] for k in ys], dtype=np.float64)
    i_min = int(np.argmin(cs))
    near = np.abs(ys - ys[i_min]) <= (yaw_step_deg + 0.05)
    if int(near.sum()) >= 3:
        a_p, b_p, _ = np.polyfit(ys[near], cs[near], 2)
        yaw_final = float(np.clip(-b_p / (2.0 * a_p), ys[near].min(), ys[near].max())) if a_p > 1e-6 else float(ys[i_min])
    else:
        yaw_final = float(ys[i_min])

    best = fit_at_yaw(yaw_final, scan[float(ys[i_min])][1], robust=True, full_restarts=True)
    elev, roll, dist, sx, sy = map(float, best.x)
    c_cont, c_kp, kp_errs, n_rows = cost(best.x, yaw_final, parts=True, robust=True)

    # Guard against MediaPipe landmark hallucination pulling a true ~85-90 deg profile down to 60-72 deg:
    # A genuine near-profile (50-72 deg) has clean anterior 6-landmark residual < 5.0 px (at 1024px scale;
    # e.g. ~2.4 px on a 55 deg view vs ~7-10 px on an 85 deg side profile where the far eye is occluded).
    kp_ant_mean = float(np.mean(kp_errs[:6]))
    kp_thresh_px = 5.0 * (float(max(W, H)) / 1024.0)
    if yaw_final < 78.0 and kp_ant_mean > kp_thresh_px:
        def _cost_true_profile(prm: np.ndarray, yaw_p: float) -> float:
            el_p, ro_p, di_p, sx_p, sy_p = prm
            if di_p < 0.25 or di_p > 4.0 or abs(el_p) > 20.0 or abs(ro_p) > 15.0:
                return 1e4
            Rm_p, t_p = build_orbit_camera(hc, side, yaw_p, el_p, ro_p, di_p, sx_p, sy_p)
            p = proj(HV, Rm_p, t_p)
            yb = np.clip(np.round(p[:, 1] / row_step).astype(np.int64), 0, n_bins - 1)
            if side > 0:
                xs_b = np.full(n_bins, np.inf, dtype=np.float64)
                np.minimum.at(xs_b, yb, p[:, 0])
            else:
                xs_b = np.full(n_bins, -np.inf, dtype=np.float64)
                np.maximum.at(xs_b, yb, p[:, 0])
            pz = proj(mid_probe, Rm_p, t_p)
            y_lo = max(int(pz[0, 1] / row_step) + 1, 0)
            y_hi = min(int(pz[1, 1] / row_step) - 1, n_bins - 1)
            yy = np.arange(y_lo, y_hi)
            c_c = 25.0
            if len(yy) >= 8:
                ref_i = xs_ref[np.clip(yy * row_step + row_step // 2, 0, H - 1)]
                ours_i = xs_b[yy]
                ok_i = np.isfinite(ours_i) & (ref_i >= 0.0)
                if int(ok_i.sum()) >= 8:
                    c_c = float(np.mean(np.minimum(np.abs(ours_i[ok_i] - ref_i[ok_i]), 25.0)))
            mk = np.linalg.norm(proj(L3[MID_KP], Rm_p, t_p) - lm[MID_KP], axis=1)
            return c_c + 0.35 * float(np.mean(np.minimum(mk, 40.0)))

        best_tp = None
        best_tp_yaw = 88.0
        for yaw_tp in (82.0, 86.0, 90.0):
            x0_tp = np.array([0.0, 0.0, dist0, 0.0, 0.0], dtype=np.float64)
            steps_tp = (2.0, 2.0, 0.03, 0.005, 0.005)
            simp_tp = np.vstack([x0_tp] + [x0_tp + np.eye(5)[i] * st for i, st in enumerate(steps_tp)])
            r_tp = minimize(
                _cost_true_profile,
                x0_tp,
                args=(yaw_tp,),
                method="Nelder-Mead",
                options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 2000, "initial_simplex": simp_tp},
            )
            if best_tp is None or float(r_tp.fun) < float(best_tp.fun):
                best_tp = r_tp
                best_tp_yaw = yaw_tp
        if best_tp is not None:
            c_cont_tp, c_kp_tp, kp_errs_tp, n_rows_tp = cost(best_tp.x, best_tp_yaw, parts=True, robust=True)
            if n_rows_tp >= 8 and c_cont_tp <= c_cont + 2.5:
                yaw_final = float(best_tp_yaw)
                elev, roll, dist, sx, sy = map(float, best_tp.x)
                c_cont, c_kp, kp_errs, n_rows = c_cont_tp, c_kp_tp, kp_errs_tp, n_rows_tp

    if n_rows < 8 or c_cont > 22.0:
        return None

    Rm, t = build_orbit_camera(hc, side, yaw_final, elev, roll, dist, sx, sy)
    if yaw_final < 76.0:
        suggested_kind = "three_quarter_left" if side > 0 else "three_quarter_right"
    else:
        suggested_kind = "profile_left" if side > 0 else "profile_right"

    sol = dict(init_cam)
    sol.update(
        K=[[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]],
        R=Rm.tolist(),
        t=t.tolist(),
        kind=suggested_kind,
        suggested_kind=suggested_kind,
        method=METHOD_NAME,
        method_detail=METHOD_DETAIL,
        solve={
            "method": METHOD_DETAIL,
            "yaw_deg": round(yaw_final, 2),
            "elev_deg": round(elev, 2),
            "roll_deg": round(roll, 2),
            "dist_m": round(dist, 4),
            "shift_m": [round(sx, 5), round(sy, 5)],
            "focal_px": round(f, 2),
            "silhouette_residual_px": round(c_cont, 2),
            "silhouette_rows": int(n_rows),
            "near_side_landmark_residual_px": round(c_kp, 2),
            "near_side_landmark_ids": KP,
            "near_side_landmark_err_px": np.round(kp_errs, 1).tolist(),
            "yaw_scan": [[round(float(y_), 2), round(float(c_), 2)] for y_, c_ in zip(ys, cs)],
            "pipeline_camera_before": {
                "kind": init_cam.get("kind"),
                "method": init_cam.get("method"),
                "yaw_deg": round(yaw0, 1),
                "K": init_cam["K"],
                "R": init_cam["R"],
                "t": init_cam["t"],
            },
        },
    )
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(sol, indent=2), encoding="utf-8")
    return sol

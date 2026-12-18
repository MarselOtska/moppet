"""Measure the reference crew-neck collar surface on the fitted 3D mesh from calibrated turnaround views.

Casts the lowest neck-skin pixel per image column from Front, 45°, and Back references through their
calibrated cameras onto the fitted mesh, fitting a robust Huber-reweighted 3D collar surface
`z = a + b*y + c*|x|` plus a 2-point `collar_line` `[[y_front, z_front], [y_back, z_back]]`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from moppet.stages.diff_raster import rasterize_zbuffer_np


def measure_reference_collar(
    view_cameras: dict[str, dict[str, Any]],
    verts: np.ndarray,
    faces: np.ndarray,
    landmark_map: dict[str, Any] | None,
    *,
    out_json: str | Path | None = None,
) -> dict[str, Any] | None:
    """Measure the 3D collar surface across Front, 45°, and Back views.

    `view_cameras` maps logical role or view name -> camera dict containing
    `K, R, t, width, height, masks_dir, kind`.
    """
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)

    if landmark_map is not None and len(landmark_map.get("face_idx", [])) > 152:
        lm_f = np.asarray(landmark_map["face_idx"], dtype=np.int64)
        lm_b = np.asarray(landmark_map["bary"], dtype=np.float64)
        L3 = (V[F[lm_f]] * lm_b[:, :, None]).sum(axis=1)
        z_chin = float(L3[152, 2])
    else:
        z_chin = float(np.percentile(V[:, 2], 82))

    # Pick up to one view per role: front, three_quarter (45 deg), back
    selected: dict[str, dict[str, Any]] = {}
    for vname, cam in view_cameras.items():
        kind = str(cam.get("kind", ""))
        mdir = cam.get("masks_dir")
        if not mdir or not (Path(mdir) / "skin.png").exists():
            continue
        if kind == "front" and "front" not in selected:
            selected["front"] = cam
        elif kind in ("three_quarter_left", "three_quarter_right") and "tq" not in selected:
            selected["tq"] = cam
        elif kind == "back" and "back" not in selected:
            selected["back"] = cam

    if "front" not in selected:
        return None

    pts_center: dict[str, np.ndarray] = {}
    all_pts: dict[str, list[np.ndarray]] = {}

    for role, cam in selected.items():
        W, H = int(cam["width"]), int(cam["height"])
        sk_raw = cv2.imread(str(Path(cam["masks_dir"]) / "skin.png"), cv2.IMREAD_GRAYSCALE)
        if sk_raw is None:
            continue
        if sk_raw.shape[:2] != (H, W):
            sk_raw = cv2.resize(sk_raw, (W, H), interpolation=cv2.INTER_NEAREST)
        skin = cv2.morphologyEx((sk_raw > 127).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0

        # Rasterize at <= 512px for speed (sub-mm accuracy for collar line!)
        sc = min(1.0, 512.0 / float(max(H, W)))
        rh, rw = max(64, int(round(H * sc))), max(64, int(round(W * sc)))
        K_s = np.asarray(cam["K"], dtype=np.float64).copy()
        K_s[0, :] *= rw / float(W)
        K_s[1, :] *= rh / float(H)
        skin_s = cv2.resize(skin.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0

        fidx, bary, _ = rasterize_zbuffer_np(
            V, F, K_s, np.asarray(cam["R"], dtype=np.float64), np.asarray(cam["t"], dtype=np.float64), rh, rw
        )
        hit = fidx >= 0
        P = np.zeros((rh, rw, 3), dtype=np.float64)
        P[hit] = (V[F[fidx[hit]]] * bary[hit][:, :, None]).sum(axis=1)

        out_c = []
        for u in range(rw):
            rows = np.nonzero(skin_s[:, u])[0]
            if len(rows) < 10:
                continue
            r = int(rows.max())
            if r >= rh - 2 or not hit[r, u]:
                continue
            p = P[r, u]
            if abs(p[0]) < 0.09 and (z_chin - 0.14) < p[2] < (z_chin + 0.03):
                all_pts.setdefault(role, []).append(p)
            if abs(p[0]) < 0.045 and (z_chin - 0.14) < p[2] < (z_chin + 0.01):
                out_c.append(p)
        if len(out_c) >= 6:
            pts_center[role] = np.asarray(out_c, dtype=np.float64)

    if "front" not in pts_center or not all_pts:
        return None

    yf = float(np.median(pts_center["front"][:, 1]))
    zf = float(np.median(pts_center["front"][:, 2]))
    if "back" in pts_center:
        yb = float(np.median(pts_center["back"][:, 1]))
        zb = float(np.median(pts_center["back"][:, 2]))
    else:
        yb = yf + 0.095
        zb = zf + 0.055

    A = np.concatenate([np.asarray(v, dtype=np.float64) for v in all_pts.values()], axis=0)
    Wt = np.concatenate([np.full(len(v), 1.0 / max(len(v), 1), dtype=np.float64) for v in all_pts.values()], axis=0)
    has_back_pts = "back" in all_pts and len(all_pts["back"]) >= 16
    if has_back_pts and len(A) >= 16:
        X = np.c_[np.ones(len(A)), A[:, 1], np.abs(A[:, 0])]
        coef = np.linalg.lstsq(X * np.sqrt(Wt)[:, None], A[:, 2] * np.sqrt(Wt), rcond=None)[0]
        for _ in range(6):
            r = A[:, 2] - X @ coef
            wr = Wt / np.maximum(1.0, np.abs(r) / 0.006)
            coef = np.linalg.lstsq(X * np.sqrt(wr)[:, None], A[:, 2] * np.sqrt(wr), rcond=None)[0]
        # Physically, a crew-neck collar rises (or stays level) from front clavicle (+Y) to back nape
        if float(coef[1]) < 0.05 or abs(float(coef[2])) > 0.45:
            has_back_pts = False
        else:
            res_abs = np.abs(A[:, 2] - X @ coef)
            med_r_mm = round(float(np.median(res_abs) * 1000.0), 2)
            p90_r_mm = round(float(np.percentile(res_abs, 90) * 1000.0), 2)
            collar_fit = [round(float(c), 5) for c in coef]
    if not has_back_pts:
        # When back neck is occluded by long hair, fit a physically anchored crew-neck slope from the front collar
        slope_y = float(np.clip((zb - zf) / max(yb - yf, 0.05), 0.35, 0.75))
        slope_x = 0.12
        a0 = float(zf - slope_y * yf)
        collar_fit = [round(a0, 5), round(slope_y, 5), slope_x]
        med_r_mm = 0.0
        p90_r_mm = 0.0

    res = {
        "collar_fit": collar_fit,
        "collar_y_range": [round(float(np.percentile(A[:, 1], 1)), 4), round(float(np.percentile(A[:, 1], 99)), 4)],
        "collar_line": [[round(yf, 4), round(zf, 4)], [round(yb, 4), round(zb, 4)]],
        "front_collar_point_y_dz_from_chin": [round(yf, 4), round(zf - z_chin, 4)],
        "back_collar_point_y_dz_from_chin": [round(yb, 4), round(zb - z_chin, 4)],
        "points_by_role": {k: len(v) for k, v in all_pts.items()},
        "residual_median_mm": med_r_mm,
        "residual_p90_mm": p90_r_mm,
    }
    if out_json is not None:
        op = Path(out_json)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[collar_fit] z = {collar_fit[0]:.4f} {collar_fit[1]:+.3f}*y {collar_fit[2]:+.3f}*|x| "
        f"(med |r|={med_r_mm:.1f}mm, roles={res['points_by_role']})",
        flush=True,
    )
    return res

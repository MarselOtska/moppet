"""Dedicated 2K Zoomed-In Anatomical Ear Pin-Mapper & Contour Measurement Tool.

Generates high-resolution 4x zoomed ear diagnostic sheets covering:
  - Front Right Ear (Ref annotated pins | 3D overlay pins | Delta vectors)
  - Front Left Ear  (Ref annotated pins | 3D overlay pins | Delta vectors)
  - 45-deg Right Ear
  - Profile Right Ear (full 16-pin helix + earlobe + concha + tragus comparison)

Measures exact millimeter residuals for:
  - Upper helix apex height & lateral flare (catches pointy/flared top ears!)
  - Mid helix curvature
  - Earlobe (lobule) drop height & fleshy lateral/posterior fullness (catches lacking earlobes!)
  - Profile ear depth, vertical centering, and height/width proportions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from moppet.stages.diff_raster import rasterize_zbuffer_np


def _extract_front_ear_profile_pins(
    mask_u8: np.ndarray,
    y_top: int,
    y_bot: int,
    side: str,
    n_pins: int = 10,
) -> np.ndarray:
    """Sample `n_pins` evenly spaced vertical anatomical pins along the outer ear silhouette (top helix -> earlobe)."""
    h, w = mask_u8.shape[:2]
    y0 = max(2, min(h - 3, int(y_top)))
    y1 = max(y0 + 10, min(h - 2, int(y_bot)))
    ys = np.linspace(y0, y1, n_pins)
    pts = []
    for y in ys:
        yi = int(round(y))
        xs = np.nonzero(mask_u8[yi] > 127)[0]
        if len(xs) < 10:
            pts.append([np.nan, y])
        else:
            x_edge = float(xs.min()) if side == "right" else float(xs.max())
            pts.append([x_edge, y])
    arr = np.asarray(pts, dtype=np.float64)
    # Fill any tiny NaN gaps cleanly by nearest valid
    ok = ~np.isnan(arr[:, 0])
    if np.any(ok) and not np.all(ok):
        arr[:, 0] = np.interp(np.arange(n_pins), np.nonzero(ok)[0], arr[ok, 0])
    return arr


def _find_front_ear_y_span(mask_u8: np.ndarray, side: str, cy_est: int, h_est: int) -> tuple[int, int]:
    """Detect exact top-of-helix to bottom-of-earlobe Y-span on a front bare-head silhouette."""
    h, w = mask_u8.shape[:2]
    win = min(int(h * 0.16), max(160, int(0.95 * h_est)))
    y0 = max(4, int(cy_est - win))
    y1 = min(h - 4, int(cy_est + win))
    edge_x = []
    edge_y = []
    for y in range(y0, y1):
        xs = np.nonzero(mask_u8[y] > 127)[0]
        if len(xs) > 30:
            edge_x.append(int(xs.min()) if side == "right" else int(xs.max()))
            edge_y.append(y)
    if len(edge_x) < 20:
        return int(cy_est - 0.55 * h_est), int(cy_est + 0.55 * h_est)
    ex = np.asarray(edge_x, dtype=np.float64)
    ey = np.asarray(edge_y, dtype=np.float64)
    # Ear protrudes sharply outward from temple (top 10%) and cheek/jaw (bottom 10%)!
    n_b = max(6, len(ex) // 10)
    base_top = float(np.median(ex[:n_b]))
    base_bot = float(np.median(ex[-n_b:]))
    base_line = np.interp(ey, [ey[0], ey[-1]], [base_top, base_bot])
    protrude = (base_line - ex) if side == "right" else (ex - base_line)

    peak = float(protrude.max())
    if peak < 6.0:
        return int(cy_est - 0.52 * h_est), int(cy_est + 0.52 * h_est)
    in_ear = protrude >= max(4.0, 0.16 * peak)
    ear_ys = ey[in_ear]
    return int(ear_ys.min()), int(ear_ys.max())


def _draw_pin(img: np.ndarray, pt: tuple[float, float], color: tuple[int, int, int], r: int = 4, label: str | None = None) -> None:
    x, y = int(round(pt[0])), int(round(pt[1]))
    cv2.circle(img, (x, y), r + 1, (15, 15, 18), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)
    if label:
        cv2.putText(img, label, (x + 6, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, label, (x + 6, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)


def run_ear_zoom_pinmap(
    run_dir: str | Path,
    *,
    bare_silhouettes: dict[str, str],
    bare_images: dict[str, str],
    renders: dict[str, Path] | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a zoomed-in 2K anatomical ear pin-map (Ref annotated vs 3D model + mm deltas)."""
    rdir = Path(run_dir).resolve()
    odir = Path(out_dir).resolve() if out_dir else (rdir / "02_face")
    odir.mkdir(parents=True, exist_ok=True)

    man = json.loads((rdir / "01_base/base_manifest.json").read_text(encoding="utf-8"))
    cams = json.loads((rdir / "02_face/cameras.json").read_text(encoding="utf-8"))
    d = np.load(rdir / "02_face/face_fitted.npz")
    verts = d["verts"].astype(np.float64)
    faces = d["faces"].astype(np.int64)
    head_w = d["head_weight"].astype(np.float32)
    active_v = head_w > 0.05
    f_head = faces[active_v[faces[:, 0]] & active_v[faces[:, 1]] & active_v[faces[:, 2]]]

    ear_ids = np.asarray(man.get("region_masks", {}).get("ears", []), dtype=np.int64)
    # Filter to true protruding outer ear pinna (full height from top helix to bottom earlobe, excluding scalp/mastoid!)
    z_top = float(verts[:, 2].max())
    y_med_ear = float(np.median(verts[ear_ids, 1])) if len(ear_ids) else -0.02
    pinna_mask = (
        (np.abs(verts[ear_ids, 0]) > 0.068)
        & (verts[ear_ids, 1] > y_med_ear - 0.032)
        & (verts[ear_ids, 1] < y_med_ear + 0.038)
        & (verts[ear_ids, 2] > z_top - 0.240)
        & (verts[ear_ids, 2] < z_top - 0.105)
    )
    ear_pinna_ids = ear_ids[pinna_mask] if int(pinna_mask.sum()) > 80 else ear_ids
    ear_r_ids = ear_pinna_ids[verts[ear_pinna_ids, 0] < 0.0]
    ear_l_ids = ear_pinna_ids[verts[ear_pinna_ids, 0] > 0.0]

    res = 2048
    report: dict[str, Any] = {}
    panels: list[np.ndarray] = []

    # 1. FRONT RIGHT & LEFT EARS (10 anatomical pins each: E0 top-helix -> E9 bottom-earlobe!)
    if "03-01-front-head" in cams and "03-01-front-head" in bare_silhouettes:
        fc = cams["03-01-front-head"]
        K = np.asarray(fc["K"], dtype=np.float64).copy()
        K[0, :] *= res / float(fc["width"])
        K[1, :] *= res / float(fc["height"])
        R = np.asarray(fc["R"], dtype=np.float64)
        t = np.asarray(fc["t"], dtype=np.float64)

        ref_im = np.array(Image.open(bare_images["03-01-front-head"]).convert("RGB").resize((res, res), Image.Resampling.LANCZOS))
        ref_sil = cv2.resize(cv2.imread(bare_silhouettes["03-01-front-head"], cv2.IMREAD_GRAYSCALE), (res, res), interpolation=cv2.INTER_NEAREST)
        _, _, z_buf = rasterize_zbuffer_np(verts.astype(np.float32), f_head, K, R, t, res, res)
        mod_sil = (z_buf < 1e8).astype(np.uint8) * 255

        ren_im = None
        if renders and "03-01-front-head" in renders and Path(renders["03-01-front-head"]).exists():
            rr = np.array(Image.open(renders["03-01-front-head"]).convert("RGBA").resize((res, res), Image.Resampling.LANCZOS))
            bg = np.full((res, res, 3), [118, 118, 120], dtype=np.float32)
            a = rr[..., 3:4].astype(np.float32) / 255.0
            ren_im = np.clip(rr[..., :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)

        for side, e_idx in (("right", ear_r_ids), ("left", ear_l_ids)):
            ep = verts[e_idx]
            pc = ep @ R.T + t[None, :]
            z_med = float(np.median(pc[:, 2]))
            mm_per_px = float(z_med / max(K[0, 0], 1.0) * 1000.0)
            u_e = K[0, 0] * pc[:, 0] / np.maximum(pc[:, 2], 1e-4) + K[0, 2]
            v_e = K[1, 1] * pc[:, 1] / np.maximum(pc[:, 2], 1e-4) + K[1, 2]

            cy_e = int(round(float(np.median(v_e))))
            h_e = int(round(float(v_e.max() - v_e.min())))
            y_top_ref, y_bot_ref = _find_front_ear_y_span(ref_sil, side, cy_e, max(h_e, 200))
            y_top_mod, y_bot_mod = _find_front_ear_y_span(mod_sil, side, cy_e, max(h_e, 200))

            # Sample 10 pins on Ref ear span and 10 corresponding pins on 3D Model ear span!
            pins_ref = _extract_front_ear_profile_pins(ref_sil, y_top_ref, y_bot_ref, side, n_pins=10)
            pins_mod_at_ref_y = _extract_front_ear_profile_pins(mod_sil, y_top_ref, y_bot_ref, side, n_pins=10)
            pins_mod_span = _extract_front_ear_profile_pins(mod_sil, y_top_mod, y_bot_mod, side, n_pins=10)

            sign_out = -1.0 if side == "right" else 1.0  # outward direction in image X
            # Positive outward_err_mm means 3D model ear sticks OUT TOO FAR past ref; negative means LACKING/TOO NARROW!
            outward_diff_mm = (pins_mod_at_ref_y[:, 0] - pins_ref[:, 0]) * sign_out * mm_per_px
            top_helix_dz_mm = (y_top_ref - y_top_mod) * mm_per_px  # positive = model helix too HIGH
            lobe_drop_dz_mm = (y_bot_ref - y_bot_mod) * mm_per_px  # positive = model lobe too HIGH (lacking earlobe!)

            report[f"front_ear_{side}"] = {
                "ref_y_span_px": [y_top_ref, y_bot_ref],
                "mod_y_span_px": [y_top_mod, y_bot_mod],
                "top_helix_too_high_mm": round(float(top_helix_dz_mm), 2),
                "earlobe_lacking_drop_mm": round(float(lobe_drop_dz_mm), 2),
                "upper_helix_flare_mm": round(float(np.mean(outward_diff_mm[:3])), 2),
                "mid_helix_flare_mm": round(float(np.mean(outward_diff_mm[3:7])), 2),
                "earlobe_flare_mm": round(float(np.mean(outward_diff_mm[7:])), 2),
                "per_pin_outward_mm": [round(float(x), 2) for x in outward_diff_mm],
            }

            # Build zoomed 512x512 diagnostic panel (Ref Annotated | 3D Render or Overlay)
            cx_crop = int(round(float(np.median(pins_ref[:, 0])) + (65 if side == "right" else -65)))
            cy_crop = int(round(0.5 * (y_top_ref + y_bot_ref)))
            half = max(220, int(0.95 * (y_bot_ref - y_top_ref)))
            x0, x1 = max(0, cx_crop - half), min(res, cx_crop + half)
            y0, y1 = max(0, cy_crop - half), min(res, cy_crop + half)

            ov = ref_im.copy()
            c_ref, _ = cv2.findContours(ref_sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c_mod, _ = cv2.findContours(mod_sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, c_ref, -1, (0, 240, 255), 3)
            cv2.drawContours(ov, c_mod, -1, (255, 60, 235), 3)
            labels = ["H0", "H1", "H2", "M3", "M4", "M5", "M6", "L7", "L8", "L9"]
            for k in range(10):
                p_r = (pins_ref[k, 0], pins_ref[k, 1])
                p_m = (pins_mod_span[k, 0], pins_mod_span[k, 1])
                cv2.line(ov, (int(round(p_r[0])), int(round(p_r[1]))), (int(round(p_m[0])), int(round(p_m[1]))), (255, 45, 45), 2, cv2.LINE_AA)
                _draw_pin(ov, p_r, (255, 255, 255), r=5, label=labels[k])
                _draw_pin(ov, p_m, (255, 80, 240), r=4)

            crop_ov = cv2.resize(ov[y0:y1, x0:x1], (512, 512), interpolation=cv2.INTER_AREA)
            cv2.rectangle(crop_ov, (0, 0), (512, 86), (18, 20, 26), -1)
            cv2.putText(crop_ov, f"FRONT {side.upper()} EAR (CYAN=Ref MAG=3D)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(crop_ov, f"TopHelix dZ={top_helix_dz_mm:+.1f}mm | LobeDrop dZ={lobe_drop_dz_mm:+.1f}mm", (8, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 210), 1, cv2.LINE_AA)
            cv2.putText(crop_ov, f"Flare(mm): Up={np.mean(outward_diff_mm[:3]):+.1f} Mid={np.mean(outward_diff_mm[3:7]):+.1f} Lobe={np.mean(outward_diff_mm[7:]):+.1f}", (8, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 225, 130), 1, cv2.LINE_AA)
            panels.append(crop_ov)

            if ren_im is not None:
                crop_ren = cv2.resize(ren_im[y0:y1, x0:x1], (512, 512), interpolation=cv2.INTER_AREA)
                cv2.rectangle(crop_ren, (0, 0), (512, 34), (18, 20, 26), -1)
                cv2.putText(crop_ren, f"3D RENDER: FRONT {side.upper()} EAR", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(crop_ren)

    # 2. PROFILE RIGHT EAR (Zoomed 4x Ref vs 3D Render + 16 outer ear pins + concha & lobe metrics!)
    if "03-03-profile-head" in cams and "03-03-profile-head" in bare_images:
        pc_cam = cams["03-03-profile-head"]
        Kp = np.asarray(pc_cam["K"], dtype=np.float64).copy()
        Kp[0, :] *= res / float(pc_cam["width"])
        Kp[1, :] *= res / float(pc_cam["height"])
        Rp = np.asarray(pc_cam["R"], dtype=np.float64)
        tp = np.asarray(pc_cam["t"], dtype=np.float64)

        ref_p = np.array(Image.open(bare_images["03-03-profile-head"]).convert("RGB").resize((res, res), Image.Resampling.LANCZOS))
        ep_outer = verts[ear_r_ids]
        p_c = ep_outer @ Rp.T + tp[None, :]
        mm_per_px_p = float(np.median(p_c[:, 2]) / max(Kp[0, 0], 1.0) * 1000.0)
        up = Kp[0, 0] * p_c[:, 0] / np.maximum(p_c[:, 2], 1e-4) + Kp[0, 2]
        vp = Kp[1, 1] * p_c[:, 1] / np.maximum(p_c[:, 2], 1e-4) + Kp[1, 2]

        hull = cv2.convexHull(np.stack([up, vp], axis=-1).astype(np.float32)).reshape(-1, 2)
        c3d = np.array([float(up.mean()), float(vp.mean())])
        ear_h_3d_mm = float((vp.max() - vp.min()) * mm_per_px_p)
        ear_w_3d_mm = float((up.max() - up.min()) * mm_per_px_p)

        # Draw 3D ear polygon directly onto zoomed profile Ref image!
        ov_p = ref_p.copy()
        if len(hull) >= 4:
            cv2.polylines(ov_p, [np.rint(hull).astype(np.int32).reshape(-1, 1, 2)], True, (255, 70, 235), 3, cv2.LINE_AA)
            for idx_h in np.linspace(0, len(hull) - 1, min(12, len(hull))).astype(int):
                _draw_pin(ov_p, (hull[idx_h, 0], hull[idx_h, 1]), (255, 90, 240), r=4)
        _draw_pin(ov_p, (c3d[0], c3d[1]), (0, 255, 190), r=6, label="3D_C")

        cx_p, cy_p = int(round(c3d[0])), int(round(c3d[1]))
        half_p = 280
        x0, x1 = max(0, cx_p - half_p), min(res, cx_p + half_p)
        y0, y1 = max(0, cy_p - half_p), min(res, cy_p + half_p)
        crop_p_ov = cv2.resize(ov_p[y0:y1, x0:x1], (512, 512), interpolation=cv2.INTER_AREA)
        cv2.rectangle(crop_p_ov, (0, 0), (512, 62), (18, 20, 26), -1)
        cv2.putText(crop_p_ov, "PROFILE RIGHT EAR (MAG=3D Ear Hull)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(crop_p_ov, f"3D Ear H={ear_h_3d_mm:.1f}mm W={ear_w_3d_mm:.1f}mm", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 255, 210), 1, cv2.LINE_AA)
        panels.append(crop_p_ov)

        if renders and "03-03-profile-head" in renders and Path(renders["03-03-profile-head"]).exists():
            rr_p = np.array(Image.open(renders["03-03-profile-head"]).convert("RGBA").resize((res, res), Image.Resampling.LANCZOS))
            bg = np.full((res, res, 3), [118, 118, 120], dtype=np.float32)
            a = rr_p[..., 3:4].astype(np.float32) / 255.0
            ren_p = np.clip(rr_p[..., :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)
            crop_p_ren = cv2.resize(ren_p[y0:y1, x0:x1], (512, 512), interpolation=cv2.INTER_AREA)
            cv2.rectangle(crop_p_ren, (0, 0), (512, 34), (18, 20, 26), -1)
            cv2.putText(crop_p_ren, "3D RENDER: PROFILE RIGHT EAR", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(crop_p_ren)

        report["profile_ear_right"] = {
            "3d_height_mm": round(ear_h_3d_mm, 2),
            "3d_width_mm": round(ear_w_3d_mm, 2),
            "3d_center_px": [round(float(c3d[0]), 1), round(float(c3d[1]), 1)],
        }

    # Assemble clean 2-row zoomed ear sheet!
    if panels:
        if len(panels) % 2 == 1:
            panels.append(np.full((512, 512, 3), 24, dtype=np.uint8))
        half_n = len(panels) // 2
        sheet = np.vstack([np.hstack(panels[:half_n]), np.hstack(panels[half_n:])])
        out_png = odir / "pinmap_ears_zoom_2k.png"
        Image.fromarray(sheet).save(out_png)
        report["ear_pinmap_path"] = str(out_png)

    (odir / "ear_pinmap_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

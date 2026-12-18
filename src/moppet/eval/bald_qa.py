"""Bald-head parity QA sheet, dual Lab ΔE + landmark + View-Z depth metrics, and unlit texture diagnostics.

Produces:
  - `bald_parity_sheet<tag>.png` (3-row Ref / Ours Bald / 50% Overlay across turnaround views with
    crisp PIL TrueType rounded-pill labels — zero OpenCV double-letter or degree-glyph bugs)
  - `bald_parity_sheet_preview<tag>.jpg` (50% preview for fast inspection)
  - `qa_zoom_<view><tag>.png` (Ref | Ours | Overlay | Canny contour zoom strips)
  - `bald_parity_metrics<tag>.json` (reports `skin_dE_medians`, `skin_med_dE_lowpass`, `skin_med_dE`,
    MediaPipe per-feature mm errors, hair-free foreground IoU, and Cycles View-Z depth agreement in mm)
  - `diag_unlit_views<tag>.png` (3-row camera-space unlit sample of raw bake, finished albedo, and
    roughness map through the solved cameras — separates texture bugs from lighting bugs immediately)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from moppet.stages.diff_raster import rasterize_zbuffer_np

LM_GROUPS: dict[str, list[int]] = {
    "eyes": [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
    "brows": [70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
    "nose": [1, 2, 98, 327, 168, 6, 197, 195, 5, 4, 129, 358, 94],
    "lips": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191],
    "jaw": [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454],
}


def bgr_to_lab(img_bgr_u8: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def draw_pill_label(img_bgr: np.ndarray, text: str, org: tuple[int, int] = (12, 10), size: int = 22) -> np.ndarray:
    """Render crisp TrueType text inside a translucent dark rounded pill on a BGR uint8 image (in-place)."""
    pil = Image.fromarray(img_bgr[..., ::-1])
    draw = ImageDraw.Draw(pil, "RGBA")
    font = None
    for fname in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            font = ImageFont.truetype(fname, size)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    bb = draw.textbbox(org, text, font=font)
    pad = 6
    draw.rounded_rectangle(
        [bb[0] - pad, bb[1] - pad + 2, bb[2] + pad, bb[3] + pad],
        radius=5,
        fill=(18, 18, 22, 175),
    )
    draw.text(org, text, fill=(250, 250, 252, 255), font=font)
    img_bgr[:] = np.asarray(pil)[..., ::-1]
    return img_bgr


def _detect_landmarks(image_path: Path) -> np.ndarray | None:
    try:
        from moppet.core.paths import find_mediapipe_face_model
        from moppet.stages.ingest import _detect_landmarks_view

        model = find_mediapipe_face_model()
        if model is None:
            return None
        pts, _ = _detect_landmarks_view(image_path, model)
        return pts
    except Exception:
        return None


def compute_skin_lab_metrics(ref_bgr: np.ndarray, ours_bgr: np.ndarray, skin_mask: np.ndarray) -> dict[str, Any]:
    """Compute strict per-pixel, low-pass (sigma=4px), and median-to-median CIE76 Lab ΔE over `skin_mask`."""
    m: dict[str, Any] = {"skin_px": int(skin_mask.sum())}
    if int(skin_mask.sum()) <= 50:
        return m
    Lr = bgr_to_lab(ref_bgr)
    Lo = bgr_to_lab(ours_bgr)
    de = np.linalg.norm(Lr[skin_mask] - Lo[skin_mask], axis=1)
    mr = np.median(Lr[skin_mask], axis=0)
    mo = np.median(Lo[skin_mask], axis=0)
    m.update(
        skin_med_dE=round(float(np.median(de)), 2),
        skin_mean_dE=round(float(de.mean()), 2),
        skin_dE_medians=round(float(np.linalg.norm(mr - mo)), 2),
        dL=round(float(mo[0] - mr[0]), 2),
        da=round(float(mo[1] - mr[1]), 2),
        db=round(float(mo[2] - mr[2]), 2),
        ref_skin_lab=[round(float(x), 1) for x in mr],
        ours_skin_lab=[round(float(x), 1) for x in mo],
    )
    br = bgr_to_lab(cv2.GaussianBlur(ref_bgr, (0, 0), 4.0))
    bo = bgr_to_lab(cv2.GaussianBlur(ours_bgr, (0, 0), 4.0))
    sk2 = cv2.erode(skin_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if int(sk2.sum()) > 50:
        m["skin_med_dE_lowpass"] = round(float(np.median(np.linalg.norm(br[sk2] - bo[sk2], axis=1))), 2)
    return m


def render_unlit_texture_diagnostic(
    ordered_views: list[tuple[str, str, dict[str, Any]]],
    verts: np.ndarray,
    faces: np.ndarray,
    tri_uvs: np.ndarray,
    *,
    raw_albedo_path: Path | None,
    finished_albedo_path: Path,
    roughness_path: Path | None,
    out_path: Path,
    tile_res: int = 512,
) -> Path | None:
    """Sample raw albedo, finished albedo, and roughness unlit through solved cameras into a 3-row diagnostic strip."""
    fin_bgr = cv2.imread(str(finished_albedo_path))
    if fin_bgr is None:
        return None
    raw_bgr = cv2.imread(str(raw_albedo_path)) if (raw_albedo_path and raw_albedo_path.exists()) else fin_bgr.copy()
    rgh_g = cv2.imread(str(roughness_path), cv2.IMREAD_GRAYSCALE) if (roughness_path and roughness_path.exists()) else None

    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    TUV = np.asarray(tri_uvs, dtype=np.float64)

    def _sample_tex(tex: np.ndarray, fidx: np.ndarray, bary: np.ndarray, bg_val: int = 96) -> np.ndarray:
        H, W = fidx.shape
        hit = fidx >= 0
        out = np.full((H, W, 3), bg_val, dtype=np.uint8)
        if not np.any(hit):
            return out
        th, tw = tex.shape[:2]
        uv = (TUV[fidx[hit]] * bary[hit][:, :, None]).sum(axis=1)
        ux_map = np.zeros((H, W), dtype=np.float32)
        vy_map = np.zeros((H, W), dtype=np.float32)
        ux_map[hit] = np.clip(uv[:, 0] * (tw - 1), 0.0, tw - 1.001).astype(np.float32)
        vy_map[hit] = np.clip((1.0 - uv[:, 1]) * (th - 1), 0.0, th - 1.001).astype(np.float32)
        remapped = cv2.remap(tex, ux_map, vy_map, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if tex.ndim == 2:
            out[hit] = np.stack([remapped[hit]] * 3, axis=-1)
        else:
            out[hit] = remapped[hit]
        return out

    cols = []
    for lab_name, _, cam in ordered_views:
        W, H = int(cam["width"]), int(cam["height"])
        rw = int(tile_res)
        rh = max(64, int(round(tile_res * H / float(W))))
        K_s = np.asarray(cam["K"], dtype=np.float64).copy()
        K_s[0, :] *= rw / float(W)
        K_s[1, :] *= rh / float(H)
        fidx, bary, _ = rasterize_zbuffer_np(
            V, F, K_s, np.asarray(cam["R"], dtype=np.float64), np.asarray(cam["t"], dtype=np.float64), rh, rw
        )
        t_raw = _sample_tex(raw_bgr, fidx, bary)
        t_fin = _sample_tex(fin_bgr, fidx, bary)
        draw_pill_label(t_raw, f"Raw Bake (Unlit)  {lab_name}", size=16)
        draw_pill_label(t_fin, f"Finished Albedo (Unlit)  {lab_name}", size=16)
        rows_v = [t_raw, t_fin]
        if rgh_g is not None:
            t_rgh = _sample_tex(rgh_g, fidx, bary, bg_val=64)
            draw_pill_label(t_rgh, f"Roughness (Unlit)  {lab_name}", size=16)
            rows_v.append(t_rgh)
        cols.append(np.concatenate(rows_v, axis=0))

    if not cols:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.concatenate(cols, axis=1))
    return out_path


def run_bald_qa(
    ordered_views: list[tuple[str, str, dict[str, Any]]],
    audit_map: dict[str, dict[str, Any]],
    studio_dir: str | Path,
    *,
    fitted_npz_path: str | Path | None = None,
    skin_dir: str | Path | None = None,
    res: int = 768,
    tag: str = "",
    detect_landmarks: bool = True,
) -> dict[str, Any]:
    """Generate 3-row QA parity sheet, zoom strips, metrics JSON, depth agreement, and unlit texture strip."""
    SB = Path(studio_dir).resolve()
    V = F = TUV = None
    if fitted_npz_path is not None and Path(fitted_npz_path).exists():
        d_npz = np.load(fitted_npz_path)
        V = d_npz["verts"].astype(np.float64)
        F = d_npz["faces"].astype(np.int64)
        TUV = d_npz["tri_uvs"].astype(np.float64) if "tri_uvs" in d_npz else None

    cols: list[np.ndarray] = []
    metrics: dict[str, Any] = {}

    for lab_name, stem, cam in ordered_views:
        av = audit_map[stem]
        ref_full = cv2.imread(str(av["image_path"]))
        ours = cv2.imread(str(SB / f"bare_{stem}.png"))
        if ref_full is None or ours is None:
            continue
        rh, rw = ours.shape[:2]
        ref = cv2.resize(ref_full, (rw, rh), interpolation=cv2.INTER_AREA)
        over = cv2.addWeighted(ref, 0.5, ours, 0.5, 0)

        oid_p = SB / f"bare_objid_{stem}.npy"
        oid = np.load(oid_p) if oid_p.exists() else np.ones((rh, rw), dtype=np.uint8)
        if oid.shape[:2] != (rh, rw):
            oid = cv2.resize(oid, (rw, rh), interpolation=cv2.INTER_NEAREST)

        md = Path(av["masks_dir"])

        def _rs(fname: str) -> np.ndarray:
            p = md / fname
            if not p.exists():
                return np.zeros((rh, rw), dtype=bool)
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is None:
                return np.zeros((rh, rw), dtype=bool)
            return cv2.resize(im, (rw, rh), interpolation=cv2.INTER_AREA) > 127

        skin_ref = _rs("skin.png")
        shirt_ref = _rs("shirt.png")
        hair_ref = _rs("hair.png")
        sil_ref = _rs("head_silhouette.png")

        skin = (cv2.erode(skin_ref.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (oid == 1)
        m = compute_skin_lab_metrics(ref, ours, skin)

        # Backdrop + tee sRGB tracking
        bgm = (~sil_ref) & (oid == 0)
        bgm[:, rw // 6 : -rw // 6] = False
        if int(bgm.sum()) > 500:
            m["bg_ref_srgb"] = [round(float(x) / 255.0, 3) for x in np.median(ref[bgm], axis=0)[::-1]]
            m["bg_ours_srgb"] = [round(float(x) / 255.0, 3) for x in np.median(ours[bgm], axis=0)[::-1]]
        shm = (cv2.erode(shirt_ref.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (oid == 2)
        if int(shm.sum()) > 500:
            m["shirt_ref_srgb"] = [round(float(x) / 255.0, 3) for x in np.median(ref[shm], axis=0)[::-1]]
            m["shirt_ours_srgb"] = [round(float(x) / 255.0, 3) for x in np.median(ours[shm], axis=0)[::-1]]

        # Hair-free row foreground IoU
        fg_o = oid > 0
        nh = ~(cv2.dilate(hair_ref.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        rows = np.nonzero(nh.mean(axis=1) > 0.97)[0]
        if len(rows) > 20:
            a_i, b_i = fg_o[rows], sil_ref[rows]
            m["fg_iou_hairfree_rows"] = round(float((a_i & b_i).sum() / max((a_i | b_i).sum(), 1)), 4)
            m["hairfree_rows"] = [int(rows.min()), int(rows.max())]

        # Cycles View-Z depth verification against rasterized fitted mesh (< 0.5 mm expected on body skin!)
        dep_p = SB / f"bare_depth_{stem}.npy"
        if dep_p.exists() and V is not None and F is not None:
            dep_cyc = np.load(dep_p)
            K_s = np.asarray(cam["K"], dtype=np.float64).copy()
            K_s[0, :] *= rw / float(cam["width"])
            K_s[1, :] *= rh / float(cam["height"])
            _, _, dep_ref = rasterize_zbuffer_np(
                V, F, K_s, np.asarray(cam["R"], dtype=np.float64), np.asarray(cam["t"], dtype=np.float64), rh, rw
            )
            valid_d = (oid == 1) & (dep_cyc < 1e4) & (dep_ref < 1e4) & np.isfinite(dep_ref)
            if int(valid_d.sum()) > 500:
                d_err_mm = np.abs(dep_cyc[valid_d] - dep_ref[valid_d]) * 1000.0
                m["depth_p50_err_mm"] = round(float(np.median(d_err_mm)), 3)
                m["depth_p90_err_mm"] = round(float(np.percentile(d_err_mm, 90)), 3)

        # MediaPipe 478 landmark parity
        lm_p = av.get("landmarks_path")
        if detect_landmarks and lm_p and Path(lm_p).exists() and lab_name != "Back":
            lr = np.load(lm_p).astype(np.float64)
            lo = _detect_landmarks(SB / f"bare_{stem}.png")
            if lo is not None and len(lr) >= 468 and len(lo) >= 468:
                if float(lr.max()) <= 1.5:
                    lr = lr.copy()
                    lr[:, 0] *= float(rw)
                    lr[:, 1] *= float(rh)
                else:
                    lr = lr * (float(rw) / float(av["width"]))
                ipd = float(np.linalg.norm(lr[468] - lr[473])) if len(lr) > 473 else float(np.linalg.norm(lr[33:134].mean(0) - lr[263:363].mean(0)))
                yaw = abs(float(av.get("estimated_yaw_deg") or 0.0))
                mm = 63.0 * np.cos(np.radians(min(yaw, 80.0))) / max(ipd, 1e-6)
                err = np.linalg.norm(lo[:468] - lr[:468], axis=1)
                m["lm_mean_px"] = round(float(err.mean()), 2)
                m["lm_mm_per_px"] = round(float(mm), 3)
                m["lm_mean_mm"] = round(float(err.mean() * mm), 2)
                for g, idx in LM_GROUPS.items():
                    dvec = (lo[idx] - lr[idx]).mean(axis=0)
                    m[f"lm_{g}_mm"] = round(float(err[idx].mean() * mm), 2)
                    m[f"lm_{g}_shift_px"] = [round(float(dvec[0]), 1), round(float(dvec[1]), 1)]
                m["lm_ours_vs_ref_scale"] = round(
                    float(
                        np.linalg.norm(lo[:468] - lo[:468].mean(0), axis=1).mean()
                        / max(np.linalg.norm(lr[:468] - lr[:468].mean(0), axis=1).mean(), 1e-6)
                    ),
                    4,
                )
                np.save(SB / f"_lm_ours_{stem}.npy", lo)
            else:
                m["lm_note"] = "no face landmarks on reference and/or render"

        metrics[lab_name] = m

        # Zoom crop strip
        ys, xs = np.nonzero(skin_ref | (oid == 1))
        if len(xs):
            x0, x1 = max(int(xs.min()) - 20, 0), min(int(xs.max()) + 20, rw)
            y0, y1 = max(int(ys.min()) - 20, 0), min(int(ys.max()) + 20, rh)
            if lab_name != "Back":
                y1 = min(y1, int(y0 + (y1 - y0) * 0.80))
            edges = cv2.Canny(cv2.GaussianBlur(ours, (0, 0), 1.2), 40, 100)
            cnt = ref.copy()
            cnt[edges > 0] = (0, 255, 0)
            strip = np.concatenate([c[y0:y1, x0:x1] for c in (ref, ours, over, cnt)], axis=1)
            sc = min(2.0, 2400.0 / max(strip.shape[1], 1))
            strip = cv2.resize(strip, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(SB / f"qa_zoom_{stem}{tag}.png"), strip)

        a, b, c = ref.copy(), ours.copy(), over.copy()
        draw_pill_label(a, f"Ref  {lab_name}")
        draw_pill_label(b, f"Ours Bald  {lab_name}")
        de_tone = m.get("skin_dE_medians", "-")
        lbl_c = f"50% Overlay  dE {de_tone}" + (f"  lm {m['lm_mean_mm']}mm" if "lm_mean_mm" in m else "")
        draw_pill_label(c, lbl_c)
        cols.append(np.concatenate([a, b, c], axis=0))

    sheet_path = SB / f"bald_parity_sheet{tag}.png"
    if cols:
        # Normalize column heights cleanly if aspect ratios differ slightly
        h_max = max(col.shape[0] for col in cols)
        norm_cols = [
            cv2.resize(col, (int(round(col.shape[1] * h_max / col.shape[0])), h_max), interpolation=cv2.INTER_AREA)
            if col.shape[0] != h_max
            else col
            for col in cols
        ]
        sheet = np.concatenate(norm_cols, axis=1)
        cv2.imwrite(str(sheet_path), sheet)
        cv2.imwrite(
            str(SB / f"bald_parity_sheet_preview{tag}.jpg"),
            cv2.resize(sheet, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )

    # Unlit camera-space texture diagnostic strip
    unlit_path: Path | None = None
    if skin_dir is not None and V is not None and F is not None and TUV is not None:
        sd = Path(skin_dir)
        fin_alb = sd / "skin_albedo.png"
        if fin_alb.exists():
            unlit_path = render_unlit_texture_diagnostic(
                ordered_views,
                V,
                F,
                TUV,
                raw_albedo_path=sd / "skin_albedo.pipeline.png",
                finished_albedo_path=fin_alb,
                roughness_path=sd / "skin_roughness.png",
                out_path=SB / f"diag_unlit_views{tag}.png",
            )

    core_px = [metrics[k]["skin_med_dE"] for k in ("Front", "45°", "Profile") if k in metrics and "skin_med_dE" in metrics[k]]
    core_lp = [metrics[k]["skin_med_dE_lowpass"] for k in ("Front", "45°", "Profile") if k in metrics and "skin_med_dE_lowpass" in metrics[k]]
    core_med = [metrics[k]["skin_dE_medians"] for k in ("Front", "45°", "Profile") if k in metrics and "skin_dE_medians" in metrics[k]]

    summary = {
        "mean_skin_dE_medians_front_45_profile": round(float(np.mean(core_med)), 2) if core_med else None,
        "mean_skin_med_dE_lowpass_front_45_profile": round(float(np.mean(core_lp)), 2) if core_lp else None,
        "mean_skin_med_dE_front_45_profile": round(float(np.mean(core_px)), 2) if core_px else None,
        "views": metrics,
        "sheet": str(sheet_path),
        "unlit_diagnostic": str(unlit_path) if unlit_path else None,
    }
    (SB / f"bald_parity_metrics{tag}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary

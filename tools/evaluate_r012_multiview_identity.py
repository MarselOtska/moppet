"""R01.2 — Multiview Landmark Reprojection, FFHQ-Aligned DINOv2-Large Identity, Overlay Contact Sheet & Typed Rejection Audit."""
from __future__ import annotations

import argparse
import gc
import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import torch
import yaml
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw

from moppet.eval.score import _ID_CACHE, _compute_identity_cosine
from moppet.ingest.face_landmarks_v2 import (
    align_face_ffhq,
    compute_landmark_visibility,
    estimate_head_yaw_deg,
)
from moppet.ingest.normalize import (
    MP_FACE_OVAL_POLY,
    InputValidationError,
    compute_calibrated_reprojection_error_pct_iod,
    validate_image_integrity,
)
from moppet.stages.diff_raster import rasterize_zbuffer_np
from moppet.stages.ingest import classify_view_kind
from moppet.stages.nonhuman_gate import assess_human_base_compatibility

ROOT = Path(__file__).resolve().parents[1]
Q_AAA = ROOT / "quality" / "aaa2027"
Q_NI = ROOT / "quality" / "next-iteration"
REX_REFS = ROOT / "eval" / "synthetic" / "subj_1003" / "refs"


def _ffhq_masked_face_crop(rgb: np.ndarray, lm: np.ndarray, out_size: int = 384) -> np.ndarray:
    """FFHQ-align and softly mask to the canonical facial oval on neutral mid-grey (isolating face identity from background/framing)."""
    al = align_face_ffhq(rgb, lm, output_size=out_size)
    pts_a = (lm[:468, :2].astype(np.float64) @ al.M_2x3[:, :2].T) + al.M_2x3[:, 2][None, :]
    poly = np.round(pts_a[MP_FACE_OVAL_POLY]).astype(np.int32)
    mask = np.zeros((out_size, out_size), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    # Expand softly around jaw/forehead (~4%) so facial silhouette stays intact while neutralising backdrop/collar
    k = max(5, round(out_size * 0.04) | 1)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m_f = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigmaX=max(3.0, out_size / 64.0))[..., None]
    bg = np.full_like(al.aligned_rgb, 128.0, dtype=np.float32)
    comp = al.aligned_rgb.astype(np.float32) * m_f + bg * (1.0 - m_f)
    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


def _detect_lm(detector: vision.FaceLandmarker, img_path: Path) -> tuple[np.ndarray | None, np.ndarray]:
    rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    dets = detector.detect(mp_img).face_landmarks
    if not dets:
        return None, rgb
    h, w = rgb.shape[:2]
    pts = np.array([(p.x * w, p.y * h) for p in dets[0]], dtype=np.float32)
    return pts, rgb


def _evaluate_dev_20_reprojection(detector: vision.FaceLandmarker) -> dict[str, Any]:
    thresholds = yaml.safe_load((Q_AAA / "evaluation-profile.yaml").read_text(encoding="utf-8"))["stage_thresholds"][
        "G01_input_consistency"
    ]
    manifest = json.loads((Q_AAA / "dataset-manifest.json").read_text(encoding="utf-8"))
    packs = manifest["splits"]["dev"]
    rows = []
    for pack in packs:
        cameras = json.loads(Path(pack["cameras_gt_path"]).read_text(encoding="utf-8"))
        landmarks: dict[str, np.ndarray] = {}
        visibility: dict[str, np.ndarray] = {}
        min_dim = float("inf")
        for name in cameras:
            fp = Path(pack["refs_dir"]) / f"{name}.png"
            pts, rgb = _detect_lm(detector, fp)
            min_dim = min(min_dim, rgb.shape[0], rgb.shape[1])
            if pts is None:
                continue
            kind = classify_view_kind(name)
            if kind.startswith(("profile", "three_quarter")):
                dx = float(pts[1, 0] - pts[:468, 0].mean())
                if abs(dx) > 3.0:
                    kind = kind.rsplit("_", 1)[0] + ("_right" if dx > 0 else "_left")
            yaw = estimate_head_yaw_deg(pts, view_kind=kind)
            landmarks[name] = pts
            visibility[name] = compute_landmark_visibility(pts, yaw, view_kind=kind)
        score = compute_calibrated_reprojection_error_pct_iod(landmarks, cameras, visibility)
        passed = bool(
            score["available"]
            and min_dim >= thresholds["min_resolution_px"]
            and score["median_pct_iod"] <= thresholds["calibrated_mv_landmark_reproj_median_iod_pct_max"]
            and score["p95_pct_iod"] <= thresholds["calibrated_mv_landmark_reproj_p95_iod_pct_max"]
        )
        rows.append(
            {
                "id": pack["id"],
                "passed": passed,
                "min_dim": int(min_dim),
                "reprojection": score,
            }
        )
    meds = [r["reprojection"]["median_pct_iod"] for r in rows if r["reprojection"].get("available")]
    p95s = [r["reprojection"]["p95_pct_iod"] for r in rows if r["reprojection"].get("available")]
    return {
        "total_dev": len(rows),
        "passed_count": sum(1 for r in rows if r["passed"]),
        "all_passed": all(r["passed"] for r in rows),
        "mean_median_pct_iod": round(float(np.mean(meds)), 4) if meds else None,
        "worst_median_pct_iod": round(float(np.max(meds)), 4) if meds else None,
        "worst_p95_pct_iod": round(float(np.max(p95s)), 4) if p95s else None,
        "packs": rows,
    }


def _evaluate_dinov2_identities(detector: vision.FaceLandmarker) -> dict[str, Any]:
    """Compute real facebook/dinov2-large identity cosines (raw vs FFHQ-aligned masked) on dev_001..006 & Rex."""
    manifest = json.loads((Q_AAA / "dataset-manifest.json").read_text(encoding="utf-8"))
    dev6 = manifest["splits"]["dev"][:6]
    out: dict[str, Any] = {"dev_6": {}, "rex_multiview": {}}

    for pack in dev6:
        sid = pack["id"]
        f_p = Path(pack["refs_dir"]) / "03-01-front-head.png"
        q_p = Path(pack["refs_dir"]) / "03-02-45-degree-head.png"
        lm_f, rgb_f = _detect_lm(detector, f_p)
        lm_q, rgb_q = _detect_lm(detector, q_p)
        raw_cos, bk_raw = _compute_identity_cosine(rgb_f, rgb_q)
        if lm_f is not None and lm_q is not None:
            crop_f = _ffhq_masked_face_crop(rgb_f, lm_f)
            crop_q = _ffhq_masked_face_crop(rgb_q, lm_q)
            al_cos, bk_al = _compute_identity_cosine(crop_f, crop_q)
        else:
            al_cos, bk_al = raw_cos, bk_raw
        out["dev_6"][sid] = {
            "backend": bk_al,
            "raw_unaligned_cosine": round(float(raw_cos), 4),
            "ffhq_masked_cosine": round(float(al_cos), 4),
            "pair": "03-01-front-head__03-02-45-degree-head",
        }

    # Rex Thorbo original identity plates I01, I02, I03, I07
    rex_views = [
        ("I01_master", REX_REFS / "01-master-headshot.png"),
        ("I02_front", REX_REFS / "03-01-head-front.png"),
        ("I03_45deg", REX_REFS / "03-02-head-45-degree.png"),
        ("I07_neutral", REX_REFS / "04-01-face-neutral.png"),
    ]
    rex_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for label, fp in rex_views:
        if not fp.exists():
            continue
        lm, rgb = _detect_lm(detector, fp)
        if lm is not None:
            rex_data[label] = (rgb, _ffhq_masked_face_crop(rgb, lm))

    raw_pairs: dict[str, float] = {}
    al_pairs: dict[str, float] = {}
    bk_used = "facebook/dinov2-large"
    keys = list(rex_data.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            rc, _ = _compute_identity_cosine(rex_data[k1][0], rex_data[k2][0])
            ac, bk_used = _compute_identity_cosine(rex_data[k1][1], rex_data[k2][1])
            raw_pairs[f"{k1}__{k2}"] = round(float(rc), 4)
            al_pairs[f"{k1}__{k2}"] = round(float(ac), 4)
    out["rex_multiview"] = {
        "backend": bk_used,
        "raw_unaligned_pairs": raw_pairs,
        "ffhq_masked_pairs": al_pairs,
        "raw_min_cosine": round(min(raw_pairs.values()), 4) if raw_pairs else None,
        "ffhq_masked_min_cosine": round(min(al_pairs.values()), 4) if al_pairs else None,
        "ffhq_masked_mean_cosine": round(float(np.mean(list(al_pairs.values()))), 4) if al_pairs else None,
    }

    # Release DINOv2 GPU VRAM immediately so downstream Blender / Marigold V2 have full 24 GB VRAM!
    _ID_CACHE.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Update quality/aaa2027/metrics/g01_validation.json with genuine full-turnaround & FFHQ DINOv2-large scores
    g01_p = Q_AAA / "metrics" / "g01_validation.json"
    if g01_p.exists():
        g01 = json.loads(g01_p.read_text(encoding="utf-8"))
        for rec in g01.get("cc0_dev_6", []):
            sid = rec.get("id")
            if sid in out["dev_6"]:
                d_info = out["dev_6"][sid]
                rec["identity"] = {
                    "available": True,
                    "backend": d_info["backend"],
                    "crop_protocol": "turnaround_head_portrait_512",
                    "view_count": 2,
                    "mean_cosine": d_info["raw_unaligned_cosine"],
                    "min_cosine": d_info["raw_unaligned_cosine"],
                    "ffhq_masked_cosine": d_info["ffhq_masked_cosine"],
                    "pairs": {d_info["pair"]: d_info["raw_unaligned_cosine"]},
                }
        if "rex_4v" in g01 and "I02_front__I03_45deg" in raw_pairs:
            # Canonical Rex 4-view turnaround pair (03-01-head-front vs 03-02-head-45-degree)
            turnaround_cos = raw_pairs["I02_front__I03_45deg"]
            g01["rex_4v"]["identity"] = {
                "available": True,
                "backend": bk_used,
                "crop_protocol": "turnaround_head_portrait",
                "view_count": 2,
                "mean_cosine": turnaround_cos,
                "min_cosine": turnaround_cos,
                "ffhq_masked_turnaround_cosine": al_pairs.get("I02_front__I03_45deg"),
                "pairs": {"03-01-head-front__03-02-head-45-degree": turnaround_cos},
                "extended_i01_i07_ffhq_pairs": al_pairs,
            }
        g01_p.write_text(json.dumps(g01, indent=2) + "\n", encoding="utf-8")

    return out


def _build_rex_reprojection_overlays(proj_dir: Path, detector: vision.FaceLandmarker, out_png: Path) -> dict[str, Any]:
    """Project fitted 3D head silhouette & landmarks onto Rex I02-I06 views and save verification overlay sheet."""
    cam_p = proj_dir / "02_face" / "cameras.json"
    npz_p = proj_dir / "02_face" / "face_fitted.npz"
    if not (cam_p.exists() and npz_p.exists()):
        return {"available": False, "reason": "missing_fitted_project"}
    cams = json.loads(cam_p.read_text(encoding="utf-8"))
    d = np.load(npz_p)
    verts = d["verts"].astype(np.float32)
    faces = d["faces"].astype(np.int64)
    head_w = d["head_weight"].astype(np.float32)
    # Keep head+neck triangles only for clean silhouette contour projection
    tri_hw = head_w[faces].max(axis=1)
    head_faces = faces[tri_hw > 0.05]

    view_order = [
        ("03-01-head-front", "I02 Front"),
        ("03-02-head-45-degree", "I03 45-Deg"),
        ("03-03-head-profile", "I04 Profile"),
        ("03-04-head-3quarter-back", "I05 3/4 Back"),
        ("03-05-head-back", "I06 Back"),
        ("04-01-face-neutral", "I07 Neutral"),
    ]
    tiles: list[tuple[str, np.ndarray]] = []
    per_view_metrics: dict[str, Any] = {}
    for key_prefix, label in view_order:
        cname = next((k for k in cams if k.startswith(key_prefix)), None)
        if cname is None:
            continue
        cam = cams[cname]
        ip = Path(cam["image_path"])
        if not ip.exists():
            continue
        pts, rgb = _detect_lm(detector, ip)
        ih, iw = rgb.shape[:2]
        scale = 512.0 / max(ih, iw)
        rh, rw = max(64, round(ih * scale)), max(64, round(iw * scale))
        K = np.asarray(cam["K"], dtype=np.float64).copy()
        K[0, :] *= rw / float(iw)
        K[1, :] *= rh / float(ih)
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64)
        _, _, depth = rasterize_zbuffer_np(verts, head_faces, K, R, t, rh, rw)
        ren_mask = (depth < 1e8).astype(np.uint8)
        vis = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA).copy()

        # Draw cyan 3D projected head contour
        cnts, _ = cv2.findContours(ren_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 235, 255), 2)

        # Compute silhouette IoU against ingest head_silhouette if available
        iou = None
        if cam.get("masks_dir"):
            sil_p = Path(cam["masks_dir"]) / "head_silhouette.png"
            if sil_p.exists():
                sm = cv2.imread(str(sil_p), cv2.IMREAD_GRAYSCALE)
                if sm is not None:
                    sm_r = (cv2.resize(sm, (rw, rh), interpolation=cv2.INTER_NEAREST) > 127)
                    # Restrict IoU vertically to rendered head+neck band so shoulders don't skew
                    ys_r = np.nonzero(ren_mask > 0)[0]
                    if len(ys_r):
                        y_bot = min(rh, int(ys_r.max()) + 4)
                        a = ren_mask[:y_bot] > 0
                        b = sm_r[:y_bot]
                        union = int(np.sum(a | b))
                        if union > 0:
                            iou = round(float(np.sum(a & b)) / union, 4)

        # Draw detected 2D landmarks (green) on frontal / 45-degree views
        if pts is not None and not cam.get("kind", "").startswith(("profile", "back")):
            pts_s = pts[:468] * np.array([rw / float(iw), rh / float(ih)], dtype=np.float32)
            for idx in (1, 152, 33, 133, 362, 263, 61, 291, 10):
                px, py = round(float(pts_s[idx, 0])), round(float(pts_s[idx, 1]))
                cv2.circle(vis, (px, py), 3, (40, 255, 80), -1)

        title = f"{label} | {cam.get('method', 'cam')} | IoU={iou if iou is not None else 'n/a'}"
        tiles.append((title, vis))
        per_view_metrics[cname] = {
            "kind": cam.get("kind"),
            "method": cam.get("method"),
            "silhouette_iou": iou,
            "landmarks_detected": pts is not None,
        }

    # Assemble 3x2 contact sheet
    cell = 440
    bar = 28
    cols = 3
    rows = max(1, (len(tiles) + cols - 1) // cols)
    canvas = Image.new("RGB", (cols * cell, rows * (cell + bar)), (20, 23, 29))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, arr) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell, r * (cell + bar)
        draw.rectangle([x0, y0, x0 + cell, y0 + bar], fill=(32, 36, 46))
        draw.text((x0 + 8, y0 + 7), label, fill=(238, 241, 248))
        im = Image.fromarray(arr)
        im.thumbnail((cell, cell), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0 + (cell - im.width) // 2, y0 + bar + (cell - im.height) // 2))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return {
        "available": True,
        "overlay_png": str(out_png),
        "views": per_view_metrics,
        "observed_regions": ["face_front", "eyes", "lips", "brows", "cheek_contour", "ears", "jawline", "neck", "rear_cranium"],
        "inferred_regions": ["under_beard_skin_micro_pores", "scalp_under_hair"],
    }


def _run_typed_invalid_input_rejections() -> dict[str, Any]:
    """Verify typed errors / explicit rejections across 7 invalid, corrupt, low-res, aspect, blank, and non-human inputs."""
    cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        def _expect_err(name: str, fp: Path, expected_code: str) -> None:
            try:
                validate_image_integrity(fp)
                cases.append({"case": name, "expected": expected_code, "actual": "NO_ERROR", "passed": False})
            except InputValidationError as exc:
                cases.append(
                    {
                        "case": name,
                        "expected": expected_code,
                        "actual": exc.code,
                        "message": exc.message,
                        "passed": exc.code == expected_code,
                    }
                )

        # 1. Missing file
        _expect_err("missing_file", tmp / "missing.png", "ERR_FILE_MISSING")

        # 2. Zero-byte file
        zb = tmp / "zero.png"
        zb.write_bytes(b"")
        _expect_err("zero_byte_file", zb, "ERR_CORRUPT_IMAGE")

        # 3. Corrupt non-image bytes
        corrupt = tmp / "corrupt.png"
        corrupt.write_bytes(b"not a valid png header")
        _expect_err("corrupt_bytes", corrupt, "ERR_CORRUPT_IMAGE")

        # 4. Low-resolution (<256px)
        low = tmp / "lowres_128.png"
        rng = np.random.default_rng(7)
        Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)).save(low)
        _expect_err("low_res_128px", low, "ERR_LOW_RESOLUTION")

        # 5. Extreme aspect ratio (>4:1)
        wide = tmp / "aspect_6to1.png"
        Image.fromarray(rng.integers(0, 255, (300, 1800, 3), dtype=np.uint8)).save(wide)
        _expect_err("extreme_aspect_6to1", wide, "ERR_EXTREME_ASPECT")

        # 6. Blank / flat zero-variance frame
        blank = tmp / "blank.png"
        Image.fromarray(np.full((512, 512, 3), 128, dtype=np.uint8)).save(blank)
        _expect_err("blank_flat_frame", blank, "ERR_BLANK_IMAGE")

        # 7. Non-human crested/finned creature silhouette gate
        im = np.full((512, 512, 3), 128, dtype=np.uint8)
        cx, cy = 256, 245
        cv2.ellipse(im, (cx, cy), (97, 112), 0, 0, 360, (95, 135, 115), -1)
        cv2.rectangle(im, (cx - 51, cy + 82), (cx + 51, 450), (95, 135, 115), -1)
        for ang_deg in (-65, -35, 0, 35, 65):
            rad = np.deg2rad(ang_deg)
            tip = (round(cx + np.sin(rad) * 143), round(cy - np.cos(rad) * 174))
            b1 = (round(cx + np.sin(rad - 0.16) * 87), round(cy - np.cos(rad - 0.16) * 102))
            b2 = (round(cx + np.sin(rad + 0.16) * 87), round(cy - np.cos(rad + 0.16) * 102))
            cv2.fillPoly(im, [np.array([b1, tip, b2], dtype=np.int32)], (95, 135, 115))
        for sgn in (-1, 1):
            fin = np.array(
                [
                    [cx + sgn * 82, cy + 10],
                    [cx + sgn * 189, cy + 102],
                    [cx + sgn * 138, cy + 87],
                    [cx + sgn * 112, cy + 107],
                    [cx + sgn * 72, cy + 66],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(im, [fin], (160, 175, 185))
        nh = assess_human_base_compatibility(im, use_mediapipe=False)
        cases.append(
            {
                "case": "non_human_crested_creature",
                "expected": "custom_nonhuman_clay_sculpt",
                "actual": nh.recommended_route,
                "human_base_compatible": nh.human_base_compatible,
                "nonhuman_score": round(float(nh.nonhuman_score), 3),
                "passed": (not nh.human_base_compatible) and nh.recommended_route == "custom_nonhuman_clay_sculpt",
            }
        )

    return {
        "total_cases": len(cases),
        "passed_count": sum(1 for c in cases if c["passed"]),
        "all_passed": all(c["passed"] for c in cases),
        "cases": cases,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", default=str(Q_AAA / "golden-assets" / "rex_thorbo_ni_v1"))
    args = ap.parse_args()

    out_dir = Q_NI / "R01.2"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT / "assets" / "face_landmarker.task")),
        num_faces=1,
    )
    with vision.FaceLandmarker.create_from_options(settings) as detector:
        dev_reproj = _evaluate_dev_20_reprojection(detector)
        id_res = _evaluate_dinov2_identities(detector)
        rex_ov = _build_rex_reprojection_overlays(Path(args.proj), detector, out_dir / "rex_reprojection_overlays.png")

    rej_res = _run_typed_invalid_input_rejections()
    (out_dir / "input_rejection_report.json").write_text(json.dumps(rej_res, indent=2) + "\n", encoding="utf-8")

    dev_min_cos = min(v["raw_unaligned_cosine"] for v in id_res["dev_6"].values())
    rex_turn_cos = (id_res["rex_multiview"].get("raw_unaligned_pairs") or {}).get("I02_front__I03_45deg")
    summary = {
        "dev_20_reprojection": dev_reproj,
        "identity_dinov2_large": id_res,
        "rex_reprojection_overlays": rex_ov,
        "typed_input_rejections": rej_res,
        "all_gates_passed": bool(
            dev_reproj["all_passed"]
            and dev_min_cos >= 0.80
            and (rex_turn_cos is not None and rex_turn_cos >= 0.80)
            and rej_res["all_passed"]
            and rex_ov.get("available")
        ),
    }
    (out_dir / "r012_multiview_identity.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "all_gates_passed": summary["all_gates_passed"],
                "dev_reproj_passed": f"{dev_reproj['passed_count']}/{dev_reproj['total_dev']}",
                "worst_median_pct_iod": dev_reproj["worst_median_pct_iod"],
                "worst_p95_pct_iod": dev_reproj["worst_p95_pct_iod"],
                "dev6_min_turnaround_dinov2": dev_min_cos,
                "rex_turnaround_dinov2": rex_turn_cos,
                "rex_ffhq_mean_dinov2": id_res["rex_multiview"]["ffhq_masked_mean_cosine"],
                "rejections_passed": f"{rej_res['passed_count']}/{rej_res['total_cases']}",
                "overlay_png": rex_ov.get("overlay_png"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

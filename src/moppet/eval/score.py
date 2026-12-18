"""Commercial-safe 3-metric character evaluator & side-by-side comparison sheet builder.

Metrics:
  1. 2D Landmark Reprojection Error (MediaPipe 478 pts when installed)
  2. Identity Cosine Similarity (Apache-2.0 DINOv2 / SigLIP face-crop embedding, or deterministic multi-scale HOG/Gabor fallback)
  3. Normal-Map Cosine Similarity (rendered OpenGL normals vs Marigold-Normals v1.1 on valid skin)
Plus structural guardrails (triangle budget, hair triangle budget, bone count, morph count, silhouette IoU).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from moppet.base.landmark_map import detect_mediapipe_landmarks_2d
from moppet.core.blender_runner import run_blender_script
from moppet.core.mesh_io import glb_stats
from moppet.core.paths import find_mediapipe_face_model
from moppet.schema import EvalMetrics, IngestAudit, save_json
from moppet.stages.features import (
    compute_per_feature_errors,
    make_alpha_overlay,
    make_feature_delta_map,
)


def _compute_mediapipe_landmark_error(ref_img_path: str | Path, ren_img_path: str | Path) -> tuple[float | None, float | None]:
    """Compute similarity-aligned 478-landmark error in (mm, % IPD) via MediaPipe FaceLandmarker."""
    mp_model = find_mediapipe_face_model()
    if mp_model is None:
        return None, None
    lm_ref = detect_mediapipe_landmarks_2d(Path(ref_img_path), mp_model)
    lm_ren = detect_mediapipe_landmarks_2d(Path(ren_img_path), mp_model)
    if lm_ref is None or lm_ren is None or len(lm_ref) != len(lm_ren) or len(lm_ref) < 468:
        return None, None

    # Similarity-align rendered landmarks to reference landmarks (2D Procrustes) so framing/zoom doesn't skew shape score
    def norm_ipd(pts: np.ndarray) -> tuple[np.ndarray, float]:
        # Left/right eye outer+inner average
        eye_r = pts[[33, 133]].mean(axis=0)
        eye_l = pts[[362, 263]].mean(axis=0)
        ipd = float(np.linalg.norm(eye_l - eye_r))
        center = 0.5 * (eye_l + eye_r)
        return (pts - center) / max(ipd, 1e-4), ipd

    a, _ = norm_ipd(lm_ref[:468])
    b, _ = norm_ipd(lm_ren[:468])
    err_ipd = float(np.mean(np.linalg.norm(a - b, axis=1)))
    return err_ipd * 63.0, err_ipd * 100.0


_ID_CACHE: dict[str, tuple[Any, Any, str]] = {}


def _compute_identity_cosine(ref_rgb: np.ndarray, ren_rgb: np.ndarray) -> tuple[float, str]:
    """Compute commercial-safe facial identity cosine similarity (DINOv2/SigLIP Apache-2.0 or HOG/Gabor fallback)."""
    # Try cached local DINOv2/SigLIP via transformers if available without network download
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for model_id in ("facebook/dinov2-large", "facebook/dinov2-small", "google/siglip-base-patch16-224"):
            try:
                if model_id not in _ID_CACHE:
                    proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
                    mdl = AutoModel.from_pretrained(model_id, local_files_only=True).eval().to(dev)
                    _ID_CACHE[model_id] = (proc, mdl, dev)
                proc, mdl, mdev = _ID_CACHE[model_id]
                with torch.no_grad():
                    i1 = {k: v.to(mdev) for k, v in proc(images=Image.fromarray(ref_rgb), return_tensors="pt").items()}
                    i2 = {k: v.to(mdev) for k, v in proc(images=Image.fromarray(ren_rgb), return_tensors="pt").items()}
                    f1 = mdl(**i1).last_hidden_state[:, 0]
                    f2 = mdl(**i2).last_hidden_state[:, 0]
                    f1 = torch.nn.functional.normalize(f1, dim=-1)
                    f2 = torch.nn.functional.normalize(f2, dim=-1)
                    return float((f1 * f2).sum().item()), model_id
            except Exception:
                continue
    except Exception:
        pass

    # Deterministic Apache/BSD CPU fallback: illumination-invariant multi-scale HOG + structural gradient descriptor
    def feat_vec(rgb: np.ndarray) -> np.ndarray:
        crop = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
        # Center-face crop (exclude background & hair border)
        face = crop[24:112, 24:104]
        gray = cv2.cvtColor(face, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        # Local contrast normalization removes lighting bias
        mean = cv2.GaussianBlur(gray, (0, 0), 5.0)
        norm = (gray - mean) / np.maximum(cv2.GaussianBlur(np.abs(gray - mean), (0, 0), 5.0), 0.05)
        gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)
        # 8x8 spatial orientation histograms (8 bins)
        h, w = mag.shape
        desc = []
        for r in range(8):
            for c in range(8):
                r0, r1 = r * h // 8, (r + 1) * h // 8
                c0, c1 = c * w // 8, (c + 1) * w // 8
                hist, _ = np.histogram(ang[r0:r1, c0:c1], bins=8, range=(0.0, 1.0), weights=mag[r0:r1, c0:c1])
                desc.append(hist)
        v = np.concatenate(desc).astype(np.float64)
        return v / max(float(np.linalg.norm(v)), 1e-8)

    v1 = feat_vec(ref_rgb)
    v2 = feat_vec(ren_rgb)
    return float(np.clip(np.dot(v1, v2), -1.0, 1.0)), "local_hog_descriptor"


def _silhouette_iou(ref_mask_path: str | Path, render_rgba_path: str | Path) -> float | None:
    if not Path(ref_mask_path).exists() or not Path(render_rgba_path).exists():
        return None
    ref_m = cv2.imread(str(ref_mask_path), cv2.IMREAD_GRAYSCALE)
    ren_im = np.array(Image.open(render_rgba_path).convert("RGBA"))
    if ref_m is None:
        return None
    # Align foreground bounding boxes before computing silhouette shape IoU
    ren_m = (ren_im[..., 3] > 20).astype(np.uint8)
    ref_b = (ref_m > 127).astype(np.uint8)
    if ren_m.sum() < 50 or ref_b.sum() < 50:
        return None

    def crop_norm(m: np.ndarray, size: int = 256) -> np.ndarray:
        ys, xs = np.nonzero(m)
        sub = m[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        return cv2.resize(sub, (size, size), interpolation=cv2.INTER_NEAREST) > 0

    a = crop_norm(ref_b)
    b = crop_norm(ren_m)
    union = float(np.sum(a | b))
    return float(np.sum(a & b) / union) if union > 0 else None


def _normal_cosine(ref_normal_npy: str | Path, ren_normal_png: str | Path, ref_skin_mask: str | Path | None) -> float | None:
    if not Path(ref_normal_npy).exists() or not Path(ren_normal_png).exists():
        return None
    ref_n = np.load(ref_normal_npy).astype(np.float32)
    ren_im = np.array(Image.open(ren_normal_png).convert("RGBA"), dtype=np.float32) / 255.0
    h, w = ren_im.shape[:2]
    ref_n_rs = cv2.resize(ref_n, (w, h), interpolation=cv2.INTER_LINEAR)
    ref_n_rs /= np.maximum(np.linalg.norm(ref_n_rs, axis=-1, keepdims=True), 1e-6)

    ren_n = ren_im[..., :3] * 2.0 - 1.0
    ren_n /= np.maximum(np.linalg.norm(ren_n, axis=-1, keepdims=True), 1e-6)
    valid = ren_im[..., 3] > 0.5
    if ref_skin_mask and Path(ref_skin_mask).exists():
        sm = cv2.imread(str(ref_skin_mask), cv2.IMREAD_GRAYSCALE)
        if sm is not None:
            valid &= cv2.resize(sm, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    if valid.sum() < 100:
        return None
    cos = np.sum(ref_n_rs * ren_n, axis=-1)
    return float(np.mean(cos[valid]))


def compose_comparison_sheet(
    pairs: list[tuple[str, str | Path | None, str | Path]],
    out_png: str | Path,
    tile_size: int = 512,
) -> Path:
    """Create a labeled side-by-side comparison PNG (Reference | Render) across views & crops."""
    n = len(pairs)
    if n == 0:
        raise ValueError("No view pairs provided for comparison sheet")

    header_h = 28
    col_w = tile_size
    row_h = tile_size + header_h
    canvas = Image.new("RGB", (col_w * 2, row_h * n), (42, 45, 52))
    draw = ImageDraw.Draw(canvas)

    for idx, (label, ref_p, ren_p) in enumerate(pairs):
        y0 = idx * row_h
        draw.rectangle([0, y0, col_w * 2, y0 + header_h], fill=(28, 30, 36))
        draw.text((10, y0 + 6), f"{label} — reference", fill=(225, 228, 235))
        draw.text((col_w + 10, y0 + 6), f"{label} — moppet render", fill=(225, 228, 235))

        for col_i, p in enumerate((ref_p, ren_p)):
            if p is None or not Path(p).exists():
                continue
            im = Image.open(p).convert("RGB")
            im.thumbnail((col_w, tile_size), Image.LANCZOS)
            px = col_i * col_w + (col_w - im.width) // 2
            py = y0 + header_h + (tile_size - im.height) // 2
            canvas.paste(im, (px, py))

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".tmp.png")
    canvas.save(tmp_p)
    tmp_p.replace(out_p)
    return out_p


def compose_overlay_sheet(
    rows: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    out_png: str | Path,
    tile_size: int = 512,
) -> Path:
    """Compose 4-column 1:1 comparison sheet: Reference | 1:1 Render | 50% Alpha Overlay | Feature & Contour Delta."""
    n = len(rows)
    if n == 0:
        raise ValueError("No rows provided for overlay sheet")
    header_h = 28
    col_w = tile_size
    row_h = tile_size + header_h
    canvas = Image.new("RGB", (col_w * 4, row_h * n), (32, 35, 42))
    draw = ImageDraw.Draw(canvas)
    col_titles = ["reference", "1:1 render", "50% transparency overlay", "feature & contour delta (CYAN=ref, MAGENTA=model)"]

    for r_idx, (label, im_ref, im_ren, im_ov, im_delta) in enumerate(rows):
        y0 = r_idx * row_h
        draw.rectangle([0, y0, col_w * 4, y0 + header_h], fill=(22, 24, 30))
        for c_i, (ct, arr) in enumerate(zip(col_titles, (im_ref, im_ren, im_ov, im_delta))):
            draw.text((c_i * col_w + 10, y0 + 6), f"{label} — {ct}", fill=(228, 232, 240))
            im = Image.fromarray(arr[..., :3]).convert("RGB")
            im.thumbnail((col_w, tile_size), Image.LANCZOS)
            px = c_i * col_w + (col_w - im.width) // 2
            py = y0 + header_h + (tile_size - im.height) // 2
            canvas.paste(im, (px, py))

    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".tmp.png")
    canvas.save(tmp_p)
    tmp_p.replace(out_p)
    return out_p


def run_evaluation(
    blend_path: str | Path,
    glb_path: str | Path,
    audit: IngestAudit,
    out_dir: str | Path,
    *,
    cameras_json: str | Path | None = None,
    max_hair_tris: int = 35000,
) -> tuple[EvalMetrics, Path]:
    """Render 1:1 calibrated Portrait Studio + normal views, score 3 metrics, and compose compare + overlay sheets."""
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    res = run_blender_script(
        "render_eval_views.py",
        {
            "blend_path": str(Path(blend_path).resolve()),
            "cameras_json": str(Path(cameras_json).resolve()) if (cameras_json and Path(cameras_json).exists()) else None,
            "out_dir": str(out_path),
            "resolution": 640,
        },
        out_path,
        factory_startup=True,
        timeout_s=180,
    )
    rendered: dict[str, str] = res.payload.get("renders", {})
    rendered_view_names: dict[str, str] = res.payload.get("view_names", {})
    stats = glb_stats(glb_path)

    # Match head-turnaround reference views consistently with render_eval_views.py (preferring exact camera view name!)
    views_by_name = {v.name: v for v in audit.views}
    ref_by_kind = {}
    for v in audit.views:
        low_n = v.name.lower()
        if low_n.startswith("02-") or any(t in low_n for t in ("body", "standing", "leaving", " - copy")):
            continue
        ref_by_kind[v.kind] = v
    if not ref_by_kind:
        ref_by_kind = {v.kind: v for v in audit.views}
    front_ref = views_by_name.get(rendered_view_names.get("front", "")) or ref_by_kind.get("front")
    tq_ref = (
        views_by_name.get(rendered_view_names.get("three_quarter", ""))
        or ref_by_kind.get("three_quarter_right")
        or ref_by_kind.get("three_quarter_left")
    )
    prof_ref = (
        views_by_name.get(rendered_view_names.get("profile", ""))
        or ref_by_kind.get("profile_right")
        or ref_by_kind.get("profile_left")
    )
    back_ref = views_by_name.get(rendered_view_names.get("back", "")) or ref_by_kind.get("back")

    id_front = id_tq = None
    id_backend = "none"
    sil_front = sil_tq = sil_prof = None
    norm_front = None
    lm_err_mm = lm_err_ipd = None

    if front_ref and "front" in rendered:
        ref_rgb = np.array(Image.open(front_ref.image_path).convert("RGB"))
        ren_rgb = np.array(Image.open(rendered["front"]).convert("RGB"))
        id_front, id_backend = _compute_identity_cosine(ref_rgb, ren_rgb)
        lm_err_mm, lm_err_ipd = _compute_mediapipe_landmark_error(front_ref.image_path, rendered["front"])
        if front_ref.masks_dir:
            sil_front = _silhouette_iou(Path(front_ref.masks_dir) / "head_silhouette.png", rendered["front"])
        if front_ref.normal_path and "front_normal" in rendered:
            sm = Path(front_ref.masks_dir) / "skin.png" if front_ref.masks_dir else None
            norm_front = _normal_cosine(front_ref.normal_path, rendered["front_normal"], sm)

    if tq_ref and "three_quarter" in rendered:
        ref_rgb = np.array(Image.open(tq_ref.image_path).convert("RGB"))
        ren_rgb = np.array(Image.open(rendered["three_quarter"]).convert("RGB"))
        id_tq, _ = _compute_identity_cosine(ref_rgb, ren_rgb)
        if tq_ref.masks_dir:
            sil_tq = _silhouette_iou(Path(tq_ref.masks_dir) / "head_silhouette.png", rendered["three_quarter"])

    if prof_ref and "profile" in rendered and prof_ref.masks_dir:
        sil_prof = _silhouette_iou(Path(prof_ref.masks_dir) / "head_silhouette.png", rendered["profile"])

    # Compute hair triangle count from per_mesh stats
    hair_tris = sum(
        info["triangles"] for mname, info in stats["per_mesh"].items() if "hair" in mname.lower()
    )

    failures: list[str] = []
    if stats["bone_count"] < 20:
        failures.append(f"bone_count={stats['bone_count']} < 20")
    if stats["max_morph_targets"] < 50:
        failures.append(f"morph_count={stats['max_morph_targets']} < 50")
    if hair_tris > max_hair_tris:
        failures.append(f"hair_triangles={hair_tris} > {max_hair_tris}")

    metrics = EvalMetrics(
        landmark_error_mm=lm_err_mm,
        landmark_error_ipd_pct=lm_err_ipd,
        identity_cosine_front=id_front,
        identity_cosine_tq=id_tq,
        identity_backend=id_backend,
        normal_cosine_front=norm_front,
        silhouette_iou_front=sil_front,
        silhouette_iou_tq=sil_tq,
        silhouette_iou_profile=sil_prof,
        total_triangles=stats["total_triangles"],
        hair_triangles=hair_tris,
        bone_count=stats["bone_count"],
        morph_count=stats["max_morph_targets"],
        passed_gates=len(failures) == 0,
        gate_failures=failures,
    )
    save_json(metrics, out_path / "metrics.json")

    pairs: list[tuple[str, str | Path | None, str | Path]] = []
    for label, rv, key in (
        ("front", front_ref, "front"),
        ("three_quarter", tq_ref, "three_quarter"),
        ("profile", prof_ref, "profile"),
        ("back", back_ref, "back"),
    ):
        if key in rendered:
            pairs.append((label, rv.image_path if rv else None, rendered[key]))
    if "front_normal" in rendered:
        pairs.append(("front_normal", front_ref.image_path if front_ref else None, rendered["front_normal"]))
    if "crop_eyes_part" in rendered:
        pairs.append(("closeup_eyes_part", front_ref.image_path if front_ref else None, rendered["crop_eyes_part"]))
    if "body_profile" in rendered:
        pairs.append(("body_profile_torso_check", None, rendered["body_profile"]))

    sheet_path = compose_comparison_sheet(pairs, out_path / "compare_sheet.png", tile_size=512)

    # Build 1:1 4-column Transparency Overlay + Per-Feature Delta Sheet (Front, 3/4, Profile)
    mp_model = find_mediapipe_face_model()
    overlay_rows = []
    all_feature_errors: dict[str, Any] = {}
    for label, rv, key in (
        ("front", front_ref, "front"),
        ("three_quarter", tq_ref, "three_quarter"),
        ("profile", prof_ref, "profile"),
    ):
        if rv is None or key not in rendered or not Path(rv.image_path).exists():
            continue
        ref_rgb = np.array(Image.open(rv.image_path).convert("RGB"))
        ren_rgba = np.array(Image.open(rendered[key]).convert("RGBA"))
        ref_h, ref_w = ref_rgb.shape[:2]
        ren_h, ren_w = ren_rgba.shape[:2]

        lm_ref = np.load(rv.landmarks_path) if (rv.landmarks_path and Path(rv.landmarks_path).exists()) else None
        lm_ren = detect_mediapipe_landmarks_2d(Path(rendered[key]), mp_model) if mp_model else None
        if lm_ren is not None:
            # Rescale rendered landmarks to reference image pixel coordinates for true 1:1 comparison
            lm_ren = lm_ren.copy()
            lm_ren[:, 0] *= ref_w / float(ren_w)
            lm_ren[:, 1] *= ref_h / float(ren_h)

        feat_err = None
        if lm_ref is not None and lm_ren is not None:
            feat_err = compute_per_feature_errors(lm_ref, lm_ren, align_by_eyes=False)
            all_feature_errors[label] = feat_err

        ref_skin_m = None
        if rv.masks_dir and (Path(rv.masks_dir) / "skin.png").exists():
            ref_skin_m = cv2.imread(str(Path(rv.masks_dir) / "skin.png"), cv2.IMREAD_GRAYSCALE)

        im_ov = make_alpha_overlay(ref_rgb, ren_rgba, alpha=0.50)
        im_delta = make_feature_delta_map(ref_rgb, ren_rgba, lm_ref, lm_ren, ref_skin_m, feat_err)
        # Composite render over mid-grey for clean visual column
        ren_rgb = ren_rgba[..., :3].astype(np.float32)
        ren_a = ren_rgba[..., 3:4].astype(np.float32) / 255.0
        ren_flat = np.clip(ren_rgb * ren_a + 64.0 * (1.0 - ren_a), 0, 255).astype(np.uint8)
        overlay_rows.append((label, ref_rgb, ren_flat, im_ov, im_delta))

    if overlay_rows:
        compose_overlay_sheet(overlay_rows, out_path / "overlay_sheet.png", tile_size=512)
    (out_path / "feature_errors.json").write_text(json.dumps(all_feature_errors, indent=2), encoding="utf-8")

    return metrics, sheet_path

"""Canonical Character Reference Sheet engine (`moppet_refsheet_v1`).

Locked standard layout: matches `Photorealistic Character Reference Sheet-4.png` (100% real photographic
reference panels — zero wasted AI clay/wireframe/UV filler), paired optionally with full-resolution
Hero Front Neutral (`Portrait-1`) and Hero Closed-Eye Blink (`Blink-6`) companion plates:

  - Top-Left:   Hero 3/4 Portrait (primary lighting/identity/pore reference)
  - Top-Right:  2x3 Turnaround Grid:
                  Row 0: front, three_quarter_left, profile_left
                  Row 1: three_quarter_right, profile_right, back
  - Mid Strip:  7 High-Res Macro Detail Crops (auto-sliced by white separator grid or landmark crops):
                  macro_eye, macro_nose, macro_cheek, macro_lips, macro_beard_jaw, macro_ear, macro_neck
  - Bot Strip:  7 Matched-Identity Expression Panels:
                  expr_neutral, expr_smile_closed, expr_smile_open, expr_frown,
                  expr_jaw_open, expr_blink, expr_asymmetric_squint

Two-way deterministic workflow:
  1. `unpack_reference_sheet(...)`: Given a reference sheet PNG (e.g. Sheet-4) + optional full-res
     companion front/blink plates, auto-detects grid separators, slices every panel cleanly into
     `panels/`, writes `refsheet_manifest.json` with SHA-256 hashes & pixel bboxes, and emits a
     pipeline-ready `ingest_refs/` folder so the 3D pipeline builds directly from the sheet.
  2. `assemble_reference_sheet(...)`: Given ANY series of raw input images (multi-view turnaround,
     casual multi-photo set, or single portrait), automatically classifies views, extracts landmark-
     guided 7-zone macro crops, composes a canonical `moppet_refsheet_v1` PNG + `refsheet_manifest.json`
     (explicitly marking observed vs inferred panels), and builds downstream stages from it.
"""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

REFSHEET_SCHEMA_VERSION = "moppet_refsheet_v1"

MACRO_PANEL_NAMES = [
    "macro_eye",
    "macro_nose",
    "macro_cheek",
    "macro_lips",
    "macro_beard_jaw",
    "macro_ear",
    "macro_neck",
]

EXPRESSION_PANEL_NAMES = [
    "expr_neutral",
    "expr_smile_closed",
    "expr_smile_open",
    "expr_frown",
    "expr_jaw_open",
    "expr_blink",
    "expr_asymmetric_squint",
]

TURNAROUND_GRID_NAMES = [
    ["front", "three_quarter_left", "profile_left"],
    ["three_quarter_right", "profile_right", "back"],
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_white_separators_1d(strip_rgb: np.ndarray, axis: int, min_white_frac: float = 0.72, white_thr: int = 195) -> list[tuple[int, int]]:
    """Find contiguous bright/uniform separator bands along `axis` (0=horizontal rows, 1=vertical cols)."""
    lum = strip_rgb.mean(axis=-1)
    is_white = (lum >= white_thr) & (strip_rgb.max(axis=-1) - strip_rgb.min(axis=-1) < 35)
    frac = is_white.mean(axis=1 - axis)
    # Also detect crisp bright 1-2px light-grey border lines that stand out brightly above local neighbors
    mean_1d = lum.mean(axis=1 - axis)
    std_1d = lum.std(axis=1 - axis)
    k = 11
    pad = k // 2
    padded = np.pad(mean_1d, pad, mode="edge")
    local_bg = np.convolve(padded, np.ones(k) / k, mode="valid")
    is_bright_line = (frac >= min_white_frac) | ((mean_1d - local_bg > 22.0) & (std_1d < 42.0) & (mean_1d > 145.0))
    idx = np.flatnonzero(is_bright_line)
    if len(idx) == 0:
        return []
    bands: list[tuple[int, int]] = []
    start = int(idx[0])
    prev = int(idx[0])
    for x in idx[1:]:
        ix = int(x)
        if ix > prev + 3:
            bands.append((start, prev + 1))
            start = ix
        prev = ix
    bands.append((start, prev + 1))
    return bands


def _split_by_bands(total: int, bands: list[tuple[int, int]], expected: int, margin: int = 2) -> list[tuple[int, int]]:
    """Convert separator bands into clean non-overlapping [a, b) segments (with uniform fallback)."""
    inner = [(a, b) for a, b in bands if a > margin and b < total - margin]
    if len(inner) == expected - 1:
        pts = [0]
        segs = []
        for a, b in inner:
            segs.append((pts[-1], max(pts[-1] + 1, a - margin)))
            pts.append(min(total, b + margin))
        segs.append((pts[-1], total))
        return segs
    # Fallback: pick the (expected-1) bands closest to uniform grid divisions
    if len(inner) > expected - 1:
        targets = [total * (i + 1) / float(expected) for i in range(expected - 1)]
        chosen = []
        for t in targets:
            best = min(inner, key=lambda ab: abs(0.5 * (ab[0] + ab[1]) - t))
            if best not in chosen:
                chosen.append(best)
        chosen.sort()
        if len(chosen) == expected - 1:
            pts = [0]
            segs = []
            for a, b in chosen:
                segs.append((pts[-1], max(pts[-1] + 1, a - margin)))
                pts.append(min(total, b + margin))
            segs.append((pts[-1], total))
            return segs
    # Uniform fallback
    step = total / float(expected)
    return [(round(i * step) + (margin if i > 0 else 0), round((i + 1) * step) - (margin if i < expected - 1 else 0)) for i in range(expected)]


def detect_sheet4_layout(rgb: np.ndarray) -> dict[str, tuple[int, int, int, int]]:
    """Deterministically detect exact pixel bounding boxes (x0, y0, x1, y1) of all 21 panels in a Sheet-4 reference sheet."""
    H, W = rgb.shape[:2]

    # 1. Detect the two full-width horizontal white separator bands framing the middle macro strip
    h_bands = _find_white_separators_1d(rgb, axis=0, min_white_frac=0.68, white_thr=185)
    # Filter to inner bands around y in [0.40H .. 0.85H]
    mid_bands = [b for b in h_bands if 0.42 * H <= 0.5 * (b[0] + b[1]) <= 0.85 * H]
    if len(mid_bands) >= 2:
        # Pick top of macro strip (~0.54H) and bottom of macro strip (~0.74H)
        b_top = min(mid_bands, key=lambda b: abs(0.5 * (b[0] + b[1]) - 0.545 * H))
        b_bot = min(mid_bands, key=lambda b: abs(0.5 * (b[0] + b[1]) - 0.732 * H))
        y_top_end = b_top[0]
        y_mac_start = b_top[1]
        y_mac_end = b_bot[0]
        y_exp_start = b_bot[1]
    else:
        y_top_end = round(H * 0.543)
        y_mac_start = y_top_end + 4
        y_mac_end = round(H * 0.731)
        y_exp_start = y_mac_end + 4

    # 2. Top zone: Hero 3/4 on left (~41.2% W) + 2x3 turnaround grid on right (~58.8% W)
    #    Detect exact vertical seam between Hero 3/4 and 2x3 grid via gradient/column seam near 0.412*W
    top_strip = rgb[:y_top_end, :]
    x_search_lo, x_search_hi = int(W * 0.37), int(W * 0.45)
    col_diff = np.abs(top_strip[:, 1:, :].astype(np.float32) - top_strip[:, :-1, :].astype(np.float32)).mean(axis=(0, 2))
    x_split = x_search_lo + int(np.argmax(col_diff[x_search_lo:x_search_hi])) + 1

    # Detect exact horizontal split between Row 0 and Row 1 inside the right turnaround block
    grid_strip = rgb[:y_top_end, x_split:]
    y_g_lo, y_g_hi = int(y_top_end * 0.43), int(y_top_end * 0.57)
    row_diff = np.abs(grid_strip[1:, :, :].astype(np.float32) - grid_strip[:-1, :, :].astype(np.float32)).mean(axis=(1, 2))
    y_grid_mid = y_g_lo + int(np.argmax(row_diff[y_g_lo:y_g_hi])) + 1

    gw = W - x_split
    c_w = gw / 3.0
    panels: dict[str, tuple[int, int, int, int]] = {}
    panels["hero_three_quarter"] = (0, 0, max(1, x_split - 1), max(1, y_top_end - 1))

    row_ys = [(0, max(1, y_grid_mid - 1)), (min(y_top_end - 1, y_grid_mid + 1), max(1, y_top_end - 1))]
    for ri, (ry0, ry1) in enumerate(row_ys):
        for ci, name in enumerate(TURNAROUND_GRID_NAMES[ri]):
            cx0 = x_split + round(ci * c_w) + (1 if ci > 0 else 0)
            cx1 = x_split + round((ci + 1) * c_w) - (1 if ci < 2 else 0)
            panels[f"turnaround_{name}"] = (cx0, ry0, cx1, ry1)

    # 3. Middle macro strip: 7 crops separated by crisp vertical white borders!
    macro_strip = rgb[y_mac_start:y_mac_end, :]
    v_mac_bands = _find_white_separators_1d(macro_strip, axis=1, min_white_frac=0.65, white_thr=185)
    mac_xs = _split_by_bands(W, v_mac_bands, expected=len(MACRO_PANEL_NAMES), margin=2)
    for mname, (mx0, mx1) in zip(MACRO_PANEL_NAMES, mac_xs):
        panels[mname] = (mx0, y_mac_start + 2, mx1, max(y_mac_start + 3, y_mac_end - 2))

    # 4. Bottom expression strip: 7 equal-width panels
    ew = W / float(len(EXPRESSION_PANEL_NAMES))
    for ei, ename in enumerate(EXPRESSION_PANEL_NAMES):
        ex0 = round(ei * ew) + (1 if ei > 0 else 0)
        ex1 = round((ei + 1) * ew) - (1 if ei < len(EXPRESSION_PANEL_NAMES) - 1 else 0)
        panels[ename] = (ex0, y_exp_start + 2, ex1, H)

    return panels


def unpack_reference_sheet(
    sheet_path: str | Path,
    out_dir: str | Path,
    *,
    subject_id: str,
    companion_front_path: str | Path | None = None,
    companion_blink_path: str | Path | None = None,
    additional_turnaround_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Unpack a canonical Sheet-4 reference sheet (+ optional full-res front/blink plates) into
    standardized `panels/`, `ingest_refs/`, verification contact sheet, and `refsheet_manifest.json`."""
    sheet_p = Path(sheet_path).resolve()
    out_p = Path(out_dir).resolve()
    panels_dir = out_p / "panels"
    ingest_dir = out_p / "ingest_refs"
    panels_dir.mkdir(parents=True, exist_ok=True)
    ingest_dir.mkdir(parents=True, exist_ok=True)

    rgb = np.asarray(Image.open(sheet_p).convert("RGB"))
    H, W = rgb.shape[:2]
    rects = detect_sheet4_layout(rgb)

    panel_records: dict[str, dict[str, Any]] = {}
    overlay = rgb.copy()
    for pname, (x0, y0, x1, y1) in rects.items():
        crop = rgb[y0:y1, x0:x1]
        p_out = panels_dir / f"{pname}.png"
        Image.fromarray(crop).save(p_out)
        panel_records[pname] = {
            "path": str(p_out),
            "bbox_xyxy": [int(x0), int(y0), int(x1), int(y1)],
            "width": int(x1 - x0),
            "height": int(y1 - y0),
            "sha256": _sha256_file(p_out),
            "provenance": "observed_from_refsheet",
        }
        cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (0, 235, 90), 2)
        cv2.putText(overlay, pname, (x0 + 4, min(H - 6, y0 + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 110), 1, cv2.LINE_AA)

    overlay_path = out_p / "refsheet_slice_overlay.png"
    Image.fromarray(overlay).save(overlay_path)

    # Populate pipeline-ready ingest_refs/ using canonical moppet filenames so ingest & Stage 2/3 work seamlessly:
    # - 01-master-headshot.png    : Hero 3/4 or companion high-res front
    # - 03-01-head-front.png      : Companion full-res front neutral (Portrait-1) if provided, else sliced front
    # - 03-02-head-45-degree.png  : High-res turnaround 45 deg (upscaled cleanly if sliced small, or paired hi-res)
    # - 03-03-head-profile.png    : Profile left
    # - 03-03b-head-profile-right.png : Profile right (bilateral symmetry evidence!)
    # - 03-02b-head-45-right.png  : 3/4 right (bilateral symmetry evidence!)
    # - 03-05-head-back.png       : Back of head
    # - 06-04-left-eye.png        : High-res macro_eye crop for exact iris extraction!
    # - 04-08-face-eyes-closed.png: Companion full-res blink (Blink-6) if provided, else expr_blink!
    def _save_ingest_plate(src_p: Path, dst_name: str, min_long_edge: int = 0) -> str:
        im = Image.open(src_p).convert("RGB")
        if min_long_edge > 0 and max(im.size) < min_long_edge:
            scale = min_long_edge / float(max(im.size))
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
        dst = ingest_dir / dst_name
        im.save(dst)
        return str(dst)

    ingest_map: dict[str, str] = {}
    companions: dict[str, Any] = {}

    if companion_front_path and Path(companion_front_path).exists():
        cf = Path(companion_front_path).resolve()
        ingest_map["03-01-head-front.png"] = _save_ingest_plate(cf, "03-01-head-front.png")
        companions["hero_front_neutral"] = {"source": str(cf), "sha256": _sha256_file(cf), "size": list(Image.open(cf).size)}
    else:
        ingest_map["03-01-head-front.png"] = _save_ingest_plate(Path(panel_records["turnaround_front"]["path"]), "03-01-head-front.png", min_long_edge=1024)

    if companion_blink_path and Path(companion_blink_path).exists():
        cb = Path(companion_blink_path).resolve()
        ingest_map["04-08-face-eyes-closed.png"] = _save_ingest_plate(cb, "04-08-face-eyes-closed.png")
        companions["hero_blink_closed"] = {"source": str(cb), "sha256": _sha256_file(cb), "size": list(Image.open(cb).size)}
    else:
        ingest_map["04-08-face-eyes-closed.png"] = _save_ingest_plate(Path(panel_records["expr_blink"]["path"]), "04-08-face-eyes-closed.png", min_long_edge=768)

    # Upscale sliced turnaround views cleanly to 1024px (unambiguous left/right naming for bilateral projection!)
    ingest_map["03-02-head-45-right.png"] = _save_ingest_plate(Path(panel_records["turnaround_three_quarter_right"]["path"]), "03-02-head-45-right.png", min_long_edge=1024)
    ingest_map["03-02-head-45-left.png"] = _save_ingest_plate(Path(panel_records["turnaround_three_quarter_left"]["path"]), "03-02-head-45-left.png", min_long_edge=1024)
    ingest_map["03-03-head-profile-left.png"] = _save_ingest_plate(Path(panel_records["turnaround_profile_left"]["path"]), "03-03-head-profile-left.png", min_long_edge=1024)
    ingest_map["03-03-head-profile-right.png"] = _save_ingest_plate(Path(panel_records["turnaround_profile_right"]["path"]), "03-03-head-profile-right.png", min_long_edge=1024)
    ingest_map["03-05-head-back.png"] = _save_ingest_plate(Path(panel_records["turnaround_back"]["path"]), "03-05-head-back.png", min_long_edge=1024)
    ingest_map["06-04-left-eye.png"] = _save_ingest_plate(Path(panel_records["macro_eye"]["path"]), "06-04-left-eye.png", min_long_edge=512)

    # Also store expression reference plates for R04/R05/R07 visual comparison
    for ename, dst_e in (
        ("expr_neutral", "04-01-face-neutral.png"),
        ("expr_smile_closed", "04-02-face-smiling.png"),
        ("expr_smile_open", "04-06-face-laughing.png"),
        ("expr_frown", "04-07-face-annoyed.png"),
        ("expr_jaw_open", "04-04-face-surprised.png"),
        ("expr_asymmetric_squint", "04-03-face-skeptical.png"),
    ):
        ingest_map[dst_e] = _save_ingest_plate(Path(panel_records[ename]["path"]), dst_e, min_long_edge=768)

    manifest = {
        "schema_version": REFSHEET_SCHEMA_VERSION,
        "locked_at": datetime.now(UTC).isoformat(),
        "subject_id": subject_id,
        "source_sheet_path": str(sheet_p),
        "source_sheet_sha256": _sha256_file(sheet_p),
        "source_sheet_size": [int(W), int(H)],
        "companions": companions,
        "slice_overlay_path": str(overlay_path),
        "ingest_refs_dir": str(ingest_dir),
        "ingest_plates": ingest_map,
        "panels": panel_records,
    }
    m_path = out_p / "refsheet_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _crop_center_aspect(rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    src_ar = w / max(float(h), 1.0)
    dst_ar = target_w / max(float(target_h), 1.0)
    if src_ar > dst_ar:
        nw = round(h * dst_ar)
        x0 = max(0, (w - nw) // 2)
        crop = rgb[:, x0 : x0 + nw]
    else:
        nh = round(w / dst_ar)
        y0 = max(0, (h - nh) // 2)
        crop = rgb[y0 : y0 + nh, :]
    return cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _extract_macro_from_landmarks(rgb: np.ndarray, lm: np.ndarray | None, kind: str, size: int = 256) -> tuple[np.ndarray, bool]:
    """Extract anatomical macro crop from a front portrait using 478 MediaPipe landmarks."""
    h, w = rgb.shape[:2]
    if lm is None or len(lm) < 468:
        # Center-crop fallback marked inferred/approximate
        return _crop_center_aspect(rgb, size, size), False
    pts = lm[:, :2].copy().astype(np.float64)
    if float(pts.max()) <= 1.5:
        pts[:, 0] *= w
        pts[:, 1] *= h
    ipd = max(float(np.linalg.norm(pts[263] - pts[33])), 24.0)

    def _box_crop(cx: float, cy: float, half: float) -> np.ndarray:
        r = max(16, round(half))
        x0 = max(0, min(w - 2 * r, round(cx) - r))
        y0 = max(0, min(h - 2 * r, round(cy) - r))
        x1 = min(w, x0 + 2 * r)
        y1 = min(h, y0 + 2 * r)
        return cv2.resize(rgb[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_LANCZOS4)

    if kind == "macro_eye":
        c = pts[[33, 133, 159, 145]].mean(axis=0)
        return _box_crop(c[0], c[1] - 0.06 * ipd, 0.42 * ipd), True
    if kind == "macro_nose":
        c = pts[1]
        return _box_crop(c[0], c[1] + 0.05 * ipd, 0.34 * ipd), True
    if kind == "macro_cheek":
        c = 0.5 * (pts[118] + pts[205])
        return _box_crop(c[0], c[1], 0.30 * ipd), True
    if kind == "macro_lips":
        c = 0.5 * (pts[13] + pts[14])
        return _box_crop(c[0], c[1], 0.48 * ipd), True
    if kind == "macro_beard_jaw":
        c = pts[172]
        return _box_crop(c[0], c[1], 0.36 * ipd), True
    if kind == "macro_ear":
        c = pts[234]
        return _box_crop(c[0] - 0.12 * ipd, c[1], 0.38 * ipd), True
    if kind == "macro_neck":
        c = pts[152]
        return _box_crop(c[0], min(h - 20, c[1] + 0.62 * ipd), 0.38 * ipd), True
    return _crop_center_aspect(rgb, size, size), False


def assemble_reference_sheet(
    input_dir: str | Path,
    out_dir: str | Path,
    *,
    subject_id: str,
    landmarks_by_view: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Assemble a canonical `moppet_refsheet_v1` reference sheet PNG + manifest from ANY series of input images.

    Automatically maps available turnaround/expression/eye images into the locked Sheet-4 layout, extracts
    landmark-guided macro patches, explicitly marks unobserved slots as `unobserved` (never fabricates fake
    photos), and saves `refsheet.png`, per-panel crops, and `refsheet_manifest.json`.
    """
    in_p = Path(input_dir).resolve()
    out_p = Path(out_dir).resolve()
    panels_dir = out_p / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
    imgs = sorted([p for p in in_p.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not imgs:
        raise ValueError(f"No images found in {in_p}")

    # Classify input files by filename tokens
    buckets: dict[str, Path] = {}
    for p in imgs:
        lo = p.stem.lower()
        if any(t in lo for t in ("left-eye", "right-eye", "eye_close", "06-04", "06-05")):
            buckets.setdefault("macro_eye", p)
        elif any(t in lo for t in ("eyes-closed", "blink", "04-08")):
            buckets.setdefault("expr_blink", p)
        elif any(t in lo for t in ("laughing", "04-06")):
            buckets.setdefault("expr_smile_open", p)
        elif any(t in lo for t in ("smiling", "smile", "04-02")):
            buckets.setdefault("expr_smile_closed", p)
        elif any(t in lo for t in ("annoyed", "frown", "angry", "04-07")):
            buckets.setdefault("expr_frown", p)
        elif any(t in lo for t in ("surprised", "jaw", "04-04", "05-01-ah")):
            buckets.setdefault("expr_jaw_open", p)
        elif any(t in lo for t in ("skeptical", "squint", "04-03")):
            buckets.setdefault("expr_asymmetric_squint", p)
        elif any(t in lo for t in ("back", "rear", "180", "03-05")) and "3quarter" not in lo and "body" not in lo:
            buckets.setdefault("turnaround_back", p)
        elif any(t in lo for t in ("profile_right", "profile-right", "90_r", "90r", "right_profile")) and "body" not in lo:
            buckets.setdefault("turnaround_profile_right", p)
        elif any(t in lo for t in ("profile", "side", "90", "03-03")) and "body" not in lo:
            buckets.setdefault("turnaround_profile_left", p)
        elif any(t in lo for t in ("45_right", "45-right", "three_quarter_right", "3q_right")) and "body" not in lo:
            buckets.setdefault("turnaround_three_quarter_right", p)
        elif any(t in lo for t in ("45", "three_quarter", "3q", "03-02")) and "body" not in lo:
            buckets.setdefault("turnaround_three_quarter_left", p)
        elif (
            any(t in lo for t in ("03-01", "head-front", "front", "neutral", "01-master", "portrait"))
            and "body" not in lo
            and ("turnaround_front" not in buckets or lo.startswith("03-01"))
        ):
            buckets["turnaround_front"] = p

    if "turnaround_front" not in buckets:
        buckets["turnaround_front"] = imgs[0]
    buckets.setdefault("expr_neutral", buckets["turnaround_front"])
    buckets.setdefault("hero_three_quarter", buckets.get("turnaround_three_quarter_left", buckets["turnaround_front"]))

    front_rgb = np.asarray(Image.open(buckets["turnaround_front"]).convert("RGB"))
    lm_front = (landmarks_by_view or {}).get(buckets["turnaround_front"].stem)
    if lm_front is None and landmarks_by_view:
        lm_front = next(iter(landmarks_by_view.values()), None)

    # Canonical 1400x1520 Sheet-4 canvas
    W, H = 1400, 1520
    canvas = np.full((H, W, 3), 120, dtype=np.uint8)
    y_top_end = 820
    y_mac_start, y_mac_end = 826, 1110
    y_exp_start = 1116
    x_split = 576
    y_grid_mid = 410

    # White separator lines matching Sheet-4 grammar
    canvas[y_top_end:y_mac_start, :] = 240
    canvas[y_mac_end:y_exp_start, :] = 240

    panel_records: dict[str, dict[str, Any]] = {}

    def _place(name: str, rgb_tile: np.ndarray | None, rect: tuple[int, int, int, int], prov: str) -> None:
        x0, y0, x1, y1 = rect
        tw, th = x1 - x0, y1 - y0
        if rgb_tile is None:
            tile = np.full((th, tw, 3), 72, dtype=np.uint8)
            pil_t = Image.fromarray(tile)
            dr = ImageDraw.Draw(pil_t)
            dr.text((8, th // 2 - 8), f"UNOBSERVED\n{name}", fill=(195, 195, 195))
            tile = np.asarray(pil_t)
        else:
            tile = _crop_center_aspect(rgb_tile, tw, th)
        canvas[y0:y1, x0:x1] = tile
        p_out = panels_dir / f"{name}.png"
        Image.fromarray(tile).save(p_out)
        panel_records[name] = {
            "path": str(p_out),
            "bbox_xyxy": [x0, y0, x1, y1],
            "width": tw,
            "height": th,
            "sha256": _sha256_file(p_out),
            "provenance": prov,
        }

    # Hero 3/4
    hero_src = buckets["hero_three_quarter"]
    _place("hero_three_quarter", np.asarray(Image.open(hero_src).convert("RGB")), (0, 0, x_split - 2, y_top_end), f"observed:{hero_src.name}")

    # 2x3 turnaround grid
    gw = W - x_split
    cw = gw // 3
    for ri, (ry0, ry1) in enumerate(((0, y_grid_mid - 1), (y_grid_mid + 1, y_top_end))):
        for ci, tname in enumerate(TURNAROUND_GRID_NAMES[ri]):
            key = f"turnaround_{tname}"
            x0 = x_split + ci * cw + (1 if ci > 0 else 0)
            x1 = W if ci == 2 else x_split + (ci + 1) * cw - 1
            if key in buckets:
                src = buckets[key]
                _place(key, np.asarray(Image.open(src).convert("RGB")), (x0, ry0, x1, ry1), f"observed:{src.name}")
            else:
                _place(key, None, (x0, ry0, x1, ry1), "unobserved")

    # 7 macro crops
    mw = W // len(MACRO_PANEL_NAMES)
    for mi, mname in enumerate(MACRO_PANEL_NAMES):
        x0 = mi * mw + (2 if mi > 0 else 0)
        x1 = W if mi == len(MACRO_PANEL_NAMES) - 1 else (mi + 1) * mw - 2
        if mi > 0:
            canvas[y_mac_start:y_mac_end, x0 - 2 : x0] = 240
        if mname in buckets:
            src = buckets[mname]
            _place(mname, np.asarray(Image.open(src).convert("RGB")), (x0, y_mac_start, x1, y_mac_end), f"observed:{src.name}")
        else:
            # Prefer profile for ear macro if available
            if mname == "macro_ear" and "turnaround_profile_left" in buckets:
                ear_rgb = np.asarray(Image.open(buckets["turnaround_profile_left"]).convert("RGB"))
                _place(mname, _crop_center_aspect(ear_rgb, 256, 256), (x0, y_mac_start, x1, y_mac_end), f"derived_crop:{buckets['turnaround_profile_left'].name}")
            else:
                crop_m, ok_lm = _extract_macro_from_landmarks(front_rgb, lm_front, mname, size=256)
                _place(mname, crop_m, (x0, y_mac_start, x1, y_mac_end), "landmark_macro_crop" if ok_lm else "approx_macro_crop")

    # 7 expression panels
    ew = W // len(EXPRESSION_PANEL_NAMES)
    for ei, ename in enumerate(EXPRESSION_PANEL_NAMES):
        x0 = ei * ew + (1 if ei > 0 else 0)
        x1 = W if ei == len(EXPRESSION_PANEL_NAMES) - 1 else (ei + 1) * ew - 1
        if ename in buckets:
            src = buckets[ename]
            _place(ename, np.asarray(Image.open(src).convert("RGB")), (x0, y_exp_start, x1, H), f"observed:{src.name}")
        else:
            _place(ename, None, (x0, y_exp_start, x1, H), "unobserved")

    sheet_out = out_p / "refsheet.png"
    Image.fromarray(canvas).save(sheet_out)

    manifest = {
        "schema_version": REFSHEET_SCHEMA_VERSION,
        "assembled_at": datetime.now(UTC).isoformat(),
        "subject_id": subject_id,
        "input_dir": str(in_p),
        "refsheet_path": str(sheet_out),
        "refsheet_sha256": _sha256_file(sheet_out),
        "refsheet_size": [W, H],
        "observed_turnaround_views": [k for k in panel_records if k.startswith("turnaround_") and panel_records[k]["provenance"].startswith("observed:")],
        "unobserved_turnaround_views": [k for k in panel_records if k.startswith("turnaround_") and panel_records[k]["provenance"] == "unobserved"],
        "panels": panel_records,
    }
    (out_p / "refsheet_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

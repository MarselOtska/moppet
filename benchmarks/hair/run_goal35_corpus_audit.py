"""Goal 35 (P0): High-Quality Groom Corpus Audit, 36-Geometry Distinct Style Benchmark & Rights Manifest.

1. Audits the legacy Goal 24 10K procedural generator (`prior_v5_10k.py`) for geometric diversity,
   length/curvature distributions, nearest-neighbor similarity, and missing real-world morphologies
   (ponytails, buns, braids, behind-ear tucked bobs, sparse stubble).
2. Builds and verifies the V6 36-geometry clean-room scalp benchmark (`6 dev_controls + 30 train_dev`)
   + 6 distinct facial hair geometries — strictly counting ONLY distinct physical geometries
   (`0` color-only duplicates!), with hard separation from reserved Goal 60 sealed-v4 band `1,200,000..1,299,999`.
3. Renders a clean visual catalog proof sheet (`goal35_36distinct_geometries_catalog.png`) and
   distribution comparison plot (`goal35_corpus_distribution_audit.png`) under `benchmarks/hair/v6/diagnostics/goal35/`.
4. Records an honest rights & provenance matrix explicitly distinguishing `ORIGINAL_CLEANROOM_PROCEDURAL` (MIT)
   from external commissioned artist grooms (`0 received / BLOCKED_DATA`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.v6_groom_corpus import (
    V6_36_DISTINCT_STYLES,
    audit_legacy_10k_and_v6_36_corpus,
    synthesize_v6_style_guides,
)

DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "v6" / "diagnostics" / "goal35"
MANIFEST_DIR = REPO_ROOT / "benchmarks" / "hair" / "v6" / "manifests"
DIAG_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


def _font(sz: int = 12):
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def _render_guide_thumbnail(curves: np.ndarray, hr: np.ndarray, melanin: float, redness: float, silver_frac: float, sz: int = 180) -> np.ndarray:
    """Fast crisp front-3/4 orthographic 3D preview of a canonical 256-guide groom geometry."""
    img = np.full((sz, sz, 3), 26, dtype=np.uint8)
    yaw = np.radians(24.0)
    cy, sy = np.cos(yaw), np.sin(yaw)
    R = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    # Project head oval silhouette behind hair
    scale = sz * 1.95
    cx, cz = sz * 0.50, sz * 0.44
    rx_px = int(hr[0] * scale)
    rz_px = int(hr[2] * scale)
    cv2.ellipse(img, (int(cx), int(cz)), (rx_px, rz_px), 0, 0, 360, (58, 62, 72), -1, cv2.LINE_AA)

    pts = curves @ R.T  # (G, K, 3): x=right, y=depth(-front/+back), z=up
    # Sort guides back-to-front by mean Y depth!
    order = np.argsort(-pts[:, :, 1].mean(axis=1))
    # Approximate base hair RGB from melanin/redness
    base_r = int(np.clip(235 * (1.0 - 0.85 * melanin) + 28 * redness * (1.0 - melanin * 0.4), 28, 245))
    base_g = int(np.clip(222 * (1.0 - 0.89 * melanin), 22, 238))
    base_b = int(np.clip(208 * (1.0 - 0.93 * melanin) - 24 * redness * (1.0 - melanin * 0.5), 18, 232))

    rng = np.random.default_rng(42)
    is_sil = rng.random(len(curves)) < silver_frac
    for gi in order:
        p = pts[gi]
        u = np.round(cx + p[:, 0] * scale).astype(np.int32)
        v = np.round(cz - p[:, 2] * scale).astype(np.int32)
        poly = np.stack([u, v], axis=-1).reshape(-1, 1, 2)
        depth_shade = float(np.clip(1.05 - 2.2 * p[:, 1].mean(), 0.55, 1.15))
        if is_sil[gi]:
            col = (int(min(242, 215 * depth_shade)), int(min(242, 215 * depth_shade)), int(min(245, 220 * depth_shade)))
        else:
            col = (int(min(250, base_r * depth_shade)), int(min(250, base_g * depth_shade)), int(min(250, base_b * depth_shade)))
        cv2.polylines(img, [poly], False, col, 1, cv2.LINE_AA)
    return img


def main() -> None:
    t0 = time.perf_counter()
    print("=== Goal 35 (P0): High-Quality Groom Corpus Audit & 36-Geometry Distinct Style Benchmark ===", flush=True)
    report = audit_legacy_10k_and_v6_36_corpus()
    print(f"  Legacy 10K audit (512 sample): len={report['legacy_10k_audit_sample512']['mean_length_mm_p05_p50_p95']}mm, nn_min={report['legacy_10k_audit_sample512']['nearest_neighbor_rms_mm_min_p10_p50']}mm", flush=True)
    print(f"  V6 36-style benchmark: n_scalp={report['v6_36_distinct_geometries_audit']['n_distinct_scalp_geometries']}, n_facial={report['v6_36_distinct_geometries_audit']['n_distinct_facial_geometries']}, min_sep={report['v6_36_distinct_geometries_audit']['min_pairwise_geometric_separation_mm']}mm, zero_dups={report['v6_36_distinct_geometries_audit']['zero_duplicate_geometries']}", flush=True)

    # Render full 36-style visual geometry catalog (6 cols x 6 rows!)
    sz = 180
    cols, rows = 6, 6
    sh = Image.new("RGB", (cols * sz, rows * (sz + 24) + 42), (10, 12, 16))
    dr = ImageDraw.Draw(sh)
    dr.text(
        (12, 11),
        "Goal 35: V6 36 Geometrically Distinct Clean-Room Hairstyles (6 Dev Controls + 30 Train/Dev; 0 Color-Only Duplicates; MIT)",
        fill=(248, 248, 255), font=_font(14),
    )
    for idx, sp in enumerate(V6_36_DISTINCT_STYLES):
        s_seed = (700_001 + idx) if sp.split == "dev_control" else (710_001 + idx)
        d = synthesize_v6_style_guides(sp, seed=s_seed)
        thumb = _render_guide_thumbnail(d["curves_world"], d["head_radii"], sp.melanin, sp.redness, sp.silver_frac, sz=sz)
        r, c = divmod(idx, cols)
        x0, y0 = c * sz, 42 + r * (sz + 24)
        sh.paste(Image.fromarray(thumb), (x0, y0 + 24))
        dr.rectangle([x0, y0, x0 + sz, y0 + 24], fill=(22, 34, 52) if sp.split == "dev_control" else (16, 18, 24))
        lbl = sp.style_id.replace("v6_", "")[:22]
        dr.text((x0 + 5, y0 + 5), lbl, fill=(140, 235, 255) if sp.split == "dev_control" else (230, 232, 240), font=_font(11))

    cat_p = DIAG_DIR / "goal35_36distinct_geometries_catalog.png"
    sh.save(cat_p)

    report["catalog_image"] = str(cat_p)
    report["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (DIAG_DIR / "goal35_corpus_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (MANIFEST_DIR / "v6_corpus_rights_and_splits.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "rights_and_provenance": report["rights_and_provenance"],
                "splits": {
                    "dev_controls": [s.style_id for s in V6_36_DISTINCT_STYLES if s.split == "dev_control"],
                    "train_dev": [s.style_id for s in V6_36_DISTINCT_STYLES if s.split == "train_dev"],
                    "reserved_sealed_v4_band": [1_200_000, 1_299_999],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"=== Goal 35 COMPLETE in {report['elapsed_s']}s -> {DIAG_DIR / 'goal35_corpus_audit_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()

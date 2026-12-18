"""Unit and integration tests for G01 — Input normalization, anatomical masks, confidence maps, and multi-view consistency."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from moppet.ingest.normalize import (
    InputValidationError,
    compute_calibrated_reprojection_error_pct_iod,
    normalize_for_matching,
    validate_image_integrity,
)
from moppet.stages.ingest import run_ingest


def test_g01_rejects_corrupt_blank_and_tiny_images(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not a valid png file")
    with pytest.raises(InputValidationError) as exc:
        validate_image_integrity(corrupt)
    assert exc.value.code == "ERR_CORRUPT_IMAGE"

    tiny = tmp_path / "tiny.png"
    Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)).save(tiny)
    with pytest.raises(InputValidationError) as exc:
        validate_image_integrity(tiny)
    assert exc.value.code == "ERR_LOW_RESOLUTION"

    blank = tmp_path / "blank.png"
    Image.fromarray(np.full((512, 512, 3), 128, dtype=np.uint8)).save(blank)
    with pytest.raises(InputValidationError) as exc:
        validate_image_integrity(blank)
    assert exc.value.code == "ERR_BLANK_IMAGE"


def test_g01_normalize_preserves_skin_tone_without_erasing_pigment() -> None:
    # Deep Fitzpatrick VI skin patch on neutral grey studio backdrop must remain dark after matching normalization
    img = np.full((256, 256, 3), 128, dtype=np.uint8)
    fg = np.zeros((256, 256), dtype=np.uint8)
    img[64:192, 64:192] = (72, 44, 32)
    fg[64:192, 64:192] = 255
    norm, meta = normalize_for_matching(img, fg)
    assert meta["preserves_source_texture"] is True
    assert 0.75 <= meta["exposure_gain"] <= 1.45
    # Verify hue order R > G > B preserved (no color destruction / homogenization)
    patch = norm[80:176, 80:176].mean(axis=(0, 1))
    assert patch[0] > patch[1] > patch[2]


def test_g01_calibrated_reprojection_math_perfect_cameras() -> None:
    # Construct two calibrated cameras looking at synthetic 3D face landmarks and verify ~0% IOD error
    K = np.array([[1000.0, 0.0, 256.0], [0.0, 1000.0, 256.0], [0.0, 0.0, 1.0]])
    rng = np.random.default_rng(42)
    pts3d = rng.uniform(-0.08, 0.08, size=(478, 3))
    pts3d[:, 2] += 0.85
    # Place realistic eye corners ~63mm apart
    for idx in [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]:
        pts3d[idx] = [-0.032, -0.02, 0.80]
    for idx in [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]:
        pts3d[idx] = [0.032, -0.02, 0.80]

    def _proj(R, t):
        p = (K @ (R @ pts3d.T + t[:, None])).T
        return p[:, :2] / p[:, 2:3]

    R1, t1 = np.eye(3), np.zeros(3)
    ang = np.radians(35.0)
    R2 = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    t2 = np.array([-0.45, 0.0, 0.15])
    cams = {
        "v1": {"K": K.tolist(), "R": R1.tolist(), "t": t1.tolist()},
        "v2": {"K": K.tolist(), "R": R2.tolist(), "t": t2.tolist()},
    }
    res = compute_calibrated_reprojection_error_pct_iod({"v1": _proj(R1, t1), "v2": _proj(R2, t2)}, cams)
    assert res["available"] is True
    assert res["median_pct_iod"] < 0.05
    assert res["p95_pct_iod"] < 0.10
    assert res["passed_g01_gate"] is True


def test_g01_single_portrait_and_multiview_ingest_contracts(tmp_path: Path) -> None:
    dev1 = Path("quality/aaa2027/datasets/cc0_gt/dev/dev_001")
    if not (dev1 / "refs" / "03-01-front-head.png").exists():
        pytest.skip("CC0 dev_001 dataset not generated")

    # 1. Single portrait mode: must emit single_portrait mode + explicit inferred regions + anatomical masks
    single_refs = tmp_path / "single_refs"
    single_refs.mkdir()
    src_front = dev1 / "refs" / "03-01-front-head.png"
    (single_refs / "front.png").write_bytes(src_front.read_bytes())
    audit_single = run_ingest(single_refs, tmp_path / "out_single", use_gpu_marigold=False)
    assert audit_single.input_mode == "single_portrait"
    assert "SINGLE_VIEW_INFERRED_DEPTH_AND_REAR" in audit_single.uncertainty_flags
    assert "rear_cranium" in audit_single.inferred_regions
    v0 = audit_single.views[0]
    assert v0.source_sha256 and len(v0.source_sha256) == 64
    assert Path(v0.normalized_match_path).exists()
    assert Path(v0.confidence_map_path).exists()
    for mname in ("face", "eyes", "lips", "ears", "neck", "scalp_hair", "brows", "background"):
        assert (Path(v0.masks_dir) / f"{mname}.png").exists()

    # 2. Multi-view calibrated mode on dev_001
    audit_mv = run_ingest(dev1 / "refs", tmp_path / "out_mv", use_gpu_marigold=False)
    assert audit_mv.input_mode == "multi_view_portrait"
    assert audit_mv.provenance_path and Path(audit_mv.provenance_path).exists()
    prov = json.loads(Path(audit_mv.provenance_path).read_text(encoding="utf-8"))
    assert prov["reprojection_consistency"]["available"] is True
    assert prov["photometric_consistency"]["available"] is True

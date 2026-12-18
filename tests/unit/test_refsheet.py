"""Unit tests for canonical Sheet-4 reference sheet unpacking and raw-image assembly (`moppet_refsheet_v1`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from moppet.ingest.refsheet import (
    EXPRESSION_PANEL_NAMES,
    MACRO_PANEL_NAMES,
    REFSHEET_SCHEMA_VERSION,
    assemble_reference_sheet,
    unpack_reference_sheet,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_unpack_locked_rex_sheet4_all_21_panels_and_bilateral_names(tmp_path: Path) -> None:
    sheet4 = REPO_ROOT / "eval" / "models-reference" / "rexthrobo" / "Photorealistic Character Reference Sheet-4.png"
    front1 = REPO_ROOT / "eval" / "models-reference" / "rexthrobo" / "Rugged Salt-and-Pepper Portrait-1.png"
    blink6 = REPO_ROOT / "eval" / "models-reference" / "rexthrobo" / "Relaxed Blink Portrait of a Rugged Man-6.png"
    if not sheet4.exists():
        return
    man = unpack_reference_sheet(
        sheet4,
        tmp_path / "rex_unpacked",
        subject_id="rexthrobo_test",
        companion_front_path=front1 if front1.exists() else None,
        companion_blink_path=blink6 if blink6.exists() else None,
    )
    assert man["schema_version"] == REFSHEET_SCHEMA_VERSION
    assert len(man["panels"]) == 21
    for name in MACRO_PANEL_NAMES + EXPRESSION_PANEL_NAMES:
        assert name in man["panels"]
        assert Path(man["panels"][name]["path"]).exists()
    plates = set(man["ingest_plates"].keys())
    for req in (
        "03-01-head-front.png",
        "03-02-head-45-left.png",
        "03-02-head-45-right.png",
        "03-03-head-profile-left.png",
        "03-03-head-profile-right.png",
        "03-05-head-back.png",
        "04-08-face-eyes-closed.png",
        "06-04-left-eye.png",
    ):
        assert req in plates


def test_assemble_refsheet_from_series_and_marks_unobserved(tmp_path: Path) -> None:
    in_dir = tmp_path / "raw_series"
    in_dir.mkdir()
    # Provide front + 45 left + profile left (leave right/back unobserved to verify honest provenance!)
    rng = np.random.default_rng(42)
    for fname in ("03-01-head-front.png", "03-02-head-45-left.png", "03-03-head-profile-left.png"):
        img = rng.integers(80, 180, size=(320, 320, 3), dtype=np.uint8)
        Image.fromarray(img).save(in_dir / fname)

    man = assemble_reference_sheet(in_dir, tmp_path / "assembled", subject_id="unseen_01")
    assert man["schema_version"] == REFSHEET_SCHEMA_VERSION
    assert Path(man["refsheet_path"]).exists()
    assert len(man["panels"]) == 21
    assert "turnaround_front" in man["observed_turnaround_views"]
    assert "turnaround_three_quarter_left" in man["observed_turnaround_views"]
    assert "turnaround_profile_left" in man["observed_turnaround_views"]
    assert "turnaround_back" in man["unobserved_turnaround_views"]
    assert man["panels"]["turnaround_back"]["provenance"] == "unobserved"

"""Unit tests for the automatic Non-Human Base-Head Compatibility Gate (`nonhuman_gate.py`)."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import pytest

from moppet.stages.nonhuman_gate import assess_human_base_compatibility

REPO_ROOT = Path(__file__).resolve().parents[2]
VELA_FRONT = REPO_ROOT / "eval/synthetic/subj_1001/refs/03-01-front-head.png"
VELA_PROFILE = REPO_ROOT / "eval/synthetic/subj_1001/refs/03-03-profile-head.png"
THESSK_FRONT = REPO_ROOT / "out/thessk_refs_local/03-01-head-front.png"
THESSK_PROFILE = REPO_ROOT / "out/thessk_refs_local/03-03-head-profile.png"
THESSK_BACK = REPO_ROOT / "out/thessk_refs_local/03-05-head-back.png"
SUBJ1003_FRONT = REPO_ROOT / "eval/synthetic/subj_1003/refs/03-01-head-front.png"


def _make_synthetic_human_head(size: int = 512, skin_bgr: tuple[int, int, int] = (180, 145, 130)) -> np.ndarray:
    """Synthetic bare human head silhouette (works with any skin color including blue painted skin)."""
    im = np.full((size, size, 3), 128, dtype=np.uint8)
    cx, cy = size // 2, int(size * 0.44)
    cv2.ellipse(im, (cx, cy), (int(size * 0.21), int(size * 0.27)), 0, 0, 360, skin_bgr, -1)
    cv2.rectangle(im, (cx - int(size * 0.10), cy + int(size * 0.20)), (cx + int(size * 0.10), int(size * 0.88)), skin_bgr, -1)
    return im


def _make_synthetic_alien_crested_finned_head(size: int = 512) -> np.ndarray:
    """Synthetic non-human crested + webbed-fin alien head silhouette."""
    im = np.full((size, size, 3), 128, dtype=np.uint8)
    cx, cy = size // 2, int(size * 0.48)
    skin = (95, 135, 115)
    # Core skull & neck
    cv2.ellipse(im, (cx, cy), (int(size * 0.19), int(size * 0.22)), 0, 0, 360, skin, -1)
    cv2.rectangle(im, (cx - int(size * 0.10), cy + int(size * 0.16)), (cx + int(size * 0.10), int(size * 0.88)), skin, -1)
    # 5 prominent dorsal cranial crests/horns along upper skull
    for ang_deg in (-65, -35, 0, 35, 65):
        rad = np.deg2rad(ang_deg)
        tip = (int(cx + np.sin(rad) * size * 0.28), int(cy - np.cos(rad) * size * 0.34))
        b1 = (int(cx + np.sin(rad - 0.16) * size * 0.17), int(cy - np.cos(rad - 0.16) * size * 0.20))
        b2 = (int(cx + np.sin(rad + 0.16) * size * 0.17), int(cy - np.cos(rad + 0.16) * size * 0.20))
        cv2.fillPoly(im, [np.array([b1, tip, b2], dtype=np.int32)], skin)
    # Large bilateral flaring webbed ear-fins below ear level
    for sgn in (-1, 1):
        fin = np.array(
            [
                [cx + sgn * int(size * 0.16), cy + int(size * 0.02)],
                [cx + sgn * int(size * 0.37), cy + int(size * 0.20)],
                [cx + sgn * int(size * 0.27), cy + int(size * 0.17)],
                [cx + sgn * int(size * 0.22), cy + int(size * 0.21)],
                [cx + sgn * int(size * 0.14), cy + int(size * 0.13)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(im, [fin], (160, 175, 185))
    return im


def test_synthetic_blue_human_is_compatible_geometry_only():
    blue_human = _make_synthetic_human_head(skin_bgr=(215, 165, 130))  # blue-tinted human skin
    rep = assess_human_base_compatibility(blue_human, use_mediapipe=False)
    assert rep.human_base_compatible is True
    assert rep.recommended_route == "human_base_wrap"
    assert rep.skin_chromaticity_advisory["advisory_only"] is True


def test_synthetic_crested_finned_alien_is_rejected_geometry_only():
    alien = _make_synthetic_alien_crested_finned_head()
    rep = assess_human_base_compatibility(alien, use_mediapipe=False)
    assert rep.human_base_compatible is False
    assert rep.recommended_route == "custom_nonhuman_clay_sculpt"
    assert rep.nonhuman_score >= rep.threshold
    assert len(rep.reasons) >= 1


@pytest.mark.skipif(not VELA_FRONT.exists(), reason="Vela Marr local reference photos not present")
def test_vela_marr_painted_blue_human_passes_gate():
    rep = assess_human_base_compatibility(
        VELA_FRONT,
        profile_img=VELA_PROFILE if VELA_PROFILE.exists() else None,
    )
    assert rep.mediapipe["detected"] is True
    assert rep.human_base_compatible is True
    assert rep.recommended_route == "human_base_wrap"
    assert rep.skin_chromaticity_advisory["unusual_skin_hue"] is True  # proves skin color didn't veto!


@pytest.mark.skipif(not SUBJ1003_FRONT.exists(), reason="subj_1003 spiky-hair human ref not present")
def test_spiky_hair_human_passes_gate():
    rep = assess_human_base_compatibility(SUBJ1003_FRONT)
    assert rep.mediapipe["detected"] is True
    assert rep.human_base_compatible is True
    assert rep.recommended_route == "human_base_wrap"


@pytest.mark.skipif(not THESSK_FRONT.exists(), reason="Thessk Vor local reference photos not present")
def test_thessk_vor_nonhuman_is_automatically_rejected(tmp_path: Path):
    rep = assess_human_base_compatibility(
        THESSK_FRONT,
        profile_img=THESSK_PROFILE if THESSK_PROFILE.exists() else None,
        back_img=THESSK_BACK if THESSK_BACK.exists() else None,
    )
    assert rep.human_base_compatible is False
    assert rep.recommended_route == "custom_nonhuman_clay_sculpt"
    assert rep.nonhuman_score >= rep.threshold
    assert rep.mediapipe["detected"] is False
    assert rep.silhouette["summary"]["max_upper_solid_peaks"] >= 3
    out_json = rep.write_json(tmp_path / "nonhuman_gate.json")
    assert out_json.exists()

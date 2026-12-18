"""Regression controls for profile portraits that include neck and shoulders."""

import cv2
import numpy as np
import pytest

from moppet.ingest.face_landmarks_v2 import extract_profile_silhouette_landmarks
from moppet.ingest.normalize import (
    build_view_confidence_map,
    evaluate_view_quality,
    extract_anatomical_region_masks,
)
from moppet.stages.ingest import (
    _profile_face_bounds,
    _profile_jaw_contour,
    _profile_outline,
)


def _portrait(side: str = "left") -> tuple[np.ndarray, np.ndarray]:
    fg = np.zeros((240, 200), dtype=np.uint8)
    contour = np.array(
        [
            (110, 23), (76, 30), (55, 52), (61, 66), (39, 82),
            (60, 94), (46, 102), (54, 109), (45, 115), (60, 120),
            (50, 130), (58, 139), (87, 146), (84, 153), (1, 166),
            (0, 239), (199, 239), (198, 175), (136, 151), (127, 141),
            (147, 110), (145, 54),
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(fg, [contour], 1)
    lm = np.tile([93.0, 80.0], (478, 1))
    lm[[10, 6, 4, 2, 13, 14, 18, 152]] = [
        (74, 33), (61, 67), (40, 82), (59, 94), (54, 108),
        (54, 109), (61, 120), (60, 139),
    ]
    lm[[33, 263, 61, 291]] = [(63, 66), (104, 68), (68, 107), (95, 109)]
    if side == "right":
        fg = np.fliplr(fg).copy()
        lm[:, 0] = fg.shape[1] - 1 - lm[:, 0]
    return fg.astype(bool), lm


@pytest.mark.parametrize("side", ["left", "right"])
def test_shoulders_cannot_become_the_nose_or_jaw(side: str) -> None:
    fg, lm = _portrait(side)
    bounds = _profile_face_bounds(fg, lm)
    assert bounds is not None and bounds[3] < 166
    points = extract_profile_silhouette_landmarks(fg, bounds, side=side)
    points.update(_profile_jaw_contour(fg, bounds, lm, side))
    assert abs(points["nose_tip"][1] - 82) <= 2
    assert abs(points["chin_pogonion"][1] - 130) <= 2
    assert abs(points["chin_menton"][1] - 139) <= 2
    assert 94 <= points["upper_lip_protrusion"][1] < 108
    assert 109 <= points["lower_lip_protrusion"][1] < 120
    for x, y in points.values():
        assert fg[int(y), int(x)]
        assert not fg[int(y), int(x) + (1 if side == "right" else -1)]


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("case", ["observed", "missing", "unordered", "gap"])
def test_jaw_fallback_preserves_only_measured_region_claims(tmp_path, side: str, case: str) -> None:
    fg, lm = _portrait(side)
    bounds = _profile_face_bounds(fg, lm)
    assert bounds is not None
    if case == "missing":
        lm = None
    elif case == "unordered":
        lm[13, 1] = lm[18, 1] + 1
    elif case == "gap":
        fg[109:120, :] = 0
    original = extract_profile_silhouette_landmarks(fg, bounds, side=side)
    outline, reason = _profile_outline(fg, bounds, lm, side)
    flags = ["PROFILE_JAW_APPROXIMATED"] if reason else []
    area = (fg * 255).astype(np.uint8)
    report, _, _, _, _ = evaluate_view_quality(
        tmp_path / "head.png", np.full((*fg.shape, 3), 127, dtype=np.uint8), "a" * 64,
        f"profile_{side}", {"head_silhouette": area, "skin": area.copy()}, lm,
        initial_flags=flags,
    )
    assert "profile_silhouette" in report.observed_regions
    assert "nasal_bridge_profile" in report.observed_regions
    assert outline["nose_tip"] == original["nose_tip"]
    if case == "observed":
        assert reason is None
        assert "chin_profile" in report.observed_regions
        assert "chin_profile" not in report.inferred_regions
        assert outline["chin_menton"] == _profile_jaw_contour(fg, bounds, lm, side)["chin_menton"]
    else:
        assert reason and outline == original
        assert "PROFILE_JAW_APPROXIMATED" in report.uncertainty_flags
        assert "chin_profile" not in report.observed_regions
        assert report.inferred_regions.count("chin_profile") == 1


def test_profile_bounds_require_reliable_support() -> None:
    fg, lm = _portrait()
    assert _profile_face_bounds(fg, None) is None
    assert _profile_face_bounds(np.zeros_like(fg), lm) is None
    lm[152, 1] = np.nan
    assert _profile_face_bounds(fg, lm) is None
    crop = fg[:146].copy()
    crop[-1] = False
    bounds = _profile_face_bounds(crop, None)
    assert bounds is not None
    # The terminal foreground pixel is included by the half-open bounds.
    y, x = np.nonzero(crop)
    assert bounds == (x.min(), y.min(), x.max() + 1, y.max() + 1)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("view", ["profile", "three_quarter"])
def test_only_posterior_skin_can_support_the_near_ear(side: str, view: str) -> None:
    fg, lm = _portrait(side)
    img = np.zeros((*fg.shape, 3), dtype=np.uint8)
    skin = np.zeros_like(fg, dtype=np.uint8)
    skin[73:93, 120:135] = 255
    skin[76:86, 40:55] = 255
    if side == "right":
        skin = np.fliplr(skin).copy()
    masks = {"head_silhouette": fg.astype(np.uint8) * 255, "skin": skin}
    kind = f"{view}_{side}"
    name = "ear_lateral" if view == "profile" else "ear_near"
    regions = extract_anatomical_region_masks(img, masks, lm, kind)
    ear = regions["ears"] if side == "left" else np.fliplr(regions["ears"])
    assert ear[82, 127] == 255 and not ear[:, :100].any()
    _, observed, inferred = build_view_confidence_map(regions, kind, 120.0, 0.1)
    assert name in observed and name not in inferred

    # Hair covering the actual ear must not make the nose an observed ear.
    masks["hair"] = regions["ears"].copy()
    regions = extract_anatomical_region_masks(img, masks, lm, kind)
    assert not regions["ears"].any()
    _, observed, inferred = build_view_confidence_map(regions, kind, 120.0, 0.1)
    assert name not in observed and name in inferred


def test_profile_does_not_call_a_one_pixel_fragment_an_ear() -> None:
    fg, lm = _portrait()
    img = np.zeros((*fg.shape, 3), dtype=np.uint8)
    skin = np.zeros_like(fg, dtype=np.uint8)
    skin[76:94, 120] = 255
    regions = extract_anatomical_region_masks(
        img, {"head_silhouette": fg.astype(np.uint8) * 255, "skin": skin}, lm, "profile_left"
    )
    assert not regions["ears"].any()


def test_unanchored_full_body_cannot_supply_a_chin(tmp_path) -> None:
    fg = np.zeros((480, 240), dtype=np.uint8)
    cv2.ellipse(fg, (120, 57), (32, 41), 0, 0, 360, 255, -1)
    fg[89:290, 65:170] = 255
    fg[289:460, 80:156] = 255
    assert _profile_face_bounds(fg, None) is None
    image = np.full((*fg.shape, 3), 127, dtype=np.uint8)
    base = {"head_silhouette": fg.copy(), "skin": fg.copy()}
    report, regions, confidence, _, _ = evaluate_view_quality(
        tmp_path / "pose.png", image, "f" * 64, "profile_right", base, None,
        initial_flags=["PROFILE_CONTOUR_UNRESOLVED"],
    )
    assert not regions["face"].any() and not regions["neck"].any()
    assert not confidence.any()
    assert "PROFILE_CONTOUR_UNRESOLVED" in report.uncertainty_flags
    assert not report.observed_regions
    assert {"profile_silhouette", "chin_profile", "nasal_bridge_profile"} <= set(report.inferred_regions)
    np.testing.assert_array_equal(base["head_silhouette"], fg)

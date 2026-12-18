"""Verify observed strip statistics, linear coverage, UV allocation and safe fallback."""

from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from blender.brow_atlas import (
    _coverage,
    _linear_to_srgb,
    _remap,
    _resolve,
    _srgb_to_linear,
    _sweep,
    apply_brow_atlas,
    brow_atlas,
)
from moppet.fit3d.brow_measure import _estimate_pigment, _measure, measure_brows
from moppet.fit3d.identity_refine import Observation
from moppet.stages.features import FEATURE_GROUPS


def _portrait(tmp_path: Path) -> tuple[Observation, SimpleNamespace]:
    points = np.zeros((478, 2))
    img = np.full((240, 450, 3), 184, dtype=np.uint8)
    for side, start, col in (("left", 400, [57, 31, 19]), ("right", 30, [94, 75, 51])):
        x = np.linspace(start, start + (-145 if side == "left" else 145), 5)
        lo = np.column_stack((x, [83, 76, 75, 79, 85]))
        pts = np.vstack((lo, lo - [0, 16]))
        points[FEATURE_GROUPS["brow_" + side]] = pts
        cv2.fillPoly(img, [np.vstack((lo, lo[::-1] - [0, 16])).astype("i")], col)
    path = tmp_path / "portrait.png"
    assert cv2.imwrite(str(path), img[..., ::-1])
    camera = Observation("frontal", np.eye(3), np.eye(3), np.zeros(3), points, np.ones(478), 450, 240)
    return camera, SimpleNamespace(name=camera.name, image_path=path, kind="front")


def _profiles() -> dict:
    return {
        side: {
            "depth": 0.50, "pigment_srgb": [0.24, 0.18, 0.12],
            "scatter": 0.018, "density": [0.55] * 12,
        }
        for side in ("left", "right")
    }


def test_profile_retains_side_and_srgb_without_frames(tmp_path):
    camera, view = _portrait(tmp_path)
    p = measure_brows([camera, camera], [view])
    assert set(p) == {"left", "right"}
    assert p["left"]["views"] == ["frontal"]
    assert p["left"]["depth"] > p["right"]["depth"]
    np.testing.assert_allclose(p["left"]["pigment_srgb"], np.array([57, 31, 19]) / 255)
    assert len(p["right"]["density"]) == 12
    assert set(p["right"]) == {"views", "depth", "density", "scatter", "pigment_srgb"}


def test_profile_ignores_hidden_invalid_and_non_frontal_brows(tmp_path):
    camera, view = _portrait(tmp_path)
    ids = FEATURE_GROUPS["brow_left"]
    camera.confidence[ids[1]] = 0.0
    assert set(measure_brows([camera], [view])) == {"right"}
    view.kind = "profile_left"
    assert not measure_brows([camera], [view])
    img = np.full((240, 450, 3), 165, dtype=np.uint8)
    assert _measure(img, camera.pixels[ids]) is None
    for invalid in (np.full((10, 2), np.nan), camera.pixels[ids] - 500, np.ones((6, 2))):
        assert _measure(img, invalid) is None


def test_average_uses_linear_premultiplied_light_then_encodes_straight_srgb():
    data = np.array([[[0., 0., 0., 1.], [0.2, 0.3, 0.45, 0.]], [[1., 1., 1., 1.], [0.2, 0.3, 0.45, 0.7]]])
    data[0, 1, :3] = 1.0
    mapped = _resolve(data)
    assert mapped.shape == (1, 2, 4)
    np.testing.assert_allclose(mapped[0, 0], [0.73535698] * 3 + [1.0])
    np.testing.assert_allclose(_srgb_to_linear(mapped[0, 1, :3]), data[1, 1, :3])
    assert mapped[0, 1, 3] == pytest.approx(0.35)
    t = np.linspace(0, 1, 100)
    np.testing.assert_allclose(_linear_to_srgb(_srgb_to_linear(t)), t)


def test_coverage_tapers_and_bent_segments_dont_count_the_same_fibre_twice():
    empty = np.zeros((23, 38, 4))
    x = np.array([[2., 12., 20., 34.]])
    y = np.full_like(x, 11.)
    _coverage(empty, x, y, np.array([2.1]), np.ones((1, 3)), np.array([0.72]))
    opacity = empty[..., 3]
    assert 0.70 < opacity.max() <= 0.72
    assert opacity[:, 10].sum() > opacity[:, 29].sum() > opacity[:, 34].sum()
    assert not opacity[:7].any() and not opacity[:, 36:].any()


def test_hairs_turn_from_medial_to_lateral():
    roots = np.r_[np.full(80, 0.015), np.full(80, 0.64)]
    x, y = _sweep(roots, 0.2, np.random.default_rng(3), 0.8)
    assert np.isfinite(x + y).all()
    np.testing.assert_equal(x[:, 0], roots)
    dx = x[:, -1] - roots
    assert np.median(dx[80:]) > 3 * np.median(dx[:80])
    assert np.median(y[:80, -1] - y[:80, 0]) > 0


def test_strip_bands_follow_grid_ids_across_a_permutation():
    strips = [("right", np.array([[2, 3]])), ("left", np.array([[0, 1]]))]
    uv = np.array([[0., 0.], [0.8, 1.], [1., 0.5], [0.7, 0.1], [1., 1.]])
    mapped = _remap(strips, [(0.1, 0.3), (0.55, 0.95)], np.array([2, 0, 1, 3, 2]), uv)
    np.testing.assert_array_equal(mapped[:, 0], uv[:, 0])
    np.testing.assert_allclose(mapped[:, 1], [0.55, 0.30, 0.20, 0.59, 0.95])
    with pytest.raises(ValueError, match="partition"):
        _remap([strips[0], strips[0]], [(0.1, 0.3), (0.55, 0.95)], np.arange(4), uv[:4])


def test_unique_bands_and_independent_deterministic_sides():
    profiles = _profiles()
    with np.errstate(invalid="raise", divide="raise"):
        a, bands = brow_atlas(profiles)
        profiles["left"].update(scatter=0.034, pigment_srgb=[0.49, 0.41, 0.36])
        b, bounds = brow_atlas(profiles)
    assert len(bands) == 12 and bands == bounds and a.shape == (512, 1024, 4)
    assert a.dtype == np.float32 and np.isfinite(a).all() and 0 <= a.min() < a.max() <= 1
    assert all(0 < low < high < 1 for low, high in bands)
    assert all(one[1] < two[0] for one, two in pairwise(bands))
    alpha = a[:, :, 3]
    sections = [alpha[int(lo * len(a)):int(lo * len(a)) + 30] for lo, _ in bands]
    assert all(0.015 < np.mean(part) < 0.66 for part in sections)
    assert len({section.tobytes() for section in sections}) == len(bands)
    assert not np.array_equal(a[:252], b[:252])
    np.testing.assert_array_equal(a[256:], b[256:])


def test_partial_cast_correction_preserves_luminance_and_avoids_grey_overcorrection():
    samples = np.tile([0.36, 0.32, 0.35], (150, 1))
    result = _estimate_pigment(samples, np.array([0.51, 0.54, 0.68]), 0.01)
    assert result[0] > result[1] > result[2]
    weights = np.array([0.24, 0.66, 0.10])
    np.testing.assert_allclose(result @ weights, samples[0] @ weights)
    warm = np.tile([0.24, 0.14, 0.09], (150, 1))
    dark = _estimate_pigment(warm, np.array([0.66, 0.42, 0.32]), 0.05)
    assert dark[0] > dark[1] > dark[2]
    assert dark[0] - dark[2] < np.ptp(warm[0])
    np.testing.assert_array_equal(_estimate_pigment(warm * 0, np.zeros(3), 0.2), np.zeros(3))


def test_density_changes_preserve_unaffected_hairs_and_do_not_colour_other_bands():
    profile = _profiles()
    base, bands = brow_atlas(profile, layers=3)
    profile["left"]["density"][1] = 0.01
    altered, _ = brow_atlas(profile, layers=3)
    np.testing.assert_array_equal(base[:, 456:], altered[:, 456:])
    np.testing.assert_array_equal(base[256:], altered[256:])
    assert base[:251, :245, 3].sum() > altered[:251, :245, 3].sum()
    profile["left"]["density"][1] = 0.55
    profile["right"]["pigment_srgb"] = [0.56, 0.45, 0.35]
    recolored, bounds = brow_atlas(profile, layers=3)
    assert bounds == bands
    np.testing.assert_array_equal(base[..., 3], recolored[..., 3])
    np.testing.assert_array_equal(base[:252], recolored[:252])
    assert not np.array_equal(base[256:], recolored[256:])


def test_deeper_and_denser_profile_adds_coverage_without_a_solid_fill():
    light = _profiles()
    for side in light.values():
        side.update(density=[0.32] * 12, depth=0.28)
    low, _ = brow_atlas(light, layers=3)
    heavy = _profiles()
    for side in heavy.values():
        side.update(density=[0.80] * 12, depth=0.79)
    high, _ = brow_atlas(heavy, layers=3)
    assert 0 < low[..., 3].mean() < high[..., 3].mean() < 0.5
    assert np.count_nonzero((high[..., 3] > 0) & (high[..., 3] < 0.95)) > 10000


def test_missing_side_keeps_original_uvs():
    report = {}
    assert not apply_brow_atlas(None, [], {"left": _profiles()["left"]}, Path("."), report)
    assert report["atlas"]["reason"] == "incomplete_observation"
    profiles = _profiles()
    profiles["left"]["density"][6] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        brow_atlas(profiles)

"""Depth of the visible hair surface, and per-strand colour, from the coverage renderer; checked on flat sheets of strands."""

from __future__ import annotations

import numpy as np
import pytest

from moppet.hairbench.camera import Camera
from moppet.hairbench.render import CoverageSettings, render_strand_coverage, render_strand_depth

RES, F = 96, 400.0
FAR = np.full((RES, RES), 1.0e6, np.float32)


def _camera() -> Camera:
    """At the world origin looking along +Y, image up = world +Z."""
    r = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    k = np.array([[F, 0.0, RES / 2], [0.0, F, RES / 2], [0.0, 0.0, 1.0]])
    return Camera(K=k, R=r, t=np.zeros(3), width=RES, height=RES)


def _sheet(depth: float, slope: float = 0.0, n: int = 81, half: float = 0.03, pts: int = 16) -> np.ndarray:
    """Vertical strands side by side, 0.75 mm apart, in the plane y = depth + slope * x."""
    x = np.linspace(-half, half, n)
    z = np.linspace(-half, half, pts)
    xx, zz = np.meshgrid(x, z, indexing="ij")
    return np.stack([xx, depth + slope * xx, zz], axis=-1).astype(np.float32)


def test_a_flat_sheet_of_strands_has_its_own_depth_wherever_it_covers_the_pixel() -> None:
    out = render_strand_depth(_sheet(0.5), _camera(), FAR)

    solid = out["alpha"] > 0.5
    assert solid.sum() > 1500                                     # the sheet is 48 px wide and tall
    np.testing.assert_allclose(out["depth"][solid], 0.5, atol=5e-4)
    assert np.all(np.isnan(out["depth"][out["alpha"] < 1e-4]))


def test_of_two_sheets_the_front_one_sets_the_depth_up_to_what_shows_through_it() -> None:
    cam, gap = _camera(), 0.05
    front_alone = render_strand_depth(_sheet(0.5), cam, FAR)
    both = render_strand_depth(np.concatenate([_sheet(0.5 + gap), _sheet(0.5)]), cam, FAR)

    solid = front_alone["alpha"] > 0.5
    d = both["depth"][solid]
    assert np.all(d >= 0.5 - 1e-4)
    assert np.all(d <= 0.5 + (1.0 - front_alone["alpha"][solid]) * gap + 1e-4)


def test_depth_on_a_tilted_sheet_follows_the_plane() -> None:
    slope = float(np.tan(np.radians(30.0)))
    out = render_strand_depth(_sheet(0.5, slope=slope), _camera(), FAR)

    row = RES // 2
    checked = 0
    for u in range(30, 66, 5):
        if out["alpha"][row, u] > 0.5:
            a = (u + 0.5 - RES / 2) / F                            # x = a * depth on the ray through this pixel centre
            assert out["depth"][row, u] == pytest.approx(0.5 / (1.0 - slope * a), abs=1.0e-3)
            checked += 1
    assert checked >= 6


def test_hair_behind_the_head_has_no_depth() -> None:
    head = np.full((RES, RES), 0.3, np.float32)                   # head surface in front of the sheet

    out = render_strand_depth(_sheet(0.5), _camera(), head)

    assert float(out["alpha"].max()) < 1e-3
    assert np.all(np.isnan(out["depth"]))


def test_supersampled_depth_agrees_with_plain_depth_on_a_flat_sheet() -> None:
    from dataclasses import replace

    out = render_strand_depth(_sheet(0.5), _camera(), FAR, settings=replace(CoverageSettings(), supersample=2))

    solid = out["alpha"] > 0.5
    assert solid.sum() > 1500
    np.testing.assert_allclose(out["depth"][solid], 0.5, atol=5e-4)


def test_each_strand_can_carry_its_own_colour() -> None:
    strands = _sheet(0.5)
    left = strands[:, 0, 0] < 0.0
    colours = np.where(left[:, None], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]).astype(np.float32)

    out = render_strand_coverage(strands, _camera(), FAR, strand_rgb=colours)

    row = RES // 2
    assert out["rgb"][row, 34, 0] > 180 and out["rgb"][row, 34, 1] < 30          # image left = world -x: red
    assert out["rgb"][row, 62, 1] > 180 and out["rgb"][row, 62, 0] < 30          # image right: green


def test_a_colour_array_of_the_wrong_length_is_refused() -> None:
    with pytest.raises(ValueError, match="one colour per strand"):
        render_strand_coverage(_sheet(0.5), _camera(), FAR, strand_rgb=np.zeros((3, 3), np.float32))

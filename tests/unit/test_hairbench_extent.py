"""How far the hair reaches from the head centre in each anatomical direction, compared between two grooms."""

from __future__ import annotations

import numpy as np
import pytest

from moppet.hairbench.extent import ZONES, radial_extent_error

CENTER = np.array([0.0, 0.0, 1.6])


def _directions(n: int = 60000, seed: int = 0) -> np.ndarray:
    d = np.random.default_rng(seed).normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def test_identical_point_sets_have_zero_error_in_every_zone() -> None:
    pts = CENTER + 0.11 * _directions()

    res = radial_extent_error(pts, pts, CENTER)

    assert set(res["zones"]) == set(ZONES)
    for name, z in res["zones"].items():
        assert z["n_bins"] > 0, name
        assert z["mean_abs_mm"] == pytest.approx(0.0, abs=1e-9)
        assert z["ref_only_bins"] == 0 and z["pred_only_bins"] == 0


def test_hair_that_reaches_5_mm_too_far_at_the_back_is_reported_at_the_back_only() -> None:
    d = _directions()
    ref = CENTER + 0.11 * d
    back = d[:, 1] > 0.0                                     # +Y is behind the head
    pred = CENTER + np.where(back[:, None], 0.115, 0.11) * d

    res = radial_extent_error(pred, ref, CENTER)

    assert res["zones"]["occiput"]["mean_signed_mm"] == pytest.approx(5.0, abs=0.05)
    assert res["zones"]["nape"]["mean_signed_mm"] == pytest.approx(5.0, abs=0.05)
    assert res["zones"]["front"]["mean_signed_mm"] == pytest.approx(0.0, abs=0.05)
    assert 0.5 < res["zones"]["crown"]["mean_signed_mm"] < 4.5
    assert res["zones"]["temple_left"]["max_abs_mm"] == pytest.approx(5.0, abs=0.05)


def test_left_and_right_follow_the_character_not_the_viewer() -> None:
    d = _directions()
    ref = CENTER + 0.11 * d
    pred = CENTER + np.where((d[:, 0] > 0.0)[:, None], 0.10, 0.11) * d      # +X is the character's left

    res = radial_extent_error(pred, ref, CENTER)

    assert res["zones"]["temple_left"]["mean_signed_mm"] < -8.0
    assert res["zones"]["temple_right"]["mean_signed_mm"] == pytest.approx(0.0, abs=0.05)


def test_directions_with_hair_in_only_one_groom_are_counted_not_averaged() -> None:
    d = _directions()
    ref = CENTER + 0.11 * d
    low_back = (d[:, 1] > 0.5) & (d[:, 2] < -0.3)
    pred = ref[~low_back]                                                    # the nape hair is missing

    res = radial_extent_error(pred, ref, CENTER)

    assert res["zones"]["nape"]["ref_only_bins"] > 0
    assert res["zones"]["nape"]["pred_only_bins"] == 0
    assert res["zones"]["front"]["ref_only_bins"] == 0
    assert res["all"]["ref_only_bins"] == sum(z["ref_only_bins"] for z in res["zones"].values())

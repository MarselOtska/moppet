"""Comparing a candidate run with a baseline run of the same case, view by view."""

from __future__ import annotations

import pytest

from moppet.hairbench.compare import compare_runs


def _run(ious: dict[str, float], skins: dict[str, float], fit: list[str]) -> dict:
    return {
        "fit_views": fit,
        "per_view": {v: {"masks": {"hair_iou": {"num": 0, "den": 1, "value": ious[v]}, "skin_false_hair": {"num": 0, "den": 1, "value": skins[v]}, "hair_outside_target": {"num": 0, "den": 1, "value": 0.1}}} for v in ious},
    }


BASE = _run({"front": 0.80, "side": 0.85, "rear": 0.70}, {"front": 0.01, "side": 0.02, "rear": 0.30}, ["front", "side"])
CAND = _run({"front": 0.83, "side": 0.84, "rear": 0.76}, {"front": 0.01, "side": 0.02, "rear": 0.20}, ["front", "side"])


def test_compare_lists_every_view_with_its_change_and_whether_the_fit_saw_it() -> None:
    cmp = compare_runs(BASE, CAND, noise=0.015)

    rows = {r["view"]: r for r in cmp["views"]}
    assert rows["front"]["seen"] is True and rows["rear"]["seen"] is False
    assert rows["front"]["hair_iou"]["delta"] == pytest.approx(0.03)
    assert rows["rear"]["skin_false_hair"]["delta"] == pytest.approx(-0.10)


def test_changes_inside_the_noise_band_are_not_called_wins_or_losses() -> None:
    cmp = compare_runs(BASE, CAND, noise=0.015)

    assert cmp["hair_iou"]["improved_views"] == ["front", "rear"]
    assert cmp["hair_iou"]["regressed_views"] == []
    assert cmp["hair_iou"]["within_noise_views"] == ["side"]
    assert cmp["hair_iou"]["seen_mean_delta"] == pytest.approx(0.01)
    assert cmp["hair_iou"]["unseen_mean_delta"] == pytest.approx(0.06)


def test_a_candidate_fitted_on_other_views_than_the_baseline_is_refused() -> None:
    other = _run({"front": 0.8, "side": 0.8, "rear": 0.8}, {"front": 0, "side": 0, "rear": 0}, ["front"])

    with pytest.raises(ValueError, match="different fit views"):
        compare_runs(BASE, other, noise=0.015)


def test_spread_of_repeats_is_the_range_of_every_view_and_the_largest_of_them() -> None:
    from moppet.hairbench.compare import run_spread

    repeats = [
        _run({"front": 0.800, "side": 0.850, "rear": 0.700}, {"front": 0.01, "side": 0.02, "rear": 0.30}, ["front", "side"]),
        _run({"front": 0.803, "side": 0.867, "rear": 0.690}, {"front": 0.01, "side": 0.02, "rear": 0.33}, ["front", "side"]),
        _run({"front": 0.801, "side": 0.859, "rear": 0.715}, {"front": 0.01, "side": 0.02, "rear": 0.31}, ["front", "side"]),
    ]

    sp = run_spread(repeats)

    assert sp["n_runs"] == 3
    assert sp["views"]["side"]["hair_iou"]["range"] == pytest.approx(0.017)
    assert sp["views"]["side"]["hair_iou"]["min"] == 0.850 and sp["views"]["side"]["hair_iou"]["max"] == 0.867
    assert sp["views"]["rear"]["hair_iou"]["mean"] == pytest.approx((0.700 + 0.690 + 0.715) / 3)
    assert sp["max_range"]["hair_iou"] == pytest.approx(0.025) and sp["max_range_view"]["hair_iou"] == "rear"
    assert sp["max_range"]["skin_false_hair"] == pytest.approx(0.03)


def test_spread_needs_at_least_three_runs_of_the_same_fit_views() -> None:
    from moppet.hairbench.compare import run_spread

    with pytest.raises(ValueError, match="at least 3"):
        run_spread([BASE, CAND])
    other = _run({"front": 0.8, "side": 0.8, "rear": 0.7}, {"front": 0.0, "side": 0.0, "rear": 0.3}, ["front"])
    with pytest.raises(ValueError, match="different fit views"):
        run_spread([BASE, CAND, other])


def test_repeats_are_compared_by_whether_their_ranges_separate() -> None:
    from moppet.hairbench.compare import compare_repeats

    def three(front, side, rear):
        return [_run({"front": f, "side": s, "rear": r}, {"front": 0.01, "side": 0.02, "rear": 0.3}, ["front", "side"]) for f, s, r in zip(front, side, rear)]

    base = three((0.800, 0.803, 0.801), (0.850, 0.867, 0.859), (0.70, 0.69, 0.715))
    cand = three((0.830, 0.829, 0.834), (0.860, 0.870, 0.852), (0.66, 0.68, 0.675))

    cmp = compare_repeats(base, cand)

    rows = {r["view"]: r["hair_iou"] for r in cmp["views"]}
    assert rows["front"]["verdict"] == "better"            # every candidate repeat beats every baseline repeat
    assert rows["side"]["verdict"] == "overlapping"        # means differ by 0.002, ranges overlap
    assert rows["rear"]["verdict"] == "worse"
    assert rows["front"]["delta_of_means"] == pytest.approx((0.830 + 0.829 + 0.834) / 3 - (0.800 + 0.803 + 0.801) / 3)
    assert rows["front"]["gap"] == pytest.approx(0.829 - 0.803)
    assert cmp["hair_iou"] == {"better_views": ["front"], "worse_views": ["rear"], "overlapping_views": ["side"]}


def test_single_runs_are_compared_only_against_a_stated_or_measured_spread() -> None:
    from moppet.hairbench.compare import single_run_noise

    assert single_run_noise(0.02, None) == 0.02
    assert single_run_noise(None, {"max_range": {"hair_iou": 0.017}}) == 0.017
    assert single_run_noise(0.03, {"max_range": {"hair_iou": 0.017}}) == 0.03      # a stated band wins
    with pytest.raises(ValueError, match="spread"):
        single_run_noise(None, None)

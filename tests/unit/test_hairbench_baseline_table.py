"""Baseline table: per-view rows from legacy reports, per-split means and reported-vs-replayed deltas."""

from __future__ import annotations

import pytest

from moppet.hairbench.baseline_table import aggregate_by_split, compare_sources, rows_from_legacy_report

REPORT = {
    "elapsed_s": 5.0,
    "track1_train4": {"hair_iou": 0.99},
    "track1_per_view": {
        "front": {"hair_iou": 0.80, "skin_bleed_pct": 1.0},
        "side": {"hair_iou": 0.90, "skin_bleed_pct": 3.0},
        "rear": {"hair_iou": 0.70, "skin_bleed_pct": 60.0},
    },
    "track3_per_view": {"front": {"hair_iou": 0.5}},
}


def _rows(source: str = "reported", report: dict = REPORT) -> list[dict]:
    return rows_from_legacy_report(report, run="demo", source=source, fit_views=["front", "side"], dev_validation_views=["rear"])


def test_rows_name_the_backend_view_split_and_metric_of_every_number() -> None:
    rows = _rows()

    assert {"run": "demo", "source": "reported", "track": "cycles", "view": "rear", "split": "dev_validation", "metric": "skin_bleed_pct", "value": 60.0} in rows
    assert {"run": "demo", "source": "reported", "track": "bishop", "view": "front", "split": "fit", "metric": "hair_iou", "value": 0.5} in rows
    assert len(rows) == 7
    assert not any(r["view"] == "train4" or r["metric"] == "elapsed_s" for r in rows)


def test_a_view_named_in_neither_split_is_an_error_not_a_silent_guess() -> None:
    with pytest.raises(ValueError, match="neither"):
        rows_from_legacy_report(REPORT, run="demo", source="reported", fit_views=["front"], dev_validation_views=["rear"])


def test_split_means_are_computed_from_the_per_view_rows_and_keep_the_view_count() -> None:
    agg = {(a["track"], a["split"], a["metric"]): a for a in aggregate_by_split(_rows())}

    fit = agg[("cycles", "fit", "skin_bleed_pct")]
    assert fit["mean"] == pytest.approx(2.0) and fit["n_views"] == 2 and fit["worst_view"] == "side"
    dev = agg[("cycles", "dev_validation", "skin_bleed_pct")]
    assert dev["mean"] == pytest.approx(60.0) and dev["n_views"] == 1
    iou = agg[("cycles", "fit", "hair_iou")]
    assert iou["mean"] == pytest.approx(0.85) and iou["worst_view"] == "front" and iou["worst"] == pytest.approx(0.80)


def test_compare_sources_reports_the_difference_per_view_metric() -> None:
    replay = {"track1_per_view": {"front": {"hair_iou": 0.82, "skin_bleed_pct": 1.0}, "side": {"hair_iou": 0.90, "skin_bleed_pct": 3.5}, "rear": {"hair_iou": 0.65, "skin_bleed_pct": 60.0}}}
    rows = _rows() + _rows("replay:r1", replay)

    cmp_rows = compare_sources(rows, "reported", "replay:r1")

    by = {(c["track"], c["view"], c["metric"]): c for c in cmp_rows if not c["only_in"]}
    assert by[("cycles", "front", "hair_iou")]["delta"] == pytest.approx(0.02)
    assert by[("cycles", "rear", "hair_iou")]["delta"] == pytest.approx(-0.05)
    assert by[("cycles", "front", "skin_bleed_pct")]["delta"] == pytest.approx(0.0)
    assert ("bishop", "front", "hair_iou") not in by
    assert [c for c in cmp_rows if c["only_in"]] == [
        {"run": "demo", "track": "bishop", "view": "front", "split": "fit", "metric": "hair_iou", "a": 0.5, "b": None, "delta": None, "only_in": "reported"}
    ]

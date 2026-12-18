"""Collecting the /goal 00 baseline table from stored reports and re-render reports."""

from __future__ import annotations

import json
from pathlib import Path

from moppet.hairbench.baseline_collect import collect_baseline_rows, reproduction_summary


def _layout(tmp_path: Path) -> tuple[dict, Path, Path]:
    stored = tmp_path / "stored"
    runs = tmp_path / "runs"
    (stored / "demo").mkdir(parents=True)
    report = {
        "track1_per_view": {"front": {"hair_iou": 0.80}, "rear": {"hair_iou": 0.70}},
        "track2_per_view": {"front": {"hair_iou": 0.90}, "rear": {"hair_iou": 0.60}},
    }
    (stored / "demo" / "demo_report.json").write_text(json.dumps(report))
    (runs / "rr" / "demo").mkdir(parents=True)
    rer = {"cylindrical": {"per_view": {
        "front": {"legacy_metrics": {"hair_iou": 0.9001}, "reported": {"hair_iou": 0.90}, "abs_delta": {"hair_iou": 0.0001}, "mean_abs_level_diff": 0.01},
        "rear": {"legacy_metrics": {"hair_iou": 0.60}, "reported": {"hair_iou": 0.60}, "abs_delta": {"hair_iou": 0.0}, "mean_abs_level_diff": 0.02},
    }, "worst_abs_delta": {"hair_iou": 0.0001}, "worst_mean_abs_level_diff": 0.02}}
    (runs / "rr" / "demo" / "rerender_report.json").write_text(json.dumps(rer))
    spec = {"runs": {"demo": {"report": "demo_report.json", "fit_views": ["front"], "dev_validation_views": ["rear"]}}}
    return spec, stored, runs


def test_rows_cover_reported_and_rerendered_sources_with_splits(tmp_path: Path) -> None:
    spec, stored, runs = _layout(tmp_path)

    rows = collect_baseline_rows(spec, stored_root=stored, rerender_root=runs / "rr")

    assert {"run": "demo", "source": "reported", "track": "gaussian", "view": "rear", "split": "dev_validation", "metric": "hair_iou", "value": 0.60} in rows
    assert {"run": "demo", "source": "rerendered", "track": "gaussian", "view": "front", "split": "fit", "metric": "hair_iou", "value": 0.9001} in rows
    assert not any(r["source"] == "rerendered" and r["track"] == "cycles" for r in rows)   # no Cycles re-render was made


def test_reproduction_summary_gives_the_worst_difference_per_run_and_backend(tmp_path: Path) -> None:
    spec, stored, runs = _layout(tmp_path)
    rows = collect_baseline_rows(spec, stored_root=stored, rerender_root=runs / "rr")

    summary = reproduction_summary(rows)

    s = {(x["run"], x["track"]): x for x in summary}
    assert s[("demo", "gaussian")]["n_values_compared"] == 2
    assert abs(s[("demo", "gaussian")]["worst_abs_delta"]["hair_iou"] - 0.0001) < 1e-9
    assert s[("demo", "cycles")]["n_values_compared"] == 0
    assert s[("demo", "cycles")]["status"] == "not re-rendered"
    assert s[("demo", "gaussian")]["status"] == "re-rendered"

"""The legacy per-view metric, recomputed from the stored renders, must reproduce the stored report.

This separates two questions that a replay mixes together: "does the metric code still give the reported
number for the reported image" (checked here, no GPU) and "does the pipeline still produce that image".
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from moppet.core.paths import package_root
from moppet.hairbench.legacy_eval import recompute_track1_from_stored

ROOT = package_root()
STORE = ROOT / "benchmarks" / "hair" / "data" / "stored_baseline"
ENGINE = ROOT / "out" / "hair_v3_engine"

CASES = {
    "vela_iter5": (
        ENGINE / "vela" / "04b_run_vela_v3_iter5_360_perfection.py",
        ROOT / "out" / "hair_v2_vela" / "00_base" / "step0_report.json",
        "vela_v3_iter5_report.json",
    ),
    "thorbo_iter2": (
        ENGINE / "thorbo" / "01_run_thorbo_v3_tracks123.py",
        ENGINE / "thorbo" / "00_base" / "step0_report.json",
        "thorbo_iter2_report.json",
    ),
}


@pytest.mark.parametrize("run", sorted(CASES))
def test_track1_metrics_recomputed_from_stored_renders_equal_the_stored_report(run: str) -> None:
    driver, step0, report_name = CASES[run]
    stored = STORE / run
    if not (stored / report_name).exists() or not driver.exists():
        pytest.skip("frozen baseline store not present in this checkout (run `hairbench freeze`)")
    reported = json.loads((stored / report_name).read_text(encoding="utf-8"))["track1_per_view"]

    recomputed = recompute_track1_from_stored(driver, step0, stored / "02_track1_cycles", list(reported))

    assert recomputed == reported

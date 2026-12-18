"""Re-rendering the stored legacy state through the Gaussian tracks must reproduce the stored images and report.

Needs the frozen baseline store and a CUDA device, and renders 125,000 strands in ten views: it runs only
when ``MOPPET_RUN_GPU_INTEGRATION=1`` (``hairbench rerender-stored`` is the same check as a command).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from moppet.core.paths import package_root
from moppet.hairbench.legacy_render import rerender_stored_gaussian_tracks

ROOT = package_root()
PARAMS = ROOT / "benchmarks" / "hair" / "manifests" / "legacy_render_params.json"
STORE = ROOT / "benchmarks" / "hair" / "data" / "stored_baseline"


@pytest.mark.gpu
@pytest.mark.parametrize("run", ["vela_iter5", "thorbo_iter2"])
def test_stored_state_rerendered_through_both_gaussian_tracks_matches_stored_images_and_report(run: str, tmp_path: Path) -> None:
    if os.environ.get("MOPPET_RUN_GPU_INTEGRATION") != "1":
        pytest.skip("opt-in GPU integration test: set MOPPET_RUN_GPU_INTEGRATION=1")
    if not torch.cuda.is_available() or not (STORE / run).exists():
        pytest.skip("needs the frozen baseline store and a CUDA device")
    params = json.loads(PARAMS.read_text(encoding="utf-8"))["runs"][run]

    res = rerender_stored_gaussian_tracks(run, params, STORE / run, tmp_path)

    for track in ("cylindrical", "bishop"):
        t = res[track]
        assert set(t["per_view"]) == set(json.loads((ROOT / params["case"]).read_text())["views"])
        # 8-bit images: the stored state keeps colour/opacity as float16, so a level or so of difference is expected.
        assert t["worst_mean_abs_level_diff"] < 1.5, (track, t["worst_mean_abs_level_diff"])
        assert t["worst_abs_delta"]["hair_iou"] < 0.004, (track, t["worst_abs_delta"])
        assert t["worst_abs_delta"]["skin_bleed_pct"] < 0.25, (track, t["worst_abs_delta"])

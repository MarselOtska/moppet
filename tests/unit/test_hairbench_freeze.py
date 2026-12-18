"""Freeze plan for the legacy hair baselines: which roots map where and what gets seeded."""

from __future__ import annotations

import json
from pathlib import Path

from moppet.hairbench.freeze import build_freeze_plan, run_freeze


def _spec(live: Path, comfy: Path) -> dict:
    return {
        "live_root": str(live),
        "external_roots": {"comfy_input_characters": str(comfy)},
        "runs": {
            "demo_iter1": {
                "driver": "out/engine/demo/01_run.py",
                "argv": ["--iter-name", "demo_iter1"],
                "output_dir": "out/engine/demo_iter1",
                "inputs": ["out/base/step0_report.json", "out/base/scalp.npz"],
            }
        },
    }


def _make_live(tmp_path: Path) -> tuple[Path, Path]:
    live = tmp_path / "live"
    comfy = tmp_path / "comfy" / "characters"
    (live / "out" / "base").mkdir(parents=True)
    (live / "out" / "engine" / "demo").mkdir(parents=True)
    (live / "out" / "engine" / "demo_iter1").mkdir(parents=True)
    (comfy / "demo").mkdir(parents=True)
    ref = comfy / "demo" / "front.png"
    ref.write_bytes(b"PNG-front")
    (live / "out" / "base" / "scalp.npz").write_bytes(b"scalp")
    (live / "out" / "base" / "step0_report.json").write_text(json.dumps({"image_path": str(ref)}), encoding="utf-8")
    (live / "out" / "engine" / "demo" / "01_run.py").write_text(f'ROOT = Path(r"{live}")\n', encoding="utf-8")
    (live / "out" / "engine" / "demo_iter1" / "report.json").write_text('{"hair_iou": 0.5}', encoding="utf-8")
    (live / "out" / "engine" / "demo_iter1" / "strands.npz").write_bytes(b"stored strands")
    return live, comfy


def test_freeze_plan_maps_the_live_root_to_the_worktree_and_stored_outputs_to_the_data_store(tmp_path: Path) -> None:
    live, comfy = _make_live(tmp_path)
    wt = tmp_path / "wt"

    plan = build_freeze_plan(_spec(live, comfy), wt)

    pm = plan.prefix_map
    assert pm.map_path(live / "out" / "base" / "scalp.npz") == wt / "out" / "base" / "scalp.npz"
    assert pm.map_path(comfy / "demo" / "front.png") == wt / "out" / "_external" / "comfy_input_characters" / "demo" / "front.png"
    assert (
        pm.map_path(live / "out" / "engine" / "demo_iter1" / "report.json")
        == wt / "benchmarks" / "hair" / "data" / "stored_baseline" / "demo_iter1" / "report.json"
    )
    assert set(plan.seeds) == {
        live / "out" / "engine" / "demo" / "01_run.py",
        live / "out" / "base" / "step0_report.json",
        live / "out" / "base" / "scalp.npz",
        live / "out" / "engine" / "demo_iter1",
    }


def test_run_freeze_mirrors_inputs_and_keeps_the_replay_output_folder_empty(tmp_path: Path) -> None:
    live, comfy = _make_live(tmp_path)
    wt = tmp_path / "wt"

    man = run_freeze(_spec(live, comfy), wt)

    assert (wt / "out" / "_external" / "comfy_input_characters" / "demo" / "front.png").read_bytes() == b"PNG-front"
    assert f'ROOT = Path(r"{wt}")' in (wt / "out" / "engine" / "demo" / "01_run.py").read_text(encoding="utf-8")
    assert (wt / "benchmarks" / "hair" / "data" / "stored_baseline" / "demo_iter1" / "strands.npz").read_bytes() == b"stored strands"
    assert not (wt / "out" / "engine" / "demo_iter1").exists()
    assert man["runs"]["demo_iter1"]["driver"] == str(wt / "out" / "engine" / "demo" / "01_run.py")
    assert man["runs"]["demo_iter1"]["output_dir"] == str(wt / "out" / "engine" / "demo_iter1")
    assert man["runs"]["demo_iter1"]["stored_baseline_dir"] == str(wt / "benchmarks" / "hair" / "data" / "stored_baseline" / "demo_iter1")
    assert man["mirror"]["missing"] == [] and man["problems"] == []


def test_run_freeze_lists_absolute_paths_that_still_point_outside_the_mirror(tmp_path: Path) -> None:
    live, comfy = _make_live(tmp_path)
    drv = live / "out" / "engine" / "demo" / "01_run.py"
    drv.write_text(drv.read_text(encoding="utf-8") + 'ART = Path(r"C:\\Users\\someone\\.tool\\brain\\abc")\n', encoding="utf-8")
    wt = tmp_path / "wt"

    man = run_freeze(_spec(live, comfy), wt)

    leaks = {Path(k).name: v for k, v in man["unmapped_absolute_paths"].items()}
    assert leaks == {"01_run.py": ["C:\\Users\\someone\\.tool\\brain\\abc"]}


def _freeze_with_driver_line(tmp_path: Path, line: str, **spec_extra) -> dict:
    live, comfy = _make_live(tmp_path)
    drv = live / "out" / "engine" / "demo" / "01_run.py"
    drv.write_text(drv.read_text(encoding="utf-8") + line + "\n", encoding="utf-8")
    return run_freeze({**_spec(live, comfy), **spec_extra}, tmp_path / "wt")


def test_a_driver_that_names_a_path_outside_the_mirror_fails_the_freeze(tmp_path: Path) -> None:
    from moppet.hairbench.freeze import freeze_failures

    man = _freeze_with_driver_line(tmp_path, 'TEX = r"D:\\textures\\hair.png"')

    assert any("D:\\textures\\hair.png" in f for f in freeze_failures(man))


def test_an_outside_path_the_spec_explicitly_allows_does_not_fail_the_freeze(tmp_path: Path) -> None:
    from moppet.hairbench.freeze import freeze_failures

    man = _freeze_with_driver_line(tmp_path, 'BLENDER = r"C:\\Program Files\\Blender Foundation"', allowed_outside_paths=["C:\\Program Files\\Blender Foundation"])

    assert freeze_failures(man) == []
    assert man["allowed_outside_paths_found"] == ["C:\\Program Files\\Blender Foundation"]


def test_a_driver_that_climbs_out_of_the_live_folder_fails_the_freeze(tmp_path: Path) -> None:
    from moppet.hairbench.freeze import freeze_failures

    live = tmp_path / "live"
    man = _freeze_with_driver_line(tmp_path, f'OTHER = r"{live}\\out\\..\\..\\elsewhere\\x.npz"')

    assert len(freeze_failures(man)) == 1 and "elsewhere" in freeze_failures(man)[0]

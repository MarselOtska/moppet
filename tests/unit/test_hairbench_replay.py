"""Replaying a frozen legacy driver: outputs are collected per run id, logs are timestamped, failures are recorded."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import pytest

from moppet.hairbench.replay import changed_files, code_state, require_clean_code, require_successful_replay, run_replay

_DRIVER = """
import sys, time
from pathlib import Path
OUT = Path(r"{out}")
ART = Path(r"{art}")
OUT.mkdir(parents=True, exist_ok=True)
print("[Demo] building volume", flush=True)
time.sleep(0.05)
(OUT / "report.json").write_text('{{"argv": ' + repr(sys.argv[1:]).replace("'", '"') + '}}')
(ART / "sheet.txt").write_text("sheet")
print("[Demo] done", flush=True)
sys.exit({rc})
"""


def _freeze_manifest(tmp_path: Path, rc: int = 0) -> dict:
    wt = tmp_path / "wt"
    out = wt / "out" / "engine" / "demo_iter1"
    art = wt / "out" / "_external" / "tool_brain" / "abc-123"
    drv = wt / "out" / "engine" / "demo" / "01_run.py"
    drv.parent.mkdir(parents=True)
    drv.write_text(_DRIVER.format(out=out, art=art, rc=rc), encoding="utf-8")
    return {
        "worktree_root": str(wt),
        "runs": {"demo_iter1": {"driver": str(drv), "argv": ["--iter-name", "demo_iter1"], "output_dir": str(out)}},
    }


def test_replay_collects_the_driver_outputs_under_the_run_id(tmp_path: Path) -> None:
    man = _freeze_manifest(tmp_path)
    wt = Path(man["worktree_root"])

    status = run_replay(man, "demo_iter1", "baseline-00-r1")

    run_dir = wt / "benchmarks" / "hair" / "runs" / "baseline-00-r1" / "demo_iter1"
    assert status["returncode"] == 0
    assert json.loads((run_dir / "output" / "report.json").read_text())["argv"] == ["--iter-name", "demo_iter1"]
    assert not Path(man["runs"]["demo_iter1"]["output_dir"]).exists()
    assert json.loads((run_dir / "status.json").read_text())["returncode"] == 0
    assert status["elapsed_s"] > 0.0


def test_replay_log_lines_carry_elapsed_time_stamps(tmp_path: Path) -> None:
    man = _freeze_manifest(tmp_path)

    run_replay(man, "demo_iter1", "r1")

    log = (Path(man["worktree_root"]) / "benchmarks" / "hair" / "runs" / "r1" / "demo_iter1" / "log.txt").read_text()
    stamped = [ln for ln in log.splitlines() if "[Demo]" in ln]
    assert len(stamped) == 2
    t = [float(re.match(r"\[ *([0-9.]+)s\] ", ln).group(1)) for ln in stamped]
    assert t[1] >= t[0] + 0.04


def test_replay_creates_the_external_folder_a_driver_copies_its_sheet_into(tmp_path: Path) -> None:
    man = _freeze_manifest(tmp_path)

    run_replay(man, "demo_iter1", "r1")

    assert (Path(man["worktree_root"]) / "out" / "_external" / "tool_brain" / "abc-123" / "sheet.txt").read_text() == "sheet"


def test_replay_refuses_to_start_when_the_output_folder_already_holds_a_run(tmp_path: Path) -> None:
    man = _freeze_manifest(tmp_path)
    out = Path(man["runs"]["demo_iter1"]["output_dir"])
    out.mkdir(parents=True)
    (out / "left_over.txt").write_text("previous run")

    with pytest.raises(RuntimeError, match="already exists"):
        run_replay(man, "demo_iter1", "r1")
    assert (out / "left_over.txt").read_text() == "previous run"


def test_replay_refuses_to_reuse_a_run_id(tmp_path: Path) -> None:
    man = _freeze_manifest(tmp_path)
    run_replay(man, "demo_iter1", "r1")

    with pytest.raises(RuntimeError, match="run id"):
        run_replay(man, "demo_iter1", "r1")


def test_a_failing_driver_is_recorded_and_its_partial_outputs_are_kept_apart_from_complete_ones(tmp_path: Path) -> None:
    man = _freeze_manifest(tmp_path, rc=3)

    status = run_replay(man, "demo_iter1", "r1")

    run_dir = Path(man["worktree_root"]) / "benchmarks" / "hair" / "runs" / "r1" / "demo_iter1"
    assert status["returncode"] == 3
    assert (run_dir / "output_incomplete" / "report.json").exists()
    assert not (run_dir / "output").exists()
    assert not Path(man["runs"]["demo_iter1"]["output_dir"]).exists()
    assert json.loads((run_dir / "status.json").read_text())["returncode"] == 3


def test_a_failed_or_timed_out_replay_cannot_be_used_as_a_result(tmp_path: Path) -> None:
    good = _freeze_manifest(tmp_path / "a")
    bad = _freeze_manifest(tmp_path / "b", rc=3)
    run_replay(good, "demo_iter1", "r1")
    run_replay(bad, "demo_iter1", "r1")
    runs = Path("benchmarks") / "hair" / "runs" / "r1" / "demo_iter1"

    assert require_successful_replay(Path(good["worktree_root"]) / runs)["returncode"] == 0
    with pytest.raises(RuntimeError, match="returncode 3"):
        require_successful_replay(Path(bad["worktree_root"]) / runs)


_SILENT_DRIVER = """
import subprocess, sys, time
from pathlib import Path
OUT = Path(r"{out}")
OUT.mkdir(parents=True, exist_ok=True)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
(OUT / "child.pid").write_text(str(child.pid))
print("[Demo] started, now silent", flush=True)
time.sleep(120)
"""


def test_a_driver_that_goes_silent_is_stopped_at_the_timeout_together_with_the_processes_it_started(tmp_path: Path) -> None:
    psutil = pytest.importorskip("psutil")
    man = _freeze_manifest(tmp_path)
    Path(man["runs"]["demo_iter1"]["driver"]).write_text(_SILENT_DRIVER.format(out=man["runs"]["demo_iter1"]["output_dir"]), encoding="utf-8")

    t0 = time.perf_counter()
    status = run_replay(man, "demo_iter1", "r1", timeout_s=3.0)
    waited = time.perf_counter() - t0

    run_dir = Path(man["worktree_root"]) / "benchmarks" / "hair" / "runs" / "r1" / "demo_iter1"
    assert status["timed_out"] is True
    assert waited < 30.0
    child = int((run_dir / "output_incomplete" / "child.pid").read_text())
    deadline = time.perf_counter() + 10.0
    while psutil.pid_exists(child) and time.perf_counter() < deadline:
        time.sleep(0.2)
    assert not psutil.pid_exists(child)
    with pytest.raises(RuntimeError, match="timed out"):
        require_successful_replay(run_dir)


def _git_repo(path: Path) -> None:
    def git(*a: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=path, check=True, capture_output=True)

    (path / "src" / "pkg").mkdir(parents=True)
    (path / "src" / "pkg" / "engine.py").write_text("STEP = 1\n", encoding="utf-8")
    (path / "notes.txt").write_text("not code\n", encoding="utf-8")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "init")


def test_the_code_state_names_the_commit_the_modified_source_files_and_a_hash_of_every_source_file(tmp_path: Path) -> None:
    _git_repo(tmp_path)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()

    clean = code_state(tmp_path, source_dirs=("src",))
    (tmp_path / "src" / "pkg" / "engine.py").write_text("STEP = 2\n", encoding="utf-8")
    (tmp_path / "src" / "pkg" / "new_module.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("edited, but not code\n", encoding="utf-8")
    edited = code_state(tmp_path, source_dirs=("src",))

    assert clean["commit"] == head and clean["modified_tracked"] == [] and clean["untracked"] == []
    assert edited["modified_tracked"] == ["src/pkg/engine.py"]
    assert edited["untracked"] == ["src/pkg/new_module.py"]
    assert clean["files_sha256"]["src/pkg/engine.py"] != edited["files_sha256"]["src/pkg/engine.py"]
    assert changed_files(clean, edited) == ["src/pkg/engine.py", "src/pkg/new_module.py"]


def test_modified_tracked_source_is_refused_unless_explicitly_allowed(tmp_path: Path) -> None:
    _git_repo(tmp_path)
    require_clean_code(code_state(tmp_path, source_dirs=("src",)))
    (tmp_path / "src" / "pkg" / "engine.py").write_text("STEP = 2\n", encoding="utf-8")
    state = code_state(tmp_path, source_dirs=("src",))

    with pytest.raises(RuntimeError, match="src/pkg/engine.py"):
        require_clean_code(state)
    require_clean_code(state, allow_dirty=True)


_EDITING_DRIVER = """
import sys
from pathlib import Path
OUT = Path(r"{out}")
OUT.mkdir(parents=True, exist_ok=True)
Path(r"{engine}").write_text("STEP = 99\\n")
(OUT / "report.json").write_text("{{}}")
"""


def test_the_replay_status_records_the_code_it_ran_on_and_any_source_file_edited_while_it_ran(tmp_path: Path) -> None:
    code = tmp_path / "code"
    code.mkdir()
    _git_repo(code)
    quiet = _freeze_manifest(tmp_path / "a")
    noisy = _freeze_manifest(tmp_path / "b")
    Path(noisy["runs"]["demo_iter1"]["driver"]).write_text(
        _EDITING_DRIVER.format(out=noisy["runs"]["demo_iter1"]["output_dir"], engine=code / "src" / "pkg" / "engine.py"), encoding="utf-8"
    )

    first = run_replay(quiet, "demo_iter1", "r1", code_root=code, source_dirs=("src",))
    second = run_replay(noisy, "demo_iter1", "r1", code_root=code, source_dirs=("src",))

    assert len(first["code"]["commit"]) == 40 and first["code"]["modified_tracked"] == []
    assert first["code"]["changed_during_run"] == []
    assert second["code"]["changed_during_run"] == ["src/pkg/engine.py"]


def test_external_folders_are_created_only_from_code_and_only_inside_the_mirror(tmp_path: Path) -> None:
    from moppet.hairbench.replay import _ensure_external_dirs

    wt = tmp_path / "wt"
    ext = wt / "out" / "_external"
    text = (
        f'# old note: Path(r"{ext}\\from_comment")\n'
        f'A = Path(r"{ext}\\tool\\sheets")\n'
        f'B = Path(r"{ext}\\..\\..\\..\\escaped")\n'
    )

    _ensure_external_dirs(text, wt)

    assert (ext / "tool" / "sheets").is_dir()
    assert not (ext / "from_comment").exists()
    assert not (tmp_path / "escaped").exists()


def test_a_new_source_file_that_was_never_committed_is_refused_too(tmp_path: Path) -> None:
    _git_repo(tmp_path)
    (tmp_path / "src" / "pkg" / "new_stage.py").write_text("X = 1\n", encoding="utf-8")
    state = code_state(tmp_path, source_dirs=("src",))

    with pytest.raises(RuntimeError, match="new_stage.py"):
        require_clean_code(state)
    require_clean_code(state, allow_dirty=True)

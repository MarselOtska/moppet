"""Replay one frozen legacy driver and collect what it wrote under a run id.

A frozen driver writes to the same relative place the original did (``out/.../<run>``), now inside this
checkout. After it exits, that folder is moved to ``benchmarks/hair/runs/<run_id>/<run_name>/output`` so
the next replay starts from an empty folder and two replays can be compared file by file.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import moppet
from moppet.hairbench._driver_launcher import GPU_PEAK_MARKER
from moppet.hairbench.envinfo import SOURCE_DIRS, changed_files, code_state, require_clean_code  # noqa: F401  (re-exported)
from moppet.hairbench.freeze import EXTERNAL_REL
from moppet.hairbench.mirror import _ABS_PATH_RE, sha256_file

RUNS_REL = Path("benchmarks") / "hair" / "runs"


def _ensure_external_dirs(driver_text: str, worktree_root: Path) -> None:
    """Create the mirrored external folders a driver's code names, so a copy into one does not fail.

    Comment lines are ignored, and a path is only created when, after normalising, it lies inside the
    mirror's external folder.
    """
    ext = os.path.normcase(os.path.normpath(str(worktree_root / EXTERNAL_REL)))
    code = "\n".join(line for line in driver_text.splitlines() if not line.lstrip().startswith("#"))
    for m in _ABS_PATH_RE.finditer(code):
        p = Path(os.path.normpath(m.group(1).replace("\\\\", "\\")))
        if os.path.normcase(str(p)).startswith(ext + os.sep) and p.suffix == "":
            p.mkdir(parents=True, exist_ok=True)


def _kill_tree(proc: subprocess.Popen) -> None:
    """Stop a driver and everything it started (Blender, helper processes)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


def _move_with_retry(src: Path, dst: Path, attempts: int = 20) -> None:
    for i in range(attempts):
        try:
            shutil.move(str(src), str(dst))
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(0.5)                                   # a just-stopped process may still hold a file


def require_successful_replay(run_dir: Path | str) -> dict:
    """The status of a finished replay; raises if it timed out or its driver failed."""
    run_dir = Path(run_dir)
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    if status.get("timed_out"):
        raise RuntimeError(f"replay {run_dir} timed out; its outputs are incomplete")
    if status.get("returncode") != 0:
        raise RuntimeError(f"replay {run_dir} ended with returncode {status.get('returncode')}; its outputs are incomplete")
    return status


def run_replay(
    freeze_manifest: dict,
    run_name: str,
    run_id: str,
    *,
    python_exe: str | None = None,
    timeout_s: float | None = None,
    code_root: Path | str | None = None,
    source_dirs: tuple[str, ...] = SOURCE_DIRS,
) -> dict:
    """Run one frozen driver. Outputs of a clean exit land in ``output``; those of a failed or timed-out run in ``output_incomplete``."""
    wt = Path(freeze_manifest["worktree_root"])
    run = freeze_manifest["runs"][run_name]
    driver = Path(run["driver"])
    out_dir = Path(run["output_dir"])
    run_dir = wt / RUNS_REL / run_id / run_name
    if run_dir.exists():
        raise RuntimeError(f"run id {run_id!r} already holds a {run_name} replay: {run_dir}")
    if out_dir.exists():
        raise RuntimeError(f"replay output folder already exists, refusing to mix runs: {out_dir}")

    _ensure_external_dirs(driver.read_text(encoding="utf-8"), wt)
    run_dir.mkdir(parents=True)
    env = dict(os.environ)
    src_dir = str(Path(moppet.__file__).resolve().parents[1])
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [python_exe or sys.executable, "-u", "-m", "moppet.hairbench._driver_launcher", str(driver), *run.get("argv", [])]
    code_root = Path(code_root) if code_root is not None else Path(src_dir).parent
    code_before = code_state(code_root, source_dirs=source_dirs)

    started = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    gpu_peak: dict = {}
    proc = subprocess.Popen(
        cmd, cwd=str(wt), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1, start_new_session=(os.name != "nt"),
    )
    log = open(run_dir / "log.txt", "w", encoding="utf-8")

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\r\n")
            if line.startswith(GPU_PEAK_MARKER):
                try:
                    gpu_peak.update(json.loads(line[len(GPU_PEAK_MARKER):]))
                except json.JSONDecodeError:
                    pass
            try:
                log.write(f"[{time.perf_counter() - t0:8.2f}s] {line}\n")
                log.flush()
            except ValueError:                                # log already closed after a timeout
                return

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    timed_out = False
    try:
        returncode = proc.wait(timeout=timeout_s)             # a silent driver is still stopped on time
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        returncode = proc.wait()
    reader.join(timeout=15.0)
    log.close()
    elapsed = time.perf_counter() - t0
    code_after = code_state(code_root, source_dirs=source_dirs)

    if out_dir.exists():
        _move_with_retry(out_dir, run_dir / ("output" if returncode == 0 and not timed_out else "output_incomplete"))
    status = {
        "run_name": run_name,
        "run_id": run_id,
        "driver": str(driver),
        "driver_sha256": sha256_file(driver),
        "argv": list(run.get("argv", [])),
        "command": cmd,
        "started_utc": started,
        "elapsed_s": round(elapsed, 2),
        "returncode": returncode,
        "timed_out": timed_out,
        "gpu_peak": gpu_peak,
        "code": {**code_before, "changed_during_run": changed_files(code_before, code_after)},
    }
    (run_dir / "status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    return status

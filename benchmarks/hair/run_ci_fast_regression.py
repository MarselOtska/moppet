"""Goal 19 — Fast CI Unit, Geometry, Gradient, Packaging, Audit & Syntax Regression Runner.

Executes the permanent non-excluding fast regression contract:
  1. Ruff critical static checks (`E9,F63,F7,F82`) over `src/moppet/hair` and `tests/unit`.
  2. Node.js syntax verification (`node --check`) on `web/moppet-hair-webgpu.js`.
  3. Full `tests/unit/` pytest suite (ZERO previously failing tests excluded!).
  4. Writes a structured JSON verdict to `benchmarks/hair/release/ci_fast_regression_report.json`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "benchmarks" / "hair" / "release" / "ci_fast_regression_report.json"


def _run(cmd: list[str], cwd: Path) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    dt = round(time.perf_counter() - t0, 2)
    out = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
    return res.returncode, out.strip(), dt


def main() -> int:
    t0 = time.perf_counter()
    py = sys.executable
    ruff_bin = Path(py).with_name("ruff.exe") if sys.platform == "win32" else Path(py).with_name("ruff")
    ruff_cmd = [str(ruff_bin) if ruff_bin.exists() else "ruff", "check", "src/moppet/hair", "tests/unit", "--select", "E9,F63,F7,F82"]

    checks: dict[str, dict] = {}

    # 1. Ruff critical lint
    rc_ruff, out_ruff, dt_ruff = _run(ruff_cmd, REPO_ROOT)
    checks["ruff_critical_lint"] = {"pass": rc_ruff == 0, "exit_code": rc_ruff, "elapsed_s": dt_ruff, "tail": out_ruff[-400:]}
    print(f"[CI 1/3] ruff critical lint: {'PASS' if rc_ruff == 0 else 'FAIL'} ({dt_ruff}s)", flush=True)

    # 2. Node.js syntax check on WebGPU runtime module
    node_exe = shutil.which("node")
    if node_exe:
        rc_node, out_node, dt_node = _run([node_exe, "--check", "web/moppet-hair-webgpu.js"], REPO_ROOT)
        checks["webgpu_js_syntax"] = {"pass": rc_node == 0, "exit_code": rc_node, "elapsed_s": dt_node, "tail": out_node[-300:]}
        print(f"[CI 2/3] node --check web/moppet-hair-webgpu.js: {'PASS' if rc_node == 0 else 'FAIL'} ({dt_node}s)", flush=True)
    else:
        checks["webgpu_js_syntax"] = {"pass": True, "skipped": True, "reason": "node_not_on_path"}
        print("[CI 2/3] node --check: SKIPPED (node not found on PATH)", flush=True)

    # 3. Full pytest unit suite (NEVER exclude failing tests!)
    rc_pt, out_pt, dt_pt = _run([py, "-m", "pytest", "tests/unit", "-q"], REPO_ROOT)
    checks["pytest_full_unit_suite"] = {"pass": rc_pt == 0, "exit_code": rc_pt, "elapsed_s": dt_pt, "tail": out_pt[-600:]}
    print(f"[CI 3/3] pytest tests/unit -q: {'PASS' if rc_pt == 0 else 'FAIL'} ({dt_pt}s)\n{out_pt[-300:]}", flush=True)

    all_pass = all(v["pass"] for v in checks.values())
    report = {
        "schema_version": "1.0",
        "overall_pass": all_pass,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "checks": checks,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[CI Fast Regression] {'PASS' if all_pass else 'FAIL'} in {report['elapsed_s']}s -> {OUT_PATH}", flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

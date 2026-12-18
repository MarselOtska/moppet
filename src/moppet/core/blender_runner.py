"""Headless Blender subprocess runner with strict JSON I/O contracts."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from moppet.core.paths import blender_scripts_dir, find_blender


class BlenderError(RuntimeError):
    """Raised when a headless Blender script fails."""


@dataclass
class BlenderResult:
    returncode: int
    stdout: str
    stderr: str
    payload: dict[str, Any]


def run_blender_script(
    script_name: str,
    config: dict[str, Any],
    work_dir: Path,
    *,
    factory_startup: bool = True,
    timeout_s: int = 300,
    blender_bin: Path | None = None,
) -> BlenderResult:
    """Execute a Blender script under moppet/blender/ in headless background mode."""
    exe = blender_bin or find_blender()
    if exe is None or not Path(exe).exists():
        raise BlenderError("Blender executable not found. Set MOPPET_BLENDER or install Blender.")

    script_path = Path(script_name)
    if not script_path.is_absolute():
        script_path = blender_scripts_dir() / script_name
    if not script_path.exists():
        raise BlenderError(f"Blender script not found: {script_path}")

    work_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = work_dir / f"_{script_path.stem}_in.json"
    out_path = work_dir / f"_{script_path.stem}_out.json"
    cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    if out_path.exists():
        out_path.unlink()

    cmd = [str(exe), "-b"]
    if factory_startup:
        cmd.append("--factory-startup")
    cmd += [
        "--python-exit-code",
        "1",
        "--python",
        str(script_path),
        "--",
        str(cfg_path),
        str(out_path),
    ]

    optix_cache = Path(__file__).resolve().parents[3] / "quality" / ".optix_cache"
    optix_cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("OPTIX_CACHE_PATH", str(optix_cache))

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=env,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-40:])
        raise BlenderError(
            f"Blender script {script_path.name} failed (exit {proc.returncode}):\n{tail}"
        )

    payload: dict[str, Any] = {}
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))

    return BlenderResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        payload=payload,
    )

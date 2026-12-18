"""Run the Blender strand-coverage oracle: unlit Cycles coverage of explicit strands in a given camera."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from moppet.core.paths import blender_scripts_dir, find_blender, package_root
from moppet.hairbench.camera import Camera

FIXTURE = Path("benchmarks") / "hair" / "fixtures" / "blender_strand_coverage_fixture.py"


def cycles_strand_coverage(
    strands: np.ndarray,
    cam: Camera,
    work_dir: Path | str,
    *,
    root_radius_m: float,
    tip_radius_m: float,
    samples: int = 256,
    timeout_s: int = 600,
) -> np.ndarray:
    """Fraction of each pixel covered by ``strands`` (N, P, 3) drawn as Cycles curves; float32 (H, W)."""
    blender = find_blender()
    if blender is None:
        raise RuntimeError("Blender not found")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    np.save(work_dir / "strands.npy", np.asarray(strands, dtype=np.float32))
    cfg = {
        "strands_npy": str(work_dir / "strands.npy"),
        "camera": {"K": cam.K.tolist(), "R": cam.R.tolist(), "t": cam.t.tolist(), "width": cam.width, "height": cam.height},
        "root_radius_m": float(root_radius_m), "tip_radius_m": float(tip_radius_m), "samples": int(samples),
        "hair_cycles_script": str(blender_scripts_dir() / "render_studio_hair_cycles.py"),
    }
    (work_dir / "in.json").write_text(json.dumps(cfg), encoding="utf-8")
    out_png = work_dir / "coverage.png"
    proc = subprocess.run(
        [str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(package_root() / FIXTURE), "--", str(work_dir / "in.json"), str(out_png)],
        capture_output=True, text=True, timeout=timeout_s,
    )
    if proc.returncode != 0 or not out_png.exists():
        raise RuntimeError("Blender oracle failed:\n" + proc.stdout[-1500:] + proc.stderr[-1500:])
    img = cv2.imread(str(out_png), cv2.IMREAD_UNCHANGED)
    return (img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)).reshape(cam.height, cam.width)

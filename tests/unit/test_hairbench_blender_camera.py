"""The Blender camera set up by the pipeline's own function lands points where the benchmark camera says.

Renders three small emissive spheres with Cycles on the CPU (a few seconds); skipped when Blender is absent.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from moppet.core.paths import blender_scripts_dir, find_blender, package_root
from moppet.hairbench.camera import Camera

FIXTURE = package_root() / "benchmarks" / "hair" / "fixtures" / "blender_camera_fixture.py"


def _look_at(center: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = (target - center) / np.linalg.norm(target - center)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    r = np.stack([x, np.cross(z, x), z])
    return r, -r @ center


@pytest.mark.gpu
def test_blender_renders_points_at_the_benchmark_cameras_continuous_image_coordinates(tmp_path: Path) -> None:
    blender = find_blender()
    if blender is None or not FIXTURE.exists():
        pytest.skip("Blender not installed")
    target = np.array([0.0, 0.0, 1.6])
    r, t = _look_at(np.array([0.35, -0.75, 1.72]), target)          # an oblique camera, off every axis
    cam = Camera(K=np.array([[420.0, 0, 133.25], [0, 420.0, 119.5], [0, 0, 1.0]]), R=r, t=t, width=256, height=256)
    points = np.array([[0.0, 0.0, 1.6], [0.09, 0.02, 1.66], [-0.08, -0.03, 1.52]])
    cfg = {
        "camera": {"K": cam.K.tolist(), "R": cam.R.tolist(), "t": cam.t.tolist(), "width": 256, "height": 256},
        "points": points.tolist(), "radius": 0.006,
        "studio_bald_script": str(blender_scripts_dir() / "render_studio_bald.py"),
    }
    (tmp_path / "in.json").write_text(json.dumps(cfg), encoding="utf-8")
    out_png = tmp_path / "spheres.png"

    proc = subprocess.run(
        [str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(FIXTURE), "--", str(tmp_path / "in.json"), str(out_png)],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0 and out_png.exists(), proc.stdout[-1500:] + proc.stderr[-1500:]

    img = cv2.imread(str(out_png), cv2.IMREAD_GRAYSCALE).astype(np.float64)
    assert img.shape == (256, 256)
    uv, _ = cam.project(points)
    jj, ii = np.mgrid[0:256, 0:256]
    for (u, v) in uv:
        win = (np.abs(ii + 0.5 - u) < 14) & (np.abs(jj + 0.5 - v) < 14)
        w = img * win
        assert w.sum() > 255 * 20, "sphere not found near its expected projection"
        cu, cv_ = (w * (ii + 0.5)).sum() / w.sum(), (w * (jj + 0.5)).sum() / w.sum()
        # Pixel (i, j) covers [i, i+1): its centre is i + 0.5. Under that convention Blender agrees with the camera model.
        assert (cu, cv_) == pytest.approx((u, v), abs=0.12)

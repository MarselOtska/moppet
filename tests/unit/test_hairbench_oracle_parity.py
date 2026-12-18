"""Unlit coverage oracles: Cycles curves and the calibrated Gaussian coverage render on the same tiny scenes.

Needs Blender (Cycles on the CPU, a few seconds per scene) and a CUDA device; skipped otherwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from moppet.core.paths import find_blender
from moppet.hairbench.camera import Camera
from moppet.hairbench.oracle import cycles_strand_coverage
from moppet.hairbench.render import CoverageSettings, render_strand_coverage

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(find_blender() is None or not torch.cuda.is_available(), reason="needs Blender and a CUDA device"),
]

F, Z, RES = 900.0, 0.6, 96
CAM = Camera(K=np.array([[F, 0, RES / 2], [0, F, RES / 2], [0, 0, 1.0]]), R=np.eye(3), t=np.zeros(3), width=RES, height=RES)
FAR = np.full((RES, RES), 10.0, np.float32)
RADIUS_M = 0.00010                                   # 0.1 mm: a thick human hair; 0.3 px wide here
WIDTH_PX = 2 * RADIUS_M * F / Z


def _fibre(x_m: float = 0.0, z: float = Z, vertical: bool = True, n: int = 41, half_len: float = 0.02) -> np.ndarray:
    s = np.linspace(-half_len, half_len, n)
    pts = np.stack([np.full_like(s, x_m), s, np.full_like(s, z)], axis=1) if vertical else np.stack([s, np.full_like(s, x_m), np.full_like(s, z)], axis=1)
    return pts.astype(np.float32)


def _gaussian(strands: np.ndarray) -> np.ndarray:
    return render_strand_coverage(strands, CAM, FAR, settings=CoverageSettings.physical(RADIUS_M, RADIUS_M))["alpha"]


def _cycles(strands: np.ndarray, tmp_path: Path) -> np.ndarray:
    return cycles_strand_coverage(strands, CAM, tmp_path, root_radius_m=RADIUS_M, tip_radius_m=RADIUS_M)


def test_a_single_straight_fibre_covers_its_physical_width_in_both_renderers(tmp_path: Path) -> None:
    strands = _fibre()[None]

    cyc, gau = _cycles(strands, tmp_path), _gaussian(strands)

    row = slice(40, 56)                                           # rows through the fibre's middle
    cyc_w, gau_w = float(cyc[row].sum(axis=1).mean()), float(gau[row].sum(axis=1).mean())
    assert cyc_w == pytest.approx(WIDTH_PX, rel=0.10)
    assert gau_w == pytest.approx(WIDTH_PX, rel=0.15)
    assert gau_w == pytest.approx(cyc_w, rel=0.20)


def test_two_crossed_fibres_cover_about_twice_one_fibre_in_both_renderers(tmp_path: Path) -> None:
    strands = np.stack([_fibre(z=Z), _fibre(z=Z + 0.004, vertical=False)])

    cyc, gau = _cycles(strands, tmp_path), _gaussian(strands)

    one = WIDTH_PX * (0.04 * F / Z)                               # width x length of one fibre, in px^2
    assert float(cyc.sum()) == pytest.approx(2 * one, rel=0.12)
    assert float(gau.sum()) == pytest.approx(float(cyc.sum()), rel=0.20)


def test_a_dense_lock_of_overlapping_fibres_saturates_alike(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    xs = rng.uniform(-0.0015, 0.0015, 120)                        # 120 fibres in a 3 mm wide band, spread over 6 mm in depth
    zs = Z + rng.uniform(0.0, 0.006, 120)
    strands = np.stack([_fibre(x_m=float(x), z=float(z)) for x, z in zip(xs, zs)])

    cyc, gau = _cycles(strands, tmp_path), _gaussian(strands)

    band = (slice(40, 56), slice(46, 50))                         # the middle of the band: 120 x 0.3 px over 4.5 px is opaque
    edge = (slice(40, 56), slice(40, 56))
    assert float(cyc[band].mean()) > 0.97
    assert float(gau[band].mean()) > 0.93
    assert float(gau[edge].sum(axis=1).mean()) == pytest.approx(float(cyc[edge].sum(axis=1).mean()), rel=0.20)

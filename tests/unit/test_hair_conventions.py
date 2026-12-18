"""Coordinate conventions the hair code relies on, pinned so a change cannot pass unnoticed."""

from __future__ import annotations

import numpy as np

from moppet.hair.canonical_scalp import cranial_points_to_canonical_uv, project_points_opencv
from moppet.hairbench.camera import Camera

HC = np.array([0.0, -0.06, 1.58])


def test_scalp_uv_puts_the_crown_at_the_centre_front_at_low_v_and_the_characters_left_at_high_u() -> None:
    crown, front, nape, left, right = (HC + d for d in ([0, 0, 0.1], [0, -0.1, 0.03], [0, 0.1, 0.03], [0.08, 0, 0.03], [-0.08, 0, 0.03]))

    uv = cranial_points_to_canonical_uv(np.array([crown, front, nape, left, right]), HC)

    np.testing.assert_allclose(uv[0], [0.5, 0.5], atol=1e-6)
    assert uv[1, 1] < 0.5 < uv[2, 1] and abs(uv[1, 0] - 0.5) < 1e-6      # face side (-Y) -> v < 0.5, nape -> v > 0.5
    assert uv[4, 0] < 0.5 < uv[3, 0] and abs(uv[3, 1] - 0.5) < 1e-6      # +X (character's left) -> u > 0.5
    assert uv.min() >= 0.0 and uv.max() <= 1.0


def test_scalp_uv_clips_low_nape_points_onto_the_border_so_they_are_no_longer_distinguishable() -> None:
    # Far enough below the head centre the map saturates: two nape points 3 cm apart get the same v = 1.
    low = np.array([HC + [0.0, 0.07, -0.12], HC + [0.0, 0.07, -0.15]])

    uv = cranial_points_to_canonical_uv(low, HC)

    assert uv[0, 1] == 1.0 and uv[1, 1] == 1.0


def test_the_engines_numpy_projection_and_the_benchmark_camera_are_the_same_model() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(a)
    r = q * np.sign(np.linalg.det(q))
    cam = Camera(K=np.array([[1500.0, 0, 380.0], [0, 1500.0, 390.0], [0, 0, 1.0]]), R=r, t=np.array([0.01, -0.02, 0.9]), width=768, height=768)
    pts = rng.normal(size=(20, 3)) * 0.05

    u, v, z = project_points_opencv(pts, cam.K, cam.R, cam.t)
    uv, z2 = cam.project(pts)

    np.testing.assert_allclose(np.stack([u, v], 1), uv, atol=1e-9)
    np.testing.assert_allclose(z, z2, atol=1e-12)

"""Depth-aware label masks rendered from mesh vertex sets (used for the visible-ear label)."""

from __future__ import annotations

import numpy as np

from moppet.hairbench.camera import Camera
from moppet.hairbench.labels import vertex_set_mask_in_view

CAM = Camera(K=np.array([[500.0, 0, 64.0], [0, 500.0, 64.0], [0, 0, 1.0]]), R=np.eye(3), t=np.zeros(3), width=128, height=128)


def _quad(z: float, half: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    verts = np.array([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]], np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    return verts, faces


def test_a_visible_patch_is_filled_where_it_projects() -> None:
    verts, faces = _quad(1.0)                                     # a 4 cm square 1 m away: 20 px wide
    depth = np.full((128, 128), 10.0, np.float32)
    depth[54:74, 54:74] = 1.0                                     # the bare render saw exactly this patch

    mask = vertex_set_mask_in_view(verts, faces, np.ones(4, bool), CAM, depth)

    assert mask.dtype == bool and mask.shape == (128, 128)
    assert mask[56:72, 56:72].all()
    assert 300 <= int(mask.sum()) <= 500                          # about 20 x 20 px
    assert not mask[:40].any() and not mask[:, :40].any()


def test_a_patch_hidden_behind_nearer_geometry_is_not_labelled() -> None:
    verts, faces = _quad(1.0)
    depth = np.full((128, 128), 0.90, np.float32)                 # something 10 cm nearer covers the whole image

    mask = vertex_set_mask_in_view(verts, faces, np.ones(4, bool), CAM, depth)

    assert not mask.any()


def test_only_faces_made_entirely_of_selected_vertices_are_drawn() -> None:
    verts, faces = _quad(1.0)
    depth = np.full((128, 128), 1.0, np.float32)
    selected = np.array([True, True, True, False])               # second triangle uses vertex 3: not selected

    mask = vertex_set_mask_in_view(verts, faces, selected, CAM, depth)

    full = vertex_set_mask_in_view(verts, faces, np.ones(4, bool), CAM, depth)
    assert 0.35 * full.sum() < mask.sum() < 0.65 * full.sum()     # one of the two triangles

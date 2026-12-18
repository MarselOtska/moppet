"""Root binding report: measured distance of every root to the scalp surface, and roots on forbidden (ear) regions."""

from __future__ import annotations

import numpy as np

from moppet.hair.groom import root_report

# A flat 10 cm square scalp at z = 1.7 made of two triangles; vertex 3 is labelled "ear".
SCALP_V = np.array([[0.0, 0.0, 1.7], [0.1, 0.0, 1.7], [0.1, 0.1, 1.7], [0.0, 0.1, 1.7]], np.float32)
SCALP_F = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
EAR = np.array([False, False, False, True])


def _roots() -> np.ndarray:
    return np.array([[0.02, 0.02, 1.7], [0.08, 0.03, 1.7], [0.05, 0.05, 1.7], [0.02, 0.09, 1.7]], np.float32)


def test_roots_on_the_surface_are_measured_as_attached() -> None:
    rep = root_report(_roots(), SCALP_V, SCALP_F, head_verts=SCALP_V, forbidden_vertex_mask=EAR)

    assert rep["n_roots"] == 4 and rep["detached_roots"] == 0
    assert rep["distance_mm"]["max"] < 1e-3


def test_a_root_lifted_off_the_scalp_is_counted_as_detached_with_its_distance() -> None:
    roots = _roots()
    roots[1, 2] += 0.0012                                        # 1.2 mm above the surface

    rep = root_report(roots, SCALP_V, SCALP_F, head_verts=SCALP_V, forbidden_vertex_mask=EAR)

    assert rep["detached_roots"] == 1
    assert abs(rep["distance_mm"]["max"] - 1.2) < 1e-3
    assert rep["tolerance_mm"] == 0.1


def test_roots_whose_nearest_head_vertex_is_forbidden_are_counted() -> None:
    rep = root_report(_roots(), SCALP_V, SCALP_F, head_verts=SCALP_V, forbidden_vertex_mask=EAR)

    assert rep["roots_on_forbidden_region"] == 1                 # the root at (0.02, 0.09) is nearest to vertex 3


def test_without_a_forbidden_mask_that_count_is_absent_not_zero() -> None:
    rep = root_report(_roots(), SCALP_V, SCALP_F)

    assert "roots_on_forbidden_region" not in rep

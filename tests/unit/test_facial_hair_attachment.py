"""Unit tests for the legacy crossed cards, independent of the V7 groom."""
from __future__ import annotations

import numpy as np
import pytest

from blender.build_facial_hair import (
    _contact_triangles,
    _draw_sites,
    _root_displacements,
    _root_influences,
    _root_weights,
    _site_stream,
)


def test_local_edit_only_changes_sites_that_switch_to_or_from_the_edited_vertex() -> None:
    vertices = np.array([11, 50, 99, 100, 301])
    weights = np.array([0.2, 0.3, 0.4, 0.2, 0.9])
    a = vertices[_draw_sites(vertices, weights, 2400, 2027)]
    weights[2] = 0.7
    b = vertices[_draw_sites(vertices, weights, 2400, 2027)]
    assert 0 < np.sum(a != b) < 480
    assert np.all(b[a != b] == 99)


def test_selection_is_order_independent_prefix_stable_and_respects_zero_density() -> None:
    v = np.array([5, 8, 19, 26])
    w = np.array([1.0, 3.0, 0.0, 6.0])
    indices = _draw_sites(v, w, 20000, 119)
    np.testing.assert_allclose(np.bincount(indices, minlength=4) / len(indices), w / w.sum(), atol=0.012)
    order = np.array([3, 0, 1])
    other = _draw_sites(v[order], w[order], 64, 119)
    np.testing.assert_array_equal(v[indices[:64]], v[order][other])
    assert not np.array_equal(indices[:64], _draw_sites(v, w, 64, 120))


@pytest.mark.parametrize("bad", [[0.0, 0.0], [0.3, -0.1], [0.6, np.nan], [np.inf, 1.0], [0.3]])
def test_reject_invalid_weights(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        _draw_sites(np.arange(2), np.asarray(bad), 128, 7)


def test_silver_or_ash_branch_cannot_shift_a_neighbor() -> None:
    def run(extra: bool) -> np.ndarray:
        rows = []
        for i in range(5):
            rng = _site_stream(3, i)
            if i == 1 and extra:
                rng.random(21)
            rows.append(rng.uniform(-1, 1, size=5))
        return np.asarray(rows)

    a, b = run(False), run(True)
    np.testing.assert_array_equal(a[[0, 2, 3, 4]], b[[0, 2, 3, 4]])
    assert not np.array_equal(a[1], b[1])


def test_true_polygon_contact_and_tessellation_both_sides_of_diagonal() -> None:
    points = np.array([[0.8, 0.7, 0.0], [0.2, 0.3, 0.0], [0.5, 0.5, 0.0]])
    rest = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1e-6]])
    # An overlapping face on the opposite lip must never be considered.
    tris = np.array([[0, 1, 2], [0, 1, 4], [2, 1, 3]])
    face = np.array([12, 13, 12])
    selected = _contact_triangles(points, np.full(3, 12), rest, tris, face)
    np.testing.assert_array_equal(selected, tris[[2, 0, 0]])
    w = _root_weights(points, rest[selected])
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    assert w.min() >= 0
    np.testing.assert_allclose(np.einsum("ij,ijk->ik", w, rest[selected]), points)
    with pytest.raises(ValueError):
        _contact_triangles(points, np.full(3, 14), rest, tris, face)


def test_skin_offset_and_collapsed_triangles_never_extrapolate() -> None:
    triangles = np.array([
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]],
        [[0, 0, 0], [0.02, 0, 0], [0.03, 0, 0]],
    ])
    pts = np.array([[0.005, 0.0025, -0.00035], [0.029, 0, 0]])
    w = _root_weights(pts, triangles)
    np.testing.assert_allclose(w, [[0.25, 0.5, 0.25], [0.0, 0.0, 1.0]])


def test_combined_jaw_and_viseme_follow_one_shared_anchor_and_preserve_the_pair() -> None:
    rest = np.array([[0, 0, 0], [0.003, 0, 0], [0, 0.004, 0], [0.001, 0.001, 0.00001]])
    triangles = np.array([[0, 1, 2]])
    contact = np.array([[0.001, 0.001, 0.0]])
    w = _root_weights(contact, rest[triangles])
    jaw = rest.copy()
    jaw[:, 1] += [0.0, 0.003, 0.008, -0.04]
    viseme = rest.copy()
    viseme[:, 2] += [0.005, 0.002, 0, 0.01]
    delta = 0.8 * _root_displacements(rest, jaw, triangles, w)
    delta += 0.2 * _root_displacements(rest, viseme, triangles, w)
    np.testing.assert_allclose(delta, [[0, 0.8 * 0.003, 0.2 * (0.005 * 5/12 + 0.002/3)]])
    pair = np.array([[x, 0.0, z] for z in (-0.00035, 0.004) for x in (-0.0008, 0.0008)]
                    + [[0.0, y, z] for z in (-0.00035, 0.004) for y in (-0.0008, 0.0008)])
    moved = pair + delta
    np.testing.assert_allclose(moved[:2].mean(0), moved[4:6].mean(0))
    np.testing.assert_allclose(np.diff(pair, axis=0), np.diff(moved, axis=0), atol=1e-12)


def test_interpolate_armature_weights_once_across_the_triangle() -> None:
    rig = {5: [("head", 1.0)], 7: [("jaw", 1.0)], 11: [("jaw", 0.5), ("neck", 0.5)]}
    tri = np.array([5, 7, 11])
    weights = np.array([0.5, 0.25, 0.25])
    actual = dict(_root_influences(tri, weights, rig))
    assert actual == {"head": 0.5, "jaw": 0.375, "neck": 0.125}
    assert _root_influences(tri, weights, {5: [], 7: [], 11: []}) == [("head", 1.0)]

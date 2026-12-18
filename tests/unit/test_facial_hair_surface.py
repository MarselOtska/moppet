"""Skin-to-groom boundary tests using a synthetic triangular patch and lip ring."""

import numpy as np
import pytest

from moppet.fit3d.facial_hair_surface import _facial_hair_zones, _lip_footprint
from moppet.ingest.normalize import MP_LIPS_OUTER_POLY


def _mouth() -> tuple[np.ndarray, np.ndarray, dict, dict]:
    # A thin patch at each landmark, a central lip face, a beard site above,
    # rear and non-skin controls, then an extra observed vermilion triangle.
    angle = np.linspace(0, 2 * np.pi, len(MP_LIPS_OUTER_POLY), endpoint=False)
    ring = np.column_stack((25 * np.cos(angle), np.zeros_like(angle), 7 * np.sin(angle)))
    xyz = np.vstack((
        ring,
        [[0, 0, 0], [0, 0, 12], [0, 60, 0], [0, 0, 4], [0, 0, 3],
         [0, 0, 14], [0, 0, 10], [-25, 0, -19], [0, 70, 0]],
    ))
    corners = np.array([[-0.25, 0, -0.2], [0.25, 0, -0.2], [0, 0, 0.4]])
    v = ((xyz[:, None] + corners) / 1000).reshape(-1, 3)
    f = np.arange(len(v)).reshape(-1, 3)
    masks = {
        "head": f[:25].ravel().tolist() + f[26:].ravel().tolist(),
        "lips": f[:23].ravel().tolist(),
        "scalp": f[23].tolist(),
        "ears": f[24].tolist(),
        "neck": f[25].tolist(),
    }
    count = 478
    ids = np.zeros(count, dtype=int)
    ids[MP_LIPS_OUTER_POLY] = np.arange(len(ring))
    lm = {
        "count": count,
        "ray_hit": [True] * count,
        "face_idx": ids.tolist(),
        "bary": [[1 / 3] * 3 for _ in range(count)],
        "vertex_count": len(v),
        "face_count": len(f),
    }
    return v, f, masks, lm


def test_lip_frees_anterior_beard_sites_and_keeps_rear_and_other_zones():
    v, f, masks, lm = _mouth()
    before = v.copy(), f.copy(), list(masks["lips"])
    visibility = (np.array([[21, 22, 20]]), np.array([[False, False, True]]))
    actual = _facial_hair_zones(v, f, masks, lm, visible_lips=[visibility])
    assert actual.tolist() == [4] * 21 + [1, 4, 2, 3, 5, 1, 1, 1]
    assert actual.dtype == np.int32
    np.testing.assert_array_equal(before[0], v)
    np.testing.assert_array_equal(before[1], f)
    assert before[2] == masks["lips"]


def test_observations_only_extend_protection_on_the_anterior_skin():
    v, f, masks, lm = _mouth()
    # A ray through the opening may hit the back of the head (28) or nothing.
    ids = np.array([[26, 28, -1, 21, 24, 25, 20]])
    mask = np.array([[True, True, True, False, True, True, True]])
    z = _facial_hair_zones(v, f, masks, lm, visible_lips=[(ids, mask)])
    assert z.tolist() == [4] * 21 + [1, 4, 2, 3, 5, 4, 1, 1]
    assert np.array_equal(z, _facial_hair_zones(v, f, masks, lm, visible_lips=[(ids, mask)] * 2))


def test_release_requires_visibility_and_all_views_can_veto_it():
    args = _mouth()
    assert _facial_hair_zones(*args)[21] == 0
    other = (np.array([[26, -1, 21]]), np.array([[True, False, False]]))
    assert _facial_hair_zones(*args, visible_lips=[other])[21] == 0
    clear = (np.array([[21, 20]]), np.array([[False, True]]))
    lip = (np.array([[21]]), np.array([[True]]))
    assert _facial_hair_zones(*args, visible_lips=[clear])[21] == 1
    for views in ([clear, lip], [lip, clear]):
        assert _facial_hair_zones(*args, visible_lips=views)[21] == 4


def test_uses_original_anchor_triangles_and_is_invariant_to_reindexing():
    v, f, masks, lm = _mouth()
    view = (np.array([[21, 20]]), np.array([[False, True]]))
    z = _facial_hair_zones(v, f, masks, lm, visible_lips=[view])
    other = np.roll(f[::-1], 1, axis=1)
    remapped = (len(f) - 1 - view[0], view[1])
    shifted = 1.75 * v + [0.03, 0.21, 1.03]
    np.testing.assert_array_equal(
        _facial_hair_zones(shifted, other, masks, lm, fit_faces=f, visible_lips=[remapped]),
        z[::-1],
    )


def test_rejects_same_count_landmark_map_with_a_corner_bound_to_an_ear():
    v, f, masks, lm = _mouth()
    lm["face_idx"][MP_LIPS_OUTER_POLY[0]] = 24
    with pytest.raises(ValueError, match="anterior head"):
        _facial_hair_zones(v, f, masks, lm)


def test_hidden_skin_is_excluded_without_inflating_the_measured_lip():
    v, f, masks, lm = _mouth()
    z = _facial_hair_zones(v, f, masks, lm)
    assert z[21] == 0
    assert z[22] == 4
    assert np.max(v[f[z == 4], 2]) < 0.008


def test_edges_spanning_the_lip_are_protected_even_with_no_corner_inside():
    loop = np.array([[-1, 0, -1], [-1, 0, 1], [1, 0, 1], [1, 0, -1]])
    span = np.array([[[-2, 0, 0], [2, 0, 0], [2, 0, 0.1]]])
    assert _lip_footprint(span, loop, 0).all()
    assert not _lip_footprint(span + [0, 0, 4], loop, 0).any()


@pytest.mark.parametrize("key", ["wrong_mesh", "no_hit", "bad_id", "nan", "sum", "zero_area"])
def test_unsupported_mouth_does_not_release_skin(key):
    v, f, masks, lm = _mouth()
    i = MP_LIPS_OUTER_POLY[0]
    if key == "wrong_mesh":
        lm["face_count"] += 1
    if key == "no_hit":
        lm["ray_hit"][i] = False
    if key == "bad_id":
        lm["face_idx"][i] = -1
    if key == "nan":
        lm["bary"][i][0] = np.nan
    if key == "sum":
        lm["bary"][i][0] += 0.1
    if key == "zero_area":
        v[:, 2] = 0
    with pytest.raises(ValueError):
        _facial_hair_zones(v, f, masks, lm)


@pytest.mark.parametrize(
    "visibility",
    [
        ([[0]], [[True, False]]),
        ([[-2]], [[True]]),
        ([[29]], [[False]]),
        ([[0.2]], [[True]]),
        ([[1]], [[255]]),
    ],
)
def test_rejects_invalid_buffers_before_lookup(visibility):
    with pytest.raises(ValueError, match="visibility"):
        _facial_hair_zones(*_mouth(), visible_lips=[visibility])

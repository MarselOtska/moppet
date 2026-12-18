"""Synthetic metric checks for the multiview identity step, independent of a character."""
from types import SimpleNamespace

import numpy as np
import pytest

from moppet.fit3d.identity_refine import (
    Observation,
    _ray_fit,
    _safe_fraction,
    _spread,
    _visible,
    load_observations,
    refine_identity,
)


def _view(x: float, z: float = 0.5) -> Observation:
    intrinsic = np.array([[600.0, 0, 200], [0, 600, 180], [0, 0, 1]])
    return Observation("v", intrinsic, np.eye(3), np.array([-x, 0, z]), np.zeros((478, 2)), np.ones(478), 400, 360)


def test_project_backproject_with_rotated_camera():
    c = _view(0.1)
    r = np.array([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
    c.rotation[:] = r
    points = np.array([[0.0, 0.01, 0.0], [0.01, -0.012, 0.05], [-0.04, 0.024, -0.015]])
    pixels, depth = c.project(points)
    origin, rays = c.rays(pixels)
    result = origin + rays * (depth / (rays @ r[2]))[:, None]
    np.testing.assert_allclose(result, points, atol=1e-12)


def _fit(positions, outlier=False):
    initial = np.array([[0.0, 0.01, 0.0], [0.015, -0.012, 0.04]])
    truth = initial + [[0.001, 0.0001, 0.0015], [-0.001, -0.0003, -0.002]]
    origins, rays = [], []
    for i, x in enumerate(positions):
        c = _view(x)
        pixels, _ = c.project(truth)
        if outlier and i == 0:
            pixels += (40, -30)
        o, r = c.rays(pixels)
        origins.append(o)
        rays.append(r)
    delta, confidence = _ray_fit(initial, np.array(origins), np.array(rays), np.ones((len(positions), 2)), 0.064)
    return initial + delta, confidence, truth


def test_angular_support_preserves_opposite_signed_asymmetry():
    fit, confidence, truth = _fit([-0.25, 0.0, 0.28])
    assert confidence.min() > 0.99
    np.testing.assert_allclose(fit, truth, atol=0.00045)


def test_a_single_bad_view_does_not_dominate_consistent_tracks():
    fit, confidence, truth = _fit([0.0, -0.25, 0.0, 0.28], outlier=True)
    assert confidence.min() > 0.95
    np.testing.assert_allclose(fit, truth, atol=0.00046)


@pytest.mark.parametrize("positions", [[0.0], [0.1] * 6, [0.0, 0.0001, 0.0003]])
def test_repeated_front_views_cannot_supply_depth(positions):
    _, confidence, _ = _fit(positions)
    np.testing.assert_array_equal(confidence, 0)


def test_query_through_large_triangle_uses_perspective_correct_depth():
    uv = np.array([[0, 0], [500, 0], [0, 500], [0, 0], [1, 0], [2, 0]], float)
    depth = np.array([1.0, 2.0, 2.0, 0.1, 0.1, 0.1])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    q = np.array([[125.0, 125.0], [125.0, 125.0], [300, 301], [0, 0], [np.nan, 2], [0, 2]])
    # At (125,125) inverse depth is 0.75. An affine 1.5 would expose the hidden sample.
    z = np.array([4 / 3, 1.42, 1.0, 1.0, 1.0, -0.1])
    np.testing.assert_array_equal(_visible(uv, depth, faces, q, z, 1e-5), [True, False, False, True, False, False])


def test_silhouette_sliver_rejects_hidden_anchor():
    uv = np.array([[0., 0.], [100., 0.], [100., 0.001]])
    z = np.array([0.9, 0.9, 0.9])
    at = np.array([[50., 0.0002]])
    assert not _visible(uv, z, np.array([[0, 1, 2]]), at, np.array([1.]), 1e-5)[0]


def test_contact_and_remote_geometry_are_pinned():
    p = np.array([[0., 0., 0.], [0.005, 0., 0.], [0.014, 0., 0.], [0.11, 0., 0.]])
    delta = _spread(p, p[2:3], np.array([[0.001, 0., 0.]]), np.ones(1), p[:1], 0.065)
    np.testing.assert_array_equal(delta[[0, 1, 3]], 0.)
    assert 0.0002 < delta[2, 0] < 0.001


def test_line_search_rejects_inverting_a_thin_triangle():
    p = np.array([[0., 0., 0.], [0.002, 0., 0.], [0.001, 0.00008, 0.]])
    f = np.array([[0, 1, 2]])
    assert _safe_fraction(p, f, np.full_like(p, 0.001)) == 1.0
    assert _safe_fraction(p, f, np.array([[0., 0., 0.], [0., 0., 0.], [0., -0.001, 0.]])) == 0.0


def test_missing_multiview_support_preserves_the_input_exactly():
    p = np.ones((5, 3))
    result, report = refine_identity(p, np.empty((0, 3)), np.ones(5), {}, [], [_view(0.0)], np.zeros((2, 3)))
    assert result is p and not report["applied"]


def test_load_filters_bad_views_and_normalizes_pixels(tmp_path):
    v = _view(0.0)
    views = []
    cameras = {}
    for i, (kind, digest) in enumerate([("front", "a"), ("front", "a"), ("expression", "b"),
                                         ("three_quarter_right", "c"), ("front", "d")]):
        name = f"v{i}"
        points = np.full((478, 2), 0.5)
        points[1] = [np.nan, np.nan]
        path = tmp_path / f"{name}.npy"
        np.save(path, points)
        views.append(SimpleNamespace(name=name, kind=kind, source_sha256=digest, landmarks_path=path,
                                     width=400, height=360, image_path="unused"))
        cameras[name] = {
            "K": v.intrinsic, "R": v.rotation, "t": v.translation, "method": "pnp_landmarks",
        }
    cameras["v4"]["R"] = np.zeros((3, 3))
    obs = load_observations(views, cameras)
    assert [c.name for c in obs] == ["v0", "v3"]
    assert obs[0].confidence[1] == 0
    np.testing.assert_array_equal(obs[0].pixels[0], [200, 180])


def test_local_transport_rotates_identity_offsets_without_changing_the_pinned_lip():
    from moppet.fit3d.identity_refine import transport_offsets

    vertices = np.array([[0., 0., 0.], [0.005, 0., 0.], [0., 0.004, 0.], [0.003, 0.003, 0.]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    correction = np.array([[0., 0., 0.], [0.0002, 0.0004, 0.], [0., 0., 0.0001], [0., 0., 0.]])
    rotation = np.array([[1., 0., 0.], [0., 0.6, -0.8], [0., 0.8, 0.6]])
    trans = np.array([0., 0.002, -0.003])
    poses = np.stack([vertices @ rotation.T + trans - vertices, np.broadcast_to(trans, vertices.shape)])
    saved = poses.copy()
    got = transport_offsets(vertices, faces, correction, poses)
    np.testing.assert_allclose(vertices + correction + got[0], (vertices + correction) @ rotation.T + trans, atol=1e-10)
    np.testing.assert_allclose(got[1], poses[1], atol=1e-12)
    np.testing.assert_array_equal(got[:, [0, 3]], poses[:, [0, 3]])
    np.testing.assert_array_equal(poses, saved)


def test_partial_closure_keeps_both_sides_of_swept_contact_fixed():
    from moppet.fit3d.identity_refine import contact_clearance

    v = np.array([[0., 0., 0.], [0.02, 0., 0.], [0.09, 0.02, 0.]])
    d = np.array([[[0.04, 0., 0.], [0., 0., 0.], [0., 0., 0.]]])
    weights, report = contact_clearance(v, np.ones(3), d, 0.065)
    assert report["sampled_weights"] > 1
    np.testing.assert_array_equal(weights, [0., 0., 1.])


def test_uniform_motion_does_not_block_identity_fitting():
    from moppet.fit3d.identity_refine import contact_clearance

    v = np.array([[0., 0., 0.], [0.002, 0., 0.], [0.085, 0.02, 0.]])
    w, report = contact_clearance(v, np.ones(3), np.full((2, 3, 3), 0.012), 0.065)
    np.testing.assert_array_equal(w, 1.)
    assert report["close_vertices"] == 0


def test_nearly_collapsed_pose_cannot_create_invalid_morphs():
    from moppet.fit3d.identity_refine import transport_offsets

    p = np.array([[0., 0., 0.], [0.002, 0., 0.], [0., 0.003, 0.]], dtype=np.float32)
    faces = np.array([[0, 1, 2]])
    delta = -p[None]
    offset = np.full_like(p, 0.001)
    np.testing.assert_array_equal(transport_offsets(p, faces, offset, delta), delta)

"""The benchmark camera model against analytic projections, and its mapping to Blender's camera."""

from __future__ import annotations

import numpy as np
import pytest

from moppet.hairbench.camera import Camera


def _look_at(center: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV world-to-camera (R, t) of a camera at ``center`` looking at ``target`` with world +Z up."""
    z = target - center
    z = z / np.linalg.norm(z)
    x = np.cross(z, up)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    return r, -r @ center


def _cam(width: int = 768, height: int = 768, f: float = 2073.6, cx: float = 384.0, cy: float = 384.0) -> Camera:
    r, t = _look_at(np.array([0.0, -1.2, 1.6]), np.array([0.0, 0.0, 1.6]))
    return Camera(K=np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), R=r, t=t, width=width, height=height)


def test_a_point_on_the_optical_axis_lands_on_the_principal_point_at_its_distance() -> None:
    cam = _cam()

    uv, z = cam.project(np.array([[0.0, 0.0, 1.6]]))

    np.testing.assert_allclose(uv, [[384.0, 384.0]], atol=1e-9)
    np.testing.assert_allclose(z, [1.2], atol=1e-12)


def test_world_left_is_image_right_and_world_up_is_image_up_for_a_camera_in_front_of_the_face() -> None:
    cam = _cam()                                         # camera at -Y looking toward +Y: it faces the face
    d = 0.06

    uv, _ = cam.project(np.array([[d, 0.0, 1.6], [0.0, 0.0, 1.6 + d]]))

    # +X is the character's left, which a viewer facing them sees on the image's right; +Z is up, image y is down.
    np.testing.assert_allclose(uv[0], [384.0 + 2073.6 * d / 1.2, 384.0], atol=1e-9)
    np.testing.assert_allclose(uv[1], [384.0, 384.0 - 2073.6 * d / 1.2], atol=1e-9)


def test_camera_position_is_recovered_from_the_extrinsics() -> None:
    np.testing.assert_allclose(_cam().position, [0.0, -1.2, 1.6], atol=1e-12)


def test_backprojection_inverts_projection() -> None:
    cam = _cam(cx=401.5, cy=377.25)
    pts = np.array([[0.03, -0.05, 1.71], [-0.08, 0.02, 1.48], [0.0, 0.1, 1.6]])

    uv, z = cam.project(pts)

    np.testing.assert_allclose(cam.backproject(uv, z), pts, atol=1e-12)


def test_rescaling_the_image_scales_every_projection_by_the_same_factor() -> None:
    cam = _cam(width=1254, height=1254, f=3385.8, cx=627.0, cy=627.0)
    pts = np.array([[0.03, -0.05, 1.71], [-0.08, 0.02, 1.48]])
    small = cam.rescaled(768, 768)

    uv, z = cam.project(pts)
    uv_s, z_s = small.project(pts)

    np.testing.assert_allclose(uv_s, uv * (768 / 1254), atol=1e-9)
    np.testing.assert_allclose(z_s, z, atol=1e-12)
    assert (small.width, small.height) == (768, 768)


def test_pixel_index_uses_the_convention_that_pixel_i_covers_i_to_i_plus_one() -> None:
    cam = _cam()

    idx = cam.pixel_index(np.array([[0.0, 0.0], [0.999, 767.999], [384.0, 384.0], [383.999, 384.5]]))

    np.testing.assert_array_equal(idx, [[0, 0], [0, 767], [384, 384], [383, 384]])
    np.testing.assert_allclose(cam.pixel_center(np.array([[0, 0], [384, 384]])), [[0.5, 0.5], [384.5, 384.5]])


def _blender_pinhole(params: dict, pts_world: np.ndarray, width: int, height: int) -> np.ndarray:
    """Blender's camera model written out independently: camera looks down -Z, +Y up, shifts in sensor-width units."""
    m = np.asarray(params["matrix_world"])
    local = (pts_world - m[:3, 3]) @ m[:3, :3]             # world -> camera-local (rotation is orthonormal)
    k = params["lens_mm"] / params["sensor_width_mm"]
    x_ndc = k * local[:, 0] / -local[:, 2] - params["shift_x"]
    y_ndc = k * local[:, 1] / -local[:, 2] - params["shift_y"]
    return np.stack([(0.5 + x_ndc) * width, height / 2.0 - y_ndc * width], axis=1)


def test_blender_parameters_reproduce_the_same_projection() -> None:
    cam = _cam(cx=401.5, cy=377.25)
    pts = np.array([[0.03, -0.05, 1.71], [-0.08, 0.02, 1.48], [0.0, 0.1, 1.6]])

    params = cam.blender_params()

    assert params["sensor_fit"] == "HORIZONTAL"
    np.testing.assert_allclose(_blender_pinhole(params, pts, 768, 768), cam.project(pts)[0], atol=1e-9)


def test_blender_parameters_refuse_non_square_pixels() -> None:
    cam = _cam()
    k = cam.K.copy()
    k[1, 1] *= 1.01

    with pytest.raises(ValueError, match="square"):
        Camera(K=k, R=cam.R, t=cam.t, width=768, height=768).blender_params()


def test_a_camera_is_built_from_a_case_view_and_rejects_an_improper_rotation() -> None:
    base = _cam()
    view = {"K": base.K.tolist(), "R": base.R.tolist(), "t": base.t.tolist(), "width": 768, "height": 768}

    cam = Camera.from_view(view)

    np.testing.assert_allclose(cam.project(np.array([[0.0, 0.0, 1.6]]))[0], [[384.0, 384.0]], atol=1e-9)
    view["R"] = (np.diag([1.0, 1.0, -1.0]) @ base.R).tolist()
    with pytest.raises(ValueError, match="rotation"):
        Camera.from_view(view)

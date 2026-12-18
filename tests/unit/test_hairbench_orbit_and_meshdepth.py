"""Orbit cameras around the head and an exact depth map of a triangle mesh, both checked against analytic values."""

from __future__ import annotations

import numpy as np
import pytest

from moppet.hairbench.camera import Camera, orbit_camera
from moppet.hairbench.meshdepth import BACKGROUND_DEPTH, mesh_depth_map
from moppet.hairbench.protocol import camera_yaw_deg

CENTER = np.array([0.02, -0.01, 1.60])
DIST = 1.0


def _front_camera(res: int = 128, f: float = 200.0) -> Camera:
    """One metre in front of the face (at -Y), looking along +Y, image up = world +Z."""
    c = CENTER + np.array([0.0, -DIST, 0.0])
    r = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    k = np.array([[f, 0.0, res / 2], [0.0, f, res / 2], [0.0, 0.0, 1.0]])
    return Camera(K=k, R=r, t=-r @ c, width=res, height=res)


def test_an_orbit_of_zero_degrees_is_the_same_camera() -> None:
    cam = _front_camera()
    same = orbit_camera(cam, CENTER, yaw_deg=0.0)
    np.testing.assert_allclose(same.R, cam.R, atol=1e-12)
    np.testing.assert_allclose(same.t, cam.t, atol=1e-12)


@pytest.mark.parametrize("yaw,pitch", [(30.0, 0.0), (-135.0, 0.0), (180.0, 0.0), (60.0, 35.0), (0.0, -20.0)])
def test_an_orbited_camera_keeps_its_distance_and_keeps_the_head_centre_on_the_same_pixel(yaw: float, pitch: float) -> None:
    cam = _front_camera()
    uv0, z0 = cam.project(CENTER[None])

    moved = orbit_camera(cam, CENTER, yaw_deg=yaw, pitch_deg=pitch)

    uv, z = moved.project(CENTER[None])
    np.testing.assert_allclose(uv, uv0, atol=1e-9)
    np.testing.assert_allclose(z, z0, atol=1e-12)
    assert np.linalg.norm(moved.position - CENTER) == pytest.approx(DIST, abs=1e-12)
    assert np.allclose(moved.R @ moved.R.T, np.eye(3), atol=1e-12) and np.linalg.det(moved.R) > 0


def test_positive_yaw_moves_the_camera_toward_the_characters_left_as_the_protocol_measures_it() -> None:
    cam = _front_camera()

    left = orbit_camera(cam, CENTER, yaw_deg=90.0)

    np.testing.assert_allclose(left.position, CENTER + [DIST, 0.0, 0.0], atol=1e-12)
    for yaw in (0.0, 45.0, 90.0, 170.0, -60.0, -150.0):
        c = orbit_camera(cam, CENTER, yaw_deg=yaw)
        assert camera_yaw_deg({"R": c.R, "t": c.t}, CENTER) == pytest.approx(yaw, abs=1e-9)


def test_positive_pitch_raises_the_camera() -> None:
    up = orbit_camera(_front_camera(), CENTER, yaw_deg=0.0, pitch_deg=30.0)
    assert up.position[2] - CENTER[2] == pytest.approx(DIST * 0.5, abs=1e-12)
    assert up.position[1] - CENTER[1] == pytest.approx(-DIST * np.cos(np.radians(30.0)), abs=1e-12)


def _quad(y: float, half: float = 0.1, slope: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """A square facing the front camera, centred on CENTER in x and z; ``slope`` tilts it (dy/dx)."""
    xs = np.array([-half, half, half, -half])
    zs = np.array([-half, -half, half, half])
    v = np.stack([CENTER[0] + xs, y + slope * xs, CENTER[2] + zs], axis=1)
    return v, np.array([[0, 1, 2], [0, 2, 3]])


def test_a_square_one_metre_away_covers_exactly_the_pixels_whose_centres_it_contains() -> None:
    cam = _front_camera()                      # f = 200 px, so +-0.1 m at 1 m is +-20 px around pixel 64
    v, f = _quad(CENTER[1])

    depth = mesh_depth_map(v, f, cam)

    covered = depth < BACKGROUND_DEPTH
    expected = np.zeros((128, 128), bool)
    expected[44:84, 44:84] = True              # pixel centres 44.5 .. 83.5 lie inside [44, 84]
    assert np.array_equal(covered, expected)
    np.testing.assert_allclose(depth[covered], 1.0, atol=1e-6)
    assert np.all(depth[~covered] == BACKGROUND_DEPTH)


def test_depth_on_a_tilted_square_is_the_ray_plane_intersection() -> None:
    cam = _front_camera()
    v, f = _quad(CENTER[1], slope=0.5)         # camera depth z = 1 + 0.5 * x

    depth = mesh_depth_map(v, f, cam)

    for u in (50, 64, 78):
        a = (u + 0.5 - 64.0) / 200.0           # x = a * z along the ray through this pixel centre
        assert depth[64, u] == pytest.approx(1.0 / (1.0 - 0.5 * a), abs=2e-6)


def test_the_nearest_surface_wins_and_geometry_behind_the_camera_is_ignored() -> None:
    cam = _front_camera()
    far_v, far_f = _quad(CENTER[1])                                  # 1.0 m
    near_v, near_f = _quad(CENTER[1] - 0.2, half=0.02)               # 0.8 m, +-5 px
    behind_v, behind_f = _quad(CENTER[1] - DIST - 0.5)               # behind the camera
    v = np.concatenate([far_v, near_v, behind_v])
    f = np.concatenate([far_f, near_f + 4, behind_f + 8])

    depth = mesh_depth_map(v, f, cam)

    assert depth[64, 64] == pytest.approx(0.8, abs=1e-6)
    assert depth[64, 50] == pytest.approx(1.0, abs=1e-6)
    assert depth[5, 5] == BACKGROUND_DEPTH


def test_a_finely_tessellated_sphere_has_no_holes_and_the_right_silhouette() -> None:
    cam = _front_camera(res=160, f=400.0)
    n_lat, n_lon, radius = 60, 120, 0.1
    lat = np.linspace(-np.pi / 2, np.pi / 2, n_lat + 1)
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    v = CENTER + radius * np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
    idx = lambda i, j: i * n_lon + (j % n_lon)
    f = np.array([[idx(i, j), idx(i, j + 1), idx(i + 1, j + 1)] for i in range(n_lat) for j in range(n_lon)]
                 + [[idx(i, j), idx(i + 1, j + 1), idx(i + 1, j)] for i in range(n_lat) for j in range(n_lon)])

    depth = mesh_depth_map(v, f, cam)

    jj, ii = np.mgrid[0:160, 0:160]
    r_px = 400.0 * radius / np.sqrt(DIST**2 - radius**2)             # silhouette radius of a sphere in perspective
    rr = np.hypot(ii + 0.5 - 80.0, jj + 0.5 - 80.0)
    covered = depth < BACKGROUND_DEPTH
    assert np.all(covered[rr < r_px - 1.0]) and not np.any(covered[rr > r_px + 1.0])
    assert depth[80, 80] == pytest.approx(DIST - radius, abs=3e-4)


def test_on_a_real_head_the_mesh_depth_equals_the_stored_blender_depth() -> None:
    """Needs the locally mirrored development data; skipped on a checkout without it."""
    import json

    import cv2

    from moppet.core.paths import package_root

    root = package_root()
    case_path = root / "benchmarks" / "hair" / "manifests" / "cases" / "rex_4v.json"
    case = json.loads(case_path.read_text(encoding="utf-8")) if case_path.is_file() else None
    view = None if case is None else case["views"]["03-01-head-front"]
    if view is None or not (root / view["bare_depth"]).is_file() or not (root / case["head_mesh"]).is_file():
        pytest.skip("development data is not mirrored in this checkout")
    mesh = np.load(root / case["head_mesh"])
    cam = Camera.from_view(view)
    head_faces = mesh["faces"][(mesh["head_weight"] > 0.5)[mesh["faces"]].all(axis=1)]

    depth = mesh_depth_map(mesh["verts"], mesh["faces"], cam)
    head_only = mesh_depth_map(mesh["verts"], head_faces, cam)

    stored = np.load(root / view["bare_depth"]).astype(np.float32)
    if stored.shape != depth.shape:
        stored = cv2.resize(stored, depth.shape[::-1], interpolation=cv2.INTER_NEAREST)
    head_px = (head_only < BACKGROUND_DEPTH) & (np.abs(head_only - depth) < 1e-6)      # head is the visible surface
    assert head_px.sum() > 50_000
    assert (stored[head_px] < BACKGROUND_DEPTH).mean() > 0.999
    err_mm = np.abs(depth[head_px] - stored[head_px]) * 1000.0
    assert np.median(err_mm) < 0.01
    assert (err_mm < 1.0).mean() > 0.97               # the rest is lashes and the collar, absent from the mesh file

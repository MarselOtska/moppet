"""What an acceptance volume is made of: the layer some fit camera can see, the rest (which no view
constrains beyond the silhouettes), and, when the true hair is known, how much of the volume is really hair."""

from __future__ import annotations

import numpy as np
import pytest

from moppet.hairbench.camera import Camera
from moppet.hairbench.volume_evidence import front_surface_mask, hull_against_truth, occupancy_from_points, voxel_centers


def _cam_looking_along_plus_y(distance: float = 2.0, f: float = 800.0, size: int = 200) -> Camera:
    # Camera at (0, -distance, 0) looking along +Y: x right, image y down (= -Z world), depth along +Y.
    R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    c = np.array([0.0, -distance, 0.0])
    return Camera(K=np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]]), R=R, t=-R @ c, width=size, height=size)


BMIN, BMAX, RES = np.array([-0.1, -0.1, -0.1]), np.array([0.1, 0.1, 0.1]), 21      # 10 mm voxels


def test_voxel_centers_span_the_box_corner_to_corner() -> None:
    c = voxel_centers(BMIN, BMAX, RES)

    assert c.shape == (RES, RES, RES, 3)
    assert c[0, 0, 0].tolist() == pytest.approx(BMIN.tolist()) and c[-1, -1, -1].tolist() == pytest.approx(BMAX.tolist())
    assert c[10, 3, 20].tolist() == pytest.approx([0.0, -0.07, 0.1])


def test_only_the_layer_facing_a_camera_is_front_surface() -> None:
    occ = np.zeros((RES, RES, RES), bool)
    occ[6:15, 6:15, 6:15] = True                                       # a solid block, 9 voxels a side

    front = front_surface_mask(occ, BMIN, BMAX, [_cam_looking_along_plus_y()], depth_tolerance_m=0.004)

    assert front[6:15, 6, 6:15].all()                                  # the face toward the camera (smallest y)
    assert not front[7:14, 8:, 7:14].any()                             # nothing behind it, inside the block
    assert not front[~occ].any()
    assert 81 <= int(front.sum()) <= 81 + 4 * 9 * 2                    # the face, at most a little of the side walls


def test_a_second_camera_adds_its_own_facing_layer() -> None:
    occ = np.zeros((RES, RES, RES), bool)
    occ[6:15, 6:15, 6:15] = True
    front_cam = _cam_looking_along_plus_y()
    back_cam = Camera(K=front_cam.K, R=np.array([[-1.0, 0, 0], [0, 0, -1.0], [0, -1.0, 0]]), t=np.array([0.0, 0.0, 2.0]), width=200, height=200)   # at (0, +2, 0) looking along -Y

    front = front_surface_mask(occ, BMIN, BMAX, [front_cam, back_cam], depth_tolerance_m=0.004)

    assert front[6:15, 6, 6:15].all() and front[6:15, 14, 6:15].all()
    assert not front[7:14, 8:13, 7:14].any()


def test_points_mark_the_voxels_they_fall_in() -> None:
    pts = np.array([[0.0, 0.0, 0.0], [0.004, 0.0, 0.0], [0.1, 0.1, 0.1], [0.5, 0.0, 0.0]])    # the last one is outside the box

    occ = occupancy_from_points(pts, BMIN, BMAX, RES)

    assert int(occ.sum()) == 2 and occ[10, 10, 10] and occ[20, 20, 20]


def test_hull_against_truth_reports_how_much_of_the_hull_is_hair_and_how_much_hair_it_holds_by_zone() -> None:
    hull = np.zeros((RES, RES, RES), bool)
    truth = np.zeros((RES, RES, RES), bool)
    hull[8:13, 14:19, 9:13] = True                                     # a block behind the head centre (+Y is the back)
    truth[8:13, 14:16, 9:13] = True                                    # the true hair fills its inner two layers only
    truth[8:13, 2:4, 9:13] = True                                      # and there is true hair in front that the hull lacks

    res = hull_against_truth(hull, truth, BMIN, BMAX, center=np.zeros(3))

    assert res["all"]["hull_voxels"] == 100 and res["all"]["true_voxels"] == 80
    assert res["all"]["hull_that_is_hair"] == pytest.approx(40 / 100)
    assert res["all"]["hair_inside_hull"] == pytest.approx(40 / 80)
    assert res["zones"]["occiput"]["hull_that_is_hair"] == pytest.approx(40 / 100)
    assert res["zones"]["occiput"]["hair_inside_hull"] == pytest.approx(1.0)
    assert res["zones"]["front"]["hull_voxels"] == 0 and res["zones"]["front"]["hair_inside_hull"] == 0.0


def test_the_vectorised_zone_lookup_agrees_with_the_zone_definition() -> None:
    from moppet.hairbench.extent import ZONES, zone_of
    from moppet.hairbench.volume_evidence import zone_indices

    rng = np.random.default_rng(3)
    d = rng.normal(size=(500, 3))
    az = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
    el = np.degrees(np.arcsin(d[:, 2] / np.linalg.norm(d, axis=1)))

    idx = zone_indices(d, np.zeros(3))

    assert [ZONES[i] for i in idx] == [zone_of(a, e) for a, e in zip(az, el)]


def test_shares_by_zone_split_the_hull_into_seen_and_unseen_parts() -> None:
    from moppet.hairbench.volume_evidence import front_share_by_zone

    hull = np.zeros((RES, RES, RES), bool)
    hull[8:13, 14:19, 9:13] = True
    front = np.zeros_like(hull)
    front[8:13, 18, 9:13] = True                                       # the outermost layer only

    res = front_share_by_zone(hull, front, BMIN, BMAX, center=np.zeros(3))

    assert res["all"] == {"hull_voxels": 100, "front_surface_voxels": 20, "unobserved_share": pytest.approx(0.8)}
    assert res["zones"]["occiput"]["unobserved_share"] == pytest.approx(0.8) and res["zones"]["crown"]["hull_voxels"] == 0


def test_the_slice_sheet_shows_each_level_and_reports_where_it_cut(tmp_path) -> None:
    import cv2

    from moppet.hairbench.volume_evidence import write_slice_sheet

    hull = np.zeros((RES, RES, RES), bool)
    hull[5:16, 5:16, 4:18] = True
    body = np.zeros_like(hull)
    body[8:13, 8:13, 4:14] = True
    hull &= ~body
    front = np.zeros_like(hull)
    front[5:16, 5, 4:18] = True
    truth = np.zeros_like(hull)
    truth[6:15, 5:7, 6:16] = True

    info = write_slice_sheet(tmp_path / "slices.png", hull, body, front, BMIN, BMAX, truth=truth)

    img = cv2.imread(str(tmp_path / "slices.png"))
    assert img is not None and img.shape[0] > 100 and img.shape[1] > 400
    assert [s["name"] for s in info["slices"]] == ["crown", "temples", "occiput", "nape", "sagittal"]
    zs = [s["z_m"] for s in info["slices"][:4]]
    assert zs == sorted(zs, reverse=True) and -0.06 <= zs[-1] < zs[0] <= 0.07      # inside the hull's height range, top first
    assert info["slices"][4]["x_m"] == pytest.approx(0.0, abs=0.006)
    assert set(info["legend"]) == {"body", "hull_unobserved", "hull_front_surface", "true_hair_inside_hull", "true_hair_outside_hull"}


def test_hull_thickness_is_the_distance_from_the_head_surface_of_the_hulls_voxels_by_zone() -> None:
    from moppet.hairbench.volume_evidence import distance_by_zone

    hull = np.zeros((RES, RES, RES), bool)
    hull[8:13, 14:19, 9:13] = True                                     # occiput block, five layers deep in y
    body_sdf = np.zeros((RES, RES, RES), np.float32)
    for k, j in enumerate(range(14, 19)):
        body_sdf[:, j, :] = 0.010 * (k + 1)                            # 10, 20, ... 50 mm from the head

    res = distance_by_zone(body_sdf, hull, BMIN, BMAX, center=np.zeros(3))

    assert res["all"] == {"n": 100, "p50_mm": pytest.approx(30.0), "p95_mm": pytest.approx(50.0), "max_mm": pytest.approx(50.0)}
    assert res["zones"]["occiput"]["p50_mm"] == pytest.approx(30.0) and res["zones"]["crown"]["n"] == 0

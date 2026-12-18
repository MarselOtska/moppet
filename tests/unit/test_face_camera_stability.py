"""Conditioning and camera-frame regression tests for automatic reference fitting."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from moppet.stages.refine_face import _refine_camera_inliers, solve_camera_pnp


def _portrait(focal_scale: float, depth_scale: float = 1.0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(3516)
    xy = rng.uniform(-1.0, 1.0, (181, 2))
    depth = 0.035 * depth_scale * (np.sum(xy**2, axis=1) - 0.4)
    local = np.column_stack((xy[:, 0] * 0.075, depth, xy[:, 1] * 0.100))
    center = np.array([0.023, -0.083, 1.732])
    rotation = cv2.Rodrigues(np.array([-1.49, 0.29, -0.08]))[0]
    translation = np.array([0.022, -0.005, 0.78]) - rotation @ center
    xyz = local + center
    f = focal_scale * 1080
    k = np.array([[f, 0.0, 540.0], [0.0, f, 425.0], [0.0, 0.0, 1.0]])
    return xyz, _project(xyz, rotation, translation, k), rotation, translation, k


def _project(xyz: np.ndarray, r: np.ndarray, t: np.ndarray, k: np.ndarray) -> np.ndarray:
    uvz = (xyz @ r.T + t) @ k.T
    return uvz[:, :2] / uvz[:, 2:]


@pytest.mark.parametrize("focal_scale", [1.75, 2.0, 2.35, 2.7])
def test_focal_search_recovers_projected_shape_with_bad_landmarks(focal_scale: float) -> None:
    xyz, obs, _, _, k = _portrait(focal_scale)
    damaged = obs.copy()
    damaged[::8] += [64.0, -93.0]
    rot, trans, estimated = solve_camera_pnp(xyz, damaged, 1080, 850)
    np.testing.assert_array_equal(estimated, k)
    np.testing.assert_allclose(_project(xyz, rot, trans, estimated), obs, atol=1e-5, rtol=0)
    assert np.all((xyz @ rot.T + trans)[:, 2] > 0)


@pytest.mark.parametrize("depth_scale", [1.0, 0.002])
def test_fixed_consensus_is_invariant_to_pelvis_origin(depth_scale: float) -> None:
    xyz, obs, rot, trans, k = _portrait(2.0, depth_scale)
    observed = obs + np.random.default_rng(119).normal(0.0, 0.7, obs.shape)
    start = cv2.Rodrigues(rot)[0] + np.array([[0.04], [0.015], [-0.021]])
    start_rot = cv2.Rodrigues(start)[0]
    t0 = trans + (rot - start_rot) @ xyz.mean(axis=0) + [0.005, -0.007, 0.002]
    results = []
    for shift in (np.zeros(3), np.array([1.0, -0.6, -1.75]), np.array([2.0, -3.0, 8.2])):
        rv, tv = _refine_camera_inliers(
            xyz + shift, observed, k, start.copy(), (t0 - start_rot @ shift).reshape(3, 1)
        )
        result = _project(xyz + shift, cv2.Rodrigues(rv)[0], tv.ravel(), k)
        assert np.sqrt(np.mean((result - observed) ** 2)) < 1
        results.append(result)
    np.testing.assert_allclose(results[1:], np.broadcast_to(results[0], (2, *obs.shape)), atol=2e-6, rtol=0)


def test_refine_avoids_version_dependent_world_origin_lm(monkeypatch: pytest.MonkeyPatch) -> None:
    xyz, obs, _, _, k = _portrait(2.0)
    calls = []

    def disturbed_lm(*args: object) -> None:
        calls.append(True)
        raise RuntimeError("backend rejected")

    monkeypatch.setattr(cv2, "solvePnPRefineLM", disturbed_lm)
    r, t, estimated = solve_camera_pnp(xyz, obs, 1080, 850, focal_scale=2.0)
    np.testing.assert_array_equal(estimated, k)
    np.testing.assert_allclose(_project(xyz, r, t, k), obs, atol=1e-5, rtol=0)
    assert not calls


@pytest.mark.parametrize("failure", ["nonfinite", "behind", "no_convergence", "singular"])
def test_rejected_step_preserves_ransac_pose(failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    xyz, obs, rot, trans, k = _portrait(2.35)
    r0, t0 = cv2.Rodrigues(rot)[0], trans.reshape(3, 1)

    def reject(_fun: object, initial: np.ndarray, **kwargs: object) -> SimpleNamespace:
        if failure == "singular":
            raise np.linalg.LinAlgError
        x = initial.copy()
        x[5] = np.nan if failure == "nonfinite" else (-0.5 if failure == "behind" else 1.0)
        return SimpleNamespace(success=failure != "no_convergence", x=x)

    monkeypatch.setattr("scipy.optimize.least_squares", reject)
    rv, tv = _refine_camera_inliers(xyz, obs, k, r0, t0)
    np.testing.assert_array_equal(rv, r0)
    np.testing.assert_array_equal(tv, t0)


def _landmark_fixture() -> tuple[dict, np.ndarray, np.ndarray]:
    """Each sample has its own triangle. The last is a valid cheek missed by a ray."""
    from moppet.stages import features

    xyz = np.zeros((479, 3))
    for loop in (features.FEATURE_GROUPS["lips"], features._INNER_LIP):
        theta = np.arange(len(loop)) * (2 * np.pi / len(loop))
        xyz[list(loop)] = np.column_stack(
            (-0.025 * np.cos(theta), -0.07 + 0.012 * np.cos(theta) ** 2, 0.009 * np.sin(theta))
        )
    xyz[list(features._INNER_LIP), 1] += 0.005
    xyz[13, 1] += 0.075  # A ray that went through the mouth.
    xyz[152] = (0.0, -0.045, -0.055)
    xyz[10, 2] = 0.164
    xyz[234] = (-0.058, -0.040, 0.047)
    xyz[454] = (0.058, -0.019, 0.047)
    xyz[478] = (0.058, -0.040, 0.047)
    tri = np.array([[-1, 0, -1], [1, 0, -1], [0, 0, 2]]) * 1e-4
    verts = (xyz[:, None, :] + tri).reshape(-1, 3)
    faces = np.arange(len(verts)).reshape(-1, 3)
    mapping = {
        "count": 478,
        "face_idx": list(range(478)),
        "bary": [[1 / 3] * 3 for _ in range(478)],
        "ray_hit": [i != 172 for i in range(478)],
    }
    return mapping, verts, faces


@pytest.mark.parametrize("offset", [(0, 0, 0), (0, -0.075, 1.5), (0.2, 0.075, 1.5)])
def test_rig_translation_preserves_lip_hits_and_mirrored_contour(offset: tuple) -> None:
    from copy import deepcopy

    from moppet.stages.features import sanitize_landmark_map

    raw, verts, faces = _landmark_fixture()
    before = deepcopy(raw)
    fit = sanitize_landmark_map(raw, verts + offset, faces)
    assert raw == before
    assert fit is not None
    assert np.flatnonzero(~np.array(fit["ray_hit"])).tolist() == [13, 172]
    assert fit["face_idx"][454] == 478


def test_missing_mouth_corner_withholds_uncertain_inner_anchors() -> None:
    from moppet.stages import features

    raw, verts, faces = _landmark_fixture()
    raw["ray_hit"][61] = False
    fit = features.sanitize_landmark_map(raw, verts, faces)
    assert fit is not None
    assert not any(fit["ray_hit"][i] for i in features._INNER_LIP)
    assert fit["ray_hit"][17] and fit["ray_hit"][152]
    assert not fit["ray_hit"][61]


@pytest.mark.parametrize("case", ["miss", "hidden", "cropped", "nonfinite"])
def test_excluded_landmarks_cannot_pull_the_mesh(case: str) -> None:
    from moppet.schema import FaceFitParams
    from moppet.stages.refine_face import refine_face_differentiable

    # One mark per face of a small nonplanar patch, viewed at positive camera depth.
    verts = np.array([[-.04, -.03, 1], [.04, -.03, 1], [0, .04, 1], [0, 0, 1.03]], np.float32)
    faces = np.array([[0, 1, 2], [3, 1, 0], [1, 3, 2], [2, 3, 0]])
    mapping = {
        "face_idx": [0, 1, 2, 3],
        "bary": [[1., 0., 0.]] * 4,
        "ray_hit": [False, True, True, True] if case == "miss" else [True] * 4,
    }
    k = np.array([[400., 0., 128.], [0., 400., 128.], [0., 0., 1.]])
    pts = verts[faces[:, 0]] @ k.T
    pixels = pts[:, :2] / pts[:, 2:]
    vt = {
        "kind": "front", "width": 256, "height": 256, "K": k,
        "R": np.eye(3), "t": np.zeros(3), "landmarks_2d": pixels,
    }
    if case == "cropped":
        pixels[:] = 300.
    elif case == "nonfinite":
        pixels[:] = np.nan
    else:
        pixels[0, 0] += 30.
        if case == "hidden":
            vt["lm_vis_mask"] = np.zeros(4, dtype=bool)
    result, metrics = refine_face_differentiable(
        verts, faces, np.zeros(4), np.ones(4), mapping, [vt],
        FaceFitParams(refine_steps=10, w_normal=0, w_silhouette=0), device="cpu",
    )
    assert metrics["loss_lm"] == 0.
    np.testing.assert_allclose(result, verts, atol=1e-6)
    if case == "miss":
        mapping["ray_hit"][0] = True
        pulled, active = refine_face_differentiable(
            verts, faces, np.zeros(4), np.ones(4), mapping, [vt],
            FaceFitParams(refine_steps=10, w_normal=0, w_silhouette=0), device="cpu",
        )
        assert active["loss_lm"] > 0.
        assert np.max(np.abs(pulled - verts)) > 1e-5


def test_pnp_does_not_resurrect_misses_iris_or_clipped_points(monkeypatch: pytest.MonkeyPatch) -> None:
    from moppet.stages import refine_face

    mapping, verts, faces = _landmark_fixture()
    mapping["ray_hit"] = [i < 21 or i >= 468 for i in range(478)]
    pixels = np.full((478, 2), .5)
    pixels[0] = 0.
    pixels[4] = np.nan
    calls = []

    def capture(xyz, xy, width, height):
        calls.append((xyz, xy))
        return np.eye(3), np.zeros(3), np.eye(3)

    monkeypatch.setattr(refine_face, "solve_camera_pnp", capture)
    view = SimpleNamespace(kind="front", width=512, height=800)
    assert refine_face._landmark_camera(view, mapping, verts, faces, pixels) is None
    assert not calls
    pixels[4] = .5
    assert refine_face._landmark_camera(view, mapping, verts, faces, pixels) is not None
    assert len(calls) == 1
    assert calls[0][0].shape == (20, 3)
    np.testing.assert_array_equal(calls[0][1], np.tile([256., 400.], (20, 1)))
    assert sum(mapping["ray_hit"]) == 31


@pytest.mark.parametrize(("hit_a", "hit_b"), [(True, False), (False, True), (False, False)])
def test_mirrored_contour_never_uses_a_missed_ray(hit_a: bool, hit_b: bool) -> None:
    from moppet.stages.features import sanitize_landmark_map

    mapping, verts, faces = _landmark_fixture()
    # The more anterior point is an arbitrary fallback inside a cheek.
    mapping["ray_hit"][234] = hit_a
    mapping["ray_hit"][454] = hit_b
    fallback = 454 if hit_a else 234
    verts[faces[fallback], 0] *= 0.5
    verts[faces[fallback], 1] = -0.09
    result = sanitize_landmark_map(mapping, verts, faces)
    assert result is not None
    for i in (234, 454):
        assert result["ray_hit"][i] == mapping["ray_hit"][i]
        assert result["face_idx"][i] == mapping["face_idx"][i]
        assert result["bary"][i] == mapping["bary"][i]


def test_missing_eyelid_hits_do_not_move_the_aperture() -> None:
    from moppet.stages.features import sanitize_landmark_map

    mapping, verts, faces = _landmark_fixture()
    mapping["ray_hit"][159] = False
    verts[faces[159], 1] = 0.075
    result = sanitize_landmark_map(mapping, verts, faces)
    assert result is not None
    assert result["face_idx"][159] == 159
    assert not result["ray_hit"][159]


def test_failed_adjacent_ray_cannot_steer_valid_eyelid_repair() -> None:
    from moppet.stages.features import sanitize_landmark_map

    mapping, verts, faces = _landmark_fixture()
    mapping["ray_hit"][246] = False
    verts[faces[246], 1] = -0.024
    # Point 161 needs repair. Its nearest intact neighbours (33, 160) share
    # depth 0. Including the fallback at 246 would select triangle 475.
    verts[faces[161]] += [-0.034, 0.020, 0.050]
    verts[faces[474]] += [-0.034, 0.000, 0.050]
    verts[faces[475]] += [-0.034, -0.012, 0.050]
    result = sanitize_landmark_map(mapping, verts, faces)
    assert result is not None
    assert result["face_idx"][161] == 474
    assert result["face_idx"][246] == 246
    assert not result["ray_hit"][246]


@pytest.mark.parametrize(
    "case",
    [
        "closed", "normalized", "miss_upper", "miss_lower", "invalid_face",
        "miss_eye", "bad_eye_triangle", "bad_eye_bary", "cropped_eye", "no_eye_geometry",
        "bad_bary", "out_of_crop", "nonfinite", "open", "normalized_open", "depth_channel",
        "coincident_eyes", "unrelated_miss", "viseme",
    ],
)
def test_center_lip_seal_requires_supported_closed_reference(tmp_path: Path, case: str) -> None:
    from moppet.stages.refine_face import _seal_center_lip_seam

    mapping, verts, faces = _landmark_fixture()
    verts = verts.astype(np.float32)
    verts[faces[13], :] = [0.0, -0.071, 0.0015]
    verts[faces[14], :] = [0.0, -0.071, -0.0015]
    pixels = np.full((478, 3), 0.0)
    pixels[[33, 263], :2] = [(300, 150), (500, 150)]
    pixels[[13, 14], :2] = [(400, 300), (400, 302)]
    if case in ("open", "normalized_open", "depth_channel"):
        pixels[14, 1] += 9.0
    if case.startswith("normalized"):
        pixels[:, :2] /= [800, 400]
    if case.startswith("miss_"):
        mapping["ray_hit"][{"miss_upper": 13, "miss_lower": 14, "miss_eye": 263}[case]] = False
    elif case == "bad_eye_triangle":
        mapping["face_idx"][263] = len(faces)
    elif case == "bad_eye_bary":
        mapping["bary"][33][0] = np.nan
    elif case == "cropped_eye":
        pixels[263, 0] = 5.0
    elif case == "no_eye_geometry":
        for field in ("face_idx", "bary", "ray_hit"):
            mapping[field] = mapping[field][:33]
    elif case == "invalid_face":
        mapping["face_idx"][14] = -1
        verts[faces[-1]] = verts[faces[14]]
    elif case == "bad_bary":
        mapping["bary"][13][2] = np.nan
    elif case == "out_of_crop":
        pixels[14, 0] = -5.0
    elif case == "nonfinite":
        pixels[33, 0] = np.nan
    elif case == "depth_channel":
        pixels[263, 2] = 800.0
    elif case == "coincident_eyes":
        pixels[33] = pixels[263]
        pixels[13] = pixels[14]
    elif case == "unrelated_miss":
        mapping["ray_hit"][37] = False
        mapping["face_idx"][37] = len(faces)
    path = tmp_path / "landmarks.npy"
    np.save(path, pixels)
    name = "05-01-AH" if case == "viseme" else "03-01"
    view = SimpleNamespace(kind="front", name=name, landmarks_path=str(path), width=800, height=400)
    idx = faces[[13, 14]].ravel()
    manifest = SimpleNamespace(region_masks={"lips": idx.tolist()})
    before = verts.copy()
    actual = _seal_center_lip_seam(verts, faces, manifest, mapping, SimpleNamespace(views=[view]))
    np.testing.assert_array_equal(verts, before)
    # The eyes supply the image scale only. No eye vertex contributes to the seal.
    if case in (
        "closed", "normalized", "unrelated_miss", "miss_eye", "bad_eye_triangle",
        "bad_eye_bary", "no_eye_geometry",
    ):
        assert np.all(np.abs(actual[idx, 2]) < np.abs(before[idx, 2]))
        np.testing.assert_array_equal(actual[idx, :2], before[idx, :2])
        np.testing.assert_array_equal(np.sign(actual[idx, 2]), np.sign(before[idx, 2]))
        np.testing.assert_array_equal(np.delete(actual, idx, axis=0), np.delete(before, idx, axis=0))
    else:
        np.testing.assert_array_equal(actual, before)


@pytest.mark.parametrize("invalid", ["clipped", "missing", "nan", "short", "expression", "closeup"])
def test_neutral_aperture_uses_the_last_supported_portrait(tmp_path: Path, invalid: str) -> None:
    from moppet.stages.refine_face import _neutral_front_pixels

    ids = (33, 133, 145, 159, 263, 362, 374, 386)
    pixels = np.zeros((478, 3))
    pixels[list(ids)] = [0.30, 0.44, 4.0]
    pixels[12, 0] = np.nan
    first = tmp_path / "first.npy"
    np.save(first, pixels)
    pixels[list(ids), 1] = 0.6
    last = tmp_path / "last.npy"
    name = "03-01-b"
    if invalid == "nan":
        pixels[145, 0] = np.nan
    elif invalid == "clipped":
        pixels[133, 0] = 0.995
    elif invalid == "short":
        pixels = pixels[:100]
    elif invalid == "expression":
        name = "04-01-smile"
    elif invalid == "closeup":
        name = "06-05-right-eye"
    if invalid != "missing":
        np.save(last, pixels)
    a = SimpleNamespace(kind="front", name="03-01", landmarks_path=str(first), width=800, height=400)
    b = SimpleNamespace(kind="front", name=name, landmarks_path=str(last), width=800, height=400)
    assert _neutral_front_pixels(SimpleNamespace(views=[b]), ids) is None
    result = _neutral_front_pixels(SimpleNamespace(views=[a, b]), ids)
    assert result is not None
    np.testing.assert_allclose(result[list(ids)], np.tile([240.0, 176.0], (len(ids), 1)))


def test_native_front_measurements_retain_float32_rounding(tmp_path: Path) -> None:
    from moppet.stages.refine_face import _neutral_front_pixels

    points = np.random.default_rng(758).uniform(40.0, 731.0, (478, 2)).astype(np.float32)
    path = tmp_path / "pixels.npy"
    np.save(path, points)
    view = SimpleNamespace(kind="front", name="03-01", width=805, height=768, landmarks_path=str(path))
    pixels = _neutral_front_pixels(SimpleNamespace(views=[view]), (33, 133, 145, 159))
    assert pixels is not None
    np.testing.assert_array_equal(pixels, points, strict=True)

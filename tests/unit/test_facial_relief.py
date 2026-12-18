"""Known surface and calibrated raster controls for the neutral relief fit."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from moppet.fit3d.facial_relief import (
    _guard,
    _regularize,
    _search,
    _valley_score,
    estimate_relief,
)
from moppet.fit3d.identity_refine import Observation

_SPAN = 0.064
_EYES = np.array([[-0.032, 0, 0], [0.032, 0, 0]])


def _surface() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Planar XZ mesh with normals along -Y. Landmarks are specified in eye spans.
    x, z = np.meshgrid(np.linspace(-1.2, 1.2, 81), np.linspace(-1.35, 1.05, 81))
    vertices = _SPAN * np.column_stack((x.ravel(), np.zeros(x.size), z.ravel()))
    indices = np.arange(x.size).reshape(x.shape)
    a = indices[:-1, :-1].ravel()
    faces = np.vstack((np.column_stack((a, a + 1, a + 81)), np.column_stack((a + 82, a + 81, a + 1))))
    points = np.zeros((468, 3))
    for side, ids in (
        (-1, [33, 160, 159, 158, 133, 154, 153, 145, 144, 163]),
        (1, [263, 387, 386, 385, 362, 381, 380, 374, 373, 390]),
    ):
        points[ids, 0] = side * np.array([0.72, 0.63, 0.5, 0.39, 0.27, 0.33, 0.39, 0.5, 0.61, 0.67])
        points[ids, 2] = [0, 0.07, 0.1, 0.08, 0, -0.04, -0.07, -0.08, -0.06, -0.02]
    lip = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91]
    angle = np.arange(12) * np.pi / 6
    points[lip, 0] = -0.42 * np.cos(angle)
    points[lip, 2] = -0.97 + 0.13 * np.sin(angle)
    points[[98, 327], 0] = [-0.22, 0.22]
    points[[98, 327], 2] = -0.57
    points[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300], 2] = 0.22
    points[[107, 336], 0] = [-0.19, 0.19]
    return vertices, faces, np.ones(len(vertices)), points * _SPAN


def _capture(folder: Path, focal: float = 1440, wrinkle: bool = True):
    folder.mkdir()
    # Cameras at two distances project the same physical frontoparallel relief.
    size = 448
    k = np.array([[focal, 0, 224], [0, focal, 224], [0, 0, 1]])
    rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    t = np.array([0, 0, _SPAN * focal / 144])
    camera = Observation(folder.name, k, rotation, t, np.zeros((468, 2)), np.ones(468), size, size)
    image = np.full((size, size), 141 + int(focal / 200), dtype=np.uint8)
    if wrinkle:
        cv2.line(image, (148, 148), (299, 148), 100, thickness=3)
    path = folder / "photo.png"
    assert cv2.imwrite(str(path), image)
    assert cv2.imwrite(str(folder / "skin.png"), np.full_like(image, 255))
    return camera, SimpleNamespace(name=folder.name, masks_dir=folder, image_path=path)


def _fit(left, right):
    return estimate_relief(*_surface(), _EYES, [left[0], right[0]], [left[1], right[1]])


def test_matched_crease_depresses_only_supported_forehead(tmp_path: Path) -> None:
    a = _capture(tmp_path / "a")
    b = _capture(tmp_path / "b", 1180)
    offset, audit = _fit(a, b)
    assert audit["applied"] and 0 < audit["peak_mm"] < 1
    assert [line["label"] for line in audit["lines"]] == ["frontalis"]
    assert audit["support"] == ["a", "b"]
    mesh = _surface()[0] / _SPAN
    center = (abs(mesh[:, 0]) < 0.23) & (abs(mesh[:, 2] - (224 - 148) / 144) < 0.016)
    assert center.any() and (offset[center, 1] > 0).all()
    assert np.count_nonzero(offset[mesh[:, 2] < 0.13]) == 0
    assert np.count_nonzero(offset[abs(mesh[:, 0]) > 0.96]) == 0
    # Changing capture order must not privilege a particular image.
    np.testing.assert_allclose(_fit(b, a)[0], offset, atol=1e-10)


@pytest.mark.parametrize("mode", ["duplicate", "missing", "flat", "occluded", "invalid_mask", "bad_frame"])
def test_does_not_invent_missing_evidence(tmp_path: Path, mode: str) -> None:
    a = _capture(tmp_path / "a")
    b = _capture(tmp_path / "b", 1440 if mode == "duplicate" else 1180, wrinkle=mode != "flat")
    if mode == "missing":
        b[1].image_path = None
    if mode in ("occluded", "invalid_mask"):
        mask = np.zeros((448, 448) if mode == "occluded" else (5, 4), dtype=np.uint8)
        mask[125:170, :] = 255
        assert cv2.imwrite(str(tmp_path / "b" / "brows.png"), mask)
    if mode == "bad_frame":
        delta, report = estimate_relief(*_surface(), _EYES * 0, [a[0], b[0]], [a[1], b[1]])
    else:
        delta, report = _fit(a, b)
    assert not report["applied"]
    assert report["reason"] in {"no_coherent_folds", "insufficient_signal", "invalid_frame"}
    assert not delta.any()


def test_valley_rejects_ramp_chromatic_edge_mask_and_single_dot() -> None:
    light = np.array([[39.0, 31, 40], [31, 36, 41], [39, 31, 40], [39, 31, 40]])
    chroma = np.zeros((4, 3, 2))
    chroma[2, 1, 1] = 12
    valid = np.ones((4, 3), dtype=bool)
    valid[3, 2] = False
    weights = _valley_score(light, chroma, valid)
    np.testing.assert_allclose(weights, [1, 0, 0, 0])
    response = np.zeros((120, 15))
    response[55:58, 7] = 1
    assert _search(response, 0.70, 0.23) is None


def test_pin_lip_and_eye_interiors_and_their_moving_neighborhoods() -> None:
    frame = _surface()[-1][:, (0, 2)] / _SPAN
    probes = np.array([[0, -0.97], [0.5, 0], [-0.5, 0], [0.5, -0.17], [0, 0.52]])
    np.testing.assert_allclose(_guard(probes, frame, surface=True), [0, 0, 0, 0, 1])
    assert _guard(probes, frame)[3] > 0


def test_smoothing_never_moves_pins_or_jumps_across_nearby_surfaces() -> None:
    v = np.array([[0.0, 0, 0], [1, 0, 0], [1, 0, 1]])
    both = np.vstack((v, v + [0, 0.001, 0]))
    mask = np.ones(6)
    mask[1] = 0
    target = np.zeros_like(both)
    target[:3] = [0, 0.3, 0]
    d = _regularize(both, np.array([[0, 1, 2], [3, 4, 5]]), target, mask)
    assert not d[[1, 3, 4, 5]].any()
    assert np.all((d[[0, 2], 1] > 0) & (d[[0, 2], 1] < 0.2))

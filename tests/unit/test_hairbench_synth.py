"""A synthetic case: a known groom rendered through the cameras of an existing case, plus orbit views.

The source case here is a small sphere "head" with five cameras, written to a temporary folder.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from moppet.hairbench.camera import Camera, orbit_camera
from moppet.hairbench.cases import validate_case
from moppet.hairbench.meshdepth import BACKGROUND_DEPTH, mesh_depth_map
from moppet.hairbench.protocol import camera_yaw_deg
from moppet.hairbench.runs import evaluate_strands
from moppet.hairbench.synth import build_synthetic_case

CENTER = np.array([0.0, 0.0, 1.6])
RES, F, DIST, RADIUS = 96, 300.0, 0.6, 0.09


def _sphere() -> tuple[np.ndarray, np.ndarray]:
    n_lat, n_lon = 24, 48
    lat = np.linspace(-np.pi / 2, np.pi / 2, n_lat + 1)
    lon = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    v = CENTER + RADIUS * np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1).reshape(-1, 3)
    idx = lambda i, j: i * n_lon + (j % n_lon)
    f = [[idx(i, j), idx(i, j + 1), idx(i + 1, j + 1)] for i in range(n_lat) for j in range(n_lon)]
    f += [[idx(i, j), idx(i + 1, j + 1), idx(i + 1, j)] for i in range(n_lat) for j in range(n_lon)]
    return v, np.array(f)


def _strands(scale: float = 1.0, n: int = 1500, length: float = 0.03, pts: int = 8) -> np.ndarray:
    """Straight hairs standing on the upper half of the sphere."""
    d = np.random.default_rng(3).normal(size=(4 * n, 3))
    d = d[d[:, 2] > 0.15][:n]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = RADIUS + np.linspace(0.0, length, pts)
    return (CENTER + scale * r[None, :, None] * d[:, None, :]).astype(np.float32)


@pytest.fixture()
def source_case(tmp_path: Path) -> tuple[dict, Path]:
    v, f = _sphere()
    (tmp_path / "src").mkdir()
    np.savez(tmp_path / "src" / "head.npz", verts=v, faces=f)
    front = Camera(K=np.array([[F, 0, RES / 2], [0, F, RES / 2], [0, 0, 1.0]]), R=np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]), t=np.zeros(3), width=RES, height=RES)
    front = Camera(K=front.K, R=front.R, t=-front.R @ (CENTER + [0.0, -DIST, 0.0]), width=RES, height=RES)
    views = {}
    for name, yaw, split in (("a_front", 0.0, "fit"), ("b_left", 70.0, "fit"), ("c_right", -70.0, "fit"), ("d_back", 180.0, "fit"), ("e_rear_left", 130.0, "dev_validation")):
        cam = orbit_camera(front, CENTER, yaw_deg=yaw)
        depth = mesh_depth_map(v, f, cam)
        np.save(tmp_path / "src" / f"{name}_depth.npy", depth)
        bare = np.full((RES, RES, 3), 90, np.uint8)
        bare[depth < BACKGROUND_DEPTH] = (150, 170, 200)
        cv2.imwrite(str(tmp_path / "src" / f"{name}_bare.png"), bare)
        views[name] = {
            "split": split, "width": RES, "height": RES, "K": cam.K.tolist(), "R": cam.R.tolist(), "t": cam.t.tolist(),
            "bare_image": f"src/{name}_bare.png", "bare_depth": f"src/{name}_depth.npy",
        }
    case = {"name": "tiny", "character": "sphere", "units": {"length": "metre"}, "head_center": CENTER.tolist(), "head_mesh": "src/head.npz", "views": views}
    return case, tmp_path


def _build(source_case, **kw) -> dict:
    case, root = source_case
    args = dict(name="synth_tiny", data_dir=root / "data", root=root, orbit_yaws_deg=(0.0, 90.0, 180.0, 270.0), elevated=((0.0, 40.0),))
    args.update(kw)
    return build_synthetic_case(case, _strands(), **args)


def _mask(root: Path, rel: str) -> np.ndarray:
    return cv2.imread(str(root / rel), 0)


def test_the_synthetic_case_is_a_valid_case_with_the_source_splits_and_held_out_orbit_views(source_case) -> None:
    root = source_case[1]

    synth = _build(source_case)

    assert validate_case(synth, root=root) == []
    assert [v for v, d in synth["views"].items() if d["split"] == "fit"] == ["a_front", "b_left", "c_right", "d_back"]
    orbit = [v for v in synth["views"] if v not in source_case[0]["views"]]
    assert len(orbit) == 5 and all(synth["views"][v]["split"] == "dev_validation" for v in orbit)
    yaws = sorted(round(camera_yaw_deg(synth["views"][v], CENTER)) % 360 for v in orbit if synth["views"][v]["orbit"]["pitch_deg"] == 0.0)
    assert yaws == [0, 90, 180, 270]
    assert synth["synthetic"]["source_case"] == "tiny"
    with np.load(root / synth["synthetic"]["ground_truth_strands"]) as z:
        assert np.array_equal(z["strands"], _strands())


def test_hair_skin_and_foreground_masks_partition_what_the_camera_sees(source_case) -> None:
    root = source_case[1]

    synth = _build(source_case)

    for vn, v in synth["views"].items():
        hair = _mask(root, v["hair_mask"]) > 127
        skin = _mask(root, v["skin_mask"]) > 127
        fg = _mask(root, v["foreground_mask"]) > 127
        bare = np.load(root / v["bare_depth"]) < BACKGROUND_DEPTH
        assert hair.sum() > 300, vn
        assert not np.any(hair & skin), vn
        assert np.array_equal(fg, hair | skin), vn
        assert np.array_equal(skin, bare & ~hair), vn


def test_ground_truth_depth_is_stored_where_hair_shows_and_lies_in_front_of_the_head(source_case) -> None:
    root = source_case[1]

    synth = _build(source_case)

    v = synth["views"]["a_front"]
    gt = np.load(root / v["gt_hair_depth"])
    hair = _mask(root, v["hair_mask"]) > 127
    head = np.load(root / v["bare_depth"])
    assert np.all(np.isfinite(gt[hair]))
    over_head = hair & (head < BACKGROUND_DEPTH)
    assert over_head.sum() > 100 and np.all(gt[over_head] < head[over_head] + 0.003)
    assert DIST - RADIUS - 0.03 - 0.002 < float(np.nanmin(gt)) < DIST


def test_the_reference_image_shows_strand_texture_inside_the_hair(source_case) -> None:
    root = source_case[1]

    synth = _build(source_case)

    v = synth["views"]["a_front"]
    img = cv2.imread(str(root / v["image"]))
    hair = cv2.erode((_mask(root, v["hair_mask"]) > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert img.shape[:2] == (RES, RES)
    assert float(img[hair].astype(np.float32).mean(axis=1).std()) > 6.0          # not a flat fill


def test_building_twice_gives_the_same_masks_and_an_existing_folder_is_never_overwritten(source_case) -> None:
    root = source_case[1]
    first = _build(source_case)
    again = _build(source_case, name="synth_tiny_b")

    for vn in first["views"]:
        assert np.array_equal(_mask(root, first["views"][vn]["hair_mask"]), _mask(root, again["views"][vn]["hair_mask"])), vn
        assert np.array_equal(cv2.imread(str(root / first["views"][vn]["image"])), cv2.imread(str(root / again["views"][vn]["image"]))), vn
    with pytest.raises(FileExistsError):
        _build(source_case)


def test_scoring_the_true_groom_is_perfect_and_a_groom_puffed_out_by_ten_percent_is_too_near_and_too_far_out(source_case, tmp_path: Path) -> None:
    root = source_case[1]
    synth = _build(source_case)
    fit = [v for v, d in synth["views"].items() if d["split"] == "fit"]

    true = evaluate_strands(synth, _strands(), tmp_path / "eval_true", run_id="t", fit_views=fit, root=root)
    puffed = evaluate_strands(synth, _strands(scale=1.10), tmp_path / "eval_puffed", run_id="p", fit_views=fit, root=root)

    for vn, r in true["per_view"].items():
        assert r["masks"]["hair_iou"]["value"] > 0.999, vn
        assert r["depth"]["median_abs_mm"] < 0.05, vn
    assert true["extent"]["all"]["mean_abs_mm"] == pytest.approx(0.0, abs=1e-9)
    front = puffed["per_view"]["a_front"]
    assert front["masks"]["hair_iou"]["value"] < 0.95
    assert front["depth"]["mean_signed_mm"] < -3.0                       # nearer to the camera than the truth
    assert 8.0 < puffed["extent"]["zones"]["crown"]["mean_signed_mm"] < 13.0      # 10 % of 0.12 m
    for split in ("fit", "dev_validation"):
        assert true["summary"][split]["depth.median_abs_mm"]["worst"] < 0.05
        assert puffed["summary"][split]["depth.median_abs_mm"]["mean_of_views"] > 2.0


def test_a_case_with_a_view_outside_the_development_splits_is_refused_on_load_and_on_scoring(source_case, tmp_path: Path) -> None:
    from moppet.hairbench.cases import load_case

    root = source_case[1]
    synth = _build(source_case)
    good = root / "good.json"
    good.write_text(json.dumps(synth), encoding="utf-8")
    assert load_case(good, root=root)["name"] == "synth_tiny"

    synth["views"]["e_rear_left"]["split"] = "sealed"
    bad = root / "bad.json"
    bad.write_text(json.dumps(synth), encoding="utf-8")

    with pytest.raises(ValueError, match="sealed"):
        load_case(bad, root=root)
    with pytest.raises(ValueError, match="sealed"):
        evaluate_strands(synth, _strands(), tmp_path / "eval", run_id="x", fit_views=["a_front"], root=root)


def test_a_fit_view_left_out_of_a_run_is_scored_apart_from_the_development_validation_views(source_case, tmp_path: Path) -> None:
    root = source_case[1]
    synth = _build(source_case)

    ev = evaluate_strands(synth, _strands(), tmp_path / "eval", run_id="loo", fit_views=["a_front", "b_left", "c_right"], root=root)

    assert ev["splits"]["d_back"] == "fit_left_out"
    assert ev["splits"]["e_rear_left"] == "dev_validation" and ev["splits"]["a_front"] == "fit"
    assert ev["summary"]["fit_left_out"]["views"] == ["d_back"]
    assert "d_back" not in ev["summary"]["dev_validation"]["views"]
    assert ev["summary"]["fit"]["views"] == ["a_front", "b_left", "c_right"]


def test_scoring_refuses_a_fit_view_the_case_does_not_allow_fitting(source_case, tmp_path: Path) -> None:
    root = source_case[1]
    synth = _build(source_case)

    with pytest.raises(ValueError, match="e_rear_left"):
        evaluate_strands(synth, _strands(), tmp_path / "eval", run_id="x", fit_views=["a_front", "e_rear_left"], root=root)

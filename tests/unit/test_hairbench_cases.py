"""Benchmark case manifests: one format for cameras, references, masks and splits."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from moppet.hairbench.cases import case_from_step0, load_view_reference, validate_case


def _write_step0(root: Path) -> Path:
    base = root / "out" / "base"
    (base / "masks" / "front").mkdir(parents=True)
    (base / "masks" / "rear").mkdir(parents=True)
    cams = {}
    for name in ("front", "rear"):
        img = np.zeros((16, 16, 3), np.uint8)
        img[..., 2] = 200                                   # BGR on disk: red channel = 200
        cv2.imwrite(str(base / f"{name}.png"), img)
        hair = np.zeros((16, 16), np.uint8)
        hair[:8] = 255
        skin = np.zeros((16, 16), np.uint8)
        skin[8:] = 255
        cv2.imwrite(str(base / "masks" / name / "hair.png"), hair)
        cv2.imwrite(str(base / "masks" / name / "skin.png"), skin)
        cv2.imwrite(str(base / "masks" / name / "head_silhouette.png"), np.full((16, 16), 255, np.uint8))
        cv2.imwrite(str(base / f"bare_{name}.png"), img)
        depth = np.full((8, 8), 10.0, np.float32)
        depth[2:, :] = 0.8
        np.save(base / f"bare_depth_{name}.npy", depth)
        cams[name] = {
            "res_w": 8, "res_h": 8, "width": 16, "height": 16,
            "K_res": [[1000.0, 0.0, 4.0], [0.0, 1000.0, 4.0], [0.0, 0.0, 1.0]],
            "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "t": [0.0, 0.0, 0.5],
            "image_path": str(base / f"{name}.png"),
            "masks_dir": str(base / "masks" / name),
            "raw_masks_dir": str(base / "masks" / name),
            "bare_png": str(base / f"bare_{name}.png"),
            "bare_depth_npy": str(base / f"bare_depth_{name}.npy"),
        }
    report = {"head_center": [0.0, 0.0, 0.3], "cams": cams, "aligned_blend": str(base / "head.blend"), "studio_render_cfg": str(base / "studio.json")}
    p = base / "step0_report.json"
    p.write_text(json.dumps(report), encoding="utf-8")
    return p


def test_case_from_step0_records_cameras_splits_units_and_relative_paths(tmp_path: Path) -> None:
    step0 = _write_step0(tmp_path)

    case = case_from_step0(step0, name="demo_2v", character="demo", fit_views=["front"], dev_validation_views=["rear"], root=tmp_path)

    assert case["name"] == "demo_2v" and case["units"] == {"length": "metre", "up_axis": "+Z", "camera": "opencv world-to-camera, x right, y down, z forward"}
    assert case["views"]["front"]["split"] == "fit" and case["views"]["rear"]["split"] == "dev_validation"
    assert case["views"]["front"]["image"] == "out/base/front.png"
    assert case["views"]["front"]["hair_mask"] == "out/base/masks/front/hair.png"
    assert case["views"]["front"]["width"] == 8 and case["views"]["front"]["K"][0][0] == 1000.0
    assert case["head_center"] == [0.0, 0.0, 0.3]


def test_case_from_step0_rejects_a_view_missing_from_the_split_lists(tmp_path: Path) -> None:
    step0 = _write_step0(tmp_path)

    with pytest.raises(ValueError, match="rear"):
        case_from_step0(step0, name="demo", character="demo", fit_views=["front"], dev_validation_views=[], root=tmp_path)


def test_view_reference_is_loaded_at_run_resolution_with_millimetres_per_pixel(tmp_path: Path) -> None:
    step0 = _write_step0(tmp_path)
    case = case_from_step0(step0, name="demo_2v", character="demo", fit_views=["front"], dev_validation_views=["rear"], root=tmp_path)

    ref = load_view_reference(case, "front", root=tmp_path)

    assert ref.ref_rgb.shape == (8, 8, 3) and tuple(ref.ref_rgb[0, 0]) == (200, 0, 0)
    assert ref.ref_hair.shape == (8, 8) and ref.ref_hair[:4].min() == 1.0 and ref.ref_hair[4:].max() == 0.0
    assert ref.visible_skin[4:].min() == 1.0
    assert ref.bare_foreground.dtype == bool and ref.bare_foreground.sum() == 6 * 8
    # Head centre at z = 0.3 m in world, camera t_z = 0.5 m: depth 0.8 m; fx 1000 px -> 0.8 mm per pixel.
    assert ref.mm_per_px == pytest.approx(0.8)


def test_validate_case_reports_missing_files_and_split_overlap(tmp_path: Path) -> None:
    step0 = _write_step0(tmp_path)
    case = case_from_step0(step0, name="demo_2v", character="demo", fit_views=["front"], dev_validation_views=["rear"], root=tmp_path)
    assert validate_case(case, root=tmp_path) == []

    (tmp_path / "out" / "base" / "masks" / "rear" / "hair.png").unlink()
    case["views"]["rear"]["split"] = "sealed"

    problems = validate_case(case, root=tmp_path)

    assert any("hair.png" in p for p in problems)
    assert any("sealed" in p for p in problems)


def test_a_confidence_mask_named_in_the_case_is_loaded_into_the_view_reference(tmp_path: Path) -> None:
    step0 = _write_step0(tmp_path)
    case = case_from_step0(step0, name="demo_2v", character="demo", fit_views=["front"], dev_validation_views=["rear"], root=tmp_path)
    assert load_view_reference(case, "front", root=tmp_path).confidence is None

    conf = np.full((8, 8), 255, np.uint8)
    conf[:2] = 0
    cv2.imwrite(str(tmp_path / "conf_front.png"), conf)
    case["views"]["front"]["confidence_mask"] = "conf_front.png"

    ref = load_view_reference(case, "front", root=tmp_path)

    assert ref.confidence.shape == (8, 8) and ref.confidence.dtype == np.float32
    assert ref.confidence[:2].max() == 0.0 and ref.confidence[2:].min() == 1.0


def test_a_scalp_file_beside_the_step0_report_is_recorded_when_the_report_does_not_name_one(tmp_path: Path) -> None:
    step0 = _write_step0(tmp_path)
    np.savez(step0.parent / "canonical_scalp.npz", head_center=np.zeros(3, np.float32))
    np.savez(step0.parent / "head.npz", verts=np.zeros((3, 3), np.float32))
    rep = json.loads(step0.read_text(encoding="utf-8"))
    rep["aligned_face_npz"] = str(step0.parent / "head.npz")
    step0.write_text(json.dumps(rep), encoding="utf-8")

    case = case_from_step0(step0, name="demo_2v", character="demo", fit_views=["front"], dev_validation_views=["rear"], root=tmp_path)

    assert case["scalp"] == "out/base/canonical_scalp.npz"
    assert case["head_mesh"] == "out/base/head.npz"


def test_the_visible_ear_label_is_the_bare_head_ear_region_that_is_visible_skin_in_the_reference(tmp_path: Path) -> None:
    step0 = _write_step0(tmp_path)
    case = case_from_step0(step0, name="demo_2v", character="demo", fit_views=["front"], dev_validation_views=["rear"], root=tmp_path)
    assert load_view_reference(case, "front", root=tmp_path).visible_ear is None

    ear = np.zeros((8, 8), np.uint8)
    ear[2:6, 0:2] = 255            # ear region of the bare head: rows 2-5; the reference shows skin only in rows 4-7
    cv2.imwrite(str(tmp_path / "ear_front.png"), ear)
    case["views"]["front"]["ear_mask"] = "ear_front.png"

    ref = load_view_reference(case, "front", root=tmp_path)

    assert ref.visible_ear.shape == (8, 8)
    assert ref.visible_ear[4:6, 0:2].min() == 1.0          # ear and visible skin
    assert ref.visible_ear[2:4, 0:2].max() == 0.0          # ear hidden by reference hair: not a place hair is wrong
    assert ref.visible_ear.sum() == 4.0

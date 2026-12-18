"""Benchmark case manifests.

A *case* is one head with its calibrated views: reference image, hair / visible-skin / foreground masks,
bare-head render and depth, camera, and the split each view belongs to. Every evaluation and every fit in
the benchmark reads cases in this one format; legacy "step 0" reports are converted into it once.

Conventions written into every case:

* lengths in metres, +Z up, the face looks toward -Y;
* cameras are OpenCV world-to-camera: ``x_cam = R @ x_world + t``, x right, y down, z forward;
  ``K`` is given for the evaluation resolution ``width`` x ``height``;
* paths are relative to the checkout root, with forward slashes;
* splits are ``fit`` (the reconstruction may use the view) and ``dev_validation`` (it may not, but the
  view has been looked at during development, so it is not a final test).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from moppet.core.paths import package_root
from moppet.hairbench.evaluate import ViewReference

ALLOWED_SPLITS = ("fit", "dev_validation")
UNITS = {"length": "metre", "up_axis": "+Z", "camera": "opencv world-to-camera, x right, y down, z forward"}
BARE_DEPTH_BACKGROUND_M = 8.5
_VIEW_FILES = ("image", "hair_mask", "skin_mask", "foreground_mask", "bare_image", "bare_depth")


def _rel(path: str | Path, root: Path) -> str:
    return os.path.relpath(str(path), str(root)).replace("\\", "/")


def case_from_step0(
    step0_report: Path | str,
    *,
    name: str,
    character: str,
    fit_views: list[str],
    dev_validation_views: list[str],
    root: Path | None = None,
) -> dict:
    root = Path(root) if root is not None else package_root()
    rep = json.loads(Path(step0_report).read_text(encoding="utf-8"))
    split_of = {**{v: "fit" for v in fit_views}, **{v: "dev_validation" for v in dev_validation_views}}
    views: dict[str, dict] = {}
    for vn, cam in rep["cams"].items():
        if vn not in split_of:
            raise ValueError(f"view {vn!r} of {name!r} is in neither split list")
        masks, raw = Path(cam["masks_dir"]), Path(cam["raw_masks_dir"])
        fg = raw / "head_silhouette.png"
        views[vn] = {
            "split": split_of[vn],
            "width": int(cam["res_w"]),
            "height": int(cam["res_h"]),
            "K": cam["K_res"],
            "R": cam["R"],
            "t": cam["t"],
            "image": _rel(cam["image_path"], root),
            "hair_mask": _rel(masks / "hair.png", root),
            "skin_mask": _rel(masks / "skin.png", root),
            "foreground_mask": _rel(fg, root) if fg.exists() else None,
            "bare_image": _rel(cam["bare_png"], root),
            "bare_depth": _rel(cam["bare_depth_npy"], root),
        }
    case = {
        "name": name,
        "character": character,
        "units": dict(UNITS),
        "head_center": [float(x) for x in rep["head_center"]],
        "source_step0_report": _rel(step0_report, root),
        "views": views,
    }
    for key, src in (("head_blend", "aligned_blend"), ("studio_config", "studio_render_cfg")):
        if rep.get(src):
            case[key] = _rel(rep[src], root)
    for key, src in (("head_mesh", "aligned_face_npz"), ("head_mesh", "face_fitted_npz"), ("scalp", "canonical_scalp_npz")):
        if rep.get(src):
            case[key] = _rel(rep[src], root)
    sibling_scalp = Path(step0_report).parent / "canonical_scalp.npz"
    if "scalp" not in case and sibling_scalp.is_file():
        case["scalp"] = _rel(sibling_scalp, root)
    return case


def validate_case(case: dict, *, root: Path | None = None) -> list[str]:
    root = Path(root) if root is not None else package_root()
    problems: list[str] = []
    for vn, v in case["views"].items():
        if v["split"] not in ALLOWED_SPLITS:
            problems.append(f"view {vn}: split {v['split']!r} is not one of {ALLOWED_SPLITS}")
        for key in _VIEW_FILES:
            rel = v.get(key)
            if rel is None:
                if key != "foreground_mask":
                    problems.append(f"view {vn}: no {key}")
                continue
            if not (root / rel).is_file():
                problems.append(f"view {vn}: missing {key} file {rel}")
        k = np.asarray(v["K"], dtype=np.float64)
        r = np.asarray(v["R"], dtype=np.float64)
        if k.shape != (3, 3) or r.shape != (3, 3) or len(v["t"]) != 3:
            problems.append(f"view {vn}: camera arrays have the wrong shape")
        elif not np.allclose(r @ r.T, np.eye(3), atol=1e-5) or np.linalg.det(r) < 0:
            problems.append(f"view {vn}: R is not a proper rotation")
    return problems


def load_case(path: Path | str, *, root: Path | None = None) -> dict:
    """Read a case manifest and refuse it unless it is valid.

    Every tool that fits or scores goes through here, so a manifest with a missing file or with a view in
    any split other than ``fit`` and ``dev_validation`` (a sealed view, for instance) stops the tool.
    """
    case = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = validate_case(case, root=root)
    if problems:
        raise ValueError(f"case {case.get('name', path)!r} cannot be used: " + "; ".join(problems))
    return case


def _gray(path: Path, w: int, h: int) -> np.ndarray:
    return cv2.resize(cv2.imread(str(path), 0), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _rgb(path: Path, w: int, h: int) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(cv2.imread(str(path), cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def load_bare_depth(case: dict, view: str, *, root: Path | None = None) -> np.ndarray:
    root = Path(root) if root is not None else package_root()
    v = case["views"][view]
    bd = np.load(root / v["bare_depth"]).astype(np.float32)
    if bd.shape[:2] != (v["height"], v["width"]):
        bd = cv2.resize(bd, (v["width"], v["height"]), interpolation=cv2.INTER_NEAREST)
    return bd


def mm_per_pixel_at_head(case: dict, view: str) -> float:
    v = case["views"][view]
    depth_m = float((np.asarray(v["R"], np.float64) @ np.asarray(case["head_center"], np.float64) + np.asarray(v["t"], np.float64))[2])
    return depth_m / float(v["K"][0][0]) * 1000.0


def load_view_reference(case: dict, view: str, *, root: Path | None = None) -> ViewReference:
    """Reference image, masks and bare-head silhouette of one view at the evaluation resolution."""
    root = Path(root) if root is not None else package_root()
    v = case["views"][view]
    w, h = int(v["width"]), int(v["height"])
    hair = _gray(root / v["hair_mask"], w, h)
    skin = _gray(root / v["skin_mask"], w, h)
    fg = _gray(root / v["foreground_mask"], w, h) if v.get("foreground_mask") else np.maximum(hair, skin)
    visible_ear = None
    if v.get("ear_mask"):
        # Ear pixels of the bare head that the reference shows as skin; an ear the reference hair covers is not counted.
        visible_ear = ((_gray(root / v["ear_mask"], w, h) > 0.5) & (skin > 0.5)).astype(np.float32)
    return ViewReference(
        name=view,
        visible_ear=visible_ear,
        ref_rgb=_rgb(root / v["image"], w, h),
        ref_hair=hair,
        visible_skin=skin,
        ref_foreground=fg,
        bare_foreground=load_bare_depth(case, view, root=root) < BARE_DEPTH_BACKGROUND_M,
        mm_per_px=mm_per_pixel_at_head(case, view),
        confidence=_gray(root / v["confidence_mask"], w, h) if v.get("confidence_mask") else None,
    )

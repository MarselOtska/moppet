"""Recompute the legacy per-view hair metrics with the legacy code itself.

The metric function is taken from the frozen driver script (not re-typed here), and the reference image,
masks and bare depth are loaded the way the drivers load them, so that a number recomputed from a stored
render can be compared digit for digit with the number in the stored report.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np


def load_driver_module(driver: Path | str) -> ModuleType:
    """Import a frozen driver script without running its ``main()``."""
    driver = Path(driver)
    spec = importlib.util.spec_from_file_location(f"hairbench_legacy_{abs(hash(str(driver)))}", str(driver))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_step0_view(cam: dict) -> dict[str, np.ndarray]:
    """Reference RGB, hair/skin/foreground masks and bare-head depth of one view, at the run resolution.

    Mirrors the drivers' loading: everything is area-resampled to ``res_w`` x ``res_h``; masks become float
    0..1; the bare depth is nearest-resampled; the foreground comes from ``head_silhouette.png`` when the
    raw mask folder has one, else from the union of hair and skin.
    """
    w, h = int(cam["res_w"]), int(cam["res_h"])
    area = cv2.INTER_AREA

    def _gray(p: Path) -> np.ndarray:
        return cv2.resize(cv2.imread(str(p), 0), (w, h), interpolation=area).astype(np.float32) / 255.0

    ref = cv2.cvtColor(cv2.resize(cv2.imread(cam["image_path"], cv2.IMREAD_COLOR), (w, h), interpolation=area), cv2.COLOR_BGR2RGB)
    hm = _gray(Path(cam["masks_dir"]) / "hair.png")
    sm = _gray(Path(cam["masks_dir"]) / "skin.png")
    fg_p = Path(cam["raw_masks_dir"]) / "head_silhouette.png"
    fg = _gray(fg_p) if fg_p.exists() else np.maximum(hm, sm)
    bd = np.load(cam["bare_depth_npy"]).astype(np.float32)
    if bd.shape[:2] != (h, w):
        bd = cv2.resize(bd, (w, h), interpolation=cv2.INTER_NEAREST)
    return {"ref": ref, "hm": hm, "sm": sm, "fg": fg, "bd": bd}


def recompute_track1_from_stored(
    driver: Path | str,
    step0_report: Path | str,
    track1_dir: Path | str,
    view_names: list[str],
    *,
    prefix: str = "track1_cycles_",
) -> dict[str, dict[str, float]]:
    """Apply the driver's own ``_eval_view_metrics`` to stored Cycles renders and their stored masks."""
    mod = load_driver_module(driver)
    cams = json.loads(Path(step0_report).read_text(encoding="utf-8"))["cams"]
    track1_dir = Path(track1_dir)
    out: dict[str, dict[str, float]] = {}
    for vn in view_names:
        v = load_step0_view(cams[vn])
        pr = cv2.cvtColor(cv2.imread(str(track1_dir / f"{prefix}{vn}.png")), cv2.COLOR_BGR2RGB)
        pm = cv2.imread(str(track1_dir / f"{prefix}mask_{vn}.png"), 0).astype(np.float32) / 255.0
        out[vn] = mod._eval_view_metrics(pr, v["ref"], pm, v["hm"], v["sm"], v["fg"], v["bd"])
    return out

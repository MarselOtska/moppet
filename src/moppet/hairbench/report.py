"""Flat per-view metric rows and the standard comparison sheet of a benchmark run."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from moppet.hairbench.evaluate import ViewReference

FALSE_ON_SKIN = (255, 0, 0)
OUTSIDE_TARGET = (255, 160, 0)
MISSED = (0, 90, 255)
_SCALAR_BLOCKS = ("boundary", "silhouette", "color", "image")
_SKIP_KEYS = {"tolerance_px", "band_px", "n_boundary_px", "n_px"}
CSV_FIELDS = ("run", "case", "backend", "view", "split", "metric", "value", "num", "den")


def error_overlay(view: ViewReference, pred_alpha: np.ndarray, *, pred_threshold: float = 0.5, ref_threshold: float = 0.5) -> np.ndarray:
    """Reference image with errors painted: red = predicted hair on visible skin, orange = predicted hair
    outside the reference hair elsewhere, blue = reference hair the prediction missed."""
    p = np.asarray(pred_alpha) > pred_threshold
    r = np.asarray(view.ref_hair) > ref_threshold
    s = (np.asarray(view.visible_skin) > ref_threshold) if view.visible_skin is not None else np.zeros_like(p)
    out = np.asarray(view.ref_rgb).copy()
    out[p & ~r & ~s] = OUTSIDE_TARGET
    out[p & s] = FALSE_ON_SKIN
    out[r & ~p] = MISSED
    return out


def per_view_rows(results: dict[str, dict], *, splits: dict[str, str], run: str, case: str, backend: str) -> list[dict]:
    rows: list[dict] = []
    for view, res in results.items():
        base = {"run": run, "case": case, "backend": backend, "view": view, "split": splits[view]}
        for block, suffix in (("masks", ""), ("masks_weighted", "_weighted")):
            for metric, ratio in res.get(block, {}).items():
                rows.append({**base, "metric": metric + suffix, "value": ratio["value"], "num": ratio["num"], "den": ratio["den"]})
        for block in _SCALAR_BLOCKS:
            for key, value in res.get(block, {}).items():
                if key in _SKIP_KEYS or isinstance(value, dict):
                    continue
                rows.append({**base, "metric": f"{block}.{key}", "value": value, "num": "", "den": ""})
    return rows


def write_csv(rows: list[dict], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def _tile(img: np.ndarray, label: str, size: int) -> np.ndarray:
    t = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).copy()
    bar = max(14, size // 20)
    cv2.rectangle(t, (0, 0), (size, bar), (20, 20, 26), -1)
    cv2.putText(t, label, (4, bar - 4), cv2.FONT_HERSHEY_SIMPLEX, max(0.3, size / 900.0), (240, 240, 250), 1, cv2.LINE_AA)
    return t


def comparison_sheet(
    views: dict[str, ViewReference],
    renders: dict[str, np.ndarray],
    alphas: dict[str, np.ndarray],
    results: dict[str, dict],
    *,
    splits: dict[str, str],
    title: str,
    tile: int = 384,
) -> np.ndarray:
    """One row per view: reference | render | error overlay, with the view's key numbers in the labels (RGB)."""
    rows = []
    for name, view in views.items():
        m = results[name]["masks"]
        skin = m.get("skin_false_hair", {"value": float("nan")})["value"]
        label = f"IoU {m['hair_iou']['value']:.3f}  skin {100 * skin:.1f}%  out {100 * m['hair_outside_target']['value']:.1f}%"
        rows.append(
            np.hstack(
                [
                    _tile(view.ref_rgb, f"{name} [{splits[name]}]", tile),
                    _tile(renders[name], label, tile),
                    _tile(error_overlay(view, alphas[name]), "red: on skin  orange: outside  blue: missed", tile),
                ]
            )
        )
    grid = np.vstack(rows)
    head = np.full((max(18, tile // 14), grid.shape[1], 3), (16, 18, 24), np.uint8)
    cv2.putText(head, title, (6, head.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, max(0.35, tile / 800.0), (246, 248, 255), 1, cv2.LINE_AA)
    return np.vstack([head, grid])

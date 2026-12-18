"""Per-view CSV rows and the standard comparison sheet."""

from __future__ import annotations

import numpy as np

from moppet.hairbench.evaluate import ViewReference, evaluate_view
from moppet.hairbench.report import comparison_sheet, error_overlay, per_view_rows


def _view_and_pred() -> tuple[ViewReference, np.ndarray, np.ndarray]:
    h = w = 48
    hair = np.zeros((h, w), np.float32)
    hair[4:24, 8:40] = 1.0
    skin = np.zeros((h, w), np.float32)
    skin[24:44, 12:36] = 1.0
    ref = np.full((h, w, 3), 80, np.uint8)
    view = ViewReference(name="front", ref_rgb=ref, ref_hair=hair, visible_skin=skin, ref_foreground=np.maximum(hair, skin), bare_foreground=skin > 0.5, mm_per_px=0.5)
    alpha = np.zeros((h, w), np.float32)
    alpha[8:28, 8:44] = 1.0          # shifted down 4 rows and 4 columns wider on the right
    return view, np.full((h, w, 3), 120, np.uint8), alpha


def test_error_overlay_colours_false_hair_on_skin_overshoot_and_missed_hair() -> None:
    view, _, alpha = _view_and_pred()

    ov = error_overlay(view, alpha)

    assert tuple(ov[25, 20]) == (255, 0, 0)        # predicted hair on visible skin
    assert tuple(ov[10, 42]) == (255, 160, 0)      # predicted hair outside the reference hair, not on skin
    assert tuple(ov[5, 20]) == (0, 90, 255)        # reference hair the prediction missed
    assert tuple(ov[12, 20]) == (80, 80, 80)       # correct hair: reference pixel unchanged
    assert tuple(ov[46, 2]) == (80, 80, 80)        # background unchanged


def test_per_view_rows_are_flat_and_carry_split_counts_and_values() -> None:
    view, rgb, alpha = _view_and_pred()
    res = {"front": evaluate_view(rgb, alpha, view)}

    rows = per_view_rows(res, splits={"front": "fit"}, run="r1", case="demo", backend="coverage")

    by = {r["metric"]: r for r in rows}
    assert by["hair_iou"]["num"] == res["front"]["masks"]["hair_iou"]["num"]
    assert by["hair_iou"]["den"] == res["front"]["masks"]["hair_iou"]["den"]
    assert by["skin_false_hair"]["value"] == res["front"]["masks"]["skin_false_hair"]["value"]
    assert by["silhouette.median_abs_mm"]["value"] == res["front"]["silhouette"]["median_abs_mm"]
    assert by["silhouette.median_abs_mm"]["num"] == "" and by["silhouette.median_abs_mm"]["den"] == ""
    assert {r["view"] for r in rows} == {"front"} and {r["split"] for r in rows} == {"fit"}
    assert {"run", "case", "backend", "view", "split", "metric", "value", "num", "den"} == set(rows[0])


def test_comparison_sheet_has_one_row_per_view_and_reference_render_overlay_columns() -> None:
    view, rgb, alpha = _view_and_pred()
    res = {"front": evaluate_view(rgb, alpha, view)}

    sheet = comparison_sheet({"front": view}, {"front": rgb}, {"front": alpha}, res, splits={"front": "fit"}, title="demo", tile=96)

    assert sheet.dtype == np.uint8 and sheet.ndim == 3
    assert sheet.shape[1] == 3 * 96 and sheet.shape[0] >= 96

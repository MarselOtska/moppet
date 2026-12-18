"""Per-view evaluation: composition of the metrics, unit conversion, confidence weighting and pooling."""

from __future__ import annotations

import numpy as np
import pytest

from moppet.hairbench.evaluate import ViewReference, evaluate_view, summarize_views


def _scene(shift: int = 0) -> tuple[ViewReference, np.ndarray, np.ndarray]:
    h = w = 64
    ref_hair = np.zeros((h, w), np.float32)
    ref_hair[8:40, 16:48] = 1.0                     # 32 x 32 hair block
    skin = np.zeros((h, w), np.float32)
    skin[40:60, 20:44] = 1.0                        # 20 x 24 face/neck block under the hair
    bare_fg = np.zeros((h, w), bool)
    bare_fg[12:60, 20:44] = True                    # bare head silhouette
    ref_rgb = np.full((h, w, 3), 90, np.uint8)
    ref_rgb[ref_hair > 0.5] = (180, 160, 120)
    ref_rgb[skin > 0.5] = (150, 150, 200)
    view = ViewReference(name="front", ref_rgb=ref_rgb, ref_hair=ref_hair, visible_skin=skin, ref_foreground=np.maximum(ref_hair, skin), bare_foreground=bare_fg, mm_per_px=0.5)
    pred_alpha = np.zeros((h, w), np.float32)
    pred_alpha[8 + shift:40 + shift, 16:48] = 1.0   # same block moved down by `shift` rows
    pred_rgb = np.full((h, w, 3), 90, np.uint8)
    pred_rgb[skin > 0.5] = (150, 150, 200)
    pred_rgb[pred_alpha > 0.5] = (180, 160, 120)
    return view, pred_rgb, pred_alpha


def test_a_perfect_prediction_scores_perfectly_on_every_metric() -> None:
    view, pred_rgb, pred_alpha = _scene(0)

    r = evaluate_view(pred_rgb, pred_alpha, view)

    assert r["masks"]["hair_iou"]["value"] == 1.0
    assert r["masks"]["skin_false_hair"]["num"] == 0 and r["masks"]["skin_false_hair"]["den"] == 480
    assert r["masks"]["fg_iou"]["value"] == 1.0
    assert r["boundary"]["f_score"] == 1.0
    assert r["silhouette"]["max_abs_px"] == 0.0 and r["silhouette"]["max_abs_mm"] == 0.0
    assert r["color"]["median_de00"] == pytest.approx(0.0, abs=1e-9)
    assert r["image"]["psnr_hair"] == float("inf") and r["image"]["ssim_hair"] == pytest.approx(1.0)


def test_hair_shifted_onto_the_skin_is_counted_as_false_hair_with_raw_pixel_counts() -> None:
    view, pred_rgb, pred_alpha = _scene(shift=4)     # 4 rows x 24 skin columns now carry predicted hair

    r = evaluate_view(pred_rgb, pred_alpha, view)

    assert (r["masks"]["skin_false_hair"]["num"], r["masks"]["skin_false_hair"]["den"]) == (96, 480)
    assert (r["masks"]["hair_iou"]["num"], r["masks"]["hair_iou"]["den"]) == (28 * 32, 36 * 32)
    assert r["masks"]["hair_outside_target"]["num"] == 4 * 32


def test_silhouette_distance_is_also_given_in_millimetres() -> None:
    view, pred_rgb, pred_alpha = _scene(shift=4)

    r = evaluate_view(pred_rgb, pred_alpha, view)

    assert r["silhouette"]["max_abs_px"] == pytest.approx(4.0)
    assert r["silhouette"]["max_abs_mm"] == pytest.approx(2.0)
    assert r["silhouette"]["median_abs_mm"] == pytest.approx(0.5 * r["silhouette"]["median_abs_px"])


def test_confidence_weighted_metrics_are_reported_beside_the_raw_ones() -> None:
    view, pred_rgb, pred_alpha = _scene(shift=4)
    conf = np.ones((64, 64), np.float32)
    conf[40:44, :] = 0.0                              # the band where the hair landed on skin is not trusted
    view.confidence = conf

    r = evaluate_view(pred_rgb, pred_alpha, view)

    assert r["masks"]["skin_false_hair"]["num"] == 96
    assert r["masks_weighted"]["skin_false_hair"]["num"] == 0
    assert r["masks_weighted"]["skin_false_hair"]["den"] == 480 - 96


def test_without_confidence_no_weighted_block_is_invented() -> None:
    view, pred_rgb, pred_alpha = _scene(0)

    assert "masks_weighted" not in evaluate_view(pred_rgb, pred_alpha, view)


def test_summary_pools_views_per_split_and_never_mixes_fit_and_validation_views() -> None:
    results = {}
    for name, shift in (("front", 0), ("side", 0), ("rear", 4)):
        view, pred_rgb, pred_alpha = _scene(shift)
        results[name] = evaluate_view(pred_rgb, pred_alpha, view)

    s = summarize_views(results, fit_views=["front", "side"], dev_validation_views=["rear"])

    assert s["fit"]["skin_false_hair"]["pooled"] == 0.0 and s["fit"]["skin_false_hair"]["n_views"] == 2
    assert s["dev_validation"]["skin_false_hair"]["pooled"] == pytest.approx(96 / 480)
    assert s["dev_validation"]["skin_false_hair"]["worst_view"] == "rear"
    assert s["fit"]["hair_iou"]["mean_of_views"] == 1.0
    assert s["gap"]["hair_iou_fit_minus_dev_validation"] == pytest.approx(1.0 - (28 * 32) / (36 * 32))


def test_summary_refuses_a_view_that_appears_in_both_splits() -> None:
    view, pred_rgb, pred_alpha = _scene(0)
    results = {"front": evaluate_view(pred_rgb, pred_alpha, view)}

    with pytest.raises(ValueError, match="both"):
        summarize_views(results, fit_views=["front"], dev_validation_views=["front"])

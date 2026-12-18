"""Hair benchmark metrics against fixtures small enough to count by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from moppet.hairbench.metrics import (
    boundary_f_score,
    color_difference,
    depth_error_mm,
    eroded_common_mask,
    gmsd,
    mask_metrics,
    pool_ratios,
    psnr,
    signed_silhouette_distance,
    ssim,
    tangent_angle_error_deg,
    threshold_sweep,
)


def _rect(shape: tuple[int, int], r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    m = np.zeros(shape, dtype=np.float32)
    m[r0:r1, c0:c1] = 1.0
    return m


# 10 x 10 scene. Reference hair: rows 0-3, cols 0-5 (24 px). Predicted hair: rows 2-5, cols 2-7 (24 px).
# Overlap: rows 2-3, cols 2-5 = 8 px. Union = 40 px.
REF = _rect((10, 10), 0, 4, 0, 6)
PRED = _rect((10, 10), 2, 6, 2, 8)
# Visible skin: rows 4-9, cols 0-4 (30 px). Predicted hair on it: rows 4-5, cols 2-4 = 6 px.
SKIN = _rect((10, 10), 4, 10, 0, 5)
# Visible ear: rows 4-5, cols 6-7 (4 px), all covered by the prediction.
EAR = _rect((10, 10), 4, 6, 6, 8)


def test_mask_metrics_report_hand_counted_numerators_and_denominators() -> None:
    m = mask_metrics(PRED, REF, visible_skin=SKIN, visible_ear=EAR)

    assert (m["hair_iou"]["num"], m["hair_iou"]["den"]) == (8, 40)
    assert m["hair_iou"]["value"] == pytest.approx(0.2)
    assert (m["hair_precision"]["num"], m["hair_precision"]["den"]) == (8, 24)
    assert (m["hair_recall"]["num"], m["hair_recall"]["den"]) == (8, 24)
    assert (m["hair_outside_target"]["num"], m["hair_outside_target"]["den"]) == (16, 24)
    assert (m["skin_false_hair"]["num"], m["skin_false_hair"]["den"]) == (6, 30)
    assert m["skin_false_hair"]["value"] == pytest.approx(0.2)
    assert (m["ear_false_hair"]["num"], m["ear_false_hair"]["den"]) == (4, 4)
    assert (m["coverage_ratio"]["num"], m["coverage_ratio"]["den"]) == (24, 24)


def test_mask_metrics_without_optional_labels_omit_those_metrics_instead_of_reporting_zero() -> None:
    m = mask_metrics(PRED, REF)

    assert "skin_false_hair" not in m and "ear_false_hair" not in m and "fg_iou" not in m
    assert "hair_iou" in m


def test_an_empty_denominator_is_reported_as_nan_not_as_a_perfect_score() -> None:
    m = mask_metrics(PRED, REF, visible_skin=np.zeros((10, 10), np.float32))

    assert m["skin_false_hair"]["den"] == 0
    assert math.isnan(m["skin_false_hair"]["value"])


def test_thresholds_are_strict_and_applied_to_prediction_and_reference_separately() -> None:
    pred = np.full((2, 2), 0.5, np.float32)
    ref = np.ones((2, 2), np.float32)

    at_half = mask_metrics(pred, ref, pred_threshold=0.5)
    below_half = mask_metrics(pred, ref, pred_threshold=0.35)

    assert at_half["hair_iou"]["num"] == 0 and below_half["hair_iou"]["num"] == 4


def test_soft_iou_is_sum_of_minima_over_sum_of_maxima() -> None:
    pred = np.array([[0.2, 0.8], [0.0, 1.0]], np.float32)
    ref = np.array([[0.6, 0.4], [0.0, 1.0]], np.float32)

    m = mask_metrics(pred, ref)

    assert m["soft_iou"]["num"] == pytest.approx(0.2 + 0.4 + 0.0 + 1.0)
    assert m["soft_iou"]["den"] == pytest.approx(0.6 + 0.8 + 0.0 + 1.0)


def test_foreground_iou_is_separate_from_hair_iou() -> None:
    ref_fg = _rect((10, 10), 0, 10, 0, 6)   # 60 px
    pred_fg = _rect((10, 10), 0, 10, 2, 8)  # 60 px, overlap cols 2-5 = 40 px, union 80

    m = mask_metrics(PRED, REF, ref_foreground=ref_fg, pred_foreground=pred_fg)

    assert (m["fg_iou"]["num"], m["fg_iou"]["den"]) == (40, 80)
    assert m["hair_iou"]["value"] == pytest.approx(0.2)


def test_confidence_weights_scale_every_pixel_count() -> None:
    w = np.ones((10, 10), np.float32)
    w[2:4, 2:6] = 0.5          # the 8 overlap pixels count half
    w[4:6, 2:5] = 0.0          # the 6 skin false positives are not trusted at all

    m = mask_metrics(PRED, REF, visible_skin=SKIN, weight=w)

    assert m["hair_iou"]["num"] == pytest.approx(4.0)
    assert m["hair_iou"]["den"] == pytest.approx(40 - 4 - 6)
    assert m["skin_false_hair"]["num"] == pytest.approx(0.0)
    assert m["skin_false_hair"]["den"] == pytest.approx(24.0)


def test_threshold_sweep_gives_iou_at_each_prediction_threshold() -> None:
    pred = np.array([[0.2, 0.6], [0.9, 0.0]], np.float32)
    ref = np.array([[1.0, 1.0], [1.0, 0.0]], np.float32)

    sweep = threshold_sweep(pred, ref, thresholds=[0.1, 0.5, 0.8])

    assert [s["threshold"] for s in sweep] == [0.1, 0.5, 0.8]
    assert [s["hair_iou"] for s in sweep] == pytest.approx([1.0, 2 / 3, 1 / 3])


def test_pooling_keeps_the_view_mean_the_pixel_pooled_ratio_and_the_worst_view() -> None:
    per_view = {
        "front": {"num": 1, "den": 100, "value": 0.01},
        "rear": {"num": 60, "den": 100, "value": 0.60},
        "side": {"num": 0, "den": 300, "value": 0.0},
    }

    pooled = pool_ratios(per_view, higher_is_better=False)

    assert pooled["mean_of_views"] == pytest.approx((0.01 + 0.60 + 0.0) / 3)
    assert pooled["pooled"] == pytest.approx(61 / 500)
    assert pooled["num"] == 61 and pooled["den"] == 500
    assert pooled["worst_view"] == "rear" and pooled["worst"] == pytest.approx(0.60)
    assert pooled["n_views"] == 3


def test_pooling_skips_views_without_a_denominator_and_says_how_many() -> None:
    per_view = {"a": {"num": 2, "den": 10, "value": 0.2}, "b": {"num": 0, "den": 0, "value": float("nan")}}

    pooled = pool_ratios(per_view, higher_is_better=True)

    assert pooled["n_views"] == 1 and pooled["n_views_without_denominator"] == 1
    assert pooled["mean_of_views"] == pytest.approx(0.2)


def test_signed_silhouette_distance_is_positive_for_overshoot_and_negative_for_undershoot() -> None:
    ref = _rect((40, 40), 10, 30, 10, 30) > 0.5
    grown = _rect((40, 40), 8, 32, 8, 32) > 0.5
    shrunk = _rect((40, 40), 13, 27, 13, 27) > 0.5

    same = signed_silhouette_distance(ref, ref)
    over = signed_silhouette_distance(grown, ref)
    under = signed_silhouette_distance(shrunk, ref)

    assert same["max_abs_px"] == 0.0 and same["n_boundary_px"] == 76
    assert over["median_px"] == pytest.approx(2.0) and over["min_px"] > 0
    assert over["max_abs_px"] == pytest.approx(math.sqrt(8.0))
    assert under["median_px"] == pytest.approx(-3.0) and under["max_px"] < 0


def test_boundary_f_score_counts_boundary_pixels_within_the_tolerance() -> None:
    ref = _rect((40, 40), 10, 30, 10, 30) > 0.5
    shifted = _rect((40, 40), 10, 30, 12, 32) > 0.5   # same square moved 2 px to the right

    exact = boundary_f_score(ref, ref, tolerance_px=1.0)
    loose = boundary_f_score(shifted, ref, tolerance_px=2.0)
    tight = boundary_f_score(shifted, ref, tolerance_px=0.5)

    assert exact["f_score"] == pytest.approx(1.0)
    assert loose["f_score"] == pytest.approx(1.0)
    # With no slack only the coinciding parts of the two horizontal edges match: columns 12-29 on the top
    # and bottom rows, 18 px each, of a 76 px boundary.
    assert tight["precision"]["num"] == 36 and tight["precision"]["den"] == 76
    assert tight["recall"]["num"] == 36 and tight["recall"]["den"] == 76
    assert tight["f_score"] == pytest.approx(36 / 76)


def test_eroded_common_mask_keeps_only_pixels_inside_both_masks_by_the_erosion_radius() -> None:
    a = _rect((20, 20), 2, 18, 2, 18) > 0.5
    b = _rect((20, 20), 4, 20, 4, 20) > 0.5     # common region rows/cols 4-17 (14 x 14)

    common = eroded_common_mask(a, b, erode_px=2)

    assert common.sum() == 10 * 10
    assert common[6:16, 6:16].all()


def test_color_difference_reports_ciede2000_statistics_on_the_region_only() -> None:
    ref = np.full((4, 4, 3), 128, np.uint8)
    pred = ref.copy()
    pred[0, :] = (200, 60, 60)                      # a strongly different row outside the region
    region = np.zeros((4, 4), bool)
    region[1:, :] = True
    pred[1, 0] = (140, 128, 128)                    # one mildly different pixel inside the region

    d = color_difference(pred, ref, region)

    assert d["n_px"] == 12
    assert d["median_de00"] == pytest.approx(0.0, abs=1e-9)
    assert 0.0 < d["max_de00"] < 10.0
    assert d["mean_de00"] == pytest.approx(d["max_de00"] / 12)
    assert d["p90_de00"] >= d["median_de00"]


def test_color_difference_on_an_empty_region_is_nan_with_zero_pixels() -> None:
    img = np.zeros((2, 2, 3), np.uint8)

    d = color_difference(img, img, np.zeros((2, 2), bool))

    assert d["n_px"] == 0 and math.isnan(d["median_de00"])


def test_psnr_of_a_uniform_tenth_error_is_20_db() -> None:
    a = np.full((8, 8, 3), 0.5, np.float64)
    b = a + 0.1

    assert psnr(a, b) == pytest.approx(20.0)
    assert psnr(a, a) == float("inf")
    region = np.zeros((8, 8), bool)
    region[:2] = True
    b2 = a.copy()
    b2[4:] += 0.3                                   # error only outside the region
    assert psnr(a, b2, region) == float("inf")


def test_ssim_of_two_flat_images_follows_the_closed_form_and_identity_is_one() -> None:
    x = np.full((32, 32), 0.2, np.float64)
    y = np.full((32, 32), 0.6, np.float64)
    c1 = 0.01**2

    assert ssim(x, x) == pytest.approx(1.0)
    assert ssim(x, y) == pytest.approx((2 * 0.2 * 0.6 + c1) / (0.2**2 + 0.6**2 + c1), rel=1e-6)


def test_gmsd_is_zero_for_identical_images_and_grows_with_distortion() -> None:
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:64, 0:64]
    img = 0.5 + 0.4 * np.sin(xx / 3.0) * np.cos(yy / 5.0)
    small = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)
    large = np.clip(img + rng.normal(0, 0.15, img.shape), 0, 1)

    assert gmsd(img, img) == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < gmsd(small, img) < gmsd(large, img)


def test_depth_error_is_reported_in_millimetres_on_the_region() -> None:
    gt = np.full((4, 4), 0.800, np.float64)
    pred = gt.copy()
    pred[0, :] += 0.002
    pred[1, :] -= 0.006
    pred[3, :] += 0.5                                # outside the region
    region = np.zeros((4, 4), bool)
    region[:3] = True

    d = depth_error_mm(pred, gt, region)

    assert d["n_px"] == 12
    assert d["median_abs_mm"] == pytest.approx(2.0)
    assert d["p95_abs_mm"] == pytest.approx(6.0)
    assert d["mean_signed_mm"] == pytest.approx((4 * 2.0 - 4 * 6.0) / 12)


def test_tangent_angle_error_is_unsigned_so_opposite_directions_agree() -> None:
    ref = np.zeros((2, 2, 2), np.float64)
    ref[..., 0] = 1.0                                # all along +x
    pred = np.zeros((2, 2, 2), np.float64)
    pred[0, 0] = (-1.0, 0.0)                         # opposite direction: 0 degrees
    pred[0, 1] = (math.cos(math.radians(30)), math.sin(math.radians(30)))
    pred[1, 0] = (0.0, 1.0)                          # perpendicular: 90 degrees
    pred[1, 1] = (2.0, 0.0)                          # not unit length: still 0 degrees
    region = np.ones((2, 2), bool)

    d = tangent_angle_error_deg(pred, ref, region)

    assert d["n_px"] == 4
    assert d["median_deg"] == pytest.approx(15.0)
    assert d["max_deg"] == pytest.approx(90.0)


def test_a_pinhole_between_strands_does_not_move_the_outline_metrics() -> None:
    from moppet.hairbench.metrics import interior_hole_share

    ref = _rect((40, 40), 10, 30, 10, 30) > 0.5
    holed = ref.copy()
    holed[20, 20] = False                                  # one background pixel showing through the hair

    sil = signed_silhouette_distance(holed, ref)
    f1 = boundary_f_score(holed, ref, tolerance_px=1.0)

    assert sil["n_boundary_px"] == 76 and sil["max_abs_px"] == 0.0 and sil["p95_abs_px"] == 0.0
    assert f1["f_score"] == pytest.approx(1.0)
    assert f1["precision"]["den"] == 76 and f1["recall"]["den"] == 76
    share = interior_hole_share(holed)
    assert share["num"] == 1 and share["den"] == 400 and interior_hole_share(ref)["num"] == 0


def test_holes_in_the_reference_are_filled_too_and_a_gap_open_to_the_background_is_not_a_hole() -> None:
    from moppet.hairbench.metrics import outline_mask

    solid = _rect((40, 40), 10, 30, 10, 30) > 0.5
    ref_with_hole = solid.copy()
    ref_with_hole[15:18, 15:18] = False
    notched = solid.copy()
    notched[10:20, 19:21] = False                          # a parting that reaches the edge of the hair

    assert signed_silhouette_distance(solid, ref_with_hole)["max_abs_px"] == 0.0
    assert np.array_equal(outline_mask(ref_with_hole), solid)
    assert np.array_equal(outline_mask(notched), notched)
    assert signed_silhouette_distance(notched, solid)["max_abs_px"] > 5.0

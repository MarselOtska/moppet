"""Standardized evaluation of one rendered view against its reference, and pooling over views by split."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from moppet.hairbench import metrics as M

RATIO_DIRECTION = {
    "hair_iou": True,
    "hair_precision": True,
    "hair_recall": True,
    "fg_iou": True,
    "soft_iou": True,
    "hair_outside_target": False,
    "skin_false_hair": False,
    "ear_false_hair": False,
}
# Scalars pooled as plain view means: (block, key, higher_is_better).
SCALARS = (
    ("boundary", "f_score", True),
    ("silhouette", "median_abs_px", False),
    ("silhouette", "p95_abs_px", False),
    ("silhouette", "median_abs_mm", False),
    ("silhouette", "p95_abs_mm", False),
    ("silhouette", "mean_px", None),
    ("color", "median_de00", False),
    ("color", "p90_de00", False),
    ("image", "psnr_hair", True),
    ("image", "ssim_hair", True),
    ("image", "gmsd_hair", False),
    ("depth", "median_abs_mm", False),
    ("depth", "p95_abs_mm", False),
    ("depth", "mean_signed_mm", None),
)
DEFAULT_SWEEP = (0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass
class ViewReference:
    """What one view is scored against. Masks are float 0..1 at the evaluation resolution."""

    name: str
    ref_rgb: np.ndarray
    ref_hair: np.ndarray
    visible_skin: np.ndarray | None = None
    ref_foreground: np.ndarray | None = None
    bare_foreground: np.ndarray | None = None
    mm_per_px: float | None = None
    confidence: np.ndarray | None = None
    visible_ear: np.ndarray | None = None


def evaluate_view(
    pred_rgb: np.ndarray,
    pred_alpha: np.ndarray,
    view: ViewReference,
    *,
    pred_threshold: float = 0.5,
    ref_threshold: float = 0.5,
    boundary_tolerance_px: float = 2.0,
    color_erode_px: int = 3,
    band_px: float = 4.0,
    sweep_thresholds: tuple[float, ...] = DEFAULT_SWEEP,
) -> dict:
    p = np.asarray(pred_alpha) > pred_threshold
    r = np.asarray(view.ref_hair) > ref_threshold
    pred_fg = None
    if view.bare_foreground is not None:
        pred_fg = (np.asarray(view.bare_foreground, dtype=bool) | p).astype(np.float32)

    def _masks(weight: np.ndarray | None) -> dict:
        return M.mask_metrics(
            pred_alpha, view.ref_hair,
            visible_skin=view.visible_skin, visible_ear=view.visible_ear,
            ref_foreground=view.ref_foreground if pred_fg is not None else None,
            pred_foreground=pred_fg if view.ref_foreground is not None else None,
            weight=weight, pred_threshold=pred_threshold, ref_threshold=ref_threshold,
        )

    out: dict = {
        "view": view.name,
        "thresholds": {"pred": pred_threshold, "ref": ref_threshold},
        "areas_px": {"pred_hair": int(p.sum()), "ref_hair": int(r.sum())},
        "masks": _masks(None),
    }
    if view.confidence is not None:
        out["masks_weighted"] = _masks(np.asarray(view.confidence, dtype=np.float64))
    out["threshold_sweep"] = M.threshold_sweep(pred_alpha, view.ref_hair, sweep_thresholds, ref_threshold=ref_threshold)

    bnd = M.boundary_f_score(p, r, tolerance_px=boundary_tolerance_px)
    bnd["f_by_tolerance_px"] = {str(t): M.boundary_f_score(p, r, tolerance_px=t)["f_score"] for t in (1.0, 2.0, 4.0, 8.0)}
    out["boundary"] = bnd

    sil = M.signed_silhouette_distance(p, r)
    if view.mm_per_px is not None:
        for k in ("mean", "median", "median_abs", "p95_abs", "max_abs", "min", "max"):
            sil[f"{k}_mm"] = sil[f"{k}_px"] * view.mm_per_px
    out["silhouette"] = sil
    out["holes"] = {"pred": M.interior_hole_share(p), "ref": M.interior_hole_share(r)}
    out["metric_spec_version"] = M.METRIC_SPEC_VERSION

    common = p & r
    out["color"] = M.color_difference(pred_rgb, view.ref_rgb, M.eroded_common_mask(p, r, erode_px=color_erode_px))
    band = ndimage.distance_transform_edt(~M.boundary_pixels(r)) <= band_px if r.any() else np.zeros_like(r)
    out["image"] = {
        "psnr_hair": M.psnr(pred_rgb, view.ref_rgb, common),
        "ssim_hair": M.ssim(pred_rgb, view.ref_rgb, common),
        "gmsd_hair": M.gmsd(pred_rgb, view.ref_rgb, common),
        "psnr_boundary_band": M.psnr(pred_rgb, view.ref_rgb, band),
        "ssim_boundary_band": M.ssim(pred_rgb, view.ref_rgb, band),
        "band_px": band_px,
    }
    return out


def _pool_scalar(values: dict[str, float], higher_is_better: bool | None) -> dict:
    finite = {v: x for v, x in values.items() if x is not None and not (isinstance(x, float) and math.isnan(x))}
    out = {"n_views": len(finite), "mean_of_views": float("nan"), "worst_view": None, "worst": float("nan")}
    if finite:
        out["mean_of_views"] = float(np.mean(list(finite.values())))
        if higher_is_better is not None:
            wv = (min if higher_is_better else max)(finite, key=lambda v: finite[v])
            out["worst_view"], out["worst"] = wv, finite[wv]
    return out


def summarize_views(results: dict[str, dict], *, fit_views: list[str], dev_validation_views: list[str], left_out_views: list[str] | tuple[str, ...] = ()) -> dict:
    """Pool per-view results inside each group; groups never mix.

    ``fit`` are the views this run was fitted to, ``dev_validation`` the views no fit may use, and
    ``left_out_views`` the fit-split views this particular run was not given (``fit_left_out``).
    """
    groups = [("fit", list(fit_views)), ("dev_validation", list(dev_validation_views))]
    if left_out_views:
        groups.append(("fit_left_out", list(left_out_views)))
    seen: dict[str, str] = {}
    for split, names in groups:
        for n in names:
            if n in seen:
                raise ValueError(f"views listed in both splits: {[n]} ({seen[n]} and {split})")
            seen[n] = split
    summary: dict = {}
    for split, names in groups:
        present = [n for n in names if n in results]
        block: dict = {"views": present}
        for key in ("masks", "masks_weighted"):
            for metric, hib in RATIO_DIRECTION.items():
                per_view = {n: results[n][key][metric] for n in present if key in results[n] and metric in results[n][key]}
                if per_view:
                    block[metric if key == "masks" else f"{metric}_weighted"] = M.pool_ratios(per_view, higher_is_better=hib)
        cov = {n: results[n]["masks"]["coverage_ratio"]["value"] for n in present}
        if cov:
            wv = max(cov, key=lambda n: abs(cov[n] - 1.0))
            block["coverage_ratio"] = {"n_views": len(cov), "mean_of_views": float(np.mean(list(cov.values()))), "worst_view": wv, "worst": cov[wv]}
        for blk, k, hib in SCALARS:
            per_view = {n: results[n][blk].get(k) for n in present if blk in results[n] and k in results[n][blk]}
            if per_view:
                block[f"{blk}.{k}"] = _pool_scalar(per_view, hib)
        summary[split] = block
    fit_iou = summary["fit"].get("hair_iou", {}).get("mean_of_views", float("nan"))
    dev_iou = summary["dev_validation"].get("hair_iou", {}).get("mean_of_views", float("nan"))
    summary["gap"] = {"hair_iou_fit_minus_dev_validation": fit_iou - dev_iou}
    return summary

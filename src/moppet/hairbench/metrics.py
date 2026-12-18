"""Standardized hair benchmark metrics.

Every ratio is returned as ``{"num", "den", "value"}`` so a per-view number can be re-derived from pixel
counts and several views can be pooled exactly. A ratio with an empty denominator has ``value = nan``; it is
never reported as zero or as a perfect score.

Definitions (see ``benchmarks/hair/metric_spec.md``):

* Binary masks are ``x > threshold`` (strict), with separate thresholds for prediction and reference.
* ``skin_false_hair`` = predicted hair on visible non-hair skin / visible non-hair skin.
* ``hair_outside_target`` = predicted hair outside the reference hair / predicted hair.
* Signed silhouette distance is measured at the prediction's boundary pixels: positive outside the
  reference region (overshoot), negative inside it (undershoot), 0 on the reference boundary.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy import ndimage

from moppet.hairbench.color import ciede2000, srgb_to_lab

Ratio = dict[str, float]

METRIC_SPEC_VERSION = 2            # benchmarks/hair/metric_spec.md


def _ratio(num: float, den: float) -> Ratio:
    num = float(num)
    den = float(den)
    if num == int(num) and den == int(den):
        num, den = int(num), int(den)
    return {"num": num, "den": den, "value": (num / den) if den > 0 else float("nan")}


def _count(mask: np.ndarray, weight: np.ndarray | None) -> float:
    return float(mask.sum()) if weight is None else float((weight * mask).sum())


def mask_metrics(
    pred_alpha: np.ndarray,
    ref_hair: np.ndarray,
    *,
    visible_skin: np.ndarray | None = None,
    visible_ear: np.ndarray | None = None,
    ref_foreground: np.ndarray | None = None,
    pred_foreground: np.ndarray | None = None,
    weight: np.ndarray | None = None,
    pred_threshold: float = 0.5,
    ref_threshold: float = 0.5,
) -> dict[str, Ratio]:
    """Overlap metrics of one view. ``weight`` (0..1 per pixel) turns every pixel count into a weighted sum."""
    p = np.asarray(pred_alpha) > pred_threshold
    r = np.asarray(ref_hair) > ref_threshold
    w = None if weight is None else np.asarray(weight, dtype=np.float64)
    inter = _count(p & r, w)
    n_p = _count(p, w)
    n_r = _count(r, w)
    out: dict[str, Ratio] = {
        "hair_iou": _ratio(inter, _count(p | r, w)),
        "hair_precision": _ratio(inter, n_p),
        "hair_recall": _ratio(inter, n_r),
        "hair_outside_target": _ratio(_count(p & ~r, w), n_p),
        "coverage_ratio": _ratio(n_p, n_r),
    }
    pa = np.clip(np.asarray(pred_alpha, dtype=np.float64), 0.0, 1.0)
    ra = np.clip(np.asarray(ref_hair, dtype=np.float64), 0.0, 1.0)
    ww = 1.0 if w is None else w
    out["soft_iou"] = {"num": float((ww * np.minimum(pa, ra)).sum()), "den": float((ww * np.maximum(pa, ra)).sum()), "value": float("nan")}
    out["soft_iou"]["value"] = out["soft_iou"]["num"] / out["soft_iou"]["den"] if out["soft_iou"]["den"] > 0 else float("nan")
    if visible_skin is not None:
        s = np.asarray(visible_skin) > ref_threshold
        out["skin_false_hair"] = _ratio(_count(p & s, w), _count(s, w))
    if visible_ear is not None:
        e = np.asarray(visible_ear) > ref_threshold
        out["ear_false_hair"] = _ratio(_count(p & e, w), _count(e, w))
    if ref_foreground is not None and pred_foreground is not None:
        rf = np.asarray(ref_foreground) > ref_threshold
        pf = np.asarray(pred_foreground) > pred_threshold
        out["fg_iou"] = _ratio(_count(pf & rf, w), _count(pf | rf, w))
    return out


def threshold_sweep(pred_alpha: np.ndarray, ref_hair: np.ndarray, thresholds: Iterable[float], *, ref_threshold: float = 0.5) -> list[dict]:
    """Hair IoU as a function of the prediction threshold: how much a score depends on that choice."""
    out = []
    for t in thresholds:
        m = mask_metrics(pred_alpha, ref_hair, pred_threshold=float(t), ref_threshold=ref_threshold)
        out.append({"threshold": float(t), "hair_iou": m["hair_iou"]["value"], "coverage_ratio": m["coverage_ratio"]["value"]})
    return out


def pool_ratios(per_view: dict[str, Ratio], *, higher_is_better: bool) -> dict:
    """Combine one ratio over several views: plain mean of the views, pixel-pooled ratio, and the worst view."""
    valid = {v: r for v, r in per_view.items() if r["den"] > 0}
    num = sum(r["num"] for r in valid.values())
    den = sum(r["den"] for r in valid.values())
    out = {
        "n_views": len(valid),
        "n_views_without_denominator": len(per_view) - len(valid),
        "num": num,
        "den": den,
        "pooled": (num / den) if den > 0 else float("nan"),
        "mean_of_views": (sum(r["value"] for r in valid.values()) / len(valid)) if valid else float("nan"),
        "worst_view": None,
        "worst": float("nan"),
    }
    if valid:
        pick = min if higher_is_better else max
        wv = pick(valid, key=lambda v: valid[v]["value"])
        out["worst_view"], out["worst"] = wv, valid[wv]["value"]
    return out


def boundary_pixels(mask: np.ndarray) -> np.ndarray:
    """Pixels of ``mask`` that touch a non-mask pixel (4-neighbourhood); the image border counts as outside."""
    m = np.asarray(mask, dtype=bool)
    return m & ~ndimage.binary_erosion(m, border_value=0)


def outline_mask(mask: np.ndarray) -> np.ndarray:
    """``mask`` with its enclosed holes filled: the region inside the outer outline.

    Strand-level renders are full of pinholes; their edges are not the silhouette. A gap that connects to
    the outside (a parting reaching the hairline, space between two locks) is not a hole and stays open.
    """
    return ndimage.binary_fill_holes(np.asarray(mask, dtype=bool))


def interior_hole_share(mask: np.ndarray) -> Ratio:
    """Enclosed hole pixels over the pixels inside the outline: how much shows through the hair."""
    m = np.asarray(mask, dtype=bool)
    filled = outline_mask(m)
    return _ratio(int((filled & ~m).sum()), int(filled.sum()))


def signed_silhouette_distance(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Signed distance of the prediction's outline from the reference's, both taken on hole-filled masks."""
    p = outline_mask(pred)
    r = outline_mask(ref)
    bp = boundary_pixels(p)
    n = int(bp.sum())
    if n == 0 or not r.any():
        nan = float("nan")
        return {"n_boundary_px": n, "mean_px": nan, "median_px": nan, "median_abs_px": nan, "p95_abs_px": nan, "max_abs_px": nan, "min_px": nan, "max_px": nan}
    d_out = ndimage.distance_transform_edt(~r)
    d_in = ndimage.distance_transform_edt(np.pad(r, 1))[1:-1, 1:-1]
    sd = np.where(r, -(d_in - 1.0), d_out)[bp]
    a = np.abs(sd)
    return {
        "n_boundary_px": n,
        "mean_px": float(sd.mean()),
        "median_px": float(np.median(sd)),
        "median_abs_px": float(np.median(a)),
        "p95_abs_px": float(np.percentile(a, 95)),
        "max_abs_px": float(a.max()),
        "min_px": float(sd.min()),
        "max_px": float(sd.max()),
    }


def boundary_f_score(pred: np.ndarray, ref: np.ndarray, *, tolerance_px: float) -> dict:
    """F-score of the two outlines (hole-filled masks) within ``tolerance_px``."""
    bp = boundary_pixels(outline_mask(pred))
    br = boundary_pixels(outline_mask(ref))
    n_p, n_r = int(bp.sum()), int(br.sum())
    hit_p = int((ndimage.distance_transform_edt(~br)[bp] <= tolerance_px).sum()) if n_p and n_r else 0
    hit_r = int((ndimage.distance_transform_edt(~bp)[br] <= tolerance_px).sum()) if n_p and n_r else 0
    precision, recall = _ratio(hit_p, n_p), _ratio(hit_r, n_r)
    pv, rv = precision["value"], recall["value"]
    f = (2 * pv * rv / (pv + rv)) if (n_p and n_r and (pv + rv) > 0) else (float("nan") if not (n_p and n_r) else 0.0)
    return {"tolerance_px": float(tolerance_px), "precision": precision, "recall": recall, "f_score": f}


def eroded_common_mask(a: np.ndarray, b: np.ndarray, *, erode_px: int) -> np.ndarray:
    """Pixels inside both masks and at least ``erode_px`` (chessboard) away from the edge of their overlap."""
    common = np.asarray(a, dtype=bool) & np.asarray(b, dtype=bool)
    if erode_px <= 0:
        return common
    return ndimage.binary_erosion(common, structure=np.ones((3, 3), bool), iterations=int(erode_px), border_value=0)


def color_difference(pred_rgb: np.ndarray, ref_rgb: np.ndarray, region: np.ndarray) -> dict:
    """Per-pixel CIEDE2000 between two display-referred sRGB images on ``region``."""
    reg = np.asarray(region, dtype=bool)
    n = int(reg.sum())
    if n == 0:
        nan = float("nan")
        return {"n_px": 0, "mean_de00": nan, "median_de00": nan, "p90_de00": nan, "max_de00": nan}
    de = ciede2000(srgb_to_lab(np.asarray(pred_rgb)[reg]), srgb_to_lab(np.asarray(ref_rgb)[reg]))
    return {
        "n_px": n,
        "mean_de00": float(de.mean()),
        "median_de00": float(np.median(de)),
        "p90_de00": float(np.percentile(de, 90)),
        "max_de00": float(de.max()),
    }


def _unit(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img)
    return img.astype(np.float64) / 255.0 if img.dtype == np.uint8 else img.astype(np.float64)


def _luma(img: np.ndarray) -> np.ndarray:
    x = _unit(img)
    return x if x.ndim == 2 else x[..., 0] * 0.2126 + x[..., 1] * 0.7152 + x[..., 2] * 0.0722


def psnr(a: np.ndarray, b: np.ndarray, region: np.ndarray | None = None) -> float:
    """PSNR in dB for images scaled 0..1 (uint8 is divided by 255); infinite when the images are equal."""
    d = _unit(a) - _unit(b)
    if region is not None:
        d = d[np.asarray(region, dtype=bool)]
    if d.size == 0:
        return float("nan")
    mse = float(np.mean(d * d))
    return float("inf") if mse == 0.0 else -10.0 * math.log10(mse)


def ssim(a: np.ndarray, b: np.ndarray, region: np.ndarray | None = None) -> float:
    """Mean SSIM (Wang et al. 2004: 11-tap Gaussian window, sigma 1.5, K1 0.01, K2 0.03) on luma, 0..1 range."""
    x, y = _luma(a), _luma(b)
    c1, c2 = 0.01**2, 0.03**2

    def blur(z: np.ndarray) -> np.ndarray:
        return ndimage.gaussian_filter(z, sigma=1.5, truncate=3.5, mode="reflect")

    mx, my = blur(x), blur(y)
    vx = blur(x * x) - mx * mx
    vy = blur(y * y) - my * my
    cxy = blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    if region is not None:
        s = s[np.asarray(region, dtype=bool)]
    return float(s.mean()) if s.size else float("nan")


def gmsd(a: np.ndarray, b: np.ndarray, region: np.ndarray | None = None) -> float:
    """Gradient magnitude similarity deviation (Xue et al. 2014) on luma, 0..1 range; 0 = identical, lower is better.

    A formula-only perceptual metric: no learned weights. Images are 2x box-downsampled, Prewitt gradient
    magnitudes are compared with constant c = 0.0026 and the standard deviation of the similarity map is
    returned. ``region`` is downsampled with the images.
    """
    x, y = _luma(a), _luma(b)
    h, w = (x.shape[0] // 2) * 2, (x.shape[1] // 2) * 2

    def down(z: np.ndarray) -> np.ndarray:
        z = z[:h, :w]
        return 0.25 * (z[0::2, 0::2] + z[1::2, 0::2] + z[0::2, 1::2] + z[1::2, 1::2])

    def grad_mag(z: np.ndarray) -> np.ndarray:
        gx = ndimage.prewitt(z, axis=1, mode="reflect") / 3.0
        gy = ndimage.prewitt(z, axis=0, mode="reflect") / 3.0
        return np.hypot(gx, gy)

    mx, my = grad_mag(down(x)), grad_mag(down(y))
    c = 0.0026
    gms = (2.0 * mx * my + c) / (mx * mx + my * my + c)
    if region is not None:
        gms = gms[down(np.asarray(region, dtype=np.float64)) > 0.5]
    return float(gms.std()) if gms.size else float("nan")


def depth_error_mm(pred_depth_m: np.ndarray, gt_depth_m: np.ndarray, region: np.ndarray) -> dict:
    reg = np.asarray(region, dtype=bool)
    n = int(reg.sum())
    if n == 0:
        nan = float("nan")
        return {"n_px": 0, "median_abs_mm": nan, "p95_abs_mm": nan, "mean_signed_mm": nan}
    e = (np.asarray(pred_depth_m, dtype=np.float64)[reg] - np.asarray(gt_depth_m, dtype=np.float64)[reg]) * 1000.0
    a = np.abs(e)
    return {"n_px": n, "median_abs_mm": float(np.median(a)), "p95_abs_mm": float(np.percentile(a, 95)), "mean_signed_mm": float(e.mean())}


def tangent_angle_error_deg(pred_tangent: np.ndarray, ref_tangent: np.ndarray, region: np.ndarray) -> dict:
    """Unsigned angle between two 2D direction fields (H, W, 2) on ``region``: 0..90 degrees."""
    reg = np.asarray(region, dtype=bool)
    p = np.asarray(pred_tangent, dtype=np.float64)[reg]
    r = np.asarray(ref_tangent, dtype=np.float64)[reg]
    norm = np.linalg.norm(p, axis=-1) * np.linalg.norm(r, axis=-1)
    ok = norm > 1e-12
    n = int(ok.sum())
    if n == 0:
        nan = float("nan")
        return {"n_px": 0, "median_deg": nan, "p90_deg": nan, "max_deg": nan}
    cos = np.clip(np.abs((p[ok] * r[ok]).sum(-1)) / norm[ok], 0.0, 1.0)
    ang = np.degrees(np.arccos(cos))
    return {"n_px": n, "median_deg": float(np.median(ang)), "p90_deg": float(np.percentile(ang, 90)), "max_deg": float(ang.max())}

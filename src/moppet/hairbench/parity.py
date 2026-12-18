"""Cross-backend silhouette parity on one set of strands: Cycles hair mask versus Gaussian coverage variants."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from moppet.core.paths import package_root
from moppet.hairbench import metrics as M
from moppet.hairbench.camera import Camera
from moppet.hairbench.cases import load_bare_depth
from moppet.hairbench.render import CoverageSettings, render_strand_coverage


CYCLES_TAPER_EXPONENT = 1.55          # blender/render_studio_hair_cycles.py: radius = root (1 - t^1.55) + tip t^1.55
CYCLES_RADIUS_SCALE_RANGE = (0.08, 2.5)   # the same script clips a stored per-point radius scale to this range
_RADIUS_SCALE_VARIANT = "physical_unclamped_cycles_taper_radius_scale"


def coverage_variants(root_radius_m: float, tip_radius_m: float, *, with_radius_scale: bool = False) -> dict[str, CoverageSettings]:
    """The ablation ladder from the legacy coverage to what Cycles was given, one change at a time.

    ``with_radius_scale`` adds the rung that applies the run's stored per-point radius scale (see
    ``variant_uses_radius_scale``); the settings of that rung equal the one before it.
    """
    phys = CoverageSettings.physical(root_radius_m, tip_radius_m)
    clamped = phys.with_engine_clamps()
    taper = replace(phys, taper_exponent=CYCLES_TAPER_EXPONENT, taper_at_segment_midpoint=True, label="as unclamped, with the Cycles width profile")
    out = {
        "v0_legacy_width": CoverageSettings(),
        "physical_width_only": replace(clamped, compensate_dilation=False, supersample=1, label="physical sigma, no compensation, 1x, engine clamps"),
        "physical_compensated_1x": replace(clamped, supersample=1, label="physical sigma, compensated, 1x, engine clamps"),
        "physical_compensated_2x_engine_clamps": replace(clamped, label="physical sigma, compensated, 2x, engine clamps (60 um floor, 12 mm cap, 36 px tile radius)"),
        "physical_unclamped": phys,
        "physical_unclamped_cycles_taper": taper,
    }
    if with_radius_scale:
        out[_RADIUS_SCALE_VARIANT] = replace(taper, label="as the Cycles width profile, with the run's stored per-point radius scale")
    out["side_no_width_floor"] = replace(clamped, min_sigma_m=phys.min_sigma_m, label="engine clamps, without the 60 um width floor only")
    out["side_no_length_limits"] = replace(clamped, max_splat_length_m=phys.max_splat_length_m, max_segment_px=phys.max_segment_px, label="engine clamps, without the length cap and tile truncation only")
    out["physical_unclamped_cycles_taper_half_pixel_late"] = replace(taper, pixel_center_offset=0.0, label="as the Cycles width profile, without the half-pixel correction")
    out["physical_unclamped_cycles_taper_bishop"] = replace(taper, backend="bishop", label="as the Cycles width profile, through the Bishop track")
    return out


def variant_uses_radius_scale(name: str) -> bool:
    return name == _RADIUS_SCALE_VARIANT


def parity_ablation(case: dict, strands: np.ndarray, cycles_mask_dir: Path, mask_prefix: str, *, root_radius_m: float, tip_radius_m: float, radius_scale: np.ndarray | None = None, root: Path | None = None) -> dict:
    """``radius_scale`` (N, P): the per-point radius scale the run handed to Cycles, if it stored one."""
    root = Path(root) if root is not None else package_root()
    variants = coverage_variants(root_radius_m, tip_radius_m, with_radius_scale=radius_scale is not None)
    scale = None if radius_scale is None else np.clip(np.asarray(radius_scale, dtype=np.float32), *CYCLES_RADIUS_SCALE_RANGE)
    out: dict = {
        "cycles_radius_m": [root_radius_m, tip_radius_m],
        "radius_scale": None if scale is None else {"min": float(scale.min()), "median": float(np.median(scale)), "max": float(scale.max())},
        "variants": {k: asdict(v) for k, v in variants.items()}, "per_view": {},
    }
    for vn, v in case["views"].items():
        cam = Camera.from_view(v)
        cyc_soft = cv2.imread(str(Path(cycles_mask_dir) / f"{mask_prefix}{vn}.png"), 0).astype(np.float32) / 255.0
        cyc = cyc_soft > 0.5
        bd = load_bare_depth(case, vn, root=root)
        row: dict = {"cycles_area_px": int(cyc.sum())}
        for name, st in variants.items():
            alpha = render_strand_coverage(strands, cam, bd, settings=st, radius_scale=scale if variant_uses_radius_scale(name) else None)["alpha"]
            g = alpha > 0.5
            sd = M.signed_silhouette_distance(g, cyc)
            row[name] = {
                "iou_vs_cycles": float((g & cyc).sum() / max((g | cyc).sum(), 1)),
                "soft_iou_vs_cycles": float(np.minimum(alpha, cyc_soft).sum() / max(np.maximum(alpha, cyc_soft).sum(), 1e-9)),
                "area_ratio": float(g.sum() / max(cyc.sum(), 1)),
                "signed_distance_median_px": sd["median_px"],
                "signed_distance_p95_abs_px": sd["p95_abs_px"],
            }
        out["per_view"][vn] = row
    names = list(variants)
    out["summary"] = {
        n: {
            "mean_iou_vs_cycles": float(np.mean([out["per_view"][v][n]["iou_vs_cycles"] for v in out["per_view"]])),
            "worst_iou_vs_cycles": float(np.min([out["per_view"][v][n]["iou_vs_cycles"] for v in out["per_view"]])),
            "mean_area_ratio": float(np.mean([out["per_view"][v][n]["area_ratio"] for v in out["per_view"]])),
            "mean_signed_distance_median_px": float(np.mean([out["per_view"][v][n]["signed_distance_median_px"] for v in out["per_view"]])),
        }
        for n in names
    }
    return out

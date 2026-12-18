"""Estimate brow coverage, fibre spread and pigment using fitted neutral portrait strips."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from moppet.fit3d.identity_refine import Observation
from moppet.stages.features import FEATURE_GROUPS


def _estimate_pigment(selected: np.ndarray, surround: np.ndarray, scatter: float) -> np.ndarray:
    """Reduce a local cast while conserving the estimated dark fibre luminance.

    Skin visible through sparse hairs and indirect light both affect apparent
    hue. A full white balance on the skin would incorrectly cancel its own
    chroma. Use only a bounded fraction of that correction. Sample a lower
    quantile where more highlights are present, since the atlas adds those.
    """
    weights = np.array([0.24, 0.66, 0.10])
    observed = np.percentile(selected, 50 - min(16, scatter * 400), axis=0)
    cast = surround / max(float(surround @ weights), 0.09)
    neutral = observed / np.clip(cast, 0.56, 1.68)**0.68
    luminance = float(observed @ weights)
    return np.clip(neutral * (luminance / max(float(neutral @ weights), 1e-8)), 0, 1)


def _measure(rgb: np.ndarray, points: np.ndarray) -> dict[str, float | list[float]] | None:
    # Map a normalized strip to the two observed brow traces, including clean
    # adjacent skin for local illumination and complexion cancellation.
    if points.shape != (10, 2) or not np.isfinite(points).all():
        return None
    lo, hi = points[:5][::-1], points[5:][::-1]
    mid = (lo + hi) / 2
    s = np.r_[0.0, np.linalg.norm(np.diff(mid, axis=0), axis=1).cumsum()]
    if not np.isfinite(s).all() or s[-1] < 68 or np.any(np.diff(s) <= 0.01 * s[-1]):
        return None
    if np.any(lo[:, 1] - hi[:, 1] < 1):
        return None
    u = np.linspace(0.0, s[-1], 96)
    v = np.linspace(-0.6, 1.75, 48)[:, None, None]
    a = np.column_stack([np.interp(u, s, x) for x in lo.T])
    b = np.column_stack([np.interp(u, s, x) for x in hi.T])
    xy = (1 - v) * a + v * b
    if np.any(xy < 1) or np.any(xy >= [rgb.shape[1] - 2, rgb.shape[0] - 2]):
        return None
    sample = cv2.remap(rgb, xy.astype(np.float32), None, cv2.INTER_LINEAR).astype(float) / 255.0
    intensity = sample @ [0.24, 0.66, 0.10]
    skin = np.percentile(intensity[38:46], 65, axis=0)
    if np.median(skin) < 0.09:
        return None
    dark = np.percentile(intensity[9:34], 12, axis=0)
    contrast = (skin - dark) / np.maximum(skin, 0.10)
    depth = float(np.percentile(contrast[8:85], 62))
    if depth < 0.11:
        return None
    field = (skin[None] - intensity) / np.maximum(skin[None] * depth, 0.055)
    # Include local density variations, never store pixels in the generator.
    cover = np.clip((field - 0.15) / 0.85, 0, 1)
    density = np.mean(cover[8:35], axis=0).reshape(12, -1).mean(axis=1)
    select = (field > 0.80) & (v[..., 0] > 0.0) & (v[..., 0] < 1.05)
    if np.count_nonzero(select) < 80:
        return None
    # High-frequency bright peaks are a dispersion proxy, not a direct grey-hair measurement.
    lab = cv2.cvtColor(sample.astype(np.float32), cv2.COLOR_RGB2Lab)
    diff = lab[:, :, 0] - cv2.GaussianBlur(lab[:, :, 0], (0, 0), 1.25)
    bright = (diff > 5) & (field > 0.02)
    scatter = float(np.mean(bright[11:31, 6:-6]))
    surround = np.median(sample[38:46, 6:-6], axis=(0, 1))
    pigment = _estimate_pigment(sample[select], surround, scatter)
    return {
        "depth": depth, "density": density.tolist(),
        "pigment_srgb": pigment.tolist(), "scatter": scatter,
    }


def measure_brows(observations: list[Observation], views: list[Any]) -> dict[str, Any]:
    """Use observed front views only. Never transfer portrait pixels onto a card."""
    by_name = {v.name: v for v in views if v.kind == "front"}
    side_data: dict[str, list] = {"left": [], "right": []}
    seen = set()
    for obs in observations:
        view = by_name.get(obs.name)
        if view is None or not view.image_path or not Path(view.image_path).is_file():
            continue
        key = getattr(view, "source_sha256", None) or Path(view.image_path).resolve()
        if key in seen or min(obs.width, obs.height) <= 0:
            continue
        img = cv2.imread(str(view.image_path), cv2.IMREAD_COLOR)
        if img is None or img.shape[:2] != (obs.height, obs.width):
            continue
        seen.add(key)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        for side, records in side_data.items():
            ids = FEATURE_GROUPS["brow_" + side]
            if min(len(obs.confidence), len(obs.pixels)) <= max(ids) or not np.all(obs.confidence[ids] > 0.2):
                continue
            result = _measure(rgb, obs.pixels[ids])
            if result:
                records.append((obs.name, result))
    return {
        side: {
            "views": [name for name, _ in records],
            **{key: np.median([r[key] for _, r in records], axis=0).tolist() for key in records[0][1]},
        }
        for side, records in side_data.items() if records
    }

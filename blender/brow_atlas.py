"""Bake unique, reference-conditioned hair coverage for each fitted eyebrow strip.

The regular mesh already carries skin attachment and expression support. Keep
its topology and material. Use one padded UV band per strip. The analytic
curves describe projected coverage, not additional simulated geometry.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _srgb_to_linear(value: np.ndarray) -> np.ndarray:
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055)**2.4)


def _linear_to_srgb(value: np.ndarray) -> np.ndarray:
    return np.where(value <= 0.0031308, 12.92 * value, 1.055 * value**(1 / 2.4) - 0.055)


def _sweep(
    roots: np.ndarray, layer: float, rng: np.random.Generator, dispersion: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Growth begins upright medially and turns with the arch before converging laterally."""
    count = len(roots)
    t = np.linspace(0, 1, 21)[None, :]
    u = roots[:, None]
    lateral = 1.0 - np.exp(-u * 6.0)
    toward_lower = rng.random((count, 1)) < (0.10 + 0.61 * dispersion) * layer**2.3 * lateral
    root = rng.beta(1.9, 4.2, size=(count, 1)) * 0.93 + 0.010
    root = np.where(toward_lower, 1.0 - root, root)
    reach = (0.018 + 0.107 * lateral) * rng.uniform(0.6, 1.34, (count, 1))
    reach += rng.normal(0.0, 0.011 * dispersion, (count, 1))
    reach = np.clip(reach, -0.006, 0.989 - u)
    # Vary the trajectory without changing the anchor position.
    swing = rng.normal(0, 0.009 * dispersion, (count, 1))
    x = u + reach * t * (0.59 + 0.41 * t) + swing * np.sin(np.pi * t)
    fall = rng.uniform(0.35, 0.93, (count, 1)) * (1.0 - (0.34 - 0.11 * dispersion) * lateral)
    fall *= 1.0 - 0.41 * layer * lateral
    fall = np.where(toward_lower, fall * np.clip(0.48 * dispersion, 0.05, 0.75), fall)
    y = root + np.where(toward_lower, -fall, fall) * (1.64 * t - 0.64 * t**2)
    y += rng.normal(0, 0.120 * dispersion, (count, 1)) * t**2
    y += (0.086 - 0.128 * lateral) * np.sin(t * np.pi)
    return x, y


def _coverage(
    image: np.ndarray, x: np.ndarray, y: np.ndarray, width_px: np.ndarray,
    color: np.ndarray, opacity: np.ndarray,
) -> None:
    """Integrate a tapered bundle using nearest projections on short line segments."""
    if not len(x):
        return
    h, w = image.shape[:2]
    # Rasterize compact segment bounds rather than evaluating the full atlas for each fibre.
    a, b = x[:, :-1], y[:, :-1]
    dx, dy = np.diff(x), np.diff(y)
    lo_x = np.floor(np.minimum(a, a + dx) - 2).astype(int)
    lo_y = np.floor(np.minimum(b, b + dy) - 2).astype(int)
    i = np.arange(int(np.ceil(np.abs(dx).max())) + 5)
    j = np.arange(int(np.ceil(np.abs(dy).max())) + 5)
    px = lo_x[:, :, None, None] + i[None, None, None, :]
    py = lo_y[:, :, None, None] + j[None, None, :, None]
    t = ((px - a[:, :, None, None]) * dx[:, :, None, None]
         + (py - b[:, :, None, None]) * dy[:, :, None, None])
    t = np.clip(t / np.maximum(dx**2 + dy**2, 1e-7)[:, :, None, None], 0, 1)
    d2 = ((px - a[:, :, None, None] - dx[:, :, None, None] * t)**2
          + (py - b[:, :, None, None] - dy[:, :, None, None] * t)**2)
    s = (np.arange(a.shape[1])[None, :, None, None] + t) / a.shape[1]
    radius = width_px[:, None, None, None] * 0.5 * (1.0 - 0.91 * s**1.65)
    alpha = np.clip(radius + 0.5 - np.sqrt(d2), 0, 1)
    alpha *= np.clip(radius * 2, 0, 1)
    alpha *= np.clip(0.45 + s * 9.0, 0, 1) * np.minimum((1.0 - s) * 14.0, 1)
    alpha *= opacity[:, None, None, None]
    hit = (alpha > 0) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
    fibre, segment, iy, ix = np.nonzero(hit)
    col = px[fibre, segment, 0, ix]
    row = py[fibre, segment, iy, 0]
    amount = alpha[hit]
    if not len(amount):
        return
    # One fragment per fibre/texel even on tight bends.
    packed = (row * w + col) * len(x) + fibre
    order = np.lexsort((-amount, packed))
    keep = order[np.r_[True, np.diff(packed[order]) != 0]]
    key = (row[keep], col[keep])
    a_sum = np.zeros((h, w))
    accum = np.zeros((h, w, 3))
    trans = np.ones((h, w))
    np.add.at(a_sum, key, amount[keep])
    np.add.at(accum, key, amount[keep, None] * color[fibre[keep]])
    np.multiply.at(trans, key, 1.0 - amount[keep])
    active = a_sum > 0
    image[active, :3] = accum[active] / a_sum[active, None]
    image[:, :, 3] = 1.0 - trans


def _resolve(tex: np.ndarray) -> np.ndarray:
    """Integrate two vertical samples in linear premultiplied color and store straight sRGB."""
    pairs = tex.reshape(len(tex) // 2, 2, tex.shape[1], 4)
    rgb = pairs[..., :3]
    alpha = pairs[..., 3:]
    coverage = alpha.sum(axis=1)
    linear = np.where(
        coverage > 0, (rgb * alpha).sum(axis=1) / np.maximum(coverage, 1e-8), rgb.mean(axis=1),
    )
    return np.concatenate((_linear_to_srgb(linear), coverage / 2), axis=-1)


def brow_atlas(
    profiles: dict[str, Any], layers: int = 6,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Generate a 1024 by 512 RGBA atlas with non-overlapping medial-first bands."""
    if not 2 <= layers <= 12:
        raise ValueError("Unsupported layer count")
    width, height = 1024, 1024
    tex = np.zeros((height, width, 4), dtype=np.float32)
    rows = height // (2 * layers)
    pad = max(3, int(rows * 0.05))
    bands = []
    for seed, side in enumerate(("left", "right"), 518235):
        rng = np.random.default_rng(seed)
        stats = profiles[side]
        pigment = np.asarray(stats["pigment_srgb"], dtype=float)
        concentration = np.asarray(stats["density"], dtype=float)
        scalars = np.asarray([stats["depth"], stats["scatter"]], dtype=float)
        if pigment.shape != (3,) or concentration.shape != (12,) or scalars.shape != (2,):
            raise ValueError("Unexpected brow profile shape")
        if not np.isfinite(np.r_[pigment, concentration, scalars]).all():
            raise ValueError("Non-finite brow profile")
        pigment = np.clip(pigment, 0.075, 0.85)
        concentration = np.clip(concentration, 0, 1)
        tone = np.clip(scalars[0], 0.12, 0.86)
        scattering = np.clip(scalars[1], 0, 0.15)
        variation = np.clip(0.12 + scattering * 16, 0.18, 1.35)
        for k in range(layers):
            bottom = len(bands) * rows
            canvas = tex[bottom + pad:bottom + rows - pad]
            canvas[:, :, :3] = _srgb_to_linear(pigment)
            bands.append(((bottom + pad + 0.5) / height, (bottom + rows - pad - 0.5) / height))
            level = k / (layers - 1)
            # Keep samples stable when the measured density changes in one
            # patch. All layers draw from a fixed set of candidate fibres.
            n = 352
            u = (np.arange(n) + rng.uniform(-0.7, 1.7, n)) / n
            density = np.interp(u, np.linspace(1 / 24, 23 / 24, 12), concentration)
            retain = (0.40 + 0.41 * density + 0.31 * tone) * (0.91 + 0.09 * np.sin(level * np.pi))
            if k == layers - 1:
                retain *= 0.80
            take = (u > 0.004) & (u < 0.97) & (rng.random(n) < retain)
            x, y = _sweep(u, level, rng, variation)
            x, y = x * (width - 1), y * (len(canvas) - 1)
            # Project a width in metres onto a typical 42 mm brow span.
            diameter_m = rng.uniform(0.000052, 0.000096, n)
            width_px = diameter_m * width / 0.042
            width_px *= (1.00 + 0.17 * density) * (1.0 - 0.07 * u**2)
            rgb = pigment[None] * rng.lognormal(-0.085, 0.12 + variation * 0.052, (n, 1))
            silver = rng.random(n) < scattering * 0.90
            grey = rng.uniform(0.34, 0.55, (n, 1)) * [1, 0.96, 0.91]
            rgb[silver] = grey[silver]
            opacity = rng.uniform(0.84, 1.0, n) * np.clip(0.78 + 0.46 * density, 0.78, 1.0)
            opacity *= np.clip(u / 0.052, 0.15, 1)
            opacity *= take
            _coverage(canvas, x, y, width_px, _srgb_to_linear(rgb.clip(0, 1)), opacity)
            t = np.linspace(0, 1, len(canvas))
            canvas[:, :, 3] *= np.minimum(np.minimum(t * 10, (1 - t) * 9), 1.0)[:, None]
    return _resolve(tex), bands


def _remap(
    strips: list[tuple[str, np.ndarray]], bands: list[tuple[float, float]],
    loops: np.ndarray, uv: np.ndarray,
) -> np.ndarray:
    """Map loops using actual strip indices. The mesh can reorder vertices."""
    order = [g for side in ("left", "right") for name, g in strips if name == side]
    if len(order) != len(bands) or len(order) != len(strips):
        raise ValueError("Unsupported strip arrangement")
    ids = np.concatenate([g.ravel() for g in order])
    if not np.array_equal(np.sort(ids), np.arange(len(ids))):
        raise ValueError("Brow strips do not partition the vertices")
    if not np.isfinite(uv).all() or np.any((uv < 0) | (uv > 1)):
        raise ValueError("Expected normalized brow coordinates")
    band_uv = np.empty((len(ids), 2))
    for grid, band in zip(order, bands, strict=True):
        band_uv[grid] = band
    lo, hi = band_uv[loops].T
    mapped = uv.copy()
    mapped[:, 1] = lo + uv[:, 1] * (hi - lo)
    return mapped


def apply_brow_atlas(
    obj: Any, strips: list[tuple[str, np.ndarray]], profiles: dict[str, Any],
    directory: Path, report: dict[str, Any],
) -> bool:
    """Switch the UVs and texture only on a fully supported binding and complete profile."""
    if not all(profiles.get(side) for side in ("left", "right")):
        report["atlas"] = {"route": "legacy", "reason": "incomplete_observation"}
        return False
    mesh = obj.data
    layers = sum(side == "left" for side, _ in strips)
    if layers * 2 != len(strips) or not 2 <= layers <= 12 or mesh.uv_layers.active is None:
        report["atlas"] = {"route": "legacy", "reason": "unsupported_strips"}
        return False
    nodes = []
    for material in mesh.materials:
        if not material or not material.use_nodes:
            continue
        textures = [n for n in material.node_tree.nodes if n.type == "TEX_IMAGE"]
        if len(textures) != 1:
            report["atlas"] = {"route": "legacy", "reason": "unsupported_material"}
            return False
        nodes.extend(textures)
    if not nodes:
        report["atlas"] = {"route": "legacy", "reason": "no_image_node"}
        return False
    uv = mesh.uv_layers.active.data
    vertices = np.empty(len(mesh.loops), dtype=np.int32)
    coords = np.empty((len(uv), 2), dtype=np.float32)
    mesh.loops.foreach_get("vertex_index", vertices)
    uv.foreach_get("uv", coords.ravel())
    rgba, bands = brow_atlas(profiles, layers)
    mapped = _remap(strips, bands, vertices, coords)
    import bpy

    height, width = rgba.shape[:2]
    image = bpy.data.images.new(f"{obj.name}_refit_tex", width=width, height=height, alpha=True)
    image.alpha_mode = "STRAIGHT"
    image.colorspace_settings.name = "sRGB"
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    image.filepath_raw = str(directory / f"{obj.name}_refit_tex.png")
    image.file_format = "PNG"
    image.save()
    uv.foreach_set("uv", mapped.ravel())
    mesh.update()
    for node in nodes:
        node.image = image
    report["atlas"] = {
        "route": "observed_brow_strips", "size": [width, height], "layers_per_side": layers,
        "profiles": profiles, "bands": bands, "coverage": float(rgba[:, :, 3].mean()),
    }
    return True

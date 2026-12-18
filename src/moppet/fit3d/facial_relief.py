"""Fit broad wrinkle and fold profiles from repeated observations of skin.

Coordinates are in the fitted face's XZ plane, normalized by eye separation.
A strip defines a search area only. Accepted paths must have subject-specific
support in two distinct photographs. Profile depths are a bounded shape prior.
No reference colors are applied to the mesh.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d
from scipy.spatial import cKDTree

from moppet.fit3d.identity_refine import (
    Observation,
    _fade,
    _safe_fraction,
    _unit,
    _visible,
)


@dataclass(frozen=True)
class _Strip:
    label: str
    axis: np.ndarray
    cross: np.ndarray
    offsets: np.ndarray
    width: float
    depth: float
    min_run: float
    max_lines: int = 1


@dataclass(frozen=True)
class _Signal:
    observation: Observation
    lightness: np.ndarray
    chroma: np.ndarray
    inside: np.ndarray
    texture: np.ndarray
    noise_floor: float
    pixel_hash: str


def _read(view: Any, camera: Observation, centre: np.ndarray, span: float) -> _Signal | None:
    if not getattr(view, "masks_dir", None) or not getattr(view, "image_path", None):
        return None
    root = Path(view.masks_dir)
    if not (root / "skin.png").is_file() or not Path(view.image_path).is_file():
        return None
    _, z = camera.project(centre[None])
    if z[0] <= 0:
        return None
    resolution = float(camera.intrinsic[1, 1] * span / z[0])
    if not 75 <= resolution < max(camera.width, camera.height):
        return None
    rgb = cv2.imread(str(view.image_path), cv2.IMREAD_COLOR)
    skin = cv2.imread(str(root / "skin.png"), cv2.IMREAD_GRAYSCALE)
    if rgb is None or skin is None or rgb.shape[:2] != skin.shape:
        return None
    if skin.shape != (camera.height, camera.width):
        return None
    # Hash decoded pixels so re-encoding the same raster losslessly cannot cast a second vote.
    digest = sha256(memoryview(rgb)).hexdigest()
    mask = skin > 127
    for name in ("hair", "brows", "eyes", "lips"):
        path = root / f"{name}.png"
        if path.exists():
            hidden = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if hidden is None or hidden.shape != mask.shape:
                return None
            mask &= hidden <= 127
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    mask &= (lab[..., 0] > 7.0) & (lab[..., 0] < 96.0)
    inside = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    if not inside.any():
        return None
    denoised = cv2.GaussianBlur(lab, (0, 0), max(0.7, 0.006 * resolution))
    residual = np.abs(lab[..., 0] - denoised[..., 0])
    texture = cv2.GaussianBlur(residual, (0, 0), 0.026 * resolution)
    noise_floor = max(0.9, float(np.median(texture[inside > 0])))
    return _Signal(camera, denoised[..., 0], denoised[..., 1:], inside, texture, noise_floor, digest)


def _strips(points: np.ndarray) -> list[_Strip]:
    """Orient each strip in the subject's framed XZ plane, in eye spans."""
    result = []

    def add(label, knots, search, width, depth, run, repeats=1) -> None:
        p = np.array(knots, dtype=float)
        arc = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
        if not np.isfinite(arc).all() or arc[-1] < run or arc[-1] > 3:
            return
        s = np.linspace(0, arc[-1], max(18, int(arc[-1] / 0.008)))
        centre = np.column_stack([np.interp(s, arc, x) for x in p.T])
        centre = gaussian_filter1d(centre, sigma=2.5, axis=0, mode="nearest")
        normal = _unit(np.gradient(centre, axis=0)[:, ::-1] * [-1, 1])
        offsets = np.linspace(*search, max(13, int((search[1] - search[0]) / 0.006)))
        result.append(_Strip(label, centre, normal, offsets, width, depth, run, repeats))

    nose = points[168]
    # Use the actual brow arch rather than a uniform head-height heuristic.
    ridge_z = max(points[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300], 1])
    base = ridge_z + 0.21
    add("frontalis", [[nose[0] - 0.74, base - 0.04], [nose[0], base + 0.01],
                      [nose[0] + 0.74, base - 0.04]], (-0.12, 0.31), 0.045, 0.010, 0.385, 3)
    for side, corner, canthus, wing, mouth, brow in (
        (-1, 33, 133, 98, 61, 107), (1, 263, 362, 327, 291, 336),
    ):
        outer, inner = points[[corner, canthus]]
        ala, lip = points[[wing, mouth]]
        sign = "neg" if side == -1 else "pos"
        add(f"glabella_{sign}", [nose + [side * 0.053, 0.14], points[brow] * 0.35 + nose * 0.65 + [0, 0.19],
                                  nose + [side * 0.13, 0.42]], (-0.061, 0.061), 0.032, 0.0075, 0.13)
        add(f"infraorbital_{sign}", [inner + [0, -0.116], inner * 0.60 + outer * 0.40 + [0, -0.20],
                                      outer + [side * 0.092, -0.15]], (-0.074, 0.074), 0.054, 0.016, 0.23)
        add(f"canthal_{sign}", [outer + [side * 0.04, -0.031], outer + [side * 0.29, -0.16]],
            (-0.077, 0.077), 0.027, 0.005, 0.125)
        add(f"alar_{sign}", [ala + [-side * 0.045, 0.168], ala + [side * 0.025, 0.084],
                             ala + [side * 0.017, 0.0], ala + [-side * 0.025, -0.035]],
            (-0.048, 0.048), 0.025, 0.012, 0.109)
        add(f"nasolabial_{sign}", [ala + [side * 0.040, 0.137],
                                    ala + [side * 0.071, 0.043],
                                    ala * 0.55 + lip * 0.45 + [side * 0.138, 0.0],
                                    lip + [side * 0.125, -0.046]], (-0.058, 0.058), 0.069, 0.022, 0.21)
    return result


def _surface(vertices: np.ndarray, normals: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lift an anterior XZ search lattice to the outer skin, in eye spans."""
    facing = normals[:, 1] < -0.20
    candidates = vertices[facing]
    tree = cKDTree(candidates[:, (0, 2)])
    distances, indices = tree.query(query, k=5)
    near = candidates[indices]
    front = np.min(near[..., 1], axis=-1, keepdims=True)
    weight = np.exp(-0.5 * (distances / 0.028)**2) * (near[..., 1] <= front + 0.15)
    denom = np.maximum(weight.sum(axis=-1, keepdims=True), 1e-10)
    weight /= denom
    y = np.sum(near[..., 1] * weight, axis=-1)
    lifted = np.column_stack((query[:, 0], y, query[:, 1]))
    normal = _unit(np.einsum("ij,ijk->ik", weight, normals[facing][indices]))
    return lifted, normal, (distances[:, 0] < 0.085) & (denom[:, 0] > 1e-6)


def _sample(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    # OpenCV remap requires both output dimensions below SHRT_MAX.
    return np.concatenate([
        cv2.remap(image, chunk.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        for chunk in np.array_split(uv, 1 + len(uv) // 32000)
    ])


def _valley_score(light: np.ndarray, chroma: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Reject monotone shading, chromatic borders, saturated and masked flanks."""
    a, mid, b = light.T
    low = np.minimum(a - mid, b - mid)
    contrast = 0.5 * (a + b) - mid
    chroma_residual = np.linalg.norm(chroma[:, 1] - (chroma[:, 2] + chroma[:, 0]) * 0.5, axis=1)
    # A directional shading ramp often leaves one darker flank.
    symmetry = _fade((low + 0.55 * contrast + 0.15) / 2.2)
    coherent = _fade((contrast - 0.65) / 4.0) * symmetry
    return coherent * _fade(1.0 - chroma_residual / 5.0) * mask.all(axis=1)


def _search(score: np.ndarray, length: float, min_run: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Trace a smooth, non-branching path. Reject isolated noise peaks."""
    n, m = score.shape
    s = gaussian_filter1d(score, 1.4, axis=0, mode="nearest")
    cost = s[0].copy()
    back = np.zeros((n, m), dtype=np.int32)
    offsets = np.arange(m)
    penalty = (offsets[:, None] - offsets[None, :])**2 * 0.11
    for k in range(1, n):
        step = cost[None, :] - penalty
        back[k] = np.argmax(step, axis=1)
        cost = s[k] + np.max(step, axis=1)
    chosen = np.empty(n, dtype=np.int32)
    chosen[-1] = int(np.argmax(cost))
    for k in range(n - 2, -1, -1):
        chosen[k] = back[k + 1, chosen[k + 1]]
    weight = gaussian_filter1d(score[np.arange(n), chosen], 3.0, mode="nearest")
    strong = binary_closing(weight > 0.17, structure=np.ones(7, dtype=bool), border_value=0)
    ends = np.flatnonzero(np.diff(np.r_[False, strong, False])).reshape(-1, 2)
    keep = np.zeros_like(strong)
    for first, stop in ends:
        if length * (stop - first) / n >= min_run:
            keep[first:stop] = True
    if not keep.any():
        return None
    supported = _fade((weight - 0.11) / 0.34) * keep
    line_weight = gaussian_filter1d(supported, 5.0, mode="nearest")
    envelope = _fade(np.minimum(np.arange(n), np.arange(n)[::-1]) / 6)
    return chosen, line_weight * envelope


def _scores(
    strip: _Strip,
    x: np.ndarray,
    normals: np.ndarray,
    centre: np.ndarray,
    span: float,
    triangles: np.ndarray,
    signals: list[_Signal],
) -> tuple[np.ndarray, list[int]]:
    shape = len(strip.axis), len(strip.offsets)
    lattice = strip.axis[:, None] + strip.cross[:, None] * strip.offsets[None, :, None]
    points, normal, ok = _surface(x, normals, lattice.reshape(-1, 2))
    points = centre + span * points
    axes = np.repeat(strip.cross, shape[1], axis=0)
    # Tangent lifting from the oriented XZ search plane.
    dy = -np.sum(axes * normal[:, (0, 2)], axis=1) / np.minimum(normal[:, 1], -0.20)
    direction = _unit(np.column_stack((axes[:, 0], dy, axes[:, 1])))
    width = np.clip(strip.width * 0.84, 0.019, 0.045) * span
    profile = points[:, None] + np.array([-width, 0.0, width])[None, :, None] * direction[:, None]
    evidence = []
    count = []
    for signal in signals:
        obs = signal.observation
        origin = -obs.translation @ obs.rotation
        facing = np.einsum("ij,ij->i", normal, _unit(origin - points))
        uv, depth = obs.project(x * span + centre)
        xy, z = obs.project(points)
        visible = _visible(uv, depth, triangles, xy, z, span * 0.033)
        samples = obs.project(profile.reshape(-1, 3))[0].reshape(-1, 3, 2)
        lum = _sample(signal.lightness, samples)
        colour = _sample(signal.chroma, samples)
        valid = _sample(signal.inside, samples) > 0
        value = _valley_score(lum, colour, valid)
        if strip.label.startswith("nasolabial"):
            # Do not carve a crease along a coarse beard/stubble border.
            noise = _sample(signal.texture, samples)
            roughness = noise.max(axis=1) / signal.noise_floor
            value *= _fade((3.2 - roughness) / 1.55)
        value *= ok * visible * _fade((facing - 0.21) / 0.42)
        score = value.reshape(shape)
        count.append(int((score > 0.15).sum()))
        # Allow for small correspondence noise across different image sources.
        evidence.append(gaussian_filter1d(score, 1.0, axis=1))
    stack = np.stack(evidence)
    # Marginalize a bounded calibration error along the cross section.
    # Each view can contribute only once. One crisp signal must be at the actual cell.
    nearby = stack.copy()
    for shift in range(1, 5):
        scale = np.exp(-0.5 * (shift / 2.4)**2)
        nearby[:, :, shift:] = np.maximum(nearby[:, :, shift:], scale * stack[:, :, :-shift])
        nearby[:, :, :-shift] = np.maximum(nearby[:, :, :-shift], scale * stack[:, :, shift:])
    best = np.argmax(stack, axis=0)
    index = np.arange(len(signals))[:, None, None]
    confirm = np.max(np.where(index != best, nearby, 0), axis=0)
    return np.sqrt(np.max(stack, axis=0) * confirm), count


def _profile(
    strip: _Strip,
    chosen: np.ndarray,
    strength: np.ndarray,
    vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    offset = gaussian_filter1d(strip.offsets[chosen], 3.8, mode="nearest")
    line = strip.axis + strip.cross * offset[:, None]
    # Smooth raised shoulders around the valley and fade unsupported ends.
    distance, idx = cKDTree(line).query(vertices[:, (0, 2)], k=4)
    interp = np.exp(-np.minimum((distance / 0.028)**2, 60))
    amplitude = (strength[idx] * interp).sum(axis=1) / np.maximum(interp.sum(axis=1), 1e-12)
    u = distance[:, 0] / strip.width
    section = -0.74 * np.exp(-0.5 * (u / 0.83)**2) - 0.26 * np.exp(-0.5 * (u / 1.25)**2)
    section += 0.36 * (np.exp(-0.5 * ((u - 1.73) / 0.96)**2) + np.exp(-0.5 * ((u + 1.73) / 0.96)**2))
    # Cheek volume sits lateral to the alar trough. Under-eye volume sits above it.
    if strip.label.startswith(("infraorbital", "nasolabial")):
        axis = 1 if strip.label.startswith("infraorbital") else 0
        direction = 1 if axis == 1 or strip.label.endswith("pos") else -1
        lateral = direction * (vertices[:, 2 * axis] - line[idx[:, 0], axis]) / strip.width
        lobe = np.exp(-0.5 * ((u - 1.72) / 1.22)**2) * _fade(lateral / 1.22)
        section = 0.79 * section + 0.58 * lobe
    return amplitude * strip.depth * section, line


def _guard(points: np.ndarray, frame: np.ndarray, *, surface: bool = False) -> np.ndarray:
    """Pin lip and lid apertures, including surfaces behind their contours."""
    weight = np.ones(len(points))
    contours = (
        ((33, 160, 159, 158, 133, 154, 153, 145, 144, 163), 0.055, 0.062),
        ((263, 387, 386, 385, 362, 381, 380, 374, 373, 390), 0.055, 0.062),
        ((61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91), 0.068, 0.075),
    )
    for ids, margin, fade_width in contours:
        line = frame[list(ids)]
        inside = np.zeros(len(points), dtype=bool)
        min_sq = np.full(len(points), np.inf)
        for a, b in zip(line, np.roll(line, 1, axis=0), strict=True):
            axis = b - a
            delta = points - a
            u = (delta @ axis) / max(1e-9, axis @ axis)
            v = delta - np.clip(u, 0.0, 1.0)[:, None] * axis
            min_sq = np.minimum(min_sq, (v * v).sum(axis=1))
            if abs(axis[1]) > 1e-9:
                cross = (a[1] > points[:, 1]) != (b[1] > points[:, 1])
                inside ^= cross & (delta[:, 0] < delta[:, 1] * axis[0] / axis[1])
        if surface:
            # Three additional millimetres at a 64 mm interocular span protect
            # neighboring moving patches when the expression rig is applied.
            margin += 0.047
        weight *= _fade((np.sqrt(min_sq) - margin) / fade_width)
        weight[inside] = 0
    return weight


def _regularize(x: np.ndarray, faces: np.ndarray, requested: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Suppress high-frequency outliers on connected surface only. Limit differential travel."""
    pairs = np.unique(np.sort(np.vstack((faces[:, :2], faces[:, 1:], faces[:, (0, 2)])), axis=1), axis=0)
    a, b = pairs.T
    w = mask[:, None]
    goal = requested * w
    step = np.linalg.norm(x[a] - x[b], axis=1)
    count = np.bincount(pairs.ravel(), minlength=len(x)).clip(1)[:, None]
    u = goal.copy()
    for _ in range(3):
        neighbors = np.zeros_like(u)
        np.add.at(neighbors, a, u[b])
        np.add.at(neighbors, b, u[a])
        u = 0.62 * goal + 0.38 * w * (neighbors / count)
    # Damp steep displacements at strip intersections. Never move a pinned neighbor.
    valid = mask > 0
    for _ in range(32):
        d = u[b] - u[a]
        length = np.linalg.norm(d, axis=1)
        excess = length - 0.181 * step
        active = excess > 1e-10
        if not active.any():
            break
        offset = d[active] * (excess[active] / length[active])[:, None]
        lo, hi = a[active], b[active]
        n = np.bincount(np.r_[lo, hi], minlength=len(x)).clip(1)
        ratio = (0.90 / (n[lo] * valid[lo] + n[hi] * valid[hi]).clip(1))[:, None]
        np.add.at(u, lo, ratio * offset * valid[lo, None])
        np.add.at(u, hi, -ratio * offset * valid[hi, None])
    return u


def estimate_relief(
    vertices: np.ndarray,
    faces: np.ndarray,
    head_weight: np.ndarray,
    landmarks: np.ndarray,
    eye_centres: np.ndarray,
    observations: list[Observation],
    views: list[Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return neutral mesh offsets in metres and supporting paths in eye spans."""
    result = np.zeros_like(vertices, dtype=np.float64)
    report: dict[str, Any] = {
        "version": 1, "applied": False, "source": "inferred_shape_prior",
        "lines": [], "strips": {}, "peak_mm": 0.0,
    }
    if len(observations) < 2:
        return result, {**report, "reason": "insufficient_signal"}
    if (
        eye_centres.shape != (2, 3)
        or landmarks.ndim != 2
        or landmarks.shape[1] != 3
        or len(landmarks) < 468
        or not np.isfinite(landmarks[:468]).all()
    ):
        return result, {**report, "reason": "invalid_frame"}
    centre = eye_centres.mean(axis=0)
    span = float(np.linalg.norm(eye_centres[1] - eye_centres[0]))
    if not 0.03 < span < 0.11:
        return result, {**report, "reason": "invalid_frame"}
    frame = ((landmarks - centre) / span)[:, (0, 2)]
    if min(np.linalg.norm(frame[a] - frame[b]) for a, b in ((33, 133), (263, 362), (61, 291))) < 0.1:
        return result, {**report, "reason": "missing_aperture"}
    view_map = {v.name: v for v in views}
    signals = []
    seen = set()
    for observation in observations:
        if observation.name not in view_map:
            continue
        signal = _read(view_map[observation.name], observation, centre, span)
        if signal is not None and signal.pixel_hash not in seen:
            signals.append(signal)
            seen.add(signal.pixel_hash)
    if len(signals) < 2:
        return result, {**report, "reason": "insufficient_signal"}
    report["support"] = [s.observation.name for s in signals]
    report["centre_m"] = centre.tolist()
    report["eye_span_m"] = span
    world = vertices.astype(float)
    focus = (world - centre) / span
    keep = (head_weight > 0.3) & (focus[:, 1] < 0.43) & (focus[:, 2] > -1.75)
    active = np.flatnonzero(keep)
    local = np.full(len(vertices), -1, dtype=int)
    local[active] = np.arange(len(active))
    f = local[faces[keep[faces].all(axis=1)]]
    x = focus[active]
    normal = np.zeros_like(x)
    triangles = x[f]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    np.add.at(normal, f.ravel(), np.repeat(cross, 3, axis=0))
    normal = _unit(normal)
    if (normal[:, 1] < -0.20).sum() < 100:
        return result, {**report, "reason": "insufficient_anterior_surface"}
    field = np.zeros(len(active))
    for strip in _strips(frame):
        score, count = _scores(strip, x, normal, centre, span, f, signals)
        sample = strip.axis[:, None] + strip.cross[:, None] * strip.offsets[None, :, None]
        score *= _guard(sample.reshape(-1, 2), frame).reshape(score.shape)
        length = float(np.linalg.norm(np.diff(strip.axis, axis=0), axis=1).sum())
        report["strips"][strip.label] = {
            "valid_cells": count, "maximum": float(score.max()), "mean_best": float(score.max(axis=1).mean()),
        }
        for _ in range(strip.max_lines):
            found = _search(score, length, strip.min_run)
            if found is None:
                break
            choice, strength = found
            if strip.label.startswith("nasolabial") and np.mean(strength[:len(strength) // 2]) < 0.15:
                break
            displacement, line = _profile(strip, choice, strength, x)
            field += displacement
            samples = np.unique(np.r_[np.arange(0, len(line), 2), len(line) - 1])
            report["lines"].append({
                "label": strip.label, "peak": float(strength.max()), "mean": float(strength.mean()),
                "points_xz": line[samples].tolist(), "support": strength[samples].tolist(),
                "width": strip.width, "depth": strip.depth,
            })
            band = np.abs(strip.offsets[None, :] - strip.offsets[choice, None])
            score *= _fade((band / strip.width - 1.65) / 0.5)
    if not report["lines"]:
        return result, {**report, "reason": "no_coherent_folds"}
    mask = _guard(x[:, (0, 2)], frame, surface=True)
    mask *= _fade((-normal[:, 1] - 0.18) / 0.48) * _fade((0.34 - x[:, 1]) / 0.28)
    mask *= _fade((1.10 - np.abs(x[:, 0])) / 0.17)
    field[np.abs(field) < 1e-6] = 0.0
    relevant = np.flatnonzero(np.abs(field) > 0.0)
    if len(relevant):
        outside, _, valid = _surface(x, normal, x[relevant][:, (0, 2)])
        mask[relevant] *= valid * _fade((outside[:, 1] - x[relevant, 1] + 0.08) / 0.055)
    result[active] = span * _regularize(x, f, normal * field[:, None], mask)
    travel = np.linalg.norm(result, axis=1)
    # Soft threshold with derivative at most one. Exclude tiny edits at contacts.
    t = np.maximum(travel - 0.000018, 0.0)
    result *= (t**2 / (t + 0.000009) / np.maximum(travel, 1e-10))[:, None]
    fraction = _safe_fraction(world, faces, result)
    if not fraction:
        return np.zeros_like(result), {**report, "reason": "strain_guard"}
    result *= fraction
    motion = np.linalg.norm(result, axis=1) * 1000
    report.update(applied=True, peak_mm=float(motion.max()), fraction=fraction, moved=int((motion > 0.01).sum()))
    return result, report

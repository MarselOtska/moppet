"""Outer eyelid attachment for fitted lash ribbons. Metres, +Z up, front -Y.

This module runs in Blender's bundled Python as well as the CPU test suite.
A 2D guide seeds the search only. The anterior skin section supplies root
positions and the same edge coordinates sample all expressions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import numpy as np


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _smooth(count: int) -> np.ndarray:
    m = np.eye(count)
    m[1:-1] = 0.18 * m[:-2] + 0.64 * m[1:-1] + 0.18 * m[2:]
    return m


@dataclass(frozen=True)
class Rim:
    """An ordered skin edge trace interpolated along each lash strip."""
    vertices: np.ndarray
    weights: np.ndarray
    centre: np.ndarray
    upper: bool
    sign: int

    def sample(self, data: np.ndarray) -> np.ndarray:
        result = np.einsum('...ijk,ij->...ik', data[..., self.vertices, :], self.weights)
        return _smooth(len(self.vertices)) @ result


def _guide_z(path: np.ndarray, xs: np.ndarray) -> np.ndarray:
    order = np.argsort(path[:, 0])
    return np.interp(xs, path[order, 0], path[order, 2])


def trace_rim(
    body: np.ndarray,
    faces: np.ndarray,
    centre: np.ndarray,
    guides: dict[str, Any],
    upper: bool,
    count: int,
    sign: int,
    blink: np.ndarray | None = None,
) -> Rim | None:
    """Find the anterior roll of one lid across vertical sections of the socket."""
    up = np.asarray(guides.get("upper", ()), dtype=float)
    lo = np.asarray(guides.get("lower", ()), dtype=float)
    for path in (up, lo):
        if path.ndim != 2 or path.shape[1] != 3 or len(path) < 4 or not np.isfinite(path).all():
            return None
    a = max(up[:, 0].min(), lo[:, 0].min())
    b = min(up[:, 0].max(), lo[:, 0].max())
    span = b - a
    if count < 4 or sign not in (-1, 1) or not 0.012 <= span <= 0.048:
        return None
    fraction = np.linspace(0.11, 0.93, count) if upper else np.linspace(0.16, 0.89, count)
    xs = a + span * fraction if sign > 0 else b - span * fraction
    uz, lz = _guide_z(up, xs), _guide_z(lo, xs)
    gap = uz - lz
    if np.median(gap) < 0.075 * span or np.min(gap) < -0.04 * span:
        return None
    mid = (uz + lz) * 0.5
    mask = (np.abs(body[:, 0] - centre[0]) <= span * 0.96)
    mask &= (np.abs(body[:, 2] - centre[2]) < 0.78 * span)
    mask &= (np.abs(body[:, 1] - centre[1]) < 1.1 * span)
    local = faces[np.all(mask[faces], axis=1)]
    if not len(local):
        return None
    edges = np.unique(np.sort(np.vstack([local[:, [0, 1]], local[:, [1, 2]], local[:, [2, 0]]]), axis=1), axis=0)
    p, q = np.moveaxis(body[edges], 1, 0)
    left = np.minimum(p[:, 0], q[:, 0])
    right = np.maximum(p[:, 0], q[:, 0])
    paths = []
    sense = 1 if upper else -1
    for x, z, gape in zip(xs, mid, gap):
        use = np.flatnonzero((left <= x) & (right > x))
        f = (x - p[use, 0]) / (q[use, 0] - p[use, 0])
        xyz = p[use] + (q[use] - p[use]) * f[:, None]
        dy = centre[1] - xyz[:, 1]
        dz = (xyz[:, 2] - z) * sense
        distance = dz - gape * 0.5
        ok = (dy > 0.024 * span) & (dz > -0.012 * span) & (np.abs(distance) < 0.155 * span)
        if not ok.any():
            return None
        # A support line tangent to the outer lid, facing the aperture.
        # Reject mucosa and deep socket samples even if closer to the guide.
        score = dy - 0.76 * dz - 0.12 * np.abs(distance)
        closed = xyz.copy()
        if blink is not None:
            d = blink[edges[use]]
            motion = d[:, 0] * (1 - f[:, None]) + d[:, 1] * f[:, None]
            closed += motion
            # In a blink the upper roll slides across the cornea. Prefer
            # outward-facing attachment rows, and penalise trajectories
            # that extend far under the opposite rim.
            score -= 0.14 * motion[:, 1]
            if upper:
                overshoot = np.maximum((z - 0.70 * gape) - closed[:, 2], 0)
                score -= 0.16 * overshoot
                insufficient = np.maximum(motion[:, 2] + gape * 0.69, 0)
                score -= 3.1 * insufficient
            else:
                score -= 2.3 * np.maximum(np.abs(motion[:, 2]) - 0.025 * span, 0)
        sub = np.flatnonzero(ok)
        sub = sub[np.argsort(-score[sub], kind="stable")[:48]]
        paths.append((score[sub], xyz[sub], closed[sub], edges[use[sub]], f[sub]))
    # Trace one continuous path in the open and closed poses. Do not jump
    # between skin sheets simply because they are close in the image.
    total = paths[0][0]
    back = []
    step = abs(xs[1] - xs[0])
    for prev, cur in pairwise(paths):
        dist = np.linalg.norm(prev[1][None, :, 1:] - cur[1][:, None, 1:], axis=-1)
        swept = np.linalg.norm(prev[2][None, :, 1:] - cur[2][:, None, 1:], axis=-1)
        strain = (0.58 * dist**2 + 0.42 * swept**2) / step
        costs = total[None] - 0.65 * strain
        back.append(costs.argmax(axis=1))
        total = cur[0] + costs.max(axis=1)
    j = int(total.argmax())
    select = [j]
    for row in reversed(back):
        j = row[j]
        select.append(j)
    trace = list(zip(paths, reversed(select)))
    ids = np.array([item[3][j] for item, j in trace])
    w = np.array([item[4][j] for item, j in trace])
    result = Rim(ids, np.column_stack([1 - w, w]), centre, upper, sign)
    xyz = result.sample(body)
    if np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1)) > 0.29 * span:
        return None
    return result


def _rotate_section(v: np.ndarray, direction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Shortest arc rotation of a section about the attachment, no scale."""
    a = _unit(direction)
    b = _unit(target)
    axis = np.cross(a, b)
    k = 1.0 + np.sum(a * b, axis=-1, keepdims=True)
    turn = np.cross(axis, v)
    return v + turn + np.cross(axis, turn) / np.maximum(k, 1e-10)


def _direction(x: np.ndarray, rim: Rim) -> np.ndarray:
    """A smooth change in emergence with lid roll, with an anterior component."""
    centre = rim.centre
    radius = x - centre
    height = np.arctan2(radius[..., 2], np.maximum(-radius[..., 1], 0.005))
    # The inferior and superior hairs part in opposite directions, even
    # before the curvature already authored into each strip is applied.
    angle = np.clip(0.34 * height + (-0.16 if rim.upper else -0.15), -0.77, 0.61)
    lateral = np.linspace(-0.12, 0.39, x.shape[-2]) * rim.sign
    fan = np.broadcast_to(lateral, height.shape)
    return _unit(np.stack([fan, -np.cos(angle), np.sin(angle)], axis=-1))


def bind_section(
    rim: Rim,
    body: np.ndarray,
    deltas: np.ndarray,
    original: np.ndarray,
    layer: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Place one section of the lash strip and bind columns in the eyelid frame."""
    roots = rim.sample(body)
    sign = 1 if rim.upper else -1
    roots += np.array([0.0, -0.000045, sign * layer * 0.000064])
    vectors = original - original[0]
    direction = _direction(roots, rim)
    local = _rotate_section(vectors, vectors[1], direction)
    rest = roots + local
    motion = rim.sample(deltas)
    posed = roots + motion
    turn = _direction(posed, rim)
    # The upper rim rotates down over the cornea. Compensate for the
    # downward arc that is lost when interpolating a flat lash card.
    if rim.upper:
        latitude = np.arctan2(motion[..., 2], np.maximum(0.008, rim.centre[1] - roots[:, 1]))
        roll = np.clip(latitude * 0.28, -0.22, 0.13)
        y, z = turn[..., 1].copy(), turn[..., 2].copy()
        turn[..., 1] = np.cos(roll) * y + np.sin(roll) * z
        turn[..., 2] = np.cos(roll) * z - np.sin(roll) * y
    moved = _rotate_section(local[None], direction, turn[:, None])
    return rest, motion[:, None] + (moved - local)


def _coordinates(data: Any) -> np.ndarray:
    coords = np.empty((len(data), 3), dtype=np.float32)
    data.foreach_get("co", coords.ravel())
    return coords


def channel_issue(keys: Any) -> str | None:
    """The GLB exporter measures all targets from Basis, even nested Blender keys."""
    if not keys or len(keys.key_blocks) < 2:
        return "no_body_channels"
    if not keys.use_relative:
        return "absolute_shape_keys"
    basis = keys.key_blocks[0]
    if any(key.relative_key != basis for key in list(keys.key_blocks)[1:]):
        return "non_basis_relative_key"
    return None


def write_attachment(
    obj: Any, keys: list[Any], positions: np.ndarray, changes: np.ndarray,
    report: dict[str, Any],
) -> None:
    """Commit a validated basis and its independent relative-key displacements."""
    obj.data.vertices.foreach_set("co", positions.astype(np.float32).ravel())
    obj.data.update()
    obj.shape_key_add(name="Basis", from_mix=False)
    omitted = []
    for source, change in zip(keys[1:], changes, strict=True):
        if np.max(np.abs(change)) < 1e-5:
            omitted.append(source.name)
            continue
        key = obj.shape_key_add(name=source.name, from_mix=False)
        key.value = 0.0
        key.data.foreach_set("co", (positions + change).astype(np.float32).ravel())
    report.update(omitted_keys=omitted, omission_threshold_m=1e-5, written_keys=len(changes) - len(omitted))


def bind_lashes(
    obj: Any,
    body: Any,
    triangles: list[tuple[int, int, int]],
    strips: list[tuple[str, bool, np.ndarray]],
    sockets: dict[str, Any],
    guides: dict[str, Any],
    report: dict[str, Any] | None = None,
) -> bool:
    """Attach a complete set of Blender strips, falling back as one unit.

    Read the actual eye-corrected shape keys, including blink calibration.
    A failed trace leaves the original unbound mesh intact. All validation
    precedes any Blender writes.
    """
    sections = {f"{side}_{'upper' if upper else 'lower'}": "absent"
                for side in ("left", "right") for upper in (True, False)}
    for side, upper, _ in strips:
        sections[f"{side}_{'upper' if upper else 'lower'}"] = "nearest"
    if report is None:
        report = {}
    report.update(route="nearest", sections=sections, omitted_keys=None)

    def fail(reason: str) -> bool:
        report["reason"] = reason
        return False

    if not body.data.shape_keys or not strips:
        return fail("missing_shape_keys_or_strips")
    problem = channel_issue(body.data.shape_keys)
    if problem:
        return fail(problem)
    cards = _coordinates(obj.data.vertices).astype(float)
    ids = np.concatenate([grid.ravel() for _, _, grid in strips])
    if not np.array_equal(np.sort(ids), np.arange(len(cards))):
        return fail("incomplete_vertex_grid")
    keys = list(body.data.shape_keys.key_blocks)
    rest = _coordinates(keys[0].data)
    blink_keys = [k for k in keys if k.name in ("eyeBlinkLeft", "eyeBlinkRight")]
    blink = None
    if len(blink_keys) == 2:
        blink = sum((_coordinates(k.data) - rest).astype(float) for k in blink_keys)
    traces: dict[tuple[str, bool], Rim] = {}
    faces = np.asarray(triangles, dtype=np.int64)
    basis = rest.astype(float)
    for side, upper, grid in strips:
        section = f"{side}_{'upper' if upper else 'lower'}"
        if (side, upper) in traces:
            if len(traces[side, upper].vertices) != grid.shape[1]:
                return fail(f"{section}:inconsistent_grid")
            continue
        centre = np.asarray(sockets.get(side, {}).get("center", ()), dtype=float)
        if centre.shape != (3,) or not np.isfinite(centre).all():
            return fail(f"{section}:invalid_socket")
        rim = trace_rim(
            basis, faces, centre, guides.get(side) or {}, upper,
            grid.shape[1], 1 if side == "left" else -1, blink,
        )
        if rim is None:
            return fail(f"{section}:unsupported_trace")
        traces[side, upper] = rim

    # Retain only the edges used by the traces across all targets. A full
    # extra dense shape-key bank is expensive on subdivided adapters.
    active = np.unique(np.concatenate([rim.vertices.ravel() for rim in traces.values()]))
    traces = {k: replace(rim, vertices=np.searchsorted(active, rim.vertices)) for k, rim in traces.items()}
    deltas = np.stack([_coordinates(k.data)[active] - rest[active] for k in keys[1:]]).astype(float)
    positions = np.empty_like(cards)
    changes = np.empty((len(deltas), len(cards), 3))
    layers: dict[tuple[str, bool], int] = {}
    for side, upper, grid in strips:
        number = layers.get((side, upper), 0)
        positions[grid], changes[:, grid] = bind_section(
            traces[side, upper], basis[active], deltas, cards[grid], number,
        )
        layers[side, upper] = number + 1
    if not np.isfinite(positions).all() or not np.isfinite(changes).all():
        return fail("nonfinite_result")
    write_attachment(obj, keys, positions, changes, report)
    report["route"] = "skin_edge"
    for name, route in sections.items():
        if route != "absent":
            sections[name] = "skin_edge"
    return True

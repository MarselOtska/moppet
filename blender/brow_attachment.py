"""Brow strips attached barycentrically to the fitted supraorbital surface.

The texture runs from medial to lateral in U and from root to tip in V.
Lay out each longitudinal strip across its subject's brow. Use the
same supporting triangles for all expressions, including closed eyes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

if __package__:
    from .lid_attachments import _coordinates, channel_issue, write_attachment
else:  # Blender executes apply_face_fit.py as a standalone script.
    from lid_attachments import _coordinates, channel_issue, write_attachment


@dataclass(frozen=True)
class BrowBinding:
    positions: np.ndarray
    triangles: np.ndarray
    bary: np.ndarray

    def sample(self, changes: np.ndarray) -> np.ndarray:
        return np.einsum("...ijk,ij->...ik", changes[..., self.triangles, :], self.bary)


def _interpolate(guide: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Piecewise cubic Hermite interpolation in anatomical arc length."""
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(guide, axis=0), axis=1))]
    arc /= arc[-1]
    derivative = np.gradient(guide, arc, axis=0)
    i = np.clip(np.searchsorted(arc, t, side="right") - 1, 0, len(arc) - 2)
    step = (arc[i + 1] - arc[i])[..., None]
    s = (t[..., None] - arc[i, None]) / step
    return (
        (1.0 + 2.0 * s) * (1.0 - s) ** 2 * guide[i]
        + s * (1.0 - s) ** 2 * step * derivative[i]
        + s**2 * (3.0 - 2.0 * s) * guide[i + 1]
        - s**2 * (1.0 - s) * step * derivative[i + 1]
    )


def brow_layout(
    guide: np.ndarray, centre: np.ndarray, sign: int,
    count: int, rows: int, layers: int,
) -> np.ndarray | None:
    """Return (layer, row, column, X/Z) in the fitted frame, medial first."""
    if guide.shape != (10, 3) or not np.isfinite(guide).all() or sign not in (-1, 1):
        return None
    if min(count, rows, layers) < 2 or centre.shape != (3,) or not np.isfinite(centre).all():
        return None
    upper = guide[5:][::-1, ::2]
    lower = guide[:5][::-1, ::2]
    middle = 0.5 * (lower + upper)
    span = float((middle[-1, 0] - middle[0, 0]) * sign)
    if not 0.018 <= span <= 0.070 or np.any(np.diff(middle[:, 0]) * sign < span * 0.025):
        return None
    if abs(float(middle[:, 0].mean()) - centre[0]) > 0.35 * span:
        return None
    height = upper[:, 1] - lower[:, 1]
    if np.min(height) <= 0 or np.max(height) > 0.36 * span:
        return None
    if np.min(middle[:, 1]) < centre[2] + 0.085 * span:
        return None
    if np.max(upper[:, 1]) - centre[2] > 0.85 * span:
        return None
    u = np.linspace(0, 1, count)[None, None]
    v = np.linspace(0, 1, rows)[None, :, None]
    level = np.linspace(0, 1, layers)[:, None, None]
    # Decorrelation is deterministic and indexed by layer, never by identity.
    phase = np.arange(layers)[:, None, None] * np.pi * (3 - np.sqrt(5))
    s = np.clip(u + 0.013 * np.sin(phase + 3.0 * u) + 0.014 * (v - 0.5), 0, 1)
    mid = _interpolate(middle, s)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]
    h = np.interp(s, arc / arc[-1], height)
    taper = np.clip(1.05 - 0.72 * s**4, 0.3, 1.0)
    offset = (-0.53 + 0.67 * level + 0.53 * v) * h * taper
    mid[..., 1] += offset
    return mid


def bind_surface(
    body: np.ndarray, faces: np.ndarray, layouts: np.ndarray, centre: np.ndarray, width: float,
) -> BrowBinding | None:
    """Intersect +Y rays with the frontmost local skin, retaining triangle IDs."""
    if layouts.ndim != 4 or layouts.shape[-1] != 2 or min(layouts.shape) < 2:
        return None
    if not np.isfinite(layouts).all() or not 0.0 < width < np.inf:
        return None
    if faces.ndim != 2 or faces.shape[1] != 3 or not np.issubdtype(faces.dtype, np.integer):
        return None
    if not len(faces) or faces.min() < 0 or faces.max() >= len(body):
        return None
    pts = layouts.reshape(-1, 2)
    lo, hi = np.min(pts, axis=0), np.max(pts, axis=0)
    shell = np.all((body[:, ::2] > lo - width * 0.4) & (body[:, ::2] < hi + width * 0.4), axis=1)
    shell &= np.abs(body[:, 1] - centre[1]) < width * 1.15
    local = faces[np.all(shell[faces], axis=1)]
    if not len(local):
        return None
    edges = body[local][:, :, ::2]
    low, high = edges.min(axis=1), edges.max(axis=1)
    selections = []
    for start in range(0, len(pts), 32):
        chunk = pts[start:start + 32]
        a, b = np.nonzero(
            (chunk[:, 0, None] >= low[:, 0]) & (chunk[:, 0, None] <= high[:, 0])
            & (chunk[:, 1, None] >= low[:, 1]) & (chunk[:, 1, None] <= high[:, 1])
        )
        selections.append((start + a, b))
    i, j = (np.concatenate(axis) for axis in zip(*selections, strict=True))
    x, y, z = edges[j].transpose(1, 0, 2)
    p, u, v = pts[i] - x, y - x, z - x
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    safe = np.where(np.abs(det) > 1e-14, det, 1.0)
    r = (p[:, 0] * v[:, 1] - p[:, 1] * v[:, 0]) / safe
    s = (p[:, 1] * u[:, 0] - p[:, 0] * u[:, 1]) / safe
    bary = np.column_stack([1 - r - s, r, s])
    inside = (bary.min(axis=1) >= -1e-7) & (np.abs(det) > 1e-14)
    i, j, bary = i[inside], j[inside], bary[inside]
    depth = np.sum(body[local[j], 1] * bary, axis=1)
    order = np.lexsort((j, depth, i))
    unique, first = np.unique(i[order], return_index=True)
    if len(unique) != len(pts):
        return None
    selected = order[first]
    tris, weights = local[j[selected]], np.maximum(0.0, bary[selected])
    weights /= weights.sum(axis=1, keepdims=True)
    p = np.einsum("ij,ijk->ik", weights, body[tris])
    a, b, c = body[tris].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n *= np.where(n[:, 1, None] > 0, -1, 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-14)
    layers, rows, count = layouts.shape[:3]
    along = np.linspace(0.0, 1.0, rows)[None, :, None]
    lift = 0.00010 + 0.00012 * along + 0.00016 * np.linspace(0.0, 1.0, layers)[:, None, None]
    lift = np.broadcast_to(lift, (layers, rows, count))
    surfaces = p.reshape(layers, rows, count, 3)
    if np.max(np.abs(np.diff(surfaces[..., 1], axis=2))) > width * 0.38:
        return None
    return BrowBinding(p + lift.reshape(-1, 1) * n, tris, weights)


def _cross2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _vertex_gap(query: np.ndarray, triangle: np.ndarray) -> np.ndarray:
    """Smallest Y(query) - Y(triangle) over included vertices in the XZ projection."""
    a = triangle[:, :1]
    ab, ac = triangle[:, 1:2] - a, triangle[:, 2:] - a
    v = query - a
    det = _cross2(ab[..., ::2], ac[..., ::2])
    safe = np.where(abs(det) > 1e-14, det, np.nan)
    u = _cross2(v[..., ::2], ac[..., ::2]) / safe
    t = _cross2(ab[..., ::2], v[..., ::2]) / safe
    keep = (u >= -1e-7) & (t >= -1e-7) & (u + t <= 1 + 1e-7)
    gap = v[..., 1] - u * ab[..., 1] - t * ac[..., 1]
    return np.where(keep, gap, np.inf).min(1)


def _overlap_gap(skin: np.ndarray, card: np.ndarray) -> np.ndarray:
    """Minimum frontal gap on each projected triangle intersection, in metres."""
    # Clearance is affine inside each polygon. Its minimum is at a contained
    # vertex of either triangle or at an intersection of their projected edges.
    from_skin = _vertex_gap(skin, card)
    from_card = _vertex_gap(card * [1, -1, 1], skin * [1, -1, 1])
    a, b = skin[:, :, None], card[:, None, :]
    edge = np.roll(a, -1, axis=1) - a
    strip = np.roll(b, -1, axis=2) - b
    offset = b - a
    det = _cross2(edge[..., ::2], strip[..., ::2])
    safe = np.where(abs(det) > 1e-14, det, np.nan)
    u = _cross2(offset[..., ::2], strip[..., ::2]) / safe
    t = _cross2(offset[..., ::2], edge[..., ::2]) / safe
    keep = (u >= -1e-7) & (t >= -1e-7) & (u <= 1 + 1e-7) & (t <= 1 + 1e-7)
    gap = u * edge[..., 1] - offset[..., 1] - t * strip[..., 1]
    crossing = np.where(keep, gap, np.inf).min(axis=(1, 2))
    return np.minimum(np.minimum(from_skin, from_card), crossing)


def _clearance(
    skin: np.ndarray, faces: np.ndarray, positions: np.ndarray, cards: np.ndarray,
    margin: float = 0.00005,
) -> np.ndarray:
    """Smallest conservative displacement per supporting triangle, along -Y."""
    lift = np.zeros(len(positions))
    points = positions[cards]
    low, high = points.min(axis=1), points.max(axis=1)
    surface = skin[faces]
    lo, hi = surface.min(axis=1), surface.max(axis=1)
    pairs = []
    for first in range(0, len(cards), 64):
        p, q = low[first:first + 64, None], high[first:first + 64, None]
        i, j = np.nonzero(
            (p[..., 0] <= hi[:, 0]) & (q[..., 0] >= lo[:, 0])
            & (p[..., 2] <= hi[:, 2]) & (q[..., 2] >= lo[:, 2])
            & (q[..., 1] + margin > lo[:, 1])
        )
        pairs.append((i + first, j))
    i, j = (np.concatenate(axis) for axis in zip(*pairs, strict=True))
    if len(i):
        shortfall = margin - _overlap_gap(surface[j], points[i])
        np.maximum.at(lift, cards[i], shortfall[:, None])
    return lift


def clamp_fallback(strips: list[tuple[str, int, list, float]], tree: Any) -> None:
    """Prepare every strip before attempting the optional landmark binding."""
    for _, _, bindings, lift in strips:
        for vertex, _ in bindings:
            position, normal, _, _ = tree.find_nearest(vertex.co)
            if position is None or normal is None or normal.length <= 1e-6:
                continue
            axis = normal.normalized()
            depth = (vertex.co - position).dot(axis)
            vertex.co = position + axis * max(lift, min(lift + 0.00042, depth))


def _card_faces(grid: np.ndarray) -> np.ndarray:
    """Cover either diagonal of exported quads, including the border chords."""
    a, b = grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel()
    c, d = grid[1:, 1:].ravel(), grid[1:, :-1].ravel()
    return np.vstack([np.stack(t, axis=1) for t in ((a, b, c), (a, c, d), (a, b, d), (b, c, d))])


def _follow_curvature(
    keys: list[Any],
    basis: np.ndarray,
    faces: np.ndarray,
    strips: list[tuple[str, np.ndarray]],
    positions: np.ndarray,
    changes: np.ndarray,
) -> np.ndarray:
    """Compute one clearance envelope without adding motion on a blink."""
    groups = {
        "browDown", "browOuterUp", "browInnerUp", "eyeBlink", "eyeSquint", "cheekSquint", "eyeWide",
    }
    actions = {k.name: i for i, k in enumerate(keys[1:]) if k.name.removesuffix("Left").removesuffix("Right") in groups}
    poses = [
        ("browOuterUp", "browInnerUp"), ("browDown",), ("eyeBlink",),
        ("eyeSquint", "cheekSquint"), ("eyeWide", "browInnerUp", "browOuterUp"),
    ]
    lift = np.zeros(len(positions))
    for side in ("left", "right"):
        cards = np.vstack([_card_faces(grid) for label, grid in strips if label == side])
        pts = positions[np.unique(cards)]
        inside = np.all((basis >= pts.min(0) - 0.015) & (basis <= pts.max(0) + 0.015), axis=1)
        local = faces[np.any(inside[faces], axis=1)]
        active, inverse = np.unique(local, return_inverse=True)
        indices = inverse.reshape(local.shape)
        rest = basis[active]
        lift = np.maximum(lift, _clearance(rest, indices, positions, cards))
        deltas = {i: _coordinates(keys[i + 1].data)[active] - rest for i in actions.values()}
        for pose in poses:
            blend = [i for name, i in actions.items() if name.startswith(pose)]
            if not blend:
                continue
            skin = rest + sum(deltas[i] for i in blend)
            curved = positions + changes[blend].sum(axis=0)
            lift = np.maximum(lift, _clearance(skin, indices, curved, cards))
    return lift


def bind_brows(
    obj: Any,
    body: Any,
    triangles: list[tuple[int, int, int]],
    strips: list[tuple[str, np.ndarray]],
    sockets: dict[str, Any],
    guides: dict[str, Any],
    report: dict[str, Any],
) -> bool:
    """Bind both brows atomically, preserving UV order and the original card topology."""
    report.update(route="nearest", omitted_keys=None)

    def fail(reason: str) -> bool:
        report["reason"] = reason
        return False

    issue = channel_issue(body.data.shape_keys)
    if issue:
        return fail(issue)
    count = len(obj.data.vertices)
    if not strips or any(grid.ndim != 2 or grid.dtype.kind not in "iu" for _, grid in strips):
        return fail("invalid_strip_grid")
    ids = np.concatenate([grid.ravel() for _, grid in strips])
    if not np.array_equal(np.sort(ids), np.arange(count)):
        return fail("incomplete_vertex_grid")
    if {side for side, _ in strips} != {"left", "right"}:
        return fail("incomplete_brows")

    keys = list(body.data.shape_keys.key_blocks)
    rest = _coordinates(keys[0].data)
    basis = rest.astype(float)
    surface = np.asarray(triangles, dtype=np.int64)
    positions = np.empty((count, 3))
    supports = np.empty((count, 3), dtype=np.int64)
    bary = np.empty((count, 3))
    sections = {}
    for side, sign in (("left", 1), ("right", -1)):
        group = [grid for label, grid in strips if label == side]
        if len({grid.shape for grid in group}) != 1:
            return fail(f"{side}:inconsistent_grid")
        layers = np.stack(group)
        n, rows, cols = layers.shape
        try:
            centre = np.asarray(sockets[side]["center"], dtype=float)
            guide = np.asarray(guides[side], dtype=float)
        except (KeyError, TypeError, ValueError):
            return fail(f"{side}:missing_support")
        layout = brow_layout(guide, centre, sign, cols, rows, n)
        if layout is None:
            return fail(f"{side}:invalid_landmarks")
        span = float(np.ptp(layout[..., 0]))
        binding = bind_surface(basis, surface, layout, centre, span)
        if binding is None:
            return fail(f"{side}:incomplete_skin")
        indices = layers.ravel()
        positions[indices] = binding.positions
        supports[indices] = binding.triangles
        bary[indices] = binding.bary
        sections[side] = {
            "span_mm": span * 1000, "layers": n, "support_vertices": len(np.unique(binding.triangles)),
        }

    active = np.unique(supports)
    deltas = np.stack([_coordinates(k.data)[active] - rest[active] for k in keys[1:]]).astype(float)
    result = BrowBinding(positions, np.searchsorted(active, supports), bary)
    changes = result.sample(deltas)
    if not np.isfinite(positions).all() or not np.isfinite(changes).all():
        return fail("nonfinite_result")
    lift = _follow_curvature(keys, basis, surface, strips, positions, changes)
    if not np.isfinite(lift).all() or np.max(lift) > 0.001:
        return fail("unsupported_curvature")
    positions[:, 1] -= lift
    report["curvature"] = {"max_mm": float(np.max(lift)) * 1000, "lifted": int(np.count_nonzero(lift))}
    write_attachment(obj, keys, positions, changes, report)
    report.update(route="brow_surface", sections=sections)
    return True

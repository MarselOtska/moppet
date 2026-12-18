"""Bounded multiview identity corrections for the existing anatomical fit.

Input units are metres in the Z-up head frame. Cameras use the OpenCV
world-to-camera convention. A 2D point defines a *ray*, never a target
depth. Neither hidden geometry nor ambiguous monocular depth is fitted.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from moppet.stages.features import (
    FEATURE_GROUPS,
    _INNER_LIP,
    _reject_mouth_cavity_hits,
)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def _fade(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass(frozen=True)
class Observation:
    name: str
    intrinsic: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    pixels: np.ndarray
    confidence: np.ndarray
    width: int
    height: int

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xyz = points @ self.rotation.T + self.translation
        uvw = xyz @ self.intrinsic.T
        return uvw[:, :2] / np.maximum(uvw[:, 2:], 1e-8), xyz[:, 2]

    def rays(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        origin = -self.translation @ self.rotation
        uvw = np.column_stack((pixels, np.ones(len(pixels))))
        direction = _unit(uvw @ np.linalg.inv(self.intrinsic).T @ self.rotation)
        return origin, direction


def load_observations(views: list[Any], cameras: dict[str, Any]) -> list[Observation]:
    """Only solved, neutral portrait views with independent source images."""
    result = []
    seen = set()
    for view in views:
        c = cameras.get(view.name)
        if not c or not view.landmarks_path or not Path(view.landmarks_path).is_file():
            continue
        if view.kind not in {"front", "three_quarter_left", "three_quarter_right", "profile_left", "profile_right"}:
            continue
        if c.get("method") not in {"known_camera", "pnp_landmarks", "silhouette_orbit+landmarks", "profile_calibrated"}:
            continue
        key = getattr(view, "source_sha256", None) or str(Path(view.image_path).resolve())
        if key in seen:
            continue
        pixels = np.load(view.landmarks_path, allow_pickle=False).astype(np.float64)
        if pixels.shape not in {(468, 2), (478, 2)}:
            continue
        good = np.isfinite(pixels).all(axis=1)
        if good.sum() < 20:
            continue
        if np.max(pixels[good]) <= 1.5:
            pixels *= [view.width, view.height]
        confidence = np.ones(len(pixels), dtype=float)
        vis_path = getattr(view, "landmark_visibility_path", None)
        if vis_path and Path(vis_path).is_file():
            data = np.load(vis_path, allow_pickle=False)
            if data.shape != confidence.shape:
                continue
            confidence = np.clip(np.nan_to_num(data), 0, 1)
        confidence *= good & (pixels >= 2).all(axis=1) & (pixels < [view.width - 2, view.height - 2]).all(axis=1)
        pixels[~good] = 0
        k, r, t = (np.asarray(c[n], dtype=float) for n in ("K", "R", "t"))
        if k.shape != (3, 3) or r.shape != (3, 3) or t.size != 3:
            continue
        if not all(np.isfinite(a).all() for a in (k, r, t)) or min(k[0, 0], k[1, 1]) <= 0:
            continue
        if np.linalg.det(k) <= 0 or np.linalg.det(r) <= 0 or not np.allclose(r @ r.T, np.eye(3), atol=1e-4):
            continue
        seen.add(key)
        result.append(Observation(view.name, k, r, t.reshape(3), pixels, confidence, view.width, view.height))
    return result


def _visible(
    uv: np.ndarray,
    depth: np.ndarray,
    faces: np.ndarray,
    query: np.ndarray,
    distance: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """Exact point occlusion on projected triangles, including silhouette slivers.

    Sample only the requested continuous positions. Perspective interpolation
    is affine in reciprocal depth. Bins limit broad-phase work without any
    assumption on the projected triangle size.
    """
    front = depth[faces].min(axis=1) > 1e-6
    triangles = faces[front]
    xy = uv[triangles]
    valid = np.isfinite(query).all(axis=1) & (distance > 1e-6)
    if not valid.any() or not len(triangles):
        return np.zeros(len(query), dtype=bool)
    lo = xy.min(axis=1)
    hi = xy.max(axis=1)
    out = np.zeros(len(query), dtype=bool)
    ids = np.flatnonzero(valid)
    # Projected samples are clustered into small tiles. Within each tile
    # evaluate all triangles overlapping the tile's sample bounds.
    bins, labels = np.unique(np.floor(query[ids] / 24), axis=0, return_inverse=True)
    labels = labels.ravel()
    for cell in range(len(bins)):
        at = ids[labels == cell]
        q = query[at]
        low, high = q.min(axis=0) - 1e-5, q.max(axis=0) + 1e-5
        f = np.flatnonzero((lo[:, 0] <= high[0]) & (lo[:, 1] <= high[1])
                           & (hi[:, 0] >= low[0]) & (hi[:, 1] >= low[1]))
        if not len(f):
            continue
        a, b, c = xy[f].transpose(1, 0, 2)
        u, v = b - a, c - a
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        usable = np.abs(det) > 1e-10
        div = np.divide(1.0, det, out=np.zeros_like(det), where=usable)
        inv_z = 1.0 / depth[triangles[f]]
        for start in range(0, len(at), 128):
            local = at[start:start + 128]
            diff = query[local, None] - a
            s = (diff[..., 0] * v[:, 1] - diff[..., 1] * v[:, 0]) * div
            t = (diff[..., 1] * u[:, 0] - diff[..., 0] * u[:, 1]) * div
            w = 1.0 - s - t
            inside = usable & (np.minimum(np.minimum(s, t), w) >= -1e-6)
            iz = w * inv_z[:, 0] + s * inv_z[:, 1] + t * inv_z[:, 2]
            nearest = np.max(np.where(inside, iz, 0), axis=1)
            out[local] = (nearest > 0) & (distance[local] <= 1.0 / np.maximum(nearest, 1e-9) + tolerance)
    return out


def _ray_fit(
    points: np.ndarray, origins: np.ndarray, rays: np.ndarray, weights: np.ndarray, scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate robust local offsets, with a weak neutral-shape prior.

    The smallest eigenvalue of the ray information matrix captures the
    missing depth direction in repeated views. A front-only track cannot
    activate a correction even when its 2D residual is large.
    """
    eye = np.eye(3)
    planes = eye - rays[..., :, None] * rays[..., None, :]
    rhs = (planes @ (origins[:, None] - points)[..., None])[..., 0]
    step = np.zeros_like(points, dtype=np.float64)
    for _ in range(4):
        residual = (planes @ step[..., None])[..., 0] - rhs
        # Cauchy IRLS in head-space units, independent of camera resolution.
        support = weights / (1.0 + np.sum(residual**2, axis=2) / (0.046 * scale)**2)
        h = np.einsum("vi,vijk->ijk", support, planes)
        b = np.einsum("vi,vij->ij", support, rhs)
        step = np.linalg.solve(h + 0.085 * eye, b[..., None])[..., 0]
    evidence = np.linalg.eigvalsh(h)[:, 0]
    confidence = _fade((evidence - 0.010) / 0.044)
    confidence *= _fade((support.sum(axis=0) - 0.45) / 0.85)
    length = np.linalg.norm(step, axis=1, keepdims=True)
    step *= np.minimum(1, 0.055 * scale / np.maximum(length, 1e-10))
    return step, confidence

def _spread(
    vertices: np.ndarray,
    anchors: np.ndarray,
    shifts: np.ndarray,
    support: np.ndarray,
    protected: np.ndarray,
    scale: float,
) -> np.ndarray:
    """One smooth 3D field for both sides of each fold, with pinned apertures."""
    active = support > 1e-5
    if not active.any():
        return np.zeros_like(vertices, dtype=np.float64)
    p = anchors[active]
    width = 0.135 * scale
    # A bounded kernel with compact support cannot bridge the narrow space
    # between the nose and lips unless it also survives the aperture guard.
    radius = 3.0 * width
    d = cKDTree(vertices).sparse_distance_matrix(cKDTree(p), radius, output_type="coo_matrix")
    t = np.clip(d.data / radius, 0, 1)
    d.data = ((1 - t)**4 * (1 + 4 * t)) * support[active][d.col]
    kernel = d.tocsr()
    mass = np.asarray(kernel.sum(axis=1)).ravel()
    move = (kernel @ shifts[active]) / (0.42 + mass[:, None])
    if len(protected):
        distance = cKDTree(protected).query(vertices)[0]
        move *= _fade((distance / scale - 0.082) / 0.19)[:, None]
    return move


def _safe_fraction(vertices: np.ndarray, faces: np.ndarray, offset: np.ndarray) -> float:
    """Line search to avoid abrupt edge strains and local triangle inversions."""
    affected = np.any(offset != 0, axis=1)
    tris = faces[affected[faces].any(axis=1)]
    if not len(tris):
        return 0.0
    p = vertices[tris].astype(np.float64)
    d = offset[tris]
    e = p - np.roll(p, 1, axis=1)
    de = d - np.roll(d, 1, axis=1)
    length = np.linalg.norm(e, axis=2)
    ratio = np.max(np.linalg.norm(de, axis=2) / np.maximum(length, 1e-8))
    n0 = np.cross(e[:, 0], e[:, 1])
    area2 = np.sum(n0**2, axis=1)
    ok = area2 > 1e-22
    fraction = min(1.0, 0.20 / max(float(ratio), 1e-10))
    while fraction >= 0.125:
        trial = e + fraction * de
        n = np.cross(trial[:, 0], trial[:, 1])
        rel = np.sum(n[ok] * n0[ok], axis=1) / area2[ok]
        if np.all((rel > 0.66) & (rel < 1.45)):
            return fraction
        fraction *= 0.5
    return 0.0


def _aperture_weight(vertices: np.ndarray, points: np.ndarray, scale: float) -> np.ndarray:
    """Protect the whole thickness of the contact strips, including cavity surfaces.

    A neutral lip edge or closed eyelid is not a single line on the visible
    front surface. Extend each contact band behind the rim in the local
    anterior direction so that adjoining wet and dry tissue move together.
    """
    weight = np.ones(len(vertices))
    for left, right, height in ((33, 133, 0.145), (362, 263, 0.145), (61, 291, 0.12)):
        a, b = points[[left, right]][:, (0, 2)]
        axis = b - a
        t = np.clip((vertices[:, (0, 2)] - a) @ axis / max(float(axis @ axis), 1e-10), 0, 1)
        closest = a + t[:, None] * axis
        d = np.linalg.norm(vertices[:, (0, 2)] - closest, axis=1)
        weight *= _fade((d / scale - height) / 0.14)
    return weight


def contact_clearance(
    vertices: np.ndarray, head_weight: np.ndarray, deltas: np.ndarray, scale: float,
) -> tuple[np.ndarray, dict[str, int]]:
    """Protect rest patches that nearly meet in any large individual morph.

    The lip seam alone cannot describe a moving mouth bag or the adjacent
    nasal base. Sample the swept motion of separated patches and pin *both*
    sides when they approach. This is a conservative support mask, not a
    triangle collision test. Combination and in-between poses still need QA.
    """
    active = np.flatnonzero(head_weight > 0.01)
    weight = np.ones(len(vertices))
    rest = vertices[active].astype(np.float64)
    contacts = np.zeros(len(active), dtype=bool)
    samples = 0
    for delta in deltas:
        step = delta[active].astype(np.float64)
        travel = np.linalg.norm(step, axis=1)
        # If two rest points are >0.16 eye spans apart and get within
        # 0.04 spans, at least one of the two must travel >0.06 spans.
        moving = np.flatnonzero(travel > 0.06 * scale)
        if not len(moving):
            continue
        steps = max(1, int(np.ceil(travel.max() / (0.08 * scale))))
        for fraction in np.arange(1, steps + 1) / steps:
            candidates = moving[travel[moving] * fraction > 0.06 * scale]
            if not len(candidates):
                continue
            posed = rest + step * fraction
            pairs = cKDTree(posed[candidates]).sparse_distance_matrix(
                cKDTree(posed), 0.04 * scale, output_type="coo_matrix",
            )
            i, j = candidates[pairs.row], pairs.col
            far = np.sum((rest[i] - rest[j])**2, axis=1) > (0.16 * scale)**2
            contacts[i[far]] = True
            contacts[j[far]] = True
            samples += 1
    if contacts.any():
        distance = cKDTree(rest[contacts]).query(rest)[0]
        weight[active] = _fade((distance / scale - 0.065) / 0.14)
    return weight, {"sampled_weights": samples, "close_vertices": int(contacts.sum())}


def refine_identity(
    vertices: np.ndarray,
    faces: np.ndarray,
    head_weight: np.ndarray,
    landmark_map: dict[str, Any],
    original_hits: list[bool],
    observations: list[Observation],
    eye_centres: np.ndarray,
    morph_deltas: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine identified exterior skin landmarks after the initial transfer.

    The camera fit and aperture solver have different domains. Start with
    the original surface intersections here, then reject cavity rays in a
    local frame. Do not let the rigid camera subset censor the entire chin.
    """
    report: dict[str, Any] = {"applied": False, "views": {}, "version": 1}
    if len(observations) < 2 or len(original_hits) < 468 or landmark_map["count"] < 468:
        return vertices, {**report, "reason": "insufficient_views_or_correspondences"}
    scale = float(np.linalg.norm(eye_centres[1] - eye_centres[0]))
    if not 0.03 < scale < 0.11:
        return vertices, {**report, "reason": "eye_scale_outside_human_frame"}
    hit = list(original_hits[:468])
    tri = faces[np.asarray(landmark_map["face_idx"][:468], dtype=np.int64)]
    bary = np.asarray(landmark_map["bary"][:468], dtype=float)
    points = np.einsum("ni,nij->nj", bary, vertices[tri])
    if not np.isfinite(points[[33, 133, 362, 263, 61, 291]]).all():
        return vertices, {**report, "reason": "invalid_aperture"}
    _reject_mouth_cavity_hits(points, hit)
    report["ray_hits"] = int(np.sum(hit))
    fixed = [*FEATURE_GROUPS["lips"], *FEATURE_GROUPS["eye_left"], *FEATURE_GROUPS["eye_right"]]
    protected = points[sorted({i for i in fixed if hit[i]})]
    valid = np.asarray(hit, dtype=bool)
    valid[[*fixed, *_INNER_LIP]] = False
    valid &= (head_weight[tri] > 0.3).all(axis=1)
    valid &= (points[:, 1] < eye_centres[:, 1].mean() + 0.30 * scale)
    valid &= np.isfinite(points).all(axis=1) & (bary.min(axis=1) >= -1e-4)
    valid &= np.abs(bary.sum(axis=1) - 1) < 1e-4
    if valid.sum() < 20 or len(protected) < 20:
        return vertices, {**report, "reason": "insufficient_skin_support"}
    ids = np.flatnonzero(valid)
    pts = points[ids]
    # Raw contour samples slide to a different skin location with yaw.
    # Treat grazing surfaces and large displacements as weak evidence.
    tris = vertices[tri[ids]].astype(float)
    normals = _unit(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]))
    origins, rays, weights = [], [], []
    head = faces[(head_weight[faces] > 0.01).all(axis=1)]
    for obs in observations:
        uv, z = obs.project(vertices)
        q, distance = obs.project(pts)
        visible = _visible(uv, z, head, q, distance, scale * 0.008)
        origin, directions = obs.rays(obs.pixels[ids])
        cosine = np.einsum("ij,ij->i", normals, _unit(origin - pts))
        support = obs.confidence[ids] * visible * _fade((cosine - 0.06) / 0.5)
        residual = np.linalg.norm(np.cross(pts - origin, directions), axis=1) / scale
        support *= _fade((0.18 - residual) / 0.10)
        support[~np.isfinite(support)] = 0.0
        report["views"][obs.name] = {"visible": int(visible.sum()), "supported": int((support > 0.1).sum())}
        origins.append(origin)
        rays.append(directions)
        weights.append(support)
    if np.max(np.linalg.norm(np.asarray(origins) - origins[0], axis=1)) < 0.10 * scale:
        return vertices, {**report, "reason": "insufficient_camera_baseline"}
    rays_array = np.asarray(rays)
    origins_array = np.asarray(origins)
    weights_array = np.asarray(weights)
    shifts, strength = _ray_fit(pts, origins_array, rays_array, weights_array, scale)
    count = int(np.count_nonzero(strength > 0.1))
    report["tracks"] = count
    if count < 12:
        return vertices, {**report, "reason": "insufficient_angular_support"}
    selected = np.flatnonzero(head_weight > 0.01)
    offset = np.zeros_like(vertices, dtype=float)
    offset[selected] = _spread(vertices[selected], pts, shifts, strength, protected, scale)
    offset *= _fade(head_weight / 0.75)[:, None]
    offset *= _aperture_weight(vertices, points, scale)[:, None]
    if morph_deltas is not None:
        clearance, report["contact"] = contact_clearance(vertices, head_weight, morph_deltas, scale)
        offset *= clearance[:, None]
    fraction = _safe_fraction(vertices, faces, offset)
    if not fraction:
        return vertices, {**report, "reason": "strain_guard"}
    result = (vertices + offset * fraction).astype(vertices.dtype)
    moved = np.einsum("ni,nij->nj", bary[ids], result[tri[ids]])

    def cost(x: np.ndarray) -> np.ndarray:
        residual = np.linalg.norm(np.cross(x - origins_array[:, None], rays_array), axis=2)
        return np.sum(weights_array * np.log1p((residual / (0.046 * scale))**2), axis=1)

    before, after = cost(pts), cost(moved)
    report.update(cost_before=before.tolist(), cost_after=after.tolist(), fraction=fraction)
    if after.sum() >= before.sum() or np.any(after > before * 1.03 + 1e-8):
        return vertices, {**report, "reason": "reprojection_guard"}
    motion = np.linalg.norm(result - vertices, axis=1) * 1e3
    report.update(applied=True, max_mm=float(motion.max()), moved=int(np.count_nonzero(motion > 0.01)))
    return result, report


def _frame(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A right-handed orthonormal basis and twice the surface area per face."""
    axis = triangles[:, 1] - triangles[:, 0]
    cross = np.cross(axis, triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(cross, axis=1)
    x, z = _unit(axis), _unit(cross)
    return np.stack((x, np.cross(z, x), z), axis=-1), area


def transport_offsets(
    vertices: np.ndarray, faces: np.ndarray, offset: np.ndarray, deltas: np.ndarray,
) -> np.ndarray:
    """Carry a rest-pose correction through the existing morph set locally.

    Re-solving the entire transfer changes the motion of vertices whose
    neutral positions were deliberately left alone. Rotate the correction
    by each incident triangle's material frame and blend by rest area.
    A translation leaves the delta unchanged. A rigid rotation is exact.
    """
    changed = np.any(offset != 0, axis=1)
    if not changed.any() or len(deltas) == 0:
        return deltas
    active = np.flatnonzero(changed)
    tris = faces[changed[faces].any(axis=1)]
    ids, local = np.unique(tris, return_inverse=True)
    local = local.reshape(tris.shape)
    rest = vertices[ids].astype(np.float64)
    field = offset[ids].astype(np.float64)
    selected = np.searchsorted(ids, active)
    frame, area = _frame(rest[local])
    result = deltas.copy()
    for out, delta in zip(result, deltas, strict=True):
        posed = rest + delta[ids]
        if not np.any(delta[ids]):
            continue
        target, size = _frame(posed[local])
        weight = np.where((area > 1e-11) & (size > 1e-11), area, 0)
        # R delta gives the offset in the posed frame. Subtract the rest
        # offset because glTF morphs are relative to the new basis.
        rotation = target @ frame.transpose(0, 2, 1)
        residual = (rotation - np.eye(3)) * weight[:, None, None]
        values = np.einsum("tij,tkj->tki", residual, field[local])
        accum = np.zeros_like(field)
        np.add.at(accum, local.ravel(), values.reshape(-1, 3))
        mass = np.bincount(local.ravel(), np.repeat(weight, 3), minlength=len(ids))
        accum /= np.maximum(mass[:, None], 1e-18)
        out[active] += accum[selected].astype(deltas.dtype)
    return result

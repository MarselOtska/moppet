"""Map a fitted V4 skin to facial hair delivery zones in the skin's rest frame.

The broad lip region is a deformation mask. Treating it as an anatomical
exclusion also removes the skin between the upper lip and the nose. Use the
fitted vermilion and visible lip observations for that boundary instead.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from moppet.ingest.normalize import MP_LIPS_OUTER_POLY

_OTHER, _SKIN, _SCALP, _EAR, _LIP, _LOWER_NECK = range(6)


def _indices(values: Any, bound: int, name: str) -> np.ndarray:
    ids = np.asarray(values)
    if ids.size and (ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= bound):
        raise ValueError(f"Invalid {name} indices")
    return ids.astype(np.intp, copy=False)


def _outer_lip(
    verts: np.ndarray,
    faces: np.ndarray,
    landmarks: Mapping[str, Any],
) -> np.ndarray:
    """Resolve only complete, ray-supported landmarks on the original fit triangles."""
    if landmarks.get("vertex_count") != len(verts) or landmarks.get("face_count") != len(faces):
        raise ValueError("Landmark map and fitted topology disagree")
    count = landmarks.get("count")
    ids = np.asarray(landmarks.get("face_idx"))
    bary = np.asarray(landmarks.get("bary"), dtype=np.float64)
    hit = np.asarray(landmarks.get("ray_hit"))
    loop = np.asarray(MP_LIPS_OUTER_POLY)
    if (
        ids.shape != (count,)
        or hit.shape != (count,)
        or bary.shape != (count, 3)
        or ids.size <= loop.max()
        or hit.dtype.kind != "b"
        or not hit[loop].all()
    ):
        raise ValueError("Incomplete outer lip landmarks")
    anchors = _indices(ids[loop], len(faces), "outer lip triangle")
    w = bary[loop]
    if (
        not np.isfinite(w).all()
        or w.min() < -1e-6
        or np.max(np.abs(w.sum(axis=1) - 1)) > 1e-6
    ):
        raise ValueError("Invalid outer lip barycentric coordinates")
    return (verts[faces[anchors]] * w[:, :, None]).sum(axis=1)


def _lip_footprint(tri: np.ndarray, loop: np.ndarray, margin: float) -> np.ndarray:
    """Conservative XZ intersection. A spanning triangle can have all corners outside."""
    try:
        hull = ConvexHull(loop[:, (0, 2)])
    except QhullError as exc:
        raise ValueError("Degenerate outer lip contour") from exc
    # Discard only if all corners are beyond a common supporting plane.
    # Using every edge of the lip hull also protects the cleft at the Cupid's bow.
    xz = tri[:, :, (0, 2)]
    keep = np.ones(len(tri), dtype=bool)
    for nx, nz, offset in hull.equations:
        distance = xz[:, :, 0] * nx + xz[:, :, 1] * nz + offset
        keep &= distance.min(axis=1) <= margin
    return keep


def _facial_hair_zones(
    verts: np.ndarray,
    faces: np.ndarray,
    region_masks: Mapping[str, Any],
    landmarks: Mapping[str, Any],
    *,
    fit_faces: np.ndarray | None = None,
    visible_lips: Iterable[tuple[np.ndarray, np.ndarray]] = (),
) -> np.ndarray:
    """Return one delivery zone per skin triangle without mutating the fit.

    Coordinates are metres, +Z up and -Y forward. If Blender retriangulated
    after fitting, supply the original fit_faces for landmark lookup. Each
    observation is (frontmost triangle IDs on faces, binary lip mask) for a
    calibrated front or oblique view. Include every usable view. A background
    pixel has triangle ID -1. Releasing a coarse lip label requires both an
    observation and agreement across all views where that surface was seen.
    Invalid evidence rejects the candidate.
    """
    v = np.asarray(verts, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or not v.size or not np.isfinite(v).all():
        raise ValueError("Expected finite skin vertices")
    f = _indices(faces, len(v), "skin triangle")
    if f.ndim != 2 or f.shape[1] != 3 or not f.size:
        raise ValueError("Expected indexed skin triangles")
    fit = f if fit_faces is None else _indices(fit_faces, len(v), "fit triangle")
    if fit.shape != f.shape:
        raise ValueError("Fit and delivery triangle counts disagree")
    lip = _outer_lip(v, fit, landmarks)

    def majority(name: str) -> np.ndarray:
        ids = _indices(region_masks.get(name, []), len(v), name)
        if ids.ndim != 1:
            raise ValueError(f"Invalid {name} vertex list")
        member = np.zeros(len(v), dtype=bool)
        member[ids] = True
        return member[f].sum(axis=1) >= 2

    head = majority("head")
    # Neck-only triangles lack explicit upper-neck support on these fits.
    # Never promote them into the head and upper-neck growth zone.
    zones = np.full(len(f), _OTHER, dtype=np.int32)
    zones[majority("neck")] = _LOWER_NECK
    zones[head] = _SKIN
    zones[(zones != 0) & majority("scalp")] = _SCALP
    zones[(zones != 0) & majority("ears")] = _EAR
    broad = majority("lips")
    if not (head & broad).any():
        raise ValueError("Missing head or lip region")
    zones[(zones == _SKIN) & broad] = _LIP

    # Do not release zones on the back of the head, inside the mouth, or on
    # unrelated body parts hit through a gap. Bound the search by actual mouth
    # width in the subject's frame, including the depth of both corners.
    width = np.ptp(lip[:, 0])
    if width <= 0 or np.ptp(lip[:, 2]) <= 0:
        raise ValueError("Degenerate outer lip contour")
    cx = (lip[:, 0].min() + lip[:, 0].max()) / 2
    local = np.flatnonzero((zones == _SKIN) | (zones == _LIP))
    centre = v[f[local]].mean(axis=1)
    local = local[
        (np.abs(centre[:, 0] - cx) < 1.15 * width)
        & (np.abs(centre[:, 2] - lip[:, 2].mean()) < 0.57 * width)
        & (centre[:, 1] < lip[:, 1].max() + 0.15 * width)
    ]
    if not broad[local].any():
        raise ValueError("Outer lip contour misses the fitted mouth")
    # A stale map can have the correct vertex count and still pin one corner
    # to an ear, a rear face or an unrelated body part. Reject it before any
    # such point can expand the exclusion across the face.
    anchors = np.asarray(landmarks["face_idx"])[MP_LIPS_OUTER_POLY]
    if not np.isin(fit[anchors], f[local]).all():
        raise ValueError("Outer lip anchors leave the anterior head surface")
    triangles = v[f[local]]
    edge = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    protected = _lip_footprint(triangles, lip, float(np.median(edge)))
    if not (protected & broad[local]).any():
        raise ValueError("No supported lip surface")
    shell = np.zeros(len(f), dtype=bool)
    shell[local[protected]] = True
    seen = np.zeros(len(f), dtype=bool)
    covered = np.zeros(len(f), dtype=bool)
    for triangle_ids, lip_mask in visible_lips:
        ids = np.asarray(triangle_ids)
        mask = np.asarray(lip_mask)
        if (
            ids.ndim != 2
            or not ids.size
            or ids.shape != mask.shape
            or ids.dtype.kind not in "iu"
            or ids.min() < -1
            or ids.max() >= len(f)
            or mask.dtype.kind != "b"
        ):
            raise ValueError("Mismatched lip mask and visibility buffer")
        valid = ids >= 0
        observations = ids[mask & valid]
        covered[observations] = True
        if shell[observations].any():
            seen[ids[valid]] = True

    # A negative mask in one view cannot override a positive in another.
    # Hidden coarse faces outside the measured lip are "other", also forbidden.
    # Calling them lip changes the height of the whole mouth in the groom fit.
    uncertain = broad[local] & ~seen[local]
    zones[local] = np.where(uncertain, _OTHER, _SKIN)
    zones[local[protected | covered[local]]] = _LIP
    return zones

"""Depth-aware label masks: where a set of mesh vertices is visible in a view of the bare head."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from moppet.hairbench.camera import Camera


def vertex_set_mask_in_view(
    verts: np.ndarray,
    faces: np.ndarray,
    selected: np.ndarray,
    cam: Camera,
    bare_depth_m: np.ndarray,
    *,
    depth_tolerance_m: float = 0.004,
    samples_per_edge: int = 12,
) -> np.ndarray:
    """Pixels where faces made entirely of ``selected`` vertices are the visible surface of the bare render.

    Each such face is sampled densely; a sample labels its pixel when its camera depth agrees with the bare
    render's depth there (so parts hidden behind the head or outside the frame are not labelled). Small
    gaps between samples are closed.
    """
    sel = np.asarray(selected, dtype=bool)
    f = np.asarray(faces)
    f = f[sel[f].all(axis=1)]
    out = np.zeros((cam.height, cam.width), dtype=bool)
    if len(f) == 0:
        return out
    n = int(samples_per_edge)
    i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = (i + j) <= n
    b0 = (i[keep] / n).astype(np.float64)
    b1 = (j[keep] / n).astype(np.float64)
    b2 = 1.0 - b0 - b1
    v = np.asarray(verts, dtype=np.float64)
    pts = (b0[None, :, None] * v[f[:, 0]][:, None, :] + b1[None, :, None] * v[f[:, 1]][:, None, :] + b2[None, :, None] * v[f[:, 2]][:, None, :]).reshape(-1, 3)
    uv, z = cam.project(pts)
    ij = cam.pixel_index(uv)
    ok = (z > 1e-6) & (ij[:, 0] >= 0) & (ij[:, 0] < cam.width) & (ij[:, 1] >= 0) & (ij[:, 1] < cam.height)
    ij, z = ij[ok], z[ok]
    visible = np.abs(z - np.asarray(bare_depth_m)[ij[:, 1], ij[:, 0]]) <= depth_tolerance_m
    out[ij[visible, 1], ij[visible, 0]] = True
    return ndimage.binary_closing(out, structure=np.ones((3, 3), bool))

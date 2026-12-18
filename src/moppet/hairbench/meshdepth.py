"""Depth map of a triangle mesh in a calibrated camera, by exact rasterisation at pixel centres.

Used for the occluding head in views that have no stored bare-head render (orbit views of synthetic cases).
Depth is camera z in metres, as in the stored bare-head depth maps; pixels the mesh does not cover hold
``BACKGROUND_DEPTH``. A pixel is covered when its centre (index + 0.5) lies inside a projected triangle.
"""

from __future__ import annotations

import numpy as np

from moppet.hairbench.camera import Camera

BACKGROUND_DEPTH = 1.0e6
_MAX_CANDIDATES = 4_000_000


def mesh_depth_map(verts: np.ndarray, faces: np.ndarray, cam: Camera, *, near: float = 1e-3) -> np.ndarray:
    h, w = int(cam.height), int(cam.width)
    k = np.asarray(cam.K, dtype=np.float64)
    p = np.asarray(verts, dtype=np.float64) @ np.asarray(cam.R, dtype=np.float64).T + np.asarray(cam.t, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    f = f[(p[f, 2] > near).all(axis=1)]                      # triangles crossing the camera plane are dropped
    depth = np.full(h * w, BACKGROUND_DEPTH, dtype=np.float64)
    if len(f) == 0:
        return depth.reshape(h, w).astype(np.float32)
    z = p[:, 2]
    safe_z = np.where(z > near, z, 1.0)
    u = k[0, 0] * p[:, 0] / safe_z + k[0, 2]
    v = k[1, 1] * p[:, 1] / safe_z + k[1, 2]
    tu, tv, tz = u[f], v[f], z[f]                            # (T, 3)
    i0 = np.maximum(np.ceil(tu.min(axis=1) - 0.5), 0).astype(np.int64)
    i1 = np.minimum(np.floor(tu.max(axis=1) - 0.5), w - 1).astype(np.int64)
    j0 = np.maximum(np.ceil(tv.min(axis=1) - 0.5), 0).astype(np.int64)
    j1 = np.minimum(np.floor(tv.max(axis=1) - 0.5), h - 1).astype(np.int64)
    keep = (i1 >= i0) & (j1 >= j0)
    tu, tv, tz, i0, i1, j0, j1 = tu[keep], tv[keep], tz[keep], i0[keep], i1[keep], j0[keep], j1[keep]
    if len(i0) == 0:
        return depth.reshape(h, w).astype(np.float32)
    size = np.maximum(i1 - i0, j1 - j0) + 1
    bucket = np.ceil(np.log2(size)).astype(np.int64)         # window side 2**bucket covers the bounding box
    for b in np.unique(bucket):
        side = 1 << int(b)
        sel = np.nonzero(bucket == b)[0]
        oy, ox = np.mgrid[0:side, 0:side]
        ox, oy = ox.reshape(1, -1), oy.reshape(1, -1)
        step = max(1, _MAX_CANDIDATES // (side * side))
        for s in range(0, len(sel), step):
            t = sel[s : s + step]
            px = i0[t, None] + ox
            py = j0[t, None] + oy
            inside_box = (px <= i1[t, None]) & (py <= j1[t, None])
            cx, cy = px + 0.5, py + 0.5
            u0, u1, u2 = tu[t, 0, None], tu[t, 1, None], tu[t, 2, None]
            v0, v1, v2 = tv[t, 0, None], tv[t, 1, None], tv[t, 2, None]
            den = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2)
            ok = np.abs(den) > 1e-14
            den = np.where(ok, den, 1.0)
            b0 = ((v1 - v2) * (cx - u2) + (u2 - u1) * (cy - v2)) / den
            b1 = ((v2 - v0) * (cx - u2) + (u0 - u2) * (cy - v2)) / den
            b2 = 1.0 - b0 - b1
            hit = ok & inside_box & (b0 >= -1e-9) & (b1 >= -1e-9) & (b2 >= -1e-9)
            if not hit.any():
                continue
            inv_z = b0 / tz[t, 0, None] + b1 / tz[t, 1, None] + b2 / tz[t, 2, None]     # perspective-correct
            np.minimum.at(depth, (py * w + px)[hit], (1.0 / inv_z)[hit])
    return depth.reshape(h, w).astype(np.float32)

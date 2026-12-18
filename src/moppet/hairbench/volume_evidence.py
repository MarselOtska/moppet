"""What an acceptance volume is made of.

A visual hull is an upper bound: it holds every point no fit view saw as background. The fit views constrain
it in two different ways. The layer of the hull nearest to a fit camera (its *front surface*) is where that
view saw hair begin. Everything else in the hull is *unobserved*: inside or behind hair as far as the views
can tell, kept only because no silhouette cut it away. When the true hair is known (synthetic cases) the
hull is also compared with the voxels the true strands occupy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from moppet.hairbench.camera import Camera
from moppet.hairbench.extent import CROWN_FROM_EL_DEG, LOW_BELOW_EL_DEG, ZONES


def voxel_centers(bbox_min, bbox_max, grid_res: int) -> np.ndarray:
    """World position of every voxel, (R, R, R, 3), indexed [ix, iy, iz]; voxel 0 and R-1 sit on the box faces."""
    lo, hi = np.asarray(bbox_min, dtype=np.float64), np.asarray(bbox_max, dtype=np.float64)
    ax = [lo[a] + (hi[a] - lo[a]) * np.arange(int(grid_res)) / (int(grid_res) - 1) for a in range(3)]
    return np.stack(np.meshgrid(*ax, indexing="ij"), axis=-1)


def occupancy_from_points(points: np.ndarray, bbox_min, bbox_max, grid_res: int) -> np.ndarray:
    """Voxels that hold at least one of ``points``; points outside the box are ignored."""
    lo, hi = np.asarray(bbox_min, dtype=np.float64), np.asarray(bbox_max, dtype=np.float64)
    idx = np.rint((np.asarray(points, dtype=np.float64).reshape(-1, 3) - lo) / ((hi - lo) / (int(grid_res) - 1))).astype(np.int64)
    ok = np.all((idx >= 0) & (idx < int(grid_res)), axis=1)
    occ = np.zeros((int(grid_res),) * 3, dtype=bool)
    occ[tuple(idx[ok].T)] = True
    return occ


def zone_indices(points: np.ndarray, center) -> np.ndarray:
    """Index into ``extent.ZONES`` for every point, by its direction from ``center`` (same rule as ``zone_of``)."""
    d = np.asarray(points, dtype=np.float64).reshape(-1, 3) - np.asarray(center, dtype=np.float64)
    r = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    az = np.abs(np.degrees(np.arctan2(d[:, 0], -d[:, 1])))
    left = d[:, 0] > 0
    el = np.degrees(np.arcsin(np.clip(d[:, 2] / r, -1.0, 1.0)))
    z = {name: i for i, name in enumerate(ZONES)}
    mid = np.where(az <= 45.0, z["front"], np.where(az >= 135.0, z["occiput"], np.where(left, z["temple_left"], z["temple_right"])))
    low = np.where(az >= 120.0, z["nape"], np.where(az <= 45.0, z["front_low"], np.where(left, z["side_low_left"], z["side_low_right"])))
    return np.where(el >= CROWN_FROM_EL_DEG, z["crown"], np.where(el >= LOW_BELOW_EL_DEG, mid, low)).astype(np.int64)


def front_surface_mask(occ: np.ndarray, bbox_min, bbox_max, cameras: Sequence[Camera], *, depth_tolerance_m: float, occluder_depths: Sequence[np.ndarray | None] | None = None, occluder_margin_m: float = 0.002) -> np.ndarray:
    """Occupied voxels that are the first thing some camera meets along its ray.

    Every occupied voxel is drawn into a depth buffer as a square the size of a voxel on screen; a voxel is
    front surface in a view if nothing is nearer than it by more than ``depth_tolerance_m`` at its centre.
    ``occluder_depths`` (one depth map per camera, metres, large where empty) hides voxels behind the head.
    """
    occ = np.asarray(occ, dtype=bool)
    res = occ.shape[0]
    pts = voxel_centers(bbox_min, bbox_max, res)[occ]
    front = np.zeros(len(pts), dtype=bool)
    spacing = float(np.max((np.asarray(bbox_max, dtype=np.float64) - np.asarray(bbox_min, dtype=np.float64)) / (res - 1)))
    for ci, cam in enumerate(cameras):
        uv, z = cam.project(pts)
        px = np.floor(uv).astype(np.int64)
        inside = (z > 0.05) & (px[:, 0] >= 0) & (px[:, 0] < cam.width) & (px[:, 1] >= 0) & (px[:, 1] < cam.height)
        if not inside.any():
            continue
        zbuf = np.full((cam.height, cam.width), np.inf)
        half = int(np.ceil(0.5 * max(float(cam.K[0, 0]), float(cam.K[1, 1])) * spacing / float(z[inside].min()))) + 1
        u0, v0, zi = px[inside, 0], px[inside, 1], z[inside]
        for dv in range(-half, half + 1):
            vv = v0 + dv
            for du in range(-half, half + 1):
                uu = u0 + du
                ok = (uu >= 0) & (uu < cam.width) & (vv >= 0) & (vv < cam.height)
                np.minimum.at(zbuf, (vv[ok], uu[ok]), zi[ok])
        seen = zi <= zbuf[v0, u0] + float(depth_tolerance_m)
        if occluder_depths is not None and occluder_depths[ci] is not None:
            seen &= zi <= np.asarray(occluder_depths[ci])[v0, u0] + float(occluder_margin_m)
        idx = np.nonzero(inside)[0]
        front[idx[seen]] = True
    out = np.zeros_like(occ)
    out[occ] = front
    return out


def _by_zone(masks: dict[str, np.ndarray], bbox_min, bbox_max, center) -> dict[str, dict[str, int]]:
    """Voxel counts of each mask in each zone and in total."""
    res = next(iter(masks.values())).shape[0]
    zi = zone_indices(voxel_centers(bbox_min, bbox_max, res).reshape(-1, 3), center)
    out: dict = {"all": {k: int(m.sum()) for k, m in masks.items()}, "zones": {}}
    for i, name in enumerate(ZONES):
        sel = zi == i
        out["zones"][name] = {k: int(np.asarray(m).reshape(-1)[sel].sum()) for k, m in masks.items()}
    return out


def front_share_by_zone(hull: np.ndarray, front: np.ndarray, bbox_min, bbox_max, *, center) -> dict:
    """Per zone: hull voxels, how many are front surface for some fit view, and the share that is unobserved."""
    counts = _by_zone({"hull": hull, "front": front & hull}, bbox_min, bbox_max, center)

    def row(c: dict) -> dict:
        return {"hull_voxels": c["hull"], "front_surface_voxels": c["front"], "unobserved_share": (1.0 - c["front"] / c["hull"]) if c["hull"] else float("nan")}

    return {"all": row(counts["all"]), "zones": {z: row(c) for z, c in counts["zones"].items()}}


def hull_against_truth(hull: np.ndarray, truth: np.ndarray, bbox_min, bbox_max, *, center) -> dict:
    """Per zone: the share of the hull that true hair occupies, and the share of the true hair the hull holds."""
    counts = _by_zone({"hull": hull, "truth": truth, "both": hull & truth}, bbox_min, bbox_max, center)

    def row(c: dict) -> dict:
        return {
            "hull_voxels": c["hull"], "true_voxels": c["truth"],
            "hull_that_is_hair": c["both"] / c["hull"] if c["hull"] else float("nan"),
            "hair_inside_hull": c["both"] / c["truth"] if c["truth"] else float("nan"),
        }

    out = {"all": row(counts["all"]), "zones": {z: row(c) for z, c in counts["zones"].items()}}
    for z, c in counts["zones"].items():                               # a zone with true hair and no hull holds none of it
        if c["truth"] and not c["hull"]:
            out["zones"][z]["hair_inside_hull"] = 0.0
    return out


LEGEND_BGR = {
    "body": (110, 110, 110),
    "hull_unobserved": (60, 150, 240),          # orange: kept only because no silhouette cut it away
    "hull_front_surface": (210, 130, 40),       # blue: where a fit view saw hair begin
    "true_hair_inside_hull": (70, 190, 70),     # green
    "true_hair_outside_hull": (60, 60, 220),    # red: true hair the hull lacks
}


def _paint(hull: np.ndarray, body: np.ndarray, front: np.ndarray, truth: np.ndarray | None) -> np.ndarray:
    img = np.full(hull.shape + (3,), 24, dtype=np.uint8)
    img[body] = LEGEND_BGR["body"]
    img[hull] = LEGEND_BGR["hull_unobserved"]
    img[hull & front] = LEGEND_BGR["hull_front_surface"]
    if truth is not None:
        img[truth & hull] = LEGEND_BGR["true_hair_inside_hull"]
        img[truth & ~hull] = LEGEND_BGR["true_hair_outside_hull"]
    return img


def write_slice_sheet(path: Path | str, hull: np.ndarray, body: np.ndarray, front: np.ndarray, bbox_min, bbox_max, *, truth: np.ndarray | None = None, scale: int = 4) -> dict:
    """Four horizontal slices of the volume (crown, temples, occiput, nape heights) and the sagittal slice, as one image.

    Heights are the 90th, 65th, 40th and 12th percentile of the hull voxels' height; the sagittal slice is
    the middle of the hull in x. In the horizontal slices the face (-Y) is at the bottom and the
    character's left (+X) on the right; in the sagittal slice the face is on the left and up is up.
    """
    import cv2

    hull, body, front = (np.asarray(a, dtype=bool) for a in (hull, body, front))
    res = hull.shape[0]
    lo, hi = np.asarray(bbox_min, dtype=np.float64), np.asarray(bbox_max, dtype=np.float64)
    sp = (hi - lo) / (res - 1)
    ix, _iy, iz = np.nonzero(hull)
    if len(iz) == 0:
        raise ValueError("the hull is empty")
    panels, slices = [], []
    for name, q in (("crown", 90), ("temples", 65), ("occiput", 40), ("nape", 12)):
        k = int(round(float(np.percentile(iz, q))))
        t = None if truth is None else np.asarray(truth, bool)[:, :, k]
        img = _paint(hull[:, :, k], body[:, :, k], front[:, :, k], t)            # [ix, iy]
        panels.append((f"{name}  z={lo[2] + k * sp[2]:+.3f} m", np.flipud(np.transpose(img, (1, 0, 2)))))   # rows: +Y (back) at the top
        slices.append({"name": name, "z_m": float(lo[2] + k * sp[2]), "index": k})
    kx = int(round(float(np.median(ix))))
    t = None if truth is None else np.asarray(truth, bool)[kx]
    img = _paint(hull[kx], body[kx], front[kx], t)                               # [iy, iz]
    panels.append((f"sagittal  x={lo[0] + kx * sp[0]:+.3f} m", np.flipud(np.transpose(img, (1, 0, 2)))))     # rows: up at the top; face (-Y) on the left
    slices.append({"name": "sagittal", "x_m": float(lo[0] + kx * sp[0]), "index": kx})
    tiles = []
    for title, im in panels:
        big = cv2.resize(im, (im.shape[1] * scale, im.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        bar = np.full((22, big.shape[1], 3), 0, np.uint8)
        cv2.putText(bar, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, big]))
    sheet = np.hstack(tiles)
    legend = np.full((24, sheet.shape[1], 3), 0, np.uint8)
    x = 6
    for key, bgr in LEGEND_BGR.items():
        if truth is None and key.startswith("true_hair"):
            continue
        cv2.rectangle(legend, (x, 6), (x + 12, 18), bgr, -1)
        cv2.putText(legend, key.replace("_", " "), (x + 18, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
        x += 30 + 8 * len(key)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([sheet, legend]))
    return {"image": str(Path(path).name), "slices": slices, "legend": {k: list(v) for k, v in LEGEND_BGR.items()}}


def distance_by_zone(distance_m: np.ndarray, mask: np.ndarray, bbox_min, bbox_max, *, center) -> dict:
    """Median, 95th percentile and maximum (mm) of ``distance_m`` over the voxels of ``mask``, per zone and in total.

    With the head's signed distance field and the hull as the mask this is how far the hull reaches from the head.
    """
    mask = np.asarray(mask, dtype=bool)
    d = np.asarray(distance_m, dtype=np.float64)[mask] * 1e3
    zi = zone_indices(voxel_centers(bbox_min, bbox_max, mask.shape[0])[mask], center)

    def row(v: np.ndarray) -> dict:
        if len(v) == 0:
            return {"n": 0, "p50_mm": float("nan"), "p95_mm": float("nan"), "max_mm": float("nan")}
        return {"n": int(len(v)), "p50_mm": float(np.percentile(v, 50)), "p95_mm": float(np.percentile(v, 95)), "max_mm": float(v.max())}

    return {"all": row(d), "zones": {name: row(d[zi == i]) for i, name in enumerate(ZONES)}}

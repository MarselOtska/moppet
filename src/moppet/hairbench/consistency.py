"""Is a reference set geometrically consistent, and does the fitted head agree with it?

Reference images of generated characters are not guaranteed to show one rigid object. These checks use only
the references and the calibration, never a reconstruction:

* ``leave_one_out_hull_violation`` — carve a visual hull from the foreground masks of all views but one and
  project it into the left-out view. Whatever part of that view's region of interest (its hair mask) falls
  outside the projection cannot be explained by any 3D point consistent with the other views: the view, a
  camera, or another view is wrong. Because one bad view also carves away true volume for all the others,
  each view also gets a ``blame`` score: how much the other views' unexplained fraction drops when this view
  is left out as well.
* ``calibration_agreement`` — reference skin outside the fitted bare head, and bare head outside the
  reference foreground: both are impossible for a correctly posed head of the right shape.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from moppet.hairbench.camera import Camera


def _grid_points(center: np.ndarray, half_extent: tuple[float, float, float], grid_res: int) -> tuple[np.ndarray, float]:
    c = np.asarray(center, dtype=np.float64)
    he = np.asarray(half_extent, dtype=np.float64)
    axes = [np.linspace(c[i] - he[i], c[i] + he[i], grid_res, endpoint=False) + he[i] / grid_res for i in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1), float(np.max(2.0 * he / grid_res))


def _inside_or_unseen(pts: np.ndarray, cam: Camera, mask: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per point: consistent with this view (inside the mask, or outside the frame where the view says nothing)."""
    uv, z = cam.project(pts)
    ij = cam.pixel_index(uv)
    in_frame = (z > 1e-6) & (ij[:, 0] >= 0) & (ij[:, 0] < cam.width) & (ij[:, 1] >= 0) & (ij[:, 1] < cam.height)
    ok = ~in_frame
    m = np.asarray(mask) > threshold
    ok[in_frame] = m[ij[in_frame, 1], ij[in_frame, 0]]
    return ok, ij, in_frame


def _unexplained_mask(region: np.ndarray, hull: np.ndarray, ij: np.ndarray, in_frame: np.ndarray, radius_px: float) -> np.ndarray:
    sel = hull & in_frame
    proj = np.zeros(region.shape, dtype=bool)
    proj[ij[sel, 1], ij[sel, 0]] = True
    explained = ndimage.distance_transform_edt(~proj) <= radius_px if proj.any() else proj
    return region & ~explained


def leave_one_out_hull_violation(
    cams: dict[str, Camera],
    carve_masks: dict[str, np.ndarray],
    score_masks: dict[str, np.ndarray],
    *,
    center: np.ndarray,
    half_extent: tuple[float, float, float],
    grid_res: int = 128,
    threshold: float = 0.5,
    return_masks: bool = False,
) -> dict[str, dict]:
    """Per view: share of its ``score_mask`` unexplained by the other views' ``carve_masks``, and its blame.

    With ``return_masks`` each view also carries ``unexplained_mask`` (bool image of those pixels).
    """
    names = list(cams)
    pts, voxel = _grid_points(center, half_extent, grid_res)
    ok, ij, frame, radius = {}, {}, {}, {}
    for n in names:
        ok[n], ij[n], frame[n] = _inside_or_unseen(pts, cams[n], carve_masks[n], threshold)
        depth = float(np.linalg.norm(cams[n].position - np.asarray(center, dtype=np.float64)))
        # A voxel is kept or carved by its centre; grow the projection by the voxel's half diagonal so the
        # hull stays an upper bound of the true silhouette.
        radius[n] = math.ceil(float(cams[n].K[0, 0]) * 0.866 * voxel / max(depth, 1e-6)) + 1.0
    regions = {n: np.asarray(score_masks[n]) > threshold for n in names}

    def unexplained_mask(view: str, also_without: str | None = None) -> np.ndarray:
        hull = np.ones(len(pts), dtype=bool)
        for j in names:
            if j != view and j != also_without:
                hull &= ok[j]
        return _unexplained_mask(regions[view], hull, ij[view], frame[view], radius[view])

    def unexplained(view: str, also_without: str | None = None) -> tuple[int, int]:
        return int(unexplained_mask(view, also_without).sum()), int(regions[view].sum())

    base_masks = {n: unexplained_mask(n) for n in names}
    base = {n: (int(base_masks[n].sum()), int(regions[n].sum())) for n in names}
    out: dict[str, dict] = {}
    for k in names:
        drops = []
        for i in names:
            if i == k or base[i][1] == 0:
                continue
            num, den = unexplained(i, also_without=k)
            drops.append(base[i][0] / base[i][1] - num / den)
        num, den = base[k]
        out[k] = {
            "unexplained": {"num": num, "den": den, "value": (num / den) if den else float("nan")},
            "blame": float(np.mean(drops)) if drops else 0.0,
            "footprint_radius_px": radius[k],
        }
        if return_masks:
            out[k]["unexplained_mask"] = base_masks[k]
    return out


def calibration_agreement(*, visible_skin: np.ndarray, bare_foreground: np.ndarray, ref_foreground: np.ndarray, threshold: float = 0.5) -> dict:
    s = np.asarray(visible_skin) > threshold
    b = np.asarray(bare_foreground, dtype=bool)
    f = np.asarray(ref_foreground) > threshold

    def ratio(num: int, den: int) -> dict:
        return {"num": int(num), "den": int(den), "value": (num / den) if den else float("nan")}

    return {
        "skin_outside_head": ratio((s & ~b).sum(), s.sum()),
        "head_outside_reference": ratio((b & ~f).sum(), b.sum()),
    }

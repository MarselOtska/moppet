"""Radial extent of a groom around the head centre, by anatomical zone, compared with a known groom.

Directions are binned by azimuth (0 in front of the face at -Y, +90 at the character's left +X) and
elevation above the head centre. In each bin the extent is a high percentile of the distance of the
groom's points from the centre: how far the hair reaches that way. Only meaningful when the reference
groom is known in 3D (synthetic cases).
"""

from __future__ import annotations

import numpy as np

ZONES = ("crown", "front", "temple_left", "temple_right", "occiput", "nape", "side_low_left", "side_low_right", "front_low")
CROWN_FROM_EL_DEG = 45.0
LOW_BELOW_EL_DEG = -15.0


def zone_of(az_deg: float, el_deg: float) -> str:
    if el_deg >= CROWN_FROM_EL_DEG:
        return "crown"
    if el_deg >= LOW_BELOW_EL_DEG:
        if abs(az_deg) <= 45.0:
            return "front"
        if abs(az_deg) >= 135.0:
            return "occiput"
        return "temple_left" if az_deg > 0 else "temple_right"
    if abs(az_deg) >= 120.0:
        return "nape"
    if abs(az_deg) <= 45.0:
        return "front_low"
    return "side_low_left" if az_deg > 0 else "side_low_right"


def _bin_extents(points: np.ndarray, center: np.ndarray, n_az: int, n_el: int, percentile: float, min_points: int) -> np.ndarray:
    d = np.asarray(points, dtype=np.float64).reshape(-1, 3) - center
    r = np.linalg.norm(d, axis=1)
    ok = r > 1e-9
    d, r = d[ok], r[ok]
    az = np.degrees(np.arctan2(d[:, 0], -d[:, 1]))
    el = np.degrees(np.arcsin(np.clip(d[:, 2] / r, -1.0, 1.0)))
    ia = np.floor((az + 180.0) / (360.0 / n_az)).astype(np.int64) % n_az
    ie = np.minimum(np.floor((el + 90.0) / (180.0 / n_el)).astype(np.int64), n_el - 1)
    key = ia * n_el + ie
    order = np.lexsort((r, key))
    key, r = key[order], r[order]
    out = np.full(n_az * n_el, np.nan)
    starts = np.searchsorted(key, np.arange(n_az * n_el), side="left")
    ends = np.searchsorted(key, np.arange(n_az * n_el), side="right")
    for b in range(n_az * n_el):
        if ends[b] - starts[b] >= min_points:
            out[b] = np.percentile(r[starts[b] : ends[b]], percentile)
    return out


def _stats(diff_mm: np.ndarray, ref_only: int, pred_only: int) -> dict:
    nan = float("nan")
    n = int(diff_mm.size)
    return {
        "n_bins": n,
        "mean_signed_mm": float(diff_mm.mean()) if n else nan,
        "mean_abs_mm": float(np.abs(diff_mm).mean()) if n else nan,
        "max_abs_mm": float(np.abs(diff_mm).max()) if n else nan,
        "ref_only_bins": int(ref_only),
        "pred_only_bins": int(pred_only),
    }


def radial_extent_error(
    pred_points: np.ndarray,
    ref_points: np.ndarray,
    center,
    *,
    az_step_deg: float = 15.0,
    el_step_deg: float = 15.0,
    percentile: float = 98.0,
    min_points: int = 8,
) -> dict:
    """Signed difference (predicted minus reference, mm) of the radial extent per zone.

    ``n_bins`` counts directions where both grooms have hair; directions with hair in only one of them are
    counted in ``ref_only_bins`` (missing hair) and ``pred_only_bins`` (hair where there should be none)
    and do not enter the averages.
    """
    c = np.asarray(center, dtype=np.float64)
    n_az, n_el = int(round(360.0 / az_step_deg)), int(round(180.0 / el_step_deg))
    p = _bin_extents(pred_points, c, n_az, n_el, percentile, min_points)
    r = _bin_extents(ref_points, c, n_az, n_el, percentile, min_points)
    az_c = -180.0 + (np.arange(n_az) + 0.5) * (360.0 / n_az)
    el_c = -90.0 + (np.arange(n_el) + 0.5) * (180.0 / n_el)
    zone = np.array([zone_of(a, e) for a in az_c for e in el_c])
    both, ref_only, pred_only = ~np.isnan(p) & ~np.isnan(r), np.isnan(p) & ~np.isnan(r), ~np.isnan(p) & np.isnan(r)
    diff = (p - r) * 1000.0
    zones = {z: _stats(diff[both & (zone == z)], int((ref_only & (zone == z)).sum()), int((pred_only & (zone == z)).sum())) for z in ZONES}
    return {
        "bins": {"az_step_deg": az_step_deg, "el_step_deg": el_step_deg, "percentile": percentile, "min_points": min_points},
        "zones": zones,
        "all": _stats(diff[both], int(ref_only.sum()), int(pred_only.sum())),
    }

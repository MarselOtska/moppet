"""Collision-constrained eyelid poses solved on the fitted head (Plan V4 A02/A04, CB-07, CB-08).

numpy only: it runs inside Blender (no scipy there), loaded by file path.

Model. Around each eye, skin moves by rotation about the eye's lateral axis through the globe
centre, the way lids slide over the globe. In cylinder coordinates about that axis (lateral x,
elevation e = atan2(up, forward), radius rho), each pose is a map e -> e' that is monotone along
every lateral column, with x and rho kept, so the order of skin along a column is never reversed
and the pose adds no crossings. The skin that closes the aperture inside the globe (the hidden socket
cap of this topology) sits between the margins in elevation; it is compressed into a thin band
between the moved margins and so stays inside the globe instead of being pushed in front of it.
After the map, lid skin outside the globe is pushed radially to keep a clearance over the globe
(cornea bulge included).

Inputs come from the rest mesh and the globe mesh only; nothing is specific to a character.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Pose recipes: fraction of the way each margin travels to the closure line (blink, squint) or a fixed
# rotation in radians (+ = up) for gaze-following lids. Gaze follow ratios after anatomy references
# (upper lid follows vertical gaze closely, lower lid about half).
# Deepest the lower lid tip reaches below its visible front edge, in elevation (about 2.2 mm of arc on
# an 11 mm globe: the margin's depth). Lower-ring vertices below that are conjunctival fornix, not lid
# (MPFB2 topology puts a pocket ring ~30 deg below the margin); taking them as the lid's back edge made
# the whole lower lid and upper cheek rotate rigidly with the blink (ledger A04 "lower lid reach").
LOWER_TIP_MAX_RAD = 0.2

POSES: dict[str, dict[str, float]] = {
    "eyeBlink": {"upper_frac": 1.0, "lower_frac": 1.0},
    "eyeSquint": {"upper_frac": 0.15, "lower_frac": 0.55},
    "eyeWide": {"upper_rot": np.radians(5.0), "lower_rot": np.radians(-1.5)},
    "eyeLookDown": {"upper_rot": np.radians(-0.8 * 15.0), "lower_rot": np.radians(-0.45 * 15.0)},
    "eyeLookUp": {"upper_rot": np.radians(0.6 * 15.0), "lower_rot": np.radians(0.25 * 15.0)},
}


@dataclass
class EyeFrame:
    center: np.ndarray
    lateral: np.ndarray  # unit, towards the character's left (+X in the project frame)
    forward: np.ndarray  # unit, -Y
    up: np.ndarray  # unit, +Z

    def to_cyl(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = p - self.center
        x = d @ self.lateral
        f = d @ self.forward
        u = d @ self.up
        return x, np.arctan2(u, f), np.hypot(u, f)

    def from_cyl(self, x: np.ndarray, e: np.ndarray, rho: np.ndarray) -> np.ndarray:
        return (self.center + np.outer(x, self.lateral) + np.outer(rho * np.cos(e), self.forward)
                + np.outer(rho * np.sin(e), self.up))


@dataclass
class EyeLids:
    side: str
    frame: EyeFrame
    region: np.ndarray  # vertex indices that may move
    inside: np.ndarray  # bool over region: inside the globe at rest (socket cap)
    upper: np.ndarray  # ring (posterior margin) vertex indices, upper half
    lower: np.ndarray
    x_range: tuple[float, float]  # lateral extent of the aperture (canthi)
    info: dict[str, Any] = field(default_factory=dict)
    front_upper: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # visible lid edges
    front_lower: np.ndarray = field(default_factory=lambda: np.zeros(0, int))


def _globe_radius_fn(globe_v: np.ndarray, c: np.ndarray):
    gd = globe_v - c
    gr = np.linalg.norm(gd, axis=1)
    gu = gd / gr[:, None]

    def radius(dirs: np.ndarray, chunk: int = 4096) -> np.ndarray:
        out = np.empty(len(dirs))
        for s in range(0, len(dirs), chunk):
            dots = dirs[s:s + chunk] @ gu.T
            k = np.argpartition(-dots, 3, axis=1)[:, :4]
            w = np.maximum(np.take_along_axis(dots, k, 1), 0) ** 64 + 1e-12
            out[s:s + chunk] = (w * gr[k]).sum(1) / w.sum(1)
        return out

    return radius


def signed_distance(points: np.ndarray, globe_v: np.ndarray, globe_f: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Signed distance to a closed mesh by nearest vertex and its area-weighted normal (positive
    outside). Same definition as geom_metrics.closed_mesh_signed_distance, brute force (no scipy)."""
    fn = np.cross(globe_v[globe_f[:, 1]] - globe_v[globe_f[:, 0]], globe_v[globe_f[:, 2]] - globe_v[globe_f[:, 0]])
    vn = np.zeros_like(globe_v)
    for k in range(3):
        np.add.at(vn, globe_f[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-18)
    out = np.empty(len(points))
    g2 = (globe_v ** 2).sum(1)
    for s in range(0, len(points), chunk):
        q = points[s:s + chunk]
        i = np.argmin(g2[None, :] - 2 * q @ globe_v.T, axis=1)
        out[s:s + chunk] = np.einsum("ij,ij->i", q - globe_v[i], vn[i])
    return out


def find_eye_lids(rest: np.ndarray, faces: np.ndarray, globe_v: np.ndarray, globe_f: np.ndarray, side: str,
                  lateral=(1.0, 0.0, 0.0), forward=(0.0, -1.0, 0.0), up=(0.0, 0.0, 1.0),
                  region_radius: float = 0.034) -> EyeLids:
    """Locate the aperture margin and the hidden cap from the rest mesh and the globe."""
    c = globe_v.mean(0)
    for _ in range(3):  # sphere-fit centre from the posterior/equatorial shell (cornea excluded)
        d = globe_v - c
        cosf = (d @ np.asarray(forward)) / np.linalg.norm(d, axis=1)
        sel = globe_v[cosf < np.cos(np.radians(45))]
        a = np.c_[2 * sel, np.ones(len(sel))]
        sol, *_ = np.linalg.lstsq(a, (sel ** 2).sum(1), rcond=None)
        c = sol[:3]
    fr = EyeFrame(c, np.asarray(lateral, float), np.asarray(forward, float), np.asarray(up, float))
    d = rest - c
    dist = np.linalg.norm(d, axis=1)
    region = np.nonzero((dist < region_radius) & ((d @ fr.forward) > -0.004))[0]
    inside_r = signed_distance(rest[region], globe_v, globe_f) <= 0
    inside = np.zeros(len(rest), bool)
    inside[region[inside_r]] = True
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    cross = inside[e[:, 0]] != inside[e[:, 1]]
    ring = np.unique(np.where(inside[e[cross, 0]], e[cross, 1], e[cross, 0]))
    ring = ring[np.isin(ring, region)]
    x, el, _ = fr.to_cyl(rest[ring])
    i0, i1 = int(np.argmin(x)), int(np.argmax(x))
    t = (x - x[i0]) / max(x[i1] - x[i0], 1e-9)
    e_line = el[i0] + t * (el[i1] - el[i0])
    upper, lower = ring[el > e_line], ring[el <= e_line]
    fu, fl, e_mid = _front_edges(rest, region, inside, ring, fr)
    return EyeLids(side, fr, region, inside[region], upper, lower, (float(x[i0]), float(x[i1])),
                   {"globe_center": c.tolist(), "cap_verts": int(inside_r.sum()), "ring": len(ring),
                    "front_edges": len(fu), "opening_midline_deg": float(np.degrees(e_mid))}, fu, fl)


def _front_edges(rest: np.ndarray, region: np.ndarray, inside: np.ndarray, ring: np.ndarray, fr: EyeFrame,
                 column_m: float = 0.0008) -> tuple[np.ndarray, np.ndarray, float]:
    """Visible lid edges: per lateral column, the elevation gap (among skin outside the globe, within
    the ring's elevation band) that contains the opening midline (median of the columns' largest gaps)."""
    out_v = region[~inside[region]]
    x, el, _ = fr.to_cyl(rest[out_v])
    rx, rel, _ = fr.to_cyl(rest[ring])
    cols = []
    for a in np.arange(rx.min(), rx.max(), column_m):
        rm = (rx >= a) & (rx < a + column_m)
        m = (x >= a) & (x < a + column_m)
        if rm.sum() < 2 or m.sum() < 3:
            continue
        idx = np.nonzero((el >= rel[rm].min() - 0.05) & (el <= rel[rm].max() + 0.05) & m)[0]
        if len(idx) >= 2:
            cols.append(idx[np.argsort(el[idx])])
    mids = [0.5 * (el[o][k] + el[o][k + 1]) for o in cols for k in [int(np.argmax(np.diff(el[o])))]]
    e_mid = float(np.median(mids)) if mids else 0.0
    fu, fl = [], []
    for o in cols:
        k = int(np.searchsorted(el[o], e_mid))
        if 0 < k < len(o):
            fl.append(out_v[o[k - 1]])
            fu.append(out_v[o[k]])
    return np.array(fu, int), np.array(fl, int), e_mid


def _margin_curve(rest: np.ndarray, idx: np.ndarray, fr: EyeFrame, xq: np.ndarray, pick) -> np.ndarray:
    """Elevation of a margin as a function of lateral x: per lateral bin the outermost margin vertex
    (pick=max for upper, min for lower), then linear interpolation."""
    x, el, _ = fr.to_cyl(rest[idx])
    o = np.argsort(x)
    x, el = x[o], el[o]
    bins = np.linspace(x[0], x[-1], max(4, len(x) // 3))
    bx, be = [], []
    for a, b in itertools.pairwise(bins):
        m = (x >= a) & (x <= b)
        if m.any():
            bx.append(x[m].mean())
            be.append(pick(el[m]))
    return np.interp(xq, bx, be)


def _edge_curve(rest: np.ndarray, idx: np.ndarray, fr: EyeFrame, xq: np.ndarray,
                canthi: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Edge elevation and radius as functions of lateral x. With `canthi` (two vertex indices) both
    curves are pinned to the canthus points, so the opening, and with it lid travel, goes to zero there."""
    x, el, rho = fr.to_cyl(rest[idx])
    if canthi is not None:
        cx, ce, cr = fr.to_cyl(rest[canthi])
        keep = (x > cx.min()) & (x < cx.max())
        x, el, rho = np.r_[cx, x[keep]], np.r_[ce, el[keep]], np.r_[cr, rho[keep]]
    o = np.argsort(x)
    return np.interp(xq, x[o], el[o]), np.interp(xq, x[o], rho[o])


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def solve_pose(rest: np.ndarray, lids: EyeLids, globe_v: np.ndarray, globe_f: np.ndarray, pose: dict[str, float], *,
               closure_frac: float = 0.35, upper_span: float = 0.6, lower_span: float = 0.45,
               canthus_taper_m: float = 0.0015, pin_canthi: bool = False, edge_blend_m: float = 0.003, clearance: float = 0.0005,
               taper: str = "inner", zip_m: float = 0.0) -> np.ndarray:
    """Per-vertex delta (V,3) for one side and one pose (see POSES).

    Upper lid = skin outside the globe above the opening midline, lower lid = below it, cap = skin
    inside the globe. Each lid tip (front edge back to its ring, the lower one at most
    LOWER_TIP_MAX_RAD below its front edge) rotates rigidly; skin beyond the ring fades out over
    `upper_span` / `lower_span` radians. The cap maps affinely between the moved rings; cap below the
    lower tip (fornix) fades with the lining.
    For closure poses the two front edges are also blended to a common radius so they meet margin to
    margin."""
    fr = lids.frame
    reg = lids.region
    ins = lids.inside
    x, el, rho = fr.to_cyl(rest[reg])
    r_u = _margin_curve(rest, lids.upper, fr, x, np.max)
    r_l = _margin_curve(rest, lids.lower, fr, x, np.min)
    ring = np.concatenate([lids.upper, lids.lower])
    rx = fr.to_cyl(rest[ring])[0]
    canthi = ring[[int(np.argmin(rx)), int(np.argmax(rx))]] if pin_canthi else None
    e_fu, rho_fu = _edge_curve(rest, lids.front_upper, fr, x, canthi)
    e_fl, rho_fl = _edge_curve(rest, lids.front_lower, fr, x, canthi)
    r_l = np.maximum(r_l, e_fl - LOWER_TIP_MAX_RAD)  # the lid tip ends above the fornix
    e_mid = 0.5 * (e_fu + e_fl)
    if pin_canthi:
        # Travel vanishes at the pinned ring canthi; beyond them it stays 0 (outer taper only).
        x0, x1 = lids.x_range
        w_lat = _smoothstep(1 - np.maximum(np.maximum(x0 - x, x - x1), 0) / canthus_taper_m)
    else:
        # Default (best measured, ledger A04 "canthal taper sweep"): taper inward from the outermost
        # detected front-edge columns, so the edge curves are never extrapolated past the canthi.
        xf = fr.to_cyl(rest[np.concatenate([lids.front_upper, lids.front_lower])])[0]
        x0, x1 = xf.min(), xf.max()
        w_in = _smoothstep((x - x0) / canthus_taper_m) * _smoothstep((x1 - x) / canthus_taper_m)
        xo0, xo1 = x0 - canthus_taper_m, x1 + canthus_taper_m  # full travel up to the corner columns
        w_out = _smoothstep((x - xo0) / canthus_taper_m) * _smoothstep((xo1 - x) / canthus_taper_m)
        w_lat = {"inner": w_in, "outer": w_out, "split": w_out}[taper]
    # "split": the upper lid travels to the corners, the lower lid tapers inward; where the lower lid
    # cannot move the closure line drops onto its edge, so the upper lid alone closes the corner.
    w_lo = w_in if (taper == "split" and not pin_canthi) else w_lat
    opening = np.maximum(e_fu - e_fl, 0.0)
    closing = "upper_frac" in pose
    if closing:
        e_c = e_fl + closure_frac * opening * (w_lo if taper == "split" else 1.0)
        du = pose["upper_frac"] * (e_c - e_fu)
        dl = pose["lower_frac"] * (e_c - e_fl)
    else:
        du = np.full_like(x, pose["upper_rot"])
        dl = np.full_like(x, pose["lower_rot"])
    du, dl = du * w_lat, dl * w_lo
    up = (~ins) & (el >= e_mid)
    lo = (~ins) & (el < e_mid)
    e2 = el.copy()
    fu = np.where(el <= r_u, 1.0, 1 - _smoothstep((el - r_u) / upper_span))
    fl = np.where(el >= r_l, 1.0, 1 - _smoothstep((r_l - el) / lower_span))
    e2[up] = el[up] + du[up] * fu[up]
    e2[lo] = el[lo] + dl[lo] * fl[lo]
    if closing:
        # Soft floor/ceiling at the closure line (monotone, C1 at delta): the upper lid stays above it and
        # the lower lid below it even where a vertex sits below the interpolated edge of its column.
        def soft(d: np.ndarray, delta: float = 0.004) -> np.ndarray:
            return np.where(d >= delta, d, delta * np.exp((np.minimum(d, delta) - delta) / delta))
        e_lu = e_c * w_lat + e2 * (1 - w_lat)
        e_ll = e_c * w_lo + e2 * (1 - w_lo)
        mu = up & (w_lat > 0.05)
        ml = lo & (w_lo > 0.05)
        e2[mu] = e_lu[mu] + soft(e2[mu] - e_lu[mu])
        e2[ml] = e_ll[ml] - soft(e_ll[ml] - e2[ml])
    span = np.maximum(r_u - r_l, 1e-9)
    t = (el - r_l) / span
    e2[ins] = (r_l + dl + t * ((r_u + du) - (r_l + dl)))[ins]
    # hidden fornix below the lid tip fades like the lining next to it (no extrapolated stretch)
    pocket = ins & (el < r_l)
    e2[pocket] = el[pocket] + dl[pocket] * fl[pocket]
    rho2 = rho.copy()
    if closing:
        frac = 0.5 * (pose["upper_frac"] + pose["lower_frac"])
        rho_c = 0.5 * (rho_fu + rho_fl)
        p0 = rest[reg]
        def near_w(idx):
            d = np.min(np.linalg.norm(p0[:, None, :] - rest[idx][None, :, :], axis=2), axis=1)
            return 1 - _smoothstep(d / edge_blend_m)
        wu = near_w(lids.front_upper) * up * w_lat
        wl = near_w(lids.front_lower) * lo * w_lat
        rho2 = rho2 + frac * (wu * (rho_c - rho_fu) + wl * (rho_c - rho_fl))
    p = fr.from_cyl(x, e2, rho2)
    # collision: lid skin keeps `clearance` over the globe; the cap stays 0.2 mm inside it.
    for _ in range(2):
        sd = signed_distance(p, globe_v, globe_f)
        dvec = p - fr.center
        r = np.linalg.norm(dvec, axis=1)
        dr = np.where(~ins, np.maximum(clearance - sd, 0.0), np.minimum(-0.0002 - sd, 0.0))
        p = fr.center + dvec * ((r + dr) / r)[:, None]
    if closing and pose.get("upper_frac", 0.0) >= 0.999 and zip_m > 0:
        p = _zip_edges(p, reg, lids, up, zip_m)
    out = np.zeros_like(rest)
    out[reg] = p - rest[reg]
    return out


def _zip_edges(p: np.ndarray, reg: np.ndarray, lids: EyeLids, up: np.ndarray, zip_m: float,
               target: float = 0.00005) -> np.ndarray:
    """Full closure: pull every upper front-edge vertex still more than `target` from the posed lower
    front edge onto it (the corner columns the rotation cannot close), and carry upper-lid skin within
    `zip_m` of a moved edge vertex along with a smooth falloff so no spike forms."""
    li = np.searchsorted(reg, lids.front_lower)
    ui = np.searchsorted(reg, lids.front_upper)
    if len(li) < 2 or not len(ui):
        return p
    lo = p[li][np.argsort(lids.frame.to_cyl(p[li])[0])]
    a, b = lo[:-1], lo[1:]
    up_pts = p[ui]
    ab = b - a
    t = np.clip(np.einsum("nmj,mj->nm", up_pts[:, None, :] - a[None], ab) / np.maximum((ab * ab).sum(1), 1e-18), 0, 1)
    q = a[None] + t[..., None] * ab[None]
    dd = np.linalg.norm(q - up_pts[:, None, :], axis=2)
    k = np.argmin(dd, axis=1)
    q = q[np.arange(len(ui)), k]
    gap = dd[np.arange(len(ui)), k]
    mv = np.where((gap > target)[:, None], (q - up_pts) * (1 - target / np.maximum(gap, 1e-12))[:, None], 0.0)
    if not np.any(mv):
        return p
    p = p.copy()
    cand = np.nonzero(up)[0]
    d = np.linalg.norm(p[cand][:, None, :] - up_pts[None, :, :], axis=2)
    j = np.argmin(d, axis=1)
    w = 1 - _smoothstep(d[np.arange(len(cand)), j] / zip_m)
    p[cand] += w[:, None] * mv[j]
    p[ui] = up_pts + mv
    return p


def lid_region_weight(rest: np.ndarray, lids: EyeLids, inner: float = 0.022, outer: float = 0.032) -> np.ndarray:
    """1 near the eye, 0 beyond `outer` metres from the globe centre: where solved lid motion replaces
    the original morph delta."""
    d = np.linalg.norm(rest - lids.frame.center, axis=1)
    return 1 - _smoothstep((d - inner) / (outer - inner))

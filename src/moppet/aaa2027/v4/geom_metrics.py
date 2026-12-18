"""Corrected geometry predicates for Plan V4 (replace the audit-rejected proxies).

- ``strict_crossings``: exact triangle-triangle crossings on a welded mesh, excluding pairs that
  share a welded vertex. A pair counts only if each triangle straddles the other's plane by more
  than ``eps`` on both sides AND an edge of one pierces the interior of the other. Each pair
  carries a local piercing-depth estimate (the smaller straddle of each triangle across the other's
  plane, lower of the two). Signed depth against closed shells (globe) is exact; this one is not.
- ``lid_margins`` / ``lid_closure_gap``: full-margin closure gap from the eye-opening boundary
  loops, never central percentiles.
- ``oral_rigidity``: per connected component of the oral assembly, RMS residual of each control's
  displacement after the best rigid fit. Teeth must move rigidly (or only by bones).
- ``lod_continuity``: which required controls, fibers and oral parts each LOD keeps.
- ``morph_texture_bytes``: bytes the three.js r187 MorphNode requests per mesh (float RGBA
  DataArrayTexture, width capped at 4096), from the GLB alone.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ARKIT_52 = ["eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawRight", "jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight", "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight", "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "noseSneerLeft", "noseSneerRight", "tongueOut"]


# ----------------------------------------------------------------------------------- welding ---
def weld(verts: np.ndarray, faces: np.ndarray, tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Map vertex indices to position-welded ids (UV/normal seams share an id)."""
    key = np.round(verts / tol).astype(np.int64)
    if not len(key):
        return np.zeros(0, dtype=np.int64), faces.copy()
    # same ids as np.unique(key, axis=0, return_inverse=True) (rows in lexicographic order), sort based
    order = np.lexsort(key.T[::-1])
    ks = key[order]
    new = np.concatenate([[True], (ks[1:] != ks[:-1]).any(1)])
    inv = np.empty(len(key), dtype=np.int64)
    inv[order] = np.cumsum(new) - 1
    return inv, inv[faces]


# ------------------------------------------------------------------------- strict crossings ---
def _candidate_pairs(tri: np.ndarray) -> np.ndarray:
    """Every pair of triangles whose axis-aligned bounding boxes overlap (i < j), exactly.

    Uniform grid: each triangle is entered in every cell its box touches, pairs are formed within
    cells, deduplicated, then box-tested. (Evaluator v4 used centroid-sphere queries with a 99th
    percentile radius, which could miss pairs of two large triangles; this set is a strict superset.)"""
    n = len(tri)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)
    lo, hi = tri.min(1), tri.max(1)
    cell = max(float(np.median((hi - lo).max(1))) * 1.5, 1e-9)
    org = lo.min(0)
    c0 = np.floor((lo - org) / cell).astype(np.int64)
    c1 = np.floor((hi - org) / cell).astype(np.int64)
    span = c1 - c0 + 1
    cnt = span.prod(1)
    tid = np.repeat(np.arange(n), cnt)
    k = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    sy, sz = np.repeat(span[:, 1], cnt), np.repeat(span[:, 2], cnt)
    cx = np.repeat(c0[:, 0], cnt) + k // (sy * sz)
    cy = np.repeat(c0[:, 1], cnt) + (k // sz) % sy
    cz = np.repeat(c0[:, 2], cnt) + k % sz
    dims = c1.max(0) + 2
    key = (cx * dims[1] + cy) * dims[2] + cz
    order = np.argsort(key, kind="stable")
    key, tid = key[order], tid[order]
    start = np.concatenate([[0], np.nonzero(key[1:] != key[:-1])[0] + 1])
    end = np.r_[start[1:], len(key)]
    after = np.repeat(end, end - start) - np.arange(len(key)) - 1  # later entries in the same cell
    first = np.repeat(tid, after)
    off = np.arange(int(after.sum())) - np.repeat(np.cumsum(after) - after, after)
    second = tid[np.repeat(np.arange(len(key)), after) + 1 + off]
    pk = np.sort(np.minimum(first, second) * n + np.maximum(first, second))
    pk = pk[np.concatenate([[True], pk[1:] != pk[:-1]])]
    pairs = np.stack([pk // n, pk % n], axis=1)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    keep = np.all((lo[pairs[:, 0]] <= hi[pairs[:, 1]]) & (lo[pairs[:, 1]] <= hi[pairs[:, 0]]), axis=1)
    return pairs[keep]


def _seg_tri_hit(p0: np.ndarray, p1: np.ndarray, t: np.ndarray, eps: float) -> np.ndarray:
    """MÃ¶ller-Trumbore, strict interior hit for segments p0->p1 against triangles t (N,3,3)."""
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    d = p1 - p0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(a) > 1e-18
    f = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
    s = p0 - t[:, 0]
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", d, q)
    tt = f * np.einsum("ij,ij->i", e2, q)
    be = 1e-9  # barycentric tolerance (relative)
    return ok & (u > be) & (v > be) & (u + v < 1 - be) & (tt > be) & (tt < 1 - be)


def _plane_dists(tri_a: np.ndarray, tri_b: np.ndarray) -> np.ndarray:
    n = np.cross(tri_b[:, 1] - tri_b[:, 0], tri_b[:, 2] - tri_b[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    return np.einsum("nkj,nj->nk", tri_a - tri_b[:, None, 0, :], n)  # (N,3)


def strict_crossings(verts: np.ndarray, faces: np.ndarray, face_mask: np.ndarray | None = None,
                     eps: float = 1e-6, chunk: int = 400_000, require: np.ndarray | None = None) -> dict[str, Any]:
    """Exact crossing pairs. Returns pairs as (F_i, F_j) face indices and per-pair depth (m).

    `require` (bool over faces, optional): only pairs with at least one face in it are tested; the
    result is then the subset of crossings involving those faces (e.g. the faces a morph moves)."""
    _, wf = weld(verts, faces)
    fidx = np.nonzero(face_mask)[0] if face_mask is not None else np.arange(len(faces))
    tri = verts[faces[fidx]]
    cand = _candidate_pairs(tri)
    if require is not None and len(cand):
        rq = require[fidx]
        cand = cand[rq[cand[:, 0]] | rq[cand[:, 1]]]
    hits, depths = [], []
    for s in range(0, len(cand), chunk):
        c = cand[s:s + chunk]
        fa, fb = fidx[c[:, 0]], fidx[c[:, 1]]
        wa, wb = wf[fa], wf[fb]
        share = (wa[:, :, None] == wb[:, None, :]).any(axis=(1, 2))
        c, fa, fb = c[~share], fa[~share], fb[~share]
        A, B = tri[c[:, 0]], tri[c[:, 1]]
        dA, dB = _plane_dists(A, B), _plane_dists(B, A)
        strad = ((dA.max(1) > eps) & (dA.min(1) < -eps) & (dB.max(1) > eps) & (dB.min(1) < -eps))
        A, B, dA, dB, fa, fb = A[strad], B[strad], dA[strad], dB[strad], fa[strad], fb[strad]
        hit = np.zeros(len(A), dtype=bool)
        for i, j in ((0, 1), (1, 2), (2, 0)):
            hit |= _seg_tri_hit(A[:, i], A[:, j], B, eps)
            hit |= _seg_tri_hit(B[:, i], B[:, j], A, eps)
        # Local piercing-depth ESTIMATE: the smaller straddle of each triangle across the other's
        # plane, then the lower of the two (a large triangle crossing a small one is not deep).
        depth = np.minimum(np.minimum(dA.max(1), -dA.min(1)), np.minimum(dB.max(1), -dB.min(1)))
        hits.append(np.stack([fa[hit], fb[hit]], axis=1))
        depths.append(depth[hit])
    pairs = np.concatenate(hits) if hits else np.zeros((0, 2), dtype=np.int64)
    dep = np.concatenate(depths) if depths else np.zeros(0)
    order = np.lexsort((pairs[:, 1], pairs[:, 0])) if len(pairs) else np.zeros(0, dtype=np.int64)
    return {"pairs": pairs[order], "depth_m": dep[order], "candidates": len(cand)}


def pair_set(pairs: np.ndarray) -> set[tuple[int, int]]:
    return {(int(min(a, b)), int(max(a, b))) for a, b in pairs}


def summarize_crossings(res: dict[str, Any], verts: np.ndarray, faces: np.ndarray,
                        region_of: Any = None, top: int = 10) -> dict[str, Any]:
    pairs, dep = res["pairs"], res["depth_m"]
    out: dict[str, Any] = {"pairs": len(pairs), "candidates": res["candidates"]}
    if len(pairs):
        out["depth_mm_max"] = round(float(dep.max() * 1000), 4)
        out["depth_mm_p95"] = round(float(np.percentile(dep, 95) * 1000), 4)
        cen = verts[faces[pairs[:, 0]]].mean(axis=1)
        worst = np.argsort(-dep)[:top]
        out["worst"] = [{"faces": [int(pairs[k, 0]), int(pairs[k, 1])], "depth_mm": round(float(dep[k] * 1000), 4),
                         "at_m": [round(float(x), 5) for x in cen[k]],
                         **({"region": region_of(cen[k])} if region_of else {})} for k in worst]
        if region_of:
            regs: dict[str, int] = {}
            for p in cen:
                r = region_of(p)
                regs[r] = regs.get(r, 0) + 1
            out["by_region"] = dict(sorted(regs.items(), key=lambda kv: -kv[1]))
    return out


# --------------------------------------------------------------------------------- lid gaps ---
def boundary_loops(faces_welded: np.ndarray) -> list[np.ndarray]:
    """Ordered boundary loops (welded vertex ids) of a triangle mesh."""
    e = np.concatenate([faces_welded[:, [0, 1]], faces_welded[:, [1, 2]], faces_welded[:, [2, 0]]])
    key = np.sort(e, axis=1)
    uniq, cnt = np.unique(key, axis=0, return_counts=True)
    bset = {tuple(k) for k in uniq[cnt == 1]}
    nxt: dict[int, int] = {}
    for a, b in e:  # keep oriented boundary edges
        if (min(a, b), max(a, b)) in bset:
            nxt[int(a)] = int(b)
    loops, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, v = [], s
        while v not in seen and v in nxt:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        if len(loop) >= 3:
            loops.append(np.array(loop))
    return loops


def _pt_seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distances from points p (N,3) to segments a->b (M,3); returns (N,) min distance."""
    ab = b - a
    t = np.clip(np.einsum("nmj,mj->nm", p[:, None, :] - a[None], ab) / np.maximum((ab * ab).sum(1), 1e-18), 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(p[:, None, :] - proj, axis=2).min(axis=1)


def eye_margin_loops(verts_rest: np.ndarray, faces: np.ndarray, eye_centers: np.ndarray,
                     max_dist: float = 0.03) -> list[dict[str, Any]]:
    """Pick the boundary loop nearest each eye centre and split it into upper/lower at the canthi."""
    wid, wf = weld(verts_rest, faces)
    rep = np.zeros(wid.max() + 1, dtype=np.int64)
    rep[wid] = np.arange(len(wid))
    loops = boundary_loops(wf)
    out = []
    for ec in eye_centers:
        best, bd = None, np.inf
        for lp in loops:
            d = np.linalg.norm(verts_rest[rep[lp]].mean(0) - ec)
            if d < bd and len(lp) >= 8:
                best, bd = lp, d
        if best is None or bd > max_dist:
            out.append({"found": False, "center_dist_m": float(bd)})
            continue
        vi = rep[best]
        P = verts_rest[vi]
        i0, i1 = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))  # canthi = extreme X (left/right)
        n = len(vi)
        arc1 = [(i0 + k) % n for k in range((i1 - i0) % n + 1)]
        arc2 = [(i1 + k) % n for k in range((i0 - i1) % n + 1)]
        z1, z2 = P[arc1, 2].mean(), P[arc2, 2].mean()
        up, lo = (arc1, arc2) if z1 > z2 else (arc2, arc1)
        out.append({"found": True, "center_dist_m": float(bd), "upper": vi[up], "lower": vi[lo],
                    "loop_len": n})
    return out


def eye_aperture_margin(verts_rest: np.ndarray, faces: np.ndarray, globe_v: np.ndarray,
                        globe_f: np.ndarray, radius: float = 0.022) -> dict[str, Any]:
    """Lid margin for skins whose eye opening is not a hole: the ring of outside-the-globe skin
    vertices that share an edge with an inside-the-globe vertex at rest. Splits upper/lower at the
    canthi (extreme X) and orders each arc. Also returns the hidden socket-interior vertex set."""
    c = globe_v.mean(0)
    near = np.nonzero(np.linalg.norm(verts_rest - c, axis=1) < radius)[0]
    sd = np.full(len(verts_rest), np.inf)
    sd[near] = closed_mesh_signed_distance(verts_rest[near], globe_v, globe_f)
    inside = sd < 0
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    cross = inside[e[:, 0]] != inside[e[:, 1]]
    ring = np.unique(np.where(inside[e[cross, 0]], e[cross, 1], e[cross, 0]))
    if len(ring) < 8:
        return {"found": False, "inside_rest": np.nonzero(inside)[0]}
    P = verts_rest[ring] - c
    ang = np.arctan2(P[:, 2], P[:, 0])  # around the front axis (-Y), 0 = +X
    up = ring[ang >= 0][np.argsort(ang[ang >= 0])]
    lo = ring[ang < 0][np.argsort(-ang[ang < 0])]
    return {"found": True, "upper": up, "lower": lo, "inside_rest": np.nonzero(inside)[0],
            "ring": ring, "center": c}


def lid_closure_gap(verts_posed: np.ndarray, margin: dict[str, Any]) -> dict[str, float]:
    """Max over every upper-margin vertex of its distance to the lower-margin polyline. Not a
    percentile: one open spot fails the gate.

    Ring margins (eye_aperture_margin) trim len//12 vertices at each end, where the ring's upper and
    lower halves already meet. Front-edge margins (lid_front_edges) set margin["trim"] = 0: a
    detected opening column is an opening by construction, and its ends can be exactly where a lid
    fails to meet (NI v2's medial canthus is a 7 mm wall), so trimming would hide the defect."""
    upi = margin["upper"]
    k = margin.get("trim", max(1, len(upi) // 12))
    up = verts_posed[upi[k:len(upi) - k]]
    lo = verts_posed[margin["lower"]]
    d = _pt_seg_dist(up, lo[:-1], lo[1:])
    return {"max_mm": float(d.max() * 1000), "median_mm": float(np.median(d) * 1000), "n_upper": len(up)}


def lid_front_edges(verts_rest: np.ndarray, faces: np.ndarray, globe_v: np.ndarray, globe_f: np.ndarray,
                    column_m: float = 0.0008, radius: float = 0.034) -> dict[str, Any]:
    """Visible lid edges: for overhanging lids the inside/outside ring (eye_aperture_margin) is the
    posterior margin, several millimetres behind and above the edge that bounds the visible opening.

    Eye frame: centre = sphere fitted to the globe shell more than 45 deg off forward (-Y); columns
    of constant lateral X, elevation e = atan2(Z, -Y) about the centre. In each column the skin
    vertices outside the globe, within the elevation band spanned by the ring, are sorted by e. The
    opening midline is the median over columns of the midpoint of each column's largest elevation
    gap; in each column the gap containing that midline is the opening, and its ends are the lid
    edges. Returns a margin dict for lid_closure_gap (edges ordered by X)."""
    ring_m = eye_aperture_margin(verts_rest, faces, globe_v, globe_f, radius=0.022)
    if not ring_m.get("found"):
        return {"found": False}
    c, _ = fit_sphere(globe_v[((globe_v - globe_v.mean(0)) @ np.array([0.0, -1.0, 0.0]))
                              < np.cos(np.radians(45)) * np.linalg.norm(globe_v - globe_v.mean(0), axis=1)])
    d = verts_rest - c
    near = np.nonzero((np.linalg.norm(d, axis=1) < radius) & (-d[:, 1] > -0.004))[0]
    inside = np.zeros(len(verts_rest), bool)
    inside[ring_m["inside_rest"]] = True
    out_v = near[~inside[near]]
    x = d[out_v, 0]
    el = np.arctan2(d[out_v, 2], -d[out_v, 1])
    rx = d[ring_m["ring"], 0]
    rel = np.arctan2(d[ring_m["ring"], 2], -d[ring_m["ring"], 1])
    edges = np.arange(rx.min(), rx.max() + column_m, column_m)
    cols = []
    for a, b in itertools.pairwise(edges):
        rm = (rx >= a) & (rx < b)
        m = (x >= a) & (x < b)
        if rm.sum() < 2 or m.sum() < 3:
            continue
        idx = np.nonzero((el >= rel[rm].min() - 0.05) & (el <= rel[rm].max() + 0.05) & m)[0]
        if len(idx) >= 2:
            cols.append(idx[np.argsort(el[idx])])
    if not cols:
        return {"found": False}
    # pass 1: the largest gap per column gives a robust opening midline (median over columns);
    # pass 2: in each column the opening is the gap that contains that midline.
    mids = []
    for o in cols:
        k = int(np.argmax(np.diff(el[o])))
        mids.append(0.5 * (el[o[k]] + el[o[k + 1]]))
    e_mid = float(np.median(mids))
    upper, lower, up_e, lo_e = [], [], [], []
    for o in cols:
        k = np.searchsorted(el[o], e_mid)
        if 0 < k < len(o):
            lower.append(out_v[o[k - 1]])
            upper.append(out_v[o[k]])
            lo_e.append(el[o[k - 1]])
            up_e.append(el[o[k]])
    if len(upper) < 4:
        return {"found": False}
    up_a = np.array(upper)
    lo_a = np.array(lower)
    ou = np.argsort(verts_rest[up_a, 0], kind="stable")
    ol = np.argsort(verts_rest[lo_a, 0], kind="stable")
    return {"found": True, "trim": 0, "upper": up_a[ou], "lower": lo_a[ol], "center": c,
            "inside_rest": ring_m["inside_rest"], "ring": ring_m["ring"],
            "rest_opening_deg_median": float(np.degrees(np.median(np.array(up_e) - np.array(lo_e)))),
            "opening_midline_deg": float(np.degrees(e_mid))}


# ----------------------------------------------------------------------------- eye contact ---
def closed_mesh_signed_distance(points: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Signed distance (negative inside) to a closed triangle mesh, by nearest-vertex normal sign.

    Adequate for convex closed shells such as an eyeball; distance to the nearest surface sample
    is refined by projecting on the nearest triangle plane."""
    vn = np.zeros_like(verts)
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-18)
    tree = cKDTree(verts)
    _, i = tree.query(points)
    sgn = np.sign(np.einsum("ij,ij->i", points - verts[i], vn[i]))
    return sgn * np.abs(np.einsum("ij,ij->i", points - verts[i], vn[i]))


# ---------------------------------------------------------------------------- oral rigidity ---
def components(faces: np.ndarray, n_verts: int) -> np.ndarray:
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    m = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n_verts, n_verts))
    return connected_components(m, directed=False)[1]


def rigid_residual(P: np.ndarray, Q: np.ndarray) -> float:
    """RMS residual (m) of Q after the best rigid (Kabsch) fit of P onto Q."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return float(np.sqrt(((((P - pc) @ R.T) + qc - Q) ** 2).sum(1).mean()))


def oral_rigidity(verts: np.ndarray, faces: np.ndarray, targets: dict[str, np.ndarray],
                  min_comp_verts: int = 30) -> dict[str, Any]:
    """Weld, split into connected components and test each control for non-rigid motion per component."""
    wid, wf = weld(verts, faces)
    comp_w = components(wf, int(wid.max()) + 1)
    comp = comp_w[wid]
    ids, sizes = np.unique(comp, return_counts=True)
    rows = []
    for cid, sz in zip(ids, sizes):
        if sz < min_comp_verts:
            continue
        sel = comp == cid
        P = verts[sel]
        worst, worst_name = 0.0, None
        moved = 0
        for name, dlt in targets.items():
            D = dlt[sel]
            if np.abs(D).max() < 1e-7:
                continue
            moved += 1
            r = rigid_residual(P, P + D)
            if r > worst:
                worst, worst_name = r, name
        rows.append({"component": int(cid), "verts": int(sz), "tris": int(np.isin(faces, np.nonzero(sel)[0]).all(1).sum()),
                     "controls_moving": moved, "worst_nonrigid_rms_mm": round(worst * 1000, 4),
                     "worst_control": worst_name})
    rows.sort(key=lambda r: -r["verts"])
    return {"components": rows, "n_components": len(rows)}


# ----------------------------------------------------------------------------- LOD + memory ---
FIBER_KEYS = ("facial_hair", "beard", "stubble", "mustache")
ORAL_KEYS = ("mouth", "teeth", "tongue", "gum", "oral")


def lod_continuity(lods: list[dict[str, Any]]) -> dict[str, Any]:
    """`lods`: per LOD {"lod": k, "meshes": {name: {"targets": [...], "extras": {...}}}}."""
    rows = []
    for L in lods:
        skin = [m for n, m in L["meshes"].items() if "body" in n or "skin" in n]
        ctrl = set().union(*(set(m["targets"]) | set(m.get("extras", {}).get("moppet_bone_controls", [])) for m in skin)) if skin else set()
        missing = [c for c in ARKIT_52 if c not in ctrl]
        fibers = [n for n in L["meshes"] if any(k in n for k in FIBER_KEYS)]
        fiber_fallback = any(m.get("extras", {}).get("moppet_fiber_coverage_bake") for m in L["meshes"].values())
        oral = [n for n in L["meshes"] if any(k in n for k in ORAL_KEYS)]
        oral_fallback = any(m.get("extras", {}).get("moppet_distant_mouth") for m in L["meshes"].values())
        rows.append({"lod": L["lod"], "skin_controls": len(ctrl), "arkit_missing": len(missing),
                     "fibers": fibers, "fiber_fallback": fiber_fallback, "oral": oral, "oral_fallback": oral_fallback})
    return {
        "rows": rows,
        "facial_controls_retained": all(r["arkit_missing"] == 0 for r in rows),
        "facial_fiber_continuity": all(r["fibers"] or r["fiber_fallback"] for r in rows),
        "oral_present": all(r["oral"] or r["oral_fallback"] for r in rows),
    }


def morph_texture_bytes(n_verts: int, n_targets: int, has_pos: bool, has_nrm: bool, has_col: bool,
                        max_tex: int = 4096) -> int:
    """three.js r187 MorphNode (three.tsl.js getEntry): Float32 RGBA DataArrayTexture of
    width*height*targets texels. vertexDataCount is 1/2/3 by the highest present attribute
    (position < normal < color), as in the source, not a sum."""
    if n_targets == 0:
        return 0
    per_vertex = 3 if has_col else (2 if has_nrm else (1 if has_pos else 0))
    width, height = n_verts * per_vertex, 1
    if width > max_tex:
        height = -(-width // max_tex)
        width = max_tex
    return width * height * n_targets * 4 * 4


# --- skin albedo continuity (A00 control for seams and bands; A08 criterion) -------------------------

def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB in [0, 1] -> CIE L*a*b* (D65)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def sample_texture(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear sample of an HxWxC float image at glTF UVs (origin top-left, wrap)."""
    h, w = img.shape[:2]
    x = (uv[:, 0] % 1.0) * w - 0.5
    y = (uv[:, 1] % 1.0) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    def px(yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
        return img[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]
    return (px(y0, x0) * (1 - fx) * (1 - fy) + px(y0, x0 + 1) * fx * (1 - fy)
            + px(y0 + 1, x0) * (1 - fx) * fy + px(y0 + 1, x0 + 1) * fx * fy)


def albedo_continuity(verts: np.ndarray, uv: np.ndarray, albedo: np.ndarray, region: np.ndarray | None = None,
                      radius: float = 0.020, stride: int = 1) -> dict[str, Any]:
    """Two albedo discontinuity measures in CIE76 Delta E, on the surface rather than in UV space.

    seam: corners that share a 3D position but carry different UVs (a UV seam) are sampled on both
          sides; a correct bake gives the same colour. Reported over all seam groups in `region`.
    band: per welded vertex, Delta E to the median colour of welded vertices within `radius` (metres);
          a painted band or a hard blend line stands out against its neighbourhood, gradual
          pigmentation does not. Natural features (lips, brows, eyes) also stand out, so the caller
          restricts `region` to plain skin.
    `albedo` is an HxWx3 sRGB float image; `region` a bool mask over input vertices.
    """
    lab = srgb_to_lab(sample_texture(albedo, uv))
    key = np.round(verts * 1e5).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=n)
    reg_w = np.ones(n, bool) if region is None else np.bincount(inv, weights=region.astype(float), minlength=n) > 0
    order = np.argsort(inv, kind="stable")
    groups = np.split(order, np.cumsum(cnt)[:-1])
    seam = np.array([np.linalg.norm(lab[g][:, None] - lab[g][None], axis=2).max()
                     for gi, g in enumerate(groups) if len(g) > 1 and reg_w[gi]
                     and np.ptp(uv[g], axis=0).max() > 1e-6])
    lab_w = np.zeros((n, 3))
    np.add.at(lab_w, inv, lab)
    lab_w /= cnt[:, None]
    pos_w = np.zeros((n, 3))
    np.add.at(pos_w, inv, verts)
    pos_w /= cnt[:, None]
    sel = np.nonzero(reg_w)[0][::stride]
    tree = cKDTree(pos_w)
    band = np.array([np.linalg.norm(lab_w[i] - np.median(lab_w[nb], 0))
                     for i, nb in zip(sel, tree.query_ball_point(pos_w[sel], radius), strict=True)])

    def stats(a: np.ndarray) -> dict[str, float]:
        if len(a) == 0:
            return {"n": 0, "p50": 0.0, "p99": 0.0, "max": 0.0}
        p50, p99, mx = np.percentile(a, [50, 99, 100])
        return {"n": len(a), "p50": round(float(p50), 3), "p99": round(float(p99), 3), "max": round(float(mx), 3)}

    worst = pos_w[sel][int(np.argmax(band))].tolist() if len(band) else None
    return {"seam_de": stats(seam), "band_de": stats(band), "band_worst_position": worst,
            "radius_m": radius, "stride": stride}


# --- eye assembly well-formedness (A00 control for malformed iris; A04 criterion) ---------------------

def fit_sphere(p: np.ndarray) -> tuple[np.ndarray, float]:
    a = np.c_[2 * p, np.ones(len(p))]
    x, *_ = np.linalg.lstsq(a, (p ** 2).sum(1), rcond=None)
    c = x[:3]
    return c, float(np.sqrt(x[3] + c @ c))


def surface_samples(v: np.ndarray, f: np.ndarray, uv: np.ndarray, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted random points on a triangle mesh, with interpolated UVs."""
    rng = np.random.default_rng(seed)
    a = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    fi = rng.choice(len(f), n, p=a / a.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    return np.einsum("ij,ijk->ik", w, v[f[fi]]), np.einsum("ij,ijk->ik", w, uv[f[fi]])


def eye_assembly(globe_v: np.ndarray, globe_f: np.ndarray, iris_v: np.ndarray, iris_f: np.ndarray,
                 iris_uv: np.ndarray, iris_tex: np.ndarray, forward: np.ndarray, n_samples: int = 200_000,
                 sectors: int = 24) -> dict[str, Any]:
    """Geometric well-formedness of one eye: outer shell (cornea+sclera) and the textured iris/sclera shell.

    - pupil: dense area-weighted samples of the iris texture on the iris surface. The rim in each of
      `sectors` sectors is the strongest dark-to-light radial step (0.3-4.5 mm); the axis starts at
      the darkest samples and is re-centred on the circle fitted to the rim.
    - pupil axis: from the sclera sphere centre through the pupil centroid; angle to rest forward.
    - pupil circularity: coefficient of variation of the rim radius over `sectors` angular sectors.
    - iris enclosure: max signed distance of iris vertices outside the outer shell (mm).
    - corneal protrusion: apex distance along the pupil axis minus the sclera sphere radius (mm),
      sphere fitted to shell vertices more than 45 deg off the pupil axis.
    - orientation: both shells enclose positive volume (outward winding).
    """
    out: dict[str, Any] = {}
    pts, puv = surface_samples(iris_v, iris_f, iris_uv, n_samples)
    lum = sample_texture(iris_tex, puv).mean(1)
    c0 = globe_v.mean(0)

    def dirs(p: np.ndarray, c: np.ndarray) -> np.ndarray:
        d = p - c
        return d / np.linalg.norm(d, axis=1)[:, None]

    dark_q = lum <= np.quantile(lum, 0.003)
    axis = dirs(pts[dark_q], c0).mean(0)
    axis /= np.linalg.norm(axis)
    r_s = float(np.median(np.linalg.norm(globe_v - c0, axis=1)))
    for _ in range(2):
        off = np.degrees(np.arccos(np.clip(dirs(globe_v, c0) @ axis, -1, 1)))
        c0, r_s = fit_sphere(globe_v[off > 45])
        axis = dirs(pts[dark_q], c0).mean(0)
        axis /= np.linalg.norm(axis)
    # Dense second pass on the faces inside a 30 deg cone round the axis (about 2,500 samples/mm^2).
    fc = iris_v[iris_f].mean(1) - c0
    near = np.degrees(np.arccos(np.clip(fc @ axis / np.linalg.norm(fc, axis=1), -1, 1))) < 30
    if near.any():
        pts, puv = surface_samples(iris_v, iris_f[near], iris_uv, n_samples, seed=1)
        lum = sample_texture(iris_tex, puv).mean(1)
    edges = np.linspace(-np.pi, np.pi, sectors + 1)
    bins = np.arange(0.0, 0.006, 0.0001)
    rim: list[float] = []
    for _ in range(4):  # rim = first outward crossing per sector; re-centre the axis on the rim circle
        u = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        w = np.cross(axis, u)
        d = pts - c0
        front = (d @ axis) > 0
        q = d - np.outer(d @ axis, axis)
        qx, qy = q @ u, q @ w
        ang = np.arctan2(qy, qx)
        rad = np.hypot(qx, qy)
        rim, rim_xy = [], []
        for a0, a1 in itertools.pairwise(edges):
            m = front & (ang >= a0) & (ang < a1) & (rad < bins[-1])
            if m.sum() < 20:
                continue
            k = np.digitize(rad[m], bins) - 1
            med = np.array([np.median(lum[m][k == i]) if (k == i).any() else np.nan for i in range(len(bins) - 1)])
            ok = ~np.isnan(med)
            if ok.sum() < 10:
                continue
            med = np.log(np.interp(np.arange(len(med)), np.nonzero(ok)[0], med[ok]) + 0.01)  # ratio, not difference
            sm = np.convolve(med, np.ones(3) / 3, mode="same")
            # Pupil edge = strongest dark-to-light log-luminance step between 0.3 and 4.5 mm: independent of iris colour,
            # so dark irises and darker limbal rings or crypts further out do not move it.
            lo, hi = 3, 45
            step = sm[lo + 2:hi + 2] - sm[lo:hi]
            rr, aa = bins[lo + 1 + int(np.argmax(step))], 0.5 * (a0 + a1)
            rim.append(rr)
            rim_xy.append((rr * np.cos(aa), rr * np.sin(aa)))
        if len(rim_xy) < 3:
            break
        xy = np.array(rim_xy)
        sol, *_ = np.linalg.lstsq(np.c_[2 * xy, np.ones(len(xy))], (xy ** 2).sum(1), rcond=None)
        if np.hypot(sol[0], sol[1]) < 1e-5:
            break
        h = float(np.median((pts[front & (rad < 0.001)] - c0) @ axis))
        axis = axis * h + u * sol[0] + w * sol[1]
        axis /= np.linalg.norm(axis)
    fwd = forward / np.linalg.norm(forward)
    out["pupil_axis_deg"] = round(float(np.degrees(np.arccos(np.clip(axis @ fwd, -1, 1)))), 3)
    out["pupil_sectors"] = len(rim)
    out["pupil_rim_cv"] = round(float(np.std(rim) / np.mean(rim)), 4) if len(rim) == sectors and np.mean(rim) > 0 else None
    out["pupil_radius_mm"] = round(float(np.mean(rim)) * 1000, 3) if rim else None
    sd = closed_mesh_signed_distance(iris_v, globe_v, globe_f)
    out["iris_outside_shell_mm"] = round(float(max(sd.max(), 0.0)) * 1000, 4)
    along = (globe_v - c0) @ axis
    in_cone = np.degrees(np.arccos(np.clip(along / np.linalg.norm(globe_v - c0, axis=1), -1, 1))) < 15
    out["sclera_radius_mm"] = round(r_s * 1000, 3)
    out["cornea_protrusion_mm"] = round(float(along[in_cone].max() - r_s) * 1000, 3) if in_cone.any() else None

    def vol(v: np.ndarray, f: np.ndarray) -> float:
        a, b, cc = v[f[:, 0]] - c0, v[f[:, 1]] - c0, v[f[:, 2]] - c0
        return float(np.einsum("ij,ij->i", a, np.cross(b, cc)).sum() / 6)

    out["shell_volume_positive"] = vol(globe_v, globe_f) > 0
    out["iris_volume_positive"] = vol(iris_v, iris_f) > 0
    out["center"] = c0.tolist()
    return out


EYE_TOLERANCES = {"pupil_axis_deg_max": 12.0, "pupil_rim_cv_max": 0.15, "iris_outside_shell_mm_max": 0.05,
                  "cornea_protrusion_mm_min": 0.0, "lr_pupil_radius_ratio_max": 1.10}


def eye_pair_well_formed(left: dict[str, Any] | None, right: dict[str, Any] | None,
                         tol: dict[str, float] = EYE_TOLERANCES) -> dict[str, Any]:
    """Boolean verdict with the reason for each failed condition. Tolerances are gross-malformation
    bounds (proposed), not optical quality targets; optics are A10."""
    fails: list[str] = []
    for side, e in (("left", left), ("right", right)):
        if e is None:
            fails.append(f"{side}: eye parts missing")
            continue
        if e["pupil_axis_deg"] > tol["pupil_axis_deg_max"]:
            fails.append(f"{side}: pupil axis {e['pupil_axis_deg']} deg off forward")
        if e["pupil_rim_cv"] is None or e["pupil_rim_cv"] > tol["pupil_rim_cv_max"]:
            fails.append(f"{side}: pupil rim not circular (cv {e['pupil_rim_cv']})")
        if e["iris_outside_shell_mm"] > tol["iris_outside_shell_mm_max"]:
            fails.append(f"{side}: iris {e['iris_outside_shell_mm']} mm outside the corneal shell")
        if e["cornea_protrusion_mm"] is None or e["cornea_protrusion_mm"] < tol["cornea_protrusion_mm_min"]:
            fails.append(f"{side}: no corneal protrusion ({e['cornea_protrusion_mm']} mm)")
        if not (e["shell_volume_positive"] and e["iris_volume_positive"]):
            fails.append(f"{side}: inverted winding")
    if left and right and left.get("pupil_radius_mm") and right.get("pupil_radius_mm"):
        ratio = max(left["pupil_radius_mm"], right["pupil_radius_mm"]) / min(left["pupil_radius_mm"], right["pupil_radius_mm"])
        if ratio > tol["lr_pupil_radius_ratio_max"]:
            fails.append(f"left/right pupil radius ratio {ratio:.3f}")
    return {"well_formed": not fails, "failures": fails, "tolerances": tol}

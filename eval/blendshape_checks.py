"""Independent blendshape + range-of-motion (ROM) checks for a fitted character.

Public API
----------
    check_blendshapes(npz_path, glb_path=None, *, landmark_map_path=None, blend_path=None,
                      run_rom=True, weights=(1.0, 0.5)) -> dict

Brief requirements covered: 'Skeleton, skin weights, and at least the 52 ARKit face blendshapes' and
'run every blendshape and a range-of-motion pose set. Lips, eyelids, and joints must not interpenetrate.'

Self-contained: no imports from src/ or other eval modules (numpy + scipy; Blender only for the ROM part).

(a) ARKit coverage      -- canonical 52 names in ARKIT_52; ``map_morph_name`` documents the name mapping
                           (exact, then case/separator-insensitive, then MPFB/Makehuman style aliases such as
                           ``eye-blink-left`` / ``eyeBlink_L`` / ``Mouth-Smile-L``).  Extra morphs (e.g. the 15
                           ``viseme_*``) are listed but do not count.  A morph that maps but moves < 0.05 mm
                           at weight 1.0 is reported as ``degenerate`` and does NOT count as present-and-working.
                           Side check: ARKit Left = subject's left = +X in this workflow (front -Y, left +X).
(b) Per-morph checks    -- for each morph at each weight: finite, max displacement (mm), and in the lip region
                           and each eyelid region: new inverted triangles (normal flips vs neutral, dot < 0),
                           new self-intersecting triangle pairs (exact segment-triangle tests, pairs sharing a
                           vertex excluded, "new" = not already present in the neutral mesh), and signed
                           penetration between the upper and lower lip sets and the upper and lower eyelid sets
                           (exact point-to-triangle closest point; sign from the nearest triangle's face normal,
                           negative = the vertex is behind the opposing surface).  Triangles that touch the
                           query vertex's 1-ring are skipped so a shared seam does not read as contact.
                           The lip/eyelid regions come from the MediaPipe 478 landmark map (face_idx + bary ->
                           dominant-bary vertex); sets are the landmark vertices plus a 1-ring, split upper/lower
                           by graph distance to the upper/lower landmark class.
(c) ROM poses           -- headless Blender (blender/rom_pose_eval.py) poses the armature, evaluates the body
                           mesh, and this module checks each pose for self-intersections (new vs rest) and
                           folded-over triangles.  The pose table is ``rom_pose_table()``.
Skin weights            -- every vertex's weights over armature bones sum to 1 (+-1e-3), at most 4 influences.

Everything is reported honestly: no thresholds are loosened; ``ok`` flags are conservative booleans plus the raw
numbers.  Penetration tolerance: a signed distance below -PEN_TOL_MM that is also worse than neutral by that
amount counts as a penetration.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BLENDER_EXE_DEFAULT = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")

# ----------------------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------------------
ARKIT_52 = [
    "eyeBlinkLeft", "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft", "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight", "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
    "eyeSquintRight", "eyeWideRight",
    "jawForward", "jawLeft", "jawRight", "jawOpen",
    "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthPressLeft", "mouthPressRight", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "noseSneerLeft", "noseSneerRight",
    "tongueOut",
]
assert len(ARKIT_52) == 52 and len(set(ARKIT_52)) == 52

# MediaPipe FaceMesh landmark indices (standard topology).  Corner landmarks (shared by upper/lower) are omitted.
LIP_UPPER = [185, 40, 39, 37, 0, 267, 269, 270, 409,            # outer upper
             191, 80, 81, 82, 13, 312, 311, 310, 415]            # inner upper
LIP_LOWER = [146, 91, 181, 84, 17, 314, 405, 321, 375,           # outer lower
             95, 88, 178, 87, 14, 317, 402, 318, 324]            # inner lower
LIP_INNER_UPPER = [191, 80, 81, 82, 13, 312, 311, 310, 415]
LIP_INNER_LOWER = [95, 88, 178, 87, 14, 317, 402, 318, 324]
LIP_CORNERS = [61, 291, 78, 308]
CONTACT_MM = 4.0
STRETCH_EDGE_MM = 10.0      # an edge longer than this AND stretched > STRETCH_RATIO x = torn/stretched seam
STRETCH_RATIO = 8.0
EYE_R_UPPER = [246, 161, 160, 159, 158, 157, 173]   # subject's right eye (image left, -X)
EYE_R_LOWER = [7, 163, 144, 145, 153, 154, 155]
EYE_L_UPPER = [466, 388, 387, 386, 385, 384, 398]   # subject's left eye (+X)
EYE_L_LOWER = [249, 390, 373, 374, 380, 381, 382]
# inner lip pairs (upper, lower) used for the vertical ordering / lip-gap measure
LIP_INNER_PAIRS = [(81, 178), (82, 87), (13, 14), (312, 317), (311, 402)]
EYE_PAIRS = {"left": [(386, 374), (385, 380), (387, 373)], "right": [(159, 145), (160, 144), (158, 153)]}

MM = 1000.0
PEN_TOL_MM = 0.05
DEGENERATE_MM = 0.05
SIDE_TOL = 0.0


# ----------------------------------------------------------------------------------------------------------
# (a) ARKit name mapping
# ----------------------------------------------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


_ARKIT_BY_NORM = {_norm(n): n for n in ARKIT_52}
# MPFB / Makehuman / FACS-style stems -> ARKit stem (no side).  Documented best-effort aliases.
_STEM_ALIASES = {
    "eyeblink": "eyeBlink", "eyesclosed": "eyeBlink", "eyeclose": "eyeBlink", "eyelidclose": "eyeBlink",
    "eyelook": None, "eyewide": "eyeWide", "eyeswide": "eyeWide", "eyesquint": "eyeSquint",
    "browdown": "browDown", "browlower": "browDown", "browinnerup": "browInnerUp",
    "browouterup": "browOuterUp", "browraise": "browOuterUp",
    "jawopen": "jawOpen", "mouthopen": "jawOpen", "jawforward": "jawForward", "jawthrust": "jawForward",
    "jawleft": "jawLeft", "jawright": "jawRight",
    "mouthsmile": "mouthSmile", "mouthfrown": "mouthFrown", "mouthdimple": "mouthDimple",
    "mouthstretch": "mouthStretch", "mouthpress": "mouthPress", "mouthlowerdown": "mouthLowerDown",
    "mouthupperup": "mouthUpperUp", "mouthfunnel": "mouthFunnel", "mouthpucker": "mouthPucker",
    "mouthclose": "mouthClose", "mouthrolllower": "mouthRollLower", "mouthrollupper": "mouthRollUpper",
    "mouthshruglower": "mouthShrugLower", "mouthshrugupper": "mouthShrugUpper",
    "cheekpuff": "cheekPuff", "cheeksquint": "cheekSquint", "nosesneer": "noseSneer",
    "noseflare": "noseSneer", "tongueout": "tongueOut", "tonguestickout": "tongueOut",
    "mouthleft": "mouthLeft", "mouthright": "mouthRight",
}
_SIDES = {"left": "Left", "l": "Left", "lt": "Left", "right": "Right", "r": "Right", "rt": "Right"}


def map_morph_name(name: str) -> str | None:
    """Map an arbitrary morph name to one of the 52 ARKit names, or None.

    Rules, in order: (1) exact match; (2) case/separator-insensitive match ('mouth_smile_left',
    'MouthSmileLeft'); (3) MPFB/Makehuman style stem + side suffix/prefix (``Eye-blink-L``, ``eyeBlink.r``,
    ``l-eye-blink``) via the stem alias table.  Names with an unresolved eyeLook direction are not guessed.
    """
    if name in ARKIT_52:
        return name
    n = _norm(name)
    if n in _ARKIT_BY_NORM:
        return _ARKIT_BY_NORM[n]
    toks = [t for t in re.split(r"[^A-Za-z0-9]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)) if t]
    side = None
    rest = []
    for t in toks:
        if t.lower() in _SIDES and side is None:
            side = _SIDES[t.lower()]
        else:
            rest.append(t)
    stem = _norm("".join(rest))
    arkit = _STEM_ALIASES.get(stem)
    if arkit is None:
        return None
    cand = arkit + (side or "")
    return cand if cand in ARKIT_52 else None


def arkit_coverage(morph_names) -> dict:
    names = [str(n) for n in morph_names]
    mapping = {}
    for n in names:
        m = map_morph_name(n)
        if m is not None and m not in mapping.values():
            mapping[n] = m
    present = [a for a in ARKIT_52 if a in mapping.values()]
    missing = [a for a in ARKIT_52 if a not in present]
    extra = [n for n in names if n not in mapping]
    return {"n_morphs": len(names), "mapping": mapping, "present": present, "missing": missing,
            "extra_morphs": extra, "n_present": len(present), "all_52_present": not missing}


# ----------------------------------------------------------------------------------------------------------
# Geometry kernels
# ----------------------------------------------------------------------------------------------------------
def tri_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n


def closest_point_on_triangles(p, a, b, c):
    """Exact closest point (Ericson, Real-Time Collision Detection 5.1.5), vectorised. All (n,3)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    out = np.empty_like(p)
    done = np.zeros(len(p), bool)

    def put(mask, val):
        m = mask & ~done
        out[m] = val[m]
        done[m] = True

    put((d1 <= 0) & (d2 <= 0), a)
    put((d3 >= 0) & (d4 <= d3), b)
    with np.errstate(divide="ignore", invalid="ignore"):
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + (d1 / (d1 - d3))[:, None] * ab)
    put((d6 >= 0) & (d5 <= d6), c)
    with np.errstate(divide="ignore", invalid="ignore"):
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + (d2 / (d2 - d6))[:, None] * ac)
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0),
            b + (((d4 - d3) / ((d4 - d3) + (d5 - d6)))[:, None]) * (c - b))
        denom = 1.0 / (va + vb + vc)
        v = vb * denom
        w = vc * denom
    put(np.ones(len(p), bool), a + v[:, None] * ab + w[:, None] * ac)
    return out


def _vertex_adjacency(F, nv):
    i = np.concatenate([F[:, 0], F[:, 1], F[:, 2], F[:, 1], F[:, 2], F[:, 0]])
    j = np.concatenate([F[:, 1], F[:, 2], F[:, 0], F[:, 0], F[:, 1], F[:, 2]])
    A = sparse.coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(nv, nv)).tocsr()
    A.data[:] = 1
    return A


def _grow(A, idx, rings):
    m = np.zeros(A.shape[0], bool)
    m[idx] = True
    for _ in range(rings):
        m = m | (A @ m.astype(np.float32) > 0)
    return np.where(m)[0]


def vertex_normals(V, F):
    """Angle-weighted vertex normals (unit)."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(B - A, C - A)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    vn = np.zeros_like(V)
    for k, (p, q, r) in enumerate(((A, B, C), (B, C, A), (C, A, B))):
        e1, e2 = q - p, r - p
        cosang = (e1 * e2).sum(1) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-30)
        ang = np.arccos(np.clip(cosang, -1, 1))
        np.add.at(vn, F[:, k], fn * ang[:, None])
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)


def _bary(p, a, b, c):
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - v - w, v, w], 1)


def signed_penetration(P, Vtri, Ftri, skip=None, k=16, vn=None, contact_m=None):
    """Signed distance (m) of points P to the triangle soup (Vtri, Ftri).

    For each point: the k nearest triangles by centroid are tested exactly (closest point on the triangle);
    the closest unskipped one wins.  Sign = sign((p - q) . n) where n is the face normal when q is interior
    to the triangle, and the barycentric blend of angle-weighted vertex normals (``vn``, pseudonormal) when q
    lies on an edge or vertex.  ``skip(pi, tris)`` returns a mask of triangles to ignore (shared-seam
    exclusion).  If ``contact_m`` is given, points whose closest distance exceeds it return inf (no contact).
    Returns (signed (n,), tri_index (n,)).
    """
    if len(P) == 0 or len(Ftri) == 0:
        return np.full(len(P), np.inf), np.full(len(P), -1)
    T = Vtri[Ftri]
    cent = T.mean(1)
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)
    kk = min(k, len(Ftri))
    _, cand = cKDTree(cent).query(P, k=kk)
    cand = cand.reshape(len(P), kk)
    pi = np.repeat(np.arange(len(P)), kk)
    ci = cand.reshape(-1)
    valid = np.ones(len(pi), bool) if skip is None else ~skip(pi, ci)
    a, b, c = T[ci, 0], T[ci, 1], T[ci, 2]
    q = closest_point_on_triangles(P[pi], a, b, c)
    d = P[pi] - q
    dist = np.linalg.norm(d, axis=1)
    n = N[ci]
    if vn is not None:
        bc = _bary(q, a, b, c)
        feat = bc.min(1) < 1e-7
        if feat.any():
            Fv = Ftri[ci[feat]]
            nb = (bc[feat][:, :, None] * vn[Fv]).sum(1)
            nn = np.linalg.norm(nb, axis=1, keepdims=True)
            n[feat] = np.where(nn > 1e-9, nb / np.maximum(nn, 1e-30), n[feat])
    sgn = np.sign((d * n).sum(1))
    sgn[sgn == 0] = 1.0
    sd = np.where(valid, dist * sgn, np.inf).reshape(len(P), kk)
    ad = np.abs(sd)
    j = ad.argmin(1)
    rows = np.arange(len(P))
    best = sd[rows, j]
    arg = cand[rows, j]
    arg = np.where(np.isfinite(best), arg, -1)
    if contact_m is not None:
        far = np.abs(best) > contact_m
        best = np.where(far, np.inf, best)
    return best, arg


def _seg_tri_hits(p, q, t0, t1, t2, eps=1e-12):
    """Segment pq vs triangle (Moller-Trumbore, open interval); returns bool (n,). Coplanar -> False."""
    d = q - p
    e1, e2 = t1 - t0, t2 - t0
    h = np.cross(d, e2)
    a = (e1 * h).sum(1)
    scale = np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) * np.linalg.norm(d, axis=1), 1e-30)
    good = np.abs(a) > 1e-9 * scale
    with np.errstate(divide="ignore", invalid="ignore"):
        f = 1.0 / a
        s = p - t0
        u = f * (s * h).sum(1)
        qv = np.cross(s, e1)
        v = f * (d * qv).sum(1)
        t = f * (e2 * qv).sum(1)
        return good & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def _broad_pairs(cent, rad):
    """Candidate pairs (i<j) with |c_i - c_j| <= r_i + r_j, using size classes (factor-2 radius bins) so a few
    long triangles do not blow up the candidate count."""
    cls = np.floor(np.log2(np.maximum(rad, 1e-9))).astype(int)
    groups = {c: np.where(cls == c)[0] for c in np.unique(cls)}
    trees = {c: cKDTree(cent[ix]) for c, ix in groups.items()}
    rmax = {c: rad[ix].max() for c, ix in groups.items()}
    I, J = [], []
    keys = sorted(groups)
    for ai, a in enumerate(keys):
        for b in keys[ai:]:
            r = rmax[a] + rmax[b]
            if a == b:
                pr = trees[a].query_pairs(r, output_type="ndarray")
                ii, jj = groups[a][pr[:, 0]], groups[a][pr[:, 1]]
            else:
                sm = trees[a].sparse_distance_matrix(trees[b], r, output_type="ndarray")
                ii, jj = groups[a][sm["i"]], groups[b][sm["j"]]
            if len(ii) == 0:
                continue
            keep = np.linalg.norm(cent[ii] - cent[jj], axis=1) <= rad[ii] + rad[jj]
            I.append(ii[keep]); J.append(jj[keep])
    if not I:
        return np.zeros(0, int), np.zeros(0, int)
    I, J = np.concatenate(I), np.concatenate(J)
    return np.minimum(I, J), np.maximum(I, J)


def self_intersecting_pairs(V, F, tri_ids=None, chunk=400_000):
    """Exact-ish self-intersection among triangles ``tri_ids`` (default all). Pairs that share a vertex index
    are excluded.  Returns an (m,2) int array of global triangle id pairs (i<j).  Coplanar overlaps are not
    detected (documented limitation)."""
    if tri_ids is None:
        tri_ids = np.arange(len(F))
    tri_ids = np.asarray(tri_ids)
    if len(tri_ids) < 2:
        return np.zeros((0, 2), np.int64)
    T = V[F[tri_ids]]
    cent = T.mean(1)
    rad = np.linalg.norm(T - cent[:, None, :], axis=2).max(1)
    i, j = _broad_pairs(cent, rad)
    if len(i) == 0:
        return np.zeros((0, 2), np.int64)
    Fi, Fj = F[tri_ids[i]], F[tri_ids[j]]
    share = (Fi[:, :, None] == Fj[:, None, :]).any(axis=(1, 2))
    i, j = i[~share], j[~share]
    hits = []
    for s in range(0, len(i), chunk):
        ii, jj = i[s:s + chunk], j[s:s + chunk]
        A, B = T[ii], T[jj]
        h = np.zeros(len(ii), bool)
        for e in range(3):
            h |= _seg_tri_hits(A[:, e], A[:, (e + 1) % 3], B[:, 0], B[:, 1], B[:, 2])
            h |= _seg_tri_hits(B[:, e], B[:, (e + 1) % 3], A[:, 0], A[:, 1], A[:, 2])
        hits.append(np.stack([tri_ids[ii[h]], tri_ids[jj[h]]], 1))
    out = np.concatenate(hits) if hits else np.zeros((0, 2), np.int64)
    return np.sort(out, axis=1)


def _pair_keys(pairs, nf):
    return set((pairs[:, 0].astype(np.int64) * nf + pairs[:, 1]).tolist()) if len(pairs) else set()


def flipped_vs_neutral(V0, V1, F, tri_ids=None):
    """Triangles whose face normal turned against the neutral normal (dot < 0) or collapsed (area ~ 0)."""
    if tri_ids is not None:
        F = F[tri_ids]
    n0, n1 = tri_normals(V0, F), tri_normals(V1, F)
    dot = (n0 * n1).sum(1)
    a0 = np.linalg.norm(n0, axis=1)
    a1 = np.linalg.norm(n1, axis=1)
    return (dot < 0) | ((a1 < 1e-3 * np.maximum(a0, 1e-30)) & (a0 > 0))


def fold_overs(V0, V1, F, edge_nb):
    """Pose-safe inverted-triangle test (rigid rotation of whole body changes normals, so compare each
    triangle to its edge neighbours): triangle i is folded if, for >= 2 of its neighbours, the neighbour
    normal dot product was positive at rest and is negative now."""
    n0, n1 = tri_normals(V0, F), tri_normals(V1, F)
    n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-30)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-30)
    a, b = edge_nb[:, 0], edge_nb[:, 1]
    flip = ((n0[a] * n0[b]).sum(1) > 0) & ((n1[a] * n1[b]).sum(1) < 0)
    cnt = np.bincount(np.concatenate([a[flip], b[flip]]), minlength=len(F))
    return cnt >= 2


def edge_neighbours(F):
    """(m,2) array of triangle pairs sharing an edge."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    tid = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, tid = key[order], tid[order]
    same = (key[1:] == key[:-1]).all(1)
    return np.stack([tid[:-1][same], tid[1:][same]], 1)


# ----------------------------------------------------------------------------------------------------------
# Regions from the MediaPipe landmark map
# ----------------------------------------------------------------------------------------------------------
def landmark_vertices(landmark_map: dict, F) -> np.ndarray:
    """Dominant-barycentric vertex of each landmark (478,)."""
    fi = np.asarray(landmark_map["face_idx"], int)
    bary = np.asarray(landmark_map["bary"], float)
    return F[fi, bary.argmax(1)]


def _split_sets(V, F, A, up_v, low_v, rings=1):
    """Upper/lower vertex sets: landmark vertices + `rings` rings, split by graph distance to the classes."""
    nv = len(V)
    coo = A.tocoo()
    w = np.linalg.norm(V[coo.row] - V[coo.col], axis=1) + 1e-9
    G = sparse.csr_matrix((w, (coo.row, coo.col)), shape=(nv, nv))
    reg = _grow(A, np.concatenate([up_v, low_v]), rings)
    du = dijkstra(G, indices=np.unique(up_v), min_only=True, limit=0.05)
    dl = dijkstra(G, indices=np.unique(low_v), min_only=True, limit=0.05)
    reg_up = reg[du[reg] < dl[reg]]
    reg_low = reg[dl[reg] < du[reg]]
    # exact ties -> by landmark membership
    tie = reg[(du[reg] == dl[reg])]
    reg_up = np.union1d(reg_up, np.intersect1d(tie, up_v))
    reg_low = np.union1d(reg_low, np.intersect1d(tie, low_v))
    return reg_up, reg_low


def build_regions(V0, F, landmark_map: dict) -> dict:
    """Region description used by the morph checks. Each region: ``up``/``low`` vertex sets (the opposing
    surfaces), ``q_up``/``q_low`` query vertices (margin landmark vertices), region triangles (intersection /
    flip test) and landmark pairs (opening measure)."""
    lv = landmark_vertices(landmark_map, F)
    A = _vertex_adjacency(F, len(V0))
    regions = {}

    def region(name, up_lm, low_lm, pairs, q_up_lm, q_low_lm, ring_tri=3):
        up_v, low_v = lv[up_lm], lv[low_lm]
        su, sl = _split_sets(V0, F, A, up_v, low_v, rings=2)
        rv = _grow(A, np.concatenate([up_v, low_v]), ring_tri)
        in_r = np.zeros(len(V0), bool)
        in_r[rv] = True
        tris = np.where(in_r[F].all(1))[0]
        regions[name] = {"up": su, "low": sl, "q_up": np.unique(lv[q_up_lm]), "q_low": np.unique(lv[q_low_lm]),
                         "tris": tris, "pairs": [(int(lv[a]), int(lv[b])) for a, b in pairs]}

    region("lips", LIP_UPPER, LIP_LOWER, LIP_INNER_PAIRS, LIP_INNER_UPPER, LIP_INNER_LOWER)
    region("eyelid_left", EYE_L_UPPER, EYE_L_LOWER, EYE_PAIRS["left"], EYE_L_UPPER, EYE_L_LOWER, ring_tri=2)
    region("eyelid_right", EYE_R_UPPER, EYE_R_LOWER, EYE_PAIRS["right"], EYE_R_UPPER, EYE_R_LOWER, ring_tri=2)
    regions["_A"] = A
    regions["_lv"] = lv
    return regions


def _seam_skip_factory(A2, up_is_query_set_vertices, F_sub_global):
    """Return skip(pi, ci) masking triangles that touch the 1-ring of the query vertex."""

    def skip(pi, ci):
        qv = up_is_query_set_vertices[pi]
        tv = F_sub_global[ci]                      # (m,3) global vertex ids
        out = np.zeros(len(pi), bool)
        for c in range(3):
            out |= np.asarray(A2[qv, tv[:, c]]).ravel() > 0
        return out

    return skip


def region_penetration(V, F, reg, A1):
    """Signed penetration (mm) of the margin vertices of one lip/lid against the opposing surface (only
    contacts closer than CONTACT_MM count).  min_signed_mm is the most negative value over both directions
    (None = no contact within CONTACT_MM); n_below_tol counts margin vertices deeper than PEN_TOL_MM."""
    vn = vertex_normals(V, F)
    res = {}
    allneg = 0
    mins = []
    for tag, qset, tset in (("up_vs_low", reg["q_up"], reg["low"]), ("low_vs_up", reg["q_low"], reg["up"])):
        tmask = np.zeros(len(V), bool)
        tmask[tset] = True
        tf = np.where(tmask[F].all(1))[0]
        if len(qset) == 0 or len(tf) == 0:
            res[tag] = None
            continue
        skip = _seam_skip_factory(A1, qset, F[tf])
        sd, _ = signed_penetration(V[qset], V, F[tf], skip=skip, vn=vn, contact_m=CONTACT_MM / MM)
        fin = np.isfinite(sd)
        m = float(sd[fin].min() * MM) if fin.any() else None
        res[tag] = m
        if m is not None:
            mins.append(m)
            allneg += int((sd[fin] * MM < -PEN_TOL_MM).sum())
    res["min_signed_mm"] = min(mins) if mins else None
    res["n_below_tol"] = allneg
    return res


def region_opening_mm(V, reg):
    """Mean landmark-pair opening (upper->lower, along the vertical axis z) in mm; negative = crossed."""
    if not reg["pairs"]:
        return None
    return float(np.mean([(V[a, 2] - V[b, 2]) for a, b in reg["pairs"]]) * MM)


def edge_stretch(V0, V1, F, tri_ids):
    """Max edge length (mm) after the morph and max stretch ratio (new/neutral) over the region's edges."""
    e = np.unique(np.sort(np.concatenate([F[tri_ids][:, [0, 1]], F[tri_ids][:, [1, 2]], F[tri_ids][:, [2, 0]]]), axis=1), axis=0)
    l0 = np.linalg.norm(V0[e[:, 0]] - V0[e[:, 1]], axis=1)
    l1 = np.linalg.norm(V1[e[:, 0]] - V1[e[:, 1]], axis=1)
    return float(l1.max() * MM), float((l1 / np.maximum(l0, 1e-5)).max())


def evaluate_morph(V0, F, delta, weight, regions, base, A2):
    """All per-morph checks at one weight. ``base`` holds neutral results per region."""
    V1 = V0 + weight * delta
    out = {"weight": weight, "finite": bool(np.isfinite(V1).all())}
    if not out["finite"]:
        out["max_disp_mm"] = float("nan")
        return out
    disp = np.linalg.norm(V1 - V0, axis=1)
    out["max_disp_mm"] = float(disp.max() * MM)
    out["regions"] = {}
    for name in ("lips", "eyelid_left", "eyelid_right"):
        reg = regions[name]
        r = {}
        flipped = flipped_vs_neutral(V0, V1, F, reg["tris"])
        r["inverted_tris_new"] = int(flipped.sum())
        pairs = self_intersecting_pairs(V1, F, reg["tris"])
        keys = _pair_keys(pairs, len(F))
        r["self_intersections_total"] = len(keys)
        r["self_intersections_new"] = len(keys - base[name]["keys"])
        pen = region_penetration(V1, F, reg, A2)
        r["penetration"] = pen
        b = base[name]["pen"]["min_signed_mm"]
        m = pen["min_signed_mm"]
        r["penetrates"] = bool(m is not None and m < -PEN_TOL_MM and (b is None or m < b - PEN_TOL_MM))
        r["opening_mm"] = region_opening_mm(V1, reg)
        r["max_edge_mm"], r["max_edge_stretch_ratio"] = edge_stretch(V0, V1, F, reg["tris"])
        r["stretched_seam"] = bool(r["max_edge_mm"] > STRETCH_EDGE_MM and r["max_edge_stretch_ratio"] > STRETCH_RATIO)
        out["regions"][name] = r
    return out


def check_morphs(npz, regions, weights=(1.0, 0.5), only=None):
    V0 = np.asarray(npz["verts"], np.float64)
    F = np.asarray(npz["faces"], np.int64)
    names = [str(n) for n in npz["morph_names"]]
    deltas = npz["morph_deltas"]
    A = regions["_A"]
    A2 = (A + sparse.identity(A.shape[0], format="csr")).tocsr()   # 1-ring (self + neighbours) seam exclusion
    base = {}
    for name in ("lips", "eyelid_left", "eyelid_right"):
        reg = regions[name]
        keys = _pair_keys(self_intersecting_pairs(V0, F, reg["tris"]), len(F))
        base[name] = {"keys": keys, "pen": region_penetration(V0, F, reg, A2), "opening_mm": region_opening_mm(V0, reg)}
    results = {}
    for mi, n in enumerate(names):
        if only is not None and n not in only:
            continue
        d = np.asarray(deltas[mi], np.float64)
        per = {"by_weight": {}}
        finite_all = bool(np.isfinite(d).all())
        per["delta_finite"] = finite_all
        if finite_all:
            dm = np.linalg.norm(d, axis=1)
            per["max_disp_mm_at_1"] = float(dm.max() * MM)
            wts = dm / max(dm.max(), 1e-30)
            per["centroid_x_m"] = float((d[:, 0] * 1.0).sum() / max(np.abs(d[:, 0]).sum(), 1e-30))
            if dm.max() > 0:
                # side of the morph: x-centroid of the displaced vertices (weighted by displacement magnitude)
                per["side_x_centroid_m"] = float((V0[:, 0] * dm).sum() / dm.sum())
        else:
            per["max_disp_mm_at_1"] = float("nan")
        for w in weights:
            per["by_weight"][f"{w:g}"] = evaluate_morph(V0, F, d, w, regions, base, A2)
        results[n] = per
    base_out = {k: {"self_intersections": len(v["keys"]), "penetration_min_mm": v["pen"]["min_signed_mm"],
                    "opening_mm": v["opening_mm"]} for k, v in base.items()}
    return results, base_out


def side_check(arkit_name: str, side_x_centroid: float | None):
    """ARKit Left = subject's left = +X (workflow convention). Returns True/False/None (n/a)."""
    if side_x_centroid is None:
        return None
    if arkit_name.endswith("Left"):
        return side_x_centroid > SIDE_TOL
    if arkit_name.endswith("Right"):
        return side_x_centroid < -SIDE_TOL
    return None


def summarize_morphs(results, coverage, regions_base):
    """Roll the per-morph table up to flags + per-weight failure lists."""
    inv = {n: i for i, n in coverage["mapping"].items()}
    nonfinite, degenerate, inverted, selfint, pen, wrong_side, stretched = [], [], [], [], [], [], []
    for n, r in results.items():
        a = coverage["mapping"].get(n)
        if not r["delta_finite"]:
            nonfinite.append(n)
            continue
        if r["max_disp_mm_at_1"] < DEGENERATE_MM:
            degenerate.append(n)
        if a is not None:
            sc = side_check(a, r.get("side_x_centroid_m"))
            r["side_ok"] = sc
            if sc is False:
                wrong_side.append(n)
        for wk, wr in r["by_weight"].items():
            if not wr["finite"]:
                nonfinite.append(f"{n}@{wk}")
                continue
            for rn, rr in wr["regions"].items():
                tag = f"{n}@{wk}:{rn}"
                if rr["inverted_tris_new"]:
                    inverted.append(tag)
                if rr["self_intersections_new"]:
                    selfint.append(tag)
                if rr["penetrates"]:
                    pen.append(tag)
                if rr["stretched_seam"]:
                    stretched.append(tag)
    return {"nonfinite": nonfinite, "degenerate_zero_motion": degenerate, "inverted_new": inverted,
            "self_intersection_new": selfint, "penetration": pen, "wrong_side": wrong_side,
            "stretched_seam": stretched}


def semantic_checks(npz, regions, results):
    """Does blink close the lid and jawOpen open the mouth? (uses landmark-pair opening, mm)"""
    out = {}
    V0 = np.asarray(npz["verts"], np.float64)
    names = [str(n) for n in npz["morph_names"]]
    for n, rn in (("eyeBlinkLeft", "eyelid_left"), ("eyeBlinkRight", "eyelid_right")):
        if n in results:
            o0 = region_opening_mm(V0, regions[rn])
            o1 = results[n]["by_weight"]["1"]["regions"][rn]["opening_mm"] if "1" in results[n]["by_weight"] else None
            out[n] = {"neutral_opening_mm": o0, "opening_mm_at_1": o1,
                      "closes": bool(o1 is not None and o0 is not None and o1 < 0.5 * o0)}
    if "jawOpen" in results and "1" in results["jawOpen"]["by_weight"]:
        d = np.asarray(npz["morph_deltas"][names.index("jawOpen")], np.float64)
        lv = regions["_lv"]
        top, bot = lv[0], lv[17]                            # outer upper-lip centre / outer lower-lip bottom centre
        outer_gain = float(((V0[top, 2] + d[top, 2]) - (V0[bot, 2] + d[bot, 2]) - (V0[top, 2] - V0[bot, 2])) * MM)
        up, lo = lv[13], lv[14]                              # inner margin pair (informational: in a closed
        margin_gain = float(((V0[up, 2] + d[up, 2]) - (V0[lo, 2] + d[lo, 2]) - (V0[up, 2] - V0[lo, 2])) * MM)
        # neutral mouth the landmark ray-map can land both on the visible upper margin, so this may read ~0)
        out["jawOpen"] = {"outer_lip_separation_gain_mm": outer_gain, "inner_margin_separation_gain_mm": margin_gain,
                          "neutral_mouth_slit_mm": region_opening_mm(V0, regions["lips"]),
                          "opens": bool(outer_gain > 5.0)}
    return out


# ----------------------------------------------------------------------------------------------------------
# (c) ROM
# ----------------------------------------------------------------------------------------------------------
def rom_pose_table() -> list[dict]:
    """The documented ROM pose set (angles in degrees; limits are the standard AAOS/clinical ranges, trimmed).

    Conventions (armature space, Z up, front -Y, character left +X, s = +1 for *_l, -1 for *_r):
      * a rotation is a rotation of the bone about its own head by ``deg`` about an armature-space axis.
        axis kinds: {"world": [x,y,z]} | {"hinge": [fx,fy,fz]} (axis = bone_dir x f, so +deg swings the bone
        toward f) | {"long": 1} (the bone's own long axis, twist).
      * neck yaw/pitch/roll are split 50/50 between neck_01 and head.
      * jaw open 0..max: the rig has NO jaw bone, so jaw opening is the ``jawOpen`` shape key 0..1.
    Each pose: {"name", "rot": [{"bone", "axis", "deg"}], "keys": {shape_key: value}}.
    """
    P = []

    def pose(name, rot=None, keys=None):
        P.append({"name": name, "rot": rot or [], "keys": keys or {}})

    def neck(name, axis, deg):
        pose(name, [{"bone": "neck_01", "axis": axis, "deg": deg / 2}, {"bone": "head", "axis": axis, "deg": deg / 2}])

    for d in (-60, 60):
        neck(f"neck_yaw_{d:+d}", {"world": [0, 0, 1]}, d)
    for d in (-40, 40):
        neck(f"neck_pitch_{d:+d}", {"world": [1, 0, 0]}, d)      # +deg = flexion (chin to chest)
    for d in (-30, 30):
        neck(f"neck_roll_{d:+d}", {"world": [0, 1, 0]}, d)
    neck("neck_combo_yaw45_pitch30_roll20", {"world": [0, 0, 1]}, 45)  # combined added below
    P[-1]["rot"] += [{"bone": "neck_01", "axis": {"world": [1, 0, 0]}, "deg": 15},
                     {"bone": "head", "axis": {"world": [1, 0, 0]}, "deg": 15},
                     {"bone": "neck_01", "axis": {"world": [0, 1, 0]}, "deg": 10},
                     {"bone": "head", "axis": {"world": [0, 1, 0]}, "deg": 10}]
    for v in (0.25, 0.5, 0.75, 1.0):
        pose(f"jaw_open_{v:.2f}", keys={"jawOpen": v})
    pose("jaw_open_1.0_neck_pitch_-40", [{"bone": "neck_01", "axis": {"world": [1, 0, 0]}, "deg": -20},
                                          {"bone": "head", "axis": {"world": [1, 0, 0]}, "deg": -20}],
         {"jawOpen": 1.0})

    for side, s in (("l", 1.0), ("r", -1.0)):
        S = f"_{side}"
        # shoulder girdle
        pose(f"clavicle{S}_elevate_20", [{"bone": "clavicle" + S, "axis": {"world": [0, 1, 0]}, "deg": -s * 20}])
        pose(f"clavicle{S}_protract_15", [{"bone": "clavicle" + S, "axis": {"world": [0, 0, 1]}, "deg": -s * 15}])
        # glenohumeral: abduction (raise sideways), flexion (raise forward), extension, rotation
        for d in (90, 150):
            pose(f"shoulder{S}_abduct_{d}", [{"bone": "upperarm" + S, "axis": {"world": [0, 1, 0]}, "deg": -s * d}])
        pose(f"shoulder{S}_adduct_20", [{"bone": "upperarm" + S, "axis": {"world": [0, 1, 0]}, "deg": s * 20}])
        for d in (90, 150):
            pose(f"shoulder{S}_flex_{d}", [{"bone": "upperarm" + S, "axis": {"world": [1, 0, 0]}, "deg": -d}])
        pose(f"shoulder{S}_extend_45", [{"bone": "upperarm" + S, "axis": {"world": [1, 0, 0]}, "deg": 45}])
        for d in (-60, 60):
            pose(f"shoulder{S}_twist_{d:+d}", [{"bone": "upperarm" + S, "axis": {"long": 1}, "deg": d}])
        # elbow flexion (forearm toward the front), pronation/supination
        for d in (90, 145):
            pose(f"elbow{S}_flex_{d}", [{"bone": "lowerarm" + S, "axis": {"hinge": [0, -1, 0]}, "deg": d}])
        for d in (-80, 80):
            pose(f"forearm{S}_twist_{d:+d}", [{"bone": "lowerarm" + S, "axis": {"long": 1}, "deg": d}])
        # wrist: flexion/extension (palm medial = -s X), radial/ulnar deviation (+/- Y)
        for d in (-60, 60):
            pose(f"wrist{S}_flexext_{d:+d}", [{"bone": "hand" + S, "axis": {"hinge": [-s, 0, 0]}, "deg": d}])
        for d in (-20, 30):
            pose(f"wrist{S}_deviation_{d:+d}", [{"bone": "hand" + S, "axis": {"hinge": [0, -1, 0]}, "deg": d}])
        # fingers: MCP/PIP/DIP curl toward the palm (medial -s X): fist, and full extension
        fing = [f"{n}_{k:02d}{S}" for n in ("index", "middle", "ring", "pinky") for k in (1, 2, 3)]
        curl = {1: 80, 2: 100, 3: 70}
        pose(f"fingers{S}_fist", [{"bone": b, "axis": {"hinge": [-s, 0, 0]}, "deg": curl[int(b.split("_")[1][:2])]}
                                  for b in fing] +
             [{"bone": f"thumb_0{k}{S}", "axis": {"hinge": [-s, 0, 0]}, "deg": d} for k, d in ((1, 30), (2, 50), (3, 60))])
        pose(f"fingers{S}_hyperext", [{"bone": b, "axis": {"hinge": [-s, 0, 0]}, "deg": -20 if "_01" in b else -5}
                                      for b in fing])
        # hip: flexion/extension, abduction/adduction, rotation
        for d in (90, 120):
            pose(f"hip{S}_flex_{d}", [{"bone": "thigh" + S, "axis": {"hinge": [0, -1, 0]}, "deg": d}])
        pose(f"hip{S}_extend_20", [{"bone": "thigh" + S, "axis": {"hinge": [0, 1, 0]}, "deg": 20}])
        pose(f"hip{S}_abduct_45", [{"bone": "thigh" + S, "axis": {"hinge": [s, 0, 0]}, "deg": 45}])
        pose(f"hip{S}_adduct_25", [{"bone": "thigh" + S, "axis": {"hinge": [-s, 0, 0]}, "deg": 25}])
        for d in (-40, 40):
            pose(f"hip{S}_twist_{d:+d}", [{"bone": "thigh" + S, "axis": {"long": 1}, "deg": d}])
        # knee flexion (shin toward the back +Y)
        for d in (90, 140):
            pose(f"knee{S}_flex_{d}", [{"bone": "calf" + S, "axis": {"hinge": [0, 1, 0]}, "deg": d}])
        # ankle plantar/dorsiflexion, inversion/eversion
        pose(f"ankle{S}_dorsiflex_20", [{"bone": "foot" + S, "axis": {"world": [1, 0, 0]}, "deg": -20}])
        pose(f"ankle{S}_plantarflex_40", [{"bone": "foot" + S, "axis": {"world": [1, 0, 0]}, "deg": 40}])
        for d in (-15, 15):
            pose(f"ankle{S}_invert_{d:+d}", [{"bone": "foot" + S, "axis": {"world": [0, 1, 0]}, "deg": d}])
    # spine
    for d in (-30, 45):
        pose(f"spine_flex_{d:+d}", [{"bone": b, "axis": {"world": [1, 0, 0]}, "deg": d / 3} for b in ("spine_01", "spine_02", "spine_03")])
    for d in (-30, 30):
        pose(f"spine_twist_{d:+d}", [{"bone": b, "axis": {"world": [0, 0, 1]}, "deg": d / 3} for b in ("spine_01", "spine_02", "spine_03")])
    for d in (-25, 25):
        pose(f"spine_sidebend_{d:+d}", [{"bone": b, "axis": {"world": [0, 1, 0]}, "deg": d / 3} for b in ("spine_01", "spine_02", "spine_03")])
    return P


def _find_blender() -> Path | None:
    env = os.environ.get("MOPPET_BLENDER")
    for c in (env, str(BLENDER_EXE_DEFAULT)):
        if c and Path(c).exists():
            return Path(c)
    return None


def run_rom_blender(model_path: Path, poses: list[dict], work: Path, timeout_s=900) -> dict:
    exe = _find_blender()
    if exe is None:
        return {"status": "skipped", "reason": "Blender executable not found"}
    script = ROOT / "blender" / "rom_pose_eval.py"
    cfg = work / "rom_in.json"
    out_json = work / "rom_out.json"
    out_npz = work / "rom_verts.npz"
    cfg.write_text(json.dumps({"model": str(model_path), "poses": poses, "out_npz": str(out_npz)}), encoding="utf-8")
    if out_json.exists():
        out_json.unlink()
    cmd = [str(exe), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script), "--",
           str(cfg), str(out_json)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0 or not out_json.exists():
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-25:])
        return {"status": "error", "reason": f"blender exit {proc.returncode}", "tail": tail}
    info = json.loads(out_json.read_text(encoding="utf-8"))
    info["status"] = "ok"
    info["npz"] = str(out_npz)
    return info


def _weld(V, decimals=6):
    q = np.round(V * (10 ** decimals)).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    return inv.reshape(-1)


def analyse_rom(info: dict) -> dict:
    """Per-pose self-intersection / fold checks on the evaluated body meshes written by Blender."""
    d = np.load(info["npz"])
    rest = d["rest"].astype(np.float64)
    F0 = d["faces"].astype(np.int64)
    wv = _weld(rest)
    F = wv[F0]
    good = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    Fg = F[good]
    # representative original vertex per welded id (positions of the first copy)
    nw = wv.max() + 1
    rep = np.zeros(nw, np.int64)
    rep[wv[::-1]] = np.arange(len(wv))[::-1]
    nb = edge_neighbours(Fg)
    Vr = rest[rep]
    t0 = time.time()
    rest_pairs = self_intersecting_pairs(Vr, Fg)
    rest_keys = _pair_keys(rest_pairs, len(Fg))
    out = {"n_faces_welded": int(len(Fg)), "rest_self_intersections": len(rest_keys),
           "rest_intersect_seconds": round(time.time() - t0, 1), "poses": {}}
    names = [str(n) for n in d["pose_names"]]
    # W-202: Load `poses` array ONCE outside the 84-pose loop (avoids 83 full archive decompressions!)
    poses_all = d["poses"]
    for i, n in enumerate(names):
        Vp = poses_all[i].astype(np.float64)[rep]
        r = {"finite": bool(np.isfinite(Vp).all())}
        if not r["finite"]:
            out["poses"][n] = r
            continue
        pairs = self_intersecting_pairs(Vp, Fg)
        keys = _pair_keys(pairs, len(Fg))
        r["self_intersections_total"] = len(keys)
        r["self_intersections_new"] = len(keys - rest_keys)
        r["folded_tris"] = int(fold_overs(Vr, Vp, Fg, nb).sum())
        r["max_vertex_move_mm"] = float(np.linalg.norm(Vp - Vr, axis=1).max() * MM)
        out["poses"][n] = r
    bad = {n: r for n, r in out["poses"].items()
           if not r["finite"] or r.get("self_intersections_new", 0) or r.get("folded_tris", 0)}
    out["n_poses"] = len(names)
    out["failing_poses"] = {n: {k: v for k, v in r.items() if k in ("finite", "self_intersections_new", "folded_tris")}
                            for n, r in bad.items()}
    out["all_poses_clean"] = not bad
    return out


# ----------------------------------------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------------------------------------
def _default_paths(npz_path: Path):
    run = npz_path.resolve().parent.parent
    lm = run / "01_base" / "landmark_map.json"
    blend = run / "04_hair" / "character_final.blend"
    glb = run / "04_hair" / "character_final.glb"
    return lm, blend, glb


def glb_skin_stats(glb_path):
    """Skin stats of what is actually shipped: every skinned primitive's JOINTS_n / WEIGHTS_n accessors in the glb."""
    import json, struct
    b = Path(glb_path).read_bytes(); jl = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + jl]); binc = b[20 + jl + 8:]
    dts = {5126: np.float32, 5121: np.uint8, 5123: np.uint16}; per = {}; worst_sum = 0.0; max_inf = 0; unweighted = 0
    for m in j["meshes"]:
        for pr in m["primitives"]:
            at = pr["attributes"]
            if "WEIGHTS_0" not in at: continue
            sets = sorted(k for k in at if k.startswith("WEIGHTS_")); tot = None
            for k in sets:
                a = j["accessors"][at[k]]; bv = j["bufferViews"][a["bufferView"]]; dt = dts[a["componentType"]]
                w = np.frombuffer(binc, dt, a["count"] * 4, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, 4).astype(np.float64)
                if dt != np.float32: w /= np.iinfo(dt).max
                tot = w if tot is None else np.concatenate([tot, w], 1)
            ninf = (tot > 1e-6).sum(1); ssum = tot.sum(1)
            per[m["name"]] = dict(n_verts=len(tot), max_influences=int(ninf.max()), sets=len(sets), unweighted=int((ssum < 0.5).sum()), max_sum_dev=float(np.abs(ssum - 1).max()))
            max_inf = max(max_inf, int(ninf.max())); worst_sum = max(worst_sum, float(np.abs(ssum - 1).max())); unweighted += int((ssum < 0.5).sum())
    return dict(source="glb", per_mesh=per, max_influences=max_inf, weights_sum_to_one=worst_sum < 1e-3 and unweighted == 0, n_verts_unweighted=unweighted)


def glb_morph_motion(glb_path):
    """Max morph displacement (mm) per morph name over ALL meshes of the shipped glb (tongue/teeth/lash morphs live on their own meshes)."""
    import json, struct
    b = Path(glb_path).read_bytes(); jl = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + jl]); binc = b[20 + jl + 8:]; out = {}
    for m in j["meshes"]:
        names = m.get("extras", {}).get("targetNames", [])
        for nm, tg in zip(names, m["primitives"][0].get("targets", [])):
            a = j["accessors"][tg["POSITION"]]
            if "sparse" in a:
                sp = a["sparse"]; vb = j["bufferViews"][sp["values"]["bufferView"]]; n = sp["count"]
                d = np.frombuffer(binc, np.float32, n * 3, vb.get("byteOffset", 0) + sp["values"].get("byteOffset", 0)) if n else np.zeros(0)
            else:
                bv = j["bufferViews"][a["bufferView"]]; d = np.frombuffer(binc, np.float32, a["count"] * 3, bv.get("byteOffset", 0) + a.get("byteOffset", 0))
            out[nm] = max(out.get(nm, 0.0), float(np.abs(d).max() * 1000) if len(d) else 0.0)
    return out


def check_blendshapes(npz_path, glb_path=None, *, landmark_map_path=None, blend_path=None, run_rom=True,
                      weights=(1.0, 0.5), only_morphs=None) -> dict:
    """Run all checks. ``npz_path``: face npz (verts, faces, morph_names, morph_deltas).
    ``glb_path``: character GLB (ROM + skin weights source if no .blend is found); the .blend next to the npz run
    (04_hair/character_final.blend) is preferred when ``blend_path`` is not given.  Returns a JSON-able dict with
    keys: arkit, morphs, morph_summary, semantics, rom, skin, timing_s, verdict."""
    t_start = time.time()
    npz_path = Path(npz_path)
    lm_def, blend_def, glb_def = _default_paths(npz_path)
    lm_path = Path(landmark_map_path) if landmark_map_path else lm_def
    npz = np.load(npz_path)
    V0 = np.asarray(npz["verts"], np.float64)
    F = np.asarray(npz["faces"], np.int64)
    res = {"npz": str(npz_path), "n_verts": int(len(V0)), "n_faces": int(len(F))}
    timing = {}

    t = time.time()
    cov = arkit_coverage(npz["morph_names"])
    res["arkit"] = cov
    if not lm_path.exists():
        res["morphs"] = {}
        res["morph_summary"] = {"error": f"landmark map not found: {lm_path}"}
        res["verdict"] = {"pass": False, "reasons": [f"landmark map not found: {lm_path}"]}
        return res
    lm = json.loads(lm_path.read_text(encoding="utf-8"))
    regions = build_regions(V0, F, lm)
    res["regions"] = {k: {"n_up": int(len(v["up"])), "n_low": int(len(v["low"])), "n_tris": int(len(v["tris"]))}
                      for k, v in regions.items() if not k.startswith("_")}
    morphs, base = check_morphs(npz, regions, weights, only_morphs)
    res["neutral"] = base
    res["morphs"] = morphs
    res["morph_summary"] = summarize_morphs(morphs, cov, base)
    res["semantics"] = semantic_checks(npz, regions, morphs)
    timing["morphs"] = round(time.time() - t, 1)

    model = None
    for c in ([Path(blend_path)] if blend_path else []) + [blend_def, Path(glb_path) if glb_path else glb_def]:
        if c is not None and Path(c).exists():
            model = Path(c)
            break
    res["model_path"] = str(model) if model else None
    if run_rom and model is not None:
        t = time.time()
        with tempfile.TemporaryDirectory(prefix="bs_rom_") as td:
            info = run_rom_blender(model, rom_pose_table(), Path(td))
            if info.get("status") == "ok":
                skin = info.get("skin", {})
                rom = analyse_rom(info)
                rom["bone_count"] = info.get("bone_count")
                res["rom"] = rom
                res["skin"] = skin
            else:
                res["rom"] = info
                res["skin"] = info.get("skin")
        timing["rom"] = round(time.time() - t, 1)
    else:
        res["rom"] = {"status": "skipped", "reason": "run_rom=False" if not run_rom else "no .blend/.glb found"}
        res["skin"] = None
    timing["total"] = round(time.time() - t_start, 1)
    res["timing_s"] = timing

    reasons = []
    if cov["missing"]:
        reasons.append(f"missing ARKit shapes: {cov['missing']}")
    ms = res["morph_summary"]
    if glb_path and Path(glb_path).exists() and ms.get("degenerate_zero_motion"):
        mot = glb_morph_motion(glb_path); res["morph_motion_glb_mm"] = {k: round(v, 3) for k, v in mot.items()}
        # zero on the body is fine when the morph moves another mesh (tongueOut -> tongue01); viseme_sil is the neutral mouth by definition
        ms["degenerate_zero_motion"] = [m for m in ms["degenerate_zero_motion"] if str(m).lower() != "viseme_sil" and mot.get(str(m), 0.0) < 1e-3]
    for k in ("nonfinite", "degenerate_zero_motion", "inverted_new", "self_intersection_new", "penetration",
              "wrong_side", "stretched_seam"):
        if ms.get(k):
            reasons.append(f"{k}: {len(ms[k])}")
    for k, v in res["semantics"].items():
        if not (v.get("closes", True) and v.get("opens", True)):
            reasons.append(f"semantic check failed: {k}")
    if res["rom"].get("status") == "ok" or "poses" in res["rom"]:
        if not res["rom"].get("all_poses_clean", False):
            reasons.append(f"ROM poses with new self-intersections/folds: {len(res['rom'].get('failing_poses', {}))}")
    else:
        reasons.append(f"ROM not run: {res['rom'].get('reason')}")
    sk = res["skin"]
    if glb_path and Path(glb_path).exists():
        res["skin_blend"] = sk; sk = res["skin"] = glb_skin_stats(glb_path)   # shipped asset, not the authoring .blend
    if sk:
        if not sk.get("weights_sum_to_one", False):
            reasons.append("skin weights do not sum to 1")
        if sk.get("max_influences", 99) > 4:
            reasons.append("more than 4 skin influences")
    else:
        reasons.append("skin weights not inspected")
    res["verdict"] = {"pass": not reasons, "reasons": reasons}
    return res


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("npz")
    ap.add_argument("--glb")
    ap.add_argument("--blend")
    ap.add_argument("--landmarks")
    ap.add_argument("--no-rom", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    r = check_blendshapes(a.npz, a.glb, landmark_map_path=a.landmarks, blend_path=a.blend, run_rom=not a.no_rom)
    s = json.dumps(r, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if a.out:
        Path(a.out).write_text(s, encoding="utf-8")
    print(json.dumps({"verdict": r["verdict"], "timing_s": r.get("timing_s")}, indent=1))
    return 0 if r["verdict"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())

"""Independent mesh-validity checks for a rigged character (glb or face npz).

Public API
----------
    check_mesh(glb_or_npz_path, uv_layout_ref=None, *, ...) -> dict

Checks per part (glb: one part per mesh node; npz: a single part "mesh"):
  1. edge manifoldness (edges shared by >2 faces, non-manifold vertices, boundary
     edges, zero-area faces, duplicate faces),
  2. self-intersections: exact triangle-triangle test between triangles that share no
     (position-welded) vertex.  Broad phase: uniform grid in numpy; narrow phase:
     float64 signed-volume edge-vs-triangle tests plus a 2-D coplanar test, vectorised
     in torch (GPU when available).  Touching counts as intersecting (closed test).
  3. UVs: finite, inside [0,1]^2 (or declared UDIM tiles), no flipped UV triangles
     (signed-area sign consistent), and, given `uv_layout_ref`, identical to the
     reference within 1e-6 with identical topology.

Vertices are welded by position (glTF splits vertices at UV seams) before any
topological test, so seams are not reported as boundary edges.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# ----------------------------------------------------------------------------- loading


def _weld(verts: np.ndarray, rel: float = 1e-7):
    """Weld vertices by quantised position. Returns (welded_index_per_vertex, n_unique)."""
    v = np.asarray(verts, np.float64)
    diag = float(np.linalg.norm(v.max(0) - v.min(0))) if len(v) else 1.0
    q = np.round(v / max(diag * rel, 1e-12)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return inv.reshape(-1).astype(np.int64), len(first)


def _load_parts(path):
    """-> list of dicts(name, verts(V,3), faces(F,3), tri_uvs(F,3,2) or None)."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        d = np.load(path)
        faces = np.asarray(d["faces"], np.int64)
        tri_uvs = np.asarray(d["tri_uvs"], np.float64) if "tri_uvs" in d.files else None
        return [dict(name="mesh", verts=np.asarray(d["verts"], np.float64), faces=faces, tri_uvs=tri_uvs)]
    import trimesh

    scene = trimesh.load(str(path), process=False)
    if isinstance(scene, trimesh.Trimesh):
        scene = trimesh.Scene(scene)
    parts = []
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        m = scene.geometry[gname]
        verts = trimesh.transformations.transform_points(np.asarray(m.vertices, np.float64), T)
        faces = np.asarray(m.faces, np.int64)
        uv = getattr(m.visual, "uv", None)
        tri_uvs = None
        if uv is not None and len(uv) == len(m.vertices):
            tri_uvs = np.asarray(uv, np.float64)[faces]
        parts.append(dict(name=str(node), verts=verts, faces=faces, tri_uvs=tri_uvs))
    return parts


# ----------------------------------------------------------------------------- manifold


def _canonical_faces(wf: np.ndarray) -> np.ndarray:
    """Relabel vertex ids by first appearance so equal topologies from different files compare equal."""
    flat = wf.reshape(-1)
    uniq, first = np.unique(flat, return_index=True)
    order = np.argsort(first)
    rank = np.empty(len(uniq), np.int64)
    rank[order] = np.arange(len(uniq))
    return rank[np.searchsorted(uniq, flat)].reshape(wf.shape)


def manifold_report(verts: np.ndarray, faces: np.ndarray, wv: np.ndarray, wf: np.ndarray) -> dict:
    F = len(faces)
    p = verts[faces]
    area2 = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    diag = float(np.linalg.norm(verts.max(0) - verts.min(0))) if len(verts) else 1.0
    zero_area = (area2 <= 1e-12 * diag * diag) | (wf[:, 0] == wf[:, 1]) | (wf[:, 1] == wf[:, 2]) | (wf[:, 0] == wf[:, 2])

    # edges
    e = np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]])
    fid = np.tile(np.arange(F), 3)
    es = np.sort(e, axis=1)
    keep = es[:, 0] != es[:, 1]
    es, fid, ecorner = es[keep], fid[keep], np.repeat(np.arange(3), F)[keep]
    ek = es[:, 0] * (wv.max() + 1 if len(wv) else 1) + es[:, 1]
    uk, inv, cnt = np.unique(ek, return_inverse=True, return_counts=True)
    nonman_edges = int((cnt > 2).sum())
    boundary_edges = int((cnt == 1).sum())

    # duplicate faces (same vertex set)
    fs = np.sort(wf, axis=1)
    _, fcnt = np.unique(fs, axis=0, return_counts=True)
    duplicate_faces = int((fcnt - 1).sum())

    # non-manifold vertices: fan of faces around a vertex must be one connected component
    ec = cnt[inv]
    m2 = ec == 2
    order = np.argsort(inv[m2], kind="stable")
    ids = np.nonzero(m2)[0][order]  # entries sorted by edge key, pairs adjacent
    a, b = ids[0::2], ids[1::2]
    ea = es[a]  # (n,2) vertices of the shared edge (sorted)
    # corner nodes keyed (face, vertex) -> node index via face*3+slot
    slot = lambda f, v: np.argmax(wf[f] == v[:, None], axis=1)  # noqa: E731
    src, dst = [], []
    for k in range(2):
        v = ea[:, k]
        src.append(fid[a] * 3 + slot(fid[a], v))
        dst.append(fid[b] * 3 + slot(fid[b], v))
    src, dst = np.concatenate(src), np.concatenate(dst)
    G = coo_matrix((np.ones(len(src)), (src, dst)), shape=(3 * F, 3 * F))
    _, lab = connected_components(G, directed=False)
    vert_of_node = wf.reshape(-1)
    pair = np.unique(np.stack([vert_of_node, lab], 1), axis=0)
    comps = np.bincount(pair[:, 0], minlength=int(wv.max()) + 1 if len(wv) else 0)
    nonman_verts = int((comps > 1).sum())
    unreferenced = int(len(wv) and (len(np.unique(wv)) - len(np.unique(wf))))

    return dict(
        n_faces=F,
        n_welded_vertices=int(len(np.unique(wv))),
        non_manifold_edges=nonman_edges,
        non_manifold_vertices=nonman_verts,
        boundary_edges=boundary_edges,
        zero_area_faces=int(zero_area.sum()),
        duplicate_faces=duplicate_faces,
        unreferenced_vertices=unreferenced,
        edge_manifold=bool(nonman_edges == 0 and nonman_verts == 0),
        watertight=bool(boundary_edges == 0 and nonman_edges == 0),
        degenerate_free=bool(zero_area.sum() == 0 and duplicate_faces == 0),
    ), zero_area


# ----------------------------------------------------------------------------- intersections


def _broad_phase(tri: np.ndarray, wf: np.ndarray, max_cells_per_tri: int = 64):
    """Candidate pairs (i<j) whose AABBs overlap and which share no welded vertex."""
    N = len(tri)
    lo, hi = tri.min(1), tri.max(1)
    ext = hi - lo
    gmin, gmax = lo.min(0), hi.max(0)
    mean_ext = np.maximum(ext.mean(0), 1e-9)
    cell = float(max(np.median(ext.max(1)) * 2.0, 1e-9))
    # keep the grid size sane
    while np.prod(np.ceil((gmax - gmin) / cell) + 1) > 4e7:
        cell *= 1.5
    dims = (np.ceil((gmax - gmin) / cell).astype(np.int64) + 1)
    c0 = np.floor((lo - gmin) / cell).astype(np.int64)
    c1 = np.floor((hi - gmin) / cell).astype(np.int64)
    span = c1 - c0 + 1
    ncell = span.prod(1)
    big = ncell > max_cells_per_tri
    small_ids = np.nonzero(~big)[0]
    big_ids = np.nonzero(big)[0]

    # expand small triangles into (cell, tri) entries
    entries_c, entries_t = [], []
    for sx in range(int(span[small_ids, 0].max()) if len(small_ids) else 0):
        for sy in range(int(span[small_ids, 1].max())):
            for sz in range(int(span[small_ids, 2].max())):
                ok = (span[small_ids, 0] > sx) & (span[small_ids, 1] > sy) & (span[small_ids, 2] > sz)
                t = small_ids[ok]
                c = c0[t] + np.array([sx, sy, sz])
                entries_c.append((c[:, 0] * dims[1] + c[:, 1]) * dims[2] + c[:, 2])
                entries_t.append(t)
    keys = np.concatenate(entries_c) if entries_c else np.zeros(0, np.int64)
    tids = np.concatenate(entries_t) if entries_t else np.zeros(0, np.int64)
    o = np.argsort(keys, kind="stable")
    keys, tids = keys[o], tids[o]
    starts = np.nonzero(np.r_[True, keys[1:] != keys[:-1]])[0] if len(keys) else np.zeros(0, np.int64)
    counts = np.diff(np.r_[starts, len(keys)])
    pairs = []
    for c in np.unique(counts):
        if c < 2:
            continue
        st = starts[counts == c]
        idx = st[:, None] + np.arange(c)[None, :]
        grp = tids[idx]  # (G,c)
        iu, ju = np.triu_indices(c, 1)
        a, b = grp[:, iu].reshape(-1), grp[:, ju].reshape(-1)
        pairs.append(np.stack([np.minimum(a, b), np.maximum(a, b)], 1))
    if big_ids.size:  # large triangles: brute force against everything (AABB filtered)
        for t in big_ids:
            m = np.all((lo <= hi[t]) & (hi >= lo[t]), axis=1)
            m[t] = False
            o_ = np.nonzero(m)[0]
            pairs.append(np.stack([np.minimum(o_, t), np.maximum(o_, t)], 1))
    if not pairs:
        return np.zeros((0, 2), np.int64)
    P = np.unique(np.concatenate(pairs), axis=0)
    # exact AABB overlap
    ov = np.all((lo[P[:, 0]] <= hi[P[:, 1]]) & (hi[P[:, 0]] >= lo[P[:, 1]]), axis=1)
    P = P[ov]
    # skip pairs sharing a welded vertex
    A, B = wf[P[:, 0]], wf[P[:, 1]]
    share = (A[:, :, None] == B[:, None, :]).any(axis=(1, 2))
    return P[~share]


def _orient(a, b, c, d):
    """Signed volume of tetra (a,b,c,d); a..d (...,3) tensors."""
    import torch

    return torch.einsum("...i,...i->...", torch.cross(b - a, c - a, dim=-1), d - a)


def _seg_tri(p, q, t0, t1, t2, tol):
    """Closed segment pq vs triangle t0t1t2 (non-coplanar sense). All (...,3) float64 tensors."""
    import torch

    dp, dq = _orient(t0, t1, t2, p), _orient(t0, t1, t2, q)
    cross_plane = (dp * dq <= 0) & ~((dp.abs() <= tol) & (dq.abs() <= tol))
    s0 = _orient(p, q, t0, t1)
    s1 = _orient(p, q, t1, t2)
    s2 = _orient(p, q, t2, t0)
    pos = (s0 >= -tol) & (s1 >= -tol) & (s2 >= -tol)
    neg = (s0 <= tol) & (s1 <= tol) & (s2 <= tol)
    return cross_plane & (pos | neg)


def _coplanar_overlap(A, B, tol):
    """2-D overlap of coplanar triangles A,B (n,3,3): any edge crossing or vertex containment."""
    import torch

    n = A.shape[0]
    nrm = torch.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0], dim=-1)
    ax = nrm.abs().argmax(1)
    keep = torch.stack([torch.tensor([1, 2], device=A.device), torch.tensor([0, 2], device=A.device), torch.tensor([0, 1], device=A.device)])[ax]
    gi = keep[:, None, :].expand(n, 3, 2)
    a2 = torch.gather(A, 2, gi)
    b2 = torch.gather(B, 2, gi)

    def o2(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    hit = torch.zeros(n, dtype=torch.bool, device=A.device)
    for i in range(3):
        p1, p2 = a2[:, i], a2[:, (i + 1) % 3]
        for j in range(3):
            q1, q2 = b2[:, j], b2[:, (j + 1) % 3]
            d1, d2 = o2(p1, p2, q1), o2(p1, p2, q2)
            d3, d4 = o2(q1, q2, p1), o2(q1, q2, p2)
            hit |= (d1 * d2 <= 0) & (d3 * d4 <= 0)

    def inside(P, T):
        s = torch.stack([o2(T[:, 0], T[:, 1], P), o2(T[:, 1], T[:, 2], P), o2(T[:, 2], T[:, 0], P)], 1)
        return (s >= 0).all(1) | (s <= 0).all(1)

    return hit | inside(a2[:, 0], b2) | inside(b2[:, 0], a2)


def tri_tri_intersect_torch(TA, TB, device="cpu", rel_tol=1e-13):
    """Exact-ish (float64, closed) triangle-triangle intersection. TA,TB (n,3,3) -> bool (n,)."""
    import torch

    A = torch.as_tensor(np.asarray(TA, np.float64), device=device)
    B = torch.as_tensor(np.asarray(TB, np.float64), device=device)
    # per-pair tolerance on signed volumes: rounding error of a volume is ~ eps * |x| * L^2
    both = torch.cat([A, B], 1)
    xmax = both.abs().amax(dim=(1, 2))
    edges = torch.cat([A - A.roll(1, 1), B - B.roll(1, 1)], 1).norm(dim=2)
    L = edges.amax(1)
    tol = rel_tol * xmax * L * L
    da = torch.stack([_orient(A[:, 0], A[:, 1], A[:, 2], B[:, k]) for k in range(3)], 1)
    db = torch.stack([_orient(B[:, 0], B[:, 1], B[:, 2], A[:, k]) for k in range(3)], 1)
    t1 = tol[:, None]
    sep = (da > t1).all(1) | (da < -t1).all(1) | (db > t1).all(1) | (db < -t1).all(1)
    coplanar = (da.abs() <= t1).all(1) | (db.abs() <= t1).all(1)
    res = torch.zeros(A.shape[0], dtype=torch.bool, device=A.device)
    cand = ~sep & ~coplanar
    if cand.any():
        a, b = A[cand], B[cand]
        r = torch.zeros(a.shape[0], dtype=torch.bool, device=A.device)
        for i in range(3):
            r |= _seg_tri(a[:, i], a[:, (i + 1) % 3], b[:, 0], b[:, 1], b[:, 2], tol[cand])
            r |= _seg_tri(b[:, i], b[:, (i + 1) % 3], a[:, 0], a[:, 1], a[:, 2], tol[cand])
        res[cand] = r
    cp = ~sep & coplanar
    if cp.any():
        res[cp] = _coplanar_overlap(A[cp], B[cp], tol)
    return res.cpu().numpy()


def self_intersections(verts, faces, wf, skip_faces=None, device=None, chunk=2_000_000, max_report=50):
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tri = verts[faces]
    ids = np.arange(len(faces))
    if skip_faces is not None:
        ids = ids[~skip_faces]
    t0 = time.time()
    P = _broad_phase(tri[ids], wf[ids])
    P = ids[P]  # back to original face ids
    t_broad = time.time() - t0
    t0 = time.time()
    hits = []
    for s in range(0, len(P), chunk):
        c = P[s : s + chunk]
        h = tri_tri_intersect_torch(tri[c[:, 0]], tri[c[:, 1]], device=device)
        hits.append(c[h])
    hits = np.concatenate(hits) if hits else np.zeros((0, 2), np.int64)
    hits = hits[np.lexsort((hits[:, 1], hits[:, 0]))] if len(hits) else hits
    cen = tri.mean(1)
    first = [
        dict(face_a=int(a), face_b=int(b), centroid_a=cen[a].tolist(), centroid_b=cen[b].tolist(),
             centroid_mid=((cen[a] + cen[b]) / 2).tolist())
        for a, b in hits[:max_report]
    ]
    return dict(
        candidate_pairs=int(len(P)),
        intersecting_pairs=int(len(hits)),
        intersecting_faces=int(len(np.unique(hits))) if len(hits) else 0,
        first_pairs=first,
        seconds_broad=round(t_broad, 3),
        seconds_narrow=round(time.time() - t0, 3),
        device=device,
        no_self_intersections=bool(len(hits) == 0),
    ), hits


# ----------------------------------------------------------------------------- UVs


def uv_report(tri_uvs, udim_tiles=None, flip_tolerance_frac=0.0, area_eps=1e-12):
    if tri_uvs is None:
        return dict(has_uvs=False, uv_ok=False)
    uv = np.asarray(tri_uvs, np.float64)
    finite = np.isfinite(uv)
    n_nonfinite = int((~finite.all(axis=(1, 2))).sum())
    tiles = [tuple(t) for t in (udim_tiles or [(0, 0)])]
    u = np.nan_to_num(uv[..., 0])
    v = np.nan_to_num(uv[..., 1])
    inside = np.zeros(len(uv), bool)
    for tu, tv in tiles:  # whole face inside one declared tile
        inside |= ((u >= tu) & (u <= tu + 1) & (v >= tv) & (v <= tv + 1)).all(1)
    n_outside = int((~inside).sum())
    e1, e2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    area = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    area = np.nan_to_num(area)
    npos, nneg = int((area > area_eps).sum()), int((area < -area_eps).sum())
    nzero = int((np.abs(area) <= area_eps).sum())
    dominant = 1 if npos >= nneg else -1
    flipped = min(npos, nneg)
    frac = flipped / max(len(area), 1)
    return dict(
        has_uvs=True,
        n_nonfinite_faces=n_nonfinite,
        n_faces_outside_unit_square=n_outside,
        uv_min=np.nanmin(uv.reshape(-1, 2), 0).tolist(),
        uv_max=np.nanmax(uv.reshape(-1, 2), 0).tolist(),
        udim_tiles=[list(t) for t in tiles],
        uv_positive_area_faces=npos,
        uv_negative_area_faces=nneg,
        uv_zero_area_faces=nzero,
        dominant_uv_winding=dominant,
        uv_flipped_faces=flipped,
        uv_flipped_fraction=float(frac),
        uv_finite=bool(n_nonfinite == 0),
        uv_in_range=bool(n_outside == 0),
        uv_no_flips=bool(frac <= flip_tolerance_frac),
        uv_ok=bool(n_nonfinite == 0 and n_outside == 0 and frac <= flip_tolerance_frac),
    )


def uv_ref_report(part, ref, wf, tol=1e-6):
    """Compare topology and UVs of `part` against reference part `ref` (same face order)."""
    out = {}
    F, Fr = part["faces"], ref["faces"]
    out["face_count_equal"] = bool(len(F) == len(Fr))
    if len(F) != len(Fr):
        out.update(faces_identical_raw=False, faces_identical_canonical=False, uvs_identical=False, ref_ok=False)
        return out
    out["faces_identical_raw"] = bool(F.shape == Fr.shape and (F == Fr).all())
    wvr, _ = _weld(ref["verts"])
    out["faces_identical_canonical"] = bool((_canonical_faces(wf) == _canonical_faces(wvr[Fr])).all())
    if part["tri_uvs"] is None or ref["tri_uvs"] is None:
        out.update(uvs_identical=False, ref_ok=False)
        return out
    d = np.abs(part["tri_uvs"] - ref["tri_uvs"])
    out["uv_max_abs_diff"] = float(d.max())
    out["uv_faces_differing"] = int((d.max(axis=(1, 2)) > tol).sum())
    out["uvs_identical"] = bool(d.max() <= tol)
    out["ref_ok"] = bool(out["uvs_identical"] and out["faces_identical_canonical"])
    return out


# ----------------------------------------------------------------------------- API


def _check_part(part, ref_part, udim_tiles, flip_tolerance_frac, device, do_intersections=True):
    verts, faces = part["verts"], part["faces"]
    wv, _ = _weld(verts)
    wf = wv[faces]
    man, zero_area = manifold_report(verts, faces, wv, wf)
    res = dict(name=part["name"], n_vertices=int(len(verts)), manifold=man)
    t0 = time.time()
    if do_intersections:
        res["self_intersection"], _ = self_intersections(verts, faces, wf, skip_faces=zero_area, device=device)
    res["uv"] = uv_report(part["tri_uvs"], udim_tiles, flip_tolerance_frac)
    if ref_part is not None:
        res["uv_ref"] = uv_ref_report(part, ref_part, wf)
    res["seconds_intersection"] = round(time.time() - t0, 3)
    ok = [man["edge_manifold"], man["degenerate_free"]]
    if do_intersections:
        ok.append(res["self_intersection"]["no_self_intersections"])
    ok.append(res["uv"]["uv_ok"])
    if ref_part is not None:
        ok.append(res["uv_ref"]["ref_ok"])
    res["passed"] = bool(all(ok))
    return res


def check_mesh(glb_or_npz_path, uv_layout_ref=None, udim_tiles=None, flip_tolerance_frac=0.0,
               ref_part_map=None, device=None, do_intersections=True) -> dict:
    """Run all validity checks.

    glb_or_npz_path : .glb/.gltf (every mesh node is a part) or .npz (verts, faces, tri_uvs).
    uv_layout_ref   : optional path to a mesh with the same topology (same face order).  For a glb
                      checked against an npz, pass ref_part_map={"<part name>": "mesh"}; for a
                      single-part reference the part named 'base.001' (or the largest part) is
                      matched automatically.  Others parts are matched by name if present.
    Returns {"path", "seconds", "passed", "parts": {name: {...}}, "summary": {...}}.
    """
    t0 = time.time()
    parts = _load_parts(glb_or_npz_path)
    refs = {}
    if uv_layout_ref is not None:
        rp = _load_parts(uv_layout_ref)
        by_name = {p["name"]: p for p in rp}
        biggest = max(parts, key=lambda p: len(p["faces"]))["name"]
        for p in parts:
            if ref_part_map and p["name"] in ref_part_map:
                refs[p["name"]] = by_name[ref_part_map[p["name"]]]
            elif p["name"] in by_name:
                refs[p["name"]] = by_name[p["name"]]
            elif len(rp) == 1 and p["name"] == biggest:
                refs[p["name"]] = rp[0]
    out = {}
    for p in parts:
        out[p["name"]] = _check_part(p, refs.get(p["name"]), udim_tiles, flip_tolerance_frac, device, do_intersections)
    summ = dict(
        edge_manifold=all(r["manifold"]["edge_manifold"] for r in out.values()),
        no_self_intersections=all(r.get("self_intersection", {}).get("no_self_intersections", True) for r in out.values()),
        uv_ok=all(r["uv"]["uv_ok"] for r in out.values()),
        uv_ref_ok=all(r["uv_ref"]["ref_ok"] for r in out.values() if "uv_ref" in r),
        parts_failed=[n for n, r in out.items() if not r["passed"]],
    )
    return dict(path=str(glb_or_npz_path), seconds=round(time.time() - t0, 2),
                passed=bool(not summ["parts_failed"]), summary=summ, parts=out)


def _main(argv):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--ref")
    ap.add_argument("--ref-map", help="json {part: ref_part}")
    ap.add_argument("--json", help="write full report here")
    a = ap.parse_args(argv)
    rep = check_mesh(a.path, a.ref, ref_part_map=json.loads(a.ref_map) if a.ref_map else None)
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
    for n, r in rep["parts"].items():
        m, si, uv = r["manifold"], r["self_intersection"], r["uv"]
        print(f"{n:34s} F={m['n_faces']:6d} nmE={m['non_manifold_edges']} nmV={m['non_manifold_vertices']} "
              f"bnd={m['boundary_edges']} zeroA={m['zero_area_faces']} dup={m['duplicate_faces']} "
              f"SI={si['intersecting_pairs']} uvOut={uv.get('n_faces_outside_unit_square')} "
              f"uvFlip={uv.get('uv_flipped_faces')} {'PASS' if r['passed'] else 'FAIL'}")
    print("overall", rep["passed"], rep["seconds"], "s")


if __name__ == "__main__":
    _main(sys.argv[1:])

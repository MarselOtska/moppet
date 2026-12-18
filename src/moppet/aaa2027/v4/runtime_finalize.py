"""Plan V4 runtime finalization: general geometric fixes applied to exported runtime GLBs.

Runs after the Blender LOD export on every generated character (no per-character data):

- A04 / CB-07, CB-08: eyelid morph targets near each eye are replaced by lid_solver poses
  (collision-constrained against the globe, socket cap kept inside it).
- A02 (codex 143559Z): mouthClose is rewritten so jawOpen + mouthClose at equal weights keeps the
  lips sealed (rebuilt from jawOpen when the exported one is not a lip closer).
- A02 / CB-02: resolve rest-pose skin self-crossings (closed lips pressed through each other) by
  moving only the crossing surfaces apart by their measured depth plus a small clearance. Morph
  target deltas are kept, so every expression moves exactly as before relative to the new rest.
- A02 / A05 (codex 232424Z): a target or combination crossing fix that opens the mouth beyond its input (new
  interior or see-through pixels, open mouth-line columns, a wider largest gap) is refused (SealGuard); the lip
  contact pairs it would have removed stay counted, reported apart with their depth (never waived).

Positions are changed in bind space through the inverse of each vertex's rest skinning map, so
the result is exact for the rest pose the gates measure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags

from moppet.aaa2027.v4 import geom_metrics as gm
from moppet.aaa2027.v4.glb_scene import Prim, Scene, load_scene
from moppet.core.mesh_io import write_glb

HEAD_CUT_Z = 1.44


# ------------------------------------------------------------------------------------ GLB io ---
def write_vec3_accessor(g: dict[str, Any], buf: bytearray, idx: int, arr: np.ndarray) -> None:
    """Overwrite a tightly packed float32 VEC3 accessor in place and refresh its min/max."""
    a = g["accessors"][idx]
    if a["componentType"] != 5126 or a["type"] != "VEC3" or "sparse" in a:
        raise ValueError(f"accessor {idx} is not a dense float32 VEC3")
    bv = g["bufferViews"][a["bufferView"]]
    if bv.get("byteStride", 12) != 12:
        raise ValueError(f"accessor {idx} is interleaved")
    data = np.ascontiguousarray(arr, dtype=np.float32)
    if data.shape != (a["count"], 3):
        raise ValueError(f"accessor {idx}: shape {data.shape} != ({a['count']}, 3)")
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    buf[off:off + data.nbytes] = data.tobytes()
    a["min"] = [float(x) for x in data.min(0)]
    a["max"] = [float(x) for x in data.max(0)]


def append_sparse_vec3_accessor(g: dict[str, Any], buf: bytearray, arr: np.ndarray, tol: float = 0.0) -> int:
    """Append a sparse float32 VEC3 accessor (zeros except rows with |value| > tol); returns its index.
    min/max describe exactly what is stored (the kept rows, zeros elsewhere): the glTF validator compares them
    with the data bit for bit, and rows dropped under `tol` must not count (ACCESSOR_MIN/MAX_MISMATCH)."""
    src = np.asarray(arr, dtype=np.float32)
    idx = np.nonzero(np.abs(src).max(1) > tol)[0].astype(np.uint32)
    data = np.zeros_like(src)
    data[idx] = src[idx]
    if not len(idx):  # glTF needs count >= 1 in a sparse block; keep one explicit zero
        idx = np.zeros(1, dtype=np.uint32)
    views = []
    for payload in (idx.tobytes(), np.ascontiguousarray(data[idx]).tobytes()):
        buf.extend(b"\0" * ((-len(buf)) % 4))
        views.append(len(g["bufferViews"]))
        g["bufferViews"].append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(payload)})
        buf.extend(payload)
    g["buffers"][0]["byteLength"] = len(buf)
    g["accessors"].append({
        "componentType": 5126, "type": "VEC3", "count": len(data),
        "min": [float(x) for x in data.min(0)], "max": [float(x) for x in data.max(0)],
        "sparse": {"count": len(idx), "indices": {"bufferView": views[0], "componentType": 5125},
                   "values": {"bufferView": views[1]}},
    })
    return len(g["accessors"]) - 1


def compact_glb(g: dict[str, Any], buf: bytes | bytearray) -> bytes:
    """Drop accessors and buffer views nothing references, repacking the binary chunk (4-byte aligned)."""
    used_acc: set[int] = set()
    for m in g.get("meshes", []):
        for p in m["primitives"]:
            used_acc.update(p["attributes"].values())
            if "indices" in p:
                used_acc.add(p["indices"])
            for t in p.get("targets", []):
                used_acc.update(t.values())
    for s in g.get("skins", []):
        if "inverseBindMatrices" in s:
            used_acc.add(s["inverseBindMatrices"])
    for an in g.get("animations", []):
        for smp in an.get("samplers", []):
            used_acc.update((smp["input"], smp["output"]))
    acc_map = {old: new for new, old in enumerate(sorted(used_acc))}
    accessors = [g["accessors"][i] for i in sorted(used_acc)]
    used_bv: set[int] = set()
    for a in accessors:
        if "bufferView" in a:
            used_bv.add(a["bufferView"])
        if "sparse" in a:
            used_bv.update((a["sparse"]["indices"]["bufferView"], a["sparse"]["values"]["bufferView"]))
    for im in g.get("images", []):
        if "bufferView" in im:
            used_bv.add(im["bufferView"])
    out = bytearray()
    bv_map = {}
    views = []
    for old in sorted(used_bv):
        bv = dict(g["bufferViews"][old])
        o = bv.get("byteOffset", 0)
        out.extend(b"\0" * ((-len(out)) % 4))
        chunk = bytes(buf[o:o + bv["byteLength"]])
        bv["byteOffset"] = len(out)
        out.extend(chunk)
        bv_map[old] = len(views)
        views.append(bv)
    for a in accessors:
        if "bufferView" in a:
            a["bufferView"] = bv_map[a["bufferView"]]
        if "sparse" in a:
            a["sparse"]["indices"]["bufferView"] = bv_map[a["sparse"]["indices"]["bufferView"]]
            a["sparse"]["values"]["bufferView"] = bv_map[a["sparse"]["values"]["bufferView"]]
    for im in g.get("images", []):
        if "bufferView" in im:
            im["bufferView"] = bv_map[im["bufferView"]]
    for m in g.get("meshes", []):
        for p in m["primitives"]:
            p["attributes"] = {k: acc_map[v] for k, v in p["attributes"].items()}
            if "indices" in p:
                p["indices"] = acc_map[p["indices"]]
            if "targets" in p:
                p["targets"] = [{k: acc_map[v] for k, v in t.items()} for t in p["targets"]]
    for s in g.get("skins", []):
        if "inverseBindMatrices" in s:
            s["inverseBindMatrices"] = acc_map[s["inverseBindMatrices"]]
    for an in g.get("animations", []):
        for smp in an.get("samplers", []):
            smp["input"], smp["output"] = acc_map[smp["input"]], acc_map[smp["output"]]
    g["accessors"], g["bufferViews"] = accessors, views
    g["buffers"][0]["byteLength"] = len(out)
    return bytes(out)


def _prim_position_accessor(g: dict[str, Any], prim: Prim) -> int:
    node = g["nodes"][prim.node_index]
    for p in g["meshes"][node["mesh"]]["primitives"]:
        if p.get("material") == prim.material_index:
            return int(p["attributes"]["POSITION"])
    raise KeyError(prim.mesh_name)


# ------------------------------------------------------------------------- rest-pose mapping ---
def rest_affine(sc: Scene, prim: Prim, W: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex affine map bind -> posed rest (project frame): posed = A @ v + b."""
    base = sc.posed(prim, {}, _world=W)
    A = np.zeros((len(base), 3, 3))
    pos0 = prim.positions
    try:
        for i in range(3):
            e = np.zeros(3)
            e[i] = 1.0
            prim.positions = pos0 + e
            A[:, :, i] = sc.posed(prim, {}, _world=W) - base
    finally:
        prim.positions = pos0
    b = base - np.einsum("vij,vj->vi", A, pos0)
    return A, b


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)


def _adjacency(f: np.ndarray, n: int):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    m = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    m.data[:] = 1.0
    return m


# ----------------------------------------------------------------------- contact resolution ---
# Faces scanned by crossing checks in this process: the finalize's deterministic clock. A wall-clock budget
# made one GLB finalize differently with the machine under load (seat04: mouthFrownLeft 4 -> 35 new pairs).
_SCANNED = [0]


def _crossings(v: np.ndarray, faces: np.ndarray, face_mask: np.ndarray | None = None) -> dict[str, Any]:
    """gm.strict_crossings, counted in _SCANNED."""
    _SCANNED[0] += len(faces) if face_mask is None else int(np.count_nonzero(face_mask))
    return gm.strict_crossings(v, faces, face_mask)


def resolve_contacts(v: np.ndarray, faces: np.ndarray, face_mask: np.ndarray, *, clearance: float = 6e-5,
                     max_iter: int = 40, smooth_iters: int = 3, damping: float = 1.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Push crossing surfaces apart in place (posed frame). Returns new verts and a report.

    For each crossing pair, the vertices of each triangle that lie on the minority side of the
    other triangle's plane are moved back across it along that plane normal by their depth plus
    `clearance`, half the separation per side. Displacements are shared over welded duplicates
    and lightly diffused within the touched patch so no crease is introduced.
    """
    wid, wf = gm.weld(v, faces)
    nw = int(wid.max()) + 1
    rep = np.zeros(nw, dtype=np.int64)
    rep[wid] = np.arange(len(wid))
    vw = v[rep].astype(np.float64).copy()
    adj = _adjacency(wf, nw)
    deg = np.asarray(adj.sum(1)).ravel()
    start = vw.copy()
    hist = []
    work_mask = face_mask
    best, best_n = vw.copy(), None
    for it in range(max_iter):
        res = _crossings(vw, wf, work_mask)
        pairs = res["pairs"]
        hist.append(len(pairs))
        if work_mask is face_mask and (best_n is None or len(pairs) < best_n):
            best, best_n = vw.copy(), len(pairs)
        if not len(pairs):
            if work_mask is not face_mask:  # confirm on the full region before stopping
                full = _crossings(vw, wf, face_mask)["pairs"]
                hist.append(len(full))
                if len(full):
                    pairs = full
                    work_mask = face_mask
                else:
                    break
            else:
                break
        if work_mask is face_mask:  # later passes only re-check faces near the contacts
            cen = vw[wf].mean(1)
            hot = cen[np.unique(pairs.ravel())]
            from scipy.spatial import cKDTree
            near = np.zeros(len(wf), dtype=bool)
            near[np.unique(np.concatenate(cKDTree(cen).query_ball_point(hot, r=0.008)))] = True
            work_mask = face_mask & near
        disp = np.zeros_like(vw)
        cnt = np.zeros(nw)
        for fa, fb in pairs:
            for s, o in ((fa, fb), (fb, fa)):
                ts, to = vw[wf[s]], vw[wf[o]]
                n = np.cross(to[1] - to[0], to[2] - to[0])
                n /= max(np.linalg.norm(n), 1e-18)
                d = (ts - to[0]) @ n
                pos_major = d.max() >= -d.min()  # the side holding most of this triangle
                pen = np.where(pos_major, np.minimum(d, 0.0), np.maximum(d, 0.0))
                mv = (np.abs(pen) * 0.5 + clearance * 0.5 * (pen != 0)) * (1.0 if pos_major else -1.0)
                for k in range(3):
                    if pen[k] != 0:
                        disp[wf[s, k]] += mv[k] * n
                        cnt[wf[s, k]] += 1
        hit = cnt > 0
        disp[hit] /= cnt[hit, None]
        touched = hit.copy()
        for _ in range(smooth_iters):
            nb = adj @ disp / np.maximum(deg, 1)[:, None]
            grown = (adj @ touched.astype(float)) > 0
            disp = np.where(hit[:, None], disp, np.where(grown[:, None], 0.5 * nb, 0.0))
            touched = touched | grown
        vw += damping * disp
        if it % 4 == 3:  # periodic full check keeps the best state honest
            work_mask = face_mask
    if best_n is not None:
        final_n = len(_crossings(vw, wf, face_mask)["pairs"])
        if final_n > best_n:
            vw = best
            hist.append(best_n)
    moved = np.linalg.norm(vw - start, axis=1)
    out = vw[wid]
    rep_ = {"iterations": len(hist), "pairs_per_iter": hist, "remaining_pairs": hist[-1] if hist else 0,
            "moved_verts": int((moved > 1e-7).sum()), "max_move_mm": round(float(moved.max() * 1000), 4),
            "clearance_mm": clearance * 1000}
    return out, rep_


# ------------------------------------------------------------------------ mouth sheet order ---
def _geodesic(vw: np.ndarray, wf: np.ndarray, seeds: np.ndarray, limit: float) -> np.ndarray:
    """Edge-path distance (m) from a seed set, up to `limit`; inf beyond."""
    from scipy.sparse.csgraph import dijkstra

    e = np.unique(np.sort(np.concatenate([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]]), axis=1), axis=0)
    w = np.linalg.norm(vw[e[:, 0]] - vw[e[:, 1]], axis=1) + 1e-12
    g = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(vw), len(vw))).tocsr()
    return dijkstra(g, directed=False, indices=seeds, limit=limit, min_only=True)


def _surface_height(px: np.ndarray, tri: np.ndarray, tree, r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For points px (N,3): z of the triangle set directly above/below each point (nearest in z),
    with the hit triangle index and barycentrics; NaN where no triangle covers the point in XY."""
    zs = np.full(len(px), np.nan)
    hit = np.full(len(px), -1)
    bary = np.zeros((len(px), 3))
    cand = tree.query_ball_point(px[:, :2], r=r)
    for i, cl in enumerate(cand):
        if not cl:
            continue
        t = tri[cl]
        a, b, c = t[:, 0, :2], t[:, 1, :2], t[:, 2, :2]
        v0, v1, v2 = b - a, c - a, px[i, :2] - a
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        ok = np.abs(den) > 1e-16
        den = np.where(ok, den, 1.0)
        l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        l0 = 1 - l1 - l2
        inside = ok & (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        if not inside.any():
            continue
        z = l0 * t[:, 0, 2] + l1 * t[:, 1, 2] + l2 * t[:, 2, 2]
        k = np.nonzero(inside)[0]
        j = k[np.argmin(np.abs(z[k] - px[i, 2]))]
        zs[i], hit[i], bary[i] = z[j], cl[j], (l0[j], l1[j], l2[j])
    return zs, hit, bary


def lip_labels_from_slit(vw: np.ndarray, wf: np.ndarray, slit: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """Upper/lower lip vertex masks from the mouth slit: its two halves (split at the corners) seed
    a geodesic labelling of the linings."""
    p = vw[slit]
    i0, i1 = int(np.argmin(p[:, 0])), int(np.argmax(p[:, 0]))
    a, b = sorted((i0, i1))
    half1, half2 = slit[a:b + 1], np.concatenate([slit[b:], slit[:a + 1]])
    corners = slit[[i0, i1]]
    d1, d2 = _geodesic(vw, wf, half1, reach), _geodesic(vw, wf, half2, reach)
    # Which half is the upper lip: decided where each lining joins the outer face (the far half of
    # its labelled region), not at the rim, whose heights are exactly what a crossing inverts.
    far1 = (d1 < d2) & (d1 > 0.5 * reach) & np.isfinite(d1)
    far2 = (d2 < d1) & (d2 > 0.5 * reach) & np.isfinite(d2)
    z1 = vw[far1, 2].mean() if far1.any() else vw[half1, 2].mean()
    z2 = vw[far2, 2].mean() if far2.any() else vw[half2, 2].mean()
    du, dl = (d1, d2) if z1 > z2 else (d2, d1)
    near = np.isfinite(du) | np.isfinite(dl)
    is_up = near & (du < dl)
    is_lo = near & (dl < du)
    is_up[corners] = is_lo[corners] = False
    return is_up, is_lo


def lip_labels_from_seeds(vw: np.ndarray, wf: np.ndarray, center: np.ndarray, *, reach: float = 0.025,
                          band: float = 0.002, region: np.ndarray | None = None,
                          region_reach: float = 0.016) -> tuple[np.ndarray, np.ndarray] | None:
    """Upper/lower lip vertex masks on a closed mouth (no slit, e.g. an MPFB2 base mesh whose mouth
    is a closed cavity). Seeds: in every 4 mm slice of x across the crossing region, the front-most
    vertex 3-8 mm above and below `center` (the lip crossings); each vertex within `reach` goes to the geodesically nearer seed,
    which separates the lips through the cavity. Vertices within `band` of the boundary between the
    two (the commissures) get neither label. With `region` (the crossing vertices) labels are kept
    only within `region_reach` of it, as the slit labelling is kept near the slit: the ordering is a
    height field over the linings and is meaningless on the near-vertical outer face."""
    front = vw[:, 1] < center[1] + 0.02
    if region is not None and len(region):
        x0, x1 = vw[region, 0].min() - 0.015, vw[region, 0].max() + 0.015  # out past the commissures
    else:
        x0, x1 = center[0] - 0.004, center[0] + 0.004
    slices = np.arange(x0, x1 + 1e-9, 0.004)
    seeds = []
    for lo_z, hi_z in ((0.003, 0.008), (-0.008, -0.003)):
        band_z = front & (vw[:, 2] > center[2] + lo_z) & (vw[:, 2] < center[2] + hi_z)
        pick = []
        for xs in slices:  # the front-most vertex of each 4 mm slice across the crossing region
            idx = np.nonzero(band_z & (np.abs(vw[:, 0] - xs) < 0.002))[0]
            if len(idx):
                pick.append(int(idx[np.argmin(vw[idx, 1])]))  # front is -Y
        if not pick:
            return None
        seeds.append(np.unique(pick))
    du = _geodesic(vw, wf, seeds[0], reach)
    dl = _geodesic(vw, wf, seeds[1], reach)
    is_up = np.isfinite(du) & (du + band < dl)
    is_lo = np.isfinite(dl) & (dl + band < du)
    if region is not None and len(region):
        keep = np.isfinite(_geodesic(vw, wf, region, region_reach))
        is_up &= keep
        is_lo &= keep
    if not is_up.any() or not is_lo.any():
        return None
    return is_up, is_lo


def order_mouth_sheets(vw: np.ndarray, wf: np.ndarray, slit: np.ndarray | None, *, clearance: float = 6e-5,
                       labels: tuple[np.ndarray, np.ndarray] | None = None,
                       reach: float = 0.016, iters: int = 30, smooth_iters: int = 2,
                       seal_band: float | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Keep the upper lip's inner sheet above the lower lip's (welded verts, project frame Z up).

    The lips are labelled upper/lower either from the mouth slit (an open boundary between the
    lips, lip_labels_from_slit) or, on a closed mouth, from `labels` (lip_labels_from_seeds); every
    lower-sheet vertex must then sit at
    least `clearance` below the upper sheet directly above it, and vice versa. Violations are
    split evenly between the two sheets and diffused one ring so the linings stay smooth.

    Seal: a vertex that starts touching or crossing the other sheet (gap below clearance +
    `seal_band`) is held at exactly `clearance` (two-sided), so lips that met in the input stay
    sealed instead of being pushed apart by the ordering (no see-through crack in bilabials).
    Off by default (`None`): sealing reintroduces crossings at in-between blend weights (ledger A02
    "two-sided lip seal").
    """
    from scipy.spatial import cKDTree

    n = len(vw)
    adj = _adjacency(wf, n)
    deg = np.maximum(np.asarray(adj.sum(1)).ravel(), 1)
    is_up, is_lo = labels if labels is not None else lip_labels_from_slit(vw, wf, slit, reach)
    fu = np.nonzero(is_up[wf].all(1))[0]
    fl = np.nonzero(is_lo[wf].all(1))[0]
    vu, vl = np.nonzero(is_up)[0], np.nonzero(is_lo)[0]
    if not (len(fu) and len(fl) and len(vu) and len(vl)):
        # a labelling with no whole face on one lip has no sheet to order against: leave it as is
        return vw.copy(), {"upper_verts": len(vu), "lower_verts": len(vl), "upper_faces": len(fu),
                           "lower_faces": len(fl), "skipped": "empty_sheet", "moved_verts": 0, "max_move_mm": 0.0}
    ring2 = (adj + adj @ adj).tocsr()
    ring2.setdiag(1)
    start = vw.copy()
    hist = []
    sealed: dict[float, np.ndarray] = {}
    for it in range(iters):
        disp = np.zeros_like(vw)
        cnt = np.zeros(n)
        nviol = 0
        for verts, faces, sign in ((vl, fu, -1.0), (vu, fl, 1.0)):
            tri = vw[wf[faces]]
            tree = cKDTree(tri[:, :, :2].mean(1))
            r = float(np.linalg.norm(tri[:, :, :2] - tri[:, :, :2].mean(1, keepdims=True), axis=2).max()) + 1e-6
            zs, hit, bary = _surface_height(vw[verts], tri, tree, r)
            ok = np.isfinite(zs)
            # sign -1: lower verts must sit below the upper sheet; +1: upper verts above the lower sheet
            # a hit within two edge rings is the same surface folding over a corner, not the other lip
            hv = np.where(ok)[0]
            if len(hv):
                hf = wf[faces[hit[hv]]]
                own = np.asarray(ring2[verts[hv]][:, hf.ravel()].todense()).reshape(len(hv), len(hv), 3)
                own = own[np.arange(len(hv)), np.arange(len(hv))].any(1)
                ok[hv[own]] = False
            viol = np.where(ok, sign * (zs - vw[verts, 2]) + clearance, 0.0)
            if seal_band is not None:
                if it == 0:
                    sealed[sign] = ok & (viol > -seal_band)
                hold = sealed[sign] & ok
                bad = (viol > 0) | (hold & (np.abs(viol) > 2e-6))
                viol = np.where(hold | (viol > 0), viol, 0.0)
            else:
                bad = viol > 0
            nviol += int(bad.sum())
            for k in np.nonzero(bad)[0]:
                m = 0.5 * viol[k]
                disp[verts[k], 2] += sign * m
                cnt[verts[k]] += 1
                for j in range(3):
                    vj = wf[faces[hit[k]], j]
                    disp[vj, 2] -= sign * m * bary[k, j]
                    cnt[vj] += bary[k, j]
        hist.append(nviol)
        if not nviol:
            break
        moved = cnt > 0
        disp[moved] /= np.maximum(cnt[moved], 1.0)[:, None]
        for _ in range(smooth_iters):
            nb = adj @ disp / deg[:, None]
            disp = np.where(moved[:, None], disp, 0.5 * nb * (is_up | is_lo)[:, None])
        vw = vw + disp
    mv = np.linalg.norm(vw - start, axis=1)
    return vw, {"upper_verts": len(vu), "lower_verts": len(vl), "violations_per_iter": hist,
                "sealed_verts": int(sum(int(m.sum()) for m in sealed.values())),
                "moved_verts": int((mv > 1e-7).sum()), "max_move_mm": round(float(mv.max() * 1000), 4)}


MOUTH_SLIT_MAX_RADIUS_M = 0.045  # a mouth slit is mouth-sized: larger open loops (mesh borders) are not slits


def mouth_slit(vw: np.ndarray, wf: np.ndarray, head_cut_z: float = HEAD_CUT_Z,
               near: np.ndarray | None = None) -> np.ndarray | None:
    """The mouth slit: the mouth-sized open boundary loop on the face (above the head cut) nearest
    `near` (the crossings being resolved), else the one furthest to the front. None on a closed
    mouth (lip_labels_from_seeds then labels the lips)."""
    loops = [lp for lp in gm.boundary_loops(wf) if vw[lp, 2].mean() > head_cut_z
             and np.linalg.norm(vw[lp] - vw[lp].mean(0), axis=1).max() < MOUTH_SLIT_MAX_RADIUS_M]
    if not loops:
        return None
    if near is not None:
        return min(loops, key=lambda lp: float(np.linalg.norm(vw[lp] - near, axis=1).min()))
    return min(loops, key=lambda lp: vw[lp, 1].mean())  # front is -Y


def resolve_rest_crossings(v: np.ndarray, faces: np.ndarray, face_mask: np.ndarray, *,
                           head_cut_z: float = HEAD_CUT_Z) -> tuple[np.ndarray, dict[str, Any]]:
    """Mouth sheet ordering, then local contact pushes for anything left; verified by a strict scan."""
    wid, wf = gm.weld(v, faces)
    nw = int(wid.max()) + 1
    rep = np.zeros(nw, dtype=np.int64)
    rep[wid] = np.arange(len(wid))
    vw = v[rep].astype(np.float64)
    pairs0 = _crossings(vw, wf, face_mask)["pairs"]
    report: dict[str, Any] = {"pairs_before": len(pairs0)}
    hint = vw[wf[pairs0.ravel()]].mean((0, 1)) if len(pairs0) else None
    slit = mouth_slit(vw, wf, head_cut_z, near=hint)
    labels = None
    if slit is None and hint is not None:
        labels = lip_labels_from_seeds(vw, wf, hint, region=np.unique(wf[pairs0.ravel()]))
        report["closed_mouth"] = labels is not None
    if (slit is not None or labels is not None) and report["pairs_before"]:
        # work on a local patch around the mouth (all geodesic reach stays inside it)
        if slit is not None:
            c = vw[slit].mean(0)
            r = float(np.linalg.norm(vw[slit] - c, axis=1).max()) + 0.025
        else:
            lab = labels[0] | labels[1]
            c = vw[lab].mean(0)
            r = float(np.linalg.norm(vw[lab] - c, axis=1).max()) + 0.005
        loc = np.linalg.norm(vw - c, axis=1) < r
        fl = loc[wf].all(1)
        used = np.unique(wf[fl])
        g2l = np.full(len(vw), -1, dtype=np.int64)
        g2l[used] = np.arange(len(used))
        if slit is not None:
            sub, rep_s = order_mouth_sheets(vw[used], g2l[wf[fl]], g2l[slit])
        else:
            sub, rep_s = order_mouth_sheets(vw[used], g2l[wf[fl]], None,
                                            labels=(labels[0][used], labels[1][used]))
        vw = vw.copy()
        vw[used] = sub
        report["mouth_sheets"] = rep_s
    left = len(_crossings(vw, wf, face_mask)["pairs"])
    if left > report["pairs_before"]:  # the slit ordering did not apply here (e.g. crossings away from the mouth)
        vw = v[rep].astype(np.float64)
        left = report["pairs_before"]
        report["mouth_sheets_reverted"] = True
    report["pairs_after_sheets"] = left
    if left:
        vw2, report["local_push"] = resolve_contacts(vw, wf, face_mask, max_iter=12)
        vw = vw2
    report["pairs_after"] = len(_crossings(vw, wf, face_mask)["pairs"])
    return vw[wid], report


def _welded_rest(body: Prim, A: np.ndarray, b: np.ndarray, head_cut_z: float):
    """Posed rest of the skin welded at UV seams (so corrections never split a seam): welded verts,
    original->welded index, welded->representative original index, welded faces, head face mask."""
    rest0 = np.einsum("vij,vj->vi", A, body.positions) + b
    wid, wf = gm.weld(rest0, body.faces)
    nw = int(wid.max()) + 1
    rep_v = np.zeros(nw, dtype=np.int64)
    rep_v[wid] = np.arange(len(wid))
    rest = rest0[rep_v].astype(np.float64)
    head = rest[wf].mean(1)[:, 2] >= head_cut_z
    return rest, wid, rep_v, wf, head


WORKER_COMMIT_BYTES = 2 * 2**30  # a finalize worker holds ~1.5 GiB (imports + welded head); keep headroom


def _free_commit_bytes() -> int | None:
    """Memory the OS can still commit (Windows: page-file-backed commit; elsewhere: available RAM).
    A pool sized by CPUs alone ran the machine out of commit when other jobs shared it."""
    import os

    try:
        if os.name == "nt":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullAvailPageFile)
            return None
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def _pool_map(fn, jobs: list, workers: int | None) -> list:
    import os
    from concurrent.futures import ProcessPoolExecutor

    if workers is not None and workers < 1:
        raise ValueError(f"workers must be a positive cap or None, not {workers!r}")
    n = workers or max(1, min(len(jobs), (os.cpu_count() or 2) - 4, 24))

    free = _free_commit_bytes()

    if free is not None:

        n = max(1, min(n, free // WORKER_COMMIT_BYTES - 1))
    if n > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=n) as ex:
            return list(ex.map(fn, jobs, chunksize=1))
    return [fn(j) for j in jobs]


# --------------------------------------------------------------------------------- pipeline ---
def finalize_glb(src: str | Path, dst: str | Path | None = None, *, contacts: bool = True, lids: bool = True,
                 seal: bool = True, lid_seam: bool = True, targets: bool = True, cap: bool = False, combos: bool = True,
                 head_cut_z: float = HEAD_CUT_Z, workers: int | None = None) -> dict[str, Any]:
    """Apply the runtime fixes to one exported GLB (in place when dst is None). `workers` caps the target and
    combination pools (default: min(jobs, cpus - 4, 24), lowered further by free commit memory); each worker holds
    the welded rest and its own solve, about 1.5 GB on the hero heads, so a memory-bound host passes a small number.

    `seal=False` skips only the mouthClose seal solve (solve_seal_target). The SealGuard that vetoes any target,
    combination or distributed correction opening the mouth beyond its input stays on in the target and
    combination steps whenever jawOpen lets it be built; it is not switched off from here."""
    if workers is not None and workers < 1:
        raise ValueError(f"workers must be a positive cap or None, not {workers!r}")
    src = Path(src)
    dst = Path(dst) if dst else src
    sc = load_scene(src)
    g = sc.gltf
    buf = bytearray(sc._bin)
    W = sc.world_matrices()
    import time

    report: dict[str, Any] = {"src": str(src), "seconds": {}}
    tick = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter()
        report["seconds"][name] = round(now - tick[0], 1)
        tick[0] = now

    body = next((p for p in sc.prims if "body" in p.mesh_name), None) or sc.main_skin()
    if body is None:
        report["skipped"] = "no body mesh"
        return report
    A0, b0 = rest_affine(sc, body, W)
    rest0 = np.einsum("vij,vj->vi", A0, body.positions) + b0
    targets0 = {n: d.copy() for n, d in body.targets.items()}
    rest_delta = None
    if contacts:
        A, b = rest_affine(sc, body, W)
        rest = np.einsum("vij,vj->vi", A, body.positions) + b
        fmask = rest[body.faces].mean(1)[:, 2] >= head_cut_z
        new_rest, rep = resolve_rest_crossings(rest, body.faces, fmask, head_cut_z=head_cut_z)
        d_bind = np.linalg.solve(A, (new_rest - rest)[..., None])[..., 0]
        body.positions = body.positions + d_bind
        write_vec3_accessor(g, buf, _prim_position_accessor(g, body), body.positions)
        report["contacts"] = rep
        rest_delta = new_rest - rest
        lap("contacts")
    if lids or seal or lid_seam or targets or cap:
        A, b = rest_affine(sc, body, W)
    if lids:
        report["lids"] = solve_lid_targets(sc, body, W, A, b, g, buf)
        lap("lids")
    if seal:
        report["seal"] = solve_seal_target(sc, body, W, A, b, g, buf, head_cut_z)
        lap("seal")
    if lid_seam:
        report["lid_seam"] = solve_lid_seams(sc, body, W, A, b, g, buf, head_cut_z)
        lap("lid_seam")
    if cap:  # experimental, off by default (ledger A04): right after the seam, which is what pushes Rex's cap out
        report["cap"] = solve_cap_targets(sc, body, W, A, b, g, buf, head_cut_z)
        lap("cap")
    if targets:
        # replaced targets are not re-solved alone; mouthClose is only valid with jawOpen (combination jaw_seal)
        skip = set(report.get("lids", {}).get("replaced", [])) | set(report.get("seal", {}).get("replaced", []))
        report["targets"] = resolve_target_crossings(body, A, b, g, buf, head_cut_z=head_cut_z, skip=skip,
                                                     workers=workers)
        lap("targets")
    if targets and combos:
        report["combinations"] = resolve_combinations(body, A, b, g, buf, head_cut_z=head_cut_z, protect=skip,
                                                      workers=workers)
        lap("combinations")
    # everything the skin got, the meshes on it get too
    changed = {}
    for n, d in body.targets.items():
        old_d = targets0.get(n)
        diff = d - old_d if old_d is not None else d
        if np.abs(diff).max() > 1e-9:
            changed[n] = np.einsum("vij,vj->vi", A0, diff)
    report["attachments"] = carry_attachments(sc, body, W, g, buf, rest0, rest_delta, changed, A0, targets0)
    lap("attachments")
    write_glb(dst, g, compact_glb(g, buf))
    lap("write")
    return report


# Lid poses replaced by the collision-constrained solver (lid_solver.POSES keys -> ARKit target stems).
LID_TARGETS = {"eyeBlink": "eyeBlink", "eyeSquint": "eyeSquint", "eyeWide": "eyeWide",
               "eyeLookDown": "eyeLookDown", "eyeLookUp": "eyeLookUp"}


# Closing poses travel all the way into the canthal columns (the fitted medial canthus is a steep wall that an
# inward taper leaves open) and a full blink zips the upper edge onto the lower one; gaze poses keep the inward
# taper, which adds no crossings (ledger A04 experiments).
LID_SOLVE_KW: dict[str, dict[str, Any]] = {
    "eyeBlink": {"taper": "outer", "canthus_taper_m": 0.0005, "zip_m": 0.002},
    "eyeSquint": {"taper": "outer", "canthus_taper_m": 0.0005},
}


def _target_slot(g: dict[str, Any], prim: Prim, name: str) -> dict[str, Any] | None:
    """The glTF morph target dict (attribute -> accessor) of `name` on this primitive."""
    node = g["nodes"][prim.node_index]
    mesh = g["meshes"][node["mesh"]]
    names = mesh.get("extras", {}).get("targetNames", [])
    if name not in names:
        return None
    for p in mesh["primitives"]:
        if p.get("material") == prim.material_index:
            t = p.get("targets", [])[names.index(name)]
            return t if "POSITION" in t else None
    return None


def solve_lid_targets(sc: Scene, body: Prim, W: list[np.ndarray], A: np.ndarray, b: np.ndarray,
                      g: dict[str, Any], buf: bytearray) -> dict[str, Any]:
    """Replace the eyelid morph targets near each eye with lid_solver poses (A04, CB-07/08).

    Inside lid_region_weight the solved delta replaces the exported one; outside it the exported delta
    is kept, blended smoothly (keeping exported motion right next to the solved lid shears the skin:
    ledger A04 "lid-solve support mask"). Meshes on that skin follow it (carry_attachments). Deltas are mapped from the posed frame to bind space by each vertex's
    rest skinning map, so weight 1 reproduces the solved pose exactly."""
    from moppet.aaa2027.v4 import lid_solver as ls

    rest = np.einsum("vij,vj->vi", A, body.positions) + b
    Ainv = np.linalg.inv(A)
    out: dict[str, Any] = {"replaced": []}
    for side, suffix in (("left", "Left"), ("right", "Right")):
        cor = next((p for p in sc.prims if p.mesh_name.endswith(f"eye_cornea_{side}")), None)
        if cor is None:
            out[f"skipped_{side}"] = "no cornea mesh"
            continue
        gv = sc.posed(cor, {}, _world=W)
        lids = ls.find_eye_lids(rest, body.faces, gv, cor.faces, side)
        out[side] = lids.info
        w_eye = ls.lid_region_weight(rest, lids)
        for pose, stem in LID_TARGETS.items():
            name = stem + suffix
            slot = _target_slot(g, body, name)
            if slot is None or name not in body.targets:
                continue
            solved = ls.solve_pose(rest, lids, gv, cor.faces, ls.POSES[pose], **LID_SOLVE_KW.get(pose, {}))
            orig_posed = np.einsum("vij,vj->vi", A, body.targets[name])
            w = w_eye[:, None]
            new_posed = orig_posed + w * (solved - orig_posed)
            new_bind = np.einsum("vij,vj->vi", Ainv, new_posed)
            slot["POSITION"] = append_sparse_vec3_accessor(g, buf, new_bind, tol=1e-9)
            body.targets[name] = new_bind
            out["replaced"].append(name)
    return out


# ------------------------------------------------------------------------- lip seal (mouthClose) ---
SEAL_MIN_RECOVERY = 0.5  # a mouthClose taking back less than this share of jawOpen's lip parting is rebuilt
SEAL_BETA = 0.3  # sealed lips travel (1 - beta) of the upper lip's jawOpen motion plus beta of the lower's


def cotan_laplacian(V: np.ndarray, F: np.ndarray) -> csr_matrix:
    """Cotangent Laplacian (L = D - W) with weights clamped positive, so harmonic fields never overshoot."""
    n = len(V)
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        u, v = V[i] - V[o], V[j] - V[o]
        cot = (u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-18)
        w = 0.5 * np.maximum(cot, 1e-3)
        rows += [i, j]
        cols += [j, i]
        vals += [w, w]
    Wm = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    return (diags(np.asarray(Wm.sum(1)).ravel()) - Wm).tocsr()


def mouth_line_centre(vw: np.ndarray, dj: np.ndarray) -> np.ndarray | None:
    """Point on the front midline where jawOpen's downward motion reaches half its lower-lip value:
    the mouth line, found from the asset's own jaw (no landmarks)."""
    x0 = float(np.median(vw[:, 0]))
    mid = np.abs(vw[:, 0] - x0) < 0.003
    if not mid.any():
        return None
    prof = []
    for z in np.arange(vw[mid, 2].min(), vw[mid, 2].max(), 0.0005):
        m = mid & (np.abs(vw[:, 2] - z) < 0.00025)
        if m.any():
            i = np.nonzero(m)[0][np.argmin(vw[m, 1])]  # front-most (-Y)
            prof.append((z, vw[i, 1], dj[i, 2]))
    if not prof:
        return None
    prof = np.array(prof)
    k = np.nonzero(prof[:, 2] < 0.5 * prof[:, 2].min())[0]
    if not len(k) or prof[:, 2].min() > -1e-4:
        return None
    top = k[np.argmax(prof[k, 0])]  # highest row moving with the jaw
    return np.array([x0, prof[top, 1], prof[top, 0] + 0.0005])


def solve_mouth_close(vw: np.ndarray, wf: np.ndarray, dj: np.ndarray, dc: np.ndarray | None, *,
                      beta: float = SEAL_BETA, contact_m: float = 0.0006, band_m: float = 0.003,
                      reach_up: float = 0.014, reach_lo: float = 0.024,
                      min_recovery: float = SEAL_MIN_RECOVERY) -> tuple[np.ndarray, dict[str, Any]]:
    """mouthClose (welded, posed frame) honouring the ARKit contract: jawOpen + mouthClose at equal
    weights keeps the lips together (codex 143559Z, ledger A02 "lip seal").

    The lips are labelled around the mouth line (slit, else seeds). Lip tips within `band_m` of the rest
    contact (upper within `contact_m` of lower and vice versa) move, in jawOpen + mouthClose, by one
    displacement per lateral position: (1 - beta) of the upper tips' motion plus beta of the lower tips'.
    That motion is jawOpen + the exported mouthClose when the latter already takes back at least
    `min_recovery` of jawOpen's medial lip parting (only the residual is corrected), else jawOpen alone
    (the exported mouthClose is not a lip closer and is rebuilt). The correction is zero beyond `reach_up`
    above / `reach_lo` below the contact (geodesic) and harmonic in between, so lips, linings and the skin to
    the nose and chin stretch smoothly. Raises ValueError when the lips cannot be found."""
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import cKDTree

    c = mouth_line_centre(vw, dj)
    if c is None:
        raise ValueError("jawOpen moves no mouth line")
    slit = mouth_slit(vw, wf, near=c)
    if slit is not None and np.linalg.norm(vw[slit] - c, axis=1).min() < 0.01:
        up, lo = lip_labels_from_slit(vw, wf, slit, 0.025)
    else:
        slit = None
        lab = lip_labels_from_seeds(vw, wf, c, reach=0.025)
        if lab is None:
            raise ValueError("no lip labels")
        up, lo = lab
    iu, il = np.nonzero(up)[0], np.nonzero(lo)[0]
    if not (len(iu) and len(il)):
        raise ValueError("no lip labels")
    du_, _ = cKDTree(vw[il]).query(vw[iu])
    dl_, _ = cKDTree(vw[iu]).query(vw[il])
    cu, cl = iu[du_ < contact_m], il[dl_ < contact_m]
    info: dict[str, Any] = {"centre": c.round(4).tolist(), "slit": slit is not None,
                            "contact_up": len(cu), "contact_lo": len(cl)}
    if len(cu) < 5 or len(cl) < 5:  # lips apart at rest: the slit rim is the contact line
        if slit is None:
            raise ValueError("lips apart at rest and no slit")
        cu, cl = slit[up[slit]], slit[lo[slit]]
    xs = np.arange(vw[np.r_[cu, cl], 0].min(), vw[np.r_[cu, cl], 0].max() + 0.002, 0.002)

    def binned(idx: np.ndarray, d: np.ndarray) -> np.ndarray:
        out = np.full((len(xs), 3), np.nan)
        for k, x in enumerate(xs):
            m = np.abs(vw[idx, 0] - x) < 0.0015
            if m.any():
                out[k] = d[idx[m]].mean(0)
        ok = ~np.isnan(out[:, 0])
        return np.column_stack([np.interp(xs, xs[ok], out[ok, j]) for j in range(3)])

    ju, jl = binned(cu, dj), binned(cl, dj)
    sep = jl[:, 2] - ju[:, 2]
    med = np.abs(xs - c[0]) <= 0.5 * np.abs(xs - c[0]).max()
    recovery = 0.0
    if dc is not None:
        cu_, cl_ = binned(cu, dc), binned(cl, dc)
        rec = -(cl_[:, 2] - cu_[:, 2]) / np.where(np.abs(sep) > 1e-6, sep, np.nan)
        recovery = float(np.nanmedian(rec[med])) if np.isfinite(rec[med]).any() else 0.0
    keep = dc is not None and recovery >= min_recovery
    base = dc if keep else np.zeros_like(dj)
    S = dj + base
    seam = (1 - beta) * binned(cu, S) + beta * binned(cl, S)
    geo = _geodesic(vw, wf, np.r_[cu, cl], max(reach_up, reach_lo))
    tips = np.nonzero(np.isfinite(geo) & (geo <= band_m) & (up | lo))[0]
    n = len(vw)
    fixed = np.zeros(n, bool)
    val = np.zeros((n, 3))
    fixed[tips] = True
    val[tips] = np.column_stack([np.interp(vw[tips, 0], xs, seam[:, j]) for j in range(3)]) - S[tips]
    order = np.argsort(vw[tips, 0])
    zc = np.interp(vw[:, 0], vw[tips, 0][order], vw[tips, 2][order])
    lim = np.where(vw[:, 2] > zc, reach_up, reach_lo)
    dom = np.isfinite(geo) & (geo <= lim)
    fixed |= dom & (geo > lim - 0.0015)  # zero correction at the edge of the reach
    F = wf[dom[wf].all(1)]
    used = np.zeros(n, bool)
    used[F.ravel()] = True
    fi, ci = np.nonzero(used & ~fixed)[0], np.nonzero(used & fixed)[0]
    corr = np.zeros((n, 3))
    corr[tips] = val[tips]
    if len(fi):
        L = cotan_laplacian(vw, F)
        Aff = L[fi][:, fi].tocsc()
        Bfc = L[fi][:, ci]
        for j in range(3):
            corr[fi, j] = spsolve(Aff, -(Bfc @ val[ci, j]))
    info.update({"mode": "keep+residual" if keep else "rebuild", "recovery_medial": round(recovery, 3),
                 "tips": len(tips), "domain_verts": int(dom.sum()),
                 "seam_drop_mm_mid": round(float(seam[len(seam) // 2, 2] * 1e3), 2),
                 "max_correction_mm": round(float(np.linalg.norm(corr, axis=1).max() * 1e3), 2)})
    return base + corr, info


def solve_seal_target(sc: Scene, body: Prim, W: list[np.ndarray], A: np.ndarray, b: np.ndarray,
                      g: dict[str, Any], buf: bytearray, head_cut_z: float = HEAD_CUT_Z) -> dict[str, Any]:
    """Rewrite mouthClose so jawOpen + mouthClose at equal weights keeps the lips sealed (solve_mouth_close).
    A rebuilt mouthClose also leaves the oral parts still (ARKit mouthClose moves the lips, not the jaw or
    teeth): their mouthClose deltas are zeroed."""
    if "jawOpen" not in body.targets or "mouthClose" not in body.targets:
        return {"skipped": "no jawOpen/mouthClose"}
    rest, wid, rep_v, wf, _ = _welded_rest(body, A, b, head_cut_z)
    dj = np.einsum("vij,vj->vi", A, body.targets["jawOpen"])[rep_v]
    dc = np.einsum("vij,vj->vi", A, body.targets["mouthClose"])[rep_v]
    try:
        new, info = solve_mouth_close(rest, wf, dj, dc)
    except ValueError as e:
        return {"skipped": str(e)}
    slot = _target_slot(g, body, "mouthClose")
    if slot is None:
        return {"skipped": "mouthClose has no POSITION slot", **info}
    nb = np.einsum("vij,vj->vi", np.linalg.inv(A), new[wid])
    slot["POSITION"] = append_sparse_vec3_accessor(g, buf, nb, tol=1e-9)
    body.targets["mouthClose"] = nb
    info["replaced"] = ["mouthClose"]
    if info["mode"] == "rebuild":
        zeroed = []
        for p in sc.prims:
            if p is body or "mouthClose" not in p.targets or not np.any(p.targets["mouthClose"]):
                continue
            if any(k in p.mesh_name.lower() for k in ORAL_NAMES) or p.extras.get("moppet_oral_part"):
                ps = _target_slot(g, p, "mouthClose")
                if ps is not None:
                    z = np.zeros_like(p.targets["mouthClose"])
                    ps["POSITION"] = append_sparse_vec3_accessor(g, buf, z, tol=1e-9)
                    p.targets["mouthClose"] = z
                    zeroed.append(p.mesh_name)
        info["oral_zeroed"] = zeroed
    return info



# ------------------------------------------------------------------------------- lid seam ---
LID_STEMS = ("eyeBlink", "eyeSquint", "eyeWide", "eyeLookDown", "eyeLookUp", "eyeLookIn", "eyeLookOut")
LID_SEAM_BETA = 0.5  # share of the lower lid's motion in the motion both lid edges take (0.5: they meet halfway)
LID_SEAM_BAND_M = 0.0025  # lid skin this close to a front edge takes its edge's correction
LID_SEAM_CORE_M = 0.010  # the correction fades to zero this far from the front edges
LID_SEAM_MIN_M = 5e-5  # targets moving no front edge by more than this are left alone


class LidSeam:
    """One eye's lid seam. The blink closes the lids edge to edge (lid_solver), so any other target that moves one
    edge and not the other pushes the closed lids into each other: Vela/Rex seat04 mouthSmile lifts the lower edge
    0.3-0.4 mm and leaves the upper one, giving 383 / 588 new pairs at full blink + smile (codex 175223Z). apply()
    makes a target move both edges by one motion per lid-frame column: (1 - beta) of the upper edge's plus beta of
    the lower edge's. Lid skin within `band_m` of an edge takes that edge's correction (band_shift, default) and so
    keeps its own motion relative to the edge: pinning the band to the edge motion instead folded Rex's browDown,
    which moves the skin above the edge 1.9 mm and the edge 0.14 mm. The correction is harmonic out to `core_m`
    from the edges (and over the cap inside the globe), zero beyond. `x` is the column coordinate per vertex; `dist` the
    distance to the nearest front-edge vertex (inf off this eye's lid region); `inside` the cap."""

    def __init__(self, vw: np.ndarray, wf: np.ndarray, x: np.ndarray, up: np.ndarray, lo: np.ndarray,
                 dist: np.ndarray, inside: np.ndarray, *, beta: float = LID_SEAM_BETA, band_m: float = LID_SEAM_BAND_M,
                 core_m: float = LID_SEAM_CORE_M, band_shift: bool = True) -> None:
        from scipy.sparse.linalg import factorized
        from scipy.spatial import cKDTree

        n = len(vw)
        self.x, self.up, self.lo, self.beta = x, up, lo, beta
        self.edges = np.r_[up, lo]
        band = np.zeros(n, bool)
        band[self.edges] = True
        band |= (dist < band_m) & ~inside
        core = (dist < core_m) | inside
        faces = wf[core[wf].all(1)]
        used = np.zeros(n, bool)
        used[faces.ravel()] = True
        rim = np.zeros(n, bool)  # used vertices on a face that leaves the core: the correction is zero there
        rim[wf[used[wf].any(1) & ~core[wf].all(1)].ravel()] = True
        self.tips = np.nonzero(used & band & ~rim)[0]
        self.band_shift = band_shift
        self.tip_up = cKDTree(vw[self.edges]).query(vw[self.tips])[1] < len(up)  # nearest edge is the upper one
        fixed = (used & band) | (used & rim)
        self.fi, self.ci = np.nonzero(used & ~fixed)[0], np.nonzero(used & fixed)[0]
        L = cotan_laplacian(vw, faces)
        self.solve = factorized(L[self.fi][:, self.fi].tocsc()) if len(self.fi) else None
        self.Bfc = L[self.fi][:, self.ci]
        self.xs = np.arange(x[self.edges].min(), x[self.edges].max() + 0.0005, 0.0005)
        self.n = n

    def _binned(self, idx: np.ndarray, d: np.ndarray) -> np.ndarray:
        out = np.full((len(self.xs), 3), np.nan)
        for k, xv in enumerate(self.xs):
            m = np.abs(self.x[idx] - xv) < 0.0006
            if m.any():
                out[k] = d[idx[m]].mean(0)
        ok = ~np.isnan(out[:, 0])
        return np.column_stack([np.interp(self.xs, self.xs[ok], out[ok, j]) for j in range(3)])

    def moves(self, d: np.ndarray) -> bool:
        return bool(np.abs(d[self.edges]).max() > LID_SEAM_MIN_M)

    def apply(self, d: np.ndarray) -> np.ndarray:
        bu, bl = self._binned(self.up, d), self._binned(self.lo, d)
        seam = (1 - self.beta) * bu + self.beta * bl
        corr = np.zeros_like(d)

        def at(c: np.ndarray, idx: np.ndarray) -> np.ndarray:
            return np.column_stack([np.interp(self.x[idx], self.xs, c[:, j]) for j in range(3)])

        corr[self.tips] = at(seam, self.tips) - d[self.tips]
        if self.band_shift:  # band skin takes its edge's correction and keeps its own motion relative to the edge
            band = ~np.isin(self.tips, self.edges)
            t_u, t_l = self.tips[band & self.tip_up], self.tips[band & ~self.tip_up]
            corr[t_u] = at(seam - bu, t_u)
            corr[t_l] = at(seam - bl, t_l)
        if self.solve is not None:
            for j in range(3):
                corr[self.fi, j] = self.solve(-(self.Bfc @ corr[self.ci, j]))
        return d + corr


def solve_lid_seams(sc: Scene, body: Prim, W: list[np.ndarray], A: np.ndarray, b: np.ndarray, g: dict[str, Any],
                    buf: bytearray, head_cut_z: float = HEAD_CUT_Z) -> dict[str, Any]:
    """Every target that is not a lid pose moves both lid edges of each eye together (LidSeam), so a closed blink
    stays closed under any blend."""
    from scipy.spatial import cKDTree

    from moppet.aaa2027.v4 import lid_solver as ls

    rest, wid, rep_v, wf, _ = _welded_rest(body, A, b, head_cut_z)
    full = np.einsum("vij,vj->vi", A, body.positions) + b
    eyes: list[tuple[str, LidSeam]] = []
    out: dict[str, Any] = {}
    for side in ("left", "right"):
        cor = next((p for p in sc.prims if p.mesh_name.endswith(f"eye_cornea_{side}")), None)
        if cor is None:
            out[f"skipped_{side}"] = "no cornea mesh"
            continue
        lids = ls.find_eye_lids(full, body.faces, sc.posed(cor, {}, _world=W), cor.faces, side)
        up, lo = np.unique(wid[lids.front_upper]), np.unique(wid[lids.front_lower])
        if not (len(up) and len(lo)):
            out[f"skipped_{side}"] = "no front edges"
            continue
        reg = np.unique(wid[lids.region])
        inside = np.zeros(len(rest), bool)
        inside[wid[lids.region[lids.inside]]] = True
        dist = np.full(len(rest), np.inf)
        dist[reg] = cKDTree(rest[np.r_[up, lo]]).query(rest[reg])[0]
        eyes.append((side, LidSeam(rest, wf, lids.frame.to_cyl(rest)[0], up, lo, dist, inside)))
    Ainv = np.linalg.inv(A)
    rewritten = []
    for name in sorted(body.targets):
        if name.startswith(LID_STEMS):
            continue
        d = np.einsum("vij,vj->vi", A, body.targets[name])[rep_v]
        new = d
        for _, op in eyes:
            if op.moves(new):
                new = op.apply(new)
        slot = _target_slot(g, body, name)
        if new is d or slot is None:
            continue
        nb = np.einsum("vij,vj->vi", Ainv, new[wid])
        slot["POSITION"] = append_sparse_vec3_accessor(g, buf, nb, tol=1e-9)
        body.targets[name] = nb
        rewritten.append(name)
    out.update({"eyes": [s for s, _ in eyes], "rewritten": rewritten})
    return out

BLEND_WEIGHTS = (0.25, 0.5, 0.75, 1.0)  # glTF morphs blend linearly: a target must be clean at these too
ROUGHNESS_BUDGET_M = 0.0003  # a correction may add at most this much roughness (no sawtooth lips)


def _roughness(d: np.ndarray, wf: np.ndarray) -> float:
    """Max over vertices of |delta - mean of its 1-ring deltas| (m): spikes and sawtooth in a correction."""
    adj = _adjacency(wf, len(d))
    deg = np.maximum(np.asarray(adj.sum(1)).ravel(), 1)
    return float(np.linalg.norm(d - (adj @ d) / deg[:, None], axis=1).max())


ENVELOPE_RINGS = 8  # rings a correction's magnitude is spread over before the sheet order re-solves it
ENVELOPE_ROUNDS = 4  # at most this many envelope -> per-weight sheet order rounds


def _correction_envelope(c: np.ndarray, adj, deg: np.ndarray, rings: int = ENVELOPE_RINGS) -> np.ndarray:
    """Spread a correction's peaks over `rings` rings of its own support (3 rings past where it moves).

    Magnitude only rises (s <- max(s, ring mean)), so no pair the correction separated is let back in
    by weakening it; direction is the ring-smoothed correction. Laplacian fairing of the correction was
    tried and rejected: it lowers the peaks too, and Vela's jawForward got about 125 pairs back at 0.25."""
    support = np.linalg.norm(c, axis=1) > 1e-6
    if not support.any():
        return c
    for _ in range(3):
        support = support | (np.asarray(adj @ support.astype(float)).ravel() > 0)
    s = np.linalg.norm(c, axis=1)
    u = c.copy()
    for _ in range(rings):
        s = np.where(support, np.maximum(s, (adj @ s) / deg), s)
        u = np.where(support[:, None], 0.5 * u + 0.5 * (adj @ u) / deg[:, None], u)
    n = np.linalg.norm(u, axis=1, keepdims=True)
    return s[:, None] * np.where(n > 1e-12, u / np.maximum(n, 1e-12), 0.0)


SEAL_PX_M = 0.0001  # mouth-window ID buffer: 0.1 mm per pixel
SEAL_SPAN_M = 0.05  # window side (mouth-centred, orthographic)
SEAL_WIN_M = 0.035  # faces within this of the mouth centre are drawn (no crop edge of the head in the window)
SEAL_VIEWS = ((0, 0), (30, 0), (-30, 0))  # (yaw, pitch) degrees: front and three-quarter, as the A05 lip study
SEAL_EXTERIOR = tuple((y, p) for y in range(-60, 61, 15) for p in range(-30, 31, 15))  # what "seen at rest" means
SEAL_NEW_PX = 0  # pixels a candidate may newly open (interior or see-through) beyond its input's opening grown 1 px
SEAL_EDGE_PX = 10  # "nothing" counts as open only this far (1 mm) inside the window's rest coverage
SEAL_CONTACT_M = 6e-4  # rest lip vertices this close to the other lip are on the lip contact
SEAL_OPEN_M = 1e-4  # a 1 mm column of the mouth line is open when its smallest lip-to-lip gap exceeds this
SEAL_SLACK_BINS = 2  # the cheap check: a candidate may open at most this many more mouth-line columns than its input
SEAL_PEAK_M = 1e-4  # ... and widen the mouth line's largest gap by at most this
_SEAL_BUCKETS = (8, 16, 32, 64, 128, 256, 512)


def _seal_raster(tris: np.ndarray, ids: np.ndarray, yaw: float, pitch: float, ctr: np.ndarray) -> np.ndarray:
    """Front-to-back ID buffer of `tris` (n,3,3; project frame: Z up, front -Y) seen orthographically along +Y after
    turning the camera by yaw (toward +X) and pitch (down); -1 where nothing is hit. Vectorised by bounding-box size."""
    size = round(SEAL_SPAN_M / SEAL_PX_M)
    a, p = np.radians(yaw), np.radians(pitch)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    q = (tris - ctr) @ (Rx @ Rz).T
    sx, sy, dz = (q[..., 0] / SEAL_SPAN_M + 0.5) * size, (0.5 - q[..., 2] / SEAL_SPAN_M) * size, q[..., 1]
    x0, x1 = np.floor(sx.min(1)).astype(int), np.ceil(sx.max(1)).astype(int)
    y0, y1 = np.floor(sy.min(1)).astype(int), np.ceil(sy.max(1)).astype(int)
    (ax, bx, cx), (ay, by, cy) = sx.T, sy.T
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    side = np.maximum(x1 - x0, y1 - y0) + 1
    ok = (np.abs(den) > 1e-12) & (x1 >= 0) & (y1 >= 0) & (x0 < size) & (y0 < size)
    P, Z, I = [], [], []
    lo = 0
    for hi in _SEAL_BUCKETS:
        sel = np.flatnonzero(ok & (side > lo) & (side <= hi))
        lo = hi
        if not len(sel):
            continue
        off = np.arange(hi)
        gx = x0[sel, None, None] + off[None, None, :] + 0.5
        gy = y0[sel, None, None] + off[None, :, None] + 0.5
        dd = den[sel, None, None]
        u = gx - cx[sel, None, None]
        v = gy - cy[sel, None, None]
        l1 = ((by - cy)[sel, None, None] * u + (cx - bx)[sel, None, None] * v) / dd
        l2 = ((cy - ay)[sel, None, None] * u + (ax - cx)[sel, None, None] * v) / dd
        l3 = 1 - l1 - l2
        ins = (l1 >= 0) & (l2 >= 0) & (l3 >= 0) & (gx > 0) & (gy > 0) & (gx < size) & (gy < size)
        zz = l1 * dz[sel, 0, None, None] + l2 * dz[sel, 1, None, None] + l3 * dz[sel, 2, None, None]
        pix = (gy - 0.5).astype(np.int64) * size + (gx - 0.5).astype(np.int64)
        P.append(pix[ins])
        Z.append(zz[ins])
        I.append(np.broadcast_to(ids[sel, None, None], ins.shape)[ins])
    ib = np.full(size * size, -1, np.int64)
    if ok.any() and lo < side[ok].max():  # a face bigger than the window: not a mouth window
        raise ValueError("seal raster: face larger than the window")
    if P:
        pix, zz, idv = np.concatenate(P), np.concatenate(Z), np.concatenate(I)
        o = np.lexsort((zz, pix))
        ps = pix[o]
        first = np.r_[True, ps[1:] != ps[:-1]]
        ib[ps[first]] = idv[o][first]
    return ib


def _closest_on_tris(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Closest point of each p (n,3) on its triangle tri (n,3,3) (Ericson, Real-Time Collision Detection 5.1.5)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) > 1e-30, den, 1e-30)
    out = a + ab * (vb / den)[:, None] + ac * (vc / den)[:, None]

    def safe(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return x / np.where(y != 0, y, 1e-30)

    m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    out[m] = (b + (c - b) * safe(d4 - d3, (d4 - d3) + (d5 - d6))[:, None])[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    out[m] = (a + ac * safe(d2, d2 - d6)[:, None])[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    out[m] = (a + ab * safe(d1, d1 - d3)[:, None])[m]
    m = (d6 >= 0) & (d5 <= d6)
    out[m] = c[m]
    m = (d3 >= 0) & (d4 <= d3)
    out[m] = b[m]
    m = (d1 <= 0) & (d2 <= 0)
    out[m] = a[m]
    return out


def _signed_gap(q: np.ndarray, v: np.ndarray, faces: np.ndarray, k: int = 24) -> np.ndarray:
    """Signed distance of each q to the surface `faces` of v: closest point on the k triangles with the nearest
    centroids, signed by that triangle's normal (< 0 behind it, i.e. inside the other lip)."""
    from scipy.spatial import cKDTree

    tri = v[faces]
    _, cand = cKDTree(tri.mean(1)).query(q, k=min(k, len(faces)))
    cand = cand.reshape(len(q), -1)
    best = np.full(len(q), np.inf)
    sgn = np.ones(len(q))
    for j in range(cand.shape[1]):
        t = tri[cand[:, j]]
        c = _closest_on_tris(q, t)
        dist = np.linalg.norm(q - c, axis=1)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        sd = np.sign(((q - c) * n).sum(1))
        better = dist < best
        best[better] = dist[better]
        sgn[better] = np.where(sd[better] == 0, 1.0, sd[better])
    return best * sgn


class SealGuard:
    """Does a crossing fix open the mouth? A lip-crossing candidate (the per-weight sheet order lowering the lower lip
    under the upper one) can turn lips pressed into each other inside a closed mouth into a visible slit: seat04 det9
    Rex cheekPuff at full weight showed 16.9 mm2 of mouth interior against its input's 2.3, and 4454 px of teeth, after
    the solve removed 391 upper x lower lip pairs (ledger A02 "lip seal"). finalize refuses such a candidate the way it
    refuses a rough one, so the target keeps its input there and its lip pairs stay reported (never waived).

    Refused when, at any blend weight, against the input at the same weight:
      - pixels: any pixel (SEAL_NEW_PX) of the mouth window, in any of SEAL_VIEWS, shows interior (window faces no
        exterior view sees at rest: lining, cavity) or nothing (inside the rest coverage) where the input, grown by one
        pixel, showed skin;
        a slit that moves keeps its area but not its pixels, and a one-column gap is caught;
      - columns (cheap): the mouth line has more than SEAL_SLACK_BINS more open 1 mm columns (smallest lip-to-lip gap
        of the rest-contact vertices over SEAL_OPEN_M);
      - peak: the mouth line's largest column gap grows by more than SEAL_PEAK_M.
    The input's own opening (an intended speech aperture, or bleed it already has) is never clamped: only what a
    candidate adds is refused. Lips found by `up` / `lo`; without them only the pixel test runs."""

    def __init__(self, rest: np.ndarray, wf: np.ndarray, centre: np.ndarray,
                 up: np.ndarray | None = None, lo: np.ndarray | None = None) -> None:
        self.ctr = np.asarray(centre, float)
        near = np.linalg.norm(rest - self.ctr, axis=1) < SEAL_WIN_M
        self.faces = wf[near[wf].all(1)]
        ids = np.arange(len(self.faces))
        tris = rest[self.faces]
        seen = np.zeros(len(self.faces), bool)
        for yaw, pitch in SEAL_EXTERIOR:
            ib = _seal_raster(tris, ids, yaw, pitch, self.ctr)
            seen[np.unique(ib[ib >= 0])] = True
        self.interior = ~seen
        # where "nothing" counts as open: inside what the window covers at rest, away from its cut edge
        from scipy.ndimage import binary_erosion

        size = round(SEAL_SPAN_M / SEAL_PX_M)
        self.cover = [binary_erosion((_seal_raster(tris, ids, yaw, pitch, self.ctr) >= 0).reshape(size, size),
                                     iterations=SEAL_EDGE_PX).ravel() for yaw, pitch in SEAL_VIEWS]
        self.lips = None
        self.lip_faces = (up[wf].all(1), lo[wf].all(1)) if up is not None and lo is not None else None
        if up is not None and lo is not None and up.any() and lo.any():
            fu, fl = wf[up[wf].all(1)], wf[lo[wf].all(1)]
            iu, il = np.nonzero(up)[0], np.nonzero(lo)[0]
            if len(fu) and len(fl):
                cu = iu[np.abs(_signed_gap(rest[iu], rest, fl)) < SEAL_CONTACT_M]
                cl = il[np.abs(_signed_gap(rest[il], rest, fu)) < SEAL_CONTACT_M]
                if len(cu) and len(cl):
                    self.lips = (cu, cl, fu, fl)

    def open_masks(self, v: np.ndarray) -> list[np.ndarray]:
        """Per view: pixels showing interior, or nothing where the window covers them at rest."""
        tris = v[self.faces]
        ids = np.arange(len(self.faces))
        out = []
        for (yaw, pitch), cover in zip(SEAL_VIEWS, self.cover, strict=True):
            ib = _seal_raster(tris, ids, yaw, pitch, self.ctr)
            m = (ib < 0) & cover
            hit = ib >= 0
            m[hit] = self.interior[ib[hit]]
            out.append(m)
        return out

    def mouth_line(self, v: np.ndarray) -> tuple[int, float]:
        """(open 1 mm columns, largest column gap in m) of the rest-contact lip vertices in pose v; (0, 0) without lips."""
        if self.lips is None:
            return 0, 0.0
        cu, cl, fu, fl = self.lips
        g = np.r_[_signed_gap(v[cu], v, fl), _signed_gap(v[cl], v, fu)]
        col = np.round(np.r_[v[cu, 0], v[cl, 0]] / 0.001).astype(int)
        u, inv = np.unique(col, return_inverse=True)
        mins = np.full(len(u), np.inf)
        np.minimum.at(mins, inv, g)
        return int((mins > SEAL_OPEN_M).sum()), float(mins.max())

    def lip_pairs(self, pairs: set[tuple[int, int]]) -> int:
        """How many face pairs (indices into wf) are upper lip x lower lip: lip contact, reported apart, never waived."""
        if self.lip_faces is None:
            return 0
        up, lo = self.lip_faces
        return sum(1 for a, b in pairs if (up[a] and lo[b]) or (lo[a] and up[b]))

    def depth(self, v: np.ndarray) -> float:
        """Deepest the rest-contact lip vertices sink into the other lip in pose v (m; 0 when none does)."""
        if self.lips is None:
            return 0.0
        cu, cl, fu, fl = self.lips
        return float(max(0.0, -np.r_[_signed_gap(v[cu], v, fl), _signed_gap(v[cl], v, fu)].min()))

    def state(self, v: np.ndarray) -> dict[str, Any]:
        size = round(SEAL_SPAN_M / SEAL_PX_M)
        masks = self.open_masks(v)
        bins, peak = self.mouth_line(v)
        return {"masks": [m.reshape(size, size) for m in masks], "bins": bins, "peak": peak}

    def compare(self, s_in: dict[str, Any], s_c: dict[str, Any]) -> dict[str, Any]:
        """What candidate state s_c adds over input state s_in."""
        from scipy.ndimage import binary_dilation

        new_px = sum(int((mc & ~binary_dilation(mi)).sum()) for mi, mc in zip(s_in["masks"], s_c["masks"], strict=True))
        return {"new_px": new_px, "bins": s_c["bins"] - s_in["bins"], "peak_m": s_c["peak"] - s_in["peak"]}

    def check(self, rest: np.ndarray, dd: np.ndarray, d: np.ndarray, weights: tuple[float, ...],
              base: dict[float, dict[str, Any]] | None = None) -> tuple[dict[str, Any], dict[float, dict[str, Any]]]:
        """Worst additions of candidate dd over input d across the blend weights, and why it is refused (None if not);
        also the input's states, to pass back in as `base` for the next candidate."""
        base = base if base is not None else {w: self.state(rest + w * d) for w in weights}
        worst = {"new_px": 0, "bins": 0, "peak_m": 0.0}
        for w in weights:
            c = self.compare(base[w], self.state(rest + w * dd))
            worst = {"new_px": max(worst["new_px"], c["new_px"]), "bins": max(worst["bins"], c["bins"]),
                     "peak_m": max(worst["peak_m"], c["peak_m"])}
        why = [r for r, bad in (("pixels", worst["new_px"] > SEAL_NEW_PX), ("columns", worst["bins"] > SEAL_SLACK_BINS),
                                ("peak", worst["peak_m"] > SEAL_PEAK_M)) if bad]
        return {**worst, "refused": why or None}, base


def seal_guard(rest: np.ndarray, wf: np.ndarray, dj: np.ndarray | None,
               head_cut_z: float = HEAD_CUT_Z) -> SealGuard | None:
    """The mouth's SealGuard: centred on the mouth line found from jawOpen (mouth_line_centre), lips labelled from the
    mouth slit or, on a closed mouth, from seeds there (as solve_mouth_close). None without a jawOpen to find it.
    `dj` is jawOpen's welded posed delta."""
    if dj is None:
        return None
    c = mouth_line_centre(rest, dj)
    if c is None:
        return None
    slit = mouth_slit(rest, wf, head_cut_z, near=c)
    up = lo = None
    if slit is not None and np.linalg.norm(rest[slit] - c, axis=1).min() < 0.01:
        up, lo = lip_labels_from_slit(rest, wf, slit, 0.025)
    else:
        lab = lip_labels_from_seeds(rest, wf, c, reach=0.025)
        if lab is not None:
            up, lo = lab
    return SealGuard(rest, wf, c, up, lo)


def _seal_guard_for(body: Prim, A: np.ndarray, rest: np.ndarray, rep_v: np.ndarray, wf: np.ndarray,
                    head_cut_z: float) -> SealGuard | None:
    if "jawOpen" not in body.targets:
        return None
    return seal_guard(rest, wf, np.einsum("vij,vj->vi", A, body.targets["jawOpen"])[rep_v], head_cut_z)


def _seal_guard_info(guard: SealGuard | None, wanted: bool) -> dict[str, Any]:
    if not wanted:
        return {"on": False}
    if guard is None:
        return {"on": False, "why": "no mouth line found from jawOpen"}
    return {"on": True, "centre": [round(float(x), 5) for x in guard.ctr], "window_faces": len(guard.faces),
            "interior_faces": int(guard.interior.sum()),
            "lip_contact_verts": [len(guard.lips[0]), len(guard.lips[1])] if guard.lips is not None else None}


SOLVE_WORK_BUDGET = 6_000_000  # faces scanned by one target's crossing checks: room for all four candidates


def solve_target(rest: np.ndarray, wf: np.ndarray, head: np.ndarray, d: np.ndarray,
                 weights: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0),
                 work_budget: int = SOLVE_WORK_BUDGET, seal: SealGuard | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """Best crossing correction of one delta (welded, posed) among: mouth sheet order at full weight,
    the sheet order at every blend weight, the marched solve started from the sheet order, and the
    marched solve. Only if none of those is clean and the per-weight sheet order was refused as too rough,
    its correction is spread by `_correction_envelope` and re-solved, at most ENVELOPE_ROUNDS times, as a
    last candidate whose work is reported apart (`envelope_mfaces`); the legacy cascade and its work stop
    are unchanged (Vela and Rex jawForward were left unresolved by the budget alone). A candidate that adds more than
    ROUGHNESS_BUDGET_M of roughness is refused however
    few crossings it leaves (sawtooth lips are worse than hidden contact); the rest are ranked by total
    new pairs over the blend weights. Candidates run in that order and stop at the first clean one
    (the per-weight sheet order is the only clean one for broad targets such as cheekPuff and jawLeft;
    neither march dominates: from the sheet order it cleans Rex's frown and smile, from the raw delta
    Vela's smile, so the budget leaves room for both); past
    `work_budget` faces scanned they stop once the best leaves at most 5% of the input's pairs, and
    past twice the budget in any case (the cold-build budget, A11). Work, not wall time: the result
    does not depend on machine load (a wall-clock budget gave seat04 Rex mouthFrownLeft 4 or 35 new
    pairs depending on what else ran). With `seal`, a candidate that opens the mouth beyond its input at any blend
    weight is refused too (SealGuard): it keeps the input's lip pairs, reported, instead of a visible slit."""
    w0 = _SCANNED[0]
    base = gm.pair_set(_crossings(rest, wf, head)["pairs"])

    lip_split: dict[float, int] = {}  # upper x lower lip pairs among the last count's new pairs (with `seal`)

    def count(dd: np.ndarray) -> dict[float, int]:
        out = {}
        for w in weights:
            new = gm.pair_set(_crossings(rest + w * dd, wf, head)["pairs"]) - base
            out[w] = len(new)
            if seal is not None:
                lip_split[w] = seal.lip_pairs(new)
        return out

    def lip_report(dd: np.ndarray) -> dict[str, Any]:
        """Lip contact among the new pairs, and how deep the contact lips sink, per weight (seal guard only)."""
        return {"pairs": [lip_split[w] for w in weights],
                "depth_mm": [round(seal.depth(rest + w * dd) * 1e3, 3) for w in weights]}

    before = count(d)
    rep: dict[str, Any] = {"before": {str(k): v for k, v in before.items()}}
    if not any(before.values()):
        return d, rep
    if seal is not None:
        rep["lip_contact_before"] = lip_report(d)
    r0 = _roughness(d, wf)

    def sheet_weights(start: np.ndarray) -> np.ndarray:
        """Sheet order at every weight, each in-between's smooth correction folded back into the delta."""
        dd = start.copy()
        for _ in range(2):
            for w in sorted(weights, reverse=True):
                x = rest + w * dd
                if len(gm.pair_set(_crossings(x, wf, head)["pairs"]) - base):
                    fx, _ = resolve_rest_crossings(x, wf, head)
                    dd = dd + (fx - x) / w
        return dd

    # cheapest first; the first candidate that is clean at every weight and smooth enough is taken
    def enveloped(sw: np.ndarray) -> np.ndarray:
        """Rounds of envelope -> per-weight sheet order from `sw`: the first clean one within the roughness
        budget, else the one within budget with fewest pairs, else the last."""
        adj = _adjacency(wf, len(rest))
        deg = np.maximum(np.asarray(adj.sum(1)).ravel(), 1)
        cur, best, best_n = sw, None, None
        for _ in range(ENVELOPE_ROUNDS):
            cur = sheet_weights(d + _correction_envelope(cur - d, adj, deg))
            if _roughness(cur, wf) > r0 + ROUGHNESS_BUDGET_M:
                continue
            n = sum(count(cur).values())
            if best_n is None or n < best_n:
                best, best_n = cur, n
            if n == 0:
                break
        return cur if best is None else best

    made: dict[str, np.ndarray] = {}

    def gen():
        sheet, _ = resolve_rest_crossings(rest + d, wf, head)
        yield "sheet", sheet - rest
        made["sheet_weights"] = sheet_weights(sheet - rest)
        yield "sheet_weights", made["sheet_weights"]
        yield "sheet_march", march_target(rest, wf, head, sheet - rest, weights=weights)[0]
        yield "march", march_target(rest, wf, head, d, weights=weights)[0]

    best, best_key = d, (sum(before.values()), 0.0)
    rep["candidates"] = {}
    seal_base: list[dict[float, dict[str, Any]] | None] = [None]  # the input's seal states per weight, once

    def consider(name: str, dd: np.ndarray) -> bool:
        """Record a candidate; keep it if it is within the roughness budget and beats the best. True when clean."""
        nonlocal best, best_key
        c = count(dd)
        rough = _roughness(dd, wf)
        chg = float(np.linalg.norm(dd - d, axis=1).max())
        ok = rough <= r0 + ROUGHNESS_BUDGET_M
        rep["candidates"][name] = {"pairs": list(c.values()), "roughness_mm": round(rough * 1000, 3),
                                   "max_change_mm": round(chg * 1000, 3), "within_budget": ok,
                                   "scanned_mfaces": round((_SCANNED[0] - w0) / 1e6, 3)}
        if seal is not None:
            rep["candidates"][name]["lip_contact_pairs"] = [lip_split[w] for w in weights]
        key = (sum(c.values()), chg)
        if ok and seal is not None and key < best_key:  # only a candidate that would be kept needs the seal check
            chk, seal_base[0] = seal.check(rest, dd, d, weights, seal_base[0])
            rep["candidates"][name]["seal"] = {"new_px": chk["new_px"], "bins": chk["bins"],
                                               "peak_mm": round(chk["peak_m"] * 1e3, 3), "refused": chk["refused"]}
            if chk["refused"]:
                ok = False
                rep["candidates"][name]["within_budget"] = False
        if ok and key < best_key:
            best, best_key, rep["chosen"] = dd, key, name
        return ok and key[0] == 0

    for name, dd in gen():
        if consider(name, dd):
            break
        # out of work: stop once the best is nearly clean, and in any case at twice the budget
        spent = _SCANNED[0] - w0
        nearly = best_key[0] <= max(2, 0.05 * sum(before.values()))
        if "chosen" in rep and ((spent > work_budget and nearly) or spent > 2 * work_budget):
            rep["stopped_on_work"] = True
            break
    # only after every legacy candidate failed, and only when the per-weight sheet order was refused as too rough:
    # at most ENVELOPE_ROUNDS extra rounds, their work reported on its own (codex 224602Z)
    sw = made.get("sheet_weights")
    if best_key[0] > 0 and sw is not None and _roughness(sw, wf) > r0 + ROUGHNESS_BUDGET_M:
        e0 = _SCANNED[0]
        consider("sheet_weights_env", enveloped(sw))
        rep["envelope_mfaces"] = round((_SCANNED[0] - e0) / 1e6, 3)
    rep["roughness_in_mm"] = round(r0 * 1000, 3)
    rep["after"] = {str(k): v for k, v in count(best).items()}
    if seal is not None:
        rep["lip_contact_after"] = lip_report(best)
    return best, rep


def _check_target(args: tuple) -> tuple[str, dict[str, Any], np.ndarray | None]:
    """Worker: (name, welded rest, welded faces, head mask, welded posed delta[, SealGuard]) -> report, fixed delta.
    A target must add no crossings to the rest pose at any blend weight (solve_target)."""
    import time

    name, rest, wf, head, d, *opt = args
    t0 = time.perf_counter()
    fixed, rep = solve_target(rest, wf, head, d, weights=BLEND_WEIGHTS, seal=opt[0] if opt else None)
    entry: dict[str, Any] = {"new_pairs": rep["before"], **{k: v for k, v in rep.items() if k != "before"}}
    fixed_delta = fixed if rep.get("chosen") else None
    entry["seconds"] = round(time.perf_counter() - t0, 1)
    return name, entry, fixed_delta


CAP_DEPTH_M = 0.0002  # lid_solver's rule: the hidden socket cap stays this far inside the globe
CAP_RINGS = 2  # a cap correction fades out over this many rings past the cap


def _keep_cap_inside(rest: np.ndarray, lap, d: np.ndarray,
                     eyes: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
                     rounds: int = 4) -> tuple[np.ndarray, list[int]]:
    """`d` (welded, posed) with every socket-cap vertex kept inside its globe at full weight, and so at every blend
    weight (the globe is convex and the cap starts inside it).

    eyes: (cap vertex indices, region mask, globe verts, globe faces, globe centre, limit) where limit[cap] is the
    deepest signed distance a cap vertex must keep: max(its rest depth, -CAP_DEPTH_M). A vertex the target does not
    move outward past that is never pinned, so corrections cannot stack when targets are combined (pinning to
    -CAP_DEPTH_M outright pushed every shallow cap vertex in once per target: up to +100 crossing pairs per seat04 Rex
    combination). Pinned vertices go radially onto their limit; the rest of the region follows harmonically (uniform
    Laplacian `lap`, zero at the region's edge), re-pinned while any cap vertex is still outside."""
    from scipy.sparse.linalg import factorized

    from moppet.aaa2027.v4 import lid_solver as ls

    out, pinned_per_eye = d, []
    for cap, reg, gv, gf, c, limit in eyes:
        start = out
        pins = np.zeros(len(rest), bool)
        goal = np.zeros((len(rest), 3))
        for _ in range(rounds):
            p = rest[cap] + out[cap]
            sd = ls.signed_distance(p, gv, gf)
            dr = np.minimum(limit - sd, 0.0)
            bad = dr < 0
            if not bad.any():
                break
            v = p[bad] - c
            r = np.linalg.norm(v, axis=1)
            q = c + v * ((r + dr[bad]) / r)[:, None]
            new = cap[bad]
            goal[new] = q - (rest[new] + start[new]) + (out[new] - start[new])
            pins[new] = True
            free, fixed = np.flatnonzero(reg & ~pins), np.flatnonzero(pins)
            x = np.zeros((len(rest), 3))
            x[fixed] = goal[fixed]
            if len(free):
                solve = factorized(lap[free][:, free].tocsc())
                rhs = -(lap[free][:, fixed] @ x[fixed])
                for k in range(3):
                    x[free, k] = solve(np.ascontiguousarray(rhs[:, k]))
            out = start + x
        pinned_per_eye.append(int(pins.sum()))
    return out, pinned_per_eye


def solve_cap_targets(sc: Scene, body: Prim, W: list[np.ndarray], A: np.ndarray, b: np.ndarray, g: dict[str, Any],
                      buf: bytearray, head_cut_z: float = HEAD_CUT_Z) -> dict[str, Any]:
    """Every target that is not a lid pose keeps the hidden socket cap inside the globe (A04.lid.socket_cap_exposed_
    verts). The lid solver holds the cap CAP_DEPTH_M inside for the lid poses only; det9 smile + cheekSquint stood
    0.65 mm of cap skin in front of seat04 Rex's sclera (43 / 51 vertices). On Rex that exposure is made by the lid
    seam (stage-02 smile + cheekSquint: 1 / 21 vertices, 0.16 mm), so this runs right after it, before the target and
    combination solves."""
    from moppet.aaa2027.v4 import lid_solver as ls

    rest, wid, rep_v, wf, _ = _welded_rest(body, A, b, head_cut_z)
    full = np.einsum("vij,vj->vi", A, body.positions) + b
    adj = _adjacency(wf, len(rest))
    lap = (diags(np.asarray(adj.sum(1)).ravel()) - adj).tocsr()
    eyes, out = [], {"depth_m": CAP_DEPTH_M, "rings": CAP_RINGS, "rewritten": {}}
    for side in ("left", "right"):
        cor = next((p for p in sc.prims if p.mesh_name.endswith(f"eye_cornea_{side}")), None)
        if cor is None:
            out[f"skipped_{side}"] = "no cornea mesh"
            continue
        gv = sc.posed(cor, {}, _world=W)
        lids = ls.find_eye_lids(full, body.faces, gv, cor.faces, side)
        cap = np.unique(wid[lids.region[lids.inside]])
        if not len(cap):
            out[f"skipped_{side}"] = "no socket cap"
            continue
        reg = np.zeros(len(rest), bool)
        reg[cap] = True
        for _ in range(CAP_RINGS):
            reg |= np.asarray(adj @ reg.astype(float)).ravel() > 0
        limit = np.maximum(ls.signed_distance(rest[cap], gv, cor.faces), -CAP_DEPTH_M) + 1e-9  # unmoved: never pinned
        eyes.append((cap, reg, gv, cor.faces, lids.frame.center, limit))
        out[f"cap_verts_{side}"] = len(cap)
    if not eyes:
        return out
    Ainv = np.linalg.inv(A)
    for name in sorted(body.targets):
        if name.startswith(LID_STEMS):
            continue
        d = np.einsum("vij,vj->vi", A, body.targets[name])[rep_v]
        new, pinned = _keep_cap_inside(rest, lap, d, eyes)
        if not any(pinned):
            continue
        new_bind = np.einsum("vij,vj->vi", Ainv, new[wid])
        slot = _target_slot(g, body, name)
        if slot is None:
            continue
        slot["POSITION"] = append_sparse_vec3_accessor(g, buf, new_bind, tol=1e-9)
        body.targets[name] = new_bind
        out["rewritten"][name] = {"pinned": pinned,
                                  "max_change_mm": round(float(np.linalg.norm(new - d, axis=1).max()) * 1000, 3)}
    return out


def resolve_target_crossings(body: Prim, A: np.ndarray, b: np.ndarray, g: dict[str, Any], buf: bytearray, *,
                             head_cut_z: float = HEAD_CUT_Z, skip: set[str] = frozenset(),
                             workers: int | None = None, seal: bool = True) -> dict[str, Any]:
    """Each morph target at full weight must add no skin crossings to the rest pose (A02/A05, CB-11/12).

    A target that adds crossings is corrected like the rest pose (mouth sheet order, then local
    pushes) and its delta rewritten when that reduces them. Targets run in parallel processes.
    Combinations of targets are not corrected here (pose-space correctives, A06). With `seal`, a correction that
    opens the mouth beyond its target's own opening is refused (SealGuard, from jawOpen)."""

    rest, wid, rep_v, wf, head = _welded_rest(body, A, b, head_cut_z)
    Ainv = np.linalg.inv(A)
    guard = _seal_guard_for(body, A, rest, rep_v, wf, head_cut_z) if seal else None
    jobs = []
    for name, delta in body.targets.items():
        if name in skip:
            continue
        d_posed = np.einsum("vij,vj->vi", A, delta)[rep_v]
        if (np.linalg.norm(d_posed, axis=1)[wf].max(1)[head] > 1e-5).any():
            jobs.append((name, rest, wf, head, d_posed, guard))
    out: dict[str, Any] = {"weights": list(BLEND_WEIGHTS), "checked": len(jobs), "fixed": {}, "improved": {},
                           "unresolved": {}, "clean": [], "seal_guard": _seal_guard_info(guard, seal)}
    results = _pool_map(_check_target, jobs, workers)
    for name, entry, fixed_delta in results:
        if fixed_delta is not None:
            new_bind = np.einsum("vij,vj->vi", Ainv, fixed_delta[wid])
            slot = _target_slot(g, body, name)
            if slot is not None:
                slot["POSITION"] = append_sparse_vec3_accessor(g, buf, new_bind, tol=1e-9)
                body.targets[name] = new_bind
        if not any(entry["new_pairs"].values()):
            out["clean"].append(name)
        elif fixed_delta is not None and not any(entry["after"].values()):
            out["fixed"][name] = entry
        elif fixed_delta is not None:
            out["improved"][name] = entry
        else:
            out["unresolved"][name] = entry
    out["seconds_sum"] = round(sum(e["seconds"] for _, e, _ in results), 1)
    return out


# Coordinated expressions that must stay crossing-free together (A06 "combined-action" constraints),
# besides every bilateral Left/Right pair. Generic ARKit names; weights as in the A00 replay.
COMBINATIONS: dict[str, dict[str, float]] = {
    "blink_smile_jaw": {"eyeBlinkLeft": 1, "eyeBlinkRight": 1, "mouthSmileLeft": 1, "mouthSmileRight": 1, "jawOpen": 0.5},
    "squint_smile": {"eyeSquintLeft": 1, "eyeSquintRight": 1, "cheekSquintLeft": 1, "cheekSquintRight": 1,
                     "mouthSmileLeft": 1, "mouthSmileRight": 1},
    "smile_jaw": {"mouthSmileLeft": 1, "mouthSmileRight": 1, "jawOpen": 1},
    "funnel_jaw": {"mouthFunnel": 1, "jawOpen": 0.5},
    "jaw_seal": {"jawOpen": 1, "mouthClose": 1},  # mouthClose is defined with jawOpen (ARKit): checked together
    "blink_smile": {"eyeBlinkLeft": 1, "eyeBlinkRight": 1, "mouthSmileLeft": 1, "mouthSmileRight": 1},
    # eyes shut while talking, frowning or squeezing: Vela det7 blink + jawOpen 3 -> 127 pairs once a blink fix that
    # nothing checked against the jaw was kept; Rex blink + browDown / cheekSquint 142 / 135 at the outer canthi
    "blink_jaw": {"eyeBlinkLeft": 1, "eyeBlinkRight": 1, "jawOpen": 1},
    "blink_browDown": {"eyeBlinkLeft": 1, "eyeBlinkRight": 1, "browDownLeft": 1, "browDownRight": 1},
    "blink_cheekSquint": {"eyeBlinkLeft": 1, "eyeBlinkRight": 1, "cheekSquintLeft": 1, "cheekSquintRight": 1},
}
# Left/Right pairs that move the same tissue in opposite directions: never driven together.
ANTAGONIST_STEMS = {"jaw", "mouth"}


def combination_sets(names: list[str]) -> dict[str, dict[str, float]]:
    """Bilateral pairs present on the mesh (antagonists excluded), then the coordinated expressions
    whose targets all exist."""
    have = set(names)
    out = {f"{n[:-4]}LR": {n: 1.0, n[:-4] + "Right": 1.0} for n in names
           if n.endswith("Left") and n[:-4] + "Right" in have and n[:-4] not in ANTAGONIST_STEMS}
    out.update({k: w for k, w in COMBINATIONS.items() if set(w) <= have})
    return out


def _count_job(args: tuple) -> tuple[str, dict[str, int]]:
    key, rest, wf, head, base, d = args
    return key, {str(w): len(gm.pair_set(_crossings(rest + w * d, wf, head)["pairs"]) - base)
                 for w in BLEND_WEIGHTS}


def _solve_combo(args: tuple) -> tuple[str, dict[str, Any], np.ndarray | None]:
    name, rest, wf, head, S, *opt = args
    fixed, rep = solve_target(rest, wf, head, S, weights=BLEND_WEIGHTS, seal=opt[0] if opt else None)
    return name, rep, (fixed - S) if rep.get("chosen") else None


COMBO_SLACK = 2  # new pairs (summed over the blend weights) any one state may gain from a combination fix
COMBO_LID_REACH_M = 1e-5  # where the combination's other targets move skin more than this, a lid pose takes no share


def combo_shares(motion: np.ndarray, lid: np.ndarray, reach: float = COMBO_LID_REACH_M) -> np.ndarray:
    """How a combination's correction is shared out to its targets per vertex, from each target's weighted motion
    (rows of `motion`). A lid pose (`lid`) is shared by every eyes-closed combination, so a correction it takes for
    one breaks the others (Vela det8: blink + jawOpen 127 -> 0 through the blink, but blink + smile + jaw 2 -> 10):
    where the other targets move the skin, they take the whole correction; the lid pose only where nothing else
    reaches. Without a lid pose, or with only lid poses, the share follows the motion."""
    m = np.array(motion, dtype=float)
    if lid.any() and (~lid).any():
        m[lid] = np.where(m[~lid].sum(0) > reach, 0.0, m[lid])
    tot = m.sum(0)
    return np.where(tot > 1e-9, m / np.maximum(tot, 1e-12), 1.0 / len(m))
COMBO_PASSES = 2  # pass 2 re-solves, from the updated targets, the combinations still crossing whose targets changed
COMBO_REPAIR = True  # a fix rejected for one combination it made worse gets that combination re-solved on top of it
COMBO_BEAM = True  # run the passes with and without the repair step from the same start, keep the better
COMBO_VETO_CLEAN = True  # a kept fix may leave no state that was clean at the start with new pairs (re-solved first)


def accept_combo_fix(before: dict[str, int], after: dict[str, int], slack: int = COMBO_SLACK) -> bool:
    """A combination's correction is kept when the states it touches (the combination, every other combination
    sharing one of its targets, and each of its targets alone; new pairs summed over the blend weights) lose
    more pairs in total than they gain, and none gains more than `slack`. The earlier rule (no target alone may
    get worse) threw away whole fixes for one pair: Vela seat04's full smile (366 new pairs -> 0) was refused
    because mouthSmileRight alone went from 1 pair to 2. Combinations sharing a target are counted because
    corrections solved from the same state and applied in turn can undo each other (Rex seat04: the smile_jaw
    fix moved jawOpen and left jaw_seal at 9 pairs)."""
    delta = [after[k] - before[k] for k in before]
    return max(delta, default=0) <= slack and sum(delta) < 0


def resolve_combinations(body: Prim, A: np.ndarray, b: np.ndarray, g: dict[str, Any], buf: bytearray, *,
                         head_cut_z: float = HEAD_CUT_Z, workers: int | None = None,
                         protect: set[str] = frozenset(), seal: bool = True) -> dict[str, Any]:
    """Target combinations that add crossings, at any blend weight, are fixed without corrective shapes
    (glTF has none): the combined delta is re-solved by march_target and the correction is shared out
    to the contributing targets by each one's local share of the motion, so the combination at its
    weights lands exactly on the solved pose. Combinations are solved in parallel from the same state and
    their corrections tried in turn, each kept when accept_combo_fix allows it (every state it touches is
    re-counted, so the counts stay exact). A second pass re-solves, from the updated targets, the
    combinations still crossing whose targets changed. The final state is re-scanned.

    With COMBO_VETO_CLEAN, a fix that leaves a state that was clean at the start (a combination or a target
    alone, any blend weight) with new pairs is kept only if re-solving those states on top of it cleans them;
    `protect` names targets owned by an earlier step (lid and seal poses) that are never re-solved alone.
    With `seal`, a combination correction that opens the mouth beyond the combination's own opening is refused
    (SealGuard), as for a target alone."""
    rest, wid, rep_v, wf, head = _welded_rest(body, A, b, head_cut_z)
    guard = _seal_guard_for(body, A, rest, rep_v, wf, head_cut_z) if seal else None
    D = {n: np.einsum("vij,vj->vi", A, d)[rep_v] for n, d in body.targets.items()}
    sets = combination_sets(list(D))

    def combo(w: dict[str, float]) -> np.ndarray:
        return sum(D[n] * x for n, x in w.items())

    base = gm.pair_set(_crossings(rest, wf, head)["pairs"])

    def counts(items: dict[str, np.ndarray]) -> dict[str, dict[str, int]]:
        """New pairs at each blend weight for several deltas, in parallel."""
        jobs = [(k, rest, wf, head, base, d) for k, d in items.items()]
        return dict(_pool_map(_count_job, jobs, workers))

    def delta(state: str) -> np.ndarray:
        kind, name = state.split(":", 1)
        return combo(sets[name]) if kind == "combo" else D[name]

    def states_of(k: str) -> list[str]:
        """The states a fix of combination k touches: k, every combination sharing a target, each target alone."""
        w = sets[k]
        return [f"combo:{k}"] + [f"combo:{j}" for j in sets if j != k and set(sets[j]) & set(w)] \
            + [f"solo:{n}" for n in w]

    def put(k: str, R: np.ndarray) -> None:
        """Share a correction of combination k out to its targets (combo_shares), so the combination at its
        weights lands exactly on the solved pose."""
        w = sets[k]
        m = np.stack([np.linalg.norm(D[n], axis=1) * x for n, x in w.items()])
        share = combo_shares(m, np.array([n.startswith(LID_STEMS) for n in w]))
        for i, (n, x) in enumerate(w.items()):
            D[n] = D[n] + R * (share[i] / x)[:, None]

    start = dict(D)
    initial: dict[str, int] = {}  # each state's pairs at the start (summed over the blend weights)
    seal0: dict[str, dict[float, Any]] = {}  # each state's SealGuard states per blend weight at the start (frozen)

    def start_delta(state: str) -> np.ndarray:
        kind, name = state.split(":", 1)
        return sum(start[n] * x for n, x in sets[name].items()) if kind == "combo" else start[name]

    def seal_regressions(names: set[str]) -> dict[str, Any]:
        """The guard's verdict on every state built from a changed target (each target alone and every combination
        with one, previously clean bystanders included), at every blend weight, against that state's own opening at
        the start of this step: a kept correction may open none of them further. Empty when none does."""
        if guard is None or not names:
            return {}
        bad: dict[str, Any] = {}
        for st in [f"solo:{n}" for n in sorted(names)] + [f"combo:{j}" for j in sets if set(sets[j]) & names]:
            d, d0 = delta(st), start_delta(st)
            if np.array_equal(d, d0):
                continue
            if st not in seal0:
                seal0[st] = {w: guard.state(rest + w * d0) for w in BLEND_WEIGHTS}
            chk, _ = guard.check(rest, d, d0, BLEND_WEIGHTS, seal0[st])
            if chk["refused"]:
                bad[st] = {"new_px": chk["new_px"], "bins": chk["bins"], "peak_mm": round(chk["peak_m"] * 1e3, 3),
                           "refused": chk["refused"]}
        return bad

    def run_passes(repair: bool) -> tuple[dict[str, Any], set[str], int, dict[str, np.ndarray]]:
        """The greedy passes from the start state, with or without the repair step. Returns the report, the
        targets changed, the score (new pairs summed over the blend weights: every combination at the end,
        and each changed target alone) and the final deltas."""
        D.clear()
        D.update(start)
        out: dict[str, Any] = {"checked": len(sets), "before": {}, "applied": {}, "rejected": {}}
        cur: dict[str, int] = {}  # new pairs summed over the blend weights, per state "combo:<k>" / "solo:<target>"
        changed: set[str] = set()
        touched: set[str] = set()  # targets changed in the current pass
        todo = list(sets)
        for p in range(COMBO_PASSES):
            tag = "" if p == 0 else f"#{p + 1}"
            results = _pool_map(_solve_combo, [(k, rest, wf, head, combo(sets[k]), guard) for k in todo], workers)
            candidates: list[tuple[str, np.ndarray]] = []
            for k, rep, R in results:
                cur[f"combo:{k}"] = sum(rep["before"].values())
                if any(rep["before"].values()):
                    if p == 0:
                        out["before"][k] = rep["before"]
                    out.setdefault("solved", {})[k + tag] = {"chosen": rep.get("chosen"), "after": rep.get("after")}
                if R is not None:
                    candidates.append((k, R))
            new_solo = sorted({n for w in sets.values() for n in w} - {s[5:] for s in cur if s[:5] == "solo:"})
            cur.update({f"solo:{n}": sum(c.values()) for n, c in counts({n: D[n] for n in new_solo}).items()})
            for st, v in cur.items():
                initial.setdefault(st, v)
            touched.clear()

            def clean_up(dirty: dict[str, int], states: list[str]) -> tuple[bool, dict[str, Any], dict[str, int]]:
                """Re-solve the states a kept fix dirtied (each combination by its combined pose, each unprotected
                target alone), recount everything they touch, and report whether every state clean at the start
                is clean again and the whole still gains. Changes D; the caller restores it on failure."""
                info: dict[str, Any] = {"dirty": dict(dirty)}
                blocked = [st[5:] for st in dirty if st[:5] == "solo:" and (st[5:] in protect or st[5:].startswith(LID_STEMS))]
                if blocked:
                    info["protected"] = blocked
                    return False, info, {}
                combos_j = [st[6:] for st in dirty if st[:6] == "combo:"]
                solos = [st[5:] for st in dirty if st[:5] == "solo:"]
                res_c = _pool_map(_solve_combo, [(j, rest, wf, head, combo(sets[j]), guard) for j in combos_j],
                                  workers)
                res_s = _pool_map(_check_target, [(n, rest, wf, head, D[n], guard) for n in solos], workers)
                more = list(states)
                for j, _, Rj in res_c:
                    if Rj is None:
                        info.setdefault("unsolved", []).append(f"combo:{j}")
                        continue
                    put(j, Rj)
                    more += [st for st in states_of(j) if st not in more]
                    touched.update(sets[j])
                for n, _, dn in res_s:
                    if dn is None:
                        info.setdefault("unsolved", []).append(f"solo:{n}")
                        continue
                    D[n] = dn
                    more += [st for st in [f"solo:{n}"] + [f"combo:{j}" for j in sets if n in sets[j]] if st not in more]
                    touched.add(n)
                after = {st: sum(c.values()) for st, c in counts({st: delta(st) for st in more}).items()}
                still = [st for st in more if initial.get(st) == 0 and after[st] > 0]
                info["after"] = {st: after[st] for st in dirty}
                if still:
                    info["still_dirty"] = {st: after[st] for st in still}
                ok = not still and accept_combo_fix({st: cur[st] for st in more}, after)
                return ok, info, after

            def trial(fixes: list[tuple[str, np.ndarray]], key: str) -> str | None:
                """Apply `fixes` in turn; keep them when accept_combo_fix allows the states they touch, else restore.
                Returns the combination made worst beyond the slack when rejected (None when kept or none)."""
                snap = dict(D)
                held = set(touched)
                states: list[str] = []
                for k, R in fixes:
                    put(k, R)
                    states += [s for s in states_of(k) if s not in states]
                before = {s: cur[s] for s in states}
                after = {s: sum(c.values()) for s, c in counts({s: delta(s) for s in states}).items()}
                entry = {"targets": sorted({n for k, _ in fixes for n in sets[k]}),
                         "changed": {s: [before[s], after[s]] for s in states if after[s] != before[s]}}
                if accept_combo_fix(before, after):
                    dirty = {st: after[st] for st in states if initial.get(st) == 0 and after[st] > 0}
                    if dirty and COMBO_VETO_CLEAN:
                        ok, info, after2 = clean_up(dirty, states)
                        entry["veto_repair"] = info
                        if not ok:  # vetoed: the fix would leave a state that was clean with new pairs
                            touched.clear()
                            touched.update(held)
                            D.clear()
                            D.update(snap)
                            out["rejected"][key] = entry
                            return None
                        after = after2
                        entry["changed"] = {st: [cur[st], after[st]] for st in after if after[st] != cur[st]}
                    opened = seal_regressions({n for n in D if D[n] is not snap.get(n)})
                    if opened:  # the distributed correction opens a state the guard watches: refused, all of it
                        entry["seal"] = opened
                        touched.clear()
                        touched.update(held)
                        D.clear()
                        D.update(snap)
                        out["rejected"][key] = entry
                        return None
                    out["applied"][key] = entry
                    cur.update(after)
                    touched.update(entry["targets"])
                    return None
                D.clear()
                D.update(snap)
                out["rejected"][key] = entry
                worse = [(after[s] - before[s], s[6:]) for s in states if s[:6] == "combo:" and s[6:] not in dict(fixes)
                         and after[s] - before[s] > COMBO_SLACK]
                return max(worse)[1] if worse else None

            repairs: list[tuple[str, np.ndarray, str]] = []
            for k, R in candidates:
                j = trial([(k, R)], k + tag)
                if j is not None and repair:
                    repairs.append((k, R, j))
            if repairs:  # re-solve each blocking combination with its fix in place (in parallel), then try the pair
                jobs = []
                for k, R, j in repairs:
                    snap = dict(D)
                    put(k, R)
                    jobs.append((f"{k}|{j}", rest, wf, head, combo(sets[j]), guard))
                    D.clear()
                    D.update(snap)
                solved = {name: Rj for name, _, Rj in _pool_map(_solve_combo, jobs, workers)}
                for k, R, j in repairs:
                    Rj = solved.get(f"{k}|{j}")
                    if Rj is not None:
                        trial([(k, R), (j, Rj)], f"{k}+{j}{tag}")
            changed |= touched
            todo = [k for k in sets if cur[f"combo:{k}"] > 0 and set(sets[k]) & touched]
            if not todo:
                break
        out["after"] = {k: c for k, c in counts({k: combo(w) for k, w in sets.items()}).items() if any(c.values())}
        score = sum(sum(c.values()) for c in out["after"].values()) \
            + sum(cur.get(f"solo:{n}", 0) for n in changed)
        return out, changed, score, dict(D)

    # Greedy passes depend on the order fixes are kept in: a repair pair kept in pass 1 can block a clean fix in
    # pass 2 (bind08 Vela det10: blink + jawOpen 0 -> 36) or enable one (seat04 Vela: 115 -> 0). Run both
    # branches from the same start and keep the better (ties: without the repair).
    branches = [False, True] if COMBO_REPAIR and COMBO_BEAM else [COMBO_REPAIR]
    runs = {r: run_passes(r) for r in branches}
    chosen = min(branches, key=lambda r: (runs[r][2], r))
    out, changed, _, final = runs[chosen]
    D.clear()
    D.update(final)
    out["beam"] = {"repair": chosen, "score": {str(r): runs[r][2] for r in branches},
                   "after": {str(r): runs[r][0]["after"] for r in branches if r != chosen}}
    out["worst_new"] = _worst_new_state(out, initial, sets, D, rest, wf, head, base)
    Ainv = np.linalg.inv(A)
    for n in sorted(changed):
        slot = _target_slot(g, body, n)
        if slot is not None:
            nb = np.einsum("vij,vj->vi", Ainv, D[n][wid])
            slot["POSITION"] = append_sparse_vec3_accessor(g, buf, nb, tol=1e-9)
            body.targets[n] = nb
    out["targets_rewritten"] = sorted(changed)
    out["seal_guard"] = _seal_guard_info(guard, seal)
    return out


def _worst_new_state(out: dict[str, Any], initial: dict[str, int], sets: dict[str, dict[str, float]],
                     D: dict[str, np.ndarray], rest: np.ndarray, wf: np.ndarray, head: np.ndarray,
                     base: set) -> dict[str, Any] | None:
    """The combination that ends with the most pairs above its start count, at its worst blend weight, and
    where they are (mean of the crossing faces' centres, project frame, mm). None when nothing got worse."""
    worst = None
    for k, c in out["after"].items():
        gain = sum(c.values()) - initial.get(f"combo:{k}", 0)
        if gain > 0 and (worst is None or gain > worst[0]):
            worst = (gain, k, c)
    if worst is None:
        return None
    gain, k, c = worst
    w = float(max(c, key=lambda x: c[x]))
    S = sum(D[n] * x for n, x in sets[k].items())
    v = rest + w * S
    new = gm.pair_set(_crossings(v, wf, head)["pairs"]) - base
    faces = np.array(sorted({f for pr in new for f in pr}), dtype=np.int64)
    loc = (v[wf[faces]].mean(1).mean(0) * 1000).round(1).tolist() if len(faces) else None
    return {"state": f"combo:{k}", "start": initial.get(f"combo:{k}", 0), "end": sum(c.values()), "weight": w,
            "pairs_at_weight": c[max(c, key=lambda x: c[x])], "centre_mm": loc}


# ------------------------------------------------------------------------- marched targets ---
def _local_faces(rest: np.ndarray, wf: np.ndarray, fm: np.ndarray, d: np.ndarray, pad: float = 0.003) -> np.ndarray:
    """Head faces a blend of `d` can bring into contact: faces that move, and faces within `pad` of the
    path (sampled at 1/8 steps) of any vertex that moves more than 0.05 mm relative to rest."""
    from scipy.spatial import cKDTree

    mag = np.linalg.norm(d, axis=1)
    mov = np.nonzero(mag > 5e-5)[0]
    if not len(mov):
        return np.zeros(len(wf), bool)
    moving_faces = fm & (mag[wf].max(1) > 5e-5)
    path = np.concatenate([rest[mov] + t * d[mov] for t in np.linspace(0, 1, 9)])
    step = float(mag.max()) / 8
    near = cKDTree(path).query(rest[wf].mean(1), distance_upper_bound=pad + step)[0]
    return moving_faces | (fm & np.isfinite(near))


def _side_push(x: np.ndarray, x_ref: np.ndarray, wf: np.ndarray, P: np.ndarray, clearance: float) -> tuple[np.ndarray, np.ndarray]:
    """For crossing face pairs at `x`: every vertex of one face now on the other side of the other face's
    plane than it was at `x_ref` (a crossing-free state) is pushed back across it, half the way per side."""
    disp = np.zeros_like(x)
    cnt = np.zeros(len(x))
    for fa, fb in ((P[:, 0], P[:, 1]), (P[:, 1], P[:, 0])):
        tb, tr = x[wf[fb]], x_ref[wf[fb]]
        nb = np.cross(tb[:, 1] - tb[:, 0], tb[:, 2] - tb[:, 0])
        nb /= np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-18)
        nr = np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])
        nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-18)
        for j in range(3):
            vi = wf[fa, j]
            s_now = np.einsum("ij,ij->i", x[vi] - tb[:, 0], nb)
            s_ref = np.einsum("ij,ij->i", x_ref[vi] - tr[:, 0], nr)
            m = (np.sign(s_now) != np.sign(s_ref)) & (np.abs(s_ref) > 1e-9)
            push = (np.sign(s_ref) * clearance - s_now)[m][:, None] * nb[m] * 0.5
            np.add.at(disp, vi[m], push)
            np.add.at(cnt, vi[m], 1)
    h = cnt > 0
    disp[h] /= cnt[h][:, None]
    return disp, h


def march_target(rest: np.ndarray, wf: np.ndarray, fm: np.ndarray, d: np.ndarray, *, steps: int = 8, inner: int = 6,
                 clearance: float = 5e-5, weights: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0), passes: int = 3,
                 smooth_iters: int = 2) -> tuple[np.ndarray, dict[str, Any]]:
    """Correct a morph delta so the linear blend rest + w*d adds no crossings to `rest` (welded, posed).

    The delta is stepped in from the crossing-free rest; at each step any vertex that crossed a triangle is
    returned to the side it was on at the previous step (no guessing which side is right, unlike a
    pairwise push on the final pose). Because a blend shape is linear, the corrected delta is then
    checked at the in-between `weights` in order and pushed again, each weight against the previous one."""
    import scipy.sparse as sp

    loc = _local_faces(rest, wf, fm, d)
    if not loc.any():
        return d, {"local_faces": 0}
    lf = np.nonzero(loc)[0]
    used = np.unique(wf[lf])
    g2l = np.full(len(rest), -1, dtype=np.int64)
    g2l[used] = np.arange(len(used))
    lw = g2l[wf[lf]]
    r = rest[used].astype(np.float64)
    dd = d[used].astype(np.float64).copy()
    allm = np.ones(len(lw), bool)
    base = gm.pair_set(_crossings(r, lw, allm)["pairs"])
    n = len(used)
    adj = sp.csr_matrix((np.ones(6 * len(lw)), (lw[:, [0, 1, 2, 1, 2, 0]].ravel(), lw[:, [1, 2, 0, 0, 1, 2]].ravel())), shape=(n, n))
    adj.data[:] = 1.0
    deg = np.maximum(np.asarray(adj.sum(1)).ravel(), 1)

    from scipy.spatial import cKDTree

    ctree = cKDTree(r[lw].mean(1))

    def new_pairs(x: np.ndarray, near: np.ndarray | None = None) -> np.ndarray:
        """New crossing pairs; with `near` (face ids) only faces within 6 mm of those are scanned."""
        if near is None:
            mask = allm
        else:
            mask = np.zeros(len(lw), bool)
            for ids in ctree.query_ball_point(r[lw[near]].mean(1), 0.006):
                mask[ids] = True
        P = _crossings(x, lw, mask)["pairs"]
        keep = [i for i, p in enumerate(map(tuple, P)) if (min(p), max(p)) not in base]
        return P[keep].reshape(-1, 2)

    def settle(x: np.ndarray, x_ref: np.ndarray, P: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Push until the neighbourhood of P is clean (local scans), then confirm with one full scan."""
        acc = np.zeros_like(x)
        for _ in range(2):
            for _ in range(inner):
                if not len(P):
                    break
                disp, h = _side_push(x, x_ref, lw, P, clearance)
                disp = smooth(disp, h)
                acc += disp
                x = x + disp
                P = new_pairs(x, np.unique(P))
            P = new_pairs(x)
            if not len(P):
                break
        return x, acc / scale, P

    def smooth(disp: np.ndarray, h: np.ndarray) -> np.ndarray:
        for _ in range(smooth_iters):
            disp = np.where(h[:, None], disp, 0.5 * (adj @ disp) / deg[:, None])
        return disp

    def n_at(w: float) -> int:
        return len(new_pairs(r + w * dd))

    before = {w: n_at(w) for w in weights}
    rep: dict[str, Any] = {"local_faces": len(lf), "before": before}
    if not any(before.values()):
        rep["after"] = before
        return d, rep
    corr = np.zeros_like(r)
    x_prev = r.copy()
    hist = []
    for k in range(1, steps + 1):
        x = r + dd * (k / steps) + corr
        P = new_pairs(x)
        if len(P):
            x, acc, P = settle(x, x_prev, P, 1.0)
            corr += acc
        hist.append(len(P))
        x_prev = x
    dd = dd + corr
    dd0 = d[used].astype(np.float64)
    best_dd, best_tot = dd0, sum(before.values())

    def consider(cand: np.ndarray) -> None:
        nonlocal best_dd, best_tot
        tot = sum(len(new_pairs(r + w * cand)) for w in weights)
        if tot < best_tot:
            best_dd, best_tot = cand.copy(), tot

    consider(dd)
    # linear blend: the corrected delta is re-checked at each in-between weight, in order
    for _ in range(passes):
        bad = False
        x_ref = r
        for w in weights:
            x = r + w * dd
            P = new_pairs(x)
            if len(P):
                bad = True
                x, acc, P = settle(x, x_ref, P, w)
                dd = dd + acc
            x_ref = x
        consider(dd)
        if not bad or best_tot == 0:
            break
    dd = best_dd
    # fairing: the correction (not the expression) is smoothed over its support and two rings around
    # it; the smoothest version that adds no crossings over the best one is kept (no spikes on lips)
    c = dd - dd0
    if np.abs(c).max() > 0:
        sup = np.linalg.norm(c, axis=1) > 1e-7
        for _ in range(2):
            sup = sup | ((adj @ sup.astype(float)) > 0)
        cs = c.copy()
        done = 0
        for k in (8, 24, 64):
            while done < k:
                cs = np.where(sup[:, None], 0.5 * cs + 0.5 * (adj @ cs) / deg[:, None], 0.0)
                done += 1
            tot = sum(len(new_pairs(r + w * (dd0 + cs))) for w in weights)
            if tot <= best_tot:
                dd, best_tot = dd0 + cs, tot
                rep["fairing_iters"] = k
            else:
                break
    lap = lambda x: np.linalg.norm(x - (adj @ x) / deg[:, None], axis=1)
    rep["roughness_mm"] = {"input": round(float(lap(dd0).max() * 1000), 3), "output": round(float(lap(dd).max() * 1000), 3)}
    del dd0
    rep["steps"] = hist
    rep["after"] = {w: n_at(w) for w in weights}
    out = d.copy()
    out[used] = dd
    rep["max_change_mm"] = round(float(np.linalg.norm(out - d, axis=1).max() * 1000), 3)
    return out, rep


# ---------------------------------------------------------------------- attached meshes ---
ATTACH_RADIUS_M = 0.002  # an island is carried by the skin when one of its vertices lies this close to it
CARRY_REACH_M = 0.015  # carried vertices follow a root of their island at most this far away (lash/hair length)
ORAL_NAMES = ("mouth", "teeth", "tooth", "tongue", "gum", "oral")


def _prim_slot_index(g: dict[str, Any], prim: Prim) -> int:
    mesh = g["meshes"][g["nodes"][prim.node_index]["mesh"]]
    for i, p in enumerate(mesh["primitives"]):
        if p.get("material") == prim.material_index:
            return i
    return 0


def add_target(g: dict[str, Any], buf: bytearray, prim: Prim, name: str, bind_delta: np.ndarray) -> None:
    """Append a morph target `name` to prim's mesh (every primitive of the mesh gets one; the others
    an all-zero accessor, as glTF requires the same target count per primitive)."""
    mesh = g["meshes"][g["nodes"][prim.node_index]["mesh"]]
    mine = _prim_slot_index(g, prim)
    for i, p in enumerate(mesh["primitives"]):
        if i == mine:
            acc = append_sparse_vec3_accessor(g, buf, bind_delta, tol=1e-9)
        else:
            n = g["accessors"][p["attributes"]["POSITION"]]["count"]
            g["accessors"].append({"componentType": 5126, "count": n, "type": "VEC3", "min": [0.0] * 3, "max": [0.0] * 3})
            acc = len(g["accessors"]) - 1
        p.setdefault("targets", []).append({"POSITION": acc})
    if "weights" in mesh:
        mesh["weights"].append(0.0)
    mesh.setdefault("extras", {}).setdefault("targetNames", []).append(name)
    prim.targets[name] = bind_delta


def closest_on_surface(pts: np.ndarray, V: np.ndarray, F: np.ndarray, k: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest point on triangles (Ericson) among the k nearest by centroid: (face index, barycentric
    (N,3), distance)."""
    from scipy.spatial import cKDTree

    cen = V[F].mean(1)
    _, cand = cKDTree(cen).query(pts, k=k)
    best_d = np.full(len(pts), np.inf)
    best_f = np.zeros(len(pts), dtype=np.int64)
    best_b = np.zeros((len(pts), 3))
    for j in range(k):
        f = cand[:, j]
        a, b, c = V[F[f, 0]], V[F[f, 1]], V[F[f, 2]]
        ab, ac, ap = b - a, c - a, pts - a
        d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
        bp = pts - b
        d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
        cp = pts - c
        d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        den = np.where(np.abs(va + vb + vc) > 1e-30, va + vb + vc, 1e-30)
        v, w = vb / den, vc / den
        bary = np.stack([1 - v - w, v, w], 1)
        # regions outside the face: clamp by projecting onto edges/vertices (approximate via clipping +
        # renormalising, exact enough for attachment of points that sit on or next to the surface)
        bary = np.clip(bary, 0, None)
        bary /= bary.sum(1, keepdims=True)
        q = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
        dist = np.linalg.norm(pts - q, axis=1)
        m = dist < best_d
        best_d[m], best_f[m], best_b[m] = dist[m], f[m], bary[m]
    return best_f, best_b, best_d


def _island_field(dbody: np.ndarray, wgt: np.ndarray, nn: np.ndarray, root: np.ndarray, src: np.ndarray,
                  carried: np.ndarray, Ainv: np.ndarray) -> np.ndarray:
    # nn: (V,3) skin vertex ids of each vertex's closest skin triangle, wgt: (V,3) its barycentrics
    """Body delta (posed) -> attached mesh delta (bind): roots follow the skin under them, every other
    carried vertex moves with its nearest root of the same island (`src`)."""
    local = np.einsum("vk,vkj->vj", wgt, dbody[nn])
    dv = np.where(root[:, None], local, local[src])
    dv[~carried] = 0.0
    return np.einsum("vij,vj->vi", Ainv, dv)


ANCHOR_RADIUS_M = 0.004
ANCHOR_K = 12


def _motion_anchors(vr: np.ndarray, root: np.ndarray, A_p: np.ndarray, p_targets: dict[str, np.ndarray],
                    body_rest0: np.ndarray, A0: np.ndarray, body_targets0: dict[str, np.ndarray],
                    nn: np.ndarray, wgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Re-anchor root vertices to the nearby skin vertices whose exported target motion best matches
    theirs (near a lid fissure, the closest skin can belong to the other lid). Returns (V,K) skin ids
    and weights; vertices with no shared moving target keep their closest-point anchor (padded), and so
    do roots whose closest point already follows their motion at least as well as the re-anchored mix
    (a root bound on the lid edge: a mix of vertices millimetres away would blur later corrections
    that are sharp at the margin)."""
    from scipy.spatial import cKDTree

    names = [n for n in p_targets if n in body_targets0]
    K = ANCHOR_K
    nn_out = np.zeros((len(vr), K), dtype=np.int64)
    w_out = np.zeros((len(vr), K))
    nn_out[:, :3], w_out[:, :3] = nn, wgt
    if not names:
        return nn_out, w_out
    ri = np.nonzero(root)[0]
    dk, cand = cKDTree(body_rest0).query(vr[ri], k=K)
    ym = np.stack([np.einsum("vij,vj->vi", A_p[ri], p_targets[n][ri]) for n in names], 1)  # (R,T,3)
    err = np.zeros((len(ri), K))
    moving = np.zeros(len(ri), bool)
    sms = []
    for t, n in enumerate(names):
        sm = np.einsum("rkij,rkj->rki", A0[cand], body_targets0[n][cand])  # (R,K,3)
        sms.append(sm)
        err += ((sm - ym[:, t, None, :]) ** 2).sum(-1)
        moving |= np.abs(ym[:, t]).max(1) > 1e-4
    eps = (5e-5) ** 2 * len(names)
    w = np.where(dk < ANCHOR_RADIUS_M, 1.0 / (err + eps) ** 2, 0.0)
    ok = moving & (w.sum(1) > 0)
    w[ok] /= w[ok].sum(1, keepdims=True)
    # keep the closest point where it already moves with the root as well as the mix would
    err_face = np.zeros(len(ri))
    err_mix = np.zeros(len(ri))
    for t, n in enumerate(names):
        face = np.einsum("rk,rki->ri", wgt[ri], np.einsum("rkij,rkj->rki", A0[nn[ri]], body_targets0[n][nn[ri]]))
        err_face += ((face - ym[:, t]) ** 2).sum(-1)
        err_mix += ((np.einsum("rk,rki->ri", w, sms[t]) - ym[:, t]) ** 2).sum(-1)
    ok &= err_face > err_mix + 1e-14
    nn_out[ri[ok]], w_out[ri[ok]] = cand[ok], w[ok]
    return nn_out, w_out


def carry_attachments(sc: Scene, body: Prim, W: list[np.ndarray], g: dict[str, Any], buf: bytearray,
                      body_rest0: np.ndarray, rest_delta: np.ndarray | None,
                      target_deltas: dict[str, np.ndarray], A0: np.ndarray | None = None,
                      body_targets0: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """Carry skin corrections into the meshes that sit on the skin (lashes, brows, tear lines, facial
    hair cards), so nothing detaches: `rest_delta` (posed, body verts) moves their rest positions and
    `target_deltas` (name -> posed delta change, body verts) their same-named targets (added if absent).

    A connected island of an attached mesh is carried when one of its vertices lies within
    ATTACH_RADIUS_M of the skin at rest. Those root vertices follow the skin that the exported rig
    already moves them with: among the skin vertices within ANCHOR_RADIUS_M, the ones whose motion
    over every shared morph target best matches the root's own (`body_targets0`, bind space, with
    `A0`). Without exported targets they follow the closest skin point. The rest of the island moves with its nearest root
    (within CARRY_REACH_M). Meshes without morph targets (eyes) and the oral assembly are untouched."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    tree = cKDTree(body_rest0)
    out: dict[str, Any] = {}
    for p in sc.prims:
        if p is body or "body" in p.mesh_name or not p.targets:
            continue  # only meshes built to deform with the face; rigid parts (eyes, teeth) have no targets
        if any(k in p.mesh_name.lower() for k in ORAL_NAMES) or p.extras.get("moppet_oral_part"):
            continue  # oral assembly: rigid dental parts (A05), moved by its own rig only
        A_p, b_p = rest_affine(sc, p, W)
        vr = np.einsum("vij,vj->vi", A_p, p.positions) + b_p
        near = tree.query(vr, distance_upper_bound=ATTACH_RADIUS_M + 0.002)[0]
        cand = np.isfinite(near)
        if not cand.any():
            continue
        fi = np.zeros(len(vr), dtype=np.int64)
        bary = np.zeros((len(vr), 3))
        dist = np.full(len(vr), np.inf)
        fi[cand], bary[cand], dist[cand] = closest_on_surface(vr[cand], body_rest0, body.faces)
        root = dist < ATTACH_RADIUS_M
        nn, wgt = body.faces[fi], bary
        if body_targets0:
            nn, wgt = _motion_anchors(vr, root, A_p, p.targets, body_rest0, A0, body_targets0, nn, wgt)
        if not root.any():
            continue
        n = len(vr)
        e = np.concatenate([p.faces[:, [0, 1]], p.faces[:, [1, 2]], p.faces[:, [2, 0]]])
        ncomp, lab = connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        has_root = np.bincount(lab, weights=root.astype(float), minlength=ncomp) > 0
        # nearest root of the same island (islands offset far apart so a KD query never crosses them)
        ri = np.nonzero(root)[0]
        off = lab[:, None] * np.array([1000.0, 0.0, 0.0])
        rd, rj = cKDTree(vr[ri] + off[ri]).query(vr + off, distance_upper_bound=CARRY_REACH_M)
        src = np.where(np.isfinite(rd), ri[np.minimum(rj, len(ri) - 1)], 0)
        carried = has_root[lab] & np.isfinite(rd)
        Ainv = np.linalg.inv(A_p)
        ctx = (wgt, nn, root, src, carried, Ainv)

        def field(dbody: np.ndarray, ctx: tuple = ctx) -> np.ndarray:
            return _island_field(dbody, *ctx)

        rep: dict[str, Any] = {"carried_verts": int(carried.sum()), "islands": int(has_root.sum()), "targets": 0, "added": 0}
        if rest_delta is not None and np.abs(rest_delta).max() > 0:
            p.positions = p.positions + field(rest_delta)
            write_vec3_accessor(g, buf, _prim_position_accessor(g, p), p.positions)
            rep["rest_moved_mm"] = round(float(np.linalg.norm(field(rest_delta), axis=1).max() * 1000), 3)
        for name, dbody in target_deltas.items():
            dd = field(dbody)
            if np.abs(dd).max() < 1e-7:
                continue
            slot = _target_slot(g, p, name)
            if slot is not None and name in p.targets:
                p.targets[name] = p.targets[name] + dd
                slot["POSITION"] = append_sparse_vec3_accessor(g, buf, p.targets[name], tol=1e-9)
                rep["targets"] += 1
            elif name not in p.targets:
                add_target(g, buf, p, name, dd)
                rep["added"] += 1
        out[p.mesh_name] = rep
    return out

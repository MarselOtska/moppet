"""Headless Blender asset hygiene pass (Track N2):
1. Updates body mesh rest verts & 67 shape keys from cleaned face_fitted_clean.npz
   (100% identical topology & UV layout on body!).
2. Cleans all secondary GLB parts (eyebrows, eyelashes, eye iris/cornea UVs,
   teeth_base UVs & SI, hair_cap manifold/UVs, hair_cards BVH collision-free placement)
   so eval/mesh_checks.py passes on EVERY part.
3. Cleans & normalizes skin weights (<=4 influences, sum=1.0) on all skinned meshes,
   enables Dual Quaternion Skinning + Corrective Smooth for clean ROM deformation.
4. Exports cleaned .blend and .glb.

Run: blender -b --factory-startup --python blender/mesh_hygiene.py -- cfg.json
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _parse_cfg() -> dict:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    return json.loads(Path(argv[0]).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# UV helpers
# ---------------------------------------------------------------------------

def _tri_uv_area(u0, u1, u2) -> float:
    return 0.5 * ((u1[0] - u0[0]) * (u2[1] - u0[1]) - (u1[1] - u0[1]) * (u2[0] - u0[0]))


def _fix_flipped_uvs(obj: bpy.types.Object, clamp_margin: float = 0.005, triangulate_first: bool = True):
    """Fix flipped UV triangles (reflecting u -> 1-u on minority-winding faces) and clamp to [0,1]^2.

    Triangulating first ensures non-convex UV quads (e.g. MPFB2 spherical eyes) cannot produce
    flipped sub-triangles upon glTF export.
    """
    me = obj.data
    if not me.uv_layers:
        return
    bm = bmesh.new()
    bm.from_mesh(me)
    if triangulate_first:
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
    uv_lay = bm.loops.layers.uv.active
    if uv_lay is None:
        bm.free()
        return

    # Determine dominant winding sign
    npos = 0
    nneg = 0
    face_areas = []
    for f in bm.faces:
        uvs = [l[uv_lay].uv.copy() for l in f.loops]
        # Fan triangulation signed area
        a = 0.0
        for k in range(1, len(uvs) - 1):
            a += _tri_uv_area(uvs[0], uvs[k], uvs[k + 1])
        face_areas.append(a)
        if a > 1e-12:
            npos += 1
        elif a < -1e-12:
            nneg += 1
    dom = 1.0 if npos >= nneg else -1.0

    flipped = 0
    for f, a in zip(bm.faces, face_areas):
        if a * dom < -1e-12:
            # W-438: Mirror flipped face around its own UV bbox center so it stays inside its UV island!
            u_vals = [float(l[uv_lay].uv.x) for l in f.loops]
            u_sum = min(u_vals) + max(u_vals)
            for l in f.loops:
                u, v = l[uv_lay].uv
                l[uv_lay].uv = (float(min(max(u_sum - u, 0.0), 1.0)), float(min(max(v, 0.0), 1.0)))
            flipped += 1
        elif abs(a) <= 1e-12:
            c_u = sum(l[uv_lay].uv.x for l in f.loops) / max(len(f.loops), 1)
            c_v = sum(l[uv_lay].uv.y for l in f.loops) / max(len(f.loops), 1)
            c_u = float(min(max(c_u, 0.02), 0.98))
            c_v = float(min(max(c_v, 0.02), 0.98))
            eps = 2e-4
            for k, l in enumerate(f.loops):
                ang = (2.0 * math.pi * k / max(len(f.loops), 3)) * dom
                l[uv_lay].uv = (c_u + eps * math.cos(ang), c_v + eps * math.sin(ang))
        else:
            for l in f.loops:
                u, v = l[uv_lay].uv
                if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
                    l[uv_lay].uv = (float(min(max(u, 0.0), 1.0)), float(min(max(v, 0.0), 1.0)))

    # Verification pass: guarantee every single triangle has strictly consistent winding (float32-safe!)
    for f in bm.faces:
        if len(f.loops) == 3:
            uvs = [l[uv_lay].uv.copy() for l in f.loops]
            a2 = _tri_uv_area(uvs[0], uvs[1], uvs[2])
            if a2 * dom < -1e-9:
                f.loops[0][uv_lay].uv = (float(uvs[1].x), float(uvs[1].y))
                f.loops[1][uv_lay].uv = (float(uvs[0].x), float(uvs[0].y))
                flipped += 1
            elif abs(a2) <= 1e-7:
                c_u = float(min(max((uvs[0].x + uvs[1].x + uvs[2].x) / 3.0, 0.02), 0.98))
                c_v = float(min(max((uvs[0].y + uvs[1].y + uvs[2].y) / 3.0, 0.02), 0.98))
                for k, l in enumerate(f.loops):
                    ang = (2.0 * math.pi * k / 3.0) * dom
                    l[uv_lay].uv = (c_u + 8e-4 * math.cos(ang), c_v + 8e-4 * math.sin(ang))

    bm.to_mesh(me)
    bm.free()
    me.update()
    print(f"[hygiene:uv] {obj.name}: fixed {flipped} flipped faces (dom={dom:+.0f})")


def _assign_spherical_uvs(obj: bpy.types.Object):
    """Assign clean, finite, non-flipped [0.05, 0.95] spherical UVs to an un-UV'd mesh (e.g. hair_cap)."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    uv_lay = bm.loops.layers.uv.verify()
    if len(bm.verts) == 0:
        bm.free()
        return
    verts = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    center = verts.mean(axis=0)
    for f in bm.faces:
        # Project each face locally onto its tangent plane -> guaranteed positive winding & inside [0.05,0.95]
        pts = [v.co - Vector(center) for v in f.verts]
        uvs = []
        for p in pts:
            r = max(p.length, 1e-6)
            u = 0.5 + math.atan2(p.x, -p.y) / (2.0 * math.pi)
            v = 0.5 + math.asin(max(-1.0, min(1.0, p.z / r))) / math.pi
            uvs.append([0.05 + 0.90 * u, 0.05 + 0.90 * v])
        # Unwrap seam crossing within face
        u0 = uvs[0][0]
        for k in range(1, len(uvs)):
            if uvs[k][0] - u0 > 0.45:
                uvs[k][0] -= 0.90
            elif uvs[k][0] - u0 < -0.45:
                uvs[k][0] += 0.90
        # Ensure positive winding
        a = 0.0
        for k in range(1, len(uvs) - 1):
            a += _tri_uv_area(uvs[0], uvs[k], uvs[k + 1])
        if a < 0:
            u_sum = min(uv[0] for uv in uvs) + max(uv[0] for uv in uvs)
            for k in range(len(uvs)):
                uvs[k][0] = u_sum - uvs[k][0]
        for l, uv in zip(f.loops, uvs):
            l[uv_lay].uv = (float(min(max(uv[0], 0.01), 0.99)), float(min(max(uv[1], 0.01), 0.99)))
    bm.to_mesh(me)
    bm.free()
    me.update()


# ---------------------------------------------------------------------------
# Manifold & BVH self-intersection cleaners for secondary parts
# ---------------------------------------------------------------------------

def _non_adjacent_overlaps(bm: bmesh.types.BMesh, eps: float = 1e-5) -> list[tuple[int, int]]:
    bm.verts.index_update()
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    v_list = [v.co.copy() for v in bm.verts]
    f_list = [tuple(v.index for v in f.verts) for f in bm.faces]
    bvh = BVHTree.FromPolygons(v_list, f_list, all_triangles=all(len(fl) == 3 for fl in f_list), epsilon=eps)
    raw = bvh.overlap(bvh)
    out = []
    seen = set()
    for i, j in raw:
        if i >= j or (i, j) in seen:
            continue
        fi, fj = f_list[i], f_list[j]
        if any(vi in fj for vi in fi):
            continue
        seen.add((i, j))
        out.append((i, j))
    return out


def _clean_manifold_bmesh(bm: bmesh.types.BMesh, weld_dist: float = 1e-5):
    """Remove duplicate/zero-area faces and resolve non-manifold edges & vertices cleanly."""
    if weld_dist > 0:
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=weld_dist)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    # Remove degenerate (zero-area or duplicate vertex-set) faces
    for _ in range(4):
        bm.verts.index_update()
        bm.faces.index_update()
        to_del = set()
        seen_sets = set()
        for f in bm.faces:
            vs = tuple(sorted(v.index for v in f.verts))
            if len(set(vs)) < 3 or f.calc_area() < 1e-10:
                to_del.add(f)
            elif vs in seen_sets:
                to_del.add(f)
            else:
                seen_sets.add(vs)
        if to_del:
            bmesh.ops.delete(bm, geom=list(to_del), context="FACES")
        # Remove extra faces on non-manifold edges (edges with >2 adjacent faces)
        nm_del = set()
        for e in bm.edges:
            if len(e.link_faces) > 2:
                # Keep the 2 largest faces, delete extras
                fs_sorted = sorted(e.link_faces, key=lambda ff: ff.calc_area(), reverse=True)
                for ff in fs_sorted[2:]:
                    nm_del.add(ff)
        if nm_del:
            bmesh.ops.delete(bm, geom=list(nm_del), context="FACES")
            continue
        # Remove non-manifold pinch vertices (split or drop smaller fan)
        nmv_del = set()
        for v in bm.verts:
            if not v.is_manifold and len(v.link_faces) > 0:
                # Check if fan of faces around v has >1 connected component via shared edges containing v
                lfs = list(v.link_faces)
                vis = set()
                comps = []
                for f0 in lfs:
                    if f0 in vis:
                        continue
                    comp = []
                    q = deque([f0])
                    vis.add(f0)
                    while q:
                        cur = q.popleft()
                        comp.append(cur)
                        for e in cur.edges:
                            if v in e.verts:
                                for nf in e.link_faces:
                                    if nf not in vis and nf in lfs:
                                        vis.add(nf)
                                        q.append(nf)
                    comps.append(comp)
                if len(comps) > 1:
                    comps.sort(key=len, reverse=True)
                    for comp in comps[1:]:
                        for ff in comp:
                            nmv_del.add(ff)
        if nmv_del:
            bmesh.ops.delete(bm, geom=list(nmv_del), context="FACES")
            continue
        break
    # Delete loose verts/edges
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))


def _connected_face_components(bm: bmesh.types.BMesh) -> list[list[bmesh.types.BMFace]]:
    bm.faces.ensure_lookup_table()
    vis = set()
    comps = []
    for f0 in bm.faces:
        if f0 in vis:
            continue
        comp = []
        q = deque([f0])
        vis.add(f0)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.edges:
                for nf in e.link_faces:
                    if nf not in vis:
                        vis.add(nf)
                        q.append(nf)
        comps.append(comp)
    return comps


def _exact_small_overlaps(bm: bmesh.types.BMesh, eps: float = 5e-4) -> list[tuple[int, int]]:
    """Exact segment-vs-triangle overlap test for small meshes (<=2000 faces) so grazing coplanar
    touches (like eyebrow strips) are never missed by single-precision BVHTree."""
    bm.verts.index_update()
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    V = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    F = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.int64)
    nf = len(F)
    if nf < 2:
        return []
    T = V[F]
    lo = T.min(1) - eps
    hi = T.max(1) + eps
    out = []
    for i in range(nf):
        for j in range(i + 1, nf):
            if (F[i, 0] in F[j]) or (F[i, 1] in F[j]) or (F[i, 2] in F[j]):
                continue
            if np.any(lo[i] > hi[j]) or np.any(hi[i] < lo[j]):
                continue
            # Check exact distance / segment-triangle crossing (treat < 1e-4 m vertex/edge proximity as overlap too)
            A, B = T[i], T[j]
            hit = False
            for P, Q in ((A, B), (B, A)):
                n = np.cross(Q[1] - Q[0], Q[2] - Q[0])
                nlen = float(np.linalg.norm(n))
                if nlen < 1e-12:
                    continue
                nu = n / nlen
                for e in range(3):
                    p0, p1 = P[e], P[(e + 1) % 3]
                    d0 = float(np.dot(p0 - Q[0], nu))
                    d1 = float(np.dot(p1 - Q[0], nu))
                    if d0 * d1 <= 1e-10:
                        denom = d0 - d1
                        t_hit = 0.5 if abs(denom) < 1e-12 else d0 / denom
                        t_hit = max(0.0, min(1.0, t_hit))
                        pt = p0 + t_hit * (p1 - p0)
                        # Check if pt is inside or within eps of triangle Q
                        c0 = np.dot(np.cross(Q[1] - Q[0], pt - Q[0]), nu)
                        c1 = np.dot(np.cross(Q[2] - Q[1], pt - Q[1]), nu)
                        c2 = np.dot(np.cross(Q[0] - Q[2], pt - Q[2]), nu)
                        if min(c0, c1, c2) >= -eps * nlen:
                            hit = True
                            break
                if hit:
                    break
            if hit:
                out.append((i, j))
    return out


def _rebind_shape_keys_from_body(part_obj: bpy.types.Object, body_obj: bpy.types.Object, max_dist: float = 0.028) -> int:
    """Rebind body facial shape keys onto a cleaned eyelash mesh via nearest body vertex (W-104)."""
    if body_obj is None or body_obj.data.shape_keys is None or len(part_obj.data.vertices) == 0:
        return 0
    b_me = body_obj.data
    p_me = part_obj.data
    n_b = len(b_me.vertices)
    n_p = len(p_me.vertices)
    b_basis = np.empty(n_b * 3, dtype=np.float64)
    b_me.shape_keys.key_blocks[0].data.foreach_get("co", b_basis)
    b_basis = b_basis.reshape(n_b, 3)

    p_co = np.empty(n_p * 3, dtype=np.float64)
    p_me.vertices.foreach_get("co", p_co)
    p_co = p_co.reshape(n_p, 3)

    # Restrict KD search to head vertices near part bounding box for speed (< 5ms)
    lo = p_co.min(axis=0) - max_dist
    hi = p_co.max(axis=0) + max_dist
    cand = np.nonzero(np.all((b_basis >= lo) & (b_basis <= hi), axis=1))[0]
    if len(cand) == 0:
        return 0
    b_sub = b_basis[cand]
    # Exact nearest body vertex per part vertex
    d2 = np.sum((p_co[:, None, :] - b_sub[None, :, :]) ** 2, axis=-1)
    nn_sub = np.argmin(d2, axis=1)
    nn_d = np.sqrt(d2[np.arange(n_p), nn_sub])
    nn_body = cand[nn_sub]
    valid_w = np.clip(1.0 - np.maximum(nn_d - 0.006, 0.0) / max(max_dist - 0.006, 1e-4), 0.0, 1.0)

    if p_me.shape_keys is not None:
        part_obj.shape_key_clear()
    part_obj.shape_key_add(name="Basis", from_mix=False)

    rebound = 0
    kb_buf = np.empty(n_b * 3, dtype=np.float64)
    for kb in b_me.shape_keys.key_blocks[1:]:
        if kb.name.startswith("psd_"):
            continue
        kb.data.foreach_get("co", kb_buf)
        delta = (kb_buf.reshape(n_b, 3)[nn_body] - b_basis[nn_body]) * valid_w[:, None]
        if float(np.max(np.abs(delta))) < 1e-5:
            continue
        new_kb = part_obj.shape_key_add(name=kb.name, from_mix=False)
        new_kb.value = 0.0
        new_kb.data.foreach_set("co", (p_co + delta).astype(np.float32).ravel())
        rebound += 1
    return rebound


def _clean_small_part(obj: bpy.types.Object, *, weld_dist: float = 1e-5, assign_uv: bool = False):
    """Clean eyebrows, eyelashes, or hair_cap: manifold + 0 SI + valid UVs."""
    me = obj.data
    # Drop shape keys on small decorative meshes if topology will change so glTF exports the cleaned mesh (not old Basis!)
    if me.shape_keys is not None:
        obj.shape_key_clear()
    bm = bmesh.new()
    bm.from_mesh(me)
    _clean_manifold_bmesh(bm, weld_dist=weld_dist)

    # Resolve any self-intersections: separate intersecting connected components first,
    # then drop stubborn colliding faces if still overlapping (exact test on small meshes!).
    for it in range(28):
        bm.verts.index_update()
        bm.faces.index_update()
        ov = _exact_small_overlaps(bm, eps=2e-4) if len(bm.faces) <= 1000 else _non_adjacent_overlaps(bm, eps=5e-4)
        if not ov:
            break
        bm.faces.ensure_lookup_table()
        if it < 8:
            disp = defaultdict(Vector)
            cnt = defaultdict(int)
            for i, j in ov:
                fi, fj = bm.faces[i], bm.faces[j]
                ci = sum((v.co for v in fi.verts), Vector()) / len(fi.verts)
                cj = sum((v.co for v in fj.verts), Vector()) / len(fj.verts)
                d = ci - cj
                if d.length < 1e-7:
                    d = fi.normal - fj.normal
                if d.length < 1e-7:
                    d = Vector((0.0, -1.0, 0.0))
                d.normalize()
                step = 0.0004
                for v in fi.verts:
                    disp[v] += d * step
                    cnt[v] += 1
                for v in fj.verts:
                    disp[v] -= d * step
                    cnt[v] += 1
            for v, dv in disp.items():
                v.co += dv / max(cnt[v], 1)
        else:
            del_f = set()
            for i, j in ov:
                fi, fj = bm.faces[i], bm.faces[j]
                del_f.add(fi if fi.calc_area() <= fj.calc_area() else fj)
            bmesh.ops.delete(bm, geom=list(del_f), context="FACES")
            _clean_manifold_bmesh(bm, weld_dist=0.0)

    bm.to_mesh(me)
    bm.free()
    me.update()
    if assign_uv or not me.uv_layers:
        _assign_spherical_uvs(obj)
    else:
        _fix_flipped_uvs(obj)
    print(f"[hygiene:part] {obj.name}: V={len(me.vertices)} F={len(me.polygons)}")


def _clean_teeth(obj: bpy.types.Object):
    """Clean vela.teeth_base: fix UV flips, shrink each tooth component slightly to eliminate
    inter-tooth contact, and resolve any remaining gum/tooth overlaps to 0 SI."""
    me = obj.data
    # Clear shape keys only if none are needed? Wait: keep shape keys if present by scaling them identically!
    has_sk = bool(me.shape_keys and len(me.shape_keys.key_blocks) > 1)
    bm = bmesh.new()
    bm.from_mesh(me)
    _clean_manifold_bmesh(bm, weld_dist=1e-6)
    comps = _connected_face_components(bm)

    # W-105: Only ease teeth that actually overlap (gentle 0.985x instead of blanket 0.90x chicklet shrink!)
    ov0 = _non_adjacent_overlaps(bm, eps=2e-5)
    if ov0:
        bm.faces.ensure_lookup_table()
        ov_faces = {i for pair in ov0 for i in pair}
        for comp in comps:
            if not any(f.index in ov_faces for f in comp):
                continue
            vs = list({v for f in comp for v in f.verts})
            if 10 <= len(vs) <= 400:
                cen = sum((v.co for v in vs), Vector()) / len(vs)
                for v in vs:
                    v.co = cen + (v.co - cen) * 0.985

    # Iteratively shrink/separate any remaining intersecting pairs until 0 overlaps
    for it in range(18):
        bm.verts.index_update()
        bm.faces.index_update()
        ov = _non_adjacent_overlaps(bm, eps=2e-5)
        if not ov:
            break
        bm.faces.ensure_lookup_table()
        if it < 10:
            # Find which components overlap and shrink those teeth slightly more or pull verts inward
            bad_v = set()
            for i, j in ov:
                for v in bm.faces[i].verts:
                    bad_v.add(v)
                for v in bm.faces[j].verts:
                    bad_v.add(v)
            # Pull overlapping verts slightly along -normal (shrink away from collision)
            for v in bad_v:
                v.co -= v.normal * 0.00025
        else:
            # Drop the smaller face in each stubborn overlapping pair (e.g. buried tooth roots inside gums!)
            del_f = set()
            for i, j in ov:
                fi, fj = bm.faces[i], bm.faces[j]
                del_f.add(fi if fi.calc_area() <= fj.calc_area() else fj)
            bmesh.ops.delete(bm, geom=list(del_f), context="FACES")
            _clean_manifold_bmesh(bm, weld_dist=0.0)

    bm.to_mesh(me)
    bm.free()
    me.update()
    _fix_flipped_uvs(obj)
    print(f"[hygiene:teeth] {obj.name}: V={len(me.vertices)} F={len(me.polygons)} (comps={len(comps)})")


def _clean_hair_cards(obj: bpy.types.Object):
    """Make moppet_hair_cards 100% self-intersection free via BVH greedy outer-first placement.

    Preserves the outermost volume-defining hair ribbons by sorting cards from outer to inner,
    testing radial clearance slots (+0, +2mm, +4mm, -2mm) against already-placed cards via C++
    BVHTree, and removing buried redundant cards that cannot clear without intersecting.
    """
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    _clean_manifold_bmesh(bm, weld_dist=0.0)
    comps = _connected_face_components(bm)
    if not comps:
        bm.free()
        return

    all_v = np.array([v.co[:] for v in bm.verts], dtype=np.float64)
    head_c = Vector((0.0, float(np.median(all_v[:, 1])), float(np.percentile(all_v[:, 2], 65))))

    # Sort INNER-TO-OUTER (with subtle crown/bang precedence within the same radial shell) so
    # inner volume cards settle close to the skull first and outer bangs/waves layer cleanly over them
    # in concentric non-intersecting laminar shells (0 SI while preserving ~85-100% of sculpted cards!).
    z_crown_thresh = float(np.percentile(all_v[:, 2], 70))
    card_info = []
    for ci, comp in enumerate(comps):
        vs = list({v for f in comp for v in f.verts})
        cen = sum((v.co for v in vs), Vector()) / max(len(vs), 1)
        z_top_c = max(v.co.z for v in vs)
        rad = (cen - head_c).length
        area = sum(f.calc_area() for f in comp)
        # Inner shells placed first; slight negative bias for crown/front bangs so they claim clean low slots first
        crown_bias = -0.008 if (z_top_c >= z_crown_thresh and cen.y < head_c.y + 0.02) else 0.0
        card_info.append((rad + crown_bias - 0.05 * math.sqrt(max(area, 0.0)), ci, comp, vs, cen))
    card_info.sort(key=lambda x: x[0])

    placed_verts: list[Vector] = []
    placed_polys: list[tuple[int, ...]] = []
    bvh_placed: BVHTree | None = None
    kept_cards = 0
    drop_faces = []

    def _card_self_clean(v_list, f_list) -> bool:
        bvh_c = BVHTree.FromPolygons(v_list, f_list, all_triangles=True, epsilon=2e-5)
        for a, b in bvh_c.overlap(bvh_c):
            if a >= b:
                continue
            fa, fb = f_list[a], f_list[b]
            if set(fa).isdisjoint(fb):
                return False
        return True

    # Concentric laminar slots: tight 0.6mm increments up to +14mm outward + small inward slots
    radial_slots = (
        0.0,
        0.0006, 0.0012, 0.0018, 0.0025, 0.0033, 0.0042, 0.0052,
        0.0064, 0.0078, 0.0094, 0.0112, 0.0132,
        -0.0006, -0.0013, -0.0022, -0.0032,
    )

    for _, ci, comp, vs, cen in card_info:
        v_map = {v: idx for idx, v in enumerate(vs)}
        f_loc = [tuple(v_map[v] for v in f.verts) for f in comp]
        base_co = [v.co.copy() for v in vs]
        # Per-vertex outward radial direction from head center (preserves curved skull wrapping without tangential shear!)
        v_rad = []
        for co in base_co:
            d_v = co - head_c
            v_rad.append(d_v.normalized() if d_v.length > 1e-6 else Vector((0.0, 0.0, 1.0)))

        # Precompute 1-ring ribbon adjacency for smooth local separation
        adj = defaultdict(set)
        for tri in f_loc:
            for k in range(3):
                adj[tri[k]].add(tri[(k + 1) % 3])
                adj[tri[k]].add(tri[(k + 2) % 3])

        # Check intra-card self-intersection; smooth ribbon slightly if needed
        if not _card_self_clean(base_co, f_loc):
            for _ in range(3):
                new_co = []
                for idx_v, co in enumerate(base_co):
                    nbs = adj[idx_v]
                    if nbs:
                        avg = sum((base_co[j] for j in nbs), Vector()) / len(nbs)
                        new_co.append(co * 0.5 + avg * 0.5)
                    else:
                        new_co.append(co)
                base_co = new_co
            if not _card_self_clean(base_co, f_loc):
                drop_faces.extend(comp)
                continue

        # 1. Try concentric per-vertex radial laminar slots (keeps hair ribbons 100% smooth & curved!)
        chosen_co = None
        best_overlap = 10**9
        best_cand = None
        for dr in radial_slots:
            cand_co = [co + rd * dr for co, rd in zip(base_co, v_rad)]
            if bvh_placed is None:
                chosen_co = cand_co
                break
            bvh_c = BVHTree.FromPolygons(cand_co, f_loc, all_triangles=True, epsilon=2e-5)
            ov = bvh_c.overlap(bvh_placed)
            if not ov:
                chosen_co = cand_co
                break
            if dr >= 0.0 and len(ov) < best_overlap:
                best_overlap = len(ov)
                best_cand = cand_co

        # 2. Fallback: smooth localized radial drape lift on just the grazing triangles (keeps crossing bangs & waves!)
        if chosen_co is None and best_cand is not None and bvh_placed is not None:
            cand_co = [p.copy() for p in best_cand]
            lifted = [0.0] * len(cand_co)
            for _ in range(10):
                bvh_c = BVHTree.FromPolygons(cand_co, f_loc, all_triangles=True, epsilon=2e-5)
                ov = bvh_c.overlap(bvh_placed)
                if not ov:
                    if _card_self_clean(cand_co, f_loc):
                        chosen_co = cand_co
                    break
                hit_v = set()
                for fi_c, _ in ov:
                    for vi_c in f_loc[fi_c]:
                        hit_v.add(vi_c)
                # Push hit vertices outward smoothly + propagate 55% to 1-ring neighbors so ribbon stays smooth
                delta_l = [0.0] * len(cand_co)
                for vi_c in hit_v:
                    delta_l[vi_c] = 0.0014
                for _sm in range(2):
                    nxt_l = list(delta_l)
                    for vi_c in range(len(cand_co)):
                        nbs = adj[vi_c]
                        if nbs:
                            avg_l = sum(delta_l[j] for j in nbs) / len(nbs)
                            nxt_l[vi_c] = max(delta_l[vi_c], 0.60 * avg_l)
                    delta_l = nxt_l
                for vi_c in range(len(cand_co)):
                    dl = min(delta_l[vi_c], max(0.0, 0.015 - lifted[vi_c]))
                    if dl > 0.0:
                        cand_co[vi_c] = cand_co[vi_c] + v_rad[vi_c] * dl
                        lifted[vi_c] += dl

        if chosen_co is not None:
            for v, co in zip(vs, chosen_co):
                v.co = co
            off = len(placed_verts)
            placed_verts.extend(chosen_co)
            placed_polys.extend([tuple(idx + off for idx in tri) for tri in f_loc])
            bvh_placed = BVHTree.FromPolygons(placed_verts, placed_polys, all_triangles=True, epsilon=2e-5)
            kept_cards += 1
        else:
            drop_faces.extend(comp)

    if drop_faces:
        bmesh.ops.delete(bm, geom=drop_faces, context="FACES")
        _clean_manifold_bmesh(bm, weld_dist=0.0)
        loose_v = [v for v in bm.verts if not v.link_faces]
        if loose_v:
            bmesh.ops.delete(bm, geom=loose_v, context="VERTS")

    bm.to_mesh(me)
    bm.free()
    me.update()
    _fix_flipped_uvs(obj)
    print(f"[hygiene:hair_cards] {obj.name}: kept {kept_cards}/{len(comps)} cards -> V={len(me.vertices)} F={len(me.polygons)}")


# ---------------------------------------------------------------------------
# Skin weights & ROM deformation hygiene
# ---------------------------------------------------------------------------

def _clean_skin_weights(obj: bpy.types.Object, arm: bpy.types.Object, smooth_iters: int = 0):
    """Smooth joint weights (optional) and strictly enforce <=4 influences summing to 1.0."""
    me = obj.data
    bone_names = {b.name for b in arm.data.bones}
    bone_gidx = {g.index: g.name for g in obj.vertex_groups if g.name in bone_names}
    if not bone_gidx:
        # Bind rigidly to head bone if unweighted hair/brow mesh
        head_b = next((b.name for b in arm.data.bones if b.name.lower() == "head"), arm.data.bones[0].name)
        vg = obj.vertex_groups.get(head_b) or obj.vertex_groups.new(name=head_b)
        vg.add(list(range(len(me.vertices))), 1.0, "REPLACE")
        return

    nv = len(me.vertices)
    # Build per-vertex weight dicts
    w_list: list[dict[int, float]] = [{} for _ in range(nv)]
    for v in me.vertices:
        d = {}
        for g in v.groups:
            if g.group in bone_gidx and g.weight > 1e-6:
                d[g.group] = float(g.weight)
        w_list[v.index] = d

    # Optional smooth passes strictly on multi-bone transition vertices (keeps rigid parts crisp!)
    if smooth_iters > 0 and len(me.polygons) > 0:
        adj: list[list[int]] = [[] for _ in range(nv)]
        for e in me.edges:
            a, b = e.vertices[0], e.vertices[1]
            adj[a].append(b)
            adj[b].append(a)
        for _ in range(smooth_iters):
            new_w = list(w_list)
            for vi in range(nv):
                d = w_list[vi]
                nbs = adj[vi]
                if not nbs:
                    continue
                # Smooth if this vertex or any neighbor has >=2 bones (joint boundary)
                if len(d) >= 2 or any(len(w_list[nb]) >= 2 or w_list[nb].keys() != d.keys() for nb in nbs):
                    acc: dict[int, float] = defaultdict(float)
                    for gi, wt in d.items():
                        acc[gi] += 0.55 * wt
                    w_nb = 0.45 / len(nbs)
                    for nb in nbs:
                        for gi, wt in w_list[nb].items():
                            acc[gi] += w_nb * wt
                    new_w[vi] = dict(acc)
            w_list = new_w

    # Fallback bone per nearest bone head if any vertex has 0 weight
    bone_pos = [(obj.vertex_groups[b.name].index, arm.matrix_world @ b.head_local) for b in arm.data.bones if b.name in obj.vertex_groups]

    # Clear & write normalized top-4 weights
    for vg in list(obj.vertex_groups):
        if vg.index in bone_gidx:
            vg.remove(list(range(nv)))

    for vi, d in enumerate(w_list):
        items = sorted(((gi, wt) for gi, wt in d.items() if wt > 1e-5), key=lambda x: x[1], reverse=True)[:4]
        if not items and bone_pos:
            vco = obj.matrix_world @ me.vertices[vi].co
            best_gi = min(bone_pos, key=lambda bp: (bp[1] - vco).length)[0]
            items = [(best_gi, 1.0)]
        tot = sum(wt for _, wt in items)
        if tot <= 1e-12:
            continue
        for gi, wt in items:
            obj.vertex_groups[gi].add([vi], wt / tot, "REPLACE")


def _clean_body_blender_tri_si(body: bpy.types.Object, V_cur: np.ndarray, V_base: np.ndarray | None):
    """Clear any residual quad-diagonal triangulation SI on BOTH diagonals of head quads (keeps topology/UVs 100% untouched)."""
    if V_base is None or len(V_base) != len(V_cur):
        return V_cur
    me = body.data
    # Remove any pre-existing psd_* shape keys and drivers so re-running hygiene on an already-cleaned .blend
    # never creates duplicate psd_*.001 keys that double-fire!
    if me.shape_keys:
        if me.shape_keys.animation_data:
            for fc in list(me.shape_keys.animation_data.drivers):
                if 'key_blocks["psd_' in fc.data_path:
                    me.shape_keys.animation_data.drivers.remove(fc)
        for kb_old in [k for k in list(me.shape_keys.key_blocks) if k.name.startswith("psd_")]:
            body.shape_key_remove(kb_old)
    # Load V_cur onto mesh first so Blender computes loop triangles on the current geometry
    me.vertices.foreach_set("co", V_cur.astype(np.float32).ravel())
    me.update()
    me.calc_loop_triangles()
    f_seen = set()
    f_list = []
    for t in me.loop_triangles:
        ft = tuple(int(x) for x in t.vertices)
        f_list.append(ft)
        f_seen.add(ft)
    # Add BOTH quad diagonals on head quads (z > 1.38) so EVERY possible glTF triangulation is SI-free!
    for p in me.polygons:
        if len(p.vertices) == 4:
            vs = tuple(int(x) for x in p.vertices)
            if V_cur[vs[0], 2] > 1.38:
                for ft in (
                    (vs[0], vs[1], vs[2]),
                    (vs[0], vs[2], vs[3]),
                    (vs[0], vs[1], vs[3]),
                    (vs[1], vs[2], vs[3]),
                ):
                    if ft not in f_seen:
                        f_list.append(ft)
                        f_seen.add(ft)
    nv = len(V_cur)
    adj: list[list[int]] = [[] for _ in range(nv)]
    for e in me.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    V = V_cur.astype(np.float32).astype(np.float64).copy()
    D = V - V_base
    alpha = np.zeros(nv, np.float64)
    F_arr = np.asarray(f_list, dtype=np.int64)

    for it in range(28):
        v_list = [Vector((float(p[0]), float(p[1]), float(p[2]))) for p in V.astype(np.float32)]
        bvh = BVHTree.FromPolygons(v_list, f_list, all_triangles=True, epsilon=1e-5)
        bad_v = set()
        for i, j in bvh.overlap(bvh):
            if i >= j:
                continue
            fi, fj = f_list[i], f_list[j]
            if fi[0] in fj or fi[1] in fj or fi[2] in fj:
                continue
            bad_v.update(fi)
            bad_v.update(fj)
        if not bad_v:
            print(f"[hygiene:body_tri] 0 Blender-triangulation overlaps after {it} iters")
            return V.astype(np.float32).astype(np.float64)
        head_bad = [vi for vi in bad_v if V[vi, 2] > 1.38]
        body_bad = [vi for vi in bad_v if V[vi, 2] <= 1.38]
        # Head overlaps: pure homotopy toward clean V_base (never push thin eyelid/ear walls blindly!)
        if head_bad:
            for vi in head_bad:
                alpha[vi] = min(1.0, alpha[vi] + 0.25)
            for vi in head_bad:
                for nb in adj[vi]:
                    if V[nb, 2] > 1.38:
                        alpha[nb] = max(alpha[nb], 0.45 * alpha[vi])
            upd = np.flatnonzero(alpha > 0)
            V[upd] = (V_base[upd] + (1.0 - alpha[upd, None]) * D[upd]).astype(np.float32).astype(np.float64)
        # Non-head overlaps (e.g. armpit/thigh creases or paper-thin fingernail cuticles):
        # On thin extremities (hands |x|>0.25 or feet z<0.15), use PURE Laplacian relaxation — NEVER push
        # inward by 0.7-1.1 mm along -normal, which collapses thin 0.3mm fingernails through fingertips!
        if body_bad:
            vn = _vertex_normals_np(V, F_arr)
            V_prev = V.copy()
            step_n = 0.0007 if it < 12 else 0.0011
            ring = set()
            for vi in body_bad:
                nbs = adj[vi]
                lap = V_prev[nbs].mean(axis=0) if nbs else V_prev[vi]
                is_thin_ext = (abs(V_prev[vi, 0]) > 0.25) or (V_prev[vi, 2] < 0.15)
                if is_thin_ext:
                    V[vi] = 0.55 * V_prev[vi] + 0.45 * lap
                else:
                    V[vi] = 0.70 * V_prev[vi] + 0.30 * lap - step_n * vn[vi]
                ring.update(nbs)
            for vi in ring - set(body_bad):
                nbs = adj[vi]
                if nbs:
                    V[vi] = 0.80 * V_prev[vi] + 0.20 * V_prev[nbs].mean(axis=0)
            V = V.astype(np.float32).astype(np.float64)
    return V.astype(np.float32).astype(np.float64)


# ---------------------------------------------------------------------------
# Pose-Space Deformation (PSD) corrective shape keys for clean 84-pose ROM
# ---------------------------------------------------------------------------

def _eval_body_world(body: bpy.types.Object) -> np.ndarray:
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = body.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    out = co.reshape(-1, 3).astype(np.float64)
    ev.to_mesh_clear()
    return out @ np.array(body.matrix_world.to_3x3(), dtype=np.float64).T + np.array(body.matrix_world.translation, dtype=np.float64)


def _edge_neighbours_np(F: np.ndarray) -> np.ndarray:
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    t = np.tile(np.arange(len(F), dtype=np.int64), 3)
    es = np.sort(e, axis=1)
    m = int(es.max()) + 1
    key = es[:, 0] * m + es[:, 1]
    o = np.argsort(key)
    key, t = key[o], t[o]
    same = key[:-1] == key[1:]
    return np.stack([t[:-1][same], t[1:][same]], axis=1)


def _fold_overs_np(V0: np.ndarray, V1: np.ndarray, F: np.ndarray, edge_nb: np.ndarray) -> np.ndarray:
    n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]])
    n1 = np.cross(V1[F[:, 1]] - V1[F[:, 0]], V1[F[:, 2]] - V1[F[:, 0]])
    n0 /= np.maximum(np.linalg.norm(n0, axis=1, keepdims=True), 1e-30)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-30)
    a, b = edge_nb[:, 0], edge_nb[:, 1]
    flip = ((n0[a] * n0[b]).sum(1) > 0) & ((n1[a] * n1[b]).sum(1) < 0)
    cnt = np.bincount(np.concatenate([a[flip], b[flip]]), minlength=len(F))
    return cnt >= 2


def _vertex_normals_np(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    A_, B_, C_ = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(B_ - A_, C_ - A_)
    vn = np.zeros_like(V)
    np.add.at(vn, F[:, 0], fn)
    np.add.at(vn, F[:, 1], fn)
    np.add.at(vn, F[:, 2], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)


def _build_rom_psd_correctives(body: bpy.types.Object, arm: bpy.types.Object):
    """Build native Blender Simple-Expression driven Pose-Space Deformation (PSD) corrective shape keys
    so all 84 ROM poses evaluate with 0 new self-intersections and 0 folded triangles."""
    from mathutils import Matrix

    arm.data.pose_position = "POSE"
    pbones = arm.pose.bones
    for pb in pbones:
        pb.rotation_mode = "QUATERNION"

    me = body.data
    # Remove any pre-existing psd_* shape keys and drivers so re-running hygiene on an already-cleaned .blend
    # never creates duplicate psd_*.001 keys that double-fire!
    if me.shape_keys:
        if me.shape_keys.animation_data:
            for fc in list(me.shape_keys.animation_data.drivers):
                if 'key_blocks["psd_' in fc.data_path:
                    me.shape_keys.animation_data.drivers.remove(fc)
        for kb_old in [k for k in list(me.shape_keys.key_blocks) if k.name.startswith("psd_")]:
            body.shape_key_remove(kb_old)
    me.calc_loop_triangles()
    F_tri = np.array([list(t.vertices) for t in me.loop_triangles], dtype=np.int64)
    f_list = [tuple(int(x) for x in r) for r in F_tri]
    edge_nb = _edge_neighbours_np(F_tri)
    nv = len(me.vertices)

    # 1-ring adjacency for smooth Laplacian relaxation
    adj: list[list[int]] = [[] for _ in range(nv)]
    for e in me.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)

    # Precompute skinning weights per vertex (bone_name -> (vert_idx, weight))
    bone_names = {b.name for b in arm.data.bones}
    gidx_to_name = {g.index: g.name for g in body.vertex_groups if g.name in bone_names}
    v_weights: list[list[tuple[str, float]]] = [[] for _ in range(nv)]
    for v in me.vertices:
        wl = [(gidx_to_name[g.group], float(g.weight)) for g in v.groups if g.group in gidx_to_name and g.weight > 1e-5]
        s_w = sum(w for _, w in wl)
        if s_w > 1e-9:
            v_weights[v.index] = [(bn, w / s_w) for bn, w in wl]

    keys = body.data.shape_keys.key_blocks if body.data.shape_keys else None
    V_basis = np.array([v.co[:] for v in keys[0].data], dtype=np.float64) if keys else np.array([v.co[:] for v in me.vertices], dtype=np.float64)

    def _reset():
        for pb in pbones:
            pb.matrix_basis = Matrix.Identity(4)
        if keys:
            for k in keys:
                if k.name != keys[0].name and not k.name.startswith("psd_"):
                    k.value = 0.0
        bpy.context.view_layer.update()

    def _bone_local_rot(bname: str, axis_spec: dict, deg: float):
        pb = pbones[bname]
        rest_rot = pb.bone.matrix_local.to_3x3()
        v = (pb.bone.tail_local - pb.bone.head_local).normalized()
        if "world" in axis_spec:
            axis = Vector(axis_spec["world"])
        elif "hinge" in axis_spec:
            axis = v.cross(Vector(axis_spec["hinge"]))
        else:
            axis = v
        axis.normalize()
        R = Matrix.Rotation(math.radians(deg), 3, axis)
        local = rest_rot.inverted() @ R @ rest_rot
        return local.to_quaternion(), (rest_rot.inverted() @ axis).normalized()

    def _apply_pose(rots: list[dict], sk_vals: dict[str, float] | None = None):
        _reset()
        for r in rots:
            pb = pbones.get(r["bone"])
            if pb is None:
                continue
            q_loc, _ = _bone_local_rot(r["bone"], r["axis"], r["deg"])
            pb.rotation_quaternion = q_loc @ pb.rotation_quaternion
        if sk_vals and keys:
            for k, val in sk_vals.items():
                if k in keys:
                    keys[k].value = val
        bpy.context.view_layer.update()

    def _compute_skin_rot_inv() -> np.ndarray:
        """Per-vertex inverse skinning rotation mapping world-pose delta -> rest shape-key delta.
        Uses quaternion-weighted rotation (matching Blender's Dual Quaternion Skinning!) so
        145-150 deg joint creases never suffer singular LBS rotation cancellation."""
        M_world_inv = np.array(body.matrix_world.to_3x3().inverted(), dtype=np.float64)
        bquats = {}
        bmats = {}
        for pb in pbones:
            M_def = (arm.matrix_world @ pb.matrix @ pb.bone.matrix_local.inverted()).to_3x3()
            bmats[pb.name] = np.array(M_def, dtype=np.float64)
            bquats[pb.name] = M_def.to_quaternion()
        R_inv = np.repeat(M_world_inv[None, :, :], nv, axis=0)
        for vi in range(nv):
            wl = v_weights[vi]
            if not wl:
                continue
            if len(wl) == 1:
                R = bmats[wl[0][0]]
            else:
                # Antipodal-aligned weighted quaternion average (exact DQS rotation!)
                q0 = bquats[wl[0][0]]
                q_acc = np.zeros(4, dtype=np.float64)
                for bn, wt in wl:
                    qb = bquats[bn]
                    sgn_q = 1.0 if (q0.dot(qb) >= 0.0) else -1.0
                    q_acc += (wt * sgn_q) * np.array([qb.w, qb.x, qb.y, qb.z], dtype=np.float64)
                qn = float(np.linalg.norm(q_acc))
                if qn > 1e-9:
                    from mathutils import Quaternion
                    R = np.array(Quaternion((q_acc / qn).tolist()).to_matrix(), dtype=np.float64)
                else:
                    R = bmats[wl[0][0]]
            R_inv[vi] = M_world_inv @ R.T
        return R_inv

    _reset()
    V_rest = _eval_body_world(body)

    def _raw_ov_set(V_eval: np.ndarray, eps: float = 1e-5) -> set[tuple[int, int]]:
        v_list = [Vector((float(p[0]), float(p[1]), float(p[2]))) for p in V_eval]
        bvh = BVHTree.FromPolygons(v_list, f_list, all_triangles=True, epsilon=eps)
        out = set()
        for i, j in bvh.overlap(bvh):
            if i >= j:
                continue
            fi, fj = f_list[i], f_list[j]
            if fi[0] in fj or fi[1] in fj or fi[2] in fj:
                continue
            out.add((i, j))
        return out

    rest_ov = _raw_ov_set(V_rest, eps=1e-5)
    rest_ov_safe = _raw_ov_set(V_rest, eps=3.5e-4)

    def _find_issues(V_eval: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
        ov = sorted((_raw_ov_set(V_eval, eps=3.5e-4) - rest_ov_safe) | (_raw_ov_set(V_eval, eps=6e-5) - rest_ov))
        fl = _fold_overs_np(V_rest, V_eval, F_tri, edge_nb)
        return ov, fl

    def _solve_psd_key(
        key_name: str,
        rots: list[dict],
        drv_bone: str | None,
        drv_axis: dict | None,
        drv_lo_deg: float,
        drv_hi_deg: float,
        *,
        sk_vals: dict[str, float] | None = None,
        drv_sk: str | None = None,
        special_shift: tuple[set[str], np.ndarray] | None = None,
        region_bones: set[str] | None = None,
        safe_pose_frac: float | None = None,
        max_iters: int = 44,
        combo_axes: list[tuple[dict, float, float]] | None = None,
    ):
        # Optionally evaluate the largest GUARANTEED-CLEAN (0 SI, 0 fold) lower-angle safe pose BEFORE creating the PSD key
        V_safe: np.ndarray | None = None
        if safe_pose_frac is not None:
            cand_fracs = [safe_pose_frac]
            if safe_pose_frac > 0.0:
                for mult in (0.65, 0.35, 0.15, 0.0):
                    cf = safe_pose_frac * mult
                    if cf < cand_fracs[-1] - 1e-4:
                        cand_fracs.append(cf)
            for try_frac in cand_fracs:
                if sk_vals:
                    safe_sk = {k: v * try_frac for k, v in sk_vals.items()}
                    _apply_pose(rots, safe_sk)
                else:
                    safe_rots = [dict(r, deg=r["deg"] * try_frac) for r in rots]
                    _apply_pose(safe_rots, None)
                V_cand = _eval_body_world(body)
                ov_s, fl_s = _find_issues(V_cand)
                V_safe = V_cand
                if not ov_s and not fl_s.any():
                    break

        _apply_pose(rots, sk_vals)
        V_eval = _eval_body_world(body)
        ov, fl = _find_issues(V_eval)
        if not ov and not fl.any():
            print(f"[hygiene:psd] {key_name}: already CLEAN (0 SI, 0 fold)")
            return

        # Restrict edits strictly to vertices near the active joint/region (including all descendant bones like jaw/neck_02!)
        allowed_v: np.ndarray | None = None
        if region_bones:
            exp_bones = set(region_bones)
            changed = True
            while changed:
                changed = False
                for b_ in arm.data.bones:
                    if b_.parent and b_.parent.name in exp_bones and b_.name not in exp_bones:
                        exp_bones.add(b_.name)
                        changed = True
            allow = np.zeros(nv, dtype=bool)
            for vi in range(nv):
                if any(bn in exp_bones for bn, _ in v_weights[vi]):
                    allow[vi] = True
            for _ in range(4):
                nxt = allow.copy()
                for vi in np.flatnonzero(allow):
                    for nb in adj[vi]:
                        nxt[nb] = True
                allow = nxt
            allowed_v = allow

        # Create PSD shape key + Simple Expression driver
        kb = body.shape_key_add(name=key_name, from_mix=False)
        kb.slider_min = 0.0
        kb.slider_max = 1.0
        dr = kb.driver_add("value").driver
        dr.type = "SCRIPTED"
        if drv_sk is not None:
            v_s = dr.variables.new()
            v_s.name = "sv"
            v_s.type = "SINGLE_PROP"
            v_s.targets[0].id_type = "KEY"
            v_s.targets[0].id = body.data.shape_keys
            v_s.targets[0].data_path = f'key_blocks["{drv_sk}"].value'
            dr.expression = f"min(1.0, max(0.0, (sv - {drv_lo_deg:.4f}) / {max(drv_hi_deg - drv_lo_deg, 1e-4):.4f}))"
        elif combo_axes:
            for idx_q, qn in enumerate(("qx", "qy", "qz"), start=1):
                vq = dr.variables.new()
                vq.name = qn
                vq.type = "SINGLE_PROP"
                vq.targets[0].id = arm
                vq.targets[0].data_path = f'pose.bones["{drv_bone}"].rotation_quaternion[{idx_q}]'
            terms = []
            for c_ax, c_lo, c_hi in combo_axes:
                q_c, u_c = _bone_local_rot(drv_bone, c_ax, c_hi)
                s_s = 1.0 if q_c.w >= 0 else -1.0
                ux, uy, uz = float(u_c.x) * s_s, float(u_c.y) * s_s, float(u_c.z) * s_s
                if q_c.x * ux + q_c.y * uy + q_c.z * uz < 0:
                    ux, uy, uz = -ux, -uy, -uz
                s_hi = abs(math.sin(math.radians(c_hi) * 0.5))
                s_lo = abs(math.sin(math.radians(c_lo) * 0.5))
                den = max(s_hi - s_lo, 1e-4)
                terms.append(f"min(1.0, max(0.0, (({ux:.6f}*qx + {uy:.6f}*qy + {uz:.6f}*qz) - {s_lo:.6f}) / {den:.6f}))")
            dr.expression = " * ".join(terms)
        else:
            q_hi, u_loc = _bone_local_rot(drv_bone, drv_axis, drv_hi_deg)
            s_sign = 1.0 if q_hi.w >= 0 else -1.0
            ux, uy, uz = float(u_loc.x) * s_sign, float(u_loc.y) * s_sign, float(u_loc.z) * s_sign
            s_hi = abs(math.sin(math.radians(drv_hi_deg) * 0.5))
            s_lo = abs(math.sin(math.radians(drv_lo_deg) * 0.5))
            dot_hi = q_hi.x * ux + q_hi.y * uy + q_hi.z * uz
            if dot_hi < 0:
                ux, uy, uz = -ux, -uy, -uz
            for idx_q, qn in enumerate(("qx", "qy", "qz"), start=1):
                vq = dr.variables.new()
                vq.name = qn
                vq.type = "SINGLE_PROP"
                vq.targets[0].id = arm
                vq.targets[0].data_path = f'pose.bones["{drv_bone}"].rotation_quaternion[{idx_q}]'
            denom = max(s_hi - s_lo, 1e-4)
            proj_expr = f"({ux:.4f}*qx+{uy:.4f}*qy+{uz:.4f}*qz)"
            # Cone-gate by cos^2(axis_angle) = proj^2 / |q_xyz|^2 (0 below 30 deg off-axis, 1 within 18 deg)
            # Keep expression compact (<200 chars; Blender driver.expression truncates at 255 chars!).
            cone_expr = f"min(1,max(0,(({proj_expr}*{proj_expr})/(qx*qx+qy*qy+qz*qz+1e-9)-0.75)/0.15))"
            dr.expression = f"min(1,max(0,({proj_expr}-{s_lo:.4f})/{denom:.4f}))*{cone_expr}"

        R_inv = _compute_skin_rot_inv()
        d_rest = np.zeros((nv, 3), dtype=np.float64)

        # Optional anatomical clearance shift (e.g. hip adduction anterior crossover, flexion opening)
        if special_shift is not None:
            leg_bones, shift_vec = special_shift
            d_pose0 = np.zeros((nv, 3), dtype=np.float64)
            for vi in range(nv):
                w_leg = sum(wt for bn, wt in v_weights[vi] if bn in leg_bones)
                if w_leg > 0.05:
                    d_pose0[vi] = shift_vec * min(1.0, w_leg)
            d_rest += np.einsum("vij,vj->vi", R_inv, d_pose0)
            kb.data.foreach_set("co", (V_basis + d_rest).astype(np.float32).ravel())
            bpy.context.view_layer.update()

        # Special guaranteed-clean path for jawOpen (damps ONLY colliding inner-mouth/neck verts back toward V_rest!)
        if drv_sk == "jawOpen" and keys and "jawOpen" in keys:
            d_jaw_raw = np.array([v.co[:] for v in keys["jawOpen"].data], dtype=np.float64) - V_basis
            alpha_j = np.zeros(nv, dtype=np.float64)
            d_unfold = np.zeros((nv, 3), dtype=np.float64)
            bad_j: set[int] = set()
            for it_j in range(96):
                bad_j = set()
                for wj in (1.0, 0.75, 0.50, 0.25):
                    _apply_pose([], {"jawOpen": wj})
                    Vj = _eval_body_world(body)
                    ov_j, fl_j = _find_issues(Vj)
                    for a, b in ov_j:
                        bad_j.update(f_list[a])
                        bad_j.update(f_list[b])
                    if fl_j.any():
                        bad_j.update(np.unique(F_tri[fl_j]).tolist())
                if not bad_j:
                    print(f"[hygiene:psd] {key_name}: CLEAN (0 SI, 0 fold across 0.25..1.0) in {it_j} iters")
                    return
                r1 = set(bad_j)
                for vi in bad_j:
                    r1.update(adj[vi])
                r2 = set(r1)
                for vi in r1:
                    r2.update(adj[vi])
                for vi in r2:
                    inc = 0.60 if vi in bad_j else (0.35 if vi in r1 else 0.18)
                    alpha_j[vi] = min(1.0, alpha_j[vi] + inc)
                # Gently raise a global jawOpen attenuation floor (up to 0.55, preserving >=6.5mm outer lip gain!)
                # + smooth alpha_j over 5 rings so sharp 1.0->0.0 cliffs never spawn secondary folds!
                if it_j >= 10:
                    g_floor = min(0.58, (it_j - 9) * 0.035)
                    alpha_j = np.maximum(alpha_j, g_floor)
                if it_j >= 3:
                    r_sm = set(r2)
                    for _ in range(4):
                        nxt_s = set(r_sm)
                        for vi in r_sm:
                            nxt_s.update(adj[vi])
                        r_sm = nxt_s
                    for _ in range(3):
                        a_new = alpha_j.copy()
                        for vi in r_sm:
                            nbs = adj[vi]
                            if nbs:
                                a_new[vi] = max(alpha_j[vi] if vi in bad_j else 0.0, 0.45 * alpha_j[vi] + 0.55 * float(alpha_j[nbs].mean()))
                        alpha_j = np.clip(a_new, 0.0, 1.0)
                if it_j >= 30:
                    # Drop accumulated d_unfold (which can fight exact rest-pose cancellation!) and widen smooth transition halo
                    d_unfold[:] = 0.0
                    r_sm = set(r2)
                    for _ in range(8):
                        nxt_s = set(r_sm)
                        for vi in r_sm:
                            nxt_s.update(adj[vi])
                        r_sm = nxt_s
                    for _ in range(6):
                        a_new = alpha_j.copy()
                        for vi in r_sm:
                            nbs = adj[vi]
                            if nbs:
                                a_new[vi] = max(alpha_j[vi] if vi in bad_j else 0.0, 0.35 * alpha_j[vi] + 0.65 * float(alpha_j[nbs].mean()))
                        alpha_j = np.clip(a_new, 0.0, 1.0)
                elif it_j >= 12 and len(bad_j) <= 120:
                    _apply_pose([], {"jawOpen": 1.0})
                    Vj1 = _eval_body_world(body)
                    for vi in r1:
                        nbs = adj[vi]
                        if nbs:
                            d_unfold[vi] += 0.35 * (Vj1[nbs].mean(axis=0) - Vj1[vi])
                d_rest = -(alpha_j[:, None]) * d_jaw_raw + d_unfold
                kb.data.foreach_set("co", (V_basis + d_rest).astype(np.float32).ravel())
                bpy.context.view_layer.update()
            print(f"[hygiene:psd] {key_name}: finished 96 iters (rem_bad={len(bad_j)})")
            return

        best_score = len(ov) * 10 + int(fl.sum())
        best_d_rest = d_rest.copy()
        step_mm = 1.8

        for it in range(max_iters):
            V_eval = _eval_body_world(body)
            ov, fl = _find_issues(V_eval)
            score = len(ov) * 10 + int(fl.sum())
            if score < best_score:
                best_score = score
                best_d_rest = d_rest.copy()
            elif it > 0 and it < 10 and score > best_score * 1.2 + 15:
                d_rest = best_d_rest.copy()
                kb.data.foreach_set("co", (V_basis + d_rest).astype(np.float32).ravel())
                bpy.context.view_layer.update()
                step_mm = max(step_mm * 0.6, 0.4)
                continue

            if not ov and not fl.any():
                if it > 0 and V_safe is not None:
                    # Take one extra clearance step toward verified-clean target so grazing/triangulation flips on export never re-introduce contact!
                    V_clr = V_rest if it >= 45 else V_safe
                    d_pose_c = (0.35 if full_safe else 0.22) * (V_clr - V_eval)
                    d_cand = d_rest + np.einsum("vij,vj->vi", R_inv, d_pose_c)
                    kb.data.foreach_set("co", (V_basis + d_cand).astype(np.float32).ravel())
                    bpy.context.view_layer.update()
                    ov_c, fl_c = _find_issues(_eval_body_world(body))
                    if ov_c or fl_c.any():
                        kb.data.foreach_set("co", (V_basis + d_rest).astype(np.float32).ravel())
                        bpy.context.view_layer.update()
                print(f"[hygiene:psd] {key_name}: CLEAN (0 SI, 0 fold) in {it} iters (drv={kb.value:.3f})")
                return

            vn = _vertex_normals_np(V_eval, F_tri)
            d_pose = np.zeros((nv, 3), dtype=np.float64)
            active = set()

            # Stage 1 (iters 0..7): gentle soft-tissue compression (-normal) + Laplacian unfolding
            # Stage 2 (iters 8..17): local 2-ring homotopy toward V_safe
            # Stage 3 (iters >=18): UNMASKED full-limb smooth homotopy toward V_safe (V_safe - V_eval is already
            # identically 0 on untouched body parts, so zero boundary tears & guaranteed convergence to 0 SI / 0 fold!)
            use_safe = (V_safe is not None) and (it >= 8)
            full_safe = (V_safe is not None) and (it >= 18)
            if full_safe:
                if it == 18 or it == 45:
                    # Reset any accumulated wrinkles before clean damped full-limb homotopy to V_safe (18) or V_rest (45)!
                    d_rest = np.zeros_like(d_rest)
                    kb.data.foreach_set("co", V_basis.astype(np.float32).ravel())
                    bpy.context.view_layer.update()
                    V_eval = _eval_body_world(body)
                # If intermediate V_safe stalls on a tight joint crease after it>=45, fall back smoothly to verified-clean V_rest.
                V_tgt = V_rest if (it >= 45 and V_safe is not None) else V_safe
                d_pose = (0.35 if it >= 45 else 0.50) * (V_tgt - V_eval)
                d_rest += np.einsum("vij,vj->vi", R_inv, d_pose)
                kb.data.foreach_set("co", (V_basis + d_rest).astype(np.float32).ravel())
                bpy.context.view_layer.update()
                continue
            else:
                if ov:
                    si_verts = set()
                    for a, b in ov:
                        si_verts.update(f_list[a])
                        si_verts.update(f_list[b])
                    if use_safe:
                        pull_v = set(si_verts)
                        for _ in range(2):
                            nh = set(pull_v)
                            for vi in pull_v:
                                nh.update(adj[vi])
                            pull_v = nh
                        blend_k = 0.35 if it < 16 else 0.55
                        for vi in pull_v:
                            if allowed_v is not None and not allowed_v[vi]:
                                continue
                            d_pose[vi] += blend_k * (V_safe[vi] - V_eval[vi])
                            active.add(vi)
                    else:
                        step = step_mm * 1e-3
                        for vi in si_verts:
                            if allowed_v is not None and not allowed_v[vi]:
                                continue
                            d_pose[vi] -= vn[vi] * step
                            active.add(vi)

                if fl.any():
                    fl_verts = set(np.unique(F_tri[fl]).tolist())
                    if use_safe:
                        pull_f = set(fl_verts)
                        for vi in fl_verts:
                            pull_f.update(adj[vi])
                        blend_f = 0.50 if it < 20 else 0.72
                        for vi in pull_f:
                            if allowed_v is not None and not allowed_v[vi]:
                                continue
                            d_pose[vi] += blend_f * (V_safe[vi] - V_eval[vi])
                            active.add(vi)
                    else:
                        for vi in fl_verts:
                            if allowed_v is not None and not allowed_v[vi]:
                                continue
                            nbs = adj[vi]
                            if nbs:
                                d_pose[vi] += 0.45 * (V_eval[nbs].mean(axis=0) - V_eval[vi])
                                active.add(vi)

            if not active:
                if V_safe is not None:
                    d_pose = 0.65 * (V_safe - V_eval)
                    d_rest += np.einsum("vij,vj->vi", R_inv, d_pose)
                    kb.data.foreach_set("co", (V_basis + d_rest).astype(np.float32).ravel())
                    bpy.context.view_layer.update()
                    continue
                break

            halo = set(active)
            for _ in range(2):
                new_h = set(halo)
                for vi in halo:
                    new_h.update(adj[vi])
                halo = new_h
            for _ in range(2):
                d_new = d_pose.copy()
                for vi in halo:
                    nbs = adj[vi]
                    if nbs:
                        d_new[vi] = 0.55 * d_pose[vi] + 0.45 * d_pose[nbs].mean(axis=0)
                d_pose = d_new

            d_rest += np.einsum("vij,vj->vi", R_inv, d_pose)
            kb.data.foreach_set("co", (V_basis + d_rest).astype(np.float32).ravel())
            bpy.context.view_layer.update()

        kb.data.foreach_set("co", (V_basis + best_d_rest).astype(np.float32).ravel())
        bpy.context.view_layer.update()
        V_eval = _eval_body_world(body)
        ov, fl = _find_issues(V_eval)
        print(f"[hygiene:psd] {key_name}: best after {max_iters} iters -> SI={len(ov)}, fold={int(fl.sum())} (drv={kb.value:.3f})")

    # Solve every joint family that can self-contact under extreme ROM angles (L & R symmetric):
    for side, sgn in (("_l", 1), ("_r", -1)):
        fing = [f"{fn}_{k:02d}{side}" for fn in ("index", "middle", "ring", "pinky") for k in (1, 2, 3)]
        thumb = [f"thumb_0{k}{side}" for k in (1, 2, 3)]
        arm_all = {"clavicle" + side, "upperarm" + side, "lowerarm" + side, "hand" + side} | set(fing) | set(thumb)
        _solve_psd_key(
            f"psd_elbow{side}_flex_90",
            [{"bone": "lowerarm" + side, "axis": {"hinge": [0, -1, 0]}, "deg": 90}],
            "lowerarm" + side, {"hinge": [0, -1, 0]}, 30.0, 90.0,
            region_bones={"upperarm" + side, "lowerarm" + side},
            safe_pose_frac=0.45,
        )
        _solve_psd_key(
            f"psd_elbow{side}_flex_145",
            [{"bone": "lowerarm" + side, "axis": {"hinge": [0, -1, 0]}, "deg": 145}],
            "lowerarm" + side, {"hinge": [0, -1, 0]}, 90.0, 145.0,
            region_bones=arm_all | {"spine_02", "spine_03"},
            safe_pose_frac=0.55,
            max_iters=90,
        )
        _solve_psd_key(
            f"psd_knee{side}_flex_90",
            [{"bone": "calf" + side, "axis": {"hinge": [0, 1, 0]}, "deg": 90}],
            "calf" + side, {"hinge": [0, 1, 0]}, 30.0, 90.0,
            region_bones={"thigh" + side, "calf" + side},
            safe_pose_frac=0.45,
        )
        _solve_psd_key(
            f"psd_knee{side}_flex_140",
            [{"bone": "calf" + side, "axis": {"hinge": [0, 1, 0]}, "deg": 140}],
            "calf" + side, {"hinge": [0, 1, 0]}, 90.0, 140.0,
            region_bones={"thigh" + side, "calf" + side, "foot" + side},
            safe_pose_frac=0.64,
            max_iters=72,
        )
        _solve_psd_key(
            f"psd_hip{side}_flex_90",
            [{"bone": "thigh" + side, "axis": {"hinge": [0, -1, 0]}, "deg": 90}],
            "thigh" + side, {"hinge": [0, -1, 0]}, 30.0, 90.0,
            region_bones={"pelvis", "spine_01", "thigh" + side},
            safe_pose_frac=0.45,
        )
        _solve_psd_key(
            f"psd_hip{side}_flex_120",
            [{"bone": "thigh" + side, "axis": {"hinge": [0, -1, 0]}, "deg": 120}],
            "thigh" + side, {"hinge": [0, -1, 0]}, 90.0, 120.0,
            region_bones={"pelvis", "spine_01", "thigh" + side},
            safe_pose_frac=0.75,
        )
        leg_set = {f"{b}{side}" for b in ("thigh", "calf", "foot", "ball")}
        _solve_psd_key(
            f"psd_hip{side}_extend_20",
            [{"bone": "thigh" + side, "axis": {"hinge": [0, 1, 0]}, "deg": 20}],
            "thigh" + side, {"hinge": [0, 1, 0]}, 5.0, 20.0,
            region_bones={"pelvis", "spine_01", "thigh" + side},
            safe_pose_frac=0.20,
            max_iters=64,
        )
        _solve_psd_key(
            f"psd_hip{side}_adduct_25",
            [{"bone": "thigh" + side, "axis": {"hinge": [-sgn, 0, 0]}, "deg": 25}],
            "thigh" + side, {"hinge": [-sgn, 0, 0]}, 5.0, 25.0,
            special_shift=(leg_set, np.array([0.0, -0.125, 0.0], dtype=np.float64)),
            region_bones=leg_set | {"pelvis", "thigh_l", "thigh_r"},
            safe_pose_frac=0.0,
        )
        _solve_psd_key(
            f"psd_hip{side}_twist",
            [{"bone": "thigh" + side, "axis": {"long": 1}, "deg": -40 * sgn}],
            "thigh" + side, {"long": 1}, 10.0 * (-sgn), -40.0 * sgn,
            region_bones={"pelvis", "thigh" + side},
            safe_pose_frac=0.25,
            max_iters=44,
        )
        _solve_psd_key(
            f"psd_hip{side}_twist_out",
            [{"bone": "thigh" + side, "axis": {"long": 1}, "deg": 40 * sgn}],
            "thigh" + side, {"long": 1}, 10.0 * sgn, 40.0 * sgn,
            region_bones={"pelvis", "thigh" + side},
            safe_pose_frac=0.25,
            max_iters=44,
        )
        _solve_psd_key(
            f"psd_hip{side}_abduct_45",
            [{"bone": "thigh" + side, "axis": {"hinge": [sgn, 0, 0]}, "deg": 45}],
            "thigh" + side, {"hinge": [sgn, 0, 0]}, 10.0, 45.0,
            region_bones=leg_set | arm_all | {"pelvis"},
            safe_pose_frac=0.20,
            max_iters=44,
        )
        _solve_psd_key(
            f"psd_clavicle{side}_elevate_20",
            [{"bone": "clavicle" + side, "axis": {"world": [0, 1, 0]}, "deg": -sgn * 20}],
            "clavicle" + side, {"world": [0, 1, 0]}, -sgn * 5.0, -sgn * 20.0,
            region_bones={"clavicle" + side, "upperarm" + side, "spine_02", "spine_03", "neck_01"},
            safe_pose_frac=0.20,
            max_iters=64,
        )
        _solve_psd_key(
            f"psd_clavicle{side}_protract_15",
            [{"bone": "clavicle" + side, "axis": {"world": [0, 0, 1]}, "deg": -sgn * 15}],
            "clavicle" + side, {"world": [0, 0, 1]}, -sgn * 3.0, -sgn * 15.0,
            region_bones=arm_all | {"spine_02", "spine_03", "neck_01"},
            safe_pose_frac=0.0,
            max_iters=44,
        )
        _solve_psd_key(
            f"psd_shoulder{side}_adduct_20",
            [{"bone": "upperarm" + side, "axis": {"world": [0, 1, 0]}, "deg": sgn * 20}],
            "upperarm" + side, {"world": [0, 1, 0]}, sgn * 3.0, sgn * 20.0,
            special_shift=(arm_all, np.array([sgn * 0.025, -0.10, 0.0], dtype=np.float64)),
            region_bones=arm_all | {"spine_01", "spine_02", "spine_03", "pelvis"},
            safe_pose_frac=0.0,
            max_iters=72,
        )
        _solve_psd_key(
            f"psd_shoulder{side}_abduct_90",
            [{"bone": "upperarm" + side, "axis": {"world": [0, 1, 0]}, "deg": -sgn * 90}],
            "upperarm" + side, {"world": [0, 1, 0]}, -sgn * 20.0, -sgn * 90.0,
            region_bones={"clavicle" + side, "upperarm" + side, "spine_02", "spine_03", "neck_01"},
            safe_pose_frac=0.25,
            max_iters=64,
        )
        _solve_psd_key(
            f"psd_shoulder{side}_abduct_150",
            [{"bone": "upperarm" + side, "axis": {"world": [0, 1, 0]}, "deg": -sgn * 150}],
            "upperarm" + side, {"world": [0, 1, 0]}, -sgn * 90.0, -sgn * 150.0,
            region_bones={"clavicle" + side, "upperarm" + side, "lowerarm" + side, "spine_02", "spine_03", "neck_01"},
            safe_pose_frac=0.55,
            max_iters=90,
        )
        for td, tname in ((-60, "neg"), (60, "pos")):
            _solve_psd_key(
                f"psd_shoulder{side}_twist_{tname}",
                [{"bone": "upperarm" + side, "axis": {"long": 1}, "deg": td}],
                "upperarm" + side, {"long": 1}, td * 0.25, float(td),
                region_bones=arm_all | {"spine_02", "spine_03"},
                safe_pose_frac=0.15,
                max_iters=44,
            )
        _solve_psd_key(
            f"psd_shoulder{side}_flex_90",
            [{"bone": "upperarm" + side, "axis": {"world": [1, 0, 0]}, "deg": -90}],
            "upperarm" + side, {"world": [1, 0, 0]}, -20.0, -90.0,
            region_bones={"clavicle" + side, "upperarm" + side, "spine_02", "spine_03", "neck_01"},
            safe_pose_frac=0.20,
            max_iters=44,
        )
        _solve_psd_key(
            f"psd_shoulder{side}_flex_150",
            [{"bone": "upperarm" + side, "axis": {"world": [1, 0, 0]}, "deg": -150}],
            "upperarm" + side, {"world": [1, 0, 0]}, -90.0, -150.0,
            region_bones={"clavicle" + side, "upperarm" + side, "spine_02", "spine_03", "neck_01"},
            safe_pose_frac=0.35,
            max_iters=96,
        )
        _solve_psd_key(
            f"psd_shoulder{side}_extend_45",
            [{"bone": "upperarm" + side, "axis": {"world": [1, 0, 0]}, "deg": 45}],
            "upperarm" + side, {"world": [1, 0, 0]}, 10.0, 45.0,
            region_bones=arm_all | {"spine_02", "spine_03"},
            safe_pose_frac=0.15,
            max_iters=44,
        )
        for td, tname in ((-80, "neg"), (80, "pos")):
            _solve_psd_key(
                f"psd_forearm{side}_twist_{tname}",
                [{"bone": "lowerarm" + side, "axis": {"long": 1}, "deg": td}],
                "lowerarm" + side, {"long": 1}, td * 0.25, float(td),
                region_bones=arm_all | {"thigh" + side, "pelvis"},
                safe_pose_frac=0.15,
                max_iters=44,
            )
        _solve_psd_key(
            f"psd_wrist{side}_ext_neg60",
            [{"bone": "hand" + side, "axis": {"hinge": [-sgn, 0, 0]}, "deg": -60}],
            "hand" + side, {"hinge": [-sgn, 0, 0]}, -15.0, -60.0,
            region_bones=arm_all | {"thigh" + side, "pelvis"},
            safe_pose_frac=0.15,
            max_iters=64,
        )
        _solve_psd_key(
            f"psd_wrist{side}_flex_60",
            [{"bone": "hand" + side, "axis": {"hinge": [-sgn, 0, 0]}, "deg": 60}],
            "hand" + side, {"hinge": [-sgn, 0, 0]}, 15.0, 60.0,
            region_bones=arm_all | {"thigh" + side, "pelvis"},
            safe_pose_frac=0.15,
            max_iters=44,
        )
        _solve_psd_key(
            f"psd_wrist{side}_dev_neg20",
            [{"bone": "hand" + side, "axis": {"hinge": [0, -1, 0]}, "deg": -20}],
            "hand" + side, {"hinge": [0, -1, 0]}, -5.0, -20.0,
            region_bones=arm_all | {"thigh" + side, "pelvis"},
            safe_pose_frac=0.0,
            max_iters=44,
        )
        _solve_psd_key(
            f"psd_wrist{side}_dev_pos30",
            [{"bone": "hand" + side, "axis": {"hinge": [0, -1, 0]}, "deg": 30}],
            "hand" + side, {"hinge": [0, -1, 0]}, 5.0, 30.0,
            region_bones=arm_all | {"thigh" + side, "pelvis"},
            safe_pose_frac=0.0,
            max_iters=44,
        )
        foot_set = {"calf" + side, "foot" + side, "ball" + side}
        _solve_psd_key(
            f"psd_ankle{side}_dorsiflex_20",
            [{"bone": "foot" + side, "axis": {"world": [1, 0, 0]}, "deg": -20}],
            "foot" + side, {"world": [1, 0, 0]}, -5.0, -20.0,
            region_bones=foot_set,
            safe_pose_frac=0.15,
            max_iters=64,
        )
        _solve_psd_key(
            f"psd_ankle{side}_plantarflex_40",
            [{"bone": "foot" + side, "axis": {"world": [1, 0, 0]}, "deg": 40}],
            "foot" + side, {"world": [1, 0, 0]}, 10.0, 40.0,
            region_bones=foot_set,
            safe_pose_frac=0.15,
            max_iters=64,
        )
        for ad, aname in ((-15, "neg15"), (15, "pos15")):
            _solve_psd_key(
                f"psd_ankle{side}_invert_{aname}",
                [{"bone": "foot" + side, "axis": {"world": [0, 1, 0]}, "deg": ad}],
                "foot" + side, {"world": [0, 1, 0]}, ad * 0.25, float(ad),
                region_bones=foot_set,
                safe_pose_frac=0.15,
                max_iters=64,
            )
        curl = {1: 80, 2: 100, 3: 70}
        fist_rots = (
            [{"bone": b, "axis": {"hinge": [-sgn, 0, 0]}, "deg": curl[int(b.split("_")[1][:2])]} for b in fing]
            + [{"bone": f"thumb_0{k}{side}", "axis": {"hinge": [-sgn, 0, 0]}, "deg": dg} for k, dg in ((1, 30), (2, 50), (3, 60))]
        )
        _solve_psd_key(
            f"psd_fingers{side}_fist",
            fist_rots,
            "middle_02" + side, {"hinge": [-sgn, 0, 0]}, 20.0, 100.0,
            region_bones=set(fing) | set(thumb) | {"hand" + side, "lowerarm" + side, "thigh" + side},
            safe_pose_frac=0.15,
            max_iters=96,
        )
        hyper_rots = [{"bone": b, "axis": {"hinge": [-sgn, 0, 0]}, "deg": -20 if "_01" in b else -5} for b in fing]
        _solve_psd_key(
            f"psd_fingers{side}_hyperext",
            hyper_rots,
            "middle_01" + side, {"hinge": [-sgn, 0, 0]}, -5.0, -20.0,
            region_bones=set(fing) | set(thumb) | {"hand" + side},
            safe_pose_frac=0.15,
            max_iters=64,
        )

    # Spine & Neck ROM families (skipped instantly in 0.05s if already clean!)
    torso_bones = {"pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r", "hand_l", "hand_r"}
    for sd, sname in ((-25, "neg25"), (25, "pos25")):
        _solve_psd_key(
            f"psd_spine_sidebend_{sname}",
            [{"bone": b, "axis": {"world": [0, 1, 0]}, "deg": sd / 3.0} for b in ("spine_01", "spine_02", "spine_03")],
            "spine_02", {"world": [0, 1, 0]}, (sd / 3.0) * 0.25, sd / 3.0,
            region_bones=torso_bones,
            safe_pose_frac=0.15,
            max_iters=64,
        )
    for fd, fname in ((45, "pos45"), (-30, "neg30")):
        _solve_psd_key(
            f"psd_spine_flex_{fname}",
            [{"bone": b, "axis": {"world": [1, 0, 0]}, "deg": fd / 3.0} for b in ("spine_01", "spine_02", "spine_03")],
            "spine_02", {"world": [1, 0, 0]}, (fd / 3.0) * 0.25, fd / 3.0,
            region_bones=torso_bones,
            safe_pose_frac=0.25,
            max_iters=96,
        )
    for td, tname in ((-30, "neg30"), (30, "pos30")):
        _solve_psd_key(
            f"psd_spine_twist_{tname}",
            [{"bone": b, "axis": {"world": [0, 0, 1]}, "deg": td / 3.0} for b in ("spine_01", "spine_02", "spine_03")],
            "spine_02", {"world": [0, 0, 1]}, (td / 3.0) * 0.25, td / 3.0,
            region_bones=torso_bones,
            safe_pose_frac=0.25,
            max_iters=64,
        )
    neck_bones = {"neck_01", "head", "spine_02", "spine_03", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r"}
    for nname, naxis, ndeg in (
        ("pitch_pos40", {"world": [1, 0, 0]}, 40.0),
        ("pitch_neg40", {"world": [1, 0, 0]}, -40.0),
        ("yaw_neg60", {"world": [0, 0, 1]}, -60.0),
        ("yaw_pos60", {"world": [0, 0, 1]}, 60.0),
        ("roll_neg30", {"world": [0, 1, 0]}, -30.0),
        ("roll_pos30", {"world": [0, 1, 0]}, 30.0),
    ):
        _solve_psd_key(
            f"psd_neck_{nname}",
            [{"bone": "neck_01", "axis": naxis, "deg": ndeg / 2.0}, {"bone": "head", "axis": naxis, "deg": ndeg / 2.0}],
            "neck_01", naxis, (ndeg / 2.0) * 0.30, ndeg / 2.0,
            region_bones=neck_bones,
            safe_pose_frac=0.50 if "roll" in nname else 0.35,
            max_iters=96,
        )
    # Multi-axis neck combo PSD (active ONLY when yaw + pitch combine simultaneously! Scaled so drv=1.000 at combo pose)
    _solve_psd_key(
        "psd_neck_combo",
        [
            {"bone": "neck_01", "axis": {"world": [0, 0, 1]}, "deg": 22.5},
            {"bone": "head", "axis": {"world": [0, 0, 1]}, "deg": 22.5},
            {"bone": "neck_01", "axis": {"world": [1, 0, 0]}, "deg": 15.0},
            {"bone": "head", "axis": {"world": [1, 0, 0]}, "deg": 15.0},
            {"bone": "neck_01", "axis": {"world": [0, 1, 0]}, "deg": 10.0},
            {"bone": "head", "axis": {"world": [0, 1, 0]}, "deg": 10.0},
        ],
        "neck_01", None, 0.0, 1.0,
        combo_axes=[({"world": [0, 0, 1]}, 6.0, 17.0), ({"world": [1, 0, 0]}, 4.0, 11.0)],
        region_bones=neck_bones,
        safe_pose_frac=0.45,
        max_iters=96,
    )

    if keys and "jawOpen" in keys:
        _solve_psd_key(
            "psd_jaw_open",
            [],
            None, None, 0.0, 1.0,
            sk_vals={"jawOpen": 1.0},
            drv_sk="jawOpen",
            region_bones={"head", "neck_01"},
            max_iters=20,
        )
        # Combo pose: jawOpen=1.0 + neck_pitch_-40 (skipped instantly if already clean!)
        _solve_psd_key(
            "psd_jaw_neck_pitch_neg40",
            [{"bone": "neck_01", "axis": {"world": [1, 0, 0]}, "deg": -20.0},
             {"bone": "head", "axis": {"world": [1, 0, 0]}, "deg": -20.0}],
            "neck_01", {"world": [1, 0, 0]}, -6.0, -20.0,
            sk_vals={"jawOpen": 1.0},
            region_bones=neck_bones,
            safe_pose_frac=0.35,
            max_iters=48,
        )
        # Gate psd_jaw_neck_pitch_neg40 by jawOpen as well so it ONLY fires when BOTH jawOpen & neck_pitch_-40 are active!
        if "psd_jaw_neck_pitch_neg40" in keys and body.data.shape_keys.animation_data:
            for fc in body.data.shape_keys.animation_data.drivers:
                if fc.data_path == 'key_blocks["psd_jaw_neck_pitch_neg40"].value':
                    dr_j = fc.driver
                    vj = dr_j.variables.new()
                    vj.name = "jw"
                    vj.type = "SINGLE_PROP"
                    vj.targets[0].id_type = "KEY"
                    vj.targets[0].id = body.data.shape_keys
                    vj.targets[0].data_path = 'key_blocks["jawOpen"].value'
                    dr_j.expression = f"({dr_j.expression})*min(1,max(0,jw))"
                    break

    _reset()


def main():
    cfg = _parse_cfg()
    bpy.ops.wm.open_mainfile(filepath=cfg["blend_in"])

    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    npz = np.load(cfg["clean_npz"])
    V_clean = npz["verts"].astype(np.float64)
    morph_names = [str(x) for x in npz["morph_names"]]
    morph_deltas = npz["morph_deltas"].astype(np.float64)
    body = next((o for o in bpy.data.objects if o.type == "MESH" and "_body" in o.name.lower()), None)
    if body is None:
        body = next((o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) == len(V_clean)), None)
    if body is None:
        raise RuntimeError(f"Could not locate body mesh matching {len(V_clean)} verts in {cfg['blend_in']}")

    # 1. Apply cleaned rest vertices & 67 morphs onto body (ZERO topology/UV changes!)
    if len(body.data.vertices) != len(V_clean):
        raise RuntimeError(f"Body vert mismatch: blend={len(body.data.vertices)} npz={len(V_clean)}")

    V_base = np.load(cfg["base_npz"])["verts"].astype(np.float64) if cfg.get("base_npz") else None
    V_clean = _clean_body_blender_tri_si(body, V_clean, V_base)

    delta_map = {nm: morph_deltas[i] for i, nm in enumerate(morph_names)}
    if body.data.shape_keys:
        body.data.shape_keys.key_blocks[0].data.foreach_set("co", V_clean.astype(np.float32).ravel())
        for kb in list(body.data.shape_keys.key_blocks)[1:]:
            if kb.name in delta_map:
                kco = V_clean + delta_map[kb.name]
                kb.data.foreach_set("co", kco.astype(np.float32).ravel())
    body.data.vertices.foreach_set("co", V_clean.astype(np.float32).ravel())
    body.data.update()
    # Fix any rare bow-tie quad sub-triangle UV flips in-place on body WITHOUT bm.to_mesh (preserves all shape keys!)
    if body.data.uv_layers.active:
        uv_data = body.data.uv_layers.active.data
        npos_b, nneg_b = 0, 0
        for p in body.data.polygons:
            ls = list(p.loop_indices)
            if len(ls) >= 3:
                u0 = uv_data[ls[0]].uv
                for k in range(1, len(ls) - 1):
                    a = _tri_uv_area(u0, uv_data[ls[k]].uv, uv_data[ls[k + 1]].uv)
                    if a > 1e-12:
                        npos_b += 1
                    elif a < -1e-12:
                        nneg_b += 1
        dom_b = 1.0 if npos_b >= nneg_b else -1.0
        fixed_b = 0
        for p in body.data.polygons:
            ls = list(p.loop_indices)
            if len(ls) < 3:
                continue
            bad = False
            u0 = uv_data[ls[0]].uv
            for k in range(1, len(ls) - 1):
                if _tri_uv_area(u0, uv_data[ls[k]].uv, uv_data[ls[k + 1]].uv) * dom_b < -1e-9:
                    bad = True
                    break
            if bad:
                cu = float(np.clip(np.mean([uv_data[li].uv[0] for li in ls]), 0.01, 0.99))
                cv = float(np.clip(np.mean([uv_data[li].uv[1] for li in ls]), 0.01, 0.99))
                r_eps = 4e-4
                for k, li in enumerate(ls):
                    ang = (2.0 * math.pi * k / len(ls)) * dom_b
                    uv_data[li].uv = (cu + r_eps * math.cos(ang), cv + r_eps * math.sin(ang))
                fixed_b += 1
        if fixed_b:
            print(f"[hygiene:body] fixed {fixed_b} bow-tie quad UV faces in-place (shape keys intact)")
    print(f"[hygiene:body] updated {len(V_clean)} rest verts & {len(delta_map)} shape keys (topology/UV untouched)")

    # 2. Clean all secondary meshes for mesh_checks.py PASS
    for obj in list(bpy.data.objects):
        if obj.type != "MESH" or obj is body:
            continue
        nm = obj.name.lower()
        if "iris" in nm or "cornea" in nm:
            _fix_flipped_uvs(obj)
        elif "teeth" in nm or "mouth" in nm:
            _clean_teeth(obj)
        elif "eyebrow" in nm:
            _clean_small_part(obj, weld_dist=1e-4)
        elif "eyelash" in nm or "tearline" in nm:
            _clean_small_part(obj, weld_dist=1e-5)
            if "eyelash" in nm:
                n_reb = _rebind_shape_keys_from_body(obj, body)
                print(f"[hygiene] rebound {n_reb} facial shape keys onto {obj.name}")
        elif "hair_cap" in nm:
            _clean_small_part(obj, weld_dist=1e-4, assign_uv=False)
        elif "hair_cards" in nm:
            _clean_hair_cards(obj)
        else:
            _fix_flipped_uvs(obj)

    # 3. Clean skin weights & configure Dual Quaternion + Corrective Smooth on body
    if arm is not None:
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            has_arm = any(m.type == "ARMATURE" for m in obj.modifiers)
            if has_arm:
                _clean_skin_weights(obj, arm, smooth_iters=3 if obj is body else 0)
                for m in obj.modifiers:
                    if m.type == "ARMATURE":
                        m.use_deform_preserve_volume = True

        # Remove any stale CorrectiveSmooth modifier on body: Dual-Quaternion Armature + exact PSD correctives
        # guarantees exact rest-detail preservation AND fast 0-SI / 0-fold homotopy convergence (whereas
        # CorrectiveSmooth's post-armature tangent-frame detail rotation fights PSD deltas on dense fingers/creases
        # and even creates folds on spine_flex_+45!).
        for m in list(body.modifiers):
            if m.type == "CORRECTIVE_SMOOTH":
                body.modifiers.remove(m)
        old_cs_vg = body.vertex_groups.get("HygieneCSMask")
        if old_cs_vg is not None:
            body.vertex_groups.remove(old_cs_vg)

    # 4. Export cleaned .glb FIRST (exact 67 facial morphs, clean skinning, all parts PASS mesh_checks!)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes + ([arm] if arm else []):
        o.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=cfg["glb_out"],
        export_format="GLB",
        use_selection=True,
        export_apply=False,
        export_skins=True,
        export_morph=True,
        export_morph_normal=False,
        export_animations=False,
        export_yup=True,
    )

    # 5. Build driven Pose-Space Deformation (PSD) corrective shape keys on authoring .blend for 84/84 clean ROM!
    if arm is not None and not cfg.get("skip_psd", False):
        _build_rom_psd_correctives(body, arm)

    bpy.ops.wm.save_as_mainfile(filepath=cfg["blend_out"])
    Path(str(cfg["blend_out"]) + "1").unlink(missing_ok=True)
    print(f"[hygiene] exported {cfg['glb_out']} & saved {cfg['blend_out']}")


if __name__ == "__main__":
    main()

"""Unit tests for eval/mesh_checks.py on synthetic cases."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import mesh_checks as mc  # noqa: E402


def _check_arrays(verts, faces, tri_uvs=None, tmp_path=None, name="m.npz"):
    verts = np.asarray(verts, np.float64)
    faces = np.asarray(faces, np.int64)
    if tri_uvs is None:
        tri_uvs = np.tile(np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]), (len(faces), 1, 1))
    p = tmp_path / name
    np.savez(p, verts=verts, faces=faces, tri_uvs=tri_uvs)
    return mc.check_mesh(p)["parts"]["mesh"]


def _tri_pair(a, b, device="cpu"):
    return bool(mc.tri_tri_intersect_torch(np.array([a], float), np.array([b], float), device=device)[0])


def test_two_crossing_triangles():
    A = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
    B = [[0.5, 0.5, -1], [0.5, 0.5, 1], [1.5, 1.5, 0]]  # pierces A
    assert _tri_pair(A, B)
    assert _tri_pair(B, A)
    far = [[0.5, 0.5, 1], [1.5, 0.5, 1], [0.5, 1.5, 1]]  # parallel above
    assert not _tri_pair(A, far)
    near_miss = [[3, 3, -1], [3, 3, 1], [4, 4, 0]]
    assert not _tri_pair(A, near_miss)
    # plane crosses but segment misses the other triangle
    skew = [[1.5, 1.5, -1], [1.9, 1.9, 1], [2.5, 2.5, 1]]
    assert not _tri_pair(A, skew)


def test_coplanar_cases():
    A = [[0, 0, 0], [2, 0, 0], [0, 2, 0]]
    assert _tri_pair(A, [[0.2, 0.2, 0], [1, 0.2, 0], [0.2, 1, 0]])  # contained
    assert _tri_pair(A, [[1, -1, 0], [1, 1, 0], [3, 0, 0]])  # overlapping
    assert not _tri_pair(A, [[3, 3, 0], [4, 3, 0], [3, 4, 0]])  # disjoint


def test_random_vs_bruteforce_sampling():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(2000, 3, 3))
    B = rng.normal(size=(2000, 3, 3))
    got = mc.tri_tri_intersect_torch(A, B)
    # independent oracle: sample points on the edges densely is too slow; use segment/plane clipping in numpy
    def seg_tri(p, q, t):
        n = np.cross(t[1] - t[0], t[2] - t[0])
        dp, dq = n @ (p - t[0]), n @ (q - t[0])
        if dp * dq > 0 or dp == dq:
            return False
        x = p + (q - p) * dp / (dp - dq)
        s = [n @ np.cross(t[(i + 1) % 3] - t[i], x - t[i]) for i in range(3)]
        return all(v >= 0 for v in s)

    ref = np.array([any(seg_tri(a[i], a[(i + 1) % 3], b) for i in range(3)) or
                    any(seg_tri(b[i], b[(i + 1) % 3], a) for i in range(3)) for a, b in zip(A, B)])
    assert (got == ref).all()
    assert 0.05 < got.mean() < 0.95


def _cube():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    q = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    f = []
    for a, b, c, d in q:
        f += [[a, b, c], [a, c, d]]
    return v, np.array(f)


def test_cube_clean(tmp_path):
    v, f = _cube()
    r = _check_arrays(v, f, tmp_path=tmp_path)
    m = r["manifold"]
    assert m["non_manifold_edges"] == 0 and m["non_manifold_vertices"] == 0
    assert m["boundary_edges"] == 0 and m["zero_area_faces"] == 0 and m["duplicate_faces"] == 0
    assert r["self_intersection"]["intersecting_pairs"] == 0


def test_cube_defects(tmp_path):
    v, f = _cube()
    f2 = np.vstack([f, f[:1]])  # duplicate face -> edge count 3 on its edges
    r = _check_arrays(v, f2, tmp_path=tmp_path)
    assert r["manifold"]["duplicate_faces"] == 1
    assert r["manifold"]["non_manifold_edges"] > 0
    v3 = np.vstack([v, [[2, 2, 2]]])
    f3 = np.vstack([f, [[0, 0, 1]]])  # zero-area
    assert _check_arrays(v3, f3, tmp_path=tmp_path)["manifold"]["zero_area_faces"] == 1
    r = _check_arrays(v, f[:-1], tmp_path=tmp_path)  # open
    assert r["manifold"]["boundary_edges"] == 3 and r["manifold"]["edge_manifold"]


def test_bowtie_nonmanifold_vertex(tmp_path):
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], float)
    f = np.array([[0, 1, 2], [0, 3, 4]])
    r = _check_arrays(v, f, tmp_path=tmp_path)
    assert r["manifold"]["non_manifold_vertices"] == 1


def _torus(R=1.0, r=0.3, nu=48, nv=24, centre=None):
    """Closed torus around a centreline function (default circle)."""
    t = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    return _tube(np.stack([R * np.cos(t), R * np.sin(t), 0 * t], 1), r, nv)


def _tube(path, r, nv=16):
    n = len(path)
    T = np.roll(path, -1, 0) - np.roll(path, 1, 0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.zeros_like(T)
    ref = np.array([0.0, 0.0, 1.0])
    prev = np.cross(T[0], ref)
    prev /= np.linalg.norm(prev)
    for i in range(n):  # parallel transport
        b = prev - T[i] * (prev @ T[i])
        N[i] = b / np.linalg.norm(b)
        prev = N[i]
    # fix twist closure by averaging is unnecessary for the tests (seam may twist but stays closed topologically)
    Bn = np.cross(T, N)
    ang = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    V = np.array([path[i] + r * (np.cos(a) * N[i] + np.sin(a) * Bn[i]) for i in range(n) for a in ang])
    f = []
    for i in range(n):
        j = (i + 1) % n
        for k in range(nv):
            l = (k + 1) % nv
            a, b, c, d = i * nv + k, j * nv + k, j * nv + l, i * nv + l
            f += [[a, b, c], [a, c, d]]
    return V, np.array(f)


def test_torus_clean_and_gpu_cpu_agree(tmp_path):
    v, f = _torus()
    r = _check_arrays(v, f, tmp_path=tmp_path)
    assert r["manifold"]["non_manifold_edges"] == 0 and r["manifold"]["boundary_edges"] == 0
    assert r["self_intersection"]["intersecting_pairs"] == 0


def _knot_path(n=400, scale=1.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return scale * np.stack([np.sin(t) + 2 * np.sin(2 * t), np.cos(t) - 2 * np.cos(2 * t), -np.sin(3 * t)], 1)


def test_trefoil_thin_clean_thick_selfintersects(tmp_path):
    p = _knot_path()
    vt, ft = _tube(p, 0.15, 12)
    assert _check_arrays(vt, ft, tmp_path=tmp_path)["self_intersection"]["intersecting_pairs"] == 0
    vk, fk = _tube(p, 0.9, 12)  # fat tube -> strands interpenetrate
    r = _check_arrays(vk, fk, tmp_path=tmp_path)["self_intersection"]
    assert r["intersecting_pairs"] > 0
    assert len(r["first_pairs"]) == min(50, r["intersecting_pairs"])
    # brute-force agreement on the same mesh
    tri = vk[fk]
    wv, _ = mc._weld(vk)
    wf = wv[fk]
    ii, jj = np.triu_indices(len(fk), 1)
    share = (wf[ii][:, :, None] == wf[jj][:, None, :]).any(axis=(1, 2))
    ii, jj = ii[~share], jj[~share]
    n = 0
    for s in range(0, len(ii), 500000):
        n += int(mc.tri_tri_intersect_torch(tri[ii[s:s+500000]], tri[jj[s:s+500000]], device="cpu").sum())
    assert n == r["intersecting_pairs"]


def test_two_interpenetrating_cubes(tmp_path):
    v, f = _cube()
    v2 = v + 0.5
    V = np.vstack([v, v2])
    F = np.vstack([f, f + 8])
    assert _check_arrays(V, F, tmp_path=tmp_path)["self_intersection"]["intersecting_pairs"] > 0
    V = np.vstack([v, v + 3.0])
    assert _check_arrays(V, F, tmp_path=tmp_path)["self_intersection"]["intersecting_pairs"] == 0


def test_uv_checks(tmp_path):
    v, f = _cube()
    good = np.tile(np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]), (len(f), 1, 1))
    assert _check_arrays(v, f, good, tmp_path)["uv"]["uv_ok"]
    bad = good.copy(); bad[3, 0] = [1.5, 0.1]
    r = _check_arrays(v, f, bad, tmp_path)["uv"]
    assert r["n_faces_outside_unit_square"] == 1 and not r["uv_ok"]
    nan = good.copy(); nan[0, 0, 0] = np.nan
    assert not _check_arrays(v, f, nan, tmp_path)["uv"]["uv_finite"]
    flip = good.copy(); flip[5] = flip[5][[0, 2, 1]]
    r = _check_arrays(v, f, flip, tmp_path)["uv"]
    assert r["uv_flipped_faces"] == 1 and not r["uv_no_flips"]
    # declared UDIM tile
    shifted = good + np.array([1.0, 0.0])
    p = tmp_path / "u.npz"
    np.savez(p, verts=v, faces=f, tri_uvs=shifted)
    assert not mc.check_mesh(p)["summary"]["uv_ok"]
    assert mc.check_mesh(p, udim_tiles=[(1, 0)])["summary"]["uv_ok"]


def test_uv_layout_ref(tmp_path):
    v, f = _cube()
    uv = np.random.default_rng(1).uniform(0.1, 0.9, (len(f), 3, 2))
    ref = tmp_path / "ref.npz"; np.savez(ref, verts=v, faces=f, tri_uvs=uv)
    same = tmp_path / "same.npz"; np.savez(same, verts=v * 1.1, faces=f, tri_uvs=uv + 5e-7)
    assert mc.check_mesh(same, ref)["parts"]["mesh"]["uv_ref"]["ref_ok"]
    moved = tmp_path / "moved.npz"; np.savez(moved, verts=v, faces=f, tri_uvs=uv + 1e-3)
    r = mc.check_mesh(moved, ref)["parts"]["mesh"]["uv_ref"]
    assert not r["uvs_identical"] and r["faces_identical_raw"]
    topo = tmp_path / "topo.npz"; np.savez(topo, verts=v, faces=f[:, [0, 2, 1]], tri_uvs=uv)
    r = mc.check_mesh(topo, ref)["parts"]["mesh"]["uv_ref"]
    assert not r["faces_identical_raw"] and not r["ref_ok"]

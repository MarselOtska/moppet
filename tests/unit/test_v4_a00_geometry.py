"""Plan V4 A00: analytic positive/negative fixtures for the corrected geometry predicates."""

from __future__ import annotations

import numpy as np
import pytest

from moppet.aaa2027.v4 import geom_metrics as gm


def _two_tris(offset_z: float, tilt: bool = True):
    # B: horizontal triangle in z=0. A: vertical triangle through it, spanning z in [-0.002+o, 0.001+o].
    B = np.array([[-0.01, -0.01, 0.0], [0.01, -0.01, 0.0], [0.0, 0.01, 0.0]])
    A = np.array([[0.0, 0.0, -0.002 + offset_z], [0.0, 0.0, 0.001 + offset_z], [0.0, 0.004, 0.001 + offset_z]])
    if not tilt:
        A = B + np.array([0, 0, 0.001])
    return np.vstack([A, B]), np.array([[0, 1, 2], [3, 4, 5]])


def test_crossing_pair_found_with_known_depth():
    V, F = _two_tris(0.0)
    r = gm.strict_crossings(V, F)
    assert len(r["pairs"]) == 1
    # A straddles B's plane by 2 mm below / 1 mm above: piercing depth is the smaller side, 1 mm.
    assert r["depth_m"][0] == pytest.approx(0.001, abs=1e-9)


def test_separated_or_parallel_triangles_do_not_count():
    V, F = _two_tris(0.003)  # lifted fully above B
    assert len(gm.strict_crossings(V, F)["pairs"]) == 0
    V, F = _two_tris(0.0, tilt=False)  # parallel, 1 mm apart
    assert len(gm.strict_crossings(V, F)["pairs"]) == 0


def test_touching_within_eps_is_contact_not_crossing():
    V, F = _two_tris(0.002 - 5e-7)  # lowest vertex 0.5 um below the plane: inside the 1 um contact band
    assert len(gm.strict_crossings(V, F, eps=1e-6)["pairs"]) == 0


def test_pairs_sharing_a_welded_vertex_are_excluded():
    # Two triangles folded through each other but sharing one position (a UV seam duplicate).
    V = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0],
                  [0, 0, 0], [0.004, 0.004, -0.003], [0.004, 0.004, 0.003]], dtype=float)
    F = np.array([[0, 1, 2], [3, 4, 5]])
    assert len(gm.strict_crossings(V, F)["pairs"]) == 0


def test_set_difference_counts_only_new_pairs():
    assert gm.pair_set(np.array([[3, 1], [5, 9]])) - gm.pair_set(np.array([[1, 3]])) == {(5, 9)}


def _uv_sphere(r: float, n: int = 24):
    th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), indexing="ij")
    P = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3) * r
    idx = np.arange(n * 2 * n).reshape(n, 2 * n)
    F = []
    for i in range(n - 1):
        for j in range(2 * n):
            a, b, c, d = idx[i, j], idx[i, (j + 1) % (2 * n)], idx[i + 1, j], idx[i + 1, (j + 1) % (2 * n)]
            F += [[a, c, b], [b, c, d]]
    V, F = np.asarray(P), np.asarray(F)
    wid, wf = gm.weld(V, F)  # merge pole duplicates so the shell is closed
    keep = np.unique(wid, return_index=True)[1]
    remap = np.zeros(wid.max() + 1, dtype=np.int64)
    remap[np.arange(len(keep))] = keep
    good = (wf[:, 0] != wf[:, 1]) & (wf[:, 1] != wf[:, 2]) & (wf[:, 0] != wf[:, 2])
    return V[keep], wf[good]


def test_signed_distance_to_closed_globe():
    G, GF = _uv_sphere(0.012)
    pts = np.array([[0, -0.010, 0], [0, -0.014, 0]])
    sd = gm.closed_mesh_signed_distance(pts, G, GF)
    assert sd[0] < 0 and sd[0] == pytest.approx(-0.002, abs=3e-4)
    assert sd[1] > 0 and sd[1] == pytest.approx(0.002, abs=3e-4)


def _lid_sheet(gap_m: float):
    """A frontal skin sheet over a globe at y=-0.0125 with an elliptical opening covered by a cap
    pushed inside the globe (the NI v2 topology). Upper/lower margins sit gap_m apart at the centre."""
    xs = np.linspace(-0.02, 0.02, 41)
    zs = np.linspace(-0.02, 0.02, 41)
    X, Z = np.meshgrid(xs, zs)
    inside = (X / 0.012) ** 2 + (Z / (gap_m / 2 + 1e-9)) ** 2 < 1.0
    Y = np.where(inside, -0.006, -0.0135)  # cap verts 6 mm in front of centre (inside the 12 mm globe)
    V = np.stack([X, Y, Z], -1).reshape(-1, 3)
    idx = np.arange(V.shape[0]).reshape(41, 41)
    F = []
    for i in range(40):
        for j in range(40):
            a, b, c, d = idx[i, j], idx[i, j + 1], idx[i + 1, j], idx[i + 1, j + 1]
            F += [[a, b, c], [b, d, c]]
    return V, np.array(F)


def test_aperture_margin_and_closure_gap():
    G, GF = _uv_sphere(0.012)
    V, F = _lid_sheet(0.010)
    m = gm.eye_aperture_margin(V, F, G, GF)
    assert m["found"] and len(m["inside_rest"]) > 0
    g = gm.lid_closure_gap(V, m)
    assert 9.0 < g["max_mm"] < 12.5  # the opening is ~10 mm tall plus one grid step
    # Close the lids: move both margins to z=0 -> gap 0.
    Vc = V.copy()
    Vc[m["upper"], 2] = 0.0
    Vc[m["lower"], 2] = 0.0
    assert gm.lid_closure_gap(Vc, m)["max_mm"] < 1e-6


def test_socket_cap_exposure_detected():
    G, GF = _uv_sphere(0.012)
    V, F = _lid_sheet(0.010)
    m = gm.eye_aperture_margin(V, F, G, GF)
    cap = m["inside_rest"]
    assert (gm.closed_mesh_signed_distance(V[cap], G, GF) > 0).sum() == 0  # hidden at rest
    Vb = V.copy()
    Vb[cap, 1] = -0.0140  # a blink shape that pushes the cap out in front of the globe
    assert (gm.closed_mesh_signed_distance(Vb[cap], G, GF) > 0).sum() == len(cap)


def test_oral_rigidity_separates_rigid_and_bent_components():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(60, 3)) * 0.01
    F = np.array([[i, i + 1, i + 2] for i in range(58)])
    th = np.deg2rad(10)
    R = np.array([[1, 0, 0], [0, np.cos(th), -np.sin(th)], [0, np.sin(th), np.cos(th)]])
    rigid = P @ R.T + 0.003 - P
    bend = np.zeros_like(P)
    bend[:, 2] = 50.0 * P[:, 0] ** 2  # quadratic bend
    out = gm.oral_rigidity(P, F, {"jawOpen": rigid, "viseme_aa": bend}, min_comp_verts=10)
    row = out["components"][0]
    assert row["worst_control"] == "viseme_aa" and row["worst_nonrigid_rms_mm"] > 0.05
    assert gm.oral_rigidity(P, F, {"jawOpen": rigid}, min_comp_verts=10)["components"][0]["worst_nonrigid_rms_mm"] < 1e-6


def test_morph_texture_bytes_matches_three_r187_formula():
    # NI v2 skin: 186,730 verts x 67 position-only targets -> 4096 x ceil(186730/4096)=46 rows x 67 x 16 B
    assert gm.morph_texture_bytes(186730, 67, True, False, False) == 4096 * 46 * 67 * 16
    # Color targets force vertexDataCount = 3 even without normals (not a sum of flags)
    assert gm.morph_texture_bytes(1000, 2, True, False, True) == 3000 * 1 * 2 * 16
    assert gm.morph_texture_bytes(1000, 0, True, True, True) == 0


def test_lod_continuity_flags_lost_controls_fibers_and_mouth():
    full = {"targets": list(gm.ARKIT_52), "extras": {}}
    good = {"lod": 0, "meshes": {"x_body": full, "x_facial_hair": {"targets": [], "extras": {}}, "x_mouth": full}}
    bad = {"lod": 1, "meshes": {"x_body": {"targets": [], "extras": {}}}}
    r = gm.lod_continuity([good, bad])
    assert not r["facial_controls_retained"] and not r["facial_fiber_continuity"] and not r["oral_present"]
    declared = {"lod": 1, "meshes": {"x_body": {"targets": [], "extras": {"moppet_bone_controls": list(gm.ARKIT_52),
                                                                          "moppet_fiber_coverage_bake": True,
                                                                          "moppet_distant_mouth": True}}}}
    r2 = gm.lod_continuity([good, declared])
    assert r2["facial_controls_retained"] and r2["facial_fiber_continuity"] and r2["oral_present"]


def test_front_edges_find_overhanging_lid_opening():
    """Overhanging lids: the inside/outside ring sits above/below the visible opening; the front-edge
    finder must report the visible opening, and a closed pose must measure ~0."""
    import numpy as np

    from moppet.aaa2027.v4 import geom_metrics as gm

    def col_mesh(e_top_edge, e_bot_edge, r_top=18.0, r_bot=16.0):
        # columns of a profile: upper outer skin -> front edge -> underside -> ring -> cap -> ring -> lower
        prof = [(60, 20), (35, 19), (e_top_edge, r_top), (20, 13.2), (37, 12.5), (37, 11.0), (0, 8.0),
                (-24, 11.0), (-24, 12.6), (-18, 13.5), (e_bot_edge, r_bot), (-30, 17.5), (-50, 19)]
        xs = np.linspace(-0.008, 0.008, 21)
        v = []
        for x in xs:
            for e, r in prof:
                er = np.radians(e)
                v.append([x, -r / 1000 * np.cos(er), r / 1000 * np.sin(er)])
        v = np.array(v)
        n = len(prof)
        f = []
        for i in range(len(xs) - 1):
            for j in range(n - 1):
                a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
                f += [[a, b, c], [b, d, c]]
        return v, np.array(f)

    sph_v, sph_f = _uv_sphere(0.012, 48)
    v, f = col_mesh(9, -15)
    fe = gm.lid_front_edges(v, f, sph_v, sph_f)
    assert fe["found"]
    g = gm.lid_closure_gap(v, fe)
    assert 5.5 < g["median_mm"] < 8.5  # 9 deg at 18 mm to -15 deg at 16 mm
    closed, _ = col_mesh(-3.0, -3.2, 17.0, 17.0)  # edges meet margin to margin
    assert gm.lid_closure_gap(closed, fe)["max_mm"] < 0.5
    overlap, _ = col_mesh(-3.0, -3.2)  # upper edge passes 2 mm in front of the lower: not a closure
    assert gm.lid_closure_gap(overlap, fe)["max_mm"] > 1.5


def test_two_large_crossing_triangles_survive_unrelated_small_triangles():
    # codex 055718Z: two 7 mm triangles that pierce each other, centroids 12.9 mm apart. Evaluator v4
    # culled candidates with centroid spheres of the 99th percentile radius, so padding the mesh with
    # small disjoint triangles lowered that radius and dropped the pair. The broadphase must keep it.
    a = np.array([[-10.0, -0.65, 0.0], [-10.0, 0.56, 0.0], [0.65, 0.006, 0.0]])
    b = np.array([[-0.6, 0.0, 0.009], [10.0, 0.0, -0.5], [10.0, 0.0, 0.6]])
    pad = np.array([[[0.0, 0.001 * i + 0.03, 0.0], [0.0002, 0.001 * i + 0.03, 0.0], [0.0, 0.001 * i + 0.0302, 0.0]]
                    for i in range(220)])
    for tri in (np.stack([a, b]) * 0.001, np.concatenate([np.stack([a, b]) * 0.001, pad])):
        V = tri.reshape(-1, 3)
        F = np.arange(len(V)).reshape(-1, 3)
        assert [0, 1] in gm._candidate_pairs(tri).tolist()
        assert np.asarray(gm.strict_crossings(V, F)["pairs"]).tolist() == [[0, 1]]

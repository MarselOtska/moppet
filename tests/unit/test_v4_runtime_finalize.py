"""Plan V4 A02/A04 runtime finalization: synthetic fixtures with known answers."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from moppet.aaa2027.v4 import geom_metrics as gm
from moppet.aaa2027.v4 import runtime_finalize as rf
from moppet.aaa2027.v4.glb_scene import load_scene

Z0 = 1.55  # put the fixture at head height (above the default head cut)


def crossed_mouth(n_phi: int = 96, n_r: int = 14, overlap: float = 0.3, taper: int = 1):
    """A face plate (front -Y) with an elliptical mouth slit whose lip linings roll inwards (+Y).

    In elliptic coordinates (r >= 1, angle phi) the lining's height is b*sin(phi)*(r - 1 - overlap)
    for r < 2: with overlap > 0 the upper lining ends below the lower one, an X-shaped crossing as
    in the audited closed mouth, fading towards the corners (an X running into the corner point
    itself is not resolved); a higher `taper` keeps it further from the corners. overlap < 0 gives
    a clean, open slit."""
    a, b = 0.020, 0.003
    phis = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    rs = np.concatenate([np.linspace(1.0, 2.0, n_r), np.linspace(2.2, 3.5, 6)])
    V = []
    for r in rs:
        for ph in phis:
            x = a * min(r, 2.0) * np.cos(ph) * (r / min(r, 2.0))
            if r < 2.0:
                z = b * np.sin(ph) * (r - 1 - overlap * abs(np.sin(ph)) ** taper)
                y = (2.0 - r) * 0.008
            else:
                z = b * r * np.sin(ph)
                y = 0.0
            V.append((x, y, z + Z0))
    V = np.array(V)
    F = []
    for i in range(len(rs) - 1):
        for j in range(n_phi):
            p, q = i * n_phi + j, i * n_phi + (j + 1) % n_phi
            p2, q2 = p + n_phi, q + n_phi
            F += [(p, q, q2), (p, q2, p2)]
    return V, np.array(F), len(rs), n_phi


def test_mouth_sheet_order_removes_x_crossing():
    V, F, n_r, n_phi = crossed_mouth()
    mask = np.ones(len(F), bool)
    before = len(gm.strict_crossings(V, F, mask)["pairs"])
    assert before > 0
    out, rep = rf.resolve_rest_crossings(V, F, mask, head_cut_z=1.0)
    assert rep["pairs_before"] == before
    assert rep["pairs_after"] == 0
    moved = np.linalg.norm(out - V, axis=1)
    assert moved.max() < 0.003
    outer = np.arange(len(V)) >= (n_r - 6) * n_phi  # the flat face plate
    assert moved[outer].max() < 1e-9


def test_clean_mouth_is_untouched():
    V, F, _, _ = crossed_mouth(overlap=-0.3)
    mask = np.ones(len(F), bool)
    out, rep = rf.resolve_rest_crossings(V, F, mask, head_cut_z=1.0)
    assert rep["pairs_before"] == 0 and rep["pairs_after"] == 0
    assert np.abs(out - V).max() == 0


def _write_min_glb(path, V, F, target):
    """One skinless mesh with one morph target, glTF Y-up (positions given in glTF frame)."""
    vb = V.astype(np.float32).tobytes()
    ib = F.astype(np.uint32).tobytes()
    tb = target.astype(np.float32).tobytes()
    blob = vb + ib + tb
    g = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "x_body"}],
        "meshes": [{"name": "x_body_mesh", "extras": {"targetNames": ["t"]}, "weights": [0.0],
                    "primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "targets": [{"POSITION": 2}]}]}],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(vb)},
                        {"buffer": 0, "byteOffset": len(vb), "byteLength": len(ib)},
                        {"buffer": 0, "byteOffset": len(vb) + len(ib), "byteLength": len(tb)}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3",
             "min": V.min(0).tolist(), "max": V.max(0).tolist()},
            {"bufferView": 1, "componentType": 5125, "count": F.size, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5126, "count": len(V), "type": "VEC3",
             "min": target.min(0).tolist(), "max": target.max(0).tolist()},
        ],
    }
    js = json.dumps(g).encode()
    js += b" " * ((-len(js)) % 4)
    blob += b"\0" * ((-len(blob)) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)


def test_sparse_target_and_compaction_roundtrip(tmp_path):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    F = np.array([[0, 1, 2], [1, 3, 2]])
    T = np.zeros_like(V)
    T[3] = (0, 0, 0.5)
    src = tmp_path / "a.glb"
    _write_min_glb(src, V, F, T)
    from moppet.core.mesh_io import read_glb, write_glb

    g, b = read_glb(src)
    buf = bytearray(b)
    new = np.zeros_like(V)
    new[1] = (0, 0.25, 0)
    g["meshes"][0]["primitives"][0]["targets"][0]["POSITION"] = rf.append_sparse_vec3_accessor(g, buf, new)
    out = tmp_path / "b.glb"
    write_glb(out, g, rf.compact_glb(g, buf))
    sc = load_scene(out)
    assert np.allclose(sc.prims[0].targets["t"], new)
    assert np.allclose(sc.prims[0].positions, V)
    g2, b2 = read_glb(out)
    assert len(g2["accessors"]) == 3  # the replaced dense target is gone
    assert len(b2) < len(b) + 64


def test_motion_anchors_pick_the_lid_the_asset_moves_with():
    """A root nearer the upper lid that the rig moves with the lower lid stays anchored to the lower lid."""
    xs = np.linspace(-0.004, 0.004, 9)
    upper = np.c_[xs, np.zeros(9), np.full(9, 0.0020)]
    lower = np.c_[xs, np.zeros(9), np.zeros(9)]
    body = np.r_[upper, lower]
    move = np.zeros_like(body)
    move[:9, 2], move[9:, 2] = -0.005, 0.001  # blink: upper lid down 5 mm, lower lid up 1 mm
    root = np.array([[0.0, 0.0, 0.0012]])  # nearer the upper lid
    eye = np.broadcast_to(np.eye(3), (len(body), 3, 3)).copy()
    nn0 = np.array([[4, 13, 5]])
    w0 = np.array([[1.0, 0.0, 0.0]])  # closest point: an upper-lid vertex
    nn, w = rf._motion_anchors(root, np.array([True]), np.eye(3)[None], {"blink": np.array([[0, 0, 0.001]])},
                               body, eye, {"blink": move}, nn0, w0)
    follow = np.einsum("vk,vkj->vj", w, move[nn])
    assert abs(follow[0, 2] - 0.001) < 1e-5
    # without a shared target the closest-point anchor stays
    nn2, w2 = rf._motion_anchors(root, np.array([True]), np.eye(3)[None], {"other": np.zeros((1, 3))},
                                 body, eye, {"blink": move}, nn0, w0)
    assert nn2[0, 0] == 4 and w2[0, 0] == 1.0



@pytest.mark.xfail(strict=True, reason="known limit, ledger A02 'closed-mouth lip labelling': without a slit the "
                   "seed labelling mislabels the linings next to each commissure (slit labels reach 0 pairs here, "
                   "seed labels leave ~50); the real Vela rest pose (106 -> 0) is not affected")
def test_closed_mouth_sheet_order_uses_seed_labels():
    """A mouth with no slit boundary (cavity closed, as on an MPFB2 base mesh) should still be untangled."""
    V, F, _, n_phi = crossed_mouth(taper=4)
    # close the slit with a cavity: the rim (the slit loop) extruded 20 mm back, then capped
    rim = V[:n_phi]
    o = len(V)
    V = np.r_[V, rim + [0.0, 0.020, 0.0], [rim.mean(0) + [0.0, 0.026, 0.0]]]
    extra = []
    for j in range(n_phi):
        q = (j + 1) % n_phi
        extra += [(q, j, o + j), (q, o + j, o + q), (o + q, o + j, o + n_phi)]
    F = np.r_[F, np.array(extra)]
    assert rf.mouth_slit(V, F, head_cut_z=1.0) is None  # only the plate's outer border is open
    mask = np.ones(len(F), bool)
    before = len(gm.strict_crossings(V, F, mask)["pairs"])
    assert before > 0
    out, rep = rf.resolve_rest_crossings(V, F, mask, head_cut_z=1.0)
    assert rep.get("closed_mouth") is True
    assert rep["pairs_after"] == 0
    assert np.linalg.norm(out - V, axis=1).max() < 0.003


def test_motion_anchors_keep_a_closest_face_that_already_moves_with_the_root():
    """A root bound on the lid edge (it moves exactly as the closest face does) keeps that face as its
    anchor: re-anchoring to vertices millimetres away would blur a later change that is sharp at the
    margin and open a gap between root and lid."""
    xs = np.linspace(-0.004, 0.004, 9)
    rows = [np.c_[xs, np.zeros(9), np.full(9, z)] for z in (0.0, 0.001, 0.002, 0.003)]
    body = np.concatenate(rows)
    move = np.zeros_like(body)
    move[:, 2] = -0.004 * (body[:, 2] / 0.003) ** 2  # blink: motion grows quickly up the lid
    eye = np.broadcast_to(np.eye(3), (len(body), 3, 3)).copy()
    # root halfway along the edge between vertices 4 and 13 (x = 0, z = 0 and 1 mm)
    nn0 = np.array([[4, 13, 5]])
    w0 = np.array([[0.5, 0.5, 0.0]])
    own = 0.5 * move[4] + 0.5 * move[13]
    root = np.array([[0.0, 0.0, 0.0005]])
    nn, w = rf._motion_anchors(root, np.array([True]), np.eye(3)[None], {"blink": own[None]},
                               body, eye, {"blink": move}, nn0, w0)
    assert set(nn[0, :2]) == {4, 13} and np.allclose(w[0, :2], 0.5) and np.allclose(w[0, 2:], 0.0)


def test_sheet_order_skips_a_labelling_without_whole_faces():
    """Seed labels can give a lip vertices but no face whose three corners all carry the label
    (scattered labels in a combination state). The ordering must then leave the mesh as it is and
    say why, not fail the whole finalize."""
    V, F, _, n_phi = crossed_mouth()
    is_up = np.zeros(len(V), bool)
    is_lo = np.zeros(len(V), bool)
    is_up[np.arange(n_phi // 4, n_phi // 2, 3)] = True  # every third rim vertex: no whole face
    is_lo[3 * n_phi + 1: 4 * n_phi: 3] = True
    assert not is_up[F].all(1).any()
    out, rep = rf.order_mouth_sheets(V, F, None, labels=(is_up, is_lo))
    assert rep["skipped"] == "empty_sheet"
    assert np.array_equal(out, V)


def _slit_mouth(drop: float = 0.01):
    """A curved face sheet (2 mm grid, 80 x 80 mm at head height) with a 40 mm mouth slit at z = 1.56: the
    slit row is duplicated so the lips are separate rims that touch. jawOpen lowers the lower lip by `drop`
    (tapering out sideways); the upper lip and everything above the slit row stay still."""
    xs = np.arange(-0.04, 0.0401, 0.002)
    zs = np.arange(1.52, 1.6001, 0.002)
    r0 = int(np.argmin(np.abs(zs - 1.56)))
    V, idx = [], {}
    for r, z in enumerate(zs):
        for c, x in enumerate(xs):
            idx[r, c] = len(V)
            V.append((x, -0.08 - 0.01 * (1 - (x / 0.04) ** 2), z))
    slit_cols = [c for c, x in enumerate(xs) if abs(x) < 0.02 - 1e-9]
    dup = {}
    for c in slit_cols:
        dup[c] = len(V)
        V.append(V[idx[r0, c]])
    F = []
    for r in range(len(zs) - 1):
        for c in range(len(xs) - 1):
            def v(rr, cc, r=r):
                if r == r0 - 1 and rr == r0 and cc in dup:  # the lower lip's top row is the duplicated rim
                    return dup[cc]
                return idx[rr, cc]
            a, b, cc_, d = v(r, c), v(r, c + 1), v(r + 1, c + 1), v(r + 1, c)
            F += [(a, b, cc_), (a, cc_, d)]
    V, F = np.array(V), np.array(F)
    lower = np.zeros(len(V), bool)
    lower[[idx[r, c] for r in range(r0) for c in range(len(xs))]] = True
    lower[list(dup.values())] = True
    dj = np.zeros_like(V)
    dj[lower, 2] = -drop * np.clip(1 - (V[lower, 0] / 0.035) ** 2, 0, 1)
    rim_up = np.array([idx[r0, c] for c in slit_cols])
    rim_lo = np.array([dup[c] for c in slit_cols])
    return V, F, dj, rim_up, rim_lo


def test_mouth_close_that_does_not_close_is_rebuilt_so_the_lips_move_together():
    V, F, dj, rim_up, rim_lo = _slit_mouth()
    weak = np.zeros_like(dj)
    weak[:, 0] = 0.004 * (dj[:, 2] < 0)  # a sideways slide, not a lip closer (the Rex defect, neon 145511Z)
    new, info = rf.solve_mouth_close(V, F, dj, weak)
    assert info["mode"] == "rebuild" and info["recovery_medial"] < 0.5
    up, lo = (dj + new)[rim_up], (dj + new)[rim_lo]
    assert np.abs(up - lo).max() < 1e-9  # touching rims travel together: sealed at every equal weight
    mid = np.argmin(np.abs(V[rim_up, 0]))
    assert up[mid, 2] == pytest.approx(rf.SEAL_BETA * dj[rim_lo[mid], 2], abs=1e-6)  # both drop beta of the jaw
    rims = np.r_[rim_up, rim_lo]
    far = np.linalg.norm(V[:, None] - V[rims][None], axis=2).min(1) > 0.03
    assert np.abs(new[far]).max() < 1e-12  # nothing moves beyond the reach (the slide is gone too)


def test_mouth_close_that_already_seals_is_kept():
    V, F, dj, _, _ = _slit_mouth()
    good = -dj  # takes back all of the jaw's lip parting
    new, info = rf.solve_mouth_close(V, F, dj, good)
    assert info["mode"] == "keep+residual" and info["recovery_medial"] == pytest.approx(1.0)
    assert np.abs(new - good).max() < 1e-9


def test_target_solve_does_not_depend_on_the_clock(monkeypatch):
    """The candidate cut-off counts faces scanned, not seconds: a machine under load finalizes the same way
    (seat04 Rex mouthFrownLeft went 4 -> 35 new pairs when a wall-clock budget ran out under load)."""
    import time

    V, F, _, _ = crossed_mouth(overlap=-0.3)  # clean rest; the target closes the slit too far (X crossing)
    Vt, _, _, _ = crossed_mouth(overlap=0.3)
    mask = np.ones(len(F), bool)
    d = Vt - V
    fast, rep_fast = rf.solve_target(V, F, mask, d, work_budget=0)
    t = [0.0]

    def slow():
        t[0] += 1000.0  # every clock read is a thousand seconds later
        return t[0]

    monkeypatch.setattr(time, "perf_counter", slow)
    slow_d, rep_slow = rf.solve_target(V, F, mask, d, work_budget=0)
    assert rep_fast["before"] and any(rep_fast["before"].values())
    assert np.array_equal(fast, slow_d) and rep_fast == rep_slow
    assert all(c["scanned_mfaces"] > 0 for c in rep_fast["candidates"].values())


def test_correction_envelope_spreads_a_spike_without_lowering_it():
    """The envelope only raises magnitudes, inside 3 rings past where the correction moves, and smooths it."""
    V, F, _, n_phi = crossed_mouth(overlap=-0.3)
    adj = rf._adjacency(F, len(V))
    deg = np.maximum(np.asarray(adj.sum(1)).ravel(), 1)
    i = 6 * n_phi + n_phi // 4  # a lining vertex well away from the plate's edge
    c = np.zeros_like(V)
    c[i] = (0.0, 0.0, 1e-3)
    e = rf._correction_envelope(c, adj, deg)
    assert np.linalg.norm(e[i]) == pytest.approx(1e-3)
    ring = adj[i].indices
    assert (np.linalg.norm(e[ring], axis=1) > 1e-3 / len(ring)).all()  # at least the peak's share of a ring mean
    support = np.zeros(len(V), bool)
    support[i] = True
    for _ in range(3):
        support |= np.asarray(adj @ support.astype(float)).ravel() > 0
    assert not e[~support].any() and np.linalg.norm(e, axis=1).max() <= 1e-3 + 1e-15
    assert rf._roughness(e, F) < rf._roughness(c, F)  # 1.0 -> 0.64 mm here: the plateau still steps down at the support edge
    assert not rf._correction_envelope(np.zeros_like(V), adj, deg).any()


def test_the_envelope_candidate_runs_last_and_only_after_every_legacy_candidate_failed(monkeypatch):
    """The legacy cascade and its work stop are untouched; the envelope's own work is reported apart."""
    V, F, _, _ = crossed_mouth(overlap=-0.3)
    Vt, _, _, _ = crossed_mouth(overlap=0.3)
    mask = np.ones(len(F), bool)
    _, rep = rf.solve_target(V, F, mask, Vt - V)
    assert "sheet_weights_env" not in rep["candidates"] and "envelope_mfaces" not in rep  # clean: nothing more runs
    monkeypatch.setattr(rf, "ROUGHNESS_BUDGET_M", -1.0)  # every candidate refused
    _, rep = rf.solve_target(V, F, mask, Vt - V)
    assert list(rep["candidates"]) == ["sheet", "sheet_weights", "sheet_march", "march", "sheet_weights_env"]
    assert "chosen" not in rep and not rep["candidates"]["sheet_weights_env"]["within_budget"]
    assert rep["envelope_mfaces"] > 0
    assert rep["candidates"]["sheet_weights_env"]["scanned_mfaces"] > rep["candidates"]["march"]["scanned_mfaces"]



def _closed_mouth():
    """Upper and lower lip sheets meeting edge to edge at z = 0 in the plane y = 0 (front -Y, Z up; the lips are
    separate vertices along the seam), and a 10 x 6 mm back wall 4 mm behind them that no exterior view sees at rest:
    the mouth interior. The seam has a 0.1 mm column at x = +-0.05 mm, so one pixel column can be opened."""
    mm = 0.001
    xs = np.r_[np.arange(-12, -0.5, 1.0), [-0.06, -0.05, 0.05, 0.06], np.arange(1, 12.5, 1.0)] * mm
    V, F = [], []

    def sheet(zs, y, x=xs):
        base = len(V)
        V.extend((xv, y, zv) for zv in zs for xv in x)
        nx = len(x)
        for i in range(len(zs) - 1):
            for j in range(nx - 1):
                a = base + i * nx + j
                F.extend([(a, a + 1, a + nx + 1), (a, a + nx + 1, a + nx)])
        return base

    up = sheet(np.arange(0, 8.5, 1.0) * mm, 0.0)
    lo = sheet(np.arange(-8, 0.5, 1.0) * mm, 0.0)
    sheet(np.arange(-3, 3.5, 1.0) * mm, 4 * mm, np.arange(-5, 5.5, 1.0) * mm)
    V = np.array(V)
    is_up = np.zeros(len(V), bool)
    is_lo = np.zeros(len(V), bool)
    is_up[up:lo] = True
    is_lo[lo:lo + (lo - up)] = True
    seam_lo = np.flatnonzero(is_lo & (np.abs(V[:, 2]) < 1e-9))
    return V, np.array(F), is_up, is_lo, seam_lo


def _drop(V, verts, xmin, xmax, dz=-0.001):
    d = np.zeros_like(V)
    sel = verts[(V[verts, 0] >= xmin - 1e-12) & (V[verts, 0] <= xmax + 1e-12)]
    d[sel, 2] = dz
    return d


def test_seal_guard_refuses_a_slit_the_input_did_not_have():
    V, F, up, lo, seam = _closed_mouth()
    g = rf.SealGuard(V, F, np.zeros(3), up, lo)
    assert g.interior.sum() > 0 and g.lips is not None
    chk, _ = g.check(V, _drop(V, seam, -0.003, 0.003), np.zeros_like(V), (0.5, 1.0))
    assert chk["new_px"] > 100 and chk["bins"] > rf.SEAL_SLACK_BINS and chk["peak_m"] > rf.SEAL_PEAK_M
    assert chk["refused"] == ["pixels", "columns", "peak"]


def test_seal_guard_refuses_a_slit_that_moves_but_keeps_its_column_count():
    """The cheap checks compare counts and the largest gap: a slit closed in one place and opened as wide in another
    passes them. The pixel check compares where the mouth is open."""
    V, F, up, lo, seam = _closed_mouth()
    g = rf.SealGuard(V, F, np.zeros(3), up, lo)
    d_in, d_c = _drop(V, seam, -0.004, -0.002), _drop(V, seam, 0.002, 0.004)
    chk, _ = g.check(V, d_c, d_in, (0.5, 1.0))
    assert chk["bins"] <= 0 and chk["peak_m"] <= rf.SEAL_PEAK_M
    assert chk["refused"] == ["pixels"] and chk["new_px"] > 50


def test_seal_guard_refuses_a_one_pixel_column_of_interior():
    """A 0.1 mm notch in the seam shows the interior (teeth or lining) through one pixel column; no mouth-line column
    opens (its neighbours 0.01 mm away still touch), so only the pixel check sees it."""
    V, F, up, lo, seam = _closed_mouth()
    g = rf.SealGuard(V, F, np.zeros(3), up, lo)
    chk, _ = g.check(V, _drop(V, seam, -0.00005, 0.00005), np.zeros_like(V), (1.0,))
    assert chk["bins"] == 0 and chk["peak_m"] <= rf.SEAL_PEAK_M
    assert chk["refused"] == ["pixels"] and 0 < chk["new_px"] <= 60
    new = g.state(V + _drop(V, seam, -0.00005, 0.00005))["masks"][0] & ~g.state(V)["masks"][0]
    assert 1 <= len(np.flatnonzero(new.any(0))) <= 2  # one pixel column (two where the notch straddles a pixel edge)


def test_seal_guard_keeps_the_inputs_own_opening():
    """An intended aperture (or bleed the input already has) is not clamped: the same or a smaller opening passes."""
    V, F, up, lo, seam = _closed_mouth()
    g = rf.SealGuard(V, F, np.zeros(3), up, lo)
    d_in = _drop(V, seam, -0.004, 0.004)
    for d_c in (d_in, _drop(V, seam, -0.002, 0.002), 0.5 * d_in):
        chk, _ = g.check(V, d_c, d_in, (0.25, 0.5, 0.75, 1.0))
        assert chk["refused"] is None, chk


def test_solve_target_refuses_a_candidate_the_seal_guard_rejects():
    """A seal refusal works like a roughness refusal: nothing chosen, the input kept, the reason reported."""
    V, F, _, _ = crossed_mouth(overlap=-0.3)
    Vt, _, _, _ = crossed_mouth(overlap=0.3)
    mask = np.ones(len(F), bool)

    class Refuse:
        def check(self, rest, dd, d, weights, base=None):
            return {"new_px": 7, "bins": 0, "peak_m": 0.0, "refused": ["pixels"]}, {}

        def lip_pairs(self, pairs):  # every new pair counted as lip contact
            return len(pairs)

        def depth(self, v):
            return 0.001

    fixed, rep = rf.solve_target(V, F, mask, Vt - V, seal=Refuse())
    assert "chosen" not in rep and np.array_equal(fixed, Vt - V)
    assert rep["candidates"]["sheet"]["seal"]["refused"] == ["pixels"]
    assert not rep["candidates"]["sheet"]["within_budget"]
    assert rep["lip_contact_before"]["pairs"] == list(rep["before"].values())  # the strict pairs stay, split apart
    assert rep["lip_contact_after"]["pairs"] == list(rep["after"].values())
    assert rep["lip_contact_after"]["depth_mm"] == [1.0] * 4
    assert rep["candidates"]["sheet"]["lip_contact_pairs"] == rep["candidates"]["sheet"]["pairs"]
    _, rep_free = rf.solve_target(V, F, mask, Vt - V)
    assert rep_free.get("chosen") == "sheet" and "seal" not in rep_free["candidates"]["sheet"]



def test_lip_contact_is_counted_apart_and_its_depth_measured():
    """Upper x lower lip pairs are counted apart (reported, not waived), and the depth the contact sinks is measured
    along the surface normals, without any raster."""
    V, F, up, lo, _ = _closed_mouth()
    g = rf.SealGuard(V, F, np.zeros(3), up, lo)
    fu, fl = np.flatnonzero(g.lip_faces[0]), np.flatnonzero(g.lip_faces[1])
    wall = np.flatnonzero(~g.lip_faces[0] & ~g.lip_faces[1])
    assert g.lip_pairs({(fu[0], fl[0]), (fl[1], fu[1]), (fu[0], wall[0]), (fu[0], fu[1])}) == 2
    assert g.depth(V) < 1e-9
    d = np.zeros_like(V)
    near = np.flatnonzero(lo & (V[:, 2] > -0.0015) & (np.abs(V[:, 0]) < 0.004))
    d[near, 1] = 0.0003  # the lower lip's top 1.5 mm pushed 0.3 mm behind the upper lip's plane
    d[near, 2] = 0.0005
    assert 0.0002 < g.depth(V + d) < 0.0004

def test_the_seal_guard_reaches_the_target_and_combination_solves(monkeypatch):
    """finalize builds one guard and hands it to every worker solve (targets alone and combinations); an old job
    tuple without one still solves, unguarded."""
    seen = []

    def fake_solve(rest, wf, head, d, weights=(), work_budget=0, seal=None):
        seen.append(seal)
        return d, {"before": {}, "after": {}}

    monkeypatch.setattr(rf, "solve_target", fake_solve)
    V, F, _, _ = crossed_mouth()
    mask = np.ones(len(F), bool)
    rf._check_target(("t", V, F, mask, V * 0, "G1"))
    rf._solve_combo(("c", V, F, mask, V * 0, "G2"))
    rf._check_target(("t", V, F, mask, V * 0))
    assert seen == ["G1", "G2", None]


def test_seal_guard_info_says_why_it_is_off():
    assert rf._seal_guard_info(None, False) == {"on": False}
    assert rf._seal_guard_info(None, True)["why"].startswith("no mouth line")
    V, F, up, lo, _ = _closed_mouth()
    info = rf._seal_guard_info(rf.SealGuard(V, F, np.zeros(3), up, lo), True)
    assert info["on"] and info["interior_faces"] > 0 and min(info["lip_contact_verts"]) > 0

def _globe_and_cap(n_lat: int = 48, n_lon: int = 96, r: float = 0.012):
    """A UV-sphere globe at the origin and a 9 x 9 mm skin grid in the plane 0.5 mm behind its front pole (front -Y):
    the middle of the grid is inside the globe (a socket cap), its corners outside."""
    th = np.linspace(0, np.pi, n_lat)
    ph = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)
    gv = np.array([(np.sin(t) * np.cos(q) * r, np.sin(t) * np.sin(q) * r, np.cos(t) * r) for t in th for q in ph])
    gf = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            a, b2 = i * n_lon + j, i * n_lon + (j + 1) % n_lon
            gf += [(a, a + n_lon, b2), (b2, a + n_lon, b2 + n_lon)]
    xs = np.linspace(-0.0045, 0.0045, 19)
    V = np.array([(x, -(r - 0.0005), z) for z in xs for x in xs])
    F = []
    for i in range(18):
        for j in range(18):
            a = i * 19 + j
            F += [(a, a + 1, a + 20), (a, a + 20, a + 19)]
    return gv, np.array(gf), V, np.array(F)


def _cap_eye(V, F, gv, gf, rings=rf.CAP_RINGS):
    from moppet.aaa2027.v4 import lid_solver as ls

    adj = rf._adjacency(F, len(V))
    lap = (rf.diags(np.asarray(adj.sum(1)).ravel()) - adj).tocsr()
    cap = np.flatnonzero(ls.signed_distance(V, gv, gf) <= 0)
    reg = np.zeros(len(V), bool)
    reg[cap] = True
    for _ in range(rings):
        reg |= np.asarray(adj @ reg.astype(float)).ravel() > 0
    limit = np.maximum(ls.signed_distance(V[cap], gv, gf), -rf.CAP_DEPTH_M) + 1e-9
    return lap, (cap, reg, gv, gf, np.zeros(3), limit)


def test_a_target_that_pushes_the_socket_cap_out_of_the_globe_is_pulled_back_smoothly():
    from moppet.aaa2027.v4 import lid_solver as ls

    gv, gf, V, F = _globe_and_cap()
    lap, eye = _cap_eye(V, F, gv, gf)
    cap, reg = eye[0], eye[1]
    assert 0 < len(cap) < len(V) and not reg.all()
    rho2 = V[:, 0] ** 2 + V[:, 2] ** 2
    d = np.zeros_like(V)
    d[:, 1] = -0.0008 * np.exp(-rho2 / 0.0015 ** 2)  # a bump 0.8 mm forward: the middle ends 0.3 mm outside
    assert (ls.signed_distance(V[cap] + d[cap], gv, gf) > 0).any()
    new, pinned = rf._keep_cap_inside(V, lap, d, [eye])
    assert pinned[0] > 0
    for w in rf.BLEND_WEIGHTS:  # convex globe: inside at full weight is inside at every weight
        assert (ls.signed_distance(V[cap] + w * new[cap], gv, gf) <= 1e-7).all()
    assert np.array_equal(new[~reg], d[~reg])  # nothing moves past the region
    assert rf._roughness(new, F) < 2 * rf._roughness(d, F)  # a harmonic fill, not a clamp step


def test_a_target_that_does_not_push_the_cap_outward_is_left_alone():
    """No stacking: cap vertices shallower than CAP_DEPTH_M at rest are not pushed in by targets that do not move them
    outward (pinning every cap vertex to -CAP_DEPTH_M added up to +100 crossing pairs per combination on seat04 Rex)."""
    gv, gf, V, F = _globe_and_cap()
    lap, eye = _cap_eye(V, F, gv, gf)
    assert (eye[5] > -rf.CAP_DEPTH_M).any()  # some cap vertices start shallower than the depth rule
    d = np.zeros_like(V)
    d[:, 0] = 0.0002  # a small sideways slide that keeps every cap vertex at its depth or deeper
    d[:, 1] = 0.0001
    new, pinned = rf._keep_cap_inside(V, lap, d, [eye])
    assert pinned == [0] and np.array_equal(new, d)
    assert rf._keep_cap_inside(V, lap, np.zeros_like(V), [eye])[1] == [0]


def test_combination_fix_is_kept_when_the_states_it_touches_lose_more_than_they_gain():
    """Vela seat04 full smile: the fix took the combination from 860 new pairs (summed over the weights) to 0
    while mouthSmileRight alone went from 1 pair to 2; the strict rule threw the whole fix away."""
    before = {"combo:mouthSmileLR": 860, "combo:smile_jaw": 12, "solo:mouthSmileLeft": 2, "solo:mouthSmileRight": 1}
    after = {"combo:mouthSmileLR": 0, "combo:smile_jaw": 12, "solo:mouthSmileLeft": 0, "solo:mouthSmileRight": 2}
    assert rf.accept_combo_fix(before, after)
    # no state may get much worse, however large the gain: a shared combination ...
    assert not rf.accept_combo_fix(before, {**after, "combo:smile_jaw": 12 + rf.COMBO_SLACK + 1})
    # ... or a target alone
    assert not rf.accept_combo_fix(before, {**after, "solo:mouthSmileLeft": 2 + rf.COMBO_SLACK + 1})
    # and the fix must gain more than it costs
    assert not rf.accept_combo_fix({"combo:k": 2, "solo:a": 0, "solo:b": 0}, {"combo:k": 0, "solo:a": 1, "solo:b": 1})


def test_lid_seam_moves_both_edges_together_and_nothing_far_away():
    """A smile lifts the lower lid edge and not the upper one; a closed blink would then push the lids into each
    other (codex 175223Z). After LidSeam both edges take one motion per column and far skin is untouched."""
    V, F, _, rim_up, rim_lo = _slit_mouth()
    d = np.zeros_like(V)
    lower = V[:, 2] < 1.56 - 1e-9
    d[lower, 2] = 0.0004 * np.exp(-((1.56 - V[lower, 2]) / 0.004) ** 2)  # the cheek lifts the lower lid
    d[rim_lo, 2] = 0.0004
    dist = np.linalg.norm(V[:, None] - V[np.r_[rim_up, rim_lo]][None], axis=2).min(1)
    op = rf.LidSeam(V, F, V[:, 0], rim_up, rim_lo, dist, np.zeros(len(V), bool))
    assert op.moves(d)
    new = op.apply(d)
    mid = np.abs(V[rim_up, 0]) < 0.015
    assert np.abs(new[rim_up[mid]] - new[rim_lo[mid]]).max() < 1e-9
    assert new[rim_up[mid], 2] == pytest.approx(rf.LID_SEAM_BETA * 0.0004, abs=1e-9)
    assert np.abs(new - d)[dist > rf.LID_SEAM_CORE_M + 0.003].max() < 1e-12
    assert not op.moves(np.zeros_like(d))


def test_sparse_accessor_min_max_match_the_stored_data_exactly():
    """Rows under the tolerance are not stored, so they must not count in min/max: the Khronos validator compares
    min/max with the data exactly (ACCESSOR_MIN_MISMATCH on Rex's carried tearline targets, user report)."""
    g = {"bufferViews": [], "accessors": [], "buffers": [{"byteLength": 0}]}
    buf = bytearray()
    arr = np.zeros((6, 3))
    arr[1] = (-8.4e-19, -3.9e-11, 2e-12)  # below tol: dropped
    arr[3] = (1.25e-5, -2.5e-6, 0.5)
    arr[4] = (0.1, 0.2, -0.3)
    i = rf.append_sparse_vec3_accessor(g, buf, arr, tol=1e-9)
    a = g["accessors"][i]
    sp = a["sparse"]
    idx = np.frombuffer(bytes(buf), np.uint32, sp["count"], g["bufferViews"][sp["indices"]["bufferView"]]["byteOffset"])
    val = np.frombuffer(bytes(buf), np.float32, 3 * sp["count"], g["bufferViews"][sp["values"]["bufferView"]]["byteOffset"])
    stored = np.zeros((6, 3), np.float32)
    stored[idx] = val.reshape(-1, 3)
    assert list(idx) == [3, 4]
    assert a["min"] == [float(x) for x in stored.min(0)] and a["max"] == [float(x) for x in stored.max(0)]


def test_sparse_accessor_with_nothing_above_tolerance_stores_an_exact_zero_row():
    g = {"bufferViews": [], "accessors": [], "buffers": [{"byteLength": 0}]}
    buf = bytearray()
    arr = np.full((4, 3), 3e-12)
    a = g["accessors"][rf.append_sparse_vec3_accessor(g, buf, arr, tol=1e-9)]
    vb = g["bufferViews"][a["sparse"]["values"]["bufferView"]]
    assert a["sparse"]["count"] == 1
    assert np.frombuffer(bytes(buf), np.float32, 3, vb["byteOffset"]).tolist() == [0.0, 0.0, 0.0]
    assert a["min"] == [0.0, 0.0, 0.0] and a["max"] == [0.0, 0.0, 0.0]


def test_combination_correction_goes_to_the_non_lid_target_wherever_it_moves_the_skin():
    # vertex 0: only the blink moves; 1: both move; 2: only the jaw moves; 3: nothing moves
    motion = np.array([[0.004, 0.003, 0.0, 0.0],    # eyeBlinkLeft
                       [0.0, 0.0005, 0.002, 0.0]])  # jawOpen
    share = rf.combo_shares(motion, np.array([True, False]))
    assert np.allclose(share[:, 0], [1, 0])
    assert np.allclose(share[:, 1], [0, 1])
    assert np.allclose(share[:, 2], [0, 1])
    assert np.allclose(share[:, 3], [0.5, 0.5])
    plain = rf.combo_shares(motion, np.array([False, False]))  # no lid pose: by motion
    assert np.allclose(plain[:, 1], [0.003 / 0.0035, 0.0005 / 0.0035])
    assert np.allclose(share.sum(0), 1) and np.allclose(plain.sum(0), 1)


def _toy_combinations(monkeypatch, repair: bool):
    """One vertex, three targets; new pairs = 10 x |x| of a delta at full weight. Combination k (blink + jaw) is
    fixed only by moving the jaw, which breaks j (jaw + smile) until j is re-solved on top of it."""
    from types import SimpleNamespace

    targets = {"eyeBlinkLeft": np.array([[0.5, 0, 0]]), "jawOpen": np.array([[0.5, 0, 0]]),
               "mouthSmileLeft": np.array([[-0.5, 0, 0]])}
    def pairs(d: np.ndarray) -> int:
        return round(10 * abs(float(np.asarray(d)[0, 0])))

    monkeypatch.setattr(rf, "_welded_rest", lambda body, A, b, z: (np.zeros((1, 3)), np.array([0]), np.array([0]),
                                                                   np.zeros((0, 3), int), np.zeros(0, bool)))
    monkeypatch.setattr(rf, "_crossings", lambda v, f, m: {"pairs": []})
    monkeypatch.setattr(rf, "_pool_map", lambda fn, jobs, workers: [fn(j) for j in jobs])
    monkeypatch.setattr(rf, "_count_job", lambda a: (a[0], {"1.0": pairs(a[5])}))
    monkeypatch.setattr(rf, "_solve_combo", lambda a: (a[0], {"before": {"1.0": pairs(a[4])}, "chosen": "toy",
                                                              "after": {"1.0": 0}}, -a[4]))
    monkeypatch.setattr(rf, "combination_sets", lambda names: {"k": {"eyeBlinkLeft": 1, "jawOpen": 1},
                                                               "j": {"jawOpen": 1, "mouthSmileLeft": 1}})
    monkeypatch.setattr(rf, "_target_slot", lambda g, body, n: None)
    monkeypatch.setattr(rf, "COMBO_REPAIR", repair)
    body = SimpleNamespace(targets=targets)
    return rf.resolve_combinations(body, np.eye(3)[None], np.zeros((1, 3)), {}, bytearray(), workers=1)


def test_a_combination_fix_blocked_by_one_combination_is_kept_once_that_one_is_re_solved(monkeypatch):
    out = _toy_combinations(monkeypatch, repair=True)
    assert "k" in out["rejected"]  # alone: blink + jaw 10 -> 0, but jaw + smile 0 -> 10
    assert out["rejected"]["k"]["changed"]["combo:j"] == [0, 10]
    assert out["applied"]["k+j"]["changed"]["combo:k"] == [10, 5]  # the pair: k 10 -> 5, j stays 0
    assert "combo:j" not in out["applied"]["k+j"]["changed"]
    assert "k" not in out["after"] or out["after"]["k"]["1.0"] <= 5


def test_without_the_repair_the_blocked_combination_fix_is_dropped(monkeypatch):
    out = _toy_combinations(monkeypatch, repair=False)
    assert "k" in out["rejected"] and not any(key.startswith("k+") for key in out["applied"])


def test_the_beam_keeps_the_branch_with_fewer_pairs_and_reports_both(monkeypatch):
    out = _toy_combinations(monkeypatch, repair=True)
    assert out["beam"]["repair"] is True
    assert out["beam"]["score"] == {"False": 10, "True": 0}  # without the repair k keeps 10; with it pass 2 ends at 0
    assert out["beam"]["after"]["False"]["k"]["1.0"] == 10


def _toy_veto(monkeypatch, fixed_alone, protect=frozenset()):
    """One vertex, targets a and b (x = 0.5 each) and combination k = a + b with 10 x |x| pairs. Fixing k moves
    both to x = 0, where each alone gets 2 pairs (clean at the start). `fixed_alone` is what re-solving a
    target alone returns (None: no solution)."""
    from types import SimpleNamespace

    def pairs(key: str, d: np.ndarray) -> int:
        x = float(np.asarray(d)[0, 0])
        return round(10 * abs(x)) if key.split(":")[-1].split("|")[0] == "k" else (2 if x < 0.4 else 0)

    monkeypatch.setattr(rf, "_welded_rest", lambda body, A, b, z: (np.zeros((1, 3)), np.array([0]), np.array([0]),
                                                                   np.zeros((0, 3), int), np.zeros(0, bool)))
    monkeypatch.setattr(rf, "_crossings", lambda v, f, m: {"pairs": []})
    monkeypatch.setattr(rf, "_pool_map", lambda fn, jobs, workers: [fn(j) for j in jobs])
    monkeypatch.setattr(rf, "_count_job", lambda a: (a[0], {"1.0": pairs(a[0], a[5])}))
    monkeypatch.setattr(rf, "_solve_combo", lambda a: (a[0], {"before": {"1.0": pairs(a[0], a[4])}, "chosen": "toy",
                                                              "after": {"1.0": 0}}, -a[4]))
    monkeypatch.setattr(rf, "_check_target", lambda a: (a[0], {}, None if fixed_alone is None else np.array([[fixed_alone, 0, 0]])))
    monkeypatch.setattr(rf, "combination_sets", lambda names: {"k": {"a": 1, "b": 1}})
    monkeypatch.setattr(rf, "_target_slot", lambda g, body, n: None)
    body = SimpleNamespace(targets={"a": np.array([[0.5, 0, 0]]), "b": np.array([[0.5, 0, 0]])})
    return rf.resolve_combinations(body, np.eye(3)[None], np.zeros((1, 3)), {}, bytearray(), workers=1, protect=protect)


def test_a_fix_that_dirties_a_clean_target_is_kept_once_that_target_is_re_solved_clean(monkeypatch):
    out = _toy_veto(monkeypatch, fixed_alone=0.45)
    e = out["applied"]["k"]
    assert e["veto_repair"]["dirty"] == {"solo:a": 2, "solo:b": 2}
    assert e["changed"] == {"combo:k": [10, 9]}  # a and b alone end clean; k improves 10 -> 9
    assert out["worst_new"] is None


def test_a_fix_whose_dirtied_target_cannot_be_cleaned_is_vetoed(monkeypatch):
    out = _toy_veto(monkeypatch, fixed_alone=None)
    assert "k" not in out["applied"]
    assert out["rejected"]["k"]["veto_repair"]["unsolved"] == ["solo:a", "solo:b"]
    assert out["after"]["k"]["1.0"] == 10  # unchanged: the start stays eligible


def test_a_target_owned_by_an_earlier_step_is_never_re_solved_alone(monkeypatch):
    calls = []
    out = _toy_veto(monkeypatch, fixed_alone=0.45, protect={"b"})
    monkeypatch.setattr(rf, "_check_target", lambda a: calls.append(a[0]))
    assert out["rejected"]["k"]["veto_repair"]["protected"] == ["b"]
    assert not calls and "k" not in out["applied"]


def test_finalize_glb_passes_the_worker_cap_to_both_pools(tmp_path, monkeypatch):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    F = np.array([[0, 1, 2], [1, 3, 2]])
    src = tmp_path / "a.glb"
    _write_min_glb(src, V, F, np.zeros_like(V))
    seen = []

    def record(name):
        def fake(*a, **kw):
            seen.append((name, kw.get("workers")))
            return {}
        return fake

    monkeypatch.setattr(rf, "resolve_target_crossings", record("targets"))
    monkeypatch.setattr(rf, "resolve_combinations", record("combinations"))
    rf.finalize_glb(src, tmp_path / "b.glb", contacts=False, lids=False, seal=False, lid_seam=False, workers=3)
    rf.finalize_glb(src, tmp_path / "c.glb", contacts=False, lids=False, seal=False, lid_seam=False)
    assert seen == [("targets", 3), ("combinations", 3), ("targets", None), ("combinations", None)]


class _ToyGuard:
    """A SealGuard stand-in on the one-vertex toys: the state is the vertex's x; a candidate "opens the mouth" when
    its x at full weight drops below `below` from an input at or above it."""

    def __init__(self, below: float = float("-inf")):
        self.below = below
        self.checked: list[float] = []
        self.ctr, self.faces, self.interior, self.lips = np.zeros(3), np.zeros(0, int), np.zeros(0, bool), None

    def state(self, v):
        return float(np.asarray(v)[0, 0])

    def check(self, rest, dd, d, weights, base=None):
        w = max(weights)
        base = base if base is not None else {x: self.state(rest + x * d) for x in weights}
        x_in, x_c = base[w], self.state(rest + w * dd)
        self.checked.append(x_c)
        opened = x_in >= self.below > x_c
        return {"new_px": int(opened), "bins": 0, "peak_m": 0.0, "refused": ["pixels"] if opened else None}, base


class _RecordJobs:
    """monkeypatch stand-in for the toys: records every job tuple handed to the worker solves."""

    def __init__(self, mp):
        self.mp, self.jobs = mp, []

    def setattr(self, obj, name, fn):
        if name in ("_solve_combo", "_check_target"):
            inner = fn

            def fn(args, inner=inner, name=name):
                self.jobs.append((name, args[0], len(args), args[-1]))
                return inner(args)
        return self.mp.setattr(obj, name, fn)


@pytest.mark.parametrize("toy", ["clean_up", "repair"])
def test_every_worker_solve_in_the_combination_step_carries_the_guard(monkeypatch, toy):
    """Codex sealroutes35: the clean-up re-solve of a target alone and the pair repair used to queue 5-tuples, so
    their candidates were solved with no guard while the report said it was on."""
    guard = _ToyGuard()
    monkeypatch.setattr(rf, "_seal_guard_for", lambda *a: guard)
    rec = _RecordJobs(monkeypatch)
    out = _toy_veto(rec, fixed_alone=0.45) if toy == "clean_up" else _toy_combinations(rec, repair=True)
    kinds = {n for n, *_ in rec.jobs}
    assert ("_check_target" in kinds) if toy == "clean_up" else any("|" in key for _, key, *_ in rec.jobs)
    assert all(arity == 6 and g is guard for _, _, arity, g in rec.jobs), rec.jobs
    assert out["seal_guard"]["on"]


def test_a_distributed_fix_that_opens_a_clean_bystander_is_refused(monkeypatch):
    """_toy_veto's fix of k = a + b is kept once a and b alone are re-solved to x = 0.45. Each target alone is a
    state the guard watches: if 0.45 opens the mouth (below 0.47, from 0.5) the whole fix goes, D is restored,
    and the refusal names the states and why."""
    guard = _ToyGuard(below=0.47)
    monkeypatch.setattr(rf, "_seal_guard_for", lambda *a: guard)
    out = _toy_veto(monkeypatch, fixed_alone=0.45)
    assert "k" not in out["applied"]
    seal = out["rejected"]["k"]["seal"]
    assert set(seal) == {"solo:a", "solo:b"} and seal["solo:a"]["refused"] == ["pixels"]
    assert "combo:k" not in seal  # k itself only closes (1.0 -> 0.9), which the guard allows
    assert out["after"]["k"]["1.0"] == 10  # restored: the start stays the result


def test_the_same_distributed_fix_is_kept_when_nothing_opens(monkeypatch):
    guard = _ToyGuard(below=0.4)  # 0.45 stays above it
    monkeypatch.setattr(rf, "_seal_guard_for", lambda *a: guard)
    out = _toy_veto(monkeypatch, fixed_alone=0.45)
    assert out["applied"]["k"]["changed"] == {"combo:k": [10, 9]} and "seal" not in out["applied"]["k"]
    assert guard.checked  # the bystanders were checked, not skipped


@pytest.mark.parametrize("bad", [0, -1])
def test_a_non_positive_worker_cap_is_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        rf._pool_map(lambda j: j, [1, 2], bad)
    with pytest.raises(ValueError):
        rf.finalize_glb(tmp_path / "missing.glb", workers=bad)  # before any file is read

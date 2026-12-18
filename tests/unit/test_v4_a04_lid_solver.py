"""Plan V4 A04: lid solver invariants on golden NI v2 (prototype; blink canthal corners still open)."""

from __future__ import annotations

import numpy as np
import pytest

from moppet.aaa2027.v4 import geom_metrics as gm
from moppet.aaa2027.v4 import lid_solver as ls
from moppet.aaa2027.v4.criteria import ROOT

LOD0 = ROOT / "quality/aaa2027/golden-assets/rex_thorbo_ni_v2/runtime/hero_lod0.glb"
pytestmark = pytest.mark.skipif(not LOD0.is_file(), reason="golden NI v2 not present")


@pytest.fixture(scope="module")
def scene():
    from moppet.aaa2027.v4.glb_scene import load_scene

    sc = load_scene(str(LOD0))
    w = sc.world_matrices()
    body = next(p for p in sc.prims if "body" in p.mesh_name)
    rest = sc.posed(body, {}, _world=w)
    eyes = {}
    for side in ("left", "right"):
        cor = next(p for p in sc.prims if p.mesh_name.endswith(f"eye_cornea_{side}"))
        g = sc.posed(cor, {}, _world=w)
        eyes[side] = (g, cor.faces, ls.find_eye_lids(rest, body.faces, g, cor.faces, side))
    return rest, body.faces, eyes


def _solved(rest, faces, g, gf, lids, pose, **kw):
    w = ls.lid_region_weight(rest, lids)[:, None]
    return rest + w * ls.solve_pose(rest, lids, g, gf, ls.POSES[pose], **kw)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("pose", ["eyeBlink", "eyeSquint", "eyeLookDown", "eyeLookUp", "eyeWide"])
def test_socket_cap_stays_inside_globe(scene, side, pose):
    rest, faces, eyes = scene
    g, gf, lids = eyes[side]
    v = _solved(rest, faces, g, gf, lids, pose)
    cap = lids.region[lids.inside]
    assert len(cap) > 100
    assert ls.signed_distance(v[cap], g, gf).max() < 0.0


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("pose", ["eyeSquint", "eyeLookDown", "eyeLookUp", "eyeWide"])
def test_non_blink_poses_add_no_crossings(scene, side, pose):
    rest, faces, eyes = scene
    g, gf, lids = eyes[side]
    v = _solved(rest, faces, g, gf, lids, pose)
    near = np.linalg.norm(rest[faces].mean(1) - g.mean(0), axis=1) < 0.03
    base = gm.pair_set(gm.strict_crossings(rest, faces, near)["pairs"])
    assert not (gm.pair_set(gm.strict_crossings(v, faces, near)["pairs"]) - base)


def test_lids_find_front_edges_in_front_of_ring(scene):
    rest, _, eyes = scene
    for _, _, lids in eyes.values():
        assert len(lids.front_upper) >= 10 and len(lids.front_lower) >= 10
        fr = lids.frame
        assert np.median(fr.to_cyl(rest[lids.front_upper])[2]) > np.median(fr.to_cyl(rest[lids.upper])[2])


@pytest.mark.parametrize("side", ["left", "right"])
def test_finalize_blink_closes_both_eyes(scene, side):
    """The runtime_finalize blink settings (corner travel + edge zip) meet the A04 closure gate on the
    visible lid edges of the golden NI v2 head (whose medial canthus is a steep wall)."""
    from moppet.aaa2027.v4.runtime_finalize import LID_SOLVE_KW

    rest, faces, eyes = scene
    g, gf, lids = eyes[side]
    v = _solved(rest, faces, g, gf, lids, "eyeBlink", **LID_SOLVE_KW["eyeBlink"])
    m = gm.lid_front_edges(rest, faces, g, gf)
    assert gm.lid_closure_gap(v, m)["max_mm"] <= 0.5
    cap = lids.region[lids.inside]
    assert ls.signed_distance(v[cap], g, gf).max() < 0.0

"""Plan V4 A00: the audited NI v2 asset must keep failing the P0 checks it was rejected for.

The golden asset is a frozen negative fixture. If these start passing on NI v2 the predicates have
been weakened, not the asset fixed. Skipped where the golden assets are not present.
"""

from __future__ import annotations

import numpy as np
import pytest

from moppet.aaa2027.v4 import geom_metrics as gm
from moppet.aaa2027.v4.criteria import ROOT
from moppet.aaa2027.v4.glb_scene import load_scene

NI = ROOT / "quality/aaa2027/golden-assets/rex_thorbo_ni_v2/runtime"
pytestmark = pytest.mark.skipif(not (NI / "hero_lod0.glb").is_file(), reason="golden NI v2 asset not present")


@pytest.fixture(scope="module")
def scene():
    return load_scene(NI / "hero_lod0.glb")


def test_cb15_lods_lose_controls_fibers_and_mouth():
    lods = []
    for k in range(5):
        s = load_scene(NI / f"hero_lod{k}.glb")
        lods.append({"lod": k, "meshes": {p.mesh_name: {"targets": list(p.targets), "extras": p.extras} for p in s.prims}})
    r = gm.lod_continuity(lods)
    assert not r["facial_controls_retained"]
    assert not r["facial_fiber_continuity"]
    assert not r["oral_present"]
    assert r["rows"][0]["arkit_missing"] == 0  # LOD0 itself carries the full 52


def test_cb16_morph_textures_exceed_256_mib(scene):
    total = 0
    for p in scene.prims:
        attrs = set().union(*map(set, p.target_attrs)) if p.target_attrs else set()
        total += gm.morph_texture_bytes(len(p.positions), len(p.target_attrs), "POSITION" in attrs,
                                        "NORMAL" in attrs, "COLOR_0" in attrs)
    assert total / 2**20 > 256.0


def test_cb11_oral_assembly_is_one_unlabelled_nonrigid_component(scene):
    m = next(p for p in scene.prims if "mouth" in p.mesh_name)
    r = gm.oral_rigidity(m.positions, m.faces, {k: m.targets[k] for k in ("jawOpen", "viseme_aa")})
    assert r["n_components"] == 1
    assert r["components"][0]["worst_nonrigid_rms_mm"] > 0.05


def test_cb07_blink_exposes_socket_cap_and_adds_lid_crossings(scene):
    W = scene.world_matrices()
    body = next(p for p in scene.prims if "body" in p.mesh_name)
    cor = next(p for p in scene.prims if "cornea_left" in p.mesh_name)
    G = scene.posed(cor, {}, _world=W)
    v0 = scene.posed(body, {}, _world=W)
    m = gm.eye_aperture_margin(v0, body.faces, G, cor.faces)
    assert m["found"] and len(m["inside_rest"]) > 100  # hidden socket cap inside the globe
    v1 = scene.posed(body, {"eyeBlinkLeft": 1.0}, _world=W)
    sd = gm.closed_mesh_signed_distance(v1[m["inside_rest"]], G, cor.faces)
    assert (sd > 0).sum() > 100  # blink pushes the cap out in front of the globe (the "smooth patch")
    assert gm.lid_closure_gap(v1, m)["max_mm"] > 0.5  # the real margins never meet
    near = np.linalg.norm(v0[body.faces].mean(1) - G.mean(0), axis=1) < 0.025
    rest = gm.pair_set(gm.strict_crossings(v0, body.faces, near)["pairs"])
    blink = gm.pair_set(gm.strict_crossings(v1, body.faces, near)["pairs"])
    assert len(blink - rest) > 0

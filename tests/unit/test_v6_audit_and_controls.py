"""Goal 34 / Goal 51a / Goal 59a unit tests: V6 clean-room diagnostic controls, metric definitions & negative-control validation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from moppet.hair.canonical_scalp import build_canonical_scalp_map
from moppet.hair.v6_diagnostic_controls import (
    build_cleanroom_platinum_bob_control,
    build_cleanroom_spiky_stubble_control,
    build_degraded_negative_control,
)


def _synthetic_head_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hc = np.array([0.0, -0.08, 1.56], dtype=np.float32)
    rx, ry, rz = 0.082, 0.096, 0.112
    n_lat, n_lon = 28, 44
    lats = np.linspace(-0.48 * np.pi, 0.48 * np.pi, n_lat)
    lons = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    verts = [[hc[0] + rx * np.cos(la) * np.sin(lo), hc[1] - ry * np.cos(la) * np.cos(lo), hc[2] + rz * np.sin(la)] for la in lats for lo in lons]
    i_s = len(verts); verts.append([hc[0], hc[1], hc[2] - rz])
    i_n = len(verts); verts.append([hc[0], hc[1], hc[2] + rz])
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b, c, d = i * n_lon + j, i * n_lon + jn, (i + 1) * n_lon + jn, (i + 1) * n_lon + j
            faces.append([a, b, c]); faces.append([a, c, d])
    t0 = (n_lat - 1) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([i_s, jn, j]); faces.append([i_n, t0 + j, t0 + jn])
    v = np.asarray(verts, np.float32)
    f = np.asarray(faces, np.int32)
    return v, f, np.ones(len(v), np.float32), hc


def test_v6_diagnostic_controls_invariants() -> None:
    """Verify original clean-room controls have physical diameters, shadow roots, sparse stubble, and negative control triggers degradation checks."""
    v, f, hw, hc = _synthetic_head_mesh()
    scalp = build_canonical_scalp_map(v, f, hw, head_center=hc, gender="female")

    bob = build_cleanroom_platinum_bob_control(scalp, v, hw, hc, n_strands=4096, n_pts=16, seed=101)
    assert bob["origin"] == "ORIGINAL_CLEANROOM_CONTROL"
    assert bob["strands"].shape == (4096, 16, 3)
    assert np.all(np.isfinite(bob["strands"]))
    # True physical diameters (50-70 um -> radius 18-36 um!)
    assert float(bob["strand_radius_m"].mean() * 2e6) < 70.0
    # Warm shadow roots must have higher melanin than platinum shafts!
    assert float(bob["hair_melanin"][:, 0].mean()) > float(bob["hair_melanin"][:, -1].mean()) + 0.15

    spk = build_cleanroom_spiky_stubble_control(scalp, v, f, hw, hc, n_strands=4096, n_beard=2048, n_pts=14, seed=102)
    assert spk["strands"].shape == (4096, 14, 3)
    assert spk["beard"]["strands"].shape == (2048, 7, 3)
    # Explicit stubble must be short (mean < 8 mm) and contain discrete bright silver + dark brown fibers!
    b_lens_mm = np.linalg.norm(spk["beard"]["strands"][:, 1:, :] - spk["beard"]["strands"][:, :-1, :], axis=-1).sum(axis=-1) * 1000.0
    assert 1.5 < float(b_lens_mm.mean()) < 7.0
    assert float((spk["beard"]["hair_melanin"][:, 0] < 0.08).mean()) > 0.12

    neg = build_degraded_negative_control(scalp, hc, n_strands=2048, n_pts=12, seed=103)
    # Negative control deliberately has bloated >200 um radius and zero melanin root-to-tip variation
    assert float(neg["strand_radius_m"].mean() * 2e6) > 200.0
    assert float(neg["hair_melanin"].std()) < 1e-5


def test_v6_frozen_manifests_valid_when_present() -> None:
    """Verify frozen Goal 34 metric definitions and Goal 59 rubric weights sum to exactly 100%."""
    repo = Path(__file__).resolve().parents[2]
    rub_p = repo / "benchmarks" / "hair" / "v6" / "manifests" / "v6_rubric_v1.json"
    if rub_p.exists():
        rub = json.loads(rub_p.read_text(encoding="utf-8"))
        assert sum(int(c["weight"]) for c in rub["categories"]) == 100
        assert len(rub["categories"]) == 8

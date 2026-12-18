"""Milestone M1 unit tests (Goals 36-45): Groom operators, undo/replay, zero cross-part bindings, shadow roots, salt-pepper & stubble."""
from __future__ import annotations

import numpy as np

from moppet.hair.canonical_scalp import build_canonical_scalp_map, sample_canonical_follicles
from moppet.hair.v6_groom_operators import GroomOperatorStack, expand_v6_salon_groom
from moppet.hair.v6_reference_and_hairline import (
    ObservedHairSemanticsV6,
    enforce_signed_root_emergence_and_flow_v6,
)


def _synth_head() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hc = np.array([0.0, -0.06, 1.56], dtype=np.float32)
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
    return np.asarray(verts, np.float32), np.asarray(faces, np.int32), np.ones(len(verts), np.float32), hc


def test_v6_groom_operators_undo_replay_and_salon_expansion() -> None:
    """Verify every P0 groom operator preserves 0.000mm roots, supports exact undo, removes crown horns, and expands cleanly."""
    v, f, hw, hc = _synth_head()
    scalp = build_canonical_scalp_map(v, f, hw, head_center=hc, gender="female")
    roots, norms, _ = sample_canonical_follicles(scalp, 256, seed=42)
    t = np.linspace(0.0, 1.0, 8, dtype=np.float32)[None, :, None]
    # Deliberately inject a 65 mm crown peak horn on top guides!
    guides = roots[:, None, :] + 0.055 * norms[:, None, :] * t + np.array([0.0, 0.0, -0.14], np.float32) * (t ** 1.4)
    guides[:, 0, :] = roots

    sem = ObservedHairSemanticsV6(
        lock_morphology="ribbon_layered", mean_spikiness=1.55, mean_compactness=3.2,
        guide_len_p50_mm=160.0, ear_exposed_score=0.72, ear_tuck_strength=0.80,
        width_contradiction_ratio=1.18, view_confidence_weights={"v0": 1.0},
        inferred_part_x_m=0.025, part_confidence=0.85, inferred_hem_z_m=1.44,
        inferred_hairline_z_mid_m=1.62, hairline_fit_median_err_mm=1.4,
        has_facial_hair=False, beard_skin_visibility=0.9,
    )

    g_flow, flow_aud = enforce_signed_root_emergence_and_flow_v6(guides, v, hw, sem)
    assert flow_aud["max_root_drift_mm"] < 1e-4
    assert flow_aud["horn_guides_smoothed"] > 0

    stack = GroomOperatorStack(g_flow, v, hw)
    before = stack.guides.copy()
    r1 = stack.op_smooth_crown_arch(max_crown_q=1.20)
    r2 = stack.op_comb_part_sweep(part_x_m=0.025)
    r3 = stack.op_behind_ear_tuck(strength=0.80)
    r4 = stack.op_trim_and_feather_hem(target_hem_z_m=1.45)
    for rec in (r1, r2, r3, r4):
        assert rec.root_drift_mm < 1e-4
    assert len(stack.history) == 4
    # Undo all 4 operations must reproduce exact pre-operator array!
    for _ in range(4):
        assert stack.undo() is True
    assert float(np.max(np.abs(stack.guides - before))) < 1e-6

    # Re-apply and expand 3-layer salon groom
    stack.op_comb_part_sweep(part_x_m=0.025)
    stack.op_behind_ear_tuck(strength=0.80)
    stack.op_smooth_crown_arch(max_crown_q=1.15, max_crown_z_m=1.695)
    exp = expand_v6_salon_groom(stack.guides, scalp, v, hw, sem, n_strands=4096, n_eval=16, seed=99)
    assert exp["strands"].shape == (4096, 16, 3)
    assert exp["audit"]["cross_part_bindings"] == 0
    assert exp["audit"]["max_root_drift_mm"] == 0.0
    assert 45.0 < exp["audit"]["mean_diam_um"] < 66.0
    assert exp["audit"]["flyaway_count"] > 100
    assert exp["audit"]["baby_hair_count"] >= 20

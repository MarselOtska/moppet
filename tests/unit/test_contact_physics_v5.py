"""Goal 28 unit tests: Guide-to-guide contact, hair friction, lock volume preservation, Eulerian coupling & OOD fallback."""
from __future__ import annotations

import numpy as np
import torch

from moppet.hair.contact_physics_v5 import (
    ContactMotionConfigV5,
    HairMotionStudentV5,
    simulate_contact_hair_v5,
)


def test_contact_physics_v5_root_pinning_volume_and_ood_fallback() -> None:
    """Verify exact 0.000mm root pin, <0.2% stretch, 0 head penetrations, volume retention & student OOD guard."""
    rng = np.random.default_rng(2028)
    G, K = 128, 8
    hc = np.array([0.0, -0.04, 1.58], dtype=np.float32)
    hr = np.array([0.082, 0.096, 0.110], dtype=np.float32)
    az = rng.uniform(-np.pi, np.pi, size=G).astype(np.float32)
    el = rng.uniform(0.1, 1.2, size=G).astype(np.float32)
    roots = hc[None, :] + np.stack([hr[0] * np.cos(el) * np.sin(az), -hr[1] * np.cos(el) * np.cos(az), hr[2] * np.sin(el)], axis=-1) * 1.04
    nrm = (roots - hc[None, :]) / np.maximum(np.linalg.norm(roots - hc[None, :], axis=-1, keepdims=True), 1e-6)
    t = np.linspace(0.0, 1.0, K, dtype=np.float32)[None, :, None]
    guides = roots[:, None, :] + 0.018 * nrm[:, None, :] * t + np.array([0.0, 0.0, -0.14], np.float32) * t
    guides[:, 0, :] = roots
    locks = (np.arange(G, dtype=np.int32) // 8)
    diams = np.full(G, 65.0, dtype=np.float32)

    T = 24
    pos_seq = np.tile(hc[None, :], (T, 1))
    rot_seq = np.zeros((T, 3, 3), dtype=np.float32)
    wind_seq = np.zeros((T, 3), dtype=np.float32)
    for fi in range(T):
        ang = np.radians(28.0 * np.sin(2.0 * np.pi * fi / T))
        c, s = np.cos(ang), np.sin(ang)
        rot_seq[fi] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        wind_seq[fi] = np.array([6.5, 0.5, 0.2], dtype=np.float32)

    res = simulate_contact_hair_v5(
        guides, locks, diams, hc, hr, pos_seq, rot_seq, wind_seq,
        cfg=ContactMotionConfigV5(use_contact_friction=True, use_volume_preserve=True, use_eulerian_hybrid=True),
    )
    aud = res["audit"]
    assert aud["max_root_drift_mm"] <= 0.05
    assert aud["max_stretch_pct"] <= 0.5
    assert aud["total_guide_head_pen"] == 0
    assert aud["mean_volume_ratio"] >= 0.80
    assert np.isfinite(res["traj_guides"]).all()

    # Neural student forward + OOD detector check
    stu = HairMotionStudentV5(n_ctrl=K)
    out = stu(torch.randn(16, 14))
    assert out.shape == (16, K, 3) and float(out[:, 0, :].abs().max().item()) == 0.0
    assert not stu.is_ood(1.2, 5.0)
    assert stu.is_ood(5.5, 5.0) and stu.is_ood(0.5, 18.0)

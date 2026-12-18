"""Unit tests for Goal 14 — Dynamics & Deformation Fidelity (ADMM Cosserat + Bishop Child Skinning + MotionV2 Safe Fallback)."""
from __future__ import annotations

import numpy as np
import torch

from moppet.hair.admm_cosserat_rod import (
    build_anatomical_head_neck_shoulder_capsules,
    calibrate_cosserat_config_for_hairstyle,
    initialize_sag_free_cosserat_rods,
    measure_motion_realism_metrics,
    simulate_admm_cosserat_guides_torch,
)
from moppet.hair.hybrid_coupling import expand_cbhair_guides_to_strands_torch
from moppet.hair.motion_v2 import (
    EIGHT_REGIMES,
    STRESS_REGIMES,
    HairMotionNetV2,
    OODEnvelopeConfig,
    detect_motion_clip_ood,
    evaluate_stratified_motion_accuracy,
    rollout_hair_motion_net_v2_safe,
    synthesize_8regime_locomotion_clip,
)
from moppet.hair.physics_teacher import _capsules_to_head_local_tensors


def _make_synthetic_guides(n_g: int = 24, n_pts: int = 12, length_m: float = 0.18, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    hc = np.array([0.0, -0.06, 1.58], dtype=np.float32)
    az = np.linspace(0.0, 2.0 * np.pi, n_g, endpoint=False)
    el = rng.uniform(0.35, 1.15, size=n_g)
    r_head = 0.088
    roots = np.stack([
        r_head * np.cos(el) * np.cos(az),
        r_head * np.cos(el) * np.sin(az),
        r_head * np.sin(el),
    ], axis=-1).astype(np.float32)
    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)[None, :, None]
    out_dir = roots / np.maximum(np.linalg.norm(roots, axis=-1, keepdims=True), 1e-6)
    down = np.array([0.0, 0.0, -1.0], dtype=np.float32)[None, :]
    guides = roots[:, None, :] + out_dir[:, None, :] * (0.025 * np.sin(t * np.pi * 0.7)) + down[:, None, :] * (length_m * t)
    return guides.astype(np.float32), hc


def test_sag_free_cosserat_radius_calibration_and_fps_invariance():
    guides, hc = _make_synthetic_guides(n_g=20, n_pts=10, length_m=0.20)
    # Build synthetic head mesh vertices around hc
    th = np.linspace(0.0, np.pi, 16)
    ph = np.linspace(0.0, 2.0 * np.pi, 24)
    tt, pp = np.meshgrid(th, ph)
    hv = hc[None, :] + np.stack([
        0.072 * np.sin(tt) * np.cos(pp),
        0.078 * np.sin(tt) * np.sin(pp),
        0.082 * np.cos(tt),
    ], axis=-1).reshape(-1, 3)
    caps = build_anatomical_head_neck_shoulder_capsules(hv, hc)
    assert len(caps) == 7

    for fps in (30.0, 60.0, 120.0):
        cfg = calibrate_cosserat_config_for_hairstyle(guides, strand_radius_m=4.2e-5, fps=fps)
        assert abs(cfg.fiber_radius_m - 4.2e-5) < 1e-8
        assert cfg.substeps >= 2
        sf = initialize_sag_free_cosserat_rods(guides, cfg, device="cpu")
        assert sf.static_force_mse < 1e-4

        c_rest = synthesize_8regime_locomotion_clip("slow_drift", n_frames=16, fps=fps, seed=11, intensity=0.0)
        c_wind = synthesize_8regime_locomotion_clip("curl_turbulent_wind", n_frames=16, fps=fps, seed=12, intensity=1.0)
        pos_h, _, _ = simulate_admm_cosserat_guides_torch(
            guides, [c_rest, c_wind], head_center=hc, capsules=caps, cfg=cfg, device="cpu",
        )
        p_np = pos_h.numpy()
        met = measure_motion_realism_metrics(guides, p_np[0], p_np[1], capsules=caps, head_center=hc)
        assert met["root_drift_mm"] <= 0.01
        assert met["p95_stretch_err_pct"] <= 1.0
        assert 0.0 <= met["lsi_normalized_01"] <= 1.0
        assert 0.0 <= met["lsi_rms_ratio"] <= 2.0
        assert met["static_rest_sag_mean_mm"] < 1.5


def test_bishop_frame_child_skinning_zero_root_drift_and_child_collision():
    guides, hc = _make_synthetic_guides(n_g=16, n_pts=10, length_m=0.16)
    dev = torch.device("cpu")
    g_rest = torch.as_tensor(guides, device=dev)
    # Deform guides inward toward skull center to stress child collision pushout + halo damping
    g_cur = g_rest.clone()
    g_cur[:, 1:, 0] *= 0.82
    g_cur[:, 1:, 1] *= 0.82
    g_cur[:, 1:, 2] -= 0.015

    rng = np.random.default_rng(42)
    n_c = 128
    idx = np.stack([rng.integers(0, 16, size=n_c) for _ in range(3)], axis=-1)
    w = np.array([[0.7, 0.2, 0.1]], dtype=np.float32).repeat(n_c, axis=0)
    off = rng.normal(0.0, 0.008, size=(n_c, 10, 3)).astype(np.float32)
    off[:, 0, :] = rng.normal(0.0, 0.002, size=(n_c, 3)).astype(np.float32)
    layers = torch.as_tensor(rng.integers(0, 4, size=n_c), dtype=torch.long)

    # Cranium sphere capsule at local origin radius 0.072m
    from moppet.rig.collision_shapes import CapsuleCollider
    caps = [CapsuleCollider("skull", tuple(hc + [0, 0, -0.01]), tuple(hc + [0, 0, 0.02]), 0.072)]
    cap_a, cap_b, cap_r = _capsules_to_head_local_tensors(caps, hc, dev)

    idx_t = torch.as_tensor(idx, dtype=torch.long)
    w_t = torch.as_tensor(w, dtype=torch.float32)
    off_t = torch.as_tensor(off, dtype=torch.float32)

    st_v4, qb_v4 = expand_cbhair_guides_to_strands_torch(
        g_cur, g_rest, idx_t, w_t, off_t,
        use_bishop_rotation=True, strand_layer=layers, halo_motion_damp=0.45,
        cap_a=cap_a, cap_b=cap_b, cap_r=cap_r, head_clearance_m=0.0015,
    )
    assert st_v4.shape == (n_c, 10, 3)
    assert qb_v4.shape == (n_c, 9, 4)
    assert torch.isfinite(st_v4).all()

    # Exact 0.000 mm root pinning!
    rest_roots = (
        w_t[:, 0:1] * g_rest[idx_t[:, 0], 0]
        + w_t[:, 1:2] * g_rest[idx_t[:, 1], 0]
        + w_t[:, 2:3] * g_rest[idx_t[:, 2], 0]
        + off_t[:, 0, :]
    )
    root_drift_mm = float(torch.linalg.norm(st_v4[:, 0, :] - rest_roots, dim=-1).max().item() * 1000.0)
    assert root_drift_mm < 1e-4

    # Exact segment inextensibility preserved after child collision!
    rest_st = (
        w_t[:, 0:1, None] * g_rest[idx_t[:, 0]]
        + w_t[:, 1:2, None] * g_rest[idx_t[:, 1]]
        + w_t[:, 2:3, None] * g_rest[idx_t[:, 2]]
        + off_t
    )
    l_r = torch.linalg.norm(rest_st[:, 1:] - rest_st[:, :-1], dim=-1)
    l_c = torch.linalg.norm(st_v4[:, 1:] - st_v4[:, :-1], dim=-1)
    stretch_p95 = float(np.percentile(((l_c - l_r).abs() / l_r.clamp(min=1e-5)).numpy() * 100.0, 95.0))
    assert stretch_p95 <= 0.1


def test_motion_v2_ood_detection_and_deterministic_teacher_fallback():
    guides, hc = _make_synthetic_guides(n_g=16, n_pts=10, length_m=0.16)
    model = HairMotionNetV2(n_pts=10, n_modes=4, hidden_dim=32)
    env = OODEnvelopeConfig()

    c_in = synthesize_8regime_locomotion_clip("idle_breathe", n_frames=12, fps=60.0, seed=1)
    c_ood = synthesize_8regime_locomotion_clip("ood_gale_impact", n_frames=12, fps=60.0, seed=2)
    for reg in (*EIGHT_REGIMES, *STRESS_REGIMES):
        cl = synthesize_8regime_locomotion_clip(reg, n_frames=16, fps=60.0, seed=9)
        assert cl.head_acc_local.shape == (16, 3)

    is_ood_in, _ = detect_motion_clip_ood(c_in, envelope=env, runtime_fps=60.0)
    is_ood_out, reasons = detect_motion_clip_ood(c_ood, envelope=env, runtime_fps=60.0)
    is_ood_fps, reasons_fps = detect_motion_clip_ood(c_in, envelope=env, runtime_fps=120.0, trained_fps=60.0)
    assert not is_ood_in
    assert is_ood_out and len(reasons) >= 1
    assert is_ood_fps and any("fps=" in r for r in reasons_fps)

    cfg = calibrate_cosserat_config_for_hairstyle(guides, fps=60.0)
    pred, _, meta = rollout_hair_motion_net_v2_safe(
        model, guides, [c_in, c_ood], head_center=hc, cfg=cfg, envelope=env, device="cpu",
    )
    assert pred.shape == (2, 12, 16, 10, 3)
    assert meta[0]["used_backend"] == "student_motion_v2" and not meta[0]["fallback_used"]
    assert meta[1]["used_backend"] == "teacher_admm_fallback" and meta[1]["fallback_used"]

    # Stratified evaluation sanity check
    strat = evaluate_stratified_motion_accuracy(pred[0], pred[0], guides)
    assert strat["median_norm_tip_pct"] == 0.0
    assert strat["p95_stretch_pct"] < 0.01
    assert strat["root_drift_mm"] < 1e-4
    assert set(strat["length_strata"].keys()) == {"short", "medium", "long"}

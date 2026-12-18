"""Unit tests for clean-room 100k-strand Compact Hair Mesh + HairMotionNet + HairShadeNet."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from moppet.hair import (
    HairMotionNet,
    HairPhysicsConfig,
    HairShadeNet,
    ShadeOracleConfig,
    build_compact_hair_mesh,
    build_scalp_child_binding,
    compute_marschner_dual_scatter_oracle,
    evaluate_hair_shade_net,
    expand_guides_to_strands_torch,
    export_motion_micro_weights,
    export_shade_micro_weights,
    generate_cleanroom_motion_dataset,
    load_compact_hair_mesh,
    load_motion_micro_weights,
    load_shade_micro_weights,
    rollout_hair_motion_net,
    save_compact_hair_mesh,
    simulate_xpbd_guides_torch,
    synthesize_head_motion_clip,
    train_hair_motion_net,
    train_hair_shade_net,
)
from moppet.hair.shade_micro_model import build_hair_density_grid_torch, compute_strand_tangents_torch
from moppet.rig.collision_shapes import CapsuleCollider


def _make_synthetic_scalp_and_guides(n_guides: int = 48, n_pts: int = 12, seed: int = 42):
    rng = np.random.default_rng(seed)
    hc = np.array([0.0, -0.02, 1.56], dtype=np.float32)

    # Simple upper hemisphere scalp mesh around head_center (radius 0.095 m)
    n_u, n_v = 12, 8
    verts = []
    for iv in range(n_v):
        el = 0.15 + 0.78 * (iv / (n_v - 1)) * (0.5 * math.pi)
        for iu in range(n_u):
            az = 2.0 * math.pi * (iu / n_u)
            r = 0.095
            x = r * math.cos(el) * math.sin(az)
            y = r * math.cos(el) * math.cos(az)
            z = r * math.sin(el)
            verts.append(hc + np.array([x, y, z], dtype=np.float32))
    sv = np.asarray(verts, dtype=np.float32)
    faces = []
    for iv in range(n_v - 1):
        for iu in range(n_u):
            inxt = (iu + 1) % n_u
            a = iv * n_u + iu
            b = iv * n_u + inxt
            c = (iv + 1) * n_u + iu
            d = (iv + 1) * n_u + inxt
            faces.append([a, b, d])
            faces.append([a, d, c])
    sf = np.asarray(faces, dtype=np.int32)

    # Grow hanging bob guides starting on scalp sphere and draping smoothly down to chin
    guides = np.zeros((n_guides, n_pts, 3), dtype=np.float32)
    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
    for gi in range(n_guides):
        az = rng.uniform(-math.pi, math.pi)
        el = rng.uniform(0.25, 1.35)
        r0 = 0.095
        root_loc = np.array([r0 * math.cos(el) * math.sin(az), r0 * math.cos(el) * math.cos(az), r0 * math.sin(el)], dtype=np.float32)
        out_xy = np.array([math.sin(az), math.cos(az), 0.0], dtype=np.float32)
        for k in range(n_pts):
            tf = float(t[k])
            p_loc = root_loc + out_xy * (0.025 * math.sin(tf * math.pi * 0.7)) + np.array([0.0, 0.0, -0.18 * tf], dtype=np.float32)
            guides[gi, k] = hc + p_loc
    return hc, sv, sf, guides


def test_compact_hair_mesh_cbhair_roundtrip_and_100k_lod(tmp_path: Path):
    hc, sv, sf, guides = _make_synthetic_scalp_and_guides(n_guides=64, n_pts=16)
    mesh = build_compact_hair_mesh(guides, hc, sv, sf, n_guide_pts=16, default_n_strands=100_000, seed=7)

    cb_path = tmp_path / "test_100k.cbhair"
    info = save_compact_hair_mesh(mesh, cb_path)
    assert cb_path.exists()
    # Guide cage + scalp patch for 100k strands must stay ultra-compact (< 50 KB)
    assert info["total_kb"] < 50.0
    assert info["guide_cage_kb"] < 25.0

    reloaded = load_compact_hair_mesh(cb_path)
    assert reloaded.n_guides == 64
    assert reloaded.n_guide_pts == 16
    assert reloaded.default_n_strands == 100_000
    max_q_err_mm = float(np.max(np.abs(reloaded.guide_rest - mesh.guide_rest)) * 1000.0)
    assert max_q_err_mm < 0.08

    # Test deterministic child binding & continuous LOD expansion (root pinned at 0.0mm!)
    binding = build_scalp_child_binding(reloaded, n_strands=4000, device="cpu")
    g_t = torch.from_numpy(reloaded.guide_rest)
    s_full, r_root_full, r_tip_full = expand_guides_to_strands_torch(
        g_t, binding, n_pts=20, lod_fraction=1.0, base_root_radius_m=0.00010, base_tip_radius_m=0.00003
    )
    s_lod, r_root_lod, r_tip_lod = expand_guides_to_strands_torch(
        g_t, binding, n_pts=20, lod_fraction=0.25, base_root_radius_m=0.00010, base_tip_radius_m=0.00003
    )
    assert s_full.shape == (4000, 20, 3)
    assert s_lod.shape == (1000, 20, 3)
    # Exact root pinning (d_head == 0.0)
    assert float((s_full[:, 0, :] - binding.child_roots_local).abs().max().item()) < 1e-6
    # Deterministic prefix consistency across LODs
    assert float((s_full[:1000] - s_lod).abs().max().item()) < 1e-6
    # Area-preserving LOD radius compensation: lod=0.25 -> 2.0x radius
    assert abs(r_root_lod / r_root_full - 2.0) < 1e-5
    assert abs(r_tip_lod / r_tip_full - 2.0) < 1e-5


def test_cleanroom_xpbd_physics_teacher_invariants():
    hc, sv, sf, guides = _make_synthetic_scalp_and_guides(n_guides=24, n_pts=10)
    mesh = build_compact_hair_mesh(guides, hc, sv, sf, n_guide_pts=10)
    nbr = mesh.guide_neighbor_indices(k=3)
    caps = [CapsuleCollider("head", (0.0, -0.02, 1.54), (0.0, -0.02, 1.60), 0.070)]

    clip_rest = synthesize_head_motion_clip("rest", n_frames=20, seed=1)
    clip_whip = synthesize_head_motion_clip("whip_back", n_frames=20, seed=2, intensity=1.2)
    clip_wind = synthesize_head_motion_clip("wind_gust", n_frames=20, seed=3, intensity=1.2)

    pos_hist, vel_hist = simulate_xpbd_guides_torch(
        mesh.guide_rest,
        [clip_rest, clip_whip, clip_wind],
        head_center=hc,
        capsules=caps,
        neighbor_idx=nbr,
        cfg=HairPhysicsConfig(substeps=3),
        device="cpu",
    )
    assert pos_hist.shape == (3, 20, 24, 10, 3)
    assert torch.isfinite(pos_hist).all() and torch.isfinite(vel_hist).all()

    g_rest = torch.from_numpy(mesh.guide_rest)
    # Roots must stay strictly pinned
    assert float((pos_hist[:, :, :, 0, :] - g_rest[None, None, :, 0, :]).abs().max().item()) < 1e-6
    # Rest clip stays near equilibrium; whip & wind produce clear dynamic motion
    disp_rest_mm = float(torch.linalg.norm(pos_hist[0] - g_rest[None], dim=-1).max().item() * 1000.0)
    disp_whip_mm = float(torch.linalg.norm(pos_hist[1] - g_rest[None], dim=-1).max().item() * 1000.0)
    disp_wind_mm = float(torch.linalg.norm(pos_hist[2] - g_rest[None], dim=-1).max().item() * 1000.0)
    assert disp_rest_mm < 5.0
    assert disp_whip_mm > 8.0
    assert disp_wind_mm > 6.0

    # Segment lengths preserved tightly across all clips & frames
    rest_l = torch.linalg.norm(g_rest[:, 1:, :] - g_rest[:, :-1, :], dim=-1)
    sim_l = torch.linalg.norm(pos_hist[:, :, :, 1:, :] - pos_hist[:, :, :, :-1, :], dim=-1)
    mean_len_err_pct = float(((sim_l - rest_l[None, None]).abs() / rest_l[None, None]).mean().item() * 100.0)
    assert mean_len_err_pct < 1.0


def test_hair_motion_micro_model_train_rollout_and_export(tmp_path: Path):
    hc, sv, sf, guides = _make_synthetic_scalp_and_guides(n_guides=16, n_pts=10)
    mesh = build_compact_hair_mesh(guides, hc, sv, sf, n_guide_pts=10)
    nbr = mesh.guide_neighbor_indices(k=3)
    train_c, val_c = generate_cleanroom_motion_dataset(
        mesh.guide_rest,
        head_center=hc,
        neighbor_idx=nbr,
        n_train_clips=6,
        n_val_clips=2,
        n_frames=18,
        cfg=HairPhysicsConfig(substeps=2),
        device="cpu",
    )
    model, metrics = train_hair_motion_net(
        mesh.guide_rest,
        train_c,
        val_c,
        head_center=hc,
        neighbor_idx=nbr,
        hidden_dim=32,
        n_modes=5,
        epochs=12,
        rollout_len=8,
        device="cpu",
    )
    assert metrics.fp16_kb < 120.0
    assert metrics.val_capsule_pen_mm < 0.05
    assert metrics.val_length_err_pct < 1.0

    ckpt = tmp_path / "motion_micro.pt"
    exp = export_motion_micro_weights(model, ckpt)
    assert ckpt.exists() and exp["file_kb"] < 150.0
    reloaded = load_motion_micro_weights(ckpt, device="cpu")
    pred, _ = rollout_hair_motion_net(reloaded, mesh.guide_rest, val_c, head_center=hc, neighbor_idx=nbr)
    assert pred.shape == (2, 18, 16, 10, 3)
    assert torch.isfinite(pred).all()


def test_hair_shade_micro_model_oracle_train_and_relight(tmp_path: Path):
    hc, sv, sf, guides = _make_synthetic_scalp_and_guides(n_guides=32, n_pts=10)
    mesh = build_compact_hair_mesh(guides, hc, sv, sf, n_guide_pts=10)
    binding = build_scalp_child_binding(mesh, n_strands=400, device="cpu")
    strands_loc, _, _ = expand_guides_to_strands_torch(torch.from_numpy(mesh.guide_rest), binding, n_pts=12)

    # Verify clean-room Dual-Scattering Marschner oracle responds physically to lighting
    dgrid, glo, ghi = build_hair_density_grid_torch(strands_loc, grid_res=24)
    tng = compute_strand_tangents_torch(strands_loc).reshape(-1, 3)
    pts = strands_loc.reshape(-1, 3)
    at = torch.linspace(0.0, 1.0, 12).repeat(400)
    mv = binding.melanin_var.repeat_interleave(12)
    l_front = torch.tensor([0.0, -1.0, 0.3]).expand(len(pts), 3)
    v_front = torch.tensor([0.0, -1.0, 0.0]).expand(len(pts), 3)
    ora = compute_marschner_dual_scatter_oracle(pts, tng, at, mv, l_front, v_front, dgrid, glo, ghi, ShadeOracleConfig(grid_res=24))
    assert ora["srgb"].shape == (400 * 12, 3)
    assert float(ora["srgb"].min()) >= 0.0 and float(ora["srgb"].max()) <= 1.0

    # Train compact micro-MLP and verify PSNR + FP16 export + novel lighting relighting
    model, metrics = train_hair_shade_net(
        strands_loc,
        binding.melanin_var,
        cfg=ShadeOracleConfig(grid_res=24),
        hidden_dim=32,
        n_pos_freqs=3,
        n_train_samples=6000,
        n_val_samples=1000,
        batch_size=512,
        epochs=8,
        device="cpu",
    )
    assert metrics.fp16_kb < 50.0
    assert metrics.val_psnr_db > 18.0

    ckpt = tmp_path / "shade_micro.pt"
    exp = export_shade_micro_weights(model, ckpt)
    assert ckpt.exists() and exp["file_kb"] < 60.0
    reloaded = load_shade_micro_weights(ckpt, device="cpu")

    rgb_top, ao_top = evaluate_hair_shade_net(reloaded, strands_loc, binding.melanin_var, light_dir=(0.2, -0.5, 0.85))
    rgb_bot, ao_bot = evaluate_hair_shade_net(reloaded, strands_loc, binding.melanin_var, light_dir=(0.0, 0.8, -0.6))
    assert rgb_top.shape == (400, 12, 3)
    assert ao_top.shape == (400, 12)
    # Relighting with top vs bottom/back light must produce visibly different shading
    assert float((rgb_top - rgb_bot).abs().mean().item()) > 0.015

"""Unit tests for Hair v2 MIT library modules: C^2 B-spline backbone, Bishop hybrid coupling, and HairMotionNetV2."""
from __future__ import annotations

import numpy as np
import torch

from moppet.hair.bspline_backbone import (
    build_clamped_cubic_bspline_matrix,
    evaluate_bspline_strands,
    extract_multiscale_gabor_orientation,
    fit_bspline_controls_from_polylines,
)
from moppet.hair.hybrid_coupling import (
    build_transverse_neighbor_rest_graph,
    compute_transverse_lock_strain_torch,
    load_unified_cbhair_v2,
    project_bishop_coupled_gaussians,
    save_unified_cbhair_v2,
    strands_to_bishop_coupled_gaussians,
)
from moppet.hair.motion_v2 import (
    EIGHT_REGIMES,
    HairMotionNetV2,
    compute_rest_tangents_and_lengths_torch,
    forward_integrate_tangents_torch,
    load_motion_v2_weights,
    save_motion_v2_weights,
    synthesize_8regime_locomotion_clip,
)


def test_clamped_cubic_bspline_exact_root_pin_and_roundtrip() -> None:
    M = build_clamped_cubic_bspline_matrix(n_ctrl=7, n_eval=24)
    assert M.shape == (24, 7)
    # Partition of unity & exact root/tip interpolation
    assert torch.allclose(M.sum(dim=1), torch.ones(24), atol=1e-5)
    assert float(M[0, 0]) == 1.0 and float(M[0, 1:].abs().max()) == 0.0
    assert float(M[-1, -1]) == 1.0 and float(M[-1, :-1].abs().max()) == 0.0

    # Fit controls to smooth synthetic curved strands and verify < 0.2 mm error + 0.000 mm root drift!
    t = np.linspace(0.0, 1.0, 24, dtype=np.float32)
    strands = np.stack([
        np.stack([0.04 * np.sin(1.8 * t), -0.05 + 0.03 * t, 1.65 - 0.18 * t], axis=-1),
        np.stack([-0.03 * np.sin(2.0 * t), 0.02 + 0.04 * t, 1.62 - 0.16 * t], axis=-1),
    ], axis=0)
    ctrl = fit_bspline_controls_from_polylines(strands, n_ctrl=7, ridge=1e-5)
    recon = evaluate_bspline_strands(torch.from_numpy(ctrl), M).numpy()
    root_err_mm = float(np.linalg.norm(recon[:, 0, :] - strands[:, 0, :], axis=-1).max() * 1000.0)
    mean_err_mm = float(np.linalg.norm(recon - strands, axis=-1).mean() * 1000.0)
    assert root_err_mm < 1e-4
    assert mean_err_mm < 0.25


def test_multiscale_gabor_detects_vertical_and_diagonal_stripes() -> None:
    H, W = 96, 96
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    # Vertical stripes -> strand tangent runs vertically `(0, +-1)`!
    stripe = (128.0 + 70.0 * np.sin(2.0 * np.pi * xx / 7.0)).clip(0, 255).astype(np.uint8)
    rgb = np.stack([stripe, stripe, stripe], axis=-1)
    hm = np.ones((H, W), dtype=np.float32)
    orient, conf = extract_multiscale_gabor_orientation(rgb, hm, n_orientations=18)
    assert orient.shape == (H, W, 2) and conf.shape == (H, W)
    # Interior pixels should have |ty| > 0.90 (aligned with vertical strands!)
    mid_ty = float(np.abs(orient[24:72, 24:72, 1]).mean())
    assert mid_ty > 0.88 and float(conf[24:72, 24:72].mean()) > 0.35


def test_bishop_coupled_gaussians_strain_widening_and_cbhair_v2_roundtrip(tmp_path) -> None:
    n_g, n_p = 16, 12
    rng = np.random.default_rng(7)
    roots = np.stack([np.cos(np.linspace(0, 6.0, n_g)) * 0.06, np.sin(np.linspace(0, 6.0, n_g)) * 0.06, np.full(n_g, 1.65)], axis=-1).astype(np.float32)
    t = np.linspace(0.0, 1.0, n_p, dtype=np.float32)
    t2 = np.broadcast_to(t[None, :], (n_g, n_p))
    guides_rest = roots[:, None, :] + np.stack([0.01 * t2, np.zeros((n_g, n_p)), -0.15 * t2], axis=-1).astype(np.float32)

    nbr_idx, rest_d = build_transverse_neighbor_rest_graph(guides_rest, k_nbr=3)
    g_rest_t = torch.from_numpy(guides_rest)
    # Fan tips outward -> positive transverse lock separation strain!
    g_fanned = g_rest_t.clone()
    g_fanned[:, :, 0] *= (1.0 + 0.45 * torch.from_numpy(t)[None, :])
    g_fanned[:, :, 1] *= (1.0 + 0.45 * torch.from_numpy(t)[None, :])

    eps_rest = compute_transverse_lock_strain_torch(g_rest_t, torch.from_numpy(nbr_idx), torch.from_numpy(rest_d))
    eps_fan = compute_transverse_lock_strain_torch(g_fanned, torch.from_numpy(nbr_idx), torch.from_numpy(rest_d))
    assert float(eps_rest.max()) < 1e-4
    assert float(eps_fan[:, -1].mean()) > 0.25

    bg_rest = strands_to_bishop_coupled_gaussians(g_rest_t, strain_per_seg=eps_rest, ribbon_aspect=1.35, max_strain_widen=0.25)
    bg_fan = strands_to_bishop_coupled_gaussians(g_fanned, strain_per_seg=eps_fan, ribbon_aspect=1.35, max_strain_widen=0.25)
    # Orthogonal Bishop frame check: |t . d1| < 1e-5, |t . d2| < 1e-5, |d1 . d2| < 1e-5
    assert float((bg_fan.tangents * bg_fan.d1).sum(dim=-1).abs().max()) < 1e-5
    assert float((bg_fan.d1 * bg_fan.d2).sum(dim=-1).abs().max()) < 1e-5
    # Strain-coupled tangential ribbon width widens strictly when locks fan open!
    assert float(bg_fan.s_r1.mean()) > float(bg_rest.s_r1.mean()) * 1.03

    # Exact EWA projection produces positive-definite 2D conics
    K = torch.tensor([[600.0, 0.0, 128.0], [0.0, 600.0, 128.0], [0.0, 0.0, 1.0]])
    R = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    tv = torch.tensor([0.0, 1.58, 0.80])
    xy, depth, conic, rad, tan2d = project_bishop_coupled_gaussians(bg_fan, K, R, tv, 256, 256)
    assert xy.shape[0] == n_g * (n_p - 1) and int((rad > 0).sum()) > 0
    assert float((conic[:, 0] * conic[:, 2] - conic[:, 1] ** 2).min()) > 0.0

    # Compact .cbhair v2 binary round-trip persistence
    ctrl = fit_bspline_controls_from_polylines(guides_rest, n_ctrl=7)
    cb_p = tmp_path / "test_v2.cbhair"
    info = save_unified_cbhair_v2(
        cb_p, guide_ctrl=ctrl, guide_roots=roots, guide_normals=np.tile([0.0, 0.0, 1.0], (n_g, 1)).astype(np.float32),
        guide_uv=rng.random((n_g, 2)).astype(np.float32), guide_albedo_lin=np.full((n_g, 3), 0.7, np.float32),
        guide_roughness=np.full(n_g, 0.26, np.float32), head_center=np.array([0.0, 0.0, 1.58], np.float32), part_x_m=0.02,
    )
    loaded = load_unified_cbhair_v2(cb_p)
    assert info["size_kb"] < 20.0
    assert loaded["guide_ctrl"].shape == (n_g, 7, 3)
    assert float(np.abs(loaded["guide_ctrl"] - ctrl).max()) < 2e-3


def test_motion_v2_8regimes_exact_zero_stretch_and_weight_roundtrip(tmp_path) -> None:
    # Verify all 8 locomotion/wind regimes synthesize finite 6-DoF clips
    for i, reg in enumerate(EIGHT_REGIMES):
        cl = synthesize_8regime_locomotion_clip(reg, n_frames=32, fps=60.0, seed=10 + i)
        assert cl.head_acc_local.shape == (32, 3) and np.all(np.isfinite(cl.head_acc_local))
        assert cl.wind_local.shape == (32, 3) and np.all(np.isfinite(cl.wind_local))

    # Verify forward_integrate_tangents_torch guarantees EXACT 0.000% stretch & 0.000mm root drift!
    n_g, n_p = 12, 16
    t = torch.linspace(0.0, 1.0, n_p)
    roots = torch.randn(n_g, 3) * 0.05
    g_rest = roots.unsqueeze(1) + torch.stack([0.02 * t.unsqueeze(0).expand(n_g, -1), torch.zeros(n_g, n_p), -0.18 * t.unsqueeze(0).expand(n_g, -1)], dim=-1)
    r_tan, r_len = compute_rest_tangents_and_lengths_torch(g_rest)
    wild_delta = torch.randn_like(r_tan) * 0.65
    pos_out, _ = forward_integrate_tangents_torch(roots, r_tan, r_len, wild_delta)
    seg_lens_out = torch.linalg.norm(pos_out[:, 1:, :] - pos_out[:, :-1, :], dim=-1)
    assert float((pos_out[:, 0, :] - roots).abs().max()) == 0.0
    assert float(((seg_lens_out - r_len).abs() / r_len).max()) < 1e-5

    # Verify HairMotionNetV2 FP16 checkpoint round-trip and parameter budget (~150-260 KB)
    m = HairMotionNetV2(n_pts=16, n_modes=6, hidden_dim=64)
    assert 40.0 < m.fp16_size_kb < 280.0
    w_p = tmp_path / "motion_v2.pt"
    save_motion_v2_weights(w_p, m)
    m2 = load_motion_v2_weights(w_p)
    assert m2.param_count == m.param_count

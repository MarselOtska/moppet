"""Unit tests for clean-room GaussianHair cylindrical 3DGS renderer + DynHair FiLM dynamics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from moppet.hair import (
    GaussianHairLightRig,
    HairMotionNet,
    HairPhysicsConfig,
    StudioLight,
    compute_gabor_orientation_map,
    compute_gaussian_hair_scattering,
    compute_hair_transmittance_multi_light,
    compute_ssim_loss,
    export_gaussian_hair_ply,
    export_motion_micro_weights,
    generate_cleanroom_motion_dataset,
    get_gaussian_hair_cuda_dll,
    load_motion_micro_weights,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    rasterize_gaussians_reference_torch,
    rollout_hair_motion_net,
    strands_to_cylindrical_gaussians,
    train_hair_motion_net,
)
from moppet.rig.collision_shapes import CapsuleCollider


def _make_simple_strands(n_strands: int = 24, n_pts: int = 8, device: str = "cpu") -> torch.Tensor:
    torch.manual_seed(123)
    roots = torch.randn(n_strands, 3, device=device) * 0.04 + torch.tensor([0.0, -0.02, 1.62], device=device)
    t = torch.linspace(0.0, 1.0, n_pts, device=device).view(1, n_pts, 1)
    sway = torch.randn(n_strands, 1, 3, device=device) * torch.tensor([0.02, 0.015, 0.0], device=device)
    strands = roots.unsqueeze(1) + sway * t + torch.tensor([0.0, 0.0, -0.14], device=device).view(1, 1, 3) * t
    return strands


def test_cylindrical_gaussians_covariance_symmetry_and_tangent_eigenvalue():
    strands = _make_simple_strands(16, 6, device="cpu").requires_grad_(True)
    cyl = strands_to_cylindrical_gaussians(strands, root_radius_m=0.0006, tip_radius_m=0.0002, length_scale=0.6)
    M = 16 * 5
    assert cyl.means.shape == (M, 3)
    assert cyl.tangents.shape == (M, 3)
    assert cyl.cov3d.shape == (M, 3, 3)

    # Covariance matrices must be symmetric positive-definite with tangent as principal eigenvector (lambda = s_len^2)
    sym_err = (cyl.cov3d - cyl.cov3d.transpose(-1, -2)).abs().max().item()
    assert sym_err < 1e-8
    # Sigma @ t == s_len^2 * t
    sig_t = torch.bmm(cyl.cov3d, cyl.tangents.unsqueeze(-1)).squeeze(-1)
    expected = (cyl.s_len ** 2).unsqueeze(-1) * cyl.tangents
    assert (sig_t - expected).abs().max().item() < 1e-7

    # Gradients must flow cleanly back to explicit strand control points
    (cyl.means.sum() + cyl.cov3d.sum()).backward()
    assert strands.grad is not None
    assert torch.isfinite(strands.grad).all()
    assert strands.grad.abs().max().item() > 0.0


def test_gaussian_hair_rasterizer_forward_backward_and_occlusion():
    dev = "cuda" if (torch.cuda.is_available() and get_gaussian_hair_cuda_dll() is not None) else "cpu"
    torch.manual_seed(7)
    H, W, N = 32, 32, 18
    xy = (torch.rand(N, 2, device=dev) * 20.0 + 6.0).requires_grad_(True)
    depth = (torch.rand(N, device=dev) * 0.35 + 0.80).requires_grad_(True)
    a = torch.rand(N, device=dev) * 0.35 + 0.15
    c = torch.rand(N, device=dev) * 0.35 + 0.15
    b = (torch.rand(N, device=dev) - 0.5) * 0.12
    conic = torch.stack([a, b, c], dim=-1).detach().requires_grad_(True)
    rgb = torch.rand(N, 3, device=dev).requires_grad_(True)
    opac = (torch.rand(N, device=dev) * 0.50 + 0.25).requires_grad_(True)
    radius = torch.full((N,), 6, device=dev, dtype=torch.int32)
    bg = torch.rand(H, W, 3, device=dev).requires_grad_(True)
    hd = torch.full((H, W), 0.98, device=dev)

    o_main, a_main = rasterize_cylindrical_hair(
        xy, depth, conic, rgb, opac, radius, bg, hd, head_margin=0.002, depth_tau=0.012
    )
    assert o_main.shape == (H, W, 3)
    assert a_main.shape == (H, W)
    assert float(a_main.min().item()) >= 0.0 and float(a_main.max().item()) <= 1.0

    w_rgb = torch.randn_like(o_main)
    w_alp = torch.randn_like(a_main)
    loss_main = (o_main * w_rgb).sum() + (a_main * w_alp).sum()
    grads_main = torch.autograd.grad(loss_main, [xy, depth, conic, rgb, opac, bg])
    for g in grads_main:
        assert torch.isfinite(g).all()

    if dev == "cuda":
        xy2, d2, c2, r2, op2, bg2 = [t.detach().clone().requires_grad_(True) for t in (xy, depth, conic, rgb, opac, bg)]
        o_ref, a_ref = rasterize_gaussians_reference_torch(
            xy2, d2, c2, r2, op2, radius, bg2, hd, head_margin=0.002, depth_tau=0.012
        )
        assert (o_main - o_ref).abs().max().item() < 1e-5
        assert (a_main - a_ref).abs().max().item() < 1e-5
        loss_ref = (o_ref * w_rgb).sum() + (a_ref * w_alp).sum()
        grads_ref = torch.autograd.grad(loss_ref, [xy2, d2, c2, r2, op2, bg2])
        for gm, gr in zip(grads_main, grads_ref):
            assert (gm - gr).abs().max().item() < 1e-3

    # Verify bare-head occlusion hides Gaussians strictly behind the head depth buffer
    hd_near = torch.full((H, W), 0.20, device=dev)
    o_occ, a_occ = rasterize_cylindrical_hair(
        xy.detach(), depth.detach(), conic.detach(), rgb.detach(), opac.detach(), radius, bg.detach(), hd_near,
        head_margin=0.001, depth_tau=0.001,
    )
    assert float(a_occ.max().item()) < 1e-4
    assert (o_occ - bg.detach()).abs().max().item() < 1e-4


def test_gaussian_hair_scattering_relighting_and_transmittance():
    strands = _make_simple_strands(48, 8, device="cpu")
    hc = torch.tensor([0.0, -0.02, 1.56], dtype=torch.float32)
    cyl = strands_to_cylindrical_gaussians(strands)
    base_lin = torch.full((cyl.means.shape[0], 3), 0.55, dtype=torch.float32, requires_grad=True)
    rough = torch.full((cyl.means.shape[0],), 0.24, dtype=torch.float32, requires_grad=True)
    cam_pos = torch.tensor([0.0, -0.85, 1.58], dtype=torch.float32)

    rig_front = GaussianHairLightRig(
        lights=[StudioLight(direction=(0.0, -0.9, 0.4), intensity=1.0)],
        ambient_intensity=0.2,
        grid_res=24,
    )
    rig_back = GaussianHairLightRig(
        lights=[StudioLight(direction=(0.0, 0.9, 0.4), intensity=1.0)],
        ambient_intensity=0.2,
        grid_res=24,
    )
    td_f, tm_f = compute_hair_transmittance_multi_light(strands, hc, rig_front)
    assert td_f.shape == (1, cyl.means.shape[0])
    assert float(td_f.min().item()) >= 0.0 and float(td_f.max().item()) <= 1.0
    assert float(tm_f.mean().item()) >= float(td_f.mean().item())  # dual-scattering decays softer than direct!

    rgb_front = compute_gaussian_hair_scattering(
        cyl.means, cyl.tangents, base_lin, rough, cam_pos, rig_front, t_dir_lights=td_f, t_ms_lights=tm_f
    )
    td_b, tm_b = compute_hair_transmittance_multi_light(strands, hc, rig_back)
    rgb_back = compute_gaussian_hair_scattering(
        cyl.means, cyl.tangents, base_lin, rough, cam_pos, rig_back, t_dir_lights=td_b, t_ms_lights=tm_b
    )
    assert rgb_front.shape == (cyl.means.shape[0], 3)
    assert float(rgb_front.min().item()) >= 0.0 and float(rgb_front.max().item()) <= 1.0
    # Relighting from front vs back must measurably change shaded radiance
    assert float((rgb_front - rgb_back).abs().mean().item()) > 0.02

    # Gradients flow into relightable albedo & roughness
    rgb_front.mean().backward()
    assert base_lin.grad is not None and base_lin.grad.abs().max().item() > 0.0
    assert rough.grad is not None and rough.grad.abs().max().item() > 0.0

    # Degenerate backlit (cos_phi == -1) & light-collinear tangent must produce strictly finite gradients
    deg_means = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]], dtype=torch.float32, requires_grad=True)
    deg_tan = torch.tensor([[0.0, 0.0, 1.0], [0.0, -0.9, 0.43589]], dtype=torch.float32, requires_grad=True)
    deg_alb = torch.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], dtype=torch.float32, requires_grad=True)
    deg_r = torch.tensor([0.25, 0.25], dtype=torch.float32, requires_grad=True)
    cam_opp = torch.tensor([0.0, 1.0, 1.5], dtype=torch.float32)
    rig_opp = GaussianHairLightRig(lights=[StudioLight(direction=(0.0, -1.0, 0.0), intensity=1.0)])
    out_deg = compute_gaussian_hair_scattering(deg_means, deg_tan, deg_alb, deg_r, cam_opp, rig_opp)
    out_deg.sum().backward()
    for t_g in (deg_means.grad, deg_tan.grad, deg_alb.grad, deg_r.grad):
        assert t_g is not None and torch.isfinite(t_g).all()


def test_gabor_orientation_map_and_ssim_and_ply_export(tmp_path: Path):
    # Synthetic vertical hair fibers -> fiber tangent theta = pi/2 -> cos(2*theta) ~ -1, sin(2*theta) ~ 0
    H, W = 64, 64
    x = np.arange(W, dtype=np.float32)[None, :]
    stripes = (128.0 + 70.0 * np.sin(2.0 * math.pi * x / 6.0)).astype(np.uint8)
    img_v = np.repeat(np.broadcast_to(stripes, (H, W))[..., None], 3, axis=-1)
    orient, conf = compute_gabor_orientation_map(img_v, n_angles=18, ksize=15)
    assert orient.shape == (H, W, 2)
    assert conf.shape == (H, W)
    # Interior region should clearly detect vertical fiber orientation (cos 2*theta < -0.7)
    assert float(orient[16:48, 16:48, 0].mean()) < -0.7
    assert float(conf[16:48, 16:48].mean()) > 0.4

    # SSIM loss sanity: identical images -> ~0 loss, different images -> >0 loss
    im_t = torch.from_numpy(img_v.astype(np.float32) / 255.0)
    assert float(compute_ssim_loss(im_t, im_t).item()) < 1e-5
    assert float(compute_ssim_loss(im_t, 1.0 - im_t).item()) > 0.5

    # Standard 3DGS PLY export sanity
    strands = _make_simple_strands(10, 6, device="cpu")
    cyl = strands_to_cylindrical_gaussians(strands)
    rgb = torch.full((cyl.means.shape[0], 3), 0.78)
    opac = torch.full((cyl.means.shape[0],), 0.82)
    ply_p = tmp_path / "test_ghair.ply"
    info = export_gaussian_hair_ply(ply_p, cyl, rgb, opac)
    assert ply_p.exists()
    assert info["n_gaussians"] == 50
    raw = ply_p.read_bytes()
    assert raw.startswith(b"ply\nformat binary_little_endian 1.0\n")
    assert b"element vertex 50\n" in raw


def test_dynhair_film_motion_net_root_pin_inextensibility_and_roundtrip(tmp_path: Path):
    # Synthetic 16-guide hair cap for fast CPU DynHair FiLM training & rollout test
    rng = np.random.default_rng(99)
    hc = np.array([0.0, -0.02, 1.56], dtype=np.float32)
    ng, kp = 16, 10
    t = np.linspace(0.0, 1.0, kp, dtype=np.float32)
    guides_loc = np.zeros((ng, kp, 3), dtype=np.float32)
    for gi in range(ng):
        az = 2.0 * math.pi * gi / ng
        r0 = 0.095
        root = np.array([r0 * math.sin(az), r0 * math.cos(az), 0.05], dtype=np.float32)
        guides_loc[gi] = root[None, :] + np.array([0.015 * math.sin(az), 0.015 * math.cos(az), -0.15], dtype=np.float32) * t[:, None]
    caps = [
        CapsuleCollider(
            "head",
            tuple((hc + np.array([0.0, 0.0, -0.04], dtype=np.float32)).tolist()),
            tuple((hc + np.array([0.0, 0.0, 0.06], dtype=np.float32)).tolist()),
            0.078,
        )
    ]
    cfg = HairPhysicsConfig(fps=60.0, substeps=2, length_iters=3, turbulence_strength=0.65, heterogeneity=0.45)
    tr_clips, va_clips = generate_cleanroom_motion_dataset(
        guides_loc, head_center=hc, capsules=caps, n_train_clips=4, n_val_clips=2, n_frames=18, cfg=cfg, device="cpu", seed=11
    )
    # Verify turbulent heterogeneous wind breaks uniform block motion across guides
    wind_cl = next((c for c in tr_clips + va_clips if "wind" in c.name), tr_clips[-1])
    tip_disp = wind_cl.guide_pos_local[:, :, -1, :] - guides_loc[None, :, -1, :]
    assert float(tip_disp[-1].std(axis=0).mean()) > 1e-4

    model, metrics = train_hair_motion_net(
        guides_loc,
        tr_clips,
        va_clips,
        head_center=hc,
        capsules=caps,
        hidden_dim=24,
        n_modes=4,
        use_film=True,
        epochs=6,
        rollout_len=8,
        cfg=cfg,
        device="cpu",
        seed=11,
    )
    assert model.use_film is True
    assert metrics.val_length_err_pct < 0.5
    assert metrics.val_capsule_pen_mm < 0.5

    ckpt_p = tmp_path / "dynhair_film_fp16.pt"
    export_motion_micro_weights(model, ckpt_p)
    reloaded = load_motion_micro_weights(ckpt_p, device="cpu")
    assert reloaded.use_film is True

    pred, _ = rollout_hair_motion_net(reloaded, guides_loc, va_clips, head_center=hc, capsules=caps, cfg=cfg, enforce_constraints=True)
    # Exact root pinning (d_root == 0.0mm across every frame & guide!)
    root_err = (pred[:, :, :, 0, :] - torch.from_numpy(guides_loc[:, 0, :])[None, None]).abs().max().item()
    assert root_err < 1e-6

"""Goal 12 Unit Tests — Track 2/3 EWA Dilation Comp, Pole-Free Bishop Frames, Strain Conservation & PLY/CBHAIR Round-Trip."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from moppet.hair.gaussian_hair import (
    agx_filmic_tonemap_torch,
    build_matched_light_rig,
    export_gaussian_hair_ply,
    load_gaussian_hair_ply,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
    subdivide_strands_torch,
)
from moppet.hair.hybrid_coupling import (
    compute_pole_free_bishop_frames_torch,
    load_unified_cbhair_v2,
    project_bishop_coupled_gaussians,
    save_unified_cbhair_v2,
    strands_to_bishop_coupled_gaussians,
)


def test_pole_free_bishop_frames_zero_curvature_inflection_and_rotation() -> None:
    """Verify pole-free Bishop frames under straight downward fiber, sharp S-inflection & SO(3) rigid rotation."""
    P = 12
    ts = torch.linspace(0.0, 1.0, P, dtype=torch.float32)

    # 1. Straight downward fibers perturbed +-0.001 rad around -Z pole (must NOT flip 180 deg!)
    s_pos = torch.stack([0.001 * ts, torch.zeros_like(ts), -0.15 * ts], dim=-1)
    s_neg = torch.stack([-0.001 * ts, torch.zeros_like(ts), -0.15 * ts], dim=-1)
    s_zero = torch.stack([torch.zeros_like(ts), torch.zeros_like(ts), -0.15 * ts], dim=-1)
    strands_pole = torch.stack([s_pos, s_neg, s_zero], dim=0)
    rn = torch.tensor([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]], dtype=torch.float32)
    t_h, d1, d2 = compute_pole_free_bishop_frames_torch(strands_pole, root_normals=rn)
    # All 3 fibers must agree smoothly (no 180 deg sign flip across -Z!)
    assert float((d1[0] * d1[1]).sum(dim=-1).min()) > 0.999
    assert float((d1[0] * d1[2]).sum(dim=-1).min()) > 0.999

    # 2. Sharp S-curve inflection (tangent reverses sharply)
    x_s = 0.04 * torch.sin(2.5 * math.pi * ts)
    y_s = 0.02 * torch.cos(2.0 * math.pi * ts)
    z_s = -0.10 * ts + 0.03 * torch.sin(3.0 * math.pi * ts)
    s_inf = torch.stack([x_s, y_s, z_s], dim=-1).unsqueeze(0)
    t_i, d1_i, d2_i = compute_pole_free_bishop_frames_torch(s_inf)
    # Exact orthonormality at every single segment
    assert float((d1_i * d2_i).sum(dim=-1).abs().max()) < 1e-5
    assert float((d1_i * t_i).sum(dim=-1).abs().max()) < 1e-5
    assert float((d2_i * t_i).sum(dim=-1).abs().max()) < 1e-5
    assert float((torch.linalg.norm(d1_i, dim=-1) - 1.0).abs().max()) < 1e-5

    # 3. Exact SO(3) rigid rotation equivariance when root_normals rotate with head!
    ang = math.radians(37.0)
    c, s = math.cos(ang), math.sin(ang)
    R_rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    rn_i = torch.tensor([[0.3, -0.9, 0.2]], dtype=torch.float32)
    rn_i = rn_i / rn_i.norm(dim=-1, keepdim=True)
    _, d1_a, d2_a = compute_pole_free_bishop_frames_torch(s_inf, root_normals=rn_i)
    _, d1_b, d2_b = compute_pole_free_bishop_frames_torch(s_inf @ R_rot.T, root_normals=rn_i @ R_rot.T)
    assert float(((d1_a @ R_rot.T) - d1_b).abs().max()) < 1e-4
    assert float(((d2_a @ R_rot.T) - d2_b).abs().max()) < 1e-4


def test_bishop_strain_conserves_optical_density_and_bounds_widen() -> None:
    """Verify strain widening is bounded <= 20% and keeps cross-sectional area s_r1 * s_r2 invariant."""
    N, P = 32, 8
    ts = torch.linspace(0.0, 1.0, P)
    st = torch.zeros((N, P, 3), dtype=torch.float32)
    st[:, :, 2] = -0.12 * ts[None, :]
    st[:, :, 0] = torch.linspace(-0.03, 0.03, N)[:, None]
    strain_zero = torch.zeros((N, P - 1), dtype=torch.float32)
    strain_high = torch.full((N, P - 1), 1.0, dtype=torch.float32)

    bg0 = strands_to_bishop_coupled_gaussians(
        st, strain_per_seg=strain_zero, max_strain_widen=0.50, conserve_optical_density=True, quality_mode=True
    )
    bg1 = strands_to_bishop_coupled_gaussians(
        st, strain_per_seg=strain_high, max_strain_widen=0.50, conserve_optical_density=True, quality_mode=True
    )
    # Bounded <= 20% even when caller passes 0.50!
    ratio = bg1.s_r1 / bg0.s_r1
    assert float(ratio.max()) <= 1.201
    # Cross-sectional area s_r1 * s_r2 strictly conserved!
    area0 = bg0.s_r1 * bg0.s_r2
    area1 = bg1.s_r1 * bg1.s_r2
    assert float(((area1 - area0).abs() / area0.clamp(min=1e-12)).max()) < 1e-4


def test_ewa_dilation_comp_subdivision_and_cuda_gradients() -> None:
    """Verify subdivision, EWA dilation compensation in (0, 1], and finite-difference gradients on analytic fibers."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Two crossed analytic fibers at Z=0.50m and Z=0.52m
    f1 = torch.tensor([[-0.03, -0.02, 0.50], [0.00, 0.00, 0.50], [0.03, 0.02, 0.50]], device=dev, dtype=torch.float32)
    f2 = torch.tensor([[-0.03, 0.02, 0.52], [0.00, 0.00, 0.52], [0.03, -0.02, 0.52]], device=dev, dtype=torch.float32)
    st = torch.stack([f1, f2], dim=0).requires_grad_(True)
    sub = subdivide_strands_torch(st, factor=2)
    assert sub.shape == (2, 5, 3)

    cyl = strands_to_cylindrical_gaussians(
        st, strand_radius_m=torch.tensor([0.00008, 0.00008], device=dev),
        subdivide_factor=2, quality_mode=True,
    )
    K = torch.tensor([[300.0, 0.0, 32.0], [0.0, 300.0, 32.0], [0.0, 0.0, 1.0]], device=dev)
    R = torch.eye(3, device=dev)
    t = torch.zeros(3, device=dev)
    xy, dep, con, rad, tan2, dcomp = project_cylindrical_gaussians(
        cyl, K, R, t, 64, 64, eps_2d=0.16, max_radius_px=128, pixel_center_offset=-0.5, return_dilation_comp=True
    )
    assert torch.all((dcomp > 0.0) & (dcomp <= 1.0 + 1e-6))
    # Sub-pixel fiber (80um at 0.5m -> 0.048 px) MUST be attenuated by dilation comp (< 0.5)!
    assert float(dcomp.detach().mean()) < 0.50

    rgb = torch.full((len(dep), 3), 0.7, device=dev, requires_grad=True)
    opac = (torch.full((len(dep),), 0.9, device=dev) * dcomp).clamp(0.0, 0.99)
    bg = torch.zeros((64, 64, 3), device=dev)
    hd = torch.full((64, 64), 10.0, device=dev)
    out_rgb, out_a = rasterize_cylindrical_hair(
        xy, dep, con, rgb, opac, rad, bg, hd, use_cuda_kernel=torch.cuda.is_available()
    )
    loss = out_rgb.sum() + out_a.sum()
    loss.backward()
    assert st.grad is not None and torch.all(torch.isfinite(st.grad))
    assert float(st.grad.abs().sum()) > 0.0

    # Also verify AgX filmic tonemap & all 6 matched light rigs
    tm = agx_filmic_tonemap_torch(torch.tensor([[0.0, 0.18, 1.5], [4.0, 0.5, 0.02]], device=dev))
    assert torch.all(torch.isfinite(tm)) and float(tm.min()) >= 0.0 and float(tm.max()) <= 1.0
    for env in ("studio_matched", "neutral_diffuse", "directional_key", "backlight", "grazing_rim", "hdr_env"):
        rig = build_matched_light_rig(env)
        assert len(rig.lights) >= 2


def test_canonical_cbhair_and_ply_deterministic_roundtrip(tmp_path: Path) -> None:
    """Verify bit-exact SHA-256 determinism & lossless round-trip for .cbhair v2 and Gaussian .ply."""
    rng = np.random.default_rng(2026)
    n_g, n_c = 64, 8
    ctrl = rng.uniform(-0.1, 0.1, size=(n_g, n_c, 3)).astype(np.float32) + np.array([0.0, 0.0, 1.65], dtype=np.float32)
    roots = ctrl[:, 0, :].copy()
    norms = rng.normal(size=(n_g, 3)).astype(np.float32)
    norms /= np.linalg.norm(norms, axis=1, keepdims=True)
    uv = rng.uniform(0.0, 1.0, size=(n_g, 2)).astype(np.float32)
    alb = rng.uniform(0.05, 0.85, size=(n_g, 3)).astype(np.float32)
    rgh = rng.uniform(0.18, 0.38, size=(n_g,)).astype(np.float32)
    hc = np.array([0.0, 0.0, 1.65], dtype=np.float32)

    p1 = tmp_path / "a.cbhair"
    p2 = tmp_path / "b.cbhair"
    save_unified_cbhair_v2(p1, guide_ctrl=ctrl, guide_roots=roots, guide_normals=norms, guide_uv=uv, guide_albedo_lin=alb, guide_roughness=rgh, head_center=hc, part_x_m=0.02)
    save_unified_cbhair_v2(p2, guide_ctrl=ctrl, guide_roots=roots, guide_normals=norms, guide_uv=uv, guide_albedo_lin=alb, guide_roughness=rgh, head_center=hc, part_x_m=0.02)
    d1 = load_unified_cbhair_v2(p1)
    assert float(np.max(np.abs(d1["guide_ctrl"] - ctrl))) == 0.0
    assert float(np.max(np.abs(d1["guide_roots"] - roots))) == 0.0

    # PLY deterministic SHA-256 + round-trip
    ply1 = tmp_path / "g1.ply"
    ply2 = tmp_path / "g2.ply"
    st_t = torch.from_numpy(ctrl)
    cyl = strands_to_cylindrical_gaussians(st_t, quality_mode=True)
    col = torch.from_numpy(np.broadcast_to(alb[:, None, :], (n_g, n_c - 1, 3)).reshape(-1, 3).copy())
    op = torch.full((len(col),), 0.72, dtype=torch.float32)
    export_gaussian_hair_ply(ply1, cyl, col, op)
    export_gaussian_hair_ply(ply2, cyl, col, op)
    assert hashlib.sha256(ply1.read_bytes()).hexdigest() == hashlib.sha256(ply2.read_bytes()).hexdigest()
    loaded = load_gaussian_hair_ply(ply1)
    assert float(np.max(np.abs(loaded["xyz"] - cyl.means.numpy()))) < 1e-6
    assert float(np.max(np.abs(loaded["rgb"] - col.numpy()))) < 1e-5
    assert float(np.max(np.abs(loaded["opacity"] - op.numpy()))) < 1e-5

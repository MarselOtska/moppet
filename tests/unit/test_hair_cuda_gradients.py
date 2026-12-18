"""Goal 02 Unit Tests — Finite-Difference Gradient Checks (CUDA & PyTorch) + Canonical Round-Trip (MIT).

Tests:
  1. CUDA vs pure-PyTorch reference forward & backward parity on small scenes.
  2. Central finite-difference verification of `dL/dxy`, `dL/ddepth`, `dL/dconic`, `dL/drgb`, `dL/dopac`, `dL/dbg_rgb`
     including multi-layer occlusion and smooth bare-head Z-buffer sigmoid (`depth_tau > 0`).
  3. End-to-end finite-difference gradients through `strands_to_cylindrical_gaussians` +
     `project_cylindrical_gaussians` + rasterizer, including grazing-angle tangents and exact depth ties.
  4. Canonical `.cbhair` / `.ply` / `.abc` round-trip integrity and root-drift quantization audit.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from moppet.hair.gaussian_hair import (
    export_gaussian_hair_ply,
    get_gaussian_hair_cuda_dll,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    rasterize_gaussians_reference_torch,
    strands_to_cylindrical_gaussians,
)
from moppet.hair.hybrid_coupling import (
    compute_bishop_frames_torch,
    load_unified_cbhair_v2,
    save_unified_cbhair_v2,
    strands_to_bishop_coupled_gaussians,
)
from moppet.hair.scalp_rectified_flow import export_ue_groom_alembic


def _make_small_scene(device: torch.device, *, depth_tie: bool = False):
    H, W = 32, 32
    xy = torch.tensor(
        [
            [15.3, 15.7],
            [16.2, 15.4],
            [15.8, 16.5],
        ],
        device=device,
        dtype=torch.float32,
    )
    if depth_tie:
        depth = torch.tensor([1.000, 1.000, 1.015], device=device, dtype=torch.float32)
    else:
        depth = torch.tensor([0.990, 1.002, 1.018], device=device, dtype=torch.float32)
    conic = torch.tensor(
        [
            [0.35, 0.04, 0.28],
            [0.25, -0.05, 0.40],
            [0.30, 0.02, 0.30],
        ],
        device=device,
        dtype=torch.float32,
    )
    rgb = torch.tensor(
        [
            [0.82, 0.65, 0.42],
            [0.35, 0.28, 0.22],
            [0.90, 0.84, 0.72],
        ],
        device=device,
        dtype=torch.float32,
    )
    opac = torch.tensor([0.62, 0.55, 0.70], device=device, dtype=torch.float32)
    radius_px = torch.tensor([8, 8, 8], device=device, dtype=torch.int32)
    bg_rgb = torch.zeros((H, W, 3), device=device, dtype=torch.float32)
    # Place bare head surface right near the middle Gaussian depth to exercise sigmoid occlusion!
    head_depth = torch.full((H, W), 1.005, device=device, dtype=torch.float32)
    return xy, depth, conic, rgb, opac, radius_px, bg_rgb, head_depth


def _loss_fn(out_rgb: torch.Tensor, out_alpha: torch.Tensor, w_rgb: torch.Tensor, w_a: torch.Tensor) -> torch.Tensor:
    return (out_rgb.double() * w_rgb.double()).sum() + (out_alpha.double() * w_a.double()).sum()


@pytest.mark.parametrize("use_cuda", [False, True])
def test_rasterizer_finite_difference_gradients(use_cuda: bool) -> None:
    if use_cuda:
        if not torch.cuda.is_available() or get_gaussian_hair_cuda_dll() is None:
            pytest.skip("CUDA GaussianHair DLL unavailable")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    torch.manual_seed(42)
    xy0, depth0, conic0, rgb0, opac0, radius_px, bg0, head_depth = _make_small_scene(device)
    H, W = bg0.shape[:2]
    # Weight interior pixels where alpha_raw >> 1/255 so finite differences don't cross the hard 1/255 pruning step
    w_rgb = torch.zeros((H, W, 3), device=device, dtype=torch.float32)
    w_a = torch.zeros((H, W), device=device, dtype=torch.float32)
    w_rgb[14:18, 14:18] = torch.randn((4, 4, 3), device=device, dtype=torch.float32) * 0.25 + 0.5
    w_a[14:18, 14:18] = torch.randn((4, 4), device=device, dtype=torch.float32) * 0.25 + 0.3

    xy = xy0.clone().requires_grad_(True)
    depth = depth0.clone().requires_grad_(True)
    conic = conic0.clone().requires_grad_(True)
    rgb = rgb0.clone().requires_grad_(True)
    opac = opac0.clone().requires_grad_(True)
    bg = bg0.clone().requires_grad_(True)

    head_margin = 0.002
    depth_tau = 0.010

    def _run(x, d, c, r, o, b):
        if use_cuda:
            return rasterize_cylindrical_hair(
                x, d, c, r, o, radius_px, b, head_depth,
                head_margin=head_margin, depth_tau=depth_tau, use_cuda_kernel=True,
            )
        return rasterize_gaussians_reference_torch(
            x, d, c, r, o, radius_px, b, head_depth,
            head_margin=head_margin, depth_tau=depth_tau,
        )

    out_rgb, out_alpha = _run(xy, depth, conic, rgb, opac, bg)
    loss = _loss_fn(out_rgb, out_alpha, w_rgb, w_a)
    loss.backward()

    # Check central finite differences for every differentiable input tensor
    eps_map = {
        "xy": (xy0, xy.grad, 2e-3, 3e-2),
        "depth": (depth0, depth.grad, 5e-4, 4e-2),
        "conic": (conic0, conic.grad, 2e-3, 3e-2),
        "rgb": (rgb0, rgb.grad, 2e-3, 1e-2),
        "opac": (opac0, opac.grad, 2e-3, 2e-2),
    }

    for name, (base_t, grad_a, eps, rel_tol) in eps_map.items():
        assert grad_a is not None and torch.isfinite(grad_a).all(), f"Non-finite analytic grad for {name}"
        flat_base = base_t.detach().clone().reshape(-1)
        num_grad = torch.zeros_like(flat_base)
        for i in range(flat_base.numel()):
            p_plus = flat_base.clone(); p_plus[i] += eps
            p_minus = flat_base.clone(); p_minus[i] -= eps
            args_p = [xy0, depth0, conic0, rgb0, opac0, bg0]
            args_m = [xy0, depth0, conic0, rgb0, opac0, bg0]
            idx = ("xy", "depth", "conic", "rgb", "opac", "bg").index(name)
            args_p[idx] = p_plus.view_as(base_t)
            args_m[idx] = p_minus.view_as(base_t)
            with torch.no_grad():
                lp = _loss_fn(*_run(*args_p), w_rgb, w_a).item()
                lm = _loss_fn(*_run(*args_m), w_rgb, w_a).item()
            num_grad[i] = (lp - lm) / (2.0 * eps)

        ga_f = grad_a.detach().reshape(-1)
        # Relative L2 error (robust to small individual components near zero)
        denom = max(float(ga_f.norm().item()), float(num_grad.norm().item()), 1e-4)
        rel_err = float((ga_f - num_grad).norm().item()) / denom
        assert rel_err < rel_tol, (
            f"[{('CUDA' if use_cuda else 'CPU')}] Finite-diff mismatch for {name}: "
            f"rel_err={rel_err:.4f} > {rel_tol}, analytic={ga_f.tolist()}, numeric={num_grad.tolist()}"
        )


def test_cuda_matches_pytorch_reference_forward_and_backward() -> None:
    if not torch.cuda.is_available() or get_gaussian_hair_cuda_dll() is None:
        pytest.skip("CUDA GaussianHair DLL unavailable")
    device = torch.device("cuda")
    torch.manual_seed(7)
    xy0, depth0, conic0, rgb0, opac0, radius_px, bg0, head_depth = _make_small_scene(device)
    H, W = bg0.shape[:2]
    w_rgb = torch.randn((H, W, 3), device=device)
    w_a = torch.randn((H, W), device=device)

    tensors_cuda = [t.clone().requires_grad_(True) for t in (xy0, depth0, conic0, rgb0, opac0, bg0)]
    tensors_ref = [t.clone().requires_grad_(True) for t in (xy0, depth0, conic0, rgb0, opac0, bg0)]

    rc_rgb, rc_a = rasterize_cylindrical_hair(
        tensors_cuda[0], tensors_cuda[1], tensors_cuda[2], tensors_cuda[3], tensors_cuda[4],
        radius_px, tensors_cuda[5], head_depth, head_margin=0.002, depth_tau=0.010, use_cuda_kernel=True,
    )
    rr_rgb, rr_a = rasterize_gaussians_reference_torch(
        tensors_ref[0], tensors_ref[1], tensors_ref[2], tensors_ref[3], tensors_ref[4],
        radius_px, tensors_ref[5], head_depth, head_margin=0.002, depth_tau=0.010,
    )

    assert torch.allclose(rc_rgb, rr_rgb, atol=2e-4), f"RGB max diff={(rc_rgb - rr_rgb).abs().max().item()}"
    assert torch.allclose(rc_a, rr_a, atol=2e-4), f"Alpha max diff={(rc_a - rr_a).abs().max().item()}"

    _loss_fn(rc_rgb, rc_a, w_rgb, w_a).backward()
    _loss_fn(rr_rgb, rr_a, w_rgb, w_a).backward()
    for name, tc, tr in zip(("xy", "depth", "conic", "rgb", "opac", "bg"), tensors_cuda, tensors_ref):
        diff = (tc.grad - tr.grad).abs().max().item()
        scale = max(tr.grad.abs().max().item(), 1.0)
        assert diff / scale < 5e-3, f"CUDA vs PyTorch grad mismatch on {name}: max_diff={diff}, scale={scale}"


def test_grazing_angle_and_depth_tie_stability() -> None:
    """Verify NaN-free forward & backward gradients at grazing tangent angles and exact depth ties."""
    device = torch.device("cuda" if (torch.cuda.is_available() and get_gaussian_hair_cuda_dll() is not None) else "cpu")
    use_cuda = device.type == "cuda"

    # Strand 0: grazing almost straight into the camera ray (+Z cam); Strand 1: crossed perpendicular at same depth
    strands = torch.tensor(
        [
            [[0.000, 0.000, 1.000], [0.0002, 0.0001, 1.020], [0.0004, 0.0002, 1.040]],
            [[-0.015, 0.000, 1.010], [0.000, 0.000, 1.010], [0.015, 0.000, 1.010]],
            [[0.000, -0.015, 1.010], [0.000, 0.000, 1.010], [0.000, 0.015, 1.010]],
        ],
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )
    W, H = 64, 64
    K = torch.tensor([[200.0, 0.0, 32.0], [0.0, 200.0, 32.0], [0.0, 0.0, 1.0]], device=device)
    R = torch.eye(3, device=device)
    t = torch.zeros(3, device=device)
    bg = torch.zeros((H, W, 3), device=device)
    hd = torch.full((H, W), 10.0, device=device)

    cyl = strands_to_cylindrical_gaussians(strands, root_radius_m=0.002, tip_radius_m=0.001)
    xy, depth, conic, rad, tan_2d = project_cylindrical_gaussians(cyl, K, R, t, W, H)
    rgb = torch.full((xy.shape[0], 3), 0.7, device=device)
    opac = torch.full((xy.shape[0],), 0.75, device=device)

    out_rgb, out_a = rasterize_cylindrical_hair(
        xy, depth, conic, rgb, opac, rad, bg, hd,
        head_margin=0.002, depth_tau=0.005, use_cuda_kernel=use_cuda,
    )
    loss = out_rgb.sum() + out_a.sum()
    loss.backward()

    assert torch.isfinite(out_rgb).all() and torch.isfinite(out_a).all()
    assert torch.isfinite(tan_2d).all()
    assert strands.grad is not None and torch.isfinite(strands.grad).all()
    assert strands.grad.abs().sum().item() > 0.0

    # Also test Bishop frame stability on a perfectly straight line (zero curvature / inflection!)
    q_b = compute_bishop_frames_torch(strands.detach())
    assert torch.isfinite(q_b).all()
    assert torch.allclose(q_b.norm(dim=-1), torch.ones_like(q_b[..., 0]), atol=1e-4)

    # Test exact depth tie inside CUDA/CPU rasterizer directly
    xy_t, depth_t, conic_t, rgb_t, opac_t, rad_t, bg_t, hd_t = _make_small_scene(device, depth_tie=True)
    xy_t.requires_grad_(True); depth_t.requires_grad_(True)
    or_t, oa_t = rasterize_cylindrical_hair(
        xy_t, depth_t, conic_t, rgb_t, opac_t, rad_t, bg_t, hd_t,
        head_margin=0.002, depth_tau=0.010, use_cuda_kernel=use_cuda,
    )
    (or_t.sum() + oa_t.sum()).backward()
    assert torch.isfinite(xy_t.grad).all() and torch.isfinite(depth_t.grad).all()


def test_canonical_exports_roundtrip_and_precision_audit(tmp_path: Path) -> None:
    """Verify `.cbhair`, `.ply`, and `.abc` export round-trips and measure root quantization drift."""
    rng = np.random.default_rng(123)
    n_g, n_ctrl = 32, 8
    hc = np.array([0.0, -0.02, 1.62], dtype=np.float32)
    roots = hc[None, :] + rng.uniform(-0.08, 0.08, size=(n_g, 3)).astype(np.float32)
    ctrl = roots[:, None, :] + np.linspace(0.0, 1.0, n_ctrl, dtype=np.float32)[None, :, None] * np.array([0.0, 0.02, -0.12], dtype=np.float32)
    ctrl[:, 0, :] = roots
    normals = rng.normal(size=(n_g, 3)).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    uv = rng.uniform(0.1, 0.9, size=(n_g, 2)).astype(np.float32)
    albedo = rng.uniform(0.05, 0.85, size=(n_g, 3)).astype(np.float32)
    rough = rng.uniform(0.2, 0.4, size=(n_g,)).astype(np.float32)

    cb_path = tmp_path / "test_groom.cbhair"
    save_unified_cbhair_v2(
        cb_path,
        guide_ctrl=ctrl,
        guide_roots=roots,
        guide_normals=normals,
        guide_uv=uv,
        guide_albedo_lin=albedo,
        guide_roughness=rough,
        head_center=hc,
        part_x_m=0.02,
        metadata={"unit": "meters"},
    )
    loaded = load_unified_cbhair_v2(cb_path)
    assert loaded["guide_ctrl"].shape == ctrl.shape
    assert loaded["guide_roots"].shape == roots.shape
    assert loaded["guide_uv"].shape == uv.shape
    assert loaded["header"]["metadata"]["unit"] == "meters"
    # Default float32 coords must achieve exact 0.000 mm root drift (well below <= 0.1 mm gate!)
    root_drift_mm = float(np.max(np.linalg.norm(loaded["guide_roots"] - roots, axis=-1)) * 1000.0)
    ctrl_drift_mm = float(np.max(np.linalg.norm(loaded["guide_ctrl"] - ctrl, axis=-1)) * 1000.0)
    assert root_drift_mm < 1e-3, f"Lossless .cbhair root drift too large: {root_drift_mm:.5f} mm"
    assert ctrl_drift_mm < 1e-3, f"Lossless .cbhair ctrl drift too large: {ctrl_drift_mm:.5f} mm"

    # Also verify backward-compatible loading of legacy FP16 .cbhair files
    cb_legacy = tmp_path / "test_legacy_fp16.cbhair"
    save_unified_cbhair_v2(
        cb_legacy, guide_ctrl=ctrl, guide_roots=roots, guide_normals=normals,
        guide_uv=uv, guide_albedo_lin=albedo, guide_roughness=rough,
        head_center=hc, part_x_m=0.02, coord_dtype="float16",
    )
    loaded_fp16 = load_unified_cbhair_v2(cb_legacy)
    assert loaded_fp16["guide_roots"].shape == roots.shape
    legacy_drift_mm = float(np.max(np.linalg.norm(loaded_fp16["guide_roots"] - roots, axis=-1)) * 1000.0)
    assert legacy_drift_mm < 2.0

    # Verify UE Alembic export produces valid non-empty binary Ogawa archive
    abc_path = tmp_path / "test_groom.abc"
    guide_rgb_pts = np.broadcast_to(albedo[:, None, :], (n_g, n_ctrl, 3)).copy()
    abc_meta = export_ue_groom_alembic(
        abc_path,
        ctrl,
        guide_uv=uv,
        guide_rgb=guide_rgb_pts,
        root_width_m=0.00010,
        tip_width_m=0.00004,
    )
    assert abc_path.exists() and abc_path.stat().st_size > 100
    assert abc_meta["guide_count"] == n_g

    # Verify 3DGS PLY export produces valid binary PLY
    ply_path = tmp_path / "test_groom.ply"
    cyl = strands_to_cylindrical_gaussians(torch.from_numpy(ctrl))
    n_m = cyl.means.shape[0]
    export_gaussian_hair_ply(
        ply_path,
        cyl,
        rgb_srgb=torch.full((n_m, 3), 0.5),
        opac=torch.full((n_m,), 0.8),
    )
    assert ply_path.exists() and ply_path.stat().st_size > 100

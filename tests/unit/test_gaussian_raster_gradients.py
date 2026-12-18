"""Gradient checks of the Gaussian hair rasteriser.

1. The PyTorch reference is checked against central finite differences in float64 on a scene built so
   that no hard cut-off (1/255 alpha, transmittance floor, footprint clip) is crossed: there the rendered
   image is a smooth function of every input and finite differences are a valid oracle.
2. The hand-written CUDA backward pass is checked against the reference's autograd on stress scenes:
   the smooth scene, a grazing (strongly elongated) splat, splats at the head-occlusion boundary, and
   two splats at exactly the same depth.
"""

from __future__ import annotations

import math

import pytest
import torch

from moppet.hair.gaussian_hair import get_gaussian_hair_cuda_dll, rasterize_cylindrical_hair, rasterize_gaussians_reference_torch

HAS_KERNEL = torch.cuda.is_available() and get_gaussian_hair_cuda_dll() is not None
H = W = 16
MARGIN, TAU = 0.002, 0.004


def _conic(sigma_long: float, sigma_short: float, angle_deg: float) -> list[float]:
    """Inverse 2D covariance (a, b, c) of a splat with the given principal sigmas (px) and orientation."""
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    il, is_ = 1.0 / sigma_long**2, 1.0 / sigma_short**2
    return [c * c * il + s * s * is_, c * s * (il - is_), s * s * il + c * c * is_]


def _scene(kind: str, dtype=torch.float64, device="cpu") -> dict:
    hd_value = 0.80
    if kind == "smooth":       # three broad splats around the occlusion boundary; nothing is cut anywhere
        xy = [[6.3, 7.1], [9.6, 8.4], [8.2, 5.7]]
        depth = [hd_value + MARGIN - 1.5 * TAU, hd_value + MARGIN + 0.5 * TAU, hd_value + MARGIN - 0.2 * TAU]
        conic = [_conic(8.0, 7.0, 20.0), _conic(9.0, 8.0, -35.0), _conic(7.5, 7.5, 0.0)]
        opac = [0.55, 0.40, 0.30]
    elif kind == "grazing":    # a splat fifteen times longer than wide
        xy = [[7.7, 8.2], [8.9, 7.4]]
        depth = [0.50, 0.55]
        conic = [_conic(12.0, 0.8, 30.0), _conic(8.0, 8.0, 0.0)]
        opac = [0.60, 0.35]
    elif kind == "occlusion":  # splats exactly at, just in front of and just behind the head margin
        xy = [[5.0, 8.0], [8.0, 8.0], [11.0, 8.0]]
        depth = [hd_value + MARGIN, hd_value + MARGIN - TAU, hd_value + MARGIN + TAU]
        conic = [_conic(6.0, 6.0, 0.0)] * 3
        opac = [0.5, 0.5, 0.5]
    elif kind == "depth_tie":  # two different colours at exactly the same depth
        xy = [[7.0, 8.0], [9.0, 8.0]]
        depth = [0.60, 0.60]
        conic = [_conic(6.0, 5.0, 10.0), _conic(5.0, 6.0, -10.0)]
        opac = [0.5, 0.4]
    else:
        raise ValueError(kind)
    n = len(xy)
    g = torch.Generator().manual_seed(11)
    t = lambda a: torch.tensor(a, dtype=dtype, device=device)
    return {
        "xy": t(xy), "depth": t(depth), "conic": t(conic), "opac": t(opac),
        "rgb": torch.rand(n, 3, generator=g).to(dtype=dtype, device=device),
        "bg": torch.rand(H, W, 3, generator=g).to(dtype=dtype, device=device),
        "radius": torch.full((n,), 40, dtype=torch.int32, device=device),
        "hd": torch.full((H, W), hd_value, dtype=dtype, device=device),
        "w_rgb": torch.randn(H, W, 3, generator=g).to(dtype=dtype, device=device),
        "w_alpha": torch.randn(H, W, generator=g).to(dtype=dtype, device=device),
    }


GRAD_INPUTS = ("xy", "depth", "conic", "rgb", "opac", "bg")


def _loss(s: dict, fn, **kw) -> torch.Tensor:
    img, alpha = fn(s["xy"], s["depth"], s["conic"], s["rgb"], s["opac"], s["radius"], s["bg"], s["hd"], head_margin=MARGIN, depth_tau=TAU, **kw)
    return (img * s["w_rgb"]).sum() + (alpha * s["w_alpha"]).sum()


def test_reference_rasteriser_gradients_match_finite_differences_where_the_image_is_smooth() -> None:
    s = _scene("smooth")
    for k in GRAD_INPUTS:
        s[k].requires_grad_(True)
    analytic = dict(zip(GRAD_INPUTS, torch.autograd.grad(_loss(s, rasterize_gaussians_reference_torch), [s[k] for k in GRAD_INPUTS])))

    eps = 1e-6
    with torch.no_grad():
        for k in GRAD_INPUTS:
            flat = s[k].view(-1)
            picks = range(flat.numel()) if flat.numel() <= 12 else range(0, flat.numel(), max(1, flat.numel() // 12))
            for i in picks:
                old = flat[i].item()
                flat[i] = old + eps
                up = _loss(s, rasterize_gaussians_reference_torch).item()
                flat[i] = old - eps
                dn = _loss(s, rasterize_gaussians_reference_torch).item()
                flat[i] = old
                fd = (up - dn) / (2 * eps)
                assert analytic[k].view(-1)[i].item() == pytest.approx(fd, rel=2e-5, abs=2e-7), (k, i)
    assert analytic["depth"].abs().max().item() > 1e-3          # the occlusion sigmoid really is in play


@pytest.mark.skipif(not HAS_KERNEL, reason="needs the compiled CUDA rasteriser")
@pytest.mark.parametrize("kind", ["smooth", "grazing", "occlusion"])
def test_cuda_backward_matches_the_reference_on_stress_scenes(kind: str) -> None:
    ref = _scene(kind, dtype=torch.float32, device="cuda")
    cud = {k: v.clone() for k, v in ref.items()}
    for s in (ref, cud):
        for k in GRAD_INPUTS:
            s[k].requires_grad_(True)

    l_ref = _loss(ref, rasterize_gaussians_reference_torch)
    l_cud = _loss(cud, rasterize_cylindrical_hair)
    g_ref = torch.autograd.grad(l_ref, [ref[k] for k in GRAD_INPUTS])
    g_cud = torch.autograd.grad(l_cud, [cud[k] for k in GRAD_INPUTS])

    assert l_cud.item() == pytest.approx(l_ref.item(), rel=1e-4, abs=1e-4)
    for name, a, b in zip(GRAD_INPUTS, g_cud, g_ref):
        scale = b.abs().max().item()
        assert torch.isfinite(a).all(), name
        assert (a - b).abs().max().item() <= 2e-3 * scale + 1e-4, (kind, name, (a - b).abs().max().item(), scale)


@pytest.mark.skipif(not HAS_KERNEL, reason="needs the compiled CUDA rasteriser")
def test_splats_at_exactly_the_same_depth_give_the_same_coverage_in_both_implementations_and_a_repeatable_image() -> None:
    s = _scene("depth_tie", dtype=torch.float32, device="cuda")
    args = (s["xy"], s["depth"], s["conic"], s["rgb"], s["opac"], s["radius"], s["bg"], s["hd"])

    img_ref, a_ref = rasterize_gaussians_reference_torch(*args, head_margin=MARGIN, depth_tau=TAU)
    img_1, a_1 = rasterize_cylindrical_hair(*args, head_margin=MARGIN, depth_tau=TAU)
    img_2, a_2 = rasterize_cylindrical_hair(*args, head_margin=MARGIN, depth_tau=TAU)

    # Coverage does not depend on the order of two splats; colour does, so only repeatability is required of it.
    assert (a_1 - a_ref).abs().max().item() < 1e-5
    assert torch.equal(img_1, img_2) and torch.equal(a_1, a_2)

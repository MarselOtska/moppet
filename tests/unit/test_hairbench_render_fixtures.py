"""Analytic fixtures for the Gaussian hair rasteriser: compositing, head occlusion and the pixel convention.

Each scene is small enough to compute by hand. The same scenes run through the CUDA kernel (when present)
and the PyTorch reference, which must agree.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from moppet.hair.gaussian_hair import get_gaussian_hair_cuda_dll, rasterize_cylindrical_hair
from moppet.hairbench.camera import Camera
from moppet.hairbench.render import CoverageSettings, render_strand_coverage

BACKENDS = ["reference"] + (["cuda"] if torch.cuda.is_available() and get_gaussian_hair_cuda_dll() is not None else [])
FAR = 10.0


def _raster(backend: str, xy, depth, conic, rgb, opac, radius, bg, head_depth, **kw):
    dev = torch.device("cuda" if backend == "cuda" else "cpu")
    t = lambda a, d=torch.float32: torch.as_tensor(np.asarray(a), dtype=d, device=dev)
    img, alpha = rasterize_cylindrical_hair(
        t(xy), t(depth), t(conic), t(rgb), t(opac), t(radius, torch.int32), t(bg), t(head_depth),
        use_cuda_kernel=(backend == "cuda"), **kw,
    )
    return img.detach().cpu().numpy(), alpha.detach().cpu().numpy()


def _wide_conic(n: int, sigma_px: float = 40.0) -> np.ndarray:
    return np.tile(np.array([[1.0 / sigma_px**2, 0.0, 1.0 / sigma_px**2]], np.float32), (n, 1))


@pytest.mark.parametrize("backend", BACKENDS)
def test_two_overlapping_splats_composite_front_to_back(backend: str) -> None:
    h = w = 32
    bg = np.zeros((h, w, 3), np.float32)
    bg[..., 2] = 1.0                                             # blue background
    # Both splats are centred on the sampling position of pixel (16, 16) and are so wide that G = 1 there.
    xy = [[16.0, 16.0], [16.0, 16.0]]
    depth = [0.9, 0.5]                                           # the second splat is nearer
    rgb = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]                     # far = red, near = green
    opac = [0.5, 0.4]

    img, alpha = _raster(backend, xy, depth, _wide_conic(2), rgb, opac, [30, 30], bg, np.full((h, w), FAR, np.float32))

    # Near (green, 0.4) first: C = 0.4*green + 0.6*0.5*red + 0.6*0.5*blue ; alpha = 1 - 0.6*0.5.
    assert alpha[16, 16] == pytest.approx(0.7, abs=2e-3)
    np.testing.assert_allclose(img[16, 16], [0.30, 0.40, 0.30], atol=2e-3)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_splat_behind_the_head_is_hidden_and_one_at_the_margin_is_half_visible(backend: str) -> None:
    h = w = 32
    bg = np.zeros((h, w, 3), np.float32)
    head = np.full((h, w), 0.80, np.float32)                     # head surface 0.8 m from the camera
    margin, tau = 0.002, 0.001
    one = lambda z: _raster(backend, [[16.0, 16.0]], [z], _wide_conic(1), [[1.0, 1.0, 1.0]], [0.8], [30], bg, head, head_margin=margin, depth_tau=tau)[1][16, 16]

    assert one(0.70) == pytest.approx(0.8, abs=2e-3)             # well in front of the head
    assert one(0.80 + margin) == pytest.approx(0.4, abs=2e-3)    # exactly at the margin: sigmoid(0) = 0.5
    assert one(0.80 + margin + 9 * tau) == 0.0                   # behind the head


@pytest.mark.parametrize("backend", BACKENDS)
def test_the_rasteriser_samples_integer_coordinates_so_callers_must_shift_by_half_a_pixel(backend: str) -> None:
    h = w = 33
    bg = np.zeros((h, w, 3), np.float32)
    conic = np.array([[1.0 / 9.0, 0.0, 1.0 / 9.0]], np.float32)  # isotropic, sigma 3 px

    _, alpha = _raster(backend, [[16.0, 16.0]], [0.5], conic, [[1.0, 1.0, 1.0]], [0.9], [14], bg, np.full((h, w), FAR, np.float32))

    jj, ii = np.mgrid[0:h, 0:w]
    cu, cv = (alpha * ii).sum() / alpha.sum(), (alpha * jj).sum() / alpha.sum()
    # The peak sits on pixel index 16, whose centre is 16.5 in continuous image coordinates.
    assert (cu, cv) == pytest.approx((16.0, 16.0), abs=1e-3)
    assert alpha[16, 16] == alpha.max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_rendered_fibre_is_centred_on_its_camera_projection_in_continuous_image_coordinates() -> None:
    cam = Camera(K=np.array([[900.0, 0, 48.0], [0, 900.0, 48.0], [0, 0, 1.0]]), R=np.eye(3), t=np.zeros(3), width=96, height=96)
    # A short fibre along the camera's y axis whose midpoint projects to (52.3, 41.7).
    z = 0.6
    mid = np.array([(52.3 - 48.0) / 900.0 * z, (41.7 - 48.0) / 900.0 * z, z])
    strands = np.stack([mid - [0, 0.0004, 0], mid + [0, 0.0004, 0]])[None].astype(np.float32)
    far = np.full((96, 96), FAR, np.float32)

    out = render_strand_coverage(strands, cam, far, settings=CoverageSettings())
    legacy = render_strand_coverage(strands, cam, far, settings=CoverageSettings(pixel_center_offset=0.0))

    def centroid(alpha: np.ndarray) -> tuple[float, float]:
        jj, ii = np.mgrid[0:96, 0:96]
        return float((alpha * (ii + 0.5)).sum() / alpha.sum()), float((alpha * (jj + 0.5)).sum() / alpha.sum())

    assert out["alpha"].shape == (96, 96) and out["alpha"].max() > 0.2
    assert centroid(out["alpha"]) == pytest.approx((52.3, 41.7), abs=0.03)
    assert centroid(legacy["alpha"]) == pytest.approx((52.8, 42.2), abs=0.03)     # half a pixel late


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_coverage_render_returns_an_8_bit_image_composited_over_the_given_background() -> None:
    cam = Camera(K=np.array([[900.0, 0, 48.0], [0, 900.0, 48.0], [0, 0, 1.0]]), R=np.eye(3), t=np.zeros(3), width=96, height=96)
    strands = np.array([[[0.0, -0.01, 0.6], [0.0, 0.0, 0.6], [0.0, 0.01, 0.6]]], np.float32)
    bg = np.zeros((96, 96, 3), np.uint8)
    bg[..., 0] = 200

    out = render_strand_coverage(strands, cam, np.full((96, 96), FAR, np.float32), settings=CoverageSettings(color=(1.0, 1.0, 1.0)), background_rgb=bg)

    assert out["rgb"].dtype == np.uint8 and out["rgb"].shape == (96, 96, 3)
    assert tuple(out["rgb"][5, 5]) == (200, 0, 0)                       # untouched background
    assert out["rgb"][48, 48, 1] > 150                                  # white fibre over the red background
    assert math.isclose(float(out["alpha"][5, 5]), 0.0, abs_tol=1e-6)


def test_dilation_compensation_factor_is_the_footprint_ratio_before_and_after_dilation() -> None:
    from moppet.hairbench.render import dilation_opacity_factor

    eps = 0.22
    # Isotropic splat with variance 0.20 px^2 before dilation: after dilation 0.42. Footprint ratio 0.20 / 0.42.
    iso = torch.tensor([[1 / 0.42, 0.0, 1 / 0.42]])
    # A long thin fibre: variance 400 along, 0.09 across. Ratio ~ sqrt(0.09 / 0.31): one-dimensional thinning.
    thin = torch.tensor([[1 / 400.22, 0.0, 1 / 0.31]])
    # A splat that was already narrower than the dilation can explain keeps a small positive factor, never NaN.
    degenerate = torch.tensor([[1 / 0.22, 0.0, 1 / 0.22]])

    f = dilation_opacity_factor(torch.cat([iso, thin, degenerate]), eps)

    assert f[0].item() == pytest.approx(0.20 / 0.42, rel=1e-4)
    assert f[1].item() == pytest.approx(math.sqrt((400.0 * 0.09) / (400.22 * 0.31)), rel=1e-4)
    assert 0.0 <= f[2].item() < 1e-3 and torch.isfinite(f).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_with_compensation_a_thin_fibres_total_coverage_matches_its_physical_width() -> None:
    cam = Camera(K=np.array([[900.0, 0, 48.0], [0, 900.0, 48.0], [0, 0, 1.0]]), R=np.eye(3), t=np.zeros(3), width=96, height=96)
    z = 0.6
    # A straight vertical fibre through the image centre, 4 cm long, sampled every 1 mm.
    ys = np.linspace(-0.02, 0.02, 41)
    strands = np.stack([np.zeros_like(ys), ys, np.full_like(ys, z)], axis=1)[None].astype(np.float32)
    far = np.full((96, 96), FAR, np.float32)
    radius_m = 0.00010                                             # 0.1 mm fibre radius: 0.3 px wide at this distance
    width_px = 2 * radius_m * 900.0 / z
    sigma_m = CoverageSettings.sigma_for_radius(radius_m, opacity=0.9)

    plain = render_strand_coverage(strands, cam, far, settings=CoverageSettings(root_sigma_m=sigma_m, tip_sigma_m=sigma_m))
    comp = render_strand_coverage(strands, cam, far, settings=CoverageSettings(root_sigma_m=sigma_m, tip_sigma_m=sigma_m, compensate_dilation=True))

    row_cov = lambda a: float(a["alpha"][40:56].sum(axis=1).mean())    # coverage per image row through the fibre's middle
    # Without compensation the 0.22 px^2 screen dilation makes this sub-pixel fibre cover far more than it should.
    assert row_cov(plain) > 2.0 * width_px
    assert row_cov(comp) == pytest.approx(width_px, rel=0.15)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_bishop_backend_draws_a_round_fibre_like_the_cylindrical_backend() -> None:
    from dataclasses import replace

    cam = Camera(K=np.array([[900.0, 0, 48.0], [0, 900.0, 48.0], [0, 0, 1.0]]), R=np.eye(3), t=np.zeros(3), width=96, height=96)
    ys = np.linspace(-0.02, 0.02, 41)
    # A gently curved fibre so the Bishop frame is actually transported along it.
    strands = np.stack([0.002 * np.sin(ys * 60.0), ys, 0.6 + 0.001 * np.cos(ys * 45.0)], axis=1)[None].astype(np.float32)
    far = np.full((96, 96), FAR, np.float32)
    phys = CoverageSettings.physical(0.00010, 0.00010)

    cyl = render_strand_coverage(strands, cam, far, settings=phys)["alpha"]
    bis = render_strand_coverage(strands, cam, far, settings=replace(phys, backend="bishop"))["alpha"]

    width_px = 2 * 0.00010 * 900.0 / 0.6
    row_cov = lambda a: float(a[40:56].sum(axis=1).mean())
    assert row_cov(bis) == pytest.approx(width_px, rel=0.15)
    assert row_cov(bis) == pytest.approx(row_cov(cyl), rel=0.05)
    assert float(np.abs(bis - cyl).max()) < 0.05


def _fibre(ys: np.ndarray, z: float) -> np.ndarray:
    return np.stack([np.zeros_like(ys), ys, np.full_like(ys, z)], axis=1)[None].astype(np.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_physical_coverage_of_a_fibre_thinner_than_the_engines_width_floor_matches_its_physical_width() -> None:
    cam = Camera(K=np.array([[900.0, 0, 48.0], [0, 900.0, 48.0], [0, 0, 1.0]]), R=np.eye(3), t=np.zeros(3), width=96, height=96)
    far = np.full((96, 96), FAR, np.float32)
    radius_m = 0.00003                       # a fine human hair: its sigma (17 um) is below the engine's 60 um floor
    width_px = 2 * radius_m * 900.0 / 0.6

    a = render_strand_coverage(_fibre(np.linspace(-0.02, 0.02, 41), 0.6), cam, far, settings=CoverageSettings.physical(radius_m, radius_m))["alpha"]

    assert float(a[40:56].sum(axis=1).mean()) == pytest.approx(width_px, rel=0.15)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_physical_coverage_of_a_fibre_with_long_segments_is_even_along_it_and_matches_its_physical_width() -> None:
    cam = Camera(K=np.array([[300.0, 0, 48.0], [0, 300.0, 48.0], [0, 0, 1.0]]), R=np.eye(3), t=np.zeros(3), width=96, height=96)
    far = np.full((96, 96), FAR, np.float32)
    radius_m = 0.00020
    width_px = 2 * radius_m * 300.0 / 0.6
    # Five points 40 mm apart: 20 px a segment here, 40 px in the supersampled pass. The engine caps a splat's
    # length at 12 mm and its tile radius at 36 px; either leaves gaps along such a strand.
    strands = _fibre(np.linspace(-0.08, 0.08, 5), 0.6)

    a = render_strand_coverage(strands, cam, far, settings=CoverageSettings.physical(radius_m, radius_m))["alpha"]

    rows = a[18:78].sum(axis=1)             # coverage per image row, away from the two ends
    assert float(rows.mean()) == pytest.approx(width_px, rel=0.15)
    assert float(rows.min()) > 0.93 * float(rows.max())


def test_segment_sigma_profile_follows_the_exponent_the_sample_position_and_a_per_point_scale() -> None:
    from moppet.hairbench.render import segment_sigma_profile

    legacy = segment_sigma_profile(1, 5, root_sigma_m=4.0, tip_sigma_m=0.0, exponent=1.0, at_midpoint=False)
    mid = segment_sigma_profile(1, 4, root_sigma_m=4.0, tip_sigma_m=0.0, exponent=2.0, at_midpoint=True)
    scale = np.array([[1.0, 1.0, 3.0, 3.0, 3.0], [2.0, 2.0, 2.0, 2.0, 2.0]])
    scaled = segment_sigma_profile(2, 4, root_sigma_m=1.0, tip_sigma_m=1.0, exponent=1.0, at_midpoint=True, point_scale=scale)

    assert legacy.tolist() == [[4.0, 3.0, 2.0, 1.0, 0.0]]                               # the engine samples t = j / (n - 1)
    assert mid[0] == pytest.approx([4.0 * (1 - t * t) for t in (0.125, 0.375, 0.625, 0.875)])
    assert scaled.tolist() == [[1.0, 2.0, 3.0, 3.0], [2.0, 2.0, 2.0, 2.0]]              # a segment takes the mean of its two points


def test_subdividing_a_strand_keeps_its_points_and_its_shape() -> None:
    from moppet.hairbench.render import subdivide_strands, subdivision_factors

    s = np.array([[[0.0, 0.0, 1.0], [0.0, 0.03, 1.0], [0.03, 0.03, 1.0]], [[0.0, 0.0, 1.0], [0.0, 0.001, 1.0], [0.001, 0.001, 1.0]]])
    cam = Camera(K=np.array([[1000.0, 0, 64.0], [0, 1000.0, 64.0], [0, 0, 1.0]]), R=np.eye(3), t=np.zeros(3), width=128, height=128)

    k = subdivision_factors(s, cam, max_segment_px=16.0)       # 30 px and 1 px segments
    fine = subdivide_strands(s[:1], 2)

    assert k.tolist() == [2, 1]
    assert fine.shape == (1, 5, 3)
    assert np.allclose(fine[0], [[0, 0, 1], [0, 0.015, 1], [0, 0.03, 1], [0.015, 0.03, 1], [0.03, 0.03, 1]])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_a_per_point_radius_scale_widens_the_drawn_fibre_in_proportion() -> None:
    cam = Camera(K=np.array([[900.0, 0, 48.0], [0, 900.0, 48.0], [0, 0, 1.0]]), R=np.eye(3), t=np.zeros(3), width=96, height=96)
    far = np.full((96, 96), FAR, np.float32)
    strands = _fibre(np.linspace(-0.02, 0.02, 41), 0.6)
    st = CoverageSettings.physical(0.00010, 0.00010)

    plain = render_strand_coverage(strands, cam, far, settings=st)["alpha"]
    wide = render_strand_coverage(strands, cam, far, settings=st, radius_scale=np.full((1, 41), 2.0))["alpha"]

    assert float(wide[40:56].sum()) == pytest.approx(2.0 * float(plain[40:56].sum()), rel=0.08)

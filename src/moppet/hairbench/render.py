"""Benchmark renders of a groom through the Gaussian rasteriser.

``render_strand_coverage`` draws strands with one fixed colour, one fixed opacity and a fixed width profile,
occluded by the bare head's depth. It measures where hair is, with nothing fitted per view.

Pixel convention: the rasteriser evaluates a splat at integer coordinates, while cameras, Blender renders
and the bare-head depth use continuous image coordinates with pixel centres at +0.5 (see
``hairbench.camera``). The projected positions are therefore shifted by ``pixel_center_offset`` (0.5) before
rasterising; 0.0 reproduces the legacy half-pixel-late behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from moppet.hairbench.camera import Camera


@dataclass(frozen=True)
class CoverageSettings:
    """Width, opacity and occlusion of the coverage render. Defaults: the legacy Track 2 width profile with a
    fixed opacity; calibrating these to physical fibre coverage is /goal 02 and /goal 12 work."""

    root_sigma_m: float = 0.00040
    tip_sigma_m: float = 0.00017
    length_scale: float = 0.64
    max_sigma_m: float = 0.0017
    opacity: float = 0.90
    head_margin_m: float = 0.0020
    depth_tau_m: float = 0.0024
    pixel_center_offset: float = 0.5
    color: tuple[float, float, float] = (0.75, 0.75, 0.75)
    label: str = "coverage-v0 (legacy Track 2 width, fixed opacity 0.90)"
    screen_dilation_px2: float = 0.22
    compensate_dilation: bool = False
    supersample: int = 1
    backend: str = "cylindrical"        # "cylindrical" (Track 2 splats) or "bishop" (Track 3 frame-transported ribbons)
    ribbon_aspect: float = 1.0          # Bishop only: cross-section aspect; 1.0 is a round fibre
    taper_exponent: float = 1.35        # width = root (1 - t^p) + tip t^p. The Gaussian tracks use 1.35, the Cycles curves 1.55
    taper_at_segment_midpoint: bool = False   # False: t = j / (n - 1) per segment, as the Gaussian tracks do
    min_sigma_m: float | None = None    # None: the engine's floor (60 um), which is wider than a physical fibre's sigma
    max_splat_length_m: float | None = None   # None: the engine's cap (12 mm, Bishop 14 mm), which leaves gaps on long segments
    max_segment_px: float | None = None       # subdivide strands until no segment is longer on screen; None: as given.
    #                                           A splat's tile radius is capped at 36 px, so 3.35 * length_scale * segment must stay below it.

    @classmethod
    def physical(cls, root_radius_m: float, tip_radius_m: float, *, opacity: float = 0.90, supersample: int = 2) -> "CoverageSettings":
        """Coverage of fibres with physical radii: calibrated width, dilation-compensated, supersampled.

        Compensation makes an isolated sub-pixel fibre cover its true width; supersampling halves the
        outward blur that the per-splat dilation still adds at the edge of a dense lock.
        """
        return cls(
            root_sigma_m=cls.sigma_for_radius(root_radius_m, opacity=opacity),
            tip_sigma_m=cls.sigma_for_radius(tip_radius_m, opacity=opacity),
            max_sigma_m=max(0.0017, 4.0 * cls.sigma_for_radius(root_radius_m, opacity=opacity)),
            opacity=opacity, compensate_dilation=True, supersample=supersample,
            min_sigma_m=1.0e-7, max_splat_length_m=1.0e3, max_segment_px=16.0,
            label=f"coverage-v2 (physical radius {root_radius_m * 1e3:.3f}->{tip_radius_m * 1e3:.3f} mm, compensated, {supersample}x supersampled, no width floor, length cap or tile truncation)",
        )

    def with_engine_clamps(self) -> "CoverageSettings":
        """These settings drawn as the Gaussian tracks draw them: 60 um width floor, 12 mm length cap, 36 px tile radius."""
        from dataclasses import replace

        return replace(self, min_sigma_m=None, max_splat_length_m=None, max_segment_px=None)

    @staticmethod
    def sigma_for_radius(radius_m: float, *, opacity: float = 0.90, length_scale: float = 0.64) -> float:
        """Across-fibre sigma whose total coverage equals an opaque fibre of ``radius_m``.

        A strand is a chain of splats spaced one segment apart with along-strand sigma
        ``length_scale * segment``; their overlap multiplies the centre-line opacity by
        ``sqrt(2 pi) * length_scale``. In the thin (sub-pixel) regime the coverage integrated across the
        fibre is ``2 pi * length_scale * opacity * sigma``; setting that equal to the fibre's width ``2 r``
        gives sigma. Use with ``compensate_dilation=True``: without it the screen-space dilation dominates.
        """
        return float(radius_m / (np.pi * length_scale * opacity))


def dilation_opacity_factor(conic, eps: float):
    """Per-splat opacity factor that undoes the area gained by the screen-space dilation ``eps`` (px^2).

    ``conic`` (M, 3) is the inverse of the dilated 2D covariance. The factor is
    ``sqrt(det(cov) / det(cov + eps I))``: a splat much larger than a pixel keeps its opacity, a sub-pixel
    fibre is dimmed so that its total coverage is what its true footprint would give.
    """
    import torch

    a, b, c = conic[:, 0], conic[:, 1], conic[:, 2]
    det_dilated = 1.0 / (a * c - b * b).clamp(min=1e-12)
    s00, s11, s01 = c * det_dilated, a * det_dilated, -b * det_dilated
    det_true = ((s00 - eps) * (s11 - eps) - s01 * s01).clamp(min=0.0)
    return torch.sqrt(det_true / det_dilated)


def segment_sigma_profile(n_strands: int, n_seg: int, *, root_sigma_m: float, tip_sigma_m: float, exponent: float, at_midpoint: bool, point_scale: np.ndarray | None = None) -> np.ndarray:
    """Across-fibre sigma of every segment, (n_strands, n_seg).

    ``root (1 - t^p) + tip t^p`` with ``t = j / (n - 1)`` (the Gaussian tracks) or the segment midpoint
    ``(j + 0.5) / n``; ``point_scale`` (n_strands, n_seg + 1) multiplies it by the mean of the segment's two points.
    """
    j = np.arange(n_seg, dtype=np.float64)
    t = (j + 0.5) / n_seg if at_midpoint else j / max(n_seg - 1, 1)
    prof = root_sigma_m * (1.0 - t ** exponent) + tip_sigma_m * t ** exponent
    out = np.broadcast_to(prof, (n_strands, n_seg)).copy()
    if point_scale is not None:
        ps = np.asarray(point_scale, dtype=np.float64)
        if ps.shape != (n_strands, n_seg + 1):
            raise ValueError(f"radius scale must have one value per strand point: got {ps.shape}, need {(n_strands, n_seg + 1)}")
        out *= 0.5 * (ps[:, :-1] + ps[:, 1:])
    return out


def subdivision_factors(strands: np.ndarray, cam: Camera, *, max_segment_px: float, max_factor: int = 64) -> np.ndarray:
    """Per strand, the power of two by which to subdivide so that no segment is longer than ``max_segment_px`` on screen.

    The on-screen length is bounded by the segment seen side-on at its midpoint depth.
    """
    s = np.asarray(strands, dtype=np.float64)
    seg = np.linalg.norm(np.diff(s, axis=1), axis=2)
    mid = 0.5 * (s[:, 1:] + s[:, :-1])
    z = np.clip((mid @ np.asarray(cam.R, dtype=np.float64).T + np.asarray(cam.t, dtype=np.float64))[..., 2], 0.05, None)
    worst_px = (seg * max(float(cam.K[0, 0]), float(cam.K[1, 1])) / z).max(axis=1)
    k = np.exp2(np.ceil(np.log2(np.maximum(worst_px / float(max_segment_px), 1.0))))
    return np.minimum(k, max_factor).astype(np.int64)


def subdivide_strands(points: np.ndarray, factor: int) -> np.ndarray:
    """Every segment of (N, P, C) split into ``factor`` equal parts along the polyline: (N, (P - 1) factor + 1, C)."""
    a = np.asarray(points)
    if int(factor) <= 1:
        return a
    n_p = a.shape[1]
    u = np.linspace(0.0, n_p - 1.0, (n_p - 1) * int(factor) + 1)
    i = np.minimum(np.floor(u).astype(np.int64), n_p - 2)
    f = (u - i)[None, :, None]
    return (a[:, i] * (1.0 - f) + a[:, i + 1] * f).astype(a.dtype)


def _splat_groups(strands: np.ndarray, cam: Camera, settings: CoverageSettings, radius_scale):
    """Strands grouped by how finely they are subdivided: (strand indices, points, per-point radius scale or None)."""
    n = strands.shape[0]
    if settings.max_segment_px is None:
        yield np.arange(n), strands, radius_scale
        return
    k = subdivision_factors(strands, cam, max_segment_px=settings.max_segment_px)
    for kk in np.unique(k):
        idx = np.nonzero(k == kk)[0]
        scale = None if radius_scale is None else subdivide_strands(np.asarray(radius_scale)[idx][..., None], int(kk))[..., 0]
        yield idx, subdivide_strands(strands[idx], int(kk)), scale


def _rasterize(strands: np.ndarray, cam: Camera, bare_depth_m: np.ndarray, settings: CoverageSettings, device, *, strand_rgb=None, background_rgb=None, depth_coded: bool = False, radius_scale=None):
    """One pass of the rasteriser at the camera's own resolution.

    Returns the float image (H, W, 3), alpha (H, W) and, when ``depth_coded``, the depth range the first
    channel encodes: every splat is then coloured by its camera depth scaled to 0..1 over a black
    background, so the image is the alpha-weighted depth of what is visible.
    """
    import torch

    from moppet.hair.gaussian_hair import project_cylindrical_gaussians, rasterize_cylindrical_hair, strands_to_cylindrical_gaussians

    h, w = int(cam.height), int(cam.width)
    strands = np.asarray(strands, dtype=np.float32)
    n_strands = strands.shape[0]
    if radius_scale is not None and np.asarray(radius_scale).shape != strands.shape[:2]:
        raise ValueError(f"radius scale must have one value per strand point: got {np.asarray(radius_scale).shape}, need {strands.shape[:2]}")
    if settings.backend not in ("cylindrical", "bishop"):
        raise ValueError(f"unknown coverage backend {settings.backend!r}")
    # The engine's own width profile is used untouched when nothing asks for another one, so the default
    # render stays exactly what the Gaussian tracks draw.
    explicit_profile = radius_scale is not None or settings.taper_exponent != 1.35 or settings.taper_at_segment_midpoint
    limits: dict = {"max_radius_m": settings.max_sigma_m}
    if settings.min_sigma_m is not None:
        limits["min_radius_m"] = settings.min_sigma_m
    if settings.max_splat_length_m is not None:
        limits["max_len_m"] = settings.max_splat_length_m
    with torch.no_grad():
        k = torch.as_tensor(cam.K, device=device, dtype=torch.float32)
        r = torch.as_tensor(cam.R, device=device, dtype=torch.float32)
        t = torch.as_tensor(cam.t, device=device, dtype=torch.float32)
        parts: list[tuple] = []
        for idx, pts, scale in _splat_groups(strands, cam, settings, radius_scale):
            st = torch.as_tensor(pts, device=device)
            n_seg = st.shape[1] - 1
            if explicit_profile:
                sig = segment_sigma_profile(len(idx), n_seg, root_sigma_m=settings.root_sigma_m, tip_sigma_m=settings.tip_sigma_m, exponent=settings.taper_exponent, at_midpoint=settings.taper_at_segment_midpoint, point_scale=scale)
                width = {"root_radius_m": 1.0, "tip_radius_m": 1.0, "radius_mult": torch.as_tensor(sig.reshape(-1), device=device, dtype=torch.float32)}
            else:
                width = {"root_radius_m": settings.root_sigma_m, "tip_radius_m": settings.tip_sigma_m}
            if settings.backend == "bishop":
                from moppet.hair.hybrid_coupling import project_bishop_coupled_gaussians, strands_to_bishop_coupled_gaussians

                bish = strands_to_bishop_coupled_gaussians(st, length_scale=settings.length_scale, ribbon_aspect=settings.ribbon_aspect, **width, **limits)
                proj = project_bishop_coupled_gaussians(bish, k, r, t, w, h, eps_2d=settings.screen_dilation_px2)
            else:
                cyl = strands_to_cylindrical_gaussians(st, length_scale=settings.length_scale, **width, **limits)
                proj = project_cylindrical_gaussians(cyl, k, r, t, w, h, eps_2d=settings.screen_dilation_px2)
            owner = torch.as_tensor(idx, device=device, dtype=torch.int64).repeat_interleave(n_seg)     # splats are ordered strand by strand
            parts.append((*proj[:4], owner))
        xy, depth, conic, radius, owner = (torch.cat([p[i] for p in parts]) for i in range(5))
        xy = xy - float(settings.pixel_center_offset)
        m = xy.shape[0]
        d_range = None
        if depth_coded:
            d0, d1 = float(depth.min()), float(depth.max())
            d1 = d1 if d1 > d0 else d0 + 1.0
            d_range = (d0, d1)
            rgb = ((depth - d0) / (d1 - d0)).clamp(0.0, 1.0).view(m, 1).expand(m, 3).contiguous()
        elif strand_rgb is not None:
            per_strand = torch.as_tensor(np.asarray(strand_rgb, dtype=np.float32), device=device)
            if per_strand.shape != (n_strands, 3):
                raise ValueError(f"strand_rgb needs one colour per strand: got {tuple(per_strand.shape)} for {n_strands} strands")
            rgb = per_strand[owner].contiguous()
        else:
            rgb = torch.as_tensor(settings.color, device=device, dtype=torch.float32).view(1, 3).expand(m, 3).contiguous()
        opac = torch.full((m,), float(settings.opacity), device=device, dtype=torch.float32)
        if settings.compensate_dilation:
            opac = opac * dilation_opacity_factor(conic, settings.screen_dilation_px2)
        if background_rgb is None or depth_coded:
            bg = torch.zeros((h, w, 3), device=device, dtype=torch.float32)
        else:
            bg = torch.as_tensor(np.asarray(background_rgb), device=device).to(torch.float32) / (255.0 if np.asarray(background_rgb).dtype == np.uint8 else 1.0)
        hd = torch.as_tensor(np.asarray(bare_depth_m, dtype=np.float32), device=device)
        img, alpha = rasterize_cylindrical_hair(
            xy, depth, conic, rgb, opac, radius, bg, hd, head_margin=settings.head_margin_m, depth_tau=settings.depth_tau_m
        )
        return img.to(torch.float32).cpu().numpy(), alpha.clamp(0.0, 1.0).to(torch.float32).cpu().numpy(), d_range


def _device(device):
    import torch

    return device or torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _supersampled_inputs(cam: Camera, bare_depth_m: np.ndarray, ss: int):
    import cv2

    big = cam.rescaled(cam.width * ss, cam.height * ss)
    depth_big = cv2.resize(np.asarray(bare_depth_m, dtype=np.float32), (big.width, big.height), interpolation=cv2.INTER_NEAREST)
    return big, depth_big


def render_strand_coverage(
    strands: np.ndarray,
    cam: Camera,
    bare_depth_m: np.ndarray,
    *,
    settings: CoverageSettings = CoverageSettings(),
    background_rgb: np.ndarray | None = None,
    strand_rgb: np.ndarray | None = None,
    radius_scale: np.ndarray | None = None,
    device=None,
) -> dict[str, np.ndarray]:
    """Render ``strands`` (N, P, 3) in ``cam``; returns ``rgb`` (H, W, 3) uint8 and ``alpha`` (H, W) float32.

    ``strand_rgb`` (N, 3), values 0..1, gives every strand its own colour instead of ``settings.color``.
    ``radius_scale`` (N, P) multiplies the width at every strand point (a per-strand or per-point radius).
    """
    dev = _device(device)
    ss = max(1, int(settings.supersample))
    if ss > 1:
        import cv2
        from dataclasses import replace

        big, depth_big = _supersampled_inputs(cam, bare_depth_m, ss)
        bg_big = None if background_rgb is None else cv2.resize(np.asarray(background_rgb), (big.width, big.height), interpolation=cv2.INTER_NEAREST)
        hi = render_strand_coverage(strands, big, depth_big, settings=replace(settings, supersample=1), background_rgb=bg_big, strand_rgb=strand_rgb, radius_scale=radius_scale, device=dev)
        return {
            "rgb": cv2.resize(hi["rgb"], (cam.width, cam.height), interpolation=cv2.INTER_AREA),
            "alpha": cv2.resize(hi["alpha"], (cam.width, cam.height), interpolation=cv2.INTER_AREA).astype(np.float32),
        }
    img, alpha, _ = _rasterize(strands, cam, bare_depth_m, settings, dev, strand_rgb=strand_rgb, background_rgb=background_rgb, radius_scale=radius_scale)
    return {"rgb": (np.clip(img, 0.0, 1.0) * 255.0).round().astype(np.uint8), "alpha": alpha}


MIN_ALPHA_FOR_DEPTH = 1e-4


def render_strand_depth(
    strands: np.ndarray,
    cam: Camera,
    bare_depth_m: np.ndarray,
    *,
    settings: CoverageSettings = CoverageSettings(),
    device=None,
) -> dict[str, np.ndarray]:
    """Depth of the visible hair: ``depth`` (H, W) float32, camera z in metres, and ``alpha`` (H, W).

    The depth of a pixel is the average depth of the splats it shows, weighted exactly as their colour would
    be composited (front to back, behind-the-head splats hidden). It is NaN where no hair shows.
    """
    import cv2
    from dataclasses import replace

    dev = _device(device)
    ss = max(1, int(settings.supersample))
    if ss > 1:
        big, depth_big = _supersampled_inputs(cam, bare_depth_m, ss)
        img, alpha, (d0, d1) = _rasterize(strands, big, depth_big, replace(settings, supersample=1), dev, depth_coded=True)
        weighted = cv2.resize(img[..., 0], (cam.width, cam.height), interpolation=cv2.INTER_AREA)       # alpha-weighted, so averaging is exact
        alpha = cv2.resize(alpha, (cam.width, cam.height), interpolation=cv2.INTER_AREA).astype(np.float32)
    else:
        img, alpha, (d0, d1) = _rasterize(strands, cam, bare_depth_m, settings, dev, depth_coded=True)
        weighted = img[..., 0]
    shown = alpha >= MIN_ALPHA_FOR_DEPTH
    depth = np.full(alpha.shape, np.nan, dtype=np.float32)
    depth[shown] = (d0 + (weighted[shown] / alpha[shown]) * (d1 - d0)).astype(np.float32)
    return {"depth": depth, "alpha": alpha}

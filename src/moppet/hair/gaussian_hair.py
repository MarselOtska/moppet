"""Clean-room GaussianHair Engine: Connected Cylindrical 3D Gaussians + Light-Aware Scattering (MIT).

100% original implementation inside moppet inspired by:
  - GaussianHair (Luo et al., arXiv:2402.10483): explicit hair strands parameterized as connected
    cylindrical 3D Gaussian primitives with light-aware UE4-Marschner scattering, volumetric light
    transmittance, 2D Gabor orientation supervision, and differentiable volumetric rasterization.
  - DynHair (Sklyarova et al., arXiv:2607.23861): explicit dynamic strand-based 3DGS avatars with
    photometric + silhouette + geometric + physics-regularized end-to-end strand optimization.

Key architectural properties:
  1. Rotation-invariant exact cylindrical 3D covariance:
         Sigma_3D = s_r^2 * I + (s_l^2 - s_r^2) * (t @ t^T)
     Eliminates arbitrary tangent-frame discontinuities and quaternion singularities while remaining
     100% analytically differentiable w.r.t. explicit strand control points `(N_s, P, 3)`.
  2. Custom clean-room CUDA `16x16` tile-based front-to-back volumetric alpha compositing kernel
     (`gaussian_hair_cuda.cu`) with smooth bare-head Z-buffer occlusion and exact analytical
     reverse-order backward pass (plus an exact pure-PyTorch fallback for CPU/CI).
  3. Relightable GaussianHair Scattering Model:
     Combines volumetric 3D strand-density light transmittance `(T_dir, T_ms)` with UE4-approximated
     Marschner `R` (cuticle primary specular), `TRT` (colored secondary glint), `TT` (translucent
     backlit rim glow), and luminance-scaled local multiple-scattering diffuse compensation.
  4. Standard 3DGS binary `.ply` exporter (Three.js / WebGPU / SuperSplat ready) directly from the
     explicit cylindrical strand primitives.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .shade_micro_model import (
    _linear_to_srgb_t,
    _srgb_to_linear_t,
    build_hair_density_grid_torch,
    raymarch_dual_scatter_torch,
)

TILE_SIZE = 16
_CUDA_DLL_CACHE: ctypes.CDLL | None = None
_CUDA_DLL_TRIED: bool = False


def _find_msvc_vcvars64() -> Path | None:
    """Locate Visual Studio `vcvars64.bat` on Windows for `nvcc` host compilation."""
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
        Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _find_nvcc() -> Path | None:
    """Locate `nvcc` executable on PATH or standard NVIDIA CUDA Toolkit install paths."""
    w = shutil.which("nvcc")
    if w:
        return Path(w)
    cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if cuda_root.exists():
        versions = sorted(cuda_root.glob("v*"), reverse=True)
        for v in versions:
            exe = v / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
            if exe.exists():
                return exe
    return None


def get_gaussian_hair_cuda_dll(*, force_rebuild: bool = False) -> ctypes.CDLL | None:
    """Compile (once, hash-cached) and load the clean-room CUDA tile rasterizer library."""
    global _CUDA_DLL_CACHE, _CUDA_DLL_TRIED
    if not torch.cuda.is_available():
        return None
    if _CUDA_DLL_CACHE is not None and not force_rebuild:
        return _CUDA_DLL_CACHE
    if _CUDA_DLL_TRIED and not force_rebuild:
        return None
    _CUDA_DLL_TRIED = True

    cu_path = Path(__file__).resolve().with_name("gaussian_hair_cuda.cu")
    if not cu_path.exists():
        return None

    nvcc = _find_nvcc()
    if nvcc is None:
        return None

    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    src_hash = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
    cache_dir = Path(os.environ.get("MOPPET_CUDA_CACHE", str(Path.home() / ".cache" / "moppet_cuda")))
    cache_dir.mkdir(parents=True, exist_ok=True)
    ext = ".dll" if os.name == "nt" else ".so"
    lib_path = cache_dir / f"gaussian_hair_{arch}_{src_hash}{ext}"

    if not lib_path.exists() or force_rebuild:
        if os.name == "nt":
            vcvars = _find_msvc_vcvars64()
            if vcvars is None:
                return None
            bat_path = cache_dir / f"build_{arch}_{src_hash}.bat"
            bat_path.write_text(
                f'@echo off\r\ncall "{vcvars}" >nul\r\n"{nvcc}" -O3 -arch={arch} --shared -o "{lib_path}" "{cu_path}"\r\n',
                encoding="ascii",
            )
            proc = subprocess.run(["cmd", "/c", str(bat_path)], capture_output=True, text=True, timeout=120)
        else:
            proc = subprocess.run(
                [str(nvcc), "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", "-o", str(lib_path), str(cu_path)],
                capture_output=True,
                text=True,
                timeout=120,
            )
        if proc.returncode != 0 or not lib_path.exists():
            print(
                f"[GaussianHair] CUDA compile failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}",
                flush=True,
            )
            return None

    dll = ctypes.CDLL(str(lib_path))
    _configure_cuda_dll_signatures(dll)
    _CUDA_DLL_CACHE = dll
    return dll


def _configure_cuda_dll_signatures(dll: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float

    dll.gh_count_tiles.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
    dll.gh_count_tiles.restype = ci

    dll.gh_emit_tile_keys.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
    dll.gh_emit_tile_keys.restype = ci

    dll.gh_find_tile_ranges.argtypes = [vp, vp, ci, vp]
    dll.gh_find_tile_ranges.restype = ci

    dll.gh_rasterize_forward.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        ci, ci, ci, ci, cf, cf, vp,
    ]
    dll.gh_rasterize_forward.restype = ci

    dll.gh_rasterize_backward.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, cf, cf, vp,
    ]
    dll.gh_rasterize_backward.restype = ci


@dataclass
class CylindricalGaussians:
    """Chained cylindrical 3D Gaussian primitives derived from explicit hair strand polylines."""

    means: torch.Tensor       # (M, 3) segment midpoints in world space
    tangents: torch.Tensor    # (M, 3) unit segment tangent vectors (root -> tip)
    seg_lengths: torch.Tensor # (M,) segment lengths (meters)
    s_len: torch.Tensor       # (M,) longitudinal Gaussian std-dev along tangent (meters)
    s_rad: torch.Tensor       # (M,) radial Gaussian std-dev perpendicular to tangent (meters)
    cov3d: torch.Tensor       # (M, 3, 3) exact rotation-invariant cylindrical covariance
    t_along: torch.Tensor     # (M,) normalized [0, 1] root-to-tip parameter per segment


def subdivide_strands_torch(
    strands_world: torch.Tensor,
    factor: int = 2,
) -> torch.Tensor:
    """Subdivide strand polylines `(N_s, P, 3)` by integer `factor >= 1` using Catmull-Rom midpoint refinement."""
    f = int(factor)
    if f <= 1:
        return strands_world
    n_s, n_p, _ = strands_world.shape
    out_p = (n_p - 1) * f + 1
    # Vectorized Catmull-Rom interpolation across every segment (clamped endpoints)
    p_pad = torch.cat([strands_world[:, :1, :], strands_world, strands_world[:, -1:, :]], dim=1)  # (N_s, P+2, 3)
    p0 = p_pad[:, :-3, :]   # (N_s, P-1, 3)
    p1 = p_pad[:, 1:-2, :]
    p2 = p_pad[:, 2:-1, :]
    p3 = p_pad[:, 3:, :]
    ts = torch.linspace(0.0, 1.0, f + 1, device=strands_world.device, dtype=strands_world.dtype)[:-1]  # (f,)
    t = ts.view(1, 1, f, 1)
    t2 = t * t
    t3 = t2 * t
    seg_pts = 0.5 * (
        (2.0 * p1[:, :, None, :])
        + (-p0[:, :, None, :] + p2[:, :, None, :]) * t
        + (2.0 * p0[:, :, None, :] - 5.0 * p1[:, :, None, :] + 4.0 * p2[:, :, None, :] - p3[:, :, None, :]) * t2
        + (-p0[:, :, None, :] + 3.0 * p1[:, :, None, :] - 3.0 * p2[:, :, None, :] + p3[:, :, None, :]) * t3
    )  # (N_s, P-1, f, 3)
    body = seg_pts.reshape(n_s, (n_p - 1) * f, 3)
    return torch.cat([body, strands_world[:, -1:, :]], dim=1)


def strands_to_cylindrical_gaussians(
    strands_world: torch.Tensor,
    *,
    root_radius_m: float = 0.00055,
    tip_radius_m: float = 0.00018,
    length_scale: float = 0.58,
    radius_mult: torch.Tensor | None = None,
    strand_radius_m: torch.Tensor | None = None,
    tip_taper_ratio: float = 0.54,
    shaft_taper_power: float = 2.6,
    physical_radius_mult: float = 1.0,
    subdivide_factor: int = 1,
    quality_mode: bool = False,
    min_radius_m: float | None = None,
    max_radius_m: float = 0.0030,
    max_len_m: float | None = None,
) -> CylindricalGaussians:
    """Convert explicit hair strands `(N_s, P, 3)` into connected cylindrical 3D Gaussians.

    Uses the exact rotation-invariant cylindrical covariance formula:
        Sigma_3D = s_r^2 * I_3 + (s_l^2 - s_r^2) * (t @ t^T)
    which has zero tangent-frame singularities and propagates exact gradients into `strands_world`.
    When `quality_mode=True`, removes legacy 60um radius floor & 12mm length cap for Cycles parity!
    """
    st = subdivide_strands_torch(strands_world, factor=subdivide_factor) if int(subdivide_factor) > 1 else strands_world
    n_s, n_p, _ = st.shape
    n_seg = n_p - 1
    dev = st.device
    dtype = st.dtype

    min_r = float(min_radius_m) if min_radius_m is not None else (0.000012 if quality_mode else 0.00006)
    max_l = float(max_len_m) if max_len_m is not None else (0.060 if quality_mode else 0.012)

    p0 = st[:, :-1, :].reshape(-1, 3)
    p1 = st[:, 1:, :].reshape(-1, 3)
    means = 0.5 * (p0 + p1)
    diff = p1 - p0
    # Smooth epsilon inside sqrt prevents 0/0 NaN gradients when a segment nears zero length
    seg_len = torch.sqrt((diff * diff).sum(dim=-1) + 1e-10)
    tangents = diff / seg_len.unsqueeze(-1)

    t_seg = torch.linspace(0.0, 1.0, n_seg, device=dev, dtype=dtype)
    t_along = t_seg.unsqueeze(0).expand(n_s, n_seg).reshape(-1)

    if strand_radius_m is not None:
        rm = strand_radius_m.to(device=dev, dtype=dtype) * float(physical_radius_mult)
        if rm.ndim == 1 and rm.shape[0] == n_s:
            t_pow = t_seg.pow(float(shaft_taper_power))
            r_taper = (1.0 - t_pow) + float(tip_taper_ratio) * t_pow
            r_base = (rm.unsqueeze(1) * r_taper.unsqueeze(0)).reshape(-1)
        elif rm.shape == (n_s, n_seg):
            r_base = rm.reshape(-1)
        else:
            r_base = (root_radius_m * (1.0 - t_along.pow(1.35)) + tip_radius_m * t_along.pow(1.35))
    else:
        r_base = (root_radius_m * (1.0 - t_along.pow(1.35)) + tip_radius_m * t_along.pow(1.35))
    if radius_mult is not None:
        r_base = r_base * radius_mult.reshape(-1)
    s_rad = r_base.clamp(min=min_r, max=float(max_radius_m))
    s_len = (seg_len * float(length_scale)).clamp(min=min_r, max=max_l)

    sr2 = s_rad * s_rad
    sl2 = s_len * s_len
    eye3 = torch.eye(3, device=dev, dtype=dtype).unsqueeze(0)
    tt = tangents.unsqueeze(-1) * tangents.unsqueeze(-2)  # (M, 3, 3)
    cov3d = sr2.view(-1, 1, 1) * eye3 + (sl2 - sr2).view(-1, 1, 1) * tt

    return CylindricalGaussians(
        means=means,
        tangents=tangents,
        seg_lengths=seg_len,
        s_len=s_len,
        s_rad=s_rad,
        cov3d=cov3d,
        t_along=t_along,
    )


def project_cylindrical_gaussians(
    cyl: CylindricalGaussians,
    K: torch.Tensor,
    R: torch.Tensor,
    t: torch.Tensor,
    width: int,
    height: int,
    *,
    eps_2d: float = 0.22,
    max_radius_px: int = 36,
    pixel_center_offset: float = 0.0,
    return_dilation_comp: bool = False,
) -> tuple[torch.Tensor, ...]:
    """EWA perspective projection of 3D cylindrical Gaussians to 2D ellipses + screen tangents.

    When `return_dilation_comp=True`, returns a 6-tuple `(xy, depth, conic, radius_px, tan_2d, dilation_comp)`
    where `dilation_comp = sqrt(det(Sigma_2d) / det(Sigma_2d + eps_2d * I))` prevents sub-pixel hair strands
    dilated by `eps_2d` from ballooning into thick opaque ribbons (Mip-Splatting / Zwicker screen-space parity).
    Use `pixel_center_offset=-0.5` to match Blender Cycles pixel centers `(px + 0.5, py + 0.5)` to 0.00 px!
    """
    dev = cyl.means.device
    dtype = cyl.means.dtype
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    p_cam = cyl.means @ R.T + t.unsqueeze(0)
    z = p_cam[:, 2]
    z_safe = z.clamp(min=0.05)
    inv_z = 1.0 / z_safe
    inv_z2 = inv_z * inv_z

    u = fx * p_cam[:, 0] * inv_z + cx + float(pixel_center_offset)
    v = fy * p_cam[:, 1] * inv_z + cy + float(pixel_center_offset)
    xy = torch.stack([u, v], dim=-1)

    # Rotate 3D covariance into camera coordinates: Sigma_cam = R @ Sigma_3D @ R^T
    t_cam = cyl.tangents @ R.T  # (M, 3) unit vectors in camera space
    sr2 = cyl.s_rad * cyl.s_rad
    sl2_m_sr2 = cyl.s_len * cyl.s_len - sr2

    j00 = fx * inv_z
    j02 = -fx * p_cam[:, 0] * inv_z2
    j11 = fy * inv_z
    j12 = -fy * p_cam[:, 1] * inv_z2

    jt_x = j00 * t_cam[:, 0] + j02 * t_cam[:, 2]
    jt_y = j11 * t_cam[:, 1] + j12 * t_cam[:, 2]

    s00_raw = sr2 * (j00 * j00 + j02 * j02) + sl2_m_sr2 * (jt_x * jt_x)
    s01 = sr2 * (j02 * j12) + sl2_m_sr2 * (jt_x * jt_y)
    s11_raw = sr2 * (j11 * j11 + j12 * j12) + sl2_m_sr2 * (jt_y * jt_y)

    s00 = s00_raw + float(eps_2d)
    s11 = s11_raw + float(eps_2d)

    det = (s00 * s11 - s01 * s01).clamp(min=1e-5)
    inv_det = 1.0 / det
    conic = torch.stack([s11 * inv_det, -s01 * inv_det, s00 * inv_det], dim=-1)

    jt_norm = torch.sqrt(jt_x * jt_x + jt_y * jt_y + 1e-8)
    tan_2d = torch.stack([jt_x / jt_norm, jt_y / jt_norm], dim=-1)

    with torch.no_grad():
        mid = 0.5 * (s00 + s11)
        disc = torch.sqrt((0.25 * (s00 - s11) ** 2 + s01 * s01).clamp(min=1e-8))
        lam_max = (mid + disc).clamp(min=0.1)
        rad = torch.ceil(3.35 * torch.sqrt(lam_max)).to(torch.int32).clamp(1, int(max_radius_px))
        valid = (
            (z > 0.08)
            & (u + rad.float() >= 0.0)
            & (u - rad.float() < float(width))
            & (v + rad.float() >= 0.0)
            & (v - rad.float() < float(height))
        )
        radius_px = torch.where(valid, rad, torch.zeros_like(rad))

    if return_dilation_comp:
        det_raw = (s00_raw * s11_raw - s01 * s01).clamp(min=1e-10)
        dilation_comp = torch.sqrt((det_raw / det).clamp(min=1e-6, max=1.0))
        return xy, z, conic, radius_px, tan_2d, dilation_comp
    return xy, z, conic, radius_px, tan_2d


@dataclass
class StudioLight:
    """Directional/soft studio light source for GaussianHair light-aware scattering."""

    direction: tuple[float, float, float]  # unit vector FROM hair TOWARD light
    color: tuple[float, float, float] = (1.0, 0.99, 0.98)
    intensity: float = 1.0


@dataclass
class GaussianHairLightRig:
    """Studio lighting + UE4-Marschner scattering configuration (calibrated to moppet studio)."""

    lights: list[StudioLight] = field(
        default_factory=lambda: [
            # Key softbox: front-right elevated (matches Vela studio lighting!)
            StudioLight(direction=(0.30, -0.78, 0.55), color=(1.00, 0.97, 0.96), intensity=0.82),
            # Fill softbox: front-left softer fill
            StudioLight(direction=(-0.55, -0.68, 0.48), color=(0.98, 0.98, 1.00), intensity=0.42),
            # Back/top rim softbox: gives luminous crown halo & back-view wavy highlight!
            StudioLight(direction=(0.05, 0.72, 0.69), color=(1.00, 0.98, 0.97), intensity=0.58),
        ]
    )
    ambient_color: tuple[float, float, float] = (0.96, 0.94, 0.95)
    ambient_intensity: float = 0.34
    cuticle_tilt_deg: float = 2.5
    spec_r_weight: float = 0.24
    spec_trt_weight: float = 0.30
    tt_weight: float = 0.22
    local_scatter_weight: float = 0.72
    sigma_ext: float = 3.2
    grid_res: int = 56
    exposure: float = 1.02


def compute_hair_transmittance_multi_light(
    strands_world: torch.Tensor,
    head_center: torch.Tensor,
    light_rig: GaussianHairLightRig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-segment volumetric direct & multi-scatter transmittance for each studio light.

    Returns:
        t_dir: `(L, M)` float32 in `[0, 1]` direct light transmittance
        t_ms:  `(L, M)` float32 in `[0, 1]` dual-scattering multiple-scatter transmittance
    """
    dev = strands_world.device
    with torch.no_grad():
        strands_loc = strands_world - head_center.view(1, 1, 3)
        grid, lo, hi = build_hair_density_grid_torch(strands_loc, grid_res=light_rig.grid_res)
        mids_loc = 0.5 * (strands_loc[:, :-1, :] + strands_loc[:, 1:, :]).reshape(-1, 3)
        m = mids_loc.shape[0]

        t_dirs = []
        t_mss = []
        for lt in light_rig.lights:
            ld = torch.tensor(lt.direction, device=dev, dtype=torch.float32)
            ld = ld / ld.norm().clamp(min=1e-6)
            ld_exp = ld.unsqueeze(0).expand(m, 3)
            td, tm = raymarch_dual_scatter_torch(
                mids_loc,
                ld_exp,
                grid,
                lo,
                hi,
                sigma_ext=light_rig.sigma_ext,
                n_steps=12,
                max_dist_m=0.22,
            )
            t_dirs.append(td)
            t_mss.append(tm)
        return torch.stack(t_dirs, dim=0), torch.stack(t_mss, dim=0)


def compute_gaussian_hair_scattering(
    means: torch.Tensor,            # (M, 3) world positions
    tangents: torch.Tensor,         # (M, 3) unit strand tangents
    base_color_lin: torch.Tensor,   # (M, 3) linear diffuse/base albedo in (0, 1)
    roughness: torch.Tensor,        # (M,) longitudinal roughness in [0.12, 0.65]
    cam_pos: torch.Tensor,          # (3,) camera position in world space
    light_rig: GaussianHairLightRig,
    *,
    t_dir_lights: torch.Tensor | None = None,  # (L, M)
    t_ms_lights: torch.Tensor | None = None,   # (L, M)
    output_srgb: bool = True,
) -> torch.Tensor:
    """Evaluate GaussianHair Light-Aware Scattering Model (UE4-Marschner + Transmittance + Local Scatter).

    Implements primary cuticle reflection `R`, colored secondary reflection `TRT`, backlit forward
    transmission `TT`, and luminance-weighted local multiple-scattering diffuse compensation.
    100% differentiable w.r.t. `tangents`, `base_color_lin`, and `roughness` -> fully relightable!
    """
    dev = means.device
    v_raw = cam_pos.unsqueeze(0) - means
    v_dir = v_raw / torch.sqrt((v_raw * v_raw).sum(dim=-1, keepdim=True) + 1e-10)
    sin_to = (v_dir * tangents).sum(dim=-1).clamp(-0.995, 0.995)
    theta_o = torch.asin(sin_to)
    v_perp = v_dir - sin_to.unsqueeze(-1) * tangents
    v_perp = v_perp / torch.sqrt((v_perp * v_perp).sum(dim=-1, keepdim=True) + 1e-8)

    alpha_r = math.radians(-light_rig.cuticle_tilt_deg)
    alpha_trt = math.radians(1.5 * light_rig.cuticle_tilt_deg)
    alpha_tt = math.radians(0.5 * light_rig.cuticle_tilt_deg)

    beta_r = roughness.clamp(0.10, 0.65)
    beta_trt = (beta_r * 1.95).clamp(0.18, 0.95)
    beta_tt = (beta_r * 0.72).clamp(0.08, 0.50)

    # Luminance L(b) for GaussianHair local multiple-scattering compensation (brighter blonde scatters more!)
    lum_b = (0.2126 * base_color_lin[:, 0] + 0.7152 * base_color_lin[:, 1] + 0.0722 * base_color_lin[:, 2]).clamp(0.02, 1.0)
    # Approximate Fresnel at normal incidence for hair keratin (IOR ~ 1.55 -> F0 = 0.0465)
    f0 = 0.0465
    sqrt_b = torch.sqrt(base_color_lin.clamp(min=1e-4))

    # Ambient studio hemisphere modulated by Kubelka-Munk / Dual-Scattering infinite bounce series 1 / (1 - g * L * t_ms)!
    # Physically boosts luminous blonde 32-bounce energy (~1.7x) while keeping dark hair (L~0.015) untouched (~1.01x)!
    if t_ms_lights is not None:
        ao_ms = t_ms_lights.mean(dim=0).clamp(0.18, 1.0)
    else:
        ao_ms = torch.ones_like(roughness)
    amb_ms_series = 1.0 / (1.0 - 0.72 * lum_b * ao_ms).clamp(min=0.28)
    amb_c = torch.tensor(light_rig.ambient_color, device=dev, dtype=means.dtype).view(1, 3)
    radiance = base_color_lin * amb_c * (light_rig.ambient_intensity * (0.35 + 0.65 * ao_ms) * amb_ms_series).unsqueeze(-1)

    for li, lt in enumerate(light_rig.lights):
        l_vec = torch.tensor(lt.direction, device=dev, dtype=means.dtype)
        l_vec = l_vec / l_vec.norm().clamp(min=1e-6)
        l_col = torch.tensor(lt.color, device=dev, dtype=means.dtype).view(1, 3) * float(lt.intensity)

        sin_ti = (l_vec.unsqueeze(0) * tangents).sum(dim=-1).clamp(-0.995, 0.995)
        theta_i = torch.asin(sin_ti)
        theta_h = 0.5 * (theta_i + theta_o)
        theta_d = 0.5 * (theta_o - theta_i)
        cos_td = torch.cos(theta_d).clamp(min=0.05)

        l_perp = l_vec.unsqueeze(0) - sin_ti.unsqueeze(-1) * tangents
        l_perp = l_perp / torch.sqrt((l_perp * l_perp).sum(dim=-1, keepdim=True) + 1e-8)
        cos_phi = (l_perp * v_perp).sum(dim=-1).clamp(-0.999, 0.999)
        half_one_p_cos = (0.5 * (1.0 + cos_phi)).clamp(min=1e-5, max=1.0)

        # Schlick Fresnel term on half-angle (clamped strictly away from 0/1 for NaN-free backward!)
        cos_half = (cos_td * torch.sqrt(half_one_p_cos)).clamp(1e-5, 0.9999)
        fresnel = f0 + (1.0 - f0) * torch.pow(1.0 - cos_half, 5.0)

        # Longitudinal Gaussian lobes M_R, M_TRT, M_TT (UE4 Karis 2016 approximation)
        m_r = torch.exp(-0.5 * ((theta_h - alpha_r) / beta_r).pow(2)) / (beta_r * 2.5066)
        m_trt = torch.exp(-0.5 * ((theta_h - alpha_trt) / beta_trt).pow(2)) / (beta_trt * 2.5066)
        m_tt = torch.exp(-0.5 * ((theta_h - alpha_tt) / beta_tt).pow(2)) / (beta_tt * 2.5066)

        # Azimuthal lobes N_R, N_TRT, N_TT
        n_r = 0.25 * torch.sqrt(half_one_p_cos)
        n_trt = 0.35 + 0.65 * torch.pow(half_one_p_cos, 1.6)
        n_tt = torch.exp(-3.65 * cos_phi - 3.98).clamp(0.0, 1.5)  # forward backlit glow

        # Kajiya-Kay diffuse base + GaussianHair local multiple-scattering compensation
        sin_tl = torch.sqrt((1.0 - sin_ti * sin_ti).clamp(min=1e-4))
        t_dir = t_dir_lights[li] if t_dir_lights is not None else torch.ones_like(roughness)
        t_ms = t_ms_lights[li] if t_ms_lights is not None else torch.ones_like(roughness)

        # Direct single-scattering (physical Beer-Lambert attenuation: R=achromatic Fresnel, TRT=C^2 tinted, TT=C transmitted!)
        spec_r = (light_rig.spec_r_weight * fresnel * m_r * n_r * t_dir).unsqueeze(-1)
        spec_trt = (light_rig.spec_trt_weight * (1.0 - fresnel) * m_trt * n_trt * t_dir).unsqueeze(-1) * base_color_lin
        # Physical TT traverses 1 fiber diameter -> attenuates ~ base_color_lin (NOT sqrt_b which over-brightens dark hair 7x!)
        spec_tt = (light_rig.tt_weight * m_tt * n_tt * t_ms).unsqueeze(-1) * (base_color_lin * (0.45 + 0.55 * sqrt_b))

        # Local multiple-scattering geometric series (Zinke/Chiang dual-scattering: 1/(1 - g*L*t_ms) boosts blonde 32-bounce energy while keeping dark hair deep!)
        ms_series = 1.0 / (1.0 - 0.78 * lum_b * t_ms).clamp(min=0.22)
        ms_boost = (0.20 + 0.80 * lum_b) * t_ms * ms_series
        diff_local = (light_rig.local_scatter_weight * (0.42 * sin_tl * t_dir + 0.75 * ms_boost)).unsqueeze(-1) * base_color_lin

        radiance = radiance + l_col * (diff_local + spec_r + spec_trt + spec_tt)

    radiance = radiance * float(light_rig.exposure)
    if output_srgb:
        # Soft studio filmic highlight rolloff (legacy sRGB path)
        radiance = radiance / (1.0 + 0.18 * radiance)
        return _linear_to_srgb_t(radiance.clamp(0.0, 1.0))
    # True linear HDR radiance (unclamped above 1.0) for downstream linear compositing + AgX tonemapping!
    return radiance.clamp(min=0.0)


class _GaussianHairRasterizeCUDA(torch.autograd.Function):
    """Exact tile-based front-to-back CUDA rasterizer with analytical reverse-order backward."""

    @staticmethod
    def forward(
        ctx,
        xy: torch.Tensor,
        depth: torch.Tensor,
        conic: torch.Tensor,
        rgb: torch.Tensor,
        opac: torch.Tensor,
        radius_px: torch.Tensor,
        bg_rgb: torch.Tensor,
        head_depth: torch.Tensor,
        head_margin: float,
        depth_tau: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dll = get_gaussian_hair_cuda_dll()
        if dll is None:
            raise RuntimeError("GaussianHair CUDA DLL unavailable")

        xy = xy.contiguous().float()
        depth = depth.contiguous().float()
        conic = conic.contiguous().float()
        rgb = rgb.contiguous().float()
        opac = opac.contiguous().float()
        radius_px = radius_px.contiguous().to(torch.int32)
        bg_rgb = bg_rgb.contiguous().float()
        head_depth = head_depth.contiguous().float()

        H, W = int(bg_rgb.shape[0]), int(bg_rgb.shape[1])
        N = int(xy.shape[0])
        tiles_x = (W + TILE_SIZE - 1) // TILE_SIZE
        tiles_y = (H + TILE_SIZE - 1) // TILE_SIZE
        num_tiles = tiles_x * tiles_y
        dev = xy.device
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))

        tile_counts = torch.zeros((N,), device=dev, dtype=torch.int32)
        rc = dll.gh_count_tiles(
            ctypes.c_void_p(xy.data_ptr()),
            ctypes.c_void_p(depth.data_ptr()),
            ctypes.c_void_p(radius_px.data_ptr()),
            ctypes.c_void_p(tile_counts.data_ptr()),
            N, W, H, tiles_x, tiles_y, stream,
        )
        if rc != 0:
            raise RuntimeError(f"gh_count_tiles failed with CUDA error {rc}")

        cum = torch.cumsum(tile_counts.to(torch.int64), dim=0)
        total_pairs = int(cum[-1].item()) if N > 0 else 0
        if total_pairs == 0:
            out_rgb = bg_rgb.clone()
            out_alpha = torch.zeros((H, W), device=dev, dtype=torch.float32)
            ctx.empty = True
            ctx.hw = (H, W)
            ctx.n_gauss = N
            ctx.save_for_backward(xy, depth, conic, rgb, opac, bg_rgb)
            return out_rgb, out_alpha

        offsets = torch.empty_like(cum)
        offsets[0] = 0
        if N > 1:
            offsets[1:] = cum[:-1]

        keys = torch.empty((total_pairs,), device=dev, dtype=torch.int64)
        vals = torch.empty((total_pairs,), device=dev, dtype=torch.int32)
        rc = dll.gh_emit_tile_keys(
            ctypes.c_void_p(xy.data_ptr()),
            ctypes.c_void_p(depth.data_ptr()),
            ctypes.c_void_p(radius_px.data_ptr()),
            ctypes.c_void_p(offsets.data_ptr()),
            ctypes.c_void_p(keys.data_ptr()),
            ctypes.c_void_p(vals.data_ptr()),
            N, tiles_x, tiles_y, stream,
        )
        if rc != 0:
            raise RuntimeError(f"gh_emit_tile_keys failed with CUDA error {rc}")

        sorted_keys, perm = torch.sort(keys)
        sorted_vals = vals[perm].contiguous()

        tile_ranges = torch.zeros((num_tiles, 2), device=dev, dtype=torch.int32)
        rc = dll.gh_find_tile_ranges(
            ctypes.c_void_p(sorted_keys.data_ptr()),
            ctypes.c_void_p(tile_ranges.data_ptr()),
            total_pairs, stream,
        )
        if rc != 0:
            raise RuntimeError(f"gh_find_tile_ranges failed with CUDA error {rc}")

        out_rgb = torch.empty((H, W, 3), device=dev, dtype=torch.float32)
        out_alpha = torch.empty((H, W), device=dev, dtype=torch.float32)
        final_T = torch.empty((H, W), device=dev, dtype=torch.float32)
        n_contrib = torch.empty((H, W), device=dev, dtype=torch.int32)

        rc = dll.gh_rasterize_forward(
            ctypes.c_void_p(tile_ranges.data_ptr()),
            ctypes.c_void_p(sorted_vals.data_ptr()),
            ctypes.c_void_p(xy.data_ptr()),
            ctypes.c_void_p(depth.data_ptr()),
            ctypes.c_void_p(conic.data_ptr()),
            ctypes.c_void_p(rgb.data_ptr()),
            ctypes.c_void_p(opac.data_ptr()),
            ctypes.c_void_p(bg_rgb.data_ptr()),
            ctypes.c_void_p(head_depth.data_ptr()),
            ctypes.c_void_p(out_rgb.data_ptr()),
            ctypes.c_void_p(out_alpha.data_ptr()),
            ctypes.c_void_p(final_T.data_ptr()),
            ctypes.c_void_p(n_contrib.data_ptr()),
            W, H, tiles_x, tiles_y,
            float(head_margin), float(depth_tau), stream,
        )
        if rc != 0:
            raise RuntimeError(f"gh_rasterize_forward failed with CUDA error {rc}")

        ctx.empty = False
        ctx.meta = (W, H, tiles_x, tiles_y, float(head_margin), float(depth_tau))
        ctx.save_for_backward(
            tile_ranges, sorted_vals, xy, depth, conic, rgb, opac, bg_rgb, head_depth, final_T, n_contrib
        )
        return out_rgb, out_alpha

    @staticmethod
    def backward(ctx, dL_dout_rgb: torch.Tensor, dL_dout_alpha: torch.Tensor):
        if ctx.empty:
            xy, depth, conic, rgb, opac, bg_rgb = ctx.saved_tensors
            return (
                torch.zeros_like(xy),
                torch.zeros_like(depth),
                torch.zeros_like(conic),
                torch.zeros_like(rgb),
                torch.zeros_like(opac),
                None,
                dL_dout_rgb.contiguous() if dL_dout_rgb is not None else torch.zeros_like(bg_rgb),
                None, None, None,
            )

        dll = get_gaussian_hair_cuda_dll()
        (
            tile_ranges, sorted_vals, xy, depth, conic, rgb, opac, bg_rgb, head_depth, final_T, n_contrib
        ) = ctx.saved_tensors
        W, H, tiles_x, tiles_y, head_margin, depth_tau = ctx.meta
        dev = xy.device
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))

        if dL_dout_rgb is None:
            dL_dout_rgb = torch.zeros((H, W, 3), device=dev, dtype=torch.float32)
        else:
            dL_dout_rgb = dL_dout_rgb.contiguous().float()
        if dL_dout_alpha is None:
            dL_dout_alpha = torch.zeros((H, W), device=dev, dtype=torch.float32)
        else:
            dL_dout_alpha = dL_dout_alpha.contiguous().float()

        dL_dxy = torch.zeros_like(xy)
        dL_ddepth = torch.zeros_like(depth)
        dL_dconic = torch.zeros_like(conic)
        dL_drgb = torch.zeros_like(rgb)
        dL_dopac = torch.zeros_like(opac)
        dL_dbg_rgb = torch.zeros_like(bg_rgb)

        rc = dll.gh_rasterize_backward(
            ctypes.c_void_p(tile_ranges.data_ptr()),
            ctypes.c_void_p(sorted_vals.data_ptr()),
            ctypes.c_void_p(xy.data_ptr()),
            ctypes.c_void_p(depth.data_ptr()),
            ctypes.c_void_p(conic.data_ptr()),
            ctypes.c_void_p(rgb.data_ptr()),
            ctypes.c_void_p(opac.data_ptr()),
            ctypes.c_void_p(bg_rgb.data_ptr()),
            ctypes.c_void_p(head_depth.data_ptr()),
            ctypes.c_void_p(final_T.data_ptr()),
            ctypes.c_void_p(n_contrib.data_ptr()),
            ctypes.c_void_p(dL_dout_rgb.data_ptr()),
            ctypes.c_void_p(dL_dout_alpha.data_ptr()),
            ctypes.c_void_p(dL_dxy.data_ptr()),
            ctypes.c_void_p(dL_ddepth.data_ptr()),
            ctypes.c_void_p(dL_dconic.data_ptr()),
            ctypes.c_void_p(dL_drgb.data_ptr()),
            ctypes.c_void_p(dL_dopac.data_ptr()),
            ctypes.c_void_p(dL_dbg_rgb.data_ptr()),
            W, H, tiles_x, tiles_y,
            float(head_margin), float(depth_tau), stream,
        )
        if rc != 0:
            raise RuntimeError(f"gh_rasterize_backward failed with CUDA error {rc}")

        return dL_dxy, dL_ddepth, dL_dconic, dL_drgb, dL_dopac, None, dL_dbg_rgb, None, None, None


def rasterize_gaussians_reference_torch(
    xy: torch.Tensor,
    depth: torch.Tensor,
    conic: torch.Tensor,
    rgb: torch.Tensor,
    opac: torch.Tensor,
    radius_px: torch.Tensor,
    bg_rgb: torch.Tensor,
    head_depth: torch.Tensor,
    *,
    head_margin: float = 0.0020,
    depth_tau: float = 0.0012,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch front-to-back volumetric alpha compositing reference (for CPU tests & verification)."""
    H, W = int(bg_rgb.shape[0]), int(bg_rgb.shape[1])
    dev = xy.device
    dtype = xy.dtype

    valid = (radius_px > 0) & (depth > 0.05)
    idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if len(idx) == 0:
        return bg_rgb.clone(), torch.zeros((H, W), device=dev, dtype=dtype)

    order = idx[torch.argsort(depth[idx])]
    yy, xx = torch.meshgrid(
        torch.arange(H, device=dev, dtype=dtype),
        torch.arange(W, device=dev, dtype=dtype),
        indexing="ij",
    )

    T = torch.ones((H, W), device=dev, dtype=dtype)
    C = torch.zeros((H, W, 3), device=dev, dtype=dtype)
    hd_cut_base = head_depth + float(head_margin)

    tiles_x = (W + TILE_SIZE - 1) // TILE_SIZE
    tiles_y = (H + TILE_SIZE - 1) // TILE_SIZE
    for g in order.tolist():
        r = int(radius_px[g].item())
        ug = xy[g, 0]
        vg = xy[g, 1]
        tx0 = max(0, min(tiles_x, int(math.floor((float(ug.item()) - r) / TILE_SIZE))))
        tx1 = max(0, min(tiles_x, int(math.floor((float(ug.item()) + r) / TILE_SIZE)) + 1))
        ty0 = max(0, min(tiles_y, int(math.floor((float(vg.item()) - r) / TILE_SIZE))))
        ty1 = max(0, min(tiles_y, int(math.floor((float(vg.item()) + r) / TILE_SIZE)) + 1))
        x0 = tx0 * TILE_SIZE
        x1 = min(W, tx1 * TILE_SIZE)
        y0 = ty0 * TILE_SIZE
        y1 = min(H, ty1 * TILE_SIZE)
        if x1 <= x0 or y1 <= y0:
            continue

        dx = xx[y0:y1, x0:x1] - ug
        dy = yy[y0:y1, x0:x1] - vg
        a, b_c, c = conic[g, 0], conic[g, 1], conic[g, 2]
        power = -0.5 * (a * dx * dx + 2.0 * b_c * dx * dy + c * dy * dy)
        zg = depth[g]
        if depth_tau > 1e-6:
            vis_h = torch.sigmoid((hd_cut_base[y0:y1, x0:x1] - zg) / float(depth_tau))
            in_z = zg <= (hd_cut_base[y0:y1, x0:x1] + 8.0 * float(depth_tau))
        else:
            vis_h = (zg <= hd_cut_base[y0:y1, x0:x1]).to(dtype)
            in_z = zg <= hd_cut_base[y0:y1, x0:x1]

        G = torch.exp(power.clamp(min=-20.0, max=0.0))
        alpha_raw = opac[g] * G * vis_h
        active = in_z & (power <= 0.0) & (power >= -14.0) & (alpha_raw >= (1.0 / 255.0)) & (T[y0:y1, x0:x1] >= 1e-4)
        alpha = torch.where(active, alpha_raw.clamp(max=0.99), torch.zeros_like(alpha_raw))
        test_T = T[y0:y1, x0:x1] * (1.0 - alpha)
        keep = active & (test_T >= 1e-4)
        alpha_eff = torch.where(keep, alpha, torch.zeros_like(alpha))

        T_sub = T[y0:y1, x0:x1]
        w = alpha_eff * T_sub
        C_new = C.clone()
        C_new[y0:y1, x0:x1] = C[y0:y1, x0:x1] + w.unsqueeze(-1) * rgb[g].view(1, 1, 3)
        T_new = T.clone()
        T_new[y0:y1, x0:x1] = T_sub * (1.0 - alpha_eff)
        C, T = C_new, T_new

    out_rgb = C + T.unsqueeze(-1) * bg_rgb
    out_alpha = 1.0 - T
    return out_rgb, out_alpha


def rasterize_cylindrical_hair(
    xy: torch.Tensor,
    depth: torch.Tensor,
    conic: torch.Tensor,
    rgb: torch.Tensor,
    opac: torch.Tensor,
    radius_px: torch.Tensor,
    bg_rgb: torch.Tensor,
    head_depth: torch.Tensor,
    *,
    head_margin: float = 0.0020,
    depth_tau: float = 0.0012,
    use_cuda_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable front-to-back cylindrical 3D Gaussian rasterizer (CUDA tiled + CPU fallback)."""
    if use_cuda_kernel and xy.is_cuda and get_gaussian_hair_cuda_dll() is not None:
        return _GaussianHairRasterizeCUDA.apply(
            xy, depth, conic, rgb, opac, radius_px, bg_rgb, head_depth, float(head_margin), float(depth_tau)
        )
    return rasterize_gaussians_reference_torch(
        xy, depth, conic, rgb, opac, radius_px, bg_rgb, head_depth,
        head_margin=head_margin, depth_tau=depth_tau,
    )


def compute_gabor_orientation_map(
    img_rgb_u8: np.ndarray,
    *,
    n_angles: int = 24,
    ksize: int = 17,
    sigma: float = 3.2,
    lambd: float = 6.5,
    gamma: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 2D strand orientation field `(cos 2*theta, sin 2*theta)` and confidence via Gabor bank.

    Matches GaussianHair's 2D orientation supervision convention: tangent angle `theta` is encoded
    modulo `pi` as `(cos 2*theta, sin 2*theta)` so antiparallel directions `(t, -t)` map identically.

    Returns:
        orient_vec: `(H, W, 2)` float32 `[cos(2*theta), sin(2*theta)]` aligned with fiber tangent
        conf:       `(H, W)` float32 normalized anisotropy confidence in `[0, 1]`
    """
    gray = cv2.cvtColor(img_rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Contrast-normalize locally so bright champagne hair ridges have strong Gabor response!
    blur = cv2.GaussianBlur(gray, (0, 0), 5.0)
    hp = gray - blur

    H, W = gray.shape
    responses = np.zeros((n_angles, H, W), dtype=np.float32)
    thetas = np.linspace(0.0, math.pi, n_angles, endpoint=False, dtype=np.float32)
    for idx, th in enumerate(thetas):
        # OpenCV Gabor `theta` is normal to parallel stripes -> hair fiber runs along `th + pi/2`!
        kern = cv2.getGaborKernel((ksize, ksize), sigma, float(th), lambd, gamma, 0.0, ktype=cv2.CV_32F)
        kern -= float(kern.mean())
        resp = cv2.filter2D(hp, cv2.CV_32F, kern)
        responses[idx] = np.abs(resp)

    best_i = np.argmax(responses, axis=0)
    best_v = np.take_along_axis(responses, best_i[None, :, :], axis=0)[0]
    med_v = np.median(responses, axis=0)
    conf = np.clip((best_v - med_v) / np.maximum(best_v + 1e-4, 0.015), 0.0, 1.0).astype(np.float32)

    # Fiber tangent angle = best_theta + pi/2 (so 2*phi = 2*th + pi -> negate cos2/sin2)
    fiber_theta = thetas[best_i] + (0.5 * math.pi)
    orient_vec = np.stack([np.cos(2.0 * fiber_theta), np.sin(2.0 * fiber_theta)], axis=-1).astype(np.float32)
    return orient_vec, conf


def compute_ssim_loss(
    pred_hwc: torch.Tensor,
    target_hwc: torch.Tensor,
    *,
    window_size: int = 11,
    mask_hw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable `1 - SSIM` photometric loss on `(H, W, 3)` tensors in `[0, 1]`."""
    x = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    y = target_hwc.permute(2, 0, 1).unsqueeze(0)
    pad = window_size // 2

    # Separable 1D Gaussian kernel -> 2D window
    coords = torch.arange(window_size, device=x.device, dtype=x.dtype) - pad
    g1 = torch.exp(-(coords * coords) / (2.0 * 1.5 * 1.5))
    g1 = g1 / g1.sum()
    win = (g1[:, None] * g1[None, :]).view(1, 1, window_size, window_size).expand(3, 1, window_size, window_size)

    mu_x = F.conv2d(x, win, padding=pad, groups=3)
    mu_y = F.conv2d(y, win, padding=pad, groups=3)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sig_x2 = (F.conv2d(x * x, win, padding=pad, groups=3) - mu_x2).clamp(min=0.0)
    sig_y2 = (F.conv2d(y * y, win, padding=pad, groups=3) - mu_y2).clamp(min=0.0)
    sig_xy = F.conv2d(x * y, win, padding=pad, groups=3) - mu_xy

    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2))
    loss_map = (1.0 - ssim_map).mean(dim=1).squeeze(0)  # (H, W)
    if mask_hw is not None:
        w = mask_hw.to(dtype=loss_map.dtype)
        return (loss_map * w).sum() / w.sum().clamp(min=1.0)
    return loss_map.mean()


def export_gaussian_hair_ply(
    path: str | Path,
    cyl: CylindricalGaussians,
    rgb_srgb: torch.Tensor,
    opac: torch.Tensor,
) -> dict[str, Any]:
    """Export cylindrical 3D hair Gaussians to standard 3DGS binary `.ply` (Three.js / SuperSplat ready)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    xyz = cyl.means.detach().cpu().numpy().astype(np.float32)
    t_vec = cyl.tangents.detach().cpu().numpy().astype(np.float64)
    sl = cyl.s_len.detach().cpu().numpy().astype(np.float32)
    sr = cyl.s_rad.detach().cpu().numpy().astype(np.float32)
    rgb = rgb_srgb.detach().clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    op = opac.detach().clamp(1e-4, 1.0 - 1e-4).cpu().numpy().astype(np.float32)

    # Build orthonormal frame [t, n, b] -> unit quaternion [w, x, y, z] for standard 3DGS viewers
    near_x = np.abs(t_vec[:, 0]) > 0.9
    r_aux = np.zeros_like(t_vec)
    r_aux[near_x, 1] = 1.0
    r_aux[~near_x, 0] = 1.0
    n_vec = np.cross(t_vec, r_aux)
    n_vec /= np.maximum(np.linalg.norm(n_vec, axis=1, keepdims=True), 1e-8)
    b_vec = np.cross(t_vec, n_vec)
    R = np.stack([t_vec, n_vec, b_vec], axis=2)

    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    q = np.zeros((len(R), 4), dtype=np.float64)
    m0 = tr > 0.0
    if np.any(m0):
        s = np.sqrt(np.maximum(tr[m0] + 1.0, 1e-12)) * 2.0
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (R[m0, 2, 1] - R[m0, 1, 2]) / s
        q[m0, 2] = (R[m0, 0, 2] - R[m0, 2, 0]) / s
        q[m0, 3] = (R[m0, 1, 0] - R[m0, 0, 1]) / s
    m1 = (~m0) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    if np.any(m1):
        s = np.sqrt(np.maximum(1.0 + R[m1, 0, 0] - R[m1, 1, 1] - R[m1, 2, 2], 1e-12)) * 2.0
        q[m1, 0] = (R[m1, 2, 1] - R[m1, 1, 2]) / s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (R[m1, 0, 1] + R[m1, 1, 0]) / s
        q[m1, 3] = (R[m1, 0, 2] + R[m1, 2, 0]) / s
    m2 = (~m0) & (~m1) & (R[:, 1, 1] > R[:, 2, 2])
    if np.any(m2):
        s = np.sqrt(np.maximum(1.0 + R[m2, 1, 1] - R[m2, 0, 0] - R[m2, 2, 2], 1e-12)) * 2.0
        q[m2, 0] = (R[m2, 0, 2] - R[m2, 2, 0]) / s
        q[m2, 1] = (R[m2, 0, 1] + R[m2, 1, 0]) / s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (R[m2, 1, 2] + R[m2, 2, 1]) / s
    m3 = (~m0) & (~m1) & (~m2)
    if np.any(m3):
        s = np.sqrt(np.maximum(1.0 + R[m3, 2, 2] - R[m3, 0, 0] - R[m3, 1, 1], 1e-12)) * 2.0
        q[m3, 0] = (R[m3, 1, 0] - R[m3, 0, 1]) / s
        q[m3, 1] = (R[m3, 0, 2] + R[m3, 2, 0]) / s
        q[m3, 2] = (R[m3, 1, 2] + R[m3, 2, 1]) / s
        q[m3, 3] = 0.25 * s
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)

    c0 = 0.28209479177387814
    f_dc = (rgb - 0.5) / c0
    opac_logit = np.log(op / (1.0 - op))
    log_scales = np.log(np.maximum(np.stack([sl, sr, sr], axis=1), 1e-6))

    n = len(xyz)
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {n}",
            "property float x", "property float y", "property float z",
            "property float nx", "property float ny", "property float nz",
            "property float f_dc_0", "property float f_dc_1", "property float f_dc_2",
            "property float opacity",
            "property float scale_0", "property float scale_1", "property float scale_2",
            "property float rot_0", "property float rot_1", "property float rot_2", "property float rot_3",
            "end_header\n",
        ]
    ).encode("ascii")
    arr = np.zeros((n, 17), dtype=np.float32)
    arr[:, 0:3] = xyz
    arr[:, 3:6] = t_vec.astype(np.float32)
    arr[:, 6:9] = f_dc
    arr[:, 9] = opac_logit
    arr[:, 10:13] = log_scales
    arr[:, 13:17] = q.astype(np.float32)
    with open(out_p, "wb") as fp:
        fp.write(header)
        fp.write(arr.tobytes())

    return {
        "path": str(out_p),
        "n_gaussians": int(n),
        "size_mb": round(out_p.stat().st_size / 1e6, 2),
        "mean_s_len_mm": round(float(sl.mean() * 1000.0), 3),
        "mean_s_rad_mm": round(float(sr.mean() * 1000.0), 3),
    }


def load_gaussian_hair_ply(path: str | Path) -> dict[str, np.ndarray]:
    """Lossless loader for binary little-endian Gaussian hair `.ply` exported by `export_gaussian_hair_ply`."""
    raw = Path(path).read_bytes()
    marker = b"end_header\n"
    idx = raw.index(marker)
    hdr = raw[:idx].decode("ascii")
    n = 0
    for line in hdr.splitlines():
        if line.startswith("element vertex "):
            n = int(line.split()[-1])
    arr = np.frombuffer(raw[idx + len(marker):], dtype=np.float32).reshape(n, 17).copy()
    c0 = 0.28209479177387814
    rgb = np.clip(arr[:, 6:9] * c0 + 0.5, 0.0, 1.0)
    opac = 1.0 / (1.0 + np.exp(-np.clip(arr[:, 9], -12.0, 12.0)))
    scales = np.exp(arr[:, 10:13])
    return {
        "xyz": arr[:, 0:3],
        "tangents": arr[:, 3:6],
        "rgb": rgb,
        "opacity": opac.astype(np.float32),
        "scales": scales.astype(np.float32),
        "rot_quat": arr[:, 13:17],
    }


def agx_filmic_tonemap_torch(lin_rgb: torch.Tensor) -> torch.Tensor:
    """Clean-room AgX-matched filmic display curve (linear Rec.709 -> display sRGB in [0, 1]).

    Matches Blender 5.x Cycles AgX neutral roll-off: preserves deep dark shadows (no lifted blacks),
    applies soft inset desaturation on bright highlights, and exact IEC 61966-2-1 sRGB encoding.
    """
    x = lin_rgb.clamp(min=0.0)
    # Subtle highlight inset preserving dark-hair hue while rolling off bright blonde smoothly
    m_in = torch.tensor(
        [[0.92, 0.04, 0.04], [0.02, 0.94, 0.04], [0.02, 0.04, 0.94]],
        device=x.device, dtype=x.dtype,
    )
    m_out = torch.linalg.inv(m_in)
    xi = x @ m_in.T
    # Filmic curve with unity dark slope (1:1 linear blacks -> deep rich dark brown) and soft HDR shoulder
    xc = xi / (1.0 + 0.62 * xi)
    xo = (xc @ m_out.T).clamp(0.0, 1.0)
    return _linear_to_srgb_t(xo)


def build_matched_light_rig(env_name: str = "studio_matched", bald_cfg: dict | None = None) -> GaussianHairLightRig:
    """Build a calibrated GaussianHairLightRig matched directly to Blender Cycles `render_studio_hair_cycles.py` envs."""
    e = str(env_name).lower()
    if e == "neutral_diffuse":
        return GaussianHairLightRig(
            lights=[
                StudioLight((0.0, -0.10, 1.0), (1.0, 1.0, 1.0), 0.42),
                StudioLight((0.0, -1.0, 0.18), (1.0, 1.0, 1.0), 0.36),
                StudioLight((0.0, 1.0, 0.22), (1.0, 1.0, 1.0), 0.34),
            ],
            ambient_color=(1.0, 1.0, 1.0), ambient_intensity=0.44,
            spec_r_weight=0.07, spec_trt_weight=0.22, tt_weight=0.18, local_scatter_weight=0.78, sigma_ext=4.0, exposure=0.95,
        )
    if e == "directional_key":
        return GaussianHairLightRig(
            lights=[
                StudioLight((0.62, -0.62, 0.49), (1.0, 0.99, 0.97), 1.15),
                StudioLight((-0.78, -0.61, 0.09), (0.96, 0.98, 1.0), 0.16),
            ],
            ambient_color=(0.94, 0.96, 1.0), ambient_intensity=0.14,
            spec_r_weight=0.11, spec_trt_weight=0.26, tt_weight=0.18, local_scatter_weight=0.75, sigma_ext=4.2, exposure=0.92,
        )
    if e == "backlight":
        return GaussianHairLightRig(
            lights=[
                StudioLight((0.39, 0.82, 0.41), (1.0, 0.99, 0.98), 1.10),
                StudioLight((-0.39, 0.82, 0.41), (1.0, 0.99, 0.98), 1.10),
                StudioLight((0.0, -0.99, 0.16), (0.98, 0.99, 1.0), 0.24),
            ],
            ambient_color=(0.92, 0.94, 0.98), ambient_intensity=0.14,
            spec_r_weight=0.08, spec_trt_weight=0.24, tt_weight=0.48, local_scatter_weight=0.72, sigma_ext=4.0, exposure=0.92,
        )
    if e == "grazing_rim":
        return GaussianHairLightRig(
            lights=[
                StudioLight((0.97, 0.08, 0.20), (1.0, 1.0, 1.0), 1.00),
                StudioLight((-0.97, 0.08, 0.20), (1.0, 1.0, 1.0), 1.00),
                StudioLight((0.0, -0.98, 0.19), (0.98, 0.99, 1.0), 0.18),
            ],
            ambient_color=(0.92, 0.94, 0.98), ambient_intensity=0.12,
            spec_r_weight=0.11, spec_trt_weight=0.24, tt_weight=0.26, local_scatter_weight=0.72, sigma_ext=4.2, exposure=0.92,
        )
    if e == "hdr_env":
        return GaussianHairLightRig(
            lights=[
                StudioLight((0.55, -0.62, 0.56), (1.00, 0.96, 0.89), 1.05),
                StudioLight((-0.45, 0.35, 0.82), (0.78, 0.88, 1.00), 0.36),
            ],
            ambient_color=(0.76, 0.86, 1.00), ambient_intensity=0.26,
            spec_r_weight=0.10, spec_trt_weight=0.25, tt_weight=0.22, local_scatter_weight=0.76, sigma_ext=4.0, exposure=0.94,
        )
    # Default: calibrated studio_matched 6-softbox condensation matching Cycles studio_matched irradiance!
    return GaussianHairLightRig(
        lights=[
            StudioLight((0.50, -0.79, 0.35), (1.00, 0.96, 0.97), 0.44),
            StudioLight((-0.68, -0.72, 0.14), (0.98, 0.97, 1.00), 0.26),
            StudioLight((-0.93, 0.05, 0.34), (1.00, 0.96, 0.97), 0.22),
            StudioLight((0.00, -0.05, 1.00), (1.00, 0.96, 0.97), 0.34),
            StudioLight((0.53, 0.77, 0.34), (1.00, 0.95, 0.95), 0.36),
            StudioLight((-0.54, 0.78, 0.31), (1.00, 0.95, 0.95), 0.34),
        ],
        ambient_color=(0.98, 0.96, 0.97), ambient_intensity=0.22,
        cuticle_tilt_deg=2.4, spec_r_weight=0.075, spec_trt_weight=0.24, tt_weight=0.22,
        local_scatter_weight=0.78, sigma_ext=4.2, grid_res=56, exposure=0.96,
    )


__all__ = [
    "CylindricalGaussians",
    "StudioLight",
    "GaussianHairLightRig",
    "get_gaussian_hair_cuda_dll",
    "subdivide_strands_torch",
    "strands_to_cylindrical_gaussians",
    "project_cylindrical_gaussians",
    "compute_hair_transmittance_multi_light",
    "compute_gaussian_hair_scattering",
    "rasterize_gaussians_reference_torch",
    "rasterize_cylindrical_hair",
    "compute_gabor_orientation_map",
    "compute_ssim_loss",
    "export_gaussian_hair_ply",
    "load_gaussian_hair_ply",
    "agx_filmic_tonemap_torch",
    "build_matched_light_rig",
]

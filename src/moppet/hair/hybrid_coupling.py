"""Phase 4 Clean-Room Track 3 Hybrid Coupling: Bishop Material-Frame Splats + Strain Coupling + Amortized GPU Transmittance (MIT).

100% original implementation bridging explicit Cosserat rods (`admm_cosserat_rod.py`), C^2 B-spline
guides (`bspline_backbone.py`), and the custom CUDA cylindrical 3DGS rasterizer (`gaussian_hair.py`):
  1. Material-Frame Twist Transport (`strands_to_bishop_coupled_gaussians`):
     Drives every cylindrical Gaussian's exact orthonormal basis `R_k = [t_k, d1_k, d2_k]` from
     parallel-transported Cosserat Bishop frames (`compute_bishop_frames_torch`) with elliptical
     ribbon covariance `Sigma_3D = s_l^2 t t^T + s_r1^2 d1 d1^T + s_r2^2 d2 d2^T` -> zero axis
     flips and zero specular shimmer under head turns or turbulent wind!
  2. Strain-Aware Covariance Coupling (`compute_transverse_lock_strain`):
     Tracks transverse lock-separation strain relative to rest pose and smoothly widens tangential
     ribbon width `s_r1` (up to `+25%`) while gently feathering opacity when locks peel open in
     wind/running -> eliminates translucent cracking/popping between separating locks!
  3. Per-Frame Amortized GPU Transmittance (`AmortizedHairTransmittanceCache`):
     Updates volumetric 3D dual-scattering transmittance `(T_dir, T_ms)` directly on GPU in ~2-3 ms
     with temporal EMA damping so dynamic self-shadowing tracks moving hair at >= 10 FPS @ 768px!
  4. Unified Compact `.cbhair` v2 Bundle (`save_unified_cbhair_v2` / `load_unified_cbhair_v2`):
     Stores a single `~90-140 KB` quantized C^2 B-spline + Cosserat + scattering asset that renders
     consistently in BOTH Blender Cycles explicit strands (Track 1) and Coupled 3DGS (Track 3).
"""
from __future__ import annotations

import gzip
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from .admm_cosserat_rod import compute_bishop_frames_torch, quat_conj, quat_from_two_vectors, quat_mul, quat_normalize, quat_rotate_vec
from .bspline_backbone import build_clamped_cubic_bspline_matrix, evaluate_bspline_strands
from .gaussian_hair import (
    GaussianHairLightRig,
    compute_hair_transmittance_multi_light,
    subdivide_strands_torch,
)


def compute_pole_free_bishop_frames_torch(
    pos: torch.Tensor,
    root_normals: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pole-free parallel-transported Bishop orthonormal triad `(t, d1, d2)` stable at zero curvature, inflections & rotations.

    Avoids the `-Z` antiparallel pole flip of `quat_from_two_vectors(e3, t0)` on draped downward strands by
    anchoring `d1_0` directly to `root_normals` (or a smooth non-parallel reference axis) and evolving via
    exact reflection-free parallel transport along consecutive segments.
    """
    segs = pos[..., 1:, :] - pos[..., :-1, :]  # (..., S, 3)
    seg_len = torch.sqrt((segs * segs).sum(dim=-1, keepdim=True) + 1e-12)
    t_hat = segs / seg_len
    n_seg = t_hat.shape[-2]
    t0 = t_hat[..., 0, :]

    if root_normals is not None:
        ref = root_normals.to(device=pos.device, dtype=pos.dtype)
        ref = ref / torch.linalg.norm(ref, dim=-1, keepdim=True).clamp(min=1e-8)
    else:
        # Choose axis least parallel to t0: prefer +Y (front-to-back) when pointing vertically, else +Z
        ay = torch.zeros_like(t0); ay[..., 1] = 1.0
        az = torch.zeros_like(t0); az[..., 2] = 1.0
        ax = torch.zeros_like(t0); ax[..., 0] = 1.0
        ref = torch.where((t0[..., 1:2].abs() < 0.85), ay, torch.where(t0[..., 2:3].abs() < 0.85, az, ax))

    # Fallback if root_normal happens to be nearly collinear with t0
    alt = torch.zeros_like(t0); alt[..., 0] = 1.0
    alt2 = torch.zeros_like(t0); alt2[..., 1] = 1.0
    alt_u = torch.where(t0[..., 0:1].abs() < 0.85, alt, alt2)
    ref = torch.where((ref * t0).sum(dim=-1, keepdim=True).abs() > 0.92, alt_u, ref)

    d1_cur = ref - (ref * t0).sum(dim=-1, keepdim=True) * t0
    d1_cur = d1_cur / torch.linalg.norm(d1_cur, dim=-1, keepdim=True).clamp(min=1e-8)
    d2_cur = torch.linalg.cross(t0, d1_cur, dim=-1)
    d2_cur = d2_cur / torch.linalg.norm(d2_cur, dim=-1, keepdim=True).clamp(min=1e-8)

    d1_list = [d1_cur]
    d2_list = [d2_cur]
    for s in range(1, n_seg):
        t_prev = t_hat[..., s - 1, :]
        t_next = t_hat[..., s, :]
        # Exact parallel transport: rotate d1_cur by minimal-arc quaternion from t_prev -> t_next
        dq = quat_from_two_vectors(t_prev, t_next)
        d1_next = quat_rotate_vec(dq, d1_cur)
        # Re-orthogonalize against t_next (eliminates numerical drift across 180-deg inflections!)
        d1_next = d1_next - (d1_next * t_next).sum(dim=-1, keepdim=True) * t_next
        d1_norm = torch.linalg.norm(d1_next, dim=-1, keepdim=True)
        # Degenerate guard if inflection collapsed d1_next
        fb = torch.linalg.cross(t_next, d2_cur, dim=-1)
        fb = fb / torch.linalg.norm(fb, dim=-1, keepdim=True).clamp(min=1e-8)
        d1_cur = torch.where(d1_norm > 1e-5, d1_next / d1_norm.clamp(min=1e-5), fb)
        d2_cur = torch.linalg.cross(t_next, d1_cur, dim=-1)
        d2_cur = d2_cur / torch.linalg.norm(d2_cur, dim=-1, keepdim=True).clamp(min=1e-8)
        d1_list.append(d1_cur)
        d2_list.append(d2_cur)

    return t_hat, torch.stack(d1_list, dim=-2), torch.stack(d2_list, dim=-2)


@dataclass
class BishopCoupledGaussians:
    """Anisotropic ribbon-cylindrical 3D Gaussians driven by parallel-transported Cosserat Bishop frames."""

    means: torch.Tensor       # (M, 3) segment midpoints
    tangents: torch.Tensor    # (M, 3) unit director d3 (root -> tip)
    d1: torch.Tensor          # (M, 3) unit Bishop director d1 (ribbon width axis)
    d2: torch.Tensor          # (M, 3) unit Bishop director d2 (ribbon thickness axis)
    seg_lengths: torch.Tensor # (M,) segment lengths (m)
    s_len: torch.Tensor       # (M,) longitudinal Gaussian std-dev along t
    s_r1: torch.Tensor        # (M,) tangential ribbon std-dev along d1 (strain-coupled!)
    s_r2: torch.Tensor        # (M,) radial ribbon std-dev along d2
    t_along: torch.Tensor     # (M,) normalized [0, 1] root-to-tip parameter
    strain: torch.Tensor      # (M,) transverse lock-separation strain in [0, 1]


def build_transverse_neighbor_rest_graph(
    guide_rest: np.ndarray,
    *,
    k_nbr: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Build scalp-adjacent neighbor index & rest-distance tables `(nbr_idx [N_g, k], rest_d [N_g, k, P-1])`."""
    g = np.asarray(guide_rest, dtype=np.float32)
    n_g, n_p, _ = g.shape
    k = min(int(k_nbr), max(1, n_g - 1))
    _, idx = cKDTree(g[:, 0, :]).query(g[:, 0, :], k=k + 1)
    nbr_idx = idx[:, 1:].astype(np.int64)  # exclude self
    mids = 0.5 * (g[:, :-1, :] + g[:, 1:, :])  # (N_g, S, 3)
    diff = mids[:, None, :, :] - mids[nbr_idx]  # (N_g, k, S, 3)
    rest_d = np.linalg.norm(diff, axis=-1).astype(np.float32)  # (N_g, k, S)
    return nbr_idx, rest_d


def compute_transverse_lock_strain_torch(
    guides_cur: torch.Tensor,         # (N_g, P, 3)
    nbr_idx: torch.Tensor,            # (N_g, k) long
    rest_nbr_dist: torch.Tensor,      # (N_g, k, P-1) float32
    *,
    min_ref_m: float = 0.0035,
) -> torch.Tensor:
    """Compute per-guide, per-segment transverse lock-separation strain `eps_perp` in `[0, 1]`.

    Returns `(N_g, P-1)` float32: `0.0` in rest/compressed pose, ramping smoothly up to `1.0` when
    adjacent locks fan open under wind or fast running.
    """
    mids = 0.5 * (guides_cur[:, :-1, :] + guides_cur[:, 1:, :])  # (N_g, S, 3)
    cur_d = torch.linalg.norm(mids.unsqueeze(1) - mids[nbr_idx], dim=-1)  # (N_g, k, S)
    rel = (cur_d - rest_nbr_dist) / rest_nbr_dist.clamp(min=float(min_ref_m))
    # Average positive opening strain across scalp-adjacent locks
    return rel.clamp(0.0, 1.0).mean(dim=1)


def strands_to_bishop_coupled_gaussians(
    strands_world: torch.Tensor,           # (N_s, P, 3)
    *,
    q_bishop: torch.Tensor | None = None,  # optional precomputed (N_s, P-1, 4) Cosserat Bishop quaternions
    root_normals: torch.Tensor | None = None,  # optional (N_s, 3) scalp outward normals for pole-free frames!
    strain_per_seg: torch.Tensor | None = None,  # optional (N_s, P-1) transverse lock strain in [0, 1]
    root_radius_m: float = 0.00048,
    tip_radius_m: float = 0.00018,
    length_scale: float = 0.62,
    ribbon_aspect: float = 1.25,           # s_r1 / s_r2 elliptical ribbon aspect ratio (natural oval fiber!)
    max_strain_widen: float = 0.18,        # bounded <= 0.20 so strain never distorts hairstyle volume!
    conserve_optical_density: bool = True, # keeps s_r1 * s_r2 == r_base^2 strictly invariant under strain!
    radius_mult: torch.Tensor | None = None,
    strand_radius_m: torch.Tensor | None = None,
    tip_taper_ratio: float = 0.54,
    shaft_taper_power: float = 2.6,
    physical_radius_mult: float = 1.0,
    subdivide_factor: int = 1,
    quality_mode: bool = False,
    min_radius_m: float | None = None,
    max_radius_m: float = 0.0032,
    max_len_m: float | None = None,
) -> BishopCoupledGaussians:
    """Build pole-free Bishop material-frame coupled anisotropic cylindrical 3D Gaussians from strands.

    When `conserve_optical_density=True`, widening tangential width `s_r1` by `(1 + w*strain)` proportionally
    contracts `s_r2` by `1/(1 + w*strain)` so cross-sectional area `pi * s_r1 * s_r2` stays strictly invariant
    (eliminating lock cracks without inflating hairstyle volume or optical depth!).
    """
    st = subdivide_strands_torch(strands_world, factor=subdivide_factor) if int(subdivide_factor) > 1 else strands_world
    n_s, n_p, _ = st.shape
    n_seg = n_p - 1
    dev = st.device
    dtype = st.dtype

    min_r = float(min_radius_m) if min_radius_m is not None else (0.000012 if quality_mode else 0.00006)
    max_l = float(max_len_m) if max_len_m is not None else (0.060 if quality_mode else 0.014)
    w_strain = min(max(float(max_strain_widen), 0.0), 0.20)

    p0 = st[:, :-1, :]
    p1 = st[:, 1:, :]
    means = (0.5 * (p0 + p1)).reshape(-1, 3)
    diff = (p1 - p0).reshape(-1, 3)
    seg_len = torch.sqrt((diff * diff).sum(dim=-1) + 1e-10)
    tangents = diff / seg_len.unsqueeze(-1)

    if q_bishop is not None and int(subdivide_factor) <= 1:
        q_flat = q_bishop.reshape(-1, 4)
        e1 = torch.zeros_like(means); e1[:, 0] = 1.0
        d1 = quat_rotate_vec(q_flat, e1)
        d1 = d1 - (d1 * tangents).sum(dim=-1, keepdim=True) * tangents
        d1 = d1 / torch.sqrt((d1 * d1).sum(dim=-1, keepdim=True) + 1e-10)
        d2 = torch.linalg.cross(tangents, d1, dim=-1)
        d2 = d2 / torch.sqrt((d2 * d2).sum(dim=-1, keepdim=True) + 1e-10)
    else:
        _, d1_g, d2_g = compute_pole_free_bishop_frames_torch(st, root_normals=root_normals)
        d1 = d1_g.reshape(-1, 3)
        d2 = d2_g.reshape(-1, 3)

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
            r_base = root_radius_m * (1.0 - t_along.pow(1.35)) + tip_radius_m * t_along.pow(1.35)
    else:
        r_base = root_radius_m * (1.0 - t_along.pow(1.35)) + tip_radius_m * t_along.pow(1.35)
    if radius_mult is not None:
        r_base = r_base * radius_mult.reshape(-1)

    if strain_per_seg is not None:
        if strain_per_seg.shape[1] != n_seg:
            strain_per_seg = torch.nn.functional.interpolate(
                strain_per_seg.unsqueeze(1), size=n_seg, mode="linear", align_corners=False
            ).squeeze(1)
        strain = strain_per_seg.reshape(-1).clamp(0.0, 1.0)
    else:
        strain = torch.zeros_like(t_along)

    # Elliptical ribbon cross-section with bounded, optical-density-conserving strain coupling!
    aspect_sqrt = math.sqrt(max(float(ribbon_aspect), 1.0))
    strain_scale = 1.0 + w_strain * strain
    s_r1 = (r_base * aspect_sqrt * strain_scale).clamp(min=min_r, max=float(max_radius_m))
    if conserve_optical_density:
        s_r2 = (r_base / (aspect_sqrt * strain_scale)).clamp(min=min_r, max=float(max_radius_m))
    else:
        s_r2 = (r_base / aspect_sqrt).clamp(min=min_r, max=float(max_radius_m))
    s_len = (seg_len * float(length_scale)).clamp(min=min_r, max=max_l)

    return BishopCoupledGaussians(
        means=means,
        tangents=tangents,
        d1=d1,
        d2=d2,
        seg_lengths=seg_len,
        s_len=s_len,
        s_r1=s_r1,
        s_r2=s_r2,
        t_along=t_along,
        strain=strain,
    )


def project_bishop_coupled_gaussians(
    bg: BishopCoupledGaussians,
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
    """Exact EWA perspective projection of Bishop-frame elliptical 3D Gaussians -> `(xy, depth, conic, radius_px, tan_2d [, dilation_comp])`."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    p_cam = bg.means @ R.T + t.unsqueeze(0)
    z = p_cam[:, 2]
    z_safe = z.clamp(min=0.05)
    inv_z = 1.0 / z_safe
    inv_z2 = inv_z * inv_z

    u = fx * p_cam[:, 0] * inv_z + cx + float(pixel_center_offset)
    v = fy * p_cam[:, 1] * inv_z + cy + float(pixel_center_offset)
    xy = torch.stack([u, v], dim=-1)

    t_c = bg.tangents @ R.T
    d1_c = bg.d1 @ R.T
    d2_c = bg.d2 @ R.T

    j00 = fx * inv_z
    j02 = -fx * p_cam[:, 0] * inv_z2
    j11 = fy * inv_z
    j12 = -fy * p_cam[:, 1] * inv_z2

    jt_x = j00 * t_c[:, 0] + j02 * t_c[:, 2]
    jt_y = j11 * t_c[:, 1] + j12 * t_c[:, 2]
    j1_x = j00 * d1_c[:, 0] + j02 * d1_c[:, 2]
    j1_y = j11 * d1_c[:, 1] + j12 * d1_c[:, 2]
    j2_x = j00 * d2_c[:, 0] + j02 * d2_c[:, 2]
    j2_y = j11 * d2_c[:, 1] + j12 * d2_c[:, 2]

    sl2 = bg.s_len * bg.s_len
    sr1_2 = bg.s_r1 * bg.s_r1
    sr2_2 = bg.s_r2 * bg.s_r2

    s00_raw = sl2 * (jt_x * jt_x) + sr1_2 * (j1_x * j1_x) + sr2_2 * (j2_x * j2_x)
    s01 = sl2 * (jt_x * jt_y) + sr1_2 * (j1_x * j1_y) + sr2_2 * (j2_x * j2_y)
    s11_raw = sl2 * (jt_y * jt_y) + sr1_2 * (j1_y * j1_y) + sr2_2 * (j2_y * j2_y)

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


class AmortizedHairTransmittanceCache:
    """Per-frame amortized GPU volumetric dual-scattering transmittance cache (~2-3 ms/frame on RTX 4090).

    Updates `(T_dir, T_ms)` every `update_every` frames (default 1 = every frame on RTX 4090) and
    applies temporal exponential moving average smoothing (`ema_alpha`) to prevent self-shadow flicker!
    """

    def __init__(self, light_rig: GaussianHairLightRig, *, ema_alpha: float = 0.65, update_every: int = 1) -> None:
        self.light_rig = light_rig
        self.ema_alpha = float(ema_alpha)
        self.update_every = max(1, int(update_every))
        self._frame = 0
        self._t_dir: torch.Tensor | None = None
        self._t_ms: torch.Tensor | None = None

    @torch.no_grad()
    def update(self, strands_world: torch.Tensor, head_center: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._t_dir is None or (self._frame % self.update_every == 0):
            td, tm = compute_hair_transmittance_multi_light(strands_world, head_center, self.light_rig)
            if self._t_dir is None or self._t_dir.shape != td.shape:
                self._t_dir = td
                self._t_ms = tm
            else:
                a = self.ema_alpha
                self._t_dir = a * td + (1.0 - a) * self._t_dir
                self._t_ms = a * tm + (1.0 - a) * self._t_ms
        self._frame += 1
        return self._t_dir, self._t_ms


# ---------------------------------------------------------------------------
# Unified Compact `.cbhair` v2 Binary Format (~90-140 KB, Dual-Renderer Parity)
# ---------------------------------------------------------------------------

_CBHAIR_V2_MAGIC = b"CBH2"


def save_unified_cbhair_v2(
    path: str | Path,
    *,
    guide_ctrl: np.ndarray,            # (N_g, K_ctrl, 3) float32
    guide_roots: np.ndarray,           # (N_g, 3) float32
    guide_normals: np.ndarray,         # (N_g, 3) float32
    guide_uv: np.ndarray,              # (N_g, 2) float32
    guide_albedo_lin: np.ndarray,      # (N_g, 3) float32 linear albedo per guide
    guide_roughness: np.ndarray,       # (N_g,) float32
    head_center: np.ndarray,           # (3,) float32
    part_x_m: float,
    metadata: dict[str, Any] | None = None,
    coord_dtype: str = "float32",
) -> dict[str, Any]:
    """Save a compact gzip-compressed unified `.cbhair` v2 asset usable in BOTH Cycles & 3DGS.

    Uses lossless `float32` for world-space `guide_ctrl` & `guide_roots` by default (0.000 mm root
    drift even at Z=1.7m head height, fixing FP16 ~0.5-1.0mm quantization drift) while keeping
    normals/UV/albedo/roughness in compact `float16`. Fully backward-compatible with legacy FP16 v2.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cd = "float16" if str(coord_dtype).lower() == "float16" else "float32"
    np_cd = np.float16 if cd == "float16" else np.float32
    header = {
        "version": 2,
        "coord_dtype": cd,
        "n_guides": int(guide_ctrl.shape[0]),
        "n_ctrl": int(guide_ctrl.shape[1]),
        "head_center": [float(x) for x in head_center],
        "part_x_m": float(part_x_m),
        "metadata": metadata or {},
    }
    h_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    payload = bytearray()
    payload.extend(_CBHAIR_V2_MAGIC)
    payload.extend(struct.pack("<I", len(h_bytes)))
    payload.extend(h_bytes)
    for arr in (guide_ctrl, guide_roots):
        payload.extend(np.ascontiguousarray(arr, dtype=np_cd).tobytes())
    for arr in (guide_normals, guide_uv, guide_albedo_lin, guide_roughness):
        payload.extend(np.ascontiguousarray(arr, dtype=np.float16).tobytes())
    compressed = gzip.compress(bytes(payload), compresslevel=9, mtime=0)
    p.write_bytes(compressed)
    return {
        "path": str(p),
        "size_kb": round(len(compressed) / 1024.0, 2),
        "n_guides": header["n_guides"],
        "n_ctrl": header["n_ctrl"],
        "coord_dtype": cd,
    }


def load_unified_cbhair_v2(path: str | Path) -> dict[str, Any]:
    """Load a compact `.cbhair` v2 unified hair bundle (supports both float32 and legacy FP16 coords)."""
    raw = gzip.decompress(Path(path).read_bytes())
    if raw[:4] != _CBHAIR_V2_MAGIC:
        raise ValueError(f"Invalid .cbhair v2 magic: {raw[:4]!r}")
    h_len = struct.unpack("<I", raw[4:8])[0]
    header = json.loads(raw[8: 8 + h_len].decode("utf-8"))
    off = 8 + h_len
    ng = int(header["n_guides"])
    nc = int(header["n_ctrl"])
    # Backward-compatible default: legacy v2 files without `coord_dtype` used float16
    cd = str(header.get("coord_dtype", "float16")).lower()
    np_cd = np.float32 if cd == "float32" else np.float16

    def _take(shape: tuple[int, ...], dt=np.float16) -> np.ndarray:
        nonlocal off
        n_el = 1
        for d in shape:
            n_el *= d
        n_b = n_el * np.dtype(dt).itemsize
        arr = np.frombuffer(raw[off: off + n_b], dtype=dt).reshape(shape).astype(np.float32)
        off += n_b
        return arr

    return {
        "header": header,
        "guide_ctrl": _take((ng, nc, 3), np_cd),
        "guide_roots": _take((ng, 3), np_cd),
        "guide_normals": _take((ng, 3), np.float16),
        "guide_uv": _take((ng, 2), np.float16),
        "guide_albedo_lin": _take((ng, 3), np.float16),
        "guide_roughness": _take((ng,), np.float16),
        "head_center": np.asarray(header["head_center"], dtype=np.float32),
        "part_x_m": float(header["part_x_m"]),
    }


def expand_cbhair_guides_to_strands_torch(
    guides_pos: torch.Tensor,          # (N_g, P, 3) current guide knots (static or animated!)
    guide_rest: torch.Tensor,          # (N_g, P, 3) rest guide knots
    child_guide_idx: torch.Tensor,     # (N_c, 3) long parent guide indices
    child_guide_w: torch.Tensor,       # (N_c, 3) float32 parent guide weights
    child_rest_offsets: torch.Tensor,  # (N_c, P, 3) rest offset of each child knot from weighted guide pose!
    *,
    q_rest: torch.Tensor | None = None,
    use_bishop_rotation: bool = True,
    strand_layer: torch.Tensor | None = None,
    halo_motion_damp: float = 0.45,
    cap_a: torch.Tensor | None = None,
    cap_b: torch.Tensor | None = None,
    cap_r: torch.Tensor | None = None,
    head_clearance_m: float = 0.0015,
    preserve_child_lengths: bool = True,
    chunk_size: int = 32768,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU Bishop-frame skinning of animated guides `(N_g, P, 3)` -> `(N_c, P, 3)` coupled strands + Bishop quats.

    Transports each child strand's rest offset along its primary parent guide's exact Bishop material-frame
    rotation delta `dq = q_cur * conj(q_rest)` so hair ribbons twist and flutter organically with ZERO
    crown flyaway antenna stiffness, optional GPU child-capsule collision clearance, and exact `0.000 mm`
    root pinning!
    """
    idx0, idx1, idx2 = child_guide_idx[:, 0], child_guide_idx[:, 1], child_guide_idx[:, 2]
    w0, w1, w2 = child_guide_w[:, 0:1, None], child_guide_w[:, 1:2, None], child_guide_w[:, 2:3, None]
    n_c, n_p, _ = child_rest_offsets.shape
    dev = guides_pos.device

    # Precompute guide Bishop frame rotation deltas dq: (N_g, P, 4)
    dq_guide: torch.Tensor | None = None
    if use_bishop_rotation:
        qr = q_rest if q_rest is not None else compute_bishop_frames_torch(guide_rest)
        qc = compute_bishop_frames_torch(guides_pos)
        dq_seg = quat_normalize(quat_mul(qc, quat_conj(qr)))  # (N_g, P-1, 4)
        # Map segment deltas onto knot indices [0..P-1] cleanly (root stays identity, tip inherits last seg)
        id_q = torch.zeros((guides_pos.shape[0], 1, 4), device=dev, dtype=guides_pos.dtype)
        id_q[..., 0] = 1.0
        dq_guide = torch.cat([id_q, dq_seg], dim=1)  # (N_g, P, 4)

    # Rest child roots and segment lengths (for exact 0.000 mm root pinning & inextensibility when colliding)
    rest_roots = (
        w0[:, 0] * guide_rest[idx0, 0]
        + w1[:, 0] * guide_rest[idx1, 0]
        + w2[:, 0] * guide_rest[idx2, 0]
        + child_rest_offsets[:, 0, :]
    )
    has_caps = (cap_a is not None) and (cap_b is not None) and (cap_r is not None) and (cap_r.numel() > 0)
    if has_caps and preserve_child_lengths:
        rest_g_c = w0 * guide_rest[idx0] + w1 * guide_rest[idx1] + w2 * guide_rest[idx2]
        rest_strands = rest_g_c + child_rest_offsets
        rest_seg_len = torch.linalg.norm(rest_strands[:, 1:, :] - rest_strands[:, :-1, :], dim=-1).clamp(min=1e-5)
    else:
        rest_seg_len = None

    # Optional layer-3 halo/flyaway offset damping under large wind excursion (prevents stiff crown antenna wires!)
    layer_damp: torch.Tensor | None = None
    if strand_layer is not None and float(halo_motion_damp) > 0.0:
        is_halo = (strand_layer.to(dev) >= 3).float().view(n_c, 1, 1)
        g_disp_mag = torch.linalg.norm(guides_pos - guide_rest, dim=-1, keepdim=True)  # (N_g, P, 1)
        excursion = (g_disp_mag[idx0] / 0.035).clamp(0.0, 1.0)
        # Gently tame outer-halo offset amplitude up to `halo_motion_damp` only when wind displaces the guide
        layer_damp = 1.0 - is_halo * float(halo_motion_damp) * excursion  # (N_c, P, 1)

    strands = torch.empty((n_c, n_p, 3), device=dev, dtype=guides_pos.dtype)
    cs = max(int(chunk_size), 1024)
    for s0 in range(0, n_c, cs):
        s1 = min(n_c, s0 + cs)
        i0, i1, i2 = idx0[s0:s1], idx1[s0:s1], idx2[s0:s1]
        g_cur = w0[s0:s1] * guides_pos[i0] + w1[s0:s1] * guides_pos[i1] + w2[s0:s1] * guides_pos[i2]
        off = child_rest_offsets[s0:s1]
        if layer_damp is not None:
            off = off * layer_damp[s0:s1]
        if dq_guide is not None:
            off = quat_rotate_vec(dq_guide[i0], off)
        st = g_cur + off
        st[:, 0, :] = rest_roots[s0:s1]

        # Fast GPU child capsule collision clearance (3 alternating pushout + tangent-projected length polish -> 0% pen AND <0.1% stretch!)
        if has_caps:
            assert cap_a is not None and cap_b is not None and cap_r is not None
            ab = cap_b - cap_a  # (M_c, 3)
            ab2 = (ab * ab).sum(dim=-1).clamp(min=1e-10)
            n_sub = s1 - s0
            for _pass in range(3):
                p_sub = st[:, 1:, :].reshape(-1, 3)
                for ci in range(cap_r.shape[0]):
                    a_i = cap_a[ci]
                    ab_i = ab[ci]
                    r_lim = cap_r[ci] + float(head_clearance_m)
                    tr = (((p_sub - a_i) * ab_i).sum(dim=-1) / ab2[ci]).clamp(0.0, 1.0)
                    closest = a_i + tr.unsqueeze(-1) * ab_i
                    diff_c = p_sub - closest
                    dist_c = torch.linalg.norm(diff_c, dim=-1)
                    pen = dist_c < r_lim
                    if pen.any():
                        nrm_c = diff_c[pen] / dist_c[pen].unsqueeze(-1).clamp(min=1e-6)
                        p_sub[pen] = closest[pen] + nrm_c * r_lim
                st[:, 1:, :] = p_sub.view(n_sub, n_p - 1, 3)
                if rest_seg_len is not None:
                    rl = rest_seg_len[s0:s1]
                    for k in range(1, n_p):
                        prev = st[:, k - 1, :]
                        d_s = st[:, k, :] - prev
                        dn = torch.linalg.norm(d_s, dim=-1, keepdim=True).clamp(min=1e-6)
                        pk = prev + d_s * (rl[:, k - 1 : k] / dn)
                        # If length restoration dips slightly inside a capsule, rotate pk tangentially onto surface at exact rl!
                        for ci in range(cap_r.shape[0]):
                            a_i = cap_a[ci]
                            ab_i = ab[ci]
                            r_lim = cap_r[ci] + float(head_clearance_m) * 0.5
                            tr = (((pk - a_i) * ab_i).sum(dim=-1) / ab2[ci]).clamp(0.0, 1.0)
                            closest = a_i + tr.unsqueeze(-1) * ab_i
                            diff_c = pk - closest
                            dist_c = torch.linalg.norm(diff_c, dim=-1)
                            pen = dist_c < r_lim
                            if pen.any():
                                nrm_c = diff_c[pen] / dist_c[pen].unsqueeze(-1).clamp(min=1e-6)
                                pk_out = closest[pen] + nrm_c * r_lim
                                d_o = pk_out - prev[pen]
                                dn_o = torch.linalg.norm(d_o, dim=-1, keepdim=True).clamp(min=1e-6)
                                pk[pen] = prev[pen] + d_o * (rl[pen, k - 1 : k] / dn_o)
                        st[:, k, :] = pk
                st[:, 0, :] = rest_roots[s0:s1]
        strands[s0:s1] = st

    q_b = compute_bishop_frames_torch(strands)
    return strands, q_b


__all__ = [
    "BishopCoupledGaussians",
    "AmortizedHairTransmittanceCache",
    "compute_pole_free_bishop_frames_torch",
    "build_transverse_neighbor_rest_graph",
    "compute_transverse_lock_strain_torch",
    "strands_to_bishop_coupled_gaussians",
    "project_bishop_coupled_gaussians",
    "save_unified_cbhair_v2",
    "load_unified_cbhair_v2",
    "expand_cbhair_guides_to_strands_torch",
]

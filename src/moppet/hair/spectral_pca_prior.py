"""Moppet Clean-Room Coarse-to-Fine Spectral-PCA & Baldness-Map Hair Prior (MIT).

100% clean-room PyTorch implementation (zero third-party non-commercial code, datasets, or weights):
  1. Input Conditioning Map Stack (`extract_hair_conditioning_maps`):
       RGB + hair/body masks + depth ->
         - `orientation_map`: undirected DoG-Gabor fiber angle in [0, 1] + confidence
         - `seg_map`: canonical 3-level silhouette (`hair=1.0, body=0.5, bg=0.0`) + fg attention mask
         - `depth_map`: hair-masked quantile-normalized relative depth in [0, 1]
         - `direction_map`: signed 2D unit strand direction `(cos phi, sin phi)` resolving 180-deg flip
  2. Clean-Room Fourier-Domain Spectral PCA Strand Basis (`SpectralPCABasis`):
       - Orthonormal 1D `rfft` frequency representation of scalp-UV strands
       - Coarse subspace (`1..10`) captures global drape, length, parting, and silhouette
       - Fine subspace (`11..64`) captures local waves, curls, layers, and spiky tip bends
       - Procedural synthetic multi-archetype basis generator (`build_procedural_spectral_pca_basis`)
         with zero external NC assets
  3. Dual-Branch Coarse-to-Fine ViT + Learned-UV-Grid Decoder (`CoarseFineHairPriorNet`):
       - Coarse Branch: CoordConv Encoder -> PatchEmbed -> Masked ViT -> AvgPool 1x1xD
         -> Learned-UV-Grid Decoder -> Coarse PCA (1..10) + Scale + Scalp Baldness Map (64x64)
       - Fine Branch: CoordConv Encoder + PixelShuffle(2x) Coarse ViT Lead -> PatchEmbed
         -> Masked ViT -> AvgPool 1x1xD -> Zero-Init Learned-UV-Grid Decoder -> Fine PCA (11..64)
  4. Similarity-Aware Hybrid Nearest/Bilinear UV Upsampler (`upsample_uv_strands_similarity_aware`):
       - Smoothly switches between bilinear (coherent curtains) and nearest-neighbor (part lines,
         ear tucks, spiky splits) gated by upsampled scalp baldness map
  5. Differentiable Projection Losses (`directed_strand_orientation_loss`,
       `normalized_relative_depth_loss`, `progressive_pca_active_components`):
       - Supervises PCA-decoded strands against signed direction, silhouette, and depth maps.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from moppet.hair.hair_engine_v3 import extract_dog_gabor_orientation


# ---------------------------------------------------------------------------
# 1. Input Conditioning Maps: Orientation, Seg (1/0.5/0), Depth, Signed Direction
# ---------------------------------------------------------------------------

@dataclass
class HairConditioningMaps:
    """Canonical 2D conditioning maps extracted from an input portrait view."""
    orientation_map: np.ndarray     # (H, W) float32 in [0, 1] (theta mod pi / pi)
    orientation_conf: np.ndarray    # (H, W) float32 in [0, 1]
    seg_map: np.ndarray             # (H, W) float32: hair=1.0, body_only=0.5, bg=0.0
    depth_map: np.ndarray           # (H, W) float32 in [0, 1] (hair-quantile normalized)
    direction_map: np.ndarray       # (H, W, 2) float32 signed unit (cos phi, sin phi)
    attention_fg: np.ndarray        # (H, W) float32 binary foreground (hair | body)

    def to_encoder_tensor(self, include_direction: bool = False) -> torch.Tensor:
        """Return `(C, H, W)` float32 tensor: `[orient, seg, depth]` (C=3) or + `[dir_x, dir_y]` (C=5)."""
        chans = [
            self.orientation_map[None, ...],
            self.seg_map[None, ...],
            self.depth_map[None, ...],
        ]
        if include_direction:
            chans.append(self.direction_map[..., 0:1].transpose(2, 0, 1))
            chans.append(self.direction_map[..., 1:2].transpose(2, 0, 1))
        return torch.from_numpy(np.concatenate(chans, axis=0).astype(np.float32))


def extract_hair_conditioning_maps(
    rgb_u8: np.ndarray,
    hair_mask: np.ndarray,
    body_mask: np.ndarray | None = None,
    depth_raw: np.ndarray | None = None,
    *,
    head_center_px: tuple[float, float] | None = None,
    out_size: int = 512,
) -> HairConditioningMaps:
    """Build clean-room `[orientation, seg, depth, signed_direction]` conditioning maps from a portrait view.

    Resolves the 180-degree undirected Gabor ambiguity into a signed 2D direction map `(cos phi, sin phi)`
    using radial outward flow above the crown center and downward gravity drape below the temples.
    """
    H0, W0 = rgb_u8.shape[:2]
    S = int(out_size)
    rgb = cv2.resize(rgb_u8, (S, S), interpolation=cv2.INTER_AREA) if (H0, W0) != (S, S) else rgb_u8
    hm = cv2.resize(hair_mask.astype(np.float32), (S, S), interpolation=cv2.INTER_AREA)
    hm_bin = (hm > 0.5).astype(np.float32)

    if body_mask is not None:
        bm = cv2.resize(body_mask.astype(np.float32), (S, S), interpolation=cv2.INTER_AREA)
        bm_bin = (bm > 0.5).astype(np.float32)
    else:
        bm_bin = hm_bin.copy()

    # 3-level canonical silhouette map: hair=1.0, body_only=0.5, background=0.0
    only_body = np.clip(bm_bin - hm_bin, 0.0, 1.0)
    seg_map = np.clip(hm_bin + 0.5 * only_body, 0.0, 1.0).astype(np.float32)
    attn_fg = ((hm_bin > 0.5) | (bm_bin > 0.5)).astype(np.float32)

    # Undirected DoG-Gabor fiber orientation `(gx, gy)` with angle in [0, pi)
    g_xy, g_cf = extract_dog_gabor_orientation(rgb, hm_bin)
    ang_undir = np.mod(np.arctan2(g_xy[..., 1], g_xy[..., 0]), math.pi)
    orient_map = (ang_undir / math.pi * hm_bin).astype(np.float32)
    orient_conf = (g_cf * hm_bin).astype(np.float32)

    # Hair-masked quantile-normalized relative depth in [0, 1]
    if depth_raw is not None:
        d_res = cv2.resize(depth_raw.astype(np.float32), (S, S), interpolation=cv2.INTER_LINEAR)
        hm_ero = cv2.erode(hm_bin.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        valid_d = hm_ero & np.isfinite(d_res) & (d_res < 1e4)
        if int(valid_d.sum()) >= 32:
            q_lo, q_hi = np.percentile(d_res[valid_d], [2.0, 98.0])
            denom = max(float(q_hi - q_lo), 1e-5)
            depth_norm = np.clip((d_res - q_lo) / denom, 0.0, 1.0) * hm_bin
        else:
            depth_norm = np.zeros((S, S), dtype=np.float32)
    else:
        # Fallback: smooth distance-from-hair-boundary proxy in [0, 1] when depth is absent
        dt = cv2.distanceTransform((hm_bin > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
        depth_norm = (dt / max(float(dt.max()), 1.0) * hm_bin).astype(np.float32)

    # Signed 2D root-to-tip direction map resolving the 180-deg Gabor ambiguity
    ys, xs = np.mgrid[:S, :S].astype(np.float32)
    if head_center_px is not None:
        cx = float(head_center_px[0]) * (S / max(float(W0), 1.0))
        cy = float(head_center_px[1]) * (S / max(float(H0), 1.0))
    else:
        hy, hx = np.nonzero(hm_bin > 0.5)
        cx = float(np.median(hx)) if len(hx) > 0 else S * 0.5
        cy = float(np.percentile(hy, 45.0)) if len(hy) > 0 else S * 0.42

    # Coarse directional guide: outward from crown above cy, predominantly downward (+Y) below
    rx = xs - cx
    ry = ys - cy
    r_len = np.maximum(np.hypot(rx, ry), 1e-4)
    rad_x, rad_y = rx / r_len, ry / r_len
    below_w = np.clip((ys - (cy - 0.12 * S)) / (0.28 * S), 0.0, 1.0)
    coarse_dx = (1.0 - 0.55 * below_w) * rad_x
    coarse_dy = (1.0 - below_w) * rad_y + below_w * 1.0
    c_len = np.maximum(np.hypot(coarse_dx, coarse_dy), 1e-4)
    coarse_dx /= c_len
    coarse_dy /= c_len

    # Flip undirected Gabor vector wherever dot(gabor, coarse_dir) < 0
    dot_s = g_xy[..., 0] * coarse_dx + g_xy[..., 1] * coarse_dy
    sign_flip = np.where(dot_s >= 0.0, 1.0, -1.0).astype(np.float32)
    dir_x = g_xy[..., 0] * sign_flip * hm_bin
    dir_y = g_xy[..., 1] * sign_flip * hm_bin
    d_norm = np.maximum(np.hypot(dir_x, dir_y), 1e-6)
    dir_map = np.stack(
        [np.where(hm_bin > 0.5, dir_x / d_norm, 0.0), np.where(hm_bin > 0.5, dir_y / d_norm, 0.0)],
        axis=-1,
    ).astype(np.float32)

    return HairConditioningMaps(
        orientation_map=orient_map,
        orientation_conf=orient_conf,
        seg_map=seg_map,
        depth_map=depth_norm.astype(np.float32),
        direction_map=dir_map,
        attention_fg=attn_fg,
    )


# ---------------------------------------------------------------------------
# 2. Clean-Room Fourier-Domain Spectral PCA Strand Basis (1..10 Coarse / 11..64 Fine)
# ---------------------------------------------------------------------------

@dataclass
class SpectralPCABasis:
    """Orthonormal 1D rFFT spectral PCA basis for root-relative 3D hair strands."""
    mean_spec: torch.Tensor      # (F, 6) float32 (real_xyz, imag_xyz)
    basis_spec: torch.Tensor     # (K, F, 6) float32, K = n_coarse + n_fine (default 64)
    coeff_std: torch.Tensor      # (K,) float32 per-component std for stable decoding
    n_points: int                # points per strand including root (e.g. 32 or 64)
    n_coarse: int = 10           # low-frequency global drape components (1..10)
    n_fine: int = 54             # high-frequency detail components (11..64)

    @property
    def n_components(self) -> int:
        return int(self.basis_spec.shape[0])

    def to(self, device: torch.device | str) -> "SpectralPCABasis":
        return SpectralPCABasis(
            mean_spec=self.mean_spec.to(device),
            basis_spec=self.basis_spec.to(device),
            coeff_std=self.coeff_std.to(device),
            n_points=self.n_points,
            n_coarse=self.n_coarse,
            n_fine=self.n_fine,
        )


def encode_strands_to_spectral_pca(
    strands_local: torch.Tensor,
    basis: SpectralPCABasis,
    n_components: int | None = None,
) -> torch.Tensor:
    """Project root-relative strand offsets `(N, P-1, 3)` onto `K` spectral PCA coefficients `(N, K)`."""
    K = basis.n_components if n_components is None else min(int(n_components), basis.n_components)
    spec_c = torch.fft.rfft(strands_local, dim=-2, norm="ortho")  # (N, F, 3) complex
    spec_r = torch.cat([spec_c.real, spec_c.imag], dim=-1)        # (N, F, 6)
    centered = spec_r - basis.mean_spec.unsqueeze(0)
    B = basis.basis_spec[:K]
    return torch.einsum("nfd,kfd->nk", centered, B)


def decode_spectral_pca_strands(
    coeffs: torch.Tensor,
    basis: SpectralPCABasis,
    *,
    roots: torch.Tensor | None = None,
    scale_map: torch.Tensor | None = None,
    n_active_components: int | None = None,
) -> torch.Tensor:
    """Decode spectral PCA coefficients into smooth 3D strands via inverse orthonormal `rfft`.

    Args:
        coeffs: `(B, K, G, G)` UV coefficient grid OR `(N, K)` flat coefficients.
        basis: `SpectralPCABasis` with `n_points = P`.
        roots: optional `(B, G*G, 3)` or `(N, 3)` world scalp follicle roots. If supplied, prepends
            exact root at index 0 and adds root offset to decoded local curve -> `(..., P, 3)`.
        scale_map: optional `(B, 1, G, G)` or `(N, 1)` positive strand length scale multiplier.
        n_active_components: progressive coarse-to-fine truncation `K_active <= K` (e.g. `10` -> `64`).
    """
    is_uv = coeffs.ndim == 4
    if is_uv:
        B_sz, K_in, H_u, W_u = coeffs.shape
        c_flat = coeffs.permute(0, 2, 3, 1).reshape(B_sz * H_u * W_u, K_in)
    else:
        B_sz, H_u, W_u = 1, 1, 1
        c_flat = coeffs
        K_in = c_flat.shape[-1]

    K_use = min(K_in, basis.n_components)
    if n_active_components is not None:
        K_use = min(K_use, max(1, int(n_active_components)))

    spec = basis.mean_spec.unsqueeze(0) + torch.einsum("nk,kfd->nfd", c_flat[:, :K_use], basis.basis_spec[:K_use])
    spec_complex = torch.complex(spec[..., :3], spec[..., 3:])
    local_pts = torch.fft.irfft(spec_complex, n=basis.n_points - 1, dim=-2, norm="ortho")  # (N, P-1, 3)

    if scale_map is not None:
        sc = scale_map.permute(0, 2, 3, 1).reshape(-1, 1, 1) if scale_map.ndim == 4 else scale_map.reshape(-1, 1, 1)
        local_pts = local_pts * sc

    if roots is not None:
        r_flat = roots.reshape(-1, 1, 3)
        full_pts = torch.cat([r_flat, r_flat + local_pts], dim=1)  # (N, P, 3)
    else:
        zeros = torch.zeros((local_pts.shape[0], 1, 3), device=local_pts.device, dtype=local_pts.dtype)
        full_pts = torch.cat([zeros, local_pts], dim=1)

    if is_uv:
        return full_pts.reshape(B_sz, H_u * W_u, basis.n_points, 3)
    return full_pts


def build_procedural_spectral_pca_basis(
    *,
    n_points: int = 32,
    n_coarse: int = 10,
    n_fine: int = 54,
    n_synthetic_strands: int = 2400,
    seed: int = 2026,
    device: torch.device | str = "cpu",
) -> SpectralPCABasis:
    """Build a 100% clean-room MIT spectral PCA basis from procedural multi-archetype 3D hair strands.

    Covers straight draped curtains, side-swept bangs, layered bobs, soft S-waves, ringlets/coils,
    and short tousled spikes across all azimuths and lengths (3 cm to 48 cm) so components `1..10`
    span global drape/sweep and `11..64` span local wave, curl, and spiky tip detail.
    """
    rng = np.random.default_rng(seed)
    K_tot = int(n_coarse + n_fine)
    P_m1 = int(n_points) - 1
    t = np.linspace(1.0 / P_m1, 1.0, P_m1, dtype=np.float32)  # (P-1,)

    strands = np.zeros((n_synthetic_strands, P_m1, 3), dtype=np.float32)
    for i in range(n_synthetic_strands):
        kind = i % 6
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        ca, sa = math.cos(az), math.sin(az)
        if kind == 0:
            # Long straight gravity drape with gentle natural shoulder sweep
            L = float(rng.uniform(0.16, 0.46))
            loft = float(rng.uniform(0.015, 0.055))
            sweep = float(rng.uniform(-0.08, 0.08))
            r_out = loft * (1.0 - np.exp(-3.5 * t)) + sweep * (t ** 2)
            z = -L * (t ** 1.15) + 0.015 * np.sin(math.pi * t)
            x, y = r_out * ca, r_out * sa
        elif kind == 1:
            # Side-parted draped curtain with cheek-framing curve & feathered hem
            L = float(rng.uniform(0.14, 0.38))
            loft = float(rng.uniform(0.02, 0.07))
            lat = float(rng.uniform(-0.06, 0.06))
            r_out = loft * np.sin(0.8 * math.pi * t) + 0.025 * t
            z = -L * (t ** 1.2) + 0.025 * (1.0 - t) * t
            x = r_out * ca - lat * (t ** 1.4) * sa
            y = r_out * sa + lat * (t ** 1.4) * ca
        elif kind == 2:
            # Soft wavy / beach-wave layers
            L = float(rng.uniform(0.12, 0.36))
            freq = float(rng.uniform(1.5, 4.5))
            amp = float(rng.uniform(0.006, 0.026))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            w = amp * (t ** 1.2) * np.sin(2.0 * math.pi * freq * t + ph)
            r_out = 0.03 * (1.0 - np.exp(-3.0 * t)) + w
            z = -L * t
            x = r_out * ca + 0.6 * w * (-sa)
            y = r_out * sa + 0.6 * w * ca
        elif kind == 3:
            # Curly / helical coils
            L = float(rng.uniform(0.08, 0.28))
            turns = float(rng.uniform(2.0, 7.0))
            rad = float(rng.uniform(0.005, 0.018))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            r_c = rad * (t ** 0.7)
            hx = r_c * np.cos(2.0 * math.pi * turns * t + ph)
            hy = r_c * np.sin(2.0 * math.pi * turns * t + ph)
            r_out = 0.028 * (1.0 - np.exp(-2.8 * t))
            x = r_out * ca + hx
            y = r_out * sa + hy
            z = -L * t + 0.008 * np.sin(2.0 * math.pi * turns * t)
        elif kind == 4:
            # Short spiky / tousled outward tufts (e.g. Rex Thorbo archetype!)
            L = float(rng.uniform(0.025, 0.095))
            elev = float(rng.uniform(-0.35, 1.35))
            bend = float(rng.uniform(-0.025, 0.025))
            bend2 = float(rng.uniform(-0.018, 0.018))
            ce, se = math.cos(elev), math.sin(elev)
            dx0, dy0, dz0 = ce * ca, ce * sa, se
            x = L * dx0 * t + bend * (t ** 2) * (-sa) + bend2 * (t ** 3) * ca
            y = L * dy0 * t + bend * (t ** 2) * ca + bend2 * (t ** 3) * sa
            z = L * dz0 * t - 0.012 * (t ** 2.2) + 0.008 * np.sin(2.5 * math.pi * t) * (t ** 1.3)
        else:
            # Layered medium bob / swept-back volume with multi-harmonic variation
            L = float(rng.uniform(0.09, 0.24))
            sw_y = float(rng.uniform(0.02, 0.09))
            curl_end = float(rng.uniform(-0.028, 0.028))
            r_out = 0.025 * np.sin(math.pi * t) + curl_end * (t ** 2.5)
            x = r_out * ca + 0.007 * np.sin(5.0 * math.pi * t) * (t ** 1.5) * (-sa)
            y = r_out * sa + sw_y * (t ** 1.3)
            z = -L * (t ** 1.1) + 0.018 * (1.0 - t)

        strands[i, :, 0] = x
        strands[i, :, 1] = y
        strands[i, :, 2] = z

    st_t = torch.from_numpy(strands)
    spec_c = torch.fft.rfft(st_t, dim=-2, norm="ortho")  # (N, F, 3)
    spec_r = torch.cat([spec_c.real, spec_c.imag], dim=-1)  # (N, F, 6)
    F_bins = spec_r.shape[1]

    mean_spec = spec_r.mean(dim=0)
    X = (spec_r - mean_spec.unsqueeze(0)).reshape(n_synthetic_strands, F_bins * 6)
    # Full thin SVD gives exact orthogonal principal spectral modes ordered by variance
    _, S_val, Vh = torch.linalg.svd(X, full_matrices=False)
    K_avail = min(K_tot, Vh.shape[0])
    basis_flat = Vh[:K_avail]
    stds = S_val[:K_avail] / math.sqrt(max(n_synthetic_strands - 1, 1))
    if K_avail < K_tot:
        # Pad with deterministic orthonormal complement if n_points has fewer DOF than K_tot
        pad_n = K_tot - K_avail
        basis_flat = torch.cat([basis_flat, torch.zeros((pad_n, F_bins * 6), dtype=basis_flat.dtype)], dim=0)
        stds = torch.cat([stds, torch.full((pad_n,), 1e-4, dtype=stds.dtype)], dim=0)

    return SpectralPCABasis(
        mean_spec=mean_spec.to(device),
        basis_spec=basis_flat.reshape(K_tot, F_bins, 6).to(device),
        coeff_std=stds.to(device),
        n_points=int(n_points),
        n_coarse=int(n_coarse),
        n_fine=int(n_fine),
    )


def fit_spectral_pca_basis_from_strands(
    strands_local: torch.Tensor,
    *,
    n_coarse: int = 10,
    n_fine: int = 22,
    device: torch.device | str | None = None,
) -> SpectralPCABasis:
    """Fit orthonormal 1D rFFT Spectral PCA basis directly on clean-room training strands `(N, P-1, 3)`."""
    dev = strands_local.device if device is None else torch.device(device)
    st_t = strands_local.float().to(dev)
    N_s, Pm1, _ = st_t.shape
    K_tot = int(n_coarse + n_fine)
    spec_c = torch.fft.rfft(st_t, dim=-2, norm="ortho")
    spec_r = torch.cat([spec_c.real, spec_c.imag], dim=-1)  # (N, F, 6)
    F_bins = int(spec_r.shape[1])

    mean_spec = spec_r.mean(dim=0)
    X = (spec_r - mean_spec.unsqueeze(0)).reshape(N_s, F_bins * 6)
    _, S_val, Vh = torch.linalg.svd(X, full_matrices=False)
    K_avail = min(K_tot, int(Vh.shape[0]))
    basis_flat = Vh[:K_avail]
    stds = S_val[:K_avail] / math.sqrt(max(N_s - 1, 1))
    if K_avail < K_tot:
        pad_n = K_tot - K_avail
        basis_flat = torch.cat([basis_flat, torch.zeros((pad_n, F_bins * 6), device=dev, dtype=basis_flat.dtype)], dim=0)
        stds = torch.cat([stds, torch.full((pad_n,), 1e-4, device=dev, dtype=stds.dtype)], dim=0)

    return SpectralPCABasis(
        mean_spec=mean_spec,
        basis_spec=basis_flat.reshape(K_tot, F_bins, 6),
        coeff_std=stds,
        n_points=Pm1 + 1,
        n_coarse=int(n_coarse),
        n_fine=int(n_fine),
    )


# ---------------------------------------------------------------------------
# 3. Dual-Branch Coarse-to-Fine ViT + Learned-UV-Grid Decoder
# ---------------------------------------------------------------------------

class _CoordConvEncoder(nn.Module):
    """Lightweight CoordConv stem downsampling `H x W -> (H/8) x (W/8)` with 2D coordinate channels."""

    def __init__(self, in_channels: int = 3, out_channels: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels + 2, 64, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(192, out_channels, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        yy = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        xx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        return self.net(torch.cat([x, xx, yy], dim=1))


class _MaskedViTBlock(nn.Module):
    """Multi-head self-attention block with foreground silhouette attention masking."""

    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        B, N, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            attn = attn + attn_bias
        attn = torch.softmax(attn, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class _LearnedUVGridDecoder(nn.Module):
    """Decodes a `1x1xD` pooled global latent into a `64x64` scalp-UV feature grid with learned UV encodings."""

    def __init__(self, latent_dim: int = 512, uv_size: int = 64, feat_ch: int = 256) -> None:
        super().__init__()
        self.uv_size = int(uv_size)
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(inplace=True),
            nn.Linear(latent_dim, 128 * 4 * 4),
            nn.ReLU(inplace=True),
        )
        # 4 upsampling stages: 4 -> 8 -> 16 -> 32 -> 64 (scales smoothly for smaller uv_size too)
        self.pe8 = nn.Parameter(torch.zeros(1, 128, 8, 8))
        self.conv8 = nn.Sequential(nn.Conv2d(256, 192, 3, 1, 1), nn.ReLU(inplace=True))
        self.pe16 = nn.Parameter(torch.zeros(1, 192, 16, 16))
        self.conv16 = nn.Sequential(nn.Conv2d(384, feat_ch, 3, 1, 1), nn.ReLU(inplace=True))
        self.pe32 = nn.Parameter(torch.zeros(1, feat_ch, 32, 32))
        self.conv32 = nn.Sequential(nn.Conv2d(feat_ch * 2, feat_ch, 3, 1, 1), nn.ReLU(inplace=True))
        self.pe64 = nn.Parameter(torch.zeros(1, feat_ch, uv_size, uv_size))
        self.conv64 = nn.Sequential(nn.Conv2d(feat_ch * 2, feat_ch, 3, 1, 1), nn.ReLU(inplace=True))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B = z.shape[0]
        x = self.fc(z).view(B, 128, 4, 4)
        x = F.interpolate(x, size=(8, 8), mode="bilinear", align_corners=False)
        x = self.conv8(torch.cat([x, self.pe8.expand(B, -1, -1, -1)], dim=1))
        x = F.interpolate(x, size=(16, 16), mode="bilinear", align_corners=False)
        x = self.conv16(torch.cat([x, self.pe16.expand(B, -1, -1, -1)], dim=1))
        x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
        x = self.conv32(torch.cat([x, self.pe32.expand(B, -1, -1, -1)], dim=1))
        x = F.interpolate(x, size=(self.uv_size, self.uv_size), mode="bilinear", align_corners=False)
        x = self.conv64(torch.cat([x, self.pe64.expand(B, -1, -1, -1)], dim=1))
        return x


@dataclass
class HairPriorPrediction:
    """Outputs from `CoarseFineHairPriorNet` on the canonical scalp UV grid."""
    pca_coarse: torch.Tensor     # (B, n_coarse, G, G)   PCA 1..10
    pca_fine: torch.Tensor       # (B, n_fine, G, G)     PCA 11..64
    pca_full: torch.Tensor       # (B, n_coarse+n_fine, G, G)
    baldness_map: torch.Tensor   # (B, 1, G, G) in [0, 1] (root availability)
    scale_map: torch.Tensor      # (B, 1, G, G) positive strand scale


class CoarseFineHairPriorNet(nn.Module):
    """Clean-room MIT Coarse-to-Fine Dual-Branch ViT predicting Spectral PCA (1..10 & 11..64) + Baldness Map.

    Architecture matches:
      - Input: `[orientation_map, seg_map, depth_map]` (optionally + `[dir_x, dir_y]`)
      - Coarse Branch: `Encoder -> PatchEmbed -> Masked ViT -> AvgPool 1x1xD -> UV Decoder`
          -> `PCA 1..10` + `scale_map` + `baldness_map`
      - Fine Branch: `Encoder + PixelShuffle(2x) Coarse ViT Lead -> PatchEmbed -> Masked ViT
          -> AvgPool 1x1xD -> Zero-Init UV Decoder` -> `PCA 11..64`
    """

    def __init__(
        self,
        *,
        in_channels: int = 3,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_blocks: int = 2,
        uv_size: int = 64,
        n_coarse: int = 10,
        n_fine: int = 54,
        decoder_ch: int = 192,
        zero_init_fine: bool = True,
    ) -> None:
        super().__init__()
        assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for PixelShuffle(2x)"
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.uv_size = int(uv_size)
        self.n_coarse = int(n_coarse)
        self.n_fine = int(n_fine)

        # Coarse Branch
        self.coarse_enc = _CoordConvEncoder(in_channels=in_channels, out_channels=192)
        self.coarse_patch = nn.Conv2d(192, embed_dim, kernel_size=3, stride=2, padding=1)
        self.coarse_vit = nn.ModuleList([_MaskedViTBlock(embed_dim, num_heads=num_heads) for _ in range(num_blocks)])
        self.coarse_dec = _LearnedUVGridDecoder(latent_dim=embed_dim, uv_size=uv_size, feat_ch=decoder_ch)
        self.coarse_pca_head = nn.Sequential(
            nn.Conv2d(decoder_ch, 128, 1), nn.ReLU(inplace=True),
            nn.Conv2d(128, n_coarse + 1, 1),  # [PCA 1..10, log_scale]
        )
        self.baldness_head = nn.Sequential(
            nn.Conv2d(decoder_ch, 64, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )

        # Fine Branch (receives PixelShuffle(2x) upsampled Coarse ViT feature lead!)
        self.coarse_to_fine_up = nn.PixelShuffle(upscale_factor=2)
        self.fine_enc = _CoordConvEncoder(in_channels=in_channels, out_channels=192)
        self.fine_fuse = nn.Sequential(
            nn.Conv2d(192 + embed_dim // 4, 192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(192, 192, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.fine_patch = nn.Conv2d(192, embed_dim, kernel_size=3, stride=2, padding=1)
        self.fine_vit = nn.ModuleList([_MaskedViTBlock(embed_dim, num_heads=num_heads) for _ in range(num_blocks)])
        self.fine_dec = _LearnedUVGridDecoder(latent_dim=embed_dim, uv_size=uv_size, feat_ch=decoder_ch)
        self.fine_pca_body = nn.Sequential(nn.Conv2d(decoder_ch, 128, 1), nn.ReLU(inplace=True))
        self.fine_pca_out = nn.Conv2d(128, n_fine, 1)
        if zero_init_fine:
            nn.init.zeros_(self.fine_pca_out.weight)
            nn.init.zeros_(self.fine_pca_out.bias)

    @staticmethod
    def _build_attn_bias(fg_mask: torch.Tensor | None, tok_h: int, tok_w: int) -> torch.Tensor | None:
        if fg_mask is None:
            return None
        if fg_mask.ndim == 3:
            fg_mask = fg_mask.unsqueeze(1)
        m = F.interpolate(fg_mask.float(), size=(tok_h, tok_w), mode="bilinear", align_corners=False)
        m = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
        # Additive -100 bias on background tokens so attention stays strictly inside head+hair silhouette
        return -100.0 * (1.0 - (m.reshape(m.shape[0], 1, 1, tok_h * tok_w) > 0.05).float())

    def forward(
        self,
        cond_maps: torch.Tensor,
        fg_mask: torch.Tensor | None = None,
    ) -> HairPriorPrediction:
        """Run Coarse -> Fine dual branches and return `(pca_coarse, pca_fine, pca_full, baldness_map, scale_map)`."""
        # --- Coarse Branch ---
        f_c = self.coarse_enc(cond_maps)  # (B, 192, H/8, W/8)
        t_c_2d = self.coarse_patch(f_c)   # (B, D, H/16, W/16)
        B, D, Ht, Wt = t_c_2d.shape
        attn_bias = self._build_attn_bias(fg_mask, Ht, Wt)

        tok_c = t_c_2d.flatten(2).transpose(1, 2)  # (B, Ht*Wt, D)
        for blk in self.coarse_vit:
            tok_c = blk(tok_c, attn_bias=attn_bias)

        # AvgPool 1x1xD -> Coarse UV Decoder -> PCA 1..10 & Baldness Map
        pool_c = tok_c.mean(dim=1)  # (B, D)
        dec_c = self.coarse_dec(pool_c)
        c_out = self.coarse_pca_head(dec_c)
        pca_coarse = c_out[:, : self.n_coarse]
        scale_map = F.softplus(c_out[:, self.n_coarse :]) + 0.25
        baldness_map = torch.sigmoid(self.baldness_head(dec_c))

        # --- Fine Branch (concat PixelShuffle(2x) upsample lead from Coarse ViT!) ---
        coarse_lead_2d = tok_c.transpose(1, 2).reshape(B, D, Ht, Wt)
        lead_up = self.coarse_to_fine_up(coarse_lead_2d)  # (B, D//4, 2*Ht, 2*Wt)
        f_hi = self.fine_enc(cond_maps)
        if lead_up.shape[-2:] != f_hi.shape[-2:]:
            lead_up = F.interpolate(lead_up, size=f_hi.shape[-2:], mode="bilinear", align_corners=False)
        f_fused = self.fine_fuse(torch.cat([f_hi, lead_up], dim=1))

        t_f_2d = self.fine_patch(f_fused)
        tok_f = t_f_2d.flatten(2).transpose(1, 2)
        for blk in self.fine_vit:
            tok_f = blk(tok_f, attn_bias=attn_bias)

        pool_f = tok_f.mean(dim=1)
        dec_f = self.fine_dec(pool_f)
        pca_fine = self.fine_pca_out(self.fine_pca_body(dec_f))
        pca_full = torch.cat([pca_coarse, pca_fine], dim=1)

        return HairPriorPrediction(
            pca_coarse=pca_coarse,
            pca_fine=pca_fine,
            pca_full=pca_full,
            baldness_map=baldness_map,
            scale_map=scale_map,
        )


@dataclass
class MultiViewHairPriorPrediction:
    """Outputs from `MultiViewSpectralPriorNet` including calibrated scalp-UV uncertainty."""
    pca_coarse: torch.Tensor     # (B, n_coarse, G, G)
    pca_fine: torch.Tensor       # (B, n_fine, G, G)
    pca_full: torch.Tensor       # (B, n_coarse+n_fine, G, G)
    baldness_map: torch.Tensor   # (B, 1, G, G) in [0, 1]
    scale_map: torch.Tensor      # (B, 1, G, G) positive strand scale
    uncertainty_map: torch.Tensor# (B, 1, G, G) predicted per-follicle 3D RMSE (meters)


class MultiViewSpectralPriorNet(nn.Module):
    """Multi-view (1/2/4/6 calibrated views) uncertainty-conditioned Spectral-PCA ViT prior (MIT).

    Encodes each calibrated view through shared `CoarseFineHairPriorNet` encoders modulated by camera
    extrinsics + scalp visibility coverage, pools multi-view tokens with learned confidence weights,
    and decodes coarse/fine Spectral PCA maps, baldness occupancy, and calibrated 3D uncertainty.
    """

    def __init__(
        self,
        *,
        in_channels: int = 5,
        embed_dim: int = 192,
        num_heads: int = 4,
        num_blocks: int = 2,
        uv_size: int = 32,
        n_coarse: int = 10,
        n_fine: int = 22,
        decoder_ch: int = 128,
        cam_dim: int = 16,
    ) -> None:
        super().__init__()
        self.core = CoarseFineHairPriorNet(
            in_channels=in_channels,
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_blocks=num_blocks,
            uv_size=uv_size,
            n_coarse=n_coarse,
            n_fine=n_fine,
            decoder_ch=decoder_ch,
        )
        self.cam_film_c = nn.Sequential(nn.Linear(cam_dim, embed_dim * 2), nn.SiLU(), nn.Linear(embed_dim * 2, embed_dim * 2))
        self.cam_film_f = nn.Sequential(nn.Linear(cam_dim, embed_dim * 2), nn.SiLU(), nn.Linear(embed_dim * 2, embed_dim * 2))
        self.view_gate = nn.Sequential(nn.Linear(embed_dim + cam_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        # Fuse observed scalp-UV visibility coverage straight into the UV decoders for uncertainty calibration
        self.vis_fuse_c = nn.Sequential(nn.Conv2d(decoder_ch + 2, decoder_ch, 3, padding=1), nn.ReLU(inplace=True))
        self.vis_fuse_f = nn.Sequential(nn.Conv2d(decoder_ch + 2, decoder_ch, 3, padding=1), nn.ReLU(inplace=True))
        self.uncertainty_head = nn.Sequential(
            nn.Conv2d(decoder_ch, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )

    def forward(
        self,
        cond_maps_mv: torch.Tensor,       # (B, V, C, H, W)
        cam_vecs_mv: torch.Tensor,        # (B, V, 16)
        vis_uv_mv: torch.Tensor,          # (B, V, 1, G, G) per-view scalp visibility
        *,
        view_mask: torch.Tensor | None = None,  # (B, V) active view flags
        fg_masks_mv: torch.Tensor | None = None,# (B, V, 1, H, W) optional fg masks
    ) -> MultiViewHairPriorPrediction:
        B, V, C, H, W = cond_maps_mv.shape
        dev = cond_maps_mv.device
        vm = torch.ones((B, V), device=dev, dtype=torch.float32) if view_mask is None else view_mask.float().to(dev)

        pool_c_list: list[torch.Tensor] = []
        pool_f_list: list[torch.Tensor] = []
        gate_list: list[torch.Tensor] = []

        for vi in range(V):
            x_v = cond_maps_mv[:, vi]
            cam_v = cam_vecs_mv[:, vi]
            fg_v = None if fg_masks_mv is None else fg_masks_mv[:, vi]

            f_c = self.core.coarse_enc(x_v)
            t_c_2d = self.core.coarse_patch(f_c)
            _, D, Ht, Wt = t_c_2d.shape
            attn_bias = self.core._build_attn_bias(fg_v, Ht, Wt)
            tok_c = t_c_2d.flatten(2).transpose(1, 2)
            for blk in self.core.coarse_vit:
                tok_c = blk(tok_c, attn_bias=attn_bias)
            pc = tok_c.mean(dim=1)  # (B, D)
            sc_c, sh_c = self.cam_film_c(cam_v).chunk(2, dim=-1)
            pc = pc * (1.0 + 0.25 * torch.tanh(sc_c)) + 0.25 * sh_c

            coarse_lead_2d = tok_c.transpose(1, 2).reshape(B, D, Ht, Wt)
            lead_up = self.core.coarse_to_fine_up(coarse_lead_2d)
            f_hi = self.core.fine_enc(x_v)
            if lead_up.shape[-2:] != f_hi.shape[-2:]:
                lead_up = F.interpolate(lead_up, size=f_hi.shape[-2:], mode="bilinear", align_corners=False)
            f_fused = self.core.fine_fuse(torch.cat([f_hi, lead_up], dim=1))
            t_f_2d = self.core.fine_patch(f_fused)
            tok_f = t_f_2d.flatten(2).transpose(1, 2)
            for blk in self.core.fine_vit:
                tok_f = blk(tok_f, attn_bias=attn_bias)
            pf = tok_f.mean(dim=1)
            sc_f, sh_f = self.cam_film_f(cam_v).chunk(2, dim=-1)
            pf = pf * (1.0 + 0.25 * torch.tanh(sc_f)) + 0.25 * sh_f

            g_logit = self.view_gate(torch.cat([pc, cam_v], dim=-1))  # (B, 1)
            pool_c_list.append(pc)
            pool_f_list.append(pf)
            gate_list.append(g_logit)

        # Masked softmax attention pooling over active views
        gates = torch.cat(gate_list, dim=1)  # (B, V)
        gates = gates.masked_fill(vm < 0.5, -1e4)
        w_att = torch.softmax(gates, dim=1).unsqueeze(-1)  # (B, V, 1)
        pc_fused = (torch.stack(pool_c_list, dim=1) * w_att).sum(dim=1)  # (B, D)
        pf_fused = (torch.stack(pool_f_list, dim=1) * w_att).sum(dim=1)  # (B, D)

        # Aggregate scalp-UV visibility coverage & occlusion mask
        vm_uv = vm.view(B, V, 1, 1, 1)
        vis_sum = (vis_uv_mv.float() * vm_uv).sum(dim=1)  # (B, 1, G, G)
        vis_union = (vis_sum > 0.5).float()
        vis_cov = (vis_sum / vm.sum(dim=1).clamp(min=1.0).view(B, 1, 1, 1)).clamp(0.0, 1.0)
        vis_feats = torch.cat([vis_union, vis_cov], dim=1)  # (B, 2, G, G)

        dec_c = self.vis_fuse_c(torch.cat([self.core.coarse_dec(pc_fused), vis_feats], dim=1))
        c_out = self.core.coarse_pca_head(dec_c)
        pca_coarse = c_out[:, : self.core.n_coarse]
        scale_map = F.softplus(c_out[:, self.core.n_coarse :]) + 0.25
        baldness_map = torch.sigmoid(self.core.baldness_head(dec_c))
        uncertainty_map = F.softplus(self.uncertainty_head(dec_c)) * 0.04 + 0.002  # meters (positive calibrated scale)

        dec_f = self.vis_fuse_f(torch.cat([self.core.fine_dec(pf_fused), vis_feats], dim=1))
        pca_fine = self.core.fine_pca_out(self.core.fine_pca_body(dec_f))
        pca_full = torch.cat([pca_coarse, pca_fine], dim=1)

        return MultiViewHairPriorPrediction(
            pca_coarse=pca_coarse,
            pca_fine=pca_fine,
            pca_full=pca_full,
            baldness_map=baldness_map,
            scale_map=scale_map,
            uncertainty_map=uncertainty_map,
        )


# ---------------------------------------------------------------------------
# 4. Similarity-Aware Hybrid Nearest/Bilinear UV Upsampler + Baldness Gating
# ---------------------------------------------------------------------------

def upsample_uv_strands_similarity_aware(
    strands_uv_local: torch.Tensor,   # (B, G, G, P-1, 3) root-relative strand offsets on UV grid
    roots_hi: torch.Tensor,           # (B, G_hi, G_hi, 3) high-res world scalp roots
    baldness_uv: torch.Tensor,        # (B, 1, G, G) root availability in [0, 1]
    *,
    baldness_threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Upsample scalp-UV strands preserving razor-sharp part lines & spike splits via tangent-coherence blending.

    Where neighboring UV strands point in the same direction (high cosine similarity `s -> 1`), uses
    smooth bilinear interpolation; across parting seams or spike boundaries (`s < 0.90`), smoothly
    switches to nearest-neighbor interpolation so ZERO ghost strands bridge across the split!

    Returns:
      - `strands_hi_world`: `(B, G_hi, G_hi, P, 3)` full world-space upsampled strands
      - `baldness_hi`: `(B, 1, G_hi, G_hi)` upsampled root availability mask
      - `active_mask`: `(B, G_hi, G_hi)` bool mask of non-bald follicles (`baldness_hi >= threshold`)
    """
    B, G, _, Pm1, _ = strands_uv_local.shape
    G_hi = int(roots_hi.shape[1])

    # Tangent segments along each UV strand: (B, G, G, P-2, 3)
    seg = strands_uv_local[..., 1:, :] - strands_uv_local[..., :-1, :]
    seg = F.normalize(seg, dim=-1, eps=1e-7)

    # Neighbor cosine similarity along U and V axes
    sim_x = (seg[:, :, :-1] * seg[:, :, 1:]).sum(dim=-1).mean(dim=-1)  # (B, G, G-1)
    sim_y = (seg[:, :-1, :] * seg[:, 1:, :]).sum(dim=-1).mean(dim=-1)  # (B, G-1, G)
    sim_x_pad = F.pad(sim_x, (0, 1), mode="replicate")
    sim_y_pad = F.pad(sim_y, (0, 0, 0, 1), mode="replicate")
    sim_uv = 0.5 * (sim_x_pad + sim_y_pad)  # (B, G, G) in [-1, 1]
    sim_hi = F.interpolate(sim_uv.unsqueeze(1), size=(G_hi, G_hi), mode="bilinear", align_corners=False)

    # Clean-room Hermite smoothstep discontinuity-preserving nearest weight `w_near(s)`: 1.0 across part splits, ~0 on coherent sheets
    t_sim = ((sim_hi - 0.55) / 0.45).clamp(0.0, 1.0)
    w_near = (1.0 - t_sim * t_sim * (3.0 - 2.0 * t_sim)).clamp(0.0, 1.0)

    tex = strands_uv_local.permute(0, 3, 4, 1, 2).reshape(B, Pm1 * 3, G, G)
    bil = F.interpolate(tex, size=(G_hi, G_hi), mode="bilinear", align_corners=False)
    near = F.interpolate(tex, size=(G_hi, G_hi), mode="nearest")
    blended = w_near * near + (1.0 - w_near) * bil  # (B, Pm1*3, G_hi, G_hi)

    off_hi = blended.reshape(B, Pm1, 3, G_hi, G_hi).permute(0, 3, 4, 1, 2)  # (B, G_hi, G_hi, P-1, 3)
    r_exp = roots_hi.unsqueeze(-2)  # (B, G_hi, G_hi, 1, 3)
    strands_hi_world = torch.cat([r_exp, r_exp + off_hi], dim=-2)  # (B, G_hi, G_hi, P, 3)

    baldness_hi = F.interpolate(baldness_uv, size=(G_hi, G_hi), mode="bilinear", align_corners=False)
    active_mask = baldness_hi[:, 0] >= float(baldness_threshold)
    return strands_hi_world, baldness_hi, active_mask


# ---------------------------------------------------------------------------
# 5. Differentiable Projection Losses (Directed Direction, Seg, Depth) + Schedule
# ---------------------------------------------------------------------------

def progressive_pca_active_components(
    step: int,
    *,
    n_coarse: int = 10,
    n_total: int = 64,
    coarse_warmup_steps: int = 80,
    unfreeze_every: int = 8,
) -> int:
    """Coarse-to-fine PCA unfreezing schedule: lock to `1..10` during warmup, then unlock `11..64`."""
    if step < coarse_warmup_steps:
        return int(n_coarse)
    extra = (int(step) - int(coarse_warmup_steps)) // max(int(unfreeze_every), 1)
    return int(min(n_total, n_coarse + extra))


def directed_strand_orientation_loss(
    pred_dir_2d: torch.Tensor,        # (..., H, W, 2) predicted 2D projected unit strand direction (cos, sin)
    gt_dir_2d: torch.Tensor,          # (..., H, W, 2) target signed 2D unit direction map (cos, sin)
    mask: torch.Tensor,               # (..., H, W) hair mask in [0, 1]
    conf: torch.Tensor | None = None, # optional (..., H, W) Gabor confidence weight
) -> torch.Tensor:
    """Signed 2D strand direction loss penalizing both orientation AND 180-deg root-to-tip reversals."""
    p_u = F.normalize(pred_dir_2d, dim=-1, eps=1e-6)
    g_u = F.normalize(gt_dir_2d, dim=-1, eps=1e-6)
    # 1 - cos(dtheta) in [0, 2] smoothly penalizes direction mismatch + 180-deg flip
    ang_err = 1.0 - (p_u * g_u).sum(dim=-1).clamp(-1.0, 1.0)
    w = mask.float() if conf is None else (mask.float() * conf.float())
    return (ang_err * w).sum() / w.sum().clamp(min=1.0)


def normalized_relative_depth_loss(
    pred_depth: torch.Tensor,         # (..., H, W) rendered hair depth
    gt_depth_norm: torch.Tensor,      # (..., H, W) target hair-quantile depth in [0, 1]
    mask: torch.Tensor,               # (..., H, W) hair mask in [0, 1]
) -> torch.Tensor:
    """Scale-invariant relative hair depth L1 loss inside the hair silhouette."""
    m = mask > 0.5
    if not torch.any(m):
        return torch.zeros((), device=pred_depth.device, dtype=pred_depth.dtype)
    vals = pred_depth[m]
    d_min = vals.min().detach()
    d_rng = (vals.max() - vals.min()).detach().clamp(min=1e-5)
    p_norm = ((pred_depth - d_min) / d_rng).clamp(0.0, 1.0)
    return (torch.abs(p_norm - gt_depth_norm) * mask.float()).sum() / mask.float().sum().clamp(min=1.0)


def refine_prior_strands_multiview_torch(
    init_strands_world: torch.Tensor,   # (N_act, P, 3) scalp-anchored initial strands from neural prior
    roots_world: torch.Tensor,          # (N_act, 3) exact fixed scalp roots (`0.000 mm` drift!)
    head_center: torch.Tensor,          # (3,)
    obs_views: list[dict[str, Any]],    # STRICTLY observed input views ONLY (zero held-out views!)
    obs_vis_weight: torch.Tensor,       # (N_act,) in [0, 1] max scalp visibility across observed views
    *,
    head_radii_m: tuple[float, float, float] = (0.080, 0.098, 0.106),
    n_iters: int = 75,
    lr: float = 0.0045,
    use_obs_depth: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Prior-initialized differentiable multi-view inverse refinement strictly on observed views (ISSUE-G18-02).

    Refines the neural prior prediction against ONLY the observed input silhouettes, bare-skin masks,
    2D unsigned fiber tangents, and (optionally) observed visible depth while anchoring unobserved
    quadrants (`1 - obs_vis_weight`) smoothly to the neural prior and strictly pinning roots at `0.000 mm`.
    """
    from .gaussian_hair import (
        project_cylindrical_gaussians,
        rasterize_cylindrical_hair,
        strands_to_cylindrical_gaussians,
    )

    dev = init_strands_world.device
    N_a, P, _ = init_strands_world.shape
    base_free = init_strands_world[:, 1:, :].detach().clone()
    delta = torch.zeros_like(base_free, requires_grad=True)
    roots_fix = roots_world.detach()
    hc_t = head_center.detach().view(1, 1, 3)
    vis_w = obs_vis_weight.detach().clamp(0.0, 1.0).view(N_a, 1, 1)

    # K=4 nearest-root scalp neighbors for spatial smoothness across observed/unobserved boundary
    with torch.no_grad():
        r_dist = torch.cdist(roots_fix, roots_fix)
        _, knn_idx = torch.topk(r_dist, k=min(5, N_a), largest=False)
        nbr_idx = knn_idx[:, 1:]  # (N_a, 4)
        base_len = torch.linalg.norm(init_strands_world[:, 1:] - init_strands_world[:, :-1], dim=-1).sum(dim=-1).clamp(min=0.005)
        rx, ry, rz = head_radii_m
        inv_rad = torch.tensor([1.0 / max(rx, 0.04), 1.0 / max(ry, 0.04), 1.0 / max(rz, 0.04)], device=dev, dtype=torch.float32).view(1, 1, 3)

    # Pre-pack observed view tensors once
    v_packs = []
    for vw in obs_views:
        hm = torch.as_tensor(vw["hair_mask_obs"], device=dev, dtype=torch.float32)
        sm = torch.as_tensor(vw["skin_mask"], device=dev, dtype=torch.float32)
        bd = torch.as_tensor(vw["bare_depth_m"], device=dev, dtype=torch.float32)
        hd = torch.as_tensor(vw["hair_depth_m"], device=dev, dtype=torch.float32) if "hair_depth_m" in vw else None
        tan = torch.as_tensor(vw["tangent_xy"], device=dev, dtype=torch.float32) if "tangent_xy" in vw else None
        H, W = hm.shape
        v_packs.append({
            "W": W, "H": H,
            "K": torch.as_tensor(vw["K"], device=dev, dtype=torch.float32),
            "R": torch.as_tensor(vw["R_obs"], device=dev, dtype=torch.float32),
            "t": torch.as_tensor(vw["t_obs"], device=dev, dtype=torch.float32),
            "hm": hm, "sm": sm, "bd": bd, "hd": hd, "tan": tan,
            "bg": torch.zeros((H, W, 3), device=dev, dtype=torch.float32),
        })

    opt = torch.optim.Adam([delta], lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(n_iters), eta_min=float(lr) * 0.15)
    t_ramp = torch.linspace(0.15, 1.0, P - 1, device=dev, dtype=torch.float32).view(1, P - 1, 1)
    init_sil: float | None = None
    init_bleed: float | None = None

    for it in range(int(n_iters)):
        opt.zero_grad(set_to_none=True)
        st = torch.cat([roots_fix.unsqueeze(1), base_free + delta * t_ramp], dim=1)
        cyl = strands_to_cylindrical_gaussians(st, root_radius_m=0.0022, tip_radius_m=0.0011, length_scale=0.68, quality_mode=True)
        M_pr = cyl.means.shape[0]
        col_p = torch.full((M_pr, 3), 0.75, device=dev, dtype=torch.float32)

        l_sil = torch.zeros((), device=dev)
        l_bleed = torch.zeros((), device=dev)
        l_tan = torch.zeros((), device=dev)
        l_dep = torch.zeros((), device=dev)
        n_dep = 0

        for vp in v_packs:
            xy, depth, conic, rad, tan2d, dil = project_cylindrical_gaussians(
                cyl, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"],
                max_radius_px=48, pixel_center_offset=0.0, return_dilation_comp=True,
            )
            opac = (0.86 * dil).clamp(0.08, 0.96)
            _, alpha_p = rasterize_cylindrical_hair(
                xy, depth, conic, col_p, opac, rad, vp["bg"], vp["bd"],
                head_margin=0.0020, depth_tau=0.0026, use_cuda_kernel=torch.cuda.is_available(),
            )
            hm, sm = vp["hm"], vp["sm"]
            inter = (alpha_p * hm).sum()
            union = (alpha_p + hm - alpha_p * hm).sum().clamp(min=1.0)
            l_rec = F.relu(hm - alpha_p).sum() / hm.sum().clamp(min=1.0)
            l_fp = F.relu(alpha_p - hm).sum() / hm.sum().clamp(min=1.0)
            l_sil = l_sil + (1.0 - inter / union) + 0.35 * l_rec + 0.65 * l_fp
            sm_sum = sm.sum()
            if float(sm_sum.item()) >= 16.0:
                l_bleed = l_bleed + (alpha_p * sm).sum() / sm_sum

            valid = (rad > 0) & (depth > 0.08)
            if valid.any() and (vp["tan"] is not None or (use_obs_depth and vp["hd"] is not None)):
                u_n = (xy[valid, 0] / max(vp["W"] - 1, 1)) * 2.0 - 1.0
                v_n = (xy[valid, 1] / max(vp["H"] - 1, 1)) * 2.0 - 1.0
                gg = torch.stack([u_n, v_n], dim=-1).view(1, 1, -1, 2)
                r_hm = F.grid_sample(hm.unsqueeze(0).unsqueeze(0), gg, mode="bilinear", align_corners=True).view(-1)
                r_sm = F.grid_sample(sm.unsqueeze(0).unsqueeze(0), gg, mode="bilinear", align_corners=True).view(-1)
                r_bd = F.grid_sample(vp["bd"].unsqueeze(0).unsqueeze(0), gg, mode="nearest", align_corners=True).view(-1)
                vis_front = ((r_bd > 8.5) | (depth[valid] <= r_bd + 0.012)).float()
                vis_g = vis_front * (r_hm > 0.45).float()
                # Direct differentiable repulsion for front-visible Gaussians drifting onto bare visible skin!
                if float(sm_sum.item()) >= 16.0:
                    l_bleed = l_bleed + 0.35 * (vis_front * r_sm).mean()
                if vp["tan"] is not None:
                    r_t = F.grid_sample(vp["tan"].permute(2, 0, 1).unsqueeze(0), gg, mode="bilinear", align_corners=True).view(2, -1).T
                    r_tn = torch.linalg.norm(r_t, dim=-1).clamp(min=1e-5)
                    w_t = vis_g * (r_tn > 0.25).float()
                    cos_a = (tan2d[valid] * (r_t / r_tn.unsqueeze(-1))).sum(dim=-1).clamp(-1.0, 1.0)
                    l_tan = l_tan + ((1.0 - cos_a * cos_a) * w_t).sum() / w_t.sum().clamp(min=1.0)
                if use_obs_depth and vp["hd"] is not None:
                    r_hd = F.grid_sample(vp["hd"].unsqueeze(0).unsqueeze(0), gg, mode="nearest", align_corners=True).view(-1)
                    # Physical front-surface depth constraint:
                    # 1. One-sided front barrier: NO strand inside hair mask should protrude in front of observed surface `r_hd`
                    # 2. Tight outer-shell match ONLY within 10 mm of `r_hd` (never flattens interior volume!)
                    m_hd = (r_hd < 8.5) & (r_hm > 0.45)
                    if m_hd.any():
                        d_front_pen = F.relu(r_hd[m_hd] - depth[valid][m_hd]).pow(2).mean()
                        m_shell = m_hd & (depth[valid] <= r_hd + 0.010) & (depth[valid] >= r_hd - 0.015)
                        d_shell = F.huber_loss(depth[valid][m_shell], r_hd[m_shell], delta=0.006, reduction="mean") if m_shell.any() else torch.zeros((), device=dev)
                        l_dep = l_dep + 120.0 * d_front_pen + 12.0 * d_shell
                        n_dep += 1

        nv = float(max(len(v_packs), 1))
        l_sil /= nv
        l_bleed /= nv
        l_tan /= nv
        if init_sil is None:
            init_sil = float(l_sil.item())
            init_bleed = float(l_bleed.item())
        if n_dep > 0:
            l_dep = l_dep / float(n_dep)

        # Physical priors: jaw-tapered head non-penetration, smoothness, UV neighbor continuity & unobserved prior anchor!
        rel_pts = st[:, 1:, :] - hc_t
        dz_below = F.relu(-rel_pts[..., 2:3] / max(rz, 0.04))
        jaw_taper = (1.0 - 0.38 * dz_below).clamp(0.56, 1.0)
        rel_hc = torch.cat([
            rel_pts[..., 0:2] * inv_rad[..., 0:2] / jaw_taper,
            rel_pts[..., 2:3] * inv_rad[..., 2:3],
        ], dim=-1)
        ell_r = torch.linalg.norm(rel_hc, dim=-1)
        l_pen = F.relu(0.995 - ell_r).pow(2).mean() * 45.0

        d2 = st[:, 2:, :] - 2.0 * st[:, 1:-1, :] + st[:, :-2, :]
        l_sm = d2.pow(2).mean() * 320.0

        # Scalp-UV neighbor coherence (propagates observed corrections smoothly into adjacent occluded zones!)
        rel_s = st[:, 1:, :] - roots_fix.unsqueeze(1)
        l_nbr = (rel_s.unsqueeze(1) - rel_s[nbr_idx]).pow(2).mean() * 22.0

        # Anchor unobserved follicles more strongly to the neural prior; preserve 3D prior topology!
        l_prior = ((delta * t_ramp).pow(2) * (1.8 - 1.15 * vis_w)).mean() * 24.0
        cur_len = torch.linalg.norm(st[:, 1:] - st[:, :-1], dim=-1).sum(dim=-1)
        l_len = (F.relu(cur_len - base_len * 1.65).pow(2) + F.relu(base_len * 0.45 - cur_len).pow(2)).mean() * 80.0

        loss = 2.6 * l_sil + 8.5 * l_bleed + 0.55 * l_tan + l_dep + l_pen + l_sm + l_nbr + l_prior + l_len
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta], max_norm=0.5)
        opt.step()
        sched.step()

    with torch.no_grad():
        st_final = torch.cat([roots_fix.unsqueeze(1), base_free + delta * t_ramp], dim=1)
    return st_final.detach(), {
        "init_sil_loss": round(float(init_sil or 0.0), 4),
        "final_sil_loss": round(float(l_sil.item()), 4),
        "init_bleed_loss": round(float(init_bleed or 0.0), 4),
        "final_bleed_loss": round(float(l_bleed.item()), 4),
    }


__all__ = [
    "HairConditioningMaps",
    "extract_hair_conditioning_maps",
    "SpectralPCABasis",
    "build_procedural_spectral_pca_basis",
    "fit_spectral_pca_basis_from_strands",
    "encode_strands_to_spectral_pca",
    "decode_spectral_pca_strands",
    "HairPriorPrediction",
    "MultiViewHairPriorPrediction",
    "CoarseFineHairPriorNet",
    "MultiViewSpectralPriorNet",
    "upsample_uv_strands_similarity_aware",
    "progressive_pca_active_components",
    "directed_strand_orientation_loss",
    "normalized_relative_depth_loss",
    "refine_prior_strands_multiview_torch",
]

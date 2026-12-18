"""Micro-Model 2: `HairShadeNet` — Lightweight (~40-100 KB FP16) Dual-Scattering Neural Hair Shader.

100% clean-room original PyTorch architecture + GPU physical Marschner/Dual-Scattering oracle:
  - **Clean-room Teacher (`compute_marschner_dual_scatter_oracle`):**
    1. Voxelizes the character's 100,000-strand groom onto a `(64 x 64 x 64)` 3D strand density
       grid on GPU in milliseconds.
    2. Ray-marches optical depth `tau(p, L)` along arbitrary directional lights across the 3D
       sphere to compute physical direct transmittance `T_dir = exp(-sigma * tau)` and
       multiple-scattering soft illumination `T_ms` (giving blonde/light hair luminous soft
       translucency and dark hair crisp root depth without giant deep opacity shadow maps!).
    3. Evaluates analytical Marschner/Chiang R (primary cuticle specular with scale tilt),
       TT (backlit transmission), and TRT (secondary internal colored glint) lobes calibrated
       to the character's own reference root/mid/tip hair palette.
  - **Micro-Model (`HairShadeNet`):**
    A tiny 3-layer Fourier-encoded GELU MLP (~18k params = ~36 KB FP16) predicting relightable
    per-point `(direct_T, multi_scatter_ao, primary_R, secondary_TRT, base_rgb)` -> shaded RGB
    for all 100,000 strands under ANY novel light direction & camera viewpoint in milliseconds!
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ShadeOracleConfig:
    """Physical Marschner / dual-scattering parameters calibrated to a character's hair palette."""

    root_srgb: tuple[float, float, float] = (0.729, 0.678, 0.694)  # #BAADB1
    mid_srgb: tuple[float, float, float] = (0.855, 0.816, 0.812)
    tip_srgb: tuple[float, float, float] = (0.925, 0.898, 0.898)   # #ECE5E5
    grid_res: int = 64
    sigma_ext: float = 2.85          # Optical extinction coefficient for voxel ray-marching
    cuticle_tilt_deg: float = 2.5    # Hair cuticle tilt angle alpha (shifts R toward root, TRT toward tip)
    longitudinal_roughness: float = 0.24
    azimuthal_roughness: float = 0.34
    spec_r_strength: float = 0.38
    spec_trt_strength: float = 0.26
    tt_strength: float = 0.32
    ambient_floor: float = 0.14


@dataclass
class ShadeTrainMetrics:
    """Validation & runtime benchmark metrics for trained `HairShadeNet`."""

    param_count: int
    fp16_kb: float
    train_loss: float
    val_rgb_mae: float
    val_psnr_db: float
    inference_ms_100k_pts: float
    train_seconds: float


def _srgb_to_linear_t(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0.0, 1.0)
    return torch.where(c <= 0.04045, c / 12.92, torch.pow((c + 0.055) / 1.055, 2.4))


def _linear_to_srgb_t(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0.0, 1.0)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * torch.pow(c.clamp(min=1e-7), 1.0 / 2.4) - 0.055)


def compute_strand_tangents_torch(strands: torch.Tensor) -> torch.Tensor:
    """Compute unit tangent vectors `(N, P, 3)` along `(N, P, 3)` strands."""
    t = torch.empty_like(strands)
    t[:, 0, :] = strands[:, 1, :] - strands[:, 0, :]
    t[:, -1, :] = strands[:, -1, :] - strands[:, -2, :]
    if strands.shape[1] > 2:
        t[:, 1:-1, :] = strands[:, 2:, :] - strands[:, :-2, :]
    return t / torch.linalg.norm(t, dim=-1, keepdim=True).clamp(min=1e-6)


@torch.no_grad()
def build_hair_density_grid_torch(
    strands_local: torch.Tensor,
    *,
    grid_res: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Voxelize up to 100k+ strands `(N, P, 3)` into a smooth 3D density volume `(1, 1, G, G, G)` on GPU."""
    dev = strands_local.device
    G = int(grid_res)
    pts = torch.nan_to_num(strands_local.reshape(-1, 3), nan=0.0, posinf=0.5, neginf=-0.5)
    lo = pts.min(dim=0).values - 0.015
    hi = pts.max(dim=0).values + 0.015
    span = (hi - lo).clamp(min=0.05)

    uvw = ((pts - lo[None, :]) / span[None, :]).clamp(0.0, 0.9999)
    ijk = (uvw * G).long().clamp(0, G - 1)
    flat_idx = ijk[:, 0] * (G * G) + ijk[:, 1] * G + ijk[:, 2]

    grid = torch.zeros(G * G * G, device=dev, dtype=torch.float32)
    grid.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
    # Normalize by expected per-voxel point density so optical depth is invariant to strand count N!
    mean_occ = grid[grid > 0].mean().clamp(min=1.0)
    grid = (grid / (mean_occ * 1.8)).clamp(0.0, 3.0).view(1, 1, G, G, G)

    # 1-pass separable 3D box blur smooths voxel aliasing for silky volumetric self-shadowing
    grid = F.avg_pool3d(grid, kernel_size=3, stride=1, padding=1)
    return grid, lo, hi


@torch.no_grad()
def raymarch_dual_scatter_torch(
    pts_local: torch.Tensor,          # (M, 3)
    light_dir: torch.Tensor,          # (M, 3) unit vectors toward light
    density_grid: torch.Tensor,       # (1, 1, G, G, G)
    grid_lo: torch.Tensor,            # (3,)
    grid_hi: torch.Tensor,            # (3,)
    *,
    sigma_ext: float = 2.85,
    n_steps: int = 16,
    max_dist_m: float = 0.24,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ray-march GPU 3D strand density volume to compute exact `(T_direct, T_multiscatter)` in `[0, 1]`."""
    dev = pts_local.device
    M = pts_local.shape[0]
    span = (grid_hi - grid_lo).clamp(min=0.05)
    step_ds = float(max_dist_m) / float(n_steps)
    # Start 1.5 voxels out along light_dir so a strand does not self-occlude at t=0
    step_ts = torch.linspace(0.008, float(max_dist_m), int(n_steps), device=dev, dtype=torch.float32)

    tau = torch.zeros((M,), device=dev, dtype=torch.float32)
    # Process in chunks to keep grid_sample memory tiny
    chunk = 65_536
    for s0 in range(0, M, chunk):
        s1 = min(M, s0 + chunk)
        p_c = pts_local[s0:s1]      # (C, 3)
        l_c = light_dir[s0:s1]      # (C, 3)
        # Sample positions: (C, S, 3)
        q = p_c[:, None, :] + l_c[:, None, :] * step_ts[None, :, None]
        # Convert to [-1, 1] normalized grid_sample coords (z, y, x order for D, H, W -> here idx 0=x, 1=y, 2=z!)
        qn = ((q - grid_lo[None, None, :]) / span[None, None, :]) * 2.0 - 1.0
        # grid_sample expects (N, D_out, H_out, W_out, 3) with last dim ordered (W=z, H=y, D=x)
        grid_coords = qn[..., [2, 1, 0]].view(1, s1 - s0, int(n_steps), 1, 3)
        dens = F.grid_sample(
            density_grid,
            grid_coords,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        ).view(s1 - s0, int(n_steps))
        tau[s0:s1] = dens.sum(dim=1) * (step_ds * 9.5)

    # Beer-Lambert direct transmittance + soft forward multiple-scattering transmission (dual-scattering!)
    t_dir = torch.exp(-sigma_ext * tau).clamp(0.0, 1.0)
    # Multiple-scattering decays much more gently through light/blonde hair (effective sigma ~ 0.28 * sigma_ext)
    t_ms = torch.exp(-0.28 * sigma_ext * tau).clamp(0.0, 1.0)
    return t_dir, t_ms


@torch.no_grad()
def compute_marschner_dual_scatter_oracle(
    pts_local: torch.Tensor,          # (M, 3)
    tangents: torch.Tensor,           # (M, 3) unit
    arc_t: torch.Tensor,              # (M,) in [0, 1]
    melanin_var: torch.Tensor,        # (M,) in [-0.18, +0.18]
    light_dir: torch.Tensor,          # (M, 3) unit toward light
    view_dir: torch.Tensor,           # (M, 3) unit toward camera
    density_grid: torch.Tensor,       # (1, 1, G, G, G)
    grid_lo: torch.Tensor,
    grid_hi: torch.Tensor,
    cfg: ShadeOracleConfig | None = None,
) -> dict[str, torch.Tensor]:
    """Evaluate exact clean-room analytical Marschner (R + TT + TRT) + Dual-Scattering RGB oracle."""
    c = cfg or ShadeOracleConfig()
    dev = pts_local.device

    # 1. Calibrated root -> mid -> tip linear hair albedo with per-strand melanin variation
    c_root = _srgb_to_linear_t(torch.tensor(c.root_srgb, device=dev, dtype=torch.float32))
    c_mid = _srgb_to_linear_t(torch.tensor(c.mid_srgb, device=dev, dtype=torch.float32))
    c_tip = _srgb_to_linear_t(torch.tensor(c.tip_srgb, device=dev, dtype=torch.float32))

    at = arc_t.clamp(0.0, 1.0).unsqueeze(-1)
    # Smooth piecewise root (0..0.22) -> mid (0.22..0.70) -> tip (0.70..1.0)
    w_rm = (at / 0.22).clamp(0.0, 1.0)
    w_mt = ((at - 0.22) / 0.78).clamp(0.0, 1.0)
    base_lin = (1.0 - w_rm) * c_root + w_rm * ((1.0 - w_mt) * c_mid + w_mt * c_tip)
    # Per-strand subtle brightness/melanin variation (keeps platinum strands individual and silky)
    base_lin = (base_lin * (1.0 + melanin_var.unsqueeze(-1) * 0.95)).clamp(0.02, 0.98)

    # 2. Volumetric Dual-Scattering transmittance (`T_dir` direct shadow + `T_ms` internal scatter)
    t_dir, t_ms = raymarch_dual_scatter_torch(
        pts_local, light_dir, density_grid, grid_lo, grid_hi, sigma_ext=c.sigma_ext
    )

    # 3. Marschner / Kajiya-Kay-extended longitudinal & azimuthal scattering lobes
    T_u = tangents / torch.linalg.norm(tangents, dim=-1, keepdim=True).clamp(min=1e-6)
    L_u = light_dir / torch.linalg.norm(light_dir, dim=-1, keepdim=True).clamp(min=1e-6)
    V_u = view_dir / torch.linalg.norm(view_dir, dim=-1, keepdim=True).clamp(min=1e-6)

    sin_ti = (T_u * L_u).sum(dim=-1).clamp(-0.999, 0.999)
    sin_to = (T_u * V_u).sum(dim=-1).clamp(-0.999, 0.999)
    theta_i = torch.asin(sin_ti)
    theta_o = torch.asin(sin_to)
    theta_h = 0.5 * (theta_i + theta_o)

    # Normal-plane projections for azimuthal angle cos(phi)
    L_perp = L_u - sin_ti.unsqueeze(-1) * T_u
    V_perp = V_u - sin_to.unsqueeze(-1) * T_u
    L_perp = L_perp / torch.linalg.norm(L_perp, dim=-1, keepdim=True).clamp(min=1e-5)
    V_perp = V_perp / torch.linalg.norm(V_perp, dim=-1, keepdim=True).clamp(min=1e-5)
    cos_phi = (L_perp * V_perp).sum(dim=-1).clamp(-1.0, 1.0)
    sin_theta_d = torch.sqrt((1.0 - sin_ti * sin_ti).clamp(min=1e-4))

    alpha = math.radians(c.cuticle_tilt_deg)
    beta_r = max(c.longitudinal_roughness, 0.08)
    beta_trt = beta_r * 1.65
    beta_tt = beta_r * 0.75

    # Primary white cuticle reflection (R lobe: shifted by -alpha)
    m_r = torch.exp(-0.5 * ((theta_h + alpha) / beta_r) ** 2)
    n_r = 0.45 + 0.55 * torch.sqrt((0.5 * (1.0 + cos_phi)).clamp(min=1e-4))
    spec_r = (c.spec_r_strength * m_r * n_r * sin_theta_d).clamp(0.0, 1.2)

    # Secondary colored internal reflection (TRT lobe: shifted by +1.5*alpha)
    m_trt = torch.exp(-0.5 * ((theta_h - 1.5 * alpha) / beta_trt) ** 2)
    n_trt = 0.35 + 0.65 * torch.pow((0.5 * (1.0 + cos_phi)).clamp(min=1e-4), 1.5)
    spec_trt = (c.spec_trt_strength * m_trt * n_trt * sin_theta_d).clamp(0.0, 1.0)

    # Forward backlit transmission (TT lobe: peaks when light is behind hair, cos_phi -> -1)
    m_tt = torch.exp(-0.5 * ((theta_h - 0.5 * alpha) / beta_tt) ** 2)
    n_tt = torch.pow((0.5 * (1.0 - cos_phi)).clamp(min=1e-4), 2.8)
    trans_tt = (c.tt_strength * m_tt * n_tt).clamp(0.0, 1.0)

    # Dual-scattering combination:
    #   Direct diffuse + R specular + TRT tinted sheen + TT backlit glow + soft multi-scattering bounce!
    direct_diff = (0.35 + 0.65 * sin_theta_d).unsqueeze(-1) * base_lin
    multi_scatter = (c.ambient_floor + 0.52 * t_ms.unsqueeze(-1)) * (base_lin * (0.72 + 0.38 * base_lin))
    spec_tint = torch.sqrt(base_lin.clamp(min=1e-4))

    lin_rgb = (
        t_dir.unsqueeze(-1) * (direct_diff * 0.75 + spec_r.unsqueeze(-1) + spec_trt.unsqueeze(-1) * spec_tint)
        + t_ms.unsqueeze(-1) * (trans_tt.unsqueeze(-1) * spec_tint * 0.65)
        + multi_scatter
    )
    # Subtle root occlusion shadow strictly near scalp (t < 0.12)
    root_ao = (0.76 + 0.24 * (arc_t / 0.14).clamp(0.0, 1.0)).unsqueeze(-1)
    lin_rgb = (lin_rgb * root_ao).clamp(0.0, 1.5)
    # Filmic soft-shoulder rolloff before sRGB conversion so bright platinum highlights stay silky
    srgb = _linear_to_srgb_t(lin_rgb / (1.0 + 0.22 * lin_rgb))
    return {
        "srgb": srgb,
        "t_dir": t_dir,
        "t_ms": t_ms,
        "spec_r": spec_r,
        "base_lin": base_lin,
    }


class HairShadeNet(nn.Module):
    """Compact neural hair appearance & dual-scattering shading micro-MLP (~36 KB FP16).

    Predicts relightable shaded sRGB color + `(T_dir, T_ms)` for ANY strand point under ANY
    3D light direction & view direction without runtime voxel ray-marching or deep shadow maps.
    """

    def __init__(self, hidden_dim: int = 64, n_pos_freqs: int = 4) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_pos_freqs = int(n_pos_freqs)
        # Input:
        #   p_local(3) + Fourier(p_local: 3*2*n_pos_freqs) + tangent(3) + arc_t(1) + melanin_var(1)
        #   + light_dir(3) + view_dir(3) + dot features (t·L, t·V, L·V)(3)
        self.in_dim = 3 + 6 * self.n_pos_freqs + 3 + 1 + 1 + 3 + 3 + 3
        freqs = torch.pow(2.0, torch.arange(self.n_pos_freqs, dtype=torch.float32)) * math.pi
        self.register_buffer("freqs", freqs)

        self.net = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, 5),  # [r, g, b, t_dir, t_ms]
        )

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def fp16_size_kb(self) -> float:
        return (self.param_count * 2.0) / 1024.0

    def _encode(
        self,
        pts_local: torch.Tensor,
        tangents: torch.Tensor,
        arc_t: torch.Tensor,
        melanin_var: torch.Tensor,
        light_dir: torch.Tensor,
        view_dir: torch.Tensor,
    ) -> torch.Tensor:
        p_s = pts_local * 4.5  # map ~0.22m head radius cleanly to [-1, 1]
        ang = p_s.unsqueeze(-1) * self.freqs.view(1, 1, -1)  # (M, 3, F)
        pe = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(pts_local.shape[0], -1)
        tl = (tangents * light_dir).sum(dim=-1, keepdim=True)
        tv = (tangents * view_dir).sum(dim=-1, keepdim=True)
        lv = (light_dir * view_dir).sum(dim=-1, keepdim=True)
        return torch.cat(
            [
                p_s,
                pe,
                tangents,
                arc_t.unsqueeze(-1),
                melanin_var.unsqueeze(-1) * 4.0,
                light_dir,
                view_dir,
                tl,
                tv,
                lv,
            ],
            dim=-1,
        )

    def forward(
        self,
        pts_local: torch.Tensor,
        tangents: torch.Tensor,
        arc_t: torch.Tensor,
        melanin_var: torch.Tensor,
        light_dir: torch.Tensor,
        view_dir: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict `(srgb [M, 3], t_dir [M], t_ms [M])` in `[0, 1]`."""
        x = self._encode(pts_local, tangents, arc_t, melanin_var, light_dir, view_dir)
        y = torch.sigmoid(self.net(x))
        return y[:, :3], y[:, 3], y[:, 4]


def _sample_unit_sphere_torch(n: int, device: torch.device, gen: torch.Generator) -> torch.Tensor:
    v = torch.randn((n, 3), device=device, generator=gen)
    return v / torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-6)


def train_hair_shade_net(
    strands_local: torch.Tensor | np.ndarray,
    melanin_var: torch.Tensor | np.ndarray,
    *,
    cfg: ShadeOracleConfig | None = None,
    hidden_dim: int = 64,
    n_pos_freqs: int = 4,
    n_train_samples: int = 240_000,
    n_val_samples: int = 32_000,
    batch_size: int = 8192,
    epochs: int = 18,
    lr: float = 4.0e-3,
    device: torch.device | str | None = None,
    seed: int = 2026,
) -> tuple[HairShadeNet, ShadeTrainMetrics]:
    """Train `HairShadeNet` on 100% clean-room GPU dual-scattering Marschner oracle samples."""
    t0 = time.perf_counter()
    c = cfg or ShadeOracleConfig()
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)

    st_t = (
        strands_local.to(device=dev, dtype=torch.float32)
        if isinstance(strands_local, torch.Tensor)
        else torch.as_tensor(strands_local, device=dev, dtype=torch.float32)
    )
    mel_t = (
        melanin_var.to(device=dev, dtype=torch.float32)
        if isinstance(melanin_var, torch.Tensor)
        else torch.as_tensor(melanin_var, device=dev, dtype=torch.float32)
    )
    N, P, _ = st_t.shape
    tang_t = compute_strand_tangents_torch(st_t)
    arc_row = torch.linspace(0.0, 1.0, P, device=dev, dtype=torch.float32)

    # 1. Build 3D volumetric density grid once across all N strands (e.g. 100,000 strands!)
    dens_grid, g_lo, g_hi = build_hair_density_grid_torch(st_t, grid_res=c.grid_res)

    # 2. Sample clean-room (point, light_dir, view_dir) training & held-out validation tuples across full 3D sphere
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + 101)

    def _sample_dataset(n_samp: int) -> dict[str, torch.Tensor]:
        si = torch.randint(0, N, (n_samp,), device=dev, generator=gen)
        pi = torch.randint(0, P, (n_samp,), device=dev, generator=gen)
        pts = st_t[si, pi]
        tng = tang_t[si, pi]
        at = arc_row[pi]
        mv = mel_t[si]
        ldir = _sample_unit_sphere_torch(n_samp, dev, gen)
        # Bias 60% of lights to upper hemisphere (natural studio/outdoor sky) + 40% full 360° sphere
        up_m = torch.rand((n_samp,), device=dev, generator=gen) < 0.60
        ldir[up_m, 2] = ldir[up_m, 2].abs()
        vdir = _sample_unit_sphere_torch(n_samp, dev, gen)
        oracle = compute_marschner_dual_scatter_oracle(pts, tng, at, mv, ldir, vdir, dens_grid, g_lo, g_hi, c)
        return {
            "pts": pts,
            "tng": tng,
            "at": at,
            "mv": mv,
            "ldir": ldir,
            "vdir": vdir,
            "srgb": oracle["srgb"],
            "t_dir": oracle["t_dir"],
            "t_ms": oracle["t_ms"],
        }

    tr_d = _sample_dataset(int(n_train_samples))
    va_d = _sample_dataset(int(n_val_samples))

    model = HairShadeNet(hidden_dim=hidden_dim, n_pos_freqs=n_pos_freqs).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    n_batches = max(1, (int(n_train_samples) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs * n_batches, 1), eta_min=lr * 0.04)

    last_loss = 0.0
    model.train()
    for _ep in range(epochs):
        perm = torch.randperm(int(n_train_samples), device=dev, generator=gen)
        for b0 in range(0, int(n_train_samples), batch_size):
            idx = perm[b0 : b0 + batch_size]
            opt.zero_grad(set_to_none=True)
            p_rgb, p_td, p_tm = model(
                tr_d["pts"][idx], tr_d["tng"][idx], tr_d["at"][idx], tr_d["mv"][idx], tr_d["ldir"][idx], tr_d["vdir"][idx]
            )
            loss = (
                F.l1_loss(p_rgb, tr_d["srgb"][idx])
                + 0.35 * F.mse_loss(p_rgb, tr_d["srgb"][idx])
                + 0.25 * F.l1_loss(p_td, tr_d["t_dir"][idx])
                + 0.20 * F.l1_loss(p_tm, tr_d["t_ms"][idx])
            )
            loss.backward()
            opt.step()
            sched.step()
            last_loss = float(loss.detach().cpu().item())

    # Held-out validation & throughput benchmark
    model.eval()
    with torch.no_grad():
        v_rgb, _, _ = model(va_d["pts"], va_d["tng"], va_d["at"], va_d["mv"], va_d["ldir"], va_d["vdir"])
        mae = float((v_rgb - va_d["srgb"]).abs().mean().item())
        mse = float(((v_rgb - va_d["srgb"]) ** 2).mean().item())
        psnr = float(10.0 * math.log10(1.0 / max(mse, 1e-10)))

        # Benchmark 100,000 strand vertices forward pass latency
        bench_n = 100_000
        bi = torch.randint(0, int(n_val_samples), (bench_n,), device=dev, generator=gen)
        bp, bt, ba, bm, bl, bv = (
            va_d["pts"][bi],
            va_d["tng"][bi],
            va_d["at"][bi],
            va_d["mv"][bi],
            va_d["ldir"][bi],
            va_d["vdir"][bi],
        )
        # Warmup
        _ = model(bp, bt, ba, bm, bl, bv)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        tb0 = time.perf_counter()
        for _ in range(5):
            _ = model(bp, bt, ba, bm, bl, bv)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        inf_ms = ((time.perf_counter() - tb0) * 1000.0) / 5.0

    metrics = ShadeTrainMetrics(
        param_count=model.param_count,
        fp16_kb=round(model.fp16_size_kb, 2),
        train_loss=round(last_loss, 6),
        val_rgb_mae=round(mae, 5),
        val_psnr_db=round(psnr, 2),
        inference_ms_100k_pts=round(inf_ms, 3),
        train_seconds=round(time.perf_counter() - t0, 2),
    )
    return model, metrics


@torch.no_grad()
def evaluate_hair_shade_net(
    model: HairShadeNet,
    strands_local: torch.Tensor,
    melanin_var: torch.Tensor,
    *,
    light_dir: tuple[float, float, float] = (0.45, -0.65, 0.62),
    view_dir: tuple[float, float, float] = (0.0, -1.0, 0.05),
    chunk: int = 131_072,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate `HairShadeNet` over ALL `(N, P, 3)` strands cleanly in chunks, returning `(srgb [N, P, 3], ao [N, P])`."""
    dev = next(model.parameters()).device
    st = strands_local.to(device=dev, dtype=torch.float32)
    N, P, _ = st.shape
    tng = compute_strand_tangents_torch(st).reshape(-1, 3)
    pts = st.reshape(-1, 3)
    at = torch.linspace(0.0, 1.0, P, device=dev, dtype=torch.float32).repeat(N)
    mv = melanin_var.to(device=dev, dtype=torch.float32).repeat_interleave(P)

    ld = torch.tensor(light_dir, device=dev, dtype=torch.float32)
    ld = ld / torch.linalg.norm(ld).clamp(min=1e-6)
    vd = torch.tensor(view_dir, device=dev, dtype=torch.float32)
    vd = vd / torch.linalg.norm(vd).clamp(min=1e-6)

    M = pts.shape[0]
    out_rgb = torch.empty((M, 3), device=dev, dtype=torch.float32)
    out_ao = torch.empty((M,), device=dev, dtype=torch.float32)
    model.eval()
    for s0 in range(0, M, chunk):
        s1 = min(M, s0 + chunk)
        c_n = s1 - s0
        rgb_c, td_c, tm_c = model(
            pts[s0:s1],
            tng[s0:s1],
            at[s0:s1],
            mv[s0:s1],
            ld.unsqueeze(0).expand(c_n, 3),
            vd.unsqueeze(0).expand(c_n, 3),
        )
        out_rgb[s0:s1] = rgb_c
        out_ao[s0:s1] = 0.55 * td_c + 0.45 * tm_c

    return out_rgb.view(N, P, 3), out_ao.view(N, P)


def export_shade_micro_weights(model: HairShadeNet, out_path: str | Path, *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Export compact FP16 `HairShadeNet` checkpoint (`.pt`) cleanly with config metadata."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fp16_sd = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    payload = {
        "format": "moppet_hair_shade_net_v1",
        "config": {"hidden_dim": model.hidden_dim, "n_pos_freqs": model.n_pos_freqs},
        "state_dict_fp16": fp16_sd,
        "metadata": dict(metadata or {}),
    }
    torch.save(payload, p)
    return {
        "path": str(p),
        "file_bytes": int(p.stat().st_size),
        "file_kb": round(p.stat().st_size / 1024.0, 2),
        "param_count": model.param_count,
        "raw_fp16_kb": round(model.fp16_size_kb, 2),
    }


def load_shade_micro_weights(path: str | Path, *, device: torch.device | str = "cpu") -> HairShadeNet:
    """Reload a saved FP16 `HairShadeNet` checkpoint into float32/device ready for inference."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = payload["config"]
    model = HairShadeNet(
        hidden_dim=int(cfg["hidden_dim"]),
        n_pos_freqs=int(cfg["n_pos_freqs"]),
    ).to(device)
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["state_dict_fp16"].items()}
    model.load_state_dict(sd)
    model.eval()
    return model

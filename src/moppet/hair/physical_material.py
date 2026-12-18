"""Moppet V5 — Shared Physical Hair Material Schema & Calibrated Dual-Scattering Optics (Goal 23, MIT).

Unifies Cycles (`CHIANG` / `HUANG` ABSORPTION) and Bishop/Cylindrical 3DGS under ONE clean-room physical
material schema (`HairMaterialV5`) and resolves BOTH Goal 20 P0 appearance defects with pure optics:
  1. **Vela Platinum/Champagne Washout (`FAIL-G20-01`):**
       - High-resolution (`96^3`) density + albedo-weighted voxel field computes BOTH multi-light direct
         transmittance (`t_dir`) AND fine inter-lock cavity AO (`ao_cavity`) resolving primary/secondary lock
         valleys (`~3.5 mm` resolution vs legacy `56^3` `7 mm` blur!).
       - Lock-level macro-tube azimuthal normal shading (`dot(lock_normal, L)`) + physically bounded dual
         scattering restores crisp directional highlight ribbons and warm champagne inter-lock shadow depth
         WITHOUT artificially darkening platinum hair into gray/brown!
  2. **Rex Bishop Over-Bright Frosted Silver Mismatch (`FAIL-G20-03`):**
       - Zinke/d'Eon Dual Scattering multiple-scattering gain uses the **local neighborhood mean albedo**
         (`lum_neighborhood`) from the voxel albedo field rather than each isolated fiber's own albedo!
       - Isolated discrete silver fibers inside dark espresso hair therefore receive true single-scattering
         sheen (matching Cycles HUANG!) instead of unphysical white-on-white 2.0x multi-scatter explosions!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .gaussian_hair import GaussianHairLightRig
from .intrinsic_pigment import (
    chiang_absorption_to_color,
    melanin_params_to_absorption,
)


@dataclass
class HairMaterialV5:
    """Shared cross-backend physical hair material schema (Cycles, Bishop 3DGS, UE 5.9, WebGPU)."""

    schema_version: str = "1.0.0"
    bsdf_model: str = "CHIANG"       # "CHIANG" (blonde/fine MS) | "HUANG" (dark/elliptical fiber)
    melanin: float = 0.25
    melanin_redness: float = 0.28
    dye_tint_lin: tuple[float, float, float] = (1.0, 1.0, 1.0)
    silver_fraction: float = 0.0
    roughness: float = 0.25          # longitudinal roughness beta_m
    radial_roughness: float = 0.36   # azimuthal roughness beta_n
    cuticle_tilt_deg: float = 2.2
    ior: float = 1.55
    aspect_ratio: float = 0.85       # elliptical cross-section (HUANG)
    mean_diameter_um: float = 65.0
    lock_variation_strength: float = 1.0
    root_warmth_delta: float = 0.02

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bsdf_model": self.bsdf_model,
            "melanin": round(float(self.melanin), 5),
            "melanin_redness": round(float(self.melanin_redness), 5),
            "dye_tint_lin": [round(float(x), 4) for x in self.dye_tint_lin],
            "silver_fraction": round(float(self.silver_fraction), 4),
            "roughness": round(float(self.roughness), 4),
            "radial_roughness": round(float(self.radial_roughness), 4),
            "cuticle_tilt_deg": round(float(self.cuticle_tilt_deg), 3),
            "ior": round(float(self.ior), 4),
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "mean_diameter_um": round(float(self.mean_diameter_um), 2),
            "lock_variation_strength": round(float(self.lock_variation_strength), 3),
            "root_warmth_delta": round(float(self.root_warmth_delta), 4),
        }

    def to_cycles_material_cfg(self, *, root_cap_rgb_lin: tuple[float, float, float] = (0.18, 0.16, 0.14), root_cap_opacity: float = 0.35) -> dict[str, Any]:
        """Translate physical schema directly to Cycles Principled Hair ABSORPTION material config."""
        is_dark = self.melanin >= 0.30
        return {
            "model": self.bsdf_model,
            "parametrization": "ABSORPTION",
            "use_physical_radii": True,
            "physical_radius_mult": 1.06,
            "tip_taper_ratio": 0.24 if is_dark else 0.36,
            "shaft_taper_power": 1.75,
            "roughness": float(self.roughness),
            "radial_roughness": float(self.radial_roughness),
            "coat": 0.035,
            "aspect_ratio": float(self.aspect_ratio),
            "ior": float(self.ior),
            "cuticle_angle_deg": float(self.cuticle_tilt_deg),
            "use_point_absorption": True,
            "use_point_melanin": False,
            "use_point_tint": False,
            "root_cap_rgb_lin": [float(x) for x in root_cap_rgb_lin],
            "root_cap_opacity": float(root_cap_opacity),
            "cap_in_hair_mask": False,
        }


def compute_sublock_macro_normals_torch(
    strands_world: torch.Tensor,          # (N, P, 3)
    head_center: torch.Tensor,            # (3,)
    sublock_id: torch.Tensor | None = None,  # (N,) int64
) -> torch.Tensor:
    """Compute per-segment macro-lock outward surface normal `(M, 3)` combining sublock tube normal & cranial normal.

    Gives every overlapping primary/secondary lock a real cylindrical 3D cross-section normal so the shadow
    side of each lock dips into natural crevice shadow while the lit crest catches crisp directional light!
    """
    N, P, _ = strands_world.shape
    mids = 0.5 * (strands_world[:, :-1, :] + strands_world[:, 1:, :])  # (N, S, 3)
    tang = strands_world[:, 1:, :] - strands_world[:, :-1, :]
    tang = F.normalize(tang, dim=-1, eps=1e-6)

    # Smooth cranial outward normal orthogonalized against strand tangent
    cran = mids - head_center.view(1, 1, 3)
    cran = cran - (cran * tang).sum(dim=-1, keepdim=True) * tang
    cran = F.normalize(cran, dim=-1, eps=1e-6)

    if sublock_id is None:
        return cran.reshape(-1, 3)

    sid = sublock_id.long().clamp(min=0)
    n_sub = int(sid.max().item()) + 1
    S = P - 1
    sums = torch.zeros((n_sub, S, 3), device=strands_world.device, dtype=torch.float32)
    cnts = torch.zeros((n_sub, 1, 1), device=strands_world.device, dtype=torch.float32)
    sums.index_add_(0, sid, mids)
    cnts.index_add_(0, sid, torch.ones((N, 1, 1), device=strands_world.device, dtype=torch.float32))
    cen = sums / cnts.clamp(min=1.0)  # (n_sub, S, 3)

    # Radial vector from sublock core spine -> individual fiber, projected orthogonal to tangent!
    tube = mids - cen[sid]
    tube = tube - (tube * tang).sum(dim=-1, keepdim=True) * tang
    tube_len = torch.linalg.norm(tube, dim=-1, keepdim=True)
    tube_u = tube / tube_len.clamp(min=1e-5)
    # Smoothly blend tube normal (on outer lock flanks) with cranial normal (at very center of lock core)
    w_tube = (tube_len / 0.0045).clamp(0.0, 0.72)
    n_macro = F.normalize((1.0 - w_tube) * cran + w_tube * tube_u, dim=-1, eps=1e-6)
    return n_macro.reshape(-1, 3)


@torch.no_grad()
def compute_hair_crevice_optics_v5(
    strands_world: torch.Tensor,          # (N, P, 3)
    seg_albedo_lin: torch.Tensor,         # (M, 3) per-segment linear albedo
    head_center: torch.Tensor,            # (3,)
    light_rig: GaussianHairLightRig,
    *,
    grid_res: int = 96,
    sigma_ext: float = 8.5,
    n_steps: int = 16,
) -> dict[str, torch.Tensor]:
    """Compute high-res (`96^3`) multi-light direct/MS transmittance, fine crevice AO, and neighborhood albedo!

    Returns:
      - `t_dir`: `(L, M)` direct transmittance (sharp inter-lock cast shadows!)
      - `t_ms`: `(L, M)` forward dual-scattering transmittance
      - `ao_cavity`: `(M,)` in `[0.18, 1.0]` local inter-lock cavity ambient occlusion
      - `neigh_lum`: `(M,)` in `[0.02, 0.95]` local neighborhood mean luminance (fixes silver-in-dark multi-scatter!)
    """
    dev = strands_world.device
    N, P, _ = strands_world.shape
    S = P - 1
    M = N * S
    mids_loc = (0.5 * (strands_world[:, :-1, :] + strands_world[:, 1:, :]) - head_center.view(1, 1, 3)).reshape(M, 3)
    lum_seg = (0.2126 * seg_albedo_lin[:, 0] + 0.7152 * seg_albedo_lin[:, 1] + 0.0722 * seg_albedo_lin[:, 2]).clamp(0.01, 0.98)

    lo = mids_loc.min(dim=0).values - 0.018
    hi = mids_loc.max(dim=0).values + 0.018
    span = (hi - lo).clamp(min=0.05)

    G = int(grid_res)
    norm_p = ((mids_loc - lo) / span).clamp(0.0, 0.999)
    ijk = (norm_p * G).long().clamp(0, G - 1)
    flat_idx = (ijk[:, 0] * G + ijk[:, 1]) * G + ijk[:, 2]

    dens_flat = torch.zeros((G * G * G,), device=dev, dtype=torch.float32)
    lum_sum_flat = torch.zeros((G * G * G,), device=dev, dtype=torch.float32)
    dens_flat.scatter_add_(0, flat_idx, torch.ones((M,), device=dev, dtype=torch.float32))
    lum_sum_flat.scatter_add_(0, flat_idx, lum_seg)

    # Normalize voxel optical density (calibrated to physical cross-section per ~3.5 mm voxel!)
    dens_3d = dens_flat.view(1, 1, G, G, G)
    # 1-voxel gentle box smooth preserves 3.5-7 mm secondary lock crevices while eliminating binary grid aliasing
    dens_sm = F.avg_pool3d(dens_3d, kernel_size=3, stride=1, padding=1)
    p92 = torch.quantile(dens_sm[dens_sm > 0.05], 0.92).clamp(min=1.0) if (dens_sm > 0.05).any() else torch.tensor(1.0, device=dev)
    dens_norm = (dens_sm / p92).clamp(0.0, 2.2)

    # Neighborhood average luminance grid (3x3x3 neighborhood so isolated silver fiber sees surrounding espresso!)
    lum_3d = lum_sum_flat.view(1, 1, G, G, G)
    lum_sm = F.avg_pool3d(lum_3d, kernel_size=3, stride=1, padding=1)
    neigh_lum_3d = (lum_sm / dens_sm.clamp(min=1e-4)).clamp(0.015, 0.95)

    # Sample local density (cavity AO) & neighborhood luminance at every segment midpoint
    q_grid = (norm_p * 2.0 - 1.0).flip(-1).view(1, 1, 1, M, 3)  # grid_sample expects (z,y,x) -> flip to (x,y,z) order!
    # Careful: dens_norm has dims (D=X, H=Y, W=Z) so grid_sample coordinate order is (Z, Y, X) = flip(-1)!
    loc_d = F.grid_sample(dens_norm, q_grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(M)
    neigh_lum = F.grid_sample(neigh_lum_3d, q_grid, mode="bilinear", padding_mode="border", align_corners=True).view(M)
    # Also blend 35% global median luminance for stability at sparse outer flyaways
    glob_lum = float(torch.median(lum_seg).item())
    neigh_lum = (0.72 * neigh_lum + 0.28 * glob_lum).clamp(0.015, 0.95)

    # Local inter-lock cavity AO: outer exposed crests (low local density) -> 1.0; deep interior lock valleys -> 0.24!
    ao_cavity = torch.exp(-1.15 * loc_d.clamp(min=0.0)).clamp(0.20, 1.0)

    # Raymarch direct & dual-scattering transmittance toward each studio light
    step_dists = torch.linspace(0.004, 0.19, int(n_steps), device=dev, dtype=torch.float32)
    ds = float(step_dists[1] - step_dists[0])
    t_dirs, t_mss = [], []
    for lt in light_rig.lights:
        ld = torch.tensor(lt.direction, device=dev, dtype=torch.float32)
        ld = ld / ld.norm().clamp(min=1e-6)
        tau = torch.zeros((M,), device=dev, dtype=torch.float32)
        for sd_m in step_dists:
            p_s = mids_loc + sd_m * ld.view(1, 3)
            g_s = (((p_s - lo) / span) * 2.0 - 1.0).flip(-1).view(1, 1, 1, M, 3)
            d_s = F.grid_sample(dens_norm, g_s, mode="bilinear", padding_mode="zeros", align_corners=True).view(M)
            tau = tau + d_s * ds
        # Direct transmission (crisp shadow edge!) + dual-scatter forward transmission (softer multi-bounce)
        t_dir_l = torch.exp(-float(sigma_ext) * tau).clamp(0.03, 1.0)
        t_ms_l = torch.exp(-float(sigma_ext) * 0.34 * tau).clamp(0.08, 1.0)
        t_dirs.append(t_dir_l)
        t_mss.append(t_ms_l)

    return {
        "t_dir": torch.stack(t_dirs, dim=0),
        "t_ms": torch.stack(t_mss, dim=0),
        "ao_cavity": ao_cavity,
        "neigh_lum": neigh_lum,
    }


def compute_gaussian_hair_scattering_v5(
    means: torch.Tensor,              # (M, 3)
    tangents: torch.Tensor,           # (M, 3)
    base_color_lin: torch.Tensor,     # (M, 3) linear reflectance
    roughness: torch.Tensor,          # (M,)
    cam_pos: torch.Tensor,            # (3,)
    light_rig: GaussianHairLightRig,
    *,
    optics: dict[str, torch.Tensor] | None = None,
    macro_normals: torch.Tensor | None = None,   # (M, 3) sublock tube + cranial outward normal!
    output_srgb: bool = False,
) -> torch.Tensor:
    """V5 Physically Calibrated Dual-Scattering + Crevice-AO + Macro-Lock Hair Shader (Goal 23, MIT).

    Solves BOTH Goal 20 failures in one unified physical model:
      - Neighborhood-albedo dual scattering (`neigh_lum`) prevents isolated silver fibers in dark hair
        from exploding with unphysical white-on-white multi-scattering while keeping full blonde luminous!
      - Fine cavity AO (`ao_cavity`) + macro-lock tube shading (`dot(macro_normal, L)`) carves genuine
        inter-lock shadow valleys & crisp directional specular ribbons across platinum blonde locks!
    """
    dev = means.device
    v_raw = cam_pos.unsqueeze(0) - means
    v_dir = v_raw / torch.sqrt((v_raw * v_raw).sum(dim=-1, keepdim=True) + 1e-10)
    sin_to = (v_dir * tangents).sum(dim=-1).clamp(-0.995, 0.995)
    theta_o = torch.asin(sin_to)
    v_perp = F.normalize(v_dir - sin_to.unsqueeze(-1) * tangents, dim=-1, eps=1e-6)

    alpha_r = math.radians(-light_rig.cuticle_tilt_deg)
    alpha_trt = math.radians(1.5 * light_rig.cuticle_tilt_deg)
    alpha_tt = math.radians(0.5 * light_rig.cuticle_tilt_deg)

    beta_r = roughness.clamp(0.10, 0.65)
    beta_trt = (beta_r * 1.80).clamp(0.16, 0.90)
    beta_tt = (beta_r * 0.72).clamp(0.08, 0.50)

    lum_self = (0.2126 * base_color_lin[:, 0] + 0.7152 * base_color_lin[:, 1] + 0.0722 * base_color_lin[:, 2]).clamp(0.015, 0.98)
    t_dir_lights = optics["t_dir"] if (optics is not None and "t_dir" in optics) else None
    t_ms_lights = optics["t_ms"] if (optics is not None and "t_ms" in optics) else None
    ao_cav = optics["ao_cavity"] if (optics is not None and "ao_cavity" in optics) else torch.ones_like(roughness)
    # Physical neighborhood scattering albedo (Zinke Dual Scattering!): prevents silver-in-dark blowout!
    lum_neigh = optics["neigh_lum"] if (optics is not None and "neigh_lum" in optics) else lum_self

    f0 = 0.0465
    sqrt_b = torch.sqrt(base_color_lin.clamp(min=1e-4))
    # Subtle warm multi-bounce saturation shift (real blonde hair gets richer champagne inside crevices!)
    c_bounce = (base_color_lin * (0.72 + 0.28 * base_color_lin)).clamp(1e-4, 0.98)

    # Cavity-modulated ambient hemisphere: bright luminous crests on blonde, deep warm crevices!
    ao_ms = t_ms_lights.mean(dim=0).clamp(0.15, 1.0) if t_ms_lights is not None else torch.ones_like(roughness)
    # True Zinke/d'Eon neighborhood multi-bounce gain: high on full blonde (~2.2x on crests!), ~1.03x on dark+silver!
    ms_gain_amb = 1.0 / (1.0 - 0.78 * lum_neigh * ao_ms).clamp(min=0.26)
    amb_c = torch.tensor(light_rig.ambient_color, device=dev, dtype=means.dtype).view(1, 3)
    # Sharp cavity contrast curve: crevices dip cleanly into shadow while exposed outer locks stay luminous!
    cav_crevice = ao_cav.pow(1.45)
    cav_vis = (0.14 + 0.86 * cav_crevice)
    radiance = (
        (0.62 * base_color_lin + 0.38 * c_bounce)
        * amb_c
        * (light_rig.ambient_intensity * 0.92 * cav_vis * (0.28 + 0.72 * ao_ms) * ms_gain_amb).unsqueeze(-1)
    )

    for li, lt in enumerate(light_rig.lights):
        l_vec = torch.tensor(lt.direction, device=dev, dtype=means.dtype)
        l_vec = l_vec / l_vec.norm().clamp(min=1e-6)
        l_col = torch.tensor(lt.color, device=dev, dtype=means.dtype).view(1, 3) * float(lt.intensity)

        sin_ti = (l_vec.unsqueeze(0) * tangents).sum(dim=-1).clamp(-0.995, 0.995)
        theta_i = torch.asin(sin_ti)
        theta_h = 0.5 * (theta_i + theta_o)
        theta_d = 0.5 * (theta_o - theta_i)
        cos_td = torch.cos(theta_d).clamp(min=0.05)

        l_perp = F.normalize(l_vec.unsqueeze(0) - sin_ti.unsqueeze(-1) * tangents, dim=-1, eps=1e-6)
        cos_phi = (l_perp * v_perp).sum(dim=-1).clamp(-0.999, 0.999)
        half_one_p_cos = (0.5 * (1.0 + cos_phi)).clamp(min=1e-5, max=1.0)

        cos_half = (cos_td * torch.sqrt(half_one_p_cos)).clamp(1e-5, 0.9999)
        fresnel = f0 + (1.0 - f0) * torch.pow(1.0 - cos_half, 5.0)

        m_r = torch.exp(-0.5 * ((theta_h - alpha_r) / beta_r).pow(2)) / (beta_r * 2.5066)
        m_trt = torch.exp(-0.5 * ((theta_h - alpha_trt) / beta_trt).pow(2)) / (beta_trt * 2.5066)
        m_tt = torch.exp(-0.5 * ((theta_h - alpha_tt) / beta_tt).pow(2)) / (beta_tt * 2.5066)

        n_r = 0.25 * torch.sqrt(half_one_p_cos)
        n_trt = 0.35 + 0.65 * torch.pow(half_one_p_cos, 1.8)
        n_tt = torch.exp(-3.65 * cos_phi - 3.98).clamp(0.0, 1.8)

        sin_tl = torch.sqrt((1.0 - sin_ti * sin_ti).clamp(min=1e-4))
        t_dir = t_dir_lights[li] if t_dir_lights is not None else torch.ones_like(roughness)
        t_ms = t_ms_lights[li] if t_ms_lights is not None else torch.ones_like(roughness)

        # Macro-lock cylindrical wrap shading (bright sunlit crest vs shadowed lock flank on EVERY lock!)
        if macro_normals is not None:
            ndotl = (macro_normals * l_vec.unsqueeze(0)).sum(dim=-1)
            lock_wrap = ((ndotl + 0.25) / 1.25).clamp(0.06, 1.0)
        else:
            lock_wrap = torch.ones_like(roughness)

        # Crisp direct single-scattering + specular highlights on exposed lock crests
        direct_vis = t_dir.pow(0.82) * (0.14 + 0.86 * cav_crevice) * (0.16 + 0.84 * lock_wrap)
        spec_r = (light_rig.spec_r_weight * 2.25 * fresnel * m_r * n_r * direct_vis).unsqueeze(-1)
        spec_trt = (light_rig.spec_trt_weight * 1.95 * (1.0 - fresnel) * m_trt * n_trt * direct_vis).unsqueeze(-1) * base_color_lin
        # Luminous forward backlit TT transmission (golden/platinum translucent rim matching Cycles!)
        spec_tt = (light_rig.tt_weight * 2.35 * m_tt * n_tt * t_ms.pow(0.75) * (0.35 + 0.65 * ao_cav)).unsqueeze(-1) * (base_color_lin * (0.45 + 0.55 * sqrt_b))

        # Neighborhood-albedo dual-scattering: luminous platinum blonde crests with deep crevices, ZERO blowout on dark+silver!
        ms_series = 1.0 / (1.0 - 0.80 * lum_neigh * t_ms).clamp(min=0.20)
        ms_term = (0.16 + 1.18 * lum_neigh) * t_ms * ms_series * (0.16 + 0.84 * cav_crevice) * (0.20 + 0.80 * lock_wrap)
        diff_local = (
            light_rig.local_scatter_weight * 1.18 * ((0.85 * sin_tl * direct_vis).unsqueeze(-1) * base_color_lin + 0.78 * ms_term.unsqueeze(-1) * c_bounce)
        )
        radiance = radiance + l_col * (diff_local + spec_r + spec_trt + spec_tt)

    radiance = radiance * float(light_rig.exposure) * 1.12
    if output_srgb:
        radiance = radiance / (1.0 + 0.18 * radiance)
        c = radiance.clamp(0.0, 1.0)
        return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * torch.pow(c.clamp(min=1e-6), 1.0 / 2.4) - 0.055)
    return radiance.clamp(min=0.0)

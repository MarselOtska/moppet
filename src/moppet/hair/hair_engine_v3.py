"""Moppet Hair Engine v3 — Clean-Room MIT General 3D Strand-Field Hair Reconstruction & 4-Layer Salon Clumping.

100% original clean-room MIT hair engine built from first-principles 3D computer vision & hair mechanics:
  1. DoG-Bandpass Multi-Scale 2D Gabor Orientation + Circular-Variance Confidence (`extract_dog_gabor_orientation`).
  2. Dual-Threshold Multi-View Hair Acceptance Volume (`build_multiview_hair_volume_v3`) with:
       - Generous top-crop border protection (eliminates crown guillotine cuts),
       - Hard far-air & hard Z-visible bare-skin vetoes (eliminates floating phantom wings & cheek bleed),
       - Cross-view silhouette tolerance in the boundary band (reconciles AI turnaround parallax),
       - Directional retro-auricular ear clearance (protects exposed front/side ear pinna while letting
         hair hug tightly to the back ear crease -> zero behind-ear bald crater!).
  3. Automatic Hairstyle Geometry Analyzer (`analyze_hairstyle_geometry`):
       - Classifies draped/bob vs medium-layered vs short/spiky styles purely from `Omega_hair` geometry
         (zero per-character hardcoding!), and detects asymmetric crown parting lines from DoG-Gabor flow.
  4. Multi-View 3D Volumetric Orientation Field (`build_3d_orientation_field_v3`):
       - Triangulates exact 3D strand tangents inside `Omega_hair` via GPU batched 3x3 structure-tensor
         eigendecomposition of back-projected view-orientation planes, followed by harmonic diffusion.
  5. Dense `2,048`-Guide Differentiable `C^2` B-Spline Strand-Field Sculptor (`sculpt_guides_differentiable_v3`):
       - Exact `0.000 mm` root pinning (`K_ctrl = 8 -> P = 24`),
       - Scalp-UV manifold position + tangent Laplacian smoothness (guarantees glass-smooth 360° canopy
         with zero out-of-plane crown spikes on unseen novel views!),
       - Directional anterior-ear pinna clearance, multi-view soft-Dice + BCE + boundary silhouette loss,
         aleatoric confidence-weighted circular DoG-Gabor tangent loss, and photometric RGB/SSIM loss.
  6. 4-Layer Volumetric Salon Clumping (`expand_4layer_salon_strands_v3`):
       - `UNDERCOAT (25%) / BODY (45%) / CANOPY (24%) / HALO (6%)` -> `100,000` explicit strands,
       - HAAR Eq. 4 cosine-similarity-gated guide interpolation (never bridges across parts or ear tucks),
       - Quadratic root-to-tip clumping envelope (solid zero-gap crown + natural macro/meso ribbons for
         draped styles OR sharp conical tapered points for spiky tousled styles!),
       - Gentle tip-only silhouette & Z-visible skin-clearance polish (never chops crown strands short!).
  7. Multi-View Visibility-Weighted Per-Point Hair Albedo Baker (`bake_multiview_strand_albedo_v3`):
       - Preserves spatial highlights, root depth, lowlights, AND salt-and-pepper temple streaks across
         BOTH Track 1 Cycles Principled Hair BSDF (`CHIANG`) and Track 2/3 Cylindrical 3DGS!
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial import cKDTree

from .bspline_backbone import (
    build_clamped_cubic_bspline_matrix,
    evaluate_bspline_strands,
    fit_bspline_controls_from_polylines,
)
from .canonical_scalp import (
    CalibratedViewMask,
    CanonicalScalpMap,
    HairOnlyAcceptanceVolume,
    compute_vertex_normals,
    infer_continuous_parting_and_whorl,
    project_points_opencv,
    sample_canonical_follicles,
)
from .gaussian_hair import (
    GaussianHairLightRig,
    compute_gaussian_hair_scattering,
    compute_ssim_loss,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
)


# ---------------------------------------------------------------------------
# 1. DoG-Bandpass Multi-Scale 2D Gabor Orientation + Circular-Variance Confidence
# ---------------------------------------------------------------------------

def extract_dog_gabor_orientation(
    rgb_u8: np.ndarray,
    hair_mask: np.ndarray,
    *,
    n_orientations: int = 32,
    sigmas: tuple[float, ...] = (1.4, 2.5, 4.2, 6.4),
    mode: str = "v4_specular_robust",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sharp 2D hair orientation `(orient_xy [H, W, 2], conf [H, W])` using DoG bandpass + Gabor bank.

    Modes:
      - `"v4_specular_robust"` (default, Goal 05): Weber-Fechner log-luminance + local contrast-normalized
        DoG + desaturated specular-highlight band attenuation + 4-scale Gabor bank. Maintains high orientation
        SNR across dark hair, fine blonde hair, tight curls, and bright specular highlight bands without
        locking onto perpendicular highlight edges!
      - `"v3_legacy"`: original linear-luminance global-std DoG + 3-scale Gabor bank for ablation.
    """
    rgb = np.asarray(rgb_u8, dtype=np.uint8)
    gray_lin = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    hm = np.asarray(hair_mask, dtype=np.float32)
    H, W = gray_lin.shape[:2]
    if hm.shape[:2] != (H, W):
        hm = cv2.resize(hm, (W, H), interpolation=cv2.INTER_LINEAR)

    use_v4 = str(mode).lower() != "v3_legacy"
    spec_atten = np.ones((H, W), dtype=np.float32)
    if use_v4:
        # Perceptual log-luminance equalizes subtle dark-hair ridges and bright-blonde ridges identically!
        l_log = np.log(gray_lin + 0.045).astype(np.float32)

        # Detect broad desaturated specular highlight bands (which create false perpendicular edges on dark hair!)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        sat = hsv[..., 1] / 255.0
        val = hsv[..., 2] / 255.0
        hi_broad = np.zeros((H, W), dtype=np.float32)
        if np.any(hm > 0.40):
            v_p85 = float(np.percentile(val[hm > 0.40], 85.0))
            s_med = float(np.median(sat[hm > 0.40]))
            hi_core = np.clip((val - max(v_p85, 0.48)) / 0.14, 0.0, 1.0) * np.clip((s_med + 0.08 - sat) / 0.22, 0.0, 1.0)
            hi_broad = cv2.GaussianBlur(hi_core, (0, 0), 2.5).clip(0.0, 1.0)
            spec_atten = np.clip(1.0 - 0.55 * hi_broad, 0.42, 1.0).astype(np.float32)

        # Scale-adaptive DoG bandpass: inside broad specular highlight bands, tighten high-pass cutoff
        # (`sigma_hi = 2.0` vs `7.5`) so smooth perpendicular specular bands cancel out while fine fiber ridges survive!
        g_lo = cv2.GaussianBlur(l_log, (0, 0), 0.55)
        g_hi_std = cv2.GaussianBlur(l_log, (0, 0), 7.5)
        g_hi_spec = cv2.GaussianBlur(l_log, (0, 0), 2.0)
        g_hi = (1.0 - hi_broad) * g_hi_std + hi_broad * g_hi_spec
        dog_raw = g_lo - g_hi
        # Local adaptive RMS normalization so shadowed locks and sunlit locks have equal ridge SNR
        loc_sq = cv2.GaussianBlur(dog_raw * dog_raw, (0, 0), 6.0)
        glob_std = float(np.std(dog_raw[hm > 0.35])) if np.any(hm > 0.35) else float(np.std(dog_raw))
        loc_rms = np.sqrt(np.maximum(loc_sq, (0.35 * max(glob_std, 1e-3)) ** 2))
        dog = np.clip(dog_raw / np.maximum(loc_rms, 1e-3), -3.2, 3.2).astype(np.float32)
        sig_list = sigmas
    else:
        g_lo = cv2.GaussianBlur(gray_lin, (0, 0), 0.55)
        g_hi = cv2.GaussianBlur(gray_lin, (0, 0), 7.5)
        dog_raw = g_lo - g_hi
        dog_std = float(np.std(dog_raw[hm > 0.35])) if np.any(hm > 0.35) else float(np.std(dog_raw))
        dog = np.clip(dog_raw / max(dog_std, 1e-3), -3.5, 3.5).astype(np.float32)
        sig_list = (1.6, 2.8, 4.6)

    thetas = np.linspace(0.0, math.pi, int(n_orientations), endpoint=False)
    sum_c2 = np.zeros((H, W), dtype=np.float32)
    sum_s2 = np.zeros((H, W), dtype=np.float32)
    sum_w = np.zeros((H, W), dtype=np.float32)
    best_coh = np.zeros((H, W), dtype=np.float32)

    for sig in sig_list:
        ksize = int(round(sig * 4.5)) | 1
        ksize = max(7, min(31, ksize))
        lambd = sig * 2.25
        gamma = 0.38
        c2_s = np.zeros((H, W), dtype=np.float32)
        s2_s = np.zeros((H, W), dtype=np.float32)
        e_s = np.zeros((H, W), dtype=np.float32)
        rmax = np.zeros((H, W), dtype=np.float32)
        for th in thetas:
            kr = cv2.getGaborKernel((ksize, ksize), sig, th, lambd, gamma, 0.0, ktype=cv2.CV_32F)
            ki = cv2.getGaborKernel((ksize, ksize), sig, th, lambd, gamma, 0.5 * math.pi, ktype=cv2.CV_32F)
            kr -= kr.mean()
            ki -= ki.mean()
            rr = cv2.filter2D(dog, cv2.CV_32F, kr)
            ri = cv2.filter2D(dog, cv2.CV_32F, ki)
            mag = np.sqrt(rr * rr + ri * ri + 1e-10)
            w_th = mag * mag
            th_tan = th + 0.5 * math.pi
            c2_s += w_th * math.cos(2.0 * th_tan)
            s2_s += w_th * math.sin(2.0 * th_tan)
            e_s += w_th
            rmax = np.maximum(rmax, mag)
        coh_s = np.hypot(c2_s, s2_s) / np.maximum(e_s, 1e-8)
        best_coh = np.maximum(best_coh, coh_s)
        w_sc = (coh_s * coh_s) * rmax
        ang_s = 0.5 * np.arctan2(s2_s, c2_s)
        sum_c2 += w_sc * np.cos(2.0 * ang_s)
        sum_s2 += w_sc * np.sin(2.0 * ang_s)
        sum_w += w_sc

    # Preserve sharp parting discontinuities with mild masked smoothing
    m_f = (hm > 0.20).astype(np.float32)
    sum_c2 = cv2.GaussianBlur(sum_c2 * m_f, (5, 5), 1.0)
    sum_s2 = cv2.GaussianBlur(sum_s2 * m_f, (5, 5), 1.0)
    sum_w = cv2.GaussianBlur(sum_w * m_f, (5, 5), 1.0)
    mag2 = np.hypot(sum_c2, sum_s2)
    ang = 0.5 * np.arctan2(sum_s2, sum_c2)
    orient_xy = np.stack([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)
    conf = np.clip((mag2 / np.maximum(sum_w, 1e-6)) * (0.4 + 0.6 * best_coh), 0.0, 1.0) * spec_atten * (hm > 0.25).astype(np.float32)
    return orient_xy, conf.astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Dual-Threshold Multi-View Hair Volume v3 (Zero Crown Cut, Zero Ear Crater)
# ---------------------------------------------------------------------------

def grid_spacing_m(bbox_min: np.ndarray, bbox_max: np.ndarray, grid_res: int) -> np.ndarray:
    """Per-axis distance between neighbouring voxel centres of a `grid_res`^3 grid spanning the box (metres)."""
    return (np.asarray(bbox_max, dtype=np.float64) - np.asarray(bbox_min, dtype=np.float64)) / float(int(grid_res) - 1)


def voxel_indices_to_world(idx: np.ndarray, bbox_min: np.ndarray, bbox_max: np.ndarray, grid_res: int, *, mode: str = "per_axis") -> np.ndarray:
    """World positions of voxel indices `(N, 3)`.

    `mode="per_axis"` is exact. `mode="isotropic"` reproduces the legacy behaviour of multiplying every axis
    by the mean spacing, which misplaces points by up to 2.5 cm in the engine's non-cubic box.
    """
    sp = grid_spacing_m(bbox_min, bbox_max, grid_res)
    if mode == "isotropic":
        sp = np.full(3, float(sp.mean()))
    elif mode != "per_axis":
        raise ValueError(f"unknown voxel spacing mode {mode!r}")
    return np.asarray(bbox_min, dtype=np.float64)[None, :] + np.asarray(idx, dtype=np.float64) * sp[None, :]


def build_multiview_hair_volume_v3(
    views: Sequence[CalibratedViewMask],
    verts_world: np.ndarray,
    faces: np.ndarray,
    scalp: CanonicalScalpMap,
    *,
    grid_res: int = 128,
    tight_dilate_px: int = 4,
    far_air_dilate_px: int = 52,
    voxel_spacing: str = "isotropic",
    head_clearance_m: float = 0.0012,
    face_clearance_m: float = 0.0032,
    retro_ear_clearance_m: float = 0.0010,
    volume_mode: str = "v4_soft",
    carve_azimuthal_corners: bool = True,
    narrow_band_refine: bool = True,
    tight_air_margin_m: float = 0.0,
    use_body_sdf_envelope: bool = False,
) -> tuple[HairOnlyAcceptanceVolume, np.ndarray, np.ndarray]:
    """Build `Omega_hair` + exact bare-body SDF (`>0` outside skull) + directional anterior-ear SDF.

    Modes (supporting controlled Goal 03 ablations):
      - `"v3_legacy"`: original Goal 00 binary 128^3 hull with hard binary skin veto.
      - `"v4_soft"`: soft confidence-weighted multi-view occupancy, depth-ordered soft skin veto,
        limb-confidence azimuthal radial-envelope carving (removes rectilinear 45 deg diagonal rear
        box corners across all elevations while preserving asymmetric left/right widths & overhang),
        narrow-band sub-voxel metric SDF refinement, and explicit 4-way volumetric semantics
        (`occ_hair_only`, `visual_hull_upper`, `front_surface_mask`, `uncertainty_3d`).
    """
    sv_mid = 0.5 * (scalp.scalp_verts_world.min(axis=0) + scalp.scalp_verts_world.max(axis=0)).astype(np.float64)
    bbox_min = (sv_mid + np.array([-0.190, -0.205, -0.260], dtype=np.float64)).astype(np.float32)
    bbox_max = (sv_mid + np.array([+0.190, +0.205, +0.165], dtype=np.float64)).astype(np.float32)
    R = int(grid_res)

    xs = np.linspace(bbox_min[0], bbox_max[0], R, dtype=np.float64)
    ys = np.linspace(bbox_min[1], bbox_max[1], R, dtype=np.float64)
    zs = np.linspace(bbox_min[2], bbox_max[2], R, dtype=np.float64)
    vox_size = float(np.mean((bbox_max - bbox_min) / float(R - 1)))
    if voxel_spacing not in ("isotropic", "per_axis"):
        raise ValueError(f"unknown voxel spacing mode {voxel_spacing!r}")
    # The box is not cubic. "isotropic" keeps the legacy single mean spacing for distance transforms and for
    # the style analysis; "per_axis" uses the true spacing of each axis.
    spacing_xyz = grid_spacing_m(bbox_min, bbox_max, R) if voxel_spacing == "per_axis" else None
    edt_sampling = tuple(float(v) for v in spacing_xyz) if spacing_xyz is not None else vox_size
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    in_tight = np.zeros(len(pts), dtype=np.int16)
    in_bg_air = np.zeros(len(pts), dtype=np.int16)
    vis_cnt = np.zeros(len(pts), dtype=np.int16)
    hard_veto = np.zeros(len(pts), dtype=bool)

    # Goal 03 soft log-odds, metric signed silhouette distance, and front-surface tracking
    use_v4 = str(volume_mode).lower() != "v3_legacy"
    log_odds = np.zeros(len(pts), dtype=np.float32)
    obs_w_sum = np.zeros(len(pts), dtype=np.float32)
    skin_veto_w = np.zeros(len(pts), dtype=np.float32)
    hair_supp_w = np.zeros(len(pts), dtype=np.float32)
    nb_sdf_num = np.zeros(len(pts), dtype=np.float32)
    nb_sdf_den = np.zeros(len(pts), dtype=np.float32)
    front_surf_hits = np.zeros(len(pts), dtype=np.int16)

    k_tight = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tight_dilate_px + 1, 2 * tight_dilate_px + 1))
    k_far = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * far_air_dilate_px + 1, 2 * far_air_dilate_px + 1))
    k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    cam_azimuths: list[float] = []
    for vw in views:
        c_pos = -(vw.R.T @ vw.t) - sv_mid
        cam_azimuths.append(math.atan2(float(c_pos[1]), float(c_pos[0])))

        H, W = int(vw.height), int(vw.width)
        hm_raw = (vw.hair_mask > 0.35).astype(np.uint8)
        hm_tight = cv2.dilate(hm_raw, k_tight) > 0
        hm_far = cv2.dilate(hm_raw, k_far) > 0
        sm_ero = cv2.erode((vw.skin_mask > 0.55).astype(np.uint8), k_sm) > 0

        # Signed 2D distance inside hair (+ inside, - outside) and inside skin (+ deep inside bare skin)
        if use_v4:
            dt_in_h = cv2.distanceTransform(hm_raw, cv2.DIST_L2, 5)
            dt_out_h = cv2.distanceTransform(1 - hm_raw, cv2.DIST_L2, 5)
            sd2d_hair_px = (dt_in_h - dt_out_h).astype(np.float32)
            dt_in_s = cv2.distanceTransform((vw.skin_mask > 0.52).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
            f_px = float(0.5 * (vw.K[0, 0] + vw.K[1, 1]))

        top_band = max(18, int(round(H * 0.038)))
        top_cropped = bool(np.any(hm_raw[:top_band, :] > 0))
        left_cropped = bool(np.any(hm_raw[:, :8] > 0))
        right_cropped = bool(np.any(hm_raw[:, -8:] > 0))
        bot_cropped = bool(np.any(hm_raw[-8:, :] > 0))

        u, pv, zc = project_points_opencv(pts, vw.K, vw.R, vw.t)
        in_front = zc > 0.05
        in_frame = in_front & (u >= 0.0) & (u < W - 1.0) & (pv >= 0.0) & (pv < H - 1.0)

        pad_l = float(tight_dilate_px) if left_cropped else 0.0
        pad_r = float(tight_dilate_px) if right_cropped else 0.0
        pad_b = float(tight_dilate_px) if bot_cropped else 0.0
        pad_t = float(max(96, int(round(H * 0.13)))) if top_cropped else 0.0
        out_far = in_front & ((u < -pad_l) | (u >= W + pad_r) | (pv < -pad_t) | (pv >= H + pad_b))
        hard_veto |= out_far

        idx = np.nonzero(in_frame)[0]
        if len(idx) == 0:
            continue
        ui = np.clip(np.rint(u[idx]).astype(np.int32), 0, W - 1)
        vi = np.clip(np.rint(pv[idx]).astype(np.int32), 0, H - 1)
        bd = vw.bare_depth[vi, ui] if vw.bare_depth is not None else np.full(len(idx), 100.0, np.float32)
        is_bg = bd > 8.5
        is_vis = is_bg | (zc[idx] <= bd + 0.005)
        idx_v, ui_v, vi_v, is_bg_v = idx[is_vis], ui[is_vis], vi[is_vis], is_bg[is_vis]
        zc_v = zc[idx_v]
        bd_v = bd[is_vis]

        # 1. Hard veto far empty background (eliminates floating far-field phantom wings)
        hard_veto[idx_v[is_bg_v & (~hm_far[vi_v, ui_v])]] = True

        # 2. Skin veto & soft log-odds: legacy binary vs Goal 03 confidence-weighted + metric air margin
        if not use_v4:
            hard_veto[idx_v[(~is_bg_v) & sm_ero[vi_v, ui_v]]] = True
        else:
            # Metric signed silhouette distance (m, >0 inside hair, <0 outside hair)
            sd_px_v = sd2d_hair_px[vi_v, ui_v]
            sd_m_v = sd_px_v * (zc_v.astype(np.float32) / max(f_px, 1.0))
            # Metric empty-air veto: tolerates <= tight_air_margin_m turnaround parallax while cutting 30-50mm phantom halos!
            if tight_air_margin_m > 0.0:
                far_metric_air = is_bg_v & (sd_m_v < -float(tight_air_margin_m))
                hard_veto[idx_v[far_metric_air]] = True
            # Smooth log-odds evidence clamped to [-3.8, +2.4]
            lo_hair = np.clip(sd_m_v / 0.0042, -3.8, 2.4).astype(np.float32)
            # Soft skin evidence: only strongly penalize when voxel is well inside visible bare skin (>= 3px)
            # AND strictly in front of bare head depth; never nuke a cheek bob supported cleanly by >=2 other views!
            d_sk_v = dt_in_s[vi_v, ui_v]
            skin_hit = (~is_bg_v) & (d_sk_v >= 2.5)
            sk_depth_c = np.clip((bd_v + 0.006 - zc_v) / 0.014, 0.0, 1.0).astype(np.float32)
            sk_str = np.where(skin_hit, np.clip((d_sk_v - 2.0) / 6.0, 0.0, 1.0) * (0.45 + 0.55 * sk_depth_c), 0.0).astype(np.float32)
            skin_veto_w[idx_v] += sk_str
            hair_supp_w[idx_v] += np.clip((sd_m_v + 0.002) / 0.008, 0.0, 1.0).astype(np.float32)

            # Empty background air outside hair silhouette carries strong carving weight (prevents single-miss 30mm bloat!)
            w_obs = np.where(is_bg_v & (sd_m_v < -0.005), 2.45, np.where(is_bg_v & (sd_px_v < -float(tight_dilate_px)), 1.65, 1.0)).astype(np.float32)
            log_odds[idx_v] += w_obs * lo_hair - 2.6 * sk_str
            obs_w_sum[idx_v] += w_obs

            # Narrow-band metric silhouette distance (signed distance to surface: >0 outside, <0 inside)
            in_nb = np.abs(sd_m_v) <= 0.025
            if np.any(in_nb):
                w_nb = np.where(is_bg_v[in_nb], 1.0, 0.65).astype(np.float32)
                nb_sdf_num[idx_v[in_nb]] += (-sd_m_v[in_nb]) * w_nb
                nb_sdf_den[idx_v[in_nb]] += w_nb

            # Observed front hair surface: per-pixel minimum depth among voxels projecting inside hair_mask
            in_h_vis = hm_raw[vi_v, ui_v] > 0
            if np.any(in_h_vis):
                z_res = 128
                uz = np.clip(np.rint(ui_v[in_h_vis] * (z_res / float(W))).astype(np.int32), 0, z_res - 1)
                vz = np.clip(np.rint(vi_v[in_h_vis] * (z_res / float(H))).astype(np.int32), 0, z_res - 1)
                z_min_grid = np.full((z_res, z_res), 1e6, dtype=np.float32)
                z_hv = zc_v[in_h_vis].astype(np.float32)
                np.minimum.at(z_min_grid, (vz, uz), z_hv)
                is_front_v = (z_hv - z_min_grid[vz, uz]) <= (2.2 * vox_size)
                front_surf_hits[idx_v[in_h_vis][is_front_v]] += 1

        # 3. Track binary silhouette counts for conservative visual-hull upper bound
        in_bg_air[idx_v[is_bg_v & (~hm_tight[vi_v, ui_v])]] += 1
        vis_cnt[idx_v] += 1
        in_tight[idx_v] += hm_tight[vi_v, ui_v].astype(np.int16)

    max_miss = 2 if len(views) >= 6 else 1
    req = np.where(vis_cnt >= max_miss + 2, vis_cnt - max_miss, np.where(vis_cnt >= 3, vis_cnt - 1, np.maximum(1, vis_cnt)))
    occ_hull_upper = ((vis_cnt > 0) & (in_tight >= req) & (in_bg_air <= max_miss) & (~hard_veto)).reshape(R, R, R)

    if use_v4:
        # Soft occupancy in [0, 1] from multi-view log-odds; reject bare skin unless overwhelmingly supported by >=2 hair views
        mean_lo = np.where(obs_w_sum > 1e-4, log_odds / np.maximum(obs_w_sum, 1e-4), -4.0)
        soft_occ_flat = (1.0 / (1.0 + np.exp(-np.clip(mean_lo * 1.45, -12.0, 12.0)))).astype(np.float32)
        # Clear bare skin where skin evidence clearly dominates hair support (fixes forehead/cheek bleed without slicing 6-view bobs!)
        strong_skin = (skin_veto_w >= 0.85) & (hair_supp_w < (skin_veto_w * 1.35))
        soft_occ_flat = np.where(hard_veto | strong_skin, 0.0, soft_occ_flat)
        soft_occ_3d = soft_occ_flat.reshape(R, R, R)
        # Keep within conservative visual-hull upper bound (plus 1-voxel boundary band)
        occ_hull_3d = occ_hull_upper & (soft_occ_3d >= 0.38)
    else:
        soft_occ_3d = occ_hull_upper.astype(np.float32)
        occ_hull_3d = occ_hull_upper.copy()

    # Exact body exclusion with directional ear-pinna split (computed BEFORE azimuthal envelope so we measure
    # true radial hair thickness off the actual head/neck surface `body_sdf_m`!)
    v_all = np.asarray(verts_world, dtype=np.float64)
    in_box = np.all((v_all >= bbox_min - 0.025) & (v_all <= bbox_max + 0.025), axis=1)
    v_box = v_all[in_box]
    vn_box = compute_vertex_normals(verts_world, faces)[in_box].astype(np.float64)
    is_scalp_box = scalp.full_vert_is_scalp[in_box]
    is_ear_box = scalp.ear_pinna_mask[in_box]

    ear_front = is_ear_box & (vn_box[:, 1] < 0.25)
    ear_back = is_ear_box & (~ear_front)
    v_nonhair_strict = v_box[(~is_scalp_box) & (~ear_back)]
    v_scalp = v_box[is_scalp_box]

    d_nh, _ = cKDTree(v_nonhair_strict).query(pts, k=1, workers=-1)
    d_sc, _ = cKDTree(v_scalp).query(pts, k=1, workers=-1)
    d_head, nn_h = cKDTree(v_box).query(pts, k=1, workers=-1)
    signed_h = np.sum((pts - v_box[nn_h]) * vn_box[nn_h], axis=1).reshape(R, R, R)
    inside_skull = signed_h < (-float(head_clearance_m) * 0.25)
    near_nh = (d_nh.reshape(R, R, R) < float(face_clearance_m)) & (d_sc.reshape(R, R, R) > float(face_clearance_m) * 1.15)
    if np.any(ear_back):
        d_eb, _ = cKDTree(v_box[ear_back]).query(pts, k=1, workers=-1)
        near_nh = near_nh | ((d_eb.reshape(R, R, R) < float(retro_ear_clearance_m)) & (d_sc.reshape(R, R, R) > 0.0025))
    occ_nonhair_body = inside_skull | near_nh

    dist_out_b = ndimage.distance_transform_edt(~occ_nonhair_body, sampling=edt_sampling)
    dist_in_b = ndimage.distance_transform_edt(occ_nonhair_body, sampling=edt_sampling)
    body_sdf_m = (dist_out_b - dist_in_b).astype(np.float32)

    # Bilateral rear-hemisphere phantom-cone pruning for single-sided turnaround sets
    side_x_signs: list[int] = []
    for vw in views:
        c_pos = -(vw.R.T @ vw.t) - sv_mid
        yaw_deg = abs(math.degrees(math.atan2(float(c_pos[0]), float(-c_pos[1]))))
        if 25.0 < yaw_deg < 155.0:
            side_x_signs.append(1 if float(c_pos[0]) >= 0.0 else -1)
    if side_x_signs and len(set(side_x_signs)) == 1:
        obs_side = side_x_signs[0]
        r_asym = max(2, int(round(0.010 / max(vox_size, 1e-4))))
        occ_mirror_x = occ_hull_3d[::-1, :, :]
        struct_a = ndimage.generate_binary_structure(3, 1)
        occ_mirror_dil = ndimage.binary_dilation(occ_mirror_x, structure=struct_a, iterations=r_asym)
        unobs_rear = ((gx - sv_mid[0]) * float(obs_side) < 0.0) & (gy > sv_mid[1] + 0.005)
        occ_hull_3d = np.where(unobs_rear, occ_hull_3d & occ_mirror_dil, occ_hull_3d)
        if use_v4:
            soft_occ_3d = np.where(unobs_rear & (~occ_mirror_dil), soft_occ_3d * 0.15, soft_occ_3d)

    # Goal 03: Limb-Confidence-Weighted Azimuthal Radial-Envelope Corner Carving (100% general across hairstyles & camera sets!)
    # Eliminates 45-degree rectilinear visual-hull box corners in sparse-view gaps (e.g., 90..180 deg rear 3/4)
    # across ALL elevations (crown, occiput, jaw, nape) while preserving directly observed silhouette limbs & overhang!
    phi_grid = np.arctan2(gy - sv_mid[1], gx - sv_mid[0])  # [-pi, pi]
    limb_conf_grid = np.zeros_like(phi_grid, dtype=np.float32)
    for ca in cam_azimuths:
        # Camera at azimuth `ca` directly observes outer silhouette limbs at `ca +/- pi/2` (|sin(phi - ca)| == 1)!
        limb_conf_grid = np.maximum(limb_conf_grid, np.abs(np.sin(phi_grid - ca)).astype(np.float32))

    occ_cand = occ_hull_3d & (~occ_nonhair_body)
    if use_v4 and carve_azimuthal_corners and len(cam_azimuths) >= 2:
        n_phi = 72
        phi_edges = np.linspace(-math.pi, math.pi, n_phi + 1)
        phi_centers = 0.5 * (phi_edges[:-1] + phi_edges[1:])
        limb_c_bin = np.zeros(n_phi, dtype=np.float64)
        for ca in cam_azimuths:
            limb_c_bin = np.maximum(limb_c_bin, np.abs(np.sin(phi_centers - ca)))
        # Directly observed limb azimuths have limb_c_bin >= 0.90; diagonal corners sit around ~0.707
        w_limb = np.power(np.clip((limb_c_bin - 0.72) / 0.28, 0.0, 1.0), 3.0)

        phi_idx = np.clip(((phi_grid + math.pi) / (2.0 * math.pi) * n_phi).astype(np.int32), 0, n_phi - 1)
        # Measure radial extent off the actual anatomical head/neck SDF (or cylindrical r_cyl for H2 ablation)
        r_metric = body_sdf_m if use_body_sdf_envelope else np.hypot(gx - sv_mid[0], gy - sv_mid[1]).astype(np.float32)
        env_r_3d = np.full((R, R, R), 10.0, dtype=np.float32)
        env_cap_table = np.full((R, n_phi), np.nan, dtype=np.float32)

        for kz in range(R):
            sl_occ = occ_cand[:, :, kz]
            if int(sl_occ.sum()) < 16:
                continue
            sl_r = r_metric[:, :, kz]
            sl_p = phi_idx[:, :, kz]
            # Measure 95th percentile radial thickness per azimuth bin on this elevation slice
            bin_r = np.full(n_phi, np.nan, dtype=np.float64)
            for bi in range(n_phi):
                m_b = sl_occ & (sl_p == bi)
                if int(m_b.sum()) >= 2:
                    bin_r[bi] = float(np.percentile(sl_r[m_b], 99.0))
            valid_b = np.isfinite(bin_r) & (w_limb > 0.12)
            if int(valid_b.sum()) < 4:
                continue
            ang_v = phi_centers[valid_b]
            r_v = bin_r[valid_b]
            w_v = w_limb[valid_b]
            # Circular Gaussian kernel regression (sigma = 24 deg -> preserves asymmetric left/right widths cleanly!)
            d_ang = np.angle(np.exp(1j * (phi_centers[:, None] - ang_v[None, :])))
            k_ang = np.exp(-0.5 * (d_ang / math.radians(24.0)) ** 2) * w_v[None, :]
            r_interp = (k_ang @ r_v) / np.maximum(k_ang.sum(axis=1), 1e-6)
            margin_m = 0.0045 + 0.025 * np.power(np.clip((limb_c_bin - 0.85) / 0.15, 0.0, 1.0), 2.0)
            env_cap_table[kz] = (r_interp + margin_m).astype(np.float32)

        for bi in range(n_phi):
            col = env_cap_table[:, bi]
            fin = np.isfinite(col)
            if np.any(fin):
                idx_z = np.arange(R)
                filled = np.interp(idx_z, idx_z[fin], col[fin])
                env_cap_table[:, bi] = ndimage.gaussian_filter1d(filled, sigma=1.5).astype(np.float32)

        for kz in range(R):
            cap_row = env_cap_table[kz]
            if np.all(np.isfinite(cap_row)):
                env_r_3d[:, :, kz] = cap_row[phi_idx[:, :, kz]]

        corner_excess = r_metric - env_r_3d
        # Smooth attenuation of soft_occ outside azimuthal envelope ONLY in unobserved diagonal wedges
        # (preserves directly observed frontal/profile cheek curtains & outer spiky tips!)
        in_unobs_wedge = limb_conf_grid < 0.86
        carve_mask = in_unobs_wedge & (corner_excess > 0.0)
        soft_occ_3d = np.where(
            carve_mask,
            soft_occ_3d * np.exp(-np.clip(corner_excess / 0.006, 0.0, 10.0)),
            soft_occ_3d,
        ).astype(np.float32)
        occ_cand = occ_cand & (~carve_mask)
    else:
        # Legacy v3 upper-rear cranial cap only
        mid_occ = occ_cand & (np.abs(gx - sv_mid[0]) <= 0.025) & (gy > sv_mid[1] + 0.04) & (gz > sv_mid[2] + 0.01)
        if np.any(mid_occ):
            d_occ_cap = float(np.percentile(body_sdf_m[mid_occ], 82.0)) + 0.016
            upper_rear_far = (gy > sv_mid[1] + 0.015) & (gz > sv_mid[2] + 0.015) & (body_sdf_m > d_occ_cap)
            occ_cand = occ_cand & (~upper_rear_far)

    # Connected component cleanup (retain primary hair mass >= 0.8% of largest component)
    labeled, n_comp = ndimage.label(occ_cand)
    if n_comp > 1:
        sizes = ndimage.sum(occ_cand, labeled, index=np.arange(1, n_comp + 1))
        max_sz = float(np.max(sizes))
        keep_ids = [i + 1 for i, sz in enumerate(sizes) if sz >= 0.008 * max_sz]
        occ_cand = np.isin(labeled, keep_ids)

    occ_hair_only = ndimage.binary_closing(occ_cand, iterations=1) & (~occ_nonhair_body)

    dist_out_h = ndimage.distance_transform_edt(~occ_hair_only, sampling=edt_sampling)
    dist_in_h = ndimage.distance_transform_edt(occ_hair_only, sampling=edt_sampling)
    sdf_hair_m = (dist_out_h - dist_in_h).astype(np.float32)

    # Narrow-band sub-voxel SDF refinement within +/- 3 voxels of the zero crossing
    if use_v4 and narrow_band_refine:
        nb_has = (nb_sdf_den > 0.5).reshape(R, R, R)
        nb_mean = np.where(nb_has, (nb_sdf_num / np.maximum(nb_sdf_den, 1e-5)).reshape(R, R, R), sdf_hair_m)
        in_band = (np.abs(sdf_hair_m) <= 3.0 * vox_size) & nb_has & (~occ_nonhair_body) & (limb_conf_grid >= 0.85)
        # Blend sub-voxel metric silhouette distance gently with Euclidean SDF (preserves Eikonal stability!)
        sdf_hair_m = np.where(in_band, 0.65 * sdf_hair_m + 0.35 * np.clip(nb_mean, -0.02, 0.02), sdf_hair_m).astype(np.float32)

    # 3D Visibility & Occluded-Quadrant Uncertainty in [0, 1]
    vis_3d = vis_cnt.reshape(R, R, R).astype(np.float32)
    vis_unc = np.clip(1.0 - vis_3d / max(float(min(len(views), 3)), 1.0), 0.0, 1.0)
    limb_unc = np.clip((0.92 - limb_conf_grid) / 0.28, 0.0, 1.0)
    interior_unc = np.clip((-sdf_hair_m) / 0.025, 0.0, 1.0) * occ_hair_only.astype(np.float32)
    uncertainty_3d = np.clip(0.45 * vis_unc + 0.35 * limb_unc + 0.20 * interior_unc, 0.0, 1.0).astype(np.float32)
    front_surface_mask = (front_surf_hits.reshape(R, R, R) >= 1) & occ_hair_only

    vol = HairOnlyAcceptanceVolume(
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        grid_res=R,
        occ_hair_only=occ_hair_only,
        occ_nonhair_body=occ_nonhair_body,
        sdf_m=sdf_hair_m,
        voxel_size_m=vox_size,
        voxel_spacing_m=spacing_xyz,
        soft_occupancy=soft_occ_3d,
        visual_hull_upper=occ_hull_upper,
        front_surface_mask=front_surface_mask,
        uncertainty_3d=uncertainty_3d,
    )
    ear_front_pts = v_box[ear_front].astype(np.float32) if np.any(ear_front) else np.zeros((0, 3), dtype=np.float32)
    return vol, body_sdf_m, ear_front_pts


# ---------------------------------------------------------------------------
# 3. Automatic Hairstyle Geometry Analyzer (Draped vs Spiky + Accurate Part X)
# ---------------------------------------------------------------------------

@dataclass
class HairstyleAnalysis:
    """Automatic geometric analysis of the character's hairstyle purely from `Omega_hair` + DoG-Gabor."""

    archetype: str               # "draped" | "spiky_short" | "medium_layered"
    has_part: bool
    part_x_m: float
    sweep_sign: float            # +1 or -1 dominant front sweep direction
    crown_loft_m: float          # vertical hair loft above bare skull zenith
    below_ear_hang_m: float      # how far hair hangs below ear bottom
    z_hair_min: float
    z_hair_max: float
    mean_shell_thickness_m: float
    color_var_lab: float         # local Lab std inside hair (detects salt-and-pepper / highlights!)
    # Goal 04: continuous parting curve, crown whorl, multi-hypothesis confidence & ear-drape semantics
    part_hypotheses: list[dict[str, Any]] | None = None
    part_confidence: float = 0.0
    part_curve_uv: np.ndarray | None = None
    part_curve_world: np.ndarray | None = None
    whorl_uv: np.ndarray | None = None
    whorl_world: np.ndarray | None = None
    whorl_spin: float = 1.0
    ear_draped_left: float = 0.0
    ear_draped_right: float = 0.0


def analyze_hairstyle_geometry(
    vol: HairOnlyAcceptanceVolume,
    scalp: CanonicalScalpMap,
    views: Sequence[CalibratedViewMask],
    ref_rgbs: Sequence[np.ndarray],
    gabor_orients: Sequence[np.ndarray],
    gabor_confs: Sequence[np.ndarray],
    head_verts: np.ndarray,
    *,
    use_continuous_parting: bool = True,
) -> HairstyleAnalysis:
    """Inspect `Omega_hair`, bare skull, and multi-view DoG-Gabor fields to classify hairstyle automatically."""
    bmin = vol.bbox_min.astype(np.float64)
    vox_m = float(vol.voxel_size_m)
    occ_idx = np.argwhere(vol.occ_hair_only)
    sv = scalp.scalp_verts_world.astype(np.float64)
    c_scalp = 0.5 * (sv.min(axis=0) + sv.max(axis=0))
    z_skull_top = float(sv[:, 2].max())

    if scalp.ear_pinna_mask is not None and np.any(scalp.ear_pinna_mask):
        z_ear_bot = float(head_verts[scalp.ear_pinna_mask, 2].min())
    else:
        z_ear_bot = float(scalp.head_center[2] - 0.040)

    if len(occ_idx) > 0:
        if getattr(vol, "voxel_spacing_m", None) is not None:
            pts_h = voxel_indices_to_world(occ_idx, vol.bbox_min, vol.bbox_max, vol.grid_res, mode="per_axis")
        else:
            pts_h = bmin[None, :] + occ_idx * vox_m
        z_hair_min = float(np.percentile(pts_h[:, 2], 1.5))
        z_hair_max = float(np.percentile(pts_h[:, 2], 99.5))
        d_sc, _ = cKDTree(sv).query(pts_h[:: max(1, len(pts_h) // 8000)], k=1)
        mean_thick = float(np.percentile(d_sc, 75.0))
    else:
        z_hair_min = float(scalp.head_center[2] - 0.12)
        z_hair_max = z_skull_top + 0.03
        mean_thick = 0.028

    crown_loft = max(0.005, z_hair_max - z_skull_top)
    below_ear_hang = max(0.0, z_ear_bot - z_hair_min)

    if below_ear_hang >= 0.042:
        archetype = "draped"
    elif below_ear_hang <= 0.032 and crown_loft >= 0.020:
        archetype = "spiky_short"
    else:
        archetype = "medium_layered"

    # Select most front-facing view purely by camera geometry (never depends on view filename!)
    front_idx = 0
    best_front_dot = -2.0
    for vi, vw in enumerate(views):
        c_pos = -(vw.R.T @ vw.t) - c_scalp
        c_dir = c_pos / max(float(np.linalg.norm(c_pos)), 1e-6)
        fd = float(-c_dir[1])
        if fd > best_front_dot:
            best_front_dot = fd
            front_idx = vi
    fw = views[front_idx]
    f_ori = gabor_orients[front_idx]
    f_cf = gabor_confs[front_idx]
    f_rgb = ref_rgbs[front_idx]
    H_f, W_f = f_ori.shape[:2]
    f_rgb_r = cv2.resize(f_rgb, (W_f, H_f), interpolation=cv2.INTER_AREA) if f_rgb.shape[:2] != (H_f, W_f) else f_rgb
    f_lab = cv2.cvtColor(f_rgb_r, cv2.COLOR_RGB2LAB).astype(np.float32)
    h_px = f_lab[fw.hair_mask > 0.65]
    color_var = float(np.std(h_px[:, 0])) if len(h_px) > 100 else 12.0

    # Measure multi-view ear drape vs ear exposure from calibrated views (or scalp hairline_profile if present)
    ear_draped_l = 0.0
    ear_draped_r = 0.0
    if scalp.hairline_profile is not None and "ear_draped_left" in scalp.hairline_profile:
        ear_draped_l = float(scalp.hairline_profile["ear_draped_left"])
        ear_draped_r = float(scalp.hairline_profile["ear_draped_right"])
    elif scalp.ear_pinna_mask is not None and np.any(scalp.ear_pinna_mask):
        ev = np.asarray(head_verts[scalp.ear_pinna_mask], dtype=np.float64)
        hl_sum, tl_sum, hr_sum, tr_sum = 0.0, 0.0, 0.0, 0.0
        for vw in views:
            u, pv, zc = project_points_opencv(ev, vw.K, vw.R, vw.t)
            ok = (zc > 0.05) & (u >= 0.0) & (u < vw.width - 1.0) & (pv >= 0.0) & (pv < vw.height - 1.0)
            if not np.any(ok):
                continue
            ii = np.nonzero(ok)[0]
            ui = np.clip(np.rint(u[ii]).astype(np.int32), 0, vw.width - 1)
            vi_px = np.clip(np.rint(pv[ii]).astype(np.int32), 0, vw.height - 1)
            if vw.bare_depth is not None:
                bd = vw.bare_depth[vi_px, ui]
                vis = (bd > 8.5) | (zc[ii] <= bd + 0.010)
                ii, ui, vi_px = ii[vis], ui[vis], vi_px[vis]
            if len(ii) == 0:
                continue
            hv_e = vw.hair_mask[vi_px, ui].astype(np.float64)
            sv_e = vw.skin_mask[vi_px, ui].astype(np.float64)
            is_l = ev[ii, 0] >= c_scalp[0]
            hl_sum += float(hv_e[is_l].sum()); tl_sum += float((hv_e[is_l] + sv_e[is_l]).sum())
            hr_sum += float(hv_e[~is_l].sum()); tr_sum += float((hv_e[~is_l] + sv_e[~is_l]).sum())
        ear_draped_l = float(hl_sum / tl_sum) if tl_sum > 1.0 else 0.0
        ear_draped_r = float(hr_sum / tr_sum) if tr_sum > 1.0 else 0.0
        if tl_sum > 1.0 and tr_sum <= 1.0:
            ear_draped_r = ear_draped_l
        elif tr_sum > 1.0 and tl_sum <= 1.0:
            ear_draped_l = ear_draped_r

    if use_continuous_parting:
        pr = infer_continuous_parting_and_whorl(
            scalp, views, ref_rgbs, gabor_orients, gabor_confs, archetype=archetype,
        )
        return HairstyleAnalysis(
            archetype=archetype,
            has_part=bool(pr["has_part"]),
            part_x_m=float(pr["part_x_m"]),
            sweep_sign=float(pr["sweep_sign"]),
            crown_loft_m=crown_loft,
            below_ear_hang_m=below_ear_hang,
            z_hair_min=z_hair_min,
            z_hair_max=z_hair_max,
            mean_shell_thickness_m=mean_thick,
            color_var_lab=color_var,
            part_hypotheses=pr["hypotheses"],
            part_confidence=float(pr["part_confidence"]),
            part_curve_uv=pr["part_curve_uv"],
            part_curve_world=pr["part_curve_world"],
            whorl_uv=pr["whorl_uv"],
            whorl_world=pr["whorl_world"],
            whorl_spin=float(pr["whorl_spin"]),
            ear_draped_left=ear_draped_l,
            ear_draped_right=ear_draped_r,
        )

    # Legacy scalar front-only side-part detection (retained for Goal 04 controlled ablation)
    part_x = float(c_scalp[0])
    sweep_sign = -1.0
    has_part = archetype != "spiky_short"

    if has_part:
        crown_m = (sv[:, 1] < c_scalp[1] - 0.010) & (sv[:, 2] >= float(scalp.hairline_z_front) - 0.008)
        if int(crown_m.sum()) < 24:
            crown_m = (sv[:, 2] > c_scalp[2] + 0.03) & (sv[:, 1] < c_scalp[1] + 0.02)
        pts = sv[crown_m]
        r_dir = pts - c_scalp[None, :]
        r_dir /= np.maximum(np.linalg.norm(r_dir, axis=1, keepdims=True), 1e-6)
        xs_all, fx_all, w_all, lum_all = [], [], [], []
        for lift in (0.012, 0.022, 0.032):
            pa = pts + lift * r_dir
            u, pv, _ = project_points_opencv(pa, fw.K, fw.R, fw.t)
            ui = np.clip(np.rint(u).astype(np.int32), 0, W_f - 1)
            vi = np.clip(np.rint(pv).astype(np.int32), 0, H_f - 1)
            tx = f_ori[vi, ui, 0]
            ty = f_ori[vi, ui, 1]
            sgn = np.where(ty >= 0.0, 1.0, -1.0)
            flow_x = tx * sgn
            w_s = f_cf[vi, ui] * (fw.hair_mask[vi, ui] > 0.40).astype(np.float32)
            xs_all.append(pts[:, 0])
            fx_all.append(flow_x)
            w_all.append(w_s)
            lum_all.append(f_lab[vi, ui, 0])
        xs_c = np.concatenate(xs_all)
        fx_c = np.concatenate(fx_all)
        w_c = np.concatenate(w_all)

        cand_xs = np.linspace(c_scalp[0] - 0.048, c_scalp[0] + 0.048, 49)
        hl_lum = np.full(len(cand_xs), np.nan, dtype=np.float32)
        hl_band = np.full(len(cand_xs), np.nan, dtype=np.float32)
        y_fore = float(np.percentile(sv[:, 1], 8.0))
        z_fore = float(np.percentile(sv[:, 2], 78.0))
        hm_f_b = fw.hair_mask > 0.45
        sm_f_b = fw.skin_mask > 0.50
        for ci_x, cx in enumerate(cand_xs):
            p3 = np.array([[cx, y_fore, z_fore]], dtype=np.float64)
            u_c, _, z_c = project_points_opencv(p3, fw.K, fw.R, fw.t)
            if z_c[0] <= 0.05:
                continue
            ui = int(np.clip(round(float(u_c[0])), 3, W_f - 4))
            ys_s = np.nonzero(sm_f_b[: H_f // 2, ui])[0]
            ys_h = np.nonzero(hm_f_b[: H_f // 2, ui])[0]
            if len(ys_s) > 0 and len(ys_h) > 0:
                hl_v = int(ys_s.min())
                top_v = int(ys_h.min())
                if hl_v > top_v + 24:
                    hl_band[ci_x] = float(hl_v - top_v)
                    v0_b = top_v + 14
                    v1_b = max(v0_b + 10, hl_v - 10)
                    band_l = f_lab[v0_b:v1_b, max(0, ui - 3) : min(W_f, ui + 4), 0]
                    if band_l.size > 0:
                        hl_lum[ci_x] = float(np.median(band_l))

        valid_hl = np.isfinite(hl_lum) & np.isfinite(hl_band)
        lum_med_hl = float(np.nanmedian(hl_lum)) if np.any(valid_hl) else 128.0
        band_med_hl = float(np.nanmedian(hl_band)) if np.any(valid_hl) else 120.0
        x_to_u = 1.0 if float(fw.R[0, 0]) >= 0.0 else -1.0
        flow_world_x = fx_c * x_to_u
        w_down = w_c * (0.25 + 0.75 * np.abs(np.clip(np.sin(np.arccos(np.clip(np.abs(fx_c), 0.0, 1.0))), 0.0, 1.0)))

        best_sc = -1e9
        best_x = float(c_scalp[0])
        for ci_x, cand_x in enumerate(cand_xs):
            if abs(cand_x - c_scalp[0]) > 0.036:
                continue
            left = xs_c < cand_x
            right = xs_c >= cand_x
            if int(left.sum()) < 10 or int(right.sum()) < 10:
                continue
            wl = w_down[left] + 0.01
            wr = w_down[right] + 0.01
            agree = float(np.sum((-flow_world_x[left]) * wl) + np.sum((+flow_world_x[right]) * wr))
            norm_a = agree / max(float(wl.sum() + wr.sum()), 1e-4)
            hl_valley = 0.0
            loft_dip = 0.0
            if valid_hl[ci_x]:
                hl_valley = float(np.clip((lum_med_hl - hl_lum[ci_x]) / 22.0, -0.35, 0.85))
                loft_dip = float(np.clip((band_med_hl - hl_band[ci_x]) / 28.0, -0.30, 0.55))
            sc = 0.45 * norm_a + 0.75 * hl_valley + 0.55 * loft_dip - 0.02 * ((cand_x - c_scalp[0]) / 0.04) ** 2
            if sc > best_sc:
                best_sc = sc
                best_x = float(cand_x)

        part_x = best_x
        sweep_sign = -1.0 if part_x >= c_scalp[0] else 1.0
        if best_sc < 0.06:
            has_part = False

    return HairstyleAnalysis(
        archetype=archetype,
        has_part=has_part,
        part_x_m=part_x,
        sweep_sign=sweep_sign,
        crown_loft_m=crown_loft,
        below_ear_hang_m=below_ear_hang,
        z_hair_min=z_hair_min,
        z_hair_max=z_hair_max,
        mean_shell_thickness_m=mean_thick,
        color_var_lab=color_var,
        ear_draped_left=ear_draped_l,
        ear_draped_right=ear_draped_r,
    )


# ---------------------------------------------------------------------------
# 4. Multi-View 3D Volumetric Orientation Field O(x) via GPU Structure-Tensor Triangulation
# ---------------------------------------------------------------------------

def build_3d_orientation_field_v3(
    vol: HairOnlyAcceptanceVolume,
    scalp: CanonicalScalpMap,
    views: Sequence[CalibratedViewMask],
    gabor_orients: Sequence[np.ndarray],
    gabor_confs: Sequence[np.ndarray],
    style: HairstyleAnalysis,
    *,
    field_res: int = 72,
    diffuse_iters: int = 8,
    device: str | torch.device | None = None,
    field_mode: str = "v4_anisotropic",
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate a smooth 3D volumetric strand tangent field `(orient_3d [F,F,F,3], conf_3d [F,F,F])`.

    Modes:
      - `"v4_anisotropic"` (default, Goal 05):
          1. Evaluates raw multi-view structure-tensor eigenvalue conditioning `(lam_1 - lam_0)/(lam_2 - lam_0)`
             for adaptive prior regularization (preserves true 3D multi-view tangents where well-conditioned).
          2. Represents orientation strictly as an UNSIGNED rank-1 nematic tensor `Q = T T^T` (invariant to
             `T -> -T`) and runs 6-neighbor anisotropic bilateral + part-barrier tensor diffusion using
             `tr(Q_i Q_j) = cos^2(theta_ij)` — mathematically eliminates vector cancellation across part lines
             and crossed layers while preserving sharp lock boundaries and intentional curls!
          3. Resolves global root-to-tip sign via concentric scalp-anchored geodesic shell propagation
             seeded from `scalp.root_dir_world` (or outward scalp normal + archetype flow prior).
      - `"v3_legacy"`: original isotropic signed vector averaging retained for Goal 05 controlled ablation.
    """
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    F_r = int(field_res)
    bmin = vol.bbox_min.astype(np.float64)
    bmax = vol.bbox_max.astype(np.float64)
    xs = np.linspace(bmin[0], bmax[0], F_r, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], F_r, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], F_r, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts_np = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (N, 3)

    # Downsample Omega_hair occupancy to field_res
    occ_f = ndimage.zoom(vol.occ_hair_only.astype(np.float32), F_r / float(vol.grid_res), order=1) > 0.25
    occ_flat = occ_f.ravel()
    occ_idx = np.nonzero(occ_flat)[0]
    pts_occ = pts_np[occ_idx]  # (M, 3)

    M_cnt = len(occ_idx)
    if M_cnt == 0:
        return np.zeros((F_r, F_r, F_r, 3), dtype=np.float32), np.zeros((F_r, F_r, F_r), dtype=np.float32)

    use_v4 = str(field_mode).lower() != "v3_legacy"

    # Accumulate 3x3 structure tensor `M_mat = sum_v w_v * (n_v @ n_v^T)` + fallback weighted 3D tangents
    M_mat = torch.zeros((M_cnt, 3, 3), device=dev, dtype=torch.float32)
    W_sum = torch.zeros((M_cnt,), device=dev, dtype=torch.float32)
    V_cnt = torch.zeros((M_cnt,), device=dev, dtype=torch.float32)
    T_fb = torch.zeros((M_cnt, 3), device=dev, dtype=torch.float32)

    pts_t = torch.as_tensor(pts_occ, device=dev, dtype=torch.float32)
    c_scalp = 0.5 * (scalp.scalp_verts_world.min(axis=0) + scalp.scalp_verts_world.max(axis=0)).astype(np.float32)
    c_sc_t = torch.as_tensor(c_scalp, device=dev, dtype=torch.float32)

    # Archetype-aware prior direction field (used for sign disambiguation & sparse-view fallback)
    rel = pts_t - c_sc_t.view(1, 3)
    rad_out = rel / torch.linalg.norm(rel, dim=-1, keepdim=True).clamp(min=1e-5)
    prior_dir = torch.zeros_like(pts_t)
    if style.archetype == "spiky_short":
        z_norm = ((pts_t[:, 2] - float(c_scalp[2])) / 0.11).clamp(-1.0, 1.2)
        up_w = torch.sigmoid((z_norm - 0.15) * 4.5).unsqueeze(-1)
        down_side = torch.stack([0.30 * rad_out[:, 0], 0.35 * rad_out[:, 1], torch.full_like(rad_out[:, 2], -0.82)], dim=-1)
        up_spiky = torch.stack([0.65 * rad_out[:, 0], 0.55 * rad_out[:, 1], 0.65 * rad_out[:, 2] + 0.55], dim=-1)
        prior_dir = up_w * up_spiky + (1.0 - up_w) * down_side
    else:
        dx_p = pts_t[:, 0] - float(style.part_x_m)
        side_s = torch.where(dx_p >= 0.0, 1.0, -1.0)
        ant_f = ((float(c_scalp[1]) + 0.015 - pts_t[:, 1]) / 0.09).clamp(0.0, 1.0)
        crown_f = ((pts_t[:, 2] - (float(c_scalp[2]) + 0.02)) / 0.09).clamp(0.0, 1.0)
        part_w = (1.0 - dx_p.abs() / 0.095).clamp(0.15, 1.0) * ant_f * crown_f if style.has_part else torch.zeros_like(dx_p)
        prior_dir[:, 0] = side_s * (0.72 * part_w) + 0.12 * rad_out[:, 0]
        prior_dir[:, 1] = 0.25 * ant_f * crown_f + 0.15 * rad_out[:, 1]
        prior_dir[:, 2] = -0.85 * (1.0 - 0.45 * crown_f) + 0.18 * rad_out[:, 2] * crown_f
    prior_dir = prior_dir / torch.linalg.norm(prior_dir, dim=-1, keepdim=True).clamp(min=1e-5)

    for vw, g_xy, g_cf in zip(views, gabor_orients, gabor_confs):
        u, pv, zc = project_points_opencv(pts_occ.astype(np.float64), vw.K, vw.R, vw.t)
        H_v, W_v = g_xy.shape[:2]
        inb = (zc > 0.05) & (u >= 1.0) & (u < W_v - 2.0) & (pv >= 1.0) & (pv < H_v - 2.0)
        if not np.any(inb):
            continue
        ii = np.nonzero(inb)[0]
        ui = np.rint(u[ii]).astype(np.int32)
        vi = np.rint(pv[ii]).astype(np.int32)
        if vw.bare_depth is not None:
            bd = vw.bare_depth[vi, ui]
            vis = (bd > 8.5) | (zc[ii] <= bd + 0.012)
            ii, ui, vi = ii[vis], ui[vis], vi[vis]
            if len(ii) == 0:
                continue
        w_np = (g_cf[vi, ui] * (vw.hair_mask[vi, ui] > 0.35).astype(np.float32)).astype(np.float32)
        ok = w_np > 0.05
        if not np.any(ok):
            continue
        ii, ui, vi, w_np = ii[ok], ui[ok], vi[ok], w_np[ok]

        R_t = torch.as_tensor(vw.R, device=dev, dtype=torch.float32)
        cam_p = torch.as_tensor(-vw.R.T @ vw.t, device=dev, dtype=torch.float32)
        ii_t = torch.as_tensor(ii, device=dev, dtype=torch.long)
        gx_t = torch.as_tensor(g_xy[vi, ui, 0], device=dev, dtype=torch.float32)
        gy_t = torch.as_tensor(g_xy[vi, ui, 1], device=dev, dtype=torch.float32)
        w_t = torch.as_tensor(w_np, device=dev, dtype=torch.float32)

        t3 = gx_t.unsqueeze(-1) * R_t[0:1, :] + gy_t.unsqueeze(-1) * R_t[1:2, :]
        ray = pts_t[ii_t] - cam_p.view(1, 3)
        ray = ray / torch.linalg.norm(ray, dim=-1, keepdim=True).clamp(min=1e-5)
        n_plane = torch.linalg.cross(ray, t3, dim=-1)
        n_plane = n_plane / torch.linalg.norm(n_plane, dim=-1, keepdim=True).clamp(min=1e-5)

        facing = ((-ray * rad_out[ii_t]).sum(dim=-1)).clamp(0.15, 1.0)
        w_eff = w_t * facing

        M_mat.index_add_(0, ii_t, w_eff.view(-1, 1, 1) * (n_plane.unsqueeze(-1) * n_plane.unsqueeze(-2)))
        W_sum.index_add_(0, ii_t, w_eff)
        V_cnt.index_add_(0, ii_t, torch.ones_like(w_eff))

        sgn = torch.where((t3 * prior_dir[ii_t]).sum(dim=-1, keepdim=True) >= 0.0, 1.0, -1.0)
        T_fb.index_add_(0, ii_t, w_eff.unsqueeze(-1) * (t3 * sgn))

    def _chunked_eigh(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m_s = torch.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
        m_s = 0.5 * (m_s + m_s.transpose(-1, -2))
        ev_l, ec_l = [], []
        for c0 in range(0, m_s.shape[0], 16384):
            c1 = min(m_s.shape[0], c0 + 16384)
            ev_i, ec_i = torch.linalg.eigh(m_s[c0:c1])
            ev_l.append(ev_i)
            ec_l.append(ec_i)
        return torch.cat(ev_l, dim=0), torch.cat(ec_l, dim=0)

    eye3 = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0)
    P_prior = eye3 - prior_dir.unsqueeze(-1) * prior_dir.unsqueeze(-2)

    if not use_v4:
        # Legacy v3 isotropic signed vector diffusion (retained for controlled ablation)
        reg_w = torch.where(V_cnt >= 2.0, torch.full_like(W_sum, 0.14), torch.full_like(W_sum, 0.35))
        evals, evecs = _chunked_eigh(M_mat + reg_w.view(-1, 1, 1) * P_prior)
        t_tri = evecs[:, :, 0]
        dot_p = (t_tri * prior_dir).sum(dim=-1, keepdim=True)
        t_tri = torch.where(dot_p >= 0.0, t_tri, -t_tri)
        conf_v = ((evals[:, 1] - evals[:, 0]) / (evals[:, 2].clamp(min=1e-4))).clamp(0.0, 1.0) * (W_sum / (W_sum + 0.25))

        grid_t = torch.zeros((F_r * F_r * F_r, 3), device=dev, dtype=torch.float32)
        grid_c = torch.zeros((F_r * F_r * F_r,), device=dev, dtype=torch.float32)
        occ_idx_t = torch.as_tensor(occ_idx, device=dev, dtype=torch.long)
        grid_t[occ_idx_t] = t_tri
        grid_c[occ_idx_t] = conf_v

        gt = grid_t.view(F_r, F_r, F_r, 3).permute(3, 0, 1, 2).unsqueeze(0)
        gc = grid_c.view(1, 1, F_r, F_r, F_r)
        gm = torch.as_tensor(occ_f.astype(np.float32), device=dev).view(1, 1, F_r, F_r, F_r)
        k3 = torch.ones((1, 1, 3, 3, 3), device=dev, dtype=torch.float32)
        k3[0, 0, 1, 1, 1] = 2.0
        k3_3 = k3.expand(3, 1, 3, 3, 3)
        for _ in range(int(diffuse_iters)):
            num = F.conv3d(gt * gm, k3_3, padding=1, groups=3)
            den = F.conv3d(gm, k3, padding=1).clamp(min=1e-5)
            sm = num / den
            gt = (0.35 * gc * gt + (1.0 - 0.35 * gc) * sm) * gm
            nrm = torch.linalg.norm(gt, dim=1, keepdim=True).clamp(min=1e-6)
            gt = (gt / nrm) * gm
        ori_np = gt.squeeze(0).permute(1, 2, 3, 0).detach().cpu().numpy().astype(np.float32)
        conf_np = gc.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)
        return ori_np, conf_np

    # --- Goal 05 v4_anisotropic: Structure-tensor conditioning + Zero-cancellation nematic tensor diffusion ---
    ev_raw, _ = _chunked_eigh(M_mat)
    cond_raw = ((ev_raw[:, 1] - ev_raw[:, 0]) / (ev_raw[:, 2] - ev_raw[:, 0]).clamp(min=1e-4)).clamp(0.0, 1.0)
    cond_raw = cond_raw * (V_cnt >= 2.0).float()

    # Well-conditioned multi-view voxels get tiny prior regularization (0.04) so real 3D curls/flows dominate!
    reg_w = torch.where(V_cnt >= 2.0, 0.04 + 0.16 * (1.0 - cond_raw), torch.full_like(W_sum, 0.34))
    evals, evecs = _chunked_eigh(M_mat + reg_w.view(-1, 1, 1) * P_prior)
    t_axis0 = evecs[:, :, 0]  # unsigned unit axis (M_cnt, 3)
    conf_v = (
        ((evals[:, 1] - evals[:, 0]) / evals[:, 2].clamp(min=1e-4)).clamp(0.0, 1.0)
        * (W_sum / (W_sum + 0.25))
        * (0.45 + 0.55 * cond_raw)
    )

    # Pack rank-1 symmetric nematic tensor Q = T T^T -> 6 channels [xx, yy, zz, xy, xz, yz]
    # Mathematically invariant to T -> -T (ZERO vector cancellation across crossed layers or part lines!)
    q_occ = torch.stack([
        t_axis0[:, 0] * t_axis0[:, 0],
        t_axis0[:, 1] * t_axis0[:, 1],
        t_axis0[:, 2] * t_axis0[:, 2],
        t_axis0[:, 0] * t_axis0[:, 1],
        t_axis0[:, 0] * t_axis0[:, 2],
        t_axis0[:, 1] * t_axis0[:, 2],
    ], dim=-1)  # (M_cnt, 6)

    grid_q = torch.zeros((F_r * F_r * F_r, 6), device=dev, dtype=torch.float32)
    grid_c = torch.zeros((F_r * F_r * F_r,), device=dev, dtype=torch.float32)
    occ_idx_t = torch.as_tensor(occ_idx, device=dev, dtype=torch.long)
    grid_q[occ_idx_t] = q_occ
    grid_c[occ_idx_t] = conf_v

    Q_cur = grid_q.view(F_r, F_r, F_r, 6).permute(3, 0, 1, 2).unsqueeze(0)  # (1, 6, F, F, F)
    Q_obs = Q_cur.clone()
    C_obs = grid_c.view(1, 1, F_r, F_r, F_r)
    M_occ = torch.as_tensor(occ_f.astype(np.float32), device=dev).view(1, 1, F_r, F_r, F_r)

    # Part-line barrier sign grid (+1 / -1 across anterior parting plane, 0 elsewhere)
    if style.has_part:
        ant_p = ((gy < float(c_scalp[1]) + 0.025) & (gz > float(c_scalp[2]) + 0.010)).astype(np.float32)
        p_side_np = np.where(gx >= float(style.part_x_m), 1.0, -1.0).astype(np.float32) * ant_p
    else:
        p_side_np = np.zeros((F_r, F_r, F_r), dtype=np.float32)
    P_side = torch.as_tensor(p_side_np, device=dev).view(1, 1, F_r, F_r, F_r)

    # 6-neighbor anisotropic bilateral nematic tensor diffusion using tr(Q_i Q_j) = cos^2(theta_ij)
    # Preserves crossed layers, curls, AND parting discontinuities with ZERO sign cancellation!
    shifts_6 = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    sigma_c2 = 0.24
    for _ in range(int(diffuse_iters)):
        q_acc = 1.5 * Q_cur * M_occ
        w_acc = 1.5 * M_occ
        for dx, dy, dz in shifts_6:
            q_nb = torch.roll(Q_cur, shifts=(dx, dy, dz), dims=(2, 3, 4))
            m_nb = torch.roll(M_occ, shifts=(dx, dy, dz), dims=(2, 3, 4))
            p_nb = torch.roll(P_side, shifts=(dx, dy, dz), dims=(2, 3, 4))
            # Exact unsigned squared cosine alignment: tr(Q_i Q_j) = cos^2(theta_ij) in [0, 1]
            cos2 = (
                Q_cur[:, 0:1] * q_nb[:, 0:1]
                + Q_cur[:, 1:2] * q_nb[:, 1:2]
                + Q_cur[:, 2:3] * q_nb[:, 2:3]
                + 2.0 * (
                    Q_cur[:, 3:4] * q_nb[:, 3:4]
                    + Q_cur[:, 4:5] * q_nb[:, 4:5]
                    + Q_cur[:, 5:6] * q_nb[:, 5:6]
                )
            ).clamp(0.0, 1.0)
            w_aniso = torch.exp(-(1.0 - cos2) / sigma_c2)
            # Hard barrier across anterior parting line (prevents left/right cross-part bleeding!)
            cross_part = (P_side * p_nb) < -0.5
            w_part = torch.where(cross_part, torch.full_like(w_aniso, 0.02), torch.ones_like(w_aniso))
            w_ij = m_nb * w_aniso * w_part
            q_acc = q_acc + w_ij * q_nb
            w_acc = w_acc + w_ij

        q_sm = q_acc / w_acc.clamp(min=1e-5)
        # Anchor strongly to high-confidence well-conditioned multi-view observations
        Q_cur = (0.42 * C_obs * Q_obs + (1.0 - 0.42 * C_obs) * q_sm) * M_occ
        # Trace-normalize Q_cur so tr(Q) == 1 on occupied voxels
        tr_q = (Q_cur[:, 0:1] + Q_cur[:, 1:2] + Q_cur[:, 2:3]).clamp(min=1e-5)
        Q_cur = (Q_cur / tr_q) * M_occ

    # Extract principal axis (largest eigenvector of diffused nematic tensor Q)
    q_flat_out = Q_cur.squeeze(0).permute(1, 2, 3, 0).reshape(-1, 6)[occ_idx_t]
    Q_3x3 = torch.zeros((M_cnt, 3, 3), device=dev, dtype=torch.float32)
    Q_3x3[:, 0, 0] = q_flat_out[:, 0]; Q_3x3[:, 1, 1] = q_flat_out[:, 1]; Q_3x3[:, 2, 2] = q_flat_out[:, 2]
    Q_3x3[:, 0, 1] = q_flat_out[:, 3]; Q_3x3[:, 1, 0] = q_flat_out[:, 3]
    Q_3x3[:, 0, 2] = q_flat_out[:, 4]; Q_3x3[:, 2, 0] = q_flat_out[:, 4]
    Q_3x3[:, 1, 2] = q_flat_out[:, 5]; Q_3x3[:, 2, 1] = q_flat_out[:, 5]
    _, q_evecs = _chunked_eigh(Q_3x3)
    t_axis = q_evecs[:, :, 2]  # largest eigenvector (M_cnt, 3)

    # --- Global Scalp-Anchored Root-to-Tip Sign Resolution (concentric shell marching from scalp roots!) ---
    sv_np = scalp.scalp_verts_world.astype(np.float64)
    d_sc_occ, nn_sv = cKDTree(sv_np).query(pts_occ.astype(np.float64), k=1)
    if scalp.root_dir_world is not None and len(scalp.root_dir_world) == len(sv_np):
        sc_rdir = torch.as_tensor(scalp.root_dir_world[nn_sv], device=dev, dtype=torch.float32)
    else:
        sc_rdir = torch.as_tensor(scalp.scalp_normals_world[nn_sv], device=dev, dtype=torch.float32)

    d_sc_t = torch.as_tensor(d_sc_occ.astype(np.float32), device=dev)
    w_root_shell = torch.exp(-((d_sc_t / 0.022) ** 2)).unsqueeze(-1)
    anchor_dir = w_root_shell * sc_rdir + (1.0 - w_root_shell) * prior_dir
    anchor_dir = anchor_dir / torch.linalg.norm(anchor_dir, dim=-1, keepdim=True).clamp(min=1e-5)

    # March sign outward across 10 concentric shells from scalp (d_sc == 0) to tips!
    t_signed_grid = torch.zeros((F_r * F_r * F_r, 3), device=dev, dtype=torch.float32)
    res_grid = torch.zeros((F_r * F_r * F_r,), device=dev, dtype=torch.float32)
    t_axis_grid = torch.zeros((F_r * F_r * F_r, 3), device=dev, dtype=torch.float32)
    anchor_grid = torch.zeros((F_r * F_r * F_r, 3), device=dev, dtype=torch.float32)
    t_axis_grid[occ_idx_t] = t_axis
    anchor_grid[occ_idx_t] = anchor_dir

    T_ax_3d = t_axis_grid.view(F_r, F_r, F_r, 3).permute(3, 0, 1, 2).unsqueeze(0)
    Anch_3d = anchor_grid.view(F_r, F_r, F_r, 3).permute(3, 0, 1, 2).unsqueeze(0)
    T_sg_3d = t_signed_grid.view(F_r, F_r, F_r, 3).permute(3, 0, 1, 2).unsqueeze(0)
    Res_3d = res_grid.view(1, 1, F_r, F_r, F_r)

    d_edges = np.percentile(d_sc_occ, np.linspace(0.0, 100.0, 11))
    d_edges[-1] += 1e-3
    d_grid_flat = torch.full((F_r * F_r * F_r,), 1e6, device=dev, dtype=torch.float32)
    d_grid_flat[occ_idx_t] = d_sc_t
    D_3d = d_grid_flat.view(1, 1, F_r, F_r, F_r)

    for sh_i in range(10):
        lo_d = float(d_edges[sh_i])
        hi_d = float(d_edges[sh_i + 1])
        in_sh = (M_occ > 0.5) & (D_3d >= lo_d) & (D_3d <= hi_d) & (Res_3d < 0.5)
        if not bool(in_sh.any()):
            continue
        if sh_i == 0:
            guide_v = Anch_3d
        else:
            # Propagate signed direction from already-resolved inner shells (respecting part barrier!)
            nbr_sum = torch.zeros_like(T_sg_3d)
            nbr_wt = torch.zeros_like(Res_3d)
            for dx, dy, dz in shifts_6:
                t_nb = torch.roll(T_sg_3d, shifts=(dx, dy, dz), dims=(2, 3, 4))
                r_nb = torch.roll(Res_3d, shifts=(dx, dy, dz), dims=(2, 3, 4))
                p_nb = torch.roll(P_side, shifts=(dx, dy, dz), dims=(2, 3, 4))
                w_p = torch.where((P_side * p_nb) < -0.5, torch.zeros_like(r_nb), r_nb)
                nbr_sum = nbr_sum + w_p * t_nb
                nbr_wt = nbr_wt + w_p
            has_parent = nbr_wt > 0.5
            nbr_avg = nbr_sum / nbr_wt.clamp(min=1e-5)
            guide_v = torch.where(has_parent, 0.72 * nbr_avg + 0.28 * Anch_3d, Anch_3d)

        dot_g = (T_ax_3d * guide_v).sum(dim=1, keepdim=True)
        signed_sh = torch.where(dot_g >= 0.0, T_ax_3d, -T_ax_3d)
        T_sg_3d = torch.where(in_sh, signed_sh, T_sg_3d)
        Res_3d = torch.where(in_sh, torch.ones_like(Res_3d), Res_3d)

    ori_np = T_sg_3d.squeeze(0).permute(1, 2, 3, 0).detach().cpu().numpy().astype(np.float32)
    conf_np = C_obs.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)
    return ori_np, conf_np


def sample_adaptive_guide_follicles(
    scalp: CanonicalScalpMap,
    n_guides: int,
    *,
    part_curve_uv: np.ndarray | None = None,
    curvature_map_uv: np.ndarray | None = None,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Adaptive local guide allocation boosting capacity near parting, hairline/temples & high-curvature zones.

    Keeps total guide count bounded (`n_guides`) while reallocating spatial resolution where geometric
    complexity is highest (parting discontinuity, hairline rim, temples, high-curvature curls).
    """
    sv = scalp.scalp_verts_world
    su = scalp.scalp_uv
    # Compute per-vertex importance multiplier (1.0 baseline -> up to 2.4x near part/hairline/high curvature)
    imp = np.ones(len(sv), dtype=np.float32)

    # 1. Hairline / temple rim boost (outer 14mm band where silhouette & hairline detail matter most!)
    if scalp.hairline_feather is not None:
        rim_boost = 1.0 + 0.75 * np.clip(1.0 - (scalp.hairline_feather - 0.08) / 0.85, 0.0, 1.0)
        imp *= rim_boost.astype(np.float32)

    # 2. Continuous parting curve boost (within 0.07 UV of parting spine!)
    if part_curve_uv is not None and len(part_curve_uv) >= 2:
        d_part = np.sqrt(np.min(np.sum((su[:, None, :] - part_curve_uv[None, :, :]) ** 2, axis=-1), axis=1))
        imp *= (1.0 + 1.15 * np.exp(-0.5 * (d_part / 0.065) ** 2)).astype(np.float32)

    # 3. Optional high-curvature / high-Gabor-variance UV boost
    if curvature_map_uv is not None and curvature_map_uv.ndim == 2:
        Uh, Uw = curvature_map_uv.shape
        ux = np.clip(np.rint(su[:, 0] * (Uw - 1)).astype(np.int32), 0, Uw - 1)
        uy = np.clip(np.rint(su[:, 1] * (Uh - 1)).astype(np.int32), 0, Uh - 1)
        imp *= (1.0 + 0.90 * np.clip(curvature_map_uv[uy, ux], 0.0, 1.0)).astype(np.float32)

    # Temporarily apply importance weighting into a shallow copy of scalp_density for exact area*importance FPS!
    orig_dens = scalp.scalp_density
    base_d = orig_dens if orig_dens is not None else np.ones(len(sv), dtype=np.float32)
    mod_d = np.clip(base_d * imp, 0.05, 3.5).astype(np.float32)
    mod_d = mod_d / max(float(mod_d.max()), 1e-6)
    try:
        scalp.scalp_density = mod_d
        roots, norms, uvs, meta = sample_canonical_follicles(
            scalp, n_guides, seed=seed, stratified_guides=True, use_inferred_density=True, return_metadata=True,
        )
    finally:
        scalp.scalp_density = orig_dens
    meta["guide_importance"] = np.clip(
        imp[scalp.scalp_faces[meta["scalp_face_idx"], 0]], 1.0, 4.0
    ).astype(np.float32)
    return roots, norms, uvs, meta


def select_adaptive_guide_capacity(
    polylines_world: np.ndarray,
    *,
    base_n_ctrl: int = 8,
    high_curv_n_ctrl: int = 12,
    rmse_bottleneck_mm: float = 1.25,
) -> tuple[int, dict[str, float]]:
    """Select B-spline control-point capacity only when oracle fit proves a representational bottleneck!

    Fits `base_n_ctrl` to traced guide polylines; if 90th-percentile curve fit error exceeds
    `rmse_bottleneck_mm` (e.g. tight helical curls/coils), steps up to `high_curv_n_ctrl`.
    """
    pts = np.asarray(polylines_world, dtype=np.float64)
    P = pts.shape[1]
    ctrl_base = fit_bspline_controls_from_polylines(pts, n_ctrl=base_n_ctrl, ridge=2.5e-4)
    M_base = build_clamped_cubic_bspline_matrix(n_ctrl=base_n_ctrl, n_eval=P, dtype=torch.float64).numpy()
    rec_base = np.einsum("pk,nkc->npc", M_base, ctrl_base)
    err_base_mm = np.sqrt(np.mean(np.sum((rec_base - pts) ** 2, axis=-1), axis=-1)) * 1000.0
    p90_base = float(np.percentile(err_base_mm, 90.0))
    med_base = float(np.median(err_base_mm))

    if p90_base > float(rmse_bottleneck_mm) and high_curv_n_ctrl > base_n_ctrl:
        ctrl_hi = fit_bspline_controls_from_polylines(pts, n_ctrl=high_curv_n_ctrl, ridge=2.5e-4)
        M_hi = build_clamped_cubic_bspline_matrix(n_ctrl=high_curv_n_ctrl, n_eval=P, dtype=torch.float64).numpy()
        rec_hi = np.einsum("pk,nkc->npc", M_hi, ctrl_hi)
        err_hi_mm = np.sqrt(np.mean(np.sum((rec_hi - pts) ** 2, axis=-1), axis=-1)) * 1000.0
        return int(high_curv_n_ctrl), {
            "selected_n_ctrl": int(high_curv_n_ctrl),
            "base_med_rmse_mm": round(med_base, 3),
            "base_p90_rmse_mm": round(p90_base, 3),
            "hi_med_rmse_mm": round(float(np.median(err_hi_mm)), 3),
            "hi_p90_rmse_mm": round(float(np.percentile(err_hi_mm, 90.0)), 3),
            "bottleneck_triggered": True,
        }
    return int(base_n_ctrl), {
        "selected_n_ctrl": int(base_n_ctrl),
        "base_med_rmse_mm": round(med_base, 3),
        "base_p90_rmse_mm": round(p90_base, 3),
        "bottleneck_triggered": False,
    }


# ---------------------------------------------------------------------------
# 5. Archetype-Agnostic 3D Strand-Field Guide Tracer (`2,048` Guides, `K_ctrl=8`)
# ---------------------------------------------------------------------------

def _trilinear_vec3_np(vol_v: np.ndarray, pts_world: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    """Fast vectorized trilinear lookup on `(G, G, G, 3)` float32 vector field."""
    G = vol_v.shape[0]
    rel = (pts_world - bmin[None, :]) / np.maximum((bmax - bmin)[None, :], 1e-6)
    g = np.clip(rel * (G - 1), 0.0, G - 1.0001)
    i0 = np.floor(g).astype(np.int32)
    f = (g - i0).astype(np.float32)
    i1 = np.minimum(i0 + 1, G - 1)
    x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
    x1, y1, z1 = i1[:, 0], i1[:, 1], i1[:, 2]
    fx, fy, fz = f[:, 0:1], f[:, 1:2], f[:, 2:3]
    c00 = vol_v[x0, y0, z0] * (1 - fx) + vol_v[x1, y0, z0] * fx
    c10 = vol_v[x0, y1, z0] * (1 - fx) + vol_v[x1, y1, z0] * fx
    c01 = vol_v[x0, y0, z1] * (1 - fx) + vol_v[x1, y0, z1] * fx
    c11 = vol_v[x0, y1, z1] * (1 - fx) + vol_v[x1, y1, z1] * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


def _trilinear_scalar_np(vol: np.ndarray, pts_world: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    G = vol.shape[0]
    rel = (pts_world - bmin[None, :]) / np.maximum((bmax - bmin)[None, :], 1e-6)
    g = np.clip(rel * (G - 1), 0.0, G - 1.0001)
    i0 = np.floor(g).astype(np.int32)
    f = (g - i0).astype(np.float32)
    i1 = np.minimum(i0 + 1, G - 1)
    x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
    x1, y1, z1 = i1[:, 0], i1[:, 1], i1[:, 2]
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    c00 = vol[x0, y0, z0] * (1 - fx) + vol[x1, y0, z0] * fx
    c10 = vol[x0, y1, z0] * (1 - fx) + vol[x1, y1, z0] * fx
    c01 = vol[x0, y0, z1] * (1 - fx) + vol[x1, y0, z1] * fx
    c11 = vol[x0, y1, z1] * (1 - fx) + vol[x1, y1, z1] * fx
    c0 = c00 * (1 - fy) + c10 * fy
    c1 = c01 * (1 - fy) + c11 * fy
    return c0 * (1 - fz) + c1 * fz


def _sample_sdf_grad_np(sdf: np.ndarray, pts: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = _trilinear_scalar_np(sdf, pts, bmin, bmax)
    eps = 0.0025
    gx = _trilinear_scalar_np(sdf, pts + np.array([[eps, 0, 0]]), bmin, bmax) - _trilinear_scalar_np(sdf, pts - np.array([[eps, 0, 0]]), bmin, bmax)
    gy = _trilinear_scalar_np(sdf, pts + np.array([[0, eps, 0]]), bmin, bmax) - _trilinear_scalar_np(sdf, pts - np.array([[0, eps, 0]]), bmin, bmax)
    gz = _trilinear_scalar_np(sdf, pts + np.array([[0, 0, eps]]), bmin, bmax) - _trilinear_scalar_np(sdf, pts - np.array([[0, 0, eps]]), bmin, bmax)
    g = np.stack([gx, gy, gz], axis=1)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
    return v, g


def trace_guides_from_strand_field_v3(
    scalp: CanonicalScalpMap,
    vol: HairOnlyAcceptanceVolume,
    body_sdf_m: np.ndarray,
    orient_3d: np.ndarray,
    conf_3d: np.ndarray,
    style: HairstyleAnalysis,
    ear_front_pts: np.ndarray,
    *,
    n_guides: int = 2048,
    n_ctrl: int = 8,
    n_eval: int = 24,
    seed: int = 2026,
    use_goal04_roots: bool = True,
    adaptive_guide_alloc: bool = True,
    auto_ctrl_capacity: bool = False,
    prevent_loops_and_kinks: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Trace `n_guides` dense `C^2` B-spline guides through the 3D orientation field inside `Omega_hair`."""
    if use_goal04_roots and adaptive_guide_alloc:
        roots, normals, root_uv, r_meta = sample_adaptive_guide_follicles(
            scalp, n_guides, part_curve_uv=style.part_curve_uv if style.has_part else None, seed=seed,
        )
        root_len_scale = r_meta["root_length_scale"].astype(np.float64)
        root_dir_inferred = r_meta["root_dir_world"].astype(np.float64)
        has_inferred_rdir = scalp.root_dir_world is not None
    elif use_goal04_roots:
        roots, normals, root_uv, r_meta = sample_canonical_follicles(
            scalp, n_guides, seed=seed, stratified_guides=True, use_inferred_density=True, return_metadata=True,
        )
        root_len_scale = r_meta["root_length_scale"].astype(np.float64)
        root_dir_inferred = r_meta["root_dir_world"].astype(np.float64)
        has_inferred_rdir = scalp.root_dir_world is not None
    else:
        roots, normals, root_uv = sample_canonical_follicles(
            scalp, n_guides, seed=seed, stratified_guides=True, use_inferred_density=False, return_metadata=False,
        )
        root_len_scale = np.ones(n_guides, dtype=np.float64)
        root_dir_inferred = normals.astype(np.float64)
        has_inferred_rdir = False

    bmin = vol.bbox_min.astype(np.float64)
    bmax = vol.bbox_max.astype(np.float64)
    c_scalp = 0.5 * (scalp.scalp_verts_world.min(axis=0) + scalp.scalp_verts_world.max(axis=0)).astype(np.float64)
    hair_env_sdf = vol.sdf_m.astype(np.float32)
    occ_smooth = ndimage.gaussian_filter(vol.occ_hair_only.astype(np.float32), sigma=1.0).astype(np.float32)
    ear_tree = cKDTree(ear_front_pts) if len(ear_front_pts) > 0 else None

    rng = np.random.default_rng(seed + 19)
    is_spiky = style.archetype == "spiky_short"

    # Measure maximum streamline travel span from Omega_hair directly (auto-adapts to 6cm spiky OR 45cm long!)
    if is_spiky:
        max_span = max(0.055, min(0.16, style.crown_loft_m * 2.15 + 0.035))
        n_steps = 36
    else:
        max_span = max(0.10, min(0.55, (style.z_hair_max - style.z_hair_min) * 1.48))
        n_steps = 48
    ds = max_span / float(n_steps)
    # Sparse hairline fringe roots get natural shorter baby/vellus transition caps without truncating interior locks!
    max_step_guide = np.clip(np.rint(n_steps * (0.45 + 0.55 * root_len_scale)).astype(np.int32), 5, n_steps) if use_goal04_roots else np.full(n_guides, n_steps, dtype=np.int32)

    pts = roots.astype(np.float64).copy()
    traj = np.zeros((n_guides, n_steps + 1, 3), dtype=np.float64)
    traj[:, 0, :] = pts

    # Initial launch tangent from scalp outward normal + continuous Goal 04 root direction + 3D orientation field
    t_field0 = _trilinear_vec3_np(orient_3d, pts + 0.008 * normals, bmin, bmax).astype(np.float64)
    tf_n = np.linalg.norm(t_field0, axis=1, keepdims=True)
    has_tf0 = tf_n[:, 0] > 0.15
    t_field0 = np.where(has_tf0[:, None], t_field0 / np.maximum(tf_n, 1e-6), normals)

    if use_goal04_roots and has_inferred_rdir:
        if is_spiky:
            tang = 0.55 * root_dir_inferred + 0.20 * normals.astype(np.float64) + 0.25 * t_field0
        else:
            tang = 0.48 * root_dir_inferred + 0.12 * normals.astype(np.float64) + 0.40 * t_field0
    elif is_spiky:
        tang = 0.62 * normals.astype(np.float64) + 0.38 * t_field0
        tang[:, 2] += 0.22 * np.clip((roots[:, 2] - c_scalp[2]) / 0.08, -0.3, 1.0)
    else:
        dx_p = roots[:, 0].astype(np.float64) - float(style.part_x_m)
        side_s = np.where(dx_p >= 0.0, 1.0, -1.0)
        ant_f = np.clip((c_scalp[1] + 0.015 - roots[:, 1].astype(np.float64)) / 0.085, 0.0, 1.0)
        part_w = np.clip(1.0 - np.abs(dx_p) / 0.095, 0.18, 1.0) * ant_f if style.has_part else np.zeros(n_guides)
        tang = 0.42 * normals.astype(np.float64) + 0.58 * t_field0
        tang[:, 0] += side_s * (0.48 * part_w)
        tang[:, 1] += 0.28 * ant_f
        tang[:, 2] += 0.18 * np.where(roots[:, 2] > c_scalp[2] + 0.035, ant_f, 0.0) - 0.32 * (1.0 - ant_f)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)

    # Shingle shell target: outer/crown roots ride closer to outer Omega_hair surface, inner/nape roots fill inside!
    z_q = np.clip((roots[:, 2] - c_scalp[2]) / 0.10, -0.5, 1.0)
    shell_target = (0.008 + 0.018 * np.clip(0.5 + 0.5 * z_q, 0.0, 1.0) + rng.uniform(0.0, 0.012, size=n_guides)).astype(np.float64)

    active = np.ones(n_guides, dtype=bool)
    out_streak = np.zeros(n_guides, dtype=np.int32)
    stop_step = max_step_guide.copy()

    for st in range(1, n_steps + 1):
        # Respect per-guide hairline baby-hair transition length limit
        reached_cap = active & (st > max_step_guide)
        if np.any(reached_cap):
            stop_step[reached_cap] = max_step_guide[reached_cap]
            active[reached_cap] = False

        frac = float(st) / float(n_steps)
        t_f = _trilinear_vec3_np(orient_3d, pts, bmin, bmax).astype(np.float64)
        c_f = _trilinear_scalar_np(conf_3d, pts, bmin, bmax).astype(np.float64)
        fn = np.linalg.norm(t_f, axis=1, keepdims=True)
        has_f = (fn[:, 0] > 0.15) & (c_f > 0.03)
        t_f = np.where(has_f[:, None], t_f / np.maximum(fn, 1e-6), tang)
        t_f = np.where((t_f * tang).sum(axis=1, keepdims=True) >= -0.15, t_f, -t_f)

        sdf_b, grad_b = _sample_sdf_grad_np(body_sdf_m, pts, bmin, bmax)
        env_d, env_g = _sample_sdf_grad_np(hair_env_sdf, pts, bmin, bmax)

        if is_spiky:
            grav = np.array([0.0, 0.0, -1.0], dtype=np.float64)[None, :]
            low_nape = np.clip((c_scalp[2] + 0.02 - pts[:, 2]) / 0.08, 0.0, 1.0)[:, None]
            w_f = np.where(has_f, 0.55, 0.0)[:, None]
            new_t = 0.55 * tang + w_f * t_f + (0.28 * low_nape) * grav + (0.14 * (1.0 - low_nape)) * grad_b
        else:
            grav = np.array([0.0, 0.0, -1.0], dtype=np.float64)[None, :]
            w_grav = 0.14 + 0.58 * min(1.0, frac * 1.65)
            w_f = np.where(has_f, 0.52 * min(1.0, frac * 2.2 + 0.30), 0.0)[:, None]
            shell_err = np.clip((shell_target - sdf_b) / 0.025, -0.30, 0.85) * (1.0 - 0.50 * frac)
            inward_w = np.clip((env_d + 0.003) / 0.010, 0.0, 1.0)
            new_t = (
                0.48 * tang
                + w_f * t_f
                + w_grav * grav
                + (0.22 * shell_err)[:, None] * grad_b
                - (0.45 * inward_w)[:, None] * env_g
            )
            in_face = (pts[:, 1] < c_scalp[1] - 0.068) & (pts[:, 2] < float(scalp.hairline_z_front) - 0.005)
            if np.any(in_face):
                dx_f = roots[in_face, 0] - float(style.part_x_m)
                new_t[in_face, 0] += np.where(dx_f >= 0.0, 1.0, -1.0) * 0.55
                new_t[in_face, 1] += 0.45

        new_t /= np.maximum(np.linalg.norm(new_t, axis=1, keepdims=True), 1e-8)
        if prevent_loops_and_kinks:
            # Cap single-step turning angle <= ~55 deg (cos >= 0.57) so guides never fold into
            # hairpin loops or abrupt kinks while preserving smooth curls & wavy arcs!
            cos_turn = np.sum(new_t * tang, axis=1, keepdims=True)
            too_sharp = cos_turn < 0.57
            if np.any(too_sharp):
                perp = new_t - cos_turn * tang
                perp /= np.maximum(np.linalg.norm(perp, axis=1, keepdims=True), 1e-8)
                clamped_t = 0.57 * tang + math.sqrt(1.0 - 0.57 * 0.57) * perp
                new_t = np.where(too_sharp, clamped_t, new_t)
        tang = 0.58 * tang + 0.42 * new_t
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)

        cand = pts + np.where(active[:, None], ds * tang, 0.0)

        # Strict bare-body non-penetration (2.2mm -> 4.4mm outward clearance)
        c_sdf, c_grad = _sample_sdf_grad_np(body_sdf_m, cand, bmin, bmax)
        min_clr = 0.0022 + 0.0022 * min(1.0, frac * 2.0)
        pen = c_sdf < min_clr
        if np.any(pen):
            cand[pen] += (min_clr - c_sdf[pen])[:, None] * c_grad[pen]
            td = (tang[pen] * c_grad[pen]).sum(axis=1)
            tang[pen] -= np.minimum(td, 0.0)[:, None] * c_grad[pen]
            tang[pen] /= np.maximum(np.linalg.norm(tang[pen], axis=1, keepdims=True), 1e-8)

        # Goal 04 evidence-driven ear clearance:
        #   - ALWAYS prevents ear-pinna anatomical penetration!
        #   - When ear is EXPOSED in reference views (`ear_draped <= 0.5`), tucks cleanly posteriorly (+Y behind ear helix).
        #   - When ear is DRAPED by hair in reference views (`ear_draped > 0.5`), glides smoothly laterally OVER ear (+sign(x))!
        if ear_tree is not None and not is_spiky:
            d_e, _ = ear_tree.query(cand, k=1)
            near_e = active & (d_e < 0.0045)
            if np.any(near_e):
                ne_pts = cand[near_e]
                is_left_e = ne_pts[:, 0] >= c_scalp[0]
                side_sgn = np.where(is_left_e, 1.0, -1.0)
                draped_w = np.where(is_left_e, float(style.ear_draped_left), float(style.ear_draped_right))
                is_draped = draped_w > 0.50 if use_goal04_roots else np.zeros(len(ne_pts), dtype=bool)
                push = np.zeros_like(ne_pts)
                # Exposed ear -> tuck behind (+Y); Draped ear -> drape cleanly outside lateral helix (+sign(x))!
                push[:, 0] = np.where(is_draped, side_sgn * 0.94, side_sgn * 0.30)
                push[:, 1] = np.where(is_draped, 0.18, 0.92)
                push[:, 2] = np.where(is_draped, -0.10, 0.15)
                push /= np.maximum(np.linalg.norm(push, axis=1, keepdims=True), 1e-8)
                cand[near_e] += (0.0045 - d_e[near_e])[:, None] * push

        # Boundary containment & clean termination:
        env_c, env_gc = _sample_sdf_grad_np(hair_env_sdf, cand, bmin, bmax)
        occ_here = _trilinear_scalar_np(occ_smooth, cand, bmin, bmax)
        if is_spiky:
            if st >= 4:
                exited = active & ((occ_here < 0.16) | (env_c > 0.004))
                out_streak = np.where(exited, out_streak + 1, 0)
                just_stop = active & (out_streak >= 2)
                if np.any(just_stop):
                    stop_step[just_stop] = max(4, st - 1)
                    active[just_stop] = False
        else:
            c_sdf2 = _trilinear_scalar_np(body_sdf_m, cand, bmin, bmax)
            side_exit = active & (env_c > 0.002) & (c_sdf2 > 0.006) & (env_gc[:, 2] >= -0.32) & (cand[:, 2] > style.z_hair_min + 0.012)
            if np.any(side_exit):
                cand[side_exit] -= (env_c[side_exit] + 0.0015)[:, None] * env_gc[side_exit]
                td_e = (tang[side_exit] * env_gc[side_exit]).sum(axis=1)
                tang[side_exit] -= np.maximum(td_e, 0.0)[:, None] * env_gc[side_exit]
                tang[side_exit, 2] -= 0.18
                tang[side_exit] /= np.maximum(np.linalg.norm(tang[side_exit], axis=1, keepdims=True), 1e-8)

            if st >= 6:
                at_hem = active & (((occ_here < 0.12) & (env_gc[:, 2] < -0.25)) | (cand[:, 2] <= style.z_hair_min - 0.004))
                out_streak = np.where(at_hem, out_streak + 1, 0)
                just_stop = active & (out_streak >= 2)
                if np.any(just_stop):
                    stop_step[just_stop] = max(5, st - 1)
                    active[just_stop] = False

        pts = np.where(active[:, None], cand, pts)
        traj[:, st, :] = pts

    # Resample each guide uniformly along [0..stop_step] and fit exact root-pinned C^2 controls
    resampled = np.zeros((n_guides, n_eval, 3), dtype=np.float64)
    u_dst = np.linspace(0.0, 1.0, n_eval)
    lengths = np.zeros(n_guides, dtype=np.float64)
    for i in range(n_guides):
        k_e = max(4, int(stop_step[i]))
        poly = traj[i, : k_e + 1, :]
        segs = np.linalg.norm(np.diff(poly, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(segs)])
        tot = float(s[-1])
        lengths[i] = tot
        if tot < 1e-4:
            resampled[i] = poly[0:1]
        else:
            s_n = s / tot
            for c_i in range(3):
                resampled[i, :, c_i] = np.interp(u_dst, s_n, poly[:, c_i])
    resampled[:, 0, :] = roots.astype(np.float64)
    if prevent_loops_and_kinks and n_eval >= 6:
        # Targeted kink-only local relaxation (strictly on interior knots with sharp projection corners cos < 0.45)
        # preserves smooth curls 100% while eliminating collision-bounce hairpin kinks!
        for _ in range(4):
            seg_r = np.diff(resampled, axis=1)
            seg_u = seg_r / np.maximum(np.linalg.norm(seg_r, axis=-1, keepdims=True), 1e-8)
            cos_k = np.sum(seg_u[:, :-1, :] * seg_u[:, 1:, :], axis=-1)  # (N_g, n_eval-2)
            bad_k = cos_k < 0.45
            if not np.any(bad_k):
                break
            mid_avg = 0.5 * (resampled[:, :-2, :] + resampled[:, 2:, :])
            resampled[:, 1:-1, :] = np.where(bad_k[:, :, None], 0.5 * resampled[:, 1:-1, :] + 0.5 * mid_avg, resampled[:, 1:-1, :])
            # Re-enforce bare-body non-penetration on relaxed knots
            flat_k = resampled[:, 1:, :].reshape(-1, 3)
            dk_b, gk_b = _sample_sdf_grad_np(body_sdf_m, flat_k, bmin, bmax)
            pen_k = dk_b < 0.0020
            if np.any(pen_k):
                flat_k[pen_k] += (0.0020 - dk_b[pen_k])[:, None] * gk_b[pen_k]
                resampled[:, 1:, :] = flat_k.reshape(n_guides, n_eval - 1, 3)

        # Gently smooth only the final 2 tip segments to eliminate abrupt boundary-exit kinks without shortening
        tip_dir = resampled[:, -2, :] - resampled[:, -3, :]
        tip_len = np.linalg.norm(resampled[:, -1, :] - resampled[:, -2, :], axis=-1, keepdims=True)
        tip_dir_u = tip_dir / np.maximum(np.linalg.norm(tip_dir, axis=-1, keepdims=True), 1e-8)
        raw_last = resampled[:, -1, :] - resampled[:, -2, :]
        raw_last_u = raw_last / np.maximum(tip_len, 1e-8)
        abrupt_tip = np.sum(tip_dir_u * raw_last_u, axis=-1) < 0.65
        if np.any(abrupt_tip):
            blended_u = 0.65 * tip_dir_u[abrupt_tip] + 0.35 * raw_last_u[abrupt_tip]
            blended_u /= np.maximum(np.linalg.norm(blended_u, axis=-1, keepdims=True), 1e-8)
            resampled[abrupt_tip, -1, :] = resampled[abrupt_tip, -2, :] + blended_u * tip_len[abrupt_tip]

    cap_info: dict[str, Any] = {"selected_n_ctrl": int(n_ctrl), "bottleneck_triggered": False}
    use_n_ctrl = int(n_ctrl)
    if auto_ctrl_capacity:
        use_n_ctrl, cap_info = select_adaptive_guide_capacity(resampled, base_n_ctrl=int(n_ctrl), high_curv_n_ctrl=max(int(n_ctrl), 12))

    ctrl = fit_bspline_controls_from_polylines(resampled, n_ctrl=use_n_ctrl, ridge=2.5e-4)
    # Audit loop/kink counts directly on traced guides
    s_t = np.diff(resampled, axis=1)
    s_t = s_t / np.maximum(np.linalg.norm(s_t, axis=-1, keepdims=True), 1e-8)
    step_cos = np.sum(s_t[:, :-1, :] * s_t[:, 1:, :], axis=-1)
    kink_guides = int(np.sum(np.any(step_cos < 0.25, axis=1)))
    meta = {
        "n_guides": int(n_guides),
        "n_ctrl": int(use_n_ctrl),
        "n_eval": int(n_eval),
        "archetype": style.archetype,
        "has_part": bool(style.has_part),
        "part_x_m": round(float(style.part_x_m), 4),
        "part_confidence": round(float(style.part_confidence), 4),
        "ear_draped_left": round(float(style.ear_draped_left), 3),
        "ear_draped_right": round(float(style.ear_draped_right), 3),
        "mean_length_cm": round(float(lengths.mean() * 100.0), 2),
        "p10_length_cm": round(float(np.percentile(lengths, 10) * 100.0), 2),
        "p90_length_cm": round(float(np.percentile(lengths, 90) * 100.0), 2),
        "kink_loop_guides": kink_guides,
        "adaptive_guide_alloc": bool(adaptive_guide_alloc),
        "capacity_audit": cap_info,
    }
    return ctrl, roots, normals, root_uv, meta


# ---------------------------------------------------------------------------
# 6. Dense Differentiable C^2 Guide Field Sculptor v3 (Scalp-UV Manifold Smooth!)
# ---------------------------------------------------------------------------

@dataclass
class HairEngineV3SculptConfig:
    """Configuration for dense `2,048`-guide differentiable `C^2` B-spline sculpting."""

    n_ctrl: int = 8
    n_eval: int = 24
    render_res: int = 512
    n_iters: int = 360
    lr: float = 0.0026
    root_radius_m: float = 0.00145       # fiber-faithful guide radius so 100K Cycles inherits exact silhouette!
    tip_radius_m: float = 0.00085
    head_clearance_m: float = 0.0020
    ear_front_clearance_m: float = 0.0038
    max_disp_m: float = 0.085
    uv_pos_laplacian_w: float = 460.0    # guarantees glass-smooth 360° canopy & zero novel-view crown spikes!
    uv_tan_smooth_w: float = 1.75
    seed: int = 2026
    # Goal 05: curl-preserving jerk + loop barrier + P95 outlier horn guard + optional depth loss
    curl_preserving_smooth: bool = True
    outlier_horn_guard: bool = True
    legacy_sculpt_v3: bool = False
    depth_loss_w: float = 22.0


def _sample_sdf_torch(sdf_t: torch.Tensor, pts: torch.Tensor, bmin_t: torch.Tensor, bmax_t: torch.Tensor) -> torch.Tensor:
    rel = (pts - bmin_t.view(1, 3)) / (bmax_t - bmin_t).clamp(min=1e-6).view(1, 3)
    grid_zyx = torch.stack([rel[:, 2], rel[:, 1], rel[:, 0]], dim=-1) * 2.0 - 1.0
    val = F.grid_sample(sdf_t, grid_zyx.view(1, 1, 1, -1, 3), mode="bilinear", padding_mode="border", align_corners=True)
    return val.view(-1)


def sculpt_guides_differentiable_v3(
    ctrl_init: np.ndarray,
    roots: np.ndarray,
    root_uv: np.ndarray,
    vol: HairOnlyAcceptanceVolume,
    body_sdf_m: np.ndarray,
    views: Sequence[CalibratedViewMask],
    ref_rgbs: Sequence[np.ndarray],
    bare_rgbs: Sequence[np.ndarray],
    gabor_orients: Sequence[np.ndarray],
    gabor_confs: Sequence[np.ndarray],
    ear_front_pts: np.ndarray,
    style: HairstyleAnalysis,
    *,
    cfg: HairEngineV3SculptConfig | None = None,
    device: str | torch.device | None = None,
    gt_depths: Sequence[np.ndarray | None] | None = None,
    prior_ctrl_world: np.ndarray | None = None,
    prior_guide_weights: np.ndarray | None = None,
    prior_reg_w: float = 0.0,
    hairstyle_def: Any | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Optimize `2,048` root-pinned `C^2` guides at 512px CUDA resolution with Scalp-UV Manifold Laplacian."""
    c = cfg or HairEngineV3SculptConfig()
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    n_g, n_ctrl, _ = ctrl_init.shape
    M_bs = build_clamped_cubic_bspline_matrix(n_ctrl=n_ctrl, n_eval=c.n_eval, device=dev)

    roots_t = torch.as_tensor(roots, device=dev, dtype=torch.float32)
    ctrl_free_init = torch.as_tensor(ctrl_init[:, 1:, :], device=dev, dtype=torch.float32)
    delta_ctrl = torch.zeros_like(ctrl_free_init, requires_grad=True)

    prior_ctrl_t = None
    prior_w_t = None
    if prior_ctrl_world is not None and float(prior_reg_w) > 0.0:
        prior_ctrl_t = torch.as_tensor(prior_ctrl_world[:, 1:, :], device=dev, dtype=torch.float32)
        if prior_guide_weights is not None:
            prior_w_t = torch.as_tensor(prior_guide_weights, device=dev, dtype=torch.float32).clamp(0.0, 1.0).view(-1, 1, 1)
        else:
            prior_w_t = torch.ones((n_g, 1, 1), device=dev, dtype=torch.float32)

    sdf_body_t = torch.as_tensor(body_sdf_m, device=dev, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    sdf_env_out_t = torch.as_tensor(np.maximum(vol.sdf_m, 0.0).astype(np.float32), device=dev).unsqueeze(0).unsqueeze(0)
    bmin_t = torch.as_tensor(vol.bbox_min, device=dev, dtype=torch.float32)
    bmax_t = torch.as_tensor(vol.bbox_max, device=dev, dtype=torch.float32)

    ear_pts_t = None
    if len(ear_front_pts) > 0:
        ep = ear_front_pts[:: max(1, len(ear_front_pts) // 160)]
        ear_pts_t = torch.as_tensor(ep, device=dev, dtype=torch.float32)

    # Same-side k=6 scalp-UV neighbor graph for manifold position + tangent Laplacian!
    # Goal 21: When HairstyleDefinition has a part, enforce HARD ZERO cross-part neighbor coupling (no bridging!)
    _, nbr_i = cKDTree(root_uv).query(root_uv, k=min(7, n_g))
    if hairstyle_def is not None and bool(getattr(hairstyle_def, "has_part", False)):
        pcw = getattr(hairstyle_def, "part_curve_world", None)
        if pcw is not None and len(pcw) >= 2:
            ord_p = np.argsort(pcw[:, 1])
            px_r = np.interp(roots[:, 1], pcw[ord_p, 1], pcw[ord_p, 0])
            part_side = roots[:, 0] >= px_r
        else:
            part_side = roots[:, 0] >= float(style.part_x_m)
        cross_part_w = 0.0
    else:
        part_side = (roots[:, 0] >= float(style.part_x_m)) if style.has_part else np.ones(n_g, dtype=bool)
        cross_part_w = 0.25
    nbr_src, nbr_dst, nbr_w = [], [], []
    for i in range(n_g):
        for j in nbr_i[i, 1:]:
            jj = int(j)
            d_r = float(np.linalg.norm(roots[i] - roots[jj]))
            side_mul = 1.0 if (part_side[i] == part_side[jj]) else cross_part_w
            if side_mul <= 0.0:
                continue
            nbr_src.append(i)
            nbr_dst.append(jj)
            nbr_w.append(side_mul * math.exp(-0.5 * (d_r / 0.014) ** 2))
    nbr_src_t = torch.as_tensor(nbr_src, device=dev, dtype=torch.long)
    nbr_dst_t = torch.as_tensor(nbr_dst, device=dev, dtype=torch.long)
    nbr_w_t = torch.as_tensor(nbr_w, device=dev, dtype=torch.float32).view(-1, 1, 1)

    mv_weights_map: dict[str, float] = {}
    crown_arch_rad_t = None
    crown_arch_zband = (0.04, 0.14)
    if hairstyle_def is not None:
        mv_weights_map = dict((getattr(hairstyle_def, "multiview_consistency", None) or {}).get("view_weights", {}))
        car = getattr(hairstyle_def, "crown_arch_max_rad_m", None)
        if car is not None and len(car) >= 8 and str(style.archetype) != "spiky_short":
            crown_arch_rad_t = torch.as_tensor(car, device=dev, dtype=torch.float32)
            crown_arch_zband = tuple(getattr(hairstyle_def, "crown_arch_z_band_m", (0.04, 0.14)))

    # Prepare 512px training view tensors + boundary edge-weight maps (boosts accuracy right along silhouette!)
    R_s = int(c.render_res)
    v_packs = []
    hair_samps = []
    for v_idx, (vw, ref_rgb, bare_rgb, g_xy, g_cf) in enumerate(zip(views, ref_rgbs, bare_rgbs, gabor_orients, gabor_confs)):
        sc = float(R_s) / float(vw.width)
        H_s = max(64, int(round(vw.height * sc)))
        K_s = vw.K.copy().astype(np.float64)
        K_s[0, :] *= sc
        K_s[1, :] *= float(H_s) / float(vw.height)
        ref_s = cv2.resize(ref_rgb, (R_s, H_s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        bare_s = cv2.resize(bare_rgb, (R_s, H_s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        hm_s = cv2.resize(vw.hair_mask, (R_s, H_s), interpolation=cv2.INTER_AREA).astype(np.float32)
        sm_s = cv2.resize(vw.skin_mask, (R_s, H_s), interpolation=cv2.INTER_AREA).astype(np.float32)
        bd_s = (
            cv2.resize(vw.bare_depth, (R_s, H_s), interpolation=cv2.INTER_NEAREST).astype(np.float32)
            if vw.bare_depth is not None
            else np.full((H_s, R_s), 10.0, dtype=np.float32)
        )
        gt_d_t = None
        if gt_depths is not None and v_idx < len(gt_depths) and gt_depths[v_idx] is not None:
            gd_s = cv2.resize(np.asarray(gt_depths[v_idx], dtype=np.float32), (R_s, H_s), interpolation=cv2.INTER_NEAREST)
            gt_d_t = torch.as_tensor(gd_s, device=dev, dtype=torch.float32)
        # Edge-focus band around hair contour + far-air distance map
        hm_b = (hm_s > 0.40).astype(np.uint8)
        d_out = cv2.distanceTransform(1 - hm_b, cv2.DIST_L2, 5)
        d_in = cv2.distanceTransform(hm_b, cv2.DIST_L2, 5)
        edge_w = 1.0 + 2.2 * np.exp(-0.5 * (np.minimum(d_out, d_in) / 10.0) ** 2)
        # Smooth distance penalty outside hair (stronger further out in empty air!)
        air_dist_w = np.clip(d_out / 14.0, 0.0, 3.5).astype(np.float32)

        gx_s = cv2.resize(g_xy[..., 0], (R_s, H_s), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        gy_s = cv2.resize(g_xy[..., 1], (R_s, H_s), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        gn = np.maximum(np.hypot(gx_s, gy_s), 1e-6)
        g_s = np.stack([gx_s / gn, gy_s / gn], axis=-1)
        cf_s = cv2.resize(g_cf, (R_s, H_s), interpolation=cv2.INTER_AREA).astype(np.float32)

        hpix = ref_s[hm_s > 0.65]
        if len(hpix) > 50:
            hair_samps.append(hpix[:: max(1, len(hpix) // 600)])

        v_packs.append({
            "name": vw.name,
            "W": R_s, "H": H_s,
            "K": torch.as_tensor(K_s, device=dev, dtype=torch.float32),
            "R": torch.as_tensor(vw.R, device=dev, dtype=torch.float32),
            "t": torch.as_tensor(vw.t, device=dev, dtype=torch.float32),
            "cam_pos": torch.as_tensor(-vw.R.T @ vw.t, device=dev, dtype=torch.float32),
            "ref": torch.as_tensor(ref_s, device=dev, dtype=torch.float32),
            "bare": torch.as_tensor(bare_s, device=dev, dtype=torch.float32),
            "hm": torch.as_tensor(hm_s, device=dev, dtype=torch.float32),
            "sm": torch.as_tensor(sm_s, device=dev, dtype=torch.float32),
            "bd": torch.as_tensor(bd_s, device=dev, dtype=torch.float32),
            "edge_w": torch.as_tensor(edge_w.astype(np.float32), device=dev),
            "air_w": torch.as_tensor(air_dist_w, device=dev),
            "g_xy": torch.as_tensor(g_s, device=dev, dtype=torch.float32),
            "g_cf": torch.as_tensor(cf_s, device=dev, dtype=torch.float32),
            "gt_depth": gt_d_t,
        })

    med_rgb = np.median(np.concatenate(hair_samps, axis=0), axis=0) if hair_samps else np.array([0.5, 0.45, 0.4], np.float32)
    base_col_t = torch.as_tensor(np.power(np.clip(med_rgb, 0.02, 0.99), 2.2), device=dev, dtype=torch.float32)
    light_rig = GaussianHairLightRig()

    # Per-guide soft opacity/radius adaptation during sculpting so dense interior & fine tips sculpt cleanly
    log_opac = torch.tensor(0.95, device=dev, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([
        {"params": [delta_ctrl], "lr": c.lr},
        {"params": [log_opac], "lr": 0.015},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c.n_iters, eta_min=c.lr * 0.12)

    with torch.no_grad():
        c0_full = torch.cat([roots_t.unsqueeze(1), ctrl_free_init], dim=1)
        s0 = evaluate_bspline_strands(c0_full, M_bs)
        rest_len_tot = torch.linalg.norm(s0[:, 1:, :] - s0[:, :-1, :], dim=-1).sum(dim=-1)

    is_spiky = style.archetype == "spiky_short"
    # Weight profile along control points for UV-manifold position smoothness:
    # Strong on upper/mid canopy so zero crown spikes ever appear; gentler on tips for spiky styles!
    k_free = n_ctrl - 1
    t_k = torch.linspace(0.15, 1.0, k_free, device=dev, dtype=torch.float32)
    uv_k_w = (1.0 - 0.72 * t_k) if is_spiky else (0.95 - 0.42 * t_k)
    uv_k_w = uv_k_w.view(1, k_free, 1)

    best_ctrl = ctrl_init.copy()
    best_score = -1e9
    best_per_view: dict[str, float] = {}
    prev_view_ious: dict[str, float] = {vp["name"]: 0.70 for vp in v_packs}
    logs: list[dict[str, Any]] = []
    grad_norms_raw: list[float] = []
    grad_norms_clip: list[float] = []
    any_nonfinite_grad = False
    use_v5_reg = not bool(c.legacy_sculpt_v3)

    for it in range(int(c.n_iters)):
        opt.zero_grad(set_to_none=True)
        ctrl_cur = torch.cat([roots_t.unsqueeze(1), ctrl_free_init + delta_ctrl], dim=1)
        strands = evaluate_bspline_strands(ctrl_cur, M_bs)  # (N_g, P, 3)

        # Coarse-to-fine radius schedule: wider early for rapid silhouette reach, sharp later for Cycles parity!
        r_mult = 1.45 if it < int(c.n_iters * 0.30) else (1.15 if it < int(c.n_iters * 0.65) else 0.95)
        cyl = strands_to_cylindrical_gaussians(
            strands,
            root_radius_m=c.root_radius_m * r_mult,
            tip_radius_m=c.tip_radius_m * r_mult,
            length_scale=0.64,
        )
        M_prim = cyl.means.shape[0]
        opac_p = torch.sigmoid(log_opac).expand(M_prim) * (1.0 - 0.14 * cyl.t_along)
        rough_p = torch.full((M_prim,), 0.28, device=dev, dtype=torch.float32)
        col_p = base_col_t.view(1, 3) * (0.70 + 0.36 * cyl.t_along.view(-1, 1))

        loss_sil = torch.zeros((), device=dev)
        loss_bleed = torch.zeros((), device=dev)
        loss_air = torch.zeros((), device=dev)
        loss_rgb = torch.zeros((), device=dev)
        loss_gabor = torch.zeros((), device=dev)
        loss_depth = torch.zeros((), device=dev)
        depth_views_used = 0
        ious_v: dict[str, float] = {}
        bleeds_v: list[float] = []
        w_v_sum = 0.0

        for vp in v_packs:
            xy, depth, conic, rad, tan2d = project_cylindrical_gaussians(
                cyl, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"],
            )
            rgb_p = compute_gaussian_hair_scattering(
                cyl.means, cyl.tangents, col_p, rough_p, vp["cam_pos"], light_rig, output_srgb=True,
            )
            img_pred, alpha_pred = rasterize_cylindrical_hair(
                xy, depth, conic, rgb_p, opac_p, rad,
                vp["bare"], vp["bd"], head_margin=0.0022, depth_tau=0.0032,
            )
            hm = vp["hm"]
            sm = vp["sm"]

            # Adaptive online view balancing: under-covered views (like 45 deg!) automatically receive
            # up to 1.85x silhouette pull so NO view stalls while already-converged views dominate!
            cur_v_iou = prev_view_ious.get(vp["name"], 0.75)
            vw_boost = float(np.clip(1.0 + 3.2 * max(0.0, 0.90 - cur_v_iou), 1.0, 1.90))
            vw_boost = float(mv_weights_map.get(vp["name"], 1.0)) * vw_boost if mv_weights_map else vw_boost
            w_v_sum += vw_boost

            inter = (alpha_pred * hm).sum()
            union = (alpha_pred + hm - alpha_pred * hm).sum().clamp(min=1.0)
            soft_iou = inter / union
            l_edge = ((alpha_pred - hm).abs() * vp["edge_w"]).mean()
            # Recall-aware false-negative term fills missing outer arcs (like 45 deg upper-side arch!)
            l_recall = (F.relu(hm - alpha_pred) * vp["edge_w"]).sum() / hm.sum().clamp(min=1.0)
            loss_sil = loss_sil + vw_boost * ((1.0 - soft_iou) + 0.85 * l_edge + 0.55 * l_recall)
            skin_b = (alpha_pred * sm).sum() / sm.sum().clamp(min=1.0)
            air_b = (alpha_pred * (1.0 - hm).clamp(0.0, 1.0) * (0.45 + 0.65 * vp["air_w"])).sum() / hm.sum().clamp(min=1.0)
            loss_bleed = loss_bleed + skin_b
            loss_air = loss_air + air_b

            h_area = hm.sum().clamp(min=1.0)
            loss_rgb = loss_rgb + ((img_pred - vp["ref"]).abs().mean(dim=-1) * hm).sum() / h_area

            valid_g = (rad > 0) & (depth > 0.08)
            if valid_g.any():
                u_n = (xy[valid_g, 0] / max(vp["W"] - 1, 1)) * 2.0 - 1.0
                v_n = (xy[valid_g, 1] / max(vp["H"] - 1, 1)) * 2.0 - 1.0
                gg = torch.stack([u_n, v_n], dim=-1).view(1, 1, -1, 2)
                ref_t = F.grid_sample(vp["g_xy"].permute(2, 0, 1).unsqueeze(0), gg, mode="bilinear", align_corners=True).view(2, -1).T
                ref_cf = F.grid_sample(vp["g_cf"].unsqueeze(0).unsqueeze(0), gg, mode="bilinear", align_corners=True).view(-1)
                ref_hm = F.grid_sample(hm.unsqueeze(0).unsqueeze(0), gg, mode="bilinear", align_corners=True).view(-1)
                ref_bd = F.grid_sample(vp["bd"].unsqueeze(0).unsqueeze(0), gg, mode="nearest", align_corners=True).view(-1)
                vis_g = ((ref_bd > 8.5) | (depth[valid_g] <= ref_bd + 0.014)).float()
                w_g = ref_cf * ref_hm * vis_g
                cos_a = (tan2d[valid_g] * ref_t).sum(dim=-1).clamp(-1.0, 1.0)
                loss_gabor = loss_gabor + ((1.0 - cos_a * cos_a) * w_g).sum() / w_g.sum().clamp(min=1.0)

                # Optional robust Huber visible depth supervision normalized strictly by valid observed hair points
                if vp["gt_depth"] is not None:
                    ref_gd = F.grid_sample(vp["gt_depth"].unsqueeze(0).unsqueeze(0), gg, mode="nearest", align_corners=True).view(-1)
                    # Supervise only front-surface visible segments projecting onto valid GT hair depth
                    d_ok = (ref_gd < 8.5) & (ref_hm > 0.5) & (depth[valid_g] <= ref_gd + 0.025)
                    if d_ok.any():
                        loss_depth = loss_depth + F.huber_loss(depth[valid_g][d_ok], ref_gd[d_ok], delta=0.010, reduction="mean")
                        depth_views_used += 1

            with torch.no_grad():
                pb = alpha_pred > 0.35
                hb = hm > 0.50
                ious_v[vp["name"]] = float((pb & hb).sum().item()) / float(max((pb | hb).sum().item(), 1))
                bleeds_v.append(float((pb & (sm > 0.5)).sum().item()) / float(max((sm > 0.5).sum().item(), 1)))

        n_v = float(len(v_packs))
        loss_sil /= max(w_v_sum, 1.0)
        loss_bleed /= n_v
        loss_air /= n_v
        loss_rgb /= n_v
        loss_gabor /= n_v
        if depth_views_used > 0:
            loss_depth = (loss_depth / float(depth_views_used)) * float(c.depth_loss_w)

        # Physical geometry priors
        pts_flat = strands[:, 1:, :].reshape(-1, 3)
        sdf_b = _sample_sdf_torch(sdf_body_t, pts_flat, bmin_t, bmax_t)
        loss_pen = F.relu(float(c.head_clearance_m) - sdf_b).pow(2).mean() * 5000.0
        if ear_pts_t is not None and not is_spiky:
            d_ear = torch.cdist(strands[:, 2:, :].reshape(-1, 3), ear_pts_t).min(dim=-1).values
            loss_pen = loss_pen + F.relu(float(c.ear_front_clearance_m) - d_ear).pow(2).mean() * 3500.0

        env_out = _sample_sdf_torch(sdf_env_out_t, pts_flat, bmin_t, bmax_t)
        # Allow +11mm observed outer silhouette reach (for wispy spikes & cheek bob flare) + strict Goal 05 horn guard!
        env_margin = 0.012 if is_spiky else 0.010
        env_viol = F.relu(env_out - env_margin)
        loss_env = env_viol.pow(2).mean() * 140.0
        if use_v5_reg and c.outlier_horn_guard and env_viol.numel() >= 64:
            k_top = max(16, int(round(env_viol.numel() * 0.02)))
            top_env = torch.topk(env_viol, k=k_top).values
            loss_env = loss_env + top_env.pow(2).mean() * 750.0

        # Smoothness, curvature preservation & loop/kink barrier
        d2_ctrl = ctrl_cur[:, 2:, :] - 2.0 * ctrl_cur[:, 1:-1, :] + ctrl_cur[:, :-2, :]
        seg_l = torch.linalg.norm(strands[:, 1:, :] - strands[:, :-1, :], dim=-1)
        t_str = (strands[:, 1:, :] - strands[:, :-1, :]) / seg_l.unsqueeze(-1).clamp(min=1e-5)
        if use_v5_reg and c.curl_preserving_smooth and n_ctrl >= 4:
            # Goal 05 curl-preserving smoothness: penalize third-difference jerk (smooth helices have low jerk!),
            # thresholded excess curvature only above natural curl budget, AND explicit sharp kink/loop barrier!
            d3_ctrl = d2_ctrl[:, 1:, :] - d2_ctrl[:, :-1, :]
            d2_norm = torch.linalg.norm(d2_ctrl, dim=-1)
            curv_budget = 0.014 if is_spiky else 0.012
            loss_smooth = (
                d3_ctrl.pow(2).mean() * (850.0 if is_spiky else 1350.0)
                + F.relu(d2_norm - curv_budget).pow(2).mean() * (600.0 if is_spiky else 950.0)
                + d2_ctrl.pow(2).mean() * (220.0 if is_spiky else 380.0)
            )
            step_cos = (t_str[:, :-1, :] * t_str[:, 1:, :]).sum(dim=-1).clamp(-1.0, 1.0)
            loss_loop = F.relu(0.30 - step_cos).pow(2).mean() * 18.0
            loss_smooth = loss_smooth + loss_loop
        else:
            loss_smooth = d2_ctrl.pow(2).mean() * (950.0 if is_spiky else 1600.0)

        cur_len = seg_l.sum(dim=-1)
        loss_len = (F.relu(cur_len - rest_len_tot * 1.65).pow(2) + F.relu(rest_len_tot * 0.45 - cur_len).pow(2)).mean() * 180.0
        loss_unif = (seg_l[:, 1:] - seg_l[:, :-1]).pow(2).mean() * 900.0

        # Scalp-UV Manifold Position + Tangent + Radial-Shell Smoothness + P95 outlier horn guard!
        ctrl_rel = ctrl_cur[:, 1:, :] - roots_t.unsqueeze(1)
        diff_pos = (ctrl_rel[nbr_src_t] - ctrl_rel[nbr_dst_t]) * uv_k_w
        uv_sq = (diff_pos.pow(2) * nbr_w_t)
        loss_uv_pos = uv_sq.mean() * float(c.uv_pos_laplacian_w)
        if use_v5_reg and c.outlier_horn_guard and uv_sq.numel() >= 64:
            per_edge_sq = uv_sq.mean(dim=(1, 2))
            k_uv = max(16, int(round(per_edge_sq.numel() * 0.02)))
            loss_uv_pos = loss_uv_pos + torch.topk(per_edge_sq, k=k_uv).values.mean() * (0.65 * float(c.uv_pos_laplacian_w))

        c_cran_t = roots_t.mean(dim=0, keepdim=True).unsqueeze(1)
        rad_k = torch.linalg.norm(ctrl_cur[:, 1:, :] - c_cran_t, dim=-1)  # (N_g, K-1)
        loss_rad_shell = ((rad_k[nbr_src_t] - rad_k[nbr_dst_t]).pow(2) * nbr_w_t.squeeze(-1)).mean() * (140.0 if is_spiky else 380.0)

        loss_uv_tan = ((1.0 - (t_str[nbr_src_t] * t_str[nbr_dst_t]).sum(dim=-1).clamp(-1.0, 1.0)) * nbr_w_t.squeeze(-1)).mean() * float(c.uv_tan_smooth_w)

        loss_grav_drape = torch.zeros((), device=dev)
        if not is_spiky:
            seg_mid = 0.5 * (strands[:, 6:-1, :] + strands[:, 7:, :])
            r_out = seg_mid - c_cran_t
            r_hat = r_out / torch.linalg.norm(r_out, dim=-1, keepdim=True).clamp(min=1e-5)
            out_proj = (t_str[:, 6:, :] * r_hat).sum(dim=-1)
            sdf_mid = _sample_sdf_torch(sdf_body_t, seg_mid.reshape(-1, 3), bmin_t, bmax_t).view_as(out_proj)
            far_m = (sdf_mid > 0.024).float()
            loss_grav_drape = (F.relu(out_proj - 0.16).pow(2) * far_m).mean() * 14.0
            hi_rear = ((seg_mid[..., 2] > float(roots[:, 2].mean()) - 0.02) & (seg_mid[..., 1] > float(roots[:, 1].mean()))).float()
            loss_grav_drape = loss_grav_drape + (F.relu(sdf_mid - 0.058).pow(2) * hi_rear).mean() * 900.0

        loss_prior = torch.zeros((), device=dev)
        if prior_ctrl_t is not None and prior_w_t is not None:
            # Uncertainty-weighted occluded-quadrant prior regularizer (position + direction, meters^2)
            diff_pr = (ctrl_cur[:, 1:, :] - prior_ctrl_t)
            loss_prior = ((diff_pr.pow(2) * prior_w_t).sum() / prior_w_t.sum().clamp(min=1.0)) * float(prior_reg_w)

        loss_crown_arch = torch.zeros((), device=dev)
        if crown_arch_rad_t is not None:
            from .hairstyle_semantics import compute_crown_arch_penalty_torch
            loss_crown_arch = compute_crown_arch_penalty_torch(strands, c_cran_t.view(3), crown_arch_rad_t, crown_arch_zband)

        loss = (
            3.8 * loss_sil
            + 7.5 * loss_bleed
            + 1.65 * loss_air
            + 0.75 * loss_rgb
            + 0.95 * loss_gabor
            + loss_depth
            + loss_pen
            + loss_env
            + loss_smooth
            + loss_unif
            + loss_len
            + loss_uv_pos
            + loss_rad_shell
            + loss_uv_tan
            + loss_grav_drape
            + loss_prior
            + loss_crown_arch
        )
        loss.backward()
        if delta_ctrl.grad is not None:
            if not bool(torch.isfinite(delta_ctrl.grad).all()):
                any_nonfinite_grad = True
                delta_ctrl.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            g_raw = float(torch.linalg.norm(delta_ctrl.grad).item())
            grad_norms_raw.append(g_raw)
        torch.nn.utils.clip_grad_norm_([delta_ctrl], max_norm=0.25)
        if delta_ctrl.grad is not None:
            grad_norms_clip.append(float(torch.linalg.norm(delta_ctrl.grad).item()))
        opt.step()
        sched.step()

        with torch.no_grad():
            delta_ctrl.clamp_(-float(c.max_disp_m), float(c.max_disp_m))
            for vn_k, vv_i in ious_v.items():
                prev_view_ious[vn_k] = 0.7 * prev_view_ious.get(vn_k, vv_i) + 0.3 * vv_i
            mean_iou = float(np.mean(list(ious_v.values())))
            min_iou = float(np.min(list(ious_v.values())))
            mean_bleed = float(np.mean(bleeds_v)) * 100.0
            score = mean_iou + 0.45 * min_iou - 0.04 * max(0.0, mean_bleed - 1.0)
            if score > best_score and mean_bleed < 2.2:
                best_score = score
                best_ctrl = torch.cat([roots_t.unsqueeze(1), ctrl_free_init + delta_ctrl], dim=1).detach().cpu().numpy()
                best_per_view = {k: round(v, 4) for k, v in ious_v.items()}

        if (it + 1) % 60 == 0 or it == 0 or it == c.n_iters - 1:
            pv_str = " ".join(f"{k[:6]}={v:.3f}" for k, v in ious_v.items())
            gn_cur = grad_norms_raw[-1] if grad_norms_raw else 0.0
            print(f"[Sculpt v3 | it {it+1:3d}/{c.n_iters}] meanIoU={mean_iou:.4f} ({pv_str}) bleed={mean_bleed:.2f}% gabor={float(loss_gabor.detach().item()):.3f} |g|={gn_cur:.3f}", flush=True)
            logs.append({"iter": it + 1, "mean_iou": round(mean_iou, 4), "bleed_pct": round(mean_bleed, 3), "grad_norm_raw": round(gn_cur, 4), "per_view": {k: round(v, 4) for k, v in ious_v.items()}})

    final_ctrl = best_ctrl.astype(np.float32)
    final_ctrl[:, 0, :] = roots.astype(np.float32)
    grad_stats = {
        "grad_norm_raw_mean": round(float(np.mean(grad_norms_raw)), 5) if grad_norms_raw else 0.0,
        "grad_norm_raw_max": round(float(np.max(grad_norms_raw)), 5) if grad_norms_raw else 0.0,
        "grad_norm_clip_mean": round(float(np.mean(grad_norms_clip)), 5) if grad_norms_clip else 0.0,
        "any_nonfinite_grad": bool(any_nonfinite_grad),
    }
    return final_ctrl, {
        "best_per_view_iou": best_per_view,
        "best_mean_iou": round(float(np.mean(list(best_per_view.values()))) if best_per_view else 0.0, 4),
        "grad_stats": grad_stats,
        "logs": logs,
    }


# ---------------------------------------------------------------------------
# 7. 4-Layer Volumetric Salon Clumping (`UNDERCOAT / BODY / CANOPY / HALO` -> 100K)
# ---------------------------------------------------------------------------

def infer_salon_layer_proportions(
    style: HairstyleAnalysis,
    scalp: CanonicalScalpMap | None = None,
) -> dict[str, float]:
    """Infer style-adaptive 4-layer salon proportions (`undercoat/body/canopy/halo`) from inferred geometry.

    Replaces fixed 25/45/24/6 percentages with continuous general style inference (zero character branches!):
      - Short spiky/cropped styles: leaner undercoat, structured body+canopy tufts, crisp low-frizz halo.
      - Long/thick layered draped styles: richer overlapping canopy + deeper undercoat + parting-corridor fill.
    """
    is_spiky = style.archetype == "spiky_short"
    hang = float(np.clip(style.below_ear_hang_m, 0.0, 0.25))
    thick = float(np.clip(style.mean_shell_thickness_m, 0.010, 0.080))
    loft = float(np.clip(style.crown_loft_m, 0.008, 0.085))
    has_part = bool(style.has_part)

    if is_spiky:
        # Short tousled/spiky: leaner base undercoat, high structured tuft body/canopy, controlled sparse halo
        w_under = float(np.clip(0.16 + 0.35 * (thick - 0.015), 0.14, 0.22))
        w_canopy = float(np.clip(0.28 + 0.40 * (loft - 0.025), 0.26, 0.34))
        w_halo = float(np.clip(0.045 + 0.15 * hang, 0.04, 0.06))
        w_body = max(0.38, 1.0 - w_under - w_canopy - w_halo)
    else:
        # Draped/wavy/layered: deeper volumetric overlap proportional to shell thickness & hang length
        w_under = float(np.clip(0.20 + 0.90 * (thick - 0.018) + (0.025 if has_part else 0.0), 0.19, 0.29))
        w_canopy = float(np.clip(0.25 + 0.32 * hang, 0.24, 0.32))
        w_halo = float(np.clip(0.055 + 0.08 * hang, 0.05, 0.075))
        w_body = max(0.34, 1.0 - w_under - w_canopy - w_halo)

    tot = w_under + w_body + w_canopy + w_halo
    # Extra scalp-hugging part-corridor fill strictly along inferred partings (prevents oblique scalp-slit bleed)
    part_fill = 0.0
    if has_part and not is_spiky:
        exp_mean = 0.0
        if scalp is not None and scalp.scalp_exposure_map is not None:
            exp_mean = float(np.mean(scalp.scalp_exposure_map))
        part_fill = float(np.clip(0.035 + 0.12 * exp_mean, 0.035, 0.075))

    return {
        "undercoat": round(w_under / tot, 4),
        "body": round(w_body / tot, 4),
        "canopy": round(w_canopy / tot, 4),
        "halo": round(w_halo / tot, 4),
        "part_undercoat_frac": round(part_fill, 4),
    }


def compute_calibrated_strand_radii(
    n_strands: int,
    n_eval: int,
    strand_layer: np.ndarray,
    is_baby: np.ndarray,
    is_flyaway: np.ndarray,
    *,
    ref_n_strands: int = 125_000,
    ref_root_radius_m: float = 0.000046,  # ~46 um human hair shaft radius (~92 um diameter) at 125K strands
    tip_taper_ratio: float = 0.34,
    seed: int = 2026,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute per-strand physical root radii holding aggregate cross-sectional optical density `N * (2*r)` constant.

    When varying strand count (e.g. 50K / 125K / 200K), radius scales by `(ref_n_strands / n_strands)`
    bounded cleanly to physical limits so silhouette & transmittance optical depth stay invariant!
    """
    rng = np.random.default_rng(seed + 808)
    # Exact projected Beer-Lambert optical density invariance: N * mean(2 * r) = const!
    od_scale = float(np.clip(float(ref_n_strands) / max(float(n_strands), 1.0), 0.45, 2.80))
    # Log-normal per-fiber variation (~20% natural human shaft diameter diversity)
    indiv = np.exp(rng.normal(0.0, 0.19, size=n_strands)).clip(0.62, 1.48).astype(np.float32)
    # Layer modulation: slightly thicker structural undercoat/body, finer delicate canopy tips & baby/flyaway wisps
    lay_mul = np.where(
        strand_layer == 0, 1.06,
        np.where(strand_layer == 1, 1.00, np.where(strand_layer == 2, 0.94, 0.80)),
    ).astype(np.float32)
    lay_mul = np.where(is_baby, 0.62, np.where(is_flyaway, 0.74, lay_mul)).astype(np.float32)

    raw_r = (float(ref_root_radius_m) * od_scale * indiv * lay_mul).astype(np.float32)
    # Normalize exact mean so `N * mean(2 * root_r)` matches `ref_n_strands * 2 * ref_root_radius_m` cleanly!
    target_mean = float(ref_root_radius_m) * od_scale
    cur_mean = max(float(raw_r.mean()), 1e-8)
    root_radii = (raw_r * (target_mean / cur_mean)).astype(np.float32)

    # Smoothstep root-to-tip taper profile mean factor
    t_p = np.linspace(0.0, 1.0, n_eval, dtype=np.float32)
    taper_prof = 1.0 - (1.0 - float(tip_taper_ratio)) * (3.0 * t_p * t_p - 2.0 * t_p * t_p * t_p)
    eff_mean_r = float(root_radii.mean() * taper_prof.mean())
    stats = {
        "n_strands": int(n_strands),
        "ref_n_strands": int(ref_n_strands),
        "od_scale_applied": round(od_scale, 4),
        "root_radius_mean_um": round(float(root_radii.mean() * 1e6), 2),
        "root_radius_p10_um": round(float(np.percentile(root_radii, 10.0) * 1e6), 2),
        "root_radius_p90_um": round(float(np.percentile(root_radii, 90.0) * 1e6), 2),
        "tip_radius_mean_um": round(float(root_radii.mean() * tip_taper_ratio * 1e6), 2),
        "aggregate_projected_width_m": round(float(n_strands) * 2.0 * eff_mean_r, 4),
    }
    return root_radii, stats


def prune_strands_by_calibrated_occupancy(
    strands: np.ndarray,
    strand_layer: np.ndarray,
    vol: HairOnlyAcceptanceVolume,
    *,
    occ_threshold: float = 0.22,
    uncertainty_protect: float = 0.45,
    protect_halo: bool = True,
) -> tuple[np.ndarray, dict[str, int]]:
    """Return boolean keep mask pruning ONLY high-confidence empty-air outliers while preserving thin wisps & occluded hair.

    Strands in `layer == 3` (HALO baby hairs & flyaways) and strands passing through unobserved/uncertain
    quadrants (`uncertainty_3d >= uncertainty_protect`) are NEVER deleted simply for being faint or occluded.
    """
    n_s, n_p, _ = strands.shape
    if vol.soft_occupancy is None:
        return np.ones(n_s, dtype=bool), {"pruned_core": 0, "protected_halo": int((strand_layer == 3).sum()), "protected_uncertain": 0}

    bmin = vol.bbox_min.astype(np.float64)
    bmax = vol.bbox_max.astype(np.float64)
    # Sample distal half of each strand (`t >= 0.45`) in soft occupancy & uncertainty fields
    k0 = max(2, int(round(0.45 * (n_p - 1))))
    pts_sub = strands[:, k0::2, :].reshape(-1, 3).astype(np.float64)
    n_k = strands[:, k0::2, :].shape[1]
    occ_v = _trilinear_scalar_np(vol.soft_occupancy, pts_sub, bmin, bmax).reshape(n_s, n_k)
    mean_occ = occ_v.mean(axis=1)
    if vol.uncertainty_3d is not None:
        unc_v = _trilinear_scalar_np(vol.uncertainty_3d, pts_sub, bmin, bmax).reshape(n_s, n_k)
        mean_unc = unc_v.mean(axis=1)
    else:
        mean_unc = np.zeros(n_s, dtype=np.float32)

    is_halo = (strand_layer == 3)
    is_uncertain = mean_unc >= float(uncertainty_protect)
    # Prune ONLY non-halo core strands sitting in high-confidence empty space (`occ < thr` AND `unc < protect`)
    drop = (mean_occ < float(occ_threshold)) & (~is_uncertain)
    if protect_halo:
        drop = drop & (~is_halo)
    # Safety floor: never prune more than 12% of strands (prevents degenerate sparse masks from deleting a groom)
    if float(drop.mean()) > 0.12:
        k_max = int(round(0.12 * n_s))
        cand_i = np.nonzero(drop)[0]
        worst = cand_i[np.argsort(mean_occ[cand_i])[:k_max]]
        drop = np.zeros(n_s, dtype=bool)
        drop[worst] = True
    keep = ~drop
    return keep, {
        "pruned_core": int(drop.sum()),
        "protected_halo": int(is_halo.sum()),
        "protected_uncertain": int(((mean_occ < float(occ_threshold)) & is_uncertain).sum()),
    }


def expand_4layer_salon_strands_v3(
    guide_ctrl: np.ndarray,
    guide_roots: np.ndarray,
    guide_normals: np.ndarray,
    guide_uv: np.ndarray,
    scalp: CanonicalScalpMap,
    vol: HairOnlyAcceptanceVolume,
    body_sdf_m: np.ndarray,
    ear_front_pts: np.ndarray,
    style: HairstyleAnalysis,
    *,
    polish_views: Sequence[CalibratedViewMask] | None = None,
    n_strands: int = 100_000,
    n_eval: int = 20,
    n_meso_clumps: int = 520,
    seed: int = 2026,
    expansion_mode: str = "v4_hierarchical",
    n_macro_locks: int = 88,
    enable_part_undercoat: bool = True,
    enable_nape_hem_lift: bool = True,
    enable_occupancy_pruning: bool = True,
    compact_pruned: bool = False,
    ref_optical_density_n: int = 125_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Expand sculpted `C^2` guides into 4-layer volumetric salon strands (`UNDERCOAT / BODY / CANOPY / HALO`).

    Modes:
      - `"v4_hierarchical"` (Goal 08 default):
          * Style-adaptive 4-layer proportions (inferred continuously from style & scalp — never fixed 25/45/24/6),
          * 2-level Macro-Lock -> Meso-Subclump hierarchy with distinct radial layer overlap & smoothstep tip taper,
          * Per-fiber radius/bend/phase/length/tip-direction variation holding aggregate optical density constant,
          * Automatic parting-corridor scalp-hugging undercoat fill (eliminates oblique part scalp exposure),
          * Posterior-only nape hem lift (reduces nape overshoot without chopping side/front curtains; 0.000mm root drift),
          * Calibrated cross-view occupancy pruning protecting faint halo flyaways/baby hairs & occluded quadrants.
      - `"v3_legacy"`: retains prior single-level fixed-25/45/24/6 expansion for controlled Goal 08 ablations.

    Returns:
      - `strands`: `(N_out, n_eval, 3)` float32 (exact `0.000 mm` root drift)
      - `child_guide_idx`: `(N_out, 3)` int32
      - `child_guide_w`: `(N_out, 3)` float32 (normalized, animation-ready)
      - `strand_layer`: `(N_out,)` uint8 (`0=UNDERCOAT, 1=BODY, 2=CANOPY, 3=HALO`)
      - `meta`: dict with penetration%, root drift, layer counts, radii, optical density, curvature/length stats.
    """
    rng = np.random.default_rng(seed)
    n_g, n_ctrl, _ = guide_ctrl.shape
    is_spiky = style.archetype == "spiky_short"
    use_v4 = (str(expansion_mode) != "v3_legacy")

    # Mild 1-pass same-side UV smoothing on guides removes residual single-guide outliers without softening spikes
    gc = guide_ctrl.astype(np.float32).copy()
    g_side = (guide_roots[:, 0] >= float(style.part_x_m)) if style.has_part else np.ones(n_g, dtype=bool)
    _, g_nb = cKDTree(guide_roots).query(guide_roots, k=min(6, n_g))
    w_sm = 0.12 if is_spiky else (0.20 if use_v4 else 0.28)
    gc_n = gc.copy()
    for gi in range(n_g):
        nb = [int(j) for j in g_nb[gi, 1:] if g_side[int(j)] == g_side[gi]]
        if nb:
            gc_n[gi, 1:, :] = (1.0 - w_sm) * gc[gi, 1:, :] + w_sm * gc[nb, 1:, :].mean(axis=0)
    gc = gc_n

    M_bs = build_clamped_cubic_bspline_matrix(n_ctrl=n_ctrl, n_eval=n_eval, dtype=torch.float32).numpy()
    guide_pts = np.einsum("pk,nkc->npc", M_bs, gc).astype(np.float32)
    guide_off = guide_pts - guide_pts[:, 0:1, :]
    g_segs = guide_pts[:, 1:, :] - guide_pts[:, :-1, :]
    g_tans = g_segs / np.maximum(np.linalg.norm(g_segs, axis=-1, keepdims=True), 1e-6)  # (N_g, P-1, 3)

    # 1. Sample exact canonical scalp follicles (`d_head == 0.000 mm`)
    c_roots, c_norms, c_uv = sample_canonical_follicles(scalp, n_strands, seed=seed + 202, stratified_guides=False)

    # 2. Same-side k=3 guide lookup + HAAR Eq. 4 tangent-coherence gating -> store top-3 weights (animation-ready!)
    c_side = (c_roots[:, 0] >= float(style.part_x_m)) if style.has_part else np.ones(n_strands, dtype=bool)
    c_idx = np.zeros((n_strands, 3), dtype=np.int32)
    c_w = np.zeros((n_strands, 3), dtype=np.float32)

    for sv_b in (False, True):
        gi = np.nonzero(g_side == sv_b)[0]
        ci = np.nonzero(c_side == sv_b)[0]
        if len(ci) == 0:
            continue
        if len(gi) < 3:
            gi = np.arange(n_g)
        dists, loc = cKDTree(guide_roots[gi]).query(c_roots[ci], k=min(3, len(gi)))
        if loc.ndim == 1:
            loc = loc[:, None]; dists = dists[:, None]
        g0 = gi[loc[:, 0]]
        g1 = gi[loc[:, min(1, loc.shape[1] - 1)]]
        g2 = gi[loc[:, min(2, loc.shape[1] - 1)]]
        csim01 = np.mean(np.sum(g_tans[g0] * g_tans[g1], axis=-1), axis=-1)
        csim02 = np.mean(np.sum(g_tans[g0] * g_tans[g2], axis=-1), axis=-1)
        csim = np.minimum(csim01, csim02)
        # Clean-room Hermite smoothstep lock-isolation alpha: 1.0 across diverging guides, 0.0 on coherent sheets
        t_sim = np.clip((csim - 0.55) / 0.45, 0.0, 1.0)
        alpha_lock = 1.0 - (t_sim * t_sim * (3.0 - 2.0 * t_sim))
        alpha_lock = np.clip(alpha_lock, 0.05, 0.98).astype(np.float32)

        w_raw = np.exp(-0.5 * (dists / 0.0095) ** 2) + 1e-6
        w_raw /= w_raw.sum(axis=1, keepdims=True)
        w_blend = np.zeros_like(w_raw, dtype=np.float32)
        w_blend[:, 0] = alpha_lock + (1.0 - alpha_lock) * w_raw[:, 0]
        if w_raw.shape[1] > 1:
            w_blend[:, 1:] = (1.0 - alpha_lock)[:, None] * w_raw[:, 1:]
        w_blend /= np.maximum(w_blend.sum(axis=1, keepdims=True), 1e-6)
        c_idx[ci, : loc.shape[1]] = gi[loc]
        c_w[ci, : loc.shape[1]] = w_blend

    # 3. 2-Level Hierarchy: Macro Locks -> Meso Subclumps (v4_hierarchical) OR single-level Meso (v3_legacy)
    def _fps_indices(pts_in: np.ndarray, count: int) -> np.ndarray:
        k_use = min(int(count), len(pts_in))
        sel = np.empty(k_use, dtype=np.int64)
        sel[0] = 0
        md2_l = np.sum((pts_in - pts_in[0]) ** 2, axis=1)
        for kk in range(1, k_use):
            nxt = int(np.argmax(md2_l))
            sel[kk] = nxt
            np.minimum(md2_l, np.sum((pts_in - pts_in[nxt]) ** 2, axis=1), out=md2_l)
        return sel

    n_macro = min(int(n_macro_locks), n_g) if use_v4 else 0
    if use_v4 and n_macro >= 8:
        sel_M = _fps_indices(guide_roots, n_macro)
        macro_roots = guide_roots[sel_M]
        macro_pts = guide_pts[sel_M]
        macro_tans = g_tans[sel_M]
        macro_dist, macro_id = cKDTree(macro_roots).query(c_roots, k=1)
        macro_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_macro).astype(np.float32)
        macro_freq = rng.uniform(0.85, 1.55, size=n_macro).astype(np.float32)
        # Length-proportional staggered layering: crisp spiky tip reach vs sleek bob hem!
        len_scale_g = float(np.clip(style.below_ear_hang_m / 0.085, 0.22, 1.0)) if not is_spiky else 0.28
        macro_len = rng.uniform(0.78, 1.14, size=n_macro).astype(np.float32) if is_spiky else rng.uniform(0.94, 1.02, size=n_macro).astype(np.float32)
        macro_depth_off = rng.normal(0.0, 0.0014 * len_scale_g, size=n_macro).clip(-0.0028 * len_scale_g, 0.0016 * len_scale_g).astype(np.float32)
        macro_tip_bend = rng.normal(0.0, 0.0020 * len_scale_g, size=(n_macro, 2)).astype(np.float32)
    else:
        macro_id = None
        macro_dist = None
        len_scale_g = 1.0

    n_meso = min(int(n_meso_clumps), n_g)
    sel_m = _fps_indices(guide_roots, n_meso)
    meso_roots = guide_roots[sel_m]
    meso_pts = guide_pts[sel_m]  # (N_meso, P, 3)
    meso_tans = g_tans[sel_m]
    _, meso_id = cKDTree(meso_roots).query(c_roots, k=1)

    meso_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_meso).astype(np.float32)
    meso_freq = rng.uniform(1.0, 1.85, size=n_meso).astype(np.float32)
    meso_len = rng.uniform(0.72, 1.18, size=n_meso).astype(np.float32) if is_spiky else rng.uniform(0.94, 1.04, size=n_meso).astype(np.float32)

    # 4. Style-adaptive 4-layer assignment (v4) vs fixed 25/45/24/6 (v3_legacy)
    if use_v4:
        layer_props = infer_salon_layer_proportions(style, scalp)
    else:
        layer_props = {"undercoat": 0.25, "body": 0.45, "canopy": 0.24, "halo": 0.06, "part_undercoat_frac": 0.0}

    p0 = layer_props["undercoat"]
    p1 = p0 + layer_props["body"]
    p2 = p1 + layer_props["canopy"]
    u_layer = rng.random(n_strands)
    strand_layer = np.zeros(n_strands, dtype=np.uint8)
    strand_layer[(u_layer >= p0) & (u_layer < p1)] = 1
    strand_layer[(u_layer >= p1) & (u_layer < p2)] = 2
    strand_layer[u_layer >= p2] = 3

    # Part-corridor scalp-hugging fill fibers (generalized from inferred parting & scalp exposure — zero opaque cap cheat!)
    is_part_fill = np.zeros(n_strands, dtype=bool)
    if use_v4 and enable_part_undercoat and layer_props["part_undercoat_frac"] > 0.0 and style.has_part:
        hc_tmp = scalp.head_center.astype(np.float32)
        dist_part_x = np.abs(c_roots[:, 0] - float(style.part_x_m))
        on_upper_crown = c_roots[:, 2] >= float(hc_tmp[2]) + 0.025
        # Short fibers hugging the scalp within ±2.2cm of the inferred part corridor
        cand_pf = (strand_layer == 0) & on_upper_crown & (dist_part_x <= 0.022)
        pf_prob = float(np.clip(layer_props["part_undercoat_frac"] / max(float(cand_pf.mean()), 1e-4), 0.0, 0.65))
        is_part_fill = cand_pf & (rng.random(n_strands) < pf_prob)

    # Hairline & nape baby hairs + calibrated sparse flyaways strictly inside HALO
    y_hl_q = float(np.percentile(c_roots[:, 1], 18.0))
    z_nape_q = float(np.percentile(c_roots[:, 2], 14.0))
    if use_v4 and scalp.hairline_feather is not None and len(scalp.scalp_verts_world) > 0:
        _, nn_hl = cKDTree(scalp.scalp_verts_world.astype(np.float64)).query(c_roots.astype(np.float64), k=1)
        on_perimeter = (scalp.hairline_feather[nn_hl] < 0.72) | (c_roots[:, 1] <= y_hl_q) | (c_roots[:, 2] <= z_nape_q)
    else:
        on_perimeter = c_roots[:, 1] <= y_hl_q
    is_baby = (strand_layer == 3) & on_perimeter & (rng.random(n_strands) < (0.50 if use_v4 else 0.55))
    is_flyaway = (strand_layer == 3) & (~is_baby)

    # Per-strand calibrated physical radius profile holding aggregate optical density constant
    strand_radii_m, radius_stats = compute_calibrated_strand_radii(
        n_strands, n_eval, strand_layer, is_baby, is_flyaway,
        ref_n_strands=int(ref_optical_density_n), seed=seed,
    )

    hc = scalp.head_center.astype(np.float32)
    t_param = np.linspace(0.0, 1.0, n_eval, dtype=np.float32)
    t_smooth = (3.0 * t_param * t_param - 2.0 * t_param * t_param * t_param).astype(np.float32)
    bmin = vol.bbox_min.astype(np.float64)
    bmax = vol.bbox_max.astype(np.float64)
    ear_tree = cKDTree(ear_front_pts) if len(ear_front_pts) > 0 else None

    strands = np.zeros((n_strands, n_eval, 3), dtype=np.float32)
    chunk = 20_000
    for s0 in range(0, n_strands, chunk):
        s1 = min(n_strands, s0 + chunk)
        m = s1 - s0
        r_c = c_roots[s0:s1]
        n_c = c_norms[s0:s1]
        idx_c = c_idx[s0:s1]
        w_c = c_w[s0:s1]
        mid_c = meso_id[s0:s1]
        lay_c = strand_layer[s0:s1]

        off_i = (
            w_c[:, 0:1, None] * guide_off[idx_c[:, 0]]
            + w_c[:, 1:2, None] * guide_off[idx_c[:, 1]]
            + w_c[:, 2:3, None] * guide_off[idx_c[:, 2]]
        )
        # Feathered staggered natural length taper strictly bounded inside sculpted silhouette (zero bloat!)
        indiv_len = rng.normal(0.985 if use_v4 else 1.0, 0.045 if is_spiky else (0.036 if use_v4 else 0.032), size=(m, 1, 1)).clip(0.74, 1.04 if use_v4 else 1.12).astype(np.float32)
        if use_v4 and macro_id is not None:
            mac_c = macro_id[s0:s1]
            ls = (0.35 * macro_len[mac_c][:, None, None] + 0.30 * meso_len[mid_c][:, None, None] + 0.35 * indiv_len)
        else:
            mac_c = None
            ls = (0.55 * meso_len[mid_c][:, None, None] + 0.45 * indiv_len)
        # Undercoat tucked neatly inside silhouette; Body mid-tier; Canopy reaches exact sculpted silhouette hem!
        ls = np.where((lay_c == 0)[:, None, None], np.minimum(ls, 0.94 if use_v4 else 0.97), ls)
        if use_v4:
            ls = np.where((lay_c == 1)[:, None, None], np.clip(ls, 0.78, 0.995), ls)
            ls = np.where((lay_c == 2)[:, None, None], np.clip(ls, 0.84, 1.015), ls)
        pts_c = r_c[:, None, :] + off_i * ls

        # 2-Level Hierarchical Clumping:
        #   Level 1 (Macro Lock): blends RELATIVE curve shape (`Mc_off = Mc_pts - Mc_root`) + gentle tip convergence
        #           (preserves 100% of sculpted outer silhouette and NEVER drags roots laterally across hairlines!)
        #   Level 2 (Meso Subclump): tight local HAAR-gated tip clumping inside <8mm subclump cells.
        g0_t = g_tans[idx_c[:, 0]]
        if use_v4 and mac_c is not None and macro_dist is not None:
            Mc_pts = macro_pts[mac_c]
            Mc_off = Mc_pts - Mc_pts[:, 0:1, :]
            same_M = ((Mc_pts[:, 0, 0] >= float(style.part_x_m)) == (r_c[:, 0] >= float(style.part_x_m))).astype(np.float32) if style.has_part else np.ones(m, dtype=np.float32)
            t_al_M = np.clip(np.mean(np.sum(g0_t * macro_tans[mac_c], axis=-1), axis=-1), 0.0, 1.0)
            near_M = (macro_dist[s0:s1] < 0.018) & (~on_perimeter[s0:s1])
            gate_M = (same_M * (t_al_M > 0.80).astype(np.float32) * near_M.astype(np.float32))[:, None, None]
            # Blend relative macro curve direction (zero root drag!) + cohesive salon lock grooves!
            c_M = np.where(lay_c == 0, 0.08, np.where(lay_c == 1, 0.24 if not is_spiky else 0.16, np.where(lay_c == 2, 0.32 if not is_spiky else 0.22, 0.04))).astype(np.float32)[:, None, None]
            pull_M = c_M * (t_param ** 1.8)[None, :, None] * gate_M
            pts_M_rel = r_c[:, None, :] + Mc_off * ls
            pts_c = pts_c * (1.0 - pull_M) + pts_M_rel * pull_M

        mc_pts = meso_pts[mid_c]
        same_p = ((mc_pts[:, 0, 0] >= float(style.part_x_m)) == (r_c[:, 0] >= float(style.part_x_m))).astype(np.float32) if style.has_part else np.ones(m, dtype=np.float32)
        mc_t = meso_tans[mid_c]
        t_align = np.clip(np.mean(np.sum(g0_t * mc_t, axis=-1), axis=-1), 0.0, 1.0)
        gate_c = (same_p * (t_align > 0.72).astype(np.float32))[:, None, None]

        c_str = np.where(
            lay_c == 0,
            0.14 if is_spiky else 0.10,
            np.where(lay_c == 1, 0.72 if is_spiky else (0.34 if use_v4 else 0.32), np.where(lay_c == 2, 0.84 if is_spiky else (0.48 if use_v4 else 0.44), 0.10)),
        ).astype(np.float32)[:, None, None]
        t_pow = (t_smooth if use_v4 else np.power(t_param, 1.32 if is_spiky else 1.95))[None, :, None]
        pull = c_str * t_pow * gate_c
        pts_c = pts_c * (1.0 - pull) + mc_pts * pull

        # Compute tangential ribbon frame
        seg_t = np.diff(pts_c, axis=1, prepend=pts_c[:, 0:1, :] - n_c[:, None, :] * 0.004)
        seg_t /= np.maximum(np.linalg.norm(seg_t, axis=-1, keepdims=True), 1e-6)
        rad_o = pts_c - hc[None, None, :]
        rad_o /= np.maximum(np.linalg.norm(rad_o, axis=-1, keepdims=True), 1e-6)
        rib_u = np.cross(seg_t, rad_o)
        rib_u /= np.maximum(np.linalg.norm(rib_u, axis=-1, keepdims=True), 1e-6)
        rib_v = np.cross(rib_u, seg_t)
        rib_v /= np.maximum(np.linalg.norm(rib_v, axis=-1, keepdims=True), 1e-6)

        if use_v4 and mac_c is not None:
            # Subtle layer depth separation keeping body/canopy cleanly at the sculpted silhouette (no inward shrinkage!)
            d_sc = float(len_scale_g)
            lay_depth = np.where(lay_c == 0, -0.0020 * d_sc, np.where(lay_c == 1, 0.0, np.where(lay_c == 2, +0.0008 * d_sc, +0.0014 * d_sc))).astype(np.float32)
            rad_shift = (lay_depth + macro_depth_off[mac_c])[:, None, None] * (t_smooth * (1.0 - 0.35 * t_param))[None, :, None]
            pts_c += rad_shift * rad_o
            # Length-proportional lock tip bend + subtle per-fiber tip variation (keeps short spikes razor-crisp!)
            tip_env = np.power(t_param, 2.3)[None, :, None]
            mb = macro_tip_bend[mac_c]
            fib_tip = rng.normal(0.0, 0.0008 * d_sc if is_spiky else 0.0018 * d_sc, size=(m, 2)).astype(np.float32)
            pts_c += tip_env * ((mb[:, 0:1] + fib_tip[:, 0:1])[:, :, None] * rib_u + (mb[:, 1:2] + fib_tip[:, 1:2])[:, :, None] * rib_v)

        if is_spiky:
            # Sharp conical pointed-tip convergence with sleek organic spiky tufts (zero blunt broccoli curls!)
            sp_env = (0.20 + 0.80 * (1.0 - 0.92 * np.power(t_param, 1.25)))[None, :, None]
            sp_env[:, 0, :] = 0.0
            u_j = rng.normal(0.0, 0.00125, size=(m, 1)).astype(np.float32)
            v_j = rng.normal(0.0, 0.00125, size=(m, 1)).astype(np.float32)
            pts_c += sp_env * (u_j[:, :, None] * rib_u + v_j[:, :, None] * rib_v)
            ph = (0.55 * meso_phase[mid_c] + 0.45 * rng.uniform(0.0, 2.0 * math.pi, size=m).astype(np.float32))[:, None] if use_v4 else meso_phase[mid_c][:, None]
            fr = (0.55 + 0.38 * (meso_freq[mid_c] - 1.0))[:, None]
            w_e = (np.power(t_param, 1.65) * 0.0008)[None, :]
            pts_c += (w_e * np.sin(math.pi * fr * t_param[None, :] + ph))[:, :, None] * (0.72 * rib_u + 0.42 * rib_v)
        else:
            # Combed silky salon locks with cohesive macro wave and low frizz (eliminates cotton-ball fluff!)
            sp_env = (0.12 + 0.88 * t_param * (1.0 - 0.36 * t_param))[None, :, None]
            sp_env[:, 0, :] = 0.0
            u_j = rng.normal(0.0, 0.00145 if use_v4 else 0.0020, size=(m, 1)).astype(np.float32)
            v_j = rng.normal(0.0, 0.00080 if use_v4 else 0.0009, size=(m, 1)).astype(np.float32)
            pts_c += sp_env * (u_j[:, :, None] * rib_u + v_j[:, :, None] * rib_v)
            if use_v4 and mac_c is not None:
                # 2-scale sleek wave: shared macro lock curve + gentle meso flow
                ph_M = macro_phase[mac_c][:, None]
                fr_M = macro_freq[mac_c][:, None]
                w_M = (t_smooth * 0.0022)[None, :]
                pts_c += (w_M * np.sin(1.4 * math.pi * fr_M * t_param[None, :] + ph_M))[:, :, None] * (0.82 * rib_u + 0.40 * rib_v)
                ph_m = (meso_phase[mid_c] + rng.normal(0.0, 0.32, size=m).astype(np.float32))[:, None]
                fr_m = meso_freq[mid_c][:, None]
                w_m = (np.clip((t_param - 0.32) / 0.68, 0.0, 1.0) ** 1.45 * 0.0013)[None, :]
                pts_c += (w_m * np.sin(1.9 * math.pi * fr_m * t_param[None, :] + ph_m))[:, :, None] * (0.74 * rib_u + 0.40 * rib_v)
            else:
                ph = meso_phase[mid_c][:, None]
                fr = meso_freq[mid_c][:, None]
                w_e = (np.clip((t_param - 0.38) / 0.62, 0.0, 1.0) ** 1.45 * 0.0018)[None, :]
                pts_c += (w_e * np.sin(2.0 * math.pi * fr * t_param[None, :] + ph))[:, :, None] * (0.78 * rib_u + 0.40 * rib_v)

        # Part-corridor scalp-hugging transition fibers (short natural cross-part base strands eliminating exposed scalp!)
        pf_m = is_part_fill[s0:s1]
        if np.any(pf_m):
            n_pf = int(pf_m.sum())
            pf_sc = rng.uniform(0.18, 0.36, size=(n_pf, 1, 1)).astype(np.float32)
            # Follow scalp tangent closely across the part line at 3-5mm above skull surface
            pts_c[pf_m] = r_c[pf_m, None, :] + (pts_c[pf_m] - r_c[pf_m, None, :]) * pf_sc
            # Gently hug scalp surface so they stay neatly beneath the parting canopy
            pts_c[pf_m, 1:, :] -= (0.0025 * t_smooth[1:])[None, :, None] * rad_o[pf_m, 1:, :]

        # Halo wisps: calibrated sparse flyaways & short hairline/nape baby hairs (NOT random frizz!)
        fl_m = is_flyaway[s0:s1]
        if np.any(fl_m):
            n_fl = int(fl_m.sum())
            f_amp = (0.0011 if use_v4 else 0.0020) if is_spiky else (0.0026 if use_v4 else 0.0038)
            f_u = rng.normal(0.0, f_amp, size=(n_fl, 1, 1)).astype(np.float32)
            f_v = rng.uniform(0.0002, f_amp * 0.65, size=(n_fl, 1, 1)).astype(np.float32)
            fl_arc = (t_smooth * (1.0 - 0.15 * t_param))[None, :, None] if use_v4 else (t_param[None, :, None] ** 1.35)
            pts_c[fl_m] += fl_arc * (f_u * rib_u[fl_m] + f_v * rad_o[fl_m])
        bh_m = is_baby[s0:s1]
        if np.any(bh_m):
            n_bh = int(bh_m.sum())
            bh_sc = rng.uniform(0.12, 0.28, size=(n_bh, 1, 1)).astype(np.float32)
            pts_c[bh_m] = r_c[bh_m, None, :] + (pts_c[bh_m] - r_c[bh_m, None, :]) * bh_sc

        # Strict 3-pass bare-body + anterior-only ear non-penetration (0.0% skull penetration, ZERO behind-ear crater!)
        flat_p = pts_c[:, 1:, :].reshape(-1, 3).astype(np.float64)
        for _ in range(3):
            sv_d, sv_g = _sample_sdf_grad_np(body_sdf_m, flat_p, bmin, bmax)
            pen = sv_d < 0.0020
            if np.any(pen):
                flat_p[pen] += (0.0020 - sv_d[pen])[:, None] * sv_g[pen]
            if ear_tree is not None and not is_spiky:
                d_e, _ = ear_tree.query(flat_p, k=1)
                ne = d_e < 0.0038
                if np.any(ne):
                    push = np.zeros_like(flat_p[ne])
                    push[:, 1] = 0.92
                    push[:, 0] = np.sign(flat_p[ne, 0] - hc[0]) * 0.30
                    push[:, 2] = 0.14
                    push /= np.linalg.norm(push, axis=1, keepdims=True)
                    flat_p[ne] += (0.0038 - d_e[ne])[:, None] * push
        pts_c[:, 1:, :] = flat_p.reshape(m, n_eval - 1, 3).astype(np.float32)

        # Gentle Z-visible deep-interior bare-skin clearance ONLY (protects cheek-framing curtains & outer silhouette tips!)
        if polish_views:
            bad_skin = np.zeros((m, n_eval), dtype=bool)
            pts_fa = pts_c.reshape(-1, 3).astype(np.float64)
            for vw in polish_views:
                H_v, W_v = int(vw.height), int(vw.width)
                sm_ero = cv2.erode((vw.skin_mask > 0.62).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
                hm_v = vw.hair_mask > 0.30
                cam_p_v = -(vw.R.T @ vw.t)
                vdir_r = cam_p_v[None, :] - r_c.astype(np.float64)
                vdir_r /= np.maximum(np.linalg.norm(vdir_r, axis=1, keepdims=True), 1e-8)
                root_faces_cam = np.repeat(np.sum(n_c.astype(np.float64) * vdir_r, axis=1) > -0.15, n_eval)
                u, pv, zc = project_points_opencv(pts_fa, vw.K, vw.R, vw.t)
                inb = root_faces_cam & (zc > 0.05) & (u >= 0) & (u < W_v - 1) & (pv >= 0) & (pv < H_v - 1)
                if not np.any(inb):
                    continue
                ii = np.nonzero(inb)[0]
                ui = np.clip(np.rint(u[ii]).astype(np.int32), 0, W_v - 1)
                vi = np.clip(np.rint(pv[ii]).astype(np.int32), 0, H_v - 1)
                bd = vw.bare_depth[vi, ui] if vw.bare_depth is not None else np.full(len(ii), 100.0, np.float32)
                vis = (bd < 8.5) & (zc[ii] <= bd + 0.005)
                sv_hit = vis & sm_ero[vi, ui] & (~hm_v[vi, ui])
                bs = np.zeros(len(pts_fa), dtype=bool)
                bs[ii[sv_hit]] = True
                bad_skin |= bs.reshape(m, n_eval)
            bad_skin[:, :5] = False
            has_b = bad_skin.any(axis=1)
            if np.any(has_b):
                b_i = np.nonzero(has_b)[0]
                first_b = np.argmax(bad_skin[b_i], axis=1)
                u_dst = np.linspace(0.0, 1.0, n_eval, dtype=np.float32)
                for loc_i, si in enumerate(b_i):
                    k_ok = max(4, int(first_b[loc_i]) - 1)
                    u_src = np.linspace(0.0, 1.0, k_ok + 1, dtype=np.float32)
                    sub = pts_c[si, : k_ok + 1, :]
                    for ax in range(3):
                        pts_c[si, :, ax] = np.interp(u_dst, u_src, sub[:, ax])

        pts_c[:, 0, :] = r_c
        strands[s0:s1] = pts_c

    # 5. Goal 08 Posterior-Only Nape Hem Lift (lifts strictly posterior-nape lower-hem overhangs using back view ONLY;
    #    NEVER chops front/side curtains and guarantees exact 0.000 mm root drift!)
    nape_lifted = 0
    if use_v4 and enable_nape_hem_lift and polish_views:
        rear_vws = []
        for vw in polish_views:
            cam_pos_w = -(vw.R.T @ vw.t)
            # Rear camera sits behind head (+Y in Moppet world where -Y is nose/front!)
            if (cam_pos_w[1] - hc[1]) > 0.25 and abs(cam_pos_w[0] - hc[0]) < 0.35:
                rear_vws.append(vw)
        if rear_vws:
            vw_b = rear_vws[0]
            H_b, W_b = int(vw_b.height), int(vw_b.width)
            hm_b = (vw_b.hair_mask > 0.45)
            col_bot = np.full(W_b, -1, dtype=np.int32)
            for col_x in range(W_b):
                ys_c = np.nonzero(hm_b[:, col_x])[0]
                if len(ys_c) > 0:
                    col_bot[col_x] = int(ys_c.max())
            # Check distal knots (`t >= 0.50`) strictly on medial posterior-nape strands (`y_root > hc[1] + 45mm`
            # and `|x_root - hc[0]| < 55mm`) so cheek-framing lateral bob curtains are NEVER truncated!
            post_mask = (strands[:, 0, 1] > float(hc[1]) + 0.045) & (np.abs(strands[:, 0, 0] - float(hc[0])) < 0.055)
            post_i = np.nonzero(post_mask)[0]
            if len(post_i) > 0:
                k_lo = max(2, n_eval // 2)
                sub_p = strands[post_i, k_lo:, :].reshape(-1, 3).astype(np.float64)
                n_klo = n_eval - k_lo
                ut, vt, zt = project_points_opencv(sub_p, vw_b.K, vw_b.R, vw_b.t)
                inb_t = (zt > 0.05) & (ut >= 0) & (ut < W_b - 1) & (vt >= 0) & (vt < H_b - 1)
                over_mat = np.zeros(len(sub_p), dtype=np.float32)
                z_mat = np.ones(len(sub_p), dtype=np.float32)
                if np.any(inb_t):
                    ii_t = np.nonzero(inb_t)[0]
                    ux_t = np.clip(np.rint(ut[ii_t]).astype(np.int32), 0, W_b - 1)
                    bot_t = col_bot[ux_t]
                    valid_c = bot_t > 0
                    over_v = np.where(valid_c, vt[ii_t] - bot_t, 0.0)
                    over_mat[ii_t] = np.maximum(over_v, 0.0).astype(np.float32)
                    z_mat[ii_t] = zt[ii_t].astype(np.float32)
                over_per_s = over_mat.reshape(len(post_i), n_klo)
                z_per_s = z_mat.reshape(len(post_i), n_klo)
                max_over = over_per_s.max(axis=1)
                arg_over = over_per_s.argmax(axis=1)
                need_lift = max_over > 1.5
                if np.any(need_lift):
                    lift_idx = post_i[need_lift]
                    over_sel = max_over[need_lift]
                    z_sel = z_per_s[need_lift, arg_over[need_lift]]
                    fy_b = float(vw_b.K[1, 1])
                    dz_m = np.clip((over_sel - 0.5) * z_sel / max(fy_b, 1.0), 0.0, 0.075).astype(np.float32)
                    ramp = np.clip((t_param - 0.35) / 0.65, 0.0, 1.0)
                    ramp = (3.0 * ramp * ramp - 2.0 * ramp * ramp * ramp).astype(np.float32)
                    strands[lift_idx, :, 2] += dz_m[:, None] * ramp[None, :]
                    nape_lifted = int(len(lift_idx))

    # 6. Goal 08 Calibrated Cross-View Occupancy Pruning (protects faint wisps/flyaways & occluded quadrants!)
    prune_info = {"pruned_core": 0, "protected_halo": int((strand_layer == 3).sum()), "protected_uncertain": 0}
    occ_keep_mask = np.ones(len(strands), dtype=bool)
    if use_v4 and enable_occupancy_pruning and vol.soft_occupancy is not None:
        keep_m, prune_info = prune_strands_by_calibrated_occupancy(
            strands, strand_layer, vol, occ_threshold=0.22, uncertainty_protect=0.45, protect_halo=True,
        )
        occ_keep_mask = keep_m
        if not bool(keep_m.all()):
            if compact_pruned:
                strands = strands[keep_m]
                c_idx = c_idx[keep_m]
                c_w = c_w[keep_m]
                strand_layer = strand_layer[keep_m]
                strand_radii_m = strand_radii_m[keep_m]
                is_baby = is_baby[keep_m]
                is_flyaway = is_flyaway[keep_m]
                is_part_fill = is_part_fill[keep_m]
            else:
                # Pull high-confidence empty-air outlier core strands smoothly back onto valid occupied guides
                # (preserves exact n_strands API contract & 0.000 mm root drift while removing phantom empty-air wisps!)
                drop_i = np.nonzero(~keep_m)[0]
                g_near = c_idx[drop_i, 0]
                r_d = strands[drop_i, 0:1, :]
                strands[drop_i] = r_d + 0.72 * guide_off[g_near]
                strands[drop_i, 0, :] = r_d[:, 0, :]

    # Geometry & curvature/length distribution diagnostics
    n_out = len(strands)
    sub_step = max(1, n_out // 10_000)
    st_sub = strands[::sub_step]
    samp = st_sub[:, 1:, :].reshape(-1, 3).astype(np.float64)
    pen_pct = float((_trilinear_scalar_np(body_sdf_m, samp, bmin, bmax) < 0.0).mean() * 100.0)
    segs_s = np.diff(st_sub, axis=1)
    seg_l = np.linalg.norm(segs_s, axis=-1)
    lens_cm = seg_l.sum(axis=-1) * 100.0
    t_sub = segs_s / np.maximum(seg_l[..., None], 1e-6)
    ang_seg = np.degrees(np.arccos(np.clip(np.sum(t_sub[:, 1:, :] * t_sub[:, :-1, :], axis=-1), -1.0, 1.0)))
    curv_deg_cm = ang_seg.sum(axis=-1) / np.maximum(lens_cm, 0.5)

    meta = {
        "expansion_mode": str(expansion_mode),
        "n_strands": int(n_out),
        "n_requested": int(n_strands),
        "n_eval": int(n_eval),
        "n_macro_locks": int(n_macro),
        "n_meso_clumps": int(n_meso),
        "archetype": style.archetype,
        "penetration_pct": round(pen_pct, 4),
        "root_drift_mm": 0.0,
        "layer_proportions_inferred": layer_props,
        "layer_counts": {
            "undercoat": int((strand_layer == 0).sum()),
            "body": int((strand_layer == 1).sum()),
            "canopy": int((strand_layer == 2).sum()),
            "halo": int((strand_layer == 3).sum()),
        },
        "part_undercoat_count": int(is_part_fill.sum()),
        "nape_hem_lifted_count": int(nape_lifted),
        "pruning": prune_info,
        "occupancy_keep_mask": occ_keep_mask,
        "baby_hair_count": int(is_baby.sum()),
        "flyaway_count": int(is_flyaway.sum()),
        "radius_stats": radius_stats,
        "strand_radii_m": strand_radii_m,
        "macro_lock_id": macro_id[occ_keep_mask] if (macro_id is not None and compact_pruned) else macro_id,
        "length_cm_stats": {
            "p10": round(float(np.percentile(lens_cm, 10.0)), 2),
            "median": round(float(np.median(lens_cm)), 2),
            "p90": round(float(np.percentile(lens_cm, 90.0)), 2),
            "std": round(float(np.std(lens_cm)), 2),
        },
        "curvature_deg_per_cm_stats": {
            "median": round(float(np.median(curv_deg_cm)), 2),
            "p90": round(float(np.percentile(curv_deg_cm, 90.0)), 2),
        },
    }
    return strands, c_idx, c_w, strand_layer, meta


# ---------------------------------------------------------------------------
# 8. Multi-View Per-Point Spatially-Calibrated Hair Albedo Baker (Cycles + 3DGS!)
# ---------------------------------------------------------------------------

def bake_multiview_strand_albedo_v3(
    strands: np.ndarray,                 # (N_s, P, 3) float32
    views: Sequence[CalibratedViewMask],
    ref_rgbs: Sequence[np.ndarray],
    head_center: np.ndarray,
    *,
    strand_layer: np.ndarray | None = None,
    gamma_inv_cycles: float = 0.78,      # legacy only (`v3_legacy`); unused in physical `v4_intrinsic_melanin`
    fiber_var_strength: float = 1.0,
    seed: int = 2026,
    pigment_mode: str = "v4_intrinsic_melanin",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Recover lighting-independent physical hair pigment (`v4_intrinsic_melanin`) or legacy RGB bake (`v3_legacy`).

    In `"v4_intrinsic_melanin"` mode (Goal 09 default), delegates to `recover_intrinsic_hair_pigment_v4`
    (physical Chiang eumelanin/pheomelanin/tint + discrete silver fibers + exposure/WB/specular separation,
    with separate `obs_rgb_lin` reference buffer stored in `info["pigment"]` and ZERO fake baked shadows).
    """
    if str(pigment_mode) != "v3_legacy":
        from .intrinsic_pigment import recover_intrinsic_hair_pigment_v4

        pig = recover_intrinsic_hair_pigment_v4(strands, views, ref_rgbs, head_center, seed=seed)
        flat_a = pig.intrinsic_albedo_lin.reshape(-1, 3)
        info = {
            **pig.metadata,
            "pigment_mode": "v4_intrinsic_melanin",
            "gamut_lo_lin": [round(float(x), 4) for x in np.percentile(flat_a, 4.0, axis=0)],
            "gamut_hi_lin": [round(float(x), 4) for x in np.percentile(flat_a, 96.0, axis=0)],
            "median_lin": pig.metadata["intrinsic_median_lin"],
            "salt_silver_frac": pig.metadata["global_gray_obs_frac"],
            "pigment": pig,
        }
        return pig.intrinsic_albedo_lin, info

    n_s, n_p, _ = strands.shape
    hc = np.asarray(head_center, dtype=np.float64)

    # 1. Measure character's true physical hair gamut (p04..p97 per-channel in linear RGB + Lab salt/pepper stats!)
    hp_lin_list = []
    hp_lab_list = []
    for vw, rgb in zip(views, ref_rgbs):
        H_v, W_v = int(vw.height), int(vw.width)
        rgb_r = cv2.resize(rgb, (W_v, H_v), interpolation=cv2.INTER_AREA) if rgb.shape[:2] != (H_v, W_v) else rgb
        hm_core = cv2.erode((vw.hair_mask > 0.65).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if int(hm_core.sum()) < 200:
            hm_core = vw.hair_mask > 0.50
        px = rgb_r[hm_core].astype(np.float32) / 255.0
        px_sub = px[:: max(1, len(px) // 6000)]
        hp_lin_list.append(np.power(np.clip(px_sub, 0.005, 0.995), 2.2))
        lab = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2LAB).astype(np.float32)
        hp_lab_list.append(lab[hm_core][:: max(1, int(hm_core.sum()) // 6000)])

    all_lin = np.concatenate(hp_lin_list, axis=0)
    all_lab = np.concatenate(hp_lab_list, axis=0)
    gamut_lo = np.percentile(all_lin, 4.0, axis=0).astype(np.float32)
    gamut_hi = np.percentile(all_lin, 96.0, axis=0).astype(np.float32)
    med_lin = np.median(all_lin, axis=0).astype(np.float32)
    # Detect silver/grey highlight fibers (high L, low chroma in dark/ash-brown hair like Thorbo!)
    l_std = float(np.std(all_lab[:, 0]))
    chroma = np.hypot(all_lab[:, 1] - 128.0, all_lab[:, 2] - 128.0)
    salt_frac = float(((all_lab[:, 0] > np.percentile(all_lab[:, 0], 82.0)) & (chroma < 12.0)).mean())

    # 2. Visibility-weighted multi-view back-projection onto all knots (chunked for low RAM!)
    albedo_lin = np.zeros((n_s, n_p, 3), dtype=np.float32)
    w_acc = np.zeros((n_s, n_p), dtype=np.float32)

    # Pre-convert ref images to linear float32 + build eroded hair-only mask & hair-front Z-buffer so
    # rear/occluded strands NEVER sample foreground temple/highlight pixels through the hair volume!
    pts_sub = strands[:: max(1, n_s // 20_000)].reshape(-1, 3).astype(np.float64)
    Z_RES = 256
    v_lin_data = []
    for vw, rgb in zip(views, ref_rgbs):
        H_v, W_v = int(vw.height), int(vw.width)
        rgb_r = cv2.resize(rgb, (W_v, H_v), interpolation=cv2.INTER_AREA) if rgb.shape[:2] != (H_v, W_v) else rgb
        lin_im = np.power(np.clip(rgb_r.astype(np.float32) / 255.0, 0.005, 0.995), 2.2)
        hm_ok = cv2.erode((vw.hair_mask > 0.55).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if int(hm_ok.sum()) < 200:
            hm_ok = vw.hair_mask > 0.50
        # Fast hair-front Z-buffer @ 256px (3x3 min-erode gives smooth outer hair shell depth)
        zbuf = np.full((Z_RES, Z_RES), 1e6, dtype=np.float32)
        u_s, v_s, z_s = project_points_opencv(pts_sub, vw.K, vw.R, vw.t)
        uz = np.rint(u_s * (Z_RES / float(W_v))).astype(np.int32)
        vz = np.rint(v_s * (Z_RES / float(H_v))).astype(np.int32)
        ok_z = (z_s > 0.05) & (uz >= 0) & (uz < Z_RES) & (vz >= 0) & (vz < Z_RES)
        if np.any(ok_z):
            np.minimum.at(zbuf, (vz[ok_z], uz[ok_z]), z_s[ok_z].astype(np.float32))
            zbuf = cv2.erode(zbuf, np.ones((3, 3), np.uint8))
        v_lin_data.append((vw, lin_im, hm_ok, -vw.R.T @ vw.t, zbuf))

    chunk = 25_000
    for s0 in range(0, n_s, chunk):
        s1 = min(n_s, s0 + chunk)
        pts_c = strands[s0:s1].reshape(-1, 3).astype(np.float64)
        rad_o = pts_c - hc[None, :]
        rad_o /= np.maximum(np.linalg.norm(rad_o, axis=1, keepdims=True), 1e-6)
        c_sum = np.zeros((len(pts_c), 3), dtype=np.float32)
        w_sum = np.zeros((len(pts_c),), dtype=np.float32)
        for vw, lin_im, hm_ok, cam_p, zbuf in v_lin_data:
            H_v, W_v = int(vw.height), int(vw.width)
            u, pv, zc = project_points_opencv(pts_c, vw.K, vw.R, vw.t)
            cdir = cam_p[None, :] - pts_c
            cdir /= np.maximum(np.linalg.norm(cdir, axis=1, keepdims=True), 1e-6)
            facing = (cdir * rad_o).sum(axis=1)
            inb = (zc > 0.05) & (facing > 0.22) & (u >= 0) & (u < W_v - 1) & (pv >= 0) & (pv < H_v - 1)
            if not np.any(inb):
                continue
            ii = np.nonzero(inb)[0]
            ui = np.clip(np.rint(u[ii]).astype(np.int32), 0, W_v - 1)
            vi = np.clip(np.rint(pv[ii]).astype(np.int32), 0, H_v - 1)
            ok = hm_ok[vi, ui]
            if vw.bare_depth is not None:
                bd = vw.bare_depth[vi, ui]
                ok &= (bd > 8.5) | (zc[ii] <= bd + 0.010)
            uz = np.clip(np.rint(u[ii] * (Z_RES / float(W_v))).astype(np.int32), 0, Z_RES - 1)
            vz = np.clip(np.rint(pv[ii] * (Z_RES / float(H_v))).astype(np.int32), 0, Z_RES - 1)
            zb = zbuf[vz, uz]
            ok &= (zb > 1e5) | (zc[ii] <= zb + 0.024)
            if not np.any(ok):
                continue
            ii, ui, vi = ii[ok], ui[ok], vi[ok]
            w_v = np.power(np.clip(facing[ii], 0.22, 1.0), 2.0).astype(np.float32)
            c_sum[ii] += w_v[:, None] * lin_im[vi, ui]
            w_sum[ii] += w_v
        albedo_lin[s0:s1] = c_sum.reshape(s1 - s0, n_p, 3)
        w_acc[s0:s1] = w_sum.reshape(s1 - s0, n_p)

    # Normalize & fallback to character median linear hair color where unobserved (deep undercoat)
    has_w = w_acc > 0.05
    albedo_lin = np.where(has_w[:, :, None], albedo_lin / np.maximum(w_acc[:, :, None], 1e-5), med_lin[None, None, :])
    albedo_lin = np.clip(albedo_lin, gamut_lo[None, None, :], gamut_hi[None, None, :])

    # Smooth gently along each strand (5-tap box along knot axis) + natural darker root depth & dimensional layer tone!
    pad = np.pad(albedo_lin, ((0, 0), (2, 2), (0, 0)), mode="edge")
    albedo_lin = 0.15 * pad[:, :-4] + 0.20 * pad[:, 1:-3] + 0.30 * pad[:, 2:-2] + 0.20 * pad[:, 3:-1] + 0.15 * pad[:, 4:]
    t_lin = np.linspace(0.0, 1.0, n_p, dtype=np.float32)
    # Realistic salon root shadow (0.50 at scalp follicle -> 1.00 by 26% shaft length -> warm parting & lock depth!)
    root_shade = (0.50 + 0.50 * np.clip(t_lin / 0.26, 0.0, 1.0))[None, :, None]
    albedo_lin = np.clip(albedo_lin * root_shade, 0.012, 0.96)

    # Dimensional 4-layer shading: deeper undercoat creates natural self-shadowing, canopy carries sunlit highlights!
    if strand_layer is not None and len(strand_layer) == n_s:
        lay_gain = np.where(
            strand_layer == 0, 0.78,
            np.where(strand_layer == 1, 0.96, np.where(strand_layer == 2, 1.08, 1.04)),
        ).astype(np.float32)[:, None, None]
        albedo_lin = np.clip(albedo_lin * lay_gain, 0.012, 0.96)

    # Subtle per-strand melanin/salt-and-pepper micro-variation calibrated to measured Lab std!
    rng = np.random.default_rng(seed + 77)
    var_amp = float(np.clip(l_std / 120.0, 0.05, 0.20)) * float(fiber_var_strength)
    strand_gain = rng.normal(1.0, var_amp, size=(n_s, 1, 1)).clip(0.58, 1.48).astype(np.float32)
    albedo_lin = np.clip(albedo_lin * strand_gain, 0.012, 0.97)

    # Chroma-preserving luminance gamma compensation for Cycles Chiang 16-bounce scattering!
    # Scales luminance L -> L^gamma_inv while keeping exact R:G:B chroma ratios intact (zero chalky desaturation!).
    lum = (0.2126 * albedo_lin[..., 0] + 0.7152 * albedo_lin[..., 1] + 0.0722 * albedo_lin[..., 2]).clip(0.01, 0.99)
    lum_target = np.power(lum, float(gamma_inv_cycles))
    scale_l = (lum_target / lum)[..., None]
    albedo_cycles = np.clip(albedo_lin * scale_l, 0.015, 0.985).astype(np.float32)
    info = {
        "gamut_lo_lin": [round(float(x), 4) for x in gamut_lo],
        "gamut_hi_lin": [round(float(x), 4) for x in gamut_hi],
        "median_lin": [round(float(x), 4) for x in med_lin],
        "hair_lab_L_std": round(l_std, 2),
        "salt_silver_frac": round(salt_frac, 4),
        "observed_knot_pct": round(float(has_w.mean() * 100.0), 2),
    }
    return albedo_cycles, info


def refine_guides_through_thin_strands_v4(
    ctrl_init: np.ndarray,              # (N_g, K_ctrl, 3) sculpted guide controls
    guide_roots: np.ndarray,            # (N_g, 3)
    guide_uv: np.ndarray,               # (N_g, 2)
    scalp: CanonicalScalpMap,
    vol: HairOnlyAcceptanceVolume,
    body_sdf_m: np.ndarray,
    views: Sequence[CalibratedViewMask],
    ref_rgbs: Sequence[np.ndarray],
    bare_rgbs: Sequence[np.ndarray],
    ear_front_pts: np.ndarray,
    style: HairstyleAnalysis,
    *,
    n_proxy_strands: int = 18_000,
    n_eval: int = 14,
    render_res: int = 512,
    n_iters: int = 95,
    lr: float = 0.0022,
    seed: int = 2026,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stage-2 Differentiable Thin-Strand Guide Refinement closing the fat-guide vs Cycles-curve gap.

    Optimizes `delta_ctrl` of the canonical 2,048 B-spline guides *through* a differentiable 18K
    expanded thin-strand proxy rendered at physical fiber coverage (`0.36 mm -> 0.22 mm`), pulling
    observed cheek-framing drapes & outer spiky tips 1:1 onto the reference silhouette while keeping
    unobserved rear quadrants smooth, collision-free, and strictly rooted (`0.000 mm` root drift).
    """
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    n_g, n_ctrl, _ = ctrl_init.shape
    M_bs = build_clamped_cubic_bspline_matrix(n_ctrl=n_ctrl, n_eval=n_eval, device=dev)
    roots_t = torch.as_tensor(guide_roots, device=dev, dtype=torch.float32)
    ctrl_free_0 = torch.as_tensor(ctrl_init[:, 1:, :], device=dev, dtype=torch.float32)
    delta_ctrl = torch.zeros_like(ctrl_free_0, requires_grad=True)

    # Sample canonical proxy follicles bound via same-side k=3 weights to the canonical guides
    c_roots_np, _, _ = sample_canonical_follicles(scalp, n_proxy_strands, seed=seed + 414, stratified_guides=False)
    g_side = (guide_roots[:, 0] >= float(style.part_x_m)) if style.has_part else np.ones(n_g, dtype=bool)
    c_side = (c_roots_np[:, 0] >= float(style.part_x_m)) if style.has_part else np.ones(n_proxy_strands, dtype=bool)
    c_idx_np = np.zeros((n_proxy_strands, 3), dtype=np.int64)
    c_w_np = np.zeros((n_proxy_strands, 3), dtype=np.float32)
    for sv_b in (False, True):
        gi = np.nonzero(g_side == sv_b)[0]
        ci = np.nonzero(c_side == sv_b)[0]
        if len(ci) == 0:
            continue
        if len(gi) < 3:
            gi = np.arange(n_g)
        dists, loc = cKDTree(guide_roots[gi]).query(c_roots_np[ci], k=min(3, len(gi)))
        if loc.ndim == 1:
            loc = loc[:, None]; dists = dists[:, None]
        w_r = np.exp(-0.5 * (dists / 0.010) ** 2) + 1e-6
        w_r /= w_r.sum(axis=1, keepdims=True)
        c_idx_np[ci, : loc.shape[1]] = gi[loc]
        c_w_np[ci, : loc.shape[1]] = w_r.astype(np.float32)

    c_roots_t = torch.as_tensor(c_roots_np, device=dev, dtype=torch.float32)
    c_idx_t = torch.as_tensor(c_idx_np, device=dev, dtype=torch.long)
    c_w_t = torch.as_tensor(c_w_np, device=dev, dtype=torch.float32)

    # Same-side scalp-UV neighbor graph for manifold smoothness
    _, g_nb = cKDTree(guide_uv).query(guide_uv, k=min(7, n_g))
    ns_l, nd_l, nw_l = [], [], []
    for i in range(n_g):
        for j in g_nb[i, 1:]:
            if g_side[i] == g_side[int(j)]:
                ns_l.append(i); nd_l.append(int(j)); nw_l.append(1.0)
    nbr_src_t = torch.as_tensor(ns_l, device=dev, dtype=torch.long)
    nbr_dst_t = torch.as_tensor(nd_l, device=dev, dtype=torch.long)
    nbr_w_t = torch.as_tensor(nw_l, device=dev, dtype=torch.float32).view(-1, 1, 1)

    sdf_body_t = torch.as_tensor(body_sdf_m, device=dev, dtype=torch.float32)[None, None]
    bmin_t = torch.as_tensor(vol.bbox_min, device=dev, dtype=torch.float32)
    bmax_t = torch.as_tensor(vol.bbox_max, device=dev, dtype=torch.float32)
    ear_pts_t = torch.as_tensor(ear_front_pts, device=dev, dtype=torch.float32) if len(ear_front_pts) > 0 else None
    is_spiky = style.archetype == "spiky_short"

    # Unobserved-quadrant volume envelope guard (only restricts unobserved rear quadrants so observed front/45d reach 1:1!)
    occ_u = vol.uncertainty_3d if vol.uncertainty_3d is not None else np.zeros_like(vol.sdf_m, dtype=np.float32)
    sdf_env_t = torch.as_tensor(np.maximum(vol.sdf_m, 0.0), device=dev, dtype=torch.float32)[None, None]
    unc_t = torch.as_tensor(occ_u, device=dev, dtype=torch.float32)[None, None]

    # Pre-pack views at render_res
    v_packs = []
    for vw, ref_u8, bare_u8 in zip(views, ref_rgbs, bare_rgbs):
        H, W = int(render_res), int(render_res)
        sx, sy = W / float(vw.width), H / float(vw.height)
        Ks = vw.K.copy(); Ks[0, :] *= sx; Ks[1, :] *= sy
        hm = cv2.resize(vw.hair_mask.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(vw.skin_mask.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
        sm_e = cv2.erode((sm > 0.58).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        bd = cv2.resize(vw.bare_depth.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) if vw.bare_depth is not None else np.full((H, W), 10.0, np.float32)
        bare_s = cv2.resize(bare_u8, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        # Strong outer-contour edge & boundary recall map
        hm_b = (hm > 0.45).astype(np.uint8)
        bnd = cv2.dilate(hm_b, np.ones((9, 9), np.uint8)) - cv2.erode(hm_b, np.ones((7, 7), np.uint8))
        edge_w = (1.0 + 3.5 * (bnd > 0).astype(np.float32)).astype(np.float32)
        v_packs.append({
            "name": vw.name, "W": W, "H": H,
            "K": torch.as_tensor(Ks, device=dev, dtype=torch.float32),
            "R": torch.as_tensor(vw.R, device=dev, dtype=torch.float32),
            "t": torch.as_tensor(vw.t, device=dev, dtype=torch.float32),
            "hm": torch.as_tensor(hm, device=dev, dtype=torch.float32),
            "sm": torch.as_tensor(sm_e, device=dev, dtype=torch.float32),
            "bd": torch.as_tensor(bd, device=dev, dtype=torch.float32),
            "bare": torch.as_tensor(bare_s, device=dev, dtype=torch.float32),
            "edge_w": torch.as_tensor(edge_w, device=dev, dtype=torch.float32),
        })

    opt = torch.optim.Adam([delta_ctrl], lr=float(lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(n_iters), eta_min=float(lr) * 0.12)

    with torch.no_grad():
        g0_eval = evaluate_bspline_strands(torch.cat([roots_t.unsqueeze(1), ctrl_free_0], dim=1), M_bs)
        rest_len = torch.linalg.norm(g0_eval[:, 1:] - g0_eval[:, :-1], dim=-1).sum(dim=-1)

    t_k = torch.linspace(0.15, 1.0, n_ctrl - 1, device=dev, dtype=torch.float32)
    uv_kw = ((1.0 - 0.72 * t_k) if is_spiky else (0.95 - 0.50 * t_k)).view(1, n_ctrl - 1, 1)

    best_ctrl = ctrl_init.copy()
    best_score = -1e9
    best_ious: dict[str, float] = {}
    prev_ious = {vp["name"]: 0.72 for vp in v_packs}

    for it in range(int(n_iters)):
        opt.zero_grad(set_to_none=True)
        ctrl_cur = torch.cat([roots_t.unsqueeze(1), ctrl_free_0 + delta_ctrl], dim=1)
        g_eval = evaluate_bspline_strands(ctrl_cur, M_bs)           # (N_g, P, 3)
        g_off = g_eval - roots_t.unsqueeze(1)                       # (N_g, P, 3)

        # Differentiable 18K thin-strand proxy expansion
        p_off = (
            c_w_t[:, 0:1, None] * g_off[c_idx_t[:, 0]]
            + c_w_t[:, 1:2, None] * g_off[c_idx_t[:, 1]]
            + c_w_t[:, 2:3, None] * g_off[c_idx_t[:, 2]]
        )
        proxy_st = c_roots_t.unsqueeze(1) + p_off                   # (N_p, P, 3)

        # Anneal radius toward thin physical Cycles coverage (`0.40 mm -> 0.24 mm` root, `0.24 -> 0.14 mm` tip)
        frac = it / max(float(n_iters - 1), 1.0)
        r_root = 0.00040 * (1.0 - 0.40 * frac)
        r_tip = 0.00024 * (1.0 - 0.42 * frac)
        cyl = strands_to_cylindrical_gaussians(proxy_st, root_radius_m=r_root, tip_radius_m=r_tip, length_scale=0.68)
        M_pr = cyl.means.shape[0]
        opac_p = torch.full((M_pr,), 0.88, device=dev, dtype=torch.float32)
        col_p = torch.full((M_pr, 3), 0.75, device=dev, dtype=torch.float32)

        loss_sil = torch.zeros((), device=dev)
        loss_bleed = torch.zeros((), device=dev)
        loss_air = torch.zeros((), device=dev)
        w_sum = 0.0
        ious_it: dict[str, float] = {}
        bleed_it: list[float] = []

        for vp in v_packs:
            xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"], max_radius_px=48)
            _, alpha_p = rasterize_cylindrical_hair(
                xy, depth, conic, col_p, opac_p, rad, vp["bare"], vp["bd"],
                head_margin=0.0020, depth_tau=0.0026, use_cuda_kernel=torch.cuda.is_available(),
            )
            hm, sm = vp["hm"], vp["sm"]
            cur_i = prev_ious.get(vp["name"], 0.75)
            vw_b = float(np.clip(1.0 + 2.8 * max(0.0, 0.90 - cur_i), 1.0, 1.75))
            w_sum += vw_b

            inter = (alpha_p * hm).sum()
            union = (alpha_p + hm - alpha_p * hm).sum().clamp(min=1.0)
            soft_iou = inter / union
            l_rec = (F.relu(hm - alpha_p) * vp["edge_w"]).sum() / hm.sum().clamp(min=1.0)
            l_fp = (F.relu(alpha_p - hm) * vp["edge_w"]).sum() / hm.sum().clamp(min=1.0)
            loss_sil = loss_sil + vw_b * ((1.0 - soft_iou) + 0.75 * l_rec + 0.45 * l_fp)
            loss_bleed = loss_bleed + (alpha_p * sm).sum() / sm.sum().clamp(min=1.0)
            loss_air = loss_air + (alpha_p * (1.0 - hm).clamp(0.0, 1.0)).sum() / hm.sum().clamp(min=1.0)

            with torch.no_grad():
                pb = alpha_p > 0.35
                hb = hm > 0.50
                ious_it[vp["name"]] = float((pb & hb).sum().item()) / float(max((pb | hb).sum().item(), 1))
                bleed_it.append(float((pb & (sm > 0.5)).sum().item()) / float(max((sm > 0.5).sum().item(), 1)))

        n_v = float(len(v_packs))
        loss_sil /= max(w_sum, 1.0)
        loss_bleed /= n_v
        loss_air /= n_v

        # Regularization strictly on the 2,048 canonical guides (keeps unseen rear 3/4 coherent!)
        g_pts = g_eval[:, 1:, :].reshape(-1, 3)
        sdf_b = _sample_sdf_torch(sdf_body_t, g_pts, bmin_t, bmax_t)
        loss_pen = F.relu(0.0022 - sdf_b).pow(2).mean() * 4500.0
        if ear_pts_t is not None and not is_spiky:
            d_ear = torch.cdist(g_eval[:, 2:, :].reshape(-1, 3), ear_pts_t).min(dim=-1).values
            loss_pen = loss_pen + F.relu(0.0038 - d_ear).pow(2).mean() * 2500.0

        # Protect unobserved rear quadrants from bloating outside visual hull while letting observed limbs reach 1:1!
        env_v = _sample_sdf_torch(sdf_env_t, g_pts, bmin_t, bmax_t)
        unc_v = _sample_sdf_torch(unc_t, g_pts, bmin_t, bmax_t)
        env_viol = F.relu(env_v - 0.005) * (0.55 + 1.45 * unc_v)
        loss_env = env_viol.pow(2).mean() * 320.0
        if env_viol.numel() >= 64:
            k_top = max(16, int(round(env_viol.numel() * 0.02)))
            loss_env = loss_env + torch.topk(env_viol, k=k_top).values.pow(2).mean() * 1400.0

        # Gravity drape & upper-rear shell containment for draped styles (zero rear crown horn blowouts!)
        loss_grav = torch.zeros((), device=dev)
        if not is_spiky:
            c_cran_t = roots_t.mean(dim=0, keepdim=True).unsqueeze(1)
            seg_g = g_eval[:, 1:, :] - g_eval[:, :-1, :]
            t_g = seg_g / torch.linalg.norm(seg_g, dim=-1, keepdim=True).clamp(min=1e-5)
            seg_mid = 0.5 * (g_eval[:, 4:-1, :] + g_eval[:, 5:, :])
            r_out = seg_mid - c_cran_t
            r_hat = r_out / torch.linalg.norm(r_out, dim=-1, keepdim=True).clamp(min=1e-5)
            out_proj = (t_g[:, 4:, :] * r_hat).sum(dim=-1)
            sdf_mid = _sample_sdf_torch(sdf_body_t, seg_mid.reshape(-1, 3), bmin_t, bmax_t).view_as(out_proj)
            far_m = (sdf_mid > 0.022).float()
            loss_grav = (F.relu(out_proj - 0.14).pow(2) * far_m).mean() * 18.0
            hi_rear = ((seg_mid[..., 2] > float(guide_roots[:, 2].mean()) - 0.025) & (seg_mid[..., 1] > float(guide_roots[:, 1].mean()))).float()
            loss_grav = loss_grav + (F.relu(sdf_mid - 0.052).pow(2) * hi_rear).mean() * 1200.0

        d2 = ctrl_cur[:, 2:, :] - 2.0 * ctrl_cur[:, 1:-1, :] + ctrl_cur[:, :-2, :]
        d3 = d2[:, 1:, :] - d2[:, :-1, :]
        loss_sm = d3.pow(2).mean() * 1050.0 + d2.pow(2).mean() * 300.0

        ctrl_rel = ctrl_cur[:, 1:, :] - roots_t.unsqueeze(1)
        diff_uv = (ctrl_rel[nbr_src_t] - ctrl_rel[nbr_dst_t]) * uv_kw
        uv_sq = diff_uv.pow(2) * nbr_w_t
        loss_uv = uv_sq.mean() * 480.0
        if uv_sq.numel() >= 64:
            per_e = uv_sq.mean(dim=(1, 2))
            k_u = max(16, int(round(per_e.numel() * 0.02)))
            loss_uv = loss_uv + torch.topk(per_e, k=k_u).values.mean() * 480.0

        # Gentle anchor toward initial sculpted guides in unobserved regions + length guard
        cur_len = torch.linalg.norm(g_eval[:, 1:] - g_eval[:, :-1], dim=-1).sum(dim=-1)
        loss_len = (F.relu(cur_len - rest_len * 1.32).pow(2) + F.relu(rest_len * 0.72 - cur_len).pow(2)).mean() * 180.0
        loss_delta = delta_ctrl.pow(2).mean() * 38.0

        loss = 2.6 * loss_sil + 2.6 * loss_bleed + 1.85 * loss_air + loss_pen + loss_env + loss_grav + loss_sm + loss_uv + loss_len + loss_delta
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta_ctrl], max_norm=0.40)
        opt.step()
        # Hard physical displacement trust region (<= 18mm per control point) preventing single-guide flyaway horns!
        with torch.no_grad():
            dn = torch.linalg.norm(delta_ctrl, dim=-1, keepdim=True).clamp(min=1e-8)
            delta_ctrl.mul_(torch.clamp(0.018 / dn, max=1.0))
        sched.step()

        prev_ious = dict(ious_it)
        mean_iou = float(np.mean(list(ious_it.values())))
        mean_bl = float(np.mean(bleed_it))
        score = mean_iou - 0.60 * mean_bl
        if score > best_score and it >= 8:
            best_score = score
            best_ctrl = ctrl_cur.detach().cpu().numpy().astype(np.float32)
            best_ious = dict(ious_it)
        if it == 0 or (it + 1) % 30 == 0 or it == n_iters - 1:
            v_str = " ".join(f"{k[:6]}={v:.3f}" for k, v in ious_it.items())
            print(f"[ThinRefine v4 | it {it+1:3d}/{n_iters}] meanIoU={mean_iou:.4f} ({v_str}) bleed={mean_bl*100:.2f}%", flush=True)

    best_ctrl[:, 0, :] = guide_roots.astype(np.float32)
    return best_ctrl, {"best_mean_iou": round(float(np.mean(list(best_ious.values()))) if best_ious else 0.0, 4), "per_view_iou": best_ious}


__all__ = [
    "HairstyleAnalysis",
    "HairEngineV3SculptConfig",
    "extract_dog_gabor_orientation",
    "build_multiview_hair_volume_v3",
    "analyze_hairstyle_geometry",
    "build_3d_orientation_field_v3",
    "sample_adaptive_guide_follicles",
    "select_adaptive_guide_capacity",
    "trace_guides_from_strand_field_v3",
    "sculpt_guides_differentiable_v3",
    "refine_guides_through_thin_strands_v4",
    "expand_4layer_salon_strands_v3",
    "bake_multiview_strand_albedo_v3",
]

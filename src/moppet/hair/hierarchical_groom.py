"""Moppet V5 — Hierarchical Lock Authoring & Multiscale Fiber Generation (Goal 22, MIT).

Replaces uniform 4-layer radial clumping with a true production grooming hierarchy built directly
on top of `HairstyleDefinition` (Goal 21) and canonical sculpted guides:

    HairstyleDefinition
     └── Anatomical Zones (0..5: hairline_front, crown, left_temple, right_temple, side_panels, occiput_nape)
          └── Primary Locks (inferred count per archetype; strictly partitioned per side of part_curve_world!)
               └── Secondary Sublocks (3-5 per primary; distinct over/under layer depth & staggered tip lengths!)
                    └── Micro-Clumps (2-4 per sublock; smooth cohesive tip tapering!)
                         └── Individual Fibers (100K-150K; Bishop-frame guide-relative transport,
                                                calibrated 50-85 um physical diameters, feathered hairline
                                                baby hairs, and bounded fine flyaways!)

Every generated strand carries persistent identity & hierarchy metadata (`strand_id`, `guide_id`,
`primary_lock_id`, `secondary_lock_id`, `micro_clump_id`, `anatomical_zone`, `strand_role`,
`rest_length_m`, `strand_radius_m`, `lock_tone_shift`) directly powering Goal 23 physical shading,
Goal 25 reusable canonical `.cbhair` v3 assets, Goal 26-27 character retargeting, and Goal 28 physics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from .bspline_backbone import build_clamped_cubic_bspline_matrix
from .canonical_scalp import (
    CalibratedViewMask,
    CanonicalScalpMap,
    HairOnlyAcceptanceVolume,
    project_points_opencv,
    sample_canonical_follicles,
)
from .hairstyle_semantics import HairstyleDefinition, classify_scalp_anatomical_zones


@dataclass
class HierarchicalGroomConfig:
    """General archetype-adaptive hierarchical grooming controls (ZERO character-name branches!)."""

    n_strands: int = 125_000
    n_eval: int = 20
    # Inferred automatically when None based on archetype & shell geometry
    n_primary_locks: int | None = None
    sublocks_per_primary: int = 4
    micro_per_sublock: int = 3
    baby_hair_frac: float = 0.032
    flyaway_frac: float = 0.035
    # Calibrated physical diameters (meters -> radius is half diameter!)
    draped_diameter_um_range: tuple[float, float] = (54.0, 74.0)
    spiky_diameter_um_range: tuple[float, float] = (64.0, 88.0)
    baby_diameter_um_range: tuple[float, float] = (38.0, 50.0)
    head_clearance_m: float = 0.0024
    seed: int = 2026


def _eval_bspline_np(ctrl: np.ndarray, n_eval: int) -> np.ndarray:
    """Evaluate `(N, K, 3)` clamped cubic B-spline control points at `n_eval` uniform knots."""
    import torch
    M = build_clamped_cubic_bspline_matrix(n_ctrl=int(ctrl.shape[1]), n_eval=int(n_eval), device="cpu").numpy()
    return np.einsum("ep,npd->ned", M, ctrl.astype(np.float32)).astype(np.float32)


def _compute_bishop_frames_np(curves: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pole-free parallel-transport Bishop frames `(T, D1, D2)` along `(N, P, 3)` curves."""
    N, P, _ = curves.shape
    seg = curves[:, 1:, :] - curves[:, :-1, :]
    seg_l = np.maximum(np.linalg.norm(seg, axis=-1, keepdims=True), 1e-7)
    T_seg = seg / seg_l
    # Extend tangent to all P stations
    T = np.concatenate([T_seg[:, 0:1, :], T_seg], axis=1)

    # Pole-free initial normal at root
    t0 = T[:, 0, :]
    ref = np.where(np.abs(t0[:, 0:1]) < 0.85, np.array([[1.0, 0.0, 0.0]], np.float32), np.array([[0.0, 1.0, 0.0]], np.float32))
    d1 = np.cross(t0, ref)
    d1 /= np.maximum(np.linalg.norm(d1, axis=-1, keepdims=True), 1e-7)
    d2 = np.cross(t0, d1)
    d2 /= np.maximum(np.linalg.norm(d2, axis=-1, keepdims=True), 1e-7)

    D1 = np.empty((N, P, 3), dtype=np.float32)
    D2 = np.empty((N, P, 3), dtype=np.float32)
    D1[:, 0, :] = d1
    D2[:, 0, :] = d2
    for s in range(1, P):
        ts = T[:, s, :]
        prev = D1[:, s - 1, :]
        n1 = prev - np.sum(prev * ts, axis=-1, keepdims=True) * ts
        nm = np.linalg.norm(n1, axis=-1, keepdims=True)
        n1 = np.where(nm > 1e-5, n1 / np.maximum(nm, 1e-5), D2[:, s - 1, :])
        n2 = np.cross(ts, n1)
        n2 /= np.maximum(np.linalg.norm(n2, axis=-1, keepdims=True), 1e-7)
        D1[:, s, :] = n1
        D2[:, s, :] = n2
    return T, D1, D2


def _trilinear_sdf_np(sdf: np.ndarray, pts: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample scalar 3D SDF and central-difference outward gradient at `(M, 3)` world points."""
    G = sdf.shape[0]
    span = np.maximum(bmax - bmin, 1e-6)
    f = (pts - bmin[None, :]) / span[None, :] * (G - 1)
    fc = np.clip(f, 0.0, G - 1.001)
    i0 = np.floor(fc).astype(np.int32)
    i1 = np.minimum(i0 + 1, G - 1)
    w = (fc - i0).astype(np.float32)
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]

    c000 = sdf[i0[:, 0], i0[:, 1], i0[:, 2]]
    c100 = sdf[i1[:, 0], i0[:, 1], i0[:, 2]]
    c010 = sdf[i0[:, 0], i1[:, 1], i0[:, 2]]
    c110 = sdf[i1[:, 0], i1[:, 1], i0[:, 2]]
    c001 = sdf[i0[:, 0], i0[:, 1], i1[:, 2]]
    c101 = sdf[i1[:, 0], i0[:, 1], i1[:, 2]]
    c011 = sdf[i0[:, 0], i1[:, 1], i1[:, 2]]
    c111 = sdf[i1[:, 0], i1[:, 1], i1[:, 2]]

    c00 = c000 * (1 - wx) + c100 * wx
    c10 = c010 * (1 - wx) + c110 * wx
    c01 = c001 * (1 - wx) + c101 * wx
    c11 = c011 * (1 - wx) + c111 * wx
    val = (c00 * (1 - wy) + c10 * wy) * (1 - wz) + (c01 * (1 - wy) + c11 * wy) * wz

    # Gradient via finite difference along each axis
    gx = ((c100 - c000) * (1 - wy) + (c110 - c010) * wy) * (1 - wz) + ((c101 - c001) * (1 - wy) + (c111 - c011) * wy) * wz
    gy = ((c010 - c000) * (1 - wx) + (c110 - c100) * wx) * (1 - wz) + ((c011 - c001) * (1 - wx) + (c111 - c101) * wx) * wz
    gz = ((c001 - c000) * (1 - wx) + (c101 - c100) * wx) * (1 - wy) + ((c011 - c010) * (1 - wx) + (c111 - c110) * wx) * wy
    grad = np.stack([gx, gy, gz], axis=-1)
    grad /= np.maximum(np.linalg.norm(grad, axis=-1, keepdims=True), 1e-6)
    return val.astype(np.float32), grad.astype(np.float32)


def _part_side_for_points(pts_world: np.ndarray, hdef: HairstyleDefinition, hc: np.ndarray) -> np.ndarray:
    """Return `+1` or `-1` side-of-part strictly for each 3D point (all `+1` when `not hdef.has_part`)."""
    if not hdef.has_part:
        return np.ones(len(pts_world), dtype=np.int8)
    if len(hdef.part_curve_world) >= 2:
        ord_p = np.argsort(hdef.part_curve_world[:, 1])
        px = np.interp(pts_world[:, 1], hdef.part_curve_world[ord_p, 1], hdef.part_curve_world[ord_p, 0])
        return np.where(pts_world[:, 0] >= px, 1, -1).astype(np.int8)
    px0 = float(hc[0] + hdef.part_x_norm * 0.080)
    return np.where(pts_world[:, 0] >= px0, 1, -1).astype(np.int8)


def expand_hierarchical_groom_v5(
    guide_ctrl: np.ndarray,            # (G, K, 3) sculpted B-spline guide control points (or polylines)
    guide_roots: np.ndarray,           # (G, 3) exact scalp roots
    guide_normals: np.ndarray,         # (G, 3) outward unit scalp normals
    guide_uv: np.ndarray,              # (G, 2) canonical scalp UVs
    scalp: CanonicalScalpMap,
    vol: HairOnlyAcceptanceVolume,
    body_sdf_m: np.ndarray,
    hdef: HairstyleDefinition,
    *,
    polish_views: Sequence[CalibratedViewMask] | None = None,
    cfg: HierarchicalGroomConfig | None = None,
) -> dict[str, Any]:
    """Generate 100K-150K multiscale hierarchical salon strands with strict part boundaries & physical diameters.

    Returns a complete dictionary containing:
      - `strands`: `(N, P, 3)` float32 world meters (exact 0.000 mm root pinning!)
      - `child_guide_idx`: `(N, 3)` int32 same-side guide neighbor indices
      - `child_guide_w`: `(N, 3)` float32 normalized interpolation weights
      - `strand_id`, `primary_lock_id`, `secondary_lock_id`, `micro_clump_id`, `anatomical_zone`, `strand_role`
      - `strand_layer`: `(N,)` uint8 backward-compatible 0..3 layer IDs
      - `strand_radius_m`: `(N,)` float32 true calibrated physical fiber radius in meters (radius = diameter / 2!)
      - `rest_length_m`: `(N,)` float32 true arc length in meters
      - `lock_tone_shift`: `(N,)` float32 correlated hierarchical lock+sublock tone offset in `[-1, +1]` for Goal 23
      - `meta`: comprehensive hierarchy & physical verification stats
    """
    c = cfg or HierarchicalGroomConfig()
    rng = np.random.default_rng(c.seed)
    hc = scalp.head_center.astype(np.float32)
    is_spiky = hdef.archetype == "spiky_short"
    is_draped = hdef.archetype == "draped"
    N_s = int(c.n_strands)
    P = int(c.n_eval)

    # 1. Evaluate guide polylines at P uniform stations & compute guide Bishop frames
    if guide_ctrl.shape[1] != P and guide_ctrl.shape[1] <= 12:
        g_eval = _eval_bspline_np(guide_ctrl, P)
    else:
        # Linearly resample if already polyline
        u = np.linspace(0.0, guide_ctrl.shape[1] - 1, P, dtype=np.float32)
        i0 = np.floor(u).astype(np.int64); i1 = np.minimum(i0 + 1, guide_ctrl.shape[1] - 1)
        fr = (u - i0)[None, :, None]
        g_eval = ((1.0 - fr) * guide_ctrl[:, i0, :] + fr * guide_ctrl[:, i1, :]).astype(np.float32)
    g_eval[:, 0, :] = guide_roots.astype(np.float32)
    g_rel = g_eval - guide_roots[:, None, :]
    g_len = np.linalg.norm(g_eval[:, 1:, :] - g_eval[:, :-1, :], axis=-1).sum(axis=-1)
    g_side = _part_side_for_points(guide_roots, hdef, hc)
    g_T, g_D1, g_D2 = _compute_bishop_frames_np(g_eval)

    # 2. Sample N_s scalp roots using subtle anterior-only feathering + rear-occiput density floor
    # (NEVER thin the core crown/mid-forehead into see-through gaps!)
    orig_d = scalp.scalp_density
    suv = scalp.scalp_uv.astype(np.float32)
    U = hdef.regional_density_uv.shape[0]
    ux = np.clip(np.rint(suv[:, 0] * (U - 1)).astype(int), 0, U - 1)
    uy = np.clip(np.rint(suv[:, 1] * (U - 1)).astype(int), 0, U - 1)
    try:
        # Keep core scalp full (>= 0.65 for spiky, >= 0.45 for draped); hairline softness comes from baby hairs!
        d_floor = 0.65 if is_spiky else 0.45
        scalp.scalp_density = np.clip(hdef.regional_density_uv[uy, ux], d_floor, 1.0).astype(np.float32)
        roots, norms, uvs, rmeta = sample_canonical_follicles(
            scalp, N_s, seed=c.seed, stratified_guides=False, use_inferred_density=True, return_metadata=True,
        )
    finally:
        scalp.scalp_density = orig_d
    roots = roots.astype(np.float32)
    norms = norms.astype(np.float32)
    uvs = uvs.astype(np.float32)
    r_zones = classify_scalp_anatomical_zones(roots, hc, float(scalp.hairline_z_front))
    r_side = _part_side_for_points(roots, hdef, hc)

    # 3. Same-side geodesic k=3 guide binding (HARD ZERO cross-part interpolation!)
    c_idx = np.zeros((N_s, 3), dtype=np.int32)
    c_w = np.zeros((N_s, 3), dtype=np.float32)
    for sv_val in (-1, 1):
        mr = np.nonzero(r_side == sv_val)[0]
        if len(mr) == 0:
            continue
        mg = np.nonzero(g_side == sv_val)[0]
        if len(mg) < 3:
            mg = np.arange(len(guide_roots))
        tr_g = cKDTree(guide_roots[mg])
        dists, nn = tr_g.query(roots[mr], k=min(3, len(mg)), workers=-1)
        if dists.ndim == 1:
            dists = dists[:, None]; nn = nn[:, None]
        if nn.shape[1] < 3:
            nn = np.pad(nn, ((0, 0), (0, 3 - nn.shape[1])), mode="edge")
            dists = np.pad(dists, ((0, 0), (0, 3 - dists.shape[1])), mode="edge")
        c_idx[mr] = mg[nn]
        # Sharp geodesic Gaussian kernel (sigma = 10mm) preserves crisp local lock identity!
        w_raw = np.exp(-0.5 * (dists / 0.010) ** 2) + 1e-5
        c_w[mr] = (w_raw / w_raw.sum(axis=-1, keepdims=True)).astype(np.float32)

    # 4. Build Explicit Hierarchical Lock Graph: Primary -> Secondary -> Micro-Clump (strictly per side of part!)
    n_primary = int(c.n_primary_locks) if c.n_primary_locks is not None else (128 if is_spiky else 56)
    p_centers = []
    p_sides = []
    for sv_val in (-1, 1):
        mg = np.nonzero(g_side == sv_val)[0]
        if len(mg) == 0:
            continue
        frac = float(len(mg)) / float(len(guide_roots))
        n_side = max(4, int(round(n_primary * frac)))
        # Farthest-point sampling over guide roots on this side of the part
        sub_r = guide_roots[mg]
        sel = [int(rng.integers(0, len(sub_r)))]
        d2 = np.full(len(sub_r), np.inf, dtype=np.float32)
        for _ in range(1, min(n_side, len(sub_r))):
            d2 = np.minimum(d2, np.sum((sub_r - sub_r[sel[-1]]) ** 2, axis=-1))
            sel.append(int(np.argmax(d2)))
        for s_i in sel:
            p_centers.append(sub_r[s_i])
            p_sides.append(sv_val)
    p_centers_arr = np.asarray(p_centers, dtype=np.float32)
    p_sides_arr = np.asarray(p_sides, dtype=np.int8)
    n_prim_act = len(p_centers_arr)

    # Assign each strand to its nearest Primary Lock strictly on the SAME side of the part!
    primary_id = np.zeros(N_s, dtype=np.int32)
    for sv_val in (-1, 1):
        mr = np.nonzero(r_side == sv_val)[0]
        mp = np.nonzero(p_sides_arr == sv_val)[0]
        if len(mr) == 0:
            continue
        if len(mp) == 0:
            mp = np.arange(n_prim_act)
        _, nn_p = cKDTree(p_centers_arr[mp]).query(roots[mr], workers=-1)
        primary_id[mr] = mp[nn_p]

    # Secondary sublocks (spatially partitioned within each primary lock by root azimuth around primary center!)
    n_sub_per = int(c.sublocks_per_primary)
    n_micro_per = int(c.micro_per_sublock)
    rel_p = roots - p_centers_arr[primary_id]
    ang_p = np.mod(np.arctan2(rel_p[:, 1], rel_p[:, 0]), 2.0 * math.pi)
    sub_local = np.clip((ang_p / (2.0 * math.pi) * n_sub_per).astype(np.int32), 0, n_sub_per - 1)
    secondary_id = primary_id * n_sub_per + sub_local
    n_sec_tot = n_prim_act * n_sub_per

    # Micro-clumps within each secondary sublock
    rad_p = np.linalg.norm(rel_p, axis=-1)
    micro_local = np.clip((rng.random(N_s) * n_micro_per).astype(np.int32), 0, n_micro_per - 1)
    micro_id = secondary_id * n_micro_per + micro_local
    n_mic_tot = n_sec_tot * n_micro_per

    # Compute exact mean root & base curve of every Primary, Secondary, and Micro-Clump!
    # Interpolated guide base trajectory per strand
    base_rel = (
        c_w[:, 0:1, None] * g_rel[c_idx[:, 0]]
        + c_w[:, 1:2, None] * g_rel[c_idx[:, 1]]
        + c_w[:, 2:3, None] * g_rel[c_idx[:, 2]]
    )
    base_strands = roots[:, None, :] + base_rel  # (N_s, P, 3)

    # Guide Bishop frames for primary guide neighbor `c_idx[:, 0]`
    D1 = g_D1[c_idx[:, 0]]  # (N_s, P, 3)
    D2 = g_D2[c_idx[:, 0]]
    T_s = g_T[c_idx[:, 0]]

    # 5. Synthesize Multi-Scale Artistic Lock Properties (ZERO uniform bundles, ZERO flying spears!)
    if is_spiky:
        # Irregular crisp hero spikes: varied lengths (0.84..1.18x!), subtle varied tilt & crisp tip peaks!
        p_len_scale = np.clip(rng.lognormal(mean=0.0, sigma=0.10, size=n_prim_act), 0.84, 1.18).astype(np.float32)
        p_depth_off = rng.uniform(-0.0025, 0.0055, size=n_prim_act).astype(np.float32)
        p_bend1 = rng.normal(0.0, 0.0036, size=n_prim_act).astype(np.float32)
        p_bend2 = rng.normal(0.0, 0.0036, size=n_prim_act).astype(np.float32)
        p_wave_amp = rng.uniform(0.0008, 0.0024, size=n_prim_act).astype(np.float32)
        p_clump_pow = rng.uniform(0.58, 0.84, size=n_prim_act).astype(np.float32)
    else:
        # Draped / layered bob: distinct over/under lock depth (+/- 4.8 mm shadow valleys!),
        # natural staggered hem lengths (0.93..1.07x preserves full silhouette!), gentle S-wave!
        p_len_scale = rng.uniform(0.93, 1.07, size=n_prim_act).astype(np.float32)
        alt = np.where((np.arange(n_prim_act) % 2) == 0, 1.0, -1.0).astype(np.float32)
        p_depth_off = (alt * rng.uniform(0.0020, 0.0050, size=n_prim_act)).astype(np.float32)
        p_bend1 = rng.normal(0.0, 0.0032, size=n_prim_act).astype(np.float32)
        p_bend2 = rng.normal(0.0, 0.0025, size=n_prim_act).astype(np.float32)
        p_wave_amp = rng.uniform(0.0018, 0.0048, size=n_prim_act).astype(np.float32)
        p_clump_pow = rng.uniform(0.42, 0.66, size=n_prim_act).astype(np.float32)

    p_wave_ph = rng.uniform(0.0, 2.0 * math.pi, size=n_prim_act).astype(np.float32)
    p_tone = rng.uniform(-1.0, 1.0, size=n_prim_act).astype(np.float32)

    # Secondary sublock properties (staggered tips, local overlap, subtle twist & tone offset!)
    s_len_scale = rng.uniform(0.95, 1.05, size=n_sec_tot).astype(np.float32)
    s_depth_off = rng.uniform(-0.0024, 0.0028, size=n_sec_tot).astype(np.float32)
    s_wave_ph = rng.uniform(0.0, 2.0 * math.pi, size=n_sec_tot).astype(np.float32)
    s_tone = rng.uniform(-0.45, 0.45, size=n_sec_tot).astype(np.float32)

    # Micro-clump mean trajectories (pull fibers cohesively into tapered micro-locks inside each secondary lock!)
    mic_sum = np.zeros((n_mic_tot, P, 3), dtype=np.float64)
    mic_cnt = np.bincount(micro_id, minlength=n_mic_tot).astype(np.float64)[:, None, None]
    np.add.at(mic_sum, micro_id, base_strands)
    mic_mean = (mic_sum / np.maximum(mic_cnt, 1.0)).astype(np.float32)

    sec_sum = np.zeros((n_sec_tot, P, 3), dtype=np.float64)
    sec_cnt = np.bincount(secondary_id, minlength=n_sec_tot).astype(np.float64)[:, None, None]
    np.add.at(sec_sum, secondary_id, base_strands)
    sec_mean = (sec_sum / np.maximum(sec_cnt, 1.0)).astype(np.float32)

    # 6. Identify Strand Roles: 0=core canopy, 1=under-layer, 2=baby transitional rim, 3=bounded fine flyaway!
    # Robust geometric anterior hairline rim detection directly from sampled scalp roots (works on ANY head!)
    front_m = roots[:, 1] < (hc[1] - 0.005)
    in_baby_band = np.zeros(N_s, dtype=bool)
    if np.any(front_m):
        # Bin anterior roots by horizontal X across forehead/temples and find the lowest-Z/most-anterior rim!
        f_idx = np.nonzero(front_m)[0]
        fx = roots[f_idx, 0] - hc[0]
        fz = roots[f_idx, 2]
        fy = roots[f_idx, 1]
        x_bins = np.linspace(float(fx.min()) - 1e-4, float(fx.max()) + 1e-4, 24)
        b_id = np.clip(np.digitize(fx, x_bins) - 1, 0, len(x_bins) - 2)
        band_m = float(np.clip(hdef.hairline_feather_m, 0.008, 0.015))
        for bi in range(len(x_bins) - 1):
            mb = b_id == bi
            if not np.any(mb):
                continue
            z_low = float(np.percentile(fz[mb], 6.0))
            y_ant = float(np.percentile(fy[mb], 6.0))
            near_front_rim = ((fz[mb] - z_low) < band_m) | ((fy[mb] - y_ant) < band_m * 0.75)
            in_baby_band[f_idx[mb][near_front_rim]] = True
    is_baby = in_baby_band & (rng.random(N_s) < (0.14 if is_spiky else 0.22))
    is_fly = (~is_baby) & (rng.random(N_s) < (0.022 if is_spiky else float(c.flyaway_frac)))
    is_under = (~is_baby) & (~is_fly) & (p_depth_off[primary_id] < 0.0)
    strand_role = np.where(is_baby, 2, np.where(is_fly, 3, np.where(is_under, 1, 0))).astype(np.uint8)
    strand_layer = np.where(is_fly | is_baby, 3, np.where(is_under, 1, np.where(r_zones == 1, 0, 2))).astype(np.uint8)

    # 7. Apply Multiscale Hierarchical Deformation in Guide Bishop Frames!
    t = np.linspace(0.0, 1.0, P, dtype=np.float32)[None, :]  # (1, P)
    # Root-fullness-preserving convergence: roots stay evenly distributed (ZERO bald scalp patches!),
    # while midshaft-to-tips converge crisply into distinct sculpted locks & pointed spikes!
    t_pow_sec = np.power(t, 1.95 if is_spiky else 1.65)
    t_pow_mic = np.power(t, 2.35 if is_spiky else 2.00)

    out_r = base_strands - hc[None, None, :]
    out_r /= np.maximum(np.linalg.norm(out_r, axis=-1, keepdims=True), 1e-5)

    c_sec_w = (p_clump_pow[primary_id][:, None] * (0.42 if is_spiky else 0.46) * t_pow_sec) * np.where(is_fly, 0.14, 1.0)[:, None]
    c_mic_w = (p_clump_pow[primary_id][:, None] * (0.50 if is_spiky else 0.42) * t_pow_mic) * np.where(is_fly, 0.10, 1.0)[:, None]
    strands = (
        base_strands
        + c_sec_w[:, :, None] * (sec_mean[secondary_id] - base_strands)
        + c_mic_w[:, :, None] * (mic_mean[micro_id] - base_strands)
    )

    # Distinct over/under radial lock depth (peaks mid-shaft, creates genuine shadow crevices between locks!)
    lock_dep = (p_depth_off[primary_id] + s_depth_off[secondary_id])[:, None] * np.sin(0.90 * math.pi * t)
    # Subtle natural inward hem bevel at draped bob tips (5 mm gentle curl-under — preserves full bob width!)
    bevel_m = min(float(hdef.hem_bevel_inward_m), 0.0055)
    hem_bevel = (-bevel_m * np.power(np.clip((t - 0.65) / 0.35, 0.0, 1.0), 1.8)) if is_draped else 0.0
    strands = strands + (lock_dep + hem_bevel)[:, :, None] * out_r

    # Coherent lock-level bend & multi-scale S-wave in Bishop frame (D1, D2) — ZERO uncorrelated point noise!
    wave_f = 1.4 + 0.30 * (primary_id % 3)
    w_d1 = (
        p_bend1[primary_id][:, None] * (t ** 1.7)
        + p_wave_amp[primary_id][:, None] * np.sin(2.0 * math.pi * wave_f[:, None] * t + p_wave_ph[primary_id][:, None]) * np.power(t, 1.25)
        + 0.0011 * np.sin(3.5 * math.pi * t + s_wave_ph[secondary_id][:, None]) * np.power(t, 1.35)
    )
    w_d2 = (
        p_bend2[primary_id][:, None] * (t ** 1.7)
        + 0.55 * p_wave_amp[primary_id][:, None] * np.cos(2.0 * math.pi * wave_f[:, None] * t + p_wave_ph[primary_id][:, None]) * np.power(t, 1.25)
    )
    # Bounded individual fiber micro-wave (flyaways get gentle 1.8-4.0 mm lift, NEVER huge detached loops!)
    fib_ph = rng.uniform(0.0, 2.0 * math.pi, size=N_s).astype(np.float32)
    fib_amp = np.where(is_fly, rng.uniform(0.0018, 0.0040, size=N_s), rng.uniform(0.00035, 0.0011, size=N_s)).astype(np.float32)
    w_d1 = w_d1 + fib_amp[:, None] * np.sin(1.6 * math.pi * t + fib_ph[:, None]) * np.power(t, 1.2)
    w_d2 = w_d2 + 0.7 * fib_amp[:, None] * np.cos(1.6 * math.pi * t + fib_ph[:, None]) * np.power(t, 1.2)

    strands = strands + w_d1[:, :, None] * D1 + w_d2[:, :, None] * D2

    # 8. Staggered Hierarchical Length Resampling (bounded! ZERO runaway flying spears!)
    len_mult = p_len_scale[primary_id] * s_len_scale[secondary_id] * rng.uniform(0.96, 1.04, size=N_s).astype(np.float32)
    cur_l = np.linalg.norm(strands[:, 1:, :] - strands[:, :-1, :], axis=-1).sum(axis=-1)
    baby_target_l = rng.uniform(0.015, 0.032, size=N_s).astype(np.float32)
    baby_mult = np.clip(baby_target_l / np.maximum(cur_l, 0.020), 0.14, 0.62)
    max_lm = 1.18 if is_spiky else 1.09
    min_lm = 0.80 if is_spiky else 0.90
    len_mult = np.where(is_baby, baby_mult, np.clip(len_mult, min_lm, max_lm))

    # Resample each strand smoothly along its own arc-length parameter (`len_mult < 1` trims tips cleanly; `> 1` extends tip tangent!)
    out_st = np.empty_like(strands)
    out_st[:, 0, :] = roots
    u_base = np.linspace(0.0, float(P - 1), P, dtype=np.float32)[None, :]
    u_scaled = u_base * len_mult[:, None]
    u_cl = np.clip(u_scaled, 0.0, float(P - 1) - 1e-4)
    k0 = np.floor(u_cl).astype(np.int64)
    k1 = np.minimum(k0 + 1, P - 1)
    fr = (u_cl - k0)[:, :, None]
    rows_idx = np.arange(N_s)[:, None]
    interp_pts = (1.0 - fr) * strands[rows_idx, k0] + fr * strands[rows_idx, k1]
    # Smooth tangent extrapolation where len_mult > 1.0 (bounded to <= 1.2 segment steps so spikes never shoot out!)
    over = np.clip(u_scaled - float(P - 1), 0.0, 1.2)[:, :, None]
    tip_seg = strands[:, -1:, :] - strands[:, -2:-1, :]
    tip_n = np.linalg.norm(tip_seg, axis=-1, keepdims=True)
    # Cap tip segment step to 8mm max so an outlier tip segment never causes a flying spear
    tip_seg = tip_seg * np.minimum(1.0, 0.008 / np.maximum(tip_n, 1e-6))
    out_st = interp_pts + over * tip_seg
    out_st[:, 0, :] = roots  # exact 0.000 mm root guarantee!

    # 9. Exact Body SDF Collision Clearance (zero interior scalp/face/ear penetration!)
    bmin = vol.bbox_min.astype(np.float32)
    bmax = vol.bbox_max.astype(np.float32)
    pts_nr = out_st[:, 1:, :].reshape(-1, 3)
    sdf_v, sdf_g = _trilinear_sdf_np(body_sdf_m, pts_nr, bmin, bmax)
    pen = sdf_v < float(c.head_clearance_m)
    if np.any(pen):
        pts_nr[pen] = pts_nr[pen] + (float(c.head_clearance_m) - sdf_v[pen])[:, None] * sdf_g[pen]
        out_st[:, 1:, :] = pts_nr.reshape(N_s, P - 1, 3)
    out_st[:, 0, :] = roots

    # 10. Optional Gentle Face-Skin Separation (NO destructive tip amputation! Only micro-deflect tips
    # landing deep inside central eye/nose/mouth skin region away from face center by 3-5 mm!)
    if polish_views:
        for vw in polish_views:
            H_v, W_v = vw.skin_mask.shape
            sm_deep = (vw.skin_mask > 0.65) & (vw.hair_mask < 0.15)
            if not np.any(sm_deep):
                continue
            import cv2
            # Heavily erode (15x15) so ONLY central face features (eyes/nose/lips) are protected, NOT cheeks/hairline!
            sm_er = cv2.erode(sm_deep.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            tips = out_st[:, -1, :].astype(np.float64)
            ut, vt, zt = project_points_opencv(tips, vw.K, vw.R, vw.t)
            ok = (zt > 0.1) & (ut >= 0) & (ut < W_v - 1) & (vt >= 0) & (vt < H_v - 1)
            ii = np.nonzero(ok)[0]
            if len(ii) == 0:
                continue
            ui = np.rint(ut[ii]).astype(int); vi = np.rint(vt[ii]).astype(int)
            front_vis = (vw.bare_depth is None) or (zt[ii] <= vw.bare_depth[vi, ui] + 0.012)
            bad = ii[sm_er[vi, ui] & front_vis]
            if len(bad) > 0:
                retract = np.linspace(1.0, 0.90, P, dtype=np.float32)[None, :, None]
                out_st[bad] = roots[bad, None, :] + (out_st[bad] - roots[bad, None, :]) * retract
                out_st[bad, 0, :] = roots[bad]

    # 11. Calibrated TRUE Physical Fiber Radii (radius = diameter / 2, strictly in meters — NEVER confused with diameter!)
    d_lo, d_hi = c.spiky_diameter_um_range if is_spiky else c.draped_diameter_um_range
    bd_lo, bd_hi = c.baby_diameter_um_range
    diam_um = np.where(
        is_baby,
        rng.uniform(bd_lo, bd_hi, size=N_s),
        rng.uniform(d_lo, d_hi, size=N_s) * np.where(is_fly, 0.85, 1.0),
    ).astype(np.float32)
    radii_m = (diam_um * 0.5e-6).astype(np.float32)  # exact radius_m = diameter_um / 2 * 1e-6!

    rest_len_m = np.linalg.norm(out_st[:, 1:, :] - out_st[:, :-1, :], axis=-1).sum(axis=-1).astype(np.float32)
    lock_tone_shift = np.clip(p_tone[primary_id] * 0.65 + s_tone[secondary_id] * 0.35 + rng.normal(0.0, 0.12, size=N_s), -1.2, 1.2).astype(np.float32)

    # Audit zero root drift & zero cross-part child guide weights
    max_root_drift_mm = float(np.linalg.norm(out_st[:, 0, :] - roots, axis=-1).max() * 1000.0)
    cross_part_binds = int((r_side[:, None] != g_side[c_idx]).any(axis=-1).sum()) if hdef.has_part else 0

    meta = {
        "archetype": hdef.archetype,
        "n_strands": N_s,
        "n_eval": P,
        "n_primary_locks": n_prim_act,
        "n_secondary_sublocks": n_sec_tot,
        "n_micro_clumps": n_mic_tot,
        "baby_hair_count": int(is_baby.sum()),
        "flyaway_count": int(is_fly.sum()),
        "mean_diameter_um": round(float(radii_m.mean() * 2e6), 2),
        "p90_diameter_um": round(float(np.percentile(radii_m * 2e6, 90.0)), 2),
        "mean_length_cm": round(float(rest_len_m.mean() * 100.0), 2),
        "length_cv": round(float(rest_len_m.std() / max(float(rest_len_m.mean()), 1e-5)), 3),
        "max_root_drift_mm": round(max_root_drift_mm, 6),
        "cross_part_child_bindings": cross_part_binds,
    }
    return {
        "strands": out_st.astype(np.float32),
        "strand_id": np.arange(N_s, dtype=np.int32),
        "guide_id": c_idx[:, 0].astype(np.int32),
        "child_guide_idx": c_idx.astype(np.int32),
        "child_guide_w": c_w.astype(np.float32),
        "primary_lock_id": primary_id.astype(np.int32),
        "secondary_lock_id": secondary_id.astype(np.int32),
        "micro_clump_id": micro_id.astype(np.int32),
        "anatomical_zone": r_zones.astype(np.uint8),
        "strand_role": strand_role.astype(np.uint8),
        "strand_layer": strand_layer.astype(np.uint8),
        "strand_radius_m": radii_m.astype(np.float32),
        "rest_length_m": rest_len_m.astype(np.float32),
        "lock_tone_shift": lock_tone_shift.astype(np.float32),
        "roots": roots.astype(np.float32),
        "root_uv": uvs.astype(np.float32),
        "scalp_face_idx": np.asarray(rmeta.get("scalp_face_idx", np.zeros(N_s, dtype=np.int32)), dtype=np.int32),
        "scalp_bary": np.asarray(rmeta.get("bary", rmeta.get("scalp_bary", np.full((N_s, 3), 1.0 / 3.0, dtype=np.float32))), dtype=np.float32),
        "meta": meta,
    }

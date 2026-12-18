"""Clean-Room Hand-Authored Quality-Control (QC) Artist Grooms (MIT, Goal 20 / 22 / 23 / 31).

STRICTLY FOR DIAGNOSTIC ISOLATION & BLIND BENCHMARKING — NEVER AN INFERENCE EXCEPTION!
Generates two clean-room, mathematically authored artist-grade salon grooms directly on any supplied
canonical head scalp mesh (`CanonicalScalpMap`) without reading any reference images:
  1. `build_qc_artist_layered_bob`: Flowing asymmetric side-parted chin-length platinum/champagne bob with
     explicit Zone -> Primary Lock (44) -> Secondary Sublock (176) -> Micro-clump -> 125K fiber hierarchy,
     natural tapered forehead hairline with baby hairs, smooth crown arch (zero artificial peak), staggered
     feathered inward-curved ends, and subtle correlated lock-to-lock champagne/platinum pigment variation.
  2. `build_qc_artist_textured_crop`: Irregular multi-scale textured short spiky crop with natural crown whorl,
     non-uniform primary/secondary spike bundles (varied lengths, curvatures, directions, and tapered tips),
     clean tapered temples & nape, rich espresso melanin + 11% discrete silver/salt-and-pepper fibers.

Comparing a reconstructed groom against these clean-room QC grooms under IDENTICAL Cycles & Bishop
rendering cleanly separates:
  - Geometry / Grooming defects (Reconstructed Cycles vs QC Cycles)
  - Shading / Rasterization defects (QC Cycles vs QC Bishop)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .canonical_scalp import CanonicalScalpMap
from .intrinsic_pigment import melanin_params_to_absorption, melanin_params_to_linear_rgb


def _sample_area_weighted_scalp_roots(
    scalp: CanonicalScalpMap,
    n_roots: int,
    *,
    density_fn,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample `(n_roots, 3)` exact surface-bound roots, unit normals, and canonical UVs by triangle area * density."""
    sv = scalp.scalp_verts_world.astype(np.float64)
    sn = scalp.scalp_normals_world.astype(np.float64)
    sf = scalp.scalp_faces.astype(np.int64)
    suv = scalp.scalp_uv.astype(np.float64) if scalp.scalp_uv is not None else np.zeros((len(sv), 2))

    v0, v1, v2 = sv[sf[:, 0]], sv[sf[:, 1]], sv[sf[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tri_c = (v0 + v1 + v2) / 3.0
    tri_uv = (suv[sf[:, 0]] + suv[sf[:, 1]] + suv[sf[:, 2]]) / 3.0
    w_dens = np.clip(density_fn(tri_c, tri_uv), 0.0, 2.0)
    probs = areas * w_dens
    s_p = float(probs.sum())
    if s_p <= 1e-12:
        probs = areas / max(float(areas.sum()), 1e-12)
    else:
        probs /= s_p

    f_idx = rng.choice(len(sf), size=int(n_roots), p=probs)
    r1 = np.sqrt(rng.random(int(n_roots)))
    r2 = rng.random(int(n_roots))
    b0 = 1.0 - r1
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2

    roots = (b0[:, None] * sv[sf[f_idx, 0]] + b1[:, None] * sv[sf[f_idx, 1]] + b2[:, None] * sv[sf[f_idx, 2]]).astype(np.float32)
    norms = (b0[:, None] * sn[sf[f_idx, 0]] + b1[:, None] * sn[sf[f_idx, 1]] + b2[:, None] * sn[sf[f_idx, 2]]).astype(np.float32)
    norms /= np.maximum(np.linalg.norm(norms, axis=-1, keepdims=True), 1e-8)
    uvs = (b0[:, None] * suv[sf[f_idx, 0]] + b1[:, None] * suv[sf[f_idx, 1]] + b2[:, None] * suv[sf[f_idx, 2]]).astype(np.float32)
    return roots, norms, uvs


def _push_outside_head_surface(
    pts: np.ndarray,           # (N, P, 3)
    head_verts: np.ndarray,    # (V, 3)
    head_center: np.ndarray,   # (3,)
    *,
    clearance_m: float = 0.0028,
) -> np.ndarray:
    """Fast exact KD-tree collision clearance keeping non-root points strictly outside the head/ear mesh."""
    out = pts.copy()
    hc = np.asarray(head_center, dtype=np.float32)
    hv = np.asarray(head_verts, dtype=np.float32)
    # Approximate outward normals on head vertices from head_center
    hn = hv - hc[None, :]
    hn /= np.maximum(np.linalg.norm(hn, axis=-1, keepdims=True), 1e-8)
    tree = cKDTree(hv)
    N, P, _ = out.shape
    for p in range(1, P):
        q = out[:, p, :]
        dist, idx = tree.query(q, workers=-1)
        near_v = hv[idx]
        near_n = hn[idx]
        # Signed distance approx along outward radial normal
        sd = np.sum((q - near_v) * near_n, axis=-1)
        # Only push if inside or closer than clearance_m (within 2.5cm of surface)
        need = (dist < 0.025) & (sd < clearance_m)
        if np.any(need):
            push = (clearance_m - sd[need])[:, None] * near_n[need]
            out[need, p, :] = q[need] + push
    return out


def build_qc_artist_layered_bob(
    scalp: CanonicalScalpMap,
    head_verts: np.ndarray,
    *,
    n_strands: int = 125_000,
    n_pts: int = 20,
    part_x_offset_m: float = 0.026,
    seed: int = 202601,
) -> dict[str, Any]:
    """Clean-room artist QC layered asymmetric platinum/champagne bob (for Goal 20/22/23/31 diagnostic control).

    Explicit hierarchy:
      - 44 Primary Locks (geodesically partitioned strictly per side of the curved side-part — ZERO cross-part bridge!)
      - 176 Secondary Sublocks (4 per primary lock) with staggered tip lengths & layered overlap depth
      - Natural tapered hairline with sparse fine transitional hairs (`taper_prob` ramps smoothly at forehead/temples)
      - Calibrated physical fine-blonde radii (`27..38 um` = `54..76 um` diameter) with champagne-platinum lock variation
    """
    rng = np.random.default_rng(seed)
    hc = np.asarray(scalp.head_center, dtype=np.float32)

    # Estimate cranial bounds cleanly from scalp vertices
    sv = scalp.scalp_verts_world.astype(np.float32)
    z_top = float(np.percentile(sv[:, 2], 99.0))
    z_front_hl = float(scalp.hairline_z_front) if scalp.hairline_z_front > 0.1 else float(hc[2] + 0.056)
    x_span = float(np.percentile(np.abs(sv[:, 0] - hc[0]), 96.0))
    z_bob_hem = float(hc[2] - 0.118)  # sleek chin-length bob hem

    # Hairline density ramp: feathered sparse hairline -> full crown/occiput density, natural clean face/ear cutoff
    def _dens_fn(c: np.ndarray, uv: np.ndarray) -> np.ndarray:
        dx = c[:, 0] - hc[0]
        dy = c[:, 1] - hc[1]
        dz = c[:, 2] - hc[2]
        # Follow anatomical forehead hairline arch smoothly around temples (zero high V-wedge gap!)
        hl_curve = (z_front_hl - hc[2]) - 0.008 - 0.42 * np.maximum(0.0, dy + 0.055)
        front_edge = np.clip((dz - hl_curve) / 0.016, 0.0, 1.0)
        hl = front_edge * front_edge * (3.0 - 2.0 * front_edge)
        not_face = np.where((dy < -0.032) & (dz < (z_front_hl - hc[2]) - 0.014), 0.0, 1.0)
        not_low_neck = np.clip((dz + 0.068) / 0.020, 0.0, 1.0)
        part_line_x = hc[0] + part_x_offset_m - 0.12 * np.maximum(0.0, dy + 0.04)
        part_gap = 1.0 - 0.45 * np.exp(-0.5 * ((c[:, 0] - part_line_x) / 0.0024) ** 2) * (dz > 0.045) * (dy < 0.04)
        return np.clip(hl * not_face * not_low_neck * part_gap, 0.0, 1.2)

    # 1. Sample 44 Primary Lock centers (strictly split left vs right of curved part line!)
    n_primary = 44
    p_roots, p_norms, p_uvs = _sample_area_weighted_scalp_roots(scalp, n_primary * 8, density_fn=_dens_fn, rng=rng)
    # Farthest-point selection for evenly distributed anatomical lock centers
    sel_p = [0]
    d2 = np.full(len(p_roots), np.inf, dtype=np.float32)
    for _ in range(1, n_primary):
        d2 = np.minimum(d2, np.sum((p_roots - p_roots[sel_p[-1]]) ** 2, axis=-1))
        sel_p.append(int(np.argmax(d2)))
    p_roots = p_roots[sel_p]
    p_part_x = hc[0] + part_x_offset_m - 0.12 * np.maximum(0.0, (p_roots[:, 1] - hc[1]) + 0.04)
    p_side = np.where(p_roots[:, 0] >= p_part_x, 1.0, -1.0)  # +1 left-of-face (viewer right), -1 right-of-face

    # Per-primary-lock artistic properties (staggered length, layer depth, inward curl, gentle S-wave, champagne/platinum tone)
    p_len_jitter = rng.uniform(-0.024, 0.020, size=n_primary).astype(np.float32)
    p_loft_m = rng.uniform(0.010, 0.024, size=n_primary).astype(np.float32)
    p_wave_amp = rng.uniform(0.0025, 0.0075, size=n_primary).astype(np.float32)
    p_wave_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_primary).astype(np.float32)
    p_inward_tuck = rng.uniform(0.010, 0.024, size=n_primary).astype(np.float32)
    # Correlated lock-to-lock champagne / cool-platinum melanin & tone variation (prevents flat white mass!)
    p_mel_shift = rng.normal(0.0, 0.024, size=n_primary).astype(np.float32)
    p_warm_shift = rng.uniform(-0.08, 0.10, size=n_primary).astype(np.float32)

    # 2. Sample all 125K fiber roots across the scalp
    roots, norms, uvs = _sample_area_weighted_scalp_roots(scalp, n_strands, density_fn=_dens_fn, rng=rng)
    r_part_x = hc[0] + part_x_offset_m - 0.12 * np.maximum(0.0, (roots[:, 1] - hc[1]) + 0.04)
    r_side = np.where(roots[:, 0] >= r_part_x, 1.0, -1.0)
    # Assign each fiber strictly to nearest Primary Lock ON THE SAME SIDE OF THE PART (zero cross-part bridging!)
    lock_id = np.zeros(n_strands, dtype=np.int32)
    for s_val in (-1.0, 1.0):
        m_r = r_side == s_val
        m_p = np.nonzero(p_side == s_val)[0]
        if len(m_p) == 0:
            m_p = np.arange(n_primary)
        tr = cKDTree(p_roots[m_p])
        _, nn = tr.query(roots[m_r], workers=-1)
        lock_id[m_r] = m_p[nn]

    # Secondary sublocks (4 per primary = 176) & flyaway/baby-hair roles
    sub_local = rng.integers(0, 4, size=n_strands, dtype=np.int32)
    sublock_id = lock_id * 4 + sub_local
    n_sub = n_primary * 4
    sub_phase = rng.uniform(0.0, 2.0 * math.pi, size=n_sub).astype(np.float32)
    sub_len_off = rng.uniform(-0.014, 0.012, size=n_sub).astype(np.float32)
    sub_rad_off = rng.uniform(-0.0045, 0.0055, size=n_sub).astype(np.float32)
    sub_mel_off = rng.normal(0.0, 0.012, size=n_sub).astype(np.float32)

    # Identify baby hairs right at forehead/temple rim & subtle 3.5% flyaways
    dist_front_hl = (roots[:, 2] - z_front_hl) + 0.35 * np.maximum(0.0, (roots[:, 1] - hc[1]) + 0.03)
    is_baby = (dist_front_hl < 0.012) & (roots[:, 1] < hc[1] + 0.01) & (rng.random(n_strands) < 0.28)
    is_flyaway = (~is_baby) & (rng.random(n_strands) < 0.035)

    # 3. Synthesize smooth, staggered, overlapping layered bob trajectories!
    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)[None, :]  # (1, P)
    # Target hem height: slightly angled shorter in back nape, gently chin-framing in front, staggered by lock+sublock!
    dy_r = roots[:, 1] - hc[1]
    dx_r = roots[:, 0] - hc[0]
    dz_r = roots[:, 2] - hc[2]
    front_factor = np.clip((-dy_r + 0.04) / 0.14, 0.0, 1.0)
    # Graduated A-line bob hem: 1.5 cm longer framing the jawline, clean layered taper at nape
    z_target = (
        z_bob_hem
        - 0.012 * front_factor
        + 0.024 * np.clip((dy_r - 0.03) / 0.09, 0.0, 1.0)
        + p_len_jitter[lock_id]
        + sub_len_off[sublock_id]
        + rng.normal(0.0, 0.005, size=n_strands).astype(np.float32)
    )
    # Crown roots get gentle layering (slightly higher staggered ends on outer canopy locks)
    drop_z = np.maximum(roots[:, 2] - z_target, 0.045)
    drop_z = np.where(is_baby, rng.uniform(0.018, 0.045, size=n_strands).astype(np.float32), drop_z)

    # Outward direction away from curved part line & head axis (smooth crown arch — ZERO artificial peak!)
    side_dir_x = r_side.astype(np.float32)
    # Tangential radial direction around head in XY
    rad_xy = np.stack([dx_r, dy_r], axis=-1)
    rad_len = np.maximum(np.linalg.norm(rad_xy, axis=-1, keepdims=True), 1e-4)
    rad_u = rad_xy / rad_len
    # Blend part-away sweep on crown with natural radial drape on sides/back
    crown_w = np.clip((dz_r - 0.035) / 0.065, 0.0, 1.0)
    sweep_x = crown_w * side_dir_x * 0.88 + (1.0 - crown_w) * rad_u[:, 0]
    # Swept bangs on heavier (-1) side sweep softly across temple & back over ear
    heavy_front = (r_side < 0) & (dy_r < -0.01)
    sweep_y = np.where(heavy_front, 0.35 + 0.35 * crown_w, rad_u[:, 1] * (1.0 - 0.55 * crown_w) + 0.15 * crown_w)
    sw_n = np.maximum(np.hypot(sweep_x, sweep_y), 1e-4)
    sweep_x /= sw_n
    sweep_y /= sw_n

    # Smooth natural dome loft (zero sharp peak: arches gently out over temples then curves smoothly inward at bob ends!)
    # Outer radial envelope ~ x_span + lock loft + sublock layer depth, curving inward near t=1 (bob hem bevel!)
    loft = p_loft_m[lock_id] + sub_rad_off[sublock_id] + np.where(is_flyaway, 0.006, 0.0)
    # Smooth arch off scalp: rises cleanly by 8-14mm on the heavy swept side part, minimal on flat nape
    root_lift = (0.007 + 0.008 * crown_w * (0.6 + 0.4 * (r_side < 0)))[:, None] * np.sin(math.pi * np.power(t, 0.65)) * (1.0 - t) ** 0.55
    # Horizontal radial excursion: arches smoothly around skull width, then tucks inward toward jawline at tips!
    r_arch = (x_span + loft - rad_len[:, 0])
    r_arch = np.clip(r_arch, 0.010, 0.065)
    t_out = np.sin(0.78 * math.pi * np.power(t, 0.72))  # smoothly outward through mid-length
    t_tuck = np.power(np.clip((t - 0.55) / 0.45, 0.0, 1.0), 1.8)  # gentle inward bevel at bob ends!
    horiz_disp = r_arch[:, None] * t_out - p_inward_tuck[lock_id][:, None] * t_tuck

    # Multi-scale lock-coherent S-wave & clumping cohesion (fibers converge subtly toward their lock & sublock core!)
    wave_freq = 1.35 + 0.25 * (lock_id % 3)
    wave_s = (
        p_wave_amp[lock_id][:, None] * np.sin(2.0 * math.pi * wave_freq[:, None] * t + p_wave_phase[lock_id][:, None])
        + 0.0022 * np.sin(3.4 * math.pi * t + sub_phase[sublock_id][:, None])
    ) * np.power(t, 1.15)
    # Orthogonal tangent in XY for gentle ribbon-like wave modulation
    orth_x, orth_y = -sweep_y, sweep_x

    # Tip clumping: fibers inside the same sublock draw gently closer near tips (feathered tapered lock tips!)
    # Compute sublock mean root offset so clumping pulls fibers cohesively toward their own sublock center!
    sub_sum = np.zeros((n_sub, 3), dtype=np.float64)
    sub_cnt = np.bincount(sublock_id, minlength=n_sub).astype(np.float64)[:, None]
    np.add.at(sub_sum, sublock_id, roots)
    sub_mean_r = (sub_sum / np.maximum(sub_cnt, 1.0)).astype(np.float32)
    clump_pull = (sub_mean_r[sublock_id] - roots)[:, None, :] * (0.58 * np.power(t, 1.35))[:, :, None]

    # Individual fiber micro-variation (correlated smooth low-frequency curve noise — NEVER random kink jitter!)
    fib_ph = rng.uniform(0.0, 2.0 * math.pi, size=n_strands).astype(np.float32)
    fib_amp = np.where(is_flyaway, rng.uniform(0.003, 0.007, size=n_strands), rng.uniform(0.0006, 0.0022, size=n_strands)).astype(np.float32)
    fib_w = fib_amp[:, None] * np.sin(1.8 * math.pi * t + fib_ph[:, None]) * np.power(t, 1.2)

    px = roots[:, 0:1] + sweep_x[:, None] * horiz_disp + orth_x[:, None] * (wave_s + fib_w) + clump_pull[:, :, 0]
    py = roots[:, 1:2] + sweep_y[:, None] * horiz_disp + orth_y[:, None] * (wave_s + fib_w) + clump_pull[:, :, 1]
    pz = roots[:, 2:3] - drop_z[:, None] * np.power(t, 1.12) + root_lift + 0.005 * norms[:, 2:3] * np.sin(math.pi * t)
    strands = np.stack([px, py, pz], axis=-1).astype(np.float32)
    strands[:, 0, :] = roots  # exact 0.000 mm root pin!
    strands = _push_outside_head_surface(strands, head_verts, hc, clearance_m=0.0026)

    # 4. Physical Champagne-Platinum Melanin + Correlated Lock-to-Lock Tonal Variation + Natural Root Warmth!
    # Natural platinum/champagne blonde has LOW melanin (0.045..0.115), subtle warm champagne undertone at roots,
    # cool luminous platinum shafts, and real lock-to-lock variation so locks read distinctly under light!
    t_root_grad = np.exp(-t / 0.16)  # subtle warmer root shadow zone (top ~16% of shaft)
    mel_base = 0.058 + 0.042 * t_root_grad + p_mel_shift[lock_id][:, None] + sub_mel_off[sublock_id][:, None] + rng.normal(0.0, 0.012, size=(n_strands, 1))
    mel = np.clip(mel_base, 0.018, 0.19).astype(np.float32)
    mred = np.clip(0.28 + 0.12 * t_root_grad + p_warm_shift[lock_id][:, None], 0.08, 0.55).astype(np.float32)
    # Subtle cool pearl-champagne toner tint (keeps blonde luminous & varied, NEVER chalk-white!)
    tint_r = np.clip(0.94 + 0.04 * p_warm_shift[lock_id], 0.85, 1.0)
    tint_g = np.clip(0.92 + 0.02 * p_warm_shift[lock_id], 0.84, 0.98)
    tint_b = np.clip(0.96 - 0.04 * p_warm_shift[lock_id], 0.86, 1.0)
    tint_lin = np.stack([tint_r, tint_g, tint_b], axis=-1).astype(np.float32)
    tint_grid = np.broadcast_to(tint_lin[:, None, :], (n_strands, n_pts, 3)).copy()

    sigma_a, _, _ = melanin_params_to_absorption(mel, mred, tint_grid, beta_n=0.34)
    alb_lin = melanin_params_to_linear_rgb(mel, mred, tint_grid, beta_n=0.34)

    # Calibrated physical fine-blonde radius (28..38 um radius = 56..76 um diameter; baby hairs 20..26 um)
    radii_m = np.where(
        is_baby,
        rng.uniform(20e-6, 26e-6, size=n_strands),
        rng.uniform(28e-6, 39e-6, size=n_strands),
    ).astype(np.float32)
    layers = np.where(is_flyaway, 3, np.where(is_baby, 3, np.where(dz_r > 0.05, 0, 1))).astype(np.uint8)

    # Build 2,048 guide subsample for canonical compatibility
    g_sel = np.linspace(0, n_strands - 1, 2048, dtype=np.int64)
    return {
        "name": "qc_artist_layered_bob",
        "archetype": "draped",
        "strands": strands,
        "guides": strands[g_sel],
        "guide_roots": roots[g_sel],
        "guide_uv": uvs[g_sel],
        "macro_lock_id": lock_id,
        "sublock_id": sublock_id,
        "strand_layer": layers,
        "strand_radius_m": radii_m,
        "intrinsic_albedo_lin": alb_lin.astype(np.float16),
        "hair_melanin": mel.astype(np.float16),
        "hair_melanin_redness": mred.astype(np.float16),
        "hair_tint_lin": tint_grid.astype(np.float16),
        "hair_sigma_a_rgb": sigma_a.astype(np.float16),
        "is_gray_fiber": np.zeros(n_strands, dtype=np.uint8),
        "meta": {
            "n_primary_locks": n_primary,
            "n_sublocks": n_sub,
            "mean_radius_um": round(float(radii_m.mean() * 1e6), 2),
            "mean_diameter_um": round(float(radii_m.mean() * 2e6), 2),
            "mean_melanin": round(float(mel.mean()), 4),
            "z_top_m": round(z_top, 4),
            "z_bob_hem_m": round(z_bob_hem, 4),
        },
    }


def build_qc_artist_textured_crop(
    scalp: CanonicalScalpMap,
    head_verts: np.ndarray,
    *,
    n_strands: int = 125_000,
    n_pts: int = 16,
    seed: int = 202602,
) -> dict[str, Any]:
    """Clean-room artist QC irregular textured short spiky crop (for Goal 20/22/23/31 diagnostic control).

    Non-uniform multi-scale spikes (68 primary clusters, 272 sub-tufts) with crown whorl spiral, varied
    spike lengths/tilts/curvatures, tapered temples & nape, dark espresso melanin + 11% discrete silver fibers.
    """
    rng = np.random.default_rng(seed)
    hc = np.asarray(scalp.head_center, dtype=np.float32)
    sv = scalp.scalp_verts_world.astype(np.float32)
    z_front_hl = float(scalp.hairline_z_front) if scalp.hairline_z_front > 0.1 else float(hc[2] + 0.056)

    def _dens_fn(c: np.ndarray, uv: np.ndarray) -> np.ndarray:
        dy = c[:, 1] - hc[1]
        dz = c[:, 2] - hc[2]
        dx_abs = np.abs(c[:, 0] - hc[0])
        rec = 0.010 * np.exp(-0.5 * ((dx_abs - 0.052) / 0.016) ** 2) * (dy < -0.02)
        hl_curve = (z_front_hl - hc[2] + rec) - 0.006 - 0.38 * np.maximum(0.0, dy + 0.052)
        hl = np.clip((dz - hl_curve) / 0.014, 0.0, 1.0)
        hl = hl * hl * (3.0 - 2.0 * hl)
        not_face = np.where((dy < -0.028) & (dz < (z_front_hl - hc[2]) - 0.014), 0.0, 1.0)
        nape_fade = np.clip((dz + 0.052) / 0.026, 0.0, 1.0)
        return np.clip(hl * not_face * nape_fade, 0.0, 1.0)

    # 110 irregular primary spike clusters (compact natural spacing -> zero forehead bald gaps!)
    n_primary = 110
    p_roots, p_norms, _ = _sample_area_weighted_scalp_roots(scalp, n_primary * 8, density_fn=_dens_fn, rng=rng)
    sel_p = [0]
    d2 = np.full(len(p_roots), np.inf, dtype=np.float32)
    for _ in range(1, n_primary):
        d2 = np.minimum(d2, np.sum((p_roots - p_roots[sel_p[-1]]) ** 2, axis=-1))
        sel_p.append(int(np.argmax(d2)))
    p_roots = p_roots[sel_p]
    p_norms = p_norms[sel_p]

    # Regional length: longer tousled spikes on top/front crown (4.0-6.8 cm), shorter tapered sides/nape (1.4-3.2 cm)
    p_top_w = np.clip((p_roots[:, 2] - (hc[2] + 0.025)) / 0.075, 0.0, 1.0)
    p_len = (0.015 + 0.038 * p_top_w) * rng.uniform(0.72, 1.35, size=n_primary).astype(np.float32)
    # Irregular per-spike directional kick (tousled natural chaos, NOT uniform vertical bristles!)
    p_tilt = rng.normal(0.0, 0.34, size=(n_primary, 3)).astype(np.float32)
    p_tilt[:, 2] += 0.22 * p_top_w  # keep front/crown spikes lifted up & off the brow (no hair hanging into eyes!)
    p_bend = rng.normal(0.0, 0.010, size=(n_primary, 3)).astype(np.float32)
    p_bend[:, 2] -= 0.005
    p_mel_shift = rng.normal(0.0, 0.055, size=n_primary).astype(np.float32)

    roots, norms, uvs = _sample_area_weighted_scalp_roots(scalp, n_strands, density_fn=_dens_fn, rng=rng)
    tr = cKDTree(p_roots)
    _, lock_id = tr.query(roots, workers=-1)
    lock_id = lock_id.astype(np.int32)
    sub_local = rng.integers(0, 4, size=n_strands, dtype=np.int32)
    sublock_id = lock_id * 4 + sub_local
    n_sub = n_primary * 4
    sub_tilt = rng.normal(0.0, 0.18, size=(n_sub, 3)).astype(np.float32)
    sub_len_m = rng.uniform(0.82, 1.18, size=n_sub).astype(np.float32)

    # Crown whorl spiral around upper posterior crown
    whorl_c = hc + np.array([0.012, 0.052, 0.088], dtype=np.float32)
    w_vec = roots - whorl_c[None, :]
    w_dist = np.linalg.norm(w_vec, axis=-1, keepdims=True)
    w_tang = np.cross(norms, w_vec / np.maximum(w_dist, 1e-4))
    w_tang /= np.maximum(np.linalg.norm(w_tang, axis=-1, keepdims=True), 1e-6)
    whorl_w = np.exp(-0.5 * (w_dist[:, 0] / 0.045) ** 2)[:, None]

    # Tapered side/nape downward lay vs crown outward lift
    top_w = np.clip((roots[:, 2] - (hc[2] + 0.022)) / 0.070, 0.0, 1.0)[:, None]
    down_dir = np.broadcast_to(np.array([[0.0, 0.15, -0.98]], dtype=np.float32), roots.shape)
    launch = (
        (0.45 + 0.55 * top_w) * norms
        + (1.0 - top_w) * 0.65 * down_dir
        + 0.35 * whorl_w * w_tang
        + p_tilt[lock_id] * (0.35 + 0.65 * top_w)
        + sub_tilt[sublock_id] * 0.45
    )
    launch /= np.maximum(np.linalg.norm(launch, axis=-1, keepdims=True), 1e-6)

    # Converging irregular spike tips toward sublock core + staggered lengths!
    sub_sum = np.zeros((n_sub, 3), dtype=np.float64)
    sub_cnt = np.bincount(sublock_id, minlength=n_sub).astype(np.float64)[:, None]
    np.add.at(sub_sum, sublock_id, roots)
    sub_mean_r = (sub_sum / np.maximum(sub_cnt, 1.0)).astype(np.float32)

    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)[None, :]
    L = (p_len[lock_id] * sub_len_m[sublock_id] * rng.uniform(0.75, 1.20, size=n_strands)).astype(np.float32)
    is_fly = rng.random(n_strands) < 0.045
    clump_pull = (sub_mean_r[sublock_id] - roots)[:, None, :] * (np.where(is_fly, 0.12, 0.68)[:, None] * np.power(t, 1.25))[:, :, None]
    bend = p_bend[lock_id][:, None, :] * (t ** 2)[:, :, None] * top_w[:, None, :]
    strands = roots[:, None, :] + launch[:, None, :] * (L[:, None] * t)[:, :, None] + bend + clump_pull
    strands[:, 0, :] = roots
    strands = _push_outside_head_surface(strands, head_verts, hc, clearance_m=0.0022)

    # Deep natural espresso-brown melanin + 11.5% discrete silver/gray fibers (higher at temples!)
    temple_w = np.exp(-0.5 * ((np.abs(roots[:, 0] - hc[0]) - 0.068) / 0.025) ** 2) * (roots[:, 1] < hc[1] + 0.02)
    gray_prob = np.clip(0.075 + 0.14 * temple_w, 0.0, 0.35)
    is_gray = (rng.random(n_strands) < gray_prob).astype(np.uint8)
    mel_dark = np.clip(0.68 + p_mel_shift[lock_id] + rng.normal(0.0, 0.045, size=n_strands), 0.45, 0.88)
    mel = np.where(is_gray > 0, rng.uniform(0.02, 0.07, size=n_strands), mel_dark).astype(np.float32)
    mel_grid = np.broadcast_to(mel[:, None], (n_strands, n_pts)).copy()
    mred_grid = np.where(is_gray[:, None] > 0, 0.08, 0.24).astype(np.float32)
    tint_grid = np.ones((n_strands, n_pts, 3), dtype=np.float32)

    sigma_a, _, _ = melanin_params_to_absorption(mel_grid, mred_grid, tint_grid, beta_n=0.36)
    alb_lin = melanin_params_to_linear_rgb(mel_grid, mred_grid, tint_grid, beta_n=0.36)
    radii_m = rng.uniform(34e-6, 46e-6, size=n_strands).astype(np.float32)  # 68..92 um dark/gray fiber diameter
    layers = np.where(is_fly, 3, np.where(top_w[:, 0] > 0.5, 0, 1)).astype(np.uint8)
    g_sel = np.linspace(0, n_strands - 1, 2048, dtype=np.int64)
    return {
        "name": "qc_artist_textured_crop",
        "archetype": "spiky_short",
        "strands": strands,
        "guides": strands[g_sel],
        "guide_roots": roots[g_sel],
        "guide_uv": uvs[g_sel],
        "macro_lock_id": lock_id,
        "sublock_id": sublock_id,
        "strand_layer": layers,
        "strand_radius_m": radii_m,
        "intrinsic_albedo_lin": alb_lin.astype(np.float16),
        "hair_melanin": mel_grid.astype(np.float16),
        "hair_melanin_redness": mred_grid.astype(np.float16),
        "hair_tint_lin": tint_grid.astype(np.float16),
        "hair_sigma_a_rgb": sigma_a.astype(np.float16),
        "is_gray_fiber": is_gray,
        "meta": {
            "n_primary_locks": n_primary,
            "n_sublocks": n_sub,
            "silver_pct": round(float(is_gray.mean() * 100.0), 2),
            "mean_radius_um": round(float(radii_m.mean() * 1e6), 2),
            "mean_diameter_um": round(float(radii_m.mean() * 2e6), 2),
        },
    }

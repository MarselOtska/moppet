"""Upstream UV collar, clavicle, and shoulder continuity helpers for Stage 03 (`bake_skin_pbr`).

Eliminates three structural collar/shoulder defects across all head/body adapters (Vitruvian & MPFB2):
  1. Mid-island sawtooth `uv_valid` cutoff (`tri_hw > 0.005`) and non-gutter `uv_dilate` smearing.
  2. Self-harmonization fallback (`body_src_rgb = albedo_rgb`) when CC0 body priors are unavailable.
  3. Pipeline order inversion (pre-finish / pre-beard-removal body harmonization punched over post-finish nape).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from moppet.skin.rust_ops import (
    linear_to_srgb_np,
    oklab_to_srgb_np,
    srgb_to_linear_np,
    srgb_to_oklab_np,
    uv_dilate,
)
from moppet.skin.skingen import _cie76_delta_e, _srgb_to_cie_lab_f32


def _quintic_smoothstep(t: np.ndarray) -> np.ndarray:
    c = np.clip(t, 0.0, 1.0).astype(np.float32)
    return (c * c * c * (c * (6.0 * c - 15.0) + 10.0)).astype(np.float32)


def rasterize_full_mesh_uv_island_mask(
    tri_uvs: np.ndarray,
    tex_size: int,
    head_uv_valid: np.ndarray,
    *,
    body_tri_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Rasterize ALL mesh triangles (head + neck + clavicle + shoulder + body) into an exact boolean UV island mask.

    Rasterizes directly at exact `tex_size` into a 1-byte `uint8` mask (`16 MiB` at 4K, `< 35 ms`) with
    ZERO low-res upsampling dilation overhang. When `body_tri_mask` (`tri_hw <= 0.005`, the complement
    of `rasterize_uv_geometry`) is supplied, `cv2.fillConvexPoly` ONLY rasterizes non-head triangles and
    unions with exact pixel-center `head_uv_valid` — preventing inclusive `fillConvexPoly` 1-px borders
    along head/occiput UV seams (`u=0.008` / `u=0.742`) from ever creating ghost `~head_uv_valid` pixels.
    """
    t = int(tex_size)
    head_valid_b = np.asarray(head_uv_valid, dtype=bool)
    if head_valid_b.shape != (t, t):
        raise ValueError(f"head_uv_valid shape {head_valid_b.shape} != {(t, t)}")

    uvs = np.asarray(tri_uvs, dtype=np.float32)
    if uvs.ndim != 3 or uvs.shape[1:] != (3, 2) or len(uvs) == 0:
        return head_valid_b.copy()

    scale = float(t - 1)
    u = uvs[:, :, 0]
    v = uvs[:, :, 1]
    finite = np.all(np.isfinite(u) & np.isfinite(v), axis=1)
    in_range = (
        finite
        & (u.max(axis=1) >= 0.0)
        & (u.min(axis=1) <= 1.0)
        & (v.max(axis=1) >= 0.0)
        & (v.min(axis=1) <= 1.0)
    )
    if body_tri_mask is not None:
        btm = np.asarray(body_tri_mask, dtype=bool)
        if btm.shape != (len(uvs),):
            raise ValueError(f"body_tri_mask shape {btm.shape} != {(len(uvs),)}")
        in_range = in_range & btm
    if not np.any(in_range):
        return head_valid_b.copy()

    px = np.clip(np.rint(u[in_range] * scale), 0, t - 1).astype(np.int32)
    py = np.clip(np.rint((1.0 - v[in_range]) * scale), 0, t - 1).astype(np.int32)

    mask_u8 = np.zeros((t, t), dtype=np.uint8)
    mask_u8[py.ravel(), px.ravel()] = 1
    cx = np.clip((px[:, 0] + px[:, 1] + px[:, 2]) // 3, 0, t - 1)
    cy = np.clip((py[:, 0] + py[:, 1] + py[:, 2]) // 3, 0, t - 1)
    mask_u8[cy, cx] = 1

    dx = px.max(axis=1) - px.min(axis=1)
    dy = py.max(axis=1) - py.min(axis=1)
    large = np.nonzero((dx > 1) | (dy > 1))[0]
    if len(large) > 0:
        pts = np.stack([px[large], py[large]], axis=-1)
        for tri in pts:
            cv2.fillConvexPoly(mask_u8, tri, 1)

    return ((mask_u8 > 0) | head_valid_b).astype(bool)


def build_smooth_collar_head_weight(
    uv_hw: np.ndarray,
    head_uv_valid: np.ndarray,
    uv_island_valid: np.ndarray,
    tex_size: int,
    *,
    hw_zero: float = 0.20,
    hw_one: float = 0.46,
) -> np.ndarray:
    """Build a C²-smooth collar blend weight `w_collar` in `[0.0, 1.0]`.

    - `1.0` across face, ears, scalp, and upper neck (`uv_hw >= hw_one`), including UV island seams.
    - Quintic C² smoothstep across `uv_hw` in `[hw_zero, hw_one]` (mid-to-lower neck).
    - Strictly `0.0` well before the `tri_hw = 0.005` sawtooth `head_uv_valid` boundary and
      everywhere on `uv_island_valid & ~head_uv_valid` (clavicles, shoulders, torso).
    """
    t = int(tex_size)
    head_v = np.asarray(head_uv_valid, dtype=bool)
    island_v = np.asarray(uv_island_valid, dtype=bool) | head_v
    hw_f = np.where(head_v, np.clip(np.asarray(uv_hw, dtype=np.float32), 0.0, 1.0), 0.0)

    # Normalized Gaussian convolution strictly inside `uv_island_valid` so UV gutters never pull
    # scalp/ear/face seams down, while live body triangles (`island_v & ~head_v`, hw=0) naturally
    # carry the collar smoothly to 0.
    island_f = island_v.astype(np.float32)
    sig_hw = max(3.0, float(t) / 256.0)
    num = cv2.GaussianBlur(hw_f * island_f, (0, 0), sigmaX=sig_hw)
    den = np.maximum(cv2.GaussianBlur(island_f, (0, 0), sigmaX=sig_hw), 1e-5)
    hw_smooth = np.where(island_v, num / den, 0.0).astype(np.float32)

    span = max(float(hw_one) - float(hw_zero), 1e-4)
    w_collar = _quintic_smoothstep((hw_smooth - float(hw_zero)) / span)
    w_collar = np.where(head_v, w_collar, 0.0).astype(np.float32)
    return w_collar


def _make_seamless_tile_noise(tile_size: int, rng: np.random.Generator, sigma: float = 0.85) -> np.ndarray:
    raw = rng.standard_normal((tile_size, tile_size)).astype(np.float32)
    if sigma > 0.0:
        pad_r = max(4, math.ceil(sigma * 3.0))
        padded = np.pad(raw, pad_r, mode="wrap")
        raw = cv2.GaussianBlur(padded, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REPLICATE)[
            pad_r:-pad_r, pad_r:-pad_r
        ]
    sd = float(np.std(raw))
    if sd > 1e-6:
        raw /= sd
    return raw


def synthesize_clean_body_prior_rgb(
    albedo_rgb: np.ndarray,
    clean_head_mask: np.ndarray,
    tex_size: int,
    *,
    seed: int = 2027,
) -> np.ndarray:
    """Synthesize a clean, palette-universal body skin prior with subject-matched micro-pore grain.

    Used when CC0 body textures are unavailable (e.g. MPFB2 adapters or isolated worktrees) so
    the pipeline NEVER falls back to harmonizing `albedo_rgb` against itself.
    """
    t = int(tex_size)
    alb = np.clip(np.asarray(albedo_rgb, dtype=np.float32), 0.0, 1.0)
    mask = np.asarray(clean_head_mask, dtype=bool)
    if mask.shape != alb.shape[:2] or int(mask.sum()) < 32:
        mask = np.ones(alb.shape[:2], dtype=bool)

    samples = alb[mask]
    lum = 0.2126 * samples[:, 0] + 0.7152 * samples[:, 1] + 0.0722 * samples[:, 2]
    lo_l, hi_l = float(np.percentile(lum, 30)), float(np.percentile(lum, 85))
    mid = (lum >= lo_l) & (lum <= hi_l)
    clean_rgb = np.median(samples[mid] if int(mid.sum()) >= 16 else samples, axis=0).astype(np.float32)
    base_oklab = srgb_to_oklab_np(clean_rgb.reshape(1, 1, 3))[0, 0]

    # Measure the subject's own clean high-frequency skin grain amplitude (clamped to realistic range)
    alb_lp = cv2.GaussianBlur(alb, (0, 0), sigmaX=max(3.0, float(alb.shape[1]) / 180.0))
    hf_lum = 0.2126 * (alb[..., 0] - alb_lp[..., 0]) + 0.7152 * (alb[..., 1] - alb_lp[..., 1]) + 0.0722 * (alb[..., 2] - alb_lp[..., 2])
    subj_hf_std = float(np.clip(np.std(hf_lum[mask]), 0.0020, 0.014))

    rng = np.random.default_rng(int(seed))
    # Subtle coarse dermal mottle (in OKLab units: 0.0018 L ~= 0.18 CIE L*, 0.0006 a/b ~= 0.24 CIE a*/b*)
    coarse_l = cv2.resize(rng.standard_normal((64, 64)).astype(np.float32), (t, t), interpolation=cv2.INTER_CUBIC)
    coarse_a = cv2.resize(rng.standard_normal((48, 48)).astype(np.float32), (t, t), interpolation=cv2.INTER_CUBIC)
    coarse_b = cv2.resize(rng.standard_normal((48, 48)).astype(np.float32), (t, t), interpolation=cv2.INTER_CUBIC)

    # Medium & fine micro-pore grain from two prime-sized seamless tiles (period > 99,000 px -> zero tiling!)
    t1 = _make_seamless_tile_noise(257, rng, sigma=1.1)
    t2 = _make_seamless_tile_noise(389, rng, sigma=0.7)
    r1y, r1x = (t + 256) // 257, (t + 256) // 257
    r2y, r2x = (t + 388) // 389, (t + 388) // 389
    pore_l = (0.55 * np.tile(t1, (r1y, r1x))[:t, :t] + 0.45 * np.tile(t2, (r2y, r2x))[:t, :t]).astype(np.float32)

    ok_l = np.clip(float(base_oklab[0]) + 0.0018 * coarse_l + (subj_hf_std * 0.55) * pore_l, 0.02, 0.99)
    ok_a = float(base_oklab[1]) + 0.0006 * coarse_a + (subj_hf_std * 0.06) * pore_l
    ok_b = float(base_oklab[2]) + 0.0006 * coarse_b + (subj_hf_std * 0.06) * pore_l
    prior_oklab = np.stack([ok_l, ok_a, ok_b], axis=-1).astype(np.float32)
    return np.clip(oklab_to_srgb_np(prior_oklab), 0.0, 1.0).astype(np.float32)


def _laplacian_pyramid_blend_linear(
    body_lin: np.ndarray,
    head_lin: np.ndarray,
    w_head: np.ndarray,
    *,
    levels: int = 4,
) -> np.ndarray:
    """4-level linear-RGB Burt-Adelson Laplacian pyramid blend (`w_head=0 -> body_lin`, `w_head=1 -> head_lin`)."""
    h, w = head_lin.shape[:2]
    max_lv = 0
    s = min(h, w)
    while s >= 32 and max_lv < int(levels):
        s //= 2
        max_lv += 1
    if max_lv <= 0:
        m = np.clip(w_head, 0.0, 1.0)[..., None]
        return np.clip(body_lin * (1.0 - m) + head_lin * m, 0.0, 1.0).astype(np.float32)

    gb = [body_lin.astype(np.float32)]
    gh = [head_lin.astype(np.float32)]
    gm = [np.clip(w_head.astype(np.float32), 0.0, 1.0)]
    for _ in range(max_lv):
        gb.append(cv2.pyrDown(gb[-1]))
        gh.append(cv2.pyrDown(gh[-1]))
        gm.append(cv2.pyrDown(gm[-1]))

    blended_lap: list[np.ndarray] = []
    for i in range(max_lv):
        hi, wi = gb[i].shape[:2]
        ub = cv2.resize(cv2.pyrUp(gb[i + 1]), (wi, hi), interpolation=cv2.INTER_LINEAR)
        uh = cv2.resize(cv2.pyrUp(gh[i + 1]), (wi, hi), interpolation=cv2.INTER_LINEAR)
        lb = gb[i] - ub
        lh = gh[i] - uh
        mi = gm[i][..., None]
        blended_lap.append(lb * (1.0 - mi) + lh * mi)

    m_last = gm[-1][..., None]
    out = gb[-1] * (1.0 - m_last) + gh[-1] * m_last
    for i in range(max_lv - 1, -1, -1):
        hi, wi = blended_lap[i].shape[:2]
        out = cv2.resize(cv2.pyrUp(out), (wi, hi), interpolation=cv2.INTER_LINEAR) + blended_lap[i]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def harmonize_and_blend_collar_multiband(
    head_albedo_srgb: np.ndarray,
    body_prior_srgb: np.ndarray,
    clean_neck_ref_mask: np.ndarray,
    w_collar: np.ndarray,
    uv_island_valid: np.ndarray,
    *,
    strength: float = 0.96,
    preserve_grain: float = 0.88,
    levels: int = 4,
    uv_pos: np.ndarray | None = None,
    uv_hw: np.ndarray | None = None,
    covered: np.ndarray | None = None,
    eye_sockets: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """OKLab-harmonize `body_prior_srgb` against post-finish, post-beard-removal `head_albedo_srgb`
    and composite across `w_collar` via a 4-level linear-RGB Burt-Adelson Laplacian pyramid.

    Computes target OKLab mean/std strictly over live non-gutter shoulder/body island pixels in
    float64 (preventing black-gutter bias and 4K float32 mantissa saturation), then applies the
    grain-preserving affine OKLab transfer uniformly across the full image so `0 < w_collar < 1`
    stays matched everywhere. When 3D socket/coverage inputs are provided, smoothly hands off
    grazing `covered` sub-ear lateral-neck projection artifacts (`dy > 0.42*ipd`, `dz < -0.62*ipd`)
    into the post-finish harmonized body prior without touching uncovered posterior nape skin.

    Returns `(blended_srgb, harmonized_body_srgb, delta_e_before, delta_e_after)`.
    """
    head_srgb = np.clip(np.asarray(head_albedo_srgb, dtype=np.float32), 0.0, 1.0)
    h, w = head_srgb.shape[:2]
    body_src = np.clip(np.asarray(body_prior_srgb, dtype=np.float32), 0.0, 1.0)
    if body_src.shape[:2] != (h, w):
        body_src = cv2.resize(body_src, (w, h), interpolation=cv2.INTER_LINEAR)

    ref_m = np.asarray(clean_neck_ref_mask, dtype=bool)
    if not np.any(ref_m):
        ref_m = np.ones((h, w), dtype=bool)
    island_v = np.asarray(uv_island_valid, dtype=bool)
    w_col = np.clip(np.asarray(w_collar, dtype=np.float32), 0.0, 1.0).copy()

    # Evaluate target body stats strictly on live, non-black body/shoulder skin texels
    body_lum = 0.2126 * body_src[..., 0] + 0.7152 * body_src[..., 1] + 0.0722 * body_src[..., 2]
    body_eval = island_v & (w_col < 0.85) & (body_lum > 0.04)
    if int(body_eval.sum()) < 64:
        body_eval = island_v & (body_lum > 0.04)
    if int(body_eval.sum()) < 64:
        body_eval = np.ones((h, w), dtype=bool)

    head_lab_ref = srgb_to_oklab_np(head_srgb[ref_m].reshape(-1, 1, 3)).reshape(-1, 3)
    src_mean_lab = np.mean(head_lab_ref, axis=0, dtype=np.float64).astype(np.float32)
    src_std_lab = np.std(head_lab_ref, axis=0, dtype=np.float64).astype(np.float32)

    body_lab = srgb_to_oklab_np(body_src)
    body_lab_eval = body_lab[body_eval]
    tgt_mean_lab = np.mean(body_lab_eval, axis=0, dtype=np.float64).astype(np.float32)
    tgt_std_lab = np.std(body_lab_eval, axis=0, dtype=np.float64).astype(np.float32)

    head_mean_rgb = np.mean(head_srgb[ref_m], axis=0, dtype=np.float64).astype(np.float32)
    body_mean_before = np.mean(body_src[body_eval], axis=0, dtype=np.float64).astype(np.float32)
    de_before = _cie76_delta_e(head_mean_rgb, body_mean_before)

    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        harmonized_body = body_src.copy()
        de_after = de_before
    else:
        if s >= 1.0:
            eff_s = 1.0
        else:
            jump = float(np.clip((de_before - 8.0) / 20.0, 0.0, 1.0))
            eff_s = 1.0 - (1.0 - s) * (1.0 - s * jump)

        gain = np.ones(3, dtype=np.float32)
        for ch in range(3):
            if tgt_std_lab[ch] > 1e-4:
                gain[ch] = float(np.clip(src_std_lab[ch] / tgt_std_lab[ch], 0.55, 1.65))

        eff_grain = float(np.clip(preserve_grain, 0.0, 1.0))
        if eff_grain > 1e-5:
            lp_l = cv2.GaussianBlur(body_lab[..., 0], (0, 0), sigmaX=max(2.0, float(h) / 512.0))
            hp_l = body_lab[..., 0] - lp_l
            hp_gain = gain[0] * (1.0 - eff_grain) + eff_grain
            l_trans = (lp_l - tgt_mean_lab[0]) * gain[0] + src_mean_lab[0] + hp_l * hp_gain
        else:
            l_trans = (body_lab[..., 0] - tgt_mean_lab[0]) * gain[0] + src_mean_lab[0]

        a_trans = (body_lab[..., 1] - tgt_mean_lab[1]) * gain[1] + src_mean_lab[1]
        b_trans = (body_lab[..., 2] - tgt_mean_lab[2]) * gain[2] + src_mean_lab[2]

        out_lab = np.stack(
            [
                body_lab[..., 0] + (l_trans - body_lab[..., 0]) * eff_s,
                body_lab[..., 1] + (a_trans - body_lab[..., 1]) * eff_s,
                body_lab[..., 2] + (b_trans - body_lab[..., 2]) * eff_s,
            ],
            axis=-1,
        ).astype(np.float32)
        harmonized_body = np.clip(oklab_to_srgb_np(out_lab), 0.0, 1.0).astype(np.float32)
        del out_lab
        body_mean_after = np.mean(harmonized_body[body_eval], axis=0, dtype=np.float64).astype(np.float32)
        de_after = _cie76_delta_e(head_mean_rgb, body_mean_after)
    del body_lab

    # Strictly `covered`-gated sub-ear lateral-posterior neck handoff: removes grazing profile/45deg
    # neck/collar projection wrinkles directly below the earlobe without touching uncovered nape (`~covered`),
    # ears (`dz >= -0.62*ipd`), or anterior jaw/beard (`dy <= 0.42*ipd`).
    if (
        uv_pos is not None
        and uv_hw is not None
        and covered is not None
        and eye_sockets
        and "left" in eye_sockets
        and "right" in eye_sockets
    ):
        cl = np.asarray(eye_sockets["left"]["center"], dtype=np.float32)
        cr = np.asarray(eye_sockets["right"]["center"], dtype=np.float32)
        em = 0.5 * (cl + cr)
        ipd = max(float(np.linalg.norm(cl - cr)), 0.056)
        dy_n = (uv_pos[..., 1].astype(np.float32) - em[1]) / ipd
        dz_n = (uv_pos[..., 2].astype(np.float32) - em[2]) / ipd
        cov_soft = cv2.GaussianBlur(covered.astype(np.float32), (0, 0), sigmaX=max(4.0, float(h) / 256.0))
        below_ear = _quintic_smoothstep((-0.62 - dz_n) / 0.28)
        behind_jaw = _quintic_smoothstep((dy_n - 0.42) / 0.26)
        neck_hw = 1.0 - _quintic_smoothstep((uv_hw.astype(np.float32) - 0.72) / 0.18)
        lat_scm_clean = np.clip(cov_soft * below_ear * behind_jaw * neck_hw * 0.88, 0.0, 0.88)
        w_col = (w_col * (1.0 - lat_scm_clean)).astype(np.float32)

    # Pad `w_collar`, `head_srgb`, and `harmonized_body` into UV gutters (~uv_island_valid) BEFORE
    # running the 4-level Laplacian pyramid so `cv2.pyrDown` NEVER bleeds black/0.55 gutter pixels
    # across UV seams (`u=0.008` / `u=0.742` sagittal midline!).
    if np.any(island_v) and np.any(~island_v):
        iv_f = island_v.astype(np.float32)
        ws = min(512, h)
        if ws < h:
            w_s = cv2.resize(w_col, (ws, ws), interpolation=cv2.INTER_LINEAR)
            iv_s = (cv2.resize(island_v.astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
            w_pad_s = uv_dilate(w_s, iv_s, iterations=12)
            w_pad = np.where(island_v, w_col, cv2.resize(w_pad_s, (w, h), interpolation=cv2.INTER_LINEAR)).astype(np.float32)
        else:
            w_pad = uv_dilate(w_col, iv_f, iterations=12)
        head_srgb_pad = uv_dilate(head_srgb, iv_f, iterations=16)
        body_srgb_pad = uv_dilate(harmonized_body, iv_f, iterations=16)
    else:
        w_pad = w_col
        head_srgb_pad = head_srgb
        body_srgb_pad = harmonized_body

    head_lin = srgb_to_linear_np(head_srgb_pad)
    body_lin = srgb_to_linear_np(body_srgb_pad)
    del head_srgb_pad, body_srgb_pad
    # Replace pixels where w_pad == 0 (already 100% body domain) with body_lin before pyramid downsampling
    # so zero unprojected/sawtooth pixels ever contaminate pyramid levels.
    head_lin_safe = np.where(w_pad[..., None] > 1e-4, head_lin, body_lin)

    blended_lin = _laplacian_pyramid_blend_linear(body_lin, head_lin_safe, w_pad, levels=int(levels))
    blended_srgb = np.clip(linear_to_srgb_np(blended_lin), 0.0, 1.0).astype(np.float32)
    return blended_srgb, harmonized_body, float(de_before), float(de_after)


def measure_collar_diagonal_step_de(
    verts: np.ndarray,
    faces: np.ndarray,
    tri_uvs: np.ndarray,
    head_weight: np.ndarray,
    albedo_srgb: np.ndarray,
    *,
    hw_band_max: float = 0.48,
) -> dict[str, Any]:
    """Measure mesh-edge adjacent triangle-pair CIE L*a*b* DeltaE across the neck/collar/shoulder zone.

    Evaluates ALL shared mesh edges (horizontal, vertical, diagonal, and cross-UV-tile) in the
    neck-to-shoulder transition (`tri_hw_mean <= hw_band_max`) and isolates edges straddling the
    legacy `tri_hw = 0.005` rasterization cutoff (`straddle_005_*`).
    """
    f_arr = np.asarray(faces, dtype=np.int64)
    uv_arr = np.asarray(tri_uvs, dtype=np.float32)
    hw_v = np.asarray(head_weight, dtype=np.float32)
    alb = np.clip(np.asarray(albedo_srgb, dtype=np.float32), 0.0, 1.0)
    h, w = alb.shape[:2]

    if len(f_arr) == 0 or len(uv_arr) != len(f_arr):
        return {
            "collar_pair_count": 0,
            "collar_adj_tri_de_median": 0.0,
            "collar_adj_tri_de_p95": 0.0,
            "collar_adj_tri_de_p99": 0.0,
            "collar_adj_tri_de_max": 0.0,
            "straddle_005_pair_count": 0,
            "straddle_005_de_p95": 0.0,
            "straddle_005_de_max": 0.0,
        }

    tri_hw_vals = hw_v[f_arr]
    tri_hw_mean = tri_hw_vals.mean(axis=1)
    tri_hw_max = tri_hw_vals.max(axis=1)

    uv_c = uv_arr.mean(axis=1)
    valid_tri = (
        np.isfinite(uv_c[:, 0])
        & np.isfinite(uv_c[:, 1])
        & (uv_c[:, 0] >= 0.0)
        & (uv_c[:, 0] <= 1.0)
        & (uv_c[:, 1] >= 0.0)
        & (uv_c[:, 1] <= 1.0)
    )

    # Sample albedo with 4-point symmetric interior triangle quadrature (centroid + 3 interior points
    # at 2/3 vertex + 1/6 + 1/6) to average each triangle's own interior without crossing mesh edges.
    def _sample_uv_bilinear(pts_uv: np.ndarray) -> np.ndarray:
        px = np.clip(pts_uv[:, 0] * float(w - 1), 0.0, float(w - 1))
        py = np.clip((1.0 - pts_uv[:, 1]) * float(h - 1), 0.0, float(h - 1))
        x0 = np.floor(px).astype(np.int32)
        y0 = np.floor(py).astype(np.int32)
        x1 = np.minimum(x0 + 1, w - 1)
        y1 = np.minimum(y0 + 1, h - 1)
        fx = (px - x0)[:, None].astype(np.float32)
        fy = (py - y0)[:, None].astype(np.float32)
        c00 = alb[y0, x0]
        c10 = alb[y0, x1]
        c01 = alb[y1, x0]
        c11 = alb[y1, x1]
        return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy

    q0 = uv_c
    q1 = (2.0 * uv_arr[:, 0] + uv_arr[:, 1] + uv_arr[:, 2]) * 0.25
    q2 = (uv_arr[:, 0] + 2.0 * uv_arr[:, 1] + uv_arr[:, 2]) * 0.25
    q3 = (uv_arr[:, 0] + uv_arr[:, 1] + 2.0 * uv_arr[:, 2]) * 0.25
    tri_rgb = 0.25 * (
        _sample_uv_bilinear(q0) + _sample_uv_bilinear(q1) + _sample_uv_bilinear(q2) + _sample_uv_bilinear(q3)
    )
    tri_lab = _srgb_to_cie_lab_f32(tri_rgb)

    # Build all undirected mesh edges and match adjacent face pairs
    e0 = f_arr[:, [0, 1]]
    e1 = f_arr[:, [1, 2]]
    e2 = f_arr[:, [2, 0]]
    edges = np.concatenate([e0, e1, e2], axis=0)
    ea = np.minimum(edges[:, 0], edges[:, 1])
    eb = np.maximum(edges[:, 0], edges[:, 1])
    f_ids = np.tile(np.arange(len(f_arr), dtype=np.int64), 3)

    order = np.lexsort((eb, ea))
    ea_s = ea[order]
    eb_s = eb[order]
    f_s = f_ids[order]
    same = (ea_s[:-1] == ea_s[1:]) & (eb_s[:-1] == eb_s[1:])
    fa = f_s[:-1][same]
    fb = f_s[1:][same]

    ok_pair = valid_tri[fa] & valid_tri[fb] & (fa != fb)
    fa = fa[ok_pair]
    fb = fb[ok_pair]

    max_hw_p = np.maximum(tri_hw_max[fa], tri_hw_max[fb])
    min_mean_p = np.minimum(tri_hw_mean[fa], tri_hw_mean[fb])
    max_mean_p = np.maximum(tri_hw_mean[fa], tri_hw_mean[fb])

    # Collar/shoulder band: pairs touching the neck-to-shoulder ramp (`hw_max > 0`) up to `hw_band_max`
    collar_sel = (max_hw_p > 0.0) & (min_mean_p <= float(hw_band_max)) & (max_mean_p <= float(hw_band_max) + 0.04)
    if np.any(collar_sel):
        c_de = np.linalg.norm(tri_lab[fa[collar_sel]] - tri_lab[fb[collar_sel]], axis=-1)
    else:
        c_de = np.zeros(0, dtype=np.float32)

    straddle_sel = (tri_hw_max[fa] > 0.005) ^ (tri_hw_max[fb] > 0.005)
    if np.any(straddle_sel):
        s_de = np.linalg.norm(tri_lab[fa[straddle_sel]] - tri_lab[fb[straddle_sel]], axis=-1)
    else:
        s_de = np.zeros(0, dtype=np.float32)

    return {
        "collar_pair_count": len(c_de),
        "collar_adj_tri_de_median": round(float(np.median(c_de)), 4) if len(c_de) else 0.0,
        "collar_adj_tri_de_p95": round(float(np.percentile(c_de, 95)), 4) if len(c_de) else 0.0,
        "collar_adj_tri_de_p99": round(float(np.percentile(c_de, 99)), 4) if len(c_de) else 0.0,
        "collar_adj_tri_de_max": round(float(np.max(c_de)), 4) if len(c_de) else 0.0,
        "straddle_005_pair_count": len(s_de),
        "straddle_005_de_p95": round(float(np.percentile(s_de, 95)), 4) if len(s_de) else 0.0,
        "straddle_005_de_max": round(float(np.max(s_de)), 4) if len(s_de) else 0.0,
    }


def suppress_baked_eyebrows_uv(
    albedo_rgb: np.ndarray,
    uv_pos: np.ndarray,
    uv_hw: np.ndarray,
    uv_valid: np.ndarray,
    covered: np.ndarray,
    eye_sockets: dict[str, Any] | None,
    *,
    suppression_strength: float = 0.88,
    has_3d_brows: bool = True,
    seed: int = 2028,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Adapter-agnostic OKLab baked-eyebrow suppression for bare skin beneath 3D eyebrows.

    Uses 3D metric eye-socket coordinates (`dz_b in [0.26*ipd, 0.70*ipd]`) rather than adapter-specific
    `zone_mask[..., 2]` (which on MPFB2 covers the entire brow ridge up to `0.52*ipd`), while strictly
    protecting the upper eyelid and eyeshadow zone (`dz_b <= 0.26*ipd`). Combines OKLab lightness drop
    and chromatic deviation so dark, blonde, tan, auburn, and silver brows are cleanly suppressed on
    both warm human skin and non-standard/lavender palettes.
    """
    supp_in = float(np.clip(suppression_strength, 0.0, 1.0))
    if supp_in <= 1e-4 or not eye_sockets or "left" not in eye_sockets or "right" not in eye_sockets:
        return albedo_rgb, {"applied": False, "reason": "disabled_or_no_sockets"}

    tex_h, tex_w = albedo_rgb.shape[:2]
    if not np.any(covered & uv_valid):
        return albedo_rgb, {"applied": False, "reason": "no_covered_uv"}

    cl_b = np.asarray(eye_sockets["left"]["center"], dtype=np.float32)
    cr_b = np.asarray(eye_sockets["right"]["center"], dtype=np.float32)
    em_b = 0.5 * (cl_b + cr_b)
    ipd_b = max(float(np.linalg.norm(cl_b - cr_b)), 0.056)

    # Compute detection & normalized bare-forehead fill at <=1024px to keep memory & runtime low at 4K.
    ws = min(tex_w, 1024)
    alb_s = cv2.resize(albedo_rgb, (ws, ws), interpolation=cv2.INTER_AREA) if ws != tex_w else albedo_rgb
    pos_s = cv2.resize(uv_pos.astype(np.float32), (ws, ws), interpolation=cv2.INTER_NEAREST) if ws != tex_w else uv_pos
    hw_s = cv2.resize(uv_hw.astype(np.float32), (ws, ws), interpolation=cv2.INTER_NEAREST) if ws != tex_w else uv_hw
    val_s = (cv2.resize(uv_valid.astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0) if ws != tex_w else uv_valid
    cov_s = (cv2.resize(covered.astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0) if ws != tex_w else covered

    adx_s = np.abs(pos_s[..., 0] - em_b[0])
    dy_s = pos_s[..., 1] - em_b[1]
    dz_s = pos_s[..., 2] - em_b[2]

    fore_clean = (
        cov_s
        & val_s
        & (hw_s > 0.50)
        & (adx_s < 0.75 * ipd_b)
        & (dz_s > 0.68 * ipd_b)
        & (dz_s < 1.18 * ipd_b)
        & (dy_s < 0.16 * ipd_b)
    )
    if int(fore_clean.sum()) < 64:
        return albedo_rgb, {"applied": False, "reason": "insufficient_forehead_ref"}

    # Adapter-agnostic 3D metric brow envelope: strictly 0.0 at dz <= 0.26*ipd (protects upper lid + eyeshadow!),
    # reaching medially to `0.065*ipd` to clear inner-head painted brow remnants cleanly.
    env_x = _quintic_smoothstep((adx_s - 0.065 * ipd_b) / (0.045 * ipd_b)) * (
        1.0 - _quintic_smoothstep((adx_s - 0.92 * ipd_b) / (0.10 * ipd_b))
    )
    env_z = _quintic_smoothstep((dz_s - 0.26 * ipd_b) / (0.05 * ipd_b)) * (
        1.0 - _quintic_smoothstep((dz_s - 0.60 * ipd_b) / (0.10 * ipd_b))
    )
    env_y = 1.0 - _quintic_smoothstep((dy_s - 0.10 * ipd_b) / (0.08 * ipd_b))
    brow_env_s = (env_x * env_z * env_y * (cov_s & val_s).astype(np.float32)).astype(np.float32)
    if float(brow_env_s.max()) < 0.05:
        return albedo_rgb, {"applied": False, "reason": "empty_brow_envelope"}

    ok_s = srgb_to_oklab_np(alb_s)
    fore_ok = ok_s[fore_clean]
    l0 = float(np.median(fore_ok[:, 0]))
    a0 = float(np.median(fore_ok[:, 1]))
    b0 = float(np.median(fore_ok[:, 2]))
    sig_l = max(float(np.std(fore_ok[:, 0])), 0.018)
    sig_ab = max(float(math.hypot(float(np.std(fore_ok[:, 1])), float(np.std(fore_ok[:, 2])))), 0.008)

    dark_sig = np.clip(((l0 - ok_s[..., 0]) - 1.15 * sig_l) / max(0.10, 3.0 * sig_l), 0.0, 1.0)
    chroma_dist = np.hypot(ok_s[..., 1] - a0, ok_s[..., 2] - b0)
    chroma_sig = np.clip((chroma_dist - 1.65 * sig_ab) / max(0.018, 3.2 * sig_ab), 0.0, 1.0)
    brow_prob_s = np.clip(np.maximum(dark_sig, 0.92 * chroma_sig), 0.0, 1.0) * brow_env_s

    # Slightly dilate & feather detected brow pixels so the full painted brow arch reaches 100% of
    # `eff_supp` across its width while its outer perimeter feathers smoothly into forehead skin.
    dil_k = max(5, round(ws / 150.0) | 1)
    brow_core = (brow_prob_s > 0.25).astype(np.uint8)
    brow_dil = cv2.dilate(brow_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))).astype(np.float32)
    brow_merged = np.maximum(brow_prob_s, brow_dil) * brow_env_s
    brow_soft_s = cv2.GaussianBlur(brow_merged, (0, 0), sigmaX=max(1.5, float(ws) / 320.0))

    eff_supp = float(np.clip(max(supp_in, 0.92) if has_3d_brows else supp_in, 0.0, 0.96))
    w_brow_s = np.clip(brow_soft_s * 1.35, 0.0, 1.0) * eff_supp * brow_env_s

    # Reconstruct bare supraorbital skin from surrounding non-brow forehead/temple skin
    fore_med_srgb = np.median(alb_s[fore_clean], axis=0).astype(np.float32)
    clean_for_fill = (
        cov_s
        & val_s
        & (hw_s > 0.48)
        & (dz_s > 0.27 * ipd_b)
        & (dz_s < 1.18 * ipd_b)
        & (dy_s < 0.18 * ipd_b)
        & (brow_merged < 0.18)
    ).astype(np.float32)
    sig_fill = max(10.0, float(ws) / 64.0)
    fill_num = cv2.GaussianBlur(alb_s * clean_for_fill[..., None], (0, 0), sigmaX=sig_fill)
    fill_den = cv2.GaussianBlur(clean_for_fill, (0, 0), sigmaX=sig_fill)[..., None]
    local_fill_s = np.where(
        fill_den > 1e-3,
        fill_num / np.maximum(fill_den, 1e-3),
        fore_med_srgb[None, None, :],
    ).astype(np.float32)
    bare_fill_s = np.clip(0.72 * local_fill_s + 0.28 * fore_med_srgb[None, None, :], 0.0, 1.0).astype(np.float32)

    if ws != tex_w:
        w_brow = cv2.resize(w_brow_s, (tex_w, tex_h), interpolation=cv2.INTER_LINEAR)
        bare_fill = cv2.resize(bare_fill_s, (tex_w, tex_h), interpolation=cv2.INTER_LINEAR)
    else:
        w_brow = w_brow_s
        bare_fill = bare_fill_s

    # Replace crisp painted brow streaks with subtle forehead-matched micro-pore grain (zero flat plastic patch)
    alb_lp_f = cv2.GaussianBlur(alb_s, (0, 0), sigmaX=max(2.0, float(ws) / 180.0))
    fore_hf_std = float(np.clip(np.std((alb_s - alb_lp_f)[fore_clean]), 0.002, 0.015))
    rng = np.random.default_rng(int(seed))
    pore_tile = _make_seamless_tile_noise(257, rng, sigma=0.9)
    ry, rx = (tex_h + 256) // 257, (tex_w + 256) // 257
    pore_grain = np.tile(pore_tile, (ry, rx))[:tex_h, :tex_w].astype(np.float32) * (fore_hf_std * 0.50)

    target_brow = np.clip(bare_fill + pore_grain[..., None], 0.0, 1.0).astype(np.float32)
    out_rgb = np.clip(albedo_rgb * (1.0 - w_brow[..., None]) + target_brow * w_brow[..., None], 0.0, 1.0).astype(
        np.float32
    )

    rep = {
        "applied": True,
        "effective_suppression": round(eff_supp, 4),
        "fore_ref_texels_work": int(fore_clean.sum()),
        "suppressed_texels_gt30_work": int((w_brow_s > 0.30).sum()),
        "max_weight": round(float(w_brow_s.max()), 4),
    }
    return out_rgb, rep


def suppress_baked_eyelid_lashes_and_aperture_uv(
    albedo_rgb: np.ndarray,
    uv_pos: np.ndarray,
    uv_valid: np.ndarray,
    eye_sockets: dict[str, Any] | None,
    *,
    seed: int = 2029,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove baked angular dark lash/aperture stamps on upper/lower eyelid margins in UV space.

    Pre-fills the adjacent eye-socket UV hole (`~uv_valid`), deep-socket (`dy > 0.14*ipd`), and
    extreme dark inner-margin pixels with normalized clean outer-eyelid skin BEFORE morphological
    closing so `cv2.MORPH_CLOSE` never bridges dark lash/pupil stamps with the adjacent dark eye-socket
    UV hole (eliminating angular dark margin stamps exposed when eyelids close during full blink).
    """
    if not eye_sockets or "left" not in eye_sockets or "right" not in eye_sockets:
        return albedo_rgb, {"applied": False, "reason": "no_eye_sockets"}

    alb = np.clip(np.asarray(albedo_rgb, dtype=np.float32), 0.0, 1.0)
    h, w = alb.shape[:2]
    val = np.asarray(uv_valid, dtype=bool)
    pos = np.asarray(uv_pos, dtype=np.float32)
    if val.shape != (h, w) or pos.shape[:2] != (h, w) or not np.any(val):
        return alb, {"applied": False, "reason": "invalid_uv_inputs"}

    cl = np.asarray(eye_sockets["left"]["center"], dtype=np.float32)
    cr = np.asarray(eye_sockets["right"]["center"], dtype=np.float32)
    ipd = max(float(np.linalg.norm(cl - cr)), 0.056)

    # Compute 3D eyelid masks at working resolution <= 1024 px for low RAM & fast runtime at 4K
    ws = min(h, w, 1024)
    pos_w = cv2.resize(pos, (ws, ws), interpolation=cv2.INTER_NEAREST) if ws != w else pos
    val_w = (cv2.resize(val.astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0) if ws != w else val

    lid_mask_w = np.zeros((ws, ws), dtype=np.float32)
    margin_mask_w = np.zeros((ws, ws), dtype=np.float32)
    upper_fold_w = np.zeros((ws, ws), dtype=np.float32)
    deep_sock_w = np.zeros((ws, ws), dtype=bool)

    for c_eye in (cl, cr):
        dx = (pos_w[..., 0] - float(c_eye[0])) / ipd
        dy = (pos_w[..., 1] - float(c_eye[1])) / ipd
        dz = (pos_w[..., 2] - float(c_eye[2])) / ipd
        r_ell = np.hypot(dx / 0.38, (dz - 0.01) / 0.25)
        in_lid = val_w & (r_ell <= 1.08) & (dy <= 0.22) & (dz >= -0.25) & (dz <= 0.265)
        w_el = np.clip((1.08 - r_ell) / 0.22, 0.0, 1.0) * np.clip((0.265 - dz) / 0.045, 0.0, 1.0)
        lid_mask_w = np.maximum(lid_mask_w, np.where(in_lid, w_el, 0.0).astype(np.float32))
        in_mrg = in_lid & (np.abs(dz) <= 0.13) & (np.abs(dx) <= 0.35)
        w_mrg = w_el * np.clip((0.13 - np.abs(dz)) / 0.035, 0.0, 1.0)
        margin_mask_w = np.maximum(margin_mask_w, np.where(in_mrg, w_mrg, 0.0).astype(np.float32))
        in_up = in_lid & (dz >= 0.00) & (dz <= 0.23)
        w_up = w_el * np.clip(dz / 0.035, 0.0, 1.0) * np.clip((0.23 - dz) / 0.040, 0.0, 1.0)
        upper_fold_w = np.maximum(upper_fold_w, np.where(in_up, w_up, 0.0).astype(np.float32))
        deep_sock_w |= in_lid & (dy > 0.14)

    if float(lid_mask_w.max()) < 0.15:
        return alb, {"applied": False, "reason": "empty_eyelid_apron"}

    sig_l = max(1.5, ws / 420.0)
    sig_m = max(1.2, ws / 460.0)
    val_f_w = val_w.astype(np.float32)
    den_l = np.maximum(cv2.GaussianBlur(val_f_w, (0, 0), sigmaX=sig_l), 1e-4)
    den_m = np.maximum(cv2.GaussianBlur(val_f_w, (0, 0), sigmaX=sig_m), 1e-4)
    lid_mask_w = np.where(val_w, np.clip(cv2.GaussianBlur(lid_mask_w, (0, 0), sigmaX=sig_l) / den_l, 0.0, 1.0), 0.0)
    margin_mask_w = np.where(
        val_w, np.clip(cv2.GaussianBlur(margin_mask_w, (0, 0), sigmaX=sig_m) / den_m, 0.0, 1.0), 0.0
    )
    upper_fold_w = np.where(
        val_w, np.clip(cv2.GaussianBlur(upper_fold_w, (0, 0), sigmaX=sig_l) / den_l, 0.0, 1.0), 0.0
    )

    lid_mask = cv2.resize(lid_mask_w, (w, h), interpolation=cv2.INTER_LINEAR) if ws != w else lid_mask_w
    margin_mask = cv2.resize(margin_mask_w, (w, h), interpolation=cv2.INTER_LINEAR) if ws != w else margin_mask_w
    upper_fold = cv2.resize(upper_fold_w, (w, h), interpolation=cv2.INTER_LINEAR) if ws != w else upper_fold_w
    deep_sock = (
        (cv2.resize(deep_sock_w.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0)
        if ws != w
        else deep_sock_w
    )

    lum_cur = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]).astype(np.float32)
    in_lid_f = val & (lid_mask > 0.20)
    if int(in_lid_f.sum()) < 32:
        return alb, {"applied": False, "reason": "insufficient_lid_texels"}

    p45_lid = float(np.percentile(lum_cur[in_lid_f], 45))
    # Normalized clean outer-eyelid fill computed strictly from clean bright eyelid texels
    clean_lid = (in_lid_f & (~deep_sock) & (lum_cur >= p45_lid * 0.96)).astype(np.float32)
    if float(clean_lid.sum()) < 32.0:
        clean_lid = in_lid_f.astype(np.float32)
    sig_fill = max(6.0, float(w) / 160.0)
    fill_num = cv2.GaussianBlur(alb * clean_lid[..., None], (0, 0), sigmaX=sig_fill)
    fill_den = cv2.GaussianBlur(clean_lid, (0, 0), sigmaX=sig_fill)[..., None]
    clean_med_rgb = np.median(alb[clean_lid > 0.5], axis=0).astype(np.float32)
    lid_fill = np.where(fill_den > 1e-3, fill_num / np.maximum(fill_den, 1e-3), clean_med_rgb[None, None, :]).astype(
        np.float32
    )

    # Pre-fill the adjacent eye-socket UV hole (`~val`), deep socket (`deep_sock`), and extreme dark
    # inner-margin aperture stamps BEFORE morphological closing so dark stamps never bridge into the UV hole!
    pre_hole = (~val) | deep_sock | ((margin_mask > 0.12) & (lum_cur < p45_lid * 0.80))
    alb_prefill = np.where(pre_hole[..., None], lid_fill, alb).astype(np.float32)
    lum_prefill = (
        0.2126 * alb_prefill[..., 0] + 0.7152 * alb_prefill[..., 1] + 0.0722 * alb_prefill[..., 2]
    ).astype(np.float32)

    k_close = max(17, round(w / 110.0) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    lum_closed = cv2.morphologyEx(lum_prefill, cv2.MORPH_CLOSE, kern)
    dark_deficit = np.clip(lum_closed - lum_cur, 0.0, 1.0)

    spoke_w = np.clip((dark_deficit - 0.006) / 0.036, 0.0, 1.0) * lid_mask
    # Boost inner-margin lash/aperture stamp suppression cleanly to 1.0 where dark deficit > 0.018
    mrg_boost = np.clip((dark_deficit - 0.014) / 0.022, 0.0, 1.0) * margin_mask
    spoke_raw = np.clip(np.maximum(spoke_w, mrg_boost), 0.0, 1.0)
    sig_s = max(1.0, w / 1024.0)
    val_f = val.astype(np.float32)
    den_s = np.maximum(cv2.GaussianBlur(val_f, (0, 0), sigmaX=sig_s), 1e-4)
    spoke_w = np.where(val, np.clip(cv2.GaussianBlur(spoke_raw, (0, 0), sigmaX=sig_s) / den_s, 0.0, 1.0), 0.0)
    # Keep full strength right on sharp inner-margin stamp cores without blur attenuation
    spoke_w = np.maximum(spoke_w, mrg_boost)

    rgb_closed = np.stack(
        [cv2.morphologyEx(alb_prefill[..., c], cv2.MORPH_CLOSE, kern) for c in range(3)],
        axis=-1,
    )
    rgb_clean = cv2.GaussianBlur(rgb_closed, (0, 0), sigmaX=max(1.0, w / 1024.0))

    # Add subtle micro-pore grain so repaired inner lid margin matches natural eyelid skin (zero flat plastic)
    rng = np.random.default_rng(int(seed))
    pore_tile = _make_seamless_tile_noise(257, rng, sigma=0.9)
    ry, rx = (h + 256) // 257, (w + 256) // 257
    pore_grain = np.tile(pore_tile, (ry, rx))[:h, :w].astype(np.float32) * 0.0040
    rgb_clean = np.clip(rgb_clean + pore_grain[..., None], 0.0, 1.0).astype(np.float32)

    out_rgb = alb.copy()
    repaired_px = int((spoke_w > 0.12).sum())
    if repaired_px > 0:
        blend = np.clip(spoke_w * 0.96, 0.0, 0.96)[..., None]
        out_rgb = np.clip(out_rgb * (1.0 - blend) + rgb_clean * blend, 0.0, 1.0).astype(np.float32)

    if float(upper_fold.max()) > 0.10:
        out_safe = np.where(val[..., None], out_rgb, lid_fill).astype(np.float32)
        rgb_h_smooth = cv2.GaussianBlur(
            out_safe,
            (0, 0),
            sigmaX=max(3.0, w / 160.0),
            sigmaY=max(0.8, w / 1200.0),
        )
        u_blend = np.clip(upper_fold * 0.55, 0.0, 0.55)[..., None]
        out_rgb = np.clip(out_rgb * (1.0 - u_blend) + rgb_h_smooth * u_blend, 0.0, 1.0).astype(np.float32)

    # Preserve non-valid UV gutters unchanged for downstream gutter dilation
    out_rgb = np.where(val[..., None], out_rgb, alb).astype(np.float32)
    return out_rgb, {
        "applied": True,
        "repaired_texels_gt12": repaired_px,
        "p45_lid_lum": round(p45_lid, 4),
        "max_spoke_weight": round(float(spoke_w.max()), 4),
    }


def equalize_mesh_uv_seams_pbr(
    verts: np.ndarray,
    faces: np.ndarray,
    tri_uvs: np.ndarray,
    albedo_rgb: np.ndarray,
    skin_rough: np.ndarray,
    skin_normal: np.ndarray,
    uv_island_valid: np.ndarray,
    *,
    seam_band_px: int = 18,
    work_res: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Equalize residual albedo, roughness, and normal-edge discontinuities across 3D-welded mesh UV seams.

    Finds every pair of triangles sharing a 3D mesh edge (`<= 0.05 mm`) whose UV coordinates split
    across an island boundary (e.g., Vitruvian tile 1001 posterior sagittal midline `u=0.008 <-> u=0.742`,
    crown dart, or MPFB2 occiput/neck seams). Diffuses paired half-discrepancies smoothly inward on a
    memory-bounded `work_res` grid strictly inside `uv_island_valid`, and attenuates 1-2 px island-edge
    normal spikes along UV-seam borders so raking light shows no vertical specular crease.
    """
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    uv_arr = np.asarray(tri_uvs, dtype=np.float32)
    alb = np.clip(np.asarray(albedo_rgb, dtype=np.float32), 0.0, 1.0)
    rgh = np.clip(np.asarray(skin_rough, dtype=np.float32), 0.0, 1.0)
    nrm = np.asarray(skin_normal, dtype=np.float32)
    island = np.asarray(uv_island_valid, dtype=bool)
    h, w = alb.shape[:2]

    if len(f_arr) == 0 or len(uv_arr) != len(f_arr):
        return alb, rgh, nrm, {"applied": False, "seam_edge_pairs": 0}

    # Quantize 3D vertices to 0.05 mm and pair shared 3D edges via vectorized NumPy lexsort (~100x faster than Python dict).
    qpos = np.rint(v_arr * 20000.0).astype(np.int64)
    uv_centroids = uv_arr.mean(axis=1)
    valid_tri = np.all(np.isfinite(uv_arr), axis=(1, 2))
    tri_ids = np.nonzero(valid_tri)[0]
    if len(tri_ids) == 0:
        return alb, rgh, nrm, {"applied": False, "seam_edge_pairs": 0}

    f_val = f_arr[tri_ids]
    uv_val = uv_arr[tri_ids]
    c_val = uv_centroids[tri_ids]

    # Flatten all 3 oriented half-edges per valid triangle
    idx_a = np.concatenate([f_val[:, 0], f_val[:, 1], f_val[:, 2]], axis=0)
    idx_b = np.concatenate([f_val[:, 1], f_val[:, 2], f_val[:, 0]], axis=0)
    uva = np.concatenate([uv_val[:, 0], uv_val[:, 1], uv_val[:, 2]], axis=0)
    uvb = np.concatenate([uv_val[:, 1], uv_val[:, 2], uv_val[:, 0]], axis=0)
    ec = np.concatenate([c_val, c_val, c_val], axis=0)

    qa = qpos[idx_a]
    qb = qpos[idx_b]
    # Canonicalize endpoint order so (qa, qb) <= (qb, qa) lexicographically
    swap = (
        (qa[:, 0] > qb[:, 0])
        | ((qa[:, 0] == qb[:, 0]) & (qa[:, 1] > qb[:, 1]))
        | ((qa[:, 0] == qb[:, 0]) & (qa[:, 1] == qb[:, 1]) & (qa[:, 2] > qb[:, 2]))
    )
    q0 = np.where(swap[:, None], qb, qa)
    q1 = np.where(swap[:, None], qa, qb)
    e_uv0 = np.where(swap[:, None], uvb, uva)
    e_uv1 = np.where(swap[:, None], uva, uvb)

    # Sort edges by 6-tuple (q0x, q0y, q0z, q1x, q1y, q1z)
    order = np.lexsort((q1[:, 2], q1[:, 1], q1[:, 0], q0[:, 2], q0[:, 1], q0[:, 0]))
    q0_s = q0[order]
    q1_s = q1[order]
    same = np.all(q0_s[:-1] == q0_s[1:], axis=1) & np.all(q1_s[:-1] == q1_s[1:], axis=1)
    # Exclude non-manifold >2-face edges (take clean interior 2-face edges)
    if len(same) >= 2:
        tri_dup = same[:-1] & same[1:]
        if np.any(tri_dup):
            same[:-1] &= ~tri_dup
            same[1:] &= ~tri_dup
    hit = np.nonzero(same)[0]
    if len(hit) == 0:
        return alb, rgh, nrm, {"applied": False, "seam_edge_pairs": 0}

    ia = order[hit]
    ib = order[hit + 1]
    a0_all, a1_all, ac_all = e_uv0[ia], e_uv1[ia], ec[ia]
    b0_all, b1_all, bc_all = e_uv0[ib], e_uv1[ib], ec[ib]
    mid_a = 0.5 * (a0_all + a1_all)
    mid_b = 0.5 * (b0_all + b1_all)
    is_seam = (
        (np.hypot(mid_a[:, 0] - mid_b[:, 0], mid_a[:, 1] - mid_b[:, 1]) > 0.015)
        & (mid_a[:, 0] >= 0.0)
        & (mid_a[:, 0] <= 1.0)
        & (mid_a[:, 1] >= 0.0)
        & (mid_a[:, 1] <= 1.0)
        & (mid_b[:, 0] >= 0.0)
        & (mid_b[:, 0] <= 1.0)
        & (mid_b[:, 1] >= 0.0)
        & (mid_b[:, 1] <= 1.0)
    )
    if not np.any(is_seam):
        return alb, rgh, nrm, {"applied": False, "seam_edge_pairs": 0}

    a0_arr = a0_all[is_seam].astype(np.float32)
    a1_arr = a1_all[is_seam].astype(np.float32)
    ac_arr = ac_all[is_seam].astype(np.float32)
    b0_arr = b0_all[is_seam].astype(np.float32)
    b1_arr = b1_all[is_seam].astype(np.float32)
    bc_arr = bc_all[is_seam].astype(np.float32)
    n_pairs = len(a0_arr)

    # Sample densely along every paired seam edge (~1 sample per pixel at working res, min 6) so long
    # sparse occipital triangles and tiny dense ear/finger triangles BOTH form continuous 1-px seam polylines!
    ws = min(int(work_res), h, w)
    edge_px_len = np.maximum(
        np.hypot((a1_arr[:, 0] - a0_arr[:, 0]) * ws, (a1_arr[:, 1] - a0_arr[:, 1]) * ws),
        np.hypot((b1_arr[:, 0] - b0_arr[:, 0]) * ws, (b1_arr[:, 1] - b0_arr[:, 1]) * ws),
    )
    inset_uv = float(3.0 / max(min(h, w), 256))
    pa_chunks: list[np.ndarray] = []
    pb_chunks: list[np.ndarray] = []
    for ei in range(n_pairs):
        n_s = max(6, min(256, math.ceil(float(edge_px_len[ei]) * 1.25) + 1))
        ts = np.linspace(0.05, 0.95, n_s, dtype=np.float32)[:, None]
        ea_pts = a0_arr[ei : ei + 1] * (1.0 - ts) + a1_arr[ei : ei + 1] * ts
        eb_pts = b0_arr[ei : ei + 1] * (1.0 - ts) + b1_arr[ei : ei + 1] * ts
        da = ac_arr[ei : ei + 1] - ea_pts
        db = bc_arr[ei : ei + 1] - eb_pts
        da_l = np.maximum(np.linalg.norm(da, axis=-1, keepdims=True), 1e-6)
        db_l = np.maximum(np.linalg.norm(db, axis=-1, keepdims=True), 1e-6)
        pa_chunks.append(np.clip(ea_pts + da / da_l * np.minimum(da_l * 0.35, inset_uv), 0.0, 1.0))
        pb_chunks.append(np.clip(eb_pts + db / db_l * np.minimum(db_l * 0.35, inset_uv), 0.0, 1.0))
    pa = np.concatenate(pa_chunks, axis=0)
    pb = np.concatenate(pb_chunks, axis=0)

    def _uv_to_xy(pts: np.ndarray, hh: int, ww: int) -> tuple[np.ndarray, np.ndarray]:
        xx = np.clip(np.rint(pts[:, 0] * (ww - 1)).astype(np.int32), 0, ww - 1)
        yy = np.clip(np.rint((1.0 - pts[:, 1]) * (hh - 1)).astype(np.int32), 0, hh - 1)
        return xx, yy

    xa_f, ya_f = _uv_to_xy(pa, h, w)
    xb_f, yb_f = _uv_to_xy(pb, h, w)
    both_live = island[ya_f, xa_f] & island[yb_f, xb_f]
    if not np.any(both_live):
        return alb, rgh, nrm, {"applied": False, "seam_edge_pairs": 0}
    pa = pa[both_live]
    pb = pb[both_live]
    xa_f = xa_f[both_live]
    ya_f = ya_f[both_live]
    xb_f = xb_f[both_live]
    yb_f = yb_f[both_live]

    def _measure_seam(alb_cur: np.ndarray, rgh_cur: np.ndarray) -> tuple[float, float]:
        ca = alb_cur[ya_f, xa_f]
        cb = alb_cur[yb_f, xb_f]
        de = np.linalg.norm(_srgb_to_cie_lab_f32(ca) - _srgb_to_cie_lab_f32(cb), axis=-1)
        dr = np.abs(rgh_cur[ya_f, xa_f] - rgh_cur[yb_f, xb_f])
        return float(np.percentile(de, 99)), float(np.percentile(dr, 99))

    de_p99_before, dr_p99_before = _measure_seam(alb, rgh)

    # Multi-pass density-independent cross-seam diffusion with exact Euclidean distance-transform envelope
    # (env == 1.000 on every seam pixel, C² quintic decay to 0.0 over `band_r` pixels into UV island interior!)
    xa_w, ya_w = _uv_to_xy(pa, ws, ws)
    xb_w, yb_w = _uv_to_xy(pb, ws, ws)

    alb_out = alb.copy()
    rgh_out = rgh.copy()
    island_w = (
        cv2.resize(island.astype(np.uint8), (ws, ws), interpolation=cv2.INTER_NEAREST) > 0
        if ws != h
        else island
    )
    seam_bin_w = np.zeros((ws, ws), dtype=np.float32)
    seam_bin_w[ya_w, xa_w] = 1.0
    seam_bin_w[yb_w, xb_w] = 1.0
    dist_px = cv2.distanceTransform((seam_bin_w < 0.5).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)

    # Coarse-to-fine multi-scale diffusion: wide sigma blends tone smoothly into interior, fine sigma nails exact seam border
    sigmas = (
        max(10.0, float(seam_band_px) * 0.90),
        max(4.5, float(seam_band_px) * 0.40),
        max(2.0, float(seam_band_px) * 0.16),
        1.0,
    )
    for sig in sigmas:
        ca = alb_out[ya_f, xa_f]
        cb = alb_out[yb_f, xb_f]
        ra = rgh_out[ya_f, xa_f]
        rb = rgh_out[yb_f, xb_f]

        diff_rgb = 0.5 * (cb - ca)
        diff_rgh = 0.5 * (rb - ra)

        acc_rgb = np.zeros((ws, ws, 3), dtype=np.float32)
        acc_rgh = np.zeros((ws, ws), dtype=np.float32)
        acc_w = np.zeros((ws, ws), dtype=np.float32)

        np.add.at(acc_rgb, (ya_w, xa_w), diff_rgb)
        np.add.at(acc_rgb, (yb_w, xb_w), -diff_rgb)
        np.add.at(acc_rgh, (ya_w, xa_w), diff_rgh)
        np.add.at(acc_rgh, (yb_w, xb_w), -diff_rgh)
        np.add.at(acc_w, (ya_w, xa_w), 1.0)
        np.add.at(acc_w, (yb_w, xb_w), 1.0)

        nz = acc_w > 0.0
        px_rgb = np.where(nz[..., None], acc_rgb / np.maximum(acc_w[..., None], 1.0), 0.0).astype(np.float32)
        px_rgh = np.where(nz, acc_rgh / np.maximum(acc_w, 1.0), 0.0).astype(np.float32)

        blur_bin = cv2.GaussianBlur(seam_bin_w, (0, 0), sigmaX=sig)
        blur_rgb = cv2.GaussianBlur(px_rgb, (0, 0), sigmaX=sig)
        blur_rgh = cv2.GaussianBlur(px_rgh, (0, 0), sigmaX=sig)
        band_r = max(3.5, float(sig) * 2.6)
        env = (1.0 - _quintic_smoothstep(dist_px / band_r)) * island_w.astype(np.float32)
        den = np.maximum(blur_bin, 1e-5)
        corr_rgb_w = (blur_rgb / den[..., None]) * env[..., None]
        corr_rgh_w = (blur_rgh / den) * env

        if ws != h:
            corr_rgb = cv2.resize(corr_rgb_w, (w, h), interpolation=cv2.INTER_LINEAR)
            corr_rgh = cv2.resize(corr_rgh_w, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            corr_rgb = corr_rgb_w
            corr_rgh = corr_rgh_w

        alb_out = np.where(island[..., None], np.clip(alb_out + corr_rgb, 0.0, 1.0), alb_out).astype(np.float32)
        rgh_out = np.where(island, np.clip(rgh_out + corr_rgh, 0.36, 0.84), rgh_out).astype(np.float32)

    # Attenuate 1-2 px island-edge tangent-normal gradient spikes directly on UV-seam borders
    nrm_out = nrm.copy()
    seam_edge_w = (1.0 - _quintic_smoothstep(dist_px / 3.5)).astype(np.float32)
    seam_edge = cv2.resize(seam_edge_w, (w, h), interpolation=cv2.INTER_LINEAR) if ws != h else seam_edge_w
    damp = (1.0 - 0.72 * seam_edge * island.astype(np.float32))[..., None]
    nrm_out[..., :2] = nrm_out[..., :2] * damp
    nrm_out /= np.maximum(np.linalg.norm(nrm_out, axis=-1, keepdims=True), 1e-6)

    de_p99_after, dr_p99_after = _measure_seam(alb_out, rgh_out)
    return alb_out, rgh_out, nrm_out.astype(np.float32), {
        "applied": True,
        "seam_edge_pairs": n_pairs,
        "seam_de_p99_before": round(de_p99_before, 4),
        "seam_de_p99_after": round(de_p99_after, 4),
        "seam_dr_p99_before": round(dr_p99_before, 4),
        "seam_dr_p99_after": round(dr_p99_after, 4),
    }

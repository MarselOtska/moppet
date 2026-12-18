"""Moppet V6 — High-Quality Groom Corpus Audit & 36-Geometry Distinct Style Benchmark (Goal 35, MIT).

PROVENANCE & HONESTY NOTICE:
  - All 36 distinct hairstyle geometries + 6 distinct facial hair geometries in this module are
    `ORIGINAL_CLEANROOM_PROCEDURAL` (`MIT`, 0 third-party datasets/assets, 0 real photos).
  - External commissioned third-party artist grooms are explicitly tracked as `0 received (BLOCKED_DATA)`
    in the rights & provenance manifest; never mislabeled as externally commissioned assets.
  - Every one of the 36 scalp geometries is verified geometrically distinct (unique cut/length/part/curl/
    layer/tie/braid/recession parameters — ZERO color-only variants counted as distinct geometries!).

Strict Lineage & Partition Isolation:
  - `v6_dev_controls`:     6 distinct geometries (seeds 700_001 .. 700_006)
  - `v6_train_dev_corpus`: 30 distinct geometries (seeds 710_001 .. 710_030)
  - `v6_sealed_v4_band`:   1_200_000 .. 1_299_999 (HARD-BLOCKED here; reserved strictly for Goal 60!)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .prior_v5_10k import V5_TRAIN_FAMILIES, generate_cleanroom_groom_batch_v5


@dataclass(frozen=True)
class GroomStyleSpecV6:
    """Physically distinct hairstyle geometry specification (NO color-only duplicates!)."""

    style_id: str
    family_group: str
    split: str  # "dev_control" | "train_dev"
    length_crown_m: float
    length_side_m: float
    length_back_m: float
    loft_m: float
    curl_amp_m: float
    curl_freq: float
    coil_helix_pitch: float
    part_x_norm: float  # -0.5=left part, 0=center/none, +0.5=right part
    has_part: bool
    sweep_bias: float   # -1..+1 lateral sweep
    spike_up: float     # -0.5=flat drape .. +1.0=vertical spikes
    recession: float    # 0..0.75 temple recession
    undercut: float     # 0..0.95 side/nape fade
    ear_tuck: float     # 0..1.0 behind-ear sweep
    tie_gather_z: float | None  # None=loose; float=ponytail/bun gather z relative to cranial center
    braid_strands: int  # 0=loose, 1=single rear braid, 2=twin braids
    layer_step_m: float
    lock_count: int
    diameter_um: float
    melanin: float
    redness: float
    silver_frac: float


# 36 Geometrically Distinct Clean-Room Hairstyles (6 dev_controls + 30 train_dev; ZERO color-only duplicates!)
V6_36_DISTINCT_STYLES: tuple[GroomStyleSpecV6, ...] = (
    # --- 6 Dev Controls (covering hero blonde, dark/silver spiky, coily, long layered, buzz, tied) ---
    GroomStyleSpecV6("v6_c01_sleek_sidepart_bob", "straight_bob", "dev_control", 0.22, 0.20, 0.19, 0.014, 0.004, 1.4, 0.0, -0.30, True, 0.65, -0.35, 0.0, 0.0, 0.85, None, 0, 0.018, 64, 58.0, 0.04, 0.08, 0.0),
    GroomStyleSpecV6("v6_c02_irregular_spiky_crop", "spiky_short", "dev_control", 0.062, 0.032, 0.028, 0.026, 0.004, 1.2, 0.0, 0.0, False, 0.10, 0.82, 0.10, 0.25, 0.0, None, 0, 0.020, 180, 70.0, 0.78, 0.36, 0.22),
    GroomStyleSpecV6("v6_c03_tight_coily_afro", "coily_afro", "dev_control", 0.115, 0.110, 0.115, 0.062, 0.018, 5.4, 3.8, 0.0, False, 0.0, 0.65, 0.04, 0.0, 0.0, None, 0, 0.012, 140, 62.0, 0.92, 0.14, 0.0),
    GroomStyleSpecV6("v6_c04_long_cascading_waves", "long_wavy", "dev_control", 0.36, 0.34, 0.38, 0.016, 0.015, 2.4, 0.4, 0.0, True, 0.0, -0.45, 0.0, 0.0, 0.20, None, 0, 0.045, 56, 64.0, 0.48, 0.52, 0.0),
    GroomStyleSpecV6("v6_c05_close_buzz_receding", "cropped_buzz", "dev_control", 0.014, 0.009, 0.010, 0.004, 0.001, 1.0, 0.0, 0.0, False, 0.0, 0.80, 0.48, 0.70, 0.0, None, 0, 0.003, 90, 74.0, 0.65, 0.25, 0.30),
    GroomStyleSpecV6("v6_c06_high_ponytail_sweep", "tied_updo", "dev_control", 0.26, 0.24, 0.28, 0.010, 0.008, 1.8, 0.0, 0.0, False, 0.0, -0.25, 0.0, 0.0, 0.90, 0.055, 0, 0.025, 48, 60.0, 0.72, 0.22, 0.0),

    # --- 30 Train/Dev Distinct Geometries (spanning straight, wavy, curly, coily, short, long, bangs, asym, tied, braided) ---
    GroomStyleSpecV6("v6_t01_blunt_fringe_chin_bob", "straight_bob", "train_dev", 0.21, 0.21, 0.20, 0.013, 0.002, 1.0, 0.0, 0.0, True, 0.0, -0.40, 0.0, 0.0, 0.15, None, 0, 0.008, 52, 62.0, 0.88, 0.12, 0.0),
    GroomStyleSpecV6("v6_t02_asym_long_pixie", "pixie_short", "train_dev", 0.14, 0.045, 0.035, 0.022, 0.005, 1.4, 0.0, -0.44, True, 0.88, 0.10, 0.0, 0.65, 0.60, None, 0, 0.030, 72, 56.0, 0.12, 0.28, 0.0),
    GroomStyleSpecV6("v6_t03_curtain_bangs_shoulder", "layered_mid", "train_dev", 0.27, 0.24, 0.29, 0.018, 0.011, 2.0, 0.2, 0.0, True, 0.0, -0.35, 0.0, 0.0, 0.30, None, 0, 0.042, 60, 63.0, 0.54, 0.42, 0.0),
    GroomStyleSpecV6("v6_t04_wolf_shag_mullet", "shag_mullet", "train_dev", 0.15, 0.11, 0.28, 0.026, 0.012, 2.3, 0.3, 0.0, False, 0.0, 0.20, 0.0, 0.15, 0.10, None, 0, 0.055, 110, 66.0, 0.82, 0.20, 0.0),
    GroomStyleSpecV6("v6_t05_classic_pompadour_fade", "pompadour", "train_dev", 0.105, 0.016, 0.018, 0.052, 0.006, 1.2, 0.0, -0.38, True, 0.40, 0.62, 0.08, 0.85, 0.0, None, 0, 0.015, 64, 72.0, 0.76, 0.28, 0.05),
    GroomStyleSpecV6("v6_t06_slick_back_executive", "slick_short", "train_dev", 0.095, 0.035, 0.040, 0.012, 0.002, 1.0, 0.0, 0.35, True, -0.30, -0.15, 0.22, 0.35, 0.80, None, 0, 0.010, 84, 70.0, 0.68, 0.22, 0.25),
    GroomStyleSpecV6("v6_t07_side_part_taper_crop", "short_classic", "train_dev", 0.055, 0.022, 0.024, 0.016, 0.003, 1.1, 0.0, -0.34, True, 0.55, 0.15, 0.14, 0.55, 0.0, None, 0, 0.012, 96, 68.0, 0.42, 0.35, 0.0),
    GroomStyleSpecV6("v6_t08_spiral_ringlets_mid", "curly_spiral", "train_dev", 0.24, 0.22, 0.25, 0.032, 0.020, 4.2, 2.8, 0.15, True, -0.15, -0.10, 0.0, 0.0, 0.0, None, 0, 0.030, 88, 60.0, 0.62, 0.65, 0.0),
    GroomStyleSpecV6("v6_t09_loose_beach_curls", "wavy_curly", "train_dev", 0.30, 0.28, 0.32, 0.024, 0.018, 3.0, 1.2, -0.18, True, 0.20, -0.25, 0.0, 0.0, 0.10, None, 0, 0.038, 68, 62.0, 0.22, 0.40, 0.0),
    GroomStyleSpecV6("v6_t10_high_top_coily_fade", "coily_fade", "train_dev", 0.092, 0.010, 0.012, 0.056, 0.016, 5.8, 4.2, 0.0, False, 0.0, 0.88, 0.0, 0.92, 0.0, None, 0, 0.008, 130, 62.0, 0.94, 0.10, 0.0),
    GroomStyleSpecV6("v6_t11_coily_puff_crown", "coily_afro", "train_dev", 0.155, 0.145, 0.150, 0.078, 0.022, 5.0, 3.5, 0.0, False, 0.0, 0.58, 0.0, 0.0, 0.0, None, 0, 0.016, 160, 60.0, 0.90, 0.16, 0.0),
    GroomStyleSpecV6("v6_t12_textured_dread_locs", "locs_braid", "train_dev", 0.26, 0.24, 0.28, 0.022, 0.009, 3.6, 1.8, 0.0, False, 0.0, -0.20, 0.05, 0.10, 0.0, None, 0, 0.025, 42, 74.0, 0.89, 0.15, 0.0),
    GroomStyleSpecV6("v6_t13_twin_dutch_braids", "locs_braid", "train_dev", 0.34, 0.32, 0.36, 0.010, 0.012, 4.5, 1.6, 0.0, True, 0.0, -0.40, 0.0, 0.0, 0.70, None, 2, 0.010, 36, 62.0, 0.35, 0.45, 0.0),
    GroomStyleSpecV6("v6_t14_single_rear_braid", "locs_braid", "train_dev", 0.38, 0.34, 0.40, 0.011, 0.013, 4.8, 1.8, 0.0, False, 0.0, -0.35, 0.0, 0.0, 0.85, -0.02, 1, 0.012, 32, 64.0, 0.55, 0.70, 0.0),
    GroomStyleSpecV6("v6_t15_low_chignon_bun", "tied_updo", "train_dev", 0.18, 0.16, 0.16, 0.010, 0.004, 1.5, 0.0, -0.22, True, 0.25, -0.35, 0.0, 0.0, 0.92, -0.045, 0, 0.010, 48, 58.0, 0.70, 0.20, 0.10),
    GroomStyleSpecV6("v6_t16_messy_top_knot_bun", "tied_updo", "train_dev", 0.19, 0.17, 0.19, 0.018, 0.008, 2.2, 0.4, 0.0, False, 0.0, 0.25, 0.0, 0.35, 0.90, 0.095, 0, 0.022, 54, 64.0, 0.60, 0.30, 0.0),
    GroomStyleSpecV6("v6_t17_mohawk_fauxhawk_crest", "spiky_short", "train_dev", 0.088, 0.012, 0.045, 0.058, 0.005, 1.4, 0.0, 0.0, False, 0.0, 0.96, 0.0, 0.90, 0.0, None, 0, 0.018, 110, 74.0, 0.86, 0.18, 0.0),
    GroomStyleSpecV6("v6_t18_caesar_forward_crop", "short_classic", "train_dev", 0.036, 0.020, 0.022, 0.010, 0.003, 1.2, 0.0, 0.0, False, 0.0, 0.05, 0.18, 0.50, 0.0, None, 0, 0.006, 120, 70.0, 0.74, 0.24, 0.12),
    GroomStyleSpecV6("v6_t19_receding_norwood3_wavy", "receding_short", "train_dev", 0.068, 0.038, 0.042, 0.018, 0.009, 2.0, 0.0, 0.28, True, -0.35, 0.22, 0.62, 0.20, 0.15, None, 0, 0.018, 100, 68.0, 0.52, 0.22, 0.45),
    GroomStyleSpecV6("v6_t20_deep_side_undercut_long", "asym_undercut", "train_dev", 0.25, 0.014, 0.18, 0.022, 0.008, 1.8, 0.0, -0.46, True, 0.92, -0.10, 0.0, 0.88, 0.30, None, 0, 0.028, 56, 62.0, 0.84, 0.14, 0.0),
    GroomStyleSpecV6("v6_t21_a_line_angled_lob", "straight_bob", "train_dev", 0.28, 0.27, 0.21, 0.014, 0.003, 1.2, 0.0, 0.28, True, -0.55, -0.40, 0.0, 0.0, 0.55, None, 0, 0.022, 60, 59.0, 0.18, 0.32, 0.0),
    GroomStyleSpecV6("v6_t22_french_micro_bob", "straight_bob", "train_dev", 0.16, 0.15, 0.14, 0.016, 0.008, 2.2, 0.2, 0.0, True, 0.0, -0.25, 0.0, 0.0, 0.10, None, 0, 0.015, 64, 61.0, 0.78, 0.28, 0.0),
    GroomStyleSpecV6("v6_t23_feathered_70s_layers", "layered_mid", "train_dev", 0.29, 0.25, 0.32, 0.026, 0.014, 2.0, 0.3, 0.0, True, 0.0, -0.15, 0.0, 0.0, 0.05, None, 0, 0.060, 72, 62.0, 0.30, 0.55, 0.0),
    GroomStyleSpecV6("v6_t24_ultra_long_pin_straight", "long_straight", "train_dev", 0.42, 0.40, 0.44, 0.011, 0.002, 1.0, 0.0, 0.0, True, 0.0, -0.50, 0.0, 0.0, 0.40, None, 0, 0.015, 48, 60.0, 0.92, 0.08, 0.0),
    GroomStyleSpecV6("v6_t25_surfer_tousled_wavy", "wavy_mid", "train_dev", 0.16, 0.13, 0.15, 0.024, 0.015, 2.6, 0.6, -0.15, True, 0.25, 0.05, 0.05, 0.0, 0.10, None, 0, 0.032, 92, 66.0, 0.26, 0.36, 0.0),
    GroomStyleSpecV6("v6_t26_curly_fringe_taper", "curly_short", "train_dev", 0.085, 0.022, 0.028, 0.034, 0.016, 4.0, 2.2, 0.0, False, 0.0, 0.38, 0.0, 0.72, 0.0, None, 0, 0.016, 130, 64.0, 0.80, 0.22, 0.0),
    GroomStyleSpecV6("v6_t27_cropped_curly_bob", "curly_spiral", "train_dev", 0.18, 0.17, 0.18, 0.038, 0.020, 4.4, 2.6, -0.20, True, 0.20, -0.05, 0.0, 0.0, 0.0, None, 0, 0.024, 96, 60.0, 0.44, 0.72, 0.0),
    GroomStyleSpecV6("v6_t28_short_spiky_quiff", "spiky_short", "train_dev", 0.075, 0.020, 0.022, 0.036, 0.004, 1.3, 0.0, 0.0, False, 0.22, 0.76, 0.12, 0.68, 0.0, None, 0, 0.016, 140, 72.0, 0.64, 0.32, 0.08),
    GroomStyleSpecV6("v6_t29_mature_silver_bob", "straight_bob", "train_dev", 0.20, 0.18, 0.17, 0.016, 0.007, 1.8, 0.0, 0.32, True, -0.50, -0.30, 0.08, 0.0, 0.75, None, 0, 0.020, 60, 56.0, 0.03, 0.05, 0.85),
    GroomStyleSpecV6("v6_t30_short_buzz_high_fade", "cropped_buzz", "train_dev", 0.022, 0.006, 0.007, 0.006, 0.002, 1.2, 0.0, 0.0, False, 0.0, 0.88, 0.12, 0.90, 0.0, None, 0, 0.004, 100, 72.0, 0.88, 0.12, 0.0),
)

V6_6_FACIAL_HAIR_STYLES: tuple[dict[str, Any], ...] = (
    {"style_id": "v6_f01_clean_shaven", "n_bristles": 0, "mean_len_mm": 0.0, "silver_chin": 0.0},
    {"style_id": "v6_f02_light_3day_stubble", "n_bristles": 16000, "mean_len_mm": 2.4, "silver_chin": 0.15},
    {"style_id": "v6_f03_salt_pepper_5day_stubble", "n_bristles": 24000, "mean_len_mm": 4.2, "silver_chin": 0.58},
    {"style_id": "v6_f04_sculpted_short_boxed_beard", "n_bristles": 32000, "mean_len_mm": 9.5, "silver_chin": 0.25},
    {"style_id": "v6_f05_goatee_and_mustache", "n_bristles": 18000, "mean_len_mm": 7.0, "silver_chin": 0.35},
    {"style_id": "v6_f06_full_layered_beard", "n_bristles": 42000, "mean_len_mm": 24.0, "silver_chin": 0.30},
)


def synthesize_v6_style_guides(
    spec: GroomStyleSpecV6,
    *,
    n_guides: int = 256,
    n_pts: int = 8,
    seed: int = 700_001,
    allow_sealed_v4: bool = False,
) -> dict[str, np.ndarray]:
    """Synthesize physically realistic 3D canonical guides `(G, K, 3)` for a `GroomStyleSpecV6`."""
    if not allow_sealed_v4 and (1_200_000 <= seed <= 1_299_999):
        raise ValueError("Seed overlaps reserved Goal 60 sealed-v4 band 1,200,000..1,299,999!")

    rng = np.random.default_rng(seed)
    su = int(round(math.sqrt(n_guides)))
    sv = max(1, n_guides // su)
    us = np.linspace(0.04, 0.96, su, dtype=np.float32)
    vs = np.linspace(0.06, 0.94, sv, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uv = np.stack([uu.reshape(-1), vv.reshape(-1)], axis=-1)[:n_guides]
    G = len(uv)

    az = (uv[:, 0] - 0.5) * 2.0 * math.pi  # 0=front(-Y), +-pi=back(+Y)
    el = -0.10 + uv[:, 1] * 1.52
    hr = np.array([rng.uniform(0.077, 0.089), rng.uniform(0.092, 0.106), rng.uniform(0.104, 0.120)], dtype=np.float32)
    nx = np.cos(el) * np.sin(az)
    ny = -np.cos(el) * np.cos(az)
    nz = np.sin(el)
    norms = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
    roots = norms * hr[None, :]

    # Recession & hairline occupancy
    front_side = np.exp(-(((np.abs(az) - 0.55) / 0.35) ** 2)) * np.clip(1.0 - uv[:, 1] * 2.2, 0.0, 1.0)
    occ = np.clip(1.0 - spec.recession * 1.25 * front_side, 0.0, 1.0).astype(np.float32)

    is_top = np.clip((el - 0.45) / 0.65, 0.0, 1.0)
    is_back = np.clip((ny - 0.15) / 0.65, 0.0, 1.0)
    is_side = (1.0 - is_top) * (1.0 - is_back)
    side_scale = 1.0 - 0.85 * spec.undercut * is_side
    g_len = (
        spec.length_crown_m * is_top
        + spec.length_back_m * is_back * (1.0 - is_top)
        + spec.length_side_m * is_side
    ) * side_scale * rng.uniform(0.86, 1.14, G).astype(np.float32)
    g_len = np.maximum(g_len, 0.006)

    # Parting side
    part_x = spec.part_x_norm * hr[0]
    side_sign = np.where((roots[:, 0] - part_x) >= 0.0, 1.0, -1.0).astype(np.float32) if spec.has_part else np.sign(roots[:, 0] + 1e-5).astype(np.float32)

    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)[None, :, None]
    ts = t[..., 0]
    # Base trajectory: smooth cranial loft + directional sweep + gravity/spike balance + helix curl + optional tie/braid!
    loft = spec.loft_m * np.sin(np.clip(ts * 1.5, 0.0, 1.0) * math.pi * 0.5)[:, :, None]
    down = np.array([[[0.0, 0.0, -1.0]]], dtype=np.float32)
    up = np.array([[[0.0, 0.0, 1.0]]], dtype=np.float32)
    dir_v = (
        (0.40 + 0.45 * max(spec.spike_up, 0.0)) * norms
        + np.where(spec.spike_up >= 0.0, spec.spike_up * 0.65 * up[0], (-spec.spike_up) * 0.95 * down[0])
        + np.stack([side_sign * (0.28 + 0.35 * spec.sweep_bias), np.full(G, 0.35 * spec.ear_tuck), np.zeros(G)], axis=-1)
    )
    dir_v /= np.maximum(np.linalg.norm(dir_v, axis=-1, keepdims=True), 1e-7)

    # Gravity bend & 3D helical curl/coil torsion
    ph = rng.uniform(0.0, 2.0 * np.pi, G).astype(np.float32)[:, None]
    tang_x = np.stack([-ny, nx, np.zeros_like(nx)], axis=-1)
    tang_x /= np.maximum(np.linalg.norm(tang_x, axis=-1, keepdims=True), 1e-7)
    tang_y = np.cross(norms, tang_x)
    curl_vec = (
        tang_x[:, None, :] * (spec.curl_amp_m * (ts ** 1.1) * np.sin(ts * spec.curl_freq * math.pi + ph))[:, :, None]
        + tang_y[:, None, :] * (spec.curl_amp_m * (0.5 + 0.2 * spec.coil_helix_pitch) * (ts ** 1.1) * np.cos(ts * spec.curl_freq * math.pi + ph))[:, :, None]
    )
    grav_drop = (0.55 * (1.0 - max(spec.spike_up, 0.0))) * g_len[:, None, None] * (t ** 1.65) * down
    curves = roots[:, None, :] + loft * norms[:, None, :] + (g_len[:, None, None] * t) * dir_v[:, None, :] + grav_drop + curl_vec

    # Optional tied ponytail / bun / braid gathering!
    if spec.tie_gather_z is not None:
        tie_pt = np.array([0.0, hr[1] * 1.12, float(spec.tie_gather_z)], dtype=np.float32)
        w_tie = np.exp(-(((ts - 0.55) / 0.22) ** 2))[:, :, None] * 0.82
        curves = curves * (1.0 - w_tie) + tie_pt[None, None, :] * w_tie
    if spec.braid_strands > 0:
        for b_i in range(spec.braid_strands):
            bx = 0.0 if spec.braid_strands == 1 else (0.068 * (1.0 if b_i == 0 else -1.0))
            bm = np.ones(G, bool) if spec.braid_strands == 1 else ((roots[:, 0] >= 0.0) if b_i == 0 else (roots[:, 0] < 0.0))
            b_axis = np.stack([np.full(n_pts, bx), np.full(n_pts, hr[1] * 1.15), np.linspace(0.02, -spec.length_back_m * 0.72, n_pts)], axis=-1).astype(np.float32)
            w_br = (ts ** 1.2)[:, :, None] * 0.78
            curves[bm] = curves[bm] * (1.0 - w_br) + b_axis[None, :, :] * w_br

    # Enforce strict zero head-ellipsoid penetration on non-root knots
    er = hr[None, None, :] + 0.0022
    q = curves[:, 1:, :] / er
    ql = np.linalg.norm(q, axis=-1, keepdims=True)
    curves[:, 1:, :] = np.where(ql < 1.0, (curves[:, 1:, :] / np.maximum(ql, 1e-6)) * 1.005, curves[:, 1:, :])
    curves[:, 0, :] = roots

    return {
        "curves_world": curves.astype(np.float32),
        "roots": roots.astype(np.float32),
        "rel_curves": (curves - roots[:, None, :]).astype(np.float32),
        "occ": occ,
        "head_radii": hr,
        "style_id": spec.style_id,
    }


def _pairwise_rms_mm(flat: np.ndarray, block_rows: int = 4) -> np.ndarray:
    """Compute pairwise RMS distance matrix in mm using bounded-memory row blocks."""
    n = len(flat)
    step = max(1, int(block_rows))
    out = np.empty((n, n), dtype=flat.dtype)
    for start in range(0, n, step):
        rows = slice(start, start + step)
        diff = flat[rows, None, :] - flat[None, :, :]
        np.square(diff, out=diff)
        out[rows] = np.sqrt(np.maximum(diff.mean(axis=-1), 0.0)) * 1000.0
        del diff
    return out


def audit_legacy_10k_and_v6_36_corpus() -> dict[str, Any]:
    """Audit existing Goal 24 10K procedural generator vs V6 36-style distinct geometry benchmark!"""
    # Sample 512 grooms from Goal 24 10K generator to measure diversity, duplicates, torsion & length spread
    g24 = generate_cleanroom_groom_batch_v5(512, seed_start=100_001, families=V5_TRAIN_FAMILIES)
    cw = g24["curves_world"]  # (512, 256, 8, 3)
    seg = cw[:, :, 1:, :] - cw[:, :, :-1, :]
    seg_l = np.linalg.norm(seg, axis=-1)
    lens_mm = seg_l.sum(axis=-1).mean(axis=-1) * 1000.0
    # Discrete curvature & 3D torsion (missing in simple planar curves!)
    t_u = seg / np.maximum(seg_l[..., None], 1e-6)
    curv = np.linalg.norm(t_u[:, :, 1:, :] - t_u[:, :, :-1, :], axis=-1).mean(axis=(-1, -2))
    # Pairwise nearest-neighbor distance across 512 grooms (checks duplicate collapse)
    flat = g24["rel_curves"].reshape(512, -1)
    # Normalize by sqrt(dim) -> RMS mm (blocked to bound temporary allocation to ~48 MiB instead of 6 GiB)
    dmat = _pairwise_rms_mm(flat)
    np.fill_diagonal(dmat, 1e9)
    nn_mm_g24 = dmat.min(axis=1)

    # Now measure all 36 V6 distinct styles!
    v6_flats = []
    v6_lens, v6_curvs = [], []
    fam_counts: dict[str, int] = {}
    for i, sp in enumerate(V6_36_DISTINCT_STYLES):
        s_seed = (700_001 + i) if sp.split == "dev_control" else (710_001 + i)
        d = synthesize_v6_style_guides(sp, seed=s_seed)
        c = d["curves_world"]
        sg = c[:, 1:, :] - c[:, :-1, :]
        sl = np.linalg.norm(sg, axis=-1)
        tu = sg / np.maximum(sl[..., None], 1e-6)
        v6_lens.append(float(sl.sum(axis=-1).mean() * 1000.0))
        v6_curvs.append(float(np.linalg.norm(tu[:, 1:, :] - tu[:, :-1, :], axis=-1).mean()))
        v6_flats.append(d["rel_curves"].reshape(-1))
        fam_counts[sp.family_group] = fam_counts.get(sp.family_group, 0) + 1

    v6_mat = np.stack(v6_flats, axis=0)
    d_v6 = _pairwise_rms_mm(v6_mat)
    np.fill_diagonal(d_v6, 1e9)
    nn_mm_v6 = d_v6.min(axis=1)

    return {
        "legacy_10k_audit_sample512": {
            "n_families": len(V5_TRAIN_FAMILIES),
            "mean_length_mm_p05_p50_p95": [round(float(np.percentile(lens_mm, p)), 1) for p in (5, 50, 95)],
            "mean_curvature_p50_p95": [round(float(np.percentile(curv, p)), 4) for p in (50, 95)],
            "nearest_neighbor_rms_mm_min_p10_p50": [round(float(np.min(nn_mm_g24)), 2), round(float(np.percentile(nn_mm_g24, 10)), 2), round(float(np.median(nn_mm_g24)), 2)],
            "missing_morphologies_identified": ["high_ponytail", "low_chignon_bun", "twin_braids", "single_braid", "behind_ear_tuck_bob", "explicit_sparse_stubble_distribution"],
        },
        "v6_36_distinct_geometries_audit": {
            "n_distinct_scalp_geometries": len(V6_36_DISTINCT_STYLES),
            "n_distinct_facial_geometries": len(V6_6_FACIAL_HAIR_STYLES),
            "color_only_variants_counted": 0,
            "n_family_groups": len(fam_counts),
            "family_counts": fam_counts,
            "length_mm_min_med_max": [round(min(v6_lens), 1), round(float(np.median(v6_lens)), 1), round(max(v6_lens), 1)],
            "curvature_min_med_max": [round(min(v6_curvs), 4), round(float(np.median(v6_curvs)), 4), round(max(v6_curvs), 4)],
            "min_pairwise_geometric_separation_mm": round(float(nn_mm_v6.min()), 2),
            "median_pairwise_geometric_separation_mm": round(float(np.median(nn_mm_v6)), 2),
            "zero_duplicate_geometries": bool(float(nn_mm_v6.min()) > 2.0),
        },
        "rights_and_provenance": {
            "original_cleanroom_procedural_mit": 36,
            "original_cleanroom_facial_mit": 6,
            "external_commissioned_artist_grooms_received": 0,
            "external_artist_status": "BLOCKED_DATA (0 external third-party grooms on disk; clean-room procedural geometries explicitly labeled ORIGINAL_CLEANROOM_PROCEDURAL)",
            "reserved_sealed_v4_band": [1_200_000, 1_299_999],
        },
        "styles_catalog": [asdict(s) for s in V6_36_DISTINCT_STYLES],
    }

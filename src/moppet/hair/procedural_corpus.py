"""Clean-Room MIT Procedural 3D Groom Corpus Generator & Multi-View Calibration Renderer (Goal 06).

100% independently authored clean-room MIT procedural hair/beard generator designed to train and
benchmark Moppet's neural 360-deg hair priors (`ScalpRectifiedFlowUNet` and `CoarseFineHairPriorNet`)
with zero third-party datasets, zero real people's images, and strict train/val/sealed partition isolation:
  - Train split:  800 grooms across 10 core style families (seeds 100000..199999, disjoint head shapes)
  - Val split:    200 grooms (160 seed/head-disjoint in-family + 40 leave-family-out across 4 unseen families,
                  seeds 500000..599999, disjoint head shapes)
  - Sealed split: 12 reserved unseen grooms across 6 reserved sealed families (seeds 900000..999999,
                  matching `benchmarks/hair/manifests/sealed_protocol.json`, locked behind `allow_sealed=True`
                  until Goal 18 certification).

Every groom enforces:
  - Exact 0.000 mm root attachment on its parametric morphed head scalp surface,
  - Zero interior head/ear penetration, coherent root-to-tip topology & physical curvature limits,
  - Physical melanin/salt-and-pepper pigment parameters (eumelanin, pheomelanin, white_frac),
  - Separate facial hair domain (stubble, short boxed, full beard, mustache/goatee) when enabled,
  - Calibrated multi-view renders: shaded RGB, intrinsic pigment, masks, visible depth, projected 2D tangents,
    per-view scalp-UV visibility, and hard-case augmentations (fine blonde, dark spiky, curly/coily,
    asymmetric, cropped, noisy masks, camera calibration jitter).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch

from .canonical_scalp import (
    CanonicalScalpMap,
    build_canonical_scalp_map,
    cranial_points_to_canonical_uv,
    project_points_opencv,
)
from .gaussian_hair import (
    GaussianHairLightRig,
    StudioLight,
    compute_gaussian_hair_scattering,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
)

SPDX_LICENSE = "MIT"
CORPUS_SCHEMA_VERSION = "1.0.0"

TRAIN_FAMILIES: tuple[str, ...] = (
    "straight_bob",
    "straight_long_layered",
    "wavy_shoulder",
    "wavy_long_swept",
    "curly_medium",
    "coily_short_crown",
    "spiky_short_crop",
    "short_side_sweep",
    "cropped_buzz_fade",
    "bangs_fringe_bob",
)

VAL_UNSEEN_FAMILIES: tuple[str, ...] = (
    "val_shag_mullet",
    "val_pixie_asymmetric",
    "val_spiral_ringlets",
    "val_high_volume_blowout",
)

SEALED_FAMILIES: tuple[str, ...] = (
    "sealed_coily_afro_volume",
    "sealed_asymmetric_undercut",
    "sealed_curtain_bangs_long",
    "sealed_pompadour_swept",
    "sealed_dense_curls_shoulder",
    "sealed_buzz_receding_hairline",
)

SEED_RANGES: dict[str, tuple[int, int]] = {
    "train": (100_000, 499_999),
    "val": (500_000, 899_999),
    "sealed": (900_000, 999_999),          # EXPOSED & RETIRED on commit eb2c893!
    "sealed_v2": (1_000_000, 1_099_999),   # Fresh disjoint sealed band for Goal 18 re-certification!
}


@dataclass
class ProceduralGroomParams:
    """Complete deterministic parameterization of one clean-room procedural groom & head morphology."""

    groom_id: str
    split: str                  # "train" | "val" | "sealed"
    family: str
    seed: int
    # Head morphology (disjoint distributions per split!)
    head_rx: float
    head_ry: float
    head_rz: float
    jaw_taper: float
    # Hairline & scalp occupancy
    hairline_z_bias: float
    temple_recession: float
    widow_peak: float
    nape_z_bias: float
    undercut_side: float        # 0 = none, +1 = left shaved, -1 = right shaved, 2 = bilateral undercut
    # Global geometry & topology
    length_m: float
    top_length_mult: float
    back_length_mult: float
    bangs_length_m: float
    density: float
    loft_m: float
    # Curl / wave / kink / spike parameters
    curl_amp_m: float
    curl_turns: float
    kink_amp_m: float
    spike_up_bias: float
    layer_spread: float
    # Parting & whorl
    part_type: str              # "none" | "center" | "left_side" | "right_side" | "deep_asym"
    part_x_norm: float
    sweep_strength: float
    whorl_u: float
    whorl_v: float
    whorl_spin: float
    # Physical melanin pigment (intrinsic, lighting-independent!)
    eumelanin: float            # [0.05 .. 0.95] dark brown/black concentration
    pheomelanin: float          # [0.02 .. 0.85] blonde/red-gold concentration
    white_frac: float           # [0.0 .. 0.45] individual gray/silver fiber fraction
    # Facial hair (separate anatomical domain)
    beard_style: str            # "none" | "stubble" | "short_boxed" | "full_beard" | "mustache_goatee"
    beard_length_m: float
    beard_gray_frac: float
    # Hard-example perturbation flags
    hard_tags: list[str]
    mask_noise_px: float
    cam_jitter_deg: float
    crop_top_frac: float
    light_azimuth_deg: float


def melanin_to_linear_rgb(eumelanin: float, pheomelanin: float, white_frac: float = 0.0) -> np.ndarray:
    """Physically motivated clean-room melanin absorption -> linear hair base reflectance `(3,)` in [0.02, 0.96].

    Uses Beer-Lambert exponential absorption coefficients (`sigma_a = c_eu * k_eu + c_ph * k_ph`)
    following physical hair optics (eumelanin absorbs broadly with red bias; pheomelanin absorbs
    strongly in blue/green leaving warm golden-ginger reflectance; white fibers have near-zero absorption).
    """
    k_eu = np.array([0.419, 0.697, 1.370], dtype=np.float64)
    k_ph = np.array([0.187, 0.400, 1.050], dtype=np.float64)
    # Optical path scaling calibrated so eu=0.08,ph=0.12 -> bright blonde; eu=0.85 -> dark espresso/black
    sigma = float(eumelanin) * 4.2 * k_eu + float(pheomelanin) * 2.8 * k_ph
    base = np.exp(-sigma)
    white = np.array([0.84, 0.85, 0.87], dtype=np.float64)
    w = float(np.clip(white_frac, 0.0, 1.0))
    rgb = (1.0 - w) * base + w * white
    return np.clip(rgb, 0.025, 0.95).astype(np.float32)


def sample_groom_params(
    split: str,
    family: str,
    seed: int,
    groom_id: str,
    *,
    allow_sealed: bool = False,
) -> ProceduralGroomParams:
    """Deterministically sample physically plausible `ProceduralGroomParams` for `(split, family, seed)`."""
    if split in ("sealed", "sealed_v2") and not allow_sealed:
        raise PermissionError("Sealed split generation is locked until Goal 18 certification (`allow_sealed=True`).")
    lo_s, hi_s = SEED_RANGES[split]
    if not (lo_s <= int(seed) <= hi_s):
        raise ValueError(f"Seed {seed} outside reserved range [{lo_s}, {hi_s}] for split '{split}'.")

    rng = np.random.default_rng(int(seed))

    # Disjoint head morphology bands across train / val / sealed (prevents head-shape memorization!)
    if split == "train":
        head_rx = float(rng.uniform(0.078, 0.086))
        head_ry = float(rng.uniform(0.094, 0.104))
        head_rz = float(rng.uniform(0.102, 0.112))
        jaw_taper = float(rng.uniform(0.84, 0.94))
    elif split == "val":
        # Distinct slightly narrower/taller or broader cranial aspect ratios
        head_rx = float(rng.choice([rng.uniform(0.073, 0.0775), rng.uniform(0.0865, 0.091)]))
        head_ry = float(rng.uniform(0.092, 0.107))
        head_rz = float(rng.uniform(0.100, 0.115))
        jaw_taper = float(rng.uniform(0.80, 0.96))
    else:  # sealed
        head_rx = float(rng.uniform(0.075, 0.089))
        head_ry = float(rng.uniform(0.096, 0.106))
        head_rz = float(rng.uniform(0.104, 0.114))
        jaw_taper = float(rng.uniform(0.82, 0.95))

    # Default neutral priors overridden cleanly per style family
    length_m = float(rng.uniform(0.14, 0.24))
    top_mult = 1.0
    back_mult = 1.0
    bangs_m = 0.0
    density = float(rng.uniform(0.68, 1.0))
    loft_m = float(rng.uniform(0.016, 0.032))
    curl_amp = float(rng.uniform(0.0, 0.004))
    curl_turns = float(rng.uniform(0.5, 1.5))
    kink_amp = 0.0
    spike_up = 0.0
    layer_spread = float(rng.uniform(0.12, 0.30))
    part_type = str(rng.choice(["center", "left_side", "right_side", "none"], p=[0.28, 0.30, 0.30, 0.12]))
    sweep_strength = float(rng.uniform(0.35, 0.85))
    undercut_side = 0.0
    hairline_z_bias = float(rng.uniform(-0.010, 0.012))
    temple_rec = float(rng.uniform(0.0, 0.08))
    widow_peak = float(rng.uniform(-0.01, 0.04))
    nape_z_bias = float(rng.uniform(-0.08, 0.08))
    hard_tags: list[str] = []

    if family == "straight_bob":
        length_m = float(rng.uniform(0.13, 0.21))
        curl_amp = float(rng.uniform(0.0, 0.0025))
    elif family == "straight_long_layered":
        length_m = float(rng.uniform(0.24, 0.34))
        curl_amp = float(rng.uniform(0.0, 0.0035))
        layer_spread = float(rng.uniform(0.22, 0.40))
    elif family == "wavy_shoulder":
        length_m = float(rng.uniform(0.16, 0.25))
        curl_amp = float(rng.uniform(0.008, 0.016))
        curl_turns = float(rng.uniform(1.5, 2.6))
    elif family == "wavy_long_swept":
        length_m = float(rng.uniform(0.24, 0.33))
        curl_amp = float(rng.uniform(0.009, 0.018))
        curl_turns = float(rng.uniform(1.8, 3.0))
        part_type = str(rng.choice(["left_side", "right_side", "deep_asym"]))
        sweep_strength = float(rng.uniform(0.65, 1.0))
        hard_tags.append("asymmetric")
    elif family == "curly_medium":
        length_m = float(rng.uniform(0.14, 0.23))
        curl_amp = float(rng.uniform(0.009, 0.014))
        curl_turns = float(rng.uniform(2.8, 4.2))
        loft_m = float(rng.uniform(0.025, 0.042))
        hard_tags.append("curly_coily")
    elif family == "coily_short_crown":
        length_m = float(rng.uniform(0.05, 0.11))
        curl_amp = float(rng.uniform(0.006, 0.011))
        curl_turns = float(rng.uniform(4.5, 6.8))
        kink_amp = float(rng.uniform(0.003, 0.006))
        loft_m = float(rng.uniform(0.032, 0.055))
        spike_up = float(rng.uniform(0.55, 0.90))
        part_type = "none"
        hard_tags.append("curly_coily")
    elif family == "spiky_short_crop":
        length_m = float(rng.uniform(0.035, 0.085))
        top_mult = float(rng.uniform(1.15, 1.55))
        back_mult = float(rng.uniform(0.45, 0.72))
        loft_m = float(rng.uniform(0.026, 0.052))
        spike_up = float(rng.uniform(0.70, 1.0))
        part_type = "none"
        temple_rec = float(rng.uniform(0.03, 0.11))
        nape_z_bias = float(rng.uniform(0.12, 0.30))
        hard_tags.append("dark_spiky")
    elif family == "short_side_sweep":
        length_m = float(rng.uniform(0.055, 0.115))
        top_mult = float(rng.uniform(1.15, 1.45))
        back_mult = float(rng.uniform(0.55, 0.80))
        part_type = str(rng.choice(["left_side", "right_side"]))
        sweep_strength = float(rng.uniform(0.60, 0.95))
        temple_rec = float(rng.uniform(0.02, 0.10))
    elif family == "cropped_buzz_fade":
        length_m = float(rng.uniform(0.012, 0.030))
        loft_m = float(rng.uniform(0.006, 0.014))
        spike_up = float(rng.uniform(0.65, 0.95))
        part_type = "none"
        temple_rec = float(rng.uniform(0.04, 0.12))
        nape_z_bias = float(rng.uniform(0.15, 0.32))
    elif family == "bangs_fringe_bob":
        length_m = float(rng.uniform(0.14, 0.24))
        bangs_m = float(rng.uniform(0.075, 0.115))
        curl_amp = float(rng.uniform(0.001, 0.006))
        part_type = str(rng.choice(["none", "center", "left_side", "right_side"]))
    # --- Unseen Validation Families (Leave-Family-Out) ---
    elif family == "val_shag_mullet":
        length_m = float(rng.uniform(0.14, 0.22))
        top_mult = float(rng.uniform(0.45, 0.65))
        back_mult = float(rng.uniform(1.35, 1.65))
        bangs_m = float(rng.uniform(0.065, 0.095))
        curl_amp = float(rng.uniform(0.005, 0.012))
        curl_turns = float(rng.uniform(1.4, 2.4))
        layer_spread = float(rng.uniform(0.32, 0.48))
    elif family == "val_pixie_asymmetric":
        length_m = float(rng.uniform(0.06, 0.12))
        top_mult = float(rng.uniform(1.25, 1.60))
        back_mult = float(rng.uniform(0.42, 0.62))
        part_type = "deep_asym"
        undercut_side = float(rng.choice([-1.0, 1.0]))
        sweep_strength = float(rng.uniform(0.78, 1.0))
        hard_tags.append("asymmetric")
    elif family == "val_spiral_ringlets":
        length_m = float(rng.uniform(0.20, 0.29))
        curl_amp = float(rng.uniform(0.010, 0.015))
        curl_turns = float(rng.uniform(3.8, 5.4))
        loft_m = float(rng.uniform(0.028, 0.045))
        hard_tags.append("curly_coily")
    elif family == "val_high_volume_blowout":
        length_m = float(rng.uniform(0.17, 0.26))
        loft_m = float(rng.uniform(0.042, 0.062))
        curl_amp = float(rng.uniform(0.007, 0.013))
        curl_turns = float(rng.uniform(1.2, 2.0))
        part_type = "none"
        sweep_strength = float(rng.uniform(0.55, 0.90))
    # --- Sealed Families (Goal 18 ONLY!) ---
    elif family == "sealed_coily_afro_volume":
        length_m = float(rng.uniform(0.08, 0.14))
        curl_amp = float(rng.uniform(0.009, 0.014))
        curl_turns = float(rng.uniform(5.5, 7.5))
        kink_amp = float(rng.uniform(0.004, 0.007))
        loft_m = float(rng.uniform(0.048, 0.072))
        spike_up = 0.85
        part_type = "none"
        hard_tags.append("curly_coily")
    elif family == "sealed_asymmetric_undercut":
        length_m = float(rng.uniform(0.11, 0.18))
        top_mult = 1.35
        back_mult = 0.45
        part_type = "deep_asym"
        undercut_side = 1.0
        sweep_strength = 0.92
        hard_tags.append("asymmetric")
    elif family == "sealed_curtain_bangs_long":
        length_m = float(rng.uniform(0.24, 0.32))
        bangs_m = float(rng.uniform(0.10, 0.135))
        curl_amp = float(rng.uniform(0.005, 0.010))
        curl_turns = float(rng.uniform(1.4, 2.2))
        part_type = "center"
    elif family == "sealed_pompadour_swept":
        length_m = float(rng.uniform(0.07, 0.12))
        top_mult = 1.55
        back_mult = 0.45
        loft_m = float(rng.uniform(0.045, 0.064))
        spike_up = 0.68
        part_type = "none"
        sweep_strength = 0.85
        undercut_side = 2.0
    elif family == "sealed_dense_curls_shoulder":
        length_m = float(rng.uniform(0.17, 0.24))
        curl_amp = float(rng.uniform(0.011, 0.016))
        curl_turns = float(rng.uniform(3.6, 4.8))
        loft_m = 0.036
        hard_tags.append("curly_coily")
    elif family == "sealed_buzz_receding_hairline":
        length_m = float(rng.uniform(0.014, 0.028))
        loft_m = 0.009
        spike_up = 0.80
        part_type = "none"
        temple_rec = float(rng.uniform(0.11, 0.16))
        hairline_z_bias = float(rng.uniform(0.010, 0.020))
        nape_z_bias = 0.22

    # Part X offset based on part_type
    if part_type == "center":
        part_x_norm = float(rng.uniform(-0.08, 0.08))
    elif part_type == "left_side":
        part_x_norm = float(rng.uniform(0.22, 0.42))
    elif part_type == "right_side":
        part_x_norm = float(rng.uniform(-0.42, -0.22))
    elif part_type == "deep_asym":
        part_x_norm = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.42, 0.56))
    else:
        part_x_norm = 0.0

    whorl_u = float(np.clip(0.50 + 0.14 * part_x_norm + rng.uniform(-0.05, 0.05), 0.36, 0.64))
    whorl_v = float(rng.uniform(0.54, 0.64))
    whorl_spin = float(rng.choice([1.0, -1.0], p=[0.72, 0.28]))

    # Physical melanin pigment sampling spanning blonde, ginger, brown, black, salt-and-pepper
    pig_archetype = str(rng.choice(["blonde", "ginger", "brown", "dark", "salt_pepper"], p=[0.22, 0.14, 0.26, 0.24, 0.14]))
    if pig_archetype == "blonde":
        eumelanin = float(rng.uniform(0.04, 0.14))
        pheomelanin = float(rng.uniform(0.08, 0.28))
        white_frac = float(rng.uniform(0.0, 0.08))
        hard_tags.append("fine_blonde")
    elif pig_archetype == "ginger":
        eumelanin = float(rng.uniform(0.14, 0.30))
        pheomelanin = float(rng.uniform(0.52, 0.85))
        white_frac = float(rng.uniform(0.0, 0.05))
    elif pig_archetype == "brown":
        eumelanin = float(rng.uniform(0.32, 0.62))
        pheomelanin = float(rng.uniform(0.15, 0.42))
        white_frac = float(rng.uniform(0.0, 0.06))
    elif pig_archetype == "dark":
        eumelanin = float(rng.uniform(0.68, 0.95))
        pheomelanin = float(rng.uniform(0.03, 0.18))
        white_frac = float(rng.uniform(0.0, 0.05))
    else:  # salt_pepper
        eumelanin = float(rng.uniform(0.55, 0.88))
        pheomelanin = float(rng.uniform(0.05, 0.20))
        white_frac = float(rng.uniform(0.18, 0.45))

    # Separate facial hair domain (included on ~25% of grooms, or explicitly for sealed beard identities)
    if "beard_short" in groom_id:
        beard_style = "short_boxed"
        beard_length_m = 0.014
        beard_gray_frac = 0.32
    elif "beard_full" in groom_id:
        beard_style = "full_beard"
        beard_length_m = 0.045
        beard_gray_frac = 0.12
    elif rng.random() < 0.24:
        beard_style = str(rng.choice(["stubble", "short_boxed", "full_beard", "mustache_goatee"], p=[0.35, 0.30, 0.20, 0.15]))
        beard_length_m = {"stubble": 0.005, "short_boxed": 0.016, "full_beard": 0.042, "mustache_goatee": 0.014}[beard_style]
        beard_gray_frac = float(np.clip(white_frac + rng.uniform(0.0, 0.12), 0.0, 0.55))
    else:
        beard_style = "none"
        beard_length_m = 0.0
        beard_gray_frac = 0.0

    # Hard observation perturbations (cropped, noisy masks, camera calibration error) on ~30% of samples
    mask_noise_px = 0.0
    cam_jitter_deg = 0.0
    crop_top_frac = 0.0
    if split not in ("sealed", "sealed_v2"):
        if rng.random() < 0.16:
            mask_noise_px = float(rng.uniform(1.5, 4.0))
            hard_tags.append("noisy_mask")
        if rng.random() < 0.14:
            cam_jitter_deg = float(rng.uniform(1.5, 4.5))
            hard_tags.append("camera_error")
        if rng.random() < 0.12:
            crop_top_frac = float(rng.uniform(0.04, 0.10))
            hard_tags.append("cropped")
    light_az = float(rng.uniform(-180.0, 180.0))

    return ProceduralGroomParams(
        groom_id=groom_id,
        split=split,
        family=family,
        seed=int(seed),
        head_rx=round(head_rx, 5),
        head_ry=round(head_ry, 5),
        head_rz=round(head_rz, 5),
        jaw_taper=round(jaw_taper, 4),
        hairline_z_bias=round(hairline_z_bias, 5),
        temple_recession=round(temple_rec, 4),
        widow_peak=round(widow_peak, 4),
        nape_z_bias=round(nape_z_bias, 4),
        undercut_side=round(undercut_side, 1),
        length_m=round(length_m, 4),
        top_length_mult=round(top_mult, 3),
        back_length_mult=round(back_mult, 3),
        bangs_length_m=round(bangs_m, 4),
        density=round(density, 3),
        loft_m=round(loft_m, 4),
        curl_amp_m=round(curl_amp, 5),
        curl_turns=round(curl_turns, 3),
        kink_amp_m=round(kink_amp, 5),
        spike_up_bias=round(spike_up, 3),
        layer_spread=round(layer_spread, 3),
        part_type=part_type,
        part_x_norm=round(part_x_norm, 3),
        sweep_strength=round(sweep_strength, 3),
        whorl_u=round(whorl_u, 3),
        whorl_v=round(whorl_v, 3),
        whorl_spin=float(whorl_spin),
        eumelanin=round(eumelanin, 4),
        pheomelanin=round(pheomelanin, 4),
        white_frac=round(white_frac, 4),
        beard_style=beard_style,
        beard_length_m=round(beard_length_m, 4),
        beard_gray_frac=round(beard_gray_frac, 4),
        hard_tags=sorted(set(hard_tags)),
        mask_noise_px=round(mask_noise_px, 2),
        cam_jitter_deg=round(cam_jitter_deg, 2),
        crop_top_frac=round(crop_top_frac, 3),
        light_azimuth_deg=round(light_az, 1),
    )


def build_parametric_head_mesh(
    rx: float,
    ry: float,
    rz: float,
    jaw_taper: float = 0.88,
    *,
    head_center: tuple[float, float, float] = (0.0, -0.06, 1.58),
    n_lat: int = 36,
    n_lon: int = 56,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight clean-room parametric head + upper-neck + bilateral ear mesh in world meters."""
    c = np.asarray(head_center, dtype=np.float64)
    verts = []
    hw = []
    for i in range(n_lat):
        th = math.pi * (i + 0.5) / n_lat  # (0, pi)
        sz = math.cos(th)
        st = math.sin(th)
        # Subtle chin/jaw taper below z < 0 + cylindrical neck transition near bottom pole
        lat_scale = 1.0 if sz >= -0.10 else (jaw_taper + (1.0 - jaw_taper) * max(0.0, (sz + 0.85) / 0.75))
        for j in range(n_lon):
            ph = 2.0 * math.pi * j / n_lon
            sx = st * math.cos(ph)
            sy = st * math.sin(ph)
            x = sx * rx * lat_scale
            y = sy * ry * (1.0 if sy >= 0.0 else (0.96 + 0.04 * lat_scale))
            z = sz * rz
            # Subtle protruding bilateral ear pinnae
            if abs(sx) > 0.74 and -0.02 < sy < 0.34 and -0.34 < sz < 0.22:
                eb = math.exp(-(((sy - 0.16) / 0.10) ** 2 + ((sz + 0.06) / 0.14) ** 2))
                x += math.copysign(0.013 * eb, sx)
            verts.append(c + np.array([x, y, z]))
            hw.append(1.0 if sz > -0.78 else 0.5)
    v = np.asarray(verts, dtype=np.float32)
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a, b = i * n_lon + j, i * n_lon + jn
            c0, d0 = (i + 1) * n_lon + j, (i + 1) * n_lon + jn
            faces.append([a, c0, b])
            faces.append([b, c0, d0])
    return v, np.asarray(faces, dtype=np.int32), np.asarray(hw, dtype=np.float32)


def generate_procedural_groom(
    params: ProceduralGroomParams,
    *,
    uv_grid_res: int = 32,
    n_pts: int = 24,
) -> dict[str, Any]:
    """Generate a physically valid, root-anchored canonical UV procedural groom (and optional beard).

    Every active follicle on the `uv_grid_res x uv_grid_res` canonical scalp UV grid starts at
    exact `0.000 mm` distance from the parametric morphed cranial surface and satisfies strict
    non-penetration (`d_head >= 0`) along its entire root-to-tip curve.
    """
    rng = np.random.default_rng(params.seed + 1337)
    hc = np.array([0.0, -0.06, 1.58], dtype=np.float64)
    rx, ry, rz = float(params.head_rx), float(params.head_ry), float(params.head_rz)
    head_v, head_f, head_w = build_parametric_head_mesh(rx, ry, rz, params.jaw_taper, head_center=tuple(hc))

    # Build regular canonical UV grid (G x G) mapped analytically onto the parametric cranial ellipsoid!
    G = int(uv_grid_res)
    us = np.linspace(0.06, 0.94, G, dtype=np.float64)
    vs = np.linspace(0.06, 0.94, G, dtype=np.float64)
    gu, gv = np.meshgrid(us, vs, indexing="xy")  # (G, G): u=left/right, v=front/back
    du = (gu - 0.5) / 0.54
    dv = (gv - 0.5) / 0.54
    rho2 = du * du + dv * dv
    valid_dome = rho2 < 0.92
    rho = np.sqrt(np.clip(rho2, 0.0, 0.92))
    # Inverse Lambert azimuthal equal-area projection -> unit cranial sphere directions (sx, sy, sz)
    sz = 1.0 - 2.0 * rho2
    sin_th = np.sqrt(np.maximum(1.0 - sz * sz, 0.0))
    ang_az = np.arctan2(dv, du)
    sx = sin_th * np.cos(ang_az)
    sy = sin_th * np.sin(ang_az)

    # Anatomical scalp boundary mask with parametric hairline height, widow's peak, M-recession, nape & undercut!
    ax = np.abs(sx)
    z_front = (0.42 + params.hairline_z_bias / max(rz, 0.05)) - 0.13 * np.clip((ax / 0.78) ** 1.7, 0.0, 1.0)
    z_front = z_front - params.widow_peak * np.exp(-((ax / 0.16) ** 2))
    z_front = z_front + params.temple_recession * np.exp(-(((ax - 0.55) / 0.18) ** 2)) * np.clip((-sy) / 0.5, 0.0, 1.0)
    z_nape = -0.58 + params.nape_z_bias + 0.10 * (ax ** 1.4)
    w_back = np.clip((sy + 0.10) / 0.55, 0.0, 1.0)
    z_floor = (1.0 - w_back) * z_front + w_back * z_nape
    # Exclude bilateral ear pinnae (`|sx| > 0.72, -0.02 < sy < 0.36, -0.35 < sz < 0.22`)
    in_ear = (ax > 0.72) & (sy > -0.02) & (sy < 0.36) & (sz > -0.35) & (sz < 0.22)
    occ_uv = valid_dome & (sz >= z_floor) & (~in_ear)

    # Undercut / shaved side occupancy modulation
    if params.undercut_side > 1.5:  # bilateral undercut
        occ_uv = occ_uv & ~((ax > 0.58) & (sz < 0.32))
    elif params.undercut_side > 0.5:
        occ_uv = occ_uv & ~((sx > 0.52) & (sz < 0.35))
    elif params.undercut_side < -0.5:
        occ_uv = occ_uv & ~((sx < -0.52) & (sz < 0.35))

    # Exact root positions and unit outward normals directly on the parametric cranial ellipsoid (`0.000 mm` drift!)
    lat_sc = np.where(sz >= -0.10, 1.0, params.jaw_taper + (1.0 - params.jaw_taper) * np.clip((sz + 0.85) / 0.75, 0.0, 1.0))
    px0 = hc[0] + sx * rx * lat_sc
    py0 = hc[1] + sy * ry * np.where(sy >= 0.0, 1.0, 0.96 + 0.04 * lat_sc)
    pz0 = hc[2] + sz * rz
    roots_grid = np.stack([px0, py0, pz0], axis=-1)  # (G, G, 3)
    # Ellipsoid outward normal proportional to (sx/rx, sy/ry, sz/rz)
    nrm_raw = np.stack([sx / max(rx, 0.05), sy / max(ry, 0.05), sz / max(rz, 0.05)], axis=-1)
    norms_grid = nrm_raw / np.maximum(np.linalg.norm(nrm_raw, axis=-1, keepdims=True), 1e-8)

    # Flatten (G*G) follicles for vectorized strand synthesis
    R_cnt = G * G
    roots = roots_grid.reshape(R_cnt, 3)
    norms = norms_grid.reshape(R_cnt, 3)
    uvs = np.stack([gu, gv], axis=-1).reshape(R_cnt, 2)
    occ_flat = occ_uv.reshape(R_cnt)
    sx_f, sy_f, sz_f = sx.reshape(R_cnt), sy.reshape(R_cnt), sz.reshape(R_cnt)

    # Local lock coherence grid (macro/meso lock phases & length jitter so curls/waves clump organically!)
    lock_u = np.floor(uvs[:, 0] * 14.0).astype(np.int32)
    lock_v = np.floor(uvs[:, 1] * 14.0).astype(np.int32)
    lock_hash = (lock_u * 73 + lock_v * 151 + params.seed) % 997
    lock_phase = (lock_hash.astype(np.float64) / 997.0) * 2.0 * math.pi + rng.normal(0.0, 0.22, size=R_cnt)
    lock_len_jit = 1.0 + params.layer_spread * (np.sin(lock_hash.astype(np.float64) * 1.7) * 0.55 + rng.uniform(-0.25, 0.25, size=R_cnt))

    # Spatially varying strand length (top/crown, nape/back, anterior bangs!)
    crown_w = np.clip((sz_f - 0.35) / 0.60, 0.0, 1.0)
    back_w = np.clip((sy_f - 0.15) / 0.70, 0.0, 1.0)
    is_bangs = (params.bangs_length_m > 0.02) & (sy_f < -0.35) & (sz_f < 0.62) & (np.abs(sx_f) < 0.62)
    L_base = params.length_m * (1.0 + (params.top_length_mult - 1.0) * crown_w) * (1.0 + (params.back_length_mult - 1.0) * back_w)
    L_strand = np.where(is_bangs, params.bangs_length_m, L_base) * np.clip(lock_len_jit, 0.55, 1.35)
    L_strand = np.clip(L_strand, 0.010, 0.42)

    # Continuous parting + whorl launch field
    part_x_w = hc[0] + params.part_x_norm * rx
    dx_p = roots[:, 0] - part_x_w
    ant_f = np.clip((hc[1] + 0.025 - roots[:, 1]) / max(ry, 0.06), 0.0, 1.0)
    side_s = np.tanh(dx_p / 0.014) if params.part_type != "none" else np.zeros(R_cnt)

    du_w = uvs[:, 0] - params.whorl_u
    dv_w = uvs[:, 1] - params.whorl_v
    rw = np.maximum(np.hypot(du_w, dv_w), 1e-4)
    whorl_env = np.exp(-((rw / 0.22) ** 2))
    whorl_x = 0.70 * (du_w / rw) - 0.30 * params.whorl_spin * (dv_w / rw)
    whorl_y = 0.70 * (dv_w / rw) + 0.30 * params.whorl_spin * (du_w / rw)

    # Integrate P knots smoothly root-to-tip with exact head/face ellipsoid non-penetration!
    P = int(n_pts)
    strands = np.zeros((R_cnt, P, 3), dtype=np.float64)
    strands[:, 0, :] = roots
    ds = L_strand / float(P - 1)

    # Initial launch tangent
    tang = np.zeros((R_cnt, 3), dtype=np.float64)
    tang[:, 0] = (
        params.sweep_strength * side_s * ant_f * 0.75
        + 0.35 * whorl_env * whorl_x
        + (0.45 + 0.35 * params.spike_up_bias) * norms[:, 0]
    )
    tang[:, 1] = (
        0.30 * ant_f * (1.0 - is_bangs.astype(np.float64))
        - 0.42 * is_bangs.astype(np.float64)
        + 0.35 * whorl_env * whorl_y
        + (0.40 + 0.30 * params.spike_up_bias) * norms[:, 1]
    )
    tang[:, 2] = (
        params.spike_up_bias * (0.75 * np.clip(sz_f + 0.25, 0.0, 1.0) + 0.25 * norms[:, 2])
        + (1.0 - params.spike_up_bias) * (0.40 * norms[:, 2] - 0.55 * (1.0 - crown_w * 0.6))
    )
    # Guarantee outward launch >= 0.20 along scalp normal
    nd0 = np.sum(tang * norms, axis=1, keepdims=True)
    tang = tang + np.maximum(0.20 - nd0, 0.0) * norms
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)

    pts = roots.copy()
    grav = np.array([[0.0, 0.0, -1.0]], dtype=np.float64)
    for k in range(1, P):
        frac = float(k) / float(P - 1)
        # Gravity vs stiffness/spike loft
        g_w = (1.0 - 0.78 * params.spike_up_bias) * (0.18 + 0.62 * min(1.0, frac * 1.5))
        # Subtle outward loft near root so canopy has realistic volume
        loft_push = (params.loft_m / max(L_strand.mean(), 0.04)) * max(0.0, 1.0 - frac * 2.2)
        new_t = (1.0 - 0.35 * g_w) * tang + g_w * grav + loft_push * norms
        # Route non-bangs strands smoothly around front face
        in_face = (~is_bangs) & (pts[:, 1] < hc[1] - 0.55 * ry) & (pts[:, 2] < hc[2] + 0.40 * rz)
        if np.any(in_face):
            sgn_f = np.where(dx_p[in_face] >= 0.0, 1.0, -1.0)
            new_t[in_face, 0] += sgn_f * 0.60
            new_t[in_face, 1] += 0.45
        new_t /= np.maximum(np.linalg.norm(new_t, axis=1, keepdims=True), 1e-8)
        tang = 0.62 * tang + 0.38 * new_t
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)

        pts = pts + ds[:, None] * tang

        # Exact analytic head-ellipsoid non-penetration (+2.5mm -> 5mm smooth clearance)
        rel_p = pts - hc[None, :]
        # Slightly smaller neck radius below chin so long hair hangs naturally beside neck
        r_neck_scale = np.where(rel_p[:, 2] < -0.55 * rz, 0.68, 1.0)
        ell_x = rel_p[:, 0] / (rx * r_neck_scale)
        ell_y = rel_p[:, 1] / (ry * r_neck_scale)
        ell_z = rel_p[:, 2] / rz
        ell_r = np.sqrt(ell_x * ell_x + ell_y * ell_y + ell_z * ell_z)
        min_r = 1.03 + 0.04 * min(1.0, frac * 2.0) + (params.loft_m / max(rx, 0.06)) * 0.45 * math.sin(min(frac * math.pi, math.pi * 0.5))
        inside = ell_r < min_r
        if np.any(inside):
            sc_out = (min_r / np.maximum(ell_r[inside], 1e-4))[:, None]
            pts[inside] = hc[None, :] + rel_p[inside] * sc_out
            out_n = rel_p[inside] / np.maximum(np.linalg.norm(rel_p[inside], axis=1, keepdims=True), 1e-6)
            td = np.sum(tang[inside] * out_n, axis=1)
            tang[inside] -= np.minimum(td, 0.0)[:, None] * out_n
            tang[inside] /= np.maximum(np.linalg.norm(tang[inside], axis=1, keepdims=True), 1e-8)

        strands[:, k, :] = pts

    # Superimpose coherent 3D helical curls, waves & tight kinks in the local orthonormal strand frame!
    if params.curl_amp_m > 1e-4 or params.kink_amp_m > 1e-4:
        segs = strands[:, 1:, :] - strands[:, :-1, :]
        t_axis = segs / np.maximum(np.linalg.norm(segs, axis=-1, keepdims=True), 1e-8)
        t_axis = np.concatenate([t_axis[:, 0:1, :], t_axis], axis=1)  # (R, P, 3)
        ref_up = np.broadcast_to(np.array([[[0.0, 1.0, 0.0]]]), t_axis.shape)
        ref_alt = np.broadcast_to(np.array([[[1.0, 0.0, 0.0]]]), t_axis.shape)
        ref_v = np.where(np.abs(t_axis[..., 1:2]) > 0.85, ref_alt, ref_up)
        b1 = np.cross(t_axis, ref_v)
        b1 /= np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-8)
        b2 = np.cross(t_axis, b1)
        s_lin = np.linspace(0.0, 1.0, P, dtype=np.float64)[None, :]  # (1, P)
        # Smoothstep root ramp guarantees 0.000 mm root displacement!
        env_c = np.clip(s_lin / 0.25, 0.0, 1.0)
        env_c = env_c * env_c * (3.0 - 2.0 * env_c)
        ang_c = 2.0 * math.pi * params.curl_turns * s_lin + lock_phase[:, None]
        disp = (
            (params.curl_amp_m * env_c)[..., None] * (np.cos(ang_c)[..., None] * b1 + np.sin(ang_c)[..., None] * b2)
        )
        if params.kink_amp_m > 1e-4:
            ang_k = 2.0 * math.pi * (params.curl_turns * 2.2) * s_lin + lock_phase[:, None] * 1.7
            disp = disp + (params.kink_amp_m * env_c * np.sign(np.sin(ang_k)))[..., None] * b1
        strands = strands + disp
        strands[:, 0, :] = roots  # exact 0.000 mm root pin!
        # Re-enforce non-penetration after curl displacement
        rel_all = strands[:, 1:, :] - hc[None, None, :]
        rn_sc = np.where(rel_all[..., 2] < -0.55 * rz, 0.68, 1.0)
        er_all = np.sqrt((rel_all[..., 0] / (rx * rn_sc)) ** 2 + (rel_all[..., 1] / (ry * rn_sc)) ** 2 + (rel_all[..., 2] / rz) ** 2)
        pen_all = er_all < 1.025
        if np.any(pen_all):
            sc_p = (1.025 / np.maximum(er_all[pen_all], 1e-4))[:, None]
            rel_all[pen_all] *= sc_p
            strands[:, 1:, :] = hc[None, None, :] + rel_all

    # Zero out unoccupied follicles to exact root point (matches SAFE-Hair / Spectral-PCA baldness semantics!)
    strands[~occ_flat] = roots[~occ_flat, None, :]

    # Per-strand physical melanin linear RGB (including individual salt-and-pepper white fibers!)
    base_rgb = melanin_to_linear_rgb(params.eumelanin, params.pheomelanin, 0.0)
    white_rgb = np.array([0.84, 0.85, 0.87], dtype=np.float32)
    is_white_fiber = rng.random(R_cnt) < params.white_frac
    jitter_col = rng.uniform(0.86, 1.14, size=(R_cnt, 1)).astype(np.float32)
    strand_pigment = np.where(is_white_fiber[:, None], white_rgb[None, :], np.clip(base_rgb[None, :] * jitter_col, 0.02, 0.96)).astype(np.float32)

    # Optional separate facial hair domain (strictly on lower jaw/chin/upper-lip, zero overlap with scalp!)
    beard_strands = np.zeros((0, 8, 3), dtype=np.float32)
    beard_pigment = np.zeros((0, 3), dtype=np.float32)
    if params.beard_style != "none" and params.beard_length_m > 0.002:
        n_b = 320
        b_pts = np.zeros((n_b, 8, 3), dtype=np.float64)
        # Sample lower anterior jaw/chin/upper-lip ellipsoid surface
        if params.beard_style == "mustache_goatee":
            az_b = rng.uniform(-0.38, 0.38, size=n_b)
            sz_b = rng.uniform(-0.78, -0.34, size=n_b)
        else:
            az_b = rng.uniform(-1.15, 1.15, size=n_b)
            sz_b = rng.uniform(-0.88, -0.32, size=n_b)
        st_b = np.sqrt(np.maximum(1.0 - sz_b * sz_b, 0.0))
        bx = st_b * np.sin(az_b) * rx * params.jaw_taper
        by = -st_b * np.cos(az_b) * ry * 0.96
        bz = sz_b * rz
        b_roots = hc[None, :] + np.stack([bx, by, bz], axis=1)
        b_nrm = np.stack([bx / rx, by / ry, bz / rz], axis=1)
        b_nrm /= np.maximum(np.linalg.norm(b_nrm, axis=1, keepdims=True), 1e-6)
        b_dir = 0.35 * b_nrm + np.array([[0.0, -0.10, -0.92]])
        b_dir /= np.maximum(np.linalg.norm(b_dir, axis=1, keepdims=True), 1e-6)
        tb = np.linspace(0.0, 1.0, 8)[None, :, None]
        b_len = params.beard_length_m * rng.uniform(0.75, 1.25, size=(n_b, 1, 1))
        b_pts = b_roots[:, None, :] + (tb * b_len) * b_dir[:, None, :]
        beard_strands = b_pts.astype(np.float32)
        b_wh = rng.random(n_b) < params.beard_gray_frac
        beard_pigment = np.where(b_wh[:, None], white_rgb[None, :], np.clip(base_rgb[None, :] * rng.uniform(0.82, 1.12, size=(n_b, 1)), 0.02, 0.96)).astype(np.float32)

    return {
        "params": params,
        "head_center": hc.astype(np.float32),
        "head_verts": head_v,
        "head_faces": head_f,
        "head_weight": head_w,
        "uv_grid_res": G,
        "occ_uv": occ_uv.astype(np.float32),                   # (G, G)
        "roots_uv_grid": roots_grid.astype(np.float32),        # (G, G, 3)
        "normals_uv_grid": norms_grid.astype(np.float32),      # (G, G, 3)
        "fol_uv": uvs.astype(np.float32),                      # (G*G, 2)
        "strands_world": strands.astype(np.float32),           # (G*G, P, 3)
        "strand_pigment": strand_pigment,                      # (G*G, 3) linear RGB
        "beard_strands": beard_strands,                        # (B, 8, 3)
        "beard_pigment": beard_pigment,                        # (B, 3)
    }


def _make_orbit_camera_jittered(
    hc: np.ndarray,
    yaw_deg: float,
    *,
    W: int = 128,
    H: int = 128,
    dist: float = 0.85,
    f_px: float = 250.0,
    jitter_deg: float = 0.0,
    crop_top_frac: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(K, R_gt, t_gt, R_obs, t_obs)` where `obs` optionally contains hard-case calibration error."""
    def _cam(y_d: float, p_d: float) -> tuple[np.ndarray, np.ndarray]:
        az = math.radians(y_d)
        el = math.radians(p_d)
        c_pos = hc + dist * np.array([math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el) + 0.02], dtype=np.float64)
        tgt = hc + np.array([0.0, 0.0, -0.015 + 0.05 * crop_top_frac], dtype=np.float64)
        fwd = tgt - c_pos; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        return R, -R @ c_pos

    K = np.array([[f_px, 0.0, W * 0.5], [0.0, f_px, H * (0.50 - 0.35 * crop_top_frac)], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_gt, t_gt = _cam(yaw_deg, 0.0)
    if jitter_deg > 0.0 and rng is not None:
        R_obs, t_obs = _cam(yaw_deg + float(rng.normal(0.0, jitter_deg)), float(rng.normal(0.0, jitter_deg * 0.5)))
    else:
        R_obs, t_obs = R_gt.copy(), t_gt.copy()
    return K, R_gt, t_gt, R_obs, t_obs


def render_procedural_groom_views(
    groom: dict[str, Any],
    *,
    yaws_deg: Sequence[float] = (0.0, 45.0, 90.0, 135.0, 180.0, 270.0),
    img_size: int = 128,
    device: str | torch.device | None = None,
) -> list[dict[str, Any]]:
    """Render calibrated multi-view shaded RGB, pigment, masks, visible depth, 2D tangents & scalp UV visibility."""
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    params: ProceduralGroomParams = groom["params"]
    rng = np.random.default_rng(params.seed + 9001)
    hc = groom["head_center"].astype(np.float64)
    hv = groom["head_verts"]
    occ_flat = groom["occ_uv"].ravel() > 0.5
    active_strands = groom["strands_world"][occ_flat]
    active_pig = groom["strand_pigment"][occ_flat]
    roots_grid = groom["roots_uv_grid"]
    norms_grid = groom["normals_uv_grid"]
    G = int(groom["uv_grid_res"])
    W = H = int(img_size)
    f_px = float(img_size) * 1.95

    # Pre-upload active strands to GPU once for fast 6-view cylindrical 3DGS rendering
    s_t = torch.as_tensor(active_strands, device=dev, dtype=torch.float32)
    N_a, P, _ = s_t.shape
    S = P - 1
    pig_t = torch.as_tensor(active_pig, device=dev, dtype=torch.float32).unsqueeze(1).expand(N_a, S, 3).reshape(-1, 3)
    opac_t = torch.full((N_a * S,), 0.88, device=dev, dtype=torch.float32)
    rough_t = torch.full((N_a * S,), 0.34, device=dev, dtype=torch.float32)
    cyl = strands_to_cylindrical_gaussians(s_t, root_radius_m=0.0022, tip_radius_m=0.0011, length_scale=0.68)

    # Rotate 3-point studio light rig by groom's randomized light azimuth
    la = math.radians(params.light_azimuth_deg)
    ca, sa = math.cos(la), math.sin(la)
    rig = GaussianHairLightRig(
        lights=[
            StudioLight(direction=(float(0.30 * ca + 0.78 * sa), float(-0.78 * ca + 0.30 * sa), 0.55), color=(1.00, 0.97, 0.96), intensity=0.84),
            StudioLight(direction=(float(-0.55 * ca + 0.68 * sa), float(-0.68 * ca - 0.55 * sa), 0.48), color=(0.98, 0.98, 1.00), intensity=0.42),
            StudioLight(direction=(float(0.05 * ca - 0.72 * sa), float(0.72 * ca + 0.05 * sa), 0.69), color=(1.00, 0.98, 0.97), intensity=0.58),
        ]
    )

    # Neutral procedural studio skin tone (varied naturally across grooms!)
    skin_tones = np.array([
        [0.78, 0.61, 0.52], [0.68, 0.50, 0.40], [0.50, 0.34, 0.25], [0.84, 0.70, 0.63], [0.62, 0.46, 0.37],
    ], dtype=np.float32)
    skin_col = skin_tones[params.seed % len(skin_tones)]
    bg_col = np.array([0.46, 0.48, 0.51], dtype=np.float32)

    hf = groom["head_faces"]
    # Precompute head face centroids and outward unit normals for watertight painter rasterization
    v0_f = hv[hf[:, 0]].astype(np.float64)
    v1_f = hv[hf[:, 1]].astype(np.float64)
    v2_f = hv[hf[:, 2]].astype(np.float64)
    f_nrm = np.cross(v1_f - v0_f, v2_f - v0_f)
    f_nrm /= np.maximum(np.linalg.norm(f_nrm, axis=1, keepdims=True), 1e-9)
    # Orient normals strictly outward from head center hc
    f_cen = (v0_f + v1_f + v2_f) / 3.0
    out_sign = np.where(np.sum(f_nrm * (f_cen - hc[None, :]), axis=1) >= 0.0, 1.0, -1.0)
    f_nrm = f_nrm * out_sign[:, None]
    key_l_dir = np.array([float(0.30 * ca + 0.78 * sa), float(-0.78 * ca + 0.30 * sa), 0.55], dtype=np.float64)
    key_l_dir /= np.linalg.norm(key_l_dir)

    # Pre-upload optional facial hair (rendered onto bare face so scalp-hair mask stays purely scalp!)
    beard_st = groom.get("beard_strands")
    beard_pig = groom.get("beard_pigment")
    has_beard = beard_st is not None and len(beard_st) > 0
    if has_beard:
        bs_t = torch.as_tensor(beard_st, device=dev, dtype=torch.float32)
        N_b, P_b, _ = bs_t.shape
        bp_t = torch.as_tensor(beard_pig, device=dev, dtype=torch.float32).unsqueeze(1).expand(N_b, P_b - 1, 3).reshape(-1, 3)
        bo_t = torch.full((N_b * (P_b - 1),), 0.85, device=dev, dtype=torch.float32)
        br_t = torch.full((N_b * (P_b - 1),), 0.38, device=dev, dtype=torch.float32)
        b_cyl = strands_to_cylindrical_gaussians(bs_t, root_radius_m=0.0014, tip_radius_m=0.0007, length_scale=0.65)

    # Midpoints & unit tangents for exact Z-buffered depth + 2D tangent projection
    mids = 0.5 * (active_strands[:, :-1, :] + active_strands[:, 1:, :]).reshape(-1, 3).astype(np.float64)
    segs = (active_strands[:, 1:, :] - active_strands[:, :-1, :]).reshape(-1, 3).astype(np.float64)
    segs /= np.maximum(np.linalg.norm(segs, axis=-1, keepdims=True), 1e-8)

    views_out: list[dict[str, Any]] = []
    for vi, yaw in enumerate(yaws_deg):
        K, R_gt, t_gt, R_obs, t_obs = _make_orbit_camera_jittered(
            hc, float(yaw), W=W, H=H, f_px=f_px,
            jitter_deg=params.cam_jitter_deg, crop_top_frac=params.crop_top_frac, rng=rng,
        )

        # 1. Watertight triangle-rasterized bare head Z-buffer & shaded skin RGB (zero scanline holes!)
        u_h, v_h, z_h = project_points_opencv(hv.astype(np.float64), K, R_gt, t_gt)
        cam_p_h = -(R_gt.T @ t_gt)
        vdir_f = cam_p_h[None, :] - f_cen
        vdir_f /= np.maximum(np.linalg.norm(vdir_f, axis=1, keepdims=True), 1e-8)
        front_f = np.sum(f_nrm * vdir_f, axis=1) > -0.15
        z_f = (z_h[hf[:, 0]] + z_h[hf[:, 1]] + z_h[hf[:, 2]]) / 3.0
        vis_f = np.nonzero(front_f & (z_f > 0.10))[0]
        ord_f = vis_f[np.argsort(-z_f[vis_f])]

        bd_u16 = np.full((H, W), 65535, dtype=np.uint16)
        bare_u8 = np.broadcast_to(np.clip(bg_col * 255.0, 0, 255).astype(np.uint8)[None, None, :], (H, W, 3)).copy()
        ndotl = np.clip(np.sum(f_nrm * key_l_dir[None, :], axis=1), 0.0, 1.0)
        shade_f = 0.50 + 0.45 * ndotl + 0.12 * np.clip(f_nrm[:, 2], 0.0, 1.0)
        for fi in ord_f:
            tri_idx = hf[fi]
            pts = np.stack([u_h[tri_idx], v_h[tri_idx]], axis=1)
            pts_i = np.rint(pts).astype(np.int32)
            # 0.1 mm depth quantization in uint16 (supports 0..6.55 m cleanly)
            d_val = int(np.clip(round(float(z_f[fi]) * 10000.0), 1, 65000))
            cv2.fillConvexPoly(bd_u16, pts_i, d_val)
            col_i = tuple(int(np.clip(round(c * shade_f[fi] * 255.0), 0, 255)) for c in skin_col)
            cv2.fillConvexPoly(bare_u8, pts_i, col_i)

        bare_fg = bd_u16 < 65000
        bd = np.where(bare_fg, bd_u16.astype(np.float32) / 10000.0, 10.0).astype(np.float32)
        bare_rgb = (bare_u8.astype(np.float32) / 255.0)

        # 2. GPU Cylindrical 3DGS shaded RGB (+ optional separate facial hair) + intrinsic pigment + scalp alpha
        with torch.no_grad():
            K_t = torch.as_tensor(K, device=dev, dtype=torch.float32)
            R_t = torch.as_tensor(R_gt, device=dev, dtype=torch.float32)
            t_t = torch.as_tensor(t_gt, device=dev, dtype=torch.float32)
            cam_pos = -(R_t.T @ t_t)
            bg_t = torch.as_tensor(bare_rgb, device=dev, dtype=torch.float32)
            bd_t = torch.as_tensor(bd, device=dev, dtype=torch.float32)
            if has_beard:
                bxy, bdep, bcon, brad, _ = project_cylindrical_gaussians(b_cyl, K_t, R_t, t_t, W, H)
                bsh = compute_gaussian_hair_scattering(b_cyl.means, b_cyl.tangents, bp_t, br_t, cam_pos, rig, output_srgb=True)
                bg_t, _ = rasterize_cylindrical_hair(
                    bxy, bdep, bcon, bsh, bo_t, brad, bg_t, bd_t,
                    head_margin=0.0020, depth_tau=0.0024, use_cuda_kernel=torch.cuda.is_available(),
                )
            xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl, K_t, R_t, t_t, W, H)
            shaded = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, pig_t, rough_t, cam_pos, rig, output_srgb=True)
            rgb_out, alp_out = rasterize_cylindrical_hair(
                xy, depth, conic, shaded, opac_t, rad, bg_t, bd_t,
                head_margin=0.0020, depth_tau=0.0026, use_cuda_kernel=torch.cuda.is_available(),
            )
            # Also render unlit intrinsic pigment buffer (sRGB) for inverse-material ground truth!
            pig_srgb = torch.pow(pig_t.clamp(1e-4, 1.0), 1.0 / 2.2)
            pig_out, _ = rasterize_cylindrical_hair(
                xy, depth, conic, pig_srgb, opac_t, rad, torch.zeros_like(bg_t), bd_t,
                head_margin=0.0020, depth_tau=0.0026, use_cuda_kernel=torch.cuda.is_available(),
            )
            rgb_u8 = np.clip(rgb_out.detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            pig_u8 = np.clip(pig_out.detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
            hair_alpha = alp_out.detach().cpu().numpy().astype(np.float32)

        hair_mask_clean = (hair_alpha > 0.35).astype(np.float32)
        skin_mask_clean = (bare_fg & (hair_mask_clean < 0.5)).astype(np.float32)

        # Optional hard-case noisy mask perturbation (clean GT always preserved separately!)
        if params.mask_noise_px > 0.5:
            kn = max(3, int(round(params.mask_noise_px)) | 1)
            if rng.random() < 0.5:
                hair_mask_obs = cv2.dilate((hair_mask_clean > 0.5).astype(np.uint8), np.ones((kn, kn), np.uint8)).astype(np.float32)
            else:
                hair_mask_obs = cv2.erode((hair_mask_clean > 0.5).astype(np.uint8), np.ones((kn, kn), np.uint8)).astype(np.float32)
        else:
            hair_mask_obs = hair_mask_clean

        # 3. Exact Z-buffered visible hair depth & projected 2D GT fiber tangents
        us_p, vs_p, zs_p = project_points_opencv(mids, K, R_gt, t_gt)
        t_cam = segs @ R_gt.T
        tx, ty = t_cam[:, 0], t_cam[:, 1]
        tn = np.maximum(np.hypot(tx, ty), 1e-6)
        tx /= tn; ty /= tn
        ok_s = (zs_p > 0.05) & (us_p >= 0) & (us_p < W - 1) & (vs_p >= 0) & (vs_p < H - 1)
        ii = np.nonzero(ok_s)[0]
        ui = np.rint(us_p[ii]).astype(np.int32)
        vi_px = np.rint(vs_p[ii]).astype(np.int32)
        zi = zs_p[ii].astype(np.float32)
        vis_s = (bd[vi_px, ui] > 8.5) | (zi <= bd[vi_px, ui] + 0.008)
        ii, ui, vi_px, zi = ii[vis_s], ui[vis_s], vi_px[vis_s], zi[vis_s]
        ord_s = np.argsort(-zi)
        ii, ui, vi_px, zi = ii[ord_s], ui[ord_s], vi_px[ord_s], zi[ord_s]
        hair_depth = np.full((H, W), 10.0, dtype=np.float32)
        tang_2d = np.zeros((H, W, 2), dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                vv_c = np.clip(vi_px + dy, 0, H - 1)
                uu_c = np.clip(ui + dx, 0, W - 1)
                hair_depth[vv_c, uu_c] = zi
                tang_2d[vv_c, uu_c, 0] = tx[ii]
                tang_2d[vv_c, uu_c, 1] = ty[ii]

        # 4. Per-view canonical scalp-UV visibility map (G x G)
        rg_flat = roots_grid.reshape(-1, 3).astype(np.float64)
        ng_flat = norms_grid.reshape(-1, 3).astype(np.float64)
        cam_p_np = -(R_gt.T @ t_gt)
        vdir = cam_p_np[None, :] - rg_flat
        vdir /= np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-8)
        ndotv = np.sum(ng_flat * vdir, axis=1)
        ur, vr, zr = project_points_opencv(rg_flat, K, R_gt, t_gt)
        vis_uv = (
            (zr > 0.05) & (ndotv > 0.12)
            & (ur >= 0) & (ur < W - 1) & (vr >= 0) & (vr < H - 1)
            & occ_flat
        ).reshape(G, G).astype(np.float32)

        views_out.append({
            "name": f"yaw_{int(round(yaw)):03d}",
            "yaw_deg": float(yaw),
            "K": K.astype(np.float32),
            "R_gt": R_gt.astype(np.float32),
            "t_gt": t_gt.astype(np.float32),
            "R_obs": R_obs.astype(np.float32),
            "t_obs": t_obs.astype(np.float32),
            "rgb_u8": rgb_u8,
            "pigment_u8": pig_u8,
            "hair_alpha": hair_alpha,
            "hair_mask_gt": hair_mask_clean,
            "hair_mask_obs": hair_mask_obs,
            "skin_mask": skin_mask_clean,
            "bare_depth_m": bd,
            "hair_depth_m": hair_depth,
            "tangent_xy": tang_2d,
            "visibility_uv": vis_uv,
        })
    return views_out


def build_corpus_split_plan(
    n_train: int = 800,
    n_val_infamily: int = 160,
    n_val_unseen: int = 40,
) -> dict[str, list[dict[str, Any]]]:
    """Build deterministic zero-leakage train + validation groom specifications (never touches sealed range!)."""
    train_specs: list[dict[str, Any]] = []
    for i in range(int(n_train)):
        fam = TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)]
        seed = SEED_RANGES["train"][0] + i
        gid = f"train_{i:04d}_{fam}"
        train_specs.append({"groom_id": gid, "split": "train", "family": fam, "seed": seed, "leave_family_out": False})

    val_specs: list[dict[str, Any]] = []
    for i in range(int(n_val_infamily)):
        fam = TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)]
        seed = SEED_RANGES["val"][0] + i
        gid = f"val_in_{i:04d}_{fam}"
        val_specs.append({"groom_id": gid, "split": "val", "family": fam, "seed": seed, "leave_family_out": False})
    for i in range(int(n_val_unseen)):
        fam = VAL_UNSEEN_FAMILIES[i % len(VAL_UNSEEN_FAMILIES)]
        seed = SEED_RANGES["val"][0] + int(n_val_infamily) + i
        gid = f"val_lfo_{i:04d}_{fam}"
        val_specs.append({"groom_id": gid, "split": "val", "family": fam, "seed": seed, "leave_family_out": True})

    return {"train": train_specs, "val": val_specs}


def build_sealed_split_plan(sealed_protocol_path: Path | str) -> list[dict[str, Any]]:
    """Build the 12-identity sealed test plan locked strictly to `sealed_protocol.json` (Goal 18 ONLY)."""
    proto = json.loads(Path(sealed_protocol_path).read_text(encoding="utf-8"))
    identities: list[str] = proto["reserved_sealed_identities"]
    families: list[str] = proto["reserved_sealed_families"]
    s0 = int(proto["sealed_seed_range"][0])
    # Deterministic mapping of the 12 sealed identities across the 6 reserved sealed families
    fam_map = [
        "sealed_curtain_bangs_long",
        "sealed_dense_curls_shoulder",
        "sealed_dense_curls_shoulder",
        "sealed_coily_afro_volume",
        "sealed_pompadour_swept",
        "sealed_buzz_receding_hairline",
        "sealed_curtain_bangs_long",
        "sealed_asymmetric_undercut",
        "sealed_pompadour_swept",
        "sealed_curtain_bangs_long",
        "sealed_buzz_receding_hairline",
        "sealed_asymmetric_undercut",
    ]
    specs = []
    for idx, gid in enumerate(identities):
        fam = fam_map[idx] if idx < len(fam_map) else families[idx % len(families)]
        specs.append({"groom_id": gid, "split": "sealed", "family": fam, "seed": s0 + idx * 101, "leave_family_out": True})
    return specs


def verify_corpus_no_leakage(train_specs: Sequence[dict[str, Any]], val_specs: Sequence[dict[str, Any]], sealed_specs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Assert strict seed, ID, and unseen-family separation across train, val, and sealed partitions."""
    tr_ids = {s["groom_id"] for s in train_specs}
    va_ids = {s["groom_id"] for s in val_specs}
    se_ids = {s["groom_id"] for s in sealed_specs}
    tr_seeds = {int(s["seed"]) for s in train_specs}
    va_seeds = {int(s["seed"]) for s in val_specs}
    se_seeds = {int(s["seed"]) for s in sealed_specs}
    tr_fams = {s["family"] for s in train_specs}
    va_lfo_fams = {s["family"] for s in val_specs if s.get("leave_family_out")}
    se_fams = {s["family"] for s in sealed_specs}

    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(se_ids) and va_ids.isdisjoint(se_ids)
    assert tr_seeds.isdisjoint(va_seeds) and tr_seeds.isdisjoint(se_seeds) and va_seeds.isdisjoint(se_seeds)
    assert tr_fams.isdisjoint(va_lfo_fams) and tr_fams.isdisjoint(se_fams) and va_lfo_fams.isdisjoint(se_fams)
    return {
        "n_train": len(train_specs),
        "n_val_total": len(val_specs),
        "n_val_lfo": sum(1 for s in val_specs if s.get("leave_family_out")),
        "n_sealed_reserved": len(sealed_specs),
        "zero_id_overlap": True,
        "zero_seed_overlap": True,
        "zero_lfo_and_sealed_family_overlap": True,
    }


def generate_corpus_shards(
    out_dir: Path | str,
    *,
    n_train: int = 800,
    n_val_infamily: int = 160,
    n_val_unseen: int = 40,
    shard_size: int = 100,
    uv_grid_res: int = 32,
    n_pts: int = 24,
    img_size: int = 128,
    yaws_deg: Sequence[float] = (0.0, 45.0, 90.0, 135.0, 180.0, 270.0),
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Generate deterministic clean-room MIT corpus shards on disk (train + val only; sealed remains untouched!)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    plan = build_corpus_split_plan(n_train=n_train, n_val_infamily=n_val_infamily, n_val_unseen=n_val_unseen)
    dev = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))

    manifest_entries: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    all_param_dicts: list[dict[str, Any]] = []
    shard_files: list[dict[str, Any]] = []
    n_v = len(yaws_deg)

    for split_name in ("train", "val"):
        specs = plan[split_name]
        s_dir = out_p / split_name
        s_dir.mkdir(parents=True, exist_ok=True)
        for s_start in range(0, len(specs), int(shard_size)):
            chunk = specs[s_start : s_start + int(shard_size)]
            B = len(chunk)
            occ_arr = np.zeros((B, uv_grid_res, uv_grid_res), dtype=np.float32)
            roots_arr = np.zeros((B, uv_grid_res, uv_grid_res, 3), dtype=np.float32)
            norms_arr = np.zeros((B, uv_grid_res, uv_grid_res, 3), dtype=np.float32)
            strands_arr = np.zeros((B, uv_grid_res * uv_grid_res, n_pts, 3), dtype=np.float32)
            pig_arr = np.zeros((B, uv_grid_res * uv_grid_res, 3), dtype=np.float32)
            rgb_arr = np.zeros((B, n_v, img_size, img_size, 3), dtype=np.uint8)
            pig_v_arr = np.zeros((B, n_v, img_size, img_size, 3), dtype=np.uint8)
            hm_gt_arr = np.zeros((B, n_v, img_size, img_size), dtype=np.uint8)
            hm_obs_arr = np.zeros((B, n_v, img_size, img_size), dtype=np.uint8)
            sm_arr = np.zeros((B, n_v, img_size, img_size), dtype=np.uint8)
            hd_arr = np.zeros((B, n_v, img_size, img_size), dtype=np.float16)
            bd_arr = np.zeros((B, n_v, img_size, img_size), dtype=np.float16)
            tan_arr = np.zeros((B, n_v, img_size, img_size, 2), dtype=np.float16)
            vis_arr = np.zeros((B, n_v, uv_grid_res, uv_grid_res), dtype=np.uint8)
            K_arr = np.zeros((B, n_v, 3, 3), dtype=np.float32)
            R_gt_arr = np.zeros((B, n_v, 3, 3), dtype=np.float32)
            t_gt_arr = np.zeros((B, n_v, 3), dtype=np.float32)
            R_obs_arr = np.zeros((B, n_v, 3, 3), dtype=np.float32)
            t_obs_arr = np.zeros((B, n_v, 3), dtype=np.float32)
            meta_chunk: list[dict[str, Any]] = []

            for bi, sp in enumerate(chunk):
                p_obj = sample_groom_params(sp["split"], sp["family"], sp["seed"], sp["groom_id"])
                gr = generate_procedural_groom(p_obj, uv_grid_res=uv_grid_res, n_pts=n_pts)
                vws = render_procedural_groom_views(gr, yaws_deg=yaws_deg, img_size=img_size, device=dev)

                occ_arr[bi] = gr["occ_uv"]
                roots_arr[bi] = gr["roots_uv_grid"]
                norms_arr[bi] = gr["normals_uv_grid"]
                strands_arr[bi] = gr["strands_world"]
                pig_arr[bi] = gr["strand_pigment"]
                for vi, vw in enumerate(vws):
                    rgb_arr[bi, vi] = vw["rgb_u8"]
                    pig_v_arr[bi, vi] = vw["pigment_u8"]
                    hm_gt_arr[bi, vi] = np.clip(vw["hair_mask_gt"] * 255.0, 0, 255).astype(np.uint8)
                    hm_obs_arr[bi, vi] = np.clip(vw["hair_mask_obs"] * 255.0, 0, 255).astype(np.uint8)
                    sm_arr[bi, vi] = np.clip(vw["skin_mask"] * 255.0, 0, 255).astype(np.uint8)
                    hd_arr[bi, vi] = vw["hair_depth_m"].astype(np.float16)
                    bd_arr[bi, vi] = vw["bare_depth_m"].astype(np.float16)
                    tan_arr[bi, vi] = vw["tangent_xy"].astype(np.float16)
                    vis_arr[bi, vi] = np.clip(vw["visibility_uv"] * 255.0, 0, 255).astype(np.uint8)
                    K_arr[bi, vi] = vw["K"]
                    R_gt_arr[bi, vi] = vw["R_gt"]
                    t_gt_arr[bi, vi] = vw["t_gt"]
                    R_obs_arr[bi, vi] = vw["R_obs"]
                    t_obs_arr[bi, vi] = vw["t_obs"]

                pd = asdict(p_obj)
                pd["leave_family_out"] = bool(sp["leave_family_out"])
                pd["active_follicles"] = int((gr["occ_uv"] > 0.5).sum())
                pd["beard_strands"] = int(len(gr["beard_strands"]))
                meta_chunk.append(pd)
                manifest_entries[split_name].append(pd)
                all_param_dicts.append(pd)

            shard_idx = s_start // int(shard_size)
            shard_path = s_dir / f"{split_name}_shard_{shard_idx:03d}.npz"
            np.savez_compressed(
                shard_path,
                occ_uv=occ_arr,
                roots_uv_grid=roots_arr,
                normals_uv_grid=norms_arr,
                strands_world=strands_arr,
                strand_pigment=pig_arr,
                rgb_u8=rgb_arr,
                pigment_u8=pig_v_arr,
                hair_mask_gt_u8=hm_gt_arr,
                hair_mask_obs_u8=hm_obs_arr,
                skin_mask_u8=sm_arr,
                hair_depth_f16=hd_arr,
                bare_depth_f16=bd_arr,
                tangent_xy_f16=tan_arr,
                visibility_uv_u8=vis_arr,
                K=K_arr,
                R_gt=R_gt_arr,
                t_gt=t_gt_arr,
                R_obs=R_obs_arr,
                t_obs=t_obs_arr,
                meta_json=np.array([json.dumps(meta_chunk)]),
            )
            sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()
            shard_files.append({
                "split": split_name,
                "path": str(shard_path.relative_to(out_p)).replace("\\", "/"),
                "count": B,
                "size_mb": round(shard_path.stat().st_size / (1024.0 * 1024.0), 2),
                "sha256": sha,
            })
            print(f"  [Corpus {split_name}] wrote {shard_path.name} ({B} grooms, {shard_files[-1]['size_mb']} MB)", flush=True)

    return {
        "schema_version": CORPUS_SCHEMA_VERSION,
        "license_spdx": SPDX_LICENSE,
        "provenance": "100% clean-room MIT procedural geometry & physics generator; zero external assets or real people's images.",
        "uv_grid_res": int(uv_grid_res),
        "n_pts": int(n_pts),
        "img_size": int(img_size),
        "yaws_deg": [float(y) for y in yaws_deg],
        "shards": shard_files,
        "counts": {"train": len(manifest_entries["train"]), "val": len(manifest_entries["val"])},
        "entries": manifest_entries,
    }


__all__ = [
    "SPDX_LICENSE",
    "CORPUS_SCHEMA_VERSION",
    "TRAIN_FAMILIES",
    "VAL_UNSEEN_FAMILIES",
    "SEALED_FAMILIES",
    "SEED_RANGES",
    "ProceduralGroomParams",
    "melanin_to_linear_rgb",
    "sample_groom_params",
    "build_parametric_head_mesh",
    "generate_procedural_groom",
    "render_procedural_groom_views",
    "build_corpus_split_plan",
    "build_sealed_split_plan",
    "verify_corpus_no_leakage",
    "generate_corpus_shards",
]

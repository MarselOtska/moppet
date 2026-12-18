"""Dynamic 3-region expression wrinkle maps and live ARKit-52 wrinkle driver.

Clean-room Subsystem 6c implementation:
- Deterministically synthesizes 3 CC0 tangent-space expression wrinkle normal maps
  (`wrinkle_set1_brow_furrow`, `wrinkle_set2_forehead_raise`, `wrinkle_set3_smile_nasolabial`)
  plus a 3-channel RGB anatomical UV region mask (`R=glabella/crowfeet`, `G=forehead`,
  `B=nasolabial/cheek/lip`).
- Maps live ARKit-52 blendshape weights into normalized 3-region intensities and composites
  tangent-space RNM normals + subtle roughness modulation via `moppet.anim.rust_ops.blend_wrinkle_maps`.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from moppet.anim.rust_ops import blend_wrinkle_maps

WRINKLE_SET_NAMES: tuple[str, str, str] = (
    "wrinkle_set1_brow_furrow",
    "wrinkle_set2_forehead_raise",
    "wrinkle_set3_smile_nasolabial",
)

# Clean anatomical ARKit-52 -> 3 wrinkle region driver rules:
#   index 0 (R): brow furrow / glabella / eye squint / nose sneer
#   index 1 (G): forehead raise / brow inner+outer up / wide eyes
#   index 2 (B): smile / nasolabial fold / cheek squint / lip pucker/funnel
ARKIT_TO_WRINKLE_RULES: dict[str, dict[str, float]] = {
    "wrinkle_set1_brow_furrow": {
        "browDownLeft": 0.90,
        "browDownRight": 0.90,
        "eyeSquintLeft": 0.70,
        "eyeSquintRight": 0.70,
        "noseSneerLeft": 0.55,
        "noseSneerRight": 0.55,
    },
    "wrinkle_set2_forehead_raise": {
        "browInnerUp": 1.00,
        "browOuterUpLeft": 0.85,
        "browOuterUpRight": 0.85,
        "eyeWideLeft": 0.35,
        "eyeWideRight": 0.35,
    },
    "wrinkle_set3_smile_nasolabial": {
        "mouthSmileLeft": 0.95,
        "mouthSmileRight": 0.95,
        "cheekSquintLeft": 0.80,
        "cheekSquintRight": 0.80,
        "mouthPucker": 0.65,
        "mouthFunnel": 0.55,
        "mouthDimpleLeft": 0.45,
        "mouthDimpleRight": 0.45,
        "mouthPressLeft": 0.40,
        "mouthPressRight": 0.40,
    },
}

DEFAULT_WRINKLE_RGH_DELTAS: tuple[float, float, float] = (-0.03, -0.02, -0.035)


def _height_to_tangent_normal(height: np.ndarray, strength: float = 2.5) -> np.ndarray:
    """Convert a 2D height field `(H, W)` into a unit tangent-space normal map `(H, W, 3)` (+Z up)."""
    h = np.asarray(height, dtype=np.float32)
    gy, gx = np.gradient(h)
    nx = -gx * float(strength)
    ny = -gy * float(strength)
    nz = np.ones_like(nx, dtype=np.float32)
    n = np.stack([nx, ny, nz], axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    return n.astype(np.float32)


def _smooth_gaussian_blob(
    u: np.ndarray,
    v: np.ndarray,
    cu: float,
    cv: float,
    su: float,
    sv: float,
) -> np.ndarray:
    return np.exp(-0.5 * (((u - cu) / su) ** 2 + ((v - cv) / sv) ** 2)).astype(np.float32)


def synthesize_procedural_wrinkle_maps(
    size: int = 256,
    *,
    normal_strength: float = 2.8,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Deterministically synthesize 3 CC0 expression wrinkle normal maps + 3-channel RGB region mask.

    UV layout convention (canonical front-facing face UV island centered at `u=0.5`, `v=0.0` top -> `1.0` bottom):
      - `R` (`wrinkle_set1_brow_furrow`): glabella vertical "11" furrows + crow's feet + nasal bridge lines.
      - `G` (`wrinkle_set2_forehead_raise`): curved horizontal frontalis forehead furrows.
      - `B` (`wrinkle_set3_smile_nasolabial`): curved diagonal nasolabial folds + cheek squint + perioral lines.

    Returns:
        `(wrinkle_sets_dict, region_mask_rgb)` where each normal map has shape `(size, size, 3)`
        float32 unit tangent normals in `[-1, 1]` and `region_mask_rgb` has shape `(size, size, 3)` in `[0, 1]`.
    """
    n = max(16, int(size))
    xs = np.linspace(0.0, 1.0, n, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, n, dtype=np.float32)
    u, v = np.meshgrid(xs, ys)  # u: left->right [0,1], v: top->bottom [0,1]

    # --- Region Masks (R, G, B) ---
    # R: glabella center + left/right crow's feet + upper nose bunny lines
    mask_glabella = _smooth_gaussian_blob(u, v, 0.50, 0.34, 0.08, 0.06)
    mask_crow_l = _smooth_gaussian_blob(u, v, 0.72, 0.42, 0.08, 0.07)
    mask_crow_r = _smooth_gaussian_blob(u, v, 0.28, 0.42, 0.08, 0.07)
    mask_bunny = _smooth_gaussian_blob(u, v, 0.50, 0.45, 0.06, 0.05)
    mask_r = np.clip(np.maximum.reduce([mask_glabella, mask_crow_l, mask_crow_r, mask_bunny]), 0.0, 1.0)

    # G: broad forehead band above brows
    mask_g = _smooth_gaussian_blob(u, v, 0.50, 0.22, 0.24, 0.08)

    # B: nasolabial folds + upper cheeks + lip ring
    mask_naso_l = _smooth_gaussian_blob(u, v, 0.61, 0.62, 0.08, 0.11)
    mask_naso_r = _smooth_gaussian_blob(u, v, 0.39, 0.62, 0.08, 0.11)
    mask_lips = _smooth_gaussian_blob(u, v, 0.50, 0.72, 0.12, 0.06)
    mask_b = np.clip(np.maximum.reduce([mask_naso_l, mask_naso_r, mask_lips]), 0.0, 1.0)

    region_mask = np.stack([mask_r, mask_g, mask_b], axis=-1).astype(np.float32)

    # --- Height fields -> tangent-space normal maps ---
    # Set 1: vertical glabella "11" creases + radiating outer-eye crow's feet + oblique bunny creases
    h_glab = (
        -np.exp(-0.5 * ((u - 0.475) / 0.011) ** 2)
        - np.exp(-0.5 * ((u - 0.525) / 0.011) ** 2)
        - 0.45 * np.exp(-0.5 * ((u - 0.50) / 0.009) ** 2)
    ) * mask_glabella
    ang_l = np.arctan2(v - 0.42, u - 0.65)
    ang_r = np.arctan2(v - 0.42, 0.35 - u)
    h_crow = (
        -0.75 * (0.5 + 0.5 * np.cos(14.0 * ang_l)) * mask_crow_l
        - 0.75 * (0.5 + 0.5 * np.cos(14.0 * ang_r)) * mask_crow_r
    )
    h_bunny = -0.5 * np.sin(2.0 * np.pi * (v * 18.0 + np.abs(u - 0.5) * 6.0)) * mask_bunny
    h1 = (h_glab + h_crow + h_bunny).astype(np.float32)

    # Set 2: arched horizontal frontalis forehead furrows
    arch = 0.025 * np.cos(np.pi * (u - 0.5) * 4.0)
    h2 = (-0.85 * np.sin(2.0 * np.pi * (v + arch) * 16.0) * mask_g).astype(np.float32)

    # Set 3: curved nasolabial fold arcs + radial perioral creases
    # Left fold runs from (0.56, 0.54) to (0.64, 0.72), right fold mirrored
    d_naso_l = (u - (0.56 + 0.42 * (v - 0.54))) - 0.14 * ((v - 0.62) ** 2)
    d_naso_r = ((0.44 - 0.42 * (v - 0.54)) - u) - 0.14 * ((v - 0.62) ** 2)
    h_naso = (
        -np.exp(-0.5 * (d_naso_l / 0.016) ** 2) * mask_naso_l
        - np.exp(-0.5 * (d_naso_r / 0.016) ** 2) * mask_naso_r
    )
    ang_lip = np.arctan2((v - 0.72) * 1.8, u - 0.50)
    h_lip = -0.45 * (0.5 + 0.5 * np.cos(24.0 * ang_lip)) * mask_lips
    h3 = (h_naso + h_lip).astype(np.float32)

    wrinkle_sets = {
        "wrinkle_set1_brow_furrow": _height_to_tangent_normal(h1, strength=normal_strength),
        "wrinkle_set2_forehead_raise": _height_to_tangent_normal(h2, strength=normal_strength),
        "wrinkle_set3_smile_nasolabial": _height_to_tangent_normal(h3, strength=normal_strength),
    }
    return wrinkle_sets, region_mask


def compute_wrinkle_region_weights(
    arkit_weights: Mapping[str, float],
    strength: float = 1.0,
) -> tuple[float, float, float]:
    """Map live ARKit-52 blendshape weights to 3 normalized wrinkle region intensities `[w1, w2, w3]`.

    Uses smooth probabilistic-union aggregation across each region's driving blendshapes so
    activating a single strong expression (e.g. `mouthSmileLeft=1, mouthSmileRight=1` or
    `browDownLeft=1, browDownRight=1`) drives the corresponding region close to `1.0` without
    leaking into unrelated facial regions.
    """
    st = max(float(strength), 0.0)
    if st <= 0.0:
        return (0.0, 0.0, 0.0)

    # Normalize lookup keys (case-insensitive) for robustness
    lower_map = {str(k).lower(): float(v) for k, v in arkit_weights.items() if np.isfinite(float(v))}

    out: list[float] = []
    for set_name in WRINKLE_SET_NAMES:
        rules = ARKIT_TO_WRINKLE_RULES[set_name]
        # Probabilistic union `1 - prod(1 - clip(w * gain, 0, 1))` yields clean [0, 1] saturation
        comp = 1.0
        for bs_name, gain in rules.items():
            val = lower_map.get(bs_name.lower(), 0.0)
            if val <= 0.0:
                continue
            c = min(max(val * gain, 0.0), 1.0)
            comp *= 1.0 - c
        w_reg = min(max((1.0 - comp) * st, 0.0), 1.5)
        out.append(float(w_reg))
    return (out[0], out[1], out[2])


def evaluate_dynamic_wrinkles(
    base_normal: np.ndarray,
    base_roughness: np.ndarray,
    wrinkle_sets: Mapping[str, np.ndarray] | Sequence[np.ndarray],
    region_mask: np.ndarray,
    arkit_weights: Mapping[str, float],
    *,
    strength: float = 1.0,
    rgh_delta_3: Sequence[float] = DEFAULT_WRINKLE_RGH_DELTAS,
    force_numpy: bool = False,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Evaluate dynamic expression wrinkles on `(base_normal, base_roughness)` for live ARKit weights.

    Args:
        base_normal: `(H, W, 3)` float32 neutral tangent-space normal map in `[-1, 1]`.
        base_roughness: `(H, W)` float32 neutral roughness map in `[0, 1]`.
        wrinkle_sets: Dict keyed by `WRINKLE_SET_NAMES` or 3-sequence `(set1, set2, set3)`.
        region_mask: `(H, W, 3)` float32 RGB anatomical region mask in `[0, 1]`.
        arkit_weights: Live ARKit-52 blendshape dict `{name: weight}`.
        strength: Global wrinkle intensity scale.
        rgh_delta_3: Subtle roughness delta per wrinkle region.
        force_numpy: Bypass Rust kernel when True.

    Returns:
        `(out_normal, out_roughness, region_weights_3)`
    """
    if isinstance(wrinkle_sets, Mapping):
        w1 = wrinkle_sets[WRINKLE_SET_NAMES[0]]
        w2 = wrinkle_sets[WRINKLE_SET_NAMES[1]]
        w3 = wrinkle_sets[WRINKLE_SET_NAMES[2]]
    else:
        if len(wrinkle_sets) != 3:
            raise ValueError(f"wrinkle_sets sequence must have length 3, got {len(wrinkle_sets)}")
        w1, w2, w3 = wrinkle_sets[0], wrinkle_sets[1], wrinkle_sets[2]

    weights_3 = compute_wrinkle_region_weights(arkit_weights, strength=strength)
    out_n, out_r = blend_wrinkle_maps(
        base_normal,
        base_roughness,
        w1,
        w2,
        w3,
        region_mask,
        weights_3,
        rgh_delta_3=rgh_delta_3,
        force_numpy=force_numpy,
    )
    return out_n, out_r, weights_3


def synthesize_wrinkle_displacement_maps(size: int = 256) -> dict[str, np.ndarray]:
    """Synthesize 16-bit uint16 displacement maps (`32768 = neutral`) for the 3 wrinkle regions."""
    wrinkle_sets, region_mask = synthesize_procedural_wrinkle_maps(size=size, normal_strength=2.4)
    out: dict[str, np.ndarray] = {}
    for ch, name in enumerate(WRINKLE_SET_NAMES):
        nrm = wrinkle_sets[name]
        # Integrate tangent-space normal divergence into a smooth localized height/displacement map
        div = -(
            0.5 * (np.roll(nrm[..., 0], -1, axis=1) - np.roll(nrm[..., 0], 1, axis=1))
            + 0.5 * (np.roll(nrm[..., 1], -1, axis=0) - np.roll(nrm[..., 1], 1, axis=0))
        )
        disp = np.clip(0.5 + 0.35 * div * region_mask[..., ch], 0.0, 1.0)
        out[name] = np.round(disp * 65535.0).astype(np.uint16)
    return out


def evaluate_wrinkle_blood_flow(
    albedo_srgb: np.ndarray,
    region_mask: np.ndarray,
    region_weights_3: Sequence[float],
    *,
    flush_tint: tuple[float, float, float] = (0.94, 0.36, 0.32),
    strength: float = 0.14,
) -> np.ndarray:
    """Apply subtle physiological capillary compression flush tint driven by live wrinkle region weights."""
    alb = np.clip(np.asarray(albedo_srgb, dtype=np.float32), 0.0, 1.0)
    rm = np.clip(np.asarray(region_mask, dtype=np.float32), 0.0, 1.0)
    w = np.asarray(region_weights_3, dtype=np.float32).ravel()[:3]
    act = np.clip(rm[..., 0] * w[0] + rm[..., 1] * w[1] + rm[..., 2] * w[2], 0.0, 1.0)
    tint = np.asarray(flush_tint, dtype=np.float32)[None, None, :]
    mix_a = (act * float(np.clip(strength, 0.0, 0.6)))[..., None]
    return np.clip(alb * (1.0 - mix_a + mix_a * tint), 0.0, 1.0).astype(np.float32)

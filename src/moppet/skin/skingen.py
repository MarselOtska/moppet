"""Composable non-destructive SkinGen layer stack, OKLab Head->Body harmonization,
chromatic RGB SSS falloff, and 10-zone cavity + roughness synthesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import cv2
import numpy as np

from moppet.skin.rust_ops import (
    linear_to_srgb_np,
    oklab_harmonize,
    oklab_to_srgb_np,
    rnm_blend_fast,
    srgb_to_linear_np,
    srgb_to_oklab_np,
)
from moppet.skin.uv_inpaint import build_zone_masks_dict

SkinLayerKind = Literal[
    "base_harmonize",
    "freckles",
    "blush",
    "capillary_redness",
    "eyeshadow",
    "eyeliner",
    "lip_tint",
    "brow_tint",
    "nails",
    "scar",
    "tattoo",
    "alien_tint",
    "acne",
    "body_hair",
    "liquid_sweat",
    "scales",
]

SkinBlendMode = Literal["normal", "multiply", "overlay", "soft_light", "tint"]


def parse_srgb_color(color: tuple[float, float, float] | Sequence[float] | str) -> tuple[float, float, float]:
    """Parse an sRGB color from a `#RRGGBB` hex string or 3-element float sequence in `[0, 1]`."""
    if isinstance(color, str):
        s = color.strip().lstrip("#")
        if len(s) == 6:
            return (
                int(s[0:2], 16) / 255.0,
                int(s[2:4], 16) / 255.0,
                int(s[4:6], 16) / 255.0,
            )
        raise ValueError(f"Unsupported hex color: {color!r}")
    if len(color) != 3:
        raise ValueError(f"Expected 3-channel sRGB color, got {color!r}")
    vals = [float(c) for c in color]
    if max(vals) > 1.5:
        vals = [c / 255.0 for c in vals]
    return (
        float(np.clip(vals[0], 0.0, 1.0)),
        float(np.clip(vals[1], 0.0, 1.0)),
        float(np.clip(vals[2], 0.0, 1.0)),
    )


@dataclass
class SkinLayer:
    """Single non-destructive SkinGen UV texture layer."""

    name: str
    kind: SkinLayerKind
    color_srgb: tuple[float, float, float] | str = (0.5, 0.5, 0.5)
    opacity: float = 0.5
    blend_mode: SkinBlendMode = "normal"
    roughness_delta: float = 0.0
    normal_strength: float = 0.0
    region_mask: np.ndarray | None = None
    uv_bbox: tuple[float, float, float, float] | None = None  # (u_min, v_min, u_max, v_max)
    zone_name: str | None = None
    seed: int = 42

    @classmethod
    def from_any(cls, item: SkinLayer | dict[str, Any]) -> SkinLayer:
        if isinstance(item, cls):
            return item
        if hasattr(item, "model_dump"):
            item = item.model_dump()
        d = dict(item)
        return cls(
            name=str(d.get("name", d.get("kind", "layer"))),
            kind=d.get("kind", "blush"),
            color_srgb=d.get("color_srgb", (0.5, 0.5, 0.5)),
            opacity=float(d.get("opacity", 0.5)),
            blend_mode=d.get("blend_mode", "normal"),
            roughness_delta=float(d.get("roughness_delta", 0.0)),
            normal_strength=float(d.get("normal_strength", 0.0)),
            region_mask=d.get("region_mask"),
            uv_bbox=tuple(d["uv_bbox"]) if d.get("uv_bbox") is not None else None,
            zone_name=d.get("zone_name"),
            seed=int(d.get("seed", 42)),
        )


def _srgb_to_cie_lab_f32(rgb: np.ndarray) -> np.ndarray:
    """Exact D65 sRGB `[..., 3]` -> CIE L*a*b* float32 (no 8-bit quantization)."""
    lin = srgb_to_linear_np(rgb).astype(np.float64)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def _f(t: np.ndarray) -> np.ndarray:
        t_pos = np.maximum(t, 0.0)
        return np.where(t_pos > eps, np.cbrt(t_pos), (kappa * t_pos + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    big_l = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([big_l, a_star, b_star], axis=-1).astype(np.float32)


def _cie76_delta_e(mean_rgb_a: np.ndarray, mean_rgb_b: np.ndarray) -> float:
    lab_a = _srgb_to_cie_lab_f32(mean_rgb_a.reshape(1, 3))[0]
    lab_b = _srgb_to_cie_lab_f32(mean_rgb_b.reshape(1, 3))[0]
    return float(np.linalg.norm(lab_a - lab_b))


def _bbox_soft_mask(h: int, w: int, uv_bbox: tuple[float, float, float, float], feather: float = 0.12) -> np.ndarray:
    u0, v0, u1, v1 = [float(x) for x in uv_bbox]
    cu = 0.5 * (u0 + u1)
    cv = 0.5 * (v0 + v1)
    ru = max(0.5 * abs(u1 - u0), 1e-4)
    rv = max(0.5 * abs(v1 - v0), 1e-4)
    uu = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    vv = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
    du = np.abs(uu - cu) / ru
    dv = np.abs(vv - cv) / rv
    d = np.maximum(du, dv)
    t = np.clip((1.0 - d) / max(feather, 1e-3), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _procedural_freckles_mask(h: int, w: int, base_region: np.ndarray, seed: int) -> np.ndarray:
    """Synthesize deterministic scattered natural freckles restricted to `base_region`."""
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(base_region > 0.25)
    if len(ys) == 0:
        return np.zeros((h, w), dtype=np.float32)
    out = np.zeros((h, w), dtype=np.float32)
    n_dots = int(np.clip(len(ys) / 140.0, 18, 420))
    chosen = rng.integers(0, len(ys), size=n_dots)
    r_base = max(1.0, min(h, w) / 220.0)
    for idx in chosen:
        cy, cx = int(ys[idx]), int(xs[idx])
        rad = max(1, int(round(rng.uniform(0.7, 1.8) * r_base)))
        amp = float(rng.uniform(0.45, 1.0))
        y0, y1 = max(0, cy - rad - 1), min(h, cy + rad + 2)
        x0, x1 = max(0, cx - rad - 1), min(w, cx + rad + 2)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dist2 = ((yy - cy) ** 2 + (xx - cx) ** 2) / max(float(rad * rad), 0.5)
        dot = amp * np.exp(-1.8 * dist2)
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], dot)
    return np.clip(out * base_region, 0.0, 1.0).astype(np.float32)


def _resolve_layer_mask(
    layer: SkinLayer,
    h: int,
    w: int,
    zone_masks: dict[str, np.ndarray],
) -> np.ndarray:
    if layer.region_mask is not None:
        m = np.asarray(layer.region_mask, dtype=np.float32)
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        base_m = np.clip(m, 0.0, 1.0)
    elif layer.uv_bbox is not None:
        base_m = _bbox_soft_mask(h, w, layer.uv_bbox)
    elif layer.zone_name is not None and layer.zone_name in zone_masks:
        base_m = zone_masks[layer.zone_name]
    else:
        kind_defaults: dict[str, str | None] = {
            "base_harmonize": None,
            "alien_tint": None,
            "tattoo": None,
            "freckles": "cheek",
            "blush": "cheek",
            "capillary_redness": "nose",
            "eyeshadow": "upper_lid",
            "eyeliner": "upper_lid",
            "lip_tint": "mouth",
            "brow_tint": "forehead",
            "nails": "nails",
            "scar": "cheek",
            "acne": "cheek",
            "body_hair": "forehead",
            "liquid_sweat": "forehead",
            "scales": "cheek",
        }
        z = kind_defaults.get(layer.kind)
        if z is None:
            base_m = np.ones((h, w), dtype=np.float32)
        elif layer.kind == "freckles":
            base_m = np.clip(np.maximum(zone_masks["cheek"], zone_masks["nose"] * 0.85), 0.0, 1.0)
        elif layer.kind == "capillary_redness":
            # Physiological capillary warmth across nose tip, cheeks, and ears
            ear_m = zone_masks.get("ear", zone_masks.get("ears", np.zeros((h, w), dtype=np.float32)))
            base_m = np.clip(
                np.maximum(
                    np.maximum(zone_masks.get("nose", np.zeros((h, w), dtype=np.float32)), zone_masks.get("cheek", np.zeros((h, w), dtype=np.float32)) * 0.72),
                    ear_m * 0.80,
                ),
                0.0,
                1.0,
            )
        elif layer.kind == "liquid_sweat":
            base_m = np.clip(np.maximum(zone_masks["forehead"], zone_masks["nose"] * 0.75), 0.0, 1.0)
        else:
            base_m = zone_masks.get(z, np.ones((h, w), dtype=np.float32))

    if layer.kind == "freckles" and layer.region_mask is None:
        return _procedural_freckles_mask(h, w, base_m, layer.seed)
    if layer.kind == "acne" and layer.region_mask is None:
        return _procedural_freckles_mask(h, w, base_m, layer.seed + 7919) * 0.85
    if layer.kind == "scales" and layer.region_mask is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        freq = max(12.0, min(h, w) / 14.0)
        cell = 0.5 + 0.5 * np.cos(xx / freq * 2.0 * np.pi) * np.cos((yy + 0.5 * freq * ((xx // freq) % 2)) / freq * 2.0 * np.pi)
        return np.clip(base_m * np.power(np.clip(cell, 0.0, 1.0), 1.6), 0.0, 1.0).astype(np.float32)
    return base_m.astype(np.float32)


def _blend_color(
    base_srgb: np.ndarray,
    layer_rgb: tuple[float, float, float],
    alpha: np.ndarray,
    blend_mode: SkinBlendMode,
) -> np.ndarray:
    col = np.array(layer_rgb, dtype=np.float32)[None, None, :]
    a = alpha[..., None]

    if blend_mode == "normal":
        b_lin = srgb_to_linear_np(base_srgb)
        c_lin = srgb_to_linear_np(col)
        out_lin = b_lin * (1.0 - a) + c_lin * a
        return linear_to_srgb_np(out_lin)

    if blend_mode == "multiply":
        b_lin = srgb_to_linear_np(base_srgb)
        c_lin = srgb_to_linear_np(col)
        out_lin = b_lin * (1.0 - a) + (b_lin * c_lin) * a
        return linear_to_srgb_np(out_lin)

    if blend_mode == "overlay":
        ov = np.where(base_srgb < 0.5, 2.0 * base_srgb * col, 1.0 - 2.0 * (1.0 - base_srgb) * (1.0 - col))
        return np.clip(base_srgb * (1.0 - a) + ov * a, 0.0, 1.0).astype(np.float32)

    if blend_mode == "soft_light":
        # W3C Compositing soft-light formula
        d = np.where(
            base_srgb <= 0.25,
            ((16.0 * base_srgb - 12.0) * base_srgb + 4.0) * base_srgb,
            np.sqrt(np.maximum(base_srgb, 0.0)),
        )
        sl = np.where(
            col <= 0.5,
            base_srgb - (1.0 - 2.0 * col) * base_srgb * (1.0 - base_srgb),
            base_srgb + (2.0 * col - 1.0) * (d - base_srgb),
        )
        return np.clip(base_srgb * (1.0 - a) + sl * a, 0.0, 1.0).astype(np.float32)

    if blend_mode == "tint":
        # Hue/chroma OKLab tinting preserving underlying tonal shading & pore contrast
        base_lab = srgb_to_oklab_np(base_srgb)
        tgt_lab = srgb_to_oklab_np(col)[0, 0]
        # Gently steer L halfway while transferring chromaticity (a, b) completely
        l_new = base_lab[..., 0] + (tgt_lab[0] - base_lab[..., 0]) * (0.35 * alpha)
        a_new = base_lab[..., 1] + (tgt_lab[1] - base_lab[..., 1]) * alpha
        b_new = base_lab[..., 2] + (tgt_lab[2] - base_lab[..., 2]) * alpha
        return oklab_to_srgb_np(np.stack([l_new, a_new, b_new], axis=-1))

    raise ValueError(f"Unsupported blend_mode: {blend_mode!r}")


def apply_skingen_stack(
    albedo_srgb: np.ndarray,
    roughness: np.ndarray,
    normal_ts: np.ndarray,
    layers: Sequence[SkinLayer | dict[str, Any]],
    *,
    zone_masks: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-destructively composite an ordered SkinGen layer stack onto albedo, roughness, and normal maps."""
    out_alb = np.clip(np.asarray(albedo_srgb, dtype=np.float32), 0.0, 1.0).copy()
    out_rgh = np.clip(np.asarray(roughness, dtype=np.float32), 0.0, 1.0).copy()
    out_nrm = np.asarray(normal_ts, dtype=np.float32).copy()

    if out_alb.ndim != 3 or out_alb.shape[2] != 3:
        raise ValueError(f"albedo_srgb must be (H, W, 3), got {out_alb.shape}")
    h, w, _ = out_alb.shape
    if out_rgh.shape != (h, w):
        raise ValueError(f"roughness shape {out_rgh.shape} != {(h, w)}")
    if out_nrm.shape != (h, w, 3):
        raise ValueError(f"normal_ts shape {out_nrm.shape} != {(h, w, 3)}")

    if not layers:
        return out_alb, out_rgh, out_nrm

    z_masks = dict(zone_masks) if zone_masks is not None else build_zone_masks_dict((h, w))
    # Resize any supplied zone masks that do not match (h, w)
    for k, m in list(z_masks.items()):
        arr = np.asarray(m, dtype=np.float32)
        if arr.shape != (h, w):
            arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
        z_masks[k] = np.clip(arr, 0.0, 1.0)

    for raw_layer in layers:
        layer = SkinLayer.from_any(raw_layer)
        op = float(np.clip(layer.opacity, 0.0, 1.0))
        if op <= 1e-5 and abs(layer.roughness_delta) <= 1e-5 and abs(layer.normal_strength) <= 1e-5:
            continue

        mask = _resolve_layer_mask(layer, h, w, z_masks)
        eff_alpha = np.clip(mask * op, 0.0, 1.0)
        if not np.any(eff_alpha > 1e-5):
            continue

        col_rgb = parse_srgb_color(layer.color_srgb)
        if op > 1e-5:
            out_alb = _blend_color(out_alb, col_rgb, eff_alpha, layer.blend_mode)

        if abs(layer.roughness_delta) > 1e-5:
            # Clear moisture/sweat layers have low pigment opacity but strong specular wetness across their mask
            rgh_w = np.clip(mask * max(op, 0.65), 0.0, 1.0) if layer.kind == "liquid_sweat" else eff_alpha
            out_rgh = np.clip(out_rgh + float(layer.roughness_delta) * rgh_w, 0.04, 0.98).astype(np.float32)

        if abs(layer.normal_strength) > 1e-5:
            # Derive subtle tangent-space height normal from spatial mask gradient and RNM-blend it
            gx = 0.5 * (np.roll(mask, -1, axis=1) - np.roll(mask, 1, axis=1))
            gy = 0.5 * (np.roll(mask, -1, axis=0) - np.roll(mask, 1, axis=0))
            sign = 1.0 if layer.normal_strength >= 0.0 else -1.0
            gain = min(abs(float(layer.normal_strength)), 2.0) * 1.6
            nx = -gx * gain * sign
            ny = gy * gain * sign
            nz = np.ones_like(nx)
            det_n = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
            det_n /= np.maximum(np.linalg.norm(det_n, axis=-1, keepdims=True), 1e-6)
            w_n = np.clip(eff_alpha * min(abs(float(layer.normal_strength)), 1.0), 0.0, 1.0)
            out_nrm = rnm_blend_fast(out_nrm, det_n, w_n)

    return out_alb, out_rgh, out_nrm


def harmonize_head_to_body_oklab(
    head_rgb: np.ndarray,
    head_skin_mask: np.ndarray | None,
    body_rgb: np.ndarray,
    body_skin_mask: np.ndarray | None,
    *,
    strength: float = 0.92,
    preserve_grain: float = 0.45,
    force_numpy: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Harmonize body/limb skin texture to match head skin OKLab statistics seamlessly.

    Handles both natural human skin tones and fantasy/alien palettes (such as `#7B82A3`),
    achieving perceptual seam `DeltaE < 2.0` while preserving body pore/luminance grain.

    Returns `(harmonized_body_rgb, seam_delta_e_before, seam_delta_e_after)`.
    """
    head = np.clip(np.asarray(head_rgb, dtype=np.float32), 0.0, 1.0)
    body = np.clip(np.asarray(body_rgb, dtype=np.float32), 0.0, 1.0)

    if head_skin_mask is not None and np.any(np.asarray(head_skin_mask) > 0.5):
        h_sel = np.asarray(head_skin_mask, dtype=np.float32) > 0.5
    else:
        h_sel = np.ones(head.shape[:2], dtype=bool)

    if body_skin_mask is not None and np.any(np.asarray(body_skin_mask) > 0.5):
        b_mask_f = np.clip(np.asarray(body_skin_mask, dtype=np.float32), 0.0, 1.0)
        b_sel = b_mask_f > 0.5
    else:
        b_mask_f = np.ones(body.shape[:2], dtype=np.float32)
        b_sel = np.ones(body.shape[:2], dtype=bool)

    head_lab = srgb_to_oklab_np(head)[h_sel]
    # Use float64 accumulation so 4K/8K textures (>= 2^24 pixels) never saturate float32 mantissas!
    src_mean_lab = np.mean(head_lab, axis=0, dtype=np.float64).astype(np.float32)
    src_std_lab = np.std(head_lab, axis=0, dtype=np.float64).astype(np.float32)

    head_mean_rgb = np.mean(head[h_sel], axis=0, dtype=np.float64).astype(np.float32)
    body_mean_before = np.mean(body[b_sel], axis=0, dtype=np.float64).astype(np.float32)
    delta_e_before = _cie76_delta_e(head_mean_rgb, body_mean_before)

    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 0.0:
        return body.copy(), delta_e_before, delta_e_before

    # When harmonizing across large palette jumps (e.g. beige template -> alien #7B82A3 lavender),
    # gently boost effective mean alignment at high strength so seam DeltaE stays strictly < 2.0.
    if s >= 1.0:
        eff_s = 1.0
    else:
        jump = float(np.clip((delta_e_before - 8.0) / 20.0, 0.0, 1.0))
        eff_s = 1.0 - (1.0 - s) * (1.0 - s * jump)

    harmonized = oklab_harmonize(
        body,
        src_mean_lab,
        src_std_lab,
        mask=b_mask_f,
        strength=eff_s,
        preserve_grain=preserve_grain,
        force_numpy=force_numpy,
    )

    body_mean_after = np.mean(harmonized[b_sel], axis=0, dtype=np.float64).astype(np.float32)
    delta_e_after = _cie76_delta_e(head_mean_rgb, body_mean_after)
    return harmonized, float(delta_e_before), float(delta_e_after)


def compute_chromatic_sss_falloff(
    skin_median_srgb: tuple[float, float, float] | Sequence[float] | str,
    explicit_sss_tint: tuple[float, float, float] | Sequence[float] | str | None = None,
) -> tuple[float, float, float]:
    """Compute physically plausible RGB chromatic subsurface scattering falloff `sss_falloff_rgb`.

    - Natural warm human skin -> warm crimson-orange hemoglobin scatter (`R > G > B`).
    - Cool / alien lavender-blue skin (e.g. `#7B82A3`) -> cool violet-blue scatter (`B > R, G`).
    - Green / teal fantasy skin -> emerald-teal scatter (`G` dominant).
    """
    if explicit_sss_tint is not None:
        return parse_srgb_color(explicit_sss_tint)

    r, g, b = parse_srgb_color(skin_median_srgb)
    ok = srgb_to_oklab_np(np.array([[[r, g, b]]], dtype=np.float32))[0, 0]
    ok_a, ok_b = float(ok[1]), float(ok[2])

    # Warm crimson-orange scatter for natural human skin tones
    warm = np.array(
        [
            np.clip(0.80 + 0.18 * r, 0.72, 0.98),
            np.clip(0.24 + 0.16 * g, 0.18, 0.44),
            np.clip(0.16 + 0.12 * b, 0.12, 0.32),
        ],
        dtype=np.float32,
    )

    # Cool violet-blue scatter for lavender/blue/alien skin (e.g. Vela Marr #7B82A3)
    b_safe = max(b, 0.20)
    cool = np.array(
        [
            np.clip(0.30 + 0.30 * (r / b_safe), 0.24, 0.64),
            np.clip(0.24 + 0.20 * (g / b_safe), 0.20, 0.50),
            np.clip(0.84 + 0.14 * b, 0.80, 0.98),
        ],
        dtype=np.float32,
    )

    # Emerald-teal scatter for green fantasy skin
    emerald = np.array([0.24, 0.86, 0.56], dtype=np.float32)

    # Smooth blend weights derived from OKLab opponent axes (zero hard threshold jumps)
    cool_w = float(np.clip((-ok_b - 0.005) / 0.035, 0.0, 1.0))
    green_w = float(np.clip((-ok_a - 0.025) / 0.045, 0.0, 1.0)) * (1.0 - 0.5 * cool_w)

    mixed = warm * (1.0 - cool_w) + cool * cool_w
    mixed = mixed * (1.0 - green_w) + emerald * green_w
    mixed = np.clip(mixed, 0.05, 1.0)
    return (float(mixed[0]), float(mixed[1]), float(mixed[2]))


def synthesize_cavity_and_zone_roughness(
    albedo_srgb: np.ndarray,
    normal_ts: np.ndarray,
    zone_mask_rgba: np.ndarray,
    *,
    base_roughness: float = 0.52,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize `(cavity_ao, zoned_roughness)` float32 `[H, W]` maps from albedo, normal, and 10-zone RGBA mask.

    - `cavity_ao`: darkens nostrils, lip-gap, inner lids, and micro-pore concavities (`1.0` = open, `<1.0` = occluded).
    - `zoned_roughness`: modulates `base_roughness` across T-zone, cheeks, lips, and eyelids using `zone_mask_rgba.r`.
    """
    alb = np.clip(np.asarray(albedo_srgb, dtype=np.float32), 0.0, 1.0)
    nrm = np.asarray(normal_ts, dtype=np.float32)
    zm = np.clip(np.asarray(zone_mask_rgba, dtype=np.float32), 0.0, 1.0)

    h, w = alb.shape[:2]
    if nrm.shape[:2] != (h, w):
        nrm = cv2.resize(nrm, (w, h), interpolation=cv2.INTER_LINEAR)
    if zm.shape[:2] != (h, w):
        zm = cv2.resize(zm, (w, h), interpolation=cv2.INTER_LINEAR)
    if zm.ndim != 3 or zm.shape[2] < 3:
        raise ValueError(f"zone_mask_rgba must be (H, W, 4), got {zm.shape}")

    # 1. Micro-pore & crease concavity from tangent-space normal divergence
    nx = nrm[..., 0]
    ny = nrm[..., 1]
    dnx = 0.5 * (np.roll(nx, -1, axis=1) - np.roll(nx, 1, axis=1))
    dny = 0.5 * (np.roll(ny, -1, axis=0) - np.roll(ny, 1, axis=0))
    # In OpenGL tangent space (+X right, +Y up -> -Y down in image rows), inward dimple has div < 0
    concavity = np.clip(-(dnx - dny) * 1.25, 0.0, 0.30)

    # 2. Local dark-aperture cue (nostrils, lip parting, inner lid crease) gated by zone cavity weight
    lum = 0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]
    sigma_l = max(3.0, min(h, w) / 96.0)
    local_lum = cv2.GaussianBlur(lum, (0, 0), sigmaX=sigma_l)
    lum_dip = np.clip((local_lum - lum) / np.maximum(local_lum, 0.08), 0.0, 1.0)

    cav_w = zm[..., 2]
    cavity_ao = np.clip(1.0 - concavity - 0.38 * cav_w - 0.28 * cav_w * lum_dip, 0.18, 1.0).astype(np.float32)

    # 3. 10-zone roughness modulation (zone_mask_rgba[..., 0] encodes roughness_mult * 0.5)
    rough_mult = np.clip(zm[..., 0] * 2.0, 0.45, 1.65)
    zoned_roughness = np.clip(
        float(base_roughness) * rough_mult + 0.06 * concavity,
        0.16,
        0.92,
    ).astype(np.float32)

    return cavity_ao, zoned_roughness


def sample_clean_skin_uv(
    head_rgb: np.ndarray,
    *,
    zone_masks: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Sample clean cheek/temple UV regions away from eyes, lips, nostrils, and hairline.

    Returns robust median/mean sRGB and OKLab skin statistics for automatic body
    harmonization or tonal transfer without eye/lip/hair contamination.
    """
    img = np.clip(np.asarray(head_rgb, dtype=np.float32), 0.0, 1.0)
    h, w = img.shape[:2]
    z = zone_masks if zone_masks is not None else build_zone_masks_dict((h, w))
    # Clean sampling mask: cheeks + outer forehead minus mouth/eye/nostril regions
    clean = np.clip(
        np.maximum(z.get("cheek", np.zeros((h, w), np.float32)), 0.7 * z.get("forehead", np.zeros((h, w), np.float32)))
        - z.get("mouth", np.zeros((h, w), np.float32))
        - z.get("upper_lid", np.zeros((h, w), np.float32))
        - z.get("lower_lid", np.zeros((h, w), np.float32)),
        0.0,
        1.0,
    )
    sel = clean > 0.35
    if not np.any(sel):
        sel = np.ones((h, w), dtype=bool)
    samples = img[sel]
    lab = srgb_to_oklab_np(samples.reshape(-1, 1, 3)).reshape(-1, 3)
    return {
        "pixel_count": int(len(samples)),
        "median_srgb": tuple(float(x) for x in np.median(samples, axis=0)),
        "mean_srgb": tuple(float(x) for x in np.mean(samples, axis=0)),
        "mean_oklab": tuple(float(x) for x in np.mean(lab, axis=0)),
        "std_oklab": tuple(float(x) for x in np.std(lab, axis=0)),
    }


def apply_melanin_redness_curve(
    rgb_srgb: np.ndarray,
    *,
    melanin: float = 0.0,
    redness: float = 0.0,
    yellowness: float = 0.0,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Non-destructive OKLab skin-tone transfer curve (`melanin`, `redness`, `yellowness` in `[-1, 1]`)."""
    img = np.clip(np.asarray(rgb_srgb, dtype=np.float32), 0.0, 1.0)
    lab = srgb_to_oklab_np(img)
    mel = float(np.clip(melanin, -1.0, 1.0))
    red = float(np.clip(redness, -1.0, 1.0))
    yel = float(np.clip(yellowness, -1.0, 1.0))

    # Melanin lowers lightness and adds subtle warm chroma; redness/yellowness steer OKLab a/b
    l_new = np.clip(lab[..., 0] - 0.22 * mel, 0.02, 0.99)
    a_new = lab[..., 1] + 0.045 * red + 0.012 * max(mel, 0.0)
    b_new = lab[..., 2] + 0.050 * yel + 0.018 * max(mel, 0.0)
    shifted = oklab_to_srgb_np(np.stack([l_new, a_new, b_new], axis=-1))
    if mask is None:
        return shifted
    m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    if m.ndim == 2:
        m = m[..., None]
    return np.clip(img * (1.0 - m) + shifted * m, 0.0, 1.0).astype(np.float32)

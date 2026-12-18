"""Plan V4 A11.3 — General-Purpose AAA Visual Fidelity Map & Geometry Upgrades (CPU-only, Zero Identity Hardcoding).

Addresses five root-cause visual defects identified via macro comparison against I02/I03/I08/I10:
  1. `repair_oral_height_normal_map`: detects grayscale height maps (e.g., `Mouth_Height.1008`) mistakenly bound
     to glTF `normalTexture` (where `h < 0.5` produces inverted tangent `Z < 0` black tooth stripes) and converts
     them into valid positive-Z OpenGL tangent-space unit normal maps.
  2. `upgrade_iris_sclera_vascular_texture`: replaces flat chalky sclera outside the limbus with anatomical
     branching episcleral capillaries, warm canthal/caruncle mucosal gradient, and soft feathered physiological
     limbus while preserving each identity's exact iris hue & pupil rim geometry (`gm.eye_assembly` safe).
  3. `deworm_skin_normal_and_feather_forehead`: suppresses 3-5 mm isotropic "brain-coral" normal embossing on
     cheeks/under-eyes via structure-tensor directional coherence while preserving directional anatomical folds
     and smoothing hard forehead/temple coverage transitions.
  4. `synthesize_seamless_cellular_pore_normal_png`: wraps `pbr_maps_aaa2027.synthesize_seamless_cellular_pore_normal`
     to replace white-noise micro-normals with periodic cellular follicular pores + rhomboid `sulci cutis`.
  5. `repair_philtrum_desaturated_smudge`, `attach_clamp_to_edge_hair_samplers`,
     `upgrade_facial_hair_atlas_multitone`, and `project_recessed_eyelash_tips`: eliminates `REPEAT`-wrapping
     floating black slivers on brow/lash tips, cleans cool cyan-grey beard-inpaint smudges on human philtrums,
     adds multi-tone strand variation to facial hair atlases, and lifts recessed lash tips while keeping roots locked.
"""

from __future__ import annotations

import inspect
import io
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from moppet.core.mesh_io import compute_vertex_normals
from moppet.skin.collar_continuity import suppress_baked_eyebrows_uv
from moppet.skin.pbr_maps_aaa2027 import synthesize_seamless_cellular_pore_normal


def _encode_png(arr_u8: np.ndarray, mode: str = "RGB") -> bytes:
    bio = io.BytesIO()
    Image.fromarray(arr_u8, mode=mode).save(bio, format="PNG", compress_level=6)
    return bio.getvalue()


def repair_oral_height_normal_map(raw_bytes: bytes, *, strength: float = 2.4) -> tuple[bytes, str, dict[str, Any]]:
    """Convert grayscale height maps bound to oral `normalTexture` into valid unit tangent-space normals."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    rg_diff = float(np.abs(arr[..., 0] - arr[..., 1]).mean())
    gb_diff = float(np.abs(arr[..., 1] - arr[..., 2]).mean())
    min_b = float(arr[..., 2].min())

    # Only convert when the image is genuinely a grayscale height map (R == G == B) or has invalid Z < 0.5
    if not ((rg_diff < 0.01 and gb_diff < 0.01) or min_b < 0.45):
        return raw_bytes, "image/png", {"converted_from_grayscale_height": False}

    h_map = cv2.GaussianBlur(arr[..., 0], (0, 0), sigmaX=0.8)
    gx = cv2.Sobel(h_map, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(h_map, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    nx = -gx * float(strength)
    ny = gy * float(strength)
    nz = np.ones_like(nx, dtype=np.float32)
    nrm = np.stack([nx, ny, nz], axis=-1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    out_u8 = np.clip(np.round((nrm * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return (
        _encode_png(out_u8, "RGB"),
        "image/png",
        {
            "converted_from_grayscale_height": True,
            "rg_diff_before": round(rg_diff, 5),
            "min_b_before": round(min_b, 4),
            "min_b_after": round(float(out_u8[..., 2].min()) / 255.0, 4),
        },
    )


def upgrade_iris_sclera_vascular_texture(
    raw_bytes: bytes,
    *,
    iris_radius_uv: float = 0.1675,
    seed: int = 2027,
) -> tuple[bytes, str, dict[str, Any]]:
    """Upgrade blank sclera on `iris_albedo` with anatomical episcleral capillaries, canthal warmth & feathered limbus.

    Strictly preserves the subject's measured iris hue & dark pupil inside `r < iris_radius_uv * 0.88` so
    `gm.eye_assembly` pupil metrics and identity iris color remain intact across all characters.
    """
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]

    ys = (np.arange(h, dtype=np.float32) + 0.5) / h
    xs = (np.arange(w, dtype=np.float32) + 0.5) / w
    u, v = np.meshgrid(xs, ys)
    du = u - 0.5
    dv = v - 0.5
    r = np.sqrt(du * du + dv * dv)
    theta = np.arctan2(dv, du)

    ir = float(iris_radius_uv)
    # 0. Radial iris stroma de-shadowing (strictly outside pupil r >= 0.066 and inside ir * 0.93):
    # removes baked 2D eyelash-shadow horizontal bars across the iris (e.g., Vela Marr) while preserving
    # each subject's exact radial iris hue, stroma crypts, and dark pupil (`gm.eye_assembly` safe).
    r_in, r_out = 0.064, ir * 0.94
    n_bins = 24
    bin_edges = np.linspace(r_in, r_out, n_bins + 1, dtype=np.float32)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_rgb = np.zeros((n_bins, 3), dtype=np.float32)
    for bi in range(n_bins):
        bm = (r >= bin_edges[bi]) & (r < bin_edges[bi + 1])
        if bm.any():
            bin_rgb[bi] = np.percentile(arr[bm], 78, axis=0)
        elif bi > 0:
            bin_rgb[bi] = bin_rgb[bi - 1]
    # Smooth radial profile slightly across rings
    if n_bins >= 3:
        bin_rgb_s = bin_rgb.copy()
        bin_rgb_s[1:-1] = 0.25 * bin_rgb[:-2] + 0.50 * bin_rgb[1:-1] + 0.25 * bin_rgb[2:]
        bin_rgb = bin_rgb_s
    ring_clean = np.empty_like(arr)
    r_flat = r.ravel()
    for ch in range(3):
        ring_clean[..., ch] = np.interp(r_flat, bin_centers, bin_rgb[:, ch]).reshape(h, w)
    pix_lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    ring_lum = 0.2126 * ring_clean[..., 0] + 0.7152 * ring_clean[..., 1] + 0.0722 * ring_clean[..., 2]
    stroma_inner = np.clip((r - 0.064) / 0.008, 0.0, 1.0)
    stroma_outer = np.clip((ir * 0.94 - r) / (ir * 0.06), 0.0, 1.0)
    stroma_ring = (stroma_inner * stroma_outer).astype(np.float32)
    shadow_w = np.clip((0.76 * ring_lum - pix_lum) / np.maximum(0.24 * ring_lum, 0.03), 0.0, 1.0) * stroma_ring
    fix_w = cv2.GaussianBlur(shadow_w.astype(np.float32), (0, 0), sigmaX=max(1.0, w / 850.0))
    crypt = (
        0.93
        + 0.07 * np.cos(28.0 * theta + 2.5 * np.sin(7.0 * theta)) * (0.60 + 0.40 * np.cos(54.0 * theta))
    ).astype(np.float32)
    arr = arr * (1.0 - fix_w[..., None]) + np.clip(ring_clean * crypt[..., None], 0.0, 1.0) * fix_w[..., None]
    deshadowed_frac = float((fix_w > 0.15).mean())

    # 1. Subtle radial stroma micro-contrast & soft feathered physiological limbal junction
    limbus_band = np.exp(-(((r - ir * 0.96) / (ir * 0.085)) ** 2)).astype(np.float32)
    # Outer sclera mask: strictly outside iris (> 0.98 * ir)
    sclera_mask = np.clip((r - ir * 0.98) / (ir * 0.16), 0.0, 1.0).astype(np.float32)

    # 2. Warm anatomical scleral gradient (porcelain-ivory near limbus -> warm vascular pink at horizontal canthi)
    horiz_canthus = (np.cos(theta) ** 2).astype(np.float32)  # strongest along medial & lateral horizontal axis
    periph = np.clip((r - ir * 1.15) / (0.48 - ir * 1.15), 0.0, 1.0).astype(np.float32)
    warm_factor = periph * (0.45 + 0.55 * horiz_canthus) * sclera_mask

    # Gently harmonize overly stark/chalky sclera luminance while keeping medial conjunctiva soft ivory-warm
    # (never bright salmon-pink at u > 0.80 under raking light!)
    sclera_base = arr.copy()
    porcelain = np.array([0.85, 0.83, 0.81], dtype=np.float32)[None, None, :]
    canthus_pink = np.array([0.83, 0.74, 0.72], dtype=np.float32)[None, None, :]
    target_sclera = porcelain * (1.0 - warm_factor[..., None] * 0.24) + canthus_pink * (warm_factor[..., None] * 0.24)
    # Soft orbital shading falloff toward far conjunctival periphery
    orbit_shade = 1.0 - 0.22 * (periph**1.5) * sclera_mask
    sclera_base = arr * (1.0 - 0.58 * sclera_mask[..., None]) + (target_sclera * orbit_shade[..., None]) * (0.58 * sclera_mask[..., None])

    # 3. Deterministic multi-branching episcleral blood capillaries radiating inward from medial & lateral canthi
    rng = np.random.default_rng(int(seed))
    vessel_layer = np.zeros((h, w), dtype=np.float32)

    def _draw_branch(x0: float, y0: float, ang: float, steps: int, width_px: float, alpha: float, depth: int) -> None:
        cx, cy = x0, y0
        cur_a = ang
        for s in range(steps):
            frac = s / max(1, steps - 1)
            # Curve gently inward toward limbus with organic tortuosity
            to_center = math.atan2(0.5 - cy, 0.5 - cx)
            diff_a = math.atan2(math.sin(to_center - cur_a), math.cos(to_center - cur_a))
            cur_a += 0.22 * diff_a + float(rng.normal(0.0, 0.24))
            step_len = 0.0095 + float(rng.uniform(-0.002, 0.003))
            nx = cx + math.cos(cur_a) * step_len
            ny = cy + math.sin(cur_a) * step_len
            nr = math.hypot(nx - 0.5, ny - 0.5)
            if nr < ir * 1.12:
                break
            p0 = (round(cx * (w - 1)), round(cy * (h - 1)))
            p1 = (round(nx * (w - 1)), round(ny * (h - 1)))
            seg_w = max(1, round(width_px * (1.0 - 0.55 * frac)))
            seg_a = float(alpha * (1.0 - 0.65 * frac))
            tmp = np.zeros((h, w), dtype=np.float32)
            cv2.line(tmp, p0, p1, seg_a, thickness=seg_w, lineType=cv2.LINE_AA)
            vessel_layer[:] = np.maximum(vessel_layer, tmp)
            if depth < 2 and s > 3 and s % 6 == 0 and rng.random() < 0.65:
                fork = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 0.72))
                _draw_branch(nx, ny, cur_a + fork, max(6, steps - s - 2), width_px * 0.65, seg_a * 0.78, depth + 1)
            cx, cy = nx, ny

    # Seed 20 primary capillaries across medial (theta ~ 0) and lateral (theta ~ pi) equatorial fans
    for side_base in (0.0, math.pi):
        for _ in range(10):
            th0 = side_base + float(rng.uniform(-0.78, 0.78))
            r0 = float(rng.uniform(0.42, 0.49))
            x0 = 0.5 + r0 * math.cos(th0)
            y0 = 0.5 + r0 * math.sin(th0)
            inward_a = th0 + math.pi + float(rng.uniform(-0.35, 0.35))
            _draw_branch(
                x0,
                y0,
                inward_a,
                steps=int(rng.integers(16, 28)),
                width_px=float(rng.uniform(1.5, 2.4)) * (w / 1024.0),
                alpha=float(rng.uniform(0.26, 0.44)),
                depth=0,
            )

    # Sub-conjunctival soft scattering blur so capillaries look embedded under wet sclera, not painted on top
    vessel_soft = cv2.GaussianBlur(vessel_layer, (0, 0), sigmaX=max(0.7, w / 900.0))
    vessel_mask = np.clip(vessel_soft * sclera_mask * np.clip((r - ir * 1.10) / (ir * 0.30), 0.0, 1.0), 0.0, 0.55)
    capillary_rgb = np.array([0.62, 0.19, 0.21], dtype=np.float32)[None, None, :]
    out = sclera_base * (1.0 - vessel_mask[..., None]) + capillary_rgb * vessel_mask[..., None]

    # Soft physiological dark-slate limbal feather at cornea-sclera transition (strictly outside pupil!)
    limbus_tint = np.array([0.20, 0.23, 0.27], dtype=np.float32)[None, None, :]
    out = out * (1.0 - 0.24 * limbus_band[..., None]) + limbus_tint * (0.24 * limbus_band[..., None])

    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return (
        _encode_png(out_u8, "RGB"),
        "image/png",
        {
            "iris_radius_uv": ir,
            "iris_deshadowed_frac": round(deshadowed_frac, 4),
            "vessel_coverage_frac": round(float((vessel_mask > 0.05).mean()), 4),
            "sclera_mean_rgb": [round(float(out[sclera_mask > 0.8, c].mean()), 3) for c in range(3)],
        },
    )


def _build_facial_hair_root_uv_mask(
    body_posed_zup: np.ndarray,
    body_faces: np.ndarray,
    body_uv0: np.ndarray,
    fh_posed_zup: np.ndarray,
    shape_hw: tuple[int, int],
    *,
    radius_m: float = 0.0055,
) -> np.ndarray:
    """Rasterize skin UV triangles within `radius_m` of facial_hair card vertices into a soft [0, 1] mask."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    if len(fh_posed_zup) == 0:
        return np.zeros((h, w), dtype=np.float32)
    stride = max(1, len(fh_posed_zup) // 25000)
    tree = cKDTree(np.asarray(fh_posed_zup[::stride], dtype=np.float64))
    dists, _ = tree.query(np.asarray(body_posed_zup, dtype=np.float64), k=1, workers=-1)
    near_v = dists <= float(radius_m)
    tri_mask = near_v[body_faces].any(axis=1)
    if not tri_mask.any():
        return np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.float32)
    uv = np.asarray(body_uv0, dtype=np.float64)
    tris = body_faces[tri_mask]
    pts = np.empty((len(tris), 3, 2), dtype=np.int32)
    pts[:, :, 0] = np.clip(np.round((uv[tris, 0] % 1.0) * (w - 1)), 0, w - 1).astype(np.int32)
    pts[:, :, 1] = np.clip(np.round((uv[tris, 1] % 1.0) * (h - 1)), 0, h - 1).astype(np.int32)
    for tri in pts:
        if np.ptp(tri[:, 0]) < 0.25 * w and np.ptp(tri[:, 1]) < 0.25 * h:
            cv2.fillConvexPoly(mask, tri, 1.0)
    return cv2.GaussianBlur(mask, (0, 0), sigmaX=max(3.0, w / 340.0))


def _build_lip_uv_mask(
    body_posed_zup: np.ndarray,
    body_faces: np.ndarray,
    body_uv0: np.ndarray,
    head_neck_mask: np.ndarray,
    shape_hw: tuple[int, int],
) -> np.ndarray:
    """Estimate anterior vermilion lip UV mask from 3D face proportions (zero identity hardcoding)."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    v = np.asarray(body_posed_zup, dtype=np.float64)
    hn = np.asarray(head_neck_mask, dtype=bool)
    if not hn.any():
        return np.zeros((h, w), dtype=np.float32)
    v_hn = v[hn]
    z_top = float(v_hn[:, 2].max())
    y_front = float(v_hn[:, 1].min())
    lip_v = (
        hn
        & (np.abs(v[:, 0]) <= 0.032)
        & (v[:, 2] >= z_top - 0.192)
        & (v[:, 2] <= z_top - 0.160)
        & (v[:, 1] <= y_front + 0.042)
    )
    tri_mask = lip_v[body_faces].all(axis=1)
    if not tri_mask.any():
        return np.zeros((h, w), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.float32)
    uv = np.asarray(body_uv0, dtype=np.float64)
    tris = body_faces[tri_mask]
    pts = np.empty((len(tris), 3, 2), dtype=np.int32)
    pts[:, :, 0] = np.clip(np.round((uv[tris, 0] % 1.0) * (w - 1)), 0, w - 1).astype(np.int32)
    pts[:, :, 1] = np.clip(np.round((uv[tris, 1] % 1.0) * (h - 1)), 0, h - 1).astype(np.int32)
    for tri in pts:
        if np.ptp(tri[:, 0]) < 0.25 * w and np.ptp(tri[:, 1]) < 0.25 * h:
            cv2.fillConvexPoly(mask, tri, 1.0)
    return cv2.GaussianBlur(mask, (0, 0), sigmaX=max(2.0, w / 512.0))


def deworm_skin_normal_and_feather_forehead(
    raw_bytes: bytes,
    *,
    lip_uv_mask: np.ndarray | None = None,
    seed: int = 2027,
) -> tuple[bytes, str, dict[str, Any]]:
    """Suppress isotropic DoG worms while preserving authentic linear creases, pores, lip pleats & dithered 8-bit normals."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]

    nrm = arr * 2.0 - 1.0
    nx = nrm[..., 0]
    ny = nrm[..., 1]

    # Decompose slope field into fine pores (< 2 px), mid-band creases/worms (2..14 px), and macro anatomy (> 14 px)
    s_fine = max(1.0, w / 2200.0)
    s_macro = max(6.0, w / 280.0)
    nx_f = cv2.GaussianBlur(nx, (0, 0), sigmaX=s_fine)
    ny_f = cv2.GaussianBlur(ny, (0, 0), sigmaX=s_fine)
    nx_m = cv2.GaussianBlur(nx, (0, 0), sigmaX=s_macro)
    ny_m = cv2.GaussianBlur(ny, (0, 0), sigmaX=s_macro)

    fine_x, fine_y = nx - nx_f, ny - ny_f
    mid_x, mid_y = nx_f - nx_m, ny_f - ny_m

    # Structure-tensor directional coherence: preserve real forehead lines, glabellar 11s, crow's feet & lid folds
    # (coh >= 0.14..0.46 -> 0.34..0.92) while attenuating only isotropic low-coherence worm noise.
    mag = np.sqrt(mid_x * mid_x + mid_y * mid_y).astype(np.float32)
    half_w, half_h = max(64, w // 2), max(64, h // 2)
    mag_ds = cv2.resize(mag, (half_w, half_h), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(mag_ds, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mag_ds, cv2.CV_32F, 0, 1, ksize=3)
    s_ten = max(3.5, half_w / 220.0)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=s_ten)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=s_ten)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=s_ten)
    coh_ds = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-8)
    env_ds = cv2.GaussianBlur((mag_ds > 0.008).astype(np.float32), (0, 0), sigmaX=max(8.0, half_w / 48.0))
    keep_ds = (np.clip((coh_ds - 0.14) / 0.32, 0.34, 0.92) * np.clip(0.35 + 0.85 * env_ds, 0.0, 1.0)).astype(np.float32)
    keep = cv2.resize(keep_ds, (w, h), interpolation=cv2.INTER_LINEAR)

    # Inject subtle tiled float32 cellular pore slopes to break up waxy specular lobes without adding worms
    pore_tile = synthesize_seamless_cellular_pore_normal(size=256, seed=seed, strength=0.42)
    reps_y = max(1, (h + 255) // 256)
    reps_x = max(1, (w + 255) // 256)
    pore_tiled = np.tile(pore_tile, (reps_y, reps_x, 1))[:h, :w]
    pore_gain = 0.14

    out_nx = nx_m + mid_x * keep + fine_x * 0.95 + pore_tiled[..., 0] * pore_gain
    out_ny = ny_m + mid_y * keep + fine_y * 0.95 + pore_tiled[..., 1] * pore_gain

    # Optional subtle vertical vermilion lip micro-pleats inside lip UV region
    lip_pleats_applied = False
    if lip_uv_mask is not None and float(lip_uv_mask.max()) > 0.05:
        lm = cv2.resize(lip_uv_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        u_grid = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        v_grid = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        # Multi-frequency organic vertical lip ridges modulated along v
        pleat_x = (
            0.055 * np.sin(2.0 * math.pi * (u_grid * 190.0 + 0.35 * np.sin(2.0 * math.pi * v_grid * 22.0)))
            + 0.032 * np.sin(2.0 * math.pi * (u_grid * 340.0 + 0.7))
        ).astype(np.float32)
        out_nx = out_nx + pleat_x * lm
        lip_pleats_applied = True

    out_nx = np.clip(out_nx, -0.88, 0.88)
    out_ny = np.clip(out_ny, -0.88, 0.88)
    out_nz = np.sqrt(np.maximum(0.10, 1.0 - out_nx * out_nx - out_ny * out_ny))
    out_n = np.stack([out_nx, out_ny, out_nz], axis=-1)
    out_n /= np.maximum(np.linalg.norm(out_n, axis=-1, keepdims=True), 1e-6)

    # Deterministic triangular-PDF dithering (+-0.5/255) eliminates 8-bit quantization contour rings on cheeks!
    rng = np.random.default_rng(int(seed) + 17)
    tpdf = (rng.random((h, w, 3), dtype=np.float32) - rng.random((h, w, 3), dtype=np.float32)) * 0.5
    out_u8 = np.clip(np.round((out_n * 0.5 + 0.5) * 255.0 + tpdf), 0, 255).astype(np.uint8)
    return (
        _encode_png(out_u8, "RGB"),
        "image/png",
        {
            "midband_rms_before": round(float(np.sqrt((mid_x * mid_x + mid_y * mid_y).mean())), 5),
            "midband_rms_after": round(float(np.sqrt(((mid_x * keep) ** 2 + (mid_y * keep) ** 2).mean())), 5),
            "mean_keep_weight": round(float(keep.mean()), 4),
            "lip_pleats_applied": lip_pleats_applied,
            "tpdf_dithered": True,
        },
    )


def deworm_skin_albedo_and_feather_forehead(alb_srgb: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Attenuate isotropic DoG luminance worms while preserving subject age creases, pores, chroma & freckles."""
    alb = np.clip(np.asarray(alb_srgb, dtype=np.float32), 0.0, 1.0)
    h, w = alb.shape[:2]
    alb_u8 = np.clip(np.round(alb * 255.0), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(alb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]

    s_fine = max(1.0, w / 2200.0)
    s_macro = max(6.0, w / 260.0)
    L_f = cv2.GaussianBlur(L, (0, 0), sigmaX=s_fine)
    L_m = cv2.GaussianBlur(L, (0, 0), sigmaX=s_macro)
    fine_L = L - L_f
    mid_L = L_f - L_m

    # Protect true chromatic features (freckles, moles, brows, lip borders) where a*/b* shifts with L*
    mid_A = cv2.GaussianBlur(A, (0, 0), sigmaX=s_fine) - cv2.GaussianBlur(A, (0, 0), sigmaX=s_macro)
    mid_B = cv2.GaussianBlur(B, (0, 0), sigmaX=s_fine) - cv2.GaussianBlur(B, (0, 0), sigmaX=s_macro)
    chroma_mid = np.sqrt(mid_A * mid_A + mid_B * mid_B)
    freckle_protect = np.clip((chroma_mid - 1.0) / 2.4, 0.0, 1.0).astype(np.float32)

    # Structure-tensor coherence: preserve genuine linear forehead/crow's-feet age lines (0.38..0.88)
    half_w, half_h = max(64, w // 2), max(64, h // 2)
    mid_ds = cv2.resize(mid_L, (half_w, half_h), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(mid_ds, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mid_ds, cv2.CV_32F, 0, 1, ksize=3)
    s_ten = max(3.5, half_w / 200.0)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=s_ten)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=s_ten)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=s_ten)
    coh_ds = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-8)
    env_ds = cv2.GaussianBlur((np.abs(mid_ds) > 0.9).astype(np.float32), (0, 0), sigmaX=max(10.0, half_w / 40.0))
    coh_keep_ds = (np.clip((coh_ds - 0.14) / 0.34, 0.38, 0.88) * np.clip(0.40 + 0.75 * env_ds, 0.0, 1.0)).astype(np.float32)
    coh_keep = cv2.resize(coh_keep_ds, (w, h), interpolation=cv2.INTER_LINEAR)
    keep = np.maximum(freckle_protect, coh_keep)

    L_out = np.clip(L_m + mid_L * keep + fine_L * 0.92, 0.0, 255.0)
    lab_out = np.stack([L_out, A, B], axis=-1)
    out_u8 = cv2.cvtColor(np.clip(np.round(lab_out), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    out_alb = out_u8.astype(np.float32) / 255.0
    return out_alb, {
        "midband_L_std_before": round(float(mid_L.std()), 4),
        "midband_L_std_after": round(float((mid_L * keep).std()), 4),
        "freckle_protect_frac": round(float((freckle_protect > 0.4).mean()), 4),
    }


def deworm_skin_roughness_map(
    raw_bytes: bytes,
    *,
    beard_uv_mask: np.ndarray | None = None,
    seed: int = 2027,
) -> tuple[bytes, str, dict[str, Any]]:
    """Attenuate isotropic worms on `skin_roughness`, add pore micro-variance, and matte sub-beard skin."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    g_ch = arr[..., 1]
    s_fine = max(1.0, w / 1600.0)
    s_macro = max(5.0, w / 220.0)
    g_f = cv2.GaussianBlur(g_ch, (0, 0), sigmaX=s_fine)
    g_m = cv2.GaussianBlur(g_ch, (0, 0), sigmaX=s_macro)
    fine_g = g_ch - g_f
    mid_g = g_f - g_m

    half_w, half_h = max(64, w // 2), max(64, h // 2)
    mid_ds = cv2.resize(mid_g, (half_w, half_h), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(mid_ds, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mid_ds, cv2.CV_32F, 0, 1, ksize=3)
    s_ten = max(4.0, half_w / 160.0)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=s_ten)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=s_ten)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=s_ten)
    coh_ds = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-8)
    keep = cv2.resize(np.clip((coh_ds - 0.16) / 0.36, 0.32, 0.85).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    # Subtle pore-coupled roughness break-up (matte pore pits vs satin micro-plateaus)
    rng = np.random.default_rng(int(seed) + 41)
    micro_r = cv2.GaussianBlur(rng.normal(0.0, 0.032, size=(h, w)).astype(np.float32), (0, 0), sigmaX=max(0.7, w / 1600.0))
    g_out = np.clip(g_m + mid_g * keep + fine_g * 0.90 + micro_r, 0.34, 0.92)

    beard_matted_frac = 0.0
    if beard_uv_mask is not None and float(beard_uv_mask.max()) > 0.05:
        bm = cv2.resize(beard_uv_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        # Hair follicles scatter dermal sebum sheen: raise roughness >= 0.72 under bearded skin
        target_beard_r = np.maximum(g_out, 0.72)
        g_out = g_out * (1.0 - bm * 0.92) + target_beard_r * (bm * 0.92)
        beard_matted_frac = float((bm > 0.25).mean())

    out = arr.copy()
    out[..., 1] = g_out
    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return _encode_png(out_u8, "RGB"), "image/png", {
        "midband_g_std_before": round(float(mid_g.std()), 5),
        "midband_g_std_after": round(float((mid_g * keep).std()), 5),
        "beard_matted_frac": round(beard_matted_frac, 4),
    }


def matte_pbr_packed_under_beard(raw_bytes: bytes, beard_uv_mask: np.ndarray) -> tuple[bytes, str, dict[str, Any]]:
    """Attenuate skin oil clearcoat zone (`B = zone_rough * 0.5`) under facial_hair roots to prevent philtrum sheen."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    bm = cv2.resize(beard_uv_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    # In moppet-materials-webgpu.js: zoneRoughMult = pk.b * 2.0; oilZone = smoothstep(1.02, 0.72, zoneRoughMult).
    # Lifting pk.b >= 0.58 pushes zoneRoughMult >= 1.16 -> oilZone == 0.0 strictly inside beard roots!
    b_ch = arr[..., 2]
    arr[..., 2] = b_ch * (1.0 - bm) + np.maximum(b_ch, 0.58) * bm
    out_u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    return _encode_png(out_u8, "RGBA"), "image/png", {
        "beard_oil_zeroed_frac": round(float((bm > 0.25).mean()), 4),
    }


def synthesize_seamless_cellular_pore_normal_png(size: int = 512, *, seed: int = 2027, strength: float = 0.65) -> bytes:
    """Return PNG bytes of a seamless tileable cellular pore + rhomboid sulci cutis tangent-space normal map."""
    nrm = synthesize_seamless_cellular_pore_normal(size=size, seed=seed, strength=strength)
    u8 = np.clip(np.round((nrm * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return _encode_png(u8, "RGB")


def repair_philtrum_desaturated_smudge(
    albedo_srgb: np.ndarray,
    verts_zup: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    head_neck_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Repair abnormally cool/cyan-grey beard-inpaint smudges on human lower-face/philtrum skin.

    Automatically skips non-human/cool skin pigmentation (`R <= B + 0.06`, e.g., Vela Marr) so stylized
    or cool-toned identities are never altered.
    """
    alb = np.clip(np.asarray(albedo_srgb, dtype=np.float32), 0.0, 1.0).copy()
    h, w = alb.shape[:2]
    v = np.asarray(verts_zup, dtype=np.float64)
    uv = np.asarray(uvs, dtype=np.float64)
    hn = np.asarray(head_neck_mask, dtype=bool)
    if not hn.any():
        return alb, {"applied": False, "reason": "empty_head_neck_mask"}

    # Locate anterior face coordinate frame from head_neck bounds
    v_hn = v[hn]
    z_top = float(v_hn[:, 2].max())
    y_front = float(v_hn[:, 1].min())

    # Sample mid-face malar/cheek reference skin chroma (just below eyes, above mustache)
    cheek_m = (
        hn
        & (np.abs(v[:, 0]) >= 0.025)
        & (np.abs(v[:, 0]) <= 0.062)
        & (v[:, 2] >= z_top - 0.145)
        & (v[:, 2] <= z_top - 0.105)
        & (v[:, 1] <= y_front + 0.065)
    )
    if cheek_m.sum() < 20:
        return alb, {"applied": False, "reason": "insufficient_cheek_samples"}

    cx_px = np.clip(np.round((uv[cheek_m, 0] % 1.0) * (w - 1)).astype(np.int32), 0, w - 1)
    cy_px = np.clip(np.round((uv[cheek_m, 1] % 1.0) * (h - 1)).astype(np.int32), 0, h - 1)
    cheek_rgb = alb[cy_px, cx_px]
    med_rgb = np.median(cheek_rgb, axis=0)
    if float(med_rgb[0] - med_rgb[2]) <= 0.06:
        return alb, {"applied": False, "reason": "non_warm_human_skin_preserved", "cheek_median_rgb": [round(float(x), 3) for x in med_rgb]}

    # Compute CIE Lab of albedo and reference cheek skin
    alb_u8 = np.clip(np.round(alb * 255.0), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(alb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    cheek_lab = lab[cy_px, cx_px]
    ref_L, ref_a, ref_b = [float(np.median(cheek_lab[:, c])) for c in range(3)]

    # Rasterize lower-face philtrum/mustache/chin ROI mask onto UV space
    roi_v = (
        hn
        & (np.abs(v[:, 0]) <= 0.055)
        & (v[:, 2] >= z_top - 0.215)
        & (v[:, 2] <= z_top - 0.135)
        & (v[:, 1] <= y_front + 0.060)
    )
    roi_f = faces[roi_v[faces].all(axis=1)]
    if len(roi_f) == 0:
        return alb, {"applied": False, "reason": "empty_philtrum_roi"}

    roi_uv_mask = np.zeros((h, w), dtype=np.float32)
    pts = np.empty((len(roi_f), 3, 2), dtype=np.int32)
    pts[:, :, 0] = np.clip(np.round((uv[roi_f, 0] % 1.0) * (w - 1)), 0, w - 1).astype(np.int32)
    pts[:, :, 1] = np.clip(np.round((uv[roi_f, 1] % 1.0) * (h - 1)), 0, h - 1).astype(np.int32)
    for tri in pts:
        if np.ptp(tri[:, 0]) < 0.25 * w:
            cv2.fillConvexPoly(roi_uv_mask, tri, 1.0)
    roi_uv_mask = cv2.GaussianBlur(roi_uv_mask, (0, 0), sigmaX=max(4.0, w / 260.0))

    # Detect abnormally cool/cyan-grey pixels inside philtrum/mustache ROI (low a* and low b* vs warm cheek)
    cool_a = np.clip((ref_a - 2.2 - lab[..., 1]) / 6.5, 0.0, 1.0)
    cool_b = np.clip((ref_b - 3.2 - lab[..., 2]) / 9.5, 0.0, 1.0)
    smudge = np.clip(np.maximum(cool_a, cool_b) * (0.45 + 0.55 * np.minimum(cool_a, cool_b)), 0.0, 1.0) * roi_uv_mask
    smudge = cv2.GaussianBlur(smudge, (0, 0), sigmaX=max(2.0, w / 512.0))

    # Restore warm dermal pigmentation + subtle natural brown follicle stipple in cool philtrum smudges
    target_a = ref_a - 1.0
    target_b = ref_b - 1.6
    target_L = min(ref_L - 6.0, ref_L * 0.90)
    lab[..., 1] = lab[..., 1] * (1.0 - smudge * 0.94) + target_a * (smudge * 0.94)
    lab[..., 2] = lab[..., 2] * (1.0 - smudge * 0.94) + target_b * (smudge * 0.94)
    pale_smear = smudge * np.clip((lab[..., 0] - target_L) / 10.0, 0.0, 1.0)
    lab[..., 0] = lab[..., 0] * (1.0 - pale_smear * 0.65) + target_L * (pale_smear * 0.65)

    out_u8 = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    out_alb = out_u8.astype(np.float32) / 255.0
    return out_alb, {
        "applied": True,
        "repaired_pixels": int((smudge > 0.15).sum()),
        "max_smudge_weight": round(float(smudge.max()), 4),
    }


def upgrade_facial_hair_atlas_multitone(raw_bytes: bytes, *, seed: int = 2027) -> tuple[bytes, str, dict[str, Any]]:
    """Add mean-preserving fiber-to-fiber keratin & root-to-tip tonal variation onto stubble/beard atlases."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    rng = np.random.default_rng(int(seed))

    # Mean-preserving (~1.0) vertical fiber column modulation so COLOR_0 is never globally darkened
    n_cols = 128
    col_luma = rng.uniform(0.88, 1.12, size=(1, n_cols)).astype(np.float32)
    col_warm = rng.uniform(-0.035, 0.035, size=(1, n_cols)).astype(np.float32)
    luma_full = cv2.resize(col_luma, (w, h), interpolation=cv2.INTER_LINEAR)
    warm_full = cv2.resize(col_warm, (w, h), interpolation=cv2.INTER_LINEAR)

    # Subtle root-to-tip ramp centered near 1.0 (v -> 0 tips slightly brighter, v -> 1 roots slightly deeper)
    v_ramp = np.linspace(1.06, 0.92, h, dtype=np.float32)[:, None]
    r = np.clip(arr[..., 0] * luma_full * v_ramp + warm_full, 0.0, 1.0)
    g = np.clip(arr[..., 1] * luma_full * v_ramp, 0.0, 1.0)
    b = np.clip(arr[..., 2] * luma_full * v_ramp - warm_full * 0.8, 0.0, 1.0)
    out = np.stack([r, g, b, arr[..., 3]], axis=-1)
    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return _encode_png(out_u8, "RGBA"), "image/png", {"upgraded_multitone": True, "mean_preserving": True}


def sanitize_facial_hair_vertex_colors(
    g: dict[str, Any],
    buf: bytearray,
    glb_ops: Any,
    sc: Any,
    W: Any,
) -> dict[str, Any]:
    """Remove localized baked photo-glare blobs (e.g., philtrum sweat highlight) & lift coal-black shadow floors on facial_hair COLOR_0."""
    fh_sc = next((p for p in sc.prims if any(tok in p.mesh_name.lower() for tok in ("facial_hair", "beard", "stubble"))), None)
    fh_mesh = next(
        (m for m in g.get("meshes", []) if any(tok in str(m.get("name", "")).lower() for tok in ("facial_hair", "beard", "stubble"))),
        None,
    )
    if fh_sc is None or fh_mesh is None:
        return {"applied": False, "reason": "no_facial_hair_mesh"}
    prim = fh_mesh["primitives"][0]
    if "COLOR_0" not in prim.get("attributes", {}):
        return {"applied": False, "reason": "no_color_0_attribute"}

    c_acc_idx = int(prim["attributes"]["COLOR_0"])
    c_acc = g["accessors"][c_acc_idx]
    ct = int(c_acc["componentType"])
    acc_type = str(c_acc["type"])
    is_norm = bool(c_acc.get("normalized", False))

    col_raw = glb_ops.read_accessor_raw(g, buf, c_acc_idx)
    if len(col_raw) != len(fh_sc.positions):
        return {"applied": False, "reason": "vertex_count_mismatch"}

    scale = 65535.0 if ct == 5123 else (255.0 if ct == 5121 else 1.0)
    rgb = np.clip(col_raw[:, :3].astype(np.float32) / scale, 0.0, 1.0).copy()
    v_zup = sc.posed(fh_sc, {}, _world=W)

    # Wide spatial 30-35 mm neighborhood median using strided subset so dense philtrum glare/grey
    # smudges (8-12 mm across) never contaminate their own neighborhood median!
    stride = 32 if len(v_zup) >= 16000 else (8 if len(v_zup) >= 4000 else max(1, len(v_zup) // 500))
    v_sub = v_zup[::stride]
    rgb_sub = rgb[::stride]
    k_nn = min(64, len(v_sub))
    tree = cKDTree(v_sub)
    _, nn_idx = tree.query(v_zup, k=k_nn, workers=-1)
    if nn_idx.ndim == 1:
        nn_idx = nn_idx[:, None]
    loc_med = np.median(rgb_sub[nn_idx], axis=1).astype(np.float32)

    lum = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    loc_lum = 0.2126 * loc_med[:, 0] + 0.7152 * loc_med[:, 1] + 0.0722 * loc_med[:, 2]
    warm = (rgb[:, 0] - rgb[:, 2]) / np.maximum(rgb[:, 0], 1e-4)
    loc_warm = (loc_med[:, 0] - loc_med[:, 2]) / np.maximum(loc_med[:, 0], 1e-4)

    # 1. De-glare localized bright photo-highlight blobs AND localized grey/cyan chroma smudges inside warm hair
    anomaly = ((lum > loc_lum * 1.45) & (warm < 0.35)) | ((loc_warm > 0.42) & (warm < loc_warm - 0.22))
    glare_cnt = int(anomaly.sum())
    if glare_cnt > 0:
        # Preserve subtle hair-to-hair value jitter around local median luminance while restoring warm keratin chroma
        rel_val = np.clip(lum[anomaly] / np.maximum(loc_lum[anomaly], 1e-4), 0.88, 1.12)[:, None]
        target_warm = np.clip(loc_med[anomaly] * rel_val, 0.0, 1.0)
        rgb[anomaly] = 0.08 * rgb[anomaly] + 0.92 * target_warm

    # 2. Lift baked submental shadow coal-black floor into physical dark-keratin range
    lum2 = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    glob_med = np.median(rgb, axis=0).astype(np.float32)
    glob_lum = float(0.2126 * glob_med[0] + 0.7152 * glob_med[1] + 0.0722 * glob_med[2])
    min_lum = max(0.055, glob_lum * 0.68)
    hue_unit = glob_med / max(glob_lum, 1e-4)
    dark = lum2 < min_lum
    dark_cnt = int(dark.sum())
    if dark_cnt > 0:
        blend_s = (0.85 * np.clip((min_lum - lum2[dark]) / max(min_lum, 1e-4), 0.0, 1.0))[:, None]
        target_floor = np.clip(min_lum * hue_unit[None, :], 0.0, 0.35)
        rgb[dark] = rgb[dark] * (1.0 - blend_s) + target_floor * blend_s

    if glare_cnt == 0 and dark_cnt == 0:
        return {"applied": False, "glare_repaired_verts": 0, "shadow_lifted_verts": 0}

    out_col = col_raw.copy()
    if ct == 5126:
        out_col[:, :3] = np.clip(rgb, 0.0, 1.0).astype(np.float32)
    elif ct == 5123:
        out_col[:, :3] = np.clip(np.round(rgb * 65535.0), 0, 65535).astype(np.uint16)
    elif ct == 5121:
        out_col[:, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    else:
        return {"applied": False, "reason": f"unsupported_color0_ct_{ct}"}

    prim["attributes"]["COLOR_0"] = glb_ops.append_accessor(
        g, buf, out_col, acc_type=acc_type, component_type=ct, normalized=is_norm, with_minmax=False
    )
    return {
        "applied": True,
        "glare_repaired_verts": glare_cnt,
        "shadow_lifted_verts": dark_cnt,
        "min_lum_floor": round(min_lum, 4),
    }


def sample_supraorbital_brow_rgb(
    v_skin_zup: np.ndarray,
    uv_skin: np.ndarray,
    alb_srgb: np.ndarray,
    cornea_l_zup: np.ndarray,
    cornea_r_zup: np.ndarray,
) -> tuple[float, float, float]:
    """Sample each subject's natural brow pigmentation hue/value from supraorbital skin albedo."""
    h, w = alb_srgb.shape[:2]
    cornea_z_max = max(float(cornea_l_zup[:, 2].max()), float(cornea_r_zup[:, 2].max()))
    cornea_y_min = min(float(cornea_l_zup[:, 1].min()), float(cornea_r_zup[:, 1].min()))
    eye_x_span = max(abs(float(cornea_l_zup[:, 0].mean())), abs(float(cornea_r_zup[:, 0].mean())), 0.030)
    m = (
        (np.abs(v_skin_zup[:, 0]) >= eye_x_span * 0.45)
        & (np.abs(v_skin_zup[:, 0]) <= eye_x_span * 1.65)
        & (v_skin_zup[:, 2] >= cornea_z_max + 0.002)
        & (v_skin_zup[:, 2] <= cornea_z_max + 0.017)
        & (v_skin_zup[:, 1] <= cornea_y_min + 0.032)
    )
    if m.sum() < 16:
        return (0.28, 0.22, 0.18)
    ux = np.clip(np.round((uv_skin[m, 0] % 1.0) * (w - 1)).astype(np.int32), 0, w - 1)
    uy = np.clip(np.round((uv_skin[m, 1] % 1.0) * (h - 1)).astype(np.int32), 0, h - 1)
    rgb = alb_srgb[uy, ux]
    lum = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
    # Sample the darkest 8..22 percentile of supraorbital pixels (actual hair pigment, not diluted by surrounding skin!)
    p08 = float(np.percentile(lum, 8))
    p22 = float(np.percentile(lum, 22))
    dark_q = (lum >= p08) & (lum <= p22)
    if not dark_q.any():
        dark_q = lum <= p22
    med = np.median(rgb[dark_q], axis=0) * 0.58
    return (
        float(np.clip(med[0], 0.07, 0.46)),
        float(np.clip(med[1], 0.055, 0.40)),
        float(np.clip(med[2], 0.045, 0.36)),
    )


def conform_facial_hair_card_normals_to_skin(
    g: dict[str, Any],
    buf: bytearray,
    glb_ops: Any,
) -> dict[str, Any]:
    """Blend flat facial-hair card normals with underlying smooth skin macro-normals + cylindrical
    across-ribbon curvature so left/right parting lines (e.g. philtrum mustache midline) never create
    sharp flat-mirror specular steps in Blender Cycles or WebGPU. Also calibrates glTF keratin roughness."""
    # Calibrate untextured facial_hair & eyebrow material roughnessFactor for Blender Cycles parity
    mat_rough_updated = 0
    for mat in g.get("materials", []):
        mname = str(mat.get("name") or "").lower()
        if any(tok in mname for tok in ("facial_hair", "beard", "stubble", "eyebrow")):
            pbr = mat.setdefault("pbrMetallicRoughness", {})
            if "metallicRoughnessTexture" not in pbr:
                pbr["roughnessFactor"] = 0.62
                pbr["metallicFactor"] = 0.0
                mat_rough_updated += 1

    fh_mesh = next(
        (m for m in g.get("meshes", []) if any(tok in str(m.get("name", "")).lower() for tok in ("facial_hair", "beard", "stubble"))),
        None,
    )
    if fh_mesh is None:
        return {"applied": False, "reason": "no_facial_hair_mesh", "mat_rough_updated": mat_rough_updated}

    body_mesh = next(
        (
            m
            for m in g.get("meshes", [])
            if any(tok in str(m.get("name", "")).lower() for tok in ("body_hd", "skin", "head"))
            and "torso" not in str(m.get("name", "")).lower()
            and "eye" not in str(m.get("name", "")).lower()
            and "hair" not in str(m.get("name", "")).lower()
        ),
        None,
    )
    if body_mesh is None:
        return {"applied": False, "reason": "no_skin_mesh", "mat_rough_updated": mat_rough_updated}

    fh_prim = fh_mesh["primitives"][0]
    b_prim = body_mesh["primitives"][0]
    if "POSITION" not in fh_prim["attributes"] or "NORMAL" not in fh_prim["attributes"]:
        return {"applied": False, "reason": "missing_fh_pos_or_normal", "mat_rough_updated": mat_rough_updated}
    if "POSITION" not in b_prim["attributes"] or "NORMAL" not in b_prim["attributes"]:
        return {"applied": False, "reason": "missing_skin_pos_or_normal", "mat_rough_updated": mat_rough_updated}

    fh_pos = glb_ops.read_accessor_raw(g, buf, fh_prim["attributes"]["POSITION"]).astype(np.float64)
    fh_nrm = glb_ops.read_accessor_raw(g, buf, fh_prim["attributes"]["NORMAL"]).astype(np.float64)
    sk_pos = glb_ops.read_accessor_raw(g, buf, b_prim["attributes"]["POSITION"]).astype(np.float64)
    sk_nrm = glb_ops.read_accessor_raw(g, buf, b_prim["attributes"]["NORMAL"]).astype(np.float64)
    if len(fh_pos) == 0 or len(sk_pos) == 0:
        return {"applied": False, "reason": "empty_mesh", "mat_rough_updated": mat_rough_updated}

    _, nn_idx = cKDTree(sk_pos).query(fh_pos, k=1, workers=-1)
    n_skin = sk_nrm[nn_idx]
    # Keep card normal oriented in the same hemisphere as the outward skin normal before blending
    flip = np.sum(fh_nrm * n_skin, axis=1) < 0.0
    fh_nrm_aligned = np.where(flip[:, None], -fh_nrm, fh_nrm)

    # Add gentle cylindrical cross-ribbon curvature across each 4-vertex whisker card's narrow width
    cyl = np.zeros_like(fh_nrm_aligned)
    if len(fh_pos) % 4 == 0:
        qpos = fh_pos.reshape(-1, 4, 3)
        qcen = qpos.mean(axis=1, keepdims=True)
        e01 = qpos[:, 1] - qpos[:, 0]
        e03 = qpos[:, 3] - qpos[:, 0]
        use_01 = np.linalg.norm(e01, axis=1) <= np.linalg.norm(e03, axis=1)
        w_vec = np.where(use_01[:, None], e01, e03)
        w_len = np.maximum(np.linalg.norm(w_vec, axis=1, keepdims=True), 1e-8)
        w_dir = w_vec / w_len
        # Project each vertex offset from quad center onto narrow width axis -> sign in [-1, +1]
        side_s = np.einsum("nvc,nc->nv", qpos - qcen, w_dir)
        side_s /= np.maximum(np.abs(side_s).max(axis=1, keepdims=True), 1e-8)
        cyl = (0.22 * side_s[:, :, None] * w_dir[:, None, :]).reshape(-1, 3)

    blended = 0.76 * n_skin + 0.24 * fh_nrm_aligned + cyl
    blended /= np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-8)
    n_new = blended.astype(np.float32)

    fh_prim["attributes"]["NORMAL"] = glb_ops.append_accessor(
        g, buf, n_new, acc_type="VEC3", component_type=5126, with_minmax=False
    )

    tan_updated = False
    if "TANGENT" in fh_prim["attributes"]:
        tan_raw = glb_ops.read_accessor_raw(g, buf, fh_prim["attributes"]["TANGENT"]).astype(np.float64)
        if tan_raw.ndim == 2 and tan_raw.shape[1] == 4 and len(tan_raw) == len(n_new):
            t3 = tan_raw[:, :3] - np.sum(tan_raw[:, :3] * blended, axis=1, keepdims=True) * blended
            t_len = np.linalg.norm(t3, axis=1, keepdims=True)
            t_ok = t_len[:, 0] > 1e-6
            t_out = np.zeros_like(t3)
            t_out[t_ok] = t3[t_ok] / t_len[t_ok]
            if not np.all(t_ok):
                fallback = np.cross(blended[~t_ok], np.array([0.0, 1.0, 0.0]))
                fb_l = np.linalg.norm(fallback, axis=1, keepdims=True)
                t_out[~t_ok] = fallback / np.maximum(fb_l, 1e-8)
            tan_new = np.concatenate([t_out, tan_raw[:, 3:4]], axis=1).astype(np.float32)
            fh_prim["attributes"]["TANGENT"] = glb_ops.append_accessor(
                g, buf, tan_new, acc_type="VEC4", component_type=5126, with_minmax=False
            )
            tan_updated = True

    return {
        "applied": True,
        "verts": len(n_new),
        "flipped_aligned": int(flip.sum()),
        "tangents_reorthonormalized": tan_updated,
        "mat_rough_updated": mat_rough_updated,
    }


def upgrade_eyebrow_atlas_feathered_hairs(
    size: tuple[int, int] = (1024, 256),
    *,
    brow_rgb_srgb: tuple[float, float, float] = (0.18, 0.14, 0.11),
    seed: int = 2027,
) -> tuple[bytes, str, dict[str, Any]]:
    """Synthesize a dense, coherent anatomical-flow ~2,400-hair eyebrow shell atlas with natural
    herringbone spine convergence, zero 45-deg crisscross diamond gaps, and strict 0.0 4-border fade."""
    w, h = int(size[0]), int(size[1])
    rng = np.random.default_rng(int(seed))
    alpha_acc = np.zeros((h, w), dtype=np.float32)
    color_num = np.zeros((h, w, 3), dtype=np.float32)
    base_rgb = np.array(brow_rgb_srgb, dtype=np.float32)

    # Soft central follicular spine under-layer (prevents bare-skin holes inside the continuous brow shell
    # while feathering organically to 0.0 along the medial head, upper/lower margins, and lateral tail)
    u_grid = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    v_grid = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    arch_env_u = np.clip((u_grid - 0.06) / 0.18, 0.0, 1.0) * np.clip((0.94 - u_grid) / 0.24, 0.0, 1.0)
    spine_half_w = 0.21 * (0.68 + 0.32 * np.sin(np.pi * np.clip(u_grid, 0.0, 1.0)))
    spine_env = np.exp(-0.5 * ((v_grid - 0.50) / np.maximum(spine_half_w, 0.06)) ** 2) * arch_env_u
    alpha_acc += (0.24 * spine_env).astype(np.float32)
    color_num += (0.24 * spine_env)[..., None] * (base_rgb * 0.92)[None, None, :]

    n_hairs = 2400
    for _ in range(n_hairs):
        # Concentrate core hairs across brow body with soft feathered taper at head & tail
        u0 = float(rng.uniform(0.04, 0.90))
        local_half_v = 0.23 * (0.62 + 0.38 * math.sin(math.pi * min(max(u0, 0.0), 1.0)))
        v0 = float(np.clip(rng.normal(0.50, local_half_v * 0.68), 0.10, 0.90))
        len_u = float(rng.uniform(0.036, 0.086))
        # Coherent anatomical herringbone flow: upper & lower hairs converge smoothly toward central brow spine
        # with gentle arch sweep and tiny angular variance (eliminates 45-deg crisscross diamond mesh bands!)
        tilt_v = 0.24 * (0.50 - v0) + 0.06 * (0.45 - u0) + float(rng.normal(0.0, 0.022))
        u1 = float(np.clip(u0 + len_u, 0.04, 0.96))
        v1 = float(np.clip(v0 + tilt_v, 0.08, 0.92))
        um = 0.5 * (u0 + u1)
        vm = float(np.clip(0.5 * (v0 + v1) + 0.05 * (0.50 - v0), 0.08, 0.92))

        tone = float(rng.uniform(0.62, 1.24))
        warm_j = np.array([rng.uniform(-0.022, 0.022), rng.uniform(-0.016, 0.016), rng.uniform(-0.022, 0.016)], dtype=np.float32)
        h_rgb = np.clip(base_rgb * tone + warm_j, 0.03, 0.66)
        # Edge/head/tail hairs are finer & softer for natural feathering
        edge_d = abs(v0 - 0.50) / max(local_half_v, 0.08)
        peak_a = float(rng.uniform(0.28, 0.58)) * float(np.clip(1.12 - 0.35 * edge_d, 0.45, 1.0))
        n_segs = 8
        pts_px = []
        for s in range(n_segs + 1):
            t = s / n_segs
            xt = (1 - t) ** 2 * u0 + 2 * (1 - t) * t * um + t**2 * u1
            yt = (1 - t) ** 2 * v0 + 2 * (1 - t) * t * vm + t**2 * v1
            pts_px.append((round(xt * (w - 1)), round(yt * (h - 1))))
        for s in range(n_segs):
            tm = (s + 0.5) / n_segs
            taper = math.sin(math.pi * tm) ** 0.78
            seg_a = peak_a * taper
            p0, p1 = pts_px[s], pts_px[s + 1]
            x_min = max(0, min(p0[0], p1[0]) - 2)
            x_max = min(w, max(p0[0], p1[0]) + 3)
            y_min = max(0, min(p0[1], p1[1]) - 2)
            y_max = min(h, max(p0[1], p1[1]) + 3)
            if x_max <= x_min or y_max <= y_min:
                continue
            patch = np.zeros((y_max - y_min, x_max - x_min), dtype=np.float32)
            cv2.line(
                patch,
                (p0[0] - x_min, p0[1] - y_min),
                (p1[0] - x_min, p1[1] - y_min),
                seg_a,
                thickness=1,
                lineType=cv2.LINE_AA,
            )
            sub_a = alpha_acc[y_min:y_max, x_min:x_max]
            eff = patch * (1.0 - sub_a * 0.65)
            alpha_acc[y_min:y_max, x_min:x_max] = sub_a + eff
            color_num[y_min:y_max, x_min:x_max] += eff[..., None] * h_rgb[None, None, :]

    alpha_soft = cv2.GaussianBlur(np.clip(alpha_acc, 0.0, 0.90), (0, 0), sigmaX=0.55)
    # Hard-fade all 4 borders (6 px) to strictly 0.0 so ZERO edge/border slivers ever appear
    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    border_fade = (
        np.clip((ys - 6.0) / 14.0, 0.0, 1.0)
        * np.clip((h - 1 - 6.0 - ys) / 14.0, 0.0, 1.0)
        * np.clip((xs - 6.0) / 28.0, 0.0, 1.0)
        * np.clip((w - 1 - 6.0 - xs) / 28.0, 0.0, 1.0)
    )
    alpha_out = np.clip(alpha_soft * border_fade, 0.0, 0.88)
    rgb_out = np.where(alpha_acc[..., None] > 1e-4, color_num / np.maximum(alpha_acc[..., None], 1e-4), base_rgb[None, None, :])
    rgb_out = np.clip(rgb_out, 0.0, 1.0)
    rgba_u8 = np.clip(np.round(np.concatenate([rgb_out, alpha_out[..., None]], axis=-1) * 255.0), 0, 255).astype(np.uint8)
    return _encode_png(rgba_u8, "RGBA"), "image/png", {
        "feathered_hairs": n_hairs,
        "brow_rgb_srgb": [round(float(c), 3) for c in brow_rgb_srgb],
        "max_alpha": round(float(alpha_out.max()), 3),
        "coherent_herringbone_flow": True,
    }


def upgrade_eyelash_atlas_tapered_hairs(raw_bytes: bytes, *, seed: int = 2027) -> tuple[bytes, str, dict[str, Any]]:
    """Soften blunt eyelash card tip cutoffs with staggered per-column fiber lengths & quadratic distal tip taper."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    alpha = arr[..., 3]
    # Detect which vertical edge is the root (higher mean alpha) vs tip
    top_mean = float(alpha[: max(1, h // 4)].mean())
    bot_mean = float(alpha[h - max(1, h // 4) :].mean())
    tip_at_top = top_mean <= bot_mean

    rng = np.random.default_rng(int(seed) + 91)
    # Create staggered organic lash-tip length curve across horizontal columns (0.64..0.96 of height)
    n_knots = max(32, w // 6)
    knot_len = rng.uniform(0.64, 0.96, size=(1, n_knots)).astype(np.float32)
    # Add fine individual-lash micro-stagger
    fine_len = rng.uniform(0.86, 1.0, size=(1, w)).astype(np.float32)
    col_len = cv2.resize(knot_len, (w, 1), interpolation=cv2.INTER_LINEAR) * fine_len

    # Normalized distance from root (0.0 at root -> 1.0 at tip edge)
    v_norm = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None] if tip_at_top else np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    # Smooth quadratic tip taper reaching strictly 0.0 at each lash's staggered distal tip + 4 px hard tip margin
    tip_t = np.clip((col_len - v_norm) / np.maximum(col_len * 0.42, 0.12), 0.0, 1.0)
    tip_taper = (tip_t**1.65).astype(np.float32)
    ys = np.arange(h, dtype=np.float32)[:, None]
    tip_margin = np.clip((ys - 4.0) / 8.0, 0.0, 1.0) if tip_at_top else np.clip((h - 1 - 4.0 - ys) / 8.0, 0.0, 1.0)
    xs = np.arange(w, dtype=np.float32)[None, :]
    side_fade = np.clip((xs - 2.0) / 6.0, 0.0, 1.0) * np.clip((w - 1 - 2.0 - xs) / 6.0, 0.0, 1.0)

    arr_out = arr.copy()
    arr_out[..., 3] = np.clip(alpha * tip_taper * tip_margin * side_fade, 0.0, 1.0)
    out_u8 = np.clip(np.round(arr_out * 255.0), 0, 255).astype(np.uint8)
    return _encode_png(out_u8, "RGBA"), "image/png", {
        "tapered_lashes": True,
        "tip_at_top": tip_at_top,
        "mean_alpha_before": round(float(alpha.mean()), 4),
        "mean_alpha_after": round(float(arr_out[..., 3].mean()), 4),
    }


def realign_misplaced_brow_cards_to_supraorbital_arch(
    v_skin_zup: np.ndarray,
    uv_skin: np.ndarray,
    alb_srgb: np.ndarray,
    v_brow_zup: np.ndarray,
    cornea_l_zup: np.ndarray,
    cornea_r_zup: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Detect eyebrow cards misplaced onto the upper eyelid (`brow_z < cornea_z_max + 4.5 mm`) and shift onto the supraorbital brow arch."""
    vb = np.asarray(v_brow_zup, dtype=np.float64).copy()
    vs = np.asarray(v_skin_zup, dtype=np.float64)
    uv = np.asarray(uv_skin, dtype=np.float64)
    h, w = alb_srgb.shape[:2]

    cornea_z_max = max(float(cornea_l_zup[:, 2].max()), float(cornea_r_zup[:, 2].max()))
    cornea_y_min = min(float(cornea_l_zup[:, 1].min()), float(cornea_r_zup[:, 1].min()))

    # Sample reference forehead skin color well above the brow arch
    fore_m = (
        (np.abs(vs[:, 0]) <= 0.055)
        & (vs[:, 2] >= cornea_z_max + 0.018)
        & (vs[:, 2] <= cornea_z_max + 0.034)
        & (vs[:, 1] <= cornea_y_min + 0.038)
    )
    if fore_m.sum() < 12:
        return vb.astype(np.float32), {"shifted": False, "reason": "insufficient_forehead_samples"}
    fx = np.clip(np.round((uv[fore_m, 0] % 1.0) * (w - 1)).astype(np.int32), 0, w - 1)
    fy = np.clip(np.round((uv[fore_m, 1] % 1.0) * (h - 1)).astype(np.int32), 0, h - 1)
    fore_rgb = np.median(alb_srgb[fy, fx], axis=0).astype(np.float32)

    shifts: dict[str, Any] = {}
    any_shifted = False
    for side, h_mask in (("left", vb[:, 0] > 0.0), ("right", vb[:, 0] <= 0.0)):
        if not h_mask.any():
            continue
        brow_z_mean = float(vb[h_mask, 2].mean())
        if brow_z_mean >= cornea_z_max + 0.0045:
            shifts[side] = {"shifted": False, "brow_z_mean": round(brow_z_mean, 4), "cornea_z_max": round(cornea_z_max, 4)}
            continue

        # Restrict candidate scoring to the clean medial-central supraorbital zone (12..62% along brow width)
        # so lateral dark eyeshadow is NEVER sampled, and compute a uniform rigid (dy, dz) lift per side so the
        # eyebrow ribbon keeps 100% of its flat face-on orientation (zero edge-on lateral twisting!).
        ax_side = np.abs(vb[h_mask, 0])
        ax_lo = max(0.008, float(np.percentile(ax_side, 12)))
        ax_hi = max(ax_lo + 0.008, float(np.percentile(ax_side, 62)))
        side_sign_ok = (vs[:, 0] > 0.0) if side == "left" else (vs[:, 0] <= 0.0)
        cand_m = (
            side_sign_ok
            & (np.abs(vs[:, 0]) >= ax_lo)
            & (np.abs(vs[:, 0]) <= ax_hi)
            & (vs[:, 2] >= cornea_z_max + 0.005)
            & (vs[:, 2] <= cornea_z_max + 0.018)
            & (vs[:, 1] <= cornea_y_min + 0.036)
        )
        if cand_m.sum() < 16:
            shifts[side] = {"shifted": False, "reason": "insufficient_arch_candidates"}
            continue
        cx = np.clip(np.round((uv[cand_m, 0] % 1.0) * (w - 1)).astype(np.int32), 0, w - 1)
        cy = np.clip(np.round((uv[cand_m, 1] % 1.0) * (h - 1)).astype(np.int32), 0, h - 1)
        c_rgb = alb_srgb[cy, cx]
        score = np.linalg.norm(c_rgb - fore_rgb[None, :], axis=1) + 0.6 * np.maximum(0.0, float(fore_rgb.mean()) - c_rgb.mean(axis=1))
        c_pos = vs[cand_m]
        top_all = score >= np.percentile(score, 80)
        tgt_y_med = float(np.median(c_pos[top_all, 1]))
        tgt_z_med = float(np.median(c_pos[top_all, 2]))

        m_sub = h_mask & (np.abs(vb[:, 0]) >= ax_lo) & (np.abs(vb[:, 0]) <= ax_hi)
        if not np.any(m_sub):
            m_sub = h_mask
        cur_y_med = float(np.median(vb[m_sub, 1]))
        cur_z_med = float(np.median(vb[m_sub, 2]))
        dy = float(np.clip(tgt_y_med - cur_y_med, -0.005, 0.003))
        dz = float(np.clip(tgt_z_med - cur_z_med, 0.004, 0.015))
        vb[h_mask, 1] += dy
        vb[h_mask, 2] += dz
        any_shifted = True
        shifts[side] = {
            "shifted": True,
            "brow_z_before": round(brow_z_mean, 4),
            "brow_z_after": round(float(vb[h_mask, 2].mean()), 4),
            "mean_dz_mm": round(dz * 1000.0, 2),
        }

    return vb.astype(np.float32), {"shifted": any_shifted, "sides": shifts}


def attach_clamp_to_edge_hair_samplers(g: dict[str, Any]) -> int:
    """Assign an explicit CLAMP_TO_EDGE glTF sampler to all eyebrow, eyelash, and facial_hair textures."""
    samplers = g.setdefault("samplers", [])
    clamp_idx = None
    for si, s in enumerate(samplers):
        if s.get("wrapS") == 33071 and s.get("wrapT") == 33071 and s.get("magFilter") == 9729:
            clamp_idx = si
            break
    if clamp_idx is None:
        clamp_idx = len(samplers)
        samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071})

    updated = 0
    hair_tokens = ("eyebrow", "eyelash", "facial_hair", "beard", "stubble")
    for mat in g.get("materials", []):
        mname = str(mat.get("name") or "").lower()
        if not any(tok in mname for tok in hair_tokens):
            continue
        bct = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if isinstance(bct, dict) and isinstance(bct.get("index"), int):
            ti = int(bct["index"])
            if 0 <= ti < len(g.get("textures", [])):
                g["textures"][ti]["sampler"] = clamp_idx
                updated += 1
    return updated


def project_recessed_eyelash_tips(
    v_lash_local: np.ndarray,
    uv_lash: np.ndarray,
    cornea_l_local: np.ndarray,
    cornea_r_local: np.ndarray,
    *,
    forward_axis_local: np.ndarray,
    up_axis_local: np.ndarray,
    extend_m: float = 0.0018,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Gently extend recessed eyelash card tips outward along forward + subtle curl while locking roots 100%."""
    v = np.asarray(v_lash_local, dtype=np.float64).copy()
    uv = np.asarray(uv_lash, dtype=np.float64)
    fwd = np.asarray(forward_axis_local, dtype=np.float64)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    up = np.asarray(up_axis_local, dtype=np.float64)
    up /= max(float(np.linalg.norm(up)), 1e-8)

    cornea_all = np.vstack([np.asarray(cornea_l_local, dtype=np.float64), np.asarray(cornea_r_local, dtype=np.float64)])
    cornea_fwd_max = float((cornea_all @ fwd).max())
    lash_fwd_max = float((v @ fwd).max())
    reach_m = lash_fwd_max - cornea_fwd_max
    if reach_m >= 0.0070:
        return v.astype(np.float32), {"extended": False, "reach_before_mm": round(reach_m * 1000.0, 3)}

    # Determine whether tips are at v -> 0 or v -> 1 by checking which UV end sits more forward along `fwd`
    fwd_proj = v @ fwd
    hi_v_fwd = float(fwd_proj[uv[:, 1] > 0.65].mean()) if (uv[:, 1] > 0.65).any() else 0.0
    lo_v_fwd = float(fwd_proj[uv[:, 1] < 0.35].mean()) if (uv[:, 1] < 0.35).any() else 0.0
    tip_is_low_v = lo_v_fwd >= hi_v_fwd
    tip_t = np.clip((0.62 - uv[:, 1]) / 0.62, 0.0, 1.0) if tip_is_low_v else np.clip((uv[:, 1] - 0.38) / 0.62, 0.0, 1.0)
    tip_w = (tip_t**1.45)[:, None]

    # Separate upper vs lower lashes by eye-cornea center along `up`
    eye_up_mid = float((cornea_all @ up).mean())
    is_upper = ((v @ up) >= eye_up_mid)[:, None]
    curl = np.where(is_upper, 0.00055, -0.00025) * tip_w * up[None, :]
    v += tip_w * float(extend_m) * fwd[None, :] + curl
    new_reach_m = float((v @ fwd).max()) - cornea_fwd_max
    return v.astype(np.float32), {
        "extended": True,
        "tip_is_low_v": tip_is_low_v,
        "reach_before_mm": round(reach_m * 1000.0, 3),
        "reach_after_mm": round(new_reach_m * 1000.0, 3),
    }


def _append_sparse_vec3_accessor(g: dict[str, Any], buf: bytearray, arr: np.ndarray, tol: float = 1e-9) -> int:
    """Append a sparse float32 VEC3 accessor (only rows with |delta| > tol) onto `(g, buf)`."""
    data = np.asarray(arr, dtype=np.float32)
    idx = np.nonzero(np.abs(data).max(axis=1) > tol)[0].astype(np.uint32)
    if len(idx) == 0:
        idx = np.zeros(1, dtype=np.uint32)
    views: list[int] = []
    for payload in (idx.tobytes(), np.ascontiguousarray(data[idx]).tobytes()):
        buf.extend(b"\x00" * ((-len(buf)) % 4))
        views.append(len(g["bufferViews"]))
        g["bufferViews"].append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(payload)})
        buf.extend(payload)
    g["buffers"][0]["byteLength"] = len(buf)
    g["accessors"].append(
        {
            "componentType": 5126,
            "type": "VEC3",
            "count": len(data),
            "min": [float(x) for x in data.min(axis=0)],
            "max": [float(x) for x in data.max(axis=0)],
            "sparse": {
                "count": len(idx),
                "indices": {"bufferView": views[0], "componentType": 5125},
                "values": {"bufferView": views[1]},
            },
        }
    )
    return len(g["accessors"]) - 1


def prune_non_anatomical_secondary_morphs(
    g: dict[str, Any],
    buf: bytearray,
    glb_ops: Any,
    *,
    facial_hair_upper_face_tol_m: float = 0.00065,
    aux_dead_tol_m: float = 0.00005,
) -> dict[str, Any]:
    """Prune upper-orbital RBF-leakage morphs on facial_hair and dead <0.05 mm targets on brows/lashes/tearlines.

    Never touches the head skin mesh (all 67 ARKit facial controls remain 100% intact across LOD0..4).
    """
    upper_prefixes = ("eyeblink", "eyelook", "eyewide", "brow")
    pruned: dict[str, Any] = {}
    for m in g.get("meshes", []):
        mname = str(m.get("name") or "")
        nl = mname.lower()
        is_fh = any(tok in nl for tok in ("facial_hair", "beard", "stubble"))
        is_aux = any(tok in nl for tok in ("eyebrow", "eyelash", "tearline"))
        if not (is_fh or is_aux):
            continue
        prim = m["primitives"][0]
        targets = prim.get("targets") or []
        if not targets:
            continue
        tnames = list((m.get("extras") or {}).get("targetNames") or [f"t{i}" for i in range(len(targets))])
        keep_t, keep_n, dropped = [], [], []
        for t, nm in zip(targets, tnames, strict=True):
            if "POSITION" not in t:
                continue
            d = glb_ops.read_accessor_raw(g, buf, t["POSITION"]).astype(np.float32)
            mx = float(np.linalg.norm(d, axis=1).max())
            nml = nm.lower()
            if is_fh and any(nml.startswith(pf) for pf in upper_prefixes) and mx < facial_hair_upper_face_tol_m:
                dropped.append((nm, round(mx * 1000.0, 3)))
                continue
            if is_aux and mx < aux_dead_tol_m:
                dropped.append((nm, round(mx * 1000.0, 3)))
                continue
            keep_t.append(t)
            keep_n.append(nm)
        if dropped:
            prim["targets"] = keep_t
            m.setdefault("extras", {})["targetNames"] = keep_n
            if "weights" in m:
                m["weights"] = [0.0] * len(keep_t)
            pruned[mname] = {"before": len(targets), "after": len(keep_t), "dropped": dropped}
    return pruned


def backfill_sparse_mustache_philtrum_cards(
    g: dict[str, Any],
    buf: bytearray,
    glb_ops: Any,
    sc: Any,
    W: Any,
    body_posed_zup: np.ndarray,
    head_neck_mask: np.ndarray,
    a05_mod: Any,
    *,
    seed: int = 2027,
) -> dict[str, Any]:
    """Repair unilateral or central sparse mustache gaps on bearded subjects by mirroring adjacent rooted philtrum cards."""
    fh_sc = next((p for p in sc.prims if any(tok in p.mesh_name.lower() for tok in ("facial_hair", "beard", "stubble"))), None)
    fh_mesh = next(
        (m for m in g.get("meshes", []) if any(tok in str(m.get("name", "")).lower() for tok in ("facial_hair", "beard", "stubble"))),
        None,
    )
    if fh_sc is None or fh_mesh is None or a05_mod is None:
        return {"applied": False, "reason": "no_facial_hair_mesh"}

    prim = fh_mesh["primitives"][0]
    attrs = prim.get("attributes", {})
    if "POSITION" not in attrs or "indices" not in prim:
        return {"applied": False, "reason": "missing_position_or_indices"}

    pos_local = glb_ops.read_accessor_raw(g, buf, attrs["POSITION"]).astype(np.float64)
    if len(pos_local) != len(fh_sc.positions) or len(pos_local) % 4 != 0:
        return {"applied": False, "reason": "not_quad_card_layout"}

    faces = glb_ops.read_accessor_raw(g, buf, prim["indices"]).astype(np.int64).reshape(-1, 3)
    if len(faces) != (len(pos_local) // 4) * 2:
        return {"applied": False, "reason": "non_2tri_per_card"}

    v_fh_zup = sc.posed(fh_sc, {}, _world=W)
    v_hn = np.asarray(body_posed_zup, dtype=np.float64)[np.asarray(head_neck_mask, dtype=bool)]
    if len(v_hn) < 100:
        return {"applied": False, "reason": "empty_head_neck_mask"}
    z_top = float(v_hn[:, 2].max())
    y_front = float(v_hn[:, 1].min())

    # Identify 4-vertex quad cards in the anterior upper-lip mustache philtrum band
    n_cards = len(pos_local) // 4
    card_v = v_fh_zup.reshape(n_cards, 4, 3)
    card_c = card_v.mean(axis=1)
    phil_band = (
        (np.abs(card_c[:, 0]) <= 0.024)
        & (card_c[:, 2] >= z_top - 0.172)
        & (card_c[:, 2] <= z_top - 0.146)
        & (card_c[:, 1] <= y_front + 0.042)
    )
    if int(phil_band.sum()) < 20:
        return {"applied": False, "reason": "insufficient_philtrum_cards"}

    # Split anterior philtrum into 8 narrow x-strips [-24mm..+24mm] to locate sparse gaps vs contralateral mirror
    x_edges = np.linspace(-0.024, 0.024, 9)
    counts = [int((phil_band & (card_c[:, 0] >= x_edges[i]) & (card_c[:, 0] < x_edges[i + 1])).sum()) for i in range(8)]
    src_cards_list: list[np.ndarray] = []
    mirror_flags: list[bool] = []
    # Check each pair of mirrored bins (i vs 7-i); backfill sparse bin from denser mirror bin!
    for i in range(4):
        j = 7 - i
        ci, cj = counts[i], counts[j]
        hi = max(ci, cj)
        if hi < 8:
            continue
        if ci < int(0.65 * cj):
            donor = np.nonzero(phil_band & (card_c[:, 0] >= x_edges[j]) & (card_c[:, 0] < x_edges[j + 1]))[0]
            need = min(len(donor), max(1, cj - ci))
            src_cards_list.append(donor[:need])
            mirror_flags.append(True)
        elif cj < int(0.65 * ci):
            donor = np.nonzero(phil_band & (card_c[:, 0] >= x_edges[i]) & (card_c[:, 0] < x_edges[i + 1]))[0]
            need = min(len(donor), max(1, ci - cj))
            src_cards_list.append(donor[:need])
            mirror_flags.append(True)

    # Also ensure central philtrum core (|x| <= 0.010 m) has density comparable to lateral mustache flanks (0.010..0.022 m)
    center_m = phil_band & (np.abs(card_c[:, 0]) <= 0.010)
    flank_l = phil_band & (card_c[:, 0] > 0.010) & (card_c[:, 0] <= 0.022)
    flank_r = phil_band & (card_c[:, 0] >= -0.022) & (card_c[:, 0] < -0.010)
    center_dens = int(center_m.sum()) / 0.020
    flank_dens = max(int(flank_l.sum()), int(flank_r.sum())) / 0.012
    added_center = 0
    rng = np.random.default_rng(int(seed) + 77)

    skin_tree = cKDTree(v_hn)
    R_l2w, c_l, c_w, _ = a05_mod.fit_rigid_kabsch(pos_local, v_fh_zup)
    R_w2l = R_l2w.T

    new_card_verts_zup: list[np.ndarray] = []
    donor_vert_indices: list[np.ndarray] = []

    for donor_ids, do_mirror in zip(src_cards_list, mirror_flags, strict=True):
        for cid in donor_ids:
            v4 = card_v[cid].copy()
            if do_mirror:
                v4[:, 0] = -v4[:, 0]
            # Snap card centroid onto local skin surface so mirrored card sits strictly rooted on skin
            c_old = v4.mean(axis=0)
            _, si = skin_tree.query(c_old)
            s_pt = v_hn[int(si)]
            # Keep original outward offset (~0.4 mm) from skin
            v4 = v4 + (s_pt - c_old)[None, :] + np.array([rng.normal(0, 0.0004), -0.00035, rng.normal(0, 0.0004)])
            new_card_verts_zup.append(v4)
            donor_vert_indices.append(np.arange(cid * 4, cid * 4 + 4, dtype=np.int64))

    if center_dens < 0.78 * flank_dens and flank_dens > 500:
        # Clone & shift flank/existing philtrum cards across the sparse central philtrum (especially left-of-center x in [0.000..0.011])
        donor_pool = np.nonzero(phil_band)[0]
        target_add = min(420, max(60, int((0.82 * flank_dens - center_dens) * 0.020)))
        if len(donor_pool) > 0:
            picks = rng.choice(donor_pool, size=target_add, replace=True)
            for cid in picks:
                v4 = card_v[cid].copy()
                c_old = v4.mean(axis=0)
                tx = float(rng.uniform(-0.006, 0.012))
                tz = float(rng.uniform(z_top - 0.168, z_top - 0.149))
                q_pt = np.array([tx, y_front - 0.01, tz], dtype=np.float64)
                _, si = skin_tree.query(q_pt)
                s_pt = v_hn[int(si)]
                v4 = v4 + (s_pt - c_old)[None, :] + np.array([0.0, -0.00035, 0.0])
                new_card_verts_zup.append(v4)
                donor_vert_indices.append(np.arange(cid * 4, cid * 4 + 4, dtype=np.int64))
                added_center += 1

    if not new_card_verts_zup:
        return {"applied": False, "bin_counts": counts, "reason": "philtrum_density_balanced"}

    n_add_cards = len(new_card_verts_zup)
    add_zup = np.vstack(new_card_verts_zup)  # (n_add_cards*4, 3)
    add_local = ((add_zup - c_w[None, :]) @ R_w2l.T + c_l[None, :]).astype(np.float32)
    donor_vidx = np.concatenate(donor_vert_indices)

    # Nearest existing facial_hair vertex for skinning weights & morph target transfer
    fh_tree = cKDTree(v_fh_zup)
    _, nn_fh = fh_tree.query(add_zup, k=1, workers=-1)

    new_pos = np.vstack([pos_local.astype(np.float32), add_local])
    prim["attributes"]["POSITION"] = glb_ops.append_accessor(
        g, buf, new_pos, acc_type="VEC3", component_type=5126, with_minmax=True
    )

    # Copy all remaining vertex attributes cleanly (NORMAL/TANGENT/TEXCOORD_0/COLOR_0 from donor; JOINTS/WEIGHTS from nearest spatial vert)
    for attr_name, acc_i in list(attrs.items()):
        if attr_name == "POSITION":
            continue
        acc = g["accessors"][acc_i]
        raw_arr = glb_ops.read_accessor_raw(g, buf, acc_i)
        src_idx = nn_fh if attr_name in ("JOINTS_0", "WEIGHTS_0") else donor_vidx
        ext = raw_arr[src_idx].copy()
        if attr_name == "COLOR_0":
            # Ensure added philtrum hairs carry clean warm median philtrum keratin color
            ct = int(acc["componentType"])
            scale = 65535.0 if ct == 5123 else (255.0 if ct == 5121 else 1.0)
            phil_v = np.nonzero(phil_band)[0]
            phil_v_flat = (phil_v[:, None] * 4 + np.arange(4)[None, :]).ravel()
            p_rgb = raw_arr[phil_v_flat, :3].astype(np.float32) / scale
            warm_score = (p_rgb[:, 0] - p_rgb[:, 2]) / np.maximum(p_rgb[:, 0], 1e-4)
            good_p = warm_score >= np.percentile(warm_score, 40)
            med_c = np.median(p_rgb[good_p], axis=0) if good_p.any() else np.median(p_rgb, axis=0)
            jit = rng.uniform(0.86, 1.10, size=(len(ext), 1)).astype(np.float32)
            col_f = np.clip(med_c[None, :] * jit, 0.05, 0.85)
            if ct == 5126:
                ext[:, :3] = col_f
            elif ct == 5123:
                ext[:, :3] = np.clip(np.round(col_f * 65535.0), 0, 65535).astype(np.uint16)
            elif ct == 5121:
                ext[:, :3] = np.clip(np.round(col_f * 255.0), 0, 255).astype(np.uint8)
        merged = np.concatenate([raw_arr, ext], axis=0)
        prim["attributes"][attr_name] = glb_ops.append_accessor(
            g,
            buf,
            merged,
            acc_type=str(acc["type"]),
            component_type=int(acc["componentType"]),
            normalized=bool(acc.get("normalized", False)),
            with_minmax=False,
        )

    # Append matching quad-card triangle indices
    base_v = len(pos_local)
    add_f = np.empty((n_add_cards * 2, 3), dtype=np.uint32)
    c_idx = np.arange(n_add_cards, dtype=np.uint32) * 4 + base_v
    add_f[0::2, 0] = c_idx + 0
    add_f[0::2, 1] = c_idx + 1
    add_f[0::2, 2] = c_idx + 2
    add_f[1::2, 0] = c_idx + 0
    add_f[1::2, 1] = c_idx + 2
    add_f[1::2, 2] = c_idx + 3
    all_faces = np.vstack([faces.astype(np.uint32), add_f])
    prim["indices"] = glb_ops.append_accessor(g, buf, all_faces.ravel(), acc_type="SCALAR", component_type=5125, with_minmax=True)

    # Transfer every morph target delta onto added philtrum vertices from nearest spatial beard vertex
    for t in prim.get("targets") or []:
        if "POSITION" not in t:
            continue
        d_old = glb_ops.read_accessor_raw(g, buf, t["POSITION"]).astype(np.float32)
        d_ext = d_old[nn_fh]
        d_new = np.vstack([d_old, d_ext])
        t["POSITION"] = _append_sparse_vec3_accessor(g, buf, d_new, tol=1e-7)

    return {
        "applied": True,
        "bin_counts_before": counts,
        "added_cards": n_add_cards,
        "added_center_cards": added_center,
    }


def clean_baked_brow_and_eyelid_lash_spokes_uv(
    alb_srgb: np.ndarray,
    v_skin_zup: np.ndarray,
    faces: np.ndarray,
    uv_skin: np.ndarray,
    cornea_l_zup: np.ndarray,
    cornea_r_zup: np.ndarray,
    *,
    has_3d_brows: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remove baked ghost painted eyebrows and radial photo-lash spokes on pre-baked GLB skin albedos.

    General-purpose, adapter-agnostic (Vitruvian & MPFB2):
      1. Rasterizes 3D anterior head positions onto glTF TEXCOORD_0 UV space and runs OKLab
         `suppress_baked_eyebrows_uv` (`dz in [0.26..0.60*ipd]`, preserving upper-lid eyeshadow `dz <= 0.25*ipd`).
      2. Within the movable upper/lower eyelid apron surrounding each cornea (`r_xy in [0.10..0.46*ipd]`,
         `dz in [-0.26..+0.27*ipd]`), removes narrow dark radial eyelash-spoke streaks via luminance-aware
         morphological closing + color-preserving reconstruction so closed blinks never display radial spokes
         while keeping eyeshadow hue and natural crease shading intact.
    """
    alb = np.clip(np.asarray(alb_srgb, dtype=np.float32), 0.0, 1.0)
    h, w = alb.shape[:2]
    ws = min(h, w, 1024)
    cl = np.asarray(cornea_l_zup, dtype=np.float64).mean(axis=0)
    cr = np.asarray(cornea_r_zup, dtype=np.float64).mean(axis=0)
    em = 0.5 * (cl + cr)
    ipd = max(float(np.linalg.norm(cl - cr)), 0.056)

    v = np.asarray(v_skin_zup, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(uv_skin, dtype=np.float64)

    # Restrict UV rasterization strictly to anterior upper-face/eyelid/forehead triangles
    fc = v[f].mean(axis=1)
    roi_tri = (
        (np.abs(fc[:, 0] - em[0]) <= 1.35 * ipd)
        & (fc[:, 2] >= em[2] - 0.55 * ipd)
        & (fc[:, 2] <= em[2] + 1.35 * ipd)
        & (fc[:, 1] <= em[1] + 0.55 * ipd)
    )
    sel_f = f[roi_tri]
    if len(sel_f) == 0:
        return alb, {"applied": False, "reason": "empty_orbital_roi"}

    pos_grid = np.zeros((ws, ws, 3), dtype=np.float32)
    valid_grid = np.zeros((ws, ws), dtype=bool)
    uv_px = np.empty((len(v), 2), dtype=np.float32)
    uv_px[:, 0] = np.clip((uv[:, 0] % 1.0) * (ws - 1), 0.0, ws - 1)
    uv_px[:, 1] = np.clip((uv[:, 1] % 1.0) * (ws - 1), 0.0, ws - 1)

    for tri in sel_f:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        p0, p1, p2 = uv_px[i0], uv_px[i1], uv_px[i2]
        if max(abs(p0[0] - p1[0]), abs(p1[0] - p2[0]), abs(p2[0] - p0[0])) > 0.25 * ws:
            continue
        x0 = max(0, math.floor(min(p0[0], p1[0], p2[0])))
        x1 = min(ws - 1, math.ceil(max(p0[0], p1[0], p2[0])))
        y0 = max(0, math.floor(min(p0[1], p1[1], p2[1])))
        y1 = min(ws - 1, math.ceil(max(p0[1], p1[1], p2[1])))
        den = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(float(den)) < 1e-5:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float32)
        ys = np.arange(y0, y1 + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((p1[1] - p2[1]) * (gx - p2[0]) + (p2[0] - p1[0]) * (gy - p2[1])) / den
        w1 = ((p2[1] - p0[1]) * (gx - p2[0]) + (p0[0] - p2[0]) * (gy - p2[1])) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not inside.any():
            continue
        yy, xx = np.nonzero(inside)
        pos_grid[y0 + yy, x0 + xx] = (
            w0[inside, None] * v[i0] + w1[inside, None] * v[i1] + w2[inside, None] * v[i2]
        ).astype(np.float32)
        valid_grid[y0 + yy, x0 + xx] = True

    if int(valid_grid.sum()) < 128:
        return alb, {"applied": False, "reason": "insufficient_uv_coverage"}

    eye_sockets = {"left": {"center": cl.tolist()}, "right": {"center": cr.tolist()}}
    hw_grid = valid_grid.astype(np.float32)

    # 1. Adapter-agnostic OKLab baked-eyebrow suppression (runs at working res or full res cleanly)
    alb_work = cv2.resize(alb, (ws, ws), interpolation=cv2.INTER_AREA) if ws != w else alb
    alb_no_brow_w, brow_rep = suppress_baked_eyebrows_uv(
        alb_work,
        pos_grid,
        hw_grid,
        valid_grid,
        valid_grid,
        eye_sockets,
        suppression_strength=0.92,
        has_3d_brows=has_3d_brows,
    )
    if ws != w:
        delta_brow = cv2.resize(alb_no_brow_w - alb_work, (w, h), interpolation=cv2.INTER_LINEAR)
        alb_out = np.clip(alb + delta_brow, 0.0, 1.0).astype(np.float32)
    else:
        alb_out = alb_no_brow_w.copy()

    # 2. Movable eyelid radial photo-lash spoke & inner-margin stamp suppression (strictly inside eyelid apron)
    lid_mask_w = np.zeros((ws, ws), dtype=np.float32)
    margin_mask_w = np.zeros((ws, ws), dtype=np.float32)
    upper_lid_w = np.zeros((ws, ws), dtype=np.float32)
    deep_sock_w = np.zeros((ws, ws), dtype=bool)
    for c_eye in (cl, cr):
        dx = (pos_grid[..., 0] - float(c_eye[0])) / ipd
        dz = (pos_grid[..., 2] - float(c_eye[2])) / ipd
        dy = (pos_grid[..., 1] - float(c_eye[1])) / ipd
        # Elliptical movable upper & lower eyelid band around eye center (excludes brow ridge dz > 0.27*ipd!)
        r_ell = np.hypot(dx / 0.38, (dz - 0.01) / 0.25)
        in_lid = valid_grid & (r_ell <= 1.08) & (dy <= 0.22) & (dz >= -0.25) & (dz <= 0.265)
        w_el = np.clip((1.08 - r_ell) / 0.22, 0.0, 1.0) * np.clip((0.265 - dz) / 0.045, 0.0, 1.0)
        lid_mask_w = np.maximum(lid_mask_w, np.where(in_lid, w_el, 0.0).astype(np.float32))
        in_mrg = in_lid & (np.abs(dz) <= 0.13) & (np.abs(dx) <= 0.35)
        w_mrg = w_el * np.clip((0.13 - np.abs(dz)) / 0.035, 0.0, 1.0)
        margin_mask_w = np.maximum(margin_mask_w, np.where(in_mrg, w_mrg, 0.0).astype(np.float32))
        in_up = in_lid & (dz >= 0.00) & (dz <= 0.23)
        w_up = w_el * np.clip(dz / 0.035, 0.0, 1.0) * np.clip((0.23 - dz) / 0.040, 0.0, 1.0)
        upper_lid_w = np.maximum(upper_lid_w, np.where(in_up, w_up, 0.0).astype(np.float32))
        deep_sock_w |= in_lid & (dy > 0.14)

    spoke_repaired_px = 0
    if float(lid_mask_w.max()) > 0.15:
        sig_l = max(1.5, ws / 420.0)
        sig_m = max(1.2, ws / 460.0)
        val_f_w = valid_grid.astype(np.float32)
        den_l = np.maximum(cv2.GaussianBlur(val_f_w, (0, 0), sigmaX=sig_l), 1e-4)
        den_m = np.maximum(cv2.GaussianBlur(val_f_w, (0, 0), sigmaX=sig_m), 1e-4)
        lid_mask_w = np.where(valid_grid, np.clip(cv2.GaussianBlur(lid_mask_w, (0, 0), sigmaX=sig_l) / den_l, 0.0, 1.0), 0.0)
        margin_mask_w = np.where(valid_grid, np.clip(cv2.GaussianBlur(margin_mask_w, (0, 0), sigmaX=sig_m) / den_m, 0.0, 1.0), 0.0)
        upper_lid_w = np.where(valid_grid, np.clip(cv2.GaussianBlur(upper_lid_w, (0, 0), sigmaX=sig_l) / den_l, 0.0, 1.0), 0.0)
        lid_mask = cv2.resize(lid_mask_w, (w, h), interpolation=cv2.INTER_LINEAR) if ws != w else lid_mask_w
        margin_mask = cv2.resize(margin_mask_w, (w, h), interpolation=cv2.INTER_LINEAR) if ws != w else margin_mask_w
        upper_lid = cv2.resize(upper_lid_w, (w, h), interpolation=cv2.INTER_LINEAR) if ws != w else upper_lid_w
        val_full = (
            (cv2.resize(valid_grid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0)
            if ws != w
            else valid_grid
        )
        deep_sock = (
            (cv2.resize(deep_sock_w.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0)
            if ws != w
            else deep_sock_w
        )

        lum_cur = (0.2126 * alb_out[..., 0] + 0.7152 * alb_out[..., 1] + 0.0722 * alb_out[..., 2]).astype(np.float32)
        in_lid_f = val_full & (lid_mask > 0.20)
        p45_lid = float(np.percentile(lum_cur[in_lid_f], 45)) if int(in_lid_f.sum()) >= 32 else 0.45
        clean_lid = (in_lid_f & (~deep_sock) & (lum_cur >= p45_lid * 0.96)).astype(np.float32)
        if float(clean_lid.sum()) < 32.0:
            clean_lid = in_lid_f.astype(np.float32)
        sig_fill = max(6.0, float(w) / 160.0)
        fill_num = cv2.GaussianBlur(alb_out * clean_lid[..., None], (0, 0), sigmaX=sig_fill)
        fill_den = cv2.GaussianBlur(clean_lid, (0, 0), sigmaX=sig_fill)[..., None]
        clean_med = np.median(alb_out[clean_lid > 0.5], axis=0).astype(np.float32) if np.any(clean_lid > 0.5) else np.array([0.5, 0.4, 0.35], dtype=np.float32)
        lid_fill = np.where(fill_den > 1e-3, fill_num / np.maximum(fill_den, 1e-3), clean_med[None, None, :]).astype(np.float32)

        # Pre-fill adjacent eye-socket UV hole (`~val_full`), deep socket, and extreme dark inner-margin pixels
        # BEFORE morphological closing so dark lash stamps on the margin NEVER bridge into the dark UV hole!
        pre_hole = (~val_full) | deep_sock | ((margin_mask > 0.12) & (lum_cur < p45_lid * 0.80))
        alb_prefill = np.where(pre_hole[..., None], lid_fill, alb_out).astype(np.float32)
        lum_prefill = (
            0.2126 * alb_prefill[..., 0] + 0.7152 * alb_prefill[..., 1] + 0.0722 * alb_prefill[..., 2]
        ).astype(np.float32)

        # Wide morphological closing (~37 px at 4K) catches crisp photo-lash spokes, angular margin stamps & soft shadows
        k_close = max(17, round(w / 110.0) | 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
        lum_closed = cv2.morphologyEx(lum_prefill, cv2.MORPH_CLOSE, kern)
        dark_deficit = np.clip(lum_closed - lum_cur, 0.0, 1.0)
        spoke_w = np.clip((dark_deficit - 0.006) / 0.036, 0.0, 1.0) * lid_mask
        mrg_boost = np.clip((dark_deficit - 0.014) / 0.022, 0.0, 1.0) * margin_mask
        spoke_raw = np.clip(np.maximum(spoke_w, mrg_boost), 0.0, 1.0)
        sig_s = max(1.0, w / 1024.0)
        val_ff = val_full.astype(np.float32)
        den_s = np.maximum(cv2.GaussianBlur(val_ff, (0, 0), sigmaX=sig_s), 1e-4)
        spoke_w = np.where(val_full, np.clip(cv2.GaussianBlur(spoke_raw, (0, 0), sigmaX=sig_s) / den_s, 0.0, 1.0), 0.0)
        spoke_w = np.maximum(spoke_w, mrg_boost)
        rgb_closed = np.stack(
            [cv2.morphologyEx(alb_prefill[..., c], cv2.MORPH_CLOSE, kern) for c in range(3)],
            axis=-1,
        )
        rgb_clean = cv2.GaussianBlur(rgb_closed, (0, 0), sigmaX=max(1.0, w / 1024.0))
        spoke_repaired_px = int((spoke_w > 0.12).sum())
        if spoke_repaired_px > 0:
            blend = np.clip(spoke_w * 0.96, 0.0, 0.96)[..., None]
            alb_out = np.clip(alb_out * (1.0 - blend) + rgb_clean * blend, 0.0, 1.0).astype(np.float32)
        # Anisotropic horizontal-along-lid smoothing strictly on the movable upper-lid fold removes broad vertical
        # ghosted lash shadows while keeping the vertical eyeshadow gradient & upper crease crisp!
        if float(upper_lid.max()) > 0.10:
            alb_safe = np.where(val_full[..., None], alb_out, lid_fill).astype(np.float32)
            rgb_h_smooth = cv2.GaussianBlur(
                alb_safe,
                (0, 0),
                sigmaX=max(3.0, w / 160.0),
                sigmaY=max(0.8, w / 1200.0),
            )
            u_blend = np.clip(upper_lid * 0.60, 0.0, 0.60)[..., None]
            alb_out = np.clip(alb_out * (1.0 - u_blend) + rgb_h_smooth * u_blend, 0.0, 1.0).astype(np.float32)

    return alb_out, {
        "applied": True,
        "brow_suppression": brow_rep,
        "eyelid_spoke_repaired_px": spoke_repaired_px,
    }


def prune_isolated_upper_cheek_stray_whisker_cards(
    g: dict[str, Any],
    buf: bytearray,
    glb_ops: Any,
    sc: Any,
    W: Any,
    body_posed_zup: np.ndarray,
    head_neck_mask: np.ndarray,
    a05_mod: Any,
) -> dict[str, Any]:
    """Prune sparse isolated upper-malar stray facial_hair cards that form visible parallel rows on bare cheeks.

    Preserves 100% of dense beard, mustache, chin, and sideburn cards; removes only isolated anterior
    upper-cheek outlier cards sitting high on the bare cheekbone (`z > z_eye - 0.042`) with low local density.
    """
    fh_sc = next((p for p in sc.prims if any(tok in p.mesh_name.lower() for tok in ("facial_hair", "beard", "stubble"))), None)
    fh_mesh = next(
        (m for m in g.get("meshes", []) if any(tok in str(m.get("name", "")).lower() for tok in ("facial_hair", "beard", "stubble"))),
        None,
    )
    cor_l = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and "left" in p.mesh_name.lower()), None)
    cor_r = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and "right" in p.mesh_name.lower()), None)
    if fh_sc is None or fh_mesh is None or cor_l is None or cor_r is None or a05_mod is None:
        return {"applied": False, "reason": "missing_fh_or_eyes"}

    prim = fh_mesh["primitives"][0]
    attrs = prim.get("attributes", {})
    if "POSITION" not in attrs or "indices" not in prim:
        return {"applied": False, "reason": "missing_position_or_indices"}

    pos_local = glb_ops.read_accessor_raw(g, buf, attrs["POSITION"]).astype(np.float64)
    if len(pos_local) % 4 != 0 or len(pos_local) < 400:
        return {"applied": False, "reason": "not_quad_card_layout"}
    n_cards = len(pos_local) // 4
    faces = glb_ops.read_accessor_raw(g, buf, prim["indices"]).astype(np.int64).reshape(-1, 3)
    if len(faces) != n_cards * 2:
        return {"applied": False, "reason": "non_2tri_per_card"}

    # Map current `pos_local` into Z-up world frame using exact Kabsch transform from original `fh_sc`
    v_fh_orig_zup = sc.posed(fh_sc, {}, _world=W)
    n_orig = min(len(fh_sc.positions), len(pos_local))
    R_l2w, c_l, c_w, _ = a05_mod.fit_rigid_kabsch(pos_local[:n_orig], v_fh_orig_zup[:n_orig])
    v_fh_zup = (pos_local - c_l[None, :]) @ R_l2w.T + c_w[None, :]
    card_c = v_fh_zup.reshape(n_cards, 4, 3).mean(axis=1)

    cl_c = sc.posed(cor_l, {}, _world=W).mean(axis=0)
    cr_c = sc.posed(cor_r, {}, _world=W).mean(axis=0)
    em = 0.5 * (cl_c + cr_c)
    ipd = max(float(np.linalg.norm(cl_c - cr_c)), 0.056)

    # Anterior upper malar cheek zone (excludes sideburns behind `dy > 0.36*ipd` and dense lower cheek/mustache)
    adx = np.abs(card_c[:, 0] - em[0])
    dy = card_c[:, 1] - em[1]
    dz = card_c[:, 2] - em[2]
    in_upper_malar = (adx >= 0.28 * ipd) & (adx <= 1.08 * ipd) & (dy <= 0.34 * ipd) & (dz >= -0.78 * ipd)
    if not np.any(in_upper_malar):
        return {"applied": False, "reason": "no_upper_malar_cards"}

    # Measure local 3D card density within 8.5 mm radius around candidate upper-malar cards
    tree = cKDTree(card_c)
    cand_ids = np.nonzero(in_upper_malar)[0]
    neigh_lists = tree.query_ball_point(card_c[cand_ids], r=0.0085, workers=-1)
    dens = np.array([len(nb) for nb in neigh_lists], dtype=np.int32)

    # Remove sparse isolated upper-cheek strays (density < 28 cards in 8.5 mm sphere, or any card above dz > -0.45*ipd on front cheek)
    drop_local = (dens < 28) | ((dz[cand_ids] > -0.46 * ipd) & (dy[cand_ids] < 0.24 * ipd))
    drop_cards = cand_ids[drop_local]
    if len(drop_cards) == 0 or len(drop_cards) >= int(n_cards * 0.25):
        return {"applied": False, "reason": "no_outliers_or_safety_cap", "candidate_drop": len(drop_cards)}

    keep_card_mask = np.ones(n_cards, dtype=bool)
    keep_card_mask[drop_cards] = False
    keep_cards = np.nonzero(keep_card_mask)[0]
    keep_verts = (keep_cards[:, None] * 4 + np.arange(4)[None, :]).ravel()

    # Rebuild vertex attributes cleanly
    for attr_name, acc_i in list(attrs.items()):
        acc = g["accessors"][acc_i]
        arr = glb_ops.read_accessor_raw(g, buf, acc_i)
        sub = arr[keep_verts]
        prim["attributes"][attr_name] = glb_ops.append_accessor(
            g,
            buf,
            sub,
            acc_type=str(acc["type"]),
            component_type=int(acc["componentType"]),
            normalized=bool(acc.get("normalized", False)),
            with_minmax=(attr_name == "POSITION"),
        )

    # Rebuild quad-card indices cleanly
    n_keep = len(keep_cards)
    new_f = np.empty((n_keep * 2, 3), dtype=np.uint32)
    c_i = np.arange(n_keep, dtype=np.uint32) * 4
    new_f[0::2, 0] = c_i + 0
    new_f[0::2, 1] = c_i + 1
    new_f[0::2, 2] = c_i + 2
    new_f[1::2, 0] = c_i + 0
    new_f[1::2, 1] = c_i + 2
    new_f[1::2, 2] = c_i + 3
    prim["indices"] = glb_ops.append_accessor(g, buf, new_f.ravel(), acc_type="SCALAR", component_type=5125, with_minmax=True)

    # Subset every morph target delta identically
    for t in prim.get("targets") or []:
        if "POSITION" not in t:
            continue
        d_old = glb_ops.read_accessor_raw(g, buf, t["POSITION"]).astype(np.float32)
        t["POSITION"] = _append_sparse_vec3_accessor(g, buf, d_old[keep_verts], tol=1e-7)

    return {
        "applied": True,
        "cards_before": n_cards,
        "cards_after": n_keep,
        "pruned_upper_cheek_strays": len(drop_cards),
    }


def refine_oral_papilla_and_tongue_contour(
    g: dict[str, Any],
    buf: bytearray,
    glb_ops: Any,
    sc: Any,
    W: Any,
    a05_mod: Any,
) -> dict[str, Any]:
    """Eliminate lower-incisor dark cervical diastema wedge and exaggerated two-lobe dorsal tongue cleft.

    Preserves exact SE(3) rigid dental arch targets (`dental_nonrigid_mm <= 0.001 mm`) and recomputes
    smooth area-weighted tongue normals so open-mouth renders read naturally.
    """
    if a05_mod is None:
        return {"applied": False, "reason": "no_a05_mod"}

    diag: dict[str, Any] = {"papilla_lifted_verts": 0, "tongue_cleft_relaxed": False}

    # 1. Lift recessed anterior mandibular gingival papilla into lower-incisor cervical embrasure (closes central dark wedge)
    lt_mesh = next((m for m in g.get("meshes", []) if (m.get("extras") or {}).get("moppet_oral_part") == "mandibular_teeth"), None)
    lg_mesh = next((m for m in g.get("meshes", []) if (m.get("extras") or {}).get("moppet_oral_part") == "mandibular_gums"), None)
    lt_sc = next((p for p in sc.prims if (p.extras or {}).get("moppet_oral_part") == "mandibular_teeth"), None)
    lg_sc = next((p for p in sc.prims if (p.extras or {}).get("moppet_oral_part") == "mandibular_gums"), None)

    if lt_mesh is not None and lg_mesh is not None and lt_sc is not None and lg_sc is not None:
        lt_p = lt_mesh["primitives"][0]
        lg_p = lg_mesh["primitives"][0]
        v_lt_loc = glb_ops.read_accessor_raw(g, buf, lt_p["attributes"]["POSITION"]).astype(np.float64)
        v_lg_loc = glb_ops.read_accessor_raw(g, buf, lg_p["attributes"]["POSITION"]).astype(np.float64)
        if len(v_lt_loc) == len(lt_sc.positions) and len(v_lg_loc) == len(lg_sc.positions):
            v_lt_w = sc.posed(lt_sc, {}, _world=W)
            v_lg_w = sc.posed(lg_sc, {}, _world=W)
            R_lg, _, _, _ = a05_mod.fit_rigid_kabsch(v_lg_loc, v_lg_w)

            ant_lt = v_lt_w[(np.abs(v_lt_w[:, 0]) < 0.012) & (v_lt_w[:, 1] < float(np.percentile(v_lt_w[:, 1], 30)))]
            if len(ant_lt) >= 16:
                incisal_z = float(np.percentile(ant_lt[:, 2], 95))
                ant_y = float(np.percentile(ant_lt[:, 1], 25))
                # Anterior labial/interdental crest of lower gums (`|x| < 12 mm`, near front teeth)
                in_crest = (
                    (np.abs(v_lg_w[:, 0]) <= 0.0125)
                    & (v_lg_w[:, 1] <= ant_y + 0.0085)
                    & (v_lg_w[:, 2] >= incisal_z - 0.0075)
                    & (v_lg_w[:, 2] <= incisal_z - 0.0018)
                )
                if np.any(in_crest):
                    # Peak lift at midline central-incisor embrasure (`|x| < 2.2 mm`), tapering smoothly laterally
                    x_c = v_lg_w[in_crest, 0]
                    mid_w = np.exp(-((x_c / 0.0032) ** 2)) + 0.45 * np.exp(-(((np.abs(x_c) - 0.0052) / 0.0022) ** 2))
                    z_frac = np.clip((v_lg_w[in_crest, 2] - (incisal_z - 0.0075)) / 0.0050, 0.0, 1.0)
                    dz_lift = np.minimum(0.0021 * mid_w * z_frac, np.maximum(0.0, (incisal_z - 0.0024) - v_lg_w[in_crest, 2]))
                    v_lg_w_new = v_lg_w.copy()
                    v_lg_w_new[in_crest, 2] += dz_lift
                    delta_w = v_lg_w_new - v_lg_w
                    v_lg_loc_new = (v_lg_loc + delta_w @ R_lg).astype(np.float32)
                    lg_p["attributes"]["POSITION"] = glb_ops.append_accessor(
                        g, buf, v_lg_loc_new, acc_type="VEC3", component_type=5126, with_minmax=True
                    )
                    # Re-project lower-gum targets from rigid mandibular_teeth SE(3) transforms so rigidity stays 0.000 mm!
                    lt_names = list((lt_mesh.get("extras") or {}).get("targetNames") or [])
                    lg_names = list((lg_mesh.get("extras") or {}).get("targetNames") or [])
                    lt_t_map = {
                        nm: glb_ops.read_accessor_raw(g, buf, t["POSITION"]).astype(np.float64)
                        for nm, t in zip(lt_names, lt_p.get("targets") or [], strict=True)
                        if "POSITION" in t
                    }
                    p_new = v_lg_loc_new.astype(np.float64)
                    for ti, nm in enumerate(lg_names):
                        if nm in lt_t_map and ti < len(lg_p.get("targets") or []):
                            R_k, c_p, c_q, _ = a05_mod.fit_rigid_kabsch(v_lt_loc, v_lt_loc + lt_t_map[nm])
                            d_g_rigid = ((p_new - c_p) @ R_k.T + c_q - p_new).astype(np.float32)
                            lg_p["targets"][ti]["POSITION"] = glb_ops.append_accessor(
                                g, buf, d_g_rigid, acc_type="VEC3", component_type=5126, with_minmax=True
                            )
                    diag["papilla_lifted_verts"] = int(in_crest.sum())

    # 2. Relax exaggerated two-lobe dorsal midline tongue cleft into a smooth anatomical single-organ dome
    tg_mesh = next((m for m in g.get("meshes", []) if (m.get("extras") or {}).get("moppet_oral_part") == "tongue"), None)
    if tg_mesh is not None:
        tg_p = tg_mesh["primitives"][0]
        v_tg_loc = glb_ops.read_accessor_raw(g, buf, tg_p["attributes"]["POSITION"]).astype(np.float64)
        f_tg = glb_ops.read_accessor_raw(g, buf, tg_p["indices"]).astype(np.int64).reshape(-1, 3)
        tg_sc = next((p for p in sc.prims if (p.extras or {}).get("moppet_oral_part") == "tongue" or "tongue" in p.mesh_name.lower()), None)
        if tg_sc is not None and len(v_tg_loc) > 32:
            if len(v_tg_loc) == len(tg_sc.positions):
                v_tg_w = sc.posed(tg_sc, {}, _world=W)
                R_tg, _, _, _ = a05_mod.fit_rigid_kabsch(v_tg_loc, v_tg_w)
            else:
                # Subdivided tongue on Vela: derive rigid frame from original unsubdivided tongue_sc
                p0_t = tg_sc.positions.astype(np.float64)
                w0_t = sc.posed(tg_sc, {}, _world=W)
                R_tg, c_l_t, c_w_t, _ = a05_mod.fit_rigid_kabsch(p0_t, w0_t)
                v_tg_w = (v_tg_loc - c_l_t[None, :]) @ R_tg.T + c_w_t[None, :]

            z_mid = float(np.median(v_tg_w[:, 2]))
            z_max = float(v_tg_w[:, 2].max())
            y_min = float(v_tg_w[:, 1].min())
            y_max = float(v_tg_w[:, 1].max())
            front_dorsal = (v_tg_w[:, 2] > z_mid + 0.25 * (z_max - z_mid)) & (v_tg_w[:, 1] < y_min + 0.65 * (y_max - y_min))
            mid_sel = front_dorsal & (np.abs(v_tg_w[:, 0]) < 0.0028)
            lat_sel = front_dorsal & (np.abs(v_tg_w[:, 0]) >= 0.0050) & (np.abs(v_tg_w[:, 0]) <= 0.0110)
            if mid_sel.any() and lat_sel.any():
                cleft_depth_m = float(np.percentile(v_tg_w[lat_sel, 2], 85) - np.percentile(v_tg_w[mid_sel, 2], 85))
                if cleft_depth_m > 0.00045:
                    t_dorsal = np.clip((v_tg_w[:, 2] - z_mid) / max(z_max - z_mid, 1e-4), 0.0, 1.0)
                    t_ap = np.sin(np.clip((v_tg_w[:, 1] - y_min) / max(y_max - y_min, 1e-4), 0.0, 1.0) * np.pi)
                    x_t = v_tg_w[:, 0]
                    # Fill 75% of narrow midline trench & gently flatten side peaks into one smooth convex tongue dorsum
                    fill_z = (
                        0.00105 * np.exp(-((x_t / 0.0036) ** 2))
                        - 0.00035 * np.exp(-(((np.abs(x_t) - 0.0070) / 0.0040) ** 2))
                    ) * t_dorsal * t_ap
                    delta_w = np.zeros_like(v_tg_w)
                    delta_w[:, 2] = fill_z
                    v_tg_new = (v_tg_loc + delta_w @ R_tg).astype(np.float32)
                    tg_p["attributes"]["POSITION"] = glb_ops.append_accessor(
                        g, buf, v_tg_new, acc_type="VEC3", component_type=5126, with_minmax=True
                    )
                    if "NORMAL" in tg_p["attributes"]:
                        new_n = compute_vertex_normals(v_tg_new, f_tg.astype(np.int32))
                        tg_p["attributes"]["NORMAL"] = glb_ops.append_accessor(
                            g, buf, new_n, acc_type="VEC3", component_type=5126, with_minmax=False
                        )
                    diag["tongue_cleft_relaxed"] = True
                    diag["cleft_depth_before_mm"] = round(cleft_depth_m * 1000.0, 3)

    return {"applied": bool(diag["papilla_lifted_verts"] > 0 or diag["tongue_cleft_relaxed"]), **diag}


def de_ladder_stacked_eyebrow_shells(
    brow_verts: np.ndarray,
    brow_faces: np.ndarray,
    brow_uvs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Collapse multi-shell vertical eyebrow staircase rungs (e.g. 6 stacked identical ribbons) into one interleaved volumetric arch.

    Aligns each stacked shell's tangential curve to the per-side median arch (eliminating 6 discrete
    horizontal ladder steps) and applies subtle per-shell UV phase stagger (`du_k`) so hairs interleave
    organically while keeping 100% of vertices and `conformal_pin_brow_cards_to_skin` root gaps intact.
    """
    from moppet.aaa2027.v4 import geom_metrics as gm

    bv = np.asarray(brow_verts, dtype=np.float64).copy()
    bf = np.asarray(brow_faces, dtype=np.int64)
    uv = np.asarray(brow_uvs, dtype=np.float64).copy()
    if len(bv) == 0 or len(bf) == 0:
        return bv.astype(np.float32), uv.astype(np.float32), {"applied": False, "reason": "empty"}

    comp = gm.components(bf, len(bv))
    n_comp = int(comp.max()) + 1
    if n_comp < 6:
        return bv.astype(np.float32), uv.astype(np.float32), {"applied": False, "n_components": n_comp}

    # Group components by anatomical left vs right (`x > 0` vs `x <= 0` in mesh space)
    x_mid = float(np.median(bv[:, 0]))
    side_comps: dict[str, list[np.ndarray]] = {"left": [], "right": []}
    for cid in range(n_comp):
        sel = np.nonzero(comp == cid)[0]
        if len(sel) < 8:
            continue
        side = "left" if float(bv[sel, 0].mean()) > x_mid else "right"
        side_comps[side].append(sel)

    collapsed_shells = 0
    for shells in side_comps.values():
        if len(shells) < 3:
            continue
        # Only collapse shells that have identical topology size & overlapping [0,1]^2 UVs (stacked ribbon layers)
        lens = {len(s) for s in shells}
        if len(lens) != 1:
            continue
        # Compute per-shell centroids & sort by vertical axis (or principal vertical spread axis)
        centroids = np.array([bv[s].mean(axis=0) for s in shells], dtype=np.float64)
        spread = centroids.max(axis=0) - centroids.min(axis=0)
        if float(np.linalg.norm(spread)) < 0.0012:
            continue
        # Collapse 82% of inter-shell staircase shift onto the cohesive median arch via rigid per-shell centroid shift
        med_c = np.median(centroids, axis=0)
        for k, sel in enumerate(shells):
            bv[sel] += (med_c - centroids[k]) * 0.82
            # Subtle per-shell UV horizontal phase jitter + inward V inset (<=1.0 so UV never clamps onto 0/1!)
            frac = (k / max(len(shells) - 1, 1)) - 0.5
            uv[sel, 0] = np.clip(uv[sel, 0] + frac * 0.042, 0.0, 1.0)
            v_scale = 1.0 - abs(frac) * 0.10
            uv[sel, 1] = np.clip(0.5 + (uv[sel, 1] - 0.5) * v_scale, 0.0, 1.0)
            collapsed_shells += 1

    return bv.astype(np.float32), uv.astype(np.float32), {
        "applied": collapsed_shells > 0,
        "n_components": n_comp,
        "collapsed_shells": collapsed_shells,
    }


def rotate_upper_eyelash_tips_downward_on_blink(
    g: dict[str, Any],
    buf: bytearray,
    glb_ops: Any,
    sc: Any,
    W: Any,
    a05_mod: Any,
    *,
    blink_pitch_deg: float = -48.0,
) -> dict[str, Any]:
    """Rotate upper eyelash distal tips smoothly downward during eyeBlink/eyeSquint morphs.

    Prevents upper eyelash shafts from pitching upward (+2.8 mm above their own roots) and stabbing
    through the closing upper eyelid skin crease during full blink.
    """
    if sc is None or W is None or a05_mod is None:
        return {"applied": False, "reason": "missing_scene_or_a05"}

    lash_sc = next((p for p in sc.prims if "eyelash" in p.mesh_name.lower()), None)
    lash_mesh = next((m for m in g.get("meshes", []) if "eyelash" in str(m.get("name", "")).lower()), None)
    cor_l = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and "left" in p.mesh_name.lower()), None)
    cor_r = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and "right" in p.mesh_name.lower()), None)
    if lash_sc is None or lash_mesh is None or cor_l is None or cor_r is None:
        return {"applied": False, "reason": "missing_lash_or_cornea"}

    lp = lash_mesh["primitives"][0]
    targets = lp.get("targets") or []
    tnames = list((lash_mesh.get("extras") or {}).get("targetNames") or [])
    if not targets or len(targets) != len(tnames):
        return {"applied": False, "reason": "no_lash_targets"}

    v_loc = glb_ops.read_accessor_raw(g, buf, lp["attributes"]["POSITION"]).astype(np.float64)
    uv = glb_ops.read_accessor_raw(g, buf, lp["attributes"]["TEXCOORD_0"]).astype(np.float64)
    if len(v_loc) != len(lash_sc.positions):
        return {"applied": False, "reason": "vertex_count_mismatch"}

    v_w = sc.posed(lash_sc, {}, _world=W)
    R_l2w, c_l, c_w, _ = a05_mod.fit_rigid_kabsch(v_loc, v_w)
    # Recompute current Z-up rest coordinates (incorporating any prior tip lift on `v_loc`)
    v_w_cur = (v_loc - c_l[None, :]) @ R_l2w.T + c_w[None, :]

    cor_all = np.vstack([sc.posed(cor_l, {}, _world=W), sc.posed(cor_r, {}, _world=W)])
    eye_z_mid = float(cor_all[:, 2].mean())

    # Identify root vs tip end along UV.y (tips project further forward along -Y than roots)
    hi_y = float(v_w_cur[uv[:, 1] > 0.65, 1].mean()) if (uv[:, 1] > 0.65).any() else 0.0
    lo_y = float(v_w_cur[uv[:, 1] < 0.35, 1].mean()) if (uv[:, 1] < 0.35).any() else 0.0
    tip_is_low_v = lo_y <= hi_y
    is_root = (uv[:, 1] >= 0.72) if tip_is_low_v else (uv[:, 1] <= 0.28)
    tip_t = np.clip((0.78 - uv[:, 1]) / 0.78, 0.0, 1.0) if tip_is_low_v else np.clip((uv[:, 1] - 0.22) / 0.78, 0.0, 1.0)

    is_upper = v_w_cur[:, 2] >= eye_z_mid - 0.0008
    upper_roots = is_upper & is_root
    if int(upper_roots.sum()) < 8:
        return {"applied": False, "reason": "insufficient_upper_lash_roots"}

    root_idx = np.nonzero(upper_roots)[0]
    root_tree = cKDTree(v_w_cur[root_idx])
    _, nn_r = root_tree.query(v_w_cur, k=1)
    anchor_idx = root_idx[nn_r]

    updated_targets: list[str] = []
    pitch_specs = (
        ("eyeBlinkLeft", +1.0, float(blink_pitch_deg)),
        ("eyeBlinkRight", -1.0, float(blink_pitch_deg)),
        ("eyeSquintLeft", +1.0, float(blink_pitch_deg) * 0.42),
        ("eyeSquintRight", -1.0, float(blink_pitch_deg) * 0.42),
    )
    for tname, side_sign, deg in pitch_specs:
        if tname not in tnames:
            continue
        ti = tnames.index(tname)
        slot = targets[ti]
        if "POSITION" not in slot:
            continue
        d_loc = glb_ops.read_accessor_raw(g, buf, slot["POSITION"]).astype(np.float64)
        d_w = d_loc @ R_l2w.T

        side_m = (v_w_cur[:, 0] >= 0.0) if side_sign > 0.0 else (v_w_cur[:, 0] <= 0.0)
        act_m = is_upper & side_m & (tip_t > 0.02)
        if not np.any(act_m):
            continue

        # Pitch around world +X axis: in Z-up (-Y forward, +Z up), rotating forward (0,-1,0) downward to (0,-ca,-sa)
        # gives y' = y*ca - z*sa and z' = y*sa + z*ca for a = |deg| > 0!
        r_vec = v_w_cur[act_m] - v_w_cur[anchor_idx[act_m]]
        a = abs(math.radians(deg))
        ca, sa = math.cos(a), math.sin(a)
        ry_new = r_vec[:, 1] * ca - r_vec[:, 2] * sa
        rz_new = r_vec[:, 1] * sa + r_vec[:, 2] * ca
        r_rot = np.stack([r_vec[:, 0], ry_new, rz_new], axis=-1)

        # Anchor tip displacement smoothly to its root's blink displacement + downward rotation
        d_target_w = d_w[anchor_idx[act_m]] + (r_rot - r_vec)
        blend_t = np.clip(tip_t[act_m] * 1.15, 0.0, 1.0)[:, None]
        d_w[act_m] = d_w[act_m] * (1.0 - blend_t) + d_target_w * blend_t

        d_loc_new = (d_w @ R_l2w).astype(np.float32)
        slot["POSITION"] = _append_sparse_vec3_accessor(g, buf, d_loc_new, tol=1e-7)
        updated_targets.append(tname)

    return {"applied": bool(updated_targets), "updated_targets": updated_targets, "blink_pitch_deg": float(blink_pitch_deg)}


def _compute_rest_affine(sc: Any, prim: Any, W: Any) -> tuple[np.ndarray, np.ndarray]:
    """Per-vertex affine map bind -> posed Z-up rest (`posed = A @ v + b`), standalone mirror of runtime_finalize."""
    base = sc.posed(prim, {}, _world=W)
    A = np.zeros((len(base), 3, 3), dtype=np.float64)
    pos0 = prim.positions
    try:
        for i in range(3):
            e = np.zeros(3, dtype=np.float64)
            e[i] = 1.0
            prim.positions = pos0 + e
            A[:, :, i] = sc.posed(prim, {}, _world=W) - base
    finally:
        prim.positions = pos0
    b = base - np.einsum("vij,vj->vi", A, pos0)
    return A, b


def apply_readonly_lid_solver_to_glb(glb_path: str | Path, glb_ops: Any) -> dict[str, Any]:
    """Apply Claude's `lid_solver.py` read-only onto a split head GLB to close full-blink gaps & carry eyelashes/tearlines.

    Filters `solve_pose` kwargs via `inspect.signature` so both standalone detached `main` (`cf72a67`)
    and `v4-claude-a02` (`c10a440`) run cleanly with zero edits to `src/moppet/aaa2027/v4/**`.
    """
    from moppet.aaa2027.v4 import lid_solver as ls
    from moppet.aaa2027.v4.glb_scene import load_scene

    p_glb = Path(glb_path)
    sc = load_scene(p_glb)
    W = sc.world_matrices()
    body = sc.skin_prim("body")
    if body is None:
        return {"applied": False, "reason": "no_body_prim"}

    g, raw_bin = glb_ops.read_glb(p_glb)
    buf = bytearray(raw_bin)
    node = g["nodes"][body.node_index]
    body_mesh = g["meshes"][node["mesh"]]
    body_names = list((body_mesh.get("extras") or {}).get("targetNames") or [])
    body_prim_g = next((p for p in body_mesh["primitives"] if p.get("material") == body.material_index), body_mesh["primitives"][0])

    A, b = _compute_rest_affine(sc, body, W)
    rest = np.einsum("vij,vj->vi", A, body.positions) + b
    Ainv = np.linalg.inv(A)

    solve_sig = inspect.signature(ls.solve_pose).parameters
    lid_targets = {
        "eyeBlink": "eyeBlink",
        "eyeSquint": "eyeSquint",
        "eyeWide": "eyeWide",
        "eyeLookDown": "eyeLookDown",
        "eyeLookUp": "eyeLookUp",
    }
    lid_kw_pref: dict[str, dict[str, Any]] = {
        "eyeBlink": {"taper": "outer", "canthus_taper_m": 0.0005, "zip_m": 0.002},
        "eyeSquint": {"taper": "outer", "canthus_taper_m": 0.0005},
    }

    solved_posed_by_target: dict[str, np.ndarray] = {}
    info_out: dict[str, Any] = {"replaced": [], "carried_meshes": []}
    lid_vertex_indices_by_side: dict[str, np.ndarray] = {}

    for side, suffix in (("left", "Left"), ("right", "Right")):
        cor = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and side in p.mesh_name.lower()), None)
        if cor is None:
            info_out[f"skipped_{side}"] = "no_cornea_mesh"
            continue
        gv = sc.posed(cor, {}, _world=W)
        lids = ls.find_eye_lids(rest, body.faces, gv, cor.faces, side)
        info_out[side] = lids.info
        if int(lids.info.get("front_edges", 0)) < 4:
            info_out[f"skipped_{side}"] = "insufficient_front_edges"
            continue
        lid_vertex_indices_by_side[side] = lids.region
        w_eye = ls.lid_region_weight(rest, lids)
        for pose_key, stem in lid_targets.items():
            tname = stem + suffix
            if tname not in body_names or tname not in body.targets:
                continue
            kw = {k: v for k, v in lid_kw_pref.get(pose_key, {}).items() if k in solve_sig}
            solved = ls.solve_pose(rest, lids, gv, cor.faces, ls.POSES[pose_key], **kw)
            orig_posed = np.einsum("vij,vj->vi", A, body.targets[tname])
            new_posed = orig_posed + w_eye[:, None] * (solved - orig_posed)
            new_bind = np.einsum("vij,vj->vi", Ainv, new_posed)
            slot = body_prim_g["targets"][body_names.index(tname)]
            slot["POSITION"] = _append_sparse_vec3_accessor(g, buf, new_bind, tol=1e-9)
            body.targets[tname] = new_bind
            solved_posed_by_target[tname] = new_posed
            info_out["replaced"].append(tname)

    if not info_out["replaced"]:
        return {"applied": False, **info_out}

    # Conformally carry eyelashes & tearline lid morphs from nearest solved lid-region skin vertices
    skin_tree = cKDTree(rest)
    for aux_p in sc.prims:
        nl = aux_p.mesh_name.lower()
        if not ("eyelash" in nl or "tearline" in nl):
            continue
        aux_node = g["nodes"][aux_p.node_index]
        aux_mesh = g["meshes"][aux_node["mesh"]]
        aux_names = list((aux_mesh.get("extras") or {}).get("targetNames") or [])
        aux_prim_g = aux_mesh["primitives"][0]
        if not aux_names or not aux_prim_g.get("targets"):
            continue
        A_a, _b_a = _compute_rest_affine(sc, aux_p, W)
        A_a_inv = np.linalg.inv(A_a)
        v_aux_rest = sc.posed(aux_p, {}, _world=W)
        # Anchor each eyelash/tearline vertex to its 3 nearest skin lid vertices (IDW barycentric carry)
        dists, nn = skin_tree.query(v_aux_rest, k=3, workers=-1)
        w_nn = 1.0 / np.maximum(dists, 1e-5)
        w_nn /= w_nn.sum(axis=1, keepdims=True)
        carried_n = 0
        for tname, skin_delta_posed in solved_posed_by_target.items():
            if tname not in aux_names:
                continue
            aux_delta_posed = np.einsum("vk,vkj->vj", w_nn, skin_delta_posed[nn])
            aux_delta_bind = np.einsum("vij,vj->vi", A_a_inv, aux_delta_posed)
            slot = aux_prim_g["targets"][aux_names.index(tname)]
            slot["POSITION"] = _append_sparse_vec3_accessor(g, buf, aux_delta_bind, tol=1e-9)
            carried_n += 1
        if carried_n:
            info_out["carried_meshes"].append({"mesh": aux_p.mesh_name, "targets": carried_n})

    g_out, bin_out = glb_ops.compact_glb_in_memory(g, buf)
    glb_ops.write_glb(p_glb, g_out, bin_out)
    info_out["applied"] = True
    return info_out


def apply_aaa_fidelity_glb_upgrades(
    g: dict[str, Any],
    buf: bytearray,
    glb_ops: Any,
    *,
    lod_idx: int = 0,
    sc: Any | None = None,
    W: Any | None = None,
    body_sc: Any | None = None,
    body_posed_zup: np.ndarray | None = None,
    head_neck_mask: np.ndarray | None = None,
    neck_mask: np.ndarray | None = None,
    a05_mod: Any | None = None,
    a08_mod: Any | None = None,
    override_iris_png: bytes | None = None,
    override_skin_normal_png: bytes | None = None,
    override_skin_roughness_png: bytes | None = None,
    override_pbr_packed_png: bytes | None = None,
    override_micro_normal_png: bytes | None = None,
    override_fiber_png: bytes | None = None,
    override_eyebrow_png: bytes | None = None,
    override_eyelash_png: bytes | None = None,
    max_normal_dim: int | None = None,
    max_iris_dim: int | None = None,
    max_fiber_dim: int | None = None,
    skip_philtrum_repair: bool = False,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Apply Plan V4 A11.3 general-purpose AAA visual fidelity upgrades to a glTF `(g, buf)` in-place.

    Returns `(diagnostics, artifacts_png_bytes)` where `artifacts_png_bytes` contains LOD0 upgraded PNG
    bytes (`iris_albedo`, `skin_normal`, `micro_normal`, `skin_albedo`, `fiber_atlas`) for lossless
    propagation onto lower LODs.
    """
    diag: dict[str, Any] = {"lod_idx": lod_idx}
    artifacts: dict[str, bytes] = {}
    textures = g.get("textures", [])

    # 1. Convert grayscale height maps mistakenly bound to oral `normalTexture` into positive-Z unit normals
    oral_repairs: list[dict[str, Any]] = []
    seen_oral_imgs: set[int] = set()
    for mat in g.get("materials", []):
        mname = str(mat.get("name") or "").lower()
        if not any(tok in mname for tok in ("mouth", "teeth", "gum", "tongue", "oral")):
            continue
        nt = mat.get("normalTexture")
        if not isinstance(nt, dict) or not isinstance(nt.get("index"), int):
            continue
        img_i = int(textures[int(nt["index"])]["source"])
        if img_i in seen_oral_imgs:
            continue
        seen_oral_imgs.add(img_i)
        raw, _mime = glb_ops.extract_image_bytes(g, buf, img_i)
        new_bytes, new_mime, rep = repair_oral_height_normal_map(raw)
        if rep.get("converted_from_grayscale_height"):
            glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
        oral_repairs.append({"material": mat.get("name"), "image_idx": img_i, **rep})
    diag["oral_normal_repairs"] = oral_repairs

    # 2. Upgrade iris/sclera texture with branching episcleral capillaries, warm canthus & feathered limbus
    iris_updates: list[dict[str, Any]] = []
    seen_iris_imgs: set[int] = set()
    for mat in g.get("materials", []):
        mname = str(mat.get("name") or "").lower()
        if "iris" not in mname:
            continue
        bct = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if not isinstance(bct, dict) or not isinstance(bct.get("index"), int):
            continue
        img_i = int(textures[int(bct["index"])]["source"])
        if img_i in seen_iris_imgs:
            continue
        seen_iris_imgs.add(img_i)
        if override_iris_png is not None:
            dim = max_iris_dim or (1024 if lod_idx == 0 else 512)
            new_bytes, new_mime = glb_ops.resize_image_bytes(override_iris_png, dim, fmt="PNG", mode="RGB")
            glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
            iris_updates.append({"material": mat.get("name"), "image_idx": img_i, "propagated_max_dim": dim})
        else:
            raw, _mime = glb_ops.extract_image_bytes(g, buf, img_i)
            new_bytes, new_mime, rep = upgrade_iris_sclera_vascular_texture(raw)
            glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
            if "iris_albedo" not in artifacts:
                artifacts["iris_albedo"] = new_bytes
            iris_updates.append({"material": mat.get("name"), "image_idx": img_i, **rep})
    diag["iris_sclera_upgrades"] = iris_updates

    # Precompute facial_hair root UV mask (empty on clean-shaven subjects) & lip UV mask on LOD0
    beard_uv_mask: np.ndarray | None = None
    lip_uv_mask: np.ndarray | None = None
    if lod_idx == 0 and body_sc is not None and body_posed_zup is not None and head_neck_mask is not None:
        lip_uv_mask = _build_lip_uv_mask(body_posed_zup, body_sc.faces, body_sc.uv0, head_neck_mask, (1024, 1024))
        if sc is not None and W is not None:
            fh_sc_mask = next(
                (p for p in sc.prims if any(tok in p.mesh_name.lower() for tok in ("facial_hair", "beard", "stubble"))),
                None,
            )
            if fh_sc_mask is not None:
                beard_uv_mask = _build_facial_hair_root_uv_mask(
                    body_posed_zup, body_sc.faces, body_sc.uv0, sc.posed(fh_sc_mask, {}, _world=W), (1024, 1024)
                )

    # 3. Skin normal de-worming (coherence-preserving) + cellular pores + lip pleats + TPDF dither
    skin_mat = next((m for m in g.get("materials", []) if "skin" in str(m.get("name", "")).lower()), None)
    if skin_mat is not None:
        nt = skin_mat.get("normalTexture")
        if isinstance(nt, dict) and isinstance(nt.get("index"), int):
            img_i = int(textures[int(nt["index"])]["source"])
            if override_skin_normal_png is not None:
                dim = max_normal_dim or (2048 if lod_idx == 1 else 1024 if lod_idx == 2 else 512)
                new_bytes, new_mime = glb_ops.resize_image_bytes(override_skin_normal_png, dim, fmt="PNG", mode="RGB")
                glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
                diag["skin_normal_deworm"] = {"propagated_max_dim": dim}
            else:
                raw, _mime = glb_ops.extract_image_bytes(g, buf, img_i)
                new_bytes, new_mime, rep = deworm_skin_normal_and_feather_forehead(raw, lip_uv_mask=lip_uv_mask)
                glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
                artifacts["skin_normal"] = new_bytes
                diag["skin_normal_deworm"] = rep

        mr_tex = (skin_mat.get("pbrMetallicRoughness") or {}).get("metallicRoughnessTexture")
        if isinstance(mr_tex, dict) and isinstance(mr_tex.get("index"), int):
            r_img_i = int(textures[int(mr_tex["index"])]["source"])
            if override_skin_roughness_png is not None:
                dim = max_normal_dim or (1024 if lod_idx <= 2 else 512)
                new_bytes, new_mime = glb_ops.resize_image_bytes(override_skin_roughness_png, dim, fmt="PNG", mode="RGB")
                glb_ops.replace_image_bytes(g, buf, r_img_i, new_bytes, new_mime)
                diag["skin_roughness_deworm"] = {"propagated_max_dim": dim}
            else:
                raw_r, _ = glb_ops.extract_image_bytes(g, buf, r_img_i)
                new_bytes, new_mime, r_rep = deworm_skin_roughness_map(raw_r, beard_uv_mask=beard_uv_mask)
                glb_ops.replace_image_bytes(g, buf, r_img_i, new_bytes, new_mime)
                artifacts["skin_roughness"] = new_bytes
                diag["skin_roughness_deworm"] = r_rep

        cb_aux = ((skin_mat.get("extras") or {}).get("moppet") or {}).get("aux_texture_indices") or {}
        if "pbr_packed" in cb_aux:
            pk_img_i = int(textures[int(cb_aux["pbr_packed"])]["source"])
            if override_pbr_packed_png is not None:
                dim = max_normal_dim or (1024 if lod_idx <= 1 else 512)
                new_bytes, new_mime = glb_ops.resize_image_bytes(override_pbr_packed_png, dim, fmt="PNG", mode="RGBA")
                glb_ops.replace_image_bytes(g, buf, pk_img_i, new_bytes, new_mime)
                diag["pbr_packed_beard_matte"] = {"propagated_max_dim": dim}
            elif beard_uv_mask is not None and float(beard_uv_mask.max()) > 0.05:
                raw_pk, _ = glb_ops.extract_image_bytes(g, buf, pk_img_i)
                new_bytes, new_mime, pk_rep = matte_pbr_packed_under_beard(raw_pk, beard_uv_mask)
                glb_ops.replace_image_bytes(g, buf, pk_img_i, new_bytes, new_mime)
                artifacts["pbr_packed"] = new_bytes
                diag["pbr_packed_beard_matte"] = pk_rep

        if lod_idx <= 1 and "micro_normal" in cb_aux:
            m_img_i = int(textures[int(cb_aux["micro_normal"])]["source"])
            micro_png = (
                override_micro_normal_png
                if override_micro_normal_png is not None
                else synthesize_seamless_cellular_pore_normal_png(size=512, seed=2027, strength=0.65)
            )
            glb_ops.replace_image_bytes(g, buf, m_img_i, micro_png, "image/png")
            artifacts["micro_normal"] = micro_png
            diag["cellular_micro_normal_applied"] = True

        # 4. Skin albedo mid-band worm suppression + forehead/temple feathering + philtrum cleanup + A08 re-harmonization (LOD0)
        alb_for_brow: np.ndarray | None = None
        if lod_idx == 0:
            bct = (skin_mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
            if isinstance(bct, dict) and isinstance(bct.get("index"), int):
                alb_img_i = int(textures[int(bct["index"])]["source"])
                raw_alb, _ = glb_ops.extract_image_bytes(g, buf, alb_img_i)
                alb_cur = np.asarray(Image.open(io.BytesIO(raw_alb)).convert("RGB"), dtype=np.float32) / 255.0
                alb_rep, dw_diag = deworm_skin_albedo_and_feather_forehead(alb_cur)
                diag["skin_albedo_deworm"] = dw_diag
                if (
                    not skip_philtrum_repair
                    and body_sc is not None
                    and body_posed_zup is not None
                    and head_neck_mask is not None
                ):
                    alb_rep, ph_diag = repair_philtrum_desaturated_smudge(
                        alb_rep, body_posed_zup, body_sc.faces, body_sc.uv0, head_neck_mask
                    )
                    diag["philtrum_smudge_repair"] = ph_diag
                # Sample supraorbital brow color BEFORE removing baked ghost brow pigment!
                alb_for_brow = alb_rep.copy()
                if sc is not None and W is not None and body_sc is not None and body_posed_zup is not None:
                    cl_s = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and "left" in p.mesh_name.lower()), None)
                    cr_s = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and "right" in p.mesh_name.lower()), None)
                    has_3d_b = any("eyebrow" in str(m.get("name", "")).lower() for m in g.get("meshes", []))
                    if cl_s is not None and cr_s is not None:
                        alb_rep, lid_brow_diag = clean_baked_brow_and_eyelid_lash_spokes_uv(
                            alb_rep,
                            body_posed_zup,
                            body_sc.faces,
                            body_sc.uv0,
                            sc.posed(cl_s, {}, _world=W),
                            sc.posed(cr_s, {}, _world=W),
                            has_3d_brows=has_3d_b,
                        )
                        diag["brow_and_eyelid_spoke_cleanup"] = lid_brow_diag
                if (
                    a08_mod is not None
                    and body_sc is not None
                    and body_posed_zup is not None
                    and head_neck_mask is not None
                    and neck_mask is not None
                ):
                    alb_rep, _prov, a08_re = a08_mod.harmonize_skin_uv_seams_and_nape_band(
                        body_posed_zup,
                        body_sc.faces,
                        body_sc.uv0,
                        alb_rep,
                        head_neck_mask=head_neck_mask,
                        neck_mask=neck_mask,
                        nape_iters=2,
                        seam_iters=4,
                    )
                    diag["skin_albedo_post_a08"] = a08_re.get("after")
                alb_u8 = np.clip(np.round(alb_rep * 255.0), 0, 255).astype(np.uint8)
                alb_png = _encode_png(alb_u8, "RGB")
                glb_ops.replace_image_bytes(g, buf, alb_img_i, alb_png, "image/png")
                artifacts["skin_albedo"] = alb_png

    # 5. Multi-tone fiber variation on facial hair atlas + COLOR_0 glare/shadow-floor sanitization
    fh_updates: list[dict[str, Any]] = []
    seen_fh_imgs: set[int] = set()
    for mat in g.get("materials", []):
        mname = str(mat.get("name") or "").lower()
        if not any(tok in mname for tok in ("facial_hair", "beard", "stubble")):
            continue
        bct = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if not isinstance(bct, dict) or not isinstance(bct.get("index"), int):
            continue
        img_i = int(textures[int(bct["index"])]["source"])
        if img_i in seen_fh_imgs:
            continue
        seen_fh_imgs.add(img_i)
        if override_fiber_png is not None:
            dim = max_fiber_dim or (1024 if lod_idx <= 1 else 512)
            new_bytes, new_mime = glb_ops.resize_image_bytes(override_fiber_png, dim, fmt="PNG", mode="RGBA")
            glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
            fh_updates.append({"material": mat.get("name"), "image_idx": img_i, "propagated_max_dim": dim})
        else:
            raw, _mime = glb_ops.extract_image_bytes(g, buf, img_i)
            new_bytes, new_mime, rep = upgrade_facial_hair_atlas_multitone(raw)
            glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
            artifacts["fiber_atlas"] = new_bytes
            fh_updates.append({"material": mat.get("name"), "image_idx": img_i, **rep})
    diag["facial_hair_atlas_upgrades"] = fh_updates
    if sc is not None and W is not None:
        diag["facial_hair_color0_sanitize"] = sanitize_facial_hair_vertex_colors(g, buf, glb_ops, sc, W)
        if lod_idx == 0 and body_posed_zup is not None and head_neck_mask is not None and a05_mod is not None:
            diag["philtrum_mustache_backfill"] = backfill_sparse_mustache_philtrum_cards(
                g, buf, glb_ops, sc, W, body_posed_zup, head_neck_mask, a05_mod
            )
            diag["upper_cheek_stray_prune"] = prune_isolated_upper_cheek_stray_whisker_cards(
                g, buf, glb_ops, sc, W, body_posed_zup, head_neck_mask, a05_mod
            )
            diag["oral_papilla_and_tongue"] = refine_oral_papilla_and_tongue_contour(
                g, buf, glb_ops, sc, W, a05_mod
            )

    # 5c. Tapered staggered eyelash fiber atlas (eliminates uniform blunt lash cutoff bar)
    lash_atlas_updates: list[dict[str, Any]] = []
    seen_lash_imgs: set[int] = set()
    for mat in g.get("materials", []):
        mname = str(mat.get("name") or "").lower()
        if "eyelash" not in mname and "lash" not in mname:
            continue
        bct = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if not isinstance(bct, dict) or not isinstance(bct.get("index"), int):
            continue
        img_i = int(textures[int(bct["index"])]["source"])
        if img_i in seen_lash_imgs:
            continue
        seen_lash_imgs.add(img_i)
        if override_eyelash_png is not None:
            dim = 512 if lod_idx <= 1 else 256
            new_bytes, new_mime = glb_ops.resize_image_bytes(override_eyelash_png, dim, fmt="PNG", mode="RGBA")
            glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
            lash_atlas_updates.append({"material": mat.get("name"), "image_idx": img_i, "propagated_max_dim": dim})
        else:
            raw_l, _ = glb_ops.extract_image_bytes(g, buf, img_i)
            new_bytes, new_mime, l_rep = upgrade_eyelash_atlas_tapered_hairs(raw_l)
            glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
            artifacts["eyelash_atlas"] = new_bytes
            lash_atlas_updates.append({"material": mat.get("name"), "image_idx": img_i, **l_rep})
    diag["eyelash_atlas_upgrades"] = lash_atlas_updates

    # 5d. Prune non-anatomical upper-orbital RBF-leakage morphs on facial_hair (-13.6 MiB) + dead aux morphs
    diag["secondary_morph_pruning"] = prune_non_anatomical_secondary_morphs(g, buf, glb_ops)

    # 5b. Feathered anatomical eyebrow fiber atlas (replaces harsh 5-line scratchy atlas with zero border bleed)
    brow_updates: list[dict[str, Any]] = []
    seen_brow_imgs: set[int] = set()
    for mat in g.get("materials", []):
        mname = str(mat.get("name") or "").lower()
        if "eyebrow" not in mname:
            continue
        bct = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if not isinstance(bct, dict) or not isinstance(bct.get("index"), int):
            continue
        img_i = int(textures[int(bct["index"])]["source"])
        if img_i in seen_brow_imgs:
            continue
        seen_brow_imgs.add(img_i)
        if override_eyebrow_png is not None:
            dim = 1024 if lod_idx <= 1 else 512
            new_bytes, new_mime = glb_ops.resize_image_bytes(override_eyebrow_png, dim, fmt="PNG", mode="RGBA")
            glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
            brow_updates.append({"material": mat.get("name"), "image_idx": img_i, "propagated_max_dim": dim})
        else:
            brow_rgb = (0.28, 0.22, 0.18)
            if sc is not None and W is not None and body_sc is not None and body_posed_zup is not None and alb_for_brow is not None:
                cl = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and "left" in p.mesh_name.lower()), None)
                cr = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and "right" in p.mesh_name.lower()), None)
                if cl is not None and cr is not None:
                    brow_rgb = sample_supraorbital_brow_rgb(
                        body_posed_zup,
                        body_sc.uv0,
                        alb_for_brow,
                        sc.posed(cl, {}, _world=W),
                        sc.posed(cr, {}, _world=W),
                    )
            new_bytes, new_mime, b_rep = upgrade_eyebrow_atlas_feathered_hairs(size=(1024, 256), brow_rgb_srgb=brow_rgb)
            glb_ops.replace_image_bytes(g, buf, img_i, new_bytes, new_mime)
            artifacts["eyebrow_atlas"] = new_bytes
            brow_updates.append({"material": mat.get("name"), "image_idx": img_i, **b_rep})
    diag["eyebrow_atlas_upgrades"] = brow_updates

    # 6. Gently lift recessed eyelash tips in Z-up world frame (roots 100% locked; mapped cleanly back to local)
    if sc is not None and W is not None and a05_mod is not None:
        lash_sc = next((p for p in sc.prims if "eyelash" in p.mesh_name.lower()), None)
        cor_l_sc = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and "left" in p.mesh_name.lower()), None)
        cor_r_sc = next((p for p in sc.prims if "cornea" in p.mesh_name.lower() and "right" in p.mesh_name.lower()), None)
        lash_mesh = next((m for m in g.get("meshes", []) if "eyelash" in str(m.get("name", "")).lower()), None)
        if lash_sc is not None and cor_l_sc is not None and cor_r_sc is not None and lash_mesh is not None:
            lp = lash_mesh["primitives"][0]
            v_lash_local = glb_ops.read_accessor_raw(g, buf, lp["attributes"]["POSITION"]).astype(np.float64)
            uv_lash = glb_ops.read_accessor_raw(g, buf, lp["attributes"]["TEXCOORD_0"]).astype(np.float64)
            if len(v_lash_local) == len(lash_sc.positions):
                v_lash_zup = sc.posed(lash_sc, {}, _world=W)
                cor_l_zup = sc.posed(cor_l_sc, {}, _world=W)
                cor_r_zup = sc.posed(cor_r_sc, {}, _world=W)
                v_lash_new_zup, lash_diag = project_recessed_eyelash_tips(
                    v_lash_zup,
                    uv_lash,
                    cor_l_zup,
                    cor_r_zup,
                    forward_axis_local=np.array([0.0, -1.0, 0.0], dtype=np.float64),
                    up_axis_local=np.array([0.0, 0.0, 1.0], dtype=np.float64),
                    extend_m=0.0018,
                )
                if lash_diag.get("extended"):
                    R_l2w, _, _, _ = a05_mod.fit_rigid_kabsch(v_lash_local, v_lash_zup)
                    delta_zup = v_lash_new_zup.astype(np.float64) - v_lash_zup
                    v_lash_new_local = (v_lash_local + delta_zup @ R_l2w).astype(np.float32)
                    lp["attributes"]["POSITION"] = glb_ops.append_accessor(
                        g, buf, v_lash_new_local, acc_type="VEC3", component_type=5126, with_minmax=True
                    )
                diag["eyelash_tip_lift"] = lash_diag
        diag["eyelash_blink_rotation"] = rotate_upper_eyelash_tips_downward_on_blink(
            g, buf, glb_ops, sc, W, a05_mod
        )

    # 5e. Conform facial-hair quad normals to smooth underlying skin macro-normal + cylindrical cross-width curvature
    #     (kills sharp vertical specular parting step across philtrum midline in BOTH Blender Cycles & WebGPU!)
    diag["conform_facial_hair_normals"] = conform_facial_hair_card_normals_to_skin(g, buf, glb_ops)

    # 7. Enforce explicit glTF CLAMP_TO_EDGE samplers on all eyebrow, eyelash & facial_hair cards
    diag["hair_clamp_samplers_updated"] = attach_clamp_to_edge_hair_samplers(g)
    return diag, artifacts

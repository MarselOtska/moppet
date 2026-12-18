"""G04 / G05 / G08 — Physically based digital-human PBR map synthesizer (commercial-safe CC0/first-party).

Generates independent, energy-conserving skin maps without baking shadows/AO/specular into albedo:
  1. Multi-frequency macro structural normal + 16-bit displacement (`skin_displacement_16bit.png`)
     derived from chroma-gated luminance relief (freckles/pigmentation do NOT emboss as geometry!).
  2. Region-specific anisotropic micro-pore normal map (different pore pitch/anisotropy for T-zone,
     cheeks, forehead, lips, eyelids, and neck — zero repeating tile artifacts).
  3. Ray-cast / opposite-surface geometric tissue thickness map (`skin_sss_thickness.png`) in UV space
     (thin ears & nostrils glow naturally under backlighting; thick cranium/cheeks stay opaque).
  4. Calibrated dielectric specular F0 map (`skin_specular_f0.png`, metallic = 0.0).
  5. Observed-vs-inferred UV confidence map (`skin_confidence.png`) & radiometric material metadata.
  6. Pigmentation-calibrated chromatic metric SSS radius across Fitzpatrick I..VI (R > G > B for human skin).
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

_POISSON_TILE_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def compute_fitzpatrick_sss_radius_mm(skin_srgb: tuple[float, float, float]) -> dict[str, Any]:
    """Compute physically motivated metric SSS mean-free-path radii (R, G, B) in normalized Cycles/WebGPU scale.

    - For natural human skin tones (R >= B), scattering is strictly red-dominant (hemoglobin + melanin physics):
      R_mfp > G_mfp > B_mfp, attenuating smoothly with melanin density from Fitzpatrick I to VI.
    - For explicitly non-human/stylized pigmentation (e.g. cool lavender/blue skin where B > R + 0.05),
      preserves a physically plausible hue-aligned scattering profile without imposing human pink.
    """
    r, g, b = [float(np.clip(c, 0.0, 1.0)) for c in skin_srgb]
    # Linear luminance proxy for melanin content
    lum = 0.2126 * (r ** 2.2) + 0.7152 * (g ** 2.2) + 0.0722 * (b ** 2.2)
    melanin = float(np.clip(1.0 - (lum / 0.55) ** 0.55, 0.0, 0.95))

    if b > r + 0.05:
        # Non-human / stylized cool skin (e.g. lavender humanoid)
        radius = (0.72, 0.52, 0.88)
        scale_m = 0.0068
        weight = 0.22
        skin_class = "stylized_cool_nonhuman"
    else:
        # Human dermis/epidermis scattering: red penetrates ~3-4x deeper than blue;
        # melanin in Fitzpatrick V-VI shortens optical path length naturally without turning grey/lavender.
        rad_r = float(np.clip(1.05 - 0.30 * melanin, 0.68, 1.05))
        rad_g = float(np.clip(0.38 - 0.14 * melanin, 0.20, 0.40))
        rad_b = float(np.clip(0.21 - 0.09 * melanin, 0.10, 0.24))
        radius = (round(rad_r, 4), round(rad_g, 4), round(rad_b, 4))
        scale_m = round(float(0.0085 - 0.0025 * melanin), 5)
        weight = round(float(0.32 - 0.10 * melanin), 4)
        skin_class = f"human_melanin_{melanin:.2f}"

    return {
        "skin_class": skin_class,
        "melanin_estimate": round(melanin, 4),
        "sss_radius_rgb": list(radius),
        "sss_scale_m": scale_m,
        "sss_weight": weight,
    }


def compute_geometric_thickness_uv(
    verts: np.ndarray,
    faces: np.ndarray,
    tri_uvs: np.ndarray,
    head_weight: np.ndarray,
    eye_sockets: dict[str, Any] | None,
    tex_size: int = 1024,
) -> np.ndarray:
    """Estimate physical tissue transmission thickness [0..1] (1=thin translucent ear/nostril, 0=thick cranium) in UV space.

    Uses opposite-facing nearest-surface distance along inward vertex normals (true 3D mesh geometry),
    modulated by anatomical thin-tissue priors (ears, nasal alae, eyelids, lips).
    """
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n_v = len(v)

    # Smooth outward vertex normals
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-8)

    # Probe thickness inside head+neck region via KDTree step along -vn (fast, deterministic, pure SciPy)
    hw = np.asarray(head_weight, dtype=np.float32)
    head_idx = np.flatnonzero(hw > 0.05)
    thickness_m = np.full(n_v, 0.045, dtype=np.float32)
    if len(head_idx) > 64:
        hv = v[head_idx]
        hn = vn[head_idx]
        tree = cKDTree(hv)
        # Step inward by 12 mm and measure distance to opposite-facing surface
        probes = hv - hn * 0.012
        _dists, nn = tree.query(probes, k=12)
        # Keep nearest neighbor whose normal opposes hn (dot < -0.25) -> opposite side of ear/nostril/lip!
        ndots = np.einsum("ij,ikj->ik", hn, hn[nn])
        opp_mask = ndots < -0.20
        opp_dist = np.where(opp_mask, np.linalg.norm(hv[nn] - hv[:, None, :], axis=-1), 0.08)
        min_thick = np.min(opp_dist, axis=1)
        thickness_m[head_idx] = np.clip(min_thick, 0.0025, 0.060).astype(np.float32)

    # Convert physical thickness (m) -> optical transmission [0..1]:
    #   <= 5 mm (ear pinna, nostril wing) -> ~0.92
    #   12 mm (lips, eyelids, nose tip)   -> ~0.55
    #   >= 40 mm (cranium, cheek core)    -> ~0.18
    trans_v = np.clip(np.exp(-(thickness_m - 0.003) / 0.014), 0.14, 1.0).astype(np.float32)

    # Reinforce known thin anatomical cartilages (ear pinnae, nasal alae) using eye-socket frame if available
    if eye_sockets and "left" in eye_sockets and "right" in eye_sockets:
        lc = np.asarray(eye_sockets["left"]["center"], dtype=np.float64)
        rc = np.asarray(eye_sockets["right"]["center"], dtype=np.float64)
        em = 0.5 * (lc + rc)
        ipd = max(float(np.linalg.norm(lc - rc)), 0.04)
        ears = (hw > 0.25) & (np.abs(v[:, 0]) > 0.98 * ipd) & (v[:, 2] > em[2] - 0.85 * ipd) & (v[:, 2] < em[2] + 0.35 * ipd)
        nostrils = (hw > 0.25) & (np.abs(v[:, 0]) < 0.35 * ipd) & (v[:, 2] > em[2] - 0.65 * ipd) & (v[:, 2] < em[2] - 0.30 * ipd) & (v[:, 1] < em[1] - 0.08 * ipd)
        trans_v[ears] = np.maximum(trans_v[ears], 0.88)
        trans_v[nostrils] = np.maximum(trans_v[nostrils], 0.72)

    # Rasterize per-vertex transmission into UV atlas using fast OpenCV fillConvexPoly
    res = int(tex_size)
    uv_buf = np.full((res, res), 0.22, dtype=np.float32)
    uv = np.asarray(tri_uvs, dtype=np.float32)
    tri_val = trans_v[f].mean(axis=1)
    # Sort ascending so higher-transmission thin areas are never overwritten by thick neighbors
    order = np.argsort(tri_val)
    pts_px = np.empty((len(f), 3, 2), dtype=np.int32)
    pts_px[:, :, 0] = np.clip(np.round(uv[:, :, 0] * (res - 1)), 0, res - 1).astype(np.int32)
    pts_px[:, :, 1] = np.clip(np.round((1.0 - uv[:, :, 1]) * (res - 1)), 0, res - 1).astype(np.int32)

    for idx in order:
        if hw[f[idx]].mean() < 0.05:
            continue
        cv2.fillConvexPoly(uv_buf, pts_px[idx], float(tri_val[idx]))

    uv_buf = cv2.GaussianBlur(uv_buf, (0, 0), sigmaX=max(2.0, res / 180.0))
    return np.clip(uv_buf, 0.12, 1.0).astype(np.float32)


def synthesize_macro_relief_and_displacement(
    albedo_srgb: np.ndarray,
    covered_mask: np.ndarray,
    zone_soft: np.ndarray,
    *,
    macro_strength: float = 0.55,
    age_factor: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract chroma-gated macro/secondary structural normal map + 16-bit displacement map from observed skin.

    Prevents pigment freckles/moles/eyebrows from embossing as 3D bumps by gating relief strictly where
    chrominance gradient is low relative to luminance crease depth (true skin folds, wrinkles, lip creases).
    Returns `(macro_normal_xyz [-1..1], displacement_u16 [0..65535, 32768=neutral])`.
    """
    h, _w = albedo_srgb.shape[:2]
    rgb_u8 = np.clip(albedo_srgb * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] / 255.0
    a = (lab[..., 1] - 128.0) / 128.0
    b = (lab[..., 2] - 128.0) / 128.0

    # A11.3: Fine anatomical crease bandpass + structure-tensor directional coherence gate.
    # Preserves true directional folds (forehead furrows, crow's-feet, nasolabial, lip pleats)
    # while suppressing 3-5 mm isotropic "brain-coral" mottled-albedo embossing and hard forehead cliffs!
    s_lo = max(1.0, h / 2400.0)
    s_hi = max(3.2, h / 680.0)
    l_fine = cv2.GaussianBlur(L, (0, 0), sigmaX=s_lo)
    l_broad = cv2.GaussianBlur(L, (0, 0), sigmaX=s_hi)
    band = l_fine - l_broad

    # Structure-tensor coherence in [0..1]: high on directional creases, low on isotropic noise
    bx = cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3)
    by = cv2.Sobel(band, cv2.CV_32F, 0, 1, ksize=3)
    s_ten = max(3.0, h / 340.0)
    jxx = cv2.GaussianBlur(bx * bx, (0, 0), sigmaX=s_ten)
    jyy = cv2.GaussianBlur(by * by, (0, 0), sigmaX=s_ten)
    jxy = cv2.GaussianBlur(bx * by, (0, 0), sigmaX=s_ten)
    coherence = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-8)
    aniso_gate = np.clip((coherence - 0.16) / 0.44, 0.15, 1.0).astype(np.float32)

    # Chrominance stability gate: freckles/spots/makeup have high |grad(a,b)| -> suppress embossing there!
    ga = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3) ** 2
    gb = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3) ** 2
    chroma_edge = np.sqrt(ga + gb)
    chroma_gate = np.exp(-((chroma_edge / 0.045) ** 2)).astype(np.float32)

    # Wide-feathered observed-coverage gate so forehead/temple projection boundaries NEVER form a U-shaped cliff!
    cov_u8 = (covered_mask > 0.5).astype(np.uint8)
    erode_r = max(3, round(h / 256.0))
    cov_safe = cv2.erode(cov_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1)))
    cov_soft = cv2.GaussianBlur(cov_safe.astype(np.float32), (0, 0), sigmaX=max(8.0, h / 64.0))

    # Height field in [-0.35, 0.35], gently boosted on vermilion lips (fine vertical creases) and suppressed on eyelids
    lip_boost = 1.0 + 0.35 * zone_soft[..., 1] - 0.45 * zone_soft[..., 2]
    height = np.clip(band * aniso_gate * chroma_gate * cov_soft * lip_boost * (2.2 + 0.7 * age_factor), -0.35, 0.35).astype(np.float32)

    # Convert height -> unit tangent-space normal map (+Z up, OpenGL +Y convention)
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    gain = float(np.clip(macro_strength, 0.0, 1.5)) * 4.5
    nx = -gx * gain
    ny = gy * gain  # OpenGL +Y tangent convention
    nz = np.ones_like(nx, dtype=np.float32)
    nrm = np.stack([nx, ny, nz], axis=-1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)

    disp_01 = np.clip(0.5 + height * 1.15, 0.0, 1.0)
    disp_u16 = np.round(disp_01 * 65535.0).astype(np.uint16)
    return nrm.astype(np.float32), disp_u16


def synthesize_seamless_cellular_pore_normal(
    size: int = 512,
    *,
    seed: int = 2027,
    strength: float = 0.65,
) -> np.ndarray:
    """Synthesize a seamless tileable cellular skin micro-normal (follicular pore ostia + rhomboid sulci cutis).

    Uses periodic torus Voronoi/Worley F1 & (F2 - F1) cellular fields so skin exhibits authentic
    ~0.25 mm concave follicular pores connected by fine intersecting triangular/rhomboid skin micro-grooves
    (`sulci cutis`) and subtly convex plateaus (`cristae cutis`) — zero isotropic brain-coral worms!
    Returns `(size, size, 3)` float32 unit tangent normals in `[-1, 1]` (+Z up, OpenGL +Y).
    """
    n = max(64, int(size))
    rng = np.random.default_rng(int(seed))

    def _periodic_worley(n_cells: int, jitter: float = 0.85) -> tuple[np.ndarray, np.ndarray]:
        # Jittered feature point per grid cell on [0, 1)^2 torus, queried via 3x3 tiled cKDTree
        gx = (np.arange(n_cells, dtype=np.float64) + 0.5) / n_cells
        xx, yy = np.meshgrid(gx, gx)
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        pts += (rng.random(pts.shape) - 0.5) * (jitter / n_cells)
        pts %= 1.0

        # Tile 3x3 for exact periodic wrap-around across all 4 image borders
        shifts = np.array([(dx, dy) for dx in (-1.0, 0.0, 1.0) for dy in (-1.0, 0.0, 1.0)], dtype=np.float64)
        tiled = (pts[:, None, :] + shifts[None, :, :]).reshape(-1, 2)
        tree = cKDTree(tiled)

        coords = (np.arange(n, dtype=np.float64) + 0.5) / n
        qx, qy = np.meshgrid(coords, coords)
        q = np.column_stack([qx.ravel(), qy.ravel()])
        dists, _ = tree.query(q, k=2)
        f1 = (dists[:, 0] * n_cells).reshape(n, n).astype(np.float32)
        f2 = (dists[:, 1] * n_cells).reshape(n, n).astype(np.float32)
        return f1, f2 - f1

    # 1. Primary cellular skin islands (cristae cutis plateaus separated by narrow rhomboid sulci cutis)
    f1_cell, edge_cell = _periodic_worley(26, jitter=0.82)
    sulcus_groove = -np.exp(-((edge_cell / 0.085) ** 2)).astype(np.float32) * 0.55
    plateau_dome = np.clip(1.0 - (f1_cell / 0.72) ** 2, 0.0, 1.0).astype(np.float32) * 0.30

    # 2. Secondary finer triangular micro-facets
    _f1_sub, edge_sub = _periodic_worley(52, jitter=0.88)
    fine_groove = -np.exp(-((edge_sub / 0.11) ** 2)).astype(np.float32) * 0.24

    # 3. Discrete concave follicular pore ostia (clustered at cell junctions & scattered across plateaus)
    f1_pore, _ = _periodic_worley(18, jitter=0.90)
    pore_pits = -np.exp(-((f1_pore / 0.16) ** 2)).astype(np.float32) * 0.95
    f1_pore_fine, _ = _periodic_worley(34, jitter=0.92)
    pore_pits_fine = -np.exp(-((f1_pore_fine / 0.14) ** 2)).astype(np.float32) * 0.45

    h_field = (plateau_dome + sulcus_groove + fine_groove + pore_pits + pore_pits_fine).astype(np.float32)
    # Periodic wrap-around Gaussian smoothing + periodic central differences for 100% seamless tiling
    h_pad = np.pad(h_field, 4, mode="wrap")
    h_smooth = cv2.GaussianBlur(h_pad, (0, 0), sigmaX=0.85)[4:-4, 4:-4]

    gx = 0.5 * (np.roll(h_smooth, -1, axis=1) - np.roll(h_smooth, 1, axis=1))
    gy = 0.5 * (np.roll(h_smooth, -1, axis=0) - np.roll(h_smooth, 1, axis=0))
    gain = float(np.clip(strength, 0.05, 2.0)) * 3.8
    nrm = np.stack([-gx * gain, gy * gain, np.ones_like(gx)], axis=-1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    return nrm.astype(np.float32)


def synthesize_regional_anisotropic_pore_normal(
    tex_size: int,
    zone_soft: np.ndarray,
    *,
    seed: int = 2027,
    strength: float = 0.55,
) -> np.ndarray:
    """G08/G04 region-specific anisotropic micro-pore & micro-fold tangent-space normal map.

    Differentiates:
      - T-zone (nose/glabella): slightly deeper, tighter isotropic circular pores.
      - Cheeks: finer, gently diagonal micro-grain & subtle dermal tension lines.
      - Lips: fine vertical vermilion pleats (anisotropic along Y!).
      - Eyelids: ultra-fine subtle skin grain.
    Zero visible repeating tile grid via domain-warped multi-octave procedural noise.
    """
    # Compute at 1024 or 2048 and upsample cleanly for memory efficiency & crispness
    work_res = min(int(tex_size), 2048)
    rng = np.random.default_rng(int(seed))

    # Multi-scale white noise filtered to distinct physiological spatial frequencies
    n_base = rng.standard_normal((work_res, work_res)).astype(np.float32)
    # 1. Fine isotropic pores (nose/T-zone): bandpass ~2.5-6 px at 2K
    p_fine = cv2.GaussianBlur(n_base, (0, 0), sigmaX=1.1) - cv2.GaussianBlur(n_base, (0, 0), sigmaX=2.8)
    # Pit-shaped pores (asymmetric negative indentation)
    pores_tzone = -np.maximum(p_fine, 0.0) ** 1.35 * 1.6 + 0.25 * p_fine

    # 2. Cheek micro-grain + subtle oblique tension lines
    n_cheek = rng.standard_normal((work_res, work_res)).astype(np.float32)
    p_cheek = cv2.GaussianBlur(n_cheek, (0, 0), sigmaX=1.4) - cv2.GaussianBlur(n_cheek, (0, 0), sigmaX=3.6)
    # Horizontal-dominant micro-creases (forehead/neck/cheek micro-folds)
    micro_h = cv2.GaussianBlur(n_cheek, (0, 0), sigmaX=4.5, sigmaY=1.1) - cv2.GaussianBlur(n_cheek, (0, 0), sigmaX=9.0, sigmaY=2.5)
    pores_cheek = 0.72 * p_cheek + 0.38 * micro_h

    # 3. Lip vertical fine vermilion pleats (strongly anisotropic along vertical Y axis!)
    n_lip = rng.standard_normal((work_res, work_res)).astype(np.float32)
    lip_pleats = cv2.GaussianBlur(n_lip, (0, 0), sigmaX=1.0, sigmaY=6.5) - cv2.GaussianBlur(n_lip, (0, 0), sigmaX=2.6, sigmaY=12.0)

    # Resize zone_soft to work_res
    zs = cv2.resize(zone_soft.astype(np.float32), (work_res, work_res), interpolation=cv2.INTER_LINEAR)
    w_tz = np.clip(zs[..., 0], 0.0, 1.0)
    w_lip = np.clip(zs[..., 1], 0.0, 1.0)
    w_lid = np.clip(zs[..., 2], 0.0, 1.0)
    w_cheek = np.clip(1.0 - np.maximum.reduce([w_tz, w_lip, w_lid]), 0.0, 1.0)

    h_field = (
        w_tz * pores_tzone * 1.15
        + w_cheek * pores_cheek * 0.80
        + w_lip * lip_pleats * 1.35
        + w_lid * p_cheek * 0.22
    ).astype(np.float32)

    gx = cv2.Sobel(h_field, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(h_field, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    g = float(np.clip(strength, 0.0, 1.5)) * 1.45
    nrm = np.stack([-gx * g, gy * g, np.ones_like(gx)], axis=-1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)

    if work_res != tex_size:
        nrm = cv2.resize(nrm, (tex_size, tex_size), interpolation=cv2.INTER_LINEAR)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    return nrm.astype(np.float32)


def _periodic_worley_height_and_pores(
    size: int = 512,
    *,
    seed: int = 2027,
) -> tuple[np.ndarray, np.ndarray]:
    """Return seamless periodic `(sulci_um, pores_um)` height tiles in micrometres at `size x size`.

    - `sulci_um`: convex `cristae cutis` skin plateaus (`+12..+22 um`) separated by intersecting
      rhomboid/triangular `sulci cutis` micro-grooves (`-20..-36 um`).
    - `pores_um`: discrete concave follicular pore ostia (`-35..-62 um` pits) with raised rims (`+6 um`).
    Zero isotropic DoG worms; 100% periodic across all four borders.
    """
    n = max(64, int(size))
    rng = np.random.default_rng(int(seed))

    def _worley(n_cells: int, jitter: float) -> tuple[np.ndarray, np.ndarray]:
        gx = (np.arange(n_cells, dtype=np.float64) + 0.5) / n_cells
        xx, yy = np.meshgrid(gx, gx)
        pts = np.column_stack([xx.ravel(), yy.ravel()])
        pts += (rng.random(pts.shape) - 0.5) * (jitter / n_cells)
        pts %= 1.0
        shifts = np.array([(dx, dy) for dx in (-1.0, 0.0, 1.0) for dy in (-1.0, 0.0, 1.0)], dtype=np.float64)
        tiled = (pts[:, None, :] + shifts[None, :, :]).reshape(-1, 2)
        tree = cKDTree(tiled)
        coords = (np.arange(n, dtype=np.float64) + 0.5) / n
        qx, qy = np.meshgrid(coords, coords)
        dists, _ = tree.query(np.column_stack([qx.ravel(), qy.ravel()]), k=2)
        f1 = (dists[:, 0] * n_cells).reshape(n, n).astype(np.float32)
        f2 = (dists[:, 1] * n_cells).reshape(n, n).astype(np.float32)
        return f1, f2 - f1

    # Primary & secondary rhomboid sulci cutis micro-network + convex cristae plateaus
    f1_c, edge_c = _worley(24, 0.84)
    _f1_s, edge_s = _worley(48, 0.88)
    plateau = (np.clip(1.0 - (f1_c / 0.78) ** 2, 0.0, 1.0) * 26.0 - 9.0).astype(np.float32)
    primary_sulcus = (-np.exp(-((edge_c / 0.115) ** 2)) * 34.0).astype(np.float32)
    fine_sulcus = (-np.exp(-((edge_s / 0.125) ** 2)) * 16.0).astype(np.float32)
    sulci_um = plateau + primary_sulcus + fine_sulcus

    # Discrete concave follicular pore ostia (two physiological size octaves + subtle collagen rim)
    f1_p1, _ = _worley(20, 0.90)
    f1_p2, _ = _worley(36, 0.92)
    pit1 = -np.exp(-((f1_p1 / 0.19) ** 2)) * 56.0 + np.exp(-(((f1_p1 - 0.28) / 0.12) ** 2)) * 10.0
    pit2 = -np.exp(-((f1_p2 / 0.16) ** 2)) * 30.0 + np.exp(-(((f1_p2 - 0.24) / 0.10) ** 2)) * 6.0
    pores_um = (pit1 + pit2).astype(np.float32)

    # Periodic Gaussian anti-aliasing so slopes stay crisp without Nyquist aliasing
    def _wrap_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
        pad = 6
        return cv2.GaussianBlur(np.pad(arr, pad, mode="wrap"), (0, 0), sigmaX=sigma)[pad:-pad, pad:-pad].astype(np.float32)

    return _wrap_blur(sulci_um, 1.05), _wrap_blur(pores_um, 0.95)


def _smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    denom = float(edge1 - edge0)
    if abs(denom) < 1e-6:
        return (x >= edge1).astype(np.float32) if denom >= 0.0 else (x <= edge1).astype(np.float32)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _quintic_smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """C2-continuous quintic smoothstep (zero second-derivative discontinuity at zone boundaries)."""
    denom = float(edge1 - edge0)
    if abs(denom) < 1e-6:
        return (x >= edge1).astype(np.float32) if denom >= 0.0 else (x <= edge1).astype(np.float32)
    t = np.clip((x - edge0) / denom, 0.0, 1.0).astype(np.float32)
    return (t * t * t * (t * (t * 6.0 - 15.0) + 10.0)).astype(np.float32)


def _periodic_poisson_skin_tiles(size: int = 512, *, seed: int = 2027) -> tuple[np.ndarray, np.ndarray]:
    """Build non-grid Poisson/blue-noise periodic `(sulci_um, pores_um)` tiles (ZERO Cartesian lattice!)."""
    n = max(64, int(size))
    cache_key = (n, int(seed))
    cached = _POISSON_TILE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    rng = np.random.default_rng(int(seed))

    def _poisson_worley(n_pts: int, min_sep_frac: float = 0.55) -> tuple[np.ndarray, np.ndarray]:
        target_sep = min_sep_frac / math.sqrt(float(n_pts))
        pts_list: list[tuple[float, float]] = []
        max_tries = n_pts * 28
        g_dim = max(4, int(1.0 / max(target_sep, 1e-3)))
        buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}
        for _ in range(max_tries):
            if len(pts_list) >= n_pts:
                break
            px = float(rng.random())
            py = float(rng.random())
            gx = int(px * g_dim) % g_dim
            gy = int(py * g_dim) % g_dim
            too_close = False
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    for qx, qy in buckets.get(((gx + ox) % g_dim, (gy + oy) % g_dim), ()):
                        dx_t = abs(px - qx)
                        if dx_t > 0.5:
                            dx_t = 1.0 - dx_t
                        dy_t = abs(py - qy)
                        if dy_t > 0.5:
                            dy_t = 1.0 - dy_t
                        if dx_t * dx_t + dy_t * dy_t < target_sep * target_sep:
                            too_close = True
                            break
                    if too_close:
                        break
                if too_close:
                    break
            if not too_close:
                pts_list.append((px, py))
                buckets.setdefault((gx, gy), []).append((px, py))

        pts = np.asarray(pts_list, dtype=np.float64)
        eff_scale = math.sqrt(float(len(pts)))
        shifts = np.array([(dx_s, dy_s) for dx_s in (-1.0, 0.0, 1.0) for dy_s in (-1.0, 0.0, 1.0)], dtype=np.float64)
        tiled = (pts[:, None, :] + shifts[None, :, :]).reshape(-1, 2)
        tree = cKDTree(tiled)
        coords = (np.arange(n, dtype=np.float64) + 0.5) / n
        qx, qy = np.meshgrid(coords, coords)
        dists, _ = tree.query(np.column_stack([qx.ravel(), qy.ravel()]), k=2)
        f1 = (dists[:, 0] * eff_scale).reshape(n, n).astype(np.float32)
        f2 = (dists[:, 1] * eff_scale).reshape(n, n).astype(np.float32)
        return f1, f2 - f1

    # Open intersecting directional Langer micro-sulci on [0, 1)^2 torus (ZERO closed Voronoi polygons!)
    yy_t, xx_t = np.mgrid[0:n, 0:n].astype(np.float32)
    u_t = xx_t / float(n)
    v_t = yy_t / float(n)

    def _periodic_phase_warp(sigma: float, amp: float) -> np.ndarray:
        raw = rng.normal(0.0, 1.0, (64, 64)).astype(np.float32)
        pad = 12
        sm = cv2.GaussianBlur(np.pad(raw, pad, mode="wrap"), (0, 0), sigmaX=sigma)[pad:-pad, pad:-pad]
        sm = (sm - float(sm.mean())) / max(float(np.std(sm)), 1e-4)
        return cv2.resize(sm, (n, n), interpolation=cv2.INTER_CUBIC).astype(np.float32) * amp

    pw1 = _periodic_phase_warp(4.5, 0.85)
    pw2 = _periodic_phase_warp(4.5, 0.85)
    pw3 = _periodic_phase_warp(3.8, 0.70)
    ph1 = 2.0 * np.pi * (22.0 * u_t + 13.0 * v_t) + pw1
    ph2 = 2.0 * np.pi * (-17.0 * u_t + 25.0 * v_t) + pw2
    ph3 = 2.0 * np.pi * (29.0 * u_t - 8.0 * v_t) + pw3
    furrow_1 = -np.power(np.clip(0.5 - 0.5 * np.cos(ph1), 0.0, 1.0), 2.8) * 14.5
    furrow_2 = -np.power(np.clip(0.5 - 0.5 * np.cos(ph2), 0.0, 1.0), 2.8) * 11.5
    furrow_3 = -np.power(np.clip(0.5 - 0.5 * np.cos(ph3), 0.0, 1.0), 3.0) * 8.5
    cristae_ripple = (np.cos(ph1 + 0.5) * 2.2 + np.cos(ph2 - 0.4) * 1.6).astype(np.float32)
    sulci_um = (furrow_1 + furrow_2 + furrow_3 + cristae_ripple).astype(np.float32)
    sulci_um -= float(sulci_um.mean())

    # Discrete blue-noise follicular pore ostia ONLY (concave asymmetric pits + subtle rim, zero polygon walls)
    f1_p1, _ = _poisson_worley(260, min_sep_frac=0.60)
    f1_p2, _ = _poisson_worley(620, min_sep_frac=0.56)
    pit1 = -np.exp(-((f1_p1 / 0.165) ** 2)) * 42.0 + np.exp(-(((f1_p1 - 0.25) / 0.11) ** 2)) * 5.5
    pit2 = -np.exp(-((f1_p2 / 0.15) ** 2)) * 24.0 + np.exp(-(((f1_p2 - 0.22) / 0.10) ** 2)) * 3.2
    pores_um = (pit1 + pit2).astype(np.float32)

    def _wrap_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
        pad = 6
        return cv2.GaussianBlur(np.pad(arr, pad, mode="wrap"), (0, 0), sigmaX=sigma)[pad:-pad, pad:-pad].astype(
            np.float32
        )

    res = (_wrap_blur(sulci_um, 0.95), _wrap_blur(pores_um, 0.95))
    _POISSON_TILE_CACHE[cache_key] = res
    return res


def synthesize_physical_regional_skin_relief(
    albedo_srgb: np.ndarray,
    covered_mask: np.ndarray,
    zone_soft: np.ndarray,
    *,
    uv_pos: np.ndarray | None = None,
    uv_hw: np.ndarray | None = None,
    uv_valid: np.ndarray | None = None,
    eye_sockets: dict[str, Any] | None = None,
    vit_h_map: np.ndarray | None = None,
    vit_age_map: np.ndarray | None = None,
    vit_rgh_map: np.ndarray | None = None,
    disp_full_scale_um: float = 140.0,
    age_factor: float = 0.55,
    cheek_roughness: float = 0.50,
    tzone_roughness: float = 0.39,
    lip_roughness: float = 0.30,
    eyeshadow_roughness: float = 0.50,
    seed: int = 2027,
    mm_per_texel: float | None = None,
    relief_mode: str = "legacy_a08_5",
    vermilion_already_refined: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """A08.5 / A08.6 physical skin relief, 16-bit displacement, pore cavity & regional sebum roughness.

    Passing `relief_mode="metric_v2"` (default in Stage-03 `run_bake_skin_pbr`) eliminates coarse Voronoi paving-stone
    grids via metric-pitch Poisson/blue-noise micro-pores + Nyquist optical MTF roll-off, C2 quintic periorbital
    transitions, evidence-gated rhytids, and 3D mouth-oriented lip pleats strictly confined to true vermilion mucosa.
    Direct callers omitting `relief_mode` retain the A08.5 `"legacy_a08_5"` contract for full backward compatibility.

    Returns `(skin_normal_xyz, disp_u16, pore_cavity_01, regional_roughness, diagnostics)`.
    """
    h, w = albedo_srgb.shape[:2]
    rng = np.random.default_rng(int(seed))

    if str(relief_mode) == "metric_v2":
        w_tz = np.clip(zone_soft[..., 0].astype(np.float32), 0.0, 1.0)
        w_lip = np.clip(zone_soft[..., 1].astype(np.float32), 0.0, 1.0)
        w_lid_raw = np.clip(zone_soft[..., 2].astype(np.float32), 0.0, 1.0)

        has_3d = (
            uv_pos is not None
            and uv_pos.shape[:2] == (h, w)
            and eye_sockets is not None
            and "left" in eye_sockets
            and "right" in eye_sockets
        )
        if has_3d:
            lc = np.asarray(eye_sockets["left"]["center"], dtype=np.float32)
            rc = np.asarray(eye_sockets["right"]["center"], dtype=np.float32)
            em = 0.5 * (lc + rc)
            ipd = max(float(np.linalg.norm(lc - rc)), 0.045)
            pos = uv_pos.astype(np.float32)
            dx_signed = (pos[..., 0] - em[0]) / ipd
            dx = np.abs(dx_signed)
            dy = (pos[..., 1] - em[1]) / ipd  # Blender Z-up: -Y is anterior
            dz = (pos[..., 2] - em[2]) / ipd
            ant = _quintic_smoothstep_np(0.70, 0.05, dy)
            ant_tight = _quintic_smoothstep_np(0.35, -0.15, dy)
            hw_f = np.clip(uv_hw.astype(np.float32), 0.0, 1.0) if uv_hw is not None else np.ones((h, w), dtype=np.float32)

            # Full-res 3D ellipsoidal C2 periorbital distance around both eyes (zero harsh zone_mask[...,2] step!)
            r_orb = np.full((h, w), 10.0, dtype=np.float32)
            for c_eye in (lc, rc):
                ex = (pos[..., 0] - float(c_eye[0])) / ipd
                ez = (pos[..., 2] - float(c_eye[2])) / ipd
                ey = (pos[..., 1] - float(c_eye[1])) / ipd
                re = np.hypot(ex / 0.34, (ez - 0.01) / 0.21)
                re = np.where(ey <= 0.30, re, 10.0)
                r_orb = np.minimum(r_orb, re)
            w_tarsal = (1.0 - _quintic_smoothstep_np(0.55, 1.05, r_orb)) * ant
            w_periorb_smooth = (1.0 - _quintic_smoothstep_np(0.62, 1.55, r_orb)) * ant

            w_nose_3d = (
                _quintic_smoothstep_np(0.46, 0.16, dx)
                * _quintic_smoothstep_np(-0.74, -0.48, dz)
                * _quintic_smoothstep_np(0.38, 0.08, dz)
                * ant_tight
            )
            w_nose_tz = np.clip(np.maximum(w_tz, w_nose_3d), 0.0, 1.0)
            w_forehead = (
                _quintic_smoothstep_np(1.22, 0.72, dx)
                * _quintic_smoothstep_np(0.24, 0.48, dz)
                * _quintic_smoothstep_np(1.32, 0.95, dz)
                * ant
            )
            w_glabella = (
                _quintic_smoothstep_np(0.32, 0.10, dx)
                * _quintic_smoothstep_np(-0.02, 0.16, dz)
                * _quintic_smoothstep_np(0.55, 0.30, dz)
                * ant_tight
            )
            w_periocular = (
                _quintic_smoothstep_np(0.48, 0.72, dx)
                * _quintic_smoothstep_np(1.22, 0.92, dx)
                * _quintic_smoothstep_np(-0.34, -0.10, dz)
                * _quintic_smoothstep_np(0.24, 0.04, dz)
                * ant
            )
            w_malar = (
                _quintic_smoothstep_np(0.26, 0.48, dx)
                * _quintic_smoothstep_np(1.18, 0.85, dx)
                * _quintic_smoothstep_np(-0.92, -0.62, dz)
                * _quintic_smoothstep_np(-0.10, -0.32, dz)
                * ant
            )
            # True vermilion lip mask: never expand upward into cutaneous philtrum/mustache (`dz > -0.84`)!
            if vermilion_already_refined:
                w_lip_eff = np.clip(w_lip * ant_tight, 0.0, 1.0)
            else:
                w_lip_guard_3d = (
                    _quintic_smoothstep_np(0.45, 0.33, dx)
                    * _quintic_smoothstep_np(-1.30, -1.20, dz)
                    * _quintic_smoothstep_np(-0.80, -0.90, dz)
                    * ant_tight
                )
                w_lip_eff = np.clip(w_lip * w_lip_guard_3d, 0.0, 1.0)
                if float(w_lip.max()) < 0.05:
                    w_lip_eff = np.clip(w_lip_guard_3d * 0.75, 0.0, 1.0)
            w_jaw_beard = (
                _quintic_smoothstep_np(1.25, 0.75, dx)
                * _quintic_smoothstep_np(-1.72, -1.35, dz)
                * _quintic_smoothstep_np(-0.68, -0.92, dz)
                * ant
                * (1.0 - w_lip_eff)
            )
            w_neck = np.clip(np.maximum(_quintic_smoothstep_np(-1.35, -1.78, dz), 1.0 - hw_f), 0.0, 1.0)
            w_scalp = _quintic_smoothstep_np(1.05, 1.48, dz) * hw_f
        else:
            w_tarsal = w_lid_raw
            w_periorb_smooth = w_lid_raw
            w_nose_tz = w_tz
            w_forehead = np.clip((1.0 - w_lip) * (1.0 - w_lid_raw) * 0.35, 0.0, 1.0)
            w_glabella = w_tz * 0.35
            w_periocular = w_lid_raw * 0.55
            w_malar = np.clip(1.0 - np.maximum.reduce([w_tz, w_lip, w_lid_raw]), 0.0, 1.0)
            w_jaw_beard = np.zeros((h, w), dtype=np.float32)
            w_neck = np.zeros((h, w), dtype=np.float32)
            w_scalp = np.zeros((h, w), dtype=np.float32)
            w_lip_eff = w_lip
            dx_signed = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
            dz = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]

        # Metric-calibrated non-grid Langer sulci + blue-noise pores with Nyquist-safe tiling (~1 tile px ~= 0.7..1.1 UV px)
        if mm_per_texel is not None and float(mm_per_texel) > 0.0:
            pitch = max(float(mm_per_texel), 0.05)
        else:
            pitch = max(0.075 * ((4096.0 / max(float(w), 512.0)) ** 0.45), 0.05)
        target_tile_mm = 34.0
        cells_per_tile = math.sqrt(260.0)
        raw_tile_freq = (float(w) * pitch) / target_tile_mm
        max_nyquist_freq = max(2.0, float(w) / 220.0)
        min_freq = min(4.0, max_nyquist_freq)
        tile_freq = float(np.clip(raw_tile_freq, min_freq, max_nyquist_freq))
        eff_cell_mm = (float(w) * pitch) / max(tile_freq * cells_per_tile, 1e-4)
        nyquist_mtf = float(np.clip((0.28 / pitch) ** 0.30, 0.78, 1.0))

        sulci_tile, pores_tile = _periodic_poisson_skin_tiles(512, seed=seed)

        u_lin = np.linspace(0.0, tile_freq * 512.0, w, endpoint=False, dtype=np.float32)
        v_lin = np.linspace(0.0, tile_freq * 512.0, h, endpoint=False, dtype=np.float32)
        warp1_x = (
            cv2.resize(
                cv2.GaussianBlur(rng.normal(0.0, 1.0, (64, 64)).astype(np.float32), (0, 0), sigmaX=3.2),
                (w, h),
                interpolation=cv2.INTER_CUBIC,
            )
            * 140.0
        )
        warp1_y = (
            cv2.resize(
                cv2.GaussianBlur(rng.normal(0.0, 1.0, (64, 64)).astype(np.float32), (0, 0), sigmaX=3.2),
                (w, h),
                interpolation=cv2.INTER_CUBIC,
            )
            * 140.0
        )
        map_x1 = np.mod(u_lin[None, :] + warp1_x, 512.0).astype(np.float32)
        map_y1 = np.mod(v_lin[:, None] + warp1_y, 512.0).astype(np.float32)
        sulci_1 = cv2.remap(sulci_tile, map_x1, map_y1, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        pores_1 = cv2.remap(pores_tile, map_x1, map_y1, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        del warp1_x, warp1_y, map_x1, map_y1

        ang2 = math.radians(37.0)
        ca2, sa2 = math.cos(ang2), math.sin(ang2)
        freq2 = min(tile_freq * 1.37, max(2.0, float(w) / 180.0))
        u2 = np.linspace(0.0, freq2 * 512.0, w, endpoint=False, dtype=np.float32)[None, :]
        v2 = np.linspace(0.0, freq2 * 512.0, h, endpoint=False, dtype=np.float32)[:, None]
        warp2_x = (
            cv2.resize(
                cv2.GaussianBlur(rng.normal(0.0, 1.0, (64, 64)).astype(np.float32), (0, 0), sigmaX=3.6),
                (w, h),
                interpolation=cv2.INTER_CUBIC,
            )
            * 125.0
        )
        warp2_y = (
            cv2.resize(
                cv2.GaussianBlur(rng.normal(0.0, 1.0, (64, 64)).astype(np.float32), (0, 0), sigmaX=3.6),
                (w, h),
                interpolation=cv2.INTER_CUBIC,
            )
            * 125.0
        )
        map_x2 = np.mod(ca2 * u2 - sa2 * v2 + warp2_x + 173.0, 512.0).astype(np.float32)
        map_y2 = np.mod(sa2 * u2 + ca2 * v2 + warp2_y + 289.0, 512.0).astype(np.float32)
        sulci_2 = cv2.remap(sulci_tile, map_x2, map_y2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        pores_2 = cv2.remap(pores_tile, map_x2, map_y2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        del warp2_x, warp2_y, map_x2, map_y2

        lid_pore_gate = 1.0 - 0.85 * w_tarsal - 0.10 * w_periorb_smooth
        lid_sulci_gate = 1.0 - 0.62 * w_tarsal - 0.14 * w_periorb_smooth
        lip_gate = 1.0 - 0.90 * w_lip_eff

        # Irregular multi-scale quiet-skin envelope (18 mm + 34 mm domain-warped spatial modulation)
        # so lateral cheeks, temples, jawline, and youthful foreheads have genuine quiet skin patches
        # rather than uniform pore/sulci carpeting across the entire face.
        s_q1 = float(np.clip(18.0 / max(pitch * (float(w) / 128.0), 0.25), 2.5, 42.0))
        s_q2 = float(np.clip(34.0 / max(pitch * (float(w) / 128.0), 0.25), 4.5, 64.0))
        q_raw1 = cv2.GaussianBlur(rng.normal(0.0, 1.0, (128, 128)).astype(np.float32), (0, 0), sigmaX=s_q1)
        q_raw2 = cv2.GaussianBlur(rng.normal(0.0, 1.0, (128, 128)).astype(np.float32), (0, 0), sigmaX=s_q2)
        q_raw1 = (q_raw1 - float(q_raw1.mean())) / max(float(np.std(q_raw1)), 1e-4)
        q_raw2 = (q_raw2 - float(q_raw2.mean())) / max(float(np.std(q_raw2)), 1e-4)
        q_mix = (0.58 * q_raw1 + 0.42 * q_raw2).astype(np.float32)
        q_mix = (q_mix - float(q_mix.mean())) / max(float(np.std(q_mix)), 1e-4)
        q_field = cv2.resize(
            q_mix,
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )
        # Irregular quiet-zone modulation in [0.16, 1.00]: creates natural smooth patches interspersed with texture
        quiet_irregular = _quintic_smoothstep_np(-1.15, 0.95, q_field)
        quiet_patch_gate = (0.16 + 0.84 * quiet_irregular).astype(np.float32)

        # Regional anatomical porosity: porous T-zone / medial malar / chin vs quieter temples / lateral cheeks / forehead
        if has_3d:
            w_medial_malar = (
                _quintic_smoothstep_np(0.18, 0.36, dx)
                * _quintic_smoothstep_np(0.86, 0.56, dx)
                * _quintic_smoothstep_np(-0.82, -0.54, dz)
                * _quintic_smoothstep_np(-0.12, -0.30, dz)
                * ant
            )
            w_quiet_lateral = np.clip(
                _quintic_smoothstep_np(0.64, 0.96, dx) * (1.0 - w_nose_tz) * ant,
                0.0,
                1.0,
            )
        else:
            w_medial_malar = w_malar * 0.65
            w_quiet_lateral = np.zeros((h, w), dtype=np.float32)

        lat_quiet_mult = (1.0 - 0.68 * w_quiet_lateral).astype(np.float32)
        pore_amp = np.clip(
            (
                0.18
                + 0.92 * w_nose_tz
                + 0.88 * w_medial_malar
                + 0.48 * w_malar
                + 0.24 * w_jaw_beard
                + 0.08 * w_forehead
                - 0.14 * w_neck
                - 0.14 * w_scalp
            )
            * lat_quiet_mult
            * (0.20 + 0.80 * quiet_patch_gate)
            * lid_pore_gate
            * lip_gate
            * nyquist_mtf,
            0.0,
            1.45,
        )
        sulci_amp = np.clip(
            (
                0.20
                + 0.30 * w_nose_tz
                + 0.48 * w_medial_malar
                + 0.40 * w_malar
                + 0.10 * w_forehead
                + 0.16 * w_periocular
                + 0.24 * w_jaw_beard
                - 0.14 * w_scalp
            )
            * lat_quiet_mult
            * quiet_patch_gate
            * lid_sulci_gate
            * lip_gate
            * nyquist_mtf,
            0.05,
            1.20,
        )
        cellular_um = (
            (0.62 * sulci_1 + 0.38 * sulci_2) * sulci_amp * 1.42
            + (0.65 * pores_1 + 0.35 * pores_2) * pore_amp * 1.48
        ).astype(np.float32)
        del sulci_1, sulci_2, pores_1, pores_2

        # Sub-1.2 mm non-polygonal papillary dermal micro-cushions (0.35..1.15 mm band, ZERO 2..5 mm Voronoi
        # cobblestones), gated by broad irregular quiet-skin patches and lateral quietness.
        meso_grid_f = max(128, min(1536, round((float(w) * pitch) / 0.26)))
        mf_raw = rng.normal(0.0, 1.0, (meso_grid_f, meso_grid_f)).astype(np.float32)
        mf_bp = cv2.GaussianBlur(mf_raw, (0, 0), sigmaX=0.85) - cv2.GaussianBlur(mf_raw, (0, 0), sigmaX=1.85)
        mf_bp /= max(float(np.std(mf_bp)), 1e-4)
        meso_region = (
            0.16 + 0.84 * np.maximum.reduce([w_malar * 0.90, w_medial_malar, w_nose_tz, w_jaw_beard * 0.80])
        ) * lat_quiet_mult
        meso_dermal_um = (
            cv2.resize(mf_bp, (w, h), interpolation=cv2.INTER_CUBIC)
            * 15.0
            * quiet_patch_gate
            * meso_region
            * lid_sulci_gate
            * lip_gate
            * nyquist_mtf
        ).astype(np.float32)
        del mf_raw, mf_bp

        # Chroma-gated observed photographic relief with AI-upscaler filigree & illumination artifact veto
        rgb_u8 = np.clip(albedo_srgb * 255.0, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        L = lab[..., 0] / 255.0

        s_f0 = max(0.8, h / 3200.0)
        s_f1 = max(2.2, h / 1100.0)
        s_m1 = max(5.5, h / 460.0)
        l_f0 = cv2.GaussianBlur(L, (0, 0), sigmaX=s_f0)
        l_f1 = cv2.GaussianBlur(L, (0, 0), sigmaX=s_f1)
        l_m1 = cv2.GaussianBlur(L, (0, 0), sigmaX=s_m1)
        obs_fine = l_f0 - l_f1
        obs_mid = l_f1 - l_m1

        # AI-upscaler filigree & oscillatory reticulation detector:
        # Diffusion/upscaler webs produce high zero-mean fine oscillatory ripple with near-equal
        # positive/negative energy and weak directional mid-scale crease support.
        s_fil = max(4.0, 1.6 / pitch)
        fine_abs = cv2.GaussianBlur(np.abs(obs_fine), (0, 0), sigmaX=s_fil)
        mid_abs = cv2.GaussianBlur(np.abs(obs_mid), (0, 0), sigmaX=s_fil)
        fine_pos = cv2.GaussianBlur(np.maximum(obs_fine, 0.0), (0, 0), sigmaX=s_fil)
        fine_neg = cv2.GaussianBlur(np.maximum(-obs_fine, 0.0), (0, 0), sigmaX=s_fil)
        osc_sym = np.minimum(fine_pos, fine_neg) / np.maximum(np.maximum(fine_pos, fine_neg), 1e-5)
        hf_ratio = fine_abs / (mid_abs + 0.0025)
        filigree_score = osc_sym * _quintic_smoothstep_np(0.35, 1.05, hf_ratio)
        filigree_veto = (1.0 - 0.88 * _quintic_smoothstep_np(0.38, 0.78, filigree_score)).astype(np.float32)

        bx = cv2.Sobel(obs_mid, cv2.CV_32F, 1, 0, ksize=3)
        by = cv2.Sobel(obs_mid, cv2.CV_32F, 0, 1, ksize=3)
        s_ten = max(3.5, h / 340.0)
        jxx = cv2.GaussianBlur(bx * bx, (0, 0), sigmaX=s_ten)
        jyy = cv2.GaussianBlur(by * by, (0, 0), sigmaX=s_ten)
        jxy = cv2.GaussianBlur(bx * by, (0, 0), sigmaX=s_ten)
        coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-8)
        aniso_gate = np.clip((coh - 0.22) / 0.44, 0.12, 1.0).astype(np.float32)

        rgb_f = np.clip(albedo_srgb.astype(np.float32), 0.0, 1.0)
        rgb_sum = np.maximum(rgb_f[..., 0] + rgb_f[..., 1] + rgb_f[..., 2], 0.08)
        r_chr = rgb_f[..., 0] / rgb_sum
        b_chr = rgb_f[..., 2] / rgb_sum
        s_chr_bg = max(s_m1 * 1.8, 8.0)
        chr_dev = np.sqrt(
            (r_chr - cv2.GaussianBlur(r_chr, (0, 0), sigmaX=s_chr_bg)) ** 2
            + (b_chr - cv2.GaussianBlur(b_chr, (0, 0), sigmaX=s_chr_bg)) ** 2
        )
        chr_edge = np.sqrt(
            cv2.Sobel(r_chr, cv2.CV_32F, 1, 0, ksize=3) ** 2
            + cv2.Sobel(r_chr, cv2.CV_32F, 0, 1, ksize=3) ** 2
            + cv2.Sobel(b_chr, cv2.CV_32F, 1, 0, ksize=3) ** 2
            + cv2.Sobel(b_chr, cv2.CV_32F, 0, 1, ksize=3) ** 2
        )
        chr_metric = cv2.GaussianBlur(np.maximum(chr_dev, chr_edge * 0.65), (0, 0), sigmaX=max(2.0, s_f1))
        chroma_gate = np.exp(-((chr_metric / 0.018) ** 2)).astype(np.float32)

        cov_u8 = (covered_mask > 0.5).astype(np.uint8)
        erode_r = max(3, round(h / 256.0))
        cov_safe = cv2.erode(cov_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1)))
        cov_soft = cv2.GaussianBlur(cov_safe.astype(np.float32), (0, 0), sigmaX=max(8.0, h / 64.0))

        obs_lid_gate = 1.0 - 0.50 * w_tarsal - 0.15 * w_periorb_smooth
        # Suppress fine upscaler ringing & specular noise in quiet forehead/temple regions while keeping coherent folds
        obs_fine_gain = 460.0 * filigree_veto * (1.0 - 0.45 * w_forehead * (1.0 - quiet_irregular))
        obs_mid_gain = 500.0 * aniso_gate * (0.45 + 0.55 * filigree_veto)
        obs_um = np.clip(
            (obs_fine * obs_fine_gain + obs_mid * obs_mid_gain)
            * chroma_gate
            * cov_soft
            * obs_lid_gate
            * (0.52 + 0.48 * lat_quiet_mult),
            -34.0,
            34.0,
        ).astype(np.float32)

        # Evidence-gated anatomical micro-rhytids & 3D mouth-oriented vermilion lip pleats
        crease_energy = cv2.GaussianBlur(
            (np.maximum(-obs_mid, 0.0) * aniso_gate * chroma_gate * cov_soft * filigree_veto).astype(np.float32),
            (0, 0),
            sigmaX=max(6.0, 2.5 / pitch),
        )
        obs_crease_support = _quintic_smoothstep_np(0.0065, 0.020, crease_energy)

        rhytid_um = np.zeros((h, w), dtype=np.float32)
        age_s = float(np.clip(1.15 * float(age_factor), 0.0, 1.35))
        if has_3d and age_s > 1e-4:
            phase_jit = cv2.resize(
                cv2.GaussianBlur(rng.normal(0.0, 1.0, (96, 96)).astype(np.float32), (0, 0), sigmaX=3.5),
                (w, h),
                interpolation=cv2.INTER_CUBIC,
            )
            fore_wave = np.sin(2.0 * np.pi * (dz * 11.0 + 0.30 * phase_jit))
            fore_furrow = -np.power(np.clip(0.5 - 0.5 * fore_wave, 0.0, 1.0), 3.4) * 18.0 * age_s
            glab_wave = np.cos(2.0 * np.pi * (dx * 6.5 + 0.25 * phase_jit))
            glab_furrow = -np.power(np.clip(0.5 - 0.5 * glab_wave, 0.0, 1.0), 3.6) * 16.0 * age_s
            ang_c = np.arctan2(dz + 0.05, np.maximum(dx - 0.45, 0.02))
            crow_wave = np.sin(ang_c * 9.0 + 0.32 * phase_jit)
            crow_furrow = -np.power(np.clip(0.5 - 0.5 * crow_wave, 0.0, 1.0), 3.4) * 15.0 * age_s
            rhytid_um = (
                (fore_furrow * w_forehead * 0.70 + glab_furrow * w_glabella * 0.72 + crow_furrow * w_periocular * 0.68)
                * obs_crease_support
            ).astype(np.float32)

        lip_phase = dx_signed * 42.0 + 0.35 * np.sin(2.0 * np.pi * dz * 14.0)
        lip_pleats_um = (
            (16.0 * np.sin(2.0 * np.pi * lip_phase) + 8.0 * np.sin(2.0 * np.pi * (dx_signed * 78.0 + 0.4)))
            * w_lip_eff
            * nyquist_mtf
        ).astype(np.float32)

        vit_um = np.zeros((h, w), dtype=np.float32)
        if vit_h_map is not None and vit_h_map.shape[:2] == (h, w):
            # Preserve real CC0 Vitruvian meso-dermal cushion relief (0.7..3.0 mm) without Voronoi cells
            vit_h_sig = max(24.0, 3.0 / pitch)
            vh_hp = vit_h_map.astype(np.float32) - cv2.GaussianBlur(
                vit_h_map.astype(np.float32), (0, 0), sigmaX=vit_h_sig
            )
            vit_um += np.clip(vh_hp * 320.0 * (0.45 + 0.55 * quiet_patch_gate) * nyquist_mtf, -30.0, 30.0)
        if vit_age_map is not None and vit_age_map.shape[:2] == (h, w) and age_s > 1e-4:
            va_hp = vit_age_map.astype(np.float32) - cv2.GaussianBlur(
                vit_age_map.astype(np.float32), (0, 0), sigmaX=max(20.0, 3.2 / pitch)
            )
            vit_um += np.clip(va_hp * 155.0 * min(age_s, 1.0) * (0.15 + 0.85 * obs_crease_support), -20.0, 20.0)

        half_cap = float(disp_full_scale_um) * 0.48
        height_um = np.clip(
            cellular_um + meso_dermal_um + rhytid_um + lip_pleats_um + obs_um + vit_um, -half_cap, half_cap
        ).astype(np.float32)
        disp_01 = np.clip(0.5 + height_um / max(float(disp_full_scale_um), 1e-3), 0.02, 0.98)
        disp_u16 = np.round(disp_01 * 65535.0).astype(np.uint16)

        dx_um = max(pitch * 1000.0, 55.0)
        gx_um = cv2.Sobel(height_um, cv2.CV_32F, 1, 0, ksize=3) * 0.125
        gy_um = cv2.Sobel(height_um, cv2.CV_32F, 0, 1, ksize=3) * 0.125
        slope_scale = 2.65 / dx_um
        nx = np.clip(-gx_um * slope_scale, -0.72, 0.72)
        ny = np.clip(gy_um * slope_scale, -0.72, 0.72)
        nz = np.sqrt(np.maximum(0.20, 1.0 - nx * nx - ny * ny))
        skin_normal = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
        skin_normal /= np.maximum(np.linalg.norm(skin_normal, axis=-1, keepdims=True), 1e-6)

        pore_cavity = np.clip(0.54 + height_um / 42.0, 0.0, 1.0).astype(np.float32)

        r_cheek = float(np.clip(cheek_roughness, 0.44, 0.56))
        r_tz = float(np.clip(tzone_roughness, 0.34, 0.44))
        r_lip = float(np.clip(lip_roughness, 0.26, 0.36))
        r_lid = float(np.clip(0.5 * eyeshadow_roughness + 0.5 * r_cheek, 0.44, 0.54))

        base_r = np.full((h, w), r_cheek + 0.03, dtype=np.float32)
        base_r = base_r * (1.0 - w_malar * 0.85) + r_cheek * (w_malar * 0.85)
        base_r = base_r * (1.0 - w_forehead * 0.85) + (r_cheek - 0.035) * (w_forehead * 0.85)
        base_r = base_r * (1.0 - w_nose_tz * 0.88) + r_tz * (w_nose_tz * 0.88)
        base_r = base_r * (1.0 - w_periorb_smooth * 0.85) + r_lid * (w_periorb_smooth * 0.85)
        base_r = base_r * (1.0 - w_jaw_beard * 0.78) + 0.60 * (w_jaw_beard * 0.78)
        base_r = base_r * (1.0 - w_neck * 0.75) + 0.59 * (w_neck * 0.75)
        base_r = base_r * (1.0 - w_scalp * 0.72) + 0.64 * (w_scalp * 0.72)
        base_r = base_r * (1.0 - w_lip_eff * 0.92) + r_lip * (w_lip_eff * 0.92)

        micro_r_delta = ((0.52 - pore_cavity) * 0.16 * lid_sulci_gate).astype(np.float32)
        blotch = cv2.resize(
            cv2.GaussianBlur(rng.normal(0.0, 1.0, (96, 96)).astype(np.float32), (0, 0), sigmaX=2.8),
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )
        blotch_r = np.clip(blotch * 0.024, -0.050, 0.050).astype(np.float32)
        if vit_rgh_map is not None and vit_rgh_map.shape[:2] == (h, w):
            vit_r_hp = vit_rgh_map.astype(np.float32) - cv2.GaussianBlur(
                vit_rgh_map.astype(np.float32), (0, 0), sigmaX=max(16.0, h / 160.0)
            )
            regional_rough = np.clip(base_r + micro_r_delta + blotch_r + vit_r_hp * 0.55, 0.25, 0.84).astype(np.float32)
        else:
            regional_rough = np.clip(base_r + micro_r_delta + blotch_r, 0.25, 0.84).astype(np.float32)

        stat_mask = (uv_valid & (covered_mask > 0.5)) if uv_valid is not None else (covered_mask > 0.5)
        if not np.any(stat_mask):
            stat_mask = np.ones((h, w), dtype=bool)
        d_sub = disp_01[stat_mask][:: max(1, int(stat_mask.sum()) // 20000)]
        n_xy = np.sqrt(skin_normal[..., 0] ** 2 + skin_normal[..., 1] ** 2)[stat_mask][
            :: max(1, int(stat_mask.sum()) // 20000)
        ]
        r_sub = regional_rough[stat_mask][:: max(1, int(stat_mask.sum()) // 20000)]
        d_p10, d_p50, d_p90 = [float(x) for x in np.percentile(d_sub, [10, 50, 90])]
        n_p10, n_p50, n_p90 = [float(x) for x in np.percentile(n_xy, [10, 50, 90])]
        r_p10, r_p50, r_p90 = [float(x) for x in np.percentile(r_sub, [10, 50, 90])]
        diag = {
            "relief_mode": "metric_v2",
            "disp_full_scale_um": float(disp_full_scale_um),
            "height_relief_p90_p10_um": round((d_p90 - d_p10) * float(disp_full_scale_um), 3),
            "disp_p10_p50_p90": [round(d_p10, 5), round(d_p50, 5), round(d_p90, 5)],
            "normal_xy_p10_p50_p90": [round(n_p10, 5), round(n_p50, 5), round(n_p90, 5)],
            "roughness_p10_p50_p90": [round(r_p10, 5), round(r_p50, 5), round(r_p90, 5)],
            "roughness_p90_p10_spread": round(r_p90 - r_p10, 5),
            "used_3d_anatomical_zones": bool(has_3d),
            "mm_per_texel": round(pitch, 5),
            "tile_freq": round(tile_freq, 3),
            "effective_cell_mm": round(eff_cell_mm, 4),
            "nyquist_mtf": round(nyquist_mtf, 4),
            "obs_crease_support_forehead_mean": round(
                float(obs_crease_support[w_forehead > 0.3].mean()) if np.any(w_forehead > 0.3) else 0.0, 4
            ),
            "rhytid_rms_forehead_um": round(
                float(np.sqrt(np.mean(rhytid_um[w_forehead > 0.3] ** 2))) if np.any(w_forehead > 0.3) else 0.0, 4
            ),
            "quiet_patch_p10_p90": [
                round(float(np.percentile(quiet_patch_gate[stat_mask], 10)), 4),
                round(float(np.percentile(quiet_patch_gate[stat_mask], 90)), 4),
            ],
            "filigree_veto_forehead_mean": round(
                float(filigree_veto[w_forehead > 0.3].mean()) if np.any(w_forehead > 0.3) else 1.0, 4
            ),
            "age_scale": round(age_s, 4),
        }
        return skin_normal, disp_u16, pore_cavity, regional_rough, diag

    # Legacy A08.5 code path (retained verbatim for controlled ablation)

    # 1. Build smooth 3D anatomical facial region masks in UV space (graceful fallback to `zone_soft` when uv_pos absent)
    w_tz = np.clip(zone_soft[..., 0].astype(np.float32), 0.0, 1.0)
    w_lip = np.clip(zone_soft[..., 1].astype(np.float32), 0.0, 1.0)
    w_lid = np.clip(zone_soft[..., 2].astype(np.float32), 0.0, 1.0)

    has_3d = (
        uv_pos is not None
        and uv_pos.shape[:2] == (h, w)
        and eye_sockets is not None
        and "left" in eye_sockets
        and "right" in eye_sockets
    )
    if has_3d:
        lc = np.asarray(eye_sockets["left"]["center"], dtype=np.float32)
        rc = np.asarray(eye_sockets["right"]["center"], dtype=np.float32)
        em = 0.5 * (lc + rc)
        ipd = max(float(np.linalg.norm(lc - rc)), 0.045)
        pos = uv_pos.astype(np.float32)
        dx = np.abs(pos[..., 0] - em[0]) / ipd
        dy = (pos[..., 1] - em[1]) / ipd  # Blender Z-up: -Y is anterior face
        dz = (pos[..., 2] - em[2]) / ipd
        ant = _smoothstep_np(0.70, 0.05, dy)
        ant_tight = _smoothstep_np(0.35, -0.15, dy)
        hw_f = np.clip(uv_hw.astype(np.float32), 0.0, 1.0) if uv_hw is not None else np.ones((h, w), dtype=np.float32)

        w_nose_3d = (
            _smoothstep_np(0.46, 0.16, dx)
            * _smoothstep_np(-0.74, -0.48, dz)
            * _smoothstep_np(0.38, 0.08, dz)
            * ant_tight
        )
        w_nose_tz = np.clip(np.maximum(w_tz, w_nose_3d), 0.0, 1.0)
        w_forehead = (
            _smoothstep_np(1.22, 0.72, dx)
            * _smoothstep_np(0.24, 0.48, dz)
            * _smoothstep_np(1.32, 0.95, dz)
            * ant
        )
        w_glabella = (
            _smoothstep_np(0.32, 0.10, dx)
            * _smoothstep_np(-0.02, 0.16, dz)
            * _smoothstep_np(0.55, 0.30, dz)
            * ant_tight
        )
        w_periocular = (
            _smoothstep_np(0.48, 0.70, dx)
            * _smoothstep_np(1.20, 0.90, dx)
            * _smoothstep_np(-0.34, -0.10, dz)
            * _smoothstep_np(0.24, 0.04, dz)
            * ant
        )
        w_malar = (
            _smoothstep_np(0.26, 0.46, dx)
            * _smoothstep_np(1.18, 0.85, dx)
            * _smoothstep_np(-0.92, -0.62, dz)
            * _smoothstep_np(-0.10, -0.32, dz)
            * ant
        )
        w_jaw_beard = (
            _smoothstep_np(1.25, 0.75, dx)
            * _smoothstep_np(-1.72, -1.35, dz)
            * _smoothstep_np(-0.68, -0.92, dz)
            * ant
            * (1.0 - w_lip)
        )
        w_neck = np.clip(np.maximum(_smoothstep_np(-1.35, -1.78, dz), 1.0 - hw_f), 0.0, 1.0)
        w_scalp = _smoothstep_np(1.05, 1.48, dz) * hw_f
        # Expand lip mask gently if geometric zone_soft lip channel is sparse
        w_lip_3d = (
            _smoothstep_np(0.50, 0.28, dx)
            * _smoothstep_np(-1.14, -0.98, dz)
            * _smoothstep_np(-0.66, -0.82, dz)
            * ant_tight
        )
        w_lip_eff = np.clip(np.maximum(w_lip, w_lip_3d * 0.55), 0.0, 1.0)
    else:
        w_nose_tz = w_tz
        w_forehead = np.clip((1.0 - w_lip) * (1.0 - w_lid) * 0.35, 0.0, 1.0)
        w_glabella = w_tz * 0.35
        w_periocular = w_lid * 0.55
        w_malar = np.clip(1.0 - np.maximum.reduce([w_tz, w_lip, w_lid]), 0.0, 1.0)
        w_jaw_beard = np.zeros((h, w), dtype=np.float32)
        w_neck = np.zeros((h, w), dtype=np.float32)
        w_scalp = np.zeros((h, w), dtype=np.float32)
        w_lip_eff = w_lip

    # 2. Domain-warped periodic cellular `sulci cutis` + follicular pore ostia (zero repeating tile grid!)
    sulci_tile, pores_tile = _periodic_worley_height_and_pores(512, seed=seed)
    # Physical tiling frequency: ~8.5 tiles across >=1024 head atlas (~1.8 mm sulci, ~0.35 mm pores);
    # clamp below 1024 so low-res unit/preview textures stay Nyquist-clean.
    tile_freq = 8.5 * min(1.0, max(float(w), 256.0) / 1024.0)
    u_lin = np.linspace(0.0, tile_freq * 512.0, w, endpoint=False, dtype=np.float32)
    v_lin = np.linspace(0.0, tile_freq * 512.0, h, endpoint=False, dtype=np.float32)
    # Smooth low-frequency 2D warp field (64x64 -> HxW) eliminates any discernible tile repetition
    warp_lo_x = cv2.GaussianBlur(rng.normal(0.0, 1.0, (64, 64)).astype(np.float32), (0, 0), sigmaX=4.0)
    warp_lo_y = cv2.GaussianBlur(rng.normal(0.0, 1.0, (64, 64)).astype(np.float32), (0, 0), sigmaX=4.0)
    wx = cv2.resize(warp_lo_x, (w, h), interpolation=cv2.INTER_CUBIC) * 95.0
    wy = cv2.resize(warp_lo_y, (w, h), interpolation=cv2.INTER_CUBIC) * 95.0
    map_x = np.mod(u_lin[None, :] + wx, 512.0).astype(np.float32)
    map_y = np.mod(v_lin[:, None] + wy, 512.0).astype(np.float32)

    sulci_full = cv2.remap(sulci_tile, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    pores_full = cv2.remap(pores_tile, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    del wx, wy, map_x, map_y

    # Secondary offset-frequency fine pore & micro-grain layer so cheeks & T-zone have rich multi-scale pore diameters
    u_lin2 = np.linspace(0.0, (tile_freq * 1.65) * 512.0, w, endpoint=False, dtype=np.float32)
    v_lin2 = np.linspace(0.0, (tile_freq * 1.65) * 512.0, h, endpoint=False, dtype=np.float32)
    map_x2 = np.ascontiguousarray(np.broadcast_to(np.mod(u_lin2[None, :] + 173.0, 512.0).astype(np.float32), (h, w)))
    map_y2 = np.ascontiguousarray(np.broadcast_to(np.mod(v_lin2[:, None] + 289.0, 512.0).astype(np.float32), (h, w)))
    pores_fine = cv2.remap(pores_tile, map_x2, map_y2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    del map_x2, map_y2

    # Regional anatomical amplitude weights (micrometre scaling):
    #   - Nose/alae/medial cheek: prominent sebaceous follicular pores + cellular sulci
    #   - Forehead/lateral cheek/jaw: crisp rhomboid sulci + moderate pores
    #   - Eyelids: fine delicate skin grain (minimal pores)
    #   - Vermilion lips: zero circular pores, crisp vertical labial pleats instead!
    non_lip_lid = np.clip(1.0 - np.maximum(w_lip_eff, w_lid * 0.72), 0.12, 1.0)
    pore_amp = np.clip(
        (0.55 + 0.65 * w_nose_tz + 0.42 * w_malar + 0.22 * w_forehead - 0.25 * w_neck - 0.20 * w_scalp) * non_lip_lid,
        0.0,
        1.35,
    )
    sulci_amp = np.clip(
        (0.85 + 0.25 * w_forehead + 0.22 * w_malar + 0.20 * w_periocular + 0.18 * w_jaw_beard - 0.18 * w_scalp)
        * (1.0 - w_lip_eff * 0.85),
        0.15,
        1.25,
    )
    cellular_um = (
        sulci_full * sulci_amp * 1.65
        + pores_full * pore_amp * 1.15
        + pores_fine * pore_amp * 0.42
    ).astype(np.float32)

    # 3. Directional anatomical micro-rhytids & vertical vermilion lip pleats (age-scaled, zero hard bands)
    u_01 = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    v_01 = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    rhytid_um = np.zeros((h, w), dtype=np.float32)
    age_s = float(np.clip(0.55 + 0.75 * age_factor, 0.35, 1.35))
    if has_3d:
        # Organic phase jitter so lines waver naturally like real collagen furrows
        phase_jit = cv2.resize(
            cv2.GaussianBlur(rng.normal(0.0, 1.0, (96, 96)).astype(np.float32), (0, 0), sigmaX=3.5),
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )
        # Horizontal forehead micro-rhytids driven by 3D vertical coordinate `dz`
        fore_wave = np.sin(2.0 * np.pi * (dz * 11.5 + 0.24 * phase_jit))
        fore_furrow = -np.power(np.clip(0.5 - 0.5 * fore_wave, 0.0, 1.0), 3.2) * 26.0 * age_s
        # Subtle glabellar vertical 11s driven by `dx`
        glab_wave = np.cos(2.0 * np.pi * (dx * 6.5 + 0.18 * phase_jit))
        glab_furrow = -np.power(np.clip(0.5 - 0.5 * glab_wave, 0.0, 1.0), 3.5) * 22.0 * age_s
        # Lateral periocular crow's-feet radiating smoothly from outer canthus
        ang_c = np.arctan2(dz + 0.05, np.maximum(dx - 0.45, 0.02))
        crow_wave = np.sin(ang_c * 9.0 + 0.28 * phase_jit)
        crow_furrow = -np.power(np.clip(0.5 - 0.5 * crow_wave, 0.0, 1.0), 3.2) * 20.0 * age_s
        # Transverse neck Langer lines
        neck_wave = np.sin(2.0 * np.pi * (dz * 8.0 + 0.25 * phase_jit))
        neck_furrow = -np.power(np.clip(0.5 - 0.5 * neck_wave, 0.0, 1.0), 3.4) * 16.0 * age_s
        rhytid_um = (
            fore_furrow * w_forehead * 0.72
            + glab_furrow * w_glabella * 0.78
            + crow_furrow * w_periocular * 0.72
            + neck_furrow * w_neck * 0.55
        ).astype(np.float32)

    # Vertical vermilion lip pleats (anisotropic along UV.x / anatomical horizontal lip contour)
    lip_pleats_um = (
        24.0 * np.sin(2.0 * np.pi * (u_01 * 185.0 + 0.35 * np.sin(2.0 * np.pi * v_01 * 22.0)))
        + 13.0 * np.sin(2.0 * np.pi * (u_01 * 340.0 + 0.7))
    ).astype(np.float32) * w_lip_eff

    # 4. Chroma-gated observed photographic relief (directional creases + chroma-neutral fine pores; NO freckle embossing!)
    rgb_u8 = np.clip(albedo_srgb * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] / 255.0

    s_f0 = max(0.8, h / 3200.0)
    s_f1 = max(2.2, h / 1100.0)
    s_m1 = max(5.5, h / 460.0)
    l_f0 = cv2.GaussianBlur(L, (0, 0), sigmaX=s_f0)
    l_f1 = cv2.GaussianBlur(L, (0, 0), sigmaX=s_f1)
    l_m1 = cv2.GaussianBlur(L, (0, 0), sigmaX=s_m1)
    obs_fine = l_f0 - l_f1
    obs_mid = l_f1 - l_m1

    # Structure-tensor directional coherence for mid-band creases (rejects isotropic albedo mottling)
    bx = cv2.Sobel(obs_mid, cv2.CV_32F, 1, 0, ksize=3)
    by = cv2.Sobel(obs_mid, cv2.CV_32F, 0, 1, ksize=3)
    s_ten = max(3.5, h / 340.0)
    jxx = cv2.GaussianBlur(bx * bx, (0, 0), sigmaX=s_ten)
    jyy = cv2.GaussianBlur(by * by, (0, 0), sigmaX=s_ten)
    jxy = cv2.GaussianBlur(bx * by, (0, 0), sigmaX=s_ten)
    coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-8)
    aniso_gate = np.clip((coh - 0.16) / 0.44, 0.18, 1.0).astype(np.float32)

    # Strict illumination-invariant chromaticity gate (RGB / (R+G+B)) so colored freckles/moles/eyebrows
    # NEVER emboss as geometry while pure-shading creases & pores (zero chromaticity shift) pass cleanly!
    rgb_f = np.clip(albedo_srgb.astype(np.float32), 0.0, 1.0)
    rgb_sum = np.maximum(rgb_f[..., 0] + rgb_f[..., 1] + rgb_f[..., 2], 0.08)
    r_chr = rgb_f[..., 0] / rgb_sum
    b_chr = rgb_f[..., 2] / rgb_sum
    s_chr_bg = max(s_m1 * 1.8, 8.0)
    chr_dev = np.sqrt(
        (r_chr - cv2.GaussianBlur(r_chr, (0, 0), sigmaX=s_chr_bg)) ** 2
        + (b_chr - cv2.GaussianBlur(b_chr, (0, 0), sigmaX=s_chr_bg)) ** 2
    )
    chr_edge = np.sqrt(
        cv2.Sobel(r_chr, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(r_chr, cv2.CV_32F, 0, 1, ksize=3) ** 2
        + cv2.Sobel(b_chr, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(b_chr, cv2.CV_32F, 0, 1, ksize=3) ** 2
    )
    chr_metric = cv2.GaussianBlur(np.maximum(chr_dev, chr_edge * 0.65), (0, 0), sigmaX=max(2.0, s_f1))
    chroma_gate = np.exp(-((chr_metric / 0.018) ** 2)).astype(np.float32)

    cov_u8 = (covered_mask > 0.5).astype(np.uint8)
    erode_r = max(3, round(h / 256.0))
    cov_safe = cv2.erode(cov_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1)))
    cov_soft = cv2.GaussianBlur(cov_safe.astype(np.float32), (0, 0), sigmaX=max(8.0, h / 64.0))

    obs_um = np.clip(
        (obs_fine * 520.0 + obs_mid * aniso_gate * 460.0) * chroma_gate * cov_soft * (1.0 - 0.55 * w_lid),
        -34.0,
        34.0,
    ).astype(np.float32)

    # 5. Calibrated CC0 Vitruvian anatomical height priors (when available)
    vit_um = np.zeros((h, w), dtype=np.float32)
    if vit_h_map is not None and vit_h_map.shape[:2] == (h, w):
        vh_hp = vit_h_map.astype(np.float32) - cv2.GaussianBlur(vit_h_map.astype(np.float32), (0, 0), sigmaX=max(12.0, h / 180.0))
        vit_um += np.clip(vh_hp * 220.0, -24.0, 24.0)
    if vit_age_map is not None and vit_age_map.shape[:2] == (h, w):
        va_hp = vit_age_map.astype(np.float32) - cv2.GaussianBlur(vit_age_map.astype(np.float32), (0, 0), sigmaX=max(16.0, h / 140.0))
        vit_um += np.clip(va_hp * 180.0 * age_s, -22.0, 22.0)

    # 6. Unified physical height field -> 16-bit displacement + coherent tangent-space unit normal + pore cavity field
    half_cap = float(disp_full_scale_um) * 0.48
    height_um = np.clip(cellular_um + rhytid_um + lip_pleats_um + obs_um + vit_um, -half_cap, half_cap).astype(np.float32)
    disp_01 = np.clip(0.5 + height_um / max(float(disp_full_scale_um), 1e-3), 0.02, 0.98)
    disp_u16 = np.round(disp_01 * 65535.0).astype(np.uint16)

    # Physical effective pitch (~75 um micro-facet scale at 4096 head atlas, sub-linear Nyquist scaling below 4K)
    dx_um = 75.0 * ((4096.0 / max(float(w), 512.0)) ** 0.45)
    gx_um = cv2.Sobel(height_um, cv2.CV_32F, 1, 0, ksize=3) * 0.125  # central diff per texel
    gy_um = cv2.Sobel(height_um, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    # Mild calibration factor 1.05 preserves micro-crest crispness across 8-bit tangent quantization & Cycles Strength=0.42
    slope_scale = 1.05 / max(dx_um, 1.0)
    nx = np.clip(-gx_um * slope_scale, -0.78, 0.78)
    ny = np.clip(gy_um * slope_scale, -0.78, 0.78)  # OpenGL +Y tangent convention
    nz = np.sqrt(np.maximum(0.16, 1.0 - nx * nx - ny * ny))
    skin_normal = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
    skin_normal /= np.maximum(np.linalg.norm(skin_normal, axis=-1, keepdims=True), 1e-6)

    # Pore cavity field in [0..1]: 0 = concave follicular pit / sulcus groove (matte), 1 = convex lipid plateau (satin)
    pore_cavity = np.clip(0.54 + height_um / 46.0, 0.0, 1.0).astype(np.float32)

    # 7. Physiological regional sebum roughness + micro-cavity pore-pit contrast
    r_cheek = float(np.clip(cheek_roughness, 0.44, 0.56))
    r_tz = float(np.clip(tzone_roughness, 0.34, 0.44))
    r_lip = float(np.clip(lip_roughness, 0.26, 0.36))
    r_lid = float(np.clip(eyeshadow_roughness, 0.44, 0.56))

    base_r = np.full((h, w), r_cheek + 0.04, dtype=np.float32)
    base_r = base_r * (1.0 - w_malar * 0.85) + r_cheek * (w_malar * 0.85)
    base_r = base_r * (1.0 - w_forehead * 0.85) + (r_cheek - 0.04) * (w_forehead * 0.85)
    base_r = base_r * (1.0 - w_nose_tz * 0.90) + r_tz * (w_nose_tz * 0.90)
    base_r = base_r * (1.0 - w_lid * 0.85) + r_lid * (w_lid * 0.85)
    base_r = base_r * (1.0 - w_jaw_beard * 0.78) + 0.61 * (w_jaw_beard * 0.78)
    base_r = base_r * (1.0 - w_neck * 0.75) + 0.60 * (w_neck * 0.75)
    base_r = base_r * (1.0 - w_scalp * 0.72) + 0.65 * (w_scalp * 0.72)
    base_r = base_r * (1.0 - w_lip_eff * 0.92) + r_lip * (w_lip_eff * 0.92)

    # Micro-cavity sebum contrast: pore ostia/sulci (+0.11 matte) vs convex cristae cutis plateaus (-0.075 satin)
    micro_r_delta = ((0.52 - pore_cavity) * 0.195 * (1.0 - 0.55 * w_lid)).astype(np.float32)
    # Macro natural sebum blotchiness (~15-30 mm organic variation so cheeks never read like uniform sprayed plastic)
    blotch = cv2.resize(
        cv2.GaussianBlur(rng.normal(0.0, 1.0, (96, 96)).astype(np.float32), (0, 0), sigmaX=2.8),
        (w, h),
        interpolation=cv2.INTER_CUBIC,
    )
    blotch_r = np.clip(blotch * 0.026, -0.055, 0.055).astype(np.float32)

    if vit_rgh_map is not None and vit_rgh_map.shape[:2] == (h, w):
        vit_r_hp = vit_rgh_map.astype(np.float32) - cv2.GaussianBlur(vit_rgh_map.astype(np.float32), (0, 0), sigmaX=max(16.0, h / 160.0))
        regional_rough = np.clip(base_r + micro_r_delta + blotch_r + vit_r_hp * 0.65, 0.25, 0.84).astype(np.float32)
    else:
        regional_rough = np.clip(base_r + micro_r_delta + blotch_r, 0.25, 0.84).astype(np.float32)

    # Diagnostics sampled on valid head/covered region
    stat_mask = (uv_valid & (covered_mask > 0.5)) if uv_valid is not None else (covered_mask > 0.5)
    if not np.any(stat_mask):
        stat_mask = np.ones((h, w), dtype=bool)
    d_sub = disp_01[stat_mask][:: max(1, int(stat_mask.sum()) // 20000)]
    n_xy = np.sqrt(skin_normal[..., 0] ** 2 + skin_normal[..., 1] ** 2)[stat_mask][:: max(1, int(stat_mask.sum()) // 20000)]
    r_sub = regional_rough[stat_mask][:: max(1, int(stat_mask.sum()) // 20000)]
    d_p10, d_p50, d_p90 = [float(x) for x in np.percentile(d_sub, [10, 50, 90])]
    n_p10, n_p50, n_p90 = [float(x) for x in np.percentile(n_xy, [10, 50, 90])]
    r_p10, r_p50, r_p90 = [float(x) for x in np.percentile(r_sub, [10, 50, 90])]
    diag = {
        "disp_full_scale_um": float(disp_full_scale_um),
        "height_relief_p90_p10_um": round((d_p90 - d_p10) * float(disp_full_scale_um), 3),
        "disp_p10_p50_p90": [round(d_p10, 5), round(d_p50, 5), round(d_p90, 5)],
        "normal_xy_p10_p50_p90": [round(n_p10, 5), round(n_p50, 5), round(n_p90, 5)],
        "roughness_p10_p50_p90": [round(r_p10, 5), round(r_p50, 5), round(r_p90, 5)],
        "roughness_p90_p10_spread": round(r_p90 - r_p10, 5),
        "used_3d_anatomical_zones": bool(has_3d),
    }
    return skin_normal, disp_u16, pore_cavity, regional_rough, diag


def synthesize_dielectric_specular_f0(
    zone_soft: np.ndarray,
    cavity_ao: np.ndarray,
    *,
    base_spec_level: float = 0.36,
) -> np.ndarray:
    """Generate calibrated dielectric specular level map [0..1] (0.50 = 4% F0; human skin ~2.8%-3.8% F0).

    Strictly dielectric (metallic = 0.0 everywhere). Slightly higher on oily T-zone & moist lips,
    attenuated inside deep pores/creases by geometric cavity_ao.
    """
    tz = zone_soft[..., 0].astype(np.float32)
    lip = zone_soft[..., 1].astype(np.float32)
    lid = zone_soft[..., 2].astype(np.float32)
    spec = base_spec_level + 0.08 * tz + 0.12 * lip - 0.04 * lid
    cav = np.clip(cavity_ao.astype(np.float32), 0.35, 1.0)
    return np.clip(spec * (0.65 + 0.35 * cav), 0.18, 0.62).astype(np.float32)


def validate_pbr_material_package(
    albedo_srgb: np.ndarray,
    normal_xyz: np.ndarray,
    roughness: np.ndarray,
    specular_f0: np.ndarray,
    thickness: np.ndarray,
    cavity_ao: np.ndarray,
    sss_radius_rgb: list[float] | tuple[float, float, float],
) -> dict[str, Any]:
    """Validate G04/G05 radiometric & energy-conservation invariants on a PBR skin material package."""
    maps = {
        "albedo": albedo_srgb,
        "normal": normal_xyz,
        "roughness": roughness,
        "specular_f0": specular_f0,
        "thickness": thickness,
        "cavity_ao": cavity_ao,
    }
    all_finite = all(bool(np.all(np.isfinite(m))) for m in maps.values())
    alb_lin = np.clip(albedo_srgb, 0.0, 1.0) ** 2.2
    alb_p99 = float(np.percentile(alb_lin, 99))
    n_len = np.linalg.norm(normal_xyz, axis=-1)
    n_unit_err = float(np.max(np.abs(n_len - 1.0)))
    n_nonflat_std = float(np.std(normal_xyz[..., :2]))
    rgh_min, rgh_max = float(roughness.min()), float(roughness.max())
    spec_max = float(specular_f0.max())
    # Energy conservation: dielectric specular reflectance F0 = 0.08 * spec_level <= 0.05; diffuse + F0 <= 1.0
    max_f0 = 0.08 * spec_max
    energy_conserved = bool((alb_p99 + max_f0) <= 0.98 and max_f0 <= 0.06)
    sss_r, sss_g, sss_b = float(sss_radius_rgb[0]), float(sss_radius_rgb[1]), float(sss_radius_rgb[2])
    sss_red_dominant = bool(sss_r > sss_g and sss_r > sss_b and sss_r > 0.0 and sss_g > 0.0 and sss_b > 0.0)
    passed = bool(
        all_finite
        and energy_conserved
        and sss_red_dominant
        and n_unit_err < 0.02
        and n_nonflat_std > 0.005
        and 0.12 <= rgh_min
        and rgh_max <= 0.96
    )
    return {
        "all_finite": all_finite,
        "metallic": 0.0,
        "albedo_linear_p99": round(alb_p99, 4),
        "max_dielectric_f0": round(max_f0, 4),
        "energy_conserved": energy_conserved,
        "sss_red_dominant": sss_red_dominant,
        "normal_max_unit_err": round(n_unit_err, 5),
        "normal_xy_relief_std": round(n_nonflat_std, 5),
        "roughness_range": [round(rgh_min, 4), round(rgh_max, 4)],
        "thickness_range": [round(float(thickness.min()), 4), round(float(thickness.max()), 4)],
        "sss_radius_rgb": [round(float(x), 4) for x in sss_radius_rgb],
        "passed": passed,
    }

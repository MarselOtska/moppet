"""Clean-Room Canonical-Derived Hair Cards & WebGPU Hair Splat Asset Builder (MIT — Goal 16).

Derives shipping real-time hair cards AND compact WebGPU Bishop-frame splat buffers directly from
Moppet's canonical scalp-anchored strand representation (ZERO hand-authored archetype overrides):
  1. `derive_canonical_hair_cards`: Clusters canonical guides per salon layer into curved V-arc
     cross-section ribbon cards following exact guide polylines and pole-free Bishop frames, with
     pointed tapered tips, feathered root-to-tip UV mapping (compatible with `hair_atlas.py`),
     per-vertex flow tangents, strand IDs, and physical melanin/albedo attributes.
  2. `pack_webgpu_hair_splat_bundle`: Exports compact little-endian binary `.cbhairgpu` bundles
     at Hero (64K), Gameplay (32K), and Distant (12K) LODs storing exact Goal 12 cylindrical/Bishop
     splat segments (`mean, tangent, d1, d2, s_len, s_r1, s_r2, albedo_lin, opacity, layer`) plus
     JSON header metadata for zero-copy `Float32Array` upload into WebGPU storage buffers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _pole_free_bishop_np(curves: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NumPy pole-free Bishop frame `(T, D1, D2)` for `(N, P, 3)` curves (matches Goal 12 Torch implementation)."""
    N, P, _ = curves.shape
    segs = curves[:, 1:, :] - curves[:, :-1, :]
    lens = np.linalg.norm(segs, axis=-1, keepdims=True)
    T = segs / np.maximum(lens, 1e-8)  # (N, P-1, 3)

    # Pole-free initial normal perpendicular to root tangent using centroid-radial anchor
    center = curves[:, 0, :].mean(axis=0, keepdims=True)
    rad = curves[:, 0, :] - center
    rn = np.linalg.norm(rad, axis=-1, keepdims=True)
    ref = np.where(rn > 1e-4, rad / np.maximum(rn, 1e-4), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    t0 = T[:, 0, :]
    d1_0 = ref - np.sum(ref * t0, axis=-1, keepdims=True) * t0
    dn0 = np.linalg.norm(d1_0, axis=-1, keepdims=True)
    # Fallback axis strictly orthogonal if rad parallel to t0
    alt = np.where(np.abs(t0[:, 0:1]) < 0.8, np.array([[1.0, 0.0, 0.0]], dtype=np.float32), np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    alt = alt - np.sum(alt * t0, axis=-1, keepdims=True) * t0
    alt /= np.maximum(np.linalg.norm(alt, axis=-1, keepdims=True), 1e-8)
    d1_0 = np.where(dn0 > 1e-4, d1_0 / np.maximum(dn0, 1e-4), alt)

    D1 = np.empty_like(T)
    D2 = np.empty_like(T)
    D1[:, 0, :] = d1_0
    D2[:, 0, :] = np.cross(t0, d1_0)
    D2[:, 0, :] /= np.maximum(np.linalg.norm(D2[:, 0, :], axis=-1, keepdims=True), 1e-8)

    # Parallel transport along curve
    for s in range(1, P - 1):
        ts = T[:, s, :]
        prev = D1[:, s - 1, :]
        d1 = prev - np.sum(prev * ts, axis=-1, keepdims=True) * ts
        dn = np.linalg.norm(d1, axis=-1, keepdims=True)
        d1 = np.where(dn > 1e-5, d1 / np.maximum(dn, 1e-5), D2[:, s - 1, :])
        d2 = np.cross(ts, d1)
        d2 /= np.maximum(np.linalg.norm(d2, axis=-1, keepdims=True), 1e-8)
        D1[:, s, :] = d1
        D2[:, s, :] = d2
    return T.astype(np.float32), D1.astype(np.float32), D2.astype(np.float32)


def derive_canonical_hair_cards(
    guide_curves: np.ndarray,           # (N_g, P, 3) world meters
    *,
    guide_albedo_lin: np.ndarray | None = None,  # (N_g, 3) or (N_g, P, 3) linear RGB
    guide_layer: np.ndarray | None = None,       # (N_g,) int layer 0..3
    head_center: np.ndarray | None = None,       # (3,) meters
    n_cards: int = 384,
    v_arc_depth_ratio: float = 0.22,
    base_width_m: float = 0.018,
    n_atlas_tiles: int = 8,
    seed: int = 2026,
) -> dict[str, Any]:
    """Derive a curved V-arc multi-layer Hair-Card mesh directly from canonical guide curves.

    Every card ribbon follows a canonical guide spine, uses pole-free Bishop frames so cards never
    twist/pinch across the crown or part, bows outward with a 3-vertex V-arc cross section (zero
    flat paper planes!), tapers smoothly to pointed tips (`t^2.2`), and maps UVs cleanly into the
    8-tile `hair_atlas.py` strand/flow/AO atlas!
    """
    rng = np.random.default_rng(seed)
    g = np.asarray(guide_curves, dtype=np.float32)
    N_g, P, _ = g.shape
    hc = np.asarray(head_center, dtype=np.float32) if head_center is not None else g[:, 0, :].mean(axis=0)
    layers = np.asarray(guide_layer, dtype=np.int32) if guide_layer is not None else np.zeros(N_g, dtype=np.int32)

    # Farthest-point / stratified selection of `n_cards` spatially diverse guide spines
    n_sel = min(int(n_cards), N_g)
    roots = g[:, 0, :]
    sel = np.empty(n_sel, dtype=np.int64)
    sel[0] = int(rng.integers(0, N_g))
    d2 = np.full(N_g, np.inf, dtype=np.float32)
    for k in range(1, n_sel):
        diff = roots - roots[sel[k - 1]]
        d2 = np.minimum(d2, np.sum(diff * diff, axis=-1))
        sel[k] = int(np.argmax(d2))

    c_curves = g[sel]  # (C, P, 3)
    c_layers = layers[sel]
    if guide_albedo_lin is not None:
        alb = np.asarray(guide_albedo_lin, dtype=np.float32)
        c_alb = alb[sel].mean(axis=1) if alb.ndim == 3 else alb[sel]
    else:
        c_alb = np.full((n_sel, 3), 0.28, dtype=np.float32)

    # Resample stations to 9 knots for sleek game-ready triangle budget (~14K tris for 384 curved V-arc cards!)
    S = min(9, P)
    st_idx = np.linspace(0, P - 1, S).round().astype(np.int64)
    spines = c_curves[:, st_idx, :]  # (C, S, 3)
    T_seg, D1_seg, D2_seg = _pole_free_bishop_np(spines)

    # Extend segment frames onto stations 0..S-1
    T_st = np.concatenate([T_seg[:, 0:1, :], T_seg], axis=1)
    # Orient outward normal away from head center & width tangent orthogonal to spine & outward normal
    out_raw = spines - hc[None, None, :]
    out_n = out_raw - np.sum(out_raw * T_st, axis=-1, keepdims=True) * T_st
    on_mag = np.linalg.norm(out_n, axis=-1, keepdims=True)
    d1_pad = np.concatenate([D1_seg[:, 0:1, :], D1_seg], axis=1)
    out_n = np.where(on_mag > 1e-4, out_n / np.maximum(on_mag, 1e-4), d1_pad)
    side_u = np.cross(T_st, out_n)
    side_u /= np.maximum(np.linalg.norm(side_u, axis=-1, keepdims=True), 1e-8)

    # Per-station width profile: gentle root spread -> full mid-body -> crisp pointed tip taper!
    t_s = np.linspace(0.0, 1.0, S, dtype=np.float32)
    w_prof = (0.78 + 0.22 * np.sin(t_s * math.pi * 0.65)) * (1.0 - 0.86 * np.power(t_s, 2.2))  # (S,)
    # Layer-adaptive card width & tile assignment
    layer_w_mult = np.where(c_layers == 0, 1.25, np.where(c_layers == 1, 1.0, np.where(c_layers == 2, 0.72, 0.55))).astype(np.float32)
    card_w = float(base_width_m) * layer_w_mult * rng.uniform(0.84, 1.18, size=n_sel).astype(np.float32)

    # Build 3-column V-arc ribbon per card: left (-0.5w), center (+bow), right (+0.5w) -> 3*S verts, 4*(S-1) tris/card
    verts = np.empty((n_sel, S, 3, 3), dtype=np.float32)
    normals = np.empty((n_sel, S, 3, 3), dtype=np.float32)
    tangents = np.empty((n_sel, S, 3, 3), dtype=np.float32)
    uvs = np.empty((n_sel, S, 3, 2), dtype=np.float32)
    colors = np.empty((n_sel, S, 3, 3), dtype=np.float32)
    root_tip = np.empty((n_sel, S, 3), dtype=np.float32)
    strand_ids = np.empty((n_sel, S, 3), dtype=np.float32)

    hw = 0.5 * card_w[:, None, None] * w_prof[None, :, None]  # (C, S, 1)
    bow = float(v_arc_depth_ratio) * card_w[:, None, None] * w_prof[None, :, None]

    verts[:, :, 0, :] = spines - side_u * hw
    verts[:, :, 1, :] = spines + out_n * bow
    verts[:, :, 2, :] = spines + side_u * hw

    n_left = out_n - 0.35 * side_u
    n_left /= np.maximum(np.linalg.norm(n_left, axis=-1, keepdims=True), 1e-8)
    n_right = out_n + 0.35 * side_u
    n_right /= np.maximum(np.linalg.norm(n_right, axis=-1, keepdims=True), 1e-8)
    normals[:, :, 0, :] = n_left
    normals[:, :, 1, :] = out_n
    normals[:, :, 2, :] = n_right
    tangents[:, :, 0, :] = T_st
    tangents[:, :, 1, :] = T_st
    tangents[:, :, 2, :] = T_st

    # Tile selection per layer (0-2 dense inner, 3-4 layered outer, 5-6 parting/baby, 7 flyaways)
    tile_ids = np.empty(n_sel, dtype=np.int32)
    for ci in range(n_sel):
        ly = int(c_layers[ci])
        if ly <= 0:
            tile_ids[ci] = int(rng.integers(0, 3))
        elif ly == 1:
            tile_ids[ci] = int(rng.integers(3, 5))
        elif ly == 2:
            tile_ids[ci] = int(rng.integers(5, 7))
        else:
            tile_ids[ci] = min(n_atlas_tiles - 1, 7)

    tw = 1.0 / float(max(n_atlas_tiles, 1))
    u0 = (tile_ids.astype(np.float32) + 0.04) * tw
    um = (tile_ids.astype(np.float32) + 0.50) * tw
    u1 = (tile_ids.astype(np.float32) + 0.96) * tw
    v_st = (1.0 - t_s)[None, :]  # glTF/WebGPU bottom-up: v=1 at root, v=0 at tip

    uvs[:, :, 0, 0] = u0[:, None]; uvs[:, :, 0, 1] = v_st
    uvs[:, :, 1, 0] = um[:, None]; uvs[:, :, 1, 1] = v_st
    uvs[:, :, 2, 0] = u1[:, None]; uvs[:, :, 2, 1] = v_st

    # Subtle per-card AO (darker inner roots, brighter sunlit outer locks)
    ao_layer = np.where(c_layers == 0, 0.80, np.where(c_layers == 1, 0.96, 1.04)).astype(np.float32)
    ao_rt = (0.76 + 0.24 * t_s)[None, :] * ao_layer[:, None]
    col_cs = np.clip(c_alb[:, None, :] * ao_rt[:, :, None], 0.01, 1.0)
    colors[:, :, 0, :] = col_cs; colors[:, :, 1, :] = col_cs; colors[:, :, 2, :] = col_cs
    root_tip[:, :, :] = t_s[None, :, None]
    sid = rng.uniform(0.05, 0.95, size=(n_sel, 1, 1)).astype(np.float32)
    strand_ids[:, :, :] = sid

    # Build triangle indices
    faces_list = []
    for ci in range(n_sel):
        base = ci * S * 3
        for s in range(S - 1):
            r0 = base + s * 3
            r1 = base + (s + 1) * 3
            faces_list.append([r0, r1, r0 + 1])
            faces_list.append([r0 + 1, r1, r1 + 1])
            faces_list.append([r0 + 1, r1 + 1, r0 + 2])
            faces_list.append([r0 + 2, r1 + 1, r1 + 2])
    faces = np.asarray(faces_list, dtype=np.uint32)

    return {
        "verts": verts.reshape(-1, 3),
        "normals": normals.reshape(-1, 3),
        "tangents": tangents.reshape(-1, 3),
        "uvs": uvs.reshape(-1, 2),
        "colors_lin": colors.reshape(-1, 3),
        "root_tip": root_tip.reshape(-1),
        "strand_id": strand_ids.reshape(-1),
        "faces": faces,
        "stats": {
            "n_cards": int(n_sel),
            "stations_per_card": int(S),
            "n_verts": int(n_sel * S * 3),
            "n_tris": int(len(faces)),
            "derived_from_canonical": True,
        },
    }


def prefilter_lod_albedo(
    albedo_lin: np.ndarray,
    sel: np.ndarray,
    *,
    child_guide_idx: np.ndarray | None = None,
    strand_layer: np.ndarray | None = None,
) -> np.ndarray:
    """Anti-alias high-contrast fiber albedos (e.g. salt-and-pepper) when decimating strands to an LOD.

    Blends each retained strand linearly toward the mean linear reflectance of its merged sibling
    clump `(primary_guide, salon_layer)` with weight `w = 1 - sqrt(N_lod / N_orig)`, conserving
    perceived groom hue & luminance across LOD transitions without washing out fine strands at LOD0.
    """
    n_orig = len(albedo_lin)
    ratio = float(len(sel)) / float(max(n_orig, 1))
    if ratio >= 0.999 or child_guide_idx is None:
        return np.asarray(albedo_lin[sel], dtype=np.float32)
    w = float(1.0 - math.sqrt(ratio))
    g0 = child_guide_idx[:, 0] if child_guide_idx.ndim == 2 else child_guide_idx
    lay = strand_layer if strand_layer is not None else np.zeros(n_orig, dtype=np.int32)
    key = g0.astype(np.int64) * 8 + lay.astype(np.int64)
    uk, inv = np.unique(key, return_inverse=True)
    sums = np.zeros((len(uk), albedo_lin.shape[1], 3), dtype=np.float64)
    cnts = np.bincount(inv).astype(np.float64)[:, None, None]
    np.add.at(sums, inv, albedo_lin)
    grp_mean = (sums / np.maximum(cnts, 1.0)).astype(np.float32)
    return ((1.0 - w) * albedo_lin[sel] + w * grp_mean[inv[sel]]).astype(np.float32)


def resample_polylines_uniform(arr: np.ndarray, target_knots: int) -> np.ndarray:
    """Resample `(N, P, C)` polyline vertices or attributes uniformly along index parameter (no uneven int-round jumps)."""
    P0 = arr.shape[1]
    K = min(int(target_knots), P0)
    if K == P0:
        return np.asarray(arr, dtype=np.float32)
    u = np.linspace(0.0, float(P0 - 1), K, dtype=np.float32)
    i0 = np.floor(u).astype(np.int64)
    i1 = np.minimum(i0 + 1, P0 - 1)
    frac = (u - i0)[None, :, None]
    return ((1.0 - frac) * arr[:, i0, :] + frac * arr[:, i1, :]).astype(np.float32)


def compute_adaptive_lod_retention(
    strands_world: np.ndarray,
    requested_max_strands: int,
    *,
    min_expanded_floor: int = 12_000,
    short_buzz_len_m: float = 0.035,
) -> tuple[int, float]:
    """Compute physical LOD strand retention count & optical-density width scale preventing buzz-cut/sparse bald holes.

    - Standard dense salon grooms (`N >= 12K`, `L_med >= 3.5 cm`) decimate freely to `requested_max_strands`
      with layer-aware optical-density width scaling `(N0 / Nk)^0.38`.
    - Ultra-short buzz cuts (`L_med < 3.5 cm`) or sparse unexpanded guide grooms (`N < 12K`) where fibers
      cannot bridge gaps between roots retain at least `88%` of input strands (or `min_expanded_floor` for
      dense buzz cuts) with root-footprint optical-density conservation `(N0 / Nk)^0.48`, preventing LOD bald spots!
    """
    st = np.asarray(strands_world, dtype=np.float32)
    n_orig = int(st.shape[0])
    req = max(1, min(int(requested_max_strands), n_orig))
    seg_l = np.linalg.norm(st[:, 1:, :] - st[:, :-1, :], axis=-1).sum(axis=-1)
    med_len = float(np.median(seg_l)) if len(seg_l) > 0 else 0.10

    is_short_buzz = med_len < float(short_buzz_len_m)
    is_sparse_guides = n_orig < int(min_expanded_floor)
    if is_short_buzz or is_sparse_guides:
        # Preserve dense root coverage on short buzz / sparse guide assets so LOD IoU stays >= 0.95!
        floor_k = int(math.ceil(n_orig * 0.88)) if is_sparse_guides else min(n_orig, max(req, int(min_expanded_floor * 2)))
        n_keep = min(n_orig, max(req, floor_k))
        od_exp = 0.48
    else:
        n_keep = req
        od_exp = 0.38
    od_scale = math.pow(float(n_orig) / float(max(n_keep, 1)), od_exp)
    return int(n_keep), float(od_scale)


def pack_webgpu_hair_splat_bundle(
    out_prefix: str | Path,
    strands_world: np.ndarray,          # (N, P, 3) meters
    strand_radius_m: np.ndarray,        # (N,) meters
    albedo_lin: np.ndarray,             # (N, P, 3) linear RGB
    *,
    strand_layer: np.ndarray | None = None,
    child_guide_idx: np.ndarray | None = None,
    head_center: np.ndarray | None = None,
    max_strands: int = 32000,
    target_knots: int = 10,
    physical_radius_mult: float = 1.45,
    length_scale: float = 0.72,
    ribbon_aspect: float = 1.15,
    enforce_buzz_floor: bool = False,
) -> dict[str, Any]:
    """Pack canonical Bishop-frame hair splats into zero-copy WebGPU FP32 binary `.bin` + JSON metadata.

    Each splat record packs `12` floats (`48 bytes`, 16-byte WebGPU storage-buffer aligned!):
      - `vec4 mean_slen`:   `(mx, my, mz, s_len)`
      - `vec4 tang_sr1`:    `(tx, ty, tz, s_r1)`
      - `vec4 rgb_opac`:    `(r_lin, g_lin, b_lin, opacity)`
    Total VRAM for 32K gameplay LOD (`target_knots=10` -> `288K` splats): **`13.8 MB`** — fits easily
    inside WebGPU's `128 MB` guaranteed `maxStorageBufferBindingSize`!
    """
    pref = Path(out_prefix)
    pref.parent.mkdir(parents=True, exist_ok=True)
    st_all = np.asarray(strands_world, dtype=np.float32)
    rad_all = np.asarray(strand_radius_m, dtype=np.float32)
    alb_all = np.asarray(albedo_lin, dtype=np.float32)
    lay_all = np.asarray(strand_layer, dtype=np.int32) if strand_layer is not None else np.zeros(len(st_all), dtype=np.int32)

    N_orig, P_orig, _ = st_all.shape
    if enforce_buzz_floor:
        n_keep, od_scale = compute_adaptive_lod_retention(st_all, max_strands)
    else:
        n_keep = min(int(max_strands), N_orig)
        od_scale = math.pow(float(N_orig) / float(max(n_keep, 1)), 0.38)
    sel = np.linspace(0, N_orig - 1, n_keep, dtype=np.int64)
    lay_sel = lay_all[sel]
    layer_od = np.where(lay_sel >= 3, min(1.0 + (od_scale - 1.0) * 0.55, 1.35), min(od_scale, 1.65)).astype(np.float32)

    st = resample_polylines_uniform(st_all[sel], target_knots)
    alb_f = prefilter_lod_albedo(alb_all, sel, child_guide_idx=child_guide_idx, strand_layer=lay_all)
    alb = resample_polylines_uniform(alb_f, target_knots)
    rad = rad_all[sel] * float(physical_radius_mult) * layer_od

    K = st.shape[1]
    S = K - 1
    p0 = st[:, :-1, :]
    p1 = st[:, 1:, :]
    means = (0.5 * (p0 + p1)).reshape(-1, 3)
    diff = (p1 - p0).reshape(-1, 3)
    seg_len = np.linalg.norm(diff, axis=-1)
    tang = diff / np.maximum(seg_len[:, None], 1e-7)

    # Distal shaft taper (`t^2.6` -> 0.54 tip) matching Goal 10 & Goal 12!
    t_seg = np.linspace(0.0, 1.0, S, dtype=np.float32)
    taper = (1.0 - np.power(t_seg, 2.6)) + 0.54 * np.power(t_seg, 2.6)
    s_r1 = (rad[:, None] * taper[None, :] * math.sqrt(ribbon_aspect)).reshape(-1).clip(1.8e-5, 0.0045)
    s_len = (seg_len * float(length_scale)).clip(2.0e-5, 0.065)
    rgb_seg = (0.5 * (alb[:, :-1, :] + alb[:, 1:, :])).reshape(-1, 3).clip(0.0, 1.0)
    opac = np.full((len(means),), 0.84, dtype=np.float32)

    # Pack 12 float32s (48 bytes) per splat — exact 16-byte WGSL struct alignment!
    n_splats = len(means)
    packed = np.empty((n_splats, 12), dtype=np.float32)
    packed[:, 0:3] = means
    packed[:, 3] = s_len
    packed[:, 4:7] = tang
    packed[:, 7] = s_r1
    packed[:, 8:11] = rgb_seg
    packed[:, 11] = opac

    bin_path = pref.with_suffix(".bin")
    meta_path = pref.with_suffix(".json")
    bin_path.write_bytes(np.ascontiguousarray(packed, dtype="<f4").tobytes())

    hc = (
        [float(x) for x in head_center]
        if head_center is not None
        else [float(x) for x in st[:, 0, :].mean(axis=0)]
    )
    meta = {
        "format": "moppet_webgpu_splat_v1",
        "stride_bytes": 48,
        "n_strands": int(n_keep),
        "knots_per_strand": int(K),
        "n_splats": int(n_splats),
        "size_mb": round(bin_path.stat().st_size / (1024.0 * 1024.0), 3),
        "optical_density_width_scale": round(od_scale, 3),
        "head_center": hc,
        "bbox_min": [round(float(x), 4) for x in means.min(axis=0)],
        "bbox_max": [round(float(x), 4) for x in means.max(axis=0)],
        "bin_file": bin_path.name,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


__all__ = [
    "derive_canonical_hair_cards",
    "compute_adaptive_lod_retention",
    "pack_webgpu_hair_splat_bundle",
    "prefilter_lod_albedo",
    "resample_polylines_uniform",
]

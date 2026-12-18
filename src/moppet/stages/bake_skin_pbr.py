"""Stage 3: Deterministic SkinGen-style 4K PBR skin & eye baker.

Implements:
  - Identity-preserving ratio de-lighting (Marigold IID low-frequency shading divisor; never bleaches skin/makeup)
  - Z-buffer visibility + SAM2 ~hair mask + dot(N, V)^4 grazing-angle cutoff (> 0.35 kills nostril rims)
  - Front-camera exclusivity on eyes/brows/lips/nose bridge (zero ghosted lips)
  - Zero-Janus back-of-head median skin-tone fill + smooth seam inpainting
  - Blink-lid UV strip synthesis & brow suppression when 3D brows are active
  - Reoriented Normal Mapping (RNM) macro + CC0 micro-pore normal blending + facial-zone roughness + SSS thickness
  - De-glared 2K iris extraction from eye close-up reference
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from moppet.core.blender_runner import run_blender_script
from moppet.core.mesh_io import compute_vertex_normals, patch_glb_moppet_materials
from moppet.core.paths import find_vitruvian_cc0_dir, resolve_vitruvian_cc0_provenance
from moppet.schema import (
    BaseTopologyManifest,
    MoppetMaterialExtras,
    IngestAudit,
    SkinParams,
)
from moppet.skin.collar_continuity import (
    build_smooth_collar_head_weight,
    equalize_mesh_uv_seams_pbr,
    harmonize_and_blend_collar_multiband,
    measure_collar_diagonal_step_de,
    rasterize_full_mesh_uv_island_mask,
    suppress_baked_eyebrows_uv,
    suppress_baked_eyelid_lashes_and_aperture_uv,
    synthesize_clean_body_prior_rgb,
)
from moppet.skin.rust_ops import has_rust_skin_hair_ops, rnm_blend_fast, uv_dilate
from moppet.skin.skingen import (
    apply_skingen_stack,
    synthesize_cavity_and_zone_roughness,
)
from moppet.skin.uv_inpaint import inpaint_uv_regions, synthesize_skin_zone_mask
from moppet.stages.diff_raster import rasterize_zbuffer_np


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def _quintic_smoothstep_f32(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """C2-continuous quintic smoothstep (zero second-derivative discontinuity at boundaries)."""
    denom = float(edge1 - edge0)
    if abs(denom) < 1e-6:
        return (x >= edge1).astype(np.float32) if denom >= 0.0 else (x <= edge1).astype(np.float32)
    t = np.clip((x - edge0) / denom, 0.0, 1.0).astype(np.float32)
    return (t * t * t * (t * (t * 6.0 - 15.0) + 10.0)).astype(np.float32)


def _rgb_to_oklab(rgb_srgb: np.ndarray) -> np.ndarray:
    lin = srgb_to_linear(np.clip(rgb_srgb, 0.0, 1.0).astype(np.float32))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_c = np.cbrt(np.maximum(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0))
    m_c = np.cbrt(np.maximum(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0))
    s_c = np.cbrt(np.maximum(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0))
    L = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    b_o = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    return np.stack([L, a, b_o], axis=-1).astype(np.float32)


def _oklab_to_rgb(oklab: np.ndarray) -> np.ndarray:
    L, a, b_o = oklab[..., 0], oklab[..., 1], oklab[..., 2]
    l_c = L + 0.3963377774 * a + 0.2158037573 * b_o
    m_c = L - 0.1055613458 * a - 0.0638541728 * b_o
    s_c = L - 0.0894841775 * a - 1.2914855480 * b_o
    l3, m3, s3 = l_c * l_c * l_c, m_c * m_c * m_c, s_c * s_c * s_c
    r = +4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3
    g = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3
    b = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3
    return np.clip(linear_to_srgb(np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)), 0.0, 1.0).astype(np.float32)


_OUTER_VERMILION_MP_INDICES: tuple[int, ...] = (
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146
)


def compute_head_texel_pitch_mm(
    verts: np.ndarray,
    faces: np.ndarray,
    tri_uvs: np.ndarray,
    head_weight: np.ndarray,
    tex_size: int,
) -> dict[str, float]:
    """Measure true metric head-skin texel pitch (mm/texel) from 3D-to-UV triangle area Jacobians."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    tuv = np.asarray(tri_uvs, dtype=np.float64)
    hw = np.asarray(head_weight, dtype=np.float64)
    head_mask = hw[f].mean(axis=1) > 0.5
    if not np.any(head_mask):
        head_mask = np.ones(len(f), dtype=bool)
    v0, v1, v2 = v[f[head_mask, 0]], v[f[head_mask, 1]], v[f[head_mask, 2]]
    world_area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    uv_px = tuv[head_mask] * float(tex_size)
    uv_area = 0.5 * np.abs(
        (uv_px[:, 1, 0] - uv_px[:, 0, 0]) * (uv_px[:, 2, 1] - uv_px[:, 0, 1])
        - (uv_px[:, 1, 1] - uv_px[:, 0, 1]) * (uv_px[:, 2, 0] - uv_px[:, 0, 0])
    )
    valid = (uv_area > 1e-4) & (world_area > 1e-12)
    if not np.any(valid):
        fallback = round(0.075 * ((4096.0 / max(float(tex_size), 512.0)) ** 0.45), 5)
        return {
            "tex_size": int(tex_size),
            "head_triangles_measured": 0,
            "median_mm_per_texel": fallback,
            "p10_mm_per_texel": fallback,
            "p90_mm_per_texel": fallback,
        }
    pitch_mm = np.sqrt(world_area[valid] / uv_area[valid]) * 1000.0
    return {
        "tex_size": int(tex_size),
        "head_triangles_measured": int(valid.sum()),
        "median_mm_per_texel": round(float(np.median(pitch_mm)), 5),
        "p10_mm_per_texel": round(float(np.percentile(pitch_mm, 10)), 5),
        "p90_mm_per_texel": round(float(np.percentile(pitch_mm, 90)), 5),
    }


def _detect_3d_mesh_oral_fissure(
    verts: np.ndarray,
    faces: np.ndarray,
    em: np.ndarray,
    ipd: float,
) -> dict[str, float] | None:
    """Locate the anatomical 3D oral fissure (stomion) and upper/lower vermilion bounds directly
    from anterior lower-face triangle geometry (opposing inner-lip Z normals + lip tubercle roll).
    """
    v64 = np.asarray(verts, dtype=np.float64)
    f64 = np.asarray(faces, dtype=np.int64)
    if len(v64) < 32 or len(f64) < 16 or ipd < 0.03:
        return None
    v0, v1, v2 = v64[f64[:, 0]], v64[f64[:, 1]], v64[f64[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_n = np.linalg.norm(fn, axis=1, keepdims=True)
    good_tri = fn_n[:, 0] > 1e-12
    if int(good_tri.sum()) < 32:
        return None
    fn_u = np.zeros_like(fn)
    fn_u[good_tri] = fn[good_tri] / fn_n[good_tri]
    fc = (v0 + v1 + v2) / 3.0

    dx = np.abs(fc[:, 0] - float(em[0])) / float(ipd)
    dy = (fc[:, 1] - float(em[1])) / float(ipd)
    dz = (fc[:, 2] - float(em[2])) / float(ipd)
    mid_sel = good_tri & (dx < 0.16) & (dy < 0.25) & (dz > -1.38) & (dz < -0.58)
    if int(mid_sel.sum()) < 32:
        return None

    step = 0.020
    bins = np.arange(-1.26, -0.74, step)
    nz_min_a = np.zeros(len(bins), dtype=np.float64)
    nz_max_a = np.zeros(len(bins), dtype=np.float64)
    nz_med_a = np.zeros(len(bins), dtype=np.float64)
    cnt_a = np.zeros(len(bins), dtype=np.int64)
    for bi, b0 in enumerate(bins):
        sel = mid_sel & (dz >= b0) & (dz < b0 + step)
        c = int(sel.sum())
        cnt_a[bi] = c
        if c > 0:
            nzs = fn_u[sel, 2]
            nz_min_a[bi] = float(nzs.min())
            nz_max_a[bi] = float(nzs.max())
            nz_med_a[bi] = float(np.median(nzs))

    best_i = -1
    best_score = -1.0
    for bi in range(1, len(bins) - 1):
        if cnt_a[bi] < 6 or cnt_a[bi - 1] < 4 or cnt_a[bi + 1] < 4:
            continue
        # Opposing upper (-Z) and lower (+Z) inner-mucosa faces meeting at the oral fissure
        if nz_min_a[bi] <= -0.78 and nz_max_a[bi] >= 0.78:
            lo_med = nz_med_a[bi - 1]
            hi_med = nz_med_a[bi + 1]
            flip = max(0.0, lo_med - hi_med)
            score = min(-nz_min_a[bi], nz_max_a[bi]) + 0.85 * flip + 0.002 * min(cnt_a[bi], 250)
            if score > best_score:
                best_score = score
                best_i = bi
    if best_i < 0:
        return None

    dz_stomion = float(bins[best_i] + 0.5 * step)

    # Walk upward from stomion until median nz flips from downward (-Z, upper lip) to upward (+Z, philtrum)
    dz_top = dz_stomion + 0.125
    for bi in range(best_i + 1, len(bins)):
        if cnt_a[bi] < 4:
            continue
        z_cur = float(bins[bi] + 0.5 * step)
        if z_cur - dz_stomion < 0.065:
            continue
        if nz_med_a[bi] >= 0.10:
            dz_top = float(bins[bi - 1] + 0.5 * step)
            break
    dz_top = float(np.clip(dz_top, dz_stomion + 0.085, min(-0.62, dz_stomion + 0.21)))

    # Walk downward from stomion until median nz flips from upward (+Z, lower lip) to downward (-Z, sulcus)
    dz_bot = dz_stomion - 0.145
    for bi in range(best_i - 1, -1, -1):
        if cnt_a[bi] < 4:
            continue
        z_cur = float(bins[bi] + 0.5 * step)
        if dz_stomion - z_cur < 0.075:
            continue
        if nz_med_a[bi] <= -0.05:
            dz_bot = float(bins[bi] + 0.5 * step)
            break
    dz_bot = float(np.clip(dz_bot, dz_stomion - 0.20, dz_stomion - 0.10))

    # Measure mouth corner half-width from lateral opposing-normal slit span
    slit_band = (
        good_tri
        & (dx < 0.52)
        & (dy < 0.22)
        & (dz >= dz_stomion - 0.045)
        & (dz <= dz_stomion + 0.045)
        & (np.abs(fn_u[:, 2]) >= 0.72)
    )
    lip_hw = float(np.clip(np.percentile(dx[slit_band], 98) + 0.02, 0.34, 0.48)) if int(slit_band.sum()) >= 12 else 0.40
    return {
        "dz_stomion": dz_stomion,
        "dz_top": dz_top,
        "dz_bot": dz_bot,
        "lip_hw": lip_hw,
    }


def build_true_vermilion_uv_mask(
    uv_pos: np.ndarray,
    uv_valid: np.ndarray,
    uv_hw: np.ndarray,
    raw_lip_zone: np.ndarray,
    *,
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    landmark_map: dict[str, Any] | None = None,
    eye_sockets: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Construct a C2-continuous UV mask restricted strictly to true lip vermilion mucosa.

    Validates every MediaPipe outer-vermilion anchor (`face_idx`, `ray_hit`, unit-simplex `bary`,
    3D oral bounding window, and closed-loop chord-jump / Cupid's-bow outlier checks), repairs
    isolated corrupt/missed anchors cleanly, and falls back to data-driven 3D oral-fissure or
    bounded-zone geometry without hardcoded subject heights.
    """
    h, w = uv_pos.shape[:2]
    raw_lip = np.clip(raw_lip_zone.astype(np.float32), 0.0, 1.0)
    valid_head = uv_valid & (uv_hw > 0.35)

    em = None
    ipd = 0.064
    if eye_sockets and "left" in eye_sockets and "right" in eye_sockets:
        cl = np.asarray(eye_sockets["left"]["center"], dtype=np.float64)
        cr = np.asarray(eye_sockets["right"]["center"], dtype=np.float64)
        em = 0.5 * (cl + cr)
        ipd = max(float(np.linalg.norm(cl - cr)), 0.045)

    rejected_anchors: list[dict[str, Any]] = []

    # 1. Primary 3D MediaPipe outer-vermilion polygon SDF path with strict anchor validation
    if (
        verts is not None
        and faces is not None
        and landmark_map is not None
        and isinstance(landmark_map.get("face_idx"), list)
        and isinstance(landmark_map.get("bary"), list)
        and len(landmark_map["face_idx"]) > max(_OUTER_VERMILION_MP_INDICES)
        and len(landmark_map["bary"]) > max(_OUTER_VERMILION_MP_INDICES)
    ):
        fidx_all = np.asarray(landmark_map["face_idx"], dtype=np.int64)
        bary_all = np.asarray(landmark_map["bary"], dtype=np.float64)
        ray_raw = landmark_map.get("ray_hit")
        has_ray = isinstance(ray_raw, list) and len(ray_raw) > max(_OUTER_VERMILION_MP_INDICES)
        v64 = np.asarray(verts, dtype=np.float64)
        f64 = np.asarray(faces, dtype=np.int64)
        n_lip = len(_OUTER_VERMILION_MP_INDICES)

        pts3d = np.zeros((n_lip, 3), dtype=np.float64)
        anchor_ok = np.ones(n_lip, dtype=bool)
        for k, mp_id in enumerate(_OUTER_VERMILION_MP_INDICES):
            fi = int(fidx_all[mp_id])
            if fi < 0 or fi >= len(f64):
                anchor_ok[k] = False
                rejected_anchors.append({"mp_id": int(mp_id), "reason": "bad_face_idx"})
                continue
            if has_ray and not bool(ray_raw[mp_id]):
                anchor_ok[k] = False
                rejected_anchors.append({"mp_id": int(mp_id), "reason": "ray_miss"})
                continue
            b = bary_all[mp_id]
            if b.shape != (3,) or not np.all(np.isfinite(b)) or float(b.min()) < -1e-4 or abs(float(b.sum()) - 1.0) > 1e-3:
                anchor_ok[k] = False
                rejected_anchors.append({"mp_id": int(mp_id), "reason": "bad_bary"})
                continue
            b_norm = b / float(b.sum())
            pt = (v64[f64[fi]] * b_norm[:, None]).sum(axis=0)
            if not np.all(np.isfinite(pt)):
                anchor_ok[k] = False
                rejected_anchors.append({"mp_id": int(mp_id), "reason": "nonfinite_pt"})
                continue
            if em is not None:
                adx = abs(float(pt[0] - em[0])) / ipd
                ady = float(pt[1] - em[1]) / ipd
                adz = float(pt[2] - em[2]) / ipd
                if adx > 0.54 or ady > 0.24 or adz < -1.52 or adz > -0.54:
                    anchor_ok[k] = False
                    rejected_anchors.append({"mp_id": int(mp_id), "reason": "outside_oral_box"})
                    continue
            pts3d[k] = pt

        # Iterative closed-contour 3D chord-jump & Cupid's-bow outlier check (catches misplaced anchors even with ray_hit=True)
        for _ in range(3):
            changed = False
            # Specific Cupid's-bow midpoint (k=5, mp_id=0) must not sit meaningfully above its adjacent peaks (k=4, k=6)
            if anchor_ok[5] and anchor_ok[4] and anchor_ok[6] and pts3d[5, 2] > max(pts3d[4, 2], pts3d[6, 2]) + 0.0015:
                anchor_ok[5] = False
                rejected_anchors.append({"mp_id": 0, "reason": "cupids_bow_z_outlier"})
                changed = True
            for k in range(n_lip):
                if not anchor_ok[k]:
                    continue
                kl = (k - 1) % n_lip
                kr = (k + 1) % n_lip
                if not (anchor_ok[kl] and anchor_ok[kr]):
                    continue
                mid = 0.5 * (pts3d[kl] + pts3d[kr])
                chord = float(np.linalg.norm(pts3d[kr] - pts3d[kl]))
                dz_dev = abs(float(pts3d[k, 2] - mid[2]))
                d3_dev = float(np.linalg.norm(pts3d[k] - mid))
                if dz_dev > max(0.42 * chord, 0.0042) or d3_dev > max(0.62 * chord, 0.0058):
                    anchor_ok[k] = False
                    rejected_anchors.append({"mp_id": int(_OUTER_VERMILION_MP_INDICES[k]), "reason": "contour_jump_outlier"})
                    changed = True
            if not changed:
                break

        # Compute max consecutive invalid run length around the closed ring
        n_valid = int(anchor_ok.sum())
        max_run = 0
        if n_valid > 0 and n_valid < n_lip:
            doubled = np.concatenate([anchor_ok, anchor_ok])
            cur_run = 0
            for flag in doubled:
                if not flag:
                    cur_run += 1
                    max_run = max(max_run, cur_run)
                else:
                    cur_run = 0
            max_run = min(max_run, n_lip - n_valid)

        repaired_mp_ids: list[int] = []
        if n_valid >= 17 and max_run <= 3:
            if n_valid < n_lip:
                # Reconstruct isolated (run=1) or short (run<=3) gaps from valid adjacent ring anchors
                visited = np.zeros(n_lip, dtype=bool)
                for k0 in range(n_lip):
                    if anchor_ok[k0] or visited[k0]:
                        continue
                    # Walk backward to start of invalid run
                    ks = k0
                    while not anchor_ok[(ks - 1) % n_lip]:
                        ks = (ks - 1) % n_lip
                    run_idx: list[int] = []
                    kc = ks
                    while not anchor_ok[kc]:
                        run_idx.append(kc)
                        visited[kc] = True
                        kc = (kc + 1) % n_lip
                    kl1 = (ks - 1) % n_lip
                    kl2 = (ks - 2) % n_lip
                    kr1 = kc % n_lip
                    kr2 = (kc + 1) % n_lip
                    p_l1, p_r1 = pts3d[kl1], pts3d[kr1]
                    if len(run_idx) == 1:
                        ki = run_idx[0]
                        est = 0.5 * (p_l1 + p_r1)
                        if _OUTER_VERMILION_MP_INDICES[ki] == 0:
                            est[2] -= 0.0015
                        pts3d[ki] = est
                        repaired_mp_ids.append(int(_OUTER_VERMILION_MP_INDICES[ki]))
                    else:
                        # Cubic Hermite span across short missing arch, bounded vertically below subnasale
                        t0 = (p_l1 - pts3d[kl2]) if anchor_ok[kl2] else (p_r1 - p_l1) / (len(run_idx) + 1)
                        t1 = (pts3d[kr2] - p_r1) if anchor_ok[kr2] else (p_r1 - p_l1) / (len(run_idx) + 1)
                        span_n = len(run_idx) + 1
                        t0_s = t0 * float(span_n) * 0.72
                        t1_s = t1 * float(span_n) * 0.72
                        z_hi_cap = max(float(p_l1[2]), float(p_r1[2])) + 0.0020
                        z_lo_cap = min(float(p_l1[2]), float(p_r1[2])) - 0.0020
                        for ri, ki in enumerate(run_idx, start=1):
                            u = float(ri) / float(span_n)
                            h00 = 2.0 * u**3 - 3.0 * u**2 + 1.0
                            h10 = u**3 - 2.0 * u**2 + u
                            h01 = -2.0 * u**3 + 3.0 * u**2
                            h11 = u**3 - u**2
                            est = h00 * p_l1 + h10 * t0_s + h01 * p_r1 + h11 * t1_s
                            est[2] = float(np.clip(est[2], z_lo_cap, z_hi_cap))
                            if _OUTER_VERMILION_MP_INDICES[ki] == 0:
                                est[2] = min(est[2], z_hi_cap - 0.0016)
                            pts3d[ki] = est
                            repaired_mp_ids.append(int(_OUTER_VERMILION_MP_INDICES[ki]))

            xs, ys, zs = pts3d[:, 0], pts3d[:, 1], pts3d[:, 2]
            margin_m = 0.012
            step_m = 0.00025  # 0.25 mm/px frontal mouth SDF grid
            x0, x1 = float(xs.min()) - margin_m, float(xs.max()) + margin_m
            z0, z1 = float(zs.min()) - margin_m, float(zs.max()) + margin_m
            gw = max(64, math.ceil((x1 - x0) / step_m) + 1)
            gh = max(64, math.ceil((z1 - z0) / step_m) + 1)

            poly_px = np.column_stack([(xs - x0) / step_m, (zs - z0) / step_m])
            poly_i32 = np.rint(poly_px).astype(np.int32).reshape(-1, 1, 2)
            poly_u8 = np.zeros((gh, gw), dtype=np.uint8)
            cv2.fillPoly(poly_u8, [poly_i32], 255)

            d_out_mm = cv2.distanceTransform((poly_u8 == 0).astype(np.uint8), cv2.DIST_L2, 5) * (step_m * 1000.0)
            d_in_mm = cv2.distanceTransform((poly_u8 > 0).astype(np.uint8), cv2.DIST_L2, 5) * (step_m * 1000.0)
            sdf_mm_grid = (d_out_mm - d_in_mm).astype(np.float32)

            map_x = ((uv_pos[..., 0].astype(np.float32) - x0) / step_m).astype(np.float32)
            map_z = ((uv_pos[..., 2].astype(np.float32) - z0) / step_m).astype(np.float32)
            sdf_uv = cv2.remap(
                sdf_mm_grid,
                map_x,
                map_z,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=25.0,
            )
            # C2 vermilion-roll transition: 1.0 at <= -1.6 mm inside vermilion, 0.0 at >= +0.8 mm cutaneous skin
            w_poly = _quintic_smoothstep_f32(0.8, -1.6, sdf_uv)
            max_lip_y = float(ys.max())
            ant_y = _quintic_smoothstep_f32(max_lip_y + 0.012, max_lip_y + 0.003, uv_pos[..., 1].astype(np.float32))
            w_verm = (w_poly * ant_y * valid_head.astype(np.float32)).astype(np.float32)

            # Respect explicit Vitruvian interior oral-slit zero cutout when raw_lip overlaps vermilion cleanly
            core_sel = w_verm > 0.5
            if np.any(core_sel) and float((raw_lip[core_sel] > 0.10).mean()) > 0.25:
                slit_gate = cv2.GaussianBlur(
                    np.clip(raw_lip * 4.0, 0.0, 1.0).astype(np.float32), (0, 0), sigmaX=max(1.5, w / 512.0)
                )
                w_verm *= slit_gate

            method_name = (
                "mediapipe_3d_outer_vermilion_sdf"
                if not repaired_mp_ids
                else "mediapipe_3d_outer_vermilion_sdf_repaired"
            )
            diag: dict[str, Any] = {
                "method": method_name,
                "outer_lip_mp_indices": list(_OUTER_VERMILION_MP_INDICES),
                "valid_anchor_count": n_valid,
                "rejected_anchors": rejected_anchors,
                "repaired_mp_indices": repaired_mp_ids,
                "outer_vermilion_xyz_min_m": [round(float(xs.min()), 5), round(float(ys.min()), 5), round(float(zs.min()), 5)],
                "outer_vermilion_xyz_max_m": [round(float(xs.max()), 5), round(float(ys.max()), 5), round(float(zs.max()), 5)],
                "sdf_feather_mm": [-1.6, 0.8],
                "raw_lip_uv_px": int((raw_lip > 0.10).sum()),
                "vermilion_uv_px": int((w_verm > 0.10).sum()),
            }
            if em is not None:
                diag["outer_vermilion_dz_ipd"] = [
                    round(float((zs.min() - em[2]) / ipd), 4),
                    round(float((zs.max() - em[2]) / ipd), 4),
                ]
                diag["outer_vermilion_dx_max_ipd"] = round(float(np.abs(xs - em[0]).max() / ipd), 4)
                diag["outer_vermilion_dy_ipd"] = [
                    round(float((ys.min() - em[1]) / ipd), 4),
                    round(float((ys.max() - em[1]) / ipd), 4),
                ]
                dz_uv = (uv_pos[..., 2].astype(np.float32) - float(em[2])) / float(ipd)
                dx_uv = np.abs(uv_pos[..., 0].astype(np.float32) - float(em[0])) / float(ipd)
                z_top_ipd = float((zs.max() - em[2]) / ipd)
                philtrum_band = valid_head & (dx_uv < 0.55) & (dz_uv > z_top_ipd + 0.03) & (dz_uv < -0.58) & (ant_y > 0.5)
                diag["cutaneous_philtrum_leak_before_px"] = int((philtrum_band & (raw_lip > 0.10)).sum())
                diag["cutaneous_philtrum_leak_after_px"] = int((philtrum_band & (w_verm > 0.10)).sum())
            return np.clip(w_verm, 0.0, 1.0).astype(np.float32), diag

    # 2. Data-driven 3D fallback when landmarks are absent or severely corrupted (zero hardcoded lip height)
    if em is not None and np.any(valid_head):
        dx = np.abs(uv_pos[..., 0].astype(np.float32) - float(em[0])) / float(ipd)
        dy = (uv_pos[..., 1].astype(np.float32) - float(em[1])) / float(ipd)
        dz = (uv_pos[..., 2].astype(np.float32) - float(em[2])) / float(ipd)
        lip_m = (raw_lip > 0.08) & valid_head

        # 2a. Check Vitruvian explicit oral-slit interior hole in raw_lip first
        hole_lip_z: float | None = None
        hole_lip_hw: float | None = None
        if np.any(lip_m):
            ms = min(512, w)
            lz_s = cv2.resize(lip_m.astype(np.uint8), (ms, ms), interpolation=cv2.INTER_NEAREST) > 0
            n_cc, lbl_cc, st_cc, _ = cv2.connectedComponentsWithStats((~lz_s).astype(np.uint8))
            best_hole, best_area = -1, 0
            for ci in range(1, n_cc):
                x0_c, y0_c, cw_c, ch_c, area_c = [int(st_cc[ci, k]) for k in range(5)]
                if (
                    x0_c > 0
                    and y0_c > 0
                    and (x0_c + cw_c) < ms
                    and (y0_c + ch_c) < ms
                    and area_c >= 10
                    and cw_c >= ch_c
                    and area_c > best_area
                ):
                    best_area = area_c
                    best_hole = ci
            if best_hole > 0:
                hole_s = (lbl_cc == best_hole).astype(np.uint8)
                rim_s = (cv2.dilate(hole_s, np.ones((7, 7), np.uint8)) > 0) & lz_s
                rim_full = cv2.resize(rim_s.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                valid_rim = rim_full & valid_head & (np.abs(dz) < 2.2)
                if int(valid_rim.sum()) >= 16:
                    hole_lip_z = float(np.median(dz[valid_rim]))
                    hole_lip_hw = max(float(np.percentile(dx[valid_rim], 98)) + 0.06, 0.38)

        # 2b. Direct 3D mesh oral-fissure differential-geometry detection (works on both Vitruvian & MPFB2 even without raw_lip)
        fissure = (
            _detect_3d_mesh_oral_fissure(verts, faces, em, ipd)
            if (verts is not None and faces is not None)
            else None
        )

        if hole_lip_z is not None and hole_lip_hw is not None:
            lip_z = hole_lip_z
            lip_hw = hole_lip_hw
            v_rad_up = float(np.clip((fissure["dz_top"] - lip_z), 0.080, 0.145)) if fissure is not None else 0.085
            v_rad_dn = float(np.clip((lip_z - fissure["dz_bot"]), 0.115, 0.185)) if fissure is not None else 0.145
            fb_method = "geometric_oral_slit_fallback"
        elif fissure is not None:
            lip_z = float(fissure["dz_stomion"])
            lip_hw = float(fissure["lip_hw"])
            v_rad_up = max(float(fissure["dz_top"] - lip_z), 0.085)
            v_rad_dn = max(float(lip_z - fissure["dz_bot"]), 0.115)
            fb_method = "mesh_3d_oral_fissure_fallback"
        elif np.any(lip_m):
            z_top_raw = float(np.percentile(dz[lip_m], 98))
            z_bot_raw = float(np.percentile(dz[lip_m], 2))
            z_span = z_top_raw - z_bot_raw
            if z_top_raw < -0.55 and z_span < 0.55:
                lip_z = 0.5 * (z_top_raw + z_bot_raw)
                lip_hw = max(float(np.percentile(dx[lip_m], 98)) + 0.02, 0.34)
                v_rad_up = max(0.54 * z_span, 0.085)
                v_rad_dn = max(0.54 * z_span, 0.110)
                fb_method = "zone_3d_bounds_fallback"
            else:
                return np.zeros((h, w), dtype=np.float32), {
                    "method": "unanchored_fail_closed",
                    "rejected_anchors": rejected_anchors,
                    "raw_lip_uv_px": int((raw_lip > 0.10).sum()),
                    "vermilion_uv_px": 0,
                }
        else:
            return np.zeros((h, w), dtype=np.float32), {
                "method": "unanchored_fail_closed",
                "rejected_anchors": rejected_anchors,
                "raw_lip_uv_px": int((raw_lip > 0.10).sum()),
                "vermilion_uv_px": 0,
            }

        dz_rel = dz - lip_z
        v_rad = np.where(dz_rel >= 0.0, v_rad_up, v_rad_dn).astype(np.float32)
        ell_r = np.hypot(dx / max(lip_hw, 0.34), dz_rel / np.maximum(v_rad, 0.02))
        ant_y = _quintic_smoothstep_f32(0.15, -0.15, dy)
        w_verm = (_quintic_smoothstep_f32(1.06, 0.80, ell_r) * ant_y * valid_head.astype(np.float32)).astype(np.float32)
        if np.any(raw_lip > 0.10):
            w_verm *= cv2.GaussianBlur(
                np.clip(raw_lip * 4.0, 0.0, 1.0).astype(np.float32), (0, 0), sigmaX=max(1.5, w / 512.0)
            )
        return np.clip(w_verm, 0.0, 1.0).astype(np.float32), {
            "method": fb_method,
            "rejected_anchors": rejected_anchors,
            "lip_z_ipd": round(lip_z, 4),
            "lip_hw_ipd": round(lip_hw, 4),
            "v_rad_up_ipd": round(v_rad_up, 4),
            "v_rad_dn_ipd": round(v_rad_dn, 4),
            "raw_lip_uv_px": int((raw_lip > 0.10).sum()),
            "vermilion_uv_px": int((w_verm > 0.10).sum()),
        }

    return np.zeros((h, w), dtype=np.float32), {
        "method": "unanchored_fail_closed",
        "rejected_anchors": rejected_anchors,
        "raw_lip_uv_px": int((raw_lip > 0.10).sum()),
        "vermilion_uv_px": 0,
    }


def suppress_cutaneous_mouth_coat_in_zone_rgba(
    skin_zone_rgba: np.ndarray,
    uv_pos: np.ndarray,
    uv_valid: np.ndarray,
    uv_hw: np.ndarray,
    w_vermilion: np.ndarray,
    eye_sockets: dict[str, Any] | None,
) -> np.ndarray:
    """Prevent generic 2D `SKIN_ZONES['mouth']` ellipse from lowering `skin_zone_rgba[..., 0]` (< 0.48 -> glossy
    Cycles clearcoat in `apply_skin_pbr.py`) across cutaneous upper-lip/philtrum/mustache skin outside `w_vermilion`."""
    out = skin_zone_rgba.astype(np.float32).copy()
    if not eye_sockets or "left" not in eye_sockets or "right" not in eye_sockets:
        return out
    cl = np.asarray(eye_sockets["left"]["center"], dtype=np.float32)
    cr = np.asarray(eye_sockets["right"]["center"], dtype=np.float32)
    em = 0.5 * (cl + cr)
    ipd = max(float(np.linalg.norm(cl - cr)), 0.045)

    dx = np.abs(uv_pos[..., 0].astype(np.float32) - float(em[0])) / ipd
    dy = (uv_pos[..., 1].astype(np.float32) - float(em[1])) / ipd
    dz = (uv_pos[..., 2].astype(np.float32) - float(em[2])) / ipd
    oral_surround = uv_valid & (uv_hw > 0.35) & (dx < 0.65) & (dz > -1.38) & (dz < -0.40) & (dy < 0.15)
    cutaneous_w = oral_surround.astype(np.float32) * (1.0 - np.clip(w_vermilion.astype(np.float32), 0.0, 1.0))
    # `R = rough_mult * 0.5`: floor cutaneous non-vermilion oral surround to >= 0.50 (Coat Weight == 0.0)
    out[..., 0] = np.maximum(out[..., 0], 0.50 * cutaneous_w)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def smooth_periorbital_albedo_c2(
    albedo_rgb: np.ndarray,
    uv_pos: np.ndarray,
    uv_valid: np.ndarray,
    eye_sockets: dict[str, Any],
    *,
    mm_per_texel: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """A08.6 Module C: Restrict C2 clean-skin envelope strictly to inner palpebral lash-stamp rim,
    preserving upper-eyelid chromatic eyeshadow and malar cheek freckles untouched."""
    h, w = albedo_rgb.shape[:2]
    if "left" not in eye_sockets or "right" not in eye_sockets:
        return albedo_rgb.copy(), {"applied": False, "reason": "missing_eye_sockets"}
    cl = np.asarray(eye_sockets["left"]["center"], dtype=np.float32)
    cr = np.asarray(eye_sockets["right"]["center"], dtype=np.float32)
    ipd = max(float(np.linalg.norm(cl - cr)), 0.056)

    r_orb = np.full((h, w), 10.0, dtype=np.float32)
    ez_near = np.zeros((h, w), dtype=np.float32)
    deep_sock = np.zeros((h, w), dtype=bool)
    for c_eye in (cl, cr):
        ex = (uv_pos[..., 0] - float(c_eye[0])) / ipd
        ey = (uv_pos[..., 1] - float(c_eye[1])) / ipd
        ez = (uv_pos[..., 2] - float(c_eye[2])) / ipd
        re = np.hypot(ex / 0.38, (ez - 0.01) / 0.24)
        re = np.where(uv_valid & (ey <= 0.25), re, 10.0)
        closer = re < r_orb
        r_orb = np.where(closer, re, r_orb)
        ez_near = np.where(closer, ez, ez_near)
        deep_sock |= uv_valid & (re <= 1.05) & (ey > 0.14)

    # Strictly confined to inner palpebral lash-stamp margin (`r_orb <= 0.90`); never reaches malar cheeks
    lid_apron = (1.0 - _quintic_smoothstep_f32(0.42, 0.90, r_orb)) * uv_valid.astype(np.float32)
    inner_mrg = (1.0 - _quintic_smoothstep_f32(0.38, 0.78, r_orb)) * uv_valid.astype(np.float32)

    in_periorb = uv_valid & (r_orb <= 1.55) & (~deep_sock)
    if int(in_periorb.sum()) < 64:
        return albedo_rgb.copy(), {"applied": False, "reason": "insufficient_periorbital_uv"}

    sig_env = float(np.clip(11.0 / max(mm_per_texel, 0.06), 14.0, 96.0))
    lum = (0.2126 * albedo_rgb[..., 0] + 0.7152 * albedo_rgb[..., 1] + 0.0722 * albedo_rgb[..., 2]).astype(np.float32)
    p42 = float(np.percentile(lum[in_periorb], 42))
    clean_donor = (uv_valid & (~deep_sock) & (r_orb <= 2.35) & (lum >= p42 * 0.94)).astype(np.float32)
    if not np.any(clean_donor > 0.5):
        return albedo_rgb.copy(), {"applied": False, "reason": "no_clean_donor"}

    den = cv2.GaussianBlur(clean_donor, (0, 0), sigmaX=sig_env)
    num = np.stack(
        [cv2.GaussianBlur(albedo_rgb[..., c] * clean_donor, (0, 0), sigmaX=sig_env) for c in range(3)],
        axis=-1,
    )
    med_rgb = np.median(albedo_rgb[clean_donor > 0.5], axis=0).astype(np.float32)
    spatial_env = np.where(den[..., None] > 1e-3, num / np.maximum(den[..., None], 1e-3), med_rgb[None, None, :])

    sig_lp = float(np.clip(2.4 / max(mm_per_texel, 0.06), 6.0, 24.0))
    lp_cur = cv2.GaussianBlur(albedo_rgb, (0, 0), sigmaX=sig_lp)
    hf_cur = albedo_rgb - lp_cur
    lp_lum = 0.2126 * lp_cur[..., 0] + 0.7152 * lp_cur[..., 1] + 0.0722 * lp_cur[..., 2]
    env_lum = 0.2126 * spatial_env[..., 0] + 0.7152 * spatial_env[..., 1] + 0.0722 * spatial_env[..., 2]

    # Protect intentional chromatic upper-eyelid pigment (eyeshadow) from being lifted as lash shadow
    lab_lp = _rgb_to_oklab(lp_cur)
    lab_env = _rgb_to_oklab(spatial_env)
    c_lp = np.hypot(lab_lp[..., 1], lab_lp[..., 2])
    c_env = np.hypot(lab_env[..., 1], lab_env[..., 2])
    eyeshadow_veto = (
        (ez_near > 0.02) & (c_lp > c_env + 0.007) & (lp_lum > 0.18)
    ).astype(np.float32)
    eyeshadow_keep = 1.0 - cv2.GaussianBlur(eyeshadow_veto, (0, 0), sigmaX=max(3.0, 0.8 / max(mm_per_texel, 0.06)))

    deficit = np.clip(env_lum * 0.94 - lp_lum, 0.0, 1.0)
    lift_w = _quintic_smoothstep_f32(0.020, 0.15, deficit) * lid_apron * eyeshadow_keep
    hf_lum = 0.2126 * hf_cur[..., 0] + 0.7152 * hf_cur[..., 1] + 0.0722 * hf_cur[..., 2]
    neg_spike = _quintic_smoothstep_f32(-0.012, -0.048, hf_lum) * inner_mrg
    lifted_lp = lp_cur * (1.0 - 0.80 * lift_w[..., None]) + (spatial_env * 0.95) * (0.80 * lift_w[..., None])
    out_rgb = np.clip(lifted_lp + hf_cur * (1.0 - 0.85 * neg_spike[..., None]), 0.0, 1.0).astype(np.float32)
    out_rgb = np.where(uv_valid[..., None], out_rgb, albedo_rgb).astype(np.float32)
    return out_rgb, {
        "applied": True,
        "sigma_env_px": round(sig_env, 2),
        "repaired_periorb_px": int((lift_w > 0.15).sum()),
        "eyeshadow_protected_px": int((eyeshadow_veto > 0.5).sum()),
    }


def extract_and_preserve_isotropic_melanin_spots(
    obs_albedo_rgb: np.ndarray,
    post_albedo_rgb: np.ndarray,
    uv_pos: np.ndarray,
    uv_hw: np.ndarray,
    uv_valid: np.ndarray,
    covered: np.ndarray,
    *,
    eye_sockets: dict[str, Any] | None,
    mm_per_texel: float,
    exclude_mask: np.ndarray | None = None,
    strength: float = 0.85,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Preserve true-positive compact isotropic melanin/freckle micro-spots (0.45..3.0 mm) across
    bilateral symmetry finishing while rejecting linear hair/lash/brow/beard strokes and AI-upscaler filigree.
    """
    h, w = post_albedo_rgb.shape[:2]
    pitch = max(float(mm_per_texel), 0.05)
    valid_skin = uv_valid & covered & (uv_hw > 0.42)
    if exclude_mask is not None and exclude_mask.shape[:2] == (h, w):
        valid_skin = valid_skin & (~(exclude_mask > 0.5))

    # Exclude inner palpebral lash rim from freckle re-injection
    if eye_sockets and "left" in eye_sockets and "right" in eye_sockets:
        cl = np.asarray(eye_sockets["left"]["center"], dtype=np.float32)
        cr = np.asarray(eye_sockets["right"]["center"], dtype=np.float32)
        ipd = max(float(np.linalg.norm(cl - cr)), 0.045)
        for c_eye in (cl, cr):
            ex = (uv_pos[..., 0] - float(c_eye[0])) / ipd
            ey = (uv_pos[..., 1] - float(c_eye[1])) / ipd
            ez = (uv_pos[..., 2] - float(c_eye[2])) / ipd
            re = np.hypot(ex / 0.38, (ez - 0.01) / 0.24)
            valid_skin &= ~((re <= 0.96) & (ey <= 0.25))

    if int(valid_skin.sum()) < 256:
        return post_albedo_rgb.astype(np.float32), {"applied": False, "true_positive_spot_px": 0}

    obs_lab = _rgb_to_oklab(obs_albedo_rgb)
    post_lab = _rgb_to_oklab(post_albedo_rgb)

    s_lo = max(0.7, 0.25 / pitch)
    s_hi = max(3.5, 2.2 / pitch)
    s_ten = max(2.2, 1.2 / pitch)

    obs_l_lo = cv2.GaussianBlur(obs_lab[..., 0], (0, 0), sigmaX=s_lo)
    obs_l_hi = cv2.GaussianBlur(obs_lab[..., 0], (0, 0), sigmaX=s_hi)
    obs_a_lo = cv2.GaussianBlur(obs_lab[..., 1], (0, 0), sigmaX=s_lo)
    obs_a_hi = cv2.GaussianBlur(obs_lab[..., 1], (0, 0), sigmaX=s_hi)
    obs_b_lo = cv2.GaussianBlur(obs_lab[..., 2], (0, 0), sigmaX=s_lo)
    obs_b_hi = cv2.GaussianBlur(obs_lab[..., 2], (0, 0), sigmaX=s_hi)

    dL_obs = obs_l_lo - obs_l_hi
    da_obs = obs_a_lo - obs_a_hi
    db_obs = obs_b_lo - obs_b_hi

    post_l_hi = cv2.GaussianBlur(post_lab[..., 0], (0, 0), sigmaX=s_hi)
    post_a_hi = cv2.GaussianBlur(post_lab[..., 1], (0, 0), sigmaX=s_hi)
    post_b_hi = cv2.GaussianBlur(post_lab[..., 2], (0, 0), sigmaX=s_hi)
    dL_post = cv2.GaussianBlur(post_lab[..., 0], (0, 0), sigmaX=s_lo) - post_l_hi
    da_post = cv2.GaussianBlur(post_lab[..., 1], (0, 0), sigmaX=s_lo) - post_a_hi
    db_post = cv2.GaussianBlur(post_lab[..., 2], (0, 0), sigmaX=s_lo) - post_b_hi

    # Structure-tensor coherence rejects linear hair, lash, brow, beard whisker, and crease strokes
    gx = cv2.Sobel(dL_obs, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dL_obs, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=s_ten)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=s_ten)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=s_ten)
    coh = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-8)
    iso_gate = 1.0 - _quintic_smoothstep_f32(0.32, 0.56, coh)

    # Oscillatory AI-upscaler filigree veto: equal positive/negative fine ripples are artifacts, not freckles
    s_fil = max(4.0, 2.0 / pitch)
    pos_e = cv2.GaussianBlur(np.maximum(dL_obs, 0.0), (0, 0), sigmaX=s_fil)
    neg_e = cv2.GaussianBlur(np.maximum(-dL_obs, 0.0), (0, 0), sigmaX=s_fil)
    pos_to_neg = pos_e / np.maximum(neg_e, 1e-4)
    filigree_veto = 1.0 - _quintic_smoothstep_f32(0.60, 1.15, pos_to_neg)

    # Warm melanocytic pigment signature: darker (-dL) + warmer red-brown (+da) + bounded non-black luma
    dark_w = _quintic_smoothstep_f32(0.007, 0.022, -dL_obs)
    warm_w = _quintic_smoothstep_f32(0.0018, 0.0075, da_obs)
    non_black = _quintic_smoothstep_f32(0.18, 0.34, obs_l_lo)
    valid_soft = cv2.GaussianBlur(valid_skin.astype(np.float32), (0, 0), sigmaX=max(1.5, 0.6 / pitch))

    w_spot = (dark_w * warm_w * non_black * iso_gate * filigree_veto * valid_soft).astype(np.float32)

    # Restore only the missing fraction of observed spot contrast (never amplify beyond original photo)
    add_L = np.minimum(0.0, dL_obs - dL_post) * float(strength) * w_spot
    add_a = np.maximum(0.0, da_obs - da_post) * float(strength) * w_spot
    add_b = np.where(db_obs >= 0.0, np.maximum(0.0, db_obs - db_post), np.minimum(0.0, db_obs - db_post)) * float(strength) * w_spot

    out_lab = post_lab.copy()
    out_lab[..., 0] = np.clip(out_lab[..., 0] + add_L, 0.05, 0.99)
    out_lab[..., 1] = out_lab[..., 1] + add_a
    out_lab[..., 2] = out_lab[..., 2] + add_b
    out_rgb = _oklab_to_rgb(out_lab)
    out_rgb = np.where(uv_valid[..., None], out_rgb, post_albedo_rgb).astype(np.float32)

    raw_cand = valid_skin & (dark_w > 0.25) & (warm_w > 0.25)
    tp_sel = valid_skin & (w_spot > 0.20)
    rejected_linear = int((raw_cand & (iso_gate <= 0.35)).sum())
    rejected_filigree = int((raw_cand & (iso_gate > 0.35) & (filigree_veto <= 0.35)).sum())
    return out_rgb, {
        "applied": True,
        "true_positive_spot_px": int(tp_sel.sum()),
        "rejected_linear_stroke_px": rejected_linear,
        "rejected_filigree_px": rejected_filigree,
        "mean_restored_delta_L": round(float(add_L[tp_sel].mean()), 5) if np.any(tp_sel) else 0.0,
        "mean_restored_delta_a": round(float(add_a[tp_sel].mean()), 5) if np.any(tp_sel) else 0.0,
    }


def _commercial_delight_portrait(
    photo_srgb: np.ndarray,
    skin_mask: np.ndarray | None,
    *,
    strength: float = 0.72,
    specular_suppress: float = 0.65,
) -> np.ndarray:
    """R02 commercial-safe (zero-Marigold) intrinsic delighter: suppresses specular glare first,
    anchors broad illumination normalization on diffuse matte skin (p42), dampens over-lifting inside
    self-occluded anatomical cavities, and preserves OKLab chromaticity, freckles, and identity hue."""
    photo_lin = srgb_to_linear(photo_srgb.astype(np.float32))
    h, w = photo_lin.shape[:2]

    # 1. Suppress narrow desaturated specular glare spikes FIRST so highlights never inflate diffuse median
    if specular_suppress > 1e-4:
        p_lum0 = 0.2126 * photo_lin[..., 0] + 0.7152 * photo_lin[..., 1] + 0.0722 * photo_lin[..., 2]
        local_bg = cv2.GaussianBlur(p_lum0, (0, 0), sigmaX=max(10.0, float(max(h, w)) * 0.014))
        cmax = photo_lin.max(axis=-1)
        cmin = photo_lin.min(axis=-1)
        sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
        spec_excess = np.clip(p_lum0 - local_bg - 0.032, 0.0, 0.6) * np.clip(1.25 - sat * 1.1, 0.25, 1.0)
        atten = 1.0 - float(specular_suppress) * np.clip(spec_excess / np.maximum(p_lum0, 0.05), 0.0, 0.55)
        photo_lin = photo_lin * atten[..., None]

    lum = 0.2126 * photo_lin[..., 0] + 0.7152 * photo_lin[..., 1] + 0.0722 * photo_lin[..., 2]
    sig_broad = max(18.0, float(max(h, w)) * 0.072)
    if skin_mask is not None and (skin_mask > 127).sum() > 250:
        sm_f = (skin_mask > 127).astype(np.float32)
        den = np.maximum(cv2.GaussianBlur(sm_f, (0, 0), sigmaX=sig_broad), 1e-4)
        illum = cv2.GaussianBlur(lum * sm_f, (0, 0), sigmaX=sig_broad) / den
        # Anchor on diffuse matte mid-tone (p42) rather than highlight-skewed upper skin
        med_lum = float(np.percentile(lum[skin_mask > 127], 42))
    else:
        illum = cv2.GaussianBlur(lum, (0, 0), sigmaX=sig_broad)
        med_lum = float(np.percentile(lum, 42))

    # Dampen shadow-lift inside deep self-occluded anatomical cavities (nostrils, alar sill)
    cavity_damp = _quintic_smoothstep_f32(0.20, 0.56, (lum / max(med_lum, 0.04)).astype(np.float32))
    shading_norm = np.clip(illum / max(med_lum, 0.04), 0.62, 1.55)
    eff_strength = float(strength) * np.where(shading_norm < 1.0, cavity_damp, 1.0)
    l_gain = 1.0 / (1.0 + eff_strength * (shading_norm - 1.0))

    # Apply diffuse leveling in OKLab so cool/warm skin chromaticity never bleaches out under shading lift
    srgb_despec = np.clip(linear_to_srgb(photo_lin), 0.0, 1.0).astype(np.float32)
    lab = _rgb_to_oklab(srgb_despec)
    l_scale = np.power(np.clip(l_gain, 0.65, 1.45), 1.0 / 3.0).astype(np.float32)
    lab[..., 0] = np.clip(lab[..., 0] * l_scale, 0.02, 0.99)
    # Preserve intrinsic chromaticity without inflating highlight chroma or bleaching lifted shadows
    c_scale = np.clip(0.88 + 0.12 * l_scale, 0.90, 1.08).astype(np.float32)
    lab[..., 1] *= c_scale
    lab[..., 2] *= c_scale
    return _oklab_to_rgb(lab)


def _pack_vitruvian_cc0_4tile_map(
    tex_png_dir: Path,
    stem_prefix: str,
    tex_size: int,
    *,
    default_val: float = 0.5,
) -> np.ndarray | None:
    """Repack Vitruvian CC0 UDIM tiles (1001..1004) into moppet's exact non-overlapping 4-tile UV sheet."""
    p0 = tex_png_dir / f"{stem_prefix}.1001.png"
    if not p0.exists():
        return None
    # Matches build_vitruvian_cc0.py UDIM_BOXES (u0, v0_bottom_up, wu, wv):
    # In top-down image rows: y0 = 1 - (v0 + wv), y1 = 1 - v0
    boxes = {
        "1001": (0.008, 0.008, 0.734, 0.734),  # Head & Neck
        "1002": (0.758, 0.008, 0.234, 0.484),  # Torso/Shoulders
        "1003": (0.758, 0.508, 0.234, 0.484),  # Arms/Hands
        "1004": (0.008, 0.758, 0.734, 0.234),  # Legs/Feet
    }
    canvas = np.full((tex_size, tex_size), float(default_val), dtype=np.float32)
    loaded_any = False
    for udim, (x0f, y0f, wf, hf) in boxes.items():
        fp = tex_png_dir / f"{stem_prefix}.{udim}.png"
        if not fp.exists():
            continue
        im = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        arr = im.astype(np.float32) / 255.0
        x0 = round(x0f * tex_size)
        y0 = round(y0f * tex_size)
        tw = max(1, round(wf * tex_size))
        th = max(1, round(hf * tex_size))
        canvas[y0 : min(tex_size, y0 + th), x0 : min(tex_size, x0 + tw)] = cv2.resize(
            arr, (min(tex_size, x0 + tw) - x0, min(tex_size, y0 + th) - y0), interpolation=cv2.INTER_LINEAR
        )
        loaded_any = True
    return canvas if loaded_any else None


def _pack_vitruvian_cc0_4tile_rgb(
    tex_png_dir: Path,
    stem_prefix: str,
    tex_size: int,
) -> np.ndarray | None:
    """Repack Vitruvian CC0 4-tile RGB skin albedo (1001..1004) into moppet's exact 4-tile UV sheet."""
    p0 = tex_png_dir / f"{stem_prefix}.1001.png"
    if not p0.exists():
        return None
    boxes = {
        "1001": (0.008, 0.008, 0.734, 0.734),
        "1002": (0.758, 0.008, 0.234, 0.484),
        "1003": (0.758, 0.508, 0.234, 0.484),
        "1004": (0.008, 0.758, 0.734, 0.234),
    }
    canvas = np.full((tex_size, tex_size, 3), 0.55, dtype=np.float32)
    loaded_any = False
    for udim, (x0f, y0f, wf, hf) in boxes.items():
        fp = tex_png_dir / f"{stem_prefix}.{udim}.png"
        if not fp.exists():
            continue
        im = Image.open(fp).convert("RGB")
        arr = np.asarray(im, dtype=np.float32) / 255.0
        x0 = round(x0f * tex_size)
        y0 = round(y0f * tex_size)
        tw = max(1, round(wf * tex_size))
        th = max(1, round(hf * tex_size))
        patch = cv2.resize(arr, (min(tex_size, x0 + tw) - x0, min(tex_size, y0 + th) - y0), interpolation=cv2.INTER_AREA)
        # Gently lift deep baked underarm/crevice shadows on body tiles 1002..1004 so shoulders & clavicles stay clean!
        if udim != "1001":
            p_lum = 0.2126 * patch[..., 0] + 0.7152 * patch[..., 1] + 0.0722 * patch[..., 2]
            p_med = np.median(patch.reshape(-1, 3), axis=0).astype(np.float32)
            med_l = float(0.2126 * p_med[0] + 0.7152 * p_med[1] + 0.0722 * p_med[2])
            dark_m = np.clip((med_l * 0.84 - p_lum) / max(med_l * 0.30, 0.06), 0.0, 1.0)[..., None]
            patch = patch * (1.0 - 0.80 * dark_m) + p_med[None, None, :] * (0.80 * dark_m)
        canvas[y0 : min(tex_size, y0 + th), x0 : min(tex_size, x0 + tw)] = patch
        loaded_any = True
    return canvas if loaded_any else None


def ratio_delight_image(
    photo_srgb: np.ndarray,
    iid_albedo_srgb: np.ndarray | None,
    skin_mask: np.ndarray | None,
    *,
    strength: float = 0.85,
    blur_sigma_px: float = 28.0,
    specular_suppress: float = 0.5,
) -> np.ndarray:
    """De-light a reference photo: uses commercial-safe retinex/bilateral delighting when Marigold IID is absent."""
    photo_lin = srgb_to_linear(photo_srgb.astype(np.float32))
    if iid_albedo_srgb is None or strength <= 1e-4:
        return _commercial_delight_portrait(
            photo_srgb,
            skin_mask,
            strength=min(float(strength), 0.72),
            specular_suppress=max(float(specular_suppress), 0.60),
        )

    alb_lin = srgb_to_linear(iid_albedo_srgb.astype(np.float32))
    # Per-pixel shading ratio (luminance-based so chroma is never shifted)
    p_lum = 0.2126 * photo_lin[..., 0] + 0.7152 * photo_lin[..., 1] + 0.0722 * photo_lin[..., 2]
    a_lum = 0.2126 * alb_lin[..., 0] + 0.7152 * alb_lin[..., 1] + 0.0722 * alb_lin[..., 2]
    raw_shading = np.clip(p_lum / np.maximum(a_lum, 0.04), 0.25, 3.0)

    # Smooth shading to low frequency so freckles & makeup edges stay crisp
    shading_lf = cv2.GaussianBlur(raw_shading.astype(np.float32), (0, 0), sigmaX=float(blur_sigma_px))

    # Normalize median shading on skin region to 1.0 so overall exposure matches reference
    if skin_mask is not None and (skin_mask > 127).sum() > 200:
        med = float(np.median(shading_lf[skin_mask > 127]))
    else:
        med = float(np.median(shading_lf))
    shading_norm = np.clip(shading_lf / max(med, 1e-4), 0.52, 1.75)

    delit_lin = photo_lin / (1.0 + strength * (shading_norm[..., None] - 1.0))

    # Gentle specular highlight suppression (top 4% luminance spikes on skin)
    if specular_suppress > 1e-4:
        d_lum = 0.2126 * delit_lin[..., 0] + 0.7152 * delit_lin[..., 1] + 0.0722 * delit_lin[..., 2]
        local_bg = cv2.GaussianBlur(d_lum, (0, 0), sigmaX=12.0)
        spec_excess = np.clip(d_lum - local_bg - 0.06, 0.0, 0.6)
        atten = 1.0 - specular_suppress * np.clip(spec_excess / np.maximum(d_lum, 0.05), 0.0, 0.45)
        delit_lin *= atten[..., None]

    return np.clip(linear_to_srgb(delit_lin), 0.0, 1.0).astype(np.float32)


def rnm_blend(base_n: np.ndarray, detail_n: np.ndarray, weight_mask: np.ndarray) -> np.ndarray:
    """Reoriented Normal Mapping (RNM) blend in tangent space [-1, 1], accelerated by `moppet_core`."""
    return rnm_blend_fast(base_n, detail_n, weight_mask)


def generate_cc0_micro_pore_normal_tile(size: int = 512) -> np.ndarray:
    """Synthesize a seamless tileable CC0 skin micro-pore tangent-space normal map in [-1, 1]."""
    rng = np.random.default_rng(1337)
    # Multi-scale band-limited Gaussian/cellular pore field (tileable via FFT)
    noise = rng.standard_normal((size, size)).astype(np.float32)
    f = np.fft.fft2(noise)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    r = np.sqrt(fx * fx + fy * fy)

    # High-frequency fine skin pore grain + micro-texture (silky real skin, never coarse orange-peel!)
    bp_pores = np.exp(-0.5 * ((r - 0.22) / 0.055) ** 2)
    bp_fine = 0.55 * np.exp(-0.5 * ((r - 0.36) / 0.075) ** 2)
    h_field = np.fft.ifft2(f * (bp_pores + bp_fine)).real.astype(np.float32)
    h_field /= max(float(np.std(h_field)), 1e-5)

    # Subtle natural micro-dimples
    h_field = np.where(h_field < -0.5, h_field * 1.15, h_field * 0.80)

    # Periodic central differences for seamless normal
    gx = 0.5 * (np.roll(h_field, -1, axis=1) - np.roll(h_field, 1, axis=1))
    gy = 0.5 * (np.roll(h_field, -1, axis=0) - np.roll(h_field, 1, axis=0))
    strength = 0.14
    nx = -gx * strength
    ny = gy * strength
    nz = np.ones_like(nx)
    n = np.stack([nx, ny, nz], axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    return n.astype(np.float32)


def rasterize_uv_geometry(
    verts: np.ndarray,
    faces: np.ndarray,
    tri_uvs: np.ndarray,
    head_weight: np.ndarray,
    tex_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize world positions, world normals, head weight, and valid mask into UV space (H, W)."""
    v_norm = compute_vertex_normals(verts.astype(np.float64), faces).astype(np.float32)
    uv_pos = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    uv_norm = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    uv_hw = np.zeros((tex_size, tex_size), dtype=np.float32)
    uv_valid = np.zeros((tex_size, tex_size), dtype=bool)

    # UV (u, v) -> image pixel (x = u*(W-1), y = (1-v)*(H-1))
    px = tri_uvs[:, :, 0] * (tex_size - 1)
    py = (1.0 - tri_uvs[:, :, 1]) * (tex_size - 1)

    min_x = np.maximum(0, np.floor(px.min(axis=1)).astype(np.int32))
    max_x = np.minimum(tex_size - 1, np.ceil(px.max(axis=1)).astype(np.int32))
    min_y = np.maximum(0, np.floor(py.min(axis=1)).astype(np.int32))
    max_y = np.minimum(tex_size - 1, np.ceil(py.max(axis=1)).astype(np.int32))

    # Only rasterize head + neck triangles (saves ~70% time while covering full head/neck UV island)
    tri_hw = head_weight[faces].max(axis=1)
    active_tris = np.nonzero((tri_hw > 0.005) & (min_x <= max_x) & (min_y <= max_y))[0]

    for fi in active_tris:
        x0, x1 = int(min_x[fi]), int(max_x[fi])
        y0, y1 = int(min_y[fi]), int(max_y[fi])
        ax, ay = float(px[fi, 0]), float(py[fi, 0])
        bx, by = float(px[fi, 1]), float(py[fi, 1])
        cx, cy = float(px[fi, 2]), float(py[fi, 2])
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-6:
            continue
        inv_a = 1.0 / area

        xs = np.arange(x0, x1 + 1, dtype=np.float32)
        ys = np.arange(y0, y1 + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) * inv_a
        w1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
        if not np.any(inside):
            continue

        i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        p_interp = (
            w0[inside, None] * verts[i0]
            + w1[inside, None] * verts[i1]
            + w2[inside, None] * verts[i2]
        )
        n_interp = (
            w0[inside, None] * v_norm[i0]
            + w1[inside, None] * v_norm[i1]
            + w2[inside, None] * v_norm[i2]
        )
        n_interp /= np.maximum(np.linalg.norm(n_interp, axis=-1, keepdims=True), 1e-6)
        hw_interp = (
            w0[inside] * head_weight[i0]
            + w1[inside] * head_weight[i1]
            + w2[inside] * head_weight[i2]
        )

        sub_v = uv_valid[y0 : y1 + 1, x0 : x1 + 1]
        sub_v[inside] = True
        uv_pos[y0 : y1 + 1, x0 : x1 + 1][inside] = p_interp
        uv_norm[y0 : y1 + 1, x0 : x1 + 1][inside] = n_interp
        uv_hw[y0 : y1 + 1, x0 : x1 + 1][inside] = hw_interp

    return uv_pos, uv_norm, uv_hw, uv_valid


def _color_match_view_lab(
    src_rgb: np.ndarray,
    ref_rgb: np.ndarray,
    src_mask: np.ndarray | None,
    ref_mask: np.ndarray | None,
) -> np.ndarray:
    """Match secondary view's skin Lab tone (mean + dampened std) to the primary front view."""
    src_u8 = np.clip(src_rgb * 255.0, 0, 255).astype(np.uint8)
    ref_u8 = np.clip(ref_rgb * 255.0, 0, 255).astype(np.uint8)
    src_lab = cv2.cvtColor(src_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    sm = (src_mask > 127) if (src_mask is not None and (src_mask > 127).sum() > 400) else np.ones(src_rgb.shape[:2], dtype=bool)
    rm = (ref_mask > 127) if (ref_mask is not None and (ref_mask > 127).sum() > 400) else np.ones(ref_rgb.shape[:2], dtype=bool)
    if sm.sum() < 100 or rm.sum() < 100:
        return src_rgb

    out_lab = src_lab.copy()
    for ch in range(3):
        s_vals = src_lab[..., ch][sm]
        r_vals = ref_lab[..., ch][rm]
        s_mu, s_sd = float(np.median(s_vals)), max(float(np.std(s_vals)), 3.0)
        r_mu, r_sd = float(np.median(r_vals)), max(float(np.std(r_vals)), 3.0)
        gain = float(np.clip(r_sd / s_sd, 0.72, 1.32))
        # Dampened std scale + full median shift preserves local contrast while eliminating view-to-view seam jumps
        eff_gain = 0.55 + 0.45 * gain
        out_lab[..., ch] = np.clip((src_lab[..., ch] - s_mu) * eff_gain + r_mu, 0.0, 255.0)
    matched = cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return matched


def project_multiview_skin_uv(
    uv_pos: np.ndarray,
    uv_norm: np.ndarray,
    uv_valid: np.ndarray,
    views: list[dict[str, Any]],
    front_lock_mask: np.ndarray,
    cavity_uv_mask: np.ndarray,
    *,
    grazing_cutoff: float = 0.35,
    visibility_eps_m: float = 0.003,
    front_lock_boost: float = 12.0,
    eyelid_lip_mask: np.ndarray | None = None,
    uv_hw: np.ndarray | None = None,
    zone_mask: np.ndarray | None = None,
    inpaint_backend: str = "auto",
    inpaint_detail_preserve: float = 0.35,
    dilate_iterations: int = 8,
    uv_island_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project de-lit multi-view skin albedo & roughness into UV space with smooth feathered transitions,
    foreground silhouette + backdrop rejection, SAM2 hair/shirt exclusion, grazing-angle smoothstep,
    front-lock exclusivity, and seamless harmonic-style fill.

    Returns (albedo_rgb_float [H,W,3], roughness_float [H,W], covered_mask [H,W]).
    """
    tex_h, tex_w = uv_pos.shape[:2]
    accum_rgb = np.zeros((tex_h, tex_w, 3), dtype=np.float32)
    accum_rgh = np.zeros((tex_h, tex_w), dtype=np.float32)
    accum_w = np.zeros((tex_h, tex_w), dtype=np.float32)

    # Smoothly feather front_lock_mask in UV space so front-to-side handoff has zero visible seam line!
    fl_sig = max(6.0, float(tex_h) / 72.0)
    front_lock_soft = cv2.GaussianBlur(np.clip(front_lock_mask.astype(np.float32), 0.0, 1.0), (0, 0), sigmaX=fl_sig)
    uv_edge_sig = max(2.5, float(tex_h) / 240.0)
    front_ref_rgb: np.ndarray | None = None
    front_ref_w: np.ndarray | None = None

    # Smooth neck-to-torso fade so projected neck pixels dissolve cleanly well above clavicles/shirt rims
    if uv_hw is not None:
        neck_taper = np.clip((uv_hw.astype(np.float32) - 0.24) / 0.28, 0.0, 1.0)
        neck_taper = neck_taper * neck_taper * (3.0 - 2.0 * neck_taper)
        lower_neck_gate = np.clip((0.54 - uv_hw.astype(np.float32)) / 0.16, 0.0, 1.0)
        lower_neck_gate = lower_neck_gate * lower_neck_gate * (3.0 - 2.0 * lower_neck_gate)
    else:
        neck_taper = np.ones((tex_h, tex_w), dtype=np.float32)
        lower_neck_gate = None

    for view in views:
        K = np.asarray(view["K"], dtype=np.float64)
        R = np.asarray(view["R"], dtype=np.float64)
        t = np.asarray(view["t"], dtype=np.float64)
        img = view["albedo"].astype(np.float32)
        rgh = view.get("roughness")
        ih, iw = img.shape[:2]

        # Transform UV world positions to OpenCV camera space
        pts_cam = (uv_pos.astype(np.float64) @ R.T) + t[None, None, :]
        z = pts_cam[..., 2]
        z_safe = np.maximum(z, 1e-5)
        proj = pts_cam @ K.T
        u = (proj[..., 0] / z_safe).astype(np.float32)
        v = (proj[..., 1] / z_safe).astype(np.float32)

        # Smooth grazing-angle ramp (kills nostril rims & silhouette bleed WITHOUT hard curved cheek cutouts!)
        cam_pos = -R.T @ t
        view_dir = cam_pos[None, None, :] - uv_pos.astype(np.float64)
        view_dir /= np.maximum(np.linalg.norm(view_dir, axis=-1, keepdims=True), 1e-8)
        ndotv = np.sum(uv_norm.astype(np.float64) * view_dir, axis=-1)

        if eyelid_lip_mask is not None:
            eff_cutoff = np.where(eyelid_lip_mask > 0.35, min(grazing_cutoff, 0.02), grazing_cutoff)
        else:
            eff_cutoff = grazing_cutoff
        in_bounds = uv_valid & (z > 1e-3) & (u >= 0.0) & (u < iw - 1.0) & (v >= 0.0) & (v < ih - 1.0)
        t_ramp = np.clip((ndotv - eff_cutoff) / 0.26, 0.0, 1.0)
        smooth_ramp = t_ramp * t_ramp * (3.0 - 2.0 * t_ramp)
        weight = np.where(in_bounds, smooth_ramp * np.power(np.clip(ndotv, 0.0, 1.0), 2.5), 0.0).astype(np.float32)

        # Anterior-face front-view dominance: keeps freckles, skin pores, brows, eyeshadow & lip contour
        # razor-sharp from Front (eliminating Front+45deg parallax blur!) while side views seamlessly fill jaw/ears!
        if view["kind"] == "front":
            t_f = np.clip((ndotv - 0.42) / 0.30, 0.0, 1.0)
            front_dom = 1.0 + 5.5 * (t_f * t_f * (3.0 - 2.0 * t_f))
            weight *= front_dom.astype(np.float32)

        # Build clean per-pixel validity mask in image space (foreground silhouette + backdrop guard + ~hair + ~shirt)
        img_valid = np.ones((ih, iw), dtype=np.float32)

        # 1. Foreground silhouette guard (CRITICAL: prevents grey studio backdrop baking onto forehead/cheeks/neck!)
        fg_mask = view.get("fg_mask")
        if fg_mask is not None and (fg_mask > 127).sum() > 200:
            if fg_mask.shape[:2] != (ih, iw):
                fg_mask = cv2.resize(fg_mask, (iw, ih), interpolation=cv2.INTER_NEAREST)
            fg_bin = cv2.erode((fg_mask > 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            img_valid *= cv2.GaussianBlur(fg_bin.astype(np.float32), (0, 0), sigmaX=2.5)

        # 2. Corner studio-backdrop color guard (catches studio grey leaking inside imperfect silhouette masks!)
        bg_rgb = view.get("bg_rgb")
        if bg_rgb is not None:
            bg_dist = np.linalg.norm(img - np.asarray(bg_rgb, dtype=np.float32)[None, None, :], axis=-1)
            # Only reject flat near-backdrop pixels when skin_mask does not assert skin
            bg_keep = np.clip((bg_dist - 0.055) / 0.055, 0.0, 1.0)
            sm_raw = view.get("skin_mask")
            if sm_raw is not None:
                # Keep interior face pixels clearly inside skin_mask or front_lock features; guard edges/forehead/neck
                skin_f = cv2.GaussianBlur((sm_raw > 127).astype(np.float32), (0, 0), sigmaX=3.0)
                bg_keep = np.maximum(bg_keep, skin_f * 0.85)
            img_valid *= bg_keep

        # 3. Hair-mask exclusion + hair-fringe chroma guard (wider on secondary views so wispy temple/ear
        #    strands and blonde/dark halo fringes never bake onto bare skull/temple skin!)
        hair_mask = view.get("hair_mask")
        if hair_mask is not None:
            is_front_v = view["kind"] == "front"
            k_h = 9 if is_front_v else 15
            hm_bin = (hair_mask > 127).astype(np.uint8)
            hm_dil = cv2.dilate(hm_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_h, k_h)))
            hm_soft = cv2.GaussianBlur(hm_dil.astype(np.float32), (0, 0), sigmaX=(6.5 if is_front_v else 6.0))
            img_valid *= np.clip(1.0 - hm_soft * 1.45, 0.0, 1.0)

            # Secondary-view hair-fringe chroma guard: inside a 38px halo around hair_mask, reject pixels
            # whose color is closer to the view's hair color than to its clean skin median (eliminates wisps
            # extending past SAM2's hair boundary on temples/above ears for any skin+hair palette!).
            sm_raw = view.get("skin_mask")
            if (not is_front_v) and sm_raw is not None and (hm_bin.sum() > 200) and ((sm_raw > 127).sum() > 200):
                halo_outer = cv2.dilate(hm_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
                halo_band = (halo_outer > 0) & (hm_dil == 0)
                if np.any(halo_band):
                    hair_med = np.median(img[hm_bin > 0], axis=0).astype(np.float32)
                    clean_skin = (sm_raw > 127) & (halo_outer == 0)
                    if np.sum(clean_skin) < 100:
                        clean_skin = (sm_raw > 127) & (hm_bin == 0)
                    if np.sum(clean_skin) >= 50:
                        skin_med = np.median(img[clean_skin], axis=0).astype(np.float32)
                        sep = float(np.linalg.norm(hair_med - skin_med))
                        if sep > 0.12:
                            d_skin = np.linalg.norm(img - skin_med[None, None, :], axis=-1)
                            d_hair = np.linalg.norm(img - hair_med[None, None, :], axis=-1)
                            # Smoothly suppress halo pixels that lean toward hair color (d_skin > 0.58 * d_hair)
                            fringe_bad = halo_band & ((d_skin > 0.72 * d_hair) | (d_skin > 0.55 * sep))
                            if np.any(fringe_bad):
                                fb_dil = cv2.dilate(
                                    fringe_bad.astype(np.uint8),
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                                )
                                fb_soft = cv2.GaussianBlur(fb_dil.astype(np.float32), (0, 0), sigmaX=3.0)
                                img_valid *= np.clip(1.0 - fb_soft * 1.35, 0.0, 1.0)

        # 4. Shirt-mask exclusion (generous margin so collar never leaks onto clavicles!)
        shirt_mask = view.get("shirt_mask")
        if shirt_mask is not None:
            sm_dil = cv2.dilate((shirt_mask > 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            sm_soft = cv2.GaussianBlur(sm_dil.astype(np.float32), (0, 0), sigmaX=4.0)
            img_valid *= np.clip(1.0 - sm_soft * 1.4, 0.0, 1.0)

        sampled_valid = cv2.remap(img_valid, u, v, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        weight *= np.clip(sampled_valid, 0.0, 1.0)

        # Tighten lower-neck / collar guards (uv_hw < 0.54): aggressively suppress anti-aliased shirt rims
        # and silhouette/background ticks at the neck-shoulder junction without eroding upper-face features.
        if lower_neck_gate is not None:
            scale_px = min(1.0, float(min(ih, iw)) / 512.0)
            k_shirt = max(5, round(31.0 * scale_px) | 1)
            k_erode = max(3, round(11.0 * scale_px) | 1)
            neck_img_guard = np.ones((ih, iw), dtype=np.float32)
            if shirt_mask is not None and (shirt_mask > 127).sum() > 20:
                sm_wide = cv2.dilate(
                    (shirt_mask > 127).astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_shirt, k_shirt)),
                )
                sm_wide_soft = cv2.GaussianBlur(sm_wide.astype(np.float32), (0, 0), sigmaX=max(2.0, 8.0 * scale_px))
                neck_img_guard *= np.clip(1.0 - sm_wide_soft * 1.5, 0.0, 1.0)
            if fg_mask is not None and (fg_mask > 127).sum() > 200:
                fg_er_tight = cv2.erode(
                    (fg_mask > 127).astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_erode, k_erode)),
                )
                neck_img_guard *= cv2.GaussianBlur(fg_er_tight.astype(np.float32), (0, 0), sigmaX=max(1.5, 4.5 * scale_px))
            skin_mask = view.get("skin_mask")
            if skin_mask is not None and (skin_mask > 127).sum() > 200:
                sk_er_tight = cv2.erode(
                    (skin_mask > 127).astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_erode, k_erode)),
                )
                neck_img_guard *= cv2.GaussianBlur(sk_er_tight.astype(np.float32), (0, 0), sigmaX=max(1.5, 4.5 * scale_px))
            sampled_neck_guard = cv2.remap(
                neck_img_guard, u, v, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )
            weight *= (1.0 - lower_neck_gate) + lower_neck_gate * np.clip(sampled_neck_guard, 0.0, 1.0)

        # On lower neck / clavicles (uv_hw < 0.62), also gate by skin_mask if available so shirt/background NEVER bleeds!
        skin_mask = view.get("skin_mask")
        if skin_mask is not None and uv_hw is not None and (skin_mask > 127).sum() > 200:
            sk_er = cv2.erode((skin_mask > 127).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            sk_soft = cv2.GaussianBlur(sk_er.astype(np.float32), (0, 0), sigmaX=3.0)
            sampled_skin = cv2.remap(sk_soft, u, v, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            neck_gate = np.clip((0.62 - uv_hw.astype(np.float32)) / 0.25, 0.0, 1.0)
            weight *= (1.0 - neck_gate) + neck_gate * sampled_skin

        # Z-buffer occlusion check (feathered smoothly in UV space so self-occlusion boundaries don't draw hard seams)
        depth_buf = view.get("depth_buf")
        if depth_buf is not None:
            dh, dw = depth_buf.shape[:2]
            u_d = u * (dw / float(iw))
            v_d = v * (dh / float(ih))
            sampled_z = cv2.remap(
                depth_buf.astype(np.float32), u_d, v_d, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1e9
            )
            z_diff = np.abs(z.astype(np.float32) - sampled_z)
            z_vis = np.clip(1.0 - (z_diff - float(visibility_eps_m) * 0.65) / max(float(visibility_eps_m) * 0.9, 1e-4), 0.0, 1.0)
            z_vis_soft = cv2.GaussianBlur(z_vis, (0, 0), sigmaX=uv_edge_sig)
            weight *= np.minimum(z_vis, z_vis_soft)

        # Soft neck-to-body fade
        weight *= neck_taper

        # Front-camera lock: eyes, brows, lips, nose bridge come exclusively from front view with smooth UV feather.
        # True 90-deg profile views paint strictly lateral/posterior head, ear & jaw (y > -0.068) so profile brow/eyeshadow
        # NEVER ghosts onto the front temple! Near-profile views solved to < 76 deg yaw use three-quarter weights.
        solved_yaw = abs(float((view.get("solve") or {}).get("yaw_deg", 90.0)))
        if view["kind"] in ("profile_left", "profile_right") and solved_yaw >= 76.0:
            lat_fade = np.clip((uv_pos[..., 1].astype(np.float32) - (-0.072)) / 0.022, 0.0, 1.0)
            weight *= lat_fade * (1.0 - front_lock_soft)
        elif view["kind"] != "front":
            weight *= (1.0 - front_lock_soft)
        else:
            weight *= (1.0 + front_lock_soft * (float(front_lock_boost) - 1.0))

        # Suppress cavity UV texels (nostril interiors, ear canals)
        weight *= (1.0 - np.clip(cavity_uv_mask, 0.0, 1.0))

        # Slight UV-space feather of binary edge dropoffs so view transitions stay silky continuous
        w_hard_zero = (weight <= 1e-4)
        if tex_h >= 256:
            w_blur = cv2.GaussianBlur(weight, (0, 0), sigmaX=uv_edge_sig)
            weight = np.where(w_hard_zero, 0.0, np.minimum(weight, w_blur + 0.15 * weight))

        sampled_rgb = cv2.remap(img, u, v, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

        # Spatially smooth UV-overlap exposure & color match: lock every secondary view's local skin
        # exposure smoothly to the primary front view across their shared UV overlap (eliminates BOTH
        # global beard/neck median bias AND localized temple/brow-tail specular highlight handoff streaks!).
        if view["kind"] == "front":
            if front_ref_rgb is None:
                front_ref_rgb = sampled_rgb.copy()
                front_ref_w = weight.copy()
        elif front_ref_rgb is not None and front_ref_w is not None:
            ov = (front_ref_w > 0.25) & (weight > 0.06) & uv_valid
            if uv_hw is not None:
                ov &= (uv_hw > 0.40)
            if eyelid_lip_mask is not None:
                ov &= (eyelid_lip_mask < 0.20)
            if int(ov.sum()) >= 256:
                f_lin_ov = srgb_to_linear(front_ref_rgb[ov])
                s_lin_ov = srgb_to_linear(sampled_rgb[ov])
                f_lum_ov = 0.2126 * f_lin_ov[:, 0] + 0.7152 * f_lin_ov[:, 1] + 0.0722 * f_lin_ov[:, 2]
                lo_f, hi_f = float(np.percentile(f_lum_ov, 38)), float(np.percentile(f_lum_ov, 88))
                clean_ov = (f_lum_ov >= lo_f) & (f_lum_ov <= hi_f)
                if int(clean_ov.sum()) >= 128:
                    f_med = np.median(f_lin_ov[clean_ov], axis=0)
                    s_med = np.median(s_lin_ov[clean_ov], axis=0)
                else:
                    f_med = np.median(f_lin_ov, axis=0)
                    s_med = np.median(s_lin_ov, axis=0)
                log_global = np.log(np.clip(f_med / np.maximum(s_med, 1e-4), 0.76, 1.30)).astype(np.float32)

                # Solve smooth low-frequency spatial log-gain field at S<=512 so local specular highlights
                # along Front's hairline boundary match Front's exact local skin tone without any sharp seam!
                gs = min(512, tex_h)
                if gs < tex_h:
                    f_s = srgb_to_linear(cv2.resize(front_ref_rgb, (gs, gs), interpolation=cv2.INTER_AREA))
                    s_s = srgb_to_linear(cv2.resize(sampled_rgb, (gs, gs), interpolation=cv2.INTER_AREA))
                    ov_s = (cv2.resize(ov.astype(np.float32), (gs, gs), interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
                else:
                    f_s = srgb_to_linear(front_ref_rgb)
                    s_s = srgb_to_linear(sampled_rgb)
                    ov_s = ov.astype(np.float32)
                f_lum_s = 0.2126 * f_s[..., 0] + 0.7152 * f_s[..., 1] + 0.0722 * f_s[..., 2]
                ov_clean_s = ov_s * (f_lum_s >= lo_f * 0.85).astype(np.float32)
                if float(ov_clean_s.sum()) >= 32.0:
                    sig_g = max(4.0, 14.0 * (float(gs) / 512.0))
                    dlog_s = np.clip(np.log(np.maximum(f_s, 1e-3)) - np.log(np.maximum(s_s, 1e-3)), -0.35, 0.35)
                    den_g = np.maximum(cv2.GaussianBlur(ov_clean_s, (0, 0), sig_g), 1e-6)
                    num_g = cv2.GaussianBlur((dlog_s * ov_clean_s[..., None]).astype(np.float32), (0, 0), sig_g)
                    local_log = num_g / den_g[..., None]
                    reach = np.clip(cv2.GaussianBlur(ov_clean_s, (0, 0), sig_g * 1.4) * 2.8, 0.0, 1.0)[..., None]
                    field_s = np.clip(local_log * reach + log_global[None, None, :] * (1.0 - reach), -0.34, 0.32).astype(np.float32)
                    field_full = cv2.resize(field_s, (tex_w, tex_h), interpolation=cv2.INTER_CUBIC) if gs < tex_h else field_s
                    sampled_rgb = np.clip(linear_to_srgb(srgb_to_linear(sampled_rgb) * np.exp(field_full)), 0.0, 1.0).astype(np.float32)
                else:
                    sampled_rgb = np.clip(linear_to_srgb(srgb_to_linear(sampled_rgb) * np.exp(log_global)[None, None, :]), 0.0, 1.0).astype(np.float32)

        accum_rgb += sampled_rgb * weight[..., None]
        if rgh is not None:
            sampled_r = cv2.remap(rgh.astype(np.float32), u, v, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            accum_rgh += sampled_r * weight
        accum_w += weight

    covered = (accum_w > 1e-3) & uv_valid
    baked_rgb = np.zeros_like(accum_rgb)
    baked_rgb[covered] = accum_rgb[covered] / accum_w[covered, None]

    baked_rgh = np.full((tex_h, tex_w), 0.56, dtype=np.float32)
    if np.any(accum_rgh > 0):
        baked_rgh[covered] = np.clip(accum_rgh[covered] / accum_w[covered], 0.18, 0.90)

    # Compute pure mid-cheek/forehead skin tone (excluding dark lips, eyes, beard, shadows) for seamless fill!
    if np.any(covered):
        pure_mask = covered.copy()
        if uv_hw is not None and np.any(pure_mask & (uv_hw > 0.45)):
            pure_mask &= (uv_hw > 0.45)
        if zone_mask is not None:
            no_feat = (zone_mask[..., 1] < 0.15) & (zone_mask[..., 2] < 0.15)
            if np.any(pure_mask & no_feat):
                pure_mask &= no_feat
        # Filter to mid-bright skin luminance (40th..85th percentile) so dark brows/stubble/shadows don't skew fill
        p_rgb = baked_rgb[pure_mask]
        p_lum = 0.2126 * p_rgb[:, 0] + 0.7152 * p_rgb[:, 1] + 0.0722 * p_rgb[:, 2]
        lo_l, hi_l = float(np.percentile(p_lum, 40)), float(np.percentile(p_lum, 88))
        mid_sel = (p_lum >= lo_l) & (p_lum <= hi_l)
        skin_med = np.median(p_rgb[mid_sel] if np.any(mid_sel) else p_rgb, axis=0).astype(np.float32)
    else:
        skin_med = np.array([0.70, 0.58, 0.54], dtype=np.float32)

    # Seamless multi-scale UV inpainting into hair-occluded / grazing / back-of-head regions
    uncovered = ~covered
    if np.any(covered) and np.any(uncovered):
        cov_u8 = covered.astype(np.uint8) * 255
        # Erode covered slightly (2px at 4K) EXCEPT on eyelids & lips so we NEVER strip away the eyelid rim
        # or paint a bright forehead-lavender 'white film' along the top/bottom eyelid margins!
        if tex_h >= 1024:
            cov_er = cv2.erode(cov_u8, np.ones((5, 5), np.uint8)) > 127
            if zone_mask is not None:
                eye_lip_uv = (zone_mask[..., 1] > 0.12) | (zone_mask[..., 2] > 0.12)
                cov_core = np.where(eye_lip_uv, covered, cov_er)
            else:
                cov_core = cov_er
            if not np.any(cov_core):
                cov_core = covered
        else:
            cov_core = covered

        # Run our Phase 1 multi-scale Rust / optional LaMa UV inpainter (downscale above 1024 only if Rust absent)
        max_inpaint_dim = 2048 if has_rust_skin_hair_ops() else 1024
        work_s = min(tex_h, max_inpaint_dim)
        if work_s < tex_h:
            small_rgb = cv2.resize(baked_rgb, (work_s, work_s), interpolation=cv2.INTER_AREA)
            small_cov = cv2.resize(cov_core.astype(np.uint8) * 255, (work_s, work_s), interpolation=cv2.INTER_NEAREST) > 127
            small_val = cv2.resize(uv_valid.astype(np.uint8) * 255, (work_s, work_s), interpolation=cv2.INTER_NEAREST) > 127
        else:
            small_rgb = baked_rgb
            small_cov = cov_core
            small_val = uv_valid

        small_hole = (~small_cov).astype(np.float32)
        if np.any(small_cov) and np.any(~small_cov):
            # Inpaint across the full image using valid-island protection when available
            inpaint_valid = small_val.astype(np.float32) if np.any(small_val & small_cov) else None
            diff_small = inpaint_uv_regions(
                small_rgb,
                small_hole,
                valid_mask=inpaint_valid,
                backend=inpaint_backend,  # type: ignore[arg-type]
                detail_preserve=float(inpaint_detail_preserve),
                feather_px=max(1.5, work_s / 256.0),
                dilate_iterations=max(4, int(dilate_iterations)),
            )
            # Distance-fade smoothly into pure skin_med over distant back-of-head (>6% UV width),
            # EXCEPT keep local diffused eyelid/lip color inside eye/lip zones!
            small_unc_u8 = (~small_cov).astype(np.uint8) * 255
            dist_s = cv2.distanceTransform(small_unc_u8, cv2.DIST_L2, 5)
            fade_s = np.exp(-dist_s / max(work_s * 0.065, 4.0))
            if zone_mask is not None:
                el_s = cv2.resize(np.maximum(zone_mask[..., 1], zone_mask[..., 2]), (work_s, work_s), interpolation=cv2.INTER_LINEAR)
                fade_s = np.maximum(fade_s, np.clip(el_s * 2.5, 0.0, 1.0))
            # W-401: Never distance-fade from black outside valid UV islands (body/gutter starts at 0)
            if inpaint_valid is not None:
                diff_small = np.where(small_val[..., None], diff_small, skin_med[None, None, :])
            fill_small = diff_small * fade_s[..., None] + skin_med[None, None, :] * (1.0 - fade_s[..., None])
            if work_s < tex_h:
                fill_full = cv2.resize(fill_small, (tex_w, tex_h), interpolation=cv2.INTER_LINEAR)
            else:
                fill_full = fill_small
        else:
            fill_full = np.broadcast_to(skin_med[None, None, :], (tex_h, tex_w, 3)).copy()

        # Smoothly feather the boundary INSIDE cov_core (sharp 1px feather on eyelids/lips so zero rim washout!)
        feat_sig = max(2.0, float(tex_h) / 220.0)
        alpha_cov = cv2.GaussianBlur(cov_core.astype(np.float32), (0, 0), sigmaX=feat_sig)
        alpha_cov = np.where(cov_core, np.clip(alpha_cov * 1.35 - 0.15, 0.0, 1.0), 0.0)
        if zone_mask is not None:
            eye_lip_uv = (zone_mask[..., 1] > 0.12) | (zone_mask[..., 2] > 0.12)
            alpha_cov = np.where(eye_lip_uv & covered, 1.0, alpha_cov)
        baked_rgb = baked_rgb * alpha_cov[..., None] + fill_full * (1.0 - alpha_cov[..., None])
    elif not np.any(covered):
        baked_rgb[:] = skin_med

    # Dilate true UV island gutter boundaries ONLY (never smear mid-island `uv_valid` over live shoulder triangles!)
    dilate_valid = uv_island_valid if uv_island_valid is not None else uv_valid
    if dilate_iterations > 0 and np.any(dilate_valid) and np.any(~dilate_valid):
        baked_rgb = uv_dilate(baked_rgb, dilate_valid.astype(np.float32), iterations=int(dilate_iterations))

    return baked_rgb, baked_rgh, covered


def _detect_pupil_holefill(roi_gray: np.ndarray, min_r: float, max_area: float) -> tuple[float, float, float] | None:
    """Find a round dark pupil on the UNCLOSED threshold mask (catchlight bites filled by the convex hull).

    Macro eye close-ups shot in bright light have a small pupil sitting a few pixels under the dark upper lash line; a wide
    morphological close welds the two into one elongated blob that fails the circularity test, and a stray dark fleck (lid
    crease, lash shadow) is then taken for the pupil. Returns (cx, cy, r) in ROI pixels, or None.
    """
    roi_c = np.array([roi_gray.shape[1] * 0.5, roi_gray.shape[0] * 0.5])
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for thr in (28, 40, 52):
        m = cv2.morphologyEx((roi_gray < thr).astype(np.uint8), cv2.MORPH_OPEN, k5)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best: tuple[float, float, float, float] | None = None
        for c in cnts:
            if len(c) < 8:
                continue
            hull = cv2.convexHull(c)
            a_hull = float(cv2.contourArea(hull))
            if a_hull < np.pi * min_r * min_r or a_hull > max_area:
                continue
            (ex, ey), er = cv2.minEnclosingCircle(hull)
            _, _, bw, bh = cv2.boundingRect(hull)
            circ = a_hull / max(np.pi * er * er, 1.0)                 # 1.0 for a disc
            solidity = float(cv2.contourArea(c)) / max(a_hull, 1.0)   # lashes / crescents are far from convex
            if circ < 0.74 or solidity < 0.60 or not (0.75 <= bw / max(bh, 1) <= 1.34):
                continue
            score = circ * np.sqrt(a_hull) / (1.0 + 0.004 * float(np.linalg.norm(np.array([ex, ey]) - roi_c)))
            if best is None or score > best[0]:
                best = (score, float(ex), float(ey), float(np.sqrt(a_hull / np.pi)))
        if best is not None:
            return best[1], best[2], best[3]
    return None


def _build_cc0_vascular_sclera(size: int) -> np.ndarray:
    """Build photorealistic moist ivory sclera with delicate CC0 peripheral conjunctival capillaries."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / max(size - 1, 1)) * 2.0 - 1.0
    v = (yy / max(size - 1, 1)) * 2.0 - 1.0
    r = np.sqrt(u * u + v * v)
    theta = np.arctan2(v, u)

    # Base healthy moist off-white sclera (slightly warmer/pinker toward far conjunctival equator)
    base = np.ones((size, size, 3), dtype=np.float32) * np.array([0.89, 0.875, 0.865], dtype=np.float32)
    periph = np.clip((r - 0.42) / 0.56, 0.0, 1.0)
    base -= periph[..., None] * np.array([0.02, 0.075, 0.085], dtype=np.float32)

    vit_dir = find_vitruvian_cc0_dir()
    sclera_png = (vit_dir / "textures" / "4K_png" / "Sclera_Color.1005.png") if vit_dir is not None else None
    if sclera_png is not None and sclera_png.exists():
        with contextlib.suppress(OSError, ValueError, cv2.error):
            sc = np.asarray(Image.open(sclera_png).convert("RGB"), dtype=np.float32) / 255.0
            if sc.shape[:2] != (size, size):
                sc = cv2.resize(sc, (size, size), interpolation=cv2.INTER_AREA)
            # Replace top-left UV corner mini-island smoothly with diagonally mirrored clean sclera (zero square notch!)
            sc_flip = sc[::-1, ::-1, :]
            cx_m = np.clip((size * 0.25 - xx) / max(size * 0.05, 1.0), 0.0, 1.0) * np.clip(
                (size * 0.25 - yy) / max(size * 0.05, 1.0), 0.0, 1.0
            )
            sc = sc * (1.0 - cx_m[..., None]) + sc_flip * cx_m[..., None]
            # Extract pure vascular capillary & micro-tint variation relative to the clean mid-sclera ring (0.38..0.55)
            mid_ring = (r >= 0.38) & (r <= 0.55)
            if np.any(mid_ring):
                med_sc = np.median(sc[mid_ring], axis=0).astype(np.float32)
                ratio = np.clip(sc / np.maximum(med_sc[None, None, :], 0.15), 0.74, 1.14)
                cap_mask = np.clip((r - 0.35) / 0.14, 0.0, 1.0) * np.clip((0.92 - r) / 0.10, 0.0, 1.0)
                cap_w = cap_mask[..., None]
                cap_mod = 1.0 + (ratio - 1.0) * np.array([0.52, 0.76, 0.80], dtype=np.float32)[None, None, :]
                return np.clip(base * (1.0 - cap_w) + (base * cap_mod) * cap_w, 0.0, 1.0).astype(np.float32)

    vein = 0.5 + 0.5 * np.sin(theta * 19.0 + np.sin(r * 24.0) * 1.4) * np.sin(theta * 7.0 + r * 11.0)
    base -= periph[..., None] * np.array([0.01, 0.03, 0.035], dtype=np.float32) * vein[..., None]
    return np.clip(base, 0.0, 1.0).astype(np.float32)


def _apply_cc0_iris_micro_crypts(iris_srgb: np.ndarray, strength: float = 0.24) -> np.ndarray:
    """Inject pure high-frequency luminance micro-crypts from CC0 Iris_Color.1007 without altering subject hue."""
    vit_dir = find_vitruvian_cc0_dir()
    iris_png = (vit_dir / "textures" / "4K_png" / "Iris_Color.1007.png") if vit_dir is not None else None
    if iris_png is None or not iris_png.exists() or strength <= 1e-4:
        return iris_srgb
    try:
        h, w = iris_srgb.shape[:2]
        ref = np.asarray(Image.open(iris_png).convert("RGB"), dtype=np.float32) / 255.0
        # Crop central iris disc (~92% of image) where stroma crypts sit cleanly
        rh, rw = ref.shape[:2]
        m = round(min(rh, rw) * 0.04)
        ref_c = cv2.resize(ref[m : rh - m, m : rw - m], (w, h), interpolation=cv2.INTER_AREA)
        lum = 0.2126 * ref_c[..., 0] + 0.7152 * ref_c[..., 1] + 0.0722 * ref_c[..., 2]
        low = cv2.GaussianBlur(lum, (0, 0), sigmaX=max(6.0, w / 28.0))
        hp = np.clip(lum / np.maximum(low, 0.05), 0.65, 1.40)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        rn = np.sqrt(((xx / max(w - 1, 1)) * 2.0 - 1.0) ** 2 + ((yy / max(h - 1, 1)) * 2.0 - 1.0) ** 2)
        ann = np.clip((rn - 0.30) / 0.14, 0.0, 1.0) * np.clip((0.94 - rn) / 0.12, 0.0, 1.0)
        gain = 1.0 + float(strength) * ann * (hp - 1.0)
        return np.clip(iris_srgb * gain[..., None], 0.0, 1.0).astype(np.float32)
    except (OSError, ValueError, cv2.error):
        return iris_srgb


_NON_EYE_CLOSEUP_TOKENS: tuple[str, ...] = (
    "teeth",
    "mouth",
    "lip",
    "tongue",
    "oral",
    "hand",
    "palm",
    "nail",
    "body",
    "shirt",
    "hair",
    "back",
    "profile",
    "chin",
    "neck",
    "blink",
    "eyes-closed",
    "eyes_closed",
    "eye-closed",
    "eye_closed",
)

_EYE_CLOSEUP_TOKENS: tuple[str, ...] = (
    "left-eye",
    "right-eye",
    "left_eye",
    "right_eye",
    "left eye",
    "right eye",
    "lef eye",
    "eye_close",
    "eye-close",
    "eye close",
    "iris",
    "06-04",
    "06-05",
)


def is_valid_eye_closeup_view(name: str, kind: str) -> bool:
    """Return True iff `(name, kind)` is a valid eye close-up view (rejecting teeth/mouth/hands/body)."""
    lo = str(name or "").lower()
    if any(tok in lo for tok in _NON_EYE_CLOSEUP_TOKENS):
        return False
    if str(kind or "").lower() == "eye_closeup":
        return True
    return any(tok in lo for tok in _EYE_CLOSEUP_TOKENS)


def locate_iris_pupil_and_limbus(img: np.ndarray) -> dict[str, float]:
    """Locate concentric dark pupil and outer iris limbus in an eye close-up image.

    Uses multi-threshold compact dark-pupil candidate generation (including morphological hole-fill
    for central catchlights and Gaussian-blurred dark minima), horizontal bilateral radial limbus
    profiling (`pi +/- 0.22 rad` and `0 +/- 0.22 rad`), and scoring by:
      (a) bilateral horizontal sclera flanking (`min(left_sclera, right_sclera)` in `[1.08..1.55]*r_iris`),
      (b) bilateral radial limbus brightness jump across `r_iris`,
      (c) concentric dark circular pupil contrast against surrounding iris annulus,
      (d) gentle centrality prior toward `(0.5*w, 0.5*h)`.
    """
    arr = np.asarray(img)
    if arr.dtype == np.uint8 or (arr.size > 0 and float(arr.max()) > 1.5):
        rgb = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    else:
        rgb = np.clip(arr.astype(np.float32), 0.0, 1.0)
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=-1)
    elif rgb.shape[-1] == 4:
        rgb = rgb[..., :3]

    h, w = rgb.shape[:2]
    min_dim = float(min(h, w))
    gray_u8 = (
        np.clip(0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2], 0.0, 1.0) * 255.0
    ).astype(np.uint8)
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
    cmax = rgb.max(axis=-1)
    cmin = rgb.min(axis=-1)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    rb = rgb[..., 0] - rgb[..., 2]

    # Bright low-chroma sclera indicator (strict criterion + soft shoulder for vascular/shadowed sclera)
    sclera_px = ((lum > 0.38) & (sat < 0.32) & (rb < 0.24)).astype(np.float32)
    lum_soft = np.clip((lum - 0.25) / 0.23, 0.0, 1.0)
    sat_soft = np.clip((0.44 - sat) / 0.22, 0.0, 1.0)
    rb_soft = np.clip((0.27 - rb) / 0.13, 0.0, 1.0)
    sclera_soft = (lum_soft * sat_soft * rb_soft).astype(np.float32)
    sclera_map = 0.70 * sclera_px + 0.30 * sclera_soft

    x0, x1 = round(0.20 * w), round(0.80 * w)
    y0, y1 = round(0.18 * h), round(0.80 * h)
    roi = gray_u8[y0:y1, x0:x1]

    raw_cands: list[tuple[float, float, float, float]] = []
    k_open_sz = max(3, round(min_dim * 0.005) | 1)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open_sz, k_open_sz))
    r_p_min = max(5.0, 0.015 * min_dim)
    r_p_max = 0.13 * min_dim
    max_pupil_area = math.pi * (r_p_max**2)

    def _collect_contour_cands(mask_u8: np.ndarray, bonus: float = 1.0) -> None:
        cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in cnts:
            if len(c) < 8:
                continue
            hull = cv2.convexHull(c)
            a_hull = float(cv2.contourArea(hull))
            r_eq = math.sqrt(a_hull / math.pi)
            if r_eq < r_p_min or r_eq > r_p_max or a_hull > max_pupil_area:
                continue
            (ex, ey), er = cv2.minEnclosingCircle(hull)
            _, _, bw, bh = cv2.boundingRect(hull)
            circ = a_hull / max(math.pi * er * er, 1.0)
            solidity = float(cv2.contourArea(c)) / max(a_hull, 1.0)
            aspect = bw / max(bh, 1.0)
            # Reject elongated horizontal lash strips via aspect ratio and compactness
            if circ < 0.56 or solidity < 0.52 or not (0.58 <= aspect <= 1.72):
                continue
            shape_q = bonus * circ * (1.0 - 0.35 * abs(aspect - 1.0))
            raw_cands.append((float(x0 + ex), float(y0 + ey), float(r_eq), float(shape_q)))

    for thr in (22, 32, 44, 58, 74):
        m_bin = (roi < thr).astype(np.uint8)
        m_open = cv2.morphologyEx(m_bin, cv2.MORPH_OPEN, k_open)
        _collect_contour_cands(m_open, bonus=1.0)

        # Morphological hole-fill pupil check for central catchlight reflections: fills enclosed
        # bright catchlights inside compact dark contours without welding to the upper lash line.
        cnts_ext, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        m_holefill = np.zeros_like(m_bin)
        filled_any = False
        for c_ext in cnts_ext:
            a_ext = float(cv2.contourArea(c_ext))
            if math.pi * (r_p_min**2) * 0.5 <= a_ext <= max_pupil_area * 1.4:
                cv2.drawContours(m_holefill, [c_ext], -1, 1, thickness=-1)
                filled_any = True
        if filled_any:
            m_hf_open = cv2.morphologyEx(m_holefill, cv2.MORPH_OPEN, k_open)
            _collect_contour_cands(m_hf_open, bonus=1.02)

    hf_alt = _detect_pupil_holefill(roi, min_r=max(5.0, 0.018 * min_dim), max_area=max_pupil_area)
    if hf_alt is not None:
        raw_cands.append((float(x0 + hf_alt[0]), float(y0 + hf_alt[1]), float(hf_alt[2]), 0.85))

    # Local Gaussian-blurred dark minima inside ROI
    sig = max(5.0, 0.028 * min_dim)
    blur = cv2.GaussianBlur(lum[y0:y1, x0:x1], (0, 0), sigmaX=sig)
    k_loc = max(15, round(0.08 * min_dim) | 1)
    loc_min = (blur == cv2.erode(blur, np.ones((k_loc, k_loc), np.uint8))) & (blur < 0.35)
    ys_m, xs_m = np.nonzero(loc_min)
    if len(xs_m) > 0:
        order = np.argsort(blur[ys_m, xs_m])[:6]
        for idx in order:
            raw_cands.append((float(x0 + xs_m[idx]), float(y0 + ys_m[idx]), float(0.036 * min_dim), 0.55))

    if not raw_cands:
        my, mx = np.unravel_index(int(np.argmin(blur)), blur.shape)
        raw_cands.append((float(x0 + mx), float(y0 + my), float(0.036 * min_dim), 0.40))

    raw_cands.sort(key=lambda t: t[3], reverse=True)
    dedup: list[tuple[float, float, float, float]] = []
    merge_d = max(5.0, 0.010 * min_dim)
    for cx, cy, rp, sq in raw_cands:
        if any(
            math.hypot(cx - ox, cy - oy) < merge_d and abs(rp - orp) < 0.22 * max(rp, orp)
            for ox, oy, orp, _ in dedup
        ):
            continue
        dedup.append((cx, cy, rp, sq))

    angles_r = np.linspace(-0.22, 0.22, 15, dtype=np.float32)
    angles_l = np.linspace(math.pi - 0.22, math.pi + 0.22, 15, dtype=np.float32)
    cos_r, sin_r = np.cos(angles_r), np.sin(angles_r)
    cos_l, sin_l = np.cos(angles_l), np.sin(angles_l)

    def _band_sclera(cand_x: float, cand_y: float, cand_r: float, x_lo_f: float, x_hi_f: float) -> float:
        bx0 = max(0, round(cand_x + x_lo_f * cand_r))
        bx1 = min(w, round(cand_x + x_hi_f * cand_r))
        by0 = max(0, round(cand_y - 0.12 * cand_r))
        by1 = min(h, round(cand_y + 0.34 * cand_r))
        if bx1 <= bx0 + 2 or by1 <= by0 + 2:
            return 0.0
        return float(sclera_map[by0:by1, bx0:bx1].mean())

    best_rec: dict[str, float] | None = None
    for cx, cy, r_p_est, shape_q in dedup:
        r_lo = max(min(24, round(0.07 * min_dim)), round(2.2 * r_p_est))
        r_hi_bound = min(
            round(0.26 * min_dim),
            round(5.4 * r_p_est),
            int(cx) - 4,
            int(w - 1 - cx) - 4,
            int(cy) - 4,
            int(h - 1 - cy) - 4,
        )
        if r_hi_bound <= r_lo + 6:
            r_hi_bound = min(
                round(0.26 * min_dim),
                int(cx) - 2,
                int(w - 1 - cx) - 2,
                int(cy) - 2,
                int(h - 1 - cy) - 2,
            )
            r_lo = max(8, min(r_lo, r_hi_bound - 8))
        if r_hi_bound <= r_lo + 4:
            continue

        radii = np.arange(r_lo, r_hi_bound + 1, dtype=np.float32)
        xs_r = np.clip(np.rint(cx + radii[None, :] * cos_r[:, None]).astype(np.int32), 0, w - 1)
        ys_r = np.clip(np.rint(cy + radii[None, :] * sin_r[:, None]).astype(np.int32), 0, h - 1)
        xs_l = np.clip(np.rint(cx + radii[None, :] * cos_l[:, None]).astype(np.int32), 0, w - 1)
        ys_l = np.clip(np.rint(cy + radii[None, :] * sin_l[:, None]).astype(np.int32), 0, h - 1)

        # 65th percentile across each horizontal angular fan avoids upper-lid shadow rays
        # while staying immune to isolated specular outlier rays.
        prof_r = np.percentile(lum[ys_r, xs_r], 65, axis=0).astype(np.float32)
        prof_l = np.percentile(lum[ys_l, xs_l], 65, axis=0).astype(np.float32)
        prof_r_s = cv2.GaussianBlur(prof_r.reshape(1, -1), (1, 9), 2.0).ravel()
        prof_l_s = cv2.GaussianBlur(prof_l.reshape(1, -1), (1, 9), 2.0).ravel()
        gr_r = np.maximum(np.gradient(prof_r_s), 0.0)
        gr_l = np.maximum(np.gradient(prof_l_s), 0.0)

        step_d = max(4, round(0.012 * min_dim))
        n_r = len(radii)
        jump_r = np.zeros(n_r, dtype=np.float32)
        jump_l = np.zeros(n_r, dtype=np.float32)
        for k in range(n_r):
            i0 = max(0, k - step_d)
            i1 = min(n_r, k + step_d + 1)
            if k > i0 and i1 > k + 1:
                jump_r[k] = max(0.0, float(prof_r_s[k + 1 : i1].mean() - prof_r_s[i0:k].mean()))
                jump_l[k] = max(0.0, float(prof_l_s[k + 1 : i1].mean() - prof_l_s[i0:k].mean()))

        bilat_g = 0.60 * np.minimum(gr_r, gr_l) + 0.40 * 0.5 * (gr_r + gr_l)
        bilat_j = 0.60 * np.minimum(jump_r, jump_l) + 0.40 * 0.5 * (jump_r + jump_l)

        sc_r_prof = np.percentile(sclera_map[ys_r, xs_r], 65, axis=0).astype(np.float32)
        sc_l_prof = np.percentile(sclera_map[ys_l, xs_l], 65, axis=0).astype(np.float32)
        out_sc = np.zeros(n_r, dtype=np.float32)
        for k in range(n_r):
            k_out = min(n_r, k + max(6, round(0.22 * float(radii[k]))))
            if k_out > k + 2:
                sl = float(sc_l_prof[k + 2 : k_out].mean())
                sr = float(sc_r_prof[k + 2 : k_out].mean())
                out_sc[k] = 0.65 * min(sl, sr) + 0.35 * 0.5 * (sl + sr)

        limbus_curve = (bilat_g * 9.0 + bilat_j * 1.1) * (0.25 + 0.75 * out_sc)
        best_k = int(np.argmax(limbus_curve))
        r_iris = float(radii[best_k])
        limbus_jump = float(
            0.65 * min(jump_l[best_k], jump_r[best_k]) + 0.35 * 0.5 * (jump_l[best_k] + jump_r[best_k])
        )

        # (a) Bilateral horizontal sclera flanking in [1.08..1.55]*r_iris on BOTH sides
        sc_left = _band_sclera(cx, cy, r_iris, -1.55, -1.08)
        sc_right = _band_sclera(cx, cy, r_iris, 1.08, 1.55)
        sclera_bilateral = min(sc_left, sc_right)
        sclera_mean = 0.5 * (sc_left + sc_right)

        # (c) Dark circular pupil contrast against surrounding iris annulus
        pad = round(r_iris * 0.95)
        py0, py1 = max(0, round(cy) - pad), min(h, round(cy) + pad + 1)
        px0, px1 = max(0, round(cx) - pad), min(w, round(cx) + pad + 1)
        yy_p, xx_p = np.mgrid[py0:py1, px0:px1]
        rr_p = np.hypot(xx_p - cx, yy_p - cy)
        sub_lum = lum[py0:py1, px0:px1]
        core_m = rr_p < (0.34 * r_iris)
        ann_m = (rr_p >= 0.42 * r_iris) & (rr_p <= 0.88 * r_iris)
        if int(core_m.sum()) < 16 or int(ann_m.sum()) < 32:
            continue
        core_vals = sub_lum[core_m]
        core_dark = core_vals[core_vals < 0.55]
        pupil_lum = float(np.percentile(core_dark if len(core_dark) >= 8 else core_vals, 35))
        inner_vals = sub_lum[rr_p < (0.18 * r_iris)]
        inner_dark = inner_vals[inner_vals < 0.55]
        inner_lum = (
            float(np.median(inner_dark if len(inner_dark) >= 4 else inner_vals))
            if inner_vals.size
            else pupil_lum
        )
        ann_vals = sub_lum[ann_m]
        iris_lum = float(np.percentile(ann_vals, 60))
        pupil_contrast = max(0.0, iris_lum - max(pupil_lum, inner_lum))
        darkness_bonus = float(np.clip((0.20 - inner_lum) / 0.18, 0.0, 1.0))

        # (d) Gentle centrality prior
        dist_c = math.hypot((cx - 0.5 * w) / max(w, 1), (cy - 0.5 * h) / max(h, 1))
        cent_prior = float(math.exp(-2.2 * dist_c * dist_c))

        sclera_term = 0.80 * sclera_bilateral + 0.20 * sclera_mean
        score = (
            (0.06 + 2.5 * sclera_term)
            * (0.10 + 2.4 * limbus_jump)
            * (0.05 + 2.5 * pupil_contrast)
            * (0.35 + 0.65 * darkness_bonus)
            * (0.55 + 0.45 * shape_q)
            * (0.55 + 0.45 * cent_prior)
        )
        rec = {
            "cx": float(cx),
            "cy": float(cy),
            "r_pupil": float(r_p_est),
            "r_iris": float(r_iris),
            "confidence": float(score),
            "sclera_bilateral": float(sclera_bilateral),
            "limbus_jump": float(limbus_jump),
            "pupil_contrast": float(pupil_contrast),
        }
        if best_rec is None or rec["confidence"] > best_rec["confidence"]:
            best_rec = rec

    if best_rec is None:
        return {
            "cx": float(w * 0.5),
            "cy": float(h * 0.5),
            "r_pupil": float(min_dim * 0.04),
            "r_iris": float(min_dim * 0.13),
            "confidence": 0.0,
            "sclera_bilateral": 0.0,
            "limbus_jump": 0.0,
            "pupil_contrast": 0.0,
        }
    return best_rec


def select_best_eye_closeup_view(views: list[Any]) -> Any | None:
    """Filter to valid eye close-up views and select the highest-confidence iris crop candidate."""
    valid_views: list[tuple[Any, Path]] = []
    for v in views:
        v_name = v.get("name", "") if isinstance(v, dict) else getattr(v, "name", "")
        v_kind = v.get("kind", "") if isinstance(v, dict) else getattr(v, "kind", "")
        v_path = v.get("image_path", "") if isinstance(v, dict) else getattr(v, "image_path", "")
        if not is_valid_eye_closeup_view(v_name, v_kind):
            continue
        if v_path and Path(v_path).exists():
            valid_views.append((v, Path(v_path)))
    if not valid_views:
        return None
    if len(valid_views) == 1:
        return valid_views[0][0]

    best_view = valid_views[0][0]
    best_conf = -1.0
    for v, img_path in valid_views:
        try:
            img = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
            conf = float(locate_iris_pupil_and_limbus(img).get("confidence", 0.0))
        except (OSError, ValueError, cv2.error):
            conf = -1.0
        if conf > best_conf:
            best_conf = conf
            best_view = v
    return best_view


def refine_limbus_radius_no_sclera_bleed(img_rgb: np.ndarray, loc: dict[str, float]) -> dict[str, float]:
    """Independently locate right & left horizontal dark-limbal edges to recover true iris center `cx_iris` & `r_iris`."""
    h, w = img_rgb.shape[:2]
    cx = float(loc["cx"])
    cy = float(loc["cy"])
    r_pupil = float(loc["r_pupil"])
    r_raw = float(loc["r_iris"])
    if float(loc.get("confidence", 0.0)) <= 0.0 or r_raw <= r_pupil * 2.0:
        out0 = dict(loc)
        out0["cx_iris"] = cx
        out0["r_iris_raw"] = r_raw
        out0["inner_sclera_raw"] = 0.0
        out0["inner_sclera_refined"] = 0.0
        return out0

    lum = (0.2126 * img_rgb[..., 0] + 0.7152 * img_rgb[..., 1] + 0.0722 * img_rgb[..., 2]).astype(np.float32)
    cmax = img_rgb.max(axis=-1)
    cmin = img_rgb.min(axis=-1)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)
    rb = img_rgb[..., 0] - img_rgb[..., 2]
    sclera_px = (
        np.clip((lum - 0.36) / 0.22, 0.0, 1.0)
        * np.clip((0.36 - sat) / 0.18, 0.0, 1.0)
        * np.clip((0.26 - rb) / 0.14, 0.0, 1.0)
    ).astype(np.float32)

    ang_r = np.linspace(-0.22, 0.22, 19, dtype=np.float32)
    ang_l = np.linspace(math.pi - 0.22, math.pi + 0.22, 19, dtype=np.float32)
    r_lo = max(14, round(2.25 * r_pupil))
    r_hi = min(
        round(r_raw * 1.12),
        int(cx) - 4,
        int(w - 1 - cx) - 4,
        int(cy) - 4,
        int(h - 1 - cy) - 4,
    )
    if r_hi <= r_lo + 8:
        out0 = dict(loc)
        out0["cx_iris"] = cx
        out0["r_iris_raw"] = r_raw
        out0["inner_sclera_raw"] = 0.0
        out0["inner_sclera_refined"] = 0.0
        return out0

    radii = np.arange(r_lo, r_hi + 1, dtype=np.float32)
    xs_r = np.clip(np.rint(cx + radii[None, :] * np.cos(ang_r)[:, None]).astype(np.int32), 0, w - 1)
    ys_r = np.clip(np.rint(cy + radii[None, :] * np.sin(ang_r)[:, None]).astype(np.int32), 0, h - 1)
    xs_l = np.clip(np.rint(cx + radii[None, :] * np.cos(ang_l)[:, None]).astype(np.int32), 0, w - 1)
    ys_l = np.clip(np.rint(cy + radii[None, :] * np.sin(ang_l)[:, None]).astype(np.int32), 0, h - 1)

    lum_r = cv2.GaussianBlur(np.median(lum[ys_r, xs_r], axis=0).astype(np.float32).reshape(1, -1), (1, 7), 1.5).ravel()
    lum_l = cv2.GaussianBlur(np.median(lum[ys_l, xs_l], axis=0).astype(np.float32).reshape(1, -1), (1, 7), 1.5).ravel()
    sc_r = cv2.GaussianBlur(np.median(sclera_px[ys_r, xs_r], axis=0).astype(np.float32).reshape(1, -1), (1, 7), 1.5).ravel()
    sc_l = cv2.GaussianBlur(np.median(sclera_px[ys_l, xs_l], axis=0).astype(np.float32).reshape(1, -1), (1, 7), 1.5).ravel()

    def _side_limbus_crossing(prof: np.ndarray) -> float:
        n_p = len(prof)
        k_max_trough = max(4, min(n_p - 4, round(r_raw * 0.98) - r_lo))
        k_min = int(np.argmin(prof[:k_max_trough]))
        limbal_min = float(prof[k_min])
        outer_tail = prof[min(n_p - 1, k_min + 3) :]
        sclera_p80 = float(np.percentile(outer_tail, 80)) if outer_tail.size else limbal_min + 0.15
        thr = limbal_min + 0.35 * max(sclera_p80 - limbal_min, 0.12)
        for k in range(k_min, n_p):
            if float(prof[k]) >= thr:
                return float(radii[k])
        return float(radii[min(n_p - 1, k_min + 4)])

    r_right = _side_limbus_crossing(lum_r)
    r_left = _side_limbus_crossing(lum_l)
    if abs(r_right - r_left) > 0.25 * r_raw:
        r_side_med = 0.5 * (r_right + r_left)
        r_right = float(np.clip(r_right, r_side_med - 0.12 * r_raw, r_side_med + 0.12 * r_raw))
        r_left = float(np.clip(r_left, r_side_med - 0.12 * r_raw, r_side_med + 0.12 * r_raw))

    cx_iris = cx + 0.5 * (r_right - r_left)
    r_iris = 0.5 * (r_right + r_left)

    k_raw0 = max(0, round(0.80 * r_raw) - r_lo)
    k_raw1 = max(k_raw0 + 1, min(len(radii), round(0.95 * r_raw) - r_lo))
    raw_inner_sc = 0.5 * (float(sc_r[k_raw0:k_raw1].mean()) + float(sc_l[k_raw0:k_raw1].mean()))

    xs_rc = np.clip(np.rint(cx_iris + radii[None, :] * np.cos(ang_r)[:, None]).astype(np.int32), 0, w - 1)
    xs_lc = np.clip(np.rint(cx_iris + radii[None, :] * np.cos(ang_l)[:, None]).astype(np.int32), 0, w - 1)
    sc_rc = np.median(sclera_px[ys_r, xs_rc], axis=0)
    sc_lc = np.median(sclera_px[ys_l, xs_lc], axis=0)
    k_ref0 = max(0, round(0.80 * r_iris) - r_lo)
    k_ref1 = max(k_ref0 + 1, min(len(radii), round(0.95 * r_iris) - r_lo))
    ref_inner_sc = 0.5 * (float(sc_rc[k_ref0:k_ref1].mean()) + float(sc_lc[k_ref0:k_ref1].mean()))

    out = dict(loc)
    out["cx_iris"] = float(cx_iris)
    out["r_right"] = float(r_right)
    out["r_left"] = float(r_left)
    out["r_iris_raw"] = r_raw
    out["r_iris"] = float(r_iris)
    out["inner_sclera_raw"] = round(raw_inner_sc, 4)
    out["inner_sclera_refined"] = round(ref_inner_sc, 4)
    return out


def extract_deglared_iris(
    eye_image_path: str | Path,
    size: int = 1024,
    *,
    mode: str = "polar_v2",
    return_diag: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Detect pupil + iris circle in a close-up eye photo, de-glare & de-shadow, and composite into eyeball UV.

    Default `mode="polar_v2"` (A08.6) uses independent L/R limbus centering, eccentric-annulus polar `(u, theta)`
    unwrapping, Oklab specular/cyan/eyelid occlusion detection, and C2-quintic priority-cascaded donor synthesis
    `(h_mirror, v_mirror, rot180, rot90, rot270, rot120, rot240)` for seamless 360-deg stroma without pupil-offset
    notches, cyan catchlight wedges, or 12/6-o'clock eyelid bleed. `mode="legacy_a08_5"` preserves the A08.5 path.
    """
    img = np.array(Image.open(eye_image_path).convert("RGB"), dtype=np.float32) / 255.0
    h, w = img.shape[:2]

    if str(mode) == "polar_v2":
        loc_raw = locate_iris_pupil_and_limbus(img)
        loc = refine_limbus_radius_no_sclera_bleed(img, loc_raw)
        cx_pupil = float(loc["cx"])
        cx_iris = float(loc.get("cx_iris", cx_pupil))
        cy = float(loc["cy"])
        r_pupil = float(loc["r_pupil"])
        r_iris = float(loc["r_iris"])
        pupil_refit = bool(loc.get("confidence", 0.0) > 0.0)

        n_r, n_th = 256, 360
        r_in = max(4.0, r_pupil * 1.12)
        r_out = max(r_in + 8.0, r_iris * 0.96)
        u_grid = np.linspace(0.0, 1.0, n_r, dtype=np.float32)[:, None]
        th_grid = np.linspace(-math.pi, math.pi, n_th, endpoint=False, dtype=np.float32)[None, :]
        cx_u = (1.0 - u_grid) * cx_pupil + u_grid * cx_iris
        r_u = (1.0 - u_grid) * r_in + u_grid * r_out
        img_x = (cx_u + r_u * np.cos(th_grid)).astype(np.float32)
        img_y = (cy + r_u * np.sin(th_grid)).astype(np.float32)
        polar_rgb = np.clip(
            cv2.remap(img, img_x, img_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101),
            0.0,
            1.0,
        ).astype(np.float32)
        polar_ok = _rgb_to_oklab(polar_rgb)
        L_p, a_p, b_p = polar_ok[..., 0], polar_ok[..., 1], polar_ok[..., 2]
        rb_p = (polar_rgb[..., 0] - polar_rgb[..., 2]).astype(np.float32)

        lower_sel = (th_grid[0] >= math.radians(25.0)) & (th_grid[0] <= math.radians(155.0))
        L_q08 = np.zeros(n_r, dtype=np.float32)
        L_med = np.zeros(n_r, dtype=np.float32)
        L_q92 = np.zeros(n_r, dtype=np.float32)
        a_med = np.zeros(n_r, dtype=np.float32)
        b_med = np.zeros(n_r, dtype=np.float32)
        b_q10 = np.zeros(n_r, dtype=np.float32)
        rb_med = np.zeros(n_r, dtype=np.float32)
        for ri in range(n_r):
            lv = L_p[ri, lower_sel]
            L_q08[ri], L_med[ri], L_q92[ri] = [float(x) for x in np.percentile(lv, [8, 50, 92])]
            a_med[ri] = float(np.median(a_p[ri, lower_sel]))
            bv = b_p[ri, lower_sel]
            b_q10[ri], b_med[ri] = [float(x) for x in np.percentile(bv, [10, 50])]
            rb_med[ri] = float(np.median(rb_p[ri, lower_sel]))

        ri_clean_lo = round(0.58 * (n_r - 1))
        ri_clean_hi = round(0.74 * (n_r - 1))
        for arr_ref in (L_q08, L_med, L_q92, a_med, b_med, b_q10, rb_med):
            outer_clean_val = float(np.median(arr_ref[ri_clean_lo : ri_clean_hi + 1]))
            arr_ref[ri_clean_hi:] = outer_clean_val

        L_q08_s = cv2.GaussianBlur(L_q08.reshape(-1, 1), (1, 9), 2.0).ravel()
        L_med_s = cv2.GaussianBlur(L_med.reshape(-1, 1), (1, 9), 2.0).ravel()
        L_q92_s = cv2.GaussianBlur(L_q92.reshape(-1, 1), (1, 9), 2.0).ravel()
        a_med_s = cv2.GaussianBlur(a_med.reshape(-1, 1), (1, 9), 2.0).ravel()
        b_q10_s = cv2.GaussianBlur(b_q10.reshape(-1, 1), (1, 9), 2.0).ravel()
        b_med_s = cv2.GaussianBlur(b_med.reshape(-1, 1), (1, 9), 2.0).ravel()
        rb_med_s = cv2.GaussianBlur(rb_med.reshape(-1, 1), (1, 9), 2.0).ravel()

        pad_th = 36
        L_loc = cv2.GaussianBlur(np.pad(L_p, ((0, 0), (pad_th, pad_th)), mode="wrap"), (0, 0), sigmaX=2.8, sigmaY=2.2)[
            :, pad_th:-pad_th
        ]
        b_loc = cv2.GaussianBlur(np.pad(b_p, ((0, 0), (pad_th, pad_th)), mode="wrap"), (0, 0), sigmaX=2.8, sigmaY=2.2)[
            :, pad_th:-pad_th
        ]
        a_loc = cv2.GaussianBlur(np.pad(a_p, ((0, 0), (pad_th, pad_th)), mode="wrap"), (0, 0), sigmaX=2.8, sigmaY=2.2)[
            :, pad_th:-pad_th
        ]
        rb_loc = cv2.GaussianBlur(np.pad(rb_p, ((0, 0), (pad_th, pad_th)), mode="wrap"), (0, 0), sigmaX=2.4, sigmaY=2.0)[
            :, pad_th:-pad_th
        ]

        spec_white = (L_p > np.maximum(L_q92_s[:, None] + 0.085, 0.72)) | (
            L_loc > np.maximum(L_q92_s[:, None] + 0.065, 0.66)
        )
        spec_cyan = (
            (L_loc > L_med_s[:, None] + 0.050)
            & (b_loc < np.minimum(b_q10_s[:, None] - 0.012, b_med_s[:, None] - 0.024))
        ) | (
            (u_grid < 0.32)
            & (L_p > L_q92_s[:, None] + 0.048)
            & (b_p < b_med_s[:, None] - 0.018)
        )
        upper_hem = np.sin(th_grid) < 0.08
        dark_upper = upper_hem & ((L_loc < L_q08_s[:, None] - 0.045) | (L_p < L_q08_s[:, None] - 0.072))
        lid_cap_zone = (u_grid >= 0.20) & ((np.abs(np.sin(th_grid)) > 0.30) | (u_grid > 0.74))
        overhanging_lid_skin = lid_cap_zone & (
            ((rb_loc - rb_med_s[:, None]) > 0.11)
            | ((rb_p - rb_med_s[:, None]) > 0.14)
            | ((a_loc - a_med_s[:, None]) > 0.030)
        )

        occ_bool = spec_white | spec_cyan | dark_upper | overhanging_lid_skin
        occ_frac = float(occ_bool.mean())

        occ_u8 = occ_bool.astype(np.uint8) * 255
        occ_pad = np.pad(occ_u8, ((0, 0), (pad_th, pad_th)), mode="wrap")
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 7))
        occ_dil = cv2.dilate(occ_pad, k_dil)
        w_occ_blur = cv2.GaussianBlur(occ_dil.astype(np.float32) / 255.0, (0, 0), sigmaX=7.5, sigmaY=3.5)[
            :, pad_th:-pad_th
        ]
        w_occ = _quintic_smoothstep_f32(0.08, 0.62, w_occ_blur)
        clean_w = _quintic_smoothstep_f32(0.55, 0.06, w_occ_blur)

        env_L = cv2.GaussianBlur(np.pad(L_p, ((0, 0), (pad_th, pad_th)), mode="wrap"), (0, 0), sigmaX=22.0, sigmaY=6.0)[
            :, pad_th:-pad_th
        ]
        env_a = cv2.GaussianBlur(np.pad(a_p, ((0, 0), (pad_th, pad_th)), mode="wrap"), (0, 0), sigmaX=22.0, sigmaY=6.0)[
            :, pad_th:-pad_th
        ]
        env_b = cv2.GaussianBlur(np.pad(b_p, ((0, 0), (pad_th, pad_th)), mode="wrap"), (0, 0), sigmaX=22.0, sigmaY=6.0)[
            :, pad_th:-pad_th
        ]
        src_ok = polar_ok.copy()
        src_ok[..., 0] = np.clip(L_p + np.clip(L_med_s[:, None] - env_L, -0.08, 0.08), 0.0, 1.0)
        src_ok[..., 1] = a_p + np.clip(a_med_s[:, None] - env_a, -0.025, 0.025)
        src_ok[..., 2] = b_p + np.clip(b_med_s[:, None] - env_b, -0.025, 0.025)
        src_harm_rgb = _oklab_to_rgb(src_ok)

        # C2-smooth priority-cascaded donor synthesis including +/-90 deg (`rot90`, `rot270`) so 12/6-o'clock
        # outer limbus (`u > 0.88`) receives crisp horizontal 3/9-o'clock stroma fibers instead of smooth fallback!
        th_idx = np.arange(n_th, dtype=np.int32)
        h_mirror = (-th_idx) % n_th
        v_mirror = (n_th // 2 - th_idx) % n_th
        rot180 = (th_idx + n_th // 2) % n_th
        rot90 = (th_idx + n_th // 4) % n_th
        rot270 = (th_idx + (3 * n_th) // 4) % n_th
        rot120 = (th_idx + n_th // 3) % n_th
        rot240 = (th_idx + (2 * n_th) // 3) % n_th

        donor_acc = np.zeros_like(polar_rgb)
        rem_w = np.ones((n_r, n_th), dtype=np.float32)
        for cand in (h_mirror, v_mirror, rot180, rot90, rot270, rot120, rot240):
            cw = clean_w[:, cand]
            take_w = rem_w * cw
            donor_acc += take_w[..., None] * src_harm_rgb[:, cand]
            rem_w *= 1.0 - cw

        fallback_frac = float(rem_w.mean())
        fallback_ok = np.stack(
            [
                np.broadcast_to(L_med_s[:, None], (n_r, n_th)),
                np.broadcast_to(a_med_s[:, None], (n_r, n_th)),
                np.broadcast_to(b_med_s[:, None], (n_r, n_th)),
            ],
            axis=-1,
        ).astype(np.float32)
        fallback_rgb = _oklab_to_rgb(fallback_ok)
        donor_rgb = np.clip(donor_acc + rem_w[..., None] * fallback_rgb, 0.0, 1.0).astype(np.float32)

        clean_polar_rgb = np.clip(
            polar_rgb * (1.0 - w_occ[..., None]) + donor_rgb * w_occ[..., None], 0.0, 1.0
        ).astype(np.float32)
        c_ok = _rgb_to_oklab(clean_polar_rgb)
        c_pad = np.pad(c_ok[..., 0], ((0, 0), (pad_th, pad_th)), mode="wrap")
        c_lp = cv2.GaussianBlur(c_pad, (0, 0), sigmaX=32.0, sigmaY=6.0)[:, pad_th:-pad_th]
        upper_lift = np.clip(L_med_s[:, None] - c_lp, 0.0, 0.09) * np.clip(-np.sin(th_grid), 0.0, 1.0)
        c_ok[..., 0] = np.clip(c_ok[..., 0] + 0.60 * upper_lift, 0.0, 1.0)
        clean_polar_rgb = _oklab_to_rgb(c_ok)

        iris_r_uv = 0.335
        rho = r_pupil / max(r_iris, 1.0)
        pupil_uv = float(np.clip(rho * iris_r_uv * 0.94, 0.074, 0.096)) if pupil_refit else 0.086
        rho_inner_disc = max(0.14, (pupil_uv - 0.007) / iris_r_uv)

        yy_c, xx_c = np.mgrid[0:512, 0:512].astype(np.float32)
        dx_c = (xx_c - 255.5) / 255.0
        dy_c = (yy_c - 255.5) / 255.0
        r_c = np.clip(np.hypot(dx_c, dy_c), 0.0, 1.0)
        th_c = np.arctan2(dy_c, dx_c)
        u_c = np.clip((r_c - rho_inner_disc) / max(1.0 - rho_inner_disc, 1e-4), 0.0, 1.0)
        map_r = (u_c * (n_r - 1)).astype(np.float32)
        map_th = (((th_c + math.pi) / (2.0 * math.pi)) * n_th).astype(np.float32)
        clean_polar_wrap = np.concatenate([clean_polar_rgb, clean_polar_rgb[:, :2, :]], axis=1)
        iris_clean = cv2.remap(clean_polar_wrap, map_th, map_r, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        u = (xx / (size - 1)) * 2.0 - 1.0
        v = (yy / (size - 1)) * 2.0 - 1.0
        r = np.hypot(u, v)

        sclera = _build_cc0_vascular_sclera(size)
        ir_lin = srgb_to_linear(iris_clean)
        ir_lum = (0.2126 * ir_lin[..., 0] + 0.7152 * ir_lin[..., 1] + 0.0722 * ir_lin[..., 2])[..., None]
        ir_lin = np.clip((ir_lum + (ir_lin - ir_lum) * 1.16) * 1.18, 0.0, 1.0)
        iris_rich = _apply_cc0_iris_micro_crypts(np.clip(linear_to_srgb(ir_lin), 0.0, 1.0), strength=0.26)

        iris_diam_px = round(size * iris_r_uv)
        iris_resized = cv2.resize(iris_rich, (iris_diam_px, iris_diam_px), interpolation=cv2.INTER_AREA)
        canvas = sclera.copy()
        c0 = (size - iris_diam_px) // 2
        canvas[c0 : c0 + iris_diam_px, c0 : c0 + iris_diam_px] = iris_resized

        iris_alpha = np.clip((iris_r_uv - r) / 0.014, 0.0, 1.0)[..., None]
        out = sclera * (1.0 - iris_alpha) + canvas * iris_alpha
        limbal = np.exp(-((r - (iris_r_uv - 0.014)) / 0.015) ** 2)[..., None]
        out *= 1.0 - 0.46 * limbal

        pupil_w = _quintic_smoothstep_f32(pupil_uv + 0.007, pupil_uv - 0.007, r)[..., None]
        pupil_col = np.array([0.010, 0.011, 0.015], dtype=np.float32)
        out = out * (1.0 - pupil_w) + pupil_col * pupil_w

        periph_vig = np.clip((r - 0.68) / 0.32, 0.0, 1.0) ** 1.6
        out *= 1.0 - 0.05 * periph_vig[..., None]
        out_clamped = np.clip(out, 0.0, 1.0).astype(np.float32)
        if return_diag:
            return out_clamped, {
                "mode": "polar_v2",
                "loc": {k: round(float(val), 4) for k, val in loc.items()},
                "occluded_polar_frac": round(occ_frac, 4),
                "fallback_donor_frac": round(fallback_frac, 5),
                "pupil_uv": round(pupil_uv, 4),
                "r_in_px": round(r_in, 2),
                "r_out_px": round(r_out, 2),
            }
        return out_clamped

    loc = locate_iris_pupil_and_limbus(img)
    cx = float(loc["cx"])
    cy = float(loc["cy"])
    r_pupil = float(loc["r_pupil"])
    r_iris = float(loc["r_iris"])
    pupil_refit = bool(loc.get("confidence", 0.0) > 0.0)

    # 3. Crop tight square centered on pupil with exact radius = r_iris (zero sclera/eyelid bleed!)
    half = max(4, round(r_iris * 0.99))
    ix0, ix1 = max(0, round(cx) - half), min(w, round(cx) + half)
    iy0, iy1 = max(0, round(cy) - half), min(h, round(cy) + half)
    iris_crop = cv2.resize(img[iy0:iy1, ix0:ix1], (512, 512), interpolation=cv2.INTER_LANCZOS4)

    # 4. Inpaint bright catchlight glare spots inside the iris/pupil crop (W-405: relative threshold
    #    + low-saturation guard + area cap so pale grey/blue irises preserve real fiber detail!)
    iris_u8 = (np.clip(iris_crop, 0.0, 1.0) * 255.0).astype(np.uint8)
    g_crop = cv2.cvtColor(iris_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv_crop = cv2.cvtColor(iris_u8, cv2.COLOR_RGB2HSV)
    sat_crop = hsv_crop[..., 1].astype(np.float32) / 255.0
    yy_g, xx_g = np.mgrid[0:512, 0:512].astype(np.float32)
    r_g = np.sqrt(((xx_g - 255.5) / 255.5) ** 2 + ((yy_g - 255.5) / 255.5) ** 2)
    iris_annulus = (r_g >= 0.28) & (r_g <= 0.92)
    ann_vals = g_crop[iris_annulus]
    med_g = float(np.median(ann_vals)) if ann_vals.size else 120.0
    mad_g = float(np.median(np.abs(ann_vals - med_g))) if ann_vals.size else 15.0
    rel_thr = max(175.0, min(238.0, med_g + 2.6 * max(mad_g * 1.4826, 11.0)))
    inner_glare_thr = max(138.0, min(200.0, med_g + 1.6 * max(mad_g * 1.4826, 10.0)))
    glare_bool = (
        ((g_crop > rel_thr) & (sat_crop < 0.34))
        | ((r_g < 0.44) & (g_crop > inner_glare_thr) & (sat_crop < 0.36))
        | (g_crop > 244.0)
    )
    # Never wipe out >18% of the iris crop on ultra-pale irises
    if glare_bool.any() and float(glare_bool.mean()) <= 0.18:
        glare = glare_bool.astype(np.uint8) * 255
        glare = cv2.dilate(glare, np.ones((11, 11), np.uint8))
        iris_crop = cv2.inpaint(iris_u8, glare, 13, cv2.INPAINT_TELEA).astype(np.float32) / 255.0

    # 5. Mirror unshadowed lower iris fibers onto upper-eyelid-shadowed top 32% ONLY when upper shadow is present
    yy_i = np.linspace(-1.0, 1.0, 512, dtype=np.float32)[:, None]
    flipped = iris_crop[::-1, :, :]
    lum_i = 0.2126 * iris_crop[..., 0] + 0.7152 * iris_crop[..., 1] + 0.0722 * iris_crop[..., 2]
    upper_ann = iris_annulus & (yy_i < -0.25)
    lower_ann = iris_annulus & (yy_i > 0.25)
    hi_med = float(np.median(lum_i[upper_ann])) if np.any(upper_ann) else 0.0
    lo_med = float(np.median(lum_i[lower_ann])) if np.any(lower_ann) else 0.0
    shadow_ratio = float(np.clip((lo_med - hi_med) / max(lo_med, 0.08) * 2.2, 0.0, 1.0)) if lo_med > hi_med else 0.0
    top_shadow_blend = (np.clip((-yy_i - 0.14) / 0.32, 0.0, 1.0) * shadow_ratio)[..., None]
    iris_clean = iris_crop * (1.0 - top_shadow_blend) + flipped * top_shadow_blend

    # 6. Composite cleanly at exact anatomical 11.7 mm human iris radius (r = 0.335 in [-1..+1] == 0.1675 in [0..1] UV!)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0
    v = (yy / (size - 1)) * 2.0 - 1.0
    r = np.sqrt(u * u + v * v)

    # R04.1: Photorealistic CC0 vascular moist ivory sclera (replaces flat uniform bone-white!)
    sclera = _build_cc0_vascular_sclera(size)

    # R04.1: Preserve radiometrically faithful source iris luminance & hue (no 0.56x darkening crush!)
    # and enhance crisp microscopic radial stroma detail via pure-luminance CC0 crypt transfer.
    ir_lin = srgb_to_linear(iris_clean)
    ir_lum = (0.2126 * ir_lin[..., 0] + 0.7152 * ir_lin[..., 1] + 0.0722 * ir_lin[..., 2])[..., None]
    ir_lin = np.clip((ir_lum + (ir_lin - ir_lum) * 1.18) * 1.22, 0.0, 1.0)
    iris_rich = _apply_cc0_iris_micro_crypts(np.clip(linear_to_srgb(ir_lin), 0.0, 1.0), strength=0.26)

    iris_r_uv = 0.335
    iris_diam_px = round(size * iris_r_uv)
    iris_resized = cv2.resize(iris_rich, (iris_diam_px, iris_diam_px), interpolation=cv2.INTER_AREA)
    canvas = sclera.copy()
    c0 = (size - iris_diam_px) // 2
    canvas[c0 : c0 + iris_diam_px, c0 : c0 + iris_diam_px] = iris_resized

    # Crisp natural dark limbal ring & smooth blend into sclera at r = 0.335
    iris_alpha = np.clip((iris_r_uv - r) / 0.014, 0.0, 1.0)[..., None]
    out = sclera * (1.0 - iris_alpha) + canvas * iris_alpha
    limbal = np.exp(-((r - (iris_r_uv - 0.014)) / 0.015) ** 2)[..., None]
    out *= (1.0 - 0.46 * limbal)

    # R04.1 compact physical bright-light pupil core (0.088 in [-1..+1] = 26% of iris radius = 0.044 in [0..1] UV),
    # leaving the live WebGPU pupil slider free to dilate cleanly across [20%..40%] without fighting an oversized baked black hole!
    rho = r_pupil / max(r_iris, 1.0)
    pupil_uv = float(np.clip(rho * iris_r_uv * 0.92, 0.072, 0.094)) if pupil_refit else 0.086
    pupil_w = np.clip((pupil_uv - r) / 0.012, 0.0, 1.0)[..., None]
    pupil_col = np.array([0.010, 0.011, 0.015], dtype=np.float32)
    out = out * (1.0 - pupil_w) + pupil_col * pupil_w

    # W-405: Do NOT bake permanent heavy upper/lower eyelid shadows into iris_albedo.png — they rotate
    # unnaturally with eye gaze! Dynamic eyelid contact shadows come from eye_occlusion + real eyelids (G06).
    # Keep only a delicate 5% radial periphery vignette near the far scleral equator.
    periph_vig = np.clip((r - 0.68) / 0.32, 0.0, 1.0) ** 1.6
    out *= (1.0 - 0.05 * periph_vig[..., None])
    out_legacy = np.clip(out, 0.0, 1.0)
    if return_diag:
        return out_legacy, {
            "mode": "legacy_a08_5",
            "loc": {k: round(float(val), 4) for k, val in loc.items()},
            "pupil_uv": round(pupil_uv, 4),
        }
    return out_legacy


def synthesize_iris_from_portrait(
    front_image_path: str | Path,
    landmarks_path: str | Path | None = None,
    *,
    size: int = 1024,
) -> np.ndarray:
    """G06 fallback: sample iris color from the front portrait's MediaPipe iris landmarks (468..477) and
    synthesize a photorealistic radial iris + dark limbal ring + jet-black pupil + subtle vascular sclera."""
    img = np.asarray(Image.open(front_image_path).convert("RGB"), dtype=np.float32) / 255.0
    ih, iw = img.shape[:2]

    # Default warm hazel-brown iris if landmarks unavailable
    iris_rgb = np.array([0.28, 0.21, 0.14], dtype=np.float32)
    if landmarks_path is not None and Path(landmarks_path).exists():
        lm = np.load(landmarks_path)
        if len(lm) >= 478:
            pts = lm[468:478, :2].copy()
            if float(pts.max()) <= 1.5:
                pts[:, 0] *= iw
                pts[:, 1] *= ih
            samples = []
            for px, py in pts:
                ix, iy = round(float(px)), round(float(py))
                patch = img[max(0, iy - 4) : min(ih, iy + 5), max(0, ix - 4) : min(iw, ix + 5)]
                if patch.size:
                    flat = patch.reshape(-1, 3)
                    lum = 0.2126 * flat[:, 0] + 0.7152 * flat[:, 1] + 0.0722 * flat[:, 2]
                    # Reject specular catchlights (>0.72) and pure-black pupil core (<0.07)
                    valid = (lum >= 0.07) & (lum <= 0.68)
                    if np.any(valid):
                        samples.append(flat[valid])
            if samples:
                all_s = np.concatenate(samples, axis=0)
                med = np.median(all_s, axis=0).astype(np.float32)
                # Ensure physically plausible luminous iris [0.18..0.52] so eyes never collapse into black discs
                lum_m = float(0.2126 * med[0] + 0.7152 * med[1] + 0.0722 * med[2])
                if lum_m > 0.52:
                    med = med * (0.46 / max(lum_m, 1e-4))
                elif lum_m < 0.18:
                    med = np.clip(med * (0.22 / max(lum_m, 1e-4)), 0.08, 0.52)
                iris_rgb = np.clip(med, 0.08, 0.58)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0
    v = (yy / (size - 1)) * 2.0 - 1.0
    r = np.sqrt(u * u + v * v)
    theta = np.arctan2(v, u)

    sclera = _build_cc0_vascular_sclera(size)

    # Procedural radial iris fibers + collarette + CC0 microscopic crypts
    fibers = (
        0.55 * np.sin(theta * 42.0 + r * 18.0)
        + 0.30 * np.sin(theta * 89.0 - r * 32.0)
        + 0.15 * np.cos(theta * 147.0 + np.sin(r * 40.0))
    )
    collarette = np.exp(-((r - 0.205) / 0.032) ** 2)
    iris_field = iris_rgb[None, None, :] * (0.88 + 0.20 * fibers[..., None] + 0.18 * collarette[..., None])
    iris_field[..., 0] += 0.035 * collarette
    iris_field[..., 1] += 0.022 * collarette
    iris_field = np.clip(iris_field, 0.04, 0.78)

    iris_r_uv = 0.335
    iris_diam_px = round(size * iris_r_uv)
    c0 = (size - iris_diam_px) // 2
    iris_patch = iris_field[c0 : c0 + iris_diam_px, c0 : c0 + iris_diam_px]
    iris_patch = _apply_cc0_iris_micro_crypts(iris_patch, strength=0.32)
    iris_field[c0 : c0 + iris_diam_px, c0 : c0 + iris_diam_px] = iris_patch

    iris_alpha = np.clip((iris_r_uv - r) / 0.014, 0.0, 1.0)[..., None]
    out = sclera * (1.0 - iris_alpha) + iris_field * iris_alpha
    # Crisp dark limbal ring at outer iris perimeter
    limbal = np.exp(-((r - (iris_r_uv - 0.014)) / 0.015) ** 2)[..., None]
    out *= (1.0 - 0.48 * limbal)
    # Compact bright-light jet-black pupil core (0.086 in [-1..+1] == 25.7% of iris radius)
    pupil_uv = 0.086
    pupil_w = np.clip((pupil_uv - r) / 0.012, 0.0, 1.0)[..., None]
    out = out * (1.0 - pupil_w) + np.array([0.010, 0.011, 0.015], dtype=np.float32) * pupil_w
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def run_bake_skin_pbr(
    manifest: BaseTopologyManifest,
    audit: IngestAudit,
    face_fit_dir: str | Path,
    params: SkinParams,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Execute Stage 3 SkinGen-style 4K PBR baking and apply textures to the fitted character GLB."""
    return _run_bake_skin_pbr_impl(manifest, audit, face_fit_dir, params, out_dir)


def _run_bake_skin_pbr_impl(
    manifest: BaseTopologyManifest,
    audit: IngestAudit,
    face_fit_dir: str | Path,
    params: SkinParams,
    out_dir: str | Path,
    *,
    _ablation_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Internal implementation of Stage 3 PBR baking supporting isolated evidence ablations."""
    ov = dict(_ablation_overrides or {})
    iris_mode = str(ov.get("iris_mode", "polar_v2"))
    relief_mode = str(ov.get("relief_mode", "metric_v2"))
    vermilion_mode = str(ov.get("vermilion_mode", "vermilion_v2"))
    periorbital_c2_enabled = bool(ov.get("periorbital_c2", True))
    delight_mode = str(ov.get("delight_mode", "chroma_pigment_v2"))
    pigment_preserve_enabled = bool(ov.get("pigment_preserve", True))
    fit_dir = Path(face_fit_dir).resolve()
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    fitted_npz = fit_dir / "face_fitted.npz"
    cameras_json = fit_dir / "cameras.json"
    fit_blend = fit_dir / "face_fitted.blend"

    data = np.load(fitted_npz)
    verts = data["verts"].astype(np.float32)
    faces = data["faces"].astype(np.int64)
    tri_uvs = data["tri_uvs"].astype(np.float32)
    head_weight = data["head_weight"].astype(np.float32)
    head_weight_pipeline = (
        data["head_weight_pipeline"].astype(np.float32)
        if "head_weight_pipeline" in data
        else head_weight
    )

    cameras = json.loads(cameras_json.read_text(encoding="utf-8"))
    tex_size = int(params.texture_size)

    # Load landmark map for geometry-guided mask refinement & bald-head albedo finish
    landmark_map = None
    if manifest.landmark_map_path and Path(manifest.landmark_map_path).exists():
        landmark_map = json.loads(Path(manifest.landmark_map_path).read_text(encoding="utf-8"))
    else:
        can_lm_p = Path(__file__).resolve().parents[3] / "assets" / "landmark_map_mpfb2_hd_canonical.json"
        if can_lm_p.exists() and manifest.adapter_id == "mpfb2_hd_v1":
            can_lm = json.loads(can_lm_p.read_text(encoding="utf-8"))
            if can_lm.get("face_idx") and max(can_lm["face_idx"]) < len(faces):
                landmark_map = can_lm

    # 0. Geometry-guided refinement of ingest skin/hair masks (immutable `00_ingest/` — outputs go to `03_skin/refined_masks/`)
    from moppet.skin.mask_refine import (
        refine_head_masks_with_geometry,
        resolve_refined_or_ingest_masks_dir,
    )

    refined_masks_root = out_path / "refined_masks"
    mask_refine_report: dict[str, Any] | None = None
    if bool(getattr(params, "refine_masks_with_geometry", True)) and landmark_map is not None:
        mask_refine_report = refine_head_masks_with_geometry(
            audit,
            cameras,
            verts,
            faces,
            head_weight_pipeline,
            landmark_map,
            diag_out_path=out_path / "diag_masks_refined.jpg",
            out_masks_root=refined_masks_root,
        )
        if mask_refine_report and not mask_refine_report.get("skipped") and mask_refine_report.get("refined_masks_dirs"):
            refined_masks_root.mkdir(parents=True, exist_ok=True)
            (refined_masks_root / "origin_manifest.json").write_text(
                json.dumps(
                    {
                        "front_model_view": mask_refine_report.get("front_model_view"),
                        "refined_masks_root": str(refined_masks_root),
                        "refined_masks_dirs": mask_refine_report.get("refined_masks_dirs", {}),
                        "origin_mask_sha256": mask_refine_report.get("origin_mask_sha256", {}),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    # 1. Rasterize UV world-pos & world-normal maps + complete full-mesh UV island mask & C2 collar weight
    uv_pos, uv_norm, uv_hw, uv_valid = rasterize_uv_geometry(verts, faces, tri_uvs, head_weight, tex_size)
    texel_pitch_info = compute_head_texel_pitch_mm(verts, faces, tri_uvs, head_weight, tex_size)
    body_tri_mask = head_weight[faces].max(axis=1) <= 0.005
    uv_island_valid = rasterize_full_mesh_uv_island_mask(tri_uvs, tex_size, uv_valid, body_tri_mask=body_tri_mask)
    w_collar = build_smooth_collar_head_weight(uv_hw, uv_valid, uv_island_valid, tex_size)

    # Load UV masks from BaseTopologyManifest
    def _load_uv_mask(p: str | None, channels: int = 1) -> np.ndarray:
        if p and Path(p).exists():
            flag = cv2.IMREAD_COLOR if channels == 3 else cv2.IMREAD_GRAYSCALE
            m = cv2.imread(str(p), flag)
            if m is not None:
                if channels == 3:
                    m = cv2.cvtColor(m, cv2.COLOR_BGR2RGB)
                return cv2.resize(m, (tex_size, tex_size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return np.zeros((tex_size, tex_size, channels) if channels > 1 else (tex_size, tex_size), dtype=np.float32)

    front_lock = _load_uv_mask(manifest.front_lock_mask_path, 1)
    cavity_mask = _load_uv_mask(manifest.cavity_uv_mask_path, 1)
    zone_mask = _load_uv_mask(manifest.skin_zone_mask_path, 3)  # R=T-zone, G=lips, B=eyelids

    # 2. Prepare de-lit views + per-view depth z-buffers (512px z-buffer is fast & sub-mm accurate)
    def _is_non_head(name: str) -> bool:
        lo = name.lower()
        return lo.startswith(("02-", "04-", "05-", "06-")) or any(
            t in lo for t in ("body", "standing", "leaving", " - copy", "eye", "iris", "hand", "palm", "nail", "teeth")
        )

    # Deduplicate per angle kind (preferring clean turnaround '03-01' front over '01-master' so two different
    # AI front portraits never double-layer or bake cheek-covering hair onto skin!)
    has_calibrated_head = any(
        c.get("method") in ("pnp_landmarks", "profile_calibrated", "known_camera", "silhouette_orbit+landmarks") and not _is_non_head(n)
        for n, c in cameras.items()
    )
    selected_by_kind: dict[str, tuple[int, str, dict[str, Any]]] = {}
    for cname, cam in cameras.items():
        if _is_non_head(cname):
            continue
        kind = cam["kind"]
        if kind not in ("front", "three_quarter_left", "three_quarter_right", "profile_left", "profile_right"):
            continue
        if has_calibrated_head and cam.get("method") == "canonical_portrait":
            continue
        lo = cname.lower()
        # Rank candidates: 03-0x turnaround head views beat 01-master; calibrated PnP/profile beats fallback
        prio = 0
        if lo.startswith("03-"):
            prio += 10
        if cam.get("method") in ("pnp_landmarks", "known_camera", "profile_calibrated", "silhouette_orbit+landmarks"):
            prio += 5
        if kind not in selected_by_kind or prio > selected_by_kind[kind][0]:
            selected_by_kind[kind] = (prio, cname, cam)

    # Sort front first so secondary views can be Lab color-matched to the primary front view
    ordered_cams = sorted(selected_by_kind.values(), key=lambda x: (0 if x[2]["kind"] == "front" else 1, x[1]))

    # R02.1 Apache-2.0 Marigold V2 Albedo delighting (batched once on CUDA RTX 4090, with content-addressed SHA-256 cache!)
    marigold_v2_albedos: dict[str, np.ndarray] = {}
    if bool(getattr(params, "use_marigold_v2_delight", True)):
        import hashlib as _hashlib

        from moppet.skin.marigold_v2_delight import (
            is_marigold_v2_available,
            run_marigold_v2_albedo_batch,
        )

        shared_m2_cache = Path(__file__).resolve().parents[3] / "quality" / "aaa2027" / ".cache" / "marigold_v2"
        shared_m2_cache.mkdir(parents=True, exist_ok=True)
        pending_m2: list[tuple[str, np.ndarray, Path]] = []
        for _, cname, cam in ordered_cams:
            # Keep read-only cache lookup anchored to original ingest_masks_dir.parent so existing caches hit,
            # while NEVER writing back into `00_ingest/` on disk.
            cache_p = (Path(cam["masks_dir"]).parent / "marigold_v2_albedo.png") if cam.get("masks_dir") else None
            src_img_p = Path(cam["image_path"])
            src_sha = _hashlib.sha256(src_img_p.read_bytes()).hexdigest()
            sha_cache_p = shared_m2_cache / f"{src_sha}.png"
            if cache_p is not None and cache_p.exists():
                marigold_v2_albedos[cname] = np.asarray(Image.open(cache_p).convert("RGB"), dtype=np.float32) / 255.0
            elif sha_cache_p.exists():
                marigold_v2_albedos[cname] = np.asarray(Image.open(sha_cache_p).convert("RGB"), dtype=np.float32) / 255.0
            else:
                raw_u8 = np.asarray(Image.open(src_img_p).convert("RGB"), dtype=np.uint8)
                pending_m2.append((cname, raw_u8, sha_cache_p))
        if pending_m2 and is_marigold_v2_available():
            try:
                m2_outs = run_marigold_v2_albedo_batch(
                    [item[1] for item in pending_m2],
                    max_side=1024,
                    preserve_high_freq_detail=0.60,
                )
                for (cname, _, sha_cache_p), alb_m2 in zip(pending_m2, m2_outs):
                    marigold_v2_albedos[cname] = alb_m2
                    alb_u8 = Image.fromarray(np.clip(alb_m2 * 255.0, 0, 255).astype(np.uint8))
                    alb_u8.save(sha_cache_p)
            except (OSError, RuntimeError, ValueError, ImportError) as _m2e:
                print(f"[bake_skin_pbr] Marigold V2 delighting fallback ({type(_m2e).__name__}: {_m2e})", flush=True)
            finally:
                from moppet.skin.marigold_v2_delight import unload_marigold_v2_model

                unload_marigold_v2_model()

    def _resolve_view_mask(rdir: Path | None, idir: Path | None, fname: str) -> Path | None:
        if rdir is not None and (rdir / fname).exists():
            return rdir / fname
        if idir is not None and (idir / fname).exists():
            return idir / fname
        return None

    proj_views: list[dict[str, Any]] = []
    primary_front_rgb: np.ndarray | None = None
    primary_front_skin: np.ndarray | None = None
    for _, cname, cam in ordered_cams:
        img_rgb = np.array(Image.open(cam["image_path"]).convert("RGB"), dtype=np.float32) / 255.0
        ih, iw = img_rgb.shape[:2]

        # Apache-2.0 Marigold V2 delighted albedo when available (NEVER uses quarantined OpenRAIL v1.1 roughness!)
        iid_alb = marigold_v2_albedos.get(cname)
        if iid_alb is not None and iid_alb.shape[:2] != (ih, iw):
            iid_alb = cv2.resize(iid_alb, (iw, ih), interpolation=cv2.INTER_LANCZOS4)
        iid_rgh = None

        skin_m = hair_m = shirt_m = fg_m = None
        ingest_mdir = Path(cam["masks_dir"]) if cam.get("masks_dir") else None
        refined_mdir = resolve_refined_or_ingest_masks_dir(cname, ingest_mdir, out_path)

        if refined_mdir is not None or ingest_mdir is not None:
            sp = _resolve_view_mask(refined_mdir, ingest_mdir, "skin.png")
            hp = _resolve_view_mask(refined_mdir, ingest_mdir, "hair.png")
            shp = _resolve_view_mask(refined_mdir, ingest_mdir, "shirt.png")
            fgp = _resolve_view_mask(refined_mdir, ingest_mdir, "head_silhouette.png") or _resolve_view_mask(
                refined_mdir, ingest_mdir, "person_silhouette.png"
            )
            if sp is not None:
                skin_m = cv2.imread(str(sp), cv2.IMREAD_GRAYSCALE)
            if hp is not None:
                hair_m = cv2.imread(str(hp), cv2.IMREAD_GRAYSCALE)
            if shp is not None:
                shirt_m = cv2.imread(str(shp), cv2.IMREAD_GRAYSCALE)
            if fgp is not None:
                fg_m = cv2.imread(str(fgp), cv2.IMREAD_GRAYSCALE)

        # Estimate flat studio backdrop RGB from image corners (guards against grey backdrop bleeding onto forehead/neck)
        cw_b = max(8, min(ih, iw) // 24)
        corners = np.concatenate(
            [
                img_rgb[:cw_b, :cw_b].reshape(-1, 3),
                img_rgb[:cw_b, -cw_b:].reshape(-1, 3),
                img_rgb[-cw_b:, :cw_b].reshape(-1, 3),
                img_rgb[-cw_b:, -cw_b:].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_rgb = np.median(corners, axis=0).astype(np.float32) if float(np.std(corners)) < 0.12 else None

        raw_obs_rgb = None
        if iid_alb is not None:
            # Blend Marigold V2 delighted albedo directly with ratio-delighted photo so shadows & specular
            # highlights are cleanly removed while preserving razor-sharp skin pores and true identity hue!
            ratio_alb = ratio_delight_image(
                img_rgb,
                iid_alb,
                skin_m,
                strength=params.delight_strength,
                blur_sigma_px=params.delight_blur_sigma_px,
                specular_suppress=params.specular_suppress,
            )
            raw_obs_rgb = ratio_alb.copy()
            if delight_mode == "chroma_pigment_v2":
                # Frequency-separated OKLab blend: Marigold V2 removes broad cast shadows & speculars while
                # anchoring diffuse chroma & high-frequency pigment (freckles, eyeshadow) on ratio-delighted photo.
                if skin_m is not None and (skin_m > 127).sum() > 250:
                    sm_b = skin_m > 127
                    r_med = np.median(ratio_alb[sm_b], axis=0)
                    m_med = np.median(iid_alb[sm_b], axis=0)
                    gain_m2 = np.clip(r_med / np.maximum(m_med, 0.05), 0.72, 1.38).astype(np.float32)
                    m2_cal = np.clip(iid_alb * gain_m2[None, None, :], 0.0, 1.0)
                else:
                    m2_cal = iid_alb
                lab_m2 = _rgb_to_oklab(m2_cal)
                lab_ra = _rgb_to_oklab(ratio_alb)
                sig_sep = max(10.0, float(max(ih, iw)) * 0.016)
                ra_l_lp = cv2.GaussianBlur(lab_ra[..., 0], (0, 0), sigmaX=sig_sep)
                ra_l_hf = lab_ra[..., 0] - ra_l_lp
                # Attenuate positive desaturated specular spikes in high-frequency detail, preserve dark freckles
                ra_c = np.hypot(lab_ra[..., 1], lab_ra[..., 2])
                pos_spec = np.clip(ra_l_hf, 0.0, 1.0) * (1.0 - _quintic_smoothstep_f32(0.015, 0.045, ra_c))
                hf_clean = ra_l_hf - 0.65 * pos_spec
                # Dampen cavity over-brightening where photo is genuinely dark in self-occluded concavities
                m2_l_lf = cv2.GaussianBlur(lab_m2[..., 0], (0, 0), sigmaX=max(2.0, sig_sep * 0.25))
                out_lab = np.empty_like(lab_m2)
                out_lab[..., 0] = np.clip(0.78 * m2_l_lf + 0.22 * ra_l_lp + 0.78 * hf_clean, 0.02, 0.99)
                out_lab[..., 1] = 0.22 * lab_m2[..., 1] + 0.78 * lab_ra[..., 1]
                out_lab[..., 2] = 0.22 * lab_m2[..., 2] + 0.78 * lab_ra[..., 2]
                delit_rgb = _oklab_to_rgb(out_lab)
            else:
                # Legacy A08.5 blend (retained only for isolated ablation comparison)
                if skin_m is not None and (skin_m > 127).sum() > 250:
                    sm_b = skin_m > 127
                    r_med = np.median(ratio_alb[sm_b], axis=0)
                    m_med = np.median(iid_alb[sm_b], axis=0)
                    target_med = 0.50 * m_med + 0.50 * r_med
                    gain_m2 = np.clip(target_med / np.maximum(m_med, 0.05), 0.78, 1.32).astype(np.float32)
                    m2_cal = np.clip(iid_alb * gain_m2[None, None, :], 0.0, 1.0)
                else:
                    m2_cal = iid_alb
                delit_rgb = np.clip(0.92 * m2_cal + 0.08 * ratio_alb, 0.0, 1.0).astype(np.float32)
        else:
            delit_rgb = ratio_delight_image(
                img_rgb,
                None,
                skin_m,
                strength=params.delight_strength,
                blur_sigma_px=params.delight_blur_sigma_px,
                specular_suppress=params.specular_suppress,
            )

        if cam["kind"] == "front":
            primary_front_rgb = delit_rgb
            primary_front_skin = skin_m
        elif primary_front_rgb is not None:
            delit_rgb = _color_match_view_lab(delit_rgb, primary_front_rgb, skin_m, primary_front_skin)
            if raw_obs_rgb is not None:
                raw_obs_rgb = _color_match_view_lab(raw_obs_rgb, primary_front_rgb, skin_m, primary_front_skin)

        # Headshot 2.0 / CC5 Eye-Aperture & Photo-Eyelash Suppression:
        # Mask out the photo eyeball + upper lash fringe BEFORE projecting onto eyelid skin UV so
        # ZERO painted-on eyelashes or sclera/iris pixels bake onto the skin behind our 3D eyelashes!
        lm_path = Path(cam["masks_dir"]).parent / "landmarks.npy" if cam.get("masks_dir") else None
        if lm_path is not None and lm_path.exists():
            lm2d = np.load(lm_path)
            if len(lm2d) >= 468:
                r_eye_idx = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
                l_eye_idx = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
                r_up_idx = [33, 246, 161, 160, 159, 158, 157, 173, 133]
                l_up_idx = [362, 398, 384, 385, 386, 387, 388, 466, 263]
                r_lo_idx = [33, 7, 163, 144, 145, 153, 154, 155, 133]
                l_lo_idx = [362, 382, 381, 380, 374, 373, 390, 249, 263]
                ipd_px = float(np.linalg.norm(lm2d[263] - lm2d[33]))
                # R04/A08.3 Clean bare-eyelid sclera/iris & upper/lower photo-lash suppression:
                # Mask the eyeball opening PLUS a wide upper lash band (~6.4% IPD, shifted slightly upward)
                # and lower lash line (~3.2% IPD) so ZERO winged mascara spokes bake onto eyelid skin!
                eye_poly = np.zeros((ih, iw), dtype=np.uint8)
                for poly_idx in (r_eye_idx, l_eye_idx):
                    pts_p = np.rint(lm2d[poly_idx]).astype(np.int32)
                    cv2.fillPoly(eye_poly, [pts_p], 255)
                lash_r_up = max(5, round(ipd_px * 0.064))
                lash_r_lo = max(3, round(ipd_px * 0.032))
                up_shift_px = max(1, round(ipd_px * 0.014))
                for up_idx in (r_up_idx, l_up_idx):
                    pts_u = np.rint(lm2d[up_idx]).astype(np.int32)
                    pts_u[:, 1] = np.clip(pts_u[:, 1] - up_shift_px, 0, ih - 1)
                    cv2.polylines(eye_poly, [pts_u], False, 255, thickness=lash_r_up)
                for lo_idx in (r_lo_idx, l_lo_idx):
                    pts_l = np.rint(lm2d[lo_idx]).astype(np.int32)
                    cv2.polylines(eye_poly, [pts_l], False, 255, thickness=lash_r_lo)
                eye_supp = cv2.dilate(eye_poly, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                if np.any(eye_supp > 0):
                    delit_u8 = np.clip(delit_rgb * 255.0, 0, 255).astype(np.uint8)
                    delit_inpainted = cv2.inpaint(delit_u8, eye_supp, 11, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
                    m_f = cv2.GaussianBlur(eye_supp.astype(np.float32) / 255.0, (0, 0), sigmaX=2.2)[..., None]
                    delit_rgb = delit_rgb * (1.0 - m_f) + delit_inpainted * m_f

        # Rasterize visibility z-buffer at 512px long side
        z_scale = 512.0 / max(ih, iw)
        zh, zw = max(64, round(ih * z_scale)), max(64, round(iw * z_scale))
        K_z = np.asarray(cam["K"], dtype=np.float64).copy()
        K_z[0, :] *= zw / float(iw)
        K_z[1, :] *= zh / float(ih)
        _, _, depth_buf = rasterize_zbuffer_np(
            verts, faces, K_z, np.asarray(cam["R"], dtype=np.float64), np.asarray(cam["t"], dtype=np.float64), zh, zw
        )

        proj_views.append(
            {
                "name": cname,
                "kind": cam["kind"],
                "K": cam["K"],
                "R": cam["R"],
                "t": cam["t"],
                "albedo": delit_rgb,
                "raw_albedo": raw_obs_rgb,
                "roughness": iid_rgh,
                "hair_mask": hair_m,
                "shirt_mask": shirt_m,
                "skin_mask": skin_m,
                "fg_mask": fg_m,
                "bg_rgb": bg_rgb,
                "depth_buf": depth_buf,
                "solve": cam.get("solve"),
            }
        )

    # 3. Project multi-view skin albedo & roughness
    albedo_rgb, _raw_rough, covered = project_multiview_skin_uv(
        uv_pos,
        uv_norm,
        uv_valid,
        proj_views,
        front_lock,
        cavity_mask,
        grazing_cutoff=params.grazing_cutoff,
        visibility_eps_m=params.visibility_eps_m,
        front_lock_boost=params.front_lock_boost,
        eyelid_lip_mask=np.maximum(zone_mask[..., 1], zone_mask[..., 2]),
        uv_hw=uv_hw,
        zone_mask=zone_mask,
        inpaint_backend=str(getattr(params, "inpaint_backend", "auto")),
        inpaint_detail_preserve=float(getattr(params, "inpaint_detail_preserve", 0.35)),
        dilate_iterations=int(getattr(params, "uv_dilate_iterations", 8)),
        uv_island_valid=uv_island_valid,
    )

    # W-408 (G04): Keep delighted skin albedo radiometrically faithful & relightable by default
    # (no baked AgX contrast/value darkening unless explicitly requested for legacy compatibility).
    if bool(getattr(params, "bake_agx_grade", False)):
        alb_lin = srgb_to_linear(albedo_rgb)
        lum_lin = (0.2126 * alb_lin[..., 0] + 0.7152 * alb_lin[..., 1] + 0.0722 * alb_lin[..., 2])[..., None]
        alb_lin = np.clip((lum_lin + (alb_lin - lum_lin) * 1.24) * 0.84, 0.0, 1.0)
        albedo_rgb = np.clip(linear_to_srgb(alb_lin), 0.0, 1.0).astype(np.float32)

    # Hermetically resolve CC0 Vitruvian asset root & SHA-256 provenance (zero unbounded walks or silent drops).
    cc0_prov = resolve_vitruvian_cc0_provenance()
    vit_png_dir: Path | None = Path(cc0_prov["png_dir"]) if cc0_prov["found"] and cc0_prov.get("png_dir") else None
    is_vit_adapter = "vitruvian" in str(getattr(manifest, "adapter_id", "")).lower()
    bake_warnings: list[dict[str, str]] = []
    if is_vit_adapter and (
        not cc0_prov["found"] or "Light_Skin_Color.1001.png" not in cc0_prov.get("files", {})
    ):
        if not bool(getattr(params, "allow_missing_cc0_prior", False)):
            raise FileNotFoundError(
                "ERR_MISSING_VITRUVIAN_CC0_PRIOR: Vitruvian adapter requires validated CC0 4-tile skin maps "
                f"(source={cc0_prov['source']}); set MOPPET_VITRUVIAN_DIR or allow_missing_cc0_prior=True."
            )
        bake_warnings.append(
            {
                "code": "WARN_VITRUVIAN_CC0_MISSING",
                "source": str(cc0_prov["source"]),
                "effect": "vitruvian_adapter_running_with_synthetic_body_prior_and_procedural_sclera",
            }
        )
    elif not cc0_prov["found"]:
        bake_warnings.append(
            {
                "code": "WARN_VITRUVIAN_CC0_MISSING",
                "source": str(cc0_prov["source"]),
                "effect": "using_procedural_sclera_and_skipping_cc0_iris_micro_crypts",
            }
        )

    vit_skin_rgb: np.ndarray | None = None
    if is_vit_adapter and vit_png_dir is not None:
        v_light = _pack_vitruvian_cc0_4tile_rgb(vit_png_dir, "Light_Skin_Color", tex_size)
        v_dark = _pack_vitruvian_cc0_4tile_rgb(vit_png_dir, "Dark_Skin_Color", tex_size)
        if v_light is not None and v_dark is not None:
            ref_m = covered & (uv_hw >= 0.35) & (zone_mask[..., 1] < 0.15) & (zone_mask[..., 2] < 0.15)
            ref_l = float(np.median(0.2126 * albedo_rgb[ref_m, 0] + 0.7152 * albedo_rgb[ref_m, 1] + 0.0722 * albedo_rgb[ref_m, 2])) if np.any(ref_m) else 0.52
            t_light = float(np.clip((ref_l - 0.18) / 0.42, 0.0, 1.0))
            vit_skin_rgb = (v_dark * (1.0 - t_light) + v_light * t_light).astype(np.float32)
            del v_light, v_dark
        elif v_light is not None:
            vit_skin_rgb = v_light
        elif v_dark is not None:
            vit_skin_rgb = v_dark

    # Save raw pipeline albedo backup & compact 512px UV geometry debug cache (for diagnostics & bald-finish inspection)
    def _save_png_atomic(arr_u8: np.ndarray, dest: Path) -> None:
        tmp = dest.with_suffix(".tmp.png")
        Image.fromarray(arr_u8).save(tmp)
        tmp.replace(dest)

    raw_albedo_path = out_path / "skin_albedo.pipeline.png"
    _save_png_atomic(np.clip(albedo_rgb * 255.0, 0, 255).astype(np.uint8), raw_albedo_path)
    obs_albedo_pre_finish = albedo_rgb.copy() if pigment_preserve_enabled else None
    dbg_s = min(512, tex_size)
    np.savez_compressed(
        out_path / "_bake_debug.npz",
        tex=np.int32(tex_size),
        covered_bits=np.packbits(covered.ravel().astype(np.uint8)),
        valid_bits=np.packbits(uv_valid.ravel().astype(np.uint8)),
        island_bits=np.packbits(uv_island_valid.ravel().astype(np.uint8)),
        pos=cv2.resize(uv_pos.astype(np.float32), (dbg_s, dbg_s), interpolation=cv2.INTER_NEAREST),
        hw=cv2.resize(uv_hw.astype(np.float32), (dbg_s, dbg_s), interpolation=cv2.INTER_NEAREST),
        w_collar=cv2.resize(w_collar.astype(np.float32), (dbg_s, dbg_s), interpolation=cv2.INTER_LINEAR),
        zone=cv2.resize(zone_mask.astype(np.float32), (dbg_s, dbg_s), interpolation=cv2.INTER_AREA),
    )

    # 3b. C1-continuous bald-head albedo finish (symmetry de-shadow, mirror fill, 3D scalp fill + mottle, tragus/throat cleanup)
    # R02 fix: Natural detail_band_gains (1.06, 1.02, 1.0, 1.0) instead of oversharpened 1.55/1.35 crusty forehead!
    # A08.2: Disable mid-island `uv_dilate` inside `finish_bald_skin_albedo` (`dilate_iterations=0`) so it never smears
    # the `tri_hw = 0.005` sawtooth ring over live shoulder triangles; final gutter-only dilation runs on `uv_island_valid`.
    bald_finish_stats: dict[str, Any] | None = None
    if bool(getattr(params, "enable_bald_finish", True)):
        from moppet.skin.albedo_finish import finish_bald_skin_albedo

        # Resolve refined skin masks in-memory for finish_bald_skin_albedo without mutating audit or 00_ingest/
        finish_views = []
        for rv in audit.views:
            rdir = resolve_refined_or_ingest_masks_dir(rv.name, rv.masks_dir, out_path)
            if rdir is not None and (rdir / "skin.png").exists() and str(rdir) != str(rv.masks_dir):
                finish_views.append(rv.model_copy(update={"masks_dir": str(rdir)}))
            else:
                finish_views.append(rv)
        audit_for_finish = audit.model_copy(update={"views": finish_views})

        albedo_rgb, _w_om_finish, bald_finish_stats = finish_bald_skin_albedo(
            albedo_rgb,
            uv_pos,
            uv_hw,
            uv_valid,
            covered,
            zone_mask,
            verts,
            faces,
            landmark_map,
            audit=audit_for_finish,
            sym_strength=float(getattr(params, "symmetry_deshadow_strength", 0.9)),
            mottle_strength=float(getattr(params, "scalp_mottle_strength", 0.95)),
            detail_band_gains=tuple(getattr(params, "detail_band_gains", (1.06, 1.02, 1.0, 1.0))),
            dilate_iterations=0,
        )

    # R04 Clean eyelid albedo guard: prevent pitch-black baked socket shadow inside eyelid zone so blinks NEVER smear black!
    # Sample warm upper-eyelid skin color from clean cheek/forehead reference (or closed-eye blink companion if available)
    lid_zone_m = (zone_mask[..., 2] > 0.12) & uv_valid
    if np.any(lid_zone_m):
        clean_skin_sel = covered & (uv_hw > 0.45) & (zone_mask[..., 1] < 0.15) & (zone_mask[..., 2] < 0.15)
        if np.any(clean_skin_sel):
            clean_med = np.median(albedo_rgb[clean_skin_sel], axis=0).astype(np.float32)
            # Check if a dedicated closed-eye blink plate exists (e.g. Blink-6) to calibrate exact lid skin tone!
            blink_v = next(
                (v for v in audit.views if any(t in v.name.lower() for t in ("eyes-closed", "blink", "04-08")) and Path(v.image_path).exists()),
                None,
            )
            lid_target = clean_med * 0.88
            if blink_v is not None:
                with contextlib.suppress(OSError, ValueError, cv2.error):
                    b_im = np.asarray(Image.open(blink_v.image_path).convert("RGB"), dtype=np.float32) / 255.0
                    bh, bw = b_im.shape[:2]
                    # Center upper-face closed eyelid band in portrait
                    b_patch = b_im[int(bh * 0.36) : int(bh * 0.44), int(bw * 0.34) : int(bw * 0.66)].reshape(-1, 3)
                    b_lum = 0.2126 * b_patch[:, 0] + 0.7152 * b_patch[:, 1] + 0.0722 * b_patch[:, 2]
                    good_b = (b_lum > 0.20) & (b_lum < 0.72)
                    if np.any(good_b):
                        lid_target = 0.5 * lid_target + 0.5 * np.median(b_patch[good_b], axis=0).astype(np.float32)
            # R04.1 Frequency-preserving closed-eyelid shadow & corner sulcus lift: lift ONLY low-frequency
            # dark orbital/lash corner shadow smoothly while preserving real eyelid skin micro-texture & pores!
            lp_lid = cv2.GaussianBlur(albedo_rgb, (0, 0), sigmaX=max(10.0, tex_size / 140.0))
            hf_lid = albedo_rgb - lp_lid
            alb_l = 0.2126 * lp_lid[..., 0] + 0.7152 * lp_lid[..., 1] + 0.0722 * lp_lid[..., 2]
            target_l = float(0.2126 * lid_target[0] + 0.7152 * lid_target[1] + 0.0722 * lid_target[2])
            lid_k = max(19, round(27.0 * (tex_size / 2048.0)) | 1)
            lid_bin = cv2.dilate((zone_mask[..., 2] > 0.08).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lid_k, lid_k)))
            lid_soft = cv2.GaussianBlur(lid_bin.astype(np.float32), (0, 0), sigmaX=max(6.0, tex_size / 185.0))
            dark_thr = max(0.32, target_l * 0.98)
            dark_fac = np.clip((dark_thr - alb_l) / max(dark_thr * 0.50, 0.14), 0.0, 1.0) * lid_soft
            lifted_lp = lp_lid * (1.0 - 0.90 * dark_fac[..., None]) + lid_target[None, None, :] * (0.90 * dark_fac[..., None])
            # Suppress sharp negative high-frequency dark lash/aperture spikes inside `lid_soft` so baked angular
            # eyelash/pupil stamps on the closed eyelid margin are never re-injected on top of `lifted_lp`!
            hf_lum = 0.2126 * hf_lid[..., 0] + 0.7152 * hf_lid[..., 1] + 0.0722 * hf_lid[..., 2]
            neg_spike = np.clip((-0.012 - hf_lum) / 0.025, 0.0, 1.0) * lid_soft
            hf_keep = (1.0 - 0.18 * dark_fac) * (1.0 - 0.92 * neg_spike)
            albedo_rgb = np.clip(lifted_lp + hf_lid * hf_keep[..., None], 0.0, 1.0).astype(np.float32)

    # A08.4 / R04.1 Socket-hole-aware baked eyelid lash & inner-margin aperture stamp suppression:
    # Pre-fills the adjacent eye-socket UV hole before morphological closing so angular dark lash stamps
    # bordering the eye-socket hole never survive into closed-blink renders.
    eye_sock_d = {k: v.model_dump() for k, v in manifest.eye_sockets.items()} if manifest.eye_sockets else None
    albedo_rgb, _lid_lash_rep = suppress_baked_eyelid_lashes_and_aperture_uv(
        albedo_rgb,
        uv_pos,
        uv_valid,
        eye_sock_d,
    )
    periorbital_c2_rep: dict[str, Any] = {"applied": False, "enabled": periorbital_c2_enabled}
    if periorbital_c2_enabled and eye_sock_d is not None:
        albedo_rgb, periorbital_c2_rep = smooth_periorbital_albedo_c2(
            albedo_rgb,
            uv_pos,
            uv_valid,
            eye_sock_d,
            mm_per_texel=float(texel_pitch_info["median_mm_per_texel"]),
        )
        periorbital_c2_rep["enabled"] = True

    # R06.1 / A08.2 Adapter-agnostic OKLab baked-eyebrow suppression beneath 3D brow geometry:
    # Works across Vitruvian AND MPFB2 (without relying on `zone_mask[..., 2]`), catches both dark and
    # chromatic tan/blonde/auburn brows, and strictly preserves upper-eyelid eyeshadow (`dz <= 0.26*ipd`).
    albedo_pre_brow = albedo_rgb.copy() if pigment_preserve_enabled else None
    albedo_rgb, brow_supp_rep = suppress_baked_eyebrows_uv(
        albedo_rgb,
        uv_pos,
        uv_hw,
        uv_valid,
        covered,
        eye_sock_d,
        suppression_strength=float(getattr(params, "brow_skin_suppression", 0.88)),
        has_3d_brows=True,
    )
    brow_removed_mask = (
        (np.linalg.norm(albedo_rgb - albedo_pre_brow, axis=-1) > 0.025).astype(np.float32)
        if albedo_pre_brow is not None
        else None
    )
    del albedo_pre_brow

    # R06.1 Image-Driven Facial Hair Decomposition & Complete Painted-Beard Removal (including throat/neck stubble!)
    # Project fast 1024px pre-delight observation UV when Marigold V2 ran so beard detection & silver extraction
    # retain full photographic whisker contrast while Marigold V2's delighted skin stays spotless underneath!
    raw_obs_uv_1024: np.ndarray | None = None
    if any(v.get("raw_albedo") is not None for v in proj_views):
        obs_s = min(1024, tex_size)
        raw_views_1k = [
            {**v, "albedo": v["raw_albedo"] if v.get("raw_albedo") is not None else v["albedo"]}
            for v in proj_views
        ]
        uv_pos_1k = cv2.resize(uv_pos, (obs_s, obs_s), interpolation=cv2.INTER_NEAREST) if obs_s != tex_size else uv_pos
        uv_norm_1k = cv2.resize(uv_norm, (obs_s, obs_s), interpolation=cv2.INTER_NEAREST) if obs_s != tex_size else uv_norm
        uv_val_1k = (cv2.resize(uv_valid.astype(np.uint8), (obs_s, obs_s), interpolation=cv2.INTER_NEAREST) > 0) if obs_s != tex_size else uv_valid
        uv_isl_1k = (cv2.resize(uv_island_valid.astype(np.uint8), (obs_s, obs_s), interpolation=cv2.INTER_NEAREST) > 0) if obs_s != tex_size else uv_island_valid
        fl_1k = cv2.resize(front_lock, (obs_s, obs_s), interpolation=cv2.INTER_LINEAR) if obs_s != tex_size else front_lock
        cav_1k = cv2.resize(cavity_mask, (obs_s, obs_s), interpolation=cv2.INTER_LINEAR) if obs_s != tex_size else cavity_mask
        hw_1k = cv2.resize(uv_hw, (obs_s, obs_s), interpolation=cv2.INTER_NEAREST) if obs_s != tex_size else uv_hw
        zm_1k = cv2.resize(zone_mask, (obs_s, obs_s), interpolation=cv2.INTER_LINEAR) if obs_s != tex_size else zone_mask
        raw_obs_uv_1024, _, _ = project_multiview_skin_uv(
            uv_pos_1k,
            uv_norm_1k,
            uv_val_1k,
            raw_views_1k,
            fl_1k,
            cav_1k,
            grazing_cutoff=params.grazing_cutoff,
            visibility_eps_m=params.visibility_eps_m,
            front_lock_boost=params.front_lock_boost,
            eyelid_lip_mask=np.maximum(zm_1k[..., 1], zm_1k[..., 2]),
            uv_hw=hw_1k,
            zone_mask=zm_1k,
            inpaint_backend="opencv",
            inpaint_detail_preserve=0.20,
            dilate_iterations=2,
            uv_island_valid=uv_isl_1k,
        )

    from moppet.skin.facial_hair_decomp import decompose_and_remove_facial_hair_uv

    albedo_pre_beard = albedo_rgb.copy() if pigment_preserve_enabled else None
    albedo_rgb, beard_decomp_rep = decompose_and_remove_facial_hair_uv(
        albedo_rgb,
        uv_pos,
        uv_hw,
        uv_valid,
        covered,
        zone_mask,
        out_path,
        vit_skin_rgb=vit_skin_rgb,
        eye_sockets=eye_sock_d,
        follicle_undertone=0.22,
        obs_albedo_rgb=raw_obs_uv_1024,
    )

    # Preserve true-positive compact isotropic warm-melanin/freckle micro-spots across bilateral finish &
    # beard removal, while strictly excluding removed painted brows, removed beard stubble, and vermilion.
    pigment_survival_rep: dict[str, Any] = {"applied": False, "enabled": pigment_preserve_enabled}
    if pigment_preserve_enabled and obs_albedo_pre_finish is not None:
        beard_removed_mask = (
            (np.linalg.norm(albedo_rgb - albedo_pre_beard, axis=-1) > 0.028).astype(np.float32)
            if albedo_pre_beard is not None
            else np.zeros((tex_size, tex_size), dtype=np.float32)
        )
        excl_m = np.maximum(
            beard_removed_mask,
            brow_removed_mask if brow_removed_mask is not None else np.zeros((tex_size, tex_size), dtype=np.float32),
        )
        excl_m = np.maximum(excl_m, (zone_mask[..., 1] > 0.35).astype(np.float32))
        albedo_rgb, pigment_survival_rep = extract_and_preserve_isotropic_melanin_spots(
            obs_albedo_pre_finish,
            albedo_rgb,
            uv_pos,
            uv_hw,
            uv_valid,
            covered,
            eye_sockets=eye_sock_d,
            mm_per_texel=float(texel_pitch_info["median_mm_per_texel"]),
            exclude_mask=excl_m,
            strength=0.85,
        )
        pigment_survival_rep["enabled"] = True
        del beard_removed_mask, excl_m
    del albedo_pre_beard, obs_albedo_pre_finish, brow_removed_mask

    # A08.2 Unified POST-finish, POST-beard-removal OKLab collar/shoulder harmonization & 4-level Laplacian blend.
    # Replaces both the pre-finish self-harmonization block and the stale rectangular `lat_post_scm` nape cutout so
    # shoulders, clavicles, anterior neck, and posterior nape match cleanly across Vitruvian and MPFB2 adapters.
    body_de_before: float | None = None
    body_de_after: float | None = None
    clean_collar_ref = (
        covered
        & uv_valid
        & (w_collar >= 0.45)
        & (zone_mask[..., 1] < 0.15)
        & (zone_mask[..., 2] < 0.15)
    )
    if np.any(clean_collar_ref):
        cr_rgb = albedo_rgb[clean_collar_ref]
        cr_lum = 0.2126 * cr_rgb[:, 0] + 0.7152 * cr_rgb[:, 1] + 0.0722 * cr_rgb[:, 2]
        lo_l, hi_l = float(np.percentile(cr_lum, 35)), float(np.percentile(cr_lum, 88))
        full_lum = 0.2126 * albedo_rgb[..., 0] + 0.7152 * albedo_rgb[..., 1] + 0.0722 * albedo_rgb[..., 2]
        clean_mid = clean_collar_ref & (full_lum >= lo_l) & (full_lum <= hi_l)
        if int(clean_mid.sum()) >= 256:
            clean_collar_ref = clean_mid
    if not np.any(clean_collar_ref):
        clean_collar_ref = covered & uv_valid

    if bool(getattr(params, "harmonize_body_oklab", True)) and np.any(clean_collar_ref) and np.any(uv_island_valid & (w_collar < 0.999)):
        body_tex_path = getattr(params, "body_albedo_path", None)
        if body_tex_path and Path(body_tex_path).exists():
            b_img = np.array(Image.open(body_tex_path).convert("RGB"), dtype=np.float32) / 255.0
            if b_img.shape[:2] != (tex_size, tex_size):
                b_img = cv2.resize(b_img, (tex_size, tex_size), interpolation=cv2.INTER_LINEAR)
            body_prior_rgb = b_img
        elif vit_skin_rgb is not None:
            body_prior_rgb = vit_skin_rgb
        else:
            body_prior_rgb = synthesize_clean_body_prior_rgb(albedo_rgb, clean_collar_ref, tex_size, seed=2027)

        harm_strength = float(getattr(params, "body_harmonize_strength", getattr(params, "harmonize_strength", 0.96)))
        albedo_rgb, _, body_de_before, body_de_after = harmonize_and_blend_collar_multiband(
            albedo_rgb,
            body_prior_rgb,
            clean_collar_ref,
            w_collar,
            uv_island_valid,
            strength=harm_strength,
            preserve_grain=float(getattr(params, "body_harmonize_grain", 0.88)),
            levels=4,
            uv_pos=uv_pos,
            uv_hw=uv_hw,
            covered=covered,
            eye_sockets=eye_sock_d,
        )
        del body_prior_rgb

    # R02.1 Continuous bald-scalp, temple, ear & upper-nape pigmentation micro-variation from CC0 vit_skin_rgb
    # gated smoothly by `w_collar` so scalp/nape match forehead grain without double-graining harmonized shoulders!
    if vit_skin_rgb is not None and np.any(uv_valid):
        vit_lp = cv2.GaussianBlur(vit_skin_rgb, (0, 0), sigmaX=max(24.0, tex_size / 64.0))
        vit_detail_ratio = np.clip(vit_skin_rgb / np.maximum(vit_lp, 0.08), 0.84, 1.18)
        inferred_w = cv2.GaussianBlur((~covered).astype(np.float32), (0, 0), sigmaX=max(10.0, tex_size / 140.0))
        if np.any(uv_valid & (uv_hw > 0.5)):
            z_h = uv_pos[uv_valid & (uv_hw > 0.5), 2]
            z_dome = float(np.percentile(z_h, 70))
            dome_w = np.clip((uv_pos[..., 2].astype(np.float32) - z_dome) / 0.045, 0.0, 1.0)
            inferred_w = np.maximum(inferred_w, dome_w * 0.72)
        inferred_w = (inferred_w * w_collar * (1.0 - np.maximum(zone_mask[..., 1], zone_mask[..., 2])))[..., None]
        albedo_rgb = np.clip(albedo_rgb * (1.0 + 0.72 * inferred_w * (vit_detail_ratio - 1.0)), 0.0, 1.0).astype(np.float32)
        del vit_lp, vit_detail_ratio
    if vit_skin_rgb is not None:
        del vit_skin_rgb

    # 4. G04/G08/A08.5: Physical-scale multi-frequency skin surface relief (cellular pores, sulci cutis,
    #    regional micro-rhytids, chroma-gated observed creases, calibrated 16-bit displacement & sebum roughness)
    from moppet.skin.pbr_maps_aaa2027 import (
        compute_fitzpatrick_sss_radius_mm,
        compute_geometric_thickness_uv,
        synthesize_dielectric_specular_f0,
        synthesize_physical_regional_skin_relief,
        synthesize_seamless_cellular_pore_normal,
        validate_pbr_material_package,
    )

    pore_tile = synthesize_seamless_cellular_pore_normal(512, seed=2027, strength=0.68)
    _pore_tile_reps = max(1, -(-tex_size // 512))  # W-301 ceiling tile count (never * 8 12GiB alloc)
    pore_tile_path = out_path / "micro_pore_normal.png"
    Image.fromarray(np.clip((pore_tile * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)).save(pore_tile_path)

    # Feather skin_zone_mask gently (masks from Vitruvian are now full 2048px rasterized!)
    zone_soft = np.empty_like(zone_mask, dtype=np.float32)
    zone_soft[..., 0] = cv2.GaussianBlur(zone_mask[..., 0].astype(np.float32), (0, 0), sigmaX=max(8.0, tex_size / 72.0))
    vermilion_rep: dict[str, Any] = {"mode": vermilion_mode}
    if vermilion_mode == "vermilion_v2":
        w_vermilion, vermilion_rep = build_true_vermilion_uv_mask(
            uv_pos,
            uv_valid,
            uv_hw,
            zone_mask[..., 1],
            verts=verts,
            faces=faces,
            landmark_map=landmark_map,
            eye_sockets=eye_sock_d,
        )
        vermilion_rep["mode"] = "vermilion_v2"
        zone_soft[..., 1] = w_vermilion
    else:
        zone_soft[..., 1] = cv2.GaussianBlur(zone_mask[..., 1].astype(np.float32), (0, 0), sigmaX=max(2.5, tex_size / 320.0))
        vermilion_rep["raw_lip_uv_px"] = int((zone_mask[..., 1] > 0.10).sum())
        vermilion_rep["vermilion_uv_px"] = int((zone_soft[..., 1] > 0.10).sum())
    zone_soft[..., 2] = cv2.GaussianBlur(zone_mask[..., 2].astype(np.float32), (0, 0), sigmaX=max(6.0, tex_size / 96.0))
    zone_soft = np.clip(zone_soft, 0.0, 1.0)

    # R02.1/R03.1/R06.1/A08.5/A08.6: CC0 Vitruvian 4K anatomical Skin_Height + Skin_Age_Height + Skin_Roughness
    vit_h_map = _pack_vitruvian_cc0_4tile_map(vit_png_dir, "Skin_Height", tex_size, default_val=0.5) if (is_vit_adapter and vit_png_dir is not None) else None
    vit_age_map = _pack_vitruvian_cc0_4tile_map(vit_png_dir, "Skin_Age_Height", tex_size, default_val=0.5) if (is_vit_adapter and vit_png_dir is not None) else None
    vit_rgh_map = _pack_vitruvian_cc0_4tile_map(vit_png_dir, "Skin_Roughness", tex_size, default_val=0.40) if (is_vit_adapter and vit_png_dir is not None) else None

    skin_normal, disp_u16, pore_cavity, phys_rough, surface_relief_diag = synthesize_physical_regional_skin_relief(
        albedo_rgb,
        covered,
        zone_soft,
        uv_pos=uv_pos,
        uv_hw=uv_hw,
        uv_valid=uv_valid,
        eye_sockets=eye_sock_d,
        vit_h_map=vit_h_map,
        vit_age_map=vit_age_map,
        vit_rgh_map=vit_rgh_map,
        disp_full_scale_um=140.0,
        age_factor=0.55,
        cheek_roughness=min(float(params.cheek_roughness), 0.50),
        tzone_roughness=min(float(params.tzone_roughness), 0.39),
        lip_roughness=min(float(params.lip_roughness), 0.30),
        eyeshadow_roughness=min(float(params.eyeshadow_roughness), 0.50),
        seed=2027,
        mm_per_texel=float(texel_pitch_info["median_mm_per_texel"]),
        relief_mode=relief_mode,
        vermilion_already_refined=(vermilion_mode == "vermilion_v2"),
    )
    del vit_h_map, vit_age_map

    # 5. Aligned 10-zone facial semantic RGBA mask + pore-coupled cavity AO + physiological regional sebum roughness
    skin_zone_rgba = synthesize_skin_zone_mask(
        tex_size,
        uv_layout=getattr(manifest, "adapter_id", "mpfb2"),
        legacy_zone_rgb=zone_soft,
        cavity_uv_mask=cavity_mask,
    )
    if vermilion_mode == "vermilion_v2":
        skin_zone_rgba = suppress_cutaneous_mouth_coat_in_zone_rgba(
            skin_zone_rgba,
            uv_pos,
            uv_valid,
            uv_hw,
            zone_soft[..., 1],
            eye_sock_d,
        )
    cavity_ao, _zoned_rough = synthesize_cavity_and_zone_roughness(
        albedo_rgb,
        skin_normal,
        skin_zone_rgba,
        base_roughness=float(params.cheek_roughness),
    )
    # Couple pore ostia & sulci troughs into cavity AO while keeping orbital sockets >= 0.62
    cavity_ao = np.clip(0.62 + 0.38 * (0.68 * cavity_ao + 0.32 * pore_cavity), 0.62, 1.0).astype(np.float32)

    if vit_rgh_map is not None:
        vit_rgh_body = np.clip(0.56 + (vit_rgh_map - 0.39) * 0.65 + (0.52 - pore_cavity) * 0.14, 0.36, 0.80).astype(np.float32)
        body_rough_target = vit_rgh_body
    else:
        body_rough_target = np.clip(0.58 + (0.52 - pore_cavity) * 0.14, 0.38, 0.80).astype(np.float32)
    del vit_rgh_map, pore_cavity

    # Smooth skin roughness continuously across `w_collar` so shoulders/clavicles have zero specular jump
    skin_rough = np.clip(phys_rough * w_collar + body_rough_target * (1.0 - w_collar), 0.25, 0.84).astype(np.float32)
    del phys_rough, body_rough_target

    # 5b. Optional non-destructive SkinGen layer stack (freckles, blush, eyeshadow, nails, scars, alien tint)
    skingen_layers = getattr(params, "layers", None)
    if skingen_layers:
        albedo_rgb, skin_rough, skin_normal = apply_skingen_stack(
            albedo_rgb,
            skin_rough,
            skin_normal,
            skingen_layers,
        )

    # A08.3 Equalize residual albedo, roughness, and normal-edge steps across 3D-welded mesh UV seams
    # (e.g. Vitruvian tile 1001 posterior sagittal midline u=0.008 <-> u=0.742 & occipital crown dart)
    albedo_rgb, skin_rough, skin_normal, uv_seam_continuity = equalize_mesh_uv_seams_pbr(
        verts,
        faces,
        tri_uvs,
        albedo_rgb,
        skin_rough,
        skin_normal,
        uv_island_valid,
    )

    # Final UV gutter-only bleed dilation on PBR maps using `uv_island_valid` (never smears mid-island collar edges!)
    dilate_iters = int(getattr(params, "uv_dilate_iterations", 8))
    if dilate_iters > 0 and np.any(uv_island_valid) and np.any(~uv_island_valid):
        vm_f = uv_island_valid.astype(np.float32)
        albedo_rgb = uv_dilate(albedo_rgb, vm_f, iterations=dilate_iters)
        skin_rough = uv_dilate(skin_rough, vm_f, iterations=dilate_iters)
        skin_normal = uv_dilate(skin_normal, vm_f, iterations=dilate_iters)
        skin_normal /= np.maximum(np.linalg.norm(skin_normal, axis=-1, keepdims=True), 1e-6)

    collar_continuity = measure_collar_diagonal_step_de(verts, faces, tri_uvs, head_weight, albedo_rgb)

    # 6. G04/G05: Geometric 3D tissue thickness + dielectric specular F0 + observed-vs-inferred confidence + dynamic wrinkles (G10)
    eye_sock_d = {k: v.model_dump() for k, v in manifest.eye_sockets.items()} if manifest.eye_sockets else None
    geo_thick_1k = compute_geometric_thickness_uv(
        verts, faces, tri_uvs, head_weight_pipeline, eye_sock_d, tex_size=min(tex_size, 1024)
    )
    geo_thick = (
        cv2.resize(geo_thick_1k, (tex_size, tex_size), interpolation=cv2.INTER_LINEAR)
        if geo_thick_1k.shape[0] != tex_size
        else geo_thick_1k
    )
    # R03.1 Calibrated physical thin-tissue transmission: power-weighted geometric ray thickness concentrates
    # backlit crimson SSS strictly in genuinely thin cartilage/tissue (ears, nostril wings, lip margins) while
    # keeping thick bone-backed cheeks, nose bridge & cranium solid and non-glowy!
    geo_thin = np.power(np.clip(geo_thick, 0.0, 1.0), 1.65).astype(np.float32)
    sss_map = np.clip(
        0.86 * geo_thin + 0.14 * np.clip(0.08 + 0.55 * zone_soft[..., 1] + 0.18 * zone_soft[..., 2], 0.0, 1.0),
        0.06,
        1.0,
    ).astype(np.float32)
    spec_f0_map = synthesize_dielectric_specular_f0(zone_soft, cavity_ao)
    conf_uv_map = cv2.GaussianBlur((covered.astype(np.float32) * w_collar), (0, 0), sigmaX=max(2.0, tex_size / 256.0))

    # G10 dynamic expression wrinkle normal + RGB anatomical mask (2K)
    wrinkle_mask_path = out_path / "wrinkle_mask.png"
    wrinkle_normal_path = out_path / "wrinkle_normal.png"
    if bool(getattr(params, "enable_dynamic_wrinkles", True)):
        from moppet.rig.wrinkles import synthesize_procedural_wrinkle_maps

        w_res = min(tex_size, 1024)
        w_sets, w_mask = synthesize_procedural_wrinkle_maps(size=w_res, normal_strength=2.6)
        # Remap canonical face wrinkle UV [0..1]^2 into Vitruvian tile-0 head box when using vitruvian_cc0_v1!
        is_vit = "vitruvian" in str(getattr(manifest, "adapter_id", "")).lower()
        if is_vit:
            # Tile 0 box in VitruvianUV.UDIM pack: u in [0.008..0.742], v_bl in [0.258..0.992] -> image y in [0.008..0.742]
            w_mask_full = np.zeros((w_res, w_res, 3), dtype=np.float32)
            w_nrm_full = np.zeros((w_res, w_res, 3), dtype=np.float32)
            w_nrm_full[..., 2] = 1.0
            # Blend all 3 regional wrinkle sets into a combined atlas normal (each region is spatially distinct)
            n_comb = np.zeros((w_res, w_res, 3), dtype=np.float32)
            n_comb[..., 2] = 1.0
            for ch, sname in enumerate(("wrinkle_set1_brow_furrow", "wrinkle_set2_forehead_raise", "wrinkle_set3_smile_nasolabial")):
                n_comb = rnm_blend(n_comb, w_sets[sname], w_mask[..., ch])
            x0, x1 = round(0.008 * w_res), round(0.742 * w_res)
            y0, y1 = round(0.008 * w_res), round(0.742 * w_res)
            tw, th = max(1, x1 - x0), max(1, y1 - y0)
            w_mask_full[y0:y1, x0:x1] = cv2.resize(w_mask, (tw, th), interpolation=cv2.INTER_LINEAR)
            w_nrm_full[y0:y1, x0:x1] = cv2.resize(n_comb, (tw, th), interpolation=cv2.INTER_LINEAR)
            w_nrm_full /= np.maximum(np.linalg.norm(w_nrm_full, axis=-1, keepdims=True), 1e-6)
        else:
            w_mask_full = w_mask
            w_nrm_full = np.zeros((w_res, w_res, 3), dtype=np.float32)
            w_nrm_full[..., 2] = 1.0
            for ch, sname in enumerate(("wrinkle_set1_brow_furrow", "wrinkle_set2_forehead_raise", "wrinkle_set3_smile_nasolabial")):
                w_nrm_full = rnm_blend(w_nrm_full, w_sets[sname], w_mask[..., ch])
        _save_png_atomic(np.clip(w_mask_full * 255.0, 0, 255).astype(np.uint8), wrinkle_mask_path)
        _save_png_atomic(np.clip((w_nrm_full * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8), wrinkle_normal_path)

    albedo_path = out_path / "skin_albedo.png"
    normal_path = out_path / "skin_normal.png"
    disp_path = out_path / "skin_displacement_16bit.png"
    rough_path = out_path / "skin_roughness.png"
    spec_f0_path = out_path / "skin_specular_f0.png"
    sss_path = out_path / "skin_sss_thickness.png"
    zone_mask_out_path = out_path / "skin_zone_mask.png"
    cavity_ao_out_path = out_path / "skin_cavity_ao.png"
    conf_uv_path = out_path / "skin_confidence.png"

    _save_png_atomic(np.clip(albedo_rgb * 255.0, 0, 255).astype(np.uint8), albedo_path)
    # Deterministic TPDF dithering (+-0.5/255) eliminates 8-bit quantization contour banding on cheeks!
    _rng_nrm = np.random.default_rng(2044)
    _tpdf = (_rng_nrm.random(skin_normal.shape, dtype=np.float32) - _rng_nrm.random(skin_normal.shape, dtype=np.float32)) * 0.5
    _save_png_atomic(np.clip(np.round((skin_normal * 0.5 + 0.5) * 255.0 + _tpdf), 0, 255).astype(np.uint8), normal_path)
    del _tpdf
    # 16-bit lossless PNG displacement (32768 = neutral)
    cv2.imwrite(str(disp_path), disp_u16)
    _save_png_atomic(np.clip(skin_rough * 255.0, 0, 255).astype(np.uint8), rough_path)
    _save_png_atomic(np.clip(spec_f0_map * 255.0, 0, 255).astype(np.uint8), spec_f0_path)
    _save_png_atomic(np.clip(sss_map * 255.0, 0, 255).astype(np.uint8), sss_path)
    _save_png_atomic(np.clip(skin_zone_rgba * 255.0, 0, 255).astype(np.uint8), zone_mask_out_path)
    _save_png_atomic(np.clip(cavity_ao * 255.0, 0, 255).astype(np.uint8), cavity_ao_out_path)
    _save_png_atomic(np.clip(conf_uv_map * 255.0, 0, 255).astype(np.uint8), conf_uv_path)

    # Pigmentation-calibrated metric SSS profile across Fitzpatrick I..VI (fixes hardcoded lavender SSS!)
    sss_cal = compute_fitzpatrick_sss_radius_mm(audit.palette.skin_median_srgb)
    sss_falloff_rgb = (
        tuple(params.sss_tint_srgb)
        if params.sss_tint_srgb is not None
        else tuple(sss_cal["sss_radius_rgb"])
    )
    pbr_validation = validate_pbr_material_package(
        albedo_rgb, skin_normal, skin_rough, spec_f0_map, sss_map, cavity_ao, sss_falloff_rgb
    )
    cc0_prov_public = {k: v for k, v in cc0_prov.items() if k != "png_dir"}
    (out_path / "material_metadata.json").write_text(
        json.dumps(
            {
                "schema_version": "aaa2027.pbr.v1",
                "normal_convention": "OpenGL_Y_up_MikkTSpace",
                "units": "metres",
                "dielectric_metallic": 0.0,
                "sss_calibration": sss_cal,
                "texel_pitch_mm": texel_pitch_info,
                "vermilion_mask": vermilion_rep,
                "periorbital_c2": periorbital_c2_rep,
                "surface_relief": surface_relief_diag,
                "validation": pbr_validation,
                "vitruvian_cc0": cc0_prov_public,
                "warnings": bake_warnings,
                "maps": {
                    "base_color": {"path": str(albedo_path), "colorspace": "sRGB", "provenance": "observed_and_inpainted"},
                    "normal": {"path": str(normal_path), "colorspace": "Non-Color", "provenance": "macro_relief_plus_regional_pores"},
                    "displacement_16bit": {"path": str(disp_path), "colorspace": "Non-Color", "bit_depth": 16, "midlevel": 0.5},
                    "roughness": {"path": str(rough_path), "colorspace": "Non-Color", "provenance": "estimated_regional"},
                    "specular_f0": {"path": str(spec_f0_path), "colorspace": "Non-Color", "provenance": "calibrated_dielectric"},
                    "sss_thickness": {"path": str(sss_path), "colorspace": "Non-Color", "provenance": "geometric_3d_ray_probe"},
                    "cavity_ao": {"path": str(cavity_ao_out_path), "colorspace": "Non-Color", "provenance": "geometric_crease"},
                    "confidence": {"path": str(conf_uv_path), "colorspace": "Non-Color", "provenance": "observed_vs_inferred"},
                },
                "portable_gltf_fallback": {
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.48,
                    "ior": 1.40,
                    "specularFactor": 0.36,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 7. De-glared iris from eye close-up reference, OR portrait-sampled radial iris synthesis (G06: never white eyes!)
    iris_path = None
    iris_diag: dict[str, Any] | None = None
    eye_view = select_best_eye_closeup_view(audit.views)
    if eye_view is not None and Path(eye_view.image_path).exists():
        iris_img, iris_diag = extract_deglared_iris(eye_view.image_path, size=1024, mode=iris_mode, return_diag=True)
        iris_diag["source_view"] = str(eye_view.name)
        iris_path = out_path / "iris_albedo.png"
        Image.fromarray(np.clip(iris_img * 255.0, 0, 255).astype(np.uint8)).save(iris_path)
    else:
        front_v = next((v for v in audit.views if v.kind == "front" and Path(v.image_path).exists()), None)
        if front_v is not None:
            lm_p = Path(front_v.masks_dir).parent / "landmarks.npy" if front_v.masks_dir else None
            iris_img = synthesize_iris_from_portrait(front_v.image_path, lm_p, size=1024)
            iris_path = out_path / "iris_albedo.png"
            Image.fromarray(np.clip(iris_img * 255.0, 0, 255).astype(np.uint8)).save(iris_path)

    # 8. Apply baked PBR maps inside headless Blender and export skin_baked.glb
    blend_out = out_path / "skin_baked.blend"
    glb_out = out_path / "skin_baked.glb"
    run_blender_script(
        "apply_skin_pbr.py",
        {
            "in_blend": str(fit_blend),
            "skin_albedo": str(albedo_path),
            "skin_normal": str(normal_path),
            "skin_displacement": str(disp_path),
            "skin_roughness": str(rough_path),
            "skin_specular_f0": str(spec_f0_path),
            "skin_sss_thickness": str(sss_path),
            "skin_cavity_ao": str(cavity_ao_out_path),
            "skin_zone_mask": str(zone_mask_out_path),
            "sss_radius_rgb": list(sss_falloff_rgb),
            "sss_scale_m": float(sss_cal["sss_scale_m"]),
            "sss_weight": float(sss_cal["sss_weight"]),
            "iris_albedo": str(iris_path) if iris_path else None,
            "beard_obs_dir": str(out_path / "beard_obs"),
            "facial_hair_max_cards": 15500,
            "out_blend": str(blend_out),
            "out_glb": str(glb_out),
        },
        out_path,
        factory_startup=True,
        timeout_s=180,
    )

    # R03/R08 Sampler-budget packing: pack (R=sss_thickness, G=cavity_ao, B=zone_rough_mult, A=zone_sss_mult)
    # into ONE single 2K RGBA texture so WebGPU skin uses only 7 textures (<=10/16 samplers -> zero budget warnings!).
    pbr_packed_path = out_path / "skin_pbr_packed.png"
    pack_res = min(tex_size, 2048)
    packed_rgba = np.empty((pack_res, pack_res, 4), dtype=np.float32)
    packed_rgba[..., 0] = cv2.resize(sss_map, (pack_res, pack_res), interpolation=cv2.INTER_AREA)
    packed_rgba[..., 1] = cv2.resize(cavity_ao, (pack_res, pack_res), interpolation=cv2.INTER_AREA)
    packed_rgba[..., 2] = cv2.resize(skin_zone_rgba[..., 0], (pack_res, pack_res), interpolation=cv2.INTER_AREA)
    packed_rgba[..., 3] = cv2.resize(skin_zone_rgba[..., 1], (pack_res, pack_res), interpolation=cv2.INTER_AREA)
    _save_png_atomic(np.clip(packed_rgba * 255.0, 0, 255).astype(np.uint8), pbr_packed_path)

    skin_aux_str = {
        "pbr_packed": str(pbr_packed_path),
        "micro_normal": str(pore_tile_path),
    }
    skin_aux_paths = {
        "pbr_packed": pbr_packed_path,
        "micro_normal": pore_tile_path,
    }
    if wrinkle_mask_path.exists() and wrinkle_normal_path.exists():
        skin_aux_str["wrinkle_mask"] = str(wrinkle_mask_path)
        skin_aux_str["wrinkle_normal"] = str(wrinkle_normal_path)
        skin_aux_paths["wrinkle_mask"] = wrinkle_mask_path
        skin_aux_paths["wrinkle_normal"] = wrinkle_normal_path

    skin_extra = MoppetMaterialExtras(
        shader="skin",
        sss_strength=float(params.sss_strength),
        sss_tint=tuple(float(c) for c in sss_falloff_rgb),
        micro_normal_scale=0.16,
        micro_normal_tile=28.0,
        sheen_intensity=0.16,
        sheen_roughness=0.72,
        aux_textures=skin_aux_str,
    ).model_dump()
    skin_extra["sss_falloff_rgb"] = [float(c) for c in sss_falloff_rgb]

    eye_occ_extra = MoppetMaterialExtras(shader="eye_occlusion").model_dump()
    eye_occ_extra["eye_occlusion_opacity"] = float(min(getattr(params, "eye_occlusion_opacity", 0.14), 0.16))

    mat_extras = {
        "skin": skin_extra,
        "cornea": MoppetMaterialExtras(shader="cornea").model_dump(),
        "iris": MoppetMaterialExtras(shader="iris").model_dump(),
        "eye_occlusion": eye_occ_extra,
        "tearline": MoppetMaterialExtras(shader="tearline").model_dump(),
        "eyelash": MoppetMaterialExtras(shader="eyelash").model_dump(),
        "eyebrow": MoppetMaterialExtras(shader="eyebrow").model_dump(),
    }
    # Persist material_extras.json in 03_skin/ so run_hygiene.py (W-101) can restore aux maps on bald/head builds!
    (out_path / "material_extras.json").write_text(
        json.dumps({"mat_extras": mat_extras, "aux_images": {"skin": skin_aux_str}}, indent=2),
        encoding="utf-8",
    )
    if glb_out.exists():
        patch_glb_moppet_materials(
            glb_out,
            glb_out,
            mat_extras,
            aux_images={"skin": skin_aux_paths},
        )

    report = {
        "albedo_path": str(albedo_path),
        "raw_albedo_path": str(raw_albedo_path),
        "normal_path": str(normal_path),
        "displacement_path": str(disp_path),
        "roughness_path": str(rough_path),
        "specular_f0_path": str(spec_f0_path),
        "sss_thickness_path": str(sss_path),
        "skin_zone_mask_path": str(zone_mask_out_path),
        "cavity_ao_path": str(cavity_ao_out_path),
        "confidence_uv_path": str(conf_uv_path),
        "wrinkle_mask_path": str(wrinkle_mask_path) if wrinkle_mask_path.exists() else None,
        "wrinkle_normal_path": str(wrinkle_normal_path) if wrinkle_normal_path.exists() else None,
        "sss_falloff_rgb": [float(c) for c in sss_falloff_rgb],
        "sss_calibration": sss_cal,
        "pbr_validation": pbr_validation,
        "body_harmonize_delta_e_before": body_de_before,
        "body_harmonize_delta_e_after": body_de_after,
        "collar_continuity": collar_continuity,
        "uv_seam_continuity": uv_seam_continuity,
        "vitruvian_cc0": cc0_prov_public,
        "warnings": bake_warnings,
        "mask_refine": mask_refine_report,
        "bald_finish": bald_finish_stats,
        "brow_suppression": brow_supp_rep,
        "beard_decomp": beard_decomp_rep,
        "texel_pitch_mm": texel_pitch_info,
        "vermilion_mask": vermilion_rep,
        "periorbital_c2": periorbital_c2_rep,
        "pigment_survival": pigment_survival_rep,
        "iris_reconstruction": iris_diag,
        "ablation_modes": {
            "iris_mode": iris_mode,
            "relief_mode": relief_mode,
            "vermilion_mode": vermilion_mode,
            "periorbital_c2": periorbital_c2_enabled,
            "delight_mode": delight_mode,
            "pigment_preserve": pigment_preserve_enabled,
        },
        "iris_path": str(iris_path) if iris_path else None,
        "blend_path": str(blend_out),
        "glb_path": str(glb_out),
        "uv_coverage_pct": float(100.0 * covered.sum() / max(int(uv_valid.sum()), 1)),
    }
    (out_path / "skin_bake_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

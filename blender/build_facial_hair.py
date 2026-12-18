"""Build short facial hair cards on the fitted skin.

The decomposition maps drive the density, flow and pigment. A draw identifies
one site and two crossed ribbons. Each pair is anchored 0.35 mm below a single
skin contact and follows that triangle through morphs and armature motion.
Clean-shaven subjects have no generated facial hair.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import bpy


def _create_neutral_strand_alpha_atlas(
    out_dir: str, prefix: str = "moppet", width: int = 1024, height: int = 512
) -> bpy.types.Image:
    """Create a 4-variant high-contrast, mip-safe individual-hair alpha atlas (multiplied by per-vertex COLOR_0!).

    Designed for ultra-slender 0.6-1.2 mm cards so EVERY card reads as crisp individual cylindrical beard hairs
    at 10 cm macro close-up (NEVER chunky flat paint flecks!):
      - Col 0: 3 crisp fine staggered hairs with clear transparent gaps between shafts.
      - Col 1: 2 slightly fuller diverging hairs for body coverage.
      - Col 2: 2 organically curved hairs for cheek/jaw contour flow.
      - Col 3: 1 bold tapered individual whisker (used for salt-and-pepper silver strands & silhouette breakers!).
    """
    import bpy

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    u = xx / (width - 1)
    v = yy / (height - 1)  # v=0 root, v=1 tapered tip

    rng = np.random.default_rng(2027062)
    alpha = np.zeros((height, width), dtype=np.float32)
    shade = np.ones((height, width), dtype=np.float32)

    col_specs = [
        # (u_centers_in_col, base_hw_in_col, leans, curve_amps, v_starts, v_ends)
        # STAGGERED organic roots (v_starts in 0.04..0.34) + soft root-in-pore fade -> ZERO flat square comb bar!
        (
            [0.18, 0.42, 0.64, 0.84],
            [0.068, 0.072, 0.066, 0.064],
            [-0.04, 0.02, -0.02, 0.05],
            [0.022, -0.018, 0.024, -0.020],
            [0.05, 0.22, 0.10, 0.28],
            [0.78, 0.98, 0.86, 0.95],
        ),
        (
            [0.20, 0.48, 0.78],
            [0.080, 0.084, 0.076],
            [-0.03, 0.03, 0.05],
            [0.026, -0.022, 0.028],
            [0.14, 0.04, 0.26],
            [0.92, 0.84, 0.99],
        ),
        (
            [0.22, 0.52, 0.80],
            [0.076, 0.082, 0.074],
            [0.07, 0.09, 0.08],
            [0.046, 0.040, 0.048],
            [0.06, 0.24, 0.12],
            [0.88, 0.99, 0.84],
        ),
        # Col 3: 2 crisp staggered individual silhouette / salt-and-pepper silver whiskers
        (
            [0.34, 0.68],
            [0.092, 0.086],
            [-0.03, 0.05],
            [0.030, -0.024],
            [0.05, 0.22],
            [0.96, 0.98],
        ),
    ]
    n_cols = len(col_specs)
    col_w = 1.0 / n_cols
    for col_i, (centers, hws, leans, curves, v_starts, v_ends) in enumerate(col_specs):
        col_mask = (u >= col_i * col_w) & (u < (col_i + 1) * col_w)
        u_loc = (u - col_i * col_w) / col_w  # [0..1] inside this column
        for c0, bhw, ln, cv_a, v0, v1 in zip(centers, hws, leans, curves, v_starts, v_ends):
            flen = max(v1 - v0, 0.25)
            t_local = np.clip((v - v0) / flen, 0.0, 1.0)
            u_c = c0 + ln * (t_local ** 1.25) + cv_a * np.sin(t_local * math.pi)
            # Taper smoothly at BOTH root (emerging organically from pore) and needle tip!
            tip_taper = np.clip((t_local - 0.30) / 0.70, 0.0, 1.0)
            root_taper = np.clip(t_local / 0.18, 0.42, 1.0)
            half_w = bhw * root_taper * (1.0 - 0.88 * (tip_taper ** 1.3))
            dist = np.abs(u_loc - u_c)
            norm_d = dist / np.maximum(half_w, 1e-4)
            fiber = np.clip((1.0 - norm_d * norm_d) * 1.50, 0.0, 1.0)
            tip_fade = np.clip((v1 - v) / 0.14, 0.0, 1.0)
            root_fade = np.clip((v - v0) / 0.14, 0.0, 1.0)
            in_span = (v >= v0) & (v <= v1)
            w_f = np.where(col_mask & in_span, fiber * tip_fade * root_fade, 0.0)
            cyl_sh = np.sqrt(np.clip(1.0 - np.minimum(norm_d, 1.0) ** 2, 0.25, 1.0))
            f_sh = float(rng.uniform(0.84, 1.08)) * (0.72 + 0.28 * (t_local ** 0.6)) * (0.82 + 0.18 * cyl_sh)
            shade = np.where(w_f > alpha, f_sh, shade)
            alpha = np.maximum(alpha, w_f)

    rgba = np.zeros((height, width, 4), dtype=np.float32)
    sh_c = np.clip(shade, 0.48, 1.0)
    rgba[..., 0] = sh_c
    rgba[..., 1] = sh_c
    rgba[..., 2] = sh_c
    rgba[..., 3] = np.clip(alpha, 0.0, 1.0)

    img_name = f"{prefix}_stubble_atlas"
    img = bpy.data.images.new(img_name, width=width, height=height, alpha=True)
    img.pixels[:] = rgba.ravel()
    path = os.path.join(out_dir, f"{img_name}.png")
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return img


def _load_image_rgb_bottom_up(path: Path) -> np.ndarray:
    """Load PNG via Blender API as float32 `(H, W, 3)` in Blender bottom-up UV orientation."""
    import bpy

    im = bpy.data.images.load(str(path), check_existing=False)
    w, h = im.size[0], im.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    arr = buf.reshape(h, w, 4)[..., :3].copy()
    bpy.data.images.remove(im)
    return arr


def _sample_uv_map(arr: np.ndarray, uvs: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    ix = np.clip(np.round(uvs[:, 0] * (w - 1)).astype(np.int32), 0, w - 1)
    iy = np.clip(np.round(uvs[:, 1] * (h - 1)).astype(np.int32), 0, h - 1)
    return arr[iy, ix]


def _srgb_to_linear_vec(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def _draw_sites(vertices: np.ndarray, weights: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Categorical draws keyed by mesh vertex and site, stable across local mask edits."""
    if len(vertices) != len(weights) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Expected one finite nonnegative weight per vertex")
    if not np.any(weights > 0):
        raise ValueError("Expected positive follicle support")
    # For independent exponential clocks the probability of winning is the
    # rate divided by total rate. Each candidate has its own stream, so only
    # sites that switch winners move. Keep memory linear in site count.
    best = np.full(count, np.inf)
    chosen = np.zeros(count, dtype=np.intp)
    for local in np.flatnonzero(weights):
        stream = np.random.default_rng([seed, 0, int(vertices[local])])
        delay = stream.standard_exponential(count) / weights[local]
        take = delay < best
        chosen[take] = local
        np.minimum(best, delay, out=best)
    return chosen


def _site_stream(seed: int, site: int) -> np.random.Generator:
    """A conditional colour draw at one site must never move another site."""
    return np.random.default_rng([seed, 1, site])


def _root_weights(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Barycentrics of the unburied BVH contacts on the exact hit triangles."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v, p = b - a, c - a, points - a
    n = np.cross(u, v)
    norm2 = np.einsum("ij,ij->i", n, n)
    valid = norm2 > 1e-30
    inv = np.divide(1.0, norm2, out=np.zeros_like(norm2), where=valid)
    wb = np.einsum("ij,ij->i", np.cross(p, v), n) * inv
    wc = np.einsum("ij,ij->i", np.cross(u, p), n) * inv
    weights = np.column_stack((1.0 - wb - wc, wb, wc))
    if not valid.all():
        near = np.linalg.norm(triangles[~valid] - points[~valid, None], axis=2).argmin(axis=1)
        weights[~valid] = np.eye(3)[near]
    np.maximum(weights, 0.0, out=weights)
    return weights / weights.sum(axis=1, keepdims=True)


def _contact_triangles(
    points: np.ndarray, faces: np.ndarray, positions: np.ndarray,
    triangles: np.ndarray, triangle_faces: np.ndarray,
) -> np.ndarray:
    """Resolve each hit inside its source polygon, including quad diagonals."""
    # Loop triangles are usually grouped by polygon. Stable grouping retains
    # Blender's order as the tie-breaker on a shared edge.
    order = np.argsort(triangle_faces, kind="stable")
    ordered = triangle_faces[order]
    lo = np.searchsorted(ordered, faces, side="left")
    hi = np.searchsorted(ordered, faces, side="right")
    if np.any(hi == lo):
        raise ValueError("A beard root references an untessellated polygon")
    selected = np.empty((len(faces), 3), dtype=np.int32)
    best = np.full(len(faces), np.inf)
    for i in range(int(np.max(hi - lo))):
        rows = np.flatnonzero(lo + i < hi)
        ids = triangles[order[lo[rows] + i]]
        tri = positions[ids]
        p = points[rows]
        w = _root_weights(p, tri)
        diff = np.einsum("ij,ijk->ik", w, tri) - p
        d2 = np.einsum("ij,ij->i", diff, diff)
        take = d2 < best[rows]
        selected[rows[take]] = ids[take]
        best[rows[take]] = d2[take]
    return selected


def _root_influences(
    triangle: np.ndarray, weights: np.ndarray, groups: dict[int, list[tuple[str, float]]],
) -> list[tuple[str, float]]:
    """Share the same normalized skinning influences across both crossed cards."""
    blend: dict[str, float] = {}
    for i, w in zip(triangle, weights):
        for name, influence in groups[int(i)]:
            blend[name] = blend.get(name, 0.0) + float(w) * influence
    total = sum(blend.values())
    if total <= 0:
        return [("head", 1.0)]
    return [(k, v / total) for k, v in blend.items() if v > 0]


def _root_displacements(
    rest: np.ndarray, posed: np.ndarray, indices: np.ndarray, weights: np.ndarray,
) -> np.ndarray:
    """A shape key advects a short bristle from its one skin contact.

    Transfer translation in mesh space once, including to its tips. This keeps
    the crossed shape rigid even when several expression weights are blended.
    The armature still applies the shared bone transforms at runtime.
    """
    return np.einsum("ij,ijk->ik", weights, (posed - rest)[indices])


def _sample_roots_from_beard_obs(
    body: bpy.types.Object,
    beard_obs_dir: Path,
    eye_mid: np.ndarray,
    ipd: float,
    max_cards: int = 10800,
    seed: int = 2027,
) -> tuple[list[dict], dict]:
    """Sample 3-layer dense volumetric 3D beard strand roots directly from observed beard decomposition maps."""
    import bpy

    meta_p = beard_obs_dir / "beard_decomp.json"
    if not meta_p.exists():
        return [], {"detected": False, "reason": "missing_beard_decomp_json"}
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if not meta.get("detected", False):
        return [], {"detected": False, "reason": "clean_shaven_from_decomp", "decomp": meta}

    dens_p = Path(meta["beard_density_uv"])
    col_p = Path(meta["beard_color_uv"])
    silv_p = Path(meta["beard_silver_uv"])
    flow_p = Path(meta["beard_flow_uv"])
    if not (dens_p.exists() and col_p.exists() and silv_p.exists()):
        return [], {"detected": False, "reason": "missing_beard_obs_maps"}

    dens_map = _load_image_rgb_bottom_up(dens_p)[..., 0]
    col_map = _load_image_rgb_bottom_up(col_p)
    silv_map = _load_image_rgb_bottom_up(silv_p)[..., 0]
    flow_map = _load_image_rgb_bottom_up(flow_p) if flow_p.exists() else None

    me = body.data
    me.calc_loop_triangles()
    V = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
    v_nrm = np.array([v.normal[:] for v in me.vertices], dtype=np.float64)
    uv_lay = me.uv_layers.active
    if uv_lay is None:
        return [], {"detected": False, "reason": "no_uv"}

    v_uv = np.zeros((len(V), 2), dtype=np.float64)
    v_seen = np.zeros(len(V), dtype=bool)
    for poly in me.polygons:
        for vi, li in zip(poly.vertices, poly.loop_indices):
            if not v_seen[vi]:
                u, v = uv_lay.data[li].uv
                v_uv[vi, 0] = u
                v_uv[vi, 1] = v
                v_seen[vi] = True

    dx = V[:, 0] - eye_mid[0]
    dy = V[:, 1] - eye_mid[1]
    dz = V[:, 2] - eye_mid[2]
    adx = np.abs(dx)

    # Reject anatomical lip regions at candidate vertices. Validate the
    # projected roots and tips separately in expressive poses.
    mouth_obj = next((o for o in bpy.data.objects if o.type == "MESH" and "mouth" in o.name.lower()), None)
    if mouth_obj is not None and len(mouth_obj.data.vertices) > 20:
        mv = np.array([v.co[:] for v in mouth_obj.data.vertices], dtype=np.float64)
        ant_m = mv[mv[:, 1] < np.percentile(mv[:, 1], 25)]
        lip_z_world = float(np.median(ant_m[:, 2]))
        lip_hw = max(float(0.5 * (ant_m[:, 0].max() - ant_m[:, 0].min())) + 0.005, 0.36 * ipd)
    else:
        lip_z_world = float(eye_mid[2] - 1.075 * ipd)
        lip_hw = 0.38 * ipd
    lip_z = lip_z_world - float(eye_mid[2])
    dz_lip = dz - lip_z
    lip_v_rad = np.where(dz_lip >= 0.0, 0.075 * ipd, 0.125 * ipd)
    in_lips = (((dx / max(lip_hw, 0.35 * ipd)) ** 2 + (dz_lip / np.maximum(lip_v_rad, 1e-4)) ** 2) < 1.0) & (dy < 0.04 * ipd)
    # Strict nostril wing & nose bridge exclusion (lets center philtrum under septum grow mustache cleanly!)
    nose_center = (adx < 0.19 * ipd) & (dz > lip_z + 0.34 * ipd) & (dz < -0.16 * ipd) & (dy < 0.05 * ipd)
    nose_wings = (adx >= 0.19 * ipd) & (adx < 0.35 * ipd) & (dz > lip_z + 0.27 * ipd) & (dz < -0.16 * ipd) & (dy < 0.05 * ipd)
    in_nose = nose_center | nose_wings

    # Complete continuous anatomical region masks matching `facial_hair_decomp.py`
    # Keep candidate support away from the lateral orbit.
    eye_corner_ex = (
        (((adx - 0.54 * ipd) / (0.34 * ipd)) ** 2 + (dz / (0.32 * ipd)) ** 2) < 1.0
    ) & (dy < 0.34 * ipd)
    cheek_top_z = -0.42 * ipd - 0.16 * ipd * np.clip(1.0 - adx / (0.85 * ipd), 0.0, 1.0)
    mustache = (adx < 0.58 * ipd) & (dz <= lip_z + 0.35 * ipd) & (dz >= lip_z + 0.05 * ipd) & (dy < 0.14 * ipd) & (~in_lips) & (~in_nose)
    jaw_chin = (adx < 1.22 * ipd) & (dz < cheek_top_z) & (dz > -1.84 * ipd) & (dy < 0.88 * ipd) & (~in_lips) & (~in_nose)
    sideburn = (adx > 0.72 * ipd) & (adx < 1.26 * ipd) & (dz >= -0.95 * ipd) & (dz <= -0.06 * ipd) & (dy > 0.18 * ipd) & (dy < 0.90 * ipd)
    upper_neck = (adx < 0.88 * ipd) & (dz <= -1.70 * ipd) & (dz > -2.02 * ipd) & (dy < 0.44 * ipd)

    # Sample observed density, color, silver fraction, and flow at every candidate vertex!
    cand_mask = (mustache | jaw_chin | sideburn | upper_neck) & (~eye_corner_ex) & v_seen
    cand_idx = np.flatnonzero(cand_mask)
    if len(cand_idx) < 80:
        return [], {"detected": False, "reason": "no_beard_zone_verts"}

    c_uv = v_uv[cand_idx]
    c_dens = _sample_uv_map(dens_map, c_uv)
    c_col = _sample_uv_map(col_map, c_uv)
    c_silv = _sample_uv_map(silv_map, c_uv)
    c_flow = _sample_uv_map(flow_map, c_uv) if flow_map is not None else None

    # Clean submental neck fade & soft sideburn upper taper (eliminates isolated neck specks & hard sideburn top!)
    neck_fade = np.clip((dz[cand_idx] - (-1.82 * ipd)) / (0.28 * ipd), 0.0, 1.0)
    sb_top_fade = np.where(
        sideburn[cand_idx],
        np.clip((-0.14 * ipd - dz[cand_idx]) / (0.22 * ipd), 0.0, 1.0),
        1.0,
    )
    min_d = np.where(dz[cand_idx] < -1.68 * ipd, 0.28, 0.18)
    weights = np.where(c_dens > min_d, np.power(c_dens, 1.25) * neck_fade * sb_top_fade, 0.0)
    if float(weights.sum()) < 1.0:
        return [], {"detected": False, "reason": "zero_observed_density"}

    cov_frac = float((c_dens > 0.25).mean())
    # Each site produces two crossed ribbons, four triangles total.
    target_cards = max(max_cards, 15500)
    n_spawn = int(np.clip(target_cards * min(1.0, cov_frac / 0.34), 9500, target_cards))
    chosen_local = _draw_sites(cand_idx, weights, n_spawn, seed)

    roots = []
    for ci, li in enumerate(chosen_local):
        rng = _site_stream(seed, ci)
        vi = int(cand_idx[li])
        p = V[vi].copy()
        n = v_nrm[vi].copy()
        nl = np.linalg.norm(n)
        n = (n / nl) if nl > 1e-6 else np.array([0.0, -1.0, 0.0])

        t1 = np.cross(n, np.array([0.0, 0.0, 1.0]))
        t1 = (t1 / np.linalg.norm(t1)) if np.linalg.norm(t1) > 1e-4 else np.array([1.0, 0.0, 0.0])
        t2 = np.cross(n, t1)

        # Even fine-grain surface scatter (~2.0 mm tangent jitter) across triangles
        p_j = p + t1 * rng.uniform(-0.0020, 0.0020) + t2 * rng.uniform(-0.0020, 0.0020)

        # Three length bands mix stubble, body and outer whiskers.
        mod_r = ci % 20
        layer = 0 if mod_r < 10 else (1 if mod_r < 17 else 2)
        d_local = float(np.clip(c_dens[li], 0.16, 1.0))
        # Natural perimeter feathering: shorter, finer hairs where beard density fades along upper cheek & neck!
        edge_scale = 0.55 + 0.45 * np.clip((d_local - 0.16) / 0.55, 0.0, 1.0)

        s_x = 1.0 if dx[vi] >= 0 else -1.0
        if mustache[vi]:
            flow = np.array([0.52 * s_x, -0.18, -0.84], dtype=np.float64)
            base_l = (0.0030, 0.0046) if layer == 0 else ((0.0042, 0.0058) if layer == 1 else (0.0050, 0.0068))
        elif sideburn[vi]:
            flow = np.array([0.06 * s_x, 0.28, -0.95], dtype=np.float64)
            base_l = (0.0028, 0.0044) if layer == 0 else ((0.0038, 0.0054) if layer == 1 else (0.0046, 0.0064))
        elif upper_neck[vi]:
            flow = np.array([-0.08 * s_x, -0.14, -0.96], dtype=np.float64)
            sc_n = max(0.38, float(neck_fade[li]))
            base_l = (0.0022 * sc_n, 0.0038 * sc_n)
        else:
            is_chin = (adx[vi] < 0.48 * ipd) and (dz[vi] < -1.04 * ipd)
            chin_boost = 1.22 if is_chin else 1.05
            flow = np.array([0.14 * s_x, 0.28 if adx[vi] > 0.38 * ipd else -0.12, -0.94], dtype=np.float64)
            if layer == 0:
                base_l = (0.0030 * chin_boost, 0.0048 * chin_boost)
            elif layer == 1:
                base_l = (0.0044 * chin_boost, 0.0062 * chin_boost)
            else:
                base_l = (0.0054 * chin_boost, 0.0074 * chin_boost)

        flen = float(rng.uniform(base_l[0], base_l[1]) * edge_scale)

        if c_flow is not None:
            coh = float(c_flow[li, 2])
            if coh > 0.25:
                fx_im = (float(c_flow[li, 0]) - 0.5) * 2.0
                flow[0] += 0.20 * coh * fx_im * s_x

        flow /= max(np.linalg.norm(flow), 1e-6)
        tang_f = flow - n * float(np.dot(flow, n))
        tang_f = (tang_f / np.linalg.norm(tang_f)) if np.linalg.norm(tang_f) > 1e-4 else t2
        tang_f = tang_f + t1 * rng.uniform(-0.18, 0.18)
        tang_f /= max(np.linalg.norm(tang_f), 1e-6)
        # Tilt longer fibres away from the underlying cheek surface.
        lift = 0.28 if layer == 0 else (0.36 if layer == 1 else 0.44)
        grow_dir = tang_f * (1.0 - 0.28 * lift) + n * lift
        grow_dir /= np.linalg.norm(grow_dir)

        # True image-reconstructed strand color with realistic individual silver-gray salt-and-pepper threads!
        obs_rgb = c_col[li].astype(np.float64)
        p_silv = float(np.clip(c_silv[li], 0.0, 1.0))
        is_silver = False
        if p_silv > 0.08 and rng.random() < min(0.38, p_silv * 0.68):
            # Realistic translucent silver-gray whiskers (NEVER blown-out chalk white!)
            is_silver = True
            w_val = float(rng.uniform(0.56, 0.74))
            strand_rgb = np.array([w_val, w_val * 0.985, w_val * 0.96], dtype=np.float64)
        else:
            tone_j = float(rng.uniform(0.76, 1.14))
            strand_rgb = np.clip(obs_rgb * (0.82 * tone_j), 0.085, 0.72)
            if p_silv > 0.04 and rng.random() < p_silv * 0.45:
                ash_l = float(rng.uniform(0.42, 0.56))
                strand_rgb = 0.45 * strand_rgb + 0.55 * np.array([ash_l, ash_l * 0.97, ash_l * 0.94])

        # Fine organic ribbon widths (1.05 - 1.90 mm) for crossed V-pairs with staggered pore-embedded roots
        if is_silver:
            col_idx = 3
            wid = float(rng.uniform(0.00105, 0.00142))
        elif layer == 0:
            col_idx = 0
            wid = float(rng.uniform(0.00148, 0.00190) * (0.80 + 0.20 * edge_scale))
        elif layer == 1:
            col_idx = int(rng.integers(1, 3))
            wid = float(rng.uniform(0.00128, 0.00168) * (0.80 + 0.20 * edge_scale))
        else:
            col_idx = 3
            wid = float(rng.uniform(0.00105, 0.00140))

        roots.append(
            {
                "pos": p_j,
                "nrm": n,
                "dir": grow_dir,
                "len": flen,
                "wid": wid,
                "col": col_idx,
                "n_cols": 4,
                "rgb": strand_rgb,
                "layer": layer,
                "roll": float(rng.uniform(-0.24, 0.24)),
            }
        )

    diag = {
        "detected": True,
        "mode": "image_driven_beard_obs_3layer",
        "beard_coverage": round(cov_frac, 4),
        "spawned_cards": len(roots),
        "silver_mean": meta.get("silver_mean_in_beard"),
    }
    return roots, diag


def build_rooted_facial_hair(
    body: bpy.types.Object,
    albedo_img: bpy.types.Image,
    armature: bpy.types.Object | None,
    out_dir: str,
    prefix: str = "moppet",
    max_cards: int = 10800,
    beard_obs_dir: str | Path | None = None,
) -> tuple[bpy.types.Object | None, dict]:
    """Build the short facial-hair mesh, material and skin attachments."""
    import bmesh
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    eye_cs = []
    for o in bpy.data.objects:
        if o.type == "MESH" and "iris" in o.name.lower():
            vs = np.array([v.co[:] for v in o.data.vertices], dtype=np.float64)
            if len(vs):
                eye_cs.append(vs.mean(axis=0))
    if len(eye_cs) >= 2:
        eye_mid = 0.5 * (eye_cs[0] + eye_cs[1])
        ipd = max(float(np.linalg.norm(eye_cs[0] - eye_cs[1])), 0.055)
    else:
        vs = np.array([v.co[:] for v in body.data.vertices], dtype=np.float64)
        eye_mid = np.array([0.0, -0.05, float(vs[:, 2].max()) - 0.11], dtype=np.float64)
        ipd = 0.064

    for o in list(bpy.data.objects):
        if o.type == "MESH" and "facial_hair" in o.name.lower():
            bpy.data.objects.remove(o, do_unlink=True)

    obs_path = Path(beard_obs_dir) if beard_obs_dir else (Path(out_dir) / "beard_obs")
    if not (obs_path / "beard_decomp.json").exists():
        return None, {"detected": False, "reason": "no_beard_obs_decomp"}

    roots, diag = _sample_roots_from_beard_obs(body, obs_path, eye_mid, ipd, max_cards=max_cards)
    if not roots:
        return None, diag

    # Keep the original projection and polygon normals for the rest groom.
    # A BVH hit is a polygon index, not a unique deformation triangle.
    bm_skin = bmesh.new()
    bm_skin.from_mesh(body.data)
    bvh_skin = BVHTree.FromBMesh(bm_skin)
    bm_skin.free()
    skin = body.data
    source = skin.shape_keys.key_blocks[0].data if skin.shape_keys else skin.vertices
    base_co = np.empty((len(source), 3), dtype=np.float32)
    source.foreach_get("co", base_co.ravel())
    base_co = base_co.astype(np.float64)
    skin.calc_loop_triangles()
    triangles = np.empty((len(skin.loop_triangles), 3), dtype=np.int32)
    skin.loop_triangles.foreach_get("vertices", triangles.ravel())
    face_ids = np.empty(len(triangles), dtype=np.int32)
    skin.loop_triangles.foreach_get("polygon_index", face_ids)
    contacts: list[tuple[float, float, float]] = []
    hit_faces: list[int] = []

    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.verify()
    col_lay = bm.loops.layers.color.new("Col")

    for r in roots:
        p_in = Vector(r["pos"].tolist())
        hl, hn, hit, _ = bvh_skin.find_nearest(p_in)
        if hl is None or hn is None or hit is None or hn.length < 1e-6:
            continue
        contacts.append(tuple(hl))
        hit_faces.append(hit)
        hn_u = hn.normalized()
        # Anchor below the skin while maintaining the existing rest loft.
        p0 = hl - hn_u * 0.00035
        g_dir = Vector(r["dir"].tolist()).normalized()
        length_m = r["len"] * 1.18
        half_w = r["wid"] * 0.5

        side_base = g_dir.cross(hn_u)
        side_base = side_base.normalized() if side_base.length > 1e-5 else Vector((1.0, 0.0, 0.0))
        cw = 1.0 / int(r["n_cols"])

        # Write sRGB [0..1] into Blender BYTE_COLOR loop layer (`Col`) — Blender's glTF 2.0 exporter
        # automatically converts sRGB -> Linear ONCE into COLOR_0 (NEVER double-linearize!)
        rgb_srgb = np.clip(r["rgb"], 0.0, 1.0)
        root_col = (float(rgb_srgb[0] * 0.78), float(rgb_srgb[1] * 0.78), float(rgb_srgb[2] * 0.78), 1.0)
        tip_col = (float(min(1.0, rgb_srgb[0] * 1.08)), float(min(1.0, rgb_srgb[1] * 1.08)), float(min(1.0, rgb_srgb[2] * 1.08)), 1.0)

        # Crossed V-pair volumetric construction (±38° roll around growth axis):
        # At least one ribbon always faces camera broadside from front, 45°, AND pure 90° profile!
        v_pair_ang = math.radians(38.0)
        p_end_base = hl + g_dir * length_m + hn_u * max(length_m * 0.25, 0.00120)
        if r["layer"] == 2:
            p_end_base = p_end_base + Vector((0.0, 0.0, -length_m * 0.06))
        for pair_i, roll_delta in enumerate((-v_pair_ang, v_pair_ang)):
            ang_r = r["roll"] + roll_delta
            cr, sr = math.cos(ang_r), math.sin(ang_r)
            side = (side_base * cr + hn_u * sr).normalized()
            c_use = int(r["col"]) if (pair_i == 0 or int(r["col"]) == 3) else ((int(r["col"]) + 1) % 3)
            u0 = c_use * cw + 0.004
            u1 = (c_use + 1) * cw - 0.004
            tip_w = half_w * (0.64 if r["layer"] == 2 else 0.72)
            p_end = p_end_base + side * (half_w * (0.14 if pair_i == 0 else -0.14))
            v00 = bm.verts.new(p0 - side * half_w)
            v01 = bm.verts.new(p0 + side * half_w)
            v20 = bm.verts.new(p_end - side * tip_w)
            v21 = bm.verts.new(p_end + side * tip_w)
            f = bm.faces.new((v00, v01, v21, v20))
            f.smooth = True
            for loop, uv_pt, vc in zip(f.loops, ((u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)), (root_col, root_col, tip_col, tip_col)):
                loop[uv_lay].uv = uv_pt
                loop[col_lay] = vc

    if not contacts:
        bm.free()
        return None, {"detected": False, "reason": "no_facial_hair_contacts"}

    me = bpy.data.meshes.new(f"{prefix}_facial_hair")
    bm.to_mesh(me)
    bm.free()
    fh_obj = bpy.data.objects.new(f"{prefix}_facial_hair", me)
    bpy.context.collection.objects.link(fh_obj)
    if hasattr(fh_obj, "visible_shadow"):
        fh_obj.visible_shadow = False

    # Neutral strand alpha atlas * per-vertex COLOR_0 -> exports cleanly to glTF 2.0 (Base Color = Texture * COLOR_0!)
    atlas_img = _create_neutral_strand_alpha_atlas(out_dir, prefix=prefix)
    mat = bpy.data.materials.new(name=f"{prefix}_facial_hair")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = atlas_img
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(tex.outputs["Color"], mul.inputs[6])   # A
    nt.links.new(vcol.outputs["Color"], mul.inputs[7])  # B
    nt.links.new(mul.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.50
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.28
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.28
        bsdf.inputs["Sheen Roughness"].default_value = 0.54
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "DITHERED"
    if hasattr(mat, "blend_method"):
        mat.blend_method = "HASHED"
    fh_obj.data.materials.append(mat)

    # Each site creates exactly eight consecutive vertices. Use the original
    # surface hit rather than searching from buried edges or raised tips.
    indices = _contact_triangles(np.asarray(contacts), np.asarray(hit_faces), base_co, triangles, face_ids)
    weights = _root_weights(np.asarray(contacts), base_co[indices])
    fh_co = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
    if len(fh_co) != 8 * len(indices):
        raise RuntimeError("Facial hair pair topology changed during mesh conversion")

    if armature is not None:
        fh_obj.parent = armature
        mod = fh_obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = armature
        names = {g.index: g.name for g in body.vertex_groups}
        groups = {
            int(i): [
                (names[g.group], float(g.weight)) for g in body.data.vertices[int(i)].groups
                if g.group in names and g.weight > 0
            ]
            for i in np.unique(indices)
        }
        dst_vgs: dict[str, bpy.types.VertexGroup] = {}
        for site, (tri, w) in enumerate(zip(indices, weights)):
            members = list(range(site * 8, site * 8 + 8))
            for bname, weight in _root_influences(tri, w, groups):
                if bname not in dst_vgs:
                    dst_vgs[bname] = fh_obj.vertex_groups.new(name=bname)
                dst_vgs[bname].add(members, weight, "REPLACE")

    if body.data.shape_keys:
        fh_obj.shape_key_add(name="Basis", from_mix=False)
        fh_obj.data.shape_keys.use_relative = True
        for kb in list(body.data.shape_keys.key_blocks)[1:]:
            kb_co = np.empty(base_co.shape, dtype=np.float32)
            kb.data.foreach_get("co", kb_co.ravel())
            delta = _root_displacements(base_co, kb_co, indices, weights)
            if np.max(np.abs(delta)) < 2e-5:
                continue
            new_kb = fh_obj.shape_key_add(name=kb.name, from_mix=False)
            new_kb.value = 0.0
            posed = fh_co.reshape(-1, 8, 3) + delta[:, None, :]
            new_kb.data.foreach_set("co", posed.astype(np.float32).ravel())

    diag["verts"] = len(fh_obj.data.vertices)
    diag["tris"] = len(fh_obj.data.polygons) * 2
    print(f"[build_facial_hair] R06.1 image-driven 3-layer 3D beard built: cards={len(roots)} verts={diag['verts']} tris={diag['tris']}", flush=True)
    return fh_obj, diag

"""4K/2K Multi-Channel Procedural Hair Strand Atlas Baker (CC0, color-calibrated to reference hair).

Generates 8 distinct curved-strand clump tiles across U [0..1] (root at V=0 top of PNG, tapered tips at V=1 bottom):
  Tiles 0-2: Dense inner volume clumps (solid root-to-mid coverage, feathered tapered tips)
  Tiles 3-4: Layered breakup clumps (visible strand separation + wave)
  Tile 5:    Feathered parting-arch strands (soft feathered root + smooth arch highlight)
  Tile 6:    Ultra-fine wispy baby-hair hairline transition (delicate tapered roots & tips)
  Tile 7:    Loose tapered outer flyaways (sparse thin micro-strands)

Outputs:
  - hair_atlas_rgba.png        (sRGB albedo + smooth feathered root & tapered tip alpha)
  - hair_atlas_opaque.png      (seamless strand-textured inner shell + feathered root/hem alpha)
  - hair_atlas_shell_normal.png(seamless cylindrical strand normals for inner shell)
  - hair_atlas_normal.png      (cylindrical micro-strand tangent normals)
  - hair_atlas_flow_id_rt.png  (RG = flow tangent, B = strand ID, A = root-to-tip gradient)
  - hair_atlas_depth_ao.png    (self-shadowing depth AO)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from moppet.skin.rust_ops import uv_dilate


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def bake_hair_strand_atlas(
    out_dir: str | Path,
    *,
    root_srgb: tuple[float, float, float] = (0.45, 0.39, 0.33),
    mid_srgb: tuple[float, float, float] = (0.78, 0.72, 0.64),
    tip_srgb: tuple[float, float, float] = (0.86, 0.81, 0.74),
    warmth_shift: float = 0.0,
    root_darkness: float = 0.32,
    size: int = 2048,
    seed: int = 2026,
) -> dict[str, str]:
    """Bake synchronized multi-channel hair strand atlas textures (up to 4096px) calibrated to reference colors."""
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    size = int(np.clip(size, 256, 4096))
    n_tiles = 8
    tile_w = size // n_tiles
    size = tile_w * n_tiles
    h = size

    albedo = np.zeros((h, size, 3), dtype=np.float32)
    alpha = np.zeros((h, size), dtype=np.float32)
    nx_map = np.zeros((h, size), dtype=np.float32)
    ny_map = np.zeros((h, size), dtype=np.float32)
    nz_map = np.ones((h, size), dtype=np.float32)
    flow_x = np.full((h, size), 0.5, dtype=np.float32)
    flow_y = np.full((h, size), 1.0, dtype=np.float32)
    strand_id = np.full((h, size), 0.5, dtype=np.float32)
    depth_ao = np.zeros((h, size), dtype=np.float32)

    # Calibrate root/mid/tip colors with warmth_shift, root_darkness, and subtle AgX blonde warmth lift
    warm = np.array([warmth_shift * 0.12, warmth_shift * 0.04, -warmth_shift * 0.10], dtype=np.float32)
    c_mid = np.clip(np.array(mid_srgb, dtype=np.float32) + warm, 0.03, 0.98)
    c_tip = np.clip(np.array(tip_srgb, dtype=np.float32) + warm * 1.15, 0.04, 0.99)
    # Prevent warm pale/champagne blonde hair from rendering muted grey under AgX while keeping neutral grey/white hair un-yellowed (W-423)
    if float(np.mean(c_mid)) > 0.50 and float(c_mid[0] - c_mid[2]) > 0.025:
        blonde_lift = np.array([1.10, 1.07, 1.01], dtype=np.float32)
        c_mid = np.clip(c_mid * blonde_lift, 0.04, 0.98)
        c_tip = np.clip(c_tip * blonde_lift, 0.05, 0.99)
    c_root = np.clip(
        np.array(root_srgb, dtype=np.float32) * (1.0 - 0.45 * root_darkness) + c_mid * (0.35 * (1.0 - root_darkness)),
        0.02,
        0.92,
    )

    # Tile specs: (n_strands, width_px_range, wave_amp, root_spread, min_len, max_len, density_boost, root_fade, tip_fade)
    # Smart-Hair style multi-density strand atlas: rich per-strand separation, long staggered tapered tips (zero blunt ends!)
    tile_specs = [
        (240, (1.15, 2.35), 3.6, 0.88, 0.62, 0.98, 1.08, 0.06, 0.28), # 0: dense inner volume A
        (225, (1.05, 2.20), 4.8, 0.86, 0.58, 0.97, 1.04, 0.06, 0.30), # 1: dense inner volume B
        (210, (1.00, 2.05), 4.2, 0.84, 0.56, 0.97, 1.00, 0.07, 0.30), # 2: dense inner volume C
        (165, (0.90, 1.85), 6.5, 0.82, 0.50, 0.98, 0.96, 0.09, 0.32), # 3: layered S-wave breakup clump A
        (150, (0.85, 1.70), 7.2, 0.80, 0.46, 0.97, 0.92, 0.09, 0.34), # 4: layered S-wave breakup clump B
        (165, (0.80, 1.65), 4.8, 0.82, 0.54, 0.96, 0.96, 0.16, 0.32), # 5: sweeping bangs & parting-arch strands
        (92, (0.60, 1.15), 5.8, 0.76, 0.32, 0.86, 0.78, 0.24, 0.36),  # 6: ultra-fine wispy baby-hair hairline
        (46, (0.55, 1.05), 9.4, 0.72, 0.42, 0.96, 0.74, 0.16, 0.38),  # 7: loose tapered outer flyaways
    ]

    rng = np.random.default_rng(seed)
    scale_x = tile_w / 256.0
    scale_y = h / 2048.0

    # V=0 at top of image (root) -> V=1 at bottom of image (tip); Blender/glTF bottom-up maps v=1 to top (root)
    v_lin = np.linspace(0.0, 1.0, h, dtype=np.float32)

    for t_idx, (n_strands, w_rng, wave_amp, spread, min_len, max_len, dens, root_fade_len, tip_fade_len) in enumerate(tile_specs):
        x_off = t_idx * tile_w
        # Local tile buffers
        t_alb = np.zeros((h, tile_w, 3), dtype=np.float32)
        t_alp = np.zeros((h, tile_w), dtype=np.float32)
        t_nx = np.zeros((h, tile_w), dtype=np.float32)
        t_ny = np.zeros((h, tile_w), dtype=np.float32)
        t_nz = np.ones((h, tile_w), dtype=np.float32)
        t_fx = np.full((h, tile_w), 0.5, dtype=np.float32)
        t_fy = np.full((h, tile_w), 1.0, dtype=np.float32)
        t_id = np.full((h, tile_w), 0.5, dtype=np.float32)
        t_dep = np.zeros((h, tile_w), dtype=np.float32)

        # Draw back-to-front by strand depth so overlapping clumps have natural depth AO
        depths = np.linspace(0.15, 1.0, n_strands, dtype=np.float32)
        rng.shuffle(depths)
        order = np.argsort(depths)

        for idx in order:
            z_d = float(depths[idx])
            # Keep margin away from tile borders so zero straight card edges ever appear
            margin = tile_w * (0.5 * (1.0 - spread))
            x0 = float(rng.uniform(margin, tile_w - margin))
            clump_pull = float(rng.uniform(-0.18, 0.18)) * tile_w
            freq = float(rng.uniform(1.2, 3.2)) * math.pi
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            amp = float(rng.uniform(0.4, 1.0)) * wave_amp * scale_x
            length = float(rng.uniform(min_len, max_len))
            root_start = float(rng.uniform(0.015, 0.14 if t_idx == 6 else (0.10 if t_idx >= 5 else 0.045)))
            base_w = float(rng.uniform(w_rng[0], w_rng[1])) * scale_x
            sid = float(rng.uniform(0.05, 0.95))
            # Rich per-strand tonal contrast (luminous platinum highlights over deeper shadowed under-strands!)
            tone_jit = float(rng.uniform(0.70, 1.22))

            # Centerline x(v) and derivative dx/dv
            v_rel = np.clip((v_lin - root_start) / max(length - root_start, 1e-3), 0.0, 1.0)
            # Gentle taper inward toward tip so clump converges organically to a point
            taper_center = 0.5 * tile_w + (x0 - 0.5 * tile_w) * (1.0 - 0.36 * (v_rel ** 1.35))
            xs = taper_center + clump_pull * (v_rel ** 1.8) * 0.25 + amp * np.sin(freq * v_rel + phase) * (0.25 + 0.75 * v_rel)
            dxs = np.gradient(xs)

            # Strand active y range
            y0 = int(root_start * (h - 1))
            y1 = min(h - 1, int(length * (h - 1)))
            if y1 <= y0 + 8:
                continue

            # Compute smoothstep-feathered root & long feathery tapered tip alpha + width along y
            ys = np.arange(y0, y1 + 1, dtype=np.int32)
            vr = v_rel[ys]
            a_root = _smoothstep(0.0, root_fade_len, vr)
            a_tip = _smoothstep(0.0, tip_fade_len, 1.0 - vr)
            w_y = base_w * (0.30 + 0.70 * a_tip) * (0.60 + 0.40 * a_root)

            # Color gradient: root -> mid -> tip modulated by deeper depth AO & strand tone jitter
            c_y = np.where(
                vr[:, None] < 0.35,
                c_root[None, :] + (c_mid - c_root)[None, :] * (vr[:, None] / 0.35),
                c_mid[None, :] + (c_tip - c_mid)[None, :] * ((vr[:, None] - 0.35) / 0.65),
            )
            ao_shade = 0.46 + 0.54 * z_d
            c_y = np.clip(c_y * tone_jit * ao_shade, 0.0, 1.0)

            # Rasterize strand scanline-by-scanline cleanly into tile buffer
            x_c = xs[ys]
            dx_c = dxs[ys]
            a_v = np.clip(a_root * a_tip * dens, 0.0, 1.0)
            # Tangent unit vector in tile pixel space (scaled cleanly for pixel aspect)
            t_len = np.sqrt(dx_c * dx_c + 1.0)
            tx_v = dx_c / t_len
            ty_v = 1.0 / t_len

            max_rad = max(1, min(12, int(math.ceil(base_w + 1.5))))
            for off in range(-max_rad, max_rad + 1):
                xi = np.rint(x_c).astype(np.int32) + off
                valid = (xi >= 1) & (xi < tile_w - 1)
                if not np.any(valid):
                    continue
                yv = ys[valid]
                xv = xi[valid]
                dist = (xv.astype(np.float32) - x_c[valid]) / np.maximum(w_y[valid], 0.45)
                prof = np.clip(1.0 - dist * dist, 0.0, 1.0)
                sa = prof * a_v[valid]
                mask = sa > 0.02
                if not np.any(mask):
                    continue
                yv = yv[mask]
                xv = xv[mask]
                sa = sa[mask]
                d_norm = np.clip(dist[mask], -0.95, 0.95)

                # Porter-Duff over blending with depth update
                old_a = t_alp[yv, xv]
                out_a = sa + old_a * (1.0 - sa)
                blend = sa / np.maximum(out_a, 1e-5)

                t_alb[yv, xv] = t_alb[yv, xv] * (1.0 - blend[:, None]) + c_y[valid][mask] * blend[:, None]
                t_alp[yv, xv] = np.clip(out_a, 0.0, 1.0)
                # Cylindrical strand normal across width
                snx = d_norm
                snz = np.sqrt(np.maximum(1.0 - snx * snx, 0.05))
                t_nx[yv, xv] = t_nx[yv, xv] * (1.0 - blend) + snx * blend
                t_ny[yv, xv] = t_ny[yv, xv] * (1.0 - blend) + (-0.12 * tx_v[valid][mask]) * blend
                t_nz[yv, xv] = t_nz[yv, xv] * (1.0 - blend) + snz * blend
                t_fx[yv, xv] = 0.5 + 0.5 * tx_v[valid][mask]
                t_fy[yv, xv] = 0.5 + 0.5 * ty_v[valid][mask]
                t_id[yv, xv] = sid
                t_dep[yv, xv] = np.maximum(t_dep[yv, xv], z_d * sa)

        # Enforce smooth tile-level root feather & tip taper so ZERO hard horizontal edges ever appear!
        tile_root_env = _smoothstep(0.0, 0.14 if t_idx == 6 else (0.09 if t_idx >= 5 else 0.035), v_lin)
        tile_tip_env = 1.0 - _smoothstep(0.84 if t_idx >= 6 else 0.88, 0.992, v_lin)
        t_alp = np.clip(t_alp * (tile_root_env * tile_tip_env)[:, None], 0.0, 1.0)

        # Bleed local strand colors into transparent background (prevents dark/light mipmap fringe!)
        has_strand = (t_alp > 0.04).astype(np.float32)
        bg_seed = np.where(has_strand[..., None] > 0.5, t_alb, c_mid[None, None, :])
        bg_fill = uv_dilate(bg_seed, has_strand, iterations=3) if np.any(has_strand > 0.5) else bg_seed
        albedo[:, x_off : x_off + tile_w] = bg_fill
        alpha[:, x_off : x_off + tile_w] = t_alp
        nx_map[:, x_off : x_off + tile_w] = t_nx
        ny_map[:, x_off : x_off + tile_w] = t_ny
        nz_map[:, x_off : x_off + tile_w] = t_nz
        flow_x[:, x_off : x_off + tile_w] = t_fx
        flow_y[:, x_off : x_off + tile_w] = t_fy
        strand_id[:, x_off : x_off + tile_w] = t_id
        depth_ao[:, x_off : x_off + tile_w] = t_dep

    # Normalize normal map
    n_stack = np.stack([nx_map, ny_map, nz_map], axis=-1)
    n_stack /= np.maximum(np.linalg.norm(n_stack, axis=-1, keepdims=True), 1e-6)
    n_rgb = np.clip((n_stack * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    # Compose RGBA color+alpha atlas
    rgba = np.zeros((h, size, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(albedo * 255.0, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)

    # Compose glTF-native SEAMLESS full-width feathered-hem RGBA strand texture for the sculpted inner hair shell:
    # Tile ONLY the dense interior of Tile 0 (avoiding inter-tile blank gaps!) seamlessly across the full UV width
    # so EVERY millimeter of the sculpted hair volume has crisp continuous strands (ZERO smooth blank patches!).
    # Top 72% is 100% solid opaque (ZERO bald holes!), bottom 28% fades into wispy individual strand alpha!
    rt_grad = np.broadcast_to(v_lin[:, None], (h, size))
    bg_grad = (1.0 - rt_grad[..., None]) * c_root[None, None, :] + rt_grad[..., None] * (0.45 * c_mid + 0.55 * c_tip)[None, None, :]
    # Extract the dense strand core of Tile 0 (12%..88% of tile_w) and mirror-tile seamlessly across full width!
    m0 = int(tile_w * 0.14)
    m1 = int(tile_w * 0.86)
    core_alb = albedo[:, m0:m1, :]
    core_alp = alpha[:, m0:m1]
    pair_alb = np.concatenate([core_alb, core_alb[:, ::-1, :]], axis=1)
    pair_alp = np.concatenate([core_alp, core_alp[:, ::-1]], axis=1)
    n_rep = int(math.ceil(size / float(pair_alb.shape[1])))
    shell_alb_raw = np.tile(pair_alb, (1, n_rep, 1))[:, :size, :]
    shell_alp_raw = np.tile(pair_alp, (1, n_rep))[:, :size]
    # Boost strand micro-contrast slightly on shell so strands read crisp and silky at any camera distance.
    # Softly feather top hairline edge (rt < 0.07) and bottom hem (rt > 0.72) into wispy strand alpha
    # so the scalp transition cap never draws a hard semicircular helmet line on the forehead!
    opaque_rgb = np.clip(shell_alb_raw * shell_alp_raw[..., None] + bg_grad * (1.0 - shell_alp_raw[..., None]), 0.0, 1.0)
    root_soft = _smoothstep(0.0, 0.06, rt_grad)
    hem_blend = _smoothstep(0.72, 0.88, rt_grad)
    hem_tip_fade = 1.0 - _smoothstep(0.90, 0.995, rt_grad)
    shell_alpha = root_soft * ((1.0 - hem_blend) * 1.0 + hem_blend * np.clip(shell_alp_raw * 1.25, 0.0, 1.0) * hem_tip_fade)
    opaque_rgba = np.zeros((h, size, 4), dtype=np.uint8)
    opaque_rgba[..., :3] = np.clip(opaque_rgb * 255.0, 0, 255).astype(np.uint8)
    opaque_rgba[..., 3] = np.clip(shell_alpha * 255.0, 0, 255).astype(np.uint8)

    # Matching seamless full-width normal map for the sculpted shell (same mirror-tiled strand core!)
    core_nrm = n_rgb[:, m0:m1, :]
    pair_nrm = np.concatenate([core_nrm, core_nrm[:, ::-1, :]], axis=1)
    shell_nrm_u8 = np.tile(pair_nrm, (1, n_rep, 1))[:, :size, :]

    # Compose Flow + StrandID + RootToTip RGBA map
    flow_rgba = np.zeros((h, size, 4), dtype=np.uint8)
    flow_rgba[..., 0] = np.clip(flow_x * 255.0, 0, 255).astype(np.uint8)
    flow_rgba[..., 1] = np.clip(flow_y * 255.0, 0, 255).astype(np.uint8)
    flow_rgba[..., 2] = np.clip(strand_id * 255.0, 0, 255).astype(np.uint8)
    flow_rgba[..., 3] = np.clip(rt_grad * 255.0, 0, 255).astype(np.uint8)

    depth_u8 = np.clip(depth_ao * 255.0, 0, 255).astype(np.uint8)

    p_rgba = out_path / "hair_atlas_rgba.png"
    p_opaque = out_path / "hair_atlas_opaque.png"
    p_shell_nrm = out_path / "hair_atlas_shell_normal.png"
    p_nrm = out_path / "hair_atlas_normal.png"
    p_flow = out_path / "hair_atlas_flow_id_rt.png"
    p_dep = out_path / "hair_atlas_depth_ao.png"

    Image.fromarray(rgba).save(p_rgba)
    Image.fromarray(opaque_rgba).save(p_opaque)
    Image.fromarray(shell_nrm_u8).save(p_shell_nrm)
    Image.fromarray(n_rgb).save(p_nrm)
    Image.fromarray(flow_rgba).save(p_flow)
    Image.fromarray(depth_u8).save(p_dep)

    return {
        "rgba": str(p_rgba),
        "opaque": str(p_opaque),
        "shell_normal": str(p_shell_nrm),
        "normal": str(p_nrm),
        "flow_id_rt": str(p_flow),
        "depth_ao": str(p_dep),
    }

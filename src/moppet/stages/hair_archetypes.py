"""Track 1 CC0 4-Layer Groomed Curved-Section Hair-Card Archetype Generator & Library Loader.

Provides 4 studio-grade CC0 hair-card archetypes:
  1. side_part_bob         — Side-parted chin-length bob with root lift, ear tuck, tapered turned-under ends
  2. long_straight         — Long straight layered hair past shoulders
  3. medium_layered_wave   — Shoulder-length layered wavy hair
  4. short_textured_crop   — Short layered crop hugging crown & nape

Every archetype uses an explicit 4-layer groomed hair structure built with Rust-accelerated
curved V/arc-section strips (`build_hair_card_strips_fast`) and pointed tapered tips (zero
blunt quad ends):
  - Layer 0 (`scalp_transition`):          Alpha-feathered scalp root-blend transition cards + recessed feathered cap
  - Layer 1 (`baby_hair`):                 Ultra-fine wispy micro-cards along forehead hairline, temples, sideburns & part
  - Layer 2 (`inner_volume`):              Dense curved inner volume cards preventing bald gaps from any angle
  - Layer 3 (`outer_clumps_and_flyaways`): Layered tapered directional clumps, parting arch, and loose outer flyaways
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from moppet.skin.rust_ops import build_hair_card_strips_fast, compute_rolls_from_out_normals


ARCHETYPE_NAMES = (
    "side_part_bob",
    "long_straight",
    "medium_layered_wave",
    "short_textured_crop",
)

HAIR_LAYER_NAMES: dict[int, str] = {
    0: "scalp_transition",
    1: "baby_hair",
    2: "inner_volume",
    3: "outer_clumps_and_flyaways",
}


@dataclass
class HairCardMesh:
    verts: np.ndarray                         # (V, 3) float32
    faces: np.ndarray                         # (F, 3) int32
    uvs: np.ndarray                           # (V, 2) float32 (root at v=1 in glTF/Blender bottom-up, tip at v=0)
    is_root: np.ndarray                       # (V,) bool — scalp-locked root vertices for TPS cage anchoring
    layer_id: np.ndarray                      # (V,) int32 — 0=scalp_transition, 1=baby_hair, 2=inner_volume, 3=outer_clumps_and_flyaways
    cap_verts: np.ndarray                     # (Vc, 3) float32 sculpted strand-textured inner hair shell
    cap_faces: np.ndarray                     # (Fc, 3) int32
    archetype: str
    cap_uvs: np.ndarray | None = None         # (Vc, 2) float32 longitudinal strand UVs for inner hair shell
    normals: np.ndarray | None = None         # (V, 3) float32 smooth outward unit vertex normals
    tangents: np.ndarray | None = None        # (V, 3) float32 true per-vertex unit strand growth tangents
    root_tip: np.ndarray | None = None        # (V,) float32 per-vertex [0..1] root-to-tip parameter
    strand_id: np.ndarray | None = None       # (V,) float32 per-vertex decorrelated strand ID in [0.05..0.95]
    layer_metadata: dict[str, dict[str, int]] | None = None  # named 4-layer summary (verts/faces/strands)
    vertex_ao: np.ndarray | None = None       # (V,) float32 Smart Hair root/inner-layer AO tint in [0.55..1.10]


def _estimate_skull_ellipsoid(head_verts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate exact skull center and semi-axes (rx, ry, rz) from upper cranium bounds (excluding nose/jaw)."""
    z_max = float(head_verts[:, 2].max())
    cran = head_verts[head_verts[:, 2] > z_max - 0.12]
    if len(cran) < 20:
        cran = head_verts
    x_min, x_max = float(np.percentile(cran[:, 0], 1)), float(np.percentile(cran[:, 0], 99))
    y_min, y_max = float(np.percentile(cran[:, 1], 1)), float(np.percentile(cran[:, 1], 99))
    center = np.array(
        [
            0.5 * (x_min + x_max),
            0.5 * (y_min + y_max),
            float(z_max - 0.100),
        ],
        dtype=np.float64,
    )
    rx = max(0.5 * (x_max - x_min), 0.075)
    ry = max(0.5 * (y_max - y_min), 0.095)
    rz = max(z_max - center[2], 0.092)
    return center, np.array([rx, ry, rz], dtype=np.float64)


def _ellipsoid_pt(
    center: np.ndarray,
    radii: np.ndarray,
    az: float,
    el: float,
    offset_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Point and outward unit normal on skull ellipsoid.
    az=0 is front (-Y), az=+pi/2 is subject's left (+X), az=pi is back (+Y); el=pi/2 is crown (+Z).
    """
    ce = math.cos(el)
    se = math.sin(el)
    ca = math.cos(az)
    sa = math.sin(az)
    local_dir = np.array([sa * ce, -ca * ce, se], dtype=np.float64)
    pt = center + local_dir * (radii + offset_m)
    nrm = local_dir / max(np.linalg.norm(local_dir), 1e-8)
    return pt, nrm


def _append_curved_card(
    verts_list: list[np.ndarray],
    faces_list: list[np.ndarray],
    uvs_list: list[np.ndarray],
    root_list: list[np.ndarray],
    layer_list: list[np.ndarray],
    spine: np.ndarray,           # (S, 3) centerline points root -> tip
    out_normals: np.ndarray,     # (S, 3) outward unit normal at each station
    width_m: float,
    arch_depth_m: float,         # positive convex bow outward (V/arc cross-section!)
    tile_idx: int,
    layer: int,
    n_tiles: int = 8,
    twist_deg: float = 0.0,
    ao_list: list[np.ndarray] | None = None,
    ao_root: float = 0.78,
    ao_tip: float = 1.02,
) -> None:
    """Build one tapered curved hair card along spine with pointed tip, optional 3D ribbon twist & Vertex AO."""
    s_n = len(spine)
    if s_n < 2:
        return
    base_v = sum(len(v) for v in verts_list)

    t = np.linspace(0.0, 1.0, s_n, dtype=np.float32)
    w_prof = (width_m * (0.76 + 0.34 * np.sin(t * math.pi * 0.84)) * (1.0 - 0.56 * (t ** 1.9))).astype(np.float32)

    pts_b = spine[None, :, :].astype(np.float32)
    nrm_b = out_normals[None, :, :].astype(np.float32)
    rolls = compute_rolls_from_out_normals(pts_b, nrm_b)
    if abs(twist_deg) > 1e-3:
        rolls = rolls + (math.radians(twist_deg) * np.sin(t * math.pi * 0.92))[None, :].astype(np.float32)
    strip = build_hair_card_strips_fast(
        pts_b,
        w_prof[None, :],
        rolls,
        np.array([tile_idx], dtype=np.int32),
        n_tiles=n_tiles,
        arch_height=float(arch_depth_m),
    )

    n_v = len(strip["verts"])
    r_flags = np.zeros(n_v, dtype=bool)
    r_flags[:3] = True
    l_arr = np.full(n_v, layer, dtype=np.int32)

    verts_list.append(strip["verts"])
    faces_list.append(strip["faces"] + np.int32(base_v))
    uvs_list.append(strip["uvs"])
    root_list.append(r_flags)
    layer_list.append(l_arr)
    if ao_list is not None:
        # 3 verts per station along spine -> smooth root-to-tip Smart Hair AO shading!
        t_vert = np.repeat(t, 3)[:n_v]
        ao_v = (ao_root + (ao_tip - ao_root) * (t_vert ** 0.72)).astype(np.float32)
        ao_list.append(ao_v)


def _build_sculpted_hair_shell(
    center: np.ndarray,
    radii: np.ndarray,
    head_verts: np.ndarray,
    *,
    archetype: str = "side_part_bob",
    part_x: float = 0.032,
    sweep_sign: float = -1.0,
    drop_z: float = 0.215,
    volume_m: float = 0.015,
    ear_tuck: float = 0.78,
    turn_under: float = 0.42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a silky C2-smooth, sculpted, feathered-hairline inner hair volume shell (100% manifold, SI=0).

    Covers crown, side-parting arch, and ear-tucked silhouette cleanly so zero bald dome appears,
    while receding slightly at the forehead rim into feathered UV alpha behind Layer 0 & Layer 1
    hairline transition cards (eliminating any hard semicircular forehead helmet line!).
    """
    from scipy.spatial import cKDTree

    is_short = archetype == "short_textured_crop"
    z_top = float(center[2] + radii[2])
    eff_drop = drop_z if is_short else (drop_z + 0.062)
    z_end_target = z_top - eff_drop
    n_az = 48
    n_v = 24
    az_signed = np.linspace(-math.pi, math.pi, n_az + 1)

    grid = np.zeros((n_v, n_az + 1, 3), dtype=np.float64)
    uvs = np.zeros((n_v, n_az + 1, 2), dtype=np.float32)

    part_az = math.atan2(part_x, max(radii[1], 1e-4))
    for i in range(n_az + 1):
        az = float(az_signed[i])
        abs_az = abs(az)
        face_w = math.exp(-((abs_az / 1.24) ** 4))

        # Slightly recessed natural organic hairline behind Layer 0/1 feathered cards (no hard cutout!)
        side_asym = 0.065 * math.sin(az - part_az) * sweep_sign
        hairline_organic = 0.018 * math.sin(az * 7.0 + 0.5) + 0.010 * math.cos(az * 13.0 - 0.3)
        el_hairline = 0.53 + 0.04 * math.cos(az * 1.2) + side_asym + hairline_organic
        if is_short:
            el_hairline = 0.50 + 0.04 * math.cos(az * 1.2) + hairline_organic

        sweep_loft = (0.0075 if (az * sweep_sign > -0.15) else 0.0040) if not is_short else 0.0065
        base_vol = volume_m + sweep_loft
        if is_short and 0.85 < abs_az < 2.2:
            base_vol *= 0.55

        clump_w = (0.0028 if not is_short else 0.0036) * (
            0.6 * math.sin(az * 7.0 + 0.4) + 0.4 * math.cos(az * 13.0 - 0.8)
        )

        # Organic staggered wave along bottom hem (never ruler-flat!)
        hem_wave = (
            (0.008 * math.sin(az * 9.0 + 0.3) + 0.005 * math.cos(az * 15.0 - 0.5))
            if not is_short
            else 0.0035 * math.sin(az * 11.0)
        )
        if is_short:
            side_z_end = center[2] - (0.015 if abs_az < 1.8 else 0.055) + hem_wave
        else:
            nape_lift = 0.010 * max(0.0, (abs_az - 2.25) / 0.90)
            side_z_end = z_end_target + nape_lift + hem_wave

        for j in range(n_v):
            vt = j / float(n_v - 1)
            el_front = 1.48 - (1.48 - el_hairline) * (vt ** 1.02)
            r_front = base_vol * (1.0 - 0.86 * (vt ** 1.5)) + 0.0018 + clump_w * math.sin(vt * math.pi)
            ce_f, se_f = math.cos(el_front), math.sin(el_front)
            p_front = np.array(
                [
                    center[0] + math.sin(az) * ce_f * (radii[0] + r_front),
                    center[1] - math.cos(az) * ce_f * (radii[1] + r_front),
                    center[2] + se_f * (radii[2] + r_front),
                ],
                dtype=np.float64,
            )

            dome_t = 0.36 if not is_short else 0.52
            if vt <= dome_t:
                ud = vt / dome_t
                el_s = 1.48 * (1.0 - ud) + 0.12 * ud
                r_s = base_vol * (0.95 + 0.10 * math.sin(ud * math.pi)) + clump_w * ud
                ce_s, se_s = math.cos(el_s), math.sin(el_s)
                p_side = np.array(
                    [
                        center[0] + math.sin(az) * ce_s * (radii[0] + r_s),
                        center[1] - math.cos(az) * ce_s * (radii[1] + r_s),
                        center[2] + se_s * (radii[2] + r_s),
                    ],
                    dtype=np.float64,
                )
            else:
                uf = (vt - dome_t) / max(1.0 - dome_t, 1e-4)
                curl_in = (
                    (turn_under * 0.015 * (max(0.0, uf - 0.52) / 0.48) ** 2)
                    if not is_short
                    else (0.008 * uf * uf)
                )
                mid_swell = (0.016 if not is_short else 0.003) * math.sin(uf * math.pi * 0.92)
                rx_f = radii[0] + base_vol + mid_swell - curl_in + clump_w * (0.6 + 0.4 * uf)
                ry_f = radii[1] + base_vol + mid_swell - curl_in + clump_w * (0.6 + 0.4 * uf)
                z_cur = (center[2] + math.sin(0.12) * (radii[2] + base_vol)) * (1.0 - uf) + side_z_end * uf
                az_eff = az
                if 1.05 < abs_az < 1.65 and not is_short:
                    ear_z_w = math.exp(-((z_cur - (center[2] - 0.018)) / 0.055) ** 2)
                    az_eff = math.copysign(abs_az + ear_tuck * 0.32 * ear_z_w, az)
                x_s = center[0] + math.sin(az_eff) * rx_f
                y_s = center[1] - math.cos(az_eff) * ry_f
                if 0.95 < abs_az < 1.95 and ear_tuck > 0.05:
                    ear_az_w = math.sin(min(1.0, (abs_az - 0.95) / 1.00) * math.pi)
                    ear_z_w = math.exp(-((z_cur - (center[2] - 0.015)) / 0.052) ** 2)
                    y_s += ear_tuck * 0.028 * ear_az_w * ear_z_w * (0.35 + 0.65 * uf)
                p_side = np.array([x_s, y_s, z_cur], dtype=np.float64)

            grid[j, i] = face_w * p_front + (1.0 - face_w) * p_side
            u_frac = i / float(n_az)
            uvs[j, i, 0] = 0.02 + 0.96 * u_frac
            # Route both forehead hairline AND bottom hem into the feathered strand alpha band (v -> 0.02)
            v_end = 0.05 * face_w + 0.02 * (1.0 - face_w)
            uvs[j, i, 1] = 0.94 * (1.0 - vt) + v_end * vt

    head_tree = cKDTree(head_verts.astype(np.float64))
    flat_pts = grid.reshape(-1, 3)
    dists, idxs = head_tree.query(flat_pts, k=1)
    near_h = head_verts[idxs].astype(np.float64)
    for k in range(len(flat_pts)):
        j_row, i_col = divmod(k, n_az + 1)
        az = float(az_signed[i_col])
        is_forehead_rim = (j_row >= n_v - 3) and (abs(az) < 0.92)
        req = 0.0014 if is_forehead_rim else 0.0040
        rp = flat_pts[k] - center
        rh = near_h[k] - center
        rnp, rnh = float(np.linalg.norm(rp)), float(np.linalg.norm(rh))
        if rnp < rnh + req or dists[k] < req:
            flat_pts[k] = center + (rp / max(rnp, 1e-6)) * max(rnp, rnh + req)
    grid = flat_pts.reshape(n_v, n_az + 1, 3)

    seam_avg = 0.5 * (grid[:, 0] + grid[:, n_az])
    grid[:, 0] = seam_avg
    grid[:, n_az] = seam_avg

    for _ in range(3):
        sm = grid.copy()
        for j in range(1, n_v - 1):
            for i in range(1, n_az):
                sm[j, i] = 0.50 * grid[j, i] + 0.125 * (
                    grid[j - 1, i] + grid[j + 1, i] + grid[j, i - 1] + grid[j, i + 1]
                )
        for j in range(1, n_v - 1):
            s0 = 0.50 * grid[j, 0] + 0.125 * (
                grid[j - 1, 0] + grid[j + 1, 0] + grid[j, n_az - 1] + grid[j, 1]
            )
            sm[j, 0] = s0
            sm[j, n_az] = s0
        grid = sm

    flat_pts = grid.reshape(-1, 3)
    dists, idxs = head_tree.query(flat_pts, k=1)
    near_h = head_verts[idxs].astype(np.float64)
    for k in range(len(flat_pts)):
        j_row, i_col = divmod(k, n_az + 1)
        az = float(az_signed[i_col])
        req = 0.0012 if ((j_row >= n_v - 3) and (abs(az) < 0.92)) else 0.0032
        rp = flat_pts[k] - center
        rh = near_h[k] - center
        rnp, rnh = float(np.linalg.norm(rp)), float(np.linalg.norm(rh))
        if rnp < rnh + req:
            flat_pts[k] = center + (rp / max(rnp, 1e-6)) * (rnh + req)
    verts_arr = flat_pts.astype(np.float32)
    uvs_arr = uvs.reshape(-1, 2).astype(np.float32)

    faces = []
    stride = n_az + 1
    for j in range(n_v - 1):
        for i in range(n_az):
            a = j * stride + i
            b = j * stride + (i + 1)
            c = (j + 1) * stride + (i + 1)
            d = (j + 1) * stride + i
            faces.append([a, d, c])
            faces.append([a, c, b])
    faces_arr = np.asarray(faces, dtype=np.int32)
    mid_f = faces_arr[len(faces_arr) // 2]
    e1 = verts_arr[mid_f[1]] - verts_arr[mid_f[0]]
    e2 = verts_arr[mid_f[2]] - verts_arr[mid_f[0]]
    fn = np.cross(e1, e2)
    fc = verts_arr[mid_f].mean(axis=0)
    if float(np.dot(fn, fc - center)) < 0.0:
        faces_arr = faces_arr[:, [0, 2, 1]]

    return verts_arr, faces_arr, uvs_arr


def _build_recessed_scalp_cap(center: np.ndarray, radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Legacy fallback recessed scalp occlusion cap when full head_verts are unavailable."""
    n_az, n_el = 32, 12
    azs = np.linspace(-math.pi, math.pi, n_az, endpoint=False)
    els = np.linspace(0.22, 1.50, n_el)
    verts = []
    for j, el in enumerate(els):
        for az in azs:
            min_el = 0.92 if abs(az) < 1.05 else (0.52 if abs(az) < 1.65 else 0.05)
            el_use = max(el, min_el)
            off = -0.0020 if (j == 0 or (abs(az) < 1.15 and el_use <= min_el + 0.04)) else 0.0012
            pt, _ = _ellipsoid_pt(center, radii, float(az), float(el_use), offset_m=off)
            verts.append(pt)
    verts_arr = np.asarray(verts, dtype=np.float32)
    faces = []
    for j in range(n_el - 1):
        for i in range(n_az):
            ni = (i + 1) % n_az
            a = j * n_az + i
            b = j * n_az + ni
            c = (j + 1) * n_az + ni
            d = (j + 1) * n_az + i
            faces.append([a, b, c])
            faces.append([a, c, d])
    return verts_arr, np.asarray(faces, dtype=np.int32)


def generate_hair_archetype(
    archetype: str,
    head_verts: np.ndarray,
    *,
    part_offset_x_mm: float = 0.0,
    root_lift_mm: float = 6.0,
    volume_scale: float = 1.0,
    length_scale: float = 1.0,
    ear_tuck_strength: float = 0.65,
    end_turn_under: float = 0.35,
    seed: int = 101,
) -> HairCardMesh:
    """Generate a 4-layer groomed CC0 curved-card hair archetype fitted to the skull ellipsoid.

    Layers:
      - 0 (`scalp_transition`):          Alpha-feathered scalp root-blend cards flush along hairline & part
      - 1 (`baby_hair`):                 Ultra-fine wispy micro-cards along forehead hairline, temples, sideburns & part
      - 2 (`inner_volume`):              Dense curved inner volume cards preventing bald gaps from any angle
      - 3 (`outer_clumps_and_flyaways`): Layered tapered directional clumps, parting arch, and loose outer flyaways
    """
    if archetype not in ARCHETYPE_NAMES:
        archetype = "side_part_bob"

    center, radii = _estimate_skull_ellipsoid(head_verts)
    rng = np.random.default_rng(seed)

    cfg: dict[str, Any] = {
        "side_part_bob": {
            "part_x": 0.028 + part_offset_x_mm * 0.001,
            "drop_z": 0.215 * length_scale,
            "wave": 0.0038,
            "volume": 0.017 * volume_scale,
            "ear_tuck": ear_tuck_strength,
            "turn_under": end_turn_under,
            "n_scalp": 36,
            "n_baby": 52,
            "n_volume": 116,
            "n_part": 42,
            "n_clumps": 128,
            "n_fly": 30,
        },
        "long_straight": {
            "part_x": 0.008 + part_offset_x_mm * 0.001,
            "drop_z": 0.420 * length_scale,
            "wave": 0.0026,
            "volume": 0.015 * volume_scale,
            "ear_tuck": 0.35 * ear_tuck_strength,
            "turn_under": 0.12 * end_turn_under,
            "n_scalp": 34,
            "n_baby": 44,
            "n_volume": 120,
            "n_part": 40,
            "n_clumps": 132,
            "n_fly": 28,
        },
        "medium_layered_wave": {
            "part_x": 0.018 + part_offset_x_mm * 0.001,
            "drop_z": 0.310 * length_scale,
            "wave": 0.0110,
            "volume": 0.021 * volume_scale,
            "ear_tuck": 0.45 * ear_tuck_strength,
            "turn_under": 0.22 * end_turn_under,
            "n_scalp": 34,
            "n_baby": 48,
            "n_volume": 118,
            "n_part": 40,
            "n_clumps": 134,
            "n_fly": 32,
        },
        "short_textured_crop": {
            "part_x": 0.022 + part_offset_x_mm * 0.001,
            "drop_z": 0.115 * length_scale,
            "wave": 0.0052,
            "volume": 0.013 * volume_scale,
            "ear_tuck": 0.85 * ear_tuck_strength,
            "turn_under": 0.25 * end_turn_under,
            "n_scalp": 30,
            "n_baby": 40,
            "n_volume": 96,
            "n_part": 34,
            "n_clumps": 106,
            "n_fly": 24,
        },
    }[archetype]

    part_x = float(cfg["part_x"])
    z_top = float(center[2] + radii[2])
    z_end_base = z_top - float(cfg["drop_z"])
    vol = float(cfg["volume"])
    lift = float(root_lift_mm) * 0.001
    wave = float(cfg["wave"])
    ear_tuck = float(cfg["ear_tuck"])
    turn_under = float(cfg["turn_under"])
    sweep_default = -1.0 if part_x >= 0.0 else 1.0

    def trace_strand(
        root_pt: np.ndarray,
        root_n: np.ndarray,
        side_sign: float,
        shell_off: float,
        n_stations: int = 10,
        len_mult: float = 1.0,
        is_part_arch: bool = False,
        is_scalp_hug: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Trace a smooth organic hair strand wrapping over the rounded cranium dome, then falling with gravity."""
        ts = np.linspace(0.0, 1.0, n_stations)
        pts = np.zeros((n_stations, 3), dtype=np.float64)
        nrms = np.zeros((n_stations, 3), dtype=np.float64)

        rel0 = (root_pt - center) / np.maximum(radii, 1e-6)
        r0 = max(float(np.linalg.norm(rel0)), 1e-6)
        u0 = rel0 / r0
        el0 = math.asin(max(-0.98, min(0.98, float(u0[2]))))
        az0 = math.atan2(float(u0[0]), float(-u0[1]))

        sweep_az = az0
        if is_part_arch:
            target_side_az = side_sign * (1.28 + 0.48 * max(0.0, (root_pt[1] - center[1]) / radii[1]))
            sweep_az = target_side_az
        elif is_scalp_hug:
            # Flush transition strands sweep gently along hairline / temples without blocking face
            sweep_az = az0 + side_sign * (0.28 if abs(az0) < 1.1 else 0.10)
        elif abs(az0) < 1.15:
            sweep_az = math.copysign(max(abs(az0) + 0.35, 1.05), side_sign if abs(az0) < 0.35 else az0)

        is_side = 0.78 < abs(sweep_az) < 2.15
        # Organic multi-harmonic staggered bob bottom (eliminates jagged square card line!)
        stagger = 0.011 * math.sin(sweep_az * 7.0 + 0.6) + 0.006 * math.cos(sweep_az * 13.0 - 0.4)
        target_end_z = z_top - (z_top - z_end_base) * len_mult + stagger
        if abs(sweep_az) > 2.2:
            target_end_z += 0.012

        dome_frac = max(0.18, min(0.58, (max(0.0, el0) / (0.5 * math.pi)) * 0.62))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))

        for k, t in enumerate(ts):
            if k == 0:
                pts[k] = root_pt
                nrms[k] = root_n
                continue

            az_t = min(1.0, t / max(dome_frac * 0.9, 0.25))
            az = az0 + (sweep_az - az0) * (1.0 - (1.0 - az_t) ** 2.2)

            if is_scalp_hug:
                # Hug skull surface closely along hairline / part transition
                el = el0 - (0.34 if abs(az0) < 1.05 else 0.46) * (t ** 1.1) * len_mult
                radial_shell = shell_off + 0.0022 * math.sin(t * math.pi)
                ce, se = math.cos(el), math.sin(el)
                x = center[0] + math.sin(az) * ce * (radii[0] + radial_shell)
                y = center[1] - math.cos(az) * ce * (radii[1] + radial_shell)
                z_cur = center[2] + se * (radii[2] + radial_shell)
            else:
                arch_lift = (lift * (1.5 if is_part_arch else 0.55)) * math.sin(
                    min(1.0, t / max(dome_frac, 0.25)) * math.pi
                )
                radial_shell = (
                    shell_off
                    + vol * (0.25 + 0.75 * math.sin(min(1.0, t * 1.4) * 0.5 * math.pi))
                    + arch_lift
                )

                if t <= dome_frac:
                    u_d = t / max(dome_frac, 1e-4)
                    el = el0 * (1.0 - u_d)
                    ce = math.cos(max(0.0, el))
                    se = math.sin(max(0.0, el))
                    x = center[0] + math.sin(az) * ce * (radii[0] + radial_shell)
                    y = center[1] - math.cos(az) * ce * (radii[1] + radial_shell)
                    z_cur = center[2] + se * (radii[2] + radial_shell)
                else:
                    u_f = (t - dome_frac) / max(1.0 - dome_frac, 1e-4)
                    inward_curl = turn_under * 0.020 * (max(0.0, u_f - 0.50) / 0.50) ** 2
                    mid_flare = 0.008 * math.sin(u_f * math.pi)
                    r_x = radii[0] + radial_shell + mid_flare - inward_curl
                    r_y = radii[1] + radial_shell + mid_flare - inward_curl
                    x = center[0] + math.sin(az) * r_x
                    y = center[1] - math.cos(az) * r_y
                    z_cur = center[2] - (center[2] - target_end_z) * (u_f ** 1.05)

                    if is_side and ear_tuck > 0.05:
                        ear_band = math.exp(-((z_cur - (center[2] - 0.025)) / 0.042) ** 2)
                        y += ear_tuck * 0.020 * ear_band * u_f

                w_off = wave * math.sin(t * 7.5 + phase) * (t ** 1.1)
                x += math.cos(az) * w_off
                y += math.sin(az) * w_off

            p = np.array([x, y, z_cur], dtype=np.float64)
            min_ell = 1.012 if is_scalp_hug else 1.025
            rel = (p - center) / radii
            rn = float(np.linalg.norm(rel))
            if rn < min_ell:
                p = center + (rel / max(rn, 1e-6)) * (radii * min_ell)
            pts[k] = p
            out_n = p - center
            if (not is_scalp_hug) and t > dome_frac:
                out_n[2] *= 0.25
            nrms[k] = out_n / max(np.linalg.norm(out_n), 1e-8)

        return pts, nrms

    # Helper to batch-build curved tapered strips via Rust/NumPy kernel (`build_hair_card_strips_fast`)
    all_verts: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    all_normals: list[np.ndarray] = []
    all_tangents: list[np.ndarray] = []
    all_uvs: list[np.ndarray] = []
    all_roots: list[np.ndarray] = []
    all_layers: list[np.ndarray] = []
    all_rt: list[np.ndarray] = []
    all_sid: list[np.ndarray] = []
    layer_stats: dict[str, dict[str, int]] = {
        name: {"verts": 0, "faces": 0, "strands": 0} for name in HAIR_LAYER_NAMES.values()
    }
    v_cursor = 0

    def emit_batch(
        spines: list[np.ndarray],
        normals_list: list[np.ndarray],
        widths_m: list[float],
        tile_ids: list[int],
        *,
        arch_height: float,
        layer: int,
    ) -> None:
        nonlocal v_cursor
        if not spines:
            return
        ns = len(spines)
        sn = len(spines[0])
        pts_arr = np.stack(spines, axis=0).astype(np.float32)
        nrm_arr = np.stack(normals_list, axis=0).astype(np.float32)
        t_prof = np.linspace(0.0, 1.0, sn, dtype=np.float32)
        w_curve = (0.76 + 0.32 * np.sin(t_prof * math.pi * 0.85)) * (1.0 - 0.52 * (t_prof ** 2.0))
        w_arr = (np.asarray(widths_m, dtype=np.float32)[:, None] * w_curve[None, :]).astype(np.float32)
        rolls = compute_rolls_from_out_normals(pts_arr, nrm_arr)
        tids = np.asarray(tile_ids, dtype=np.int32)

        strip = build_hair_card_strips_fast(
            pts_arr,
            w_arr,
            rolls,
            tids,
            n_tiles=8,
            arch_height=float(arch_height),
        )
        n_v = len(strip["verts"])
        v_per = 3 * sn - 2
        r_flags = np.zeros(n_v, dtype=bool)
        for s_i in range(ns):
            r_flags[s_i * v_per : s_i * v_per + 3] = True

        all_verts.append(strip["verts"])
        all_faces.append(strip["faces"] + np.int32(v_cursor))
        all_normals.append(strip["normals"])
        all_tangents.append(strip["tangents"])
        all_uvs.append(strip["uvs"])
        all_roots.append(r_flags)
        all_layers.append(np.full(n_v, layer, dtype=np.int32))
        all_rt.append(strip["root_tip"])
        all_sid.append(strip["strand_id"])

        lname = HAIR_LAYER_NAMES[layer]
        layer_stats[lname]["verts"] += n_v
        layer_stats[lname]["faces"] += len(strip["faces"])
        layer_stats[lname]["strands"] += ns
        v_cursor += n_v

    # =========================================================================
    # Layer 0 (`scalp_transition`): Alpha-feathered scalp root-blend cards flush
    # to the skull along the forehead hairline, temples, parting, and nape.
    # Eliminates any hard semicircular forehead helmet line!
    # =========================================================================
    sp0, nr0, w0, t0 = [], [], [], []
    n_scalp = int(cfg["n_scalp"])
    for i in range(n_scalp):
        az = -math.pi + (2.0 * math.pi * (i + 0.5)) / n_scalp
        el = 0.62 if abs(az) < 0.85 else (0.32 if abs(az) < 1.55 else 0.02)
        el += float(rng.uniform(-0.04, 0.04))
        r_pt, r_n = _ellipsoid_pt(center, radii, az, el, offset_m=0.0012)
        side_sign = 1.0 if r_pt[0] >= part_x else -1.0
        spine, nrms = trace_strand(
            r_pt,
            r_n,
            side_sign,
            shell_off=0.0018,
            n_stations=6,
            len_mult=float(rng.uniform(0.42, 0.62)),
            is_scalp_hug=True,
        )
        sp0.append(spine)
        nr0.append(nrms)
        w0.append(0.022)
        t0.append(5 if abs(az) < 1.25 else 6)
    emit_batch(sp0, nr0, w0, t0, arch_height=0.0014, layer=0)

    # =========================================================================
    # Layer 1 (`baby_hair`): Ultra-fine wispy micro-cards along forehead hairline,
    # temples, sideburns, and part line (mapped to feathery Tile 6).
    # =========================================================================
    sp1, nr1, w1, t1 = [], [], [], []
    n_baby = int(cfg["n_baby"])
    n_fore_baby = int(n_baby * 0.65)
    n_sideburn_part = n_baby - n_fore_baby
    # Forehead & temple baby-hair fringe (organic staggered elevations)
    for i in range(n_fore_baby):
        az = -1.55 + (3.10 * (i + rng.uniform(0.2, 0.8))) / max(n_fore_baby, 1)
        el = 0.58 + 0.06 * math.cos(az * 1.4) + float(rng.uniform(-0.05, 0.05))
        r_pt, r_n = _ellipsoid_pt(center, radii, az, el, offset_m=0.0018)
        side_sign = 1.0 if r_pt[0] >= part_x else -1.0
        spine, nrms = trace_strand(
            r_pt,
            r_n,
            side_sign,
            shell_off=0.0036,
            n_stations=6,
            len_mult=float(rng.uniform(0.32, 0.56)),
            is_scalp_hug=(abs(az) < 0.72),
        )
        sp1.append(spine)
        nr1.append(nrms)
        w1.append(float(rng.uniform(0.010, 0.015)))
        t1.append(6)
    # Sideburns (near ears) & fine part-line wispy roots
    for i in range(n_sideburn_part):
        if i % 2 == 0:
            # Sideburn wisps hugging left/right temple-to-ear rim
            sgn = 1.0 if (i % 4 == 0) else -1.0
            az = sgn * float(rng.uniform(1.18, 1.52))
            el = float(rng.uniform(0.06, 0.28))
            r_pt, r_n = _ellipsoid_pt(center, radii, az, el, offset_m=0.0018)
            spine, nrms = trace_strand(
                r_pt,
                r_n,
                sgn,
                shell_off=0.0032,
                n_stations=6,
                len_mult=float(rng.uniform(0.24, 0.44)),
                is_scalp_hug=True,
            )
        else:
            # Fine root wisps along the side part
            py = center[1] + float(rng.uniform(-radii[1] * 0.65, radii[1] * 0.25))
            nx_e = np.clip((part_x - center[0]) / radii[0], -0.85, 0.85)
            ny_e = np.clip((py - center[1]) / radii[1], -0.85, 0.85)
            pz = center[2] + radii[2] * math.sqrt(max(0.08, 1.0 - nx_e * nx_e - ny_e * ny_e))
            r_pt = np.array([part_x, py, pz], dtype=np.float64)
            r_n = (r_pt - center) / np.maximum(radii, 1e-6)
            r_n /= max(float(np.linalg.norm(r_n)), 1e-8)
            spine, nrms = trace_strand(
                r_pt,
                r_n,
                sweep_default,
                shell_off=0.0045,
                n_stations=6,
                len_mult=float(rng.uniform(0.40, 0.65)),
                is_part_arch=True,
            )
        sp1.append(spine)
        nr1.append(nrms)
        w1.append(float(rng.uniform(0.009, 0.013)))
        t1.append(6)
    emit_batch(sp1, nr1, w1, t1, arch_height=0.0018, layer=1)

    # =========================================================================
    # Layer 2 (`inner_volume`): Dense curved inner volume cards preventing bald
    # gaps from any camera angle (tiles 0, 1, 2).
    # =========================================================================
    sp2, nr2, w2, t2 = [], [], [], []
    n_vol = int(cfg["n_volume"])
    for i in range(n_vol):
        u_az = (i + rng.uniform(0.15, 0.85)) / n_vol
        span = (math.pi - 0.80) * 2.0
        raw = u_az * span
        az = (-math.pi + raw) if raw < (math.pi - 0.80) else (0.80 + (raw - (math.pi - 0.80)))
        min_el = 0.34 if abs(az) < 1.50 else 0.08
        el = float(rng.uniform(min_el, 1.42))
        r_pt, r_n = _ellipsoid_pt(center, radii, az, el, offset_m=0.002)
        side_sign = 1.0 if r_pt[0] >= part_x else -1.0
        len_m = float(rng.uniform(0.90, 1.04))
        spine, nrms = trace_strand(r_pt, r_n, side_sign, shell_off=0.0042, n_stations=10, len_mult=len_m)
        sp2.append(spine)
        nr2.append(nrms)
        w2.append(0.035)
        t2.append(int(i % 3))
    emit_batch(sp2, nr2, w2, t2, arch_height=0.0052, layer=2)

    # =========================================================================
    # Layer 3 (`outer_clumps_and_flyaways`):
    #   3A. Upward-arching parting clumps (Tile 5)
    #   3B. Layered tapered directional breakup clumps (Tiles 3, 4) with staggered tips
    #   3C. Loose tapered outer silhouette flyaways (Tile 7)
    # =========================================================================
    sp3_clump, nr3_clump, w3_clump, t3_clump = [], [], [], []
    # 3A. Parting-arch directional clumps
    n_part_pairs = max(1, int(cfg["n_part"]) // 2)
    part_ys = np.linspace(center[1] - radii[1] * 0.68, center[1] + radii[1] * 0.48, n_part_pairs)
    for py in part_ys:
        nx_e = np.clip((part_x - center[0]) / radii[0], -0.85, 0.85)
        ny_e = np.clip((py - center[1]) / radii[1], -0.85, 0.85)
        pz = center[2] + radii[2] * math.sqrt(max(0.06, 1.0 - nx_e * nx_e - ny_e * ny_e))
        r_pt = np.array([part_x, py, pz], dtype=np.float64)
        r_n = (r_pt - center) / np.maximum(radii, 1e-6)
        r_n /= max(float(np.linalg.norm(r_n)), 1e-8)
        for side_sign in (-1.0, 1.0):
            seed_pt = r_pt + np.array([side_sign * 0.0015, float(rng.uniform(-0.003, 0.003)), 0.002])
            spine, nrms = trace_strand(
                seed_pt,
                r_n,
                side_sign,
                shell_off=0.009,
                n_stations=10,
                len_mult=float(rng.uniform(0.92, 1.02)),
                is_part_arch=True,
            )
            sp3_clump.append(spine)
            nr3_clump.append(nrms)
            w3_clump.append(0.022)
            t3_clump.append(5)

    # 3B. Layered breakup outer clumps (staggered lengths so bottom bob silhouette stays organic!)
    n_clumps = int(cfg["n_clumps"])
    for i in range(n_clumps):
        u_az = (i + rng.uniform(0.15, 0.85)) / n_clumps
        span = (math.pi - 0.82) * 2.0
        raw = u_az * span
        az = (-math.pi + raw) if raw < (math.pi - 0.82) else (0.82 + (raw - (math.pi - 0.82)))
        min_el = 0.35 if abs(az) < 1.50 else 0.08
        el = float(rng.uniform(min_el, 1.42))
        r_pt, r_n = _ellipsoid_pt(center, radii, az, el, offset_m=0.0025)
        side_sign = 1.0 if r_pt[0] >= part_x else -1.0
        len_m = float(rng.uniform(0.88, 1.06))
        spine, nrms = trace_strand(r_pt, r_n, side_sign, shell_off=0.0112, n_stations=10, len_mult=len_m)
        sp3_clump.append(spine)
        nr3_clump.append(nrms)
        w3_clump.append(0.024)
        t3_clump.append(3 + (i % 2))
    emit_batch(sp3_clump, nr3_clump, w3_clump, t3_clump, arch_height=0.0042, layer=3)

    # 3C. Loose tapered outer silhouette flyaways (Tile 7)
    sp3_fly, nr3_fly, w3_fly, t3_fly = [], [], [], []
    n_fly = int(cfg["n_fly"])
    for i in range(n_fly):
        az = -math.pi + (2.0 * math.pi * (i + rng.uniform(0.1, 0.9))) / n_fly
        el = float(rng.uniform(0.42 if abs(az) < 1.4 else 0.12, 1.28))
        r_pt, r_n = _ellipsoid_pt(center, radii, az, el, offset_m=0.004)
        side_sign = 1.0 if r_pt[0] >= part_x else -1.0
        spine, nrms = trace_strand(
            r_pt,
            r_n,
            side_sign,
            shell_off=0.017,
            n_stations=8,
            len_mult=float(rng.uniform(0.92, 1.09)),
        )
        sp3_fly.append(spine)
        nr3_fly.append(nrms)
        w3_fly.append(0.013)
        t3_fly.append(7)
    emit_batch(sp3_fly, nr3_fly, w3_fly, t3_fly, arch_height=0.0020, layer=3)

    cap_v, cap_f, cap_uv = _build_sculpted_hair_shell(
        center,
        radii,
        head_verts,
        archetype=archetype,
        part_x=part_x,
        sweep_sign=sweep_default,
        drop_z=float(cfg["drop_z"]),
        volume_m=float(cfg["volume"]),
        ear_tuck=float(cfg["ear_tuck"]),
        turn_under=float(cfg["turn_under"]),
    )

    return HairCardMesh(
        verts=np.concatenate(all_verts, axis=0),
        faces=np.concatenate(all_faces, axis=0),
        uvs=np.concatenate(all_uvs, axis=0),
        is_root=np.concatenate(all_roots, axis=0),
        layer_id=np.concatenate(all_layers, axis=0),
        cap_verts=cap_v,
        cap_faces=cap_f,
        archetype=archetype,
        cap_uvs=cap_uv,
        normals=np.concatenate(all_normals, axis=0),
        tangents=np.concatenate(all_tangents, axis=0),
        root_tip=np.concatenate(all_rt, axis=0),
        strand_id=np.concatenate(all_sid, axis=0),
        layer_metadata=layer_stats,
    )


MODULAR_HAIR_ELEMENT_KINDS: tuple[str, ...] = (
    "bang_side_swept",
    "bang_curtain",
    "ponytail_high",
    "bun_low",
    "beard_stubble",
    "beard_full",
    "eyebrows_3d",
)


def generate_modular_hair_element(
    element_kind: str,
    head_verts: np.ndarray,
    *,
    scale: float = 1.0,
    seed: int = 202,
) -> HairCardMesh:
    """Generate a modular composable hair element (`bang`, `ponytail`, `bun`, `beard`, or 3D `eyebrows`)."""
    if element_kind not in MODULAR_HAIR_ELEMENT_KINDS:
        raise ValueError(f"Unknown modular hair element {element_kind!r}; expected one of {MODULAR_HAIR_ELEMENT_KINDS}")

    center, radii = _estimate_skull_ellipsoid(head_verts)
    rng = np.random.default_rng(seed)
    sc = float(np.clip(scale, 0.4, 2.0))

    spines: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    widths: list[float] = []
    tiles: list[int] = []
    layer_id_val = 3

    if element_kind in ("bang_side_swept", "bang_curtain"):
        n_cards = 16
        for i in range(n_cards):
            u = (i + 0.5) / n_cards
            az = -0.68 + 1.36 * u
            r_pt, r_n = _ellipsoid_pt(center, radii, az, 0.72 + 0.08 * math.cos(az * 2.0), offset_m=0.006)
            sweep = -0.025 if element_kind == "bang_side_swept" else (0.022 if az >= 0.0 else -0.022)
            pts, nrms = [], []
            for k in range(7):
                t = k / 6.0
                p = r_pt + np.array([sweep * t * sc, -0.014 * math.sin(t * math.pi * 0.75) * sc, -0.058 * t * sc])
                pts.append(p)
                nrms.append(r_n)
            spines.append(np.asarray(pts, dtype=np.float32))
            normals.append(np.asarray(nrms, dtype=np.float32))
            widths.append(0.015 * sc)
            tiles.append(3 + (i % 2))
    elif element_kind in ("ponytail_high", "bun_low"):
        anchor_el = 0.55 if element_kind == "ponytail_high" else -0.08
        anchor, anc_n = _ellipsoid_pt(center, radii, math.pi, anchor_el, offset_m=0.012)
        n_cards = 24
        for i in range(n_cards):
            ang = 2.0 * math.pi * i / n_cards
            rad_off = np.array([math.cos(ang), 0.0, math.sin(ang)], dtype=np.float64)
            pts, nrms = [], []
            for k in range(8):
                t = k / 7.0
                if element_kind == "ponytail_high":
                    p = anchor + rad_off * (0.012 + 0.024 * math.sin(t * math.pi * 0.8)) * sc + np.array([0.0, 0.032 * math.sin(t * math.pi * 0.65) * sc, -0.18 * t * sc])
                else:
                    # Coiled spherical low bun at nape
                    phi = t * math.pi * 1.15
                    p = anchor + np.array([
                        math.cos(ang + phi * 0.5) * 0.038 * math.sin(phi) * sc,
                        (0.026 + 0.028 * math.sin(phi)) * sc,
                        math.sin(ang + phi * 0.5) * 0.034 * math.sin(phi) * sc,
                    ])
                pts.append(p)
                nrms.append(anc_n + 0.4 * rad_off)
            spines.append(np.asarray(pts, dtype=np.float32))
            normals.append(np.asarray(nrms, dtype=np.float32))
            widths.append((0.020 if element_kind == "ponytail_high" else 0.018) * sc)
            tiles.append(i % 4)
    elif element_kind in ("beard_stubble", "beard_full"):
        layer_id_val = 1 if element_kind == "beard_stubble" else 2
        n_cards = 28
        drop = 0.014 if element_kind == "beard_stubble" else 0.052
        for i in range(n_cards):
            u = (i + 0.5) / n_cards
            az = -1.05 + 2.10 * u
            r_pt, r_n = _ellipsoid_pt(center, radii, az, -0.58 - 0.18 * math.cos(az), offset_m=0.002)
            pts, nrms = [], []
            for k in range(5):
                t = k / 4.0
                p = r_pt + r_n * (0.003 * t * sc) + np.array([0.0, -0.004 * t * sc, -drop * t * sc])
                pts.append(p)
                nrms.append(r_n)
            spines.append(np.asarray(pts, dtype=np.float32))
            normals.append(np.asarray(nrms, dtype=np.float32))
            widths.append((0.008 if element_kind == "beard_stubble" else 0.014) * sc)
            tiles.append(6)
    else:  # eyebrows_3d
        layer_id_val = 1
        for side in (-1.0, 1.0):
            for i in range(10):
                u = i / 9.0
                az = side * (0.14 + 0.30 * u)
                el = 0.12 + 0.055 * math.sin(u * math.pi * 0.85)
                r_pt, r_n = _ellipsoid_pt(center, radii, az, el, offset_m=0.0025)
                pts, nrms = [], []
                for k in range(4):
                    t = k / 3.0
                    p = r_pt + np.array([side * 0.0075 * t * sc, 0.0, 0.0022 * (1.0 - 2.0 * u) * t * sc]) + r_n * 0.0012
                    pts.append(p)
                    nrms.append(r_n)
                spines.append(np.asarray(pts, dtype=np.float32))
                normals.append(np.asarray(nrms, dtype=np.float32))
                widths.append(0.0045 * sc)
                tiles.append(6)

    sp_arr = np.stack(spines, axis=0).astype(np.float32)
    nr_arr = np.stack(normals, axis=0).astype(np.float32)
    nr_arr /= np.maximum(np.linalg.norm(nr_arr, axis=-1, keepdims=True), 1e-6)
    s_n = sp_arr.shape[1]
    t = np.linspace(0.0, 1.0, s_n, dtype=np.float32)
    taper = (0.78 + 0.28 * np.sin(t * math.pi * 0.85)) * (1.0 - 0.55 * (t ** 2.0))
    w_mat = (np.asarray(widths, dtype=np.float32)[:, None] * taper[None, :]).astype(np.float32)
    rolls = compute_rolls_from_out_normals(sp_arr, nr_arr)
    strip = build_hair_card_strips_fast(
        sp_arr,
        w_mat,
        rolls,
        np.asarray(tiles, dtype=np.int32),
        n_tiles=8,
        arch_height=0.0025 * sc,
    )
    n_v = len(strip["verts"])
    roots = np.zeros(n_v, dtype=bool)
    v_per = n_v // len(spines)
    for idx_s in range(len(spines)):
        roots[idx_s * v_per : idx_s * v_per + 3] = True
    sid = rng.uniform(0.05, 0.95, size=len(spines)).astype(np.float32)
    sid_v = np.repeat(sid, v_per)
    return HairCardMesh(
        verts=strip["verts"],
        faces=strip["faces"],
        uvs=strip["uvs"],
        is_root=roots,
        layer_id=np.full(n_v, layer_id_val, dtype=np.int32),
        cap_verts=np.zeros((0, 3), dtype=np.float32),
        cap_faces=np.zeros((0, 3), dtype=np.int32),
        archetype=element_kind,
        normals=strip["normals"],
        tangents=strip["tangents"],
        root_tip=strip["root_tip"],
        strand_id=sid_v,
        layer_metadata={element_kind: {"verts": n_v, "faces": len(strip["faces"]), "strands": len(spines)}},
    )


def compose_modular_hair(base: HairCardMesh, elements: list[HairCardMesh]) -> HairCardMesh:
    """Merge one or more modular `HairCardMesh` elements cleanly onto a base hairstyle."""
    if not elements:
        return base
    verts_l = [base.verts]
    faces_l = [base.faces]
    uvs_l = [base.uvs]
    roots_l = [base.is_root]
    layers_l = [base.layer_id]
    nrm_l = [base.normals] if base.normals is not None else []
    tan_l = [base.tangents] if base.tangents is not None else []
    rt_l = [base.root_tip] if base.root_tip is not None else []
    sid_l = [base.strand_id] if base.strand_id is not None else []
    meta = dict(base.layer_metadata or {})
    offset = len(base.verts)

    for el in elements:
        verts_l.append(el.verts)
        faces_l.append(el.faces + np.int32(offset))
        uvs_l.append(el.uvs)
        roots_l.append(el.is_root)
        layers_l.append(el.layer_id)
        if nrm_l and el.normals is not None:
            nrm_l.append(el.normals)
        if tan_l and el.tangents is not None:
            tan_l.append(el.tangents)
        if rt_l and el.root_tip is not None:
            rt_l.append(el.root_tip)
        if sid_l and el.strand_id is not None:
            sid_l.append(el.strand_id)
        meta.update(el.layer_metadata or {})
        offset += len(el.verts)

    return HairCardMesh(
        verts=np.concatenate(verts_l, axis=0),
        faces=np.concatenate(faces_l, axis=0),
        uvs=np.concatenate(uvs_l, axis=0),
        is_root=np.concatenate(roots_l, axis=0),
        layer_id=np.concatenate(layers_l, axis=0),
        cap_verts=base.cap_verts,
        cap_faces=base.cap_faces,
        archetype=f"{base.archetype}+" + "+".join(e.archetype for e in elements),
        cap_uvs=base.cap_uvs,
        normals=np.concatenate(nrm_l, axis=0) if len(nrm_l) == len(verts_l) else base.normals,
        tangents=np.concatenate(tan_l, axis=0) if len(tan_l) == len(verts_l) else base.tangents,
        root_tip=np.concatenate(rt_l, axis=0) if len(rt_l) == len(verts_l) else base.root_tip,
        strand_id=np.concatenate(sid_l, axis=0) if len(sid_l) == len(verts_l) else base.strand_id,
        layer_metadata=meta,
    )

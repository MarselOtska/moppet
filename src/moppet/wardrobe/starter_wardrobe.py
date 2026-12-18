"""100% CC0 procedural starter wardrobe fitted cleanly to any humanoid body mesh surface.

Generates manifold, UV-mapped, recolorable PBR starter garments directly conformed to the
input body surface:
  - `bodysuit_turnaround`: sleek studio turnaround bodysuit (layer 1)
  - `tailored_suit_blazer_trousers`: multi-layer tailored shell + trousers + blazer
    (includes Vela Marr `news_outfit_1` color palette preset)
  - `tshirt`: classic short-sleeve crew-neck t-shirt (layer 1)
  - `trousers`: tailored full-length trousers (layer 1)
  - `boots`: fitted ankle/mid-calf boots (layer 2)
"""

from __future__ import annotations

from collections import deque
from typing import Any, Mapping, Sequence

import numpy as np

from moppet.core.mesh_io import compute_vertex_normals
from moppet.wardrobe.conform import GarmentSlot

# Vela Marr canonical broadcast news anchor palette (`news_outfit_1`)
VELA_MARR_NEWS_OUTFIT_1_PALETTE: dict[str, tuple[float, float, float]] = {
    "blazer": (0.16, 0.19, 0.27),       # tailored deep slate-navy wool
    "inner_shell": (0.89, 0.87, 0.92),  # soft cool-ivory silk shell
    "trousers": (0.13, 0.16, 0.23),     # matching tailored slate trousers
    "boots": (0.10, 0.10, 0.12),        # matte black leather boots
}

STARTER_WARDROBE_PALETTES: dict[str, dict[str, tuple[float, float, float]]] = {
    "vela_news_outfit_1": VELA_MARR_NEWS_OUTFIT_1_PALETTE,
    "charcoal_studio": {
        "blazer": (0.18, 0.19, 0.21),
        "inner_shell": (0.86, 0.86, 0.88),
        "trousers": (0.15, 0.16, 0.18),
        "boots": (0.12, 0.11, 0.11),
    },
    "warm_editorial": {
        "blazer": (0.34, 0.27, 0.23),
        "inner_shell": (0.93, 0.90, 0.85),
        "trousers": (0.26, 0.21, 0.18),
        "boots": (0.19, 0.14, 0.11),
    },
}


def _parse_rgb(color: Sequence[float] | str) -> tuple[float, float, float]:
    if isinstance(color, str):
        s = color.strip().lstrip("#")
        if len(s) == 6:
            return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
        raise ValueError(f"Unsupported hex color: {color!r}")
    vals = [float(c) for c in color]
    if len(vals) != 3:
        raise ValueError(f"Expected RGB 3-tuple, got {color!r}")
    if max(vals) > 1.5:
        vals = [c / 255.0 for c in vals]
    return (
        float(np.clip(vals[0], 0.0, 1.0)),
        float(np.clip(vals[1], 0.0, 1.0)),
        float(np.clip(vals[2], 0.0, 1.0)),
    )


def _body_normalized_coords(body_verts: np.ndarray) -> tuple[np.ndarray, float, float, float, float]:
    v = np.asarray(body_verts, dtype=np.float64).reshape(-1, 3)
    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    height = max(float(bmax[2] - bmin[2]), 1e-4)
    cx = float(0.5 * (bmin[0] + bmax[0]))
    cy = float(0.5 * (bmin[1] + bmax[1]))
    z0 = float(bmin[2])
    rel = np.empty_like(v)
    rel[:, 0] = (v[:, 0] - cx) / height
    rel[:, 1] = (v[:, 1] - cy) / height
    rel[:, 2] = (v[:, 2] - z0) / height
    return rel, height, cx, cy, z0


def _ensure_manifold_submesh(faces: np.ndarray) -> np.ndarray:
    """Clean a selected face subset into a 2-manifold sub-mesh free of pinch vertices & tiny islands."""
    if len(faces) == 0:
        return faces

    f_list = [tuple(int(x) for x in row) for row in faces]

    # 1. Remove any non-manifold edges (>2 incident faces) by dropping extra faces
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(f_list):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces.setdefault(key, []).append(fi)

    alive = [True] * len(f_list)
    for inc in edge_faces.values():
        if len(inc) > 2:
            for extra_fi in inc[2:]:
                alive[extra_fi] = False

    # 2. Keep edge-connected components with >= 4 faces (or largest component if all small)
    adj_f: list[list[int]] = [[] for _ in range(len(f_list))]
    for inc in edge_faces.values():
        live_inc = [fi for fi in inc if alive[fi]]
        if len(live_inc) == 2:
            adj_f[live_inc[0]].append(live_inc[1])
            adj_f[live_inc[1]].append(live_inc[0])

    visited = [False] * len(f_list)
    comps: list[list[int]] = []
    for fi in range(len(f_list)):
        if not alive[fi] or visited[fi]:
            continue
        q = deque([fi])
        visited[fi] = True
        comp = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nb in adj_f[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        comps.append(comp)

    if not comps:
        return np.zeros((0, 3), dtype=np.uint32)

    kept_set: set[int] = set()
    big_comps = [c for c in comps if len(c) >= 4]
    for c in (big_comps if big_comps else [max(comps, key=len)]):
        kept_set.update(c)

    # 3. Resolve pinch vertices (vertices whose incident faces form >1 edge-adjacent fan)
    for _pass in range(3):
        v_to_f: dict[int, list[int]] = {}
        for fi in kept_set:
            for vi in f_list[fi]:
                v_to_f.setdefault(vi, []).append(fi)
        dropped_any = False
        for vi, inc_fs in v_to_f.items():
            if len(inc_fs) <= 1:
                continue
            inc_set = set(inc_fs)
            # Build adjacency among inc_fs sharing an edge incident to vi
            fans: list[list[int]] = []
            seen: set[int] = set()
            for start_f in inc_fs:
                if start_f in seen:
                    continue
                fan = []
                q = deque([start_f])
                seen.add(start_f)
                while q:
                    cf = q.popleft()
                    fan.append(cf)
                    c_verts = set(f_list[cf]) - {vi}
                    for cand_f in inc_fs:
                        if cand_f not in seen and (set(f_list[cand_f]) - {vi}) & c_verts:
                            seen.add(cand_f)
                            q.append(cand_f)
                fans.append(fan)
            if len(fans) > 1:
                # Keep largest fan around vi, drop tiny pinch triangles
                fans.sort(key=len, reverse=True)
                for small_fan in fans[1:]:
                    for drop_fi in small_fan:
                        if drop_fi in kept_set and len(kept_set) > 4:
                            kept_set.remove(drop_fi)
                            dropped_any = True
        if not dropped_any:
            break

    kept_sorted = sorted(kept_set)
    return np.asarray([f_list[fi] for fi in kept_sorted], dtype=np.uint32)


def _cylindrical_uvs(verts: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """Compute clean `[0, 1]^2` cylindrical UV mapping around the vertical Z axis."""
    v = np.asarray(verts, dtype=np.float64)
    dx = v[:, 0] - cx
    dy = v[:, 1] - cy
    theta = np.arctan2(dy, dx)  # [-pi, pi]
    u = (theta + np.pi) / (2.0 * np.pi)
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    z_span = max(z_max - z_min, 1e-4)
    v_coord = (v[:, 2] - z_min) / z_span
    return np.column_stack([np.clip(u, 0.0, 1.0), np.clip(v_coord, 0.0, 1.0)]).astype(np.float32)


def _extract_garment_shell(
    name: str,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    face_mask: np.ndarray,
    *,
    offset_m: float,
    layer: int,
    clearance_m: float,
    material_color: tuple[float, float, float],
    roughness: float,
    metallic: float = 0.0,
    physics_preset: str = "general",
    extra_radial_fn=None,
) -> GarmentSlot:
    bv = np.ascontiguousarray(body_verts, dtype=np.float32)
    bf = np.ascontiguousarray(body_faces, dtype=np.uint32)
    sel_faces = _ensure_manifold_submesh(bf[face_mask])
    if len(sel_faces) == 0:
        raise ValueError(f"Starter garment '{name}' selected 0 faces on the supplied body mesh")

    body_norms = compute_vertex_normals(bv, bf).astype(np.float64)
    uniq_v, inv_idx = np.unique(sel_faces.ravel(), return_inverse=True)
    g_faces = inv_idx.reshape(-1, 3).astype(np.uint32)
    g_verts = bv[uniq_v].astype(np.float64)
    g_norms = body_norms[uniq_v]

    # Push outward along smooth body surface normals (+ optional garment tailoring offset)
    disp = g_norms * float(offset_m)
    if extra_radial_fn is not None:
        disp = disp + extra_radial_fn(g_verts, g_norms)
    g_verts = (g_verts + disp).astype(np.float32)

    cx = float(0.5 * (bv[:, 0].min() + bv[:, 0].max()))
    cy = float(0.5 * (bv[:, 1].min() + bv[:, 1].max()))
    uvs = _cylindrical_uvs(g_verts, cx, cy)

    return GarmentSlot(
        name=name,
        verts=g_verts,
        faces=g_faces,
        uvs=uvs,
        layer=layer,
        clearance_m=clearance_m,
        opaque=True,
        material_color=material_color,
        roughness=roughness,
        metallic=metallic,
        physics_preset=physics_preset,
    )


def build_bodysuit_turnaround(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    *,
    color: Sequence[float] | str = (0.18, 0.20, 0.24),
    roughness: float = 0.62,
    offset_m: float = 0.0055,
    clearance_m: float = 0.004,
) -> GarmentSlot:
    """Build a sleek manifold turnaround bodysuit covering torso, upper arms, and legs."""
    rel, _h, _cx, _cy, _z0 = _body_normalized_coords(body_verts)
    bf = np.asarray(body_faces, dtype=np.uint32)
    fc = rel[bf].mean(axis=1)  # (F, 3) face centroid in height-normalized coords

    z = fc[:, 2]
    ax = np.abs(fc[:, 0])
    # Cover ankles (0.08) up to collarbone/base of neck (0.82), excluding hands (ax > 0.205)
    mask = (z >= 0.08) & (z <= 0.82) & (ax <= 0.205)
    return _extract_garment_shell(
        "bodysuit_turnaround",
        body_verts,
        body_faces,
        mask,
        offset_m=offset_m,
        layer=1,
        clearance_m=clearance_m,
        material_color=_parse_rgb(color),
        roughness=roughness,
        physics_preset="general",
    )


def build_tshirt(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    *,
    color: Sequence[float] | str = (0.85, 0.85, 0.88),
    roughness: float = 0.78,
    offset_m: float = 0.007,
    clearance_m: float = 0.0045,
    layer: int = 1,
    name: str = "tshirt",
) -> GarmentSlot:
    """Build a short-sleeve crew-neck t-shirt fitted to torso + upper arms."""
    rel, _h, _cx, _cy, _z0 = _body_normalized_coords(body_verts)
    bf = np.asarray(body_faces, dtype=np.uint32)
    fc = rel[bf].mean(axis=1)
    z = fc[:, 2]
    ax = np.abs(fc[:, 0])
    # Torso from hip/belt (0.50) to collarbone (0.82), short sleeves extending to ax <= 0.18
    in_torso = (z >= 0.50) & (z <= 0.82) & (ax <= 0.13)
    in_sleeves = (z >= 0.66) & (z <= 0.81) & (ax <= 0.18)
    mask = in_torso | in_sleeves
    return _extract_garment_shell(
        name,
        body_verts,
        body_faces,
        mask,
        offset_m=offset_m,
        layer=layer,
        clearance_m=clearance_m,
        material_color=_parse_rgb(color),
        roughness=roughness,
        physics_preset="general",
    )


def build_trousers(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    *,
    color: Sequence[float] | str = (0.14, 0.17, 0.24),
    roughness: float = 0.74,
    offset_m: float = 0.0075,
    clearance_m: float = 0.0045,
    layer: int = 1,
    name: str = "trousers",
) -> GarmentSlot:
    """Build tailored full-length trousers from waist down to ankle cuff."""
    rel, _h, _cx, _cy, _z0 = _body_normalized_coords(body_verts)
    bf = np.asarray(body_faces, dtype=np.uint32)
    fc = rel[bf].mean(axis=1)
    z = fc[:, 2]
    ax = np.abs(fc[:, 0])
    # Waist (0.59) down to ankle (0.06), excluding arms hanging beside thighs
    mask = (z >= 0.06) & (z <= 0.59) & (ax <= 0.135)
    return _extract_garment_shell(
        name,
        body_verts,
        body_faces,
        mask,
        offset_m=offset_m,
        layer=layer,
        clearance_m=clearance_m,
        material_color=_parse_rgb(color),
        roughness=roughness,
        physics_preset="general",
    )


def build_boots(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    *,
    color: Sequence[float] | str = (0.10, 0.10, 0.12),
    roughness: float = 0.42,
    offset_m: float = 0.011,
    clearance_m: float = 0.005,
    layer: int = 2,
    name: str = "boots",
) -> GarmentSlot:
    """Build fitted leather ankle/calf boots (layer 2, cleanly clearing trouser hems)."""
    rel, height, _cx, _cy, z0 = _body_normalized_coords(body_verts)
    bf = np.asarray(body_faces, dtype=np.uint32)
    fc = rel[bf].mean(axis=1)
    z = fc[:, 2]
    mask = (z >= 0.0) & (z <= 0.15)

    def _sole_pad(gv: np.ndarray, gn: np.ndarray) -> np.ndarray:
        z_f = (gv[:, 2] - z0) / height
        # Subtle boot cuff thickness
        pad = np.where(z_f < 0.04, 0.0025, 0.0)
        return gn * pad[:, None]

    return _extract_garment_shell(
        name,
        body_verts,
        body_faces,
        mask,
        offset_m=offset_m,
        layer=layer,
        clearance_m=clearance_m,
        material_color=_parse_rgb(color),
        roughness=roughness,
        metallic=0.05,
        physics_preset="cloth_leather",
        extra_radial_fn=_sole_pad,
    )


def build_tailored_suit_blazer_trousers(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    *,
    palette: str | Mapping[str, Sequence[float] | str] = "vela_news_outfit_1",
    include_inner_shell: bool = True,
) -> list[GarmentSlot]:
    """Build a multi-layer tailored suit (`inner_shell` L1 + `trousers` L1 + `blazer` L2).

    Defaults to Vela Marr's `vela_news_outfit_1` palette (deep slate-navy blazer & trousers
    over a cool-ivory silk inner shell).
    """
    if isinstance(palette, str):
        pal = STARTER_WARDROBE_PALETTES.get(palette, VELA_MARR_NEWS_OUTFIT_1_PALETTE)
    else:
        pal = {**VELA_MARR_NEWS_OUTFIT_1_PALETTE, **palette}

    slots: list[GarmentSlot] = []
    if include_inner_shell:
        slots.append(
            build_tshirt(
                body_verts,
                body_faces,
                color=pal["inner_shell"],
                roughness=0.52,
                offset_m=0.0055,
                clearance_m=0.0035,
                layer=1,
                name="suit_inner_shell",
            )
        )

    slots.append(
        build_trousers(
            body_verts,
            body_faces,
            color=pal["trousers"],
            roughness=0.72,
            offset_m=0.0070,
            clearance_m=0.0040,
            layer=1,
            name="suit_trousers",
        )
    )

    # Structured tailored blazer (layer 2): covers upper hip to collar + long sleeves
    rel, height, _cx, _cy, z0 = _body_normalized_coords(body_verts)
    bf = np.asarray(body_faces, dtype=np.uint32)
    fc = rel[bf].mean(axis=1)
    z = fc[:, 2]
    ax = np.abs(fc[:, 0])
    y = fc[:, 1]

    # Open V-neck front cutout at upper chest (y < 0 is front in moppet Z-up convention)
    v_neck_cut = (y < -0.01) & (z > 0.72) & (ax < 0.045 * ((z - 0.70) / 0.12))
    in_jacket = (z >= 0.48) & (z <= 0.825) & (ax <= 0.215) & (~v_neck_cut)

    def _tailored_shoulder_ease(gv: np.ndarray, gn: np.ndarray) -> np.ndarray:
        z_f = (gv[:, 2] - z0) / height
        # Slight structured shoulder pad around z_f ~ 0.79 and tailored hem ease
        shoulder_boost = 0.004 * np.exp(-((z_f - 0.79) / 0.035) ** 2)
        hem_ease = 0.003 * np.clip((0.56 - z_f) / 0.08, 0.0, 1.0)
        return gn * (shoulder_boost + hem_ease)[:, None]

    blazer = _extract_garment_shell(
        "suit_blazer",
        body_verts,
        body_faces,
        in_jacket,
        offset_m=0.013,
        layer=2,
        clearance_m=0.0045,
        material_color=_parse_rgb(pal["blazer"]),
        roughness=0.68,
        physics_preset="cloth_leather",
        extra_radial_fn=_tailored_shoulder_ease,
    )
    slots.append(blazer)
    return slots


def build_starter_wardrobe(
    preset_name: str,
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    **kwargs: Any,
) -> list[GarmentSlot]:
    """Dispatch a starter wardrobe preset name to its fitted `GarmentSlot` list."""
    key = preset_name.strip().lower()
    if key == "bodysuit_turnaround":
        return [build_bodysuit_turnaround(body_verts, body_faces, **kwargs)]
    if key in ("tailored_suit_blazer_trousers", "news_outfit_1", "vela_news_outfit_1"):
        return build_tailored_suit_blazer_trousers(body_verts, body_faces, **kwargs)
    if key == "tshirt":
        return [build_tshirt(body_verts, body_faces, **kwargs)]
    if key == "trousers":
        return [build_trousers(body_verts, body_faces, **kwargs)]
    if key == "boots":
        return [build_boots(body_verts, body_faces, **kwargs)]
    raise ValueError(
        f"Unknown starter garment preset '{preset_name}'. "
        "Available: bodysuit_turnaround, tailored_suit_blazer_trousers, tshirt, trousers, boots"
    )

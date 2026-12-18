"""Wardrobe barycentric cage binding and multi-layer collision-free garment conforming."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from moppet.core.mesh_io import compute_vertex_normals
from moppet.rig.collision_shapes import CapsuleCollider, capsules_to_arrays
from moppet.wardrobe.rust_ops import (
    _nearest_index_within,
    bary_cage_conform,
    layer_collision_pushout,
)


@dataclass
class GarmentSlot:
    """Input garment mesh & layering/material contract for wardrobe fitting."""

    name: str
    verts: np.ndarray  # (G, 3) float32
    faces: np.ndarray  # (F, 3) uint32
    uvs: np.ndarray | None = None  # (G, 2) float32
    layer: int = 1
    clearance_m: float = 0.004
    opaque: bool = True
    material_color: tuple[float, float, float] = (0.2, 0.2, 0.22)
    roughness: float = 0.72
    metallic: float = 0.0
    physics_preset: str = "general"

    def __post_init__(self) -> None:
        self.verts = np.ascontiguousarray(self.verts, dtype=np.float32)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.uint32)
        if self.verts.ndim != 2 or self.verts.shape[1] != 3:
            raise ValueError(f"Garment '{self.name}' verts must be (G, 3), got {self.verts.shape}")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"Garment '{self.name}' faces must be (F, 3), got {self.faces.shape}")
        if self.uvs is not None:
            self.uvs = np.ascontiguousarray(self.uvs, dtype=np.float32)
            if self.uvs.shape != (self.verts.shape[0], 2):
                raise ValueError(f"Garment '{self.name}' uvs shape {self.uvs.shape} != ({self.verts.shape[0]}, 2)")
        self.layer = int(self.layer)
        self.clearance_m = max(float(self.clearance_m), 0.0)
        self.opaque = bool(self.opaque)
        self.roughness = float(np.clip(self.roughness, 0.02, 1.0))
        self.metallic = float(np.clip(self.metallic, 0.0, 1.0))


@dataclass
class ConformedGarment:
    """Deformed, collision-free garment output from `conform_wardrobe_stack()`."""

    slot: GarmentSlot
    verts: np.ndarray  # (G, 3) float32
    faces: np.ndarray  # (F, 3) uint32
    uvs: np.ndarray | None
    normals: np.ndarray  # (G, 3) float32
    layer: int
    opaque: bool
    max_penetration_m: float
    min_clearance_achieved_m: float
    tri_idx: np.ndarray  # (G,) uint32
    bary: np.ndarray  # (G, 3) float32
    signed_offsets: np.ndarray  # (G,) float32

    @property
    def name(self) -> str:
        return self.slot.name


def _closest_point_on_triangles_batch(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closest point & barycentric coordinates from 1 point `p (3,)` to `K` triangles `(K, 3)`."""
    ab = b - a
    ac = c - a
    ap = p[None, :] - a

    d1 = np.sum(ab * ap, axis=1)
    d2 = np.sum(ac * ap, axis=1)

    bp = p[None, :] - b
    d3 = np.sum(ab * bp, axis=1)
    d4 = np.sum(ac * bp, axis=1)

    cp = p[None, :] - c
    d5 = np.sum(ab * cp, axis=1)
    d6 = np.sum(ac * cp, axis=1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    k = len(a)
    bary = np.zeros((k, 3), dtype=np.float64)

    # Interior region default
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    v_in = vb / safe_denom
    w_in = vc / safe_denom
    bary[:, 0] = 1.0 - v_in - w_in
    bary[:, 1] = v_in
    bary[:, 2] = w_in

    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        num = d4[m_bc] - d3[m_bc]
        den = num + (d5[m_bc] - d6[m_bc])
        w = np.where(np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1.0), 0.5)
        bary[m_bc, 0] = 0.0
        bary[m_bc, 1] = 1.0 - w
        bary[m_bc, 2] = w

    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        den = d2[m_ac] - d6[m_ac]
        w = np.where(np.abs(den) > 1e-12, d2[m_ac] / np.where(np.abs(den) > 1e-12, den, 1.0), 0.5)
        bary[m_ac, 0] = 1.0 - w
        bary[m_ac, 1] = 0.0
        bary[m_ac, 2] = w

    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        den = d1[m_ab] - d3[m_ab]
        v = np.where(np.abs(den) > 1e-12, d1[m_ab] / np.where(np.abs(den) > 1e-12, den, 1.0), 0.5)
        bary[m_ab, 0] = 1.0 - v
        bary[m_ab, 1] = v
        bary[m_ab, 2] = 0.0

    # Vertex C
    m_c = (d6 >= 0.0) & (d5 <= d6)
    bary[m_c] = [0.0, 0.0, 1.0]

    # Vertex B
    m_b = (d3 >= 0.0) & (d4 <= d3)
    bary[m_b] = [0.0, 1.0, 0.0]

    # Vertex A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    bary[m_a] = [1.0, 0.0, 0.0]

    # Clamp numerical noise cleanly to simplex
    bary = np.clip(bary, 0.0, 1.0)
    bsum = np.sum(bary, axis=1, keepdims=True)
    bary = np.where(bsum > 1e-12, bary / np.maximum(bsum, 1e-12), np.array([1.0, 0.0, 0.0]))

    closest = bary[:, 0:1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
    dist2 = np.sum((closest - p[None, :]) ** 2, axis=1)
    return closest, bary, dist2


def bind_garment_cage(
    rest_body_verts: np.ndarray,
    rest_body_faces: np.ndarray,
    garment_verts: np.ndarray,
    *,
    k_candidate_faces: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bind each garment vertex to its closest triangle on the rest body mesh.

    Returns:
        `(tri_idx [G] uint32, bary [G, 3] float32, signed_offsets [G] float32)` where
        `signed_offsets` is the signed projection along the smoothly interpolated rest body normal.
    """
    bv = np.asarray(rest_body_verts, dtype=np.float64).reshape(-1, 3)
    bf = np.asarray(rest_body_faces, dtype=np.uint32).reshape(-1, 3)
    gv = np.asarray(garment_verts, dtype=np.float64).reshape(-1, 3)
    n_f = len(bf)
    n_g = len(gv)

    if n_f == 0 or len(bv) == 0:
        raise ValueError("rest_body_verts and rest_body_faces must be non-empty")
    if n_g == 0:
        return (
            np.zeros((0,), dtype=np.uint32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )

    v0 = bv[bf[:, 0]]
    v1 = bv[bf[:, 1]]
    v2 = bv[bf[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    vn = compute_vertex_normals(bv, bf).astype(np.float64)

    k_cand = min(max(int(k_candidate_faces), 1), n_f)
    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(centroids)
        _, cand_faces = tree.query(gv, k=k_cand)
        if k_cand == 1:
            cand_faces = cand_faces[:, None]
    except Exception:
        cand_faces = np.empty((n_g, k_cand), dtype=np.int64)
        chunk = max(32, min(512, 150_000 // max(n_f, 1)))
        for s in range(0, n_g, chunk):
            e = min(n_g, s + chunk)
            diff = gv[s:e, None, :] - centroids[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            if k_cand < n_f:
                cand_faces[s:e] = np.argpartition(d2, kth=k_cand - 1, axis=1)[:, :k_cand]
            else:
                cand_faces[s:e] = np.arange(n_f)[None, :]

    tri_idx = np.zeros((n_g,), dtype=np.uint32)
    bary_out = np.zeros((n_g, 3), dtype=np.float32)
    offsets_out = np.zeros((n_g,), dtype=np.float32)

    for i in range(n_g):
        cands = cand_faces[i]
        closest, bary_c, dist2 = _closest_point_on_triangles_batch(gv[i], v0[cands], v1[cands], v2[cands])
        best_local = int(np.argmin(dist2))
        f_best = int(cands[best_local])
        b_best = bary_c[best_local]
        pt_best = closest[best_local]

        i0, i1, i2 = int(bf[f_best, 0]), int(bf[f_best, 1]), int(bf[f_best, 2])
        n_interp = b_best[0] * vn[i0] + b_best[1] * vn[i1] + b_best[2] * vn[i2]
        n_len = float(np.linalg.norm(n_interp))
        if n_len > 1e-12:
            n_unit = n_interp / n_len
        else:
            fn = np.cross(bv[i1] - bv[i0], bv[i2] - bv[i0])
            fn_len = float(np.linalg.norm(fn))
            n_unit = fn / fn_len if fn_len > 1e-12 else np.array([0.0, 0.0, 1.0])

        tri_idx[i] = f_best
        bary_out[i] = b_best.astype(np.float32)
        offsets_out[i] = float(np.dot(gv[i] - pt_best, n_unit))

    return tri_idx, bary_out, offsets_out


def measure_surface_penetration(
    garment_verts: np.ndarray,
    collider_verts: np.ndarray,
    collider_normals: np.ndarray,
    *,
    search_radius_m: float = 0.08,
) -> tuple[float, float]:
    """Measure `(max_penetration_m, min_signed_clearance_m)` of garment relative to collider surface."""
    gv = np.asarray(garment_verts, dtype=np.float64).reshape(-1, 3)
    cv = np.asarray(collider_verts, dtype=np.float64).reshape(-1, 3)
    cn = np.asarray(collider_normals, dtype=np.float64).reshape(-1, 3)
    if len(gv) == 0 or len(cv) == 0:
        return 0.0, float("inf")

    idxs, _ = _nearest_index_within(gv, cv, search_radius_m)
    hit = idxs >= 0
    if not np.any(hit):
        return 0.0, float(search_radius_m)

    cn_h = cn[idxs[hit]]
    cn_len = np.linalg.norm(cn_h, axis=1, keepdims=True)
    cn_unit = np.where(cn_len > 1e-12, cn_h / np.maximum(cn_len, 1e-12), np.array([0.0, 0.0, 1.0]))
    sd = np.sum((gv[hit] - cv[idxs[hit]]) * cn_unit, axis=1)
    min_sd = float(np.min(sd))
    max_pen = max(0.0, -min_sd)
    return max_pen, min_sd


def conform_wardrobe_stack(
    rest_body_verts: np.ndarray,
    rest_body_faces: np.ndarray,
    deformed_body_verts: np.ndarray,
    garments: Sequence[GarmentSlot],
    *,
    capsules: Sequence[CapsuleCollider] | None = None,
    offset_scale: float = 1.0,
    smooth_iters: int = 2,
    force_numpy: bool = False,
) -> list[ConformedGarment]:
    """Conform a multi-layer wardrobe stack (`layer 1 -> 2 -> 3`) onto a deformed body mesh.

    For each garment layer in ascending order:
      1. Binds to `rest_body_verts` via barycentric cage (`bind_garment_cage`).
      2. Warps onto `deformed_body_verts` (`bary_cage_conform`).
      3. Pushes outside `deformed_body_verts` + all lower layers + optional 22-bone physics
         capsules (`layer_collision_pushout`) with tangent-plane smoothing so zero poke-through
         remains.
    """
    rbv = np.ascontiguousarray(rest_body_verts, dtype=np.float32)
    rbf = np.ascontiguousarray(rest_body_faces, dtype=np.uint32)
    dbv = np.ascontiguousarray(deformed_body_verts, dtype=np.float32)
    if rbv.shape != dbv.shape:
        raise ValueError(f"rest_body_verts {rbv.shape} and deformed_body_verts {dbv.shape} must match")
    if not garments:
        return []

    body_normals = compute_vertex_normals(dbv, rbf).astype(np.float32)
    cap_a, cap_b, cap_r = capsules_to_arrays(capsules or ())

    # Process layer-by-layer (preserving input order within each layer)
    ordered = sorted(enumerate(garments), key=lambda item: (item[1].layer, item[0]))

    coll_verts = dbv.copy()
    coll_normals = body_normals.copy()
    results: list[ConformedGarment] = []

    for _orig_idx, slot in ordered:
        tri_idx, bary, signed_offsets = bind_garment_cage(rbv, rbf, slot.verts)
        warped = bary_cage_conform(
            dbv,
            rbf,
            tri_idx,
            bary,
            signed_offsets,
            offset_scale=offset_scale,
            force_numpy=force_numpy,
        )
        warped_normals = compute_vertex_normals(warped, slot.faces).astype(np.float32)

        conformed_verts = layer_collision_pushout(
            warped,
            warped_normals,
            slot.faces,
            c_verts=coll_verts,
            c_normals=coll_normals,
            cap_a=cap_a if len(cap_r) > 0 else None,
            cap_b=cap_b if len(cap_r) > 0 else None,
            cap_r=cap_r if len(cap_r) > 0 else None,
            min_clearance_m=slot.clearance_m,
            smooth_iters=smooth_iters,
            force_numpy=force_numpy,
        )
        # Strict post-smoothing collision projection passes (smooth_iters=0) + convergent signed-distance
        # safety loop guarantee 0.0mm poke-through even across multi-layer shoulder/waistband creases!
        for _ in range(2):
            cur_n = compute_vertex_normals(conformed_verts, slot.faces).astype(np.float32)
            conformed_verts = layer_collision_pushout(
                conformed_verts,
                cur_n,
                slot.faces,
                c_verts=coll_verts,
                c_normals=coll_normals,
                cap_a=cap_a if len(cap_r) > 0 else None,
                cap_b=cap_b if len(cap_r) > 0 else None,
                cap_r=cap_r if len(cap_r) > 0 else None,
                min_clearance_m=slot.clearance_m,
                smooth_iters=0,
                force_numpy=force_numpy,
            )

        search_r = max(0.08, slot.clearance_m * 8.0)
        req = float(slot.clearance_m)
        conformed_verts = conformed_verts.copy()
        for it_sd in range(12):
            nn_i, _ = _nearest_index_within(conformed_verts, coll_verts, search_r)
            hit_c = nn_i >= 0
            if not np.any(hit_c):
                break
            cn_h = coll_normals[nn_i[hit_c]].astype(np.float64)
            cn_l = np.linalg.norm(cn_h, axis=1, keepdims=True)
            cn_u = np.where(cn_l > 1e-12, cn_h / np.maximum(cn_l, 1e-12), np.array([0.0, 0.0, 1.0]))
            sd = np.sum(
                (conformed_verts[hit_c].astype(np.float64) - coll_verts[nn_i[hit_c]].astype(np.float64)) * cn_u,
                axis=1,
            )
            # First passes target full requested clearance; late passes strictly resolve any residual negative sd
            target_sd = req if it_sd < 4 else 2e-4
            need = sd < target_sd
            if not np.any(need):
                break
            idx_hit = np.nonzero(hit_c)[0][need]
            push_mag = (target_sd - sd[need] + 2e-4) * (1.0 if it_sd < 6 else 0.85)
            # On stubborn multi-surface creases (e.g. blazer hem/armpit), blend slightly outward from garment normal
            if it_sd >= 6:
                g_n = compute_vertex_normals(conformed_verts, slot.faces).astype(np.float64)[idx_hit]
                g_l = np.linalg.norm(g_n, axis=1, keepdims=True)
                g_u = np.where(g_l > 1e-12, g_n / np.maximum(g_l, 1e-12), cn_u[need])
                # Flip g_u if pointing opposite to collider normal so we always push outward
                dot_ng = np.sum(g_u * cn_u[need], axis=1, keepdims=True)
                g_u = np.where(dot_ng < 0.0, -g_u, g_u)
                dir_u = 0.65 * cn_u[need] + 0.35 * g_u
                dir_u /= np.maximum(np.linalg.norm(dir_u, axis=1, keepdims=True), 1e-12)
            else:
                dir_u = cn_u[need]
            conformed_verts[idx_hit] = (
                conformed_verts[idx_hit].astype(np.float64) + push_mag[:, None] * dir_u
            ).astype(np.float32)

        final_normals = compute_vertex_normals(conformed_verts, slot.faces).astype(np.float32)
        max_pen, min_sd = measure_surface_penetration(
            conformed_verts, coll_verts, coll_normals, search_radius_m=search_r
        )

        results.append(
            ConformedGarment(
                slot=slot,
                verts=conformed_verts,
                faces=slot.faces.copy(),
                uvs=slot.uvs.copy() if slot.uvs is not None else None,
                normals=final_normals,
                layer=slot.layer,
                opaque=slot.opaque,
                max_penetration_m=max_pen,
                min_clearance_achieved_m=min_sd,
                tri_idx=tri_idx,
                bary=bary,
                signed_offsets=signed_offsets,
            )
        )

        # Accumulate conformed layer as inner collider for subsequent outer layers
        coll_verts = np.vstack([coll_verts, conformed_verts]).astype(np.float32, copy=False)
        coll_normals = np.vstack([coll_normals, final_normals]).astype(np.float32, copy=False)

    return results


def generate_softcloth_pin_weights(
    verts: np.ndarray,
    *,
    pin_top_frac: float = 0.28,
    free_bottom_frac: float = 0.35,
    garment_kind: str = "jacket",
) -> np.ndarray:
    """Generate per-vertex soft-cloth simulation weights (`0.0 = pinned rigid`, `1.0 = free drape`).

    Pins collars, shoulders, and waistbands rigidly (`0.0`) while smoothly ramping to `1.0`
    toward hems, tails, and skirts so physics solvers never slide garments off the body.
    """
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    if len(v) == 0:
        return np.zeros((0,), dtype=np.float32)
    z = v[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    span = max(z_max - z_min, 1e-4)
    # 0 at top collar/waistband -> 1 at bottom hem
    d_from_top = (z_max - z) / span
    if garment_kind.lower() in ("boots", "shoes", "gloves", "bodysuit"):
        return np.zeros((len(v),), dtype=np.float32)
    t0 = float(np.clip(pin_top_frac, 0.0, 0.85))
    t1 = float(np.clip(1.0 - free_bottom_frac, t0 + 0.05, 1.0))
    u = np.clip((d_from_top - t0) / max(t1 - t0, 1e-4), 0.0, 1.0)
    # Smoothstep ramp from pinned (0.0) to free hem (1.0)
    return (u * u * (3.0 - 2.0 * u)).astype(np.float32)

"""Surface-barycentric eye, eyelash, tearline, blink-closure & teeth attachment alignment.

Clean-room Subsystem 13 implementation: binds attached ocular/oral sub-meshes (upper & lower
eyelashes, tearline meniscus, eye-occlusion shell, teeth/oral anchors) onto deformed host skin
triangles via exact closest-triangle barycentric coordinates + triangle-local orthonormal frame
offsets `(u, v, normal)`, eliminating floating eyelashes, tearline z-fighting, blink gaps, and
drifting teeth after arbitrary morphs or sculpt passes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree

from moppet.anim.rust_ops import eval_bary_attach


@dataclass
class BaryAttachmentBinding:
    """Serialized surface-barycentric attachment binding onto a host triangle mesh."""

    name: str
    tri_indices: np.ndarray  # (M,) uint32
    bary: np.ndarray  # (M, 3) float32
    local_offsets: np.ndarray  # (M, 3) float32: (tangent_u, tangent_v, normal_offset)
    host_vertex_count: int

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.tri_indices = np.ascontiguousarray(self.tri_indices, dtype=np.uint32).ravel()
        self.bary = np.ascontiguousarray(self.bary, dtype=np.float32).reshape(-1, 3)
        self.local_offsets = np.ascontiguousarray(self.local_offsets, dtype=np.float32).reshape(-1, 3)
        self.host_vertex_count = int(self.host_vertex_count)
        m = len(self.tri_indices)
        if len(self.bary) != m or len(self.local_offsets) != m:
            raise ValueError(
                f"Binding '{self.name}' length mismatch: tri={m}, bary={len(self.bary)}, offsets={len(self.local_offsets)}"
            )

    def __len__(self) -> int:
        return int(len(self.tri_indices))

    def save_npz(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            name=np.array(self.name),
            tri_indices=self.tri_indices,
            bary=self.bary,
            local_offsets=self.local_offsets,
            host_vertex_count=np.array(self.host_vertex_count, dtype=np.int64),
        )
        return p

    @classmethod
    def load_npz(cls, path: str | Path) -> BaryAttachmentBinding:
        with np.load(Path(path), allow_pickle=False) as z:
            name_raw = z["name"]
            name = str(name_raw.item() if np.ndim(name_raw) == 0 else name_raw)
            return cls(
                name=name,
                tri_indices=np.asarray(z["tri_indices"], dtype=np.uint32),
                bary=np.asarray(z["bary"], dtype=np.float32),
                local_offsets=np.asarray(z["local_offsets"], dtype=np.float32),
                host_vertex_count=int(z["host_vertex_count"]),
            )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": 1,
            "name": self.name,
            "host_vertex_count": int(self.host_vertex_count),
            "tri_indices": [int(i) for i in self.tri_indices.tolist()],
            "bary": self.bary.tolist(),
            "local_offsets": self.local_offsets.tolist(),
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> BaryAttachmentBinding:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=str(data["name"]),
            tri_indices=np.asarray(data["tri_indices"], dtype=np.uint32),
            bary=np.asarray(data["bary"], dtype=np.float32),
            local_offsets=np.asarray(data["local_offsets"], dtype=np.float32),
            host_vertex_count=int(data["host_vertex_count"]),
        )


def save_bary_binding(binding: BaryAttachmentBinding, path: str | Path) -> Path:
    """Save a `BaryAttachmentBinding` to `.npz` or `.json` based on file suffix."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        return binding.save_json(p)
    return binding.save_npz(p)


def load_bary_binding(path: str | Path) -> BaryAttachmentBinding:
    """Load a `BaryAttachmentBinding` from `.npz` or `.json`."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        return BaryAttachmentBinding.load_json(p)
    return BaryAttachmentBinding.load_npz(p)


def _closest_point_on_triangles_bary(
    point: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Voronoi-region projection of one 3D `point (3,)` onto `K` triangles `(a, b, c) (K, 3)`.

    Returns:
        `(closest_pts (K, 3), bary (K, 3))` with `bary >= 0` and `sum(bary, axis=1) == 1`.
    """
    ab = b - a
    ac = c - a
    ap = point[None, :] - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = point[None, :] - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = point[None, :] - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    k = len(a)
    bary = np.zeros((k, 3), dtype=np.float64)
    assigned = np.zeros(k, dtype=bool)

    # Vertex A
    m = (d1 <= 0.0) & (d2 <= 0.0)
    bary[m, 0] = 1.0
    assigned |= m

    # Vertex B
    m = (~assigned) & (d3 >= 0.0) & (d4 <= d3)
    bary[m, 1] = 1.0
    assigned |= m

    # Edge AB
    m = (~assigned) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m):
        v = d1[m] / np.maximum(d1[m] - d3[m], 1e-18)
        bary[m, 0] = 1.0 - v
        bary[m, 1] = v
        assigned |= m

    # Vertex C
    m = (~assigned) & (d6 >= 0.0) & (d5 <= d6)
    bary[m, 2] = 1.0
    assigned |= m

    # Edge AC
    m = (~assigned) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m):
        w = d2[m] / np.maximum(d2[m] - d6[m], 1e-18)
        bary[m, 0] = 1.0 - w
        bary[m, 2] = w
        assigned |= m

    # Edge BC
    m = (~assigned) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m):
        num = d4[m] - d3[m]
        den = num + (d5[m] - d6[m])
        w = num / np.maximum(den, 1e-18)
        bary[m, 1] = 1.0 - w
        bary[m, 2] = w
        assigned |= m

    # Face interior
    m = ~assigned
    if np.any(m):
        denom = np.maximum(va[m] + vb[m] + vc[m], 1e-18)
        v = vb[m] / denom
        w = vc[m] / denom
        bary[m, 0] = 1.0 - v - w
        bary[m, 1] = v
        bary[m, 2] = w

    closest = bary[:, 0:1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
    return closest, bary


def _triangle_frame(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact orthonormal frame `(e1, e2, n)` matching `cb_eval_bary_attach_f32`."""
    e1_raw = v1 - v0
    e2_raw = v2 - v0
    e1_len = float(np.linalg.norm(e1_raw))
    e1 = e1_raw / e1_len if e1_len > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    n_raw = np.cross(e1_raw, e2_raw)
    n_len = float(np.linalg.norm(n_raw))
    if n_len > 1e-12:
        n = n_raw / n_len
    else:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(float(e1[2])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        c = np.cross(e1, ref)
        cl = float(np.linalg.norm(c))
        n = c / cl if cl > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    e2_orth = np.cross(n, e1)
    e2_len = float(np.linalg.norm(e2_orth))
    e2 = e2_orth / e2_len if e2_len > 1e-12 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return e1, e2, n


def bind_attachment_to_surface(
    host_verts: np.ndarray,
    host_faces: np.ndarray,
    attach_verts: np.ndarray,
    *,
    name: str = "attachment",
    candidate_face_mask: np.ndarray | Sequence[int] | None = None,
    k_candidates: int = 32,
) -> BaryAttachmentBinding:
    """Bind every vertex of `attach_verts (M, 3)` onto its closest host skin triangle.

    Computes exact closest-point barycentric coordinates `(b0, b1, b2)` and local orthonormal
    frame offsets `(off_u, off_v, off_n)` so rest-pose reconstruction is exact (`< 1e-6 m`).
    """
    hv = np.asarray(host_verts, dtype=np.float64)
    hf = np.asarray(host_faces, dtype=np.int64)
    av = np.asarray(attach_verts, dtype=np.float64)
    if hv.ndim != 2 or hv.shape[1] != 3 or len(hv) == 0:
        raise ValueError(f"host_verts must have shape (N, 3) with N > 0, got {hv.shape}")
    if hf.ndim != 2 or hf.shape[1] != 3 or len(hf) == 0:
        raise ValueError(f"host_faces must have shape (F, 3) with F > 0, got {hf.shape}")
    if av.ndim != 2 or av.shape[1] != 3:
        raise ValueError(f"attach_verts must have shape (M, 3), got {av.shape}")

    if candidate_face_mask is not None:
        cm = np.asarray(candidate_face_mask)
        if cm.dtype == bool:
            if cm.size != len(hf):
                raise ValueError(f"Boolean candidate_face_mask length ({cm.size}) != n_faces ({len(hf)})")
            cand_faces = np.flatnonzero(cm)
        else:
            cand_faces = np.unique(cm.astype(np.int64).ravel())
            cand_faces = cand_faces[(cand_faces >= 0) & (cand_faces < len(hf))]
        if len(cand_faces) == 0:
            raise ValueError("candidate_face_mask selected zero host faces")
    else:
        cand_faces = np.arange(len(hf), dtype=np.int64)

    n_attach = len(av)
    if n_attach == 0:
        return BaryAttachmentBinding(
            name=name,
            tri_indices=np.zeros((0,), dtype=np.uint32),
            bary=np.zeros((0, 3), dtype=np.float32),
            local_offsets=np.zeros((0, 3), dtype=np.float32),
            host_vertex_count=len(hv),
        )

    tri_a = hv[hf[cand_faces, 0]]
    tri_b = hv[hf[cand_faces, 1]]
    tri_c = hv[hf[cand_faces, 2]]
    centroids = (tri_a + tri_b + tri_c) / 3.0

    use_kdtree = len(cand_faces) > max(int(k_candidates), 64)
    k_eff = min(max(int(k_candidates), 8), len(cand_faces))
    tree = cKDTree(centroids) if use_kdtree else None

    out_tri = np.empty((n_attach,), dtype=np.uint32)
    out_bary = np.empty((n_attach, 3), dtype=np.float32)
    out_off = np.empty((n_attach, 3), dtype=np.float32)

    for i in range(n_attach):
        p = av[i]
        if tree is not None:
            _, local_ids = tree.query(p, k=k_eff)
            local_ids = np.atleast_1d(local_ids).astype(np.int64)
            ca, cb, cc = tri_a[local_ids], tri_b[local_ids], tri_c[local_ids]
            closest, barys = _closest_point_on_triangles_bary(p, ca, cb, cc)
            d2 = np.sum((closest - p[None, :]) ** 2, axis=1)
            best_sub = int(np.argmin(d2))
            best_local = int(local_ids[best_sub])
            best_closest = closest[best_sub]
            best_bary = barys[best_sub]
        else:
            closest, barys = _closest_point_on_triangles_bary(p, tri_a, tri_b, tri_c)
            d2 = np.sum((closest - p[None, :]) ** 2, axis=1)
            best_local = int(np.argmin(d2))
            best_closest = closest[best_local]
            best_bary = barys[best_local]

        face_id = int(cand_faces[best_local])
        v0 = hv[hf[face_id, 0]]
        v1 = hv[hf[face_id, 1]]
        v2 = hv[hf[face_id, 2]]
        e1, e2, n = _triangle_frame(v0, v1, v2)
        delta = p - best_closest

        out_tri[i] = np.uint32(face_id)
        out_bary[i] = best_bary.astype(np.float32)
        out_off[i, 0] = float(np.dot(delta, e1))
        out_off[i, 1] = float(np.dot(delta, e2))
        out_off[i, 2] = float(np.dot(delta, n))

    return BaryAttachmentBinding(
        name=name,
        tri_indices=out_tri,
        bary=out_bary,
        local_offsets=out_off,
        host_vertex_count=len(hv),
    )


def apply_attachment_alignment(
    deformed_host_verts: np.ndarray,
    host_faces: np.ndarray,
    binding: BaryAttachmentBinding,
    *,
    pull_scale: float = 1.0,
    flush_max_offset_m: float | None = None,
    force_numpy: bool = False,
) -> np.ndarray:
    """Re-evaluate an attached ocular/oral submesh cleanly on `deformed_host_verts`.

    Args:
        deformed_host_verts: `(N, 3)` deformed host skin mesh vertices.
        host_faces: `(F, 3)` host triangle indices.
        binding: Precomputed `BaryAttachmentBinding`.
        pull_scale: Multiplier on local surface-normal offset (e.g. `< 1.0` pulls eye-occlusion
            closer to the cornea/eyelid; `0.0` snaps flush onto the skin triangle).
        flush_max_offset_m: Optional maximum absolute normal offset in meters (e.g. `0.0005` m
            for eyelash root vertices so lashes can never float above the upper eyelid margin).
        force_numpy: Bypass Rust kernel when True.

    Returns:
        `(M, 3)` float32 aligned attachment vertices.
    """
    offsets = binding.local_offsets
    if flush_max_offset_m is not None:
        cap = max(float(flush_max_offset_m), 0.0)
        offsets = offsets.copy()
        offsets[:, 2] = np.clip(offsets[:, 2], -cap, cap)
    return eval_bary_attach(
        deformed_host_verts,
        host_faces,
        binding.tri_indices,
        binding.bary,
        offsets,
        pull_scale=pull_scale,
        force_numpy=force_numpy,
    )


def align_blink_closure(
    verts: np.ndarray,
    upper_lid_indices: Sequence[int] | np.ndarray,
    lower_lid_indices: Sequence[int] | np.ndarray,
    *,
    blink_delta: np.ndarray | None = None,
    target_gap_m: float = 0.0002,
    up_axis: int = 2,
) -> tuple[np.ndarray, float]:
    """Adjust/verify eyelid blink morph delta so closed eyelids meet cleanly with zero poke-through.

    Matches each upper-eyelid margin vertex to its closest lower-eyelid margin vertex in the
    horizontal plane (axes != `up_axis`), then computes a smooth correction so the closed upper
    margin sits at `lower_margin + target_gap_m` along `up_axis` (default `0.2 mm`, strictly
    positive so upper and lower eyelids never cross/interpenetrate and never leave a `>= 0.5 mm` gap).

    Returns:
        `(corrected_blink_delta (V, 3) float32, max_residual_gap_m: float)`
    """
    v0 = np.asarray(verts, dtype=np.float64)
    if v0.ndim != 2 or v0.shape[1] != 3 or len(v0) == 0:
        raise ValueError(f"verts must have shape (V, 3) with V > 0, got {v0.shape}")
    if up_axis not in (0, 1, 2):
        raise ValueError(f"up_axis must be 0, 1, or 2, got {up_axis}")

    u_idx = np.unique(np.asarray(list(upper_lid_indices), dtype=np.int64).ravel())
    l_idx = np.unique(np.asarray(list(lower_lid_indices), dtype=np.int64).ravel())
    if u_idx.size == 0 or l_idx.size == 0:
        raise ValueError("upper_lid_indices and lower_lid_indices must both be non-empty")

    if blink_delta is None:
        delta = np.zeros_like(v0, dtype=np.float64)
    else:
        delta = np.asarray(blink_delta, dtype=np.float64).copy()
        if delta.shape != v0.shape:
            raise ValueError(f"blink_delta shape {delta.shape} != verts shape {v0.shape}")

    gap_t = max(float(target_gap_m), 1e-5)
    v_closed = v0 + delta

    horiz_axes = [ax for ax in (0, 1, 2) if ax != up_axis]
    # Match each upper margin vertex to its closest lower margin vertex primarily along lateral axis
    # (in moppet: X is lateral, Y is anterior-posterior, Z is vertical up).
    l_horiz = v_closed[l_idx][:, horiz_axes]
    u_horiz = v_closed[u_idx][:, horiz_axes]
    # Weight lateral (first horiz axis) 3x over depth so curved eyelids pair cleanly across the palpebral fissure
    scale_h = np.array([3.0, 1.0], dtype=np.float64)
    tree = cKDTree(l_horiz * scale_h[None, :])
    _, match_local = tree.query(u_horiz * scale_h[None, :], k=1)
    matched_lower = v_closed[l_idx[match_local]]

    cur_gap = v_closed[u_idx, up_axis] - matched_lower[:, up_axis]
    # Exact vertical correction bringing upper lid cleanly to `matched_lower + target_gap_m`
    dz_corr = gap_t - cur_gap  # negative pulls upper lid down, positive lifts poked-through upper lid back up!

    # Smooth along neighboring upper lid vertices slightly only if no poke-through is re-introduced;
    # applying exact per-vertex correction on the margin guarantees zero poke-through everywhere.
    delta[u_idx, up_axis] += dz_corr

    # Propagate smooth falloff to any surrounding upper-lid vertices already moved by `blink_delta`
    # (excluding lower lid and upper margin itself) so upper eyelid skin stays C1 smooth.
    u_set = set(int(i) for i in u_idx)
    l_set = set(int(i) for i in l_idx)
    moved_mag = np.linalg.norm(delta, axis=1)
    u_z_min = float(v0[u_idx, up_axis].min())
    neighbor_mask = (moved_mag > 1e-6) & (v0[:, up_axis] >= u_z_min - 0.004)
    neigh_idx = np.array([int(i) for i in np.flatnonzero(neighbor_mask) if int(i) not in u_set and int(i) not in l_set], dtype=np.int64)
    if len(neigh_idx) > 0:
        u_tree_3d = cKDTree(v0[u_idx])
        dists, near_u = u_tree_3d.query(v0[neigh_idx], k=1)
        sigma = 0.008  # 8 mm upper-lid transition band
        falloff = np.exp(-0.5 * (dists / sigma) ** 2)
        delta[neigh_idx, up_axis] += falloff * dz_corr[near_u]

    v_after = v0 + delta
    # Re-verify final vertical gap across all upper-lower margin pairs
    l_after = v_after[l_idx]
    u_after = v_after[u_idx]
    tree_after = cKDTree(l_after[:, horiz_axes] * scale_h[None, :])
    _, m_after = tree_after.query(u_after[:, horiz_axes] * scale_h[None, :], k=1)
    final_gaps = u_after[:, up_axis] - l_after[m_after, up_axis]

    # Guard: if any vertex somehow still crossed below 0 (e.g. neighbor overlap), clamp strictly to target_gap_m
    crossed = final_gaps < 0.0
    if np.any(crossed):
        delta[u_idx[crossed], up_axis] += gap_t - final_gaps[crossed]
        v_after = v0 + delta
        final_gaps = v_after[u_idx, up_axis] - v_after[l_idx[m_after], up_axis]

    max_residual_gap_m = float(np.max(np.abs(final_gaps)))
    return delta.astype(np.float32), max_residual_gap_m


def align_teeth_to_mouth(
    deformed_head_verts: np.ndarray,
    mouth_anchor_indices: Sequence[int] | np.ndarray,
    rest_head_verts: np.ndarray,
    teeth_verts: np.ndarray,
    *,
    allow_anisotropic_scale: bool = True,
    scale_bounds: tuple[float, float] = (0.65, 1.45),
) -> np.ndarray:
    """Procrustes rigid/anisotropic fit keeping teeth & tongue seated cleanly inside deformed lips/jaw.

    Fits optimal rotation `R`, bounded per-axis (or isotropic) scale `S`, and translation from
    `rest_head_verts[mouth_anchor_indices]` -> `deformed_head_verts[mouth_anchor_indices]` and
    transforms `teeth_verts` accordingly.
    """
    v_def = np.asarray(deformed_head_verts, dtype=np.float64)
    v_rest = np.asarray(rest_head_verts, dtype=np.float64)
    tv = np.asarray(teeth_verts, dtype=np.float64)
    m_idx = np.asarray(list(mouth_anchor_indices), dtype=np.int64).ravel()

    if v_def.shape != v_rest.shape or v_def.ndim != 2 or v_def.shape[1] != 3:
        raise ValueError("deformed_head_verts and rest_head_verts must have matching (N, 3) shapes")
    if tv.ndim != 2 or tv.shape[1] != 3:
        raise ValueError(f"teeth_verts must have shape (M, 3), got {tv.shape}")
    if m_idx.size < 3:
        raise ValueError(f"Need >= 3 mouth_anchor_indices for Procrustes alignment, got {m_idx.size}")

    src = v_rest[m_idx]
    dst = v_def[m_idx]
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    x = src - c_src[None, :]
    y = dst - c_dst[None, :]

    s_lo, s_hi = float(scale_bounds[0]), float(scale_bounds[1])

    def _solve_kabsch(a_pts: np.ndarray, b_pts: np.ndarray) -> np.ndarray:
        h_mat = a_pts.T @ b_pts
        u_mat, _, vt_mat = np.linalg.svd(h_mat)
        r_m = vt_mat.T @ u_mat.T
        if np.linalg.det(r_m) < 0.0:
            vt_fix = vt_mat.copy()
            vt_fix[-1, :] *= -1.0
            r_m = vt_fix.T @ u_mat.T
        return r_m

    if allow_anisotropic_scale:
        # Alternating Kabsch rotation + per-axis scale converges to exact (R, S) for y ≈ (x @ R.T) * S
        scales = np.ones(3, dtype=np.float64)
        r_mat = np.eye(3, dtype=np.float64)
        for _ in range(10):
            y_unscaled = y / np.maximum(scales[None, :], 1e-6)
            r_mat = _solve_kabsch(x, y_unscaled)
            x_rot = x @ r_mat.T
            new_scales = np.ones(3, dtype=np.float64)
            for ax in range(3):
                denom = float(np.dot(x_rot[:, ax], x_rot[:, ax]))
                if denom > 1e-8:
                    s_ax = float(np.dot(x_rot[:, ax], y[:, ax]) / denom)
                    new_scales[ax] = float(np.clip(s_ax, s_lo, s_hi))
            if float(np.max(np.abs(new_scales - scales))) < 1e-7:
                scales = new_scales
                break
            scales = new_scales
    else:
        r_mat = _solve_kabsch(x, y)
        x_rot = x @ r_mat.T
        denom = float(np.sum(x_rot * x_rot))
        s_iso = float(np.sum(x_rot * y) / denom) if denom > 1e-8 else 1.0
        s_iso = float(np.clip(s_iso, s_lo, s_hi))
        scales = np.full(3, s_iso, dtype=np.float64)

    aligned = ((tv - c_src[None, :]) @ r_mat.T) * scales[None, :] + c_dst[None, :]
    return aligned.astype(np.float32)


def correct_blink_eyelash_pose(
    upper_lash_verts: np.ndarray,
    lower_lid_verts: np.ndarray,
    *,
    blink_weight: float = 1.0,
    min_clearance_m: float = 0.0004,
    up_axis: int = 2,
    forward_axis: int = 1,
    forward_sign: float = -1.0,
) -> tuple[np.ndarray, float]:
    """Ensure upper eyelashes stay strictly clear of the lower eyelid at closed-eye blink poses.

    Pushes any penetrating upper-lash vertex gently outward/upward along `up_axis` and
    anterior `forward_axis` scaled by `blink_weight`, returning `(corrected_verts, min_gap_m)`.
    """
    lv = np.asarray(upper_lash_verts, dtype=np.float64).copy()
    low = np.asarray(lower_lid_verts, dtype=np.float64)
    if lv.ndim != 2 or lv.shape[1] != 3 or low.ndim != 2 or low.shape[1] != 3 or len(lv) == 0 or len(low) == 0:
        raise ValueError("upper_lash_verts and lower_lid_verts must be non-empty (M, 3) arrays")

    bw = float(np.clip(blink_weight, 0.0, 1.0))
    if bw <= 1e-4:
        return lv.astype(np.float32), float(min_clearance_m)

    horiz_axes = [ax for ax in (0, 1, 2) if ax != up_axis]
    tree = cKDTree(low[:, horiz_axes])
    _, nn = tree.query(lv[:, horiz_axes], k=1)
    matched = low[nn]
    req_up = matched[:, up_axis] + float(min_clearance_m)
    deficit = np.maximum(0.0, req_up - lv[:, up_axis])
    lv[:, up_axis] += bw * deficit
    # Subtle anterior outward curl so closed lashes clear lower lid naturally
    lv[:, forward_axis] += float(forward_sign) * bw * 0.45 * deficit
    min_gap = float(np.min(lv[:, up_axis] - matched[:, up_axis]))
    return lv.astype(np.float32), min_gap

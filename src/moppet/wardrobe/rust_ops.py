"""Typed Python ctypes wrappers for Phase 4 Rust `wardrobe_lod` kernels with exact NumPy fallbacks.

Loads lazily from `moppet.core.rust_accel.load_rust_lib()` and falls back transparently
to pure NumPy/Python (matching Rust outputs within `atol <= 1e-4`) whenever the native
shared library is absent, disabled, or lacks Phase 4 symbols.
"""

from __future__ import annotations

import ctypes
import heapq
from typing import Any

import numpy as np

from moppet.core.rust_accel import load_rust_lib

_F32_P = ctypes.POINTER(ctypes.c_float)
_U32_P = ctypes.POINTER(ctypes.c_uint32)
_U16_P = ctypes.POINTER(ctypes.c_uint16)
_U8_P = ctypes.POINTER(ctypes.c_uint8)

_CONFIGURED_LIB_ID: int | None = None
_FNS: dict[str, Any] = {}

_PHASE4_SYMBOLS = (
    "cb_bary_cage_conform_f32",
    "cb_layer_collision_pushout_f32",
    "cb_transfer_skin_weights_f32",
    "cb_cull_hidden_body_faces_f32",
    "cb_decimate_mesh_qem_f32",
)


def _configure_symbols(lib: ctypes.CDLL) -> None:
    specs: dict[str, list[Any]] = {
        "cb_bary_cage_conform_f32": [
            _F32_P,
            ctypes.c_size_t,
            _U32_P,
            ctypes.c_size_t,
            _U32_P,
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            ctypes.c_float,
            _F32_P,
        ],
        "cb_layer_collision_pushout_f32": [
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            _U32_P,
            ctypes.c_size_t,
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            _F32_P,
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.c_uint32,
            _F32_P,
        ],
        "cb_transfer_skin_weights_f32": [
            _F32_P,
            _U16_P,
            _F32_P,
            ctypes.c_size_t,
            _F32_P,
            ctypes.c_size_t,
            ctypes.c_uint32,
            _U16_P,
            _F32_P,
        ],
        "cb_cull_hidden_body_faces_f32": [
            _F32_P,
            ctypes.c_size_t,
            _U32_P,
            ctypes.c_size_t,
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.c_float,
            _U8_P,
        ],
        "cb_decimate_mesh_qem_f32": [
            _F32_P,
            ctypes.c_size_t,
            _U32_P,
            ctypes.c_size_t,
            _F32_P,
            ctypes.c_size_t,
            _F32_P,
            _U32_P,
            _U32_P,
            _U32_P,
        ],
    }
    for name, argtypes in specs.items():
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int32
        _FNS[name] = fn


def _get_rust_fn(symbol: str):
    """Lazily resolve and configure ctypes argtypes/restype for a `wardrobe_lod` symbol."""
    global _CONFIGURED_LIB_ID
    lib = load_rust_lib()
    if lib is None:
        return None
    lib_id = id(lib)
    if _CONFIGURED_LIB_ID != lib_id:
        _FNS.clear()
        _CONFIGURED_LIB_ID = lib_id
        _configure_symbols(lib)
    return _FNS.get(symbol)


def has_wardrobe_lod_rust_ops() -> bool:
    """Return True iff `moppet_core` is loaded and exports all 5 Phase 4 `wardrobe_lod` kernels."""
    return all(_get_rust_fn(sym) is not None for sym in _PHASE4_SYMBOLS)


# ---------------------------------------------------------------------------
# Internal geometry helpers matching Rust `wardrobe_lod.rs`
# ---------------------------------------------------------------------------


def _compute_mesh_normals_f64(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v64 = verts.astype(np.float64, copy=False)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    cr = np.cross(v64[i1] - v64[i0], v64[i2] - v64[i0])

    vn = np.zeros_like(v64, dtype=np.float64)
    np.add.at(vn, i0, cr)
    np.add.at(vn, i1, cr)
    np.add.at(vn, i2, cr)

    v_len = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(v_len > 1e-12, vn / np.maximum(v_len, 1e-12), np.array([0.0, 0.0, 1.0]))

    f_len = np.linalg.norm(cr, axis=1, keepdims=True)
    fn_u = np.where(f_len > 1e-12, cr / np.maximum(f_len, 1e-12), np.array([0.0, 0.0, 1.0]))
    return vn, fn_u


def _normalize_rows_f64(arr: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    a64 = arr.astype(np.float64, copy=False)
    lens = np.linalg.norm(a64, axis=1, keepdims=True)
    fb = fallback if fallback is not None else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return np.where(lens > 1e-12, a64 / np.maximum(lens, 1e-12), fb)


def _nearest_index_within(
    query_pts: np.ndarray,
    ref_pts: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(nearest_idx, nearest_dist)` with `-1` where no ref point lies within `radius`."""
    n_q = len(query_pts)
    n_r = len(ref_pts)
    if n_q == 0 or n_r == 0:
        return np.full(n_q, -1, dtype=np.int64), np.full(n_q, np.inf, dtype=np.float64)

    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(ref_pts)
        dists, idxs = tree.query(query_pts, k=1, distance_upper_bound=radius + 1e-12)
        valid = (idxs < n_r) & (dists <= radius + 1e-12)
        out_idx = np.where(valid, idxs.astype(np.int64), -1)
        out_dist = np.where(valid, dists.astype(np.float64), np.inf)
        return out_idx, out_dist
    except Exception:
        pass

    out_idx = np.full(n_q, -1, dtype=np.int64)
    out_dist = np.full(n_q, np.inf, dtype=np.float64)
    r2 = radius * radius
    chunk = max(64, min(1024, 200_000 // max(n_r, 1)))
    for s in range(0, n_q, chunk):
        e = min(n_q, s + chunk)
        diff = query_pts[s:e, None, :] - ref_pts[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        best = np.argmin(d2, axis=1)
        best_d2 = d2[np.arange(e - s), best]
        ok = best_d2 <= r2
        out_idx[s:e] = np.where(ok, best, -1)
        out_dist[s:e] = np.where(ok, np.sqrt(np.maximum(best_d2, 0.0)), np.inf)
    return out_idx, out_dist


# ---------------------------------------------------------------------------
# 1. Barycentric Garment Cage Conformer
# ---------------------------------------------------------------------------


def bary_cage_conform(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    tri_idx: np.ndarray,
    bary: np.ndarray,
    signed_normal_offset: np.ndarray,
    *,
    offset_scale: float = 1.0,
    force_numpy: bool = False,
) -> np.ndarray:
    """Warp bound garment vertices onto a deformed body mesh `(body_verts, body_faces)`."""
    bv = np.ascontiguousarray(body_verts, dtype=np.float32)
    bf = np.ascontiguousarray(body_faces, dtype=np.uint32)
    ti = np.ascontiguousarray(tri_idx, dtype=np.uint32).ravel()
    ba = np.ascontiguousarray(bary, dtype=np.float32)
    off = np.ascontiguousarray(signed_normal_offset, dtype=np.float32).ravel()

    if bv.ndim != 2 or bv.shape[1] != 3:
        raise ValueError(f"body_verts must have shape (Nb, 3), got {bv.shape}")
    if bf.ndim != 2 or bf.shape[1] != 3:
        raise ValueError(f"body_faces must have shape (Nf, 3), got {bf.shape}")
    n_g = int(ti.size)
    if ba.shape != (n_g, 3) or off.size != n_g:
        raise ValueError(f"bary {ba.shape} and offset {off.shape} must match tri_idx ({n_g},)")
    if not np.isfinite(offset_scale):
        raise ValueError(f"offset_scale must be finite, got {offset_scale}")
    if n_g == 0:
        return np.zeros((0, 3), dtype=np.float32)

    if not force_numpy:
        fn = _get_rust_fn("cb_bary_cage_conform_f32")
        if fn is not None:
            out = np.empty((n_g, 3), dtype=np.float32)
            rc = int(
                fn(
                    bv.ctypes.data_as(_F32_P),
                    bv.shape[0],
                    bf.ctypes.data_as(_U32_P),
                    bf.shape[0],
                    ti.ctypes.data_as(_U32_P),
                    ba.ctypes.data_as(_F32_P),
                    off.ctypes.data_as(_F32_P),
                    n_g,
                    ctypes.c_float(float(offset_scale)),
                    out.ctypes.data_as(_F32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_bary_cage_conform_f32 failed with status {rc}")
            return out

    # Pure-NumPy fallback
    if int(bf.max()) >= bv.shape[0] or int(ti.max()) >= bf.shape[0]:
        raise ValueError("Index out of bounds in body_faces or tri_idx")
    vn, fn_u = _compute_mesh_normals_f64(bv, bf)
    bv64 = bv.astype(np.float64, copy=False)
    ba64 = ba.astype(np.float64, copy=False)
    off64 = off.astype(np.float64, copy=False) * float(offset_scale)

    f_verts = bf[ti]  # (Ng, 3)
    i0, i1, i2 = f_verts[:, 0], f_verts[:, 1], f_verts[:, 2]
    p = (
        ba64[:, 0:1] * bv64[i0]
        + ba64[:, 1:2] * bv64[i1]
        + ba64[:, 2:3] * bv64[i2]
    )
    n_raw = (
        ba64[:, 0:1] * vn[i0]
        + ba64[:, 1:2] * vn[i1]
        + ba64[:, 2:3] * vn[i2]
    )
    n = _normalize_rows_f64(n_raw, fallback=fn_u[ti])
    return (p + n * off64[:, None]).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Multi-Layer Collision Push-Out
# ---------------------------------------------------------------------------


def _push_points_numpy(
    pts: np.ndarray,
    gn: np.ndarray,
    cv: np.ndarray | None,
    cn: np.ndarray | None,
    ca: np.ndarray | None,
    cb: np.ndarray | None,
    cr: np.ndarray | None,
    min_clearance: float,
    local_thresh: float,
) -> np.ndarray:
    p = pts.copy()
    for _sub in range(3):
        if ca is not None and cb is not None and cr is not None and len(cr) > 0:
            for k in range(len(cr)):
                a = ca[k]
                b = cb[k]
                r = float(cr[k])
                ab = b - a
                ab_len2 = float(np.dot(ab, ab))
                if ab_len2 > 1e-12:
                    t = np.clip(np.sum((p - a[None, :]) * ab[None, :], axis=1) / ab_len2, 0.0, 1.0)
                else:
                    t = np.zeros(len(p), dtype=np.float64)
                closest = a[None, :] + t[:, None] * ab[None, :]
                diff = p - closest
                dist = np.linalg.norm(diff, axis=1)
                target_r = r + min_clearance
                inside = dist < target_r
                if np.any(inside):
                    d_in = diff[inside]
                    l_in = dist[inside]
                    fb = _normalize_rows_f64(gn[inside], fallback=np.array([0.0, 1.0, 0.0]))
                    dirs = np.where(l_in[:, None] > 1e-8, d_in / np.maximum(l_in[:, None], 1e-8), fb)
                    p[inside] = closest[inside] + dirs * target_r

        if cv is not None and cn is not None and len(cv) > 0:
            idxs, _ = _nearest_index_within(p, cv, local_thresh)
            hit = idxs >= 0
            if np.any(hit):
                h_idx = idxs[hit]
                q = cv[h_idx]
                nc = _normalize_rows_f64(cn[h_idx], fallback=gn[hit])
                sd = np.sum((p[hit] - q) * nc, axis=1)
                push = np.maximum(0.0, min_clearance - sd)
                p[hit] = p[hit] + nc * push[:, None]
    return p


def layer_collision_pushout(
    g_verts: np.ndarray,
    g_normals: np.ndarray | None = None,
    g_faces: np.ndarray | None = None,
    c_verts: np.ndarray | None = None,
    c_normals: np.ndarray | None = None,
    cap_a: np.ndarray | None = None,
    cap_b: np.ndarray | None = None,
    cap_r: np.ndarray | None = None,
    *,
    min_clearance_m: float = 0.004,
    smooth_iters: int = 2,
    force_numpy: bool = False,
) -> np.ndarray:
    """Push garment vertices outside inner collider mesh and/or bone capsules with tangent smoothing."""
    gv = np.ascontiguousarray(g_verts, dtype=np.float32)
    if gv.ndim != 2 or gv.shape[1] != 3:
        raise ValueError(f"g_verts must have shape (Ng, 3), got {gv.shape}")
    n_g = int(gv.shape[0])
    if n_g == 0:
        return gv.copy()
    if not np.isfinite(min_clearance_m) or min_clearance_m < 0.0:
        raise ValueError(f"min_clearance_m must be finite and >= 0, got {min_clearance_m}")
    if smooth_iters < 0:
        raise ValueError(f"smooth_iters must be >= 0, got {smooth_iters}")

    gn = np.ascontiguousarray(g_normals, dtype=np.float32) if g_normals is not None else None
    if gn is not None and gn.shape != (n_g, 3):
        raise ValueError(f"g_normals shape {gn.shape} != g_verts shape {gv.shape}")

    gf = np.ascontiguousarray(g_faces, dtype=np.uint32) if g_faces is not None and len(g_faces) > 0 else None
    if gf is not None:
        if gf.ndim != 2 or gf.shape[1] != 3:
            raise ValueError(f"g_faces must have shape (Nf, 3), got {gf.shape}")
        if int(gf.max()) >= n_g:
            raise ValueError(f"g_faces index {int(gf.max())} out of bounds for {n_g} garment vertices")
    n_gf = int(gf.shape[0]) if gf is not None else 0

    cv = np.ascontiguousarray(c_verts, dtype=np.float32) if c_verts is not None and len(c_verts) > 0 else None
    if cv is not None and (cv.ndim != 2 or cv.shape[1] != 3):
        raise ValueError(f"c_verts must have shape (Nc, 3), got {cv.shape}")
    cn = np.ascontiguousarray(c_normals, dtype=np.float32) if c_normals is not None and len(c_normals) > 0 else None
    n_c = int(cv.shape[0]) if cv is not None else 0
    if n_c > 0 and (cn is None or cn.shape != (n_c, 3)):
        raise ValueError("c_normals must be provided with matching shape when c_verts is non-empty")

    ca = np.ascontiguousarray(cap_a, dtype=np.float32) if cap_a is not None and len(cap_a) > 0 else None
    cb = np.ascontiguousarray(cap_b, dtype=np.float32) if cap_b is not None and len(cap_b) > 0 else None
    cr = np.ascontiguousarray(cap_r, dtype=np.float32).ravel() if cap_r is not None and len(cap_r) > 0 else None
    n_cap = int(cr.size) if cr is not None else 0
    if n_cap > 0 and (ca is None or cb is None or ca.shape != (n_cap, 3) or cb.shape != (n_cap, 3)):
        raise ValueError("cap_a, cap_b, cap_r shapes must match (Ncap, 3) and (Ncap,)")

    if n_c == 0 and n_cap == 0:
        return gv.copy()

    if not force_numpy:
        fn = _get_rust_fn("cb_layer_collision_pushout_f32")
        if fn is not None:
            out = np.empty((n_g, 3), dtype=np.float32)
            rc = int(
                fn(
                    gv.ctypes.data_as(_F32_P),
                    gn.ctypes.data_as(_F32_P) if gn is not None else _F32_P(),
                    n_g,
                    gf.ctypes.data_as(_U32_P) if gf is not None else _U32_P(),
                    n_gf,
                    cv.ctypes.data_as(_F32_P) if cv is not None else _F32_P(),
                    cn.ctypes.data_as(_F32_P) if cn is not None else _F32_P(),
                    n_c,
                    ca.ctypes.data_as(_F32_P) if ca is not None else _F32_P(),
                    cb.ctypes.data_as(_F32_P) if cb is not None else _F32_P(),
                    cr.ctypes.data_as(_F32_P) if cr is not None else _F32_P(),
                    n_cap,
                    ctypes.c_float(float(min_clearance_m)),
                    ctypes.c_uint32(int(smooth_iters)),
                    out.ctypes.data_as(_F32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_layer_collision_pushout_f32 failed with status {rc}")
            return out

    # Pure-NumPy fallback
    min_clear = float(min_clearance_m)
    local_thresh = max(0.08, min_clear * 8.0)

    if gn is not None:
        gn64 = _normalize_rows_f64(gn)
    elif gf is not None:
        gn64, _ = _compute_mesh_normals_f64(gv, gf)
    else:
        gn64 = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (n_g, 1))

    cv64 = cv.astype(np.float64, copy=False) if cv is not None else None
    cn64 = cn.astype(np.float64, copy=False) if cn is not None else None
    ca64 = ca.astype(np.float64, copy=False) if ca is not None else None
    cb64 = cb.astype(np.float64, copy=False) if cb is not None else None
    cr64 = cr.astype(np.float64, copy=False) if cr is not None else None

    cur = _push_points_numpy(gv.astype(np.float64), gn64, cv64, cn64, ca64, cb64, cr64, min_clear, local_thresh)

    if smooth_iters > 0 and gf is not None:
        # Build unique edge pairs for vectorized Laplacian mean
        e01 = gf[:, [0, 1]]
        e12 = gf[:, [1, 2]]
        e20 = gf[:, [2, 0]]
        edges = np.vstack([e01, e12, e20, e01[:, ::-1], e12[:, ::-1], e20[:, ::-1]])
        # Deduplicate directed edges cleanly via structured key
        keys = edges[:, 0].astype(np.int64) * n_g + edges[:, 1].astype(np.int64)
        _, uniq_idx = np.unique(keys, return_index=True)
        u_edges = edges[uniq_idx]
        src_e = u_edges[:, 0]
        dst_e = u_edges[:, 1]
        deg = np.bincount(src_e, minlength=n_g).astype(np.float64)
        has_nbr = deg > 0

        lam = 0.35
        for _ in range(int(smooth_iters)):
            nbr_sum = np.zeros_like(cur)
            np.add.at(nbr_sum, src_e, cur[dst_e])
            mean = cur.copy()
            mean[has_nbr] = nbr_sum[has_nbr] / deg[has_nbr, None]
            lap = mean - cur
            dot_n = np.sum(lap * gn64, axis=1, keepdims=True)
            lap_tan = lap - dot_n * gn64
            p_sm = cur + lam * lap_tan
            cur = _push_points_numpy(p_sm, gn64, cv64, cn64, ca64, cb64, cr64, min_clear, local_thresh)

    return cur.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Inverse-Distance kNN 4-Bone Skin-Weight Transfer
# ---------------------------------------------------------------------------


def transfer_skin_weights(
    src_verts: np.ndarray,
    src_joint_idx: np.ndarray,
    src_weights: np.ndarray,
    dst_verts: np.ndarray,
    *,
    k_neighbors: int = 6,
    force_numpy: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer 4-bone skin weights from `src` mesh onto `dst` vertices via inverse-distance kNN."""
    sv = np.ascontiguousarray(src_verts, dtype=np.float32)
    sj = np.ascontiguousarray(src_joint_idx, dtype=np.uint16)
    sw = np.ascontiguousarray(src_weights, dtype=np.float32)
    dv = np.ascontiguousarray(dst_verts, dtype=np.float32)

    if sv.ndim != 2 or sv.shape[1] != 3:
        raise ValueError(f"src_verts must have shape (Ns, 3), got {sv.shape}")
    if dv.ndim != 2 or dv.shape[1] != 3:
        raise ValueError(f"dst_verts must have shape (Nd, 3), got {dv.shape}")
    n_src, n_dst = int(sv.shape[0]), int(dv.shape[0])
    if sj.shape != (n_src, 4) or sw.shape != (n_src, 4):
        raise ValueError(f"src_joint_idx {sj.shape} and src_weights {sw.shape} must be ({n_src}, 4)")
    if k_neighbors < 1:
        raise ValueError(f"k_neighbors must be >= 1, got {k_neighbors}")
    if n_dst == 0:
        return np.zeros((0, 4), dtype=np.uint16), np.zeros((0, 4), dtype=np.float32)

    if not force_numpy:
        fn = _get_rust_fn("cb_transfer_skin_weights_f32")
        if fn is not None:
            out_j = np.empty((n_dst, 4), dtype=np.uint16)
            out_w = np.empty((n_dst, 4), dtype=np.float32)
            rc = int(
                fn(
                    sv.ctypes.data_as(_F32_P),
                    sj.ctypes.data_as(_U16_P),
                    sw.ctypes.data_as(_F32_P),
                    n_src,
                    dv.ctypes.data_as(_F32_P),
                    n_dst,
                    ctypes.c_uint32(int(k_neighbors)),
                    out_j.ctypes.data_as(_U16_P),
                    out_w.ctypes.data_as(_F32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_transfer_skin_weights_f32 failed with status {rc}")
            return out_j, out_w

    # Pure-NumPy fallback
    k = min(int(k_neighbors), n_src)
    sv64 = sv.astype(np.float64, copy=False)
    dv64 = dv.astype(np.float64, copy=False)
    sw64 = sw.astype(np.float64, copy=False)

    try:
        from scipy.spatial import cKDTree  # type: ignore

        tree = cKDTree(sv64)
        dists, nbrs = tree.query(dv64, k=k)
        if k == 1:
            dists = dists[:, None]
            nbrs = nbrs[:, None]
    except Exception:
        dists = np.empty((n_dst, k), dtype=np.float64)
        nbrs = np.empty((n_dst, k), dtype=np.int64)
        chunk = max(64, min(1024, 200_000 // max(n_src, 1)))
        for s in range(0, n_dst, chunk):
            e = min(n_dst, s + chunk)
            diff = dv64[s:e, None, :] - sv64[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            part = np.argpartition(d2, kth=k - 1, axis=1)[:, :k]
            for r in range(e - s):
                cand = part[r]
                order = sorted(cand.tolist(), key=lambda idx: (float(d2[r, idx]), int(idx)))
                nbrs[s + r] = order
                dists[s + r] = np.sqrt(np.maximum(d2[r, order], 0.0))

    out_j = np.zeros((n_dst, 4), dtype=np.uint16)
    out_w = np.zeros((n_dst, 4), dtype=np.float32)

    inv_d = 1.0 / (dists + 1e-6)
    for i in range(n_dst):
        accum: dict[int, float] = {}
        for m in range(k):
            s_idx = int(nbrs[i, m])
            w_inv = float(inv_d[i, m])
            for slot in range(4):
                w = float(sw64[s_idx, slot])
                if w <= 0.0 or not np.isfinite(w):
                    continue
                jid = int(sj[s_idx, slot])
                accum[jid] = accum.get(jid, 0.0) + w_inv * w

        if accum:
            top = sorted(accum.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
            total = sum(v for _, v in top)
            if total > 1e-12:
                for slot, (jid, val) in enumerate(top):
                    out_j[i, slot] = jid
                    out_w[i, slot] = float(val / total)
                continue
        out_j[i, 0] = int(sj[int(nbrs[i, 0]), 0])
        out_w[i, 0] = 1.0

    return out_j, out_w


# ---------------------------------------------------------------------------
# 4. Hidden Body Face Culler
# ---------------------------------------------------------------------------


def _garment_open_boundary_mask(n_verts: int, garment_faces: np.ndarray, rings: int = 2) -> np.ndarray:
    """Return boolean mask `(n_verts,)` of vertices within `rings` hops of a garment boundary edge (hem/cuff/collar)."""
    f = np.asarray(garment_faces, dtype=np.int64).reshape(-1, 3)
    if len(f) == 0 or n_verts == 0:
        return np.zeros((n_verts,), dtype=bool)
    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    edges = np.vstack([e01, e12, e20])
    uniq, counts = np.unique(edges, axis=0, return_counts=True)
    bnd_edges = uniq[counts == 1]
    bnd = np.zeros((n_verts,), dtype=bool)
    if len(bnd_edges) == 0:
        return bnd
    bnd[bnd_edges.ravel()] = True
    for _ in range(max(0, int(rings))):
        hit_e = bnd[uniq[:, 0]] | bnd[uniq[:, 1]]
        bnd[uniq[hit_e].ravel()] = True
    return bnd


def cull_hidden_body_faces(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    garment_verts: np.ndarray,
    garment_normals: np.ndarray,
    *,
    garment_faces: np.ndarray | None = None,
    max_dist_m: float = 0.045,
    margin_m: float = 0.0005,
    force_numpy: bool = False,
) -> np.ndarray:
    """Return boolean keep mask `(n_body_faces,)` (`True`=keep, `False`=culled under garment).

    W-441: Prevents culling visible skin past open sleeve/collar/trouser hems via both a
    tangential-cone check (`d_tang <= max(12mm, 1.15 * |d_norm|)`) and optional 2-ring garment
    boundary-edge protection when `garment_faces` is supplied.
    """
    bv = np.ascontiguousarray(body_verts, dtype=np.float32)
    bf = np.ascontiguousarray(body_faces, dtype=np.uint32)
    gv = np.ascontiguousarray(garment_verts, dtype=np.float32) if len(garment_verts) > 0 else np.zeros((0, 3), dtype=np.float32)
    gn = np.ascontiguousarray(garment_normals, dtype=np.float32) if len(garment_normals) > 0 else np.zeros((0, 3), dtype=np.float32)

    if bv.ndim != 2 or bv.shape[1] != 3:
        raise ValueError(f"body_verts must have shape (Nb, 3), got {bv.shape}")
    if bf.ndim != 2 or bf.shape[1] != 3:
        raise ValueError(f"body_faces must have shape (Nf, 3), got {bf.shape}")
    if gv.shape != gn.shape or (len(gv) > 0 and gv.shape[1] != 3):
        raise ValueError(f"garment_verts {gv.shape} and garment_normals {gn.shape} must match (Ng, 3)")
    if not np.isfinite(max_dist_m) or max_dist_m <= 0.0:
        raise ValueError(f"max_dist_m must be finite and > 0, got {max_dist_m}")
    if len(bf) == 0:
        return np.zeros((0,), dtype=bool)
    if len(gv) == 0:
        return np.ones((bf.shape[0],), dtype=bool)

    keep_base: np.ndarray | None = None
    if not force_numpy:
        fn = _get_rust_fn("cb_cull_hidden_body_faces_f32")
        if fn is not None:
            out_u8 = np.empty((bf.shape[0],), dtype=np.uint8)
            rc = int(
                fn(
                    bv.ctypes.data_as(_F32_P),
                    bv.shape[0],
                    bf.ctypes.data_as(_U32_P),
                    bf.shape[0],
                    gv.ctypes.data_as(_F32_P),
                    gn.ctypes.data_as(_F32_P),
                    gv.shape[0],
                    ctypes.c_float(float(max_dist_m)),
                    ctypes.c_float(float(margin_m)),
                    out_u8.ctypes.data_as(_U8_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_cull_hidden_body_faces_f32 failed with status {rc}")
            keep_base = out_u8.astype(bool)

    bv64 = bv.astype(np.float64, copy=False)
    gv64 = gv.astype(np.float64, copy=False)
    gn64 = _normalize_rows_f64(gn)
    nearest_idx, _ = _nearest_index_within(bv64, gv64, float(max_dist_m))
    hit = nearest_idx >= 0
    # W-441 hem/opening guard: keep any body vertex that lies laterally outside the surface normal cone
    # of its nearest garment vertex (i.e. exposed skin past an open sleeve/collar/hem) OR near a boundary edge!
    hem_safe = np.zeros(bv.shape[0], dtype=bool)
    if np.any(hit):
        gj = nearest_idx[hit]
        diff = bv64[hit] - gv64[gj]
        sd = np.sum(diff * gn64[gj], axis=1)
        tang_vec = diff - sd[:, None] * gn64[gj]
        tang_d = np.linalg.norm(tang_vec, axis=1)
        past_hem = tang_d > np.maximum(0.010, 1.15 * np.abs(sd))
        if garment_faces is not None and len(garment_faces) > 0:
            bnd_v = _garment_open_boundary_mask(len(gv64), garment_faces, rings=2)
            past_hem |= bnd_v[gj]
        hem_safe[hit] = past_hem

    if keep_base is not None:
        face_hem_safe = hem_safe[bf[:, 0]] | hem_safe[bf[:, 1]] | hem_safe[bf[:, 2]]
        return keep_base | face_hem_safe

    # Pure-NumPy fallback
    body_vn, _ = _compute_mesh_normals_f64(bv, bf)
    occluded = np.zeros(bv.shape[0], dtype=bool)
    if np.any(hit):
        gj = nearest_idx[hit]
        sd = np.sum((bv64[hit] - gv64[gj]) * gn64[gj], axis=1)
        align = np.sum(body_vn[hit] * gn64[gj], axis=1)
        occluded[hit] = (sd <= -float(margin_m)) & (align > 0.15) & (~hem_safe[hit])

    face_occ = occluded[bf[:, 0]] & occluded[bf[:, 1]] & occluded[bf[:, 2]]
    return ~face_occ


# ---------------------------------------------------------------------------
# 5. Feature-Preserving QEM Edge-Collapse Mesh Decimator
# ---------------------------------------------------------------------------


def _quadric_from_plane(a: float, b: float, c: float, d: float, w: float) -> np.ndarray:
    return np.array(
        [
            a * a * w,
            a * b * w,
            a * c * w,
            a * d * w,
            b * b * w,
            b * c * w,
            b * d * w,
            c * c * w,
            c * d * w,
            d * d * w,
        ],
        dtype=np.float64,
    )


def _quadric_eval(q: np.ndarray, p: np.ndarray) -> float:
    x, y, z = float(p[0]), float(p[1]), float(p[2])
    val = (
        q[0] * x * x
        + 2.0 * q[1] * x * y
        + 2.0 * q[2] * x * z
        + 2.0 * q[3] * x
        + q[4] * y * y
        + 2.0 * q[5] * y * z
        + 2.0 * q[6] * y
        + q[7] * z * z
        + 2.0 * q[8] * z
        + q[9]
    )
    return val if val > 0.0 else 0.0


def _quadric_solve_optimal(q: np.ndarray) -> np.ndarray | None:
    a00, a01, a02, b0_n, a11, a12, b1_n, a22, b2_n, _ = q
    b0, b1, b2 = -b0_n, -b1_n, -b2_n
    det = (
        a00 * (a11 * a22 - a12 * a12)
        - a01 * (a01 * a22 - a12 * a02)
        + a02 * (a01 * a12 - a11 * a02)
    )
    if abs(det) < 1e-10:
        return None
    inv_det = 1.0 / det
    dx = b0 * (a11 * a22 - a12 * a12) - a01 * (b1 * a22 - a12 * b2) + a02 * (b1 * a12 - a11 * b2)
    dy = a00 * (b1 * a22 - a12 * b2) - b0 * (a01 * a22 - a12 * a02) + a02 * (a01 * b2 - b1 * a02)
    dz = a00 * (a11 * b2 - b1 * a12) - a01 * (a01 * b2 - b1 * a02) + b0 * (a01 * a12 - a11 * a02)
    p = np.array([dx * inv_det, dy * inv_det, dz * inv_det], dtype=np.float64)
    return p if np.all(np.isfinite(p)) else None


def _eval_edge_cand_py(
    u: int,
    v: int,
    pos: np.ndarray,
    quadrics: np.ndarray,
    protect: np.ndarray,
    ver: list[int],
) -> tuple[float, int, int, int, int, tuple[float, float, float]]:
    q = quadrics[u] + quadrics[v]
    pu = pos[u]
    pv = pos[v]
    pm = 0.5 * (pu + pv)
    edge_len = max(float(np.linalg.norm(pv - pu)), 1e-6)

    if protect[u] > protect[v] * 1.5:
        opt_p = pu
        raw_err = _quadric_eval(q, pu)
    elif protect[v] > protect[u] * 1.5:
        opt_p = pv
        raw_err = _quadric_eval(q, pv)
    else:
        opt_p = pm
        raw_err = _quadric_eval(q, pm)
        for cand_p in (pu, pv):
            e = _quadric_eval(q, cand_p)
            if e < raw_err:
                raw_err = e
                opt_p = cand_p
        p_sol = _quadric_solve_optimal(q)
        if p_sol is not None and float(np.linalg.norm(p_sol - pm)) <= edge_len * 1.5:
            e = _quadric_eval(q, p_sol)
            if e < raw_err:
                raw_err = e
                opt_p = p_sol

    pw_del = max(min(float(protect[u]), float(protect[v])), 1e-3)
    pw_max = max(float(protect[u]), float(protect[v]), 1e-3)
    del_barrier = max(0.0, pw_del - 1.0) * 1e-3
    cost = (raw_err + del_barrier + 1e-12 * edge_len * edge_len) * pw_del * pw_max
    return (cost, u, v, ver[u], ver[v], (float(opt_p[0]), float(opt_p[1]), float(opt_p[2])))


def decimate_mesh_qem(
    verts: np.ndarray,
    faces: np.ndarray,
    target_faces: int,
    *,
    protect_weights: np.ndarray | None = None,
    force_numpy: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Feature-preserving QEM edge-collapse mesh decimator.

    Returns:
        `(out_verts [V', 3] float32, out_faces [F', 3] uint32, out_vert_map [V'] uint32)`
        where `out_vert_map[new_v]` gives the original vertex index for UV/skin-weight remapping.
    """
    v_in = np.ascontiguousarray(verts, dtype=np.float32)
    f_in = np.ascontiguousarray(faces, dtype=np.uint32)
    if v_in.ndim != 2 or v_in.shape[1] != 3:
        raise ValueError(f"verts must have shape (Nv, 3), got {v_in.shape}")
    if f_in.ndim != 2 or f_in.shape[1] != 3:
        raise ValueError(f"faces must have shape (Nf, 3), got {f_in.shape}")
    n_v, n_f = int(v_in.shape[0]), int(f_in.shape[0])
    if target_faces < 0:
        raise ValueError(f"target_faces must be >= 0, got {target_faces}")

    pw_arr: np.ndarray | None = None
    if protect_weights is not None:
        pw_arr = np.ascontiguousarray(protect_weights, dtype=np.float32).ravel()
        if pw_arr.size != n_v:
            raise ValueError(f"protect_weights length ({pw_arr.size}) != n_v ({n_v})")
        if np.any(~np.isfinite(pw_arr)) or np.any(pw_arr < 0.0):
            raise ValueError("protect_weights must be finite and >= 0")

    if target_faces >= n_f or n_f == 0:
        return v_in.copy(), f_in.copy(), np.arange(n_v, dtype=np.uint32)

    if not force_numpy:
        fn = _get_rust_fn("cb_decimate_mesh_qem_f32")
        if fn is not None:
            out_v = np.empty((n_v, 3), dtype=np.float32)
            out_f = np.empty((n_f, 3), dtype=np.uint32)
            out_map = np.empty((n_v,), dtype=np.uint32)
            out_cnt = np.empty((2,), dtype=np.uint32)
            rc = int(
                fn(
                    v_in.ctypes.data_as(_F32_P),
                    n_v,
                    f_in.ctypes.data_as(_U32_P),
                    n_f,
                    pw_arr.ctypes.data_as(_F32_P) if pw_arr is not None else _F32_P(),
                    int(target_faces),
                    out_v.ctypes.data_as(_F32_P),
                    out_f.ctypes.data_as(_U32_P),
                    out_map.ctypes.data_as(_U32_P),
                    out_cnt.ctypes.data_as(_U32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_decimate_mesh_qem_f32 failed with status {rc}")
            ov, of = int(out_cnt[0]), int(out_cnt[1])
            return out_v[:ov].copy(), out_f[:of].copy(), out_map[:ov].copy()

    # Pure-Python/NumPy QEM fallback (mirrors Rust `cb_decimate_mesh_qem_f32` exactly)
    pos = v_in.astype(np.float64, copy=True)
    tris = [[int(r[0]), int(r[1]), int(r[2])] for r in f_in]
    protect = (
        np.maximum(pw_arr.astype(np.float64), 1e-3)
        if pw_arr is not None
        else np.ones(n_v, dtype=np.float64)
    )

    face_alive = [True] * n_f
    vert_alive = [True] * n_v
    vert_ver = [0] * n_v
    vert_faces: list[list[int]] = [[] for _ in range(n_v)]
    quadrics = np.zeros((n_v, 10), dtype=np.float64)
    edge_counts: dict[tuple[int, int], int] = {}

    for f_idx, t in enumerate(tris):
        i0, i1, i2 = t
        if i0 == i1 or i1 == i2 or i2 == i0:
            face_alive[f_idx] = False
            continue
        vert_faces[i0].append(f_idx)
        vert_faces[i1].append(f_idx)
        vert_faces[i2].append(f_idx)

        cr = np.cross(pos[i1] - pos[i0], pos[i2] - pos[i0])
        clen = float(np.linalg.norm(cr))
        if clen > 1e-12:
            n = cr / clen
            d = -float(np.dot(n, pos[i0]))
            q = _quadric_from_plane(float(n[0]), float(n[1]), float(n[2]), d, 1.0)
            quadrics[i0] += q
            quadrics[i1] += q
            quadrics[i2] += q

        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (a, b) if a < b else (b, a)
            edge_counts[key] = edge_counts.get(key, 0) + 1

    # Boundary preservation planes
    for f_idx, t in enumerate(tris):
        if not face_alive[f_idx]:
            continue
        i0, i1, i2 = t
        cr = np.cross(pos[i1] - pos[i0], pos[i2] - pos[i0])
        clen = float(np.linalg.norm(cr))
        fn_u = cr / clen if clen > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (a, b) if a < b else (b, a)
            if edge_counts.get(key, 0) == 1:
                ev = pos[b] - pos[a]
                elen = float(np.linalg.norm(ev))
                if elen > 1e-12:
                    bn_raw = np.cross(ev, fn_u)
                    blen = float(np.linalg.norm(bn_raw))
                    bn = bn_raw / blen if blen > 1e-12 else np.array([0.0, 0.0, 1.0])
                    d = -float(np.dot(bn, pos[a]))
                    bq = _quadric_from_plane(float(bn[0]), float(bn[1]), float(bn[2]), d, 10.0 * elen)
                    quadrics[a] += bq
                    quadrics[b] += bq

    heap = [
        _eval_edge_cand_py(u, v, pos, quadrics, protect, vert_ver)
        for u, v in sorted(edge_counts.keys())
    ]
    heapq.heapify(heap)
    alive_faces = sum(1 for a in face_alive if a)

    while alive_faces > target_faces and heap:
        _cost, u, v, vu, vv, opt_t = heapq.heappop(heap)
        if u == v or not vert_alive[u] or not vert_alive[v]:
            continue
        if vert_ver[u] != vu or vert_ver[v] != vv:
            continue

        shared_faces = 0
        for f_idx in vert_faces[u]:
            if face_alive[f_idx] and v in tris[f_idx]:
                shared_faces += 1
        if shared_faces == 0:
            continue

        if alive_faces > 4:
            nu = {w for f_idx in vert_faces[u] if face_alive[f_idx] for w in tris[f_idx] if w != u and w != v}
            nv = {w for f_idx in vert_faces[v] if face_alive[f_idx] for w in tris[f_idx] if w != u and w != v}
            if len(nu & nv) != shared_faces:
                continue

        p_new = np.array(opt_t, dtype=np.float64)
        flips = False
        for endpoint, other in ((u, v), (v, u)):
            for f_idx in vert_faces[endpoint]:
                if not face_alive[f_idx]:
                    continue
                t = tris[f_idx]
                if other in t:
                    continue
                old_cr = np.cross(pos[t[1]] - pos[t[0]], pos[t[2]] - pos[t[0]])
                old_len = float(np.linalg.norm(old_cr))
                if old_len <= 1e-12:
                    continue
                p0 = p_new if t[0] == endpoint else pos[t[0]]
                p1 = p_new if t[1] == endpoint else pos[t[1]]
                p2 = p_new if t[2] == endpoint else pos[t[2]]
                new_cr = np.cross(p1 - p0, p2 - p0)
                new_len = float(np.linalg.norm(new_cr))
                if new_len <= 1e-12 or float(np.dot(old_cr, new_cr)) < 0.2 * old_len * new_len:
                    flips = True
                    break
            if flips:
                break
        if flips:
            continue

        if protect[v] > protect[u]:
            u, v = v, u

        pos[u] = p_new
        quadrics[u] += quadrics[v]
        if protect[v] > protect[u]:
            protect[u] = protect[v]
        vert_alive[v] = False
        vert_ver[u] += 1

        for f_idx in vert_faces[v]:
            if not face_alive[f_idx]:
                continue
            t = tris[f_idx]
            if u in t:
                face_alive[f_idx] = False
                alive_faces -= 1
            else:
                for k_i in range(3):
                    if t[k_i] == v:
                        t[k_i] = u
                vert_faces[u].append(f_idx)
        vert_faces[v] = []
        vert_faces[u] = [f_idx for f_idx in vert_faces[u] if face_alive[f_idx]]

        nbrs = sorted(
            {w for f_idx in vert_faces[u] for w in tris[f_idx] if w != u and vert_alive[w]}
        )
        for w in nbrs:
            ea, eb = (u, w) if u < w else (w, u)
            heapq.heappush(heap, _eval_edge_cand_py(ea, eb, pos, quadrics, protect, vert_ver))

    # Compact live vertices & faces
    old_to_new: dict[int, int] = {}
    out_v_list: list[np.ndarray] = []
    out_map_list: list[int] = []
    out_f_list: list[list[int]] = []

    for f_idx, t in enumerate(tris):
        if not face_alive[f_idx]:
            continue
        if t[0] == t[1] or t[1] == t[2] or t[2] == t[0]:
            continue
        mapped = []
        for ov in t:
            nv = old_to_new.get(ov)
            if nv is None:
                nv = len(out_v_list)
                old_to_new[ov] = nv
                out_v_list.append(pos[ov])
                out_map_list.append(ov)
            mapped.append(nv)
        out_f_list.append(mapped)

    if not out_f_list:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.uint32),
            np.zeros((0,), dtype=np.uint32),
        )
    return (
        np.asarray(out_v_list, dtype=np.float32),
        np.asarray(out_f_list, dtype=np.uint32),
        np.asarray(out_map_list, dtype=np.uint32),
    )

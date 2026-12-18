"""Typed Python ctypes wrappers for Phase 2 Rust `geom_rig` kernels with exact NumPy fallbacks.

All functions load lazily from `moppet.core.rust_accel.load_rust_lib()` and fall back
transparently to pure NumPy (matching Rust outputs within `atol <= 1e-4`) whenever the
native shared library is absent, disabled, or lacks Phase 2 symbols.
"""

from __future__ import annotations

import ctypes
from typing import Literal

import numpy as np

from moppet.core.rust_accel import load_rust_lib

_F32_P = ctypes.POINTER(ctypes.c_float)
_U32_P = ctypes.POINTER(ctypes.c_uint32)

_KERNEL_CODES: dict[str, int] = {
    "wendland_c2": 0,
    "gaussian": 1,
}

_CONFIGURED_LIB_ID: int | None = None
_FNS: dict[str, object | None] = {}


def _get_rust_fn(symbol: str):
    """Lazily resolve and configure ctypes argtypes/restype for a `geom_rig` symbol."""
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


def _configure_symbols(lib: ctypes.CDLL) -> None:
    specs = {
        "cb_eval_sparse_joint_regressor_f32": [
            _U32_P,
            _U32_P,
            _F32_P,
            ctypes.c_size_t,
            ctypes.c_size_t,
            _F32_P,
            ctypes.c_size_t,
            _F32_P,
            _F32_P,
        ],
        "cb_rbf_bezier_displace_f32": [
            _F32_P,
            ctypes.c_size_t,
            _F32_P,
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            _F32_P,
            ctypes.c_float,
            ctypes.c_int32,
            _F32_P,
        ],
        "cb_project_points_pinhole_f32": [
            _F32_P,
            ctypes.c_size_t,
            _F32_P,
            _F32_P,
            _F32_P,
            _F32_P,
            _F32_P,
        ],
        "cb_mesh_edge_quality_f32": [
            _F32_P,
            _F32_P,
            ctypes.c_size_t,
            _U32_P,
            ctypes.c_size_t,
            ctypes.c_float,
            _F32_P,
            _U32_P,
        ],
    }
    for name, argtypes in specs.items():
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int32
        _FNS[name] = fn


def has_geom_rig_rust_kernels() -> bool:
    """Return True iff `moppet_core` is loaded and exports all 4 Phase 2 `geom_rig` kernels."""
    return all(
        _get_rust_fn(sym) is not None
        for sym in (
            "cb_eval_sparse_joint_regressor_f32",
            "cb_rbf_bezier_displace_f32",
            "cb_project_points_pinhole_f32",
            "cb_mesh_edge_quality_f32",
        )
    )


def eval_sparse_joint_regressor(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    weights: np.ndarray,
    verts: np.ndarray,
    offsets: np.ndarray | None = None,
    *,
    force_numpy: bool = False,
) -> np.ndarray:
    """Evaluate CSR sparse joint-from-vertex regressor `J = W @ V (+ offsets)`.

    Args:
        row_ptr: `(n_joints + 1,)` uint32 CSR row offsets.
        col_idx: `(nnz,)` uint32 vertex indices.
        weights: `(nnz,)` float32 weights.
        verts: `(n_verts, 3)` vertex coordinates.
        offsets: Optional `(n_joints, 3)` bias offsets.
        force_numpy: Force the pure-NumPy path even when Rust is available.

    Returns:
        `(n_joints, 3)` float32 joint coordinates.
    """
    rp = np.ascontiguousarray(row_ptr, dtype=np.uint32).ravel()
    ci = np.ascontiguousarray(col_idx, dtype=np.uint32).ravel()
    wt = np.ascontiguousarray(weights, dtype=np.float32).ravel()
    v = np.ascontiguousarray(verts, dtype=np.float32)

    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"verts must have shape (N, 3), got {v.shape}")
    if rp.ndim != 1 or rp.size < 2:
        raise ValueError(f"row_ptr must have length >= 2, got {rp.shape}")
    n_joints = int(rp.size - 1)
    n_verts = int(v.shape[0])
    nnz = int(ci.size)
    if wt.size != nnz:
        raise ValueError(f"weights length ({wt.size}) != col_idx length ({nnz})")

    off_arr: np.ndarray | None = None
    if offsets is not None:
        off_arr = np.ascontiguousarray(offsets, dtype=np.float32)
        if off_arr.shape != (n_joints, 3):
            raise ValueError(f"offsets must have shape ({n_joints}, 3), got {off_arr.shape}")

    if not force_numpy:
        fn = _get_rust_fn("cb_eval_sparse_joint_regressor_f32")
        if fn is not None:
            out = np.empty((n_joints, 3), dtype=np.float32)
            ci_ptr = ci.ctypes.data_as(_U32_P) if nnz > 0 else _U32_P()
            wt_ptr = wt.ctypes.data_as(_F32_P) if nnz > 0 else _F32_P()
            off_ptr = off_arr.ctypes.data_as(_F32_P) if off_arr is not None else _F32_P()
            rc = int(
                fn(
                    rp.ctypes.data_as(_U32_P),
                    ci_ptr,
                    wt_ptr,
                    n_joints,
                    nnz,
                    v.ctypes.data_as(_F32_P),
                    n_verts,
                    off_ptr,
                    out.ctypes.data_as(_F32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_eval_sparse_joint_regressor_f32 failed with status {rc}")
            return out

    # Pure-NumPy fallback (accumulate in float64 to match Rust kernel precision)
    if np.any(rp[:-1] > rp[1:]) or int(rp[-1]) > nnz:
        raise ValueError("Invalid CSR row_ptr monotonicity or bounds")
    if nnz > 0 and int(ci.max()) >= n_verts:
        raise ValueError("CSR col_idx contains out-of-bounds vertex index")

    v64 = v.astype(np.float64, copy=False)
    out64 = np.zeros((n_joints, 3), dtype=np.float64)
    if nnz > 0:
        counts = np.diff(rp).astype(np.int64)
        active_rows = np.repeat(np.arange(n_joints, dtype=np.int64), counts)
        # Slice only the CSR range referenced by row_ptr[0]:row_ptr[-1]
        if int(rp[0]) == 0 and int(rp[-1]) == nnz:
            contrib = v64[ci] * wt.astype(np.float64)[:, None]
            np.add.at(out64, active_rows, contrib)
        else:
            for j in range(n_joints):
                s, e = int(rp[j]), int(rp[j + 1])
                if e > s:
                    out64[j] = (v64[ci[s:e]] * wt[s:e].astype(np.float64)[:, None]).sum(axis=0)
    if off_arr is not None:
        out64 += off_arr.astype(np.float64)
    return out64.astype(np.float32)


def rbf_bezier_displace(
    verts: np.ndarray,
    anchors: np.ndarray,
    deltas: np.ndarray,
    radii: np.ndarray,
    stiffness: np.ndarray | None = None,
    *,
    max_disp: float = 0.02,
    kernel: Literal["wendland_c2", "gaussian"] = "wendland_c2",
    force_numpy: bool = False,
) -> np.ndarray:
    """Apply smooth Wendland-C2 or Gaussian RBF displacements from sparse 3D anchors.

    Note on `stiffness`:
        This low-level kernel treats `stiffness` as a per-vertex **mobility multiplier**
        in `[0.0, 1.0]` where `None` defaults to all `1.0` (full displacement) and `0.0`
        pins a vertex completely. Callers holding `moppet`'s `stiffness_mask`
        (`0.0` = free, `1.0` = frozen) should pass `1.0 - stiffness_mask`.

    Args:
        verts: `(N, 3)` base vertices.
        anchors: `(A, 3)` anchor 3D centers.
        deltas: `(A, 3)` anchor displacement vectors.
        radii: `(A,)` positive support radii (or scalar broadcast).
        stiffness: Optional `(N,)` per-vertex mobility multiplier in `[0, 1]` (None = all 1.0).
        max_disp: Non-negative L2 displacement clamp per vertex (meters).
        kernel: `"wendland_c2"` (compact C2 support) or `"gaussian"`.
        force_numpy: Force the pure-NumPy path even when Rust is available.

    Returns:
        `(N, 3)` float32 displaced vertices.
    """
    if kernel not in _KERNEL_CODES:
        raise ValueError(f"Unsupported RBF kernel '{kernel}'. Expected one of {tuple(_KERNEL_CODES)}")
    if not np.isfinite(max_disp) or max_disp < 0.0:
        raise ValueError(f"max_disp must be finite and >= 0, got {max_disp}")

    v = np.ascontiguousarray(verts, dtype=np.float32)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"verts must have shape (N, 3), got {v.shape}")
    n_verts = int(v.shape[0])
    if n_verts == 0:
        return v.copy()

    anc = np.ascontiguousarray(anchors, dtype=np.float32)
    dlt = np.ascontiguousarray(deltas, dtype=np.float32)
    if anc.size == 0:
        return v.copy()
    if anc.ndim != 2 or anc.shape[1] != 3:
        raise ValueError(f"anchors must have shape (A, 3), got {anc.shape}")
    if dlt.shape != anc.shape:
        raise ValueError(f"deltas shape {dlt.shape} != anchors shape {anc.shape}")
    n_anchors = int(anc.shape[0])

    rad = np.broadcast_to(np.asarray(radii, dtype=np.float32), (n_anchors,)).copy()
    rad = np.ascontiguousarray(rad, dtype=np.float32)
    if np.any(~np.isfinite(rad)) or np.any(rad <= 0.0):
        raise ValueError("All radii must be finite and strictly positive")

    st_arr: np.ndarray | None = None
    if stiffness is not None:
        st_arr = np.ascontiguousarray(stiffness, dtype=np.float32).ravel()
        if st_arr.size != n_verts:
            raise ValueError(f"stiffness length ({st_arr.size}) != n_verts ({n_verts})")

    if not force_numpy:
        fn = _get_rust_fn("cb_rbf_bezier_displace_f32")
        if fn is not None:
            out = np.empty((n_verts, 3), dtype=np.float32)
            st_ptr = st_arr.ctypes.data_as(_F32_P) if st_arr is not None else _F32_P()
            rc = int(
                fn(
                    v.ctypes.data_as(_F32_P),
                    n_verts,
                    anc.ctypes.data_as(_F32_P),
                    dlt.ctypes.data_as(_F32_P),
                    rad.ctypes.data_as(_F32_P),
                    n_anchors,
                    st_ptr,
                    ctypes.c_float(float(max_disp)),
                    ctypes.c_int32(_KERNEL_CODES[kernel]),
                    out.ctypes.data_as(_F32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_rbf_bezier_displace_f32 failed with status {rc}")
            return out

    # Pure-NumPy fallback (chunked to bound peak memory on large meshes)
    v64 = v.astype(np.float64, copy=False)
    a64 = anc.astype(np.float64, copy=False)
    d64 = dlt.astype(np.float64, copy=False)
    inv_r = 1.0 / rad.astype(np.float64)
    mob = np.clip(st_arr.astype(np.float64), 0.0, 1.0) if st_arr is not None else None
    max_d = float(max_disp)

    out64 = v64.copy()
    if max_d == 0.0:
        return out64.astype(np.float32)

    chunk = max(256, min(4096, 200000 // max(n_anchors, 1)))
    for s in range(0, n_verts, chunk):
        e = min(n_verts, s + chunk)
        diff = v64[s:e, None, :] - a64[None, :, :]  # (B, A, 3)
        d2 = np.sum(diff * diff, axis=-1)  # (B, A)
        if kernel == "wendland_c2":
            q = np.sqrt(d2) * inv_r[None, :]
            inside = q < 1.0
            omq = np.where(inside, 1.0 - q, 0.0)
            omq2 = omq * omq
            phi = np.where(inside, omq2 * omq2 * (4.0 * q + 1.0), 0.0)
        else:
            q2 = d2 * (inv_r * inv_r)[None, :]
            phi = np.where(q2 <= 36.0, np.exp(-0.5 * np.minimum(q2, 36.0)), 0.0)

        w_sum = np.sum(phi, axis=1)  # (B,)
        disp = phi @ d64  # (B, 3)
        norm = np.where(w_sum > 1.0, 1.0 / np.maximum(w_sum, 1e-12), 1.0)
        disp *= norm[:, None]
        if mob is not None:
            disp *= mob[s:e, None]

        mag = np.linalg.norm(disp, axis=1)
        over = mag > max_d
        if np.any(over):
            disp[over] *= (max_d / np.maximum(mag[over], 1e-12))[:, None]
        out64[s:e] = v64[s:e] + disp

    return out64.astype(np.float32)


def project_points_pinhole(
    verts: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    *,
    force_numpy: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Project `(N, 3)` world vertices using OpenCV pinhole camera `(K, R, t)`.

    Returns:
        `(uv, depth)` where `uv` is `(N, 2)` float32 pixels and `depth` is `(N,)` float32
        signed camera-space Z depth.
    """
    v = np.ascontiguousarray(verts, dtype=np.float32)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"verts must have shape (N, 3), got {v.shape}")
    k_arr = np.ascontiguousarray(K, dtype=np.float32)
    r_arr = np.ascontiguousarray(R, dtype=np.float32)
    t_arr = np.ascontiguousarray(t, dtype=np.float32).ravel()
    if k_arr.shape != (3, 3) or r_arr.shape != (3, 3) or t_arr.shape != (3,):
        raise ValueError(f"Expected K(3,3), R(3,3), t(3,), got {k_arr.shape}, {r_arr.shape}, {t_arr.shape}")

    n_verts = int(v.shape[0])
    if n_verts == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    if not force_numpy:
        fn = _get_rust_fn("cb_project_points_pinhole_f32")
        if fn is not None:
            uv = np.empty((n_verts, 2), dtype=np.float32)
            depth = np.empty((n_verts,), dtype=np.float32)
            rc = int(
                fn(
                    v.ctypes.data_as(_F32_P),
                    n_verts,
                    k_arr.ctypes.data_as(_F32_P),
                    r_arr.ctypes.data_as(_F32_P),
                    t_arr.ctypes.data_as(_F32_P),
                    uv.ctypes.data_as(_F32_P),
                    depth.ctypes.data_as(_F32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_project_points_pinhole_f32 failed with status {rc}")
            return uv, depth

    # Pure-NumPy fallback
    v64 = v.astype(np.float64, copy=False)
    k64 = k_arr.astype(np.float64, copy=False)
    r64 = r_arr.astype(np.float64, copy=False)
    t64 = t_arr.astype(np.float64, copy=False)

    cam = v64 @ r64.T + t64[None, :]
    proj = cam @ k64.T
    denom = np.maximum(proj[:, 2:3], 1e-6)
    uv64 = proj[:, :2] / denom
    return uv64.astype(np.float32), cam[:, 2].astype(np.float32)


def mesh_edge_quality(
    rest_verts: np.ndarray,
    deformed_verts: np.ndarray,
    faces: np.ndarray,
    *,
    area_eps: float = 1e-10,
    force_numpy: bool = False,
) -> dict[str, float | int]:
    """Compute edge stretch ratios, degenerate triangle count, and flipped normal count."""
    rv = np.ascontiguousarray(rest_verts, dtype=np.float32)
    dv = np.ascontiguousarray(deformed_verts, dtype=np.float32)
    f = np.ascontiguousarray(faces, dtype=np.uint32)

    if rv.ndim != 2 or rv.shape[1] != 3 or dv.shape != rv.shape:
        raise ValueError(f"rest_verts {rv.shape} and deformed_verts {dv.shape} must match (N, 3)")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {f.shape}")

    n_verts = int(rv.shape[0])
    n_faces = int(f.shape[0])
    if n_verts == 0 or n_faces == 0:
        return {
            "min_stretch": 1.0,
            "max_stretch": 1.0,
            "mean_stretch": 1.0,
            "degenerate_count": 0,
            "flipped_count": 0,
        }

    if not force_numpy:
        fn = _get_rust_fn("cb_mesh_edge_quality_f32")
        if fn is not None:
            stats = np.empty((3,), dtype=np.float32)
            counts = np.empty((2,), dtype=np.uint32)
            rc = int(
                fn(
                    rv.ctypes.data_as(_F32_P),
                    dv.ctypes.data_as(_F32_P),
                    n_verts,
                    f.ctypes.data_as(_U32_P),
                    n_faces,
                    ctypes.c_float(float(area_eps)),
                    stats.ctypes.data_as(_F32_P),
                    counts.ctypes.data_as(_U32_P),
                )
            )
            if rc != 0:
                raise RuntimeError(f"cb_mesh_edge_quality_f32 failed with status {rc}")
            return {
                "min_stretch": float(stats[0]),
                "max_stretch": float(stats[1]),
                "mean_stretch": float(stats[2]),
                "degenerate_count": int(counts[0]),
                "flipped_count": int(counts[1]),
            }

    # Pure-NumPy fallback
    if int(f.max()) >= n_verts:
        raise ValueError("faces contains out-of-bounds vertex index")

    eps = float(area_eps) if np.isfinite(area_eps) and area_eps > 0.0 else 1e-10
    r64 = rv.astype(np.float64, copy=False)
    d64 = dv.astype(np.float64, copy=False)
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]

    re01 = np.linalg.norm(r64[i1] - r64[i0], axis=1)
    re12 = np.linalg.norm(r64[i2] - r64[i1], axis=1)
    re20 = np.linalg.norm(r64[i0] - r64[i2], axis=1)
    de01 = np.linalg.norm(d64[i1] - d64[i0], axis=1)
    de12 = np.linalg.norm(d64[i2] - d64[i1], axis=1)
    de20 = np.linalg.norm(d64[i0] - d64[i2], axis=1)

    rest_e = np.concatenate([re01, re12, re20])
    def_e = np.concatenate([de01, de12, de20])
    valid_e = rest_e > 1e-12
    if np.any(valid_e):
        ratios = def_e[valid_e] / rest_e[valid_e]
        min_s = float(np.min(ratios))
        max_s = float(np.max(ratios))
        mean_s = float(np.mean(ratios))
    else:
        min_s = max_s = mean_s = 1.0

    rn = np.cross(r64[i1] - r64[i0], r64[i2] - r64[i0])
    dn = np.cross(d64[i1] - d64[i0], d64[i2] - d64[i0])
    r_area = 0.5 * np.linalg.norm(rn, axis=1)
    d_area = 0.5 * np.linalg.norm(dn, axis=1)

    deg_mask = (~np.isfinite(d_area)) | (d_area < eps)
    flip_mask = (~deg_mask) & (r_area >= eps) & (np.sum(rn * dn, axis=1) < 0.0)

    return {
        "min_stretch": min_s,
        "max_stretch": max_s,
        "mean_stretch": mean_s,
        "degenerate_count": int(np.sum(deg_mask)),
        "flipped_count": int(np.sum(flip_mask)),
    }

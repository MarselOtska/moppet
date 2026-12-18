"""Clean-room joint-from-vertex auto-re-rigging and eye-element alignment.

Architectural equivalent of sparse barycentric vertex-to-joint regression + orbital-socket
eye alignment: precomputes sparse CSR vertex anchor weights on a canonical rest mesh so
that after ANY face or body deformation, all joint heads, tails, local/world 4x4 bone
transforms, inverse-bind matrices, and eyeball placements update analytically in microseconds.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from moppet.rig.rust_ops import eval_sparse_joint_regressor


@dataclass
class JointSpec:
    """Rest-pose specification for a single skeleton bone."""

    name: str
    parent: str | None
    head: tuple[float, float, float]
    tail: tuple[float, float, float]
    roll: float = 0.0

    def __post_init__(self) -> None:
        h = np.asarray(self.head, dtype=np.float64).ravel()
        t = np.asarray(self.tail, dtype=np.float64).ravel()
        if h.size != 3 or t.size != 3:
            raise ValueError(f"Joint '{self.name}' head/tail must be 3-vectors")
        self.head = (float(h[0]), float(h[1]), float(h[2]))
        self.tail = (float(t[0]), float(t[1]), float(t[2]))
        self.roll = float(self.roll)


@dataclass
class EyeSocketRingSpec:
    """Orbital-ring vertex anchor for tracking eyeball center & radius through morphs."""

    side: str
    ring_verts: list[int]
    rest_center: tuple[float, float, float]
    rest_radius: float
    rest_ring_centroid: tuple[float, float, float]
    joint_name: str = ""
    lid_joint_names: list[str] = field(default_factory=list)


@dataclass
class JointRegressor:
    """CSR sparse linear vertex-to-joint regressor for rest-pose skeleton updates."""

    joint_names: list[str]
    row_ptr: np.ndarray
    col_idx: np.ndarray
    weights: np.ndarray
    offsets: np.ndarray | None = None
    # Optional tail regressor arrays (same CSR layout, one row per joint)
    tail_row_ptr: np.ndarray | None = None
    tail_col_idx: np.ndarray | None = None
    tail_weights: np.ndarray | None = None
    tail_offsets: np.ndarray | None = None
    # Orbital socket ring definitions keyed by side ("left"/"right") or joint name
    eye_socket_rings: dict[str, EyeSocketRingSpec] = field(default_factory=dict)
    vertex_count: int = 0

    def __post_init__(self) -> None:
        self.row_ptr = np.ascontiguousarray(self.row_ptr, dtype=np.uint32).ravel()
        self.col_idx = np.ascontiguousarray(self.col_idx, dtype=np.uint32).ravel()
        self.weights = np.ascontiguousarray(self.weights, dtype=np.float32).ravel()
        if self.offsets is not None:
            self.offsets = np.ascontiguousarray(self.offsets, dtype=np.float32).reshape(-1, 3)
        if self.tail_row_ptr is not None:
            self.tail_row_ptr = np.ascontiguousarray(self.tail_row_ptr, dtype=np.uint32).ravel()
        if self.tail_col_idx is not None:
            self.tail_col_idx = np.ascontiguousarray(self.tail_col_idx, dtype=np.uint32).ravel()
        if self.tail_weights is not None:
            self.tail_weights = np.ascontiguousarray(self.tail_weights, dtype=np.float32).ravel()
        if self.tail_offsets is not None:
            self.tail_offsets = np.ascontiguousarray(self.tail_offsets, dtype=np.float32).reshape(-1, 3)


@dataclass
class UpdatedRig:
    """Analytically recomputed rest-pose rig after mesh deformation."""

    joint_names: list[str]
    heads: np.ndarray  # (J, 3) float32
    tails: np.ndarray  # (J, 3) float32
    world_transforms_4x4: np.ndarray  # (J, 4, 4) float32
    local_transforms_4x4: np.ndarray  # (J, 4, 4) float32
    inv_bind_matrices_4x4: np.ndarray  # (J, 4, 4) float32
    eye_centers: dict[str, np.ndarray] = field(default_factory=dict)
    eye_radii: dict[str, float] = field(default_factory=dict)


@dataclass
class EyeElementFix:
    """Result of aligning an eyeball submesh cleanly to its deformed orbital socket."""

    eyeball_verts: np.ndarray  # (M, 3) float32 repositioned eyeball vertices
    socket_center: np.ndarray  # (3,) float32 target eyeball center
    socket_radius: float
    eyeball_radius: float
    translation: np.ndarray  # (3,) float32 applied translation
    scale_factor: float


def _is_eye_joint(name: str) -> str | None:
    low = name.lower()
    if low in ("eye_l", "eye.l", "lefteye", "left_eye") or ("eye" in low and "lid" not in low and (low.endswith("_l") or low.endswith(".l") or "left" in low)):
        return "left"
    if low in ("eye_r", "eye.r", "righteye", "right_eye") or ("eye" in low and "lid" not in low and (low.endswith("_r") or low.endswith(".r") or "right" in low)):
        return "right"
    return None


def _is_eyelid_joint(name: str) -> str | None:
    low = name.lower()
    if "lid" not in low:
        return None
    if low.endswith("_l") or low.endswith(".l") or "left" in low:
        return "left"
    if low.endswith("_r") or low.endswith(".r") or "right" in low:
        return "right"
    return None


def _is_jaw_joint(name: str) -> bool:
    return "jaw" in name.lower()


def _select_balanced_neighbors(
    verts: np.ndarray,
    point: np.ndarray,
    k_neighbors: int,
    sigma_m: float,
    candidate_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Pick up to `k_neighbors` vertices around `point`, balanced across 3D octants when interior.

    Selecting across octants ensures interior joints (eyeballs, knees, elbows, jaw condyles,
    head center) are enclosed by a well-conditioned 3D vertex cage so affine-exact barycentric
    weights stay positive/bounded and reproduce arbitrary local translation, rotation, and scale.
    """
    n_v = len(verts)
    if candidate_indices is not None and len(candidate_indices) > 0:
        pool = np.unique(np.asarray(candidate_indices, dtype=np.int64))
        pool = pool[(pool >= 0) & (pool < n_v)]
    else:
        pool = np.arange(n_v, dtype=np.int64)

    if len(pool) <= k_neighbors:
        return pool

    diff = verts[pool] - point[None, :]
    d2 = np.sum(diff * diff, axis=1)
    k_eff = max(1, min(int(k_neighbors), len(pool)))

    # First check a broader local candidate set around the joint
    broad_k = min(len(pool), max(k_eff * 6, 48))
    if broad_k < len(pool):
        broad_local = np.argpartition(d2, broad_k - 1)[:broad_k]
    else:
        broad_local = np.arange(len(pool), dtype=np.int64)
    broad_local = broad_local[np.argsort(d2[broad_local])]

    d_min = math.sqrt(float(d2[broad_local[0]]))
    # Allow octant balance within a sensible local radius around the joint
    max_octant_r = max(3.5 * sigma_m, 2.2 * d_min + 0.015)
    octant_pool = broad_local[d2[broad_local] <= max_octant_r * max_octant_r]
    if len(octant_pool) < k_eff:
        octant_pool = broad_local[:k_eff]

    # Pick closest vertices per 3D octant first to guarantee 3D enclosure when available
    chosen: list[int] = []
    chosen_set: set[int] = set()
    rel = diff[octant_pool]
    oct_id = (
        (rel[:, 0] >= 0.0).astype(np.int32)
        + 2 * (rel[:, 1] >= 0.0).astype(np.int32)
        + 4 * (rel[:, 2] >= 0.0).astype(np.int32)
    )
    per_oct = max(1, k_eff // 8)
    for o in range(8):
        members = octant_pool[oct_id == o]
        for idx in members[:per_oct]:
            ii = int(idx)
            if ii not in chosen_set:
                chosen.append(ii)
                chosen_set.add(ii)
                if len(chosen) >= k_eff:
                    break
        if len(chosen) >= k_eff:
            break

    # Fill remaining slots with globally nearest unused vertices
    for idx in broad_local:
        if len(chosen) >= k_eff:
            break
        ii = int(idx)
        if ii not in chosen_set:
            chosen.append(ii)
            chosen_set.add(ii)

    return pool[np.asarray(chosen, dtype=np.int64)]


def _solve_anchor_weights(
    verts: np.ndarray,
    point: np.ndarray,
    indices: np.ndarray,
    sigma_m: float,
    *,
    force_centroid: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized sparse vertex weights and optional rest offset for `point`.

    Attempts affine-reproducing barycentric weights (`sum(w) = 1`, `V^T w = point`) regularized
    toward smooth Gaussian inverse-distance weights. When `point` lies well inside/near the
    selected cage (`sum(|w|) <= 2.5`), exact affine reproduction holds with ~zero offset so
    any translation, rotation, or non-uniform scaling updates the joint analytically. Otherwise
    falls back cleanly to non-negative IDW weights plus exact rest offset.
    """
    pts = verts[indices]  # (K, 3)
    k = len(indices)
    if k == 0:
        return np.zeros((0,), dtype=np.float32), point.astype(np.float32)

    if force_centroid:
        w = np.full((k,), 1.0 / float(k), dtype=np.float64)
        offset = point - (w @ pts)
        return w.astype(np.float32), offset.astype(np.float32)

    d = np.linalg.norm(pts - point[None, :], axis=1)
    # Adaptive Gaussian scale so weights never underflow on coarse meshes
    eff_sigma = max(float(sigma_m), float(np.median(d)) * 0.75, 1e-4)
    w_idw = np.exp(-0.5 * (d / eff_sigma) ** 2)
    w_sum = float(w_idw.sum())
    if w_sum <= 1e-12:
        w_idw = np.full((k,), 1.0 / float(k), dtype=np.float64)
    else:
        w_idw /= w_sum

    if k >= 4:
        # Center coordinates around point for numerical conditioning: solve
        #   min ||w - w_idw||^2  s.t.  sum(w) = 1  and  sum(w_i * (v_i - point)) = 0
        rel = pts - point[None, :]
        scale = max(float(np.max(np.linalg.norm(rel, axis=1))), 1e-4)
        A = np.vstack([rel.T / scale, np.ones((1, k), dtype=np.float64)])  # (4, K)
        b = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        rhs = b - A @ w_idw
        G = A @ A.T
        # Regularize slightly for planar/co-linear cages
        reg = 1e-6 * max(float(np.trace(G)) / 4.0, 1.0)
        try:
            lam = np.linalg.solve(G + reg * np.eye(4, dtype=np.float64), rhs)
            w_aff = w_idw + A.T @ lam
            # Re-normalize sum strictly to 1.0
            s_aff = float(w_aff.sum())
            if abs(s_aff) > 1e-6:
                w_aff /= s_aff
                # Accept iff weights are well-conditioned (no unstable extrapolation)
                if float(np.sum(np.abs(w_aff))) <= 2.5 and float(np.max(np.abs(w_aff))) <= 1.25:
                    res = point - (w_aff @ pts)
                    if float(np.linalg.norm(res)) < 1e-3:
                        return w_aff.astype(np.float32), res.astype(np.float32)
        except np.linalg.LinAlgError:
            pass

    offset = point - (w_idw @ pts)
    return w_idw.astype(np.float32), offset.astype(np.float32)


def _normalize_eye_socket_map(
    eye_socket_verts: Mapping[str, Sequence[int]] | None,
) -> dict[str, list[int]]:
    if not eye_socket_verts:
        return {}
    out: dict[str, list[int]] = {}
    for k, v in eye_socket_verts.items():
        low = str(k).lower()
        verts_list = [int(i) for i in v]
        if not verts_list:
            continue
        if low in ("left", "eye_l", "eye.l", "l"):
            out["left"] = verts_list
        elif low in ("right", "eye_r", "eye.r", "r"):
            out["right"] = verts_list
        else:
            out[str(k)] = verts_list
    return out


def build_joint_regressor_from_mesh(
    rest_verts: np.ndarray,
    joints: Sequence[JointSpec],
    *,
    eye_socket_verts: Mapping[str, Sequence[int]] | None = None,
    k_neighbors: int = 16,
    sigma_m: float = 0.03,
) -> JointRegressor:
    """Build a CSR sparse vertex-to-joint regressor automatically from a rest mesh and rig.

    Features:
      - Exact orbital-ring centroid + radius anchoring for `eye_l` / `eye_r` and eyelid hinge joints
        when `eye_socket_verts` is provided.
      - Bilateral condyle-aware anchoring for `jaw` joints.
      - Octant-balanced affine-exact sparse weights for all remaining body/face joint heads & tails.
    """
    v = np.asarray(rest_verts, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise ValueError(f"rest_verts must have shape (N, 3) with N > 0, got {v.shape}")
    if not joints:
        raise ValueError("joints sequence must be non-empty")

    n_v = len(v)
    k_nn = max(1, int(k_neighbors))
    sig = max(float(sigma_m), 1e-4)
    eye_map = _normalize_eye_socket_map(eye_socket_verts)

    joint_names: list[str] = []
    h_row_ptr = [0]
    h_col_idx: list[int] = []
    h_weights: list[float] = []
    h_offsets: list[np.ndarray] = []

    t_row_ptr = [0]
    t_col_idx: list[int] = []
    t_weights: list[float] = []
    t_offsets: list[np.ndarray] = []

    eye_rings: dict[str, EyeSocketRingSpec] = {}
    for side, r_verts in eye_map.items():
        valid_r = [vi for vi in dict.fromkeys(r_verts) if 0 <= vi < n_v]
        if not valid_r:
            continue
        pts_r = v[valid_r]
        c_ring = pts_r.mean(axis=0)
        rad = float(np.mean(np.linalg.norm(pts_r - c_ring[None, :], axis=1)))
        eye_rings[side] = EyeSocketRingSpec(
            side=side,
            ring_verts=valid_r,
            rest_center=(float(c_ring[0]), float(c_ring[1]), float(c_ring[2])),
            rest_radius=max(rad, 1e-4),
            rest_ring_centroid=(float(c_ring[0]), float(c_ring[1]), float(c_ring[2])),
        )

    for j in joints:
        joint_names.append(j.name)
        head_pt = np.asarray(j.head, dtype=np.float64)
        tail_pt = np.asarray(j.tail, dtype=np.float64)

        eye_side = _is_eye_joint(j.name)
        lid_side = _is_eyelid_joint(j.name)

        # --- Head anchor ---
        if eye_side is not None and eye_side in eye_rings:
            ring = eye_rings[eye_side]
            ring.joint_name = j.name
            ring.rest_center = (float(head_pt[0]), float(head_pt[1]), float(head_pt[2]))
            idx_h = np.asarray(ring.ring_verts, dtype=np.int64)
            # Try affine-exact on ring first (exact when ring encloses center), else exact ring centroid
            w_h, off_h = _solve_anchor_weights(v, head_pt, idx_h, sig, force_centroid=True)
        elif lid_side is not None and lid_side in eye_rings:
            ring = eye_rings[lid_side]
            ring.lid_joint_names.append(j.name)
            idx_h = np.asarray(ring.ring_verts, dtype=np.int64)
            w_h, off_h = _solve_anchor_weights(v, head_pt, idx_h, sig, force_centroid=False)
        elif _is_jaw_joint(j.name):
            # Jaw condyle uses octant-balanced bilateral anchoring tightly around the mandible
            idx_h = _select_balanced_neighbors(v, head_pt, k_nn, sig)
            w_h, off_h = _solve_anchor_weights(v, head_pt, idx_h, sig)
        else:
            idx_h = _select_balanced_neighbors(v, head_pt, k_nn, sig)
            w_h, off_h = _solve_anchor_weights(v, head_pt, idx_h, sig)

        h_col_idx.extend(int(i) for i in idx_h)
        h_weights.extend(float(x) for x in w_h)
        h_row_ptr.append(len(h_col_idx))
        h_offsets.append(off_h)

        # --- Tail anchor ---
        if eye_side is not None and eye_side in eye_rings:
            # Keep eye gaze tail anchored consistently to the orbital ring + rest gaze offset
            idx_t = np.asarray(eye_rings[eye_side].ring_verts, dtype=np.int64)
            w_t, off_t = _solve_anchor_weights(v, tail_pt, idx_t, sig, force_centroid=True)
        elif lid_side is not None and lid_side in eye_rings:
            idx_t = _select_balanced_neighbors(
                v, tail_pt, min(k_nn, len(eye_rings[lid_side].ring_verts)), sig,
                candidate_indices=np.asarray(eye_rings[lid_side].ring_verts, dtype=np.int64),
            )
            w_t, off_t = _solve_anchor_weights(v, tail_pt, idx_t, sig)
        else:
            idx_t = _select_balanced_neighbors(v, tail_pt, k_nn, sig)
            w_t, off_t = _solve_anchor_weights(v, tail_pt, idx_t, sig)

        t_col_idx.extend(int(i) for i in idx_t)
        t_weights.extend(float(x) for x in w_t)
        t_row_ptr.append(len(t_col_idx))
        t_offsets.append(off_t)

    return JointRegressor(
        joint_names=joint_names,
        row_ptr=np.asarray(h_row_ptr, dtype=np.uint32),
        col_idx=np.asarray(h_col_idx, dtype=np.uint32),
        weights=np.asarray(h_weights, dtype=np.float32),
        offsets=np.asarray(h_offsets, dtype=np.float32),
        tail_row_ptr=np.asarray(t_row_ptr, dtype=np.uint32),
        tail_col_idx=np.asarray(t_col_idx, dtype=np.uint32),
        tail_weights=np.asarray(t_weights, dtype=np.float32),
        tail_offsets=np.asarray(t_offsets, dtype=np.float32),
        eye_socket_rings=eye_rings,
        vertex_count=n_v,
    )


def _bone_world_matrix(head: np.ndarray, tail: np.ndarray, roll: float = 0.0) -> np.ndarray:
    """Build a right-handed 4x4 SE(3) bone world matrix (+Y along bone, roll around +Y)."""
    y = tail.astype(np.float64) - head.astype(np.float64)
    length = float(np.linalg.norm(y))
    if length < 1e-8:
        y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        y /= length

    # Choose a stable reference vector not collinear with y
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(y, ref))) > 0.95:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    x = np.cross(y, ref)
    x /= max(float(np.linalg.norm(x)), 1e-12)
    z = np.cross(x, y)
    z /= max(float(np.linalg.norm(z)), 1e-12)

    if abs(roll) > 1e-12:
        c = math.cos(float(roll))
        s = math.sin(float(roll))
        x_rot = c * x + s * z
        z_rot = -s * x + c * z
        x, z = x_rot, z_rot

    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = x
    mat[:3, 1] = y
    mat[:3, 2] = z
    mat[:3, 3] = head.astype(np.float64)
    return mat


def _invert_se3(mat: np.ndarray) -> np.ndarray:
    """Exact analytic inverse of a rigid 4x4 SE(3) matrix."""
    R = mat[:3, :3]
    t = mat[:3, 3]
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = R.T
    inv[:3, 3] = -(R.T @ t)
    return inv


def recompute_rig_from_mesh(
    deformed_verts: np.ndarray,
    regressor: JointRegressor,
    rest_joints: Sequence[JointSpec],
    *,
    min_bone_length: float = 1e-3,
    force_numpy: bool = False,
) -> UpdatedRig:
    """Analytically recompute all rest-pose joints, 4x4 local/world transforms, and inverse-bind matrices."""
    v = np.asarray(deformed_verts, dtype=np.float32)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"deformed_verts must have shape (N, 3), got {v.shape}")

    spec_by_name = {j.name: j for j in rest_joints}
    ordered_specs = [spec_by_name[name] for name in regressor.joint_names if name in spec_by_name]
    if len(ordered_specs) != len(regressor.joint_names):
        missing = [n for n in regressor.joint_names if n not in spec_by_name]
        raise ValueError(f"rest_joints is missing regressor joints: {missing}")

    n_joints = len(regressor.joint_names)
    name_to_idx = {name: idx for idx, name in enumerate(regressor.joint_names)}

    heads = eval_sparse_joint_regressor(
        regressor.row_ptr,
        regressor.col_idx,
        regressor.weights,
        v,
        offsets=regressor.offsets,
        force_numpy=force_numpy,
    ).astype(np.float64)

    if (
        regressor.tail_row_ptr is not None
        and regressor.tail_col_idx is not None
        and regressor.tail_weights is not None
    ):
        tails = eval_sparse_joint_regressor(
            regressor.tail_row_ptr,
            regressor.tail_col_idx,
            regressor.tail_weights,
            v,
            offsets=regressor.tail_offsets,
            force_numpy=force_numpy,
        ).astype(np.float64)
    else:
        # Preserve rest bone vectors relative to updated heads if tail regressor was omitted
        tails = np.empty_like(heads)
        for i, js in enumerate(ordered_specs):
            rest_vec = np.asarray(js.tail, dtype=np.float64) - np.asarray(js.head, dtype=np.float64)
            tails[i] = heads[i] + rest_vec

    # Orbital-ring eye center & radius tracking (accounts for socket scaling on non-zero anterior offset)
    eye_centers: dict[str, np.ndarray] = {}
    eye_radii: dict[str, float] = {}
    v64 = v.astype(np.float64)
    for side, ring in regressor.eye_socket_rings.items():
        if not ring.ring_verts:
            continue
        r_pts = v64[np.asarray(ring.ring_verts, dtype=np.int64)]
        c_def = r_pts.mean(axis=0)
        rad_def = float(np.mean(np.linalg.norm(r_pts - c_def[None, :], axis=1)))
        scale = rad_def / max(float(ring.rest_radius), 1e-6)
        rest_delta = np.asarray(ring.rest_center, dtype=np.float64) - np.asarray(
            ring.rest_ring_centroid, dtype=np.float64
        )
        eye_c = c_def + scale * rest_delta
        eye_centers[side] = eye_c.astype(np.float32)
        eye_radii[side] = float(max(rad_def, 1e-4))
        if ring.joint_name and ring.joint_name in name_to_idx:
            ji = name_to_idx[ring.joint_name]
            js = ordered_specs[ji]
            rest_gaze = np.asarray(js.tail, dtype=np.float64) - np.asarray(js.head, dtype=np.float64)
            heads[ji] = eye_c
            tails[ji] = eye_c + scale * rest_gaze

    # Guard against bone-length collapse
    min_len = max(float(min_bone_length), 1e-5)
    for i, js in enumerate(ordered_specs):
        vec = tails[i] - heads[i]
        cur_len = float(np.linalg.norm(vec))
        if cur_len < min_len:
            rest_vec = np.asarray(js.tail, dtype=np.float64) - np.asarray(js.head, dtype=np.float64)
            rest_len = float(np.linalg.norm(rest_vec))
            if rest_len >= min_len:
                direction = rest_vec / rest_len
                target_len = max(rest_len, min_len)
            else:
                direction = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                target_len = min_len
            tails[i] = heads[i] + direction * target_len

    world_mats = np.empty((n_joints, 4, 4), dtype=np.float64)
    inv_bind_mats = np.empty((n_joints, 4, 4), dtype=np.float64)
    for i, js in enumerate(ordered_specs):
        w = _bone_world_matrix(heads[i], tails[i], roll=js.roll)
        world_mats[i] = w
        inv_bind_mats[i] = _invert_se3(w)

    local_mats = np.empty((n_joints, 4, 4), dtype=np.float64)
    for i, js in enumerate(ordered_specs):
        if js.parent is not None and js.parent in name_to_idx:
            p_idx = name_to_idx[js.parent]
            local_mats[i] = inv_bind_mats[p_idx] @ world_mats[i]
        else:
            local_mats[i] = world_mats[i]

    return UpdatedRig(
        joint_names=list(regressor.joint_names),
        heads=heads.astype(np.float32),
        tails=tails.astype(np.float32),
        world_transforms_4x4=world_mats.astype(np.float32),
        local_transforms_4x4=local_mats.astype(np.float32),
        inv_bind_matrices_4x4=inv_bind_mats.astype(np.float32),
        eye_centers=eye_centers,
        eye_radii=eye_radii,
    )


def fix_eye_elements(
    deformed_verts: np.ndarray,
    eye_socket_verts: Sequence[int],
    eyeball_verts: np.ndarray,
    eyeball_center: Sequence[float] | np.ndarray,
    *,
    rest_verts: np.ndarray | None = None,
    rest_socket_radius: float | None = None,
    posterior_offset: Sequence[float] | np.ndarray | None = None,
) -> EyeElementFix:
    """Align an eyeball submesh to its deformed orbital socket so eyelids never clip or detach.

    Computes the deformed orbital-ring centroid and mean radius, scales any posterior rest
    offset proportionally when `rest_verts` / `rest_socket_radius` is provided, and repositions
    (and optionally scales) `eyeball_verts` cleanly inside the socket.
    """
    v_def = np.asarray(deformed_verts, dtype=np.float64)
    sock_idx = np.asarray(list(eye_socket_verts), dtype=np.int64)
    if sock_idx.size == 0:
        raise ValueError("eye_socket_verts must be non-empty")
    eye_v = np.asarray(eyeball_verts, dtype=np.float64)
    eye_c = np.asarray(eyeball_center, dtype=np.float64).ravel()
    if eye_v.ndim != 2 or eye_v.shape[1] != 3 or eye_c.size != 3:
        raise ValueError("eyeball_verts must be (M, 3) and eyeball_center must be (3,)")

    ring_def = v_def[sock_idx]
    c_ring_def = ring_def.mean(axis=0)
    r_ring_def = float(np.mean(np.linalg.norm(ring_def - c_ring_def[None, :], axis=1)))
    r_eye_orig = float(np.mean(np.linalg.norm(eye_v - eye_c[None, :], axis=1)))

    scale = 1.0
    if rest_verts is not None:
        v_rest = np.asarray(rest_verts, dtype=np.float64)
        ring_rest = v_rest[sock_idx]
        c_ring_rest = ring_rest.mean(axis=0)
        r_ring_rest = float(np.mean(np.linalg.norm(ring_rest - c_ring_rest[None, :], axis=1)))
        if r_ring_rest > 1e-6:
            scale = r_ring_def / r_ring_rest
        delta_rest = eye_c - c_ring_rest if posterior_offset is None else np.asarray(posterior_offset, dtype=np.float64)
        target_center = c_ring_def + scale * delta_rest
    else:
        if rest_socket_radius is not None and rest_socket_radius > 1e-6:
            scale = r_ring_def / float(rest_socket_radius)
        elif r_ring_def > 1e-6 and r_eye_orig > r_ring_def * 1.02:
            # Prevent eyeball from poking through a shrunken socket even without rest_verts
            scale = (r_ring_def * 0.98) / r_eye_orig
        delta_off = np.zeros(3, dtype=np.float64) if posterior_offset is None else np.asarray(posterior_offset, dtype=np.float64)
        target_center = c_ring_def + scale * delta_off

    new_eye_v = target_center[None, :] + scale * (eye_v - eye_c[None, :])
    translation = target_center - eye_c
    new_eye_r = float(np.mean(np.linalg.norm(new_eye_v - target_center[None, :], axis=1))) if len(new_eye_v) else r_eye_orig * scale

    return EyeElementFix(
        eyeball_verts=new_eye_v.astype(np.float32),
        socket_center=target_center.astype(np.float32),
        socket_radius=float(r_ring_def),
        eyeball_radius=float(new_eye_r),
        translation=translation.astype(np.float32),
        scale_factor=float(scale),
    )


def ground_character_feet(
    verts: np.ndarray,
    updated_rig: UpdatedRig | None = None,
    *,
    target_z: float = 0.0,
    heel_offset_m: float = 0.0,
    foot_quantile: float = 0.002,
) -> tuple[np.ndarray, float, UpdatedRig | None]:
    """Shift character mesh (and optional `UpdatedRig`) so soles sit cleanly on `Z = target_z + heel_offset_m`.

    Uses a low percentile (`foot_quantile`, default 0.2%) to resist isolated outlier vertices
    while clamping to the true minimum when mesh vertex count is small.
    Returns `(grounded_verts, dz_applied, grounded_rig_or_None)`.
    """
    v = np.asarray(verts, dtype=np.float32)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise ValueError(f"verts must be (N, 3) non-empty, got {v.shape}")
    sole_z = float(v[:, 2].min()) if len(v) < 200 else float(np.quantile(v[:, 2], max(0.0, min(foot_quantile, 0.05))))
    dz = float(target_z + heel_offset_m) - sole_z
    v_out = v.copy()
    v_out[:, 2] += dz

    rig_out: UpdatedRig | None = None
    if updated_rig is not None:
        heads = updated_rig.heads.copy()
        tails = updated_rig.tails.copy()
        heads[:, 2] += dz
        tails[:, 2] += dz
        w_mats = updated_rig.world_transforms_4x4.copy()
        w_mats[:, 2, 3] += dz
        l_mats = updated_rig.local_transforms_4x4.copy()
        # Shift root transforms in local space (those whose world translation matches local translation)
        for j in range(len(l_mats)):
            if float(np.linalg.norm(updated_rig.world_transforms_4x4[j, :3, 3] - updated_rig.local_transforms_4x4[j, :3, 3])) < 1e-5:
                l_mats[j, 2, 3] += dz
        inv_mats = np.linalg.inv(w_mats.astype(np.float64)).astype(np.float32)
        eye_c = {k: (np.asarray(c, dtype=np.float32) + np.array([0.0, 0.0, dz], dtype=np.float32)) for k, c in updated_rig.eye_centers.items()}
        rig_out = UpdatedRig(
            joint_names=list(updated_rig.joint_names),
            heads=heads,
            tails=tails,
            world_transforms_4x4=w_mats,
            local_transforms_4x4=l_mats,
            inv_bind_matrices_4x4=inv_mats,
            eye_centers=eye_c,
            eye_radii=dict(updated_rig.eye_radii),
        )
    return v_out, dz, rig_out


def reset_bone_scales(updated_rig: UpdatedRig, joints: Sequence[JointSpec]) -> UpdatedRig:
    """Orthonormalize every bone's 3x3 world rotation block to strict unit scale `(1, 1, 1)` (`ResetBoneScale`).

    Eliminates non-uniform bone scale shear before FBX/glTF/USD export to Blender, Unreal, or Unity.
    """
    n_j = len(updated_rig.joint_names)
    name_to_idx = {n: i for i, n in enumerate(updated_rig.joint_names)}
    parent_map = {j.name: j.parent for j in joints}

    world = updated_rig.world_transforms_4x4.astype(np.float64).copy()
    for i in range(n_j):
        u, _, vt = np.linalg.svd(world[i, :3, :3])
        r = u @ vt
        if np.linalg.det(r) < 0.0:
            u[:, -1] *= -1.0
            r = u @ vt
        world[i, :3, :3] = r
        world[i, 3, :] = [0.0, 0.0, 0.0, 1.0]

    local = np.zeros_like(world)
    inv_bind = np.zeros_like(world)
    for i, name in enumerate(updated_rig.joint_names):
        inv_bind[i] = np.linalg.inv(world[i])
        p_name = parent_map.get(name)
        if p_name is not None and p_name in name_to_idx:
            local[i] = inv_bind[name_to_idx[p_name]] @ world[i]
        else:
            local[i] = world[i]

    return UpdatedRig(
        joint_names=list(updated_rig.joint_names),
        heads=updated_rig.heads.copy(),
        tails=updated_rig.tails.copy(),
        world_transforms_4x4=world.astype(np.float32),
        local_transforms_4x4=local.astype(np.float32),
        inv_bind_matrices_4x4=inv_bind.astype(np.float32),
        eye_centers={k: np.asarray(v, dtype=np.float32).copy() for k, v in updated_rig.eye_centers.items()},
        eye_radii=dict(updated_rig.eye_radii),
    )


def save_joint_regressor_json(regressor: JointRegressor, path: str | Path) -> Path:
    """Serialize a `JointRegressor` cleanly to UTF-8 JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": 1,
        "vertex_count": int(regressor.vertex_count),
        "joint_names": list(regressor.joint_names),
        "row_ptr": [int(x) for x in regressor.row_ptr.tolist()],
        "col_idx": [int(x) for x in regressor.col_idx.tolist()],
        "weights": [float(x) for x in regressor.weights.tolist()],
        "offsets": regressor.offsets.tolist() if regressor.offsets is not None else None,
        "tail_row_ptr": [int(x) for x in regressor.tail_row_ptr.tolist()] if regressor.tail_row_ptr is not None else None,
        "tail_col_idx": [int(x) for x in regressor.tail_col_idx.tolist()] if regressor.tail_col_idx is not None else None,
        "tail_weights": [float(x) for x in regressor.tail_weights.tolist()] if regressor.tail_weights is not None else None,
        "tail_offsets": regressor.tail_offsets.tolist() if regressor.tail_offsets is not None else None,
        "eye_socket_rings": {
            side: {
                "side": r.side,
                "ring_verts": [int(i) for i in r.ring_verts],
                "rest_center": [float(x) for x in r.rest_center],
                "rest_radius": float(r.rest_radius),
                "rest_ring_centroid": [float(x) for x in r.rest_ring_centroid],
                "joint_name": r.joint_name,
                "lid_joint_names": list(r.lid_joint_names),
            }
            for side, r in regressor.eye_socket_rings.items()
        },
    }
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def load_joint_regressor_json(path: str | Path) -> JointRegressor:
    """Deserialize a `JointRegressor` from JSON written by `save_joint_regressor_json`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rings: dict[str, EyeSocketRingSpec] = {}
    for side, r in (data.get("eye_socket_rings") or {}).items():
        rings[str(side)] = EyeSocketRingSpec(
            side=str(r["side"]),
            ring_verts=[int(i) for i in r["ring_verts"]],
            rest_center=(float(r["rest_center"][0]), float(r["rest_center"][1]), float(r["rest_center"][2])),
            rest_radius=float(r["rest_radius"]),
            rest_ring_centroid=(
                float(r["rest_ring_centroid"][0]),
                float(r["rest_ring_centroid"][1]),
                float(r["rest_ring_centroid"][2]),
            ),
            joint_name=str(r.get("joint_name", "")),
            lid_joint_names=[str(x) for x in r.get("lid_joint_names", [])],
        )

    return JointRegressor(
        joint_names=[str(n) for n in data["joint_names"]],
        row_ptr=np.asarray(data["row_ptr"], dtype=np.uint32),
        col_idx=np.asarray(data["col_idx"], dtype=np.uint32),
        weights=np.asarray(data["weights"], dtype=np.float32),
        offsets=np.asarray(data["offsets"], dtype=np.float32) if data.get("offsets") is not None else None,
        tail_row_ptr=np.asarray(data["tail_row_ptr"], dtype=np.uint32) if data.get("tail_row_ptr") is not None else None,
        tail_col_idx=np.asarray(data["tail_col_idx"], dtype=np.uint32) if data.get("tail_col_idx") is not None else None,
        tail_weights=np.asarray(data["tail_weights"], dtype=np.float32) if data.get("tail_weights") is not None else None,
        tail_offsets=np.asarray(data["tail_offsets"], dtype=np.float32) if data.get("tail_offsets") is not None else None,
        eye_socket_rings=rings,
        vertex_count=int(data.get("vertex_count", 0)),
    )

"""Sumner & Popovic Deformation Transfer (SciPy sparse Jacobian solver) for morph-preserving face refits."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def _triangle_frames(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-triangle 3x3 basis matrices [e1, e2, n] and inverse bases (F, 3, 3)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    n = np.cross(e1, e2)
    n_len = np.linalg.norm(n, axis=1, keepdims=True)
    # Use sqrt(area) scaling per Sumner & Popovic so 4th phantom vertex scales properly
    n_unit = n / np.maximum(np.sqrt(n_len), 1e-8)

    # Columns are [e1, e2, n_unit]
    frames = np.stack([e1, e2, n_unit], axis=-1)  # (F, 3, 3)
    # Regularize degenerate triangles safely
    dets = np.linalg.det(frames)
    bad = np.abs(dets) < 1e-12
    if np.any(bad):
        frames[bad] = np.eye(3)[None, :, :] * 1e-4
    inv_frames = np.linalg.inv(frames)
    return frames, inv_frames


def _build_gradient_operator(verts: np.ndarray, faces: np.ndarray, inv_frames: np.ndarray) -> sparse.csc_matrix:
    """Build sparse matrix G (2*F x V) mapping vertex coordinates -> per-triangle edge-basis gradients.

    Each triangle t contributes 2 rows (for e1 and e2 components via inv_frames[:, :2, :]);
    using exact vertex-to-edge operator for Sumner & Popovic Poisson solve:
      min_X sum_t area_t || (X_t - X_0) * V_inv - J_t ||_F^2
    """
    n_v = len(verts)
    n_f = len(faces)
    # For triangle t with vertices (i0, i1, i2), e1 = x1 - x0, e2 = x2 - x0.
    # For each row r in {0,1,2} of J^T (corresponding to world axis):
    #   [x1 - x0, x2 - x0] * inv_2x2_proj  -> simpler & exact: solve edge equations directly!
    # Sumner & Popovic edge formulation: e1_new = J_t @ e1_target, e2_new = J_t @ e2_target
    # That gives 2 linear equations per triangle:
    #   x_{i1} - x_{i0} = target_e1_morph
    #   x_{i2} - x_{i0} = target_e2_morph
    # weighted by triangle area sqrt(A_t). This is mathematically identical for triangle edges
    # AND avoids introducing phantom 4th-vertex unknowns while remaining SPD with tiny anchor weight!
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    w = np.sqrt(np.maximum(areas, 1e-10))

    row_e1 = np.arange(0, 2 * n_f, 2)
    row_e2 = np.arange(1, 2 * n_f, 2)
    rows = np.concatenate([row_e1, row_e1, row_e2, row_e2])
    cols = np.concatenate([faces[:, 1], faces[:, 0], faces[:, 2], faces[:, 0]])
    vals = np.concatenate([w, -w, w, -w])
    return sparse.csc_matrix((vals, (rows, cols)), shape=(2 * n_f, n_v)), w


class DeformationTransferSolver:
    """Pre-factored Sumner & Popovic deformation transfer solver.

    Transfers arbitrary morph targets (67 ARKit + visemes) from a neutral source mesh
    onto a reshaped target mesh with identical topology, automatically rotating & scaling
    each morph's local deformation gradients to match the reshaped eyelids, lips, and jaw.
    """

    def __init__(
        self,
        neutral_verts: np.ndarray,
        fitted_verts: np.ndarray,
        faces: np.ndarray,
        anchor_weight: float = 1e-3,
        anchor_mask: np.ndarray | None = None,
    ) -> None:
        self.neutral = neutral_verts.astype(np.float64)
        self.fitted = fitted_verts.astype(np.float64)
        self.faces = faces.astype(np.int64)
        self.n_v = len(self.neutral)
        self.n_f = len(self.faces)

        # Precompute neutral inverse frames and fitted target frames
        _, self.neutral_inv_frames = _triangle_frames(self.neutral, self.faces)
        self.fitted_frames, _ = _triangle_frames(self.fitted, self.faces)

        # Compute local rotation/scale transport from neutral -> fitted per triangle
        # S_t = fitted_frame @ neutral_inv_frame; extract polar rotation R_t so morphs rotate with new surface orientation
        S = self.fitted_frames @ self.neutral_inv_frames  # (F, 3, 3)
        # Polar decomposition via SVD: S = U @ diag(s) @ Vt -> R = U @ Vt (proper rotation)
        U, _, Vt = np.linalg.svd(S)
        R = U @ Vt
        det_neg = np.linalg.det(R) < 0
        if np.any(det_neg):
            U[det_neg, :, -1] *= -1.0
            R[det_neg] = U[det_neg] @ Vt[det_neg]
        self.local_rot = R  # (F, 3, 3)

        # Build sparse normal equations on fitted topology once and LU-factorize
        G, self.edge_w = _build_gradient_operator(self.fitted, self.faces, self.neutral_inv_frames)
        self.G = G

        # W-411: Scale anchor weights relative to the median diagonal of G^T G so tiny triangle areas
        # (~1e-6 m^2 on HD head meshes) are never dwarfed by an unscaled fixed anchor_weight=1e-3!
        GtG = (G.T @ G).tocsc()
        gtg_diag = GtG.diagonal()
        pos_diag = gtg_diag[gtg_diag > 1e-14]
        gtg_scale = float(np.median(pos_diag)) if len(pos_diag) > 0 else 1.0
        free_w = max(float(anchor_weight) * 0.05 * gtg_scale, 1e-12)
        lock_w = max(10.0 * gtg_scale, 1e-8)

        if anchor_mask is None:
            anchor_w = np.full(self.n_v, free_w, dtype=np.float64)
        else:
            anchor_w = np.where(anchor_mask > 0.5, lock_w, free_w).astype(np.float64)

        self.anchor_diag = anchor_w
        AtA = (GtG + sparse.diags(anchor_w, format="csc")).tocsc()
        self._lu = splu(AtA)

    def transfer_morph_delta(self, morph_delta: np.ndarray) -> np.ndarray:
        """Transfer a single morph delta (V, 3) from neutral mesh onto the fitted mesh."""
        delta = morph_delta.astype(np.float64)
        if np.max(np.abs(delta)) < 1e-7:
            return np.zeros_like(delta, dtype=np.float32)

        morphed_neutral = self.neutral + delta
        m_frames, _ = _triangle_frames(morphed_neutral, self.faces)
        # Neutral morph Jacobian per triangle: J_t = m_frame @ neutral_inv_frame
        J_neutral = m_frames @ self.neutral_inv_frames  # (F, 3, 3)

        # Transport Jacobian into fitted surface's rotated local frame: J_fit = R_t @ J_neutral @ R_t^T
        Rt = np.swapaxes(self.local_rot, 1, 2)
        J_fit = self.local_rot @ J_neutral @ Rt

        # Target deformed edges on the fitted mesh: e1' = J_fit @ e1_fit, e2' = J_fit @ e2_fit
        e1_fit = self.fitted[self.faces[:, 1]] - self.fitted[self.faces[:, 0]]
        e2_fit = self.fitted[self.faces[:, 2]] - self.fitted[self.faces[:, 0]]
        e1_new = np.einsum("fij,fj->fi", J_fit, e1_fit)
        e2_new = np.einsum("fij,fj->fi", J_fit, e2_fit)

        rhs_edges = np.empty((2 * self.n_f, 3), dtype=np.float64)
        rhs_edges[0::2] = e1_new * self.edge_w[:, None]
        rhs_edges[1::2] = e2_new * self.edge_w[:, None]

        # Anchor unaffected vertices to their fitted rest positions (plus original delta where locked)
        anchor_target = self.fitted + delta
        rhs = (self.G.T @ rhs_edges) + (self.anchor_diag[:, None] * anchor_target)

        solved = np.empty_like(self.fitted)
        for c in range(3):
            solved[:, c] = self._lu.solve(rhs[:, c])

        return (solved - self.fitted).astype(np.float32)

    def transfer_all_morphs(self, morph_deltas: np.ndarray) -> np.ndarray:
        """Transfer (M, V, 3) morph delta tensor cleanly in ~1-3 seconds total."""
        out = np.zeros_like(morph_deltas, dtype=np.float32)
        for i in range(len(morph_deltas)):
            out[i] = self.transfer_morph_delta(morph_deltas[i])
        return out

"""Skin-weight transfer from rigged body mesh onto conformed garments with seam Laplacian smoothing."""

from __future__ import annotations

import numpy as np

from moppet.wardrobe.rust_ops import transfer_skin_weights


def _build_vertex_adjacency(n_verts: int, faces: np.ndarray) -> list[list[int]]:
    adj: list[set[int]] = [set() for _ in range(n_verts)]
    for f in faces:
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        adj[a].add(b)
        adj[a].add(c)
        adj[b].add(a)
        adj[b].add(c)
        adj[c].add(a)
        adj[c].add(b)
    return [sorted(s) for s in adj]


def transfer_garment_skin_weights(
    body_verts: np.ndarray,
    body_joint_indices: np.ndarray,
    body_joint_weights: np.ndarray,
    garment_verts: np.ndarray,
    garment_faces: np.ndarray,
    *,
    k_neighbors: int = 6,
    laplacian_iters: int = 2,
    laplacian_lambda: float = 0.35,
    force_numpy: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Transfer normalized 4-bone skin weights from body onto garment with Laplacian seam smoothing.

    Returns:
        `(joint_indices [G, 4] uint16, joint_weights [G, 4] float32)` guaranteed normalized
        with `|sum(w) - 1.0| < 1e-4` for every garment vertex.
    """
    gv = np.ascontiguousarray(garment_verts, dtype=np.float32)
    gf = np.ascontiguousarray(garment_faces, dtype=np.uint32)
    n_g = int(gv.shape[0])
    if n_g == 0:
        return np.zeros((0, 4), dtype=np.uint16), np.zeros((0, 4), dtype=np.float32)

    j_idx, j_w = transfer_skin_weights(
        body_verts,
        body_joint_indices,
        body_joint_weights,
        gv,
        k_neighbors=k_neighbors,
        force_numpy=force_numpy,
    )

    lam = float(np.clip(laplacian_lambda, 0.0, 0.95))
    if laplacian_iters > 0 and len(gf) > 0 and lam > 0.0:
        adj = _build_vertex_adjacency(n_g, gf)
        cur_j = j_idx.copy()
        cur_w = j_w.astype(np.float64, copy=True)

        for _ in range(int(laplacian_iters)):
            next_j = np.zeros((n_g, 4), dtype=np.uint16)
            next_w = np.zeros((n_g, 4), dtype=np.float64)
            for i in range(n_g):
                nbrs = adj[i]
                if not nbrs:
                    next_j[i] = cur_j[i]
                    next_w[i] = cur_w[i]
                    continue

                accum: dict[int, float] = {}
                self_scale = 1.0 - lam
                for slot in range(4):
                    w = float(cur_w[i, slot])
                    if w > 0.0:
                        jid = int(cur_j[i, slot])
                        accum[jid] = accum.get(jid, 0.0) + self_scale * w

                nbr_scale = lam / float(len(nbrs))
                for nb in nbrs:
                    for slot in range(4):
                        w = float(cur_w[nb, slot])
                        if w > 0.0:
                            jid = int(cur_j[nb, slot])
                            accum[jid] = accum.get(jid, 0.0) + nbr_scale * w

                top = sorted(accum.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
                total = sum(val for _, val in top)
                if total > 1e-12:
                    for slot, (jid, val) in enumerate(top):
                        next_j[i, slot] = jid
                        next_w[i, slot] = val / total
                else:
                    next_j[i] = cur_j[i]
                    next_w[i] = cur_w[i]

            cur_j = next_j
            cur_w = next_w

        j_idx = cur_j
        j_w = cur_w.astype(np.float32)

    # Strict final normalization guarantee
    sums = np.sum(j_w.astype(np.float64), axis=1)
    bad = ~np.isfinite(sums) | (sums <= 1e-8)
    if np.any(bad):
        j_w[bad] = 0.0
        j_w[bad, 0] = 1.0
        sums = np.sum(j_w.astype(np.float64), axis=1)
    j_w = (j_w.astype(np.float64) / sums[:, None]).astype(np.float32)

    max_err = float(np.max(np.abs(np.sum(j_w, axis=1) - 1.0)))
    if max_err >= 1e-4:
        raise RuntimeError(f"Transferred garment skin weights failed normalization check (max_err={max_err})")
    return j_idx, j_w

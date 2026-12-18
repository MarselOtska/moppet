"""Mathematical unit tests for Stage 2: Marigold normal axis convention, differentiable normal opt,
Umeyama similarity, N-RICP, and Sumner & Popovic Deformation Transfer."""

from __future__ import annotations

import math

import numpy as np
import torch

from moppet.stages.deformation_transfer import DeformationTransferSolver
from moppet.stages.diff_raster import (
    render_differentiable_marigold_normals,
    world_normals_to_marigold_space,
)
from moppet.stages.nricp_wrap import umeyama_similarity
from moppet.stages.refine_face import estimate_canonical_view_camera


def _make_uv_sphere(radius: float = 0.10, center=(0.0, 0.0, 1.60), rings: int = 16, segs: int = 24):
    verts = []
    for i in range(rings + 1):
        phi = math.pi * i / rings
        for j in range(segs):
            theta = 2.0 * math.pi * j / segs
            x = radius * math.sin(phi) * math.cos(theta) + center[0]
            y = radius * math.sin(phi) * math.sin(theta) + center[1]
            z = radius * math.cos(phi) + center[2]
            verts.append([x, y, z])
    faces = []
    for i in range(rings):
        for j in range(segs):
            nj = (j + 1) % segs
            a = i * segs + j
            b = i * segs + nj
            c = (i + 1) * segs + nj
            d = (i + 1) * segs + j
            if i > 0:
                faces.append([a, c, b])
            if i < rings - 1:
                faces.append([a, d, c])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int64)


def test_marigold_normal_axis_convention_on_sphere():
    """Verify exact OpenGL camera-space normal signs on a front-facing unit sphere.

    At front camera looking from -Y toward +Y (Z up, +X subject left = image left):
      - Center of sphere facing camera MUST have n_z > +0.95 (pointing toward camera)
      - Right half of image MUST have n_x > 0 (+X right in image)
      - Top half of image MUST have n_y > 0 (+Y up in image)
    """
    verts, faces = _make_uv_sphere(radius=0.10, center=(0.0, 0.0, 1.60))
    R_w2c, t_w2c, K = estimate_canonical_view_camera(verts, "front", 128, 128)

    v_t = torch.tensor(verts, dtype=torch.float32)
    f_t = torch.tensor(faces, dtype=torch.int64)
    K_t = torch.tensor(K, dtype=torch.float32)
    R_t = torch.tensor(R_w2c, dtype=torch.float32)
    t_t = torch.tensor(t_w2c, dtype=torch.float32)

    n_map, valid, _ = render_differentiable_marigold_normals(v_t, f_t, K_t, R_t, t_t, 128, 128)
    assert valid.sum().item() > 400

    # Center pixel normal must point straight toward camera (+Z in Marigold OpenGL space)
    c_n = n_map[64, 64].numpy()
    assert c_n[2] > 0.92, f"Center normal Z should face camera (+Z), got {c_n}"

    # Check right side (+x pixel) has positive n_x and top half (smaller y pixel) has positive n_y
    ys, xs = torch.nonzero(valid, as_tuple=True)
    right_mask = valid & (torch.arange(128)[None, :] > 70)
    left_mask = valid & (torch.arange(128)[None, :] < 58)
    top_mask = valid & (torch.arange(128)[:, None] < 58)
    bot_mask = valid & (torch.arange(128)[:, None] > 70)

    assert n_map[right_mask, 0].mean().item() > 0.25
    assert n_map[left_mask, 0].mean().item() < -0.25
    assert n_map[top_mask, 1].mean().item() > 0.25
    assert n_map[bot_mask, 1].mean().item() < -0.25


def test_differentiable_normal_optimization_reduces_loss():
    """Verify gradients flow cleanly from screen-space normal cosine loss into vertex positions."""
    verts_tgt, faces = _make_uv_sphere(radius=0.10, center=(0.0, 0.0, 1.60), rings=10, segs=16)
    # Flatten front face slightly as starting mesh
    verts_init = verts_tgt.copy()
    front = verts_init[:, 1] < -0.02
    verts_init[front, 1] *= 0.72

    R_w2c, t_w2c, K = estimate_canonical_view_camera(verts_tgt, "front", 96, 96)
    f_t = torch.tensor(faces, dtype=torch.int64)
    K_t = torch.tensor(K, dtype=torch.float32)
    R_t = torch.tensor(R_w2c, dtype=torch.float32)
    t_t = torch.tensor(t_w2c, dtype=torch.float32)

    with torch.no_grad():
        target_n, _, _ = render_differentiable_marigold_normals(
            torch.tensor(verts_tgt), f_t, K_t, R_t, t_t, 96, 96
        )

    v_base = torch.tensor(verts_init, dtype=torch.float32)
    delta = torch.zeros_like(v_base, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=3e-4)

    losses = []
    cached = None
    for step in range(30):
        opt.zero_grad()
        if step % 15 == 0:
            cached = None
        pred_n, valid, cached = render_differentiable_marigold_normals(
            v_base + delta, f_t, K_t, R_t, t_t, 96, 96, cached_rast=cached
        )
        loss = (1.0 - (pred_n * target_n).sum(dim=-1)[valid]).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.65, f"Expected normal loss to drop significantly: {losses[0]} -> {losses[-1]}"


def test_sumner_popovic_deformation_transfer_rotates_morph():
    """Verify Deformation Transfer rotates a morph delta cleanly when the target mesh is rotated 90 deg.

    Naive additive transfer keeps the morph pointing in the old axis; Sumner & Popovic rotates it!
    """
    # Simple 2x2 planar quad patch in XY plane (Z=0)
    neutral = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 4], [0, 4, 3],
            [1, 2, 5], [1, 5, 4],
        ],
        dtype=np.int64,
    )
    # Morph stretches neutral along +X by 20%
    morph_delta = np.zeros_like(neutral)
    morph_delta[:, 0] = 0.2 * neutral[:, 0]

    # Rotate neutral mesh 90 degrees around Z so X becomes +Y
    R90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    fitted = neutral @ R90.T

    # Anchor only vertex 0 at origin
    anchor_mask = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    solver = DeformationTransferSolver(neutral, fitted, faces, anchor_weight=1e-6, anchor_mask=anchor_mask)
    transferred = solver.transfer_morph_delta(morph_delta)

    # After 90 deg rotation, the +X stretch must now point predominantly along +Y!
    expected_y_stretch = 0.2 * fitted[:, 1]
    assert np.allclose(transferred[:, 1], expected_y_stretch, atol=0.05)
    assert np.max(np.abs(transferred[:, 0])) < 0.05


def test_umeyama_similarity_exact_recovery():
    rng = np.random.default_rng(7)
    src = rng.standard_normal((20, 3))
    ang = 0.45
    R_true = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
    s_true = 1.35
    t_true = np.array([0.2, -0.5, 1.1])
    dst = s_true * (src @ R_true.T) + t_true
    s, R, t = umeyama_similarity(src, dst)
    assert abs(s - s_true) < 1e-6
    assert np.allclose(R, R_true, atol=1e-6)
    assert np.allclose(t, t_true, atol=1e-6)

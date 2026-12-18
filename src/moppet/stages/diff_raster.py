"""Differentiable screen-space normal & soft-silhouette rasterizer (pure PyTorch, CUDA/CPU safe).

Explicitly verified coordinate convention:
  - OpenCV camera space: +X right, +Y down, +Z forward (away from camera).
  - Marigold-Normals v1.1 OpenGL camera space: +X right, +Y up, +Z toward camera.
  - Conversion: n_marigold = [n_cv_x, -n_cv_y, -n_cv_z].
"""

from __future__ import annotations

import numpy as np
import torch


def world_to_opencv_cam(
    pts_world: torch.Tensor,
    R_w2c: torch.Tensor,
    t_w2c: torch.Tensor,
) -> torch.Tensor:
    """Transform (..., 3) world coordinates to OpenCV camera coordinates."""
    return pts_world @ R_w2c.T + t_w2c


def project_opencv(
    pts_world: torch.Tensor,
    K: torch.Tensor,
    R_w2c: torch.Tensor,
    t_w2c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project (N, 3) world points to pixel (u, v) and depth z in OpenCV camera convention."""
    pts_cam = world_to_opencv_cam(pts_world, R_w2c, t_w2c)
    z = pts_cam[..., 2].clamp(min=1e-5)
    proj = pts_cam @ K.T
    uv = proj[..., :2] / z.unsqueeze(-1)
    return uv, z


def compute_vertex_normals_torch(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Differentiable area-weighted unit vertex normals (V, 3)."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = torch.linalg.cross(v1 - v0, v2 - v0, dim=-1)
    vn = torch.zeros_like(verts)
    vn.index_add_(0, faces[:, 0], fn)
    vn.index_add_(0, faces[:, 1], fn)
    vn.index_add_(0, faces[:, 2], fn)
    return torch.nn.functional.normalize(vn, dim=-1, eps=1e-8)


def world_normals_to_marigold_space(
    normals_world: torch.Tensor,
    R_w2c: torch.Tensor,
) -> torch.Tensor:
    """Convert unit world normals into Marigold-Normals v1.1 OpenGL camera space (+X right, +Y up, +Z toward camera)."""
    n_cv = normals_world @ R_w2c.T
    # Flip Y (down -> up) and Z (away -> toward camera)
    sign = torch.tensor([1.0, -1.0, -1.0], dtype=normals_world.dtype, device=normals_world.device)
    return torch.nn.functional.normalize(n_cv * sign, dim=-1, eps=1e-8)


@torch.no_grad()
def rasterize_zbuffer_np(
    verts_np: np.ndarray,
    faces_np: np.ndarray,
    K_np: np.ndarray,
    R_w2c_np: np.ndarray,
    t_w2c_np: np.ndarray,
    img_h: int,
    img_w: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact CPU z-buffered triangle rasterizer returning (face_idx [H,W], bary [H,W,3], depth [H,W]).

    Used to obtain exact forward pixel-to-face correspondence and z-buffer visibility masks
    with zero C++/CUDA compiler dependencies.
    """
    pts_cam = (verts_np @ R_w2c_np.T) + t_w2c_np[None, :]
    z = pts_cam[:, 2]
    proj = pts_cam @ K_np.T
    uv = proj[:, :2] / np.maximum(z[:, None], 1e-5)

    face_buf = np.full((img_h, img_w), -1, dtype=np.int32)
    bary_buf = np.zeros((img_h, img_w, 3), dtype=np.float32)
    depth_buf = np.full((img_h, img_w), np.inf, dtype=np.float32)

    f_uv = uv[faces_np]  # (F, 3, 2)
    f_z = z[faces_np]    # (F, 3)

    # Filter front-facing & in-view triangles
    v0x, v0y = f_uv[:, 0, 0], f_uv[:, 0, 1]
    v1x, v1y = f_uv[:, 1, 0], f_uv[:, 1, 1]
    v2x, v2y = f_uv[:, 2, 0], f_uv[:, 2, 1]

    # Signed area in OpenCV screen coords (+X right, +Y down)
    area = (v1x - v0x) * (v2y - v0y) - (v2x - v0x) * (v1y - v0y)
    in_front = (f_z[:, 0] > 1e-3) & (f_z[:, 1] > 1e-3) & (f_z[:, 2] > 1e-3) & (np.abs(area) > 1e-6)

    min_x = np.maximum(0, np.floor(np.minimum(np.minimum(v0x, v1x), v2x)).astype(np.int32))
    max_x = np.minimum(img_w - 1, np.ceil(np.maximum(np.maximum(v0x, v1x), v2x)).astype(np.int32))
    min_y = np.maximum(0, np.floor(np.minimum(np.minimum(v0y, v1y), v2y)).astype(np.int32))
    max_y = np.minimum(img_h - 1, np.ceil(np.maximum(np.maximum(v0y, v1y), v2y)).astype(np.int32))

    valid_f = np.nonzero(in_front & (min_x <= max_x) & (min_y <= max_y))[0]
    for fi in valid_f:
        x0, x1 = int(min_x[fi]), int(max_x[fi])
        y0, y1 = int(min_y[fi]), int(max_y[fi])
        xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        ax, ay = float(v0x[fi]), float(v0y[fi])
        bx, by = float(v1x[fi]), float(v1y[fi])
        cx, cy = float(v2x[fi]), float(v2y[fi])
        inv_a = 1.0 / float(area[fi])

        w0 = ((bx - gx) * (cy - gy) - (cx - gx) * (by - gy)) * inv_a
        w1 = ((cx - gx) * (ay - gy) - (ax - gx) * (cy - gy)) * inv_a
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        # Perspective-correct depth interpolation
        inv_z0, inv_z1, inv_z2 = 1.0 / float(f_z[fi, 0]), 1.0 / float(f_z[fi, 1]), 1.0 / float(f_z[fi, 2])
        inv_z = w0 * inv_z0 + w1 * inv_z1 + w2 * inv_z2
        z_pix = 1.0 / np.maximum(inv_z, 1e-8)

        sub_d = depth_buf[y0 : y1 + 1, x0 : x1 + 1]
        closer = inside & (z_pix < sub_d)
        if not np.any(closer):
            continue

        sub_d[closer] = z_pix[closer]
        face_buf[y0 : y1 + 1, x0 : x1 + 1][closer] = fi
        # Perspective-correct barycentric weights
        pc0 = (w0 * inv_z0) / np.maximum(inv_z, 1e-8)
        pc1 = (w1 * inv_z1) / np.maximum(inv_z, 1e-8)
        pc2 = 1.0 - pc0 - pc1
        sub_b = bary_buf[y0 : y1 + 1, x0 : x1 + 1]
        sub_b[closer, 0] = pc0[closer]
        sub_b[closer, 1] = pc1[closer]
        sub_b[closer, 2] = pc2[closer]

    return face_buf, bary_buf, depth_buf


def render_differentiable_marigold_normals(
    verts: torch.Tensor,
    faces: torch.Tensor,
    K: torch.Tensor,
    R_w2c: torch.Tensor,
    t_w2c: torch.Tensor,
    img_h: int,
    img_w: int,
    cached_rast: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Render differentiable Marigold-space surface normals (H, W, 3) and valid mask (H, W).

    Gradients flow cleanly through `verts` -> area-weighted vertex normals -> barycentric
    interpolation -> OpenGL camera-space normal map.
    """
    device = verts.device
    if cached_rast is None:
        f_np, b_np, _ = rasterize_zbuffer_np(
            verts.detach().cpu().numpy(),
            faces.detach().cpu().numpy(),
            K.detach().cpu().numpy(),
            R_w2c.detach().cpu().numpy(),
            t_w2c.detach().cpu().numpy(),
            img_h,
            img_w,
        )
        face_idx = torch.from_numpy(f_np).to(device=device, dtype=torch.int64)
        bary = torch.from_numpy(b_np).to(device=device, dtype=verts.dtype)
        cached_rast = (face_idx, bary)
    else:
        face_idx, bary = cached_rast

    valid = face_idx >= 0
    v_normals_w = compute_vertex_normals_torch(verts, faces)
    v_normals_m = world_normals_to_marigold_space(v_normals_w, R_w2c)

    safe_f = face_idx.clamp(min=0)
    tri_v = faces[safe_f]  # (H, W, 3)
    tri_n = v_normals_m[tri_v]  # (H, W, 3, 3)
    interp_n = (tri_n * bary.unsqueeze(-1)).sum(dim=-2)
    interp_n = torch.nn.functional.normalize(interp_n, dim=-1, eps=1e-8)
    return interp_n, valid, cached_rast


def chamfer_silhouette_loss(
    verts: torch.Tensor,
    boundary_vert_indices: torch.Tensor,
    K: torch.Tensor,
    R_w2c: torch.Tensor,
    t_w2c: torch.Tensor,
    target_contour_2d: torch.Tensor,
    img_scale: float,
    *,
    partial_skin_only: bool = False,
) -> torch.Tensor:
    """Differentiable 2D silhouette boundary loss pulling projected silhouette vertices onto target mask contour.

    When `partial_skin_only=True` (hair-bearing photos without bare-head silhouettes), matches only
    within a bounded capture radius around the exposed skin-vs-background contour so hair-occluded
    cranium/back-of-head boundaries are never distorted toward the face profile.
    """
    if len(boundary_vert_indices) == 0 or len(target_contour_2d) == 0:
        return verts.new_tensor(0.0)
    proj_uv, _ = project_opencv(verts[boundary_vert_indices], K, R_w2c, t_w2c)
    d2 = torch.cdist(proj_uv.unsqueeze(0), target_contour_2d.unsqueeze(0), p=2)[0]
    if partial_skin_only:
        max_r = max(float(img_scale) * 0.14, 18.0)
        min_t2m_all = d2.min(dim=0).values
        min_m2t_all = d2.min(dim=1).values
        t2m_sel = min_t2m_all[min_t2m_all < max_r]
        m2t_sel = min_m2t_all[min_m2t_all < (max_r * 0.72)]
        loss_t2m = t2m_sel.mean() if len(t2m_sel) >= 4 else verts.new_tensor(0.0)
        loss_m2t = m2t_sel.mean() if len(m2t_sel) >= 4 else verts.new_tensor(0.0)
        return (1.25 * loss_t2m + 0.85 * loss_m2t) / max(img_scale, 1.0)
    min_m2t = d2.min(dim=1).values.mean()
    min_t2m = d2.min(dim=0).values.mean()
    return (min_m2t + min_t2m) / max(img_scale, 1.0)

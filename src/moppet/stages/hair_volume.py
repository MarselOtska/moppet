"""Track 2: Isolated Hair-Only 3D Volume Reconstruction (TRELLIS.2 MIT O-Voxel hook + multi-view visual-hull fallback)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from moppet.core.gpu_guard import GpuGuard
from moppet.stages.nricp_wrap import load_glb_positions_and_faces


def export_isolated_hair_views(audit_views: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    """Composite each reference view against white/transparent background using SAM2 hair mask."""
    iso_dir = out_dir / "isolated_hair"
    iso_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for cam in audit_views:
        masks_dir = cam.get("masks_dir")
        if not masks_dir:
            continue
        hm_p = Path(masks_dir) / "hair.png"
        if not hm_p.exists():
            continue
        img = np.array(Image.open(cam["image_path"]).convert("RGB"))
        hm = cv2.imread(str(hm_p), cv2.IMREAD_GRAYSCALE)
        if hm is None or (hm > 127).sum() < 200:
            continue
        rgba = np.zeros((img.shape[0], img.shape[1], 4), dtype=np.uint8)
        rgba[..., :3] = img
        rgba[..., 3] = hm
        out_p = iso_dir / f"{cam['name']}_hair.png"
        Image.fromarray(rgba).save(out_p)
        saved.append(out_p)
    return saved


def carve_multiview_hair_volume_points(
    head_verts: np.ndarray,
    cameras: dict[str, dict[str, Any]],
    grid_res: int = 44,
) -> np.ndarray:
    """Reconstruct 3D outer hair surface points via multi-view visual-hull carving of hair masks.

    100% deterministic CPU fallback when TRELLIS.2 O-Voxel isn't installed or no external target mesh is supplied.
    Returns (N, 3) surface point cloud of the reconstructed 3D hair volume in world space.
    """
    h_min = head_verts.min(axis=0) - np.array([0.08, 0.09, 0.14])
    h_max = head_verts.max(axis=0) + np.array([0.08, 0.09, 0.07])
    xs = np.linspace(h_min[0], h_max[0], grid_res, dtype=np.float32)
    ys = np.linspace(h_min[1], h_max[1], grid_res, dtype=np.float32)
    zs = np.linspace(h_min[2], h_max[2], grid_res, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float64)

    occ = np.ones(len(pts), dtype=bool)
    hair_votes = np.zeros(len(pts), dtype=np.int32)
    n_views_used = 0
    for cam in cameras.values():
        masks_dir = cam.get("masks_dir")
        if not masks_dir:
            continue
        hm_p = Path(masks_dir) / "hair.png"
        if not hm_p.exists():
            continue
        hm = cv2.imread(str(hm_p), cv2.IMREAD_GRAYSCALE)
        if hm is None or (hm > 127).sum() < 200:
            continue
        fg_p = Path(masks_dir) / "head_silhouette.png"
        fg = cv2.imread(str(fg_p), cv2.IMREAD_GRAYSCALE) if fg_p.exists() else None
        ih, iw = hm.shape[:2]
        K = np.asarray(cam["K"], dtype=np.float64)
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64)

        pts_cam = (pts @ R.T) + t[None, :]
        z = pts_cam[:, 2]
        proj = pts_cam @ K.T
        u = np.rint(proj[:, 0] / np.maximum(z, 1e-5)).astype(np.int32)
        v = np.rint(proj[:, 1] / np.maximum(z, 1e-5)).astype(np.int32)
        in_b = (z > 0.05) & (u >= 0) & (u < iw) & (v >= 0) & (v < ih)
        # W-424: Treat out-of-frame as unknown (not empty) and carve against full head silhouette so behind-head hair
        # occluded by the face in the front view is preserved, while requiring >= 1 hair.png hit across views!
        sil_ok = np.ones(len(pts), dtype=bool)
        if fg is not None and fg.shape[:2] == hm.shape[:2]:
            sil_ok[in_b] = (fg[v[in_b], u[in_b]] > 100) | (hm[v[in_b], u[in_b]] > 100)
        else:
            sil_ok[in_b] = hm[v[in_b], u[in_b]] > 100
        occ &= sil_ok
        hm_hit = np.zeros(len(pts), dtype=bool)
        hm_hit[in_b] = hm[v[in_b], u[in_b]] > 100
        hair_votes += hm_hit.astype(np.int32)
        n_views_used += 1

    # Remove voxels inside or within 3mm of the bare head mesh and require at least one hair-mask observation
    if n_views_used > 0 and np.any(occ):
        from scipy.spatial import cKDTree
        head_tree = cKDTree(head_verts.astype(np.float64))
        d_head, _ = head_tree.query(pts[occ], k=1)
        occ_idx = np.nonzero(occ)[0]
        occ[occ_idx] &= (d_head > 0.003) & (hair_votes[occ_idx] >= 1)

    if n_views_used == 0 or occ.sum() < 32:
        return np.zeros((0, 3), dtype=np.float32)

    # Extract outer boundary voxels of the carved 3D occupancy grid
    vol = occ.reshape((grid_res, grid_res, grid_res))
    eroded = (
        vol
        & np.roll(vol, 1, axis=0) & np.roll(vol, -1, axis=0)
        & np.roll(vol, 1, axis=1) & np.roll(vol, -1, axis=1)
        & np.roll(vol, 1, axis=2) & np.roll(vol, -1, axis=2)
    )
    surface = vol & (~eroded)
    return pts[surface.ravel()].astype(np.float32)


def extract_target_hair_volume(
    head_verts: np.ndarray,
    cameras: dict[str, dict[str, Any]],
    out_dir: Path,
    *,
    target_volume_mesh: str | None = None,
    use_trellis2: bool = False,
) -> tuple[np.ndarray, str]:
    """Acquire 3D target hair volume point cloud via (1) supplied mesh, (2) TRELLIS.2 O-Voxel, or (3) visual-hull carving."""
    iso_paths = export_isolated_hair_views(list(cameras.values()), out_dir)

    if target_volume_mesh and Path(target_volume_mesh).exists():
        v, _ = load_glb_positions_and_faces(target_volume_mesh)
        return v.astype(np.float32), "supplied_mesh"

    if use_trellis2 and iso_paths:
        # Optional local MIT TRELLIS.2 O-Voxel hook (if installed in local Python environment on 24GB RTX 4090)
        try:
            import torch
            from trellis.pipelines import TrellisImageTo3DPipeline  # type: ignore

            if torch.cuda.is_available():
                with GpuGuard(min_free_mb=16000, policy="fail_fast"):
                    pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
                    pipe.cuda()
                    img = Image.open(iso_paths[0]).convert("RGBA")
                    outputs = pipe.run(img, seed=42)
                    mesh_out = outputs["mesh"][0]
                    verts_t = mesh_out.vertices.detach().cpu().numpy().astype(np.float32)
                    return verts_t, "trellis2_ovoxel"
        except Exception:
            pass

    carved = carve_multiview_hair_volume_points(head_verts, cameras)
    if len(carved) >= 32:
        return carved, "multiview_visual_hull"
    return np.zeros((0, 3), dtype=np.float32), "none"

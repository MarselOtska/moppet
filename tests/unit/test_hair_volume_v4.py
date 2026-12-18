"""Goal 03 Unit Tests — Soft Multi-View Hair Volume, Azimuthal Corner Carving & Volumetric Semantics (MIT)."""
from __future__ import annotations

import math
import numpy as np

from moppet.hair.canonical_scalp import CalibratedViewMask, CanonicalScalpMap
from moppet.hair.hair_engine_v3 import build_multiview_hair_volume_v3


def _make_synthetic_sphere_head_and_scalp():
    # Spherical head of radius 0.09 m at (0, 0, 1.60)
    hc = np.array([0.0, 0.0, 1.60], dtype=np.float32)
    n_lat, n_lon = 24, 36
    verts, faces = [], []
    for i in range(n_lat + 1):
        th = math.pi * i / n_lat
        for j in range(n_lon):
            ph = 2.0 * math.pi * j / n_lon
            verts.append([
                hc[0] + 0.09 * math.sin(th) * math.cos(ph),
                hc[1] + 0.09 * math.sin(th) * math.sin(ph),
                hc[2] + 0.09 * math.cos(th),
            ])
    verts = np.asarray(verts, dtype=np.float32)
    for i in range(n_lat):
        for j in range(n_lon):
            j2 = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + j2
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + j2
            faces.append([a, c, b])
            faces.append([b, c, d])
    faces = np.asarray(faces, dtype=np.int32)
    is_scalp = verts[:, 2] >= hc[2] - 0.01
    sv = verts[is_scalp]
    sn = sv - hc[None, :]
    sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-6)
    ear = np.zeros(len(verts), dtype=bool)
    scalp = CanonicalScalpMap(
        head_center=hc,
        scalp_verts_world=sv,
        scalp_normals_world=sn.astype(np.float32),
        scalp_uv=np.full((len(sv), 2), 0.5, dtype=np.float32),
        scalp_prob=np.ones(len(sv), dtype=np.float32),
        scalp_faces=np.zeros((1, 3), dtype=np.int32),
        scalp_tri_weights=np.ones((1,), dtype=np.float32),
        full_vert_is_scalp=is_scalp,
        full_face_is_scalp=np.zeros(len(faces), dtype=bool),
        uv_occupancy_grid=np.ones((32, 32), dtype=np.float32),
        uv_resolution=32,
        ear_pinna_mask=ear,
    )
    return hc, verts, faces, scalp


def test_v4_soft_volume_semantics_and_corner_carving() -> None:
    """Verify v4_soft populates all 4 volumetric semantics and carves sparse-view diagonal corners cleanly."""
    hc, verts, faces, scalp = _make_synthetic_sphere_head_and_scalp()
    W, H = 128, 128
    K = np.array([[220.0, 0.0, 64.0], [0.0, 220.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Render analytic 3-view orthogonal silhouettes of a 12cm radius spherical hair shell around the 9cm head
    views = []
    for name, yaw_d in (("front", 0.0), ("profile", 90.0), ("back", 180.0)):
        az = math.radians(yaw_d)
        c_pos = hc + 0.70 * np.array([math.sin(az), -math.cos(az), 0.0], dtype=np.float64)
        fwd = hc - c_pos; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        t = -R @ c_pos
        yy, xx = np.mgrid[0:H, 0:W]
        r_px = np.hypot(xx - 64.0, yy - 64.0)
        # Hair radius 0.12m at d=0.70m -> ~37.7 px; bare head radius 0.09m -> ~28.3 px
        hm = ((r_px <= 38.0) & (yy <= 78.0)).astype(np.float32)
        sm = ((r_px <= 28.0) & (hm < 0.5)).astype(np.float32)
        bd = np.where(r_px <= 28.3, 0.70 - np.sqrt(np.maximum(0.0, 0.09 ** 2 - (r_px * 0.70 / 220.0) ** 2)), 10.0).astype(np.float32)
        views.append(CalibratedViewMask(name, K, R, t, W, H, hm, sm, bare_depth=bd))

    vol_leg, _, _ = build_multiview_hair_volume_v3(views, verts, faces, scalp, grid_res=48, far_air_dilate_px=12, volume_mode="v3_legacy")
    vol_v4, _, _ = build_multiview_hair_volume_v3(views, verts, faces, scalp, grid_res=48, far_air_dilate_px=12, volume_mode="v4_soft")

    assert vol_v4.soft_occupancy is not None and vol_v4.soft_occupancy.shape == (48, 48, 48)
    assert vol_v4.visual_hull_upper is not None and vol_v4.visual_hull_upper.shape == (48, 48, 48)
    assert vol_v4.front_surface_mask is not None and int(vol_v4.front_surface_mask.sum()) > 100
    assert vol_v4.uncertainty_3d is not None and float(vol_v4.uncertainty_3d.max()) > 0.3
    # v4_soft must carve excess rectilinear diagonal volume compared to v3_legacy without collapsing!
    assert 0.45 * int(vol_leg.occ_hair_only.sum()) < int(vol_v4.occ_hair_only.sum()) < int(vol_leg.occ_hair_only.sum())
    assert np.isfinite(vol_v4.sdf_m).all()

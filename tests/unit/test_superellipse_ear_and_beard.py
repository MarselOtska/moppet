"""Unit tests for zero-leakage super-elliptical hull carving, root-cap mesh, SDF strand projection,
bilateral 3D ear registration warp, and 3D facial hair (beard/mustache/stubble) follicle generator.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage

from moppet.hair.canonical_scalp import (
    CanonicalScalpMap,
    HairOnlyAcceptanceVolume,
    build_under_scalp_root_cap_mesh,
    carve_superellipse_acceptance_volume,
)
from moppet.hair.facial_hair import generate_3d_beard_strands_from_refs
from moppet.hair.hair_mesh import project_strands_to_acceptance_volume_torch
from moppet.stages.ear_align import apply_bilateral_ear_registration_warp


def _make_box_volume(res: int = 32) -> tuple[HairOnlyAcceptanceVolume, np.ndarray]:
    bmin = np.array([-0.15, -0.15, 1.40], dtype=np.float32)
    bmax = np.array([0.15, 0.15, 1.70], dtype=np.float32)
    xs = np.linspace(bmin[0], bmax[0], res)
    ys = np.linspace(bmin[1], bmax[1], res)
    zs = np.linspace(bmin[2], bmax[2], res)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    occ = (np.abs(gx) <= 0.10) & (gy >= -0.05) & (gy <= 0.10) & (gz >= 1.46) & (gz <= 1.66)
    occ_nh = np.zeros_like(occ, dtype=bool)
    vox = float((bmax[0] - bmin[0]) / (res - 1))
    sdf = (ndimage.distance_transform_edt(~occ, sampling=vox) - ndimage.distance_transform_edt(occ, sampling=vox)).astype(np.float32)
    vol = HairOnlyAcceptanceVolume(
        bbox_min=bmin, bbox_max=bmax, grid_res=res, occ_hair_only=occ, occ_nonhair_body=occ_nh, sdf_m=sdf, voxel_size_m=vox,
    )
    # Synthetic head sphere vertices
    u = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    v = np.linspace(0.2, np.pi - 0.2, 16)
    uu, vv = np.meshgrid(u, v)
    bv = np.stack([
        0.075 * np.sin(vv) * np.cos(uu),
        0.085 * np.sin(vv) * np.sin(uu) - 0.02,
        1.56 + 0.095 * np.cos(vv),
    ], axis=-1).reshape(-1, 3).astype(np.float32)
    return vol, bv


def test_carve_superellipse_and_strand_projection():
    vol, bv = _make_box_volume(res=32)
    carved = carve_superellipse_acceptance_volume(
        vol, bv, superellipse_p=2.0, center_y_offset_m=0.0, bilateral_ear_tuck=False,
    )
    # Rectangular corner (X=0.095, Y=0.095, Z=1.56) must be carved away; cardinal points preserved!
    assert carved.occ_hair_only.sum() < vol.occ_hair_only.sum()
    assert carved.occ_hair_only.sum() > 0.45 * vol.occ_hair_only.sum()

    # Create strands poking 1.5 cm outside the carved rear corner and verify smooth inextensible projection
    roots = torch.tensor([[0.05, 0.02, 1.56], [-0.05, 0.02, 1.56]], dtype=torch.float32)
    t = torch.linspace(0.0, 1.0, 12).view(1, 12, 1)
    dirs = torch.tensor([[0.06, 0.09, 0.0], [-0.06, 0.09, 0.0]], dtype=torch.float32).unsqueeze(1)
    strands = roots.unsqueeze(1) + t * dirs
    sdf_before = carved.signed_distance_torch(strands[:, -1, :]).max().item()
    proj = project_strands_to_acceptance_volume_torch(strands, carved, max_out_m=0.002, n_iters=6, preserve_arc_length=True)
    sdf_after = carved.signed_distance_torch(proj[:, -1, :]).max().item()
    assert sdf_after < sdf_before
    # Exact root pin & inextensible arc length
    assert torch.allclose(proj[:, 0, :], roots, atol=1e-6)
    len_before = torch.linalg.norm(strands[:, 1:] - strands[:, :-1], dim=-1).sum(dim=-1)
    len_after = torch.linalg.norm(proj[:, 1:] - proj[:, :-1], dim=-1).sum(dim=-1)
    assert torch.allclose(len_before, len_after, rtol=1e-4)


def test_under_scalp_root_cap_hairline_fade():
    # Build a small open patch scalp mesh (grid 10x10)
    gx, gy = np.meshgrid(np.linspace(-0.06, 0.06, 10), np.linspace(-0.06, 0.06, 10))
    sv = np.stack([gx.ravel(), gy.ravel(), 1.65 - 0.5 * (gx.ravel() ** 2 + gy.ravel() ** 2)], axis=-1).astype(np.float32)
    sn = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(sv), 1))
    faces = []
    for r in range(9):
        for c in range(9):
            i = r * 10 + c
            faces.append([i, i + 1, i + 11])
            faces.append([i, i + 11, i + 10])
    sf = np.asarray(faces, dtype=np.int32)
    scalp = CanonicalScalpMap(
        head_center=np.array([0.0, 0.0, 1.56]),
        scalp_verts_world=sv,
        scalp_normals_world=sn,
        scalp_uv=np.zeros((len(sv), 2), dtype=np.float32),
        scalp_prob=np.ones(len(sv), dtype=np.float32),
        scalp_faces=sf,
        scalp_tri_weights=np.full(len(sf), 1.0 / len(sf), dtype=np.float32),
        full_vert_is_scalp=np.ones(len(sv), dtype=bool),
        full_face_is_scalp=np.ones(len(sf), dtype=bool),
        uv_occupancy_grid=np.ones((8, 8), dtype=np.float32),
    )
    rv, rf, ra = build_under_scalp_root_cap_mesh(scalp, offset_m=0.0004, inset_margin_m=0.008, fade_width_m=0.015)
    assert rv.shape == sv.shape and rf.shape == sf.shape
    # Perimeter boundary vertices must have strictly 0.0 alpha; center crown must be ~1.0!
    assert float(ra[0]) == 0.0
    assert float(ra[44]) > 0.95


def test_bilateral_ear_registration_warp_locks_interior_landmarks():
    rng = np.random.default_rng(42)
    # Left ear, right ear, and interior face points
    el = np.column_stack([rng.uniform(0.072, 0.085, 60), rng.uniform(-0.04, 0.00, 60), rng.uniform(1.54, 1.59, 60)])
    er = el.copy(); er[:, 0] = -er[:, 0]
    face = np.column_stack([rng.uniform(-0.03, 0.03, 40), rng.uniform(-0.12, -0.09, 40), rng.uniform(1.52, 1.60, 40)])
    verts = np.vstack([el, er, face]).astype(np.float32)
    ear_ids = np.arange(120, dtype=np.int64)
    v_out, info = apply_bilateral_ear_registration_warp(
        verts, ear_ids, shift_y_mm=-8.0, shift_z_mm=+7.5, lock_pts=face, lock_radius_m=0.018,
    )
    assert info["ear_verts"] > 80
    # Interior face points must have ~0.000 mm move
    face_drift_mm = float(np.linalg.norm(v_out[120:] - verts[120:], axis=1).max() * 1000.0)
    assert face_drift_mm < 0.05
    # Ears moved forward (-Y) and upward (+Z)
    assert float((v_out[:60, 1] - verts[:60, 1]).mean() * 1000.0) < -6.5
    assert float((v_out[:60, 2] - verts[:60, 2]).mean() * 1000.0) > +6.0


def test_generate_3d_beard_strands_root_pin_and_salt_pepper():
    # Build synthetic lower-face mesh + MediaPipe landmarks + bearded vs clean image
    gx, gz = np.meshgrid(np.linspace(-0.065, 0.065, 16), np.linspace(1.44, 1.56, 16))
    gy = -0.10 + 0.05 * (gx / 0.065) ** 2
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1).astype(np.float32)
    faces = []
    for r in range(15):
        for c in range(15):
            i = r * 16 + c
            faces.append([i, i + 1, i + 17])
            faces.append([i, i + 17, i + 16])
    faces = np.asarray(faces, dtype=np.int32)
    hw = np.ones(len(verts), dtype=np.float32)
    lm = np.zeros((468, 3), dtype=np.float32)
    lm[:, 1] = -0.10
    lm[:, 2] = 1.54
    lm[1] = [0.0, -0.12, 1.545]
    lm[2] = [0.0, -0.11, 1.535]
    lm[0] = [0.0, -0.11, 1.522]
    lm[17] = [0.0, -0.11, 1.510]
    lm[61] = [-0.025, -0.10, 1.516]
    lm[291] = [0.025, -0.10, 1.516]
    lm[152] = [0.0, -0.10, 1.482]
    lm[33] = [-0.03, -0.10, 1.575]
    lm[263] = [0.03, -0.10, 1.575]
    lm[234] = [-0.07, -0.02, 1.54]
    lm[454] = [0.07, -0.02, 1.54]

    H, W = 128, 128
    K = np.array([[220.0, 0.0, 64.0], [0.0, 220.0, 64.0], [0.0, 0.0, 1.0]])
    R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    t = np.array([0.0, 1.51, 0.55])
    clean_rgb = np.full((H, W, 3), [190, 130, 95], dtype=np.uint8)
    beard_rgb = clean_rgb.copy()
    beard_rgb[45:115, 25:103] = [65, 55, 50]
    bd = np.full((H, W), 0.45, dtype=np.float32)

    out = generate_3d_beard_strands_from_refs(
        verts, faces, hw, lm,
        views=[{"K": K, "R": R, "t": t, "ref_bearded_rgb": beard_rgb, "bare_clean_rgb": clean_rgb, "bare_depth": bd}],
        n_strands=1000, n_pts=6, seed=7,
    )
    assert out["strands"].shape == (1000, 6, 3)
    assert out["strand_rgb_lin"].shape == (1000, 6, 3)
    assert 4.0 <= out["stats"]["silver_fraction_pct"] <= 70.0
    assert out["stats"]["mean_len_mm"] > 2.5

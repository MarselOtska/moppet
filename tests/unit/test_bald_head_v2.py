"""Unit tests for the rolled-in bald-head v2 pipeline improvements (Phases 1-5)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import trimesh

from moppet.eval.bald_qa import compute_skin_lab_metrics, draw_pill_label
from moppet.fit3d.back_cam import _build_back_camera, calibrate_back_camera
from moppet.fit3d.body_cam import _sil
from moppet.fit3d.neck_shoulder_fit import fit_neck_shoulders_to_front
from moppet.fit3d.profile_cam import build_orbit_camera, solve_profile_camera
from moppet.schema import FaceFitParams, IngestAudit, SkinParams
from moppet.skin.albedo_finish import finish_bald_skin_albedo, smooth_roughness_across_coverage
from moppet.skin.mask_refine import _fit_lab_gaussian, refine_single_view_masks
from moppet.stages.ingest import detect_facial_hair


def _make_synthetic_head_body():
    """Build a lightweight synthetic head + neck + shoulders mesh in MPFB2 Z-up coords (meters)."""
    # Head ellipsoid centered at (0, -0.02, 1.60) with subtle anterior nose bump
    head = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    hv = np.asarray(head.vertices, dtype=np.float64)
    hv[:, 0] *= 0.082
    hv[:, 1] *= 0.098
    hv[:, 2] *= 0.115
    # Add prominent nose bridge/tip bump on -Y front midline so yaw & silhouette are strongly observable
    nose_w = np.exp(-((hv[:, 0] / 0.018) ** 2 + ((hv[:, 2] + 0.005) / 0.028) ** 2)) * (hv[:, 1] < -0.05)
    hv[:, 1] -= 0.028 * nose_w
    hv += np.array([0.0, -0.02, 1.60])
    hf = np.asarray(head.faces, dtype=np.int64)

    # Neck cylinder from z=1.38 to z=1.50, radius 0.052m
    neck = trimesh.creation.cylinder(radius=0.052, height=0.14, sections=24)
    nv = np.asarray(neck.vertices, dtype=np.float64) + np.array([0.0, -0.03, 1.44])
    nf = np.asarray(neck.faces, dtype=np.int64) + len(hv)

    # Shoulders wide ellipsoid centered at (0, -0.03, 1.32)
    sh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    sv = np.asarray(sh.vertices, dtype=np.float64)
    sv[:, 0] *= 0.20
    sv[:, 1] *= 0.095
    sv[:, 2] *= 0.085
    sv += np.array([0.0, -0.03, 1.33])
    sf = np.asarray(sh.faces, dtype=np.int64) + len(hv) + len(nv)

    V = np.vstack([hv, nv, sv])
    F = np.vstack([hf, nf, sf])
    hw = np.zeros(len(V), dtype=np.float64)
    hw[: len(hv)] = 1.0
    # Smooth neck transition only at top of neck (still < 0.5)
    hw[len(hv) : len(hv) + len(nv)] = np.clip((nv[:, 2] - 1.47) / 0.04, 0.0, 0.35)

    # Synthetic 478-landmark map anchored to exact head face centroids near anatomical positions
    tri_c = V[F[: len(hf)]].mean(axis=1)

    def _nearest_tri(pt):
        return int(np.argmin(np.linalg.norm(tri_c - np.asarray(pt)[None, :], axis=1)))

    face_idx = np.zeros(478, dtype=np.int64)
    anchors = {
        10: [0.0, -0.095, 1.685],   # forehead
        4: [0.0, -0.142, 1.595],    # nose tip
        2: [0.0, -0.125, 1.575],    # nose base
        13: [0.0, -0.118, 1.552],   # upper lip
        152: [0.0, -0.105, 1.490],  # chin
        33: [-0.044, -0.098, 1.612],
        133: [-0.016, -0.108, 1.612],
        61: [-0.025, -0.108, 1.550],
        70: [-0.046, -0.096, 1.632],
        46: [-0.048, -0.094, 1.624],
        105: [-0.030, -0.104, 1.636],
        129: [-0.018, -0.114, 1.580],
        172: [-0.046, -0.068, 1.525],
        234: [-0.078, -0.032, 1.595],
        263: [0.044, -0.098, 1.612],
        362: [0.016, -0.108, 1.612],
        291: [0.025, -0.108, 1.550],
        300: [0.046, -0.096, 1.632],
        276: [0.048, -0.094, 1.624],
        334: [0.030, -0.104, 1.636],
        358: [0.018, -0.114, 1.580],
        454: [0.078, -0.032, 1.595],
    }
    default_f = _nearest_tri([0.0, -0.115, 1.60])
    face_idx[:] = default_f
    for k, pt in anchors.items():
        face_idx[k] = _nearest_tri(pt)
    bary = np.full((478, 3), 1.0 / 3.0, dtype=np.float64)
    lmap = {"count": 478, "face_idx": face_idx.tolist(), "bary": bary.tolist()}
    return V, F, hw, lmap


def test_schema_bald_head_v2_defaults_and_bounds():
    fp = FaceFitParams()
    sp = SkinParams()
    ia = IngestAudit(refs_dir=".")
    assert fp.solve_profile_camera is True
    assert fp.fit_neck_shoulders is True
    assert fp.neck_tee_allowance_mm == 3.5
    assert fp.nose_tip_drop_mm == 0.0
    assert fp.nose_width_mm == 0.0
    assert sp.refine_masks_with_geometry is True
    assert sp.enable_bald_finish is True
    assert sp.smooth_roughness_hairline is True
    assert len(sp.detail_band_gains) == 4
    assert ia.has_beard is False
    assert ia.beard_score == 0.0
    assert ia.facial_hair_regions == []


def test_solve_profile_camera_recovers_non90_yaw_and_roll():
    V, F, hw, lmap = _make_synthetic_head_body()
    W, H = 512, 512
    f = 1024.0
    hc = V[hw > 0.4].mean(axis=0)
    # Ground-truth near-profile camera at yaw=56 deg, elev=3 deg, roll=5.5 deg
    R_gt, t_gt = build_orbit_camera(hc, side=1.0, yaw_deg=56.0, elev_deg=3.0, roll_deg=5.5, dist_m=0.82, shift_x=0.004, shift_y=-0.003)
    K = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)

    sil_gt = _sil(V, F, K, R_gt, t_gt, H, W)
    lm_f = np.asarray(lmap["face_idx"], dtype=np.int64)
    lm_b = np.asarray(lmap["bary"], dtype=np.float64)
    L3 = (V[F[lm_f]] * lm_b[:, :, None]).sum(axis=1)
    pc = L3 @ R_gt.T + t_gt
    lm_2d = np.stack([f * pc[:, 0] / pc[:, 2] + W * 0.5, f * pc[:, 1] / pc[:, 2] + H * 0.5], axis=1)

    # Deliberately wrong canonical 90 deg init camera
    R_init, t_init = build_orbit_camera(hc, side=1.0, yaw_deg=90.0, elev_deg=0.0, roll_deg=0.0, dist_m=0.90, shift_x=0.0, shift_y=0.0)
    init_cam = {"K": K.tolist(), "R": R_init.tolist(), "t": t_init.tolist(), "kind": "profile_left", "method": "profile_calibrated"}

    sol = solve_profile_camera(
        V, F, hw, lmap,
        width=W, height=H, landmarks_2d=lm_2d, fg_mask=sil_gt, skin_mask=sil_gt, init_cam=init_cam,
    )
    assert sol is not None
    assert abs(sol["solve"]["yaw_deg"] - 56.0) < 2.5, f"yaw={sol['solve']['yaw_deg']}"
    assert abs(sol["solve"]["roll_deg"] - 5.5) < 2.0, f"roll={sol['solve']['roll_deg']}"
    assert sol["suggested_kind"] == "three_quarter_left"


def test_fit_neck_shoulders_widens_neck_freezing_head_and_respecting_hair_curtain():
    V, F, hw, lmap = _make_synthetic_head_body()
    W, H = 512, 512
    f = 1024.0
    hc = V[hw > 0.4].mean(axis=0)
    R_f, t_f = build_orbit_camera(hc, side=1.0, yaw_deg=0.0, elev_deg=0.0, roll_deg=0.0, dist_m=0.95, shift_x=0.0, shift_y=-0.03)
    K = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    front_cam = {"K": K.tolist(), "R": R_f.tolist(), "t": t_f.tolist(), "width": W, "height": H, "kind": "front"}

    # Ground-truth wider male neck (+24% wider below head)
    V_gt = V.copy()
    w_body = 1.0 - np.clip((hw - 0.2) / 0.5, 0.0, 1.0)
    V_gt[:, 0] *= 1.0 + 0.24 * w_body
    sil_gt = _sil(V_gt, F, K, R_f, t_f, H, W)
    # Top 75% skin, bottom 25% shirt
    skin_gt = sil_gt.copy()
    skin_gt[int(0.75 * H) :, :] = False
    shirt_gt = sil_gt & (~skin_gt)

    V_fit, hw_bake, field, rep = fit_neck_shoulders_to_front(
        V, F, hw, lmap, front_cam,
        skin_mask=skin_gt, hair_mask=np.zeros_like(sil_gt), shirt_mask=shirt_gt, fg_mask=sil_gt,
        tee_mm=0.0, iters=25,
    )
    assert not rep.get("skipped")
    assert rep["head_max_move_mm"] < 1e-4, "Head vertices (hw>0.7) must stay strictly frozen!"
    assert rep["neck_width_mm_before_after"][1] > rep["neck_width_mm_before_after"][0] + 10.0
    assert rep["front_below_chin_iou_after"] > rep["front_below_chin_iou_before"]
    assert rep["neck_bake_verts_raised"] > 0
    assert field is not None

    # Hair-curtain safety: if a long bob covers the sides of the neck, never inflate neck into hair!
    sil_orig = _sil(V, F, K, R_f, t_f, H, W)
    hair_bob = np.zeros_like(sil_orig)
    hair_bob[int(0.40 * H) : int(0.80 * H), int(0.28 * W) : int(0.72 * W)] = True
    hair_bob &= ~sil_orig  # hanging hair curtain flanking the neck
    skin_bob = sil_orig.copy()
    skin_bob[int(0.75 * H) :, :] = False
    shirt_bob = sil_orig & (~skin_bob)
    V_bob, _, _, rep_bob = fit_neck_shoulders_to_front(
        V, F, hw, lmap, front_cam,
        skin_mask=skin_bob, hair_mask=hair_bob, shirt_mask=shirt_bob, fg_mask=sil_orig | hair_bob,
        tee_mm=0.0, iters=15,
    )
    # Neck width must NOT inflate toward the wide bob curtain
    neck_move = float(np.linalg.norm(V_bob[hw < 0.2] - V[hw < 0.2], axis=1).max() * 1000.0)
    assert neck_move < 8.0, f"Hanging bob hair inflated neck by {neck_move:.1f} mm!"


def test_mask_refine_handles_short_haired_bearded_and_long_haired_lavender():
    V, F, hw, lmap = _make_synthetic_head_body()
    W, H = 256, 256
    f = 512.0
    hc = V[hw > 0.4].mean(axis=0)
    R, t = build_orbit_camera(hc, side=1.0, yaw_deg=0.0, elev_deg=0.0, roll_deg=0.0, dist_m=0.80, shift_x=0.0, shift_y=0.0)
    K = np.array([[f, 0.0, W * 0.5], [0.0, f, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    sil = _sil(V, F, K, R, t, H, W)

    lm_f = np.asarray(lmap["face_idx"], dtype=np.int64)
    lm_b = np.asarray(lmap["bary"], dtype=np.float64)
    L3 = (V[F[lm_f]] * lm_b[:, :, None]).sum(axis=1)
    z_hairline = float(L3[10, 2]) + 0.025
    z_eye = float(0.5 * (L3[33, 2] + L3[263, 2]))
    z_brow = float(max(L3[105, 2], L3[334, 2])) + 0.006
    z_chin = float(L3[152, 2])
    y_tragus = float(0.5 * (L3[234, 1] + L3[454, 1]))
    y_temple = float(0.5 * (L3[33, 1] + L3[263, 1])) + 0.020

    # Case 1: Short-haired bearded character (warm tan skin, dark brown hair + chin stubble mislabeled as hair0)
    bgr = np.full((H, W, 3), 110, dtype=np.uint8)
    bgr[sil] = (115, 145, 190)  # warm tan BGR
    hair0 = np.zeros((H, W), dtype=bool)
    hair0[: int(0.32 * H), :] = sil[: int(0.32 * H), :]
    bgr[hair0] = (35, 42, 55)
    # Dark forehead wisp inside skin0
    wisp_patch = np.zeros((H, W), dtype=bool)
    wisp_patch[int(0.32 * H) : int(0.38 * H), int(0.45 * W) : int(0.55 * W)] = True
    wisp_patch &= sil
    bgr[wisp_patch] = (35, 42, 55)
    # Chin stubble mislabeled as hair0
    beard_patch = np.zeros((H, W), dtype=bool)
    beard_patch[int(0.60 * H) : int(0.70 * H), int(0.44 * W) : int(0.56 * W)] = True
    beard_patch &= sil
    bgr[beard_patch] = (85, 108, 142)  # stubble tone close to skin
    hair0_in = hair0 | beard_patch
    skin0_in = sil & (~hair0_in)

    lab = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    G_skin = _fit_lab_gaussian(lab[skin0_in & ~wisp_patch])
    G_hair = _fit_lab_gaussian(lab[hair0])
    assert G_skin is not None and G_hair is not None

    skin1, hair1, st1 = refine_single_view_masks(
        bgr, skin0_in, hair0_in, None, sil,
        verts=V, faces=F, K=K, R=R, t=t, G_skin=G_skin, G_hair=G_hair,
        z_hairline=z_hairline, z_brow=z_brow, z_eye=z_eye, z_side_hair=z_eye - 0.007,
        z_chin=z_chin, y_tragus=y_tragus, y_temple=y_temple, y_earfront=y_tragus - 0.012,
    )
    assert not st1["has_hanging_hair"]
    assert skin1[beard_patch].mean() > 0.80, "Beard on short-haired character should be reclaimed as skin"
    assert hair1[wisp_patch].mean() > 0.80, "Forehead wisps should move to hair"

    # Case 2: Long-haired Vela-style lavender skin + blonde bob curtain flanking jaw/neck
    bgr_v = np.full((H, W, 3), 110, dtype=np.uint8)
    bob = np.zeros((H, W), dtype=bool)
    bob[int(0.20 * H) : int(0.78 * H), int(0.18 * W) : int(0.82 * W)] = True
    fg_v = sil | bob
    bgr_v[sil] = (195, 140, 145)  # lavender BGR
    hair_v = (bob & ~sil) | (sil & (np.arange(H)[:, None] < int(0.32 * H)))
    # Blonde lock hanging across right jaw
    jaw_lock = sil & (np.arange(H)[:, None] >= int(0.55 * H)) & (np.arange(H)[:, None] <= int(0.70 * H)) & (np.arange(W)[None, :] < int(0.42 * W))
    hair_v |= jaw_lock
    bgr_v[hair_v] = (145, 200, 225)  # blonde BGR
    skin_v = sil & (~hair_v)
    lab_v = cv2.cvtColor(bgr_v.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    G_sv = _fit_lab_gaussian(lab_v[skin_v])
    G_hv = _fit_lab_gaussian(lab_v[hair_v])
    assert G_sv is not None and G_hv is not None

    skin1_v, hair1_v, st2 = refine_single_view_masks(
        bgr_v, skin_v, hair_v, None, fg_v,
        verts=V, faces=F, K=K, R=R, t=t, G_skin=G_sv, G_hair=G_hv,
        z_hairline=z_hairline, z_brow=z_brow, z_eye=z_eye, z_side_hair=z_eye - 0.007,
        z_chin=z_chin, y_tragus=y_tragus, y_temple=y_temple, y_earfront=y_tragus - 0.012,
    )
    assert st2["has_hanging_hair"], "Bob curtain off-mesh below ears must trigger has_hanging_hair"
    if np.any(jaw_lock):
        assert hair1_v[jaw_lock].mean() > 0.70, "Hanging blonde bob lock over jaw must stay hair, not skin!"


def test_bald_albedo_finish_c1_continuity_and_zero_black_gutter():
    V, F, hw, lmap = _make_synthetic_head_body()
    T = 512
    yy, xx = np.mgrid[0:T, 0:T].astype(np.float32)
    u = (xx / (T - 1) - 0.5) * 2.0
    v = (yy / (T - 1) - 0.5) * 2.0

    # Synthetic valid UV island (circular head + lower neck rectangle)
    uv_valid = (u * u + v * v) < 0.78
    uv_pos = np.zeros((T, T, 3), dtype=np.float32)
    uv_pos[..., 0] = u * 0.085
    uv_pos[..., 1] = -0.10 + 0.12 * (u * u)
    uv_pos[..., 2] = 1.60 - v * 0.13
    uv_pos[~uv_valid] = 0.0

    uv_hw = np.clip((uv_pos[..., 2] - 1.47) / 0.06, 0.0, 1.0).astype(np.float32)
    uv_hw[~uv_valid] = 0.0

    # Covered region: face below forehead hairline (v > -0.25), excluding an enclosed eye hole
    covered = uv_valid & (v > -0.25) & (np.abs(u) < 0.65)
    eye_hole = ((u - 0.18) ** 2 + (v + 0.05) ** 2) < (0.04 ** 2)
    covered &= ~eye_hole
    zone = np.zeros((T, T, 3), dtype=np.float32)
    zone[eye_hole, 2] = 1.0

    raw_srgb = np.zeros((T, T, 3), dtype=np.float32)
    raw_srgb[uv_valid] = np.array([0.74, 0.55, 0.44], dtype=np.float32)
    # Darken left cheek slightly to verify symmetry de-shadowing
    raw_srgb[covered & (u > 0.15)] *= 0.80
    # Bright specular patch on scalp edge
    raw_srgb[uv_valid & (~covered)] = np.array([0.82, 0.68, 0.58], dtype=np.float32)
    raw_srgb[eye_hole] = np.array([0.28, 0.20, 0.18], dtype=np.float32)

    out_srgb, w_om, stats = finish_bald_skin_albedo(
        raw_srgb, uv_pos, uv_hw, uv_valid, covered, zone, V, F, lmap,
        audit=None, sym_strength=0.9, mottle_strength=0.6,
    )
    assert not stats["skipped"]
    assert np.all(np.isfinite(out_srgb))
    # Zero black pixels inside valid UV island
    assert float(out_srgb[uv_valid].min()) > 0.05
    # C1 continuity: w_om must have a genuine smooth transition band in (0.1, 0.9)
    mid_band = int(((w_om > 0.1) & (w_om < 0.9) & uv_valid).sum())
    assert mid_band > 1500, f"Expected smooth C1 ramp band, got {mid_band} texels"
    # Verify roughness smoothing removes sharp hairline & hole coverage steps everywhere
    raw_rough = np.where(covered, 0.42, 0.72).astype(np.float32)
    smooth_rough = smooth_roughness_across_coverage(raw_rough, covered, 0.58, w_om=w_om)
    raw_grad = float(np.abs(np.diff(raw_rough, axis=0)).max())
    sm_grad = float(np.abs(np.diff(smooth_rough, axis=0)).max())
    assert sm_grad < raw_grad * 0.45, f"Roughness hairline gradient did not smooth: {raw_grad:.3f} -> {sm_grad:.3f}"


def test_calibrate_back_camera_fast_and_accurate():
    V, F, hw, _ = _make_synthetic_head_body()
    W, H = 512, 512
    f = 1024.0
    anchor = V[hw > 0.3].mean(axis=0)
    K_gt, R_gt, t_gt = _build_back_camera(anchor, yaw_deg=182.0, elev_deg=1.5, dist_m=0.86, shift_x=0.01, shift_y=-0.015, focal_px=f, width=W, height=H)
    fg_gt = _sil(V, F, K_gt, R_gt, t_gt, H, W)

    t0 = time.perf_counter()
    res = calibrate_back_camera(
        V, F, hw, width=W, height=H, fg_mask=fg_gt, focal_px=f, y_min_frac=0.64, init_dist_m=0.75,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Back-cam calibration should be fast (<5s), took {elapsed:.2f}s"
    assert res["calibration"]["lower_silhouette_iou"] >= 0.90, f"IoU={res['calibration']['lower_silhouette_iou']}"


def test_bald_qa_pill_labels_and_dual_delta_e():
    img = np.full((256, 256, 3), 120, dtype=np.uint8)
    before = img.copy()
    draw_pill_label(img, "50% Overlay  45°  dE 0.85")
    assert not np.array_equal(img, before)
    # Only top-left label pill should be modified
    assert np.array_equal(img[100:, :], before[100:, :])

    # High-frequency salt-and-pepper stubble noise at identical median color:
    # skin_dE_medians stays near 0 while strict per-pixel skin_med_dE is higher!
    rng = np.random.default_rng(3)
    ref = np.full((128, 128, 3), [120, 145, 185], dtype=np.uint8)
    noise = rng.integers(-22, 23, size=(128, 128, 1))
    ref_n = np.clip(ref.astype(np.int32) + noise, 0, 255).astype(np.uint8)
    ours_n = np.clip(ref.astype(np.int32) - noise, 0, 255).astype(np.uint8)
    mask = np.ones((128, 128), dtype=bool)
    m = compute_skin_lab_metrics(ref_n, ours_n, mask)
    assert m["skin_dE_medians"] < 1.2
    assert m["skin_med_dE_lowpass"] < m["skin_med_dE"]


def test_albedo_finish_zero_dark_mask_trench_on_asymmetric_cheek():
    """Regression test for Vela Marr's 'skin mask' left-cheek seam:
    when one cheek ends inside core (e.g. bordered by hanging hair) while the opposite cheek is
    covered, overlapping mirror fill + multi-band Laplacian blending must NEVER drop w_om to 0
    or carve a dark trench along the cheek boundary."""
    V, F, hw, lmap = _make_synthetic_head_body()
    T = 512
    yy, xx = np.mgrid[0:T, 0:T].astype(np.float32)
    u = (xx / (T - 1) - 0.5) * 2.0
    v = (yy / (T - 1) - 0.5) * 2.0

    uv_valid = (u * u + v * v) < 0.78
    uv_pos = np.zeros((T, T, 3), dtype=np.float32)
    uv_pos[..., 0] = u * 0.085
    uv_pos[..., 1] = -0.10 + 0.12 * (u * u)
    uv_pos[..., 2] = 1.60 - v * 0.13
    uv_pos[~uv_valid] = 0.0
    uv_hw = np.clip((uv_pos[..., 2] - 1.47) / 0.06, 0.0, 1.0).astype(np.float32)
    uv_hw[~uv_valid] = 0.0

    # Asymmetric coverage: right cheek covered to u=-0.65, left cheek stops early at u=+0.38
    covered = uv_valid & (v > -0.25) & (u > -0.65) & (u < 0.38)
    zone = np.zeros((T, T, 3), dtype=np.float32)

    # Uniform lavender skin with subtle hair-cast rim shadow right next to u=+0.38
    raw_srgb = np.zeros((T, T, 3), dtype=np.float32)
    raw_srgb[uv_valid] = np.array([0.62, 0.64, 0.78], dtype=np.float32)
    rim_shadow = covered & (u > 0.30) & (u < 0.38) & (v > -0.10) & (v < 0.35)
    raw_srgb[rim_shadow] *= 0.84

    out_srgb, w_om, stats = finish_bald_skin_albedo(
        raw_srgb, uv_pos, uv_hw, uv_valid, covered, zone, V, F, lmap,
        audit=None, sym_strength=0.9, mottle_strength=0.4,
    )
    assert not stats["skipped"]
    # Inspect the cheek transition band spanning u in [0.22, 0.52], v in [0.0, 0.25]
    band = uv_valid & (u > 0.22) & (u < 0.52) & (v > 0.0) & (v < 0.25)
    lum = 0.2126 * out_srgb[..., 0] + 0.7152 * out_srgb[..., 1] + 0.0722 * out_srgb[..., 2]
    med_face = float(np.median(lum[covered & (np.abs(u) < 0.2) & (v > 0.0) & (v < 0.25)]))
    # Must NOT have a dark trench dropping > 15% below face median anywhere across the transition!
    assert float(np.percentile(lum[band], 2)) > med_face * 0.85, (
        f"Dark skin-mask trench detected: p2={float(np.percentile(lum[band], 2)):.3f} vs med={med_face:.3f}"
    )
    # w_om must stay high (>0.8) right across the core->mirror boundary (no zero-weight trench!)
    assert float(w_om[band].min()) > 0.75, f"w_om dropped to {float(w_om[band].min()):.3f} in mirror overlap!"


def test_detect_facial_hair_bearded_vs_clean_shaven_and_shadow():
    """Verify automatic human beard detection flags bristle stubble/beard while ignoring smooth skin & jaw shadow."""
    H, W = 512, 512
    # Construct canonical MediaPipe 468 landmark coordinates centered on a 512x512 portrait
    lm = np.full((478, 2), [256.0, 256.0], dtype=np.float32)
    # Eyes (IPD ~ 140 px)
    lm[33] = [186.0, 210.0]
    lm[263] = [326.0, 210.0]
    # Forehead & brows
    for idx, pt in [
        (109, [215, 130]), (10, [256, 125]), (338, [297, 130]), (297, [315, 145]),
        (334, [310, 178]), (296, [285, 176]), (336, [268, 178]), (9, [256, 180]),
        (107, [244, 178]), (66, [227, 176]), (105, [202, 178]), (67, [197, 145]),
    ]:
        lm[idx] = pt
    # Upper cheeks (clean baseline)
    for idx, pt in [
        (116, [165, 240]), (117, [185, 238]), (118, [205, 240]), (119, [222, 242]),
        (100, [228, 255]), (126, [232, 272]), (209, [234, 285]), (49, [226, 290]),
        (205, [202, 292]), (50, [182, 285]), (123, [166, 268]),
        (345, [347, 240]), (346, [327, 238]), (347, [307, 240]), (348, [290, 242]),
        (329, [284, 255]), (355, [280, 272]), (429, [278, 285]), (279, [286, 290]),
        (425, [310, 292]), (280, [330, 285]), (352, [346, 268]),
    ]:
        lm[idx] = pt
    # Lips
    for idx, pt in [
        (61, [216, 332]), (185, [226, 326]), (40, [236, 323]), (39, [244, 322]),
        (37, [250, 321]), (0, [256, 322]), (267, [262, 321]), (269, [268, 322]),
        (270, [276, 323]), (409, [286, 326]), (291, [296, 332]), (375, [286, 342]),
        (321, [276, 347]), (405, [266, 350]), (314, [261, 351]), (17, [256, 352]),
        (84, [251, 351]), (181, [246, 350]), (91, [236, 347]), (146, [226, 342]),
    ]:
        lm[idx] = pt
    # Mustache / subnasale
    for idx, pt in [
        (2, [256, 294]), (97, [244, 296]), (98, [234, 295]), (203, [222, 302]),
        (206, [216, 312]), (216, [212, 322]), (186, [214, 328]),
        (326, [268, 296]), (327, [278, 295]), (423, [290, 302]),
        (426, [296, 312]), (436, [300, 322]), (410, [298, 328]),
    ]:
        lm[idx] = pt
    # Chin & lower jaw
    for idx, pt in [
        (152, [256, 415]), (148, [234, 410]), (176, [214, 400]), (149, [198, 386]),
        (150, [186, 370]), (136, [176, 350]), (172, [168, 328]), (58, [164, 305]),
        (132, [162, 282]), (207, [202, 320]), (187, [188, 318]), (147, [174, 310]),
        (177, [168, 302]), (215, [172, 335]), (138, [180, 352]), (135, [190, 366]),
        (169, [204, 378]), (170, [218, 388]), (140, [232, 396]), (171, [244, 402]),
        (377, [278, 410]), (400, [298, 400]), (378, [314, 386]), (379, [326, 370]),
        (365, [336, 350]), (397, [344, 328]), (288, [348, 305]), (361, [350, 282]),
        (427, [310, 320]), (411, [324, 318]), (376, [338, 310]), (401, [344, 302]),
        (435, [340, 335]), (367, [332, 352]), (364, [322, 366]), (394, [308, 378]),
        (395, [294, 388]), (369, [280, 396]), (396, [268, 402]),
    ]:
        lm[idx] = pt

    rng = np.random.default_rng(42)
    # 1. Clean-shaven skin with gentle uniform skin pore noise -> False
    clean_img = np.full((H, W, 3), [196, 152, 130], dtype=np.float32)
    clean_img += rng.normal(0.0, 2.0, size=(H, W, 1))
    clean_u8 = np.clip(clean_img, 0, 255).astype(np.uint8)
    has_b_clean, sc_clean, _ = detect_facial_hair(clean_u8, lm)
    assert has_b_clean is False and sc_clean < 0.25, f"False positive on clean face: {sc_clean}"

    # 2. Smooth uniform jaw shadow (NO bristle texture) -> False
    shadow_img = clean_img.copy()
    yy = np.arange(H)[:, None]
    shade = np.clip((yy - 340.0) / 60.0, 0.0, 1.0)
    shadow_img *= (1.0 - 0.30 * shade[..., None])
    has_b_sh, sc_sh, _ = detect_facial_hair(np.clip(shadow_img, 0, 255).astype(np.uint8), lm)
    assert has_b_sh is False, f"False positive on smooth jaw shadow: {sc_sh}"

    # 3. Bearded / salt-and-pepper bristle stubble on chin, jaw & mustache -> True
    beard_img = clean_img.copy()
    beard_band = (yy >= 295) & (yy <= 415) & (np.abs(np.arange(W)[None, :] - 256) < 96)
    bristle = rng.normal(-48.0, 34.0, size=(H, W, 1))
    beard_img = np.where(beard_band[..., None], beard_img + bristle, beard_img)
    has_b_beard, sc_beard, regs = detect_facial_hair(np.clip(beard_img, 0, 255).astype(np.uint8), lm)
    assert has_b_beard is True and sc_beard >= 0.50, f"Missed beard: score={sc_beard}, regs={regs}"
    assert "chin" in regs

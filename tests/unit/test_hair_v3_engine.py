"""Unit tests for Moppet Hair Engine v3 (`hair_engine_v3`, adaptive Cosserat calibration, & upgraded `HairMotionNetV2`)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from moppet.hair.admm_cosserat_rod import calibrate_cosserat_config_for_hairstyle
from moppet.hair.canonical_scalp import CalibratedViewMask, CanonicalScalpMap
from moppet.hair.hair_engine_v3 import (
    HairstyleAnalysis,
    analyze_hairstyle_geometry,
    bake_multiview_strand_albedo_v3,
    build_multiview_hair_volume_v3,
    expand_4layer_salon_strands_v3,
    extract_dog_gabor_orientation,
)
from moppet.hair.motion_v2 import (
    HairMotionNetV2,
    load_motion_v2_weights,
    save_motion_v2_weights,
)
from moppet.hair.scalp_rectified_flow import (
    FollicleForwardDecoder,
    ScalpFieldVariationalEncoder,
    ScalpRectifiedFlowUNet,
    ScalpUVConditioner,
    SmoothStrandDeformField,
    build_follicle_local_frames,
    build_joint_guide_families,
    coarse_latent_consistency_loss,
    compute_follicle_validity_priors,
    compute_strand_supervision_losses,
    compute_total_safehair_objective,
    export_ue_groom_alembic,
    jump_flood_nearest_fill,
    rasterize_strands_to_scalp_uv_field,
    rectified_flow_velocity_loss,
    sample_logit_normal_timesteps,
    sample_scalp_rectified_flow,
)
from moppet.hair.spectral_pca_prior import (
    CoarseFineHairPriorNet,
    build_procedural_spectral_pca_basis,
    decode_spectral_pca_strands,
    directed_strand_orientation_loss,
    encode_strands_to_spectral_pca,
    extract_hair_conditioning_maps,
    normalized_relative_depth_loss,
    progressive_pca_active_components,
    upsample_uv_strands_similarity_aware,
)


def _make_sphere_head_and_scalp(n_lat: int = 18, n_lon: int = 24, radius: float = 0.095) -> tuple[np.ndarray, np.ndarray, CanonicalScalpMap]:
    hc = np.array([0.0, 0.0, 1.55], dtype=np.float32)
    verts, faces = [], []
    for i in range(n_lat):
        th = math.pi * (i + 0.5) / n_lat
        for j in range(n_lon):
            ph = 2.0 * math.pi * j / n_lon
            verts.append([
                hc[0] + radius * math.sin(th) * math.cos(ph),
                hc[1] + radius * math.sin(th) * math.sin(ph),
                hc[2] + radius * math.cos(th),
            ])
    verts_np = np.asarray(verts, dtype=np.float32)
    for i in range(n_lat - 1):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            faces.append([a, c, b])
            faces.append([b, c, d])
    faces_np = np.asarray(faces, dtype=np.int32)
    is_scalp = (verts_np[:, 2] > hc[2] + 0.015) | ((verts_np[:, 1] > hc[1] + 0.02) & (verts_np[:, 2] > hc[2] - 0.03))
    ear_mask = (np.abs(verts_np[:, 0]) > radius * 0.85) & (np.abs(verts_np[:, 2] - hc[2]) < 0.025) & (np.abs(verts_np[:, 1]) < 0.025)
    is_scalp = is_scalp & (~ear_mask)
    s_idx = np.nonzero(is_scalp)[0]
    sv = verts_np[s_idx]
    sn = sv - hc[None, :]
    sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-6)
    o2n = np.full(len(verts_np), -1, dtype=np.int32)
    o2n[s_idx] = np.arange(len(s_idx), dtype=np.int32)
    sf_m = np.all(is_scalp[faces_np], axis=1)
    sf = o2n[faces_np[sf_m]].astype(np.int32)
    tw = np.full(len(sf), 1.0 / max(len(sf), 1), dtype=np.float32)
    uv = np.clip(0.5 + 0.4 * (sv[:, :2] / radius), 0.05, 0.95).astype(np.float32)
    scalp = CanonicalScalpMap(
        head_center=hc,
        scalp_verts_world=sv,
        scalp_normals_world=sn.astype(np.float32),
        scalp_uv=uv,
        scalp_prob=np.ones(len(s_idx), dtype=np.float32),
        scalp_faces=sf,
        scalp_tri_weights=tw,
        full_vert_is_scalp=is_scalp,
        full_face_is_scalp=sf_m,
        uv_occupancy_grid=np.ones((32, 32), dtype=np.float32),
        uv_resolution=32,
        scalp_surface_area_cm2=520.0,
        hairline_z_front=float(hc[2] + 0.045),
        ear_pinna_mask=ear_mask,
        hairline_feather=np.ones(len(s_idx), dtype=np.float32),
        gender="female",
    )
    return verts_np, faces_np, scalp


def _make_orbit_view(name: str, hc: np.ndarray, yaw_deg: float, hair_r_px: int, hair_y_drop_px: int = 0, res: int = 128, cy_frac: float = 0.44) -> tuple[CalibratedViewMask, np.ndarray]:
    az = math.radians(yaw_deg)
    dist = 0.75
    c_pos = hc.astype(np.float64) + dist * np.array([math.sin(az), -math.cos(az), 0.0])
    fwd = hc.astype(np.float64) - c_pos; fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up); right /= np.linalg.norm(right)
    down = np.cross(fwd, right); down /= np.linalg.norm(down)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ c_pos
    K = np.array([[260.0, 0.0, res * 0.5], [0.0, 260.0, res * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    yy, xx = np.mgrid[:res, :res]
    cy = res * cy_frac + hair_y_drop_px * 0.35
    cx = res * 0.50
    hm = ((((xx - cx) / max(hair_r_px, 1)) ** 2 + ((yy - cy) / max(hair_r_px + hair_y_drop_px, 1)) ** 2) <= 1.0).astype(np.float32)
    sm = ((((xx - cx) / 22.0) ** 2 + ((yy - res * 0.56) / 24.0) ** 2) <= 1.0).astype(np.float32)
    if abs(yaw_deg) > 150.0:
        sm[:] = 0.0
    hm = np.where(sm > 0.5, 0.0, hm)
    bd = np.where((sm > 0.5) | ((((xx - cx) / 28.0) ** 2 + ((yy - res * 0.50) / 30.0) ** 2) <= 1.0), dist - 0.08, 1e6).astype(np.float32)
    rgb = np.full((res, res, 3), 120, dtype=np.uint8)
    # Draw directional hair stripe texture for DoG-Gabor
    stripes = (140 + 45 * np.sin((xx + 0.35 * yy) * 0.65)).clip(30, 240).astype(np.uint8)
    rgb[hm > 0.5, 0] = stripes[hm > 0.5]
    rgb[hm > 0.5, 1] = (stripes[hm > 0.5] * 0.92).astype(np.uint8)
    rgb[hm > 0.5, 2] = (stripes[hm > 0.5] * 0.84).astype(np.uint8)
    return CalibratedViewMask(name=name, K=K, R=R, t=t, width=res, height=res, hair_mask=hm, skin_mask=sm, bare_depth=bd), rgb


def test_dog_gabor_orientation_recovers_dominant_strand_angle() -> None:
    H, W = 128, 128
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    # Stripes running vertically (tangents along +Y: (0, 1)) -> intensity varies along X!
    pat = (128.0 + 70.0 * np.sin(2.0 * math.pi * xx / 7.0)).clip(0, 255).astype(np.uint8)
    rgb = np.stack([pat, pat, pat], axis=-1)
    mask = np.ones((H, W), dtype=np.float32)
    ori, conf = extract_dog_gabor_orientation(rgb, mask, n_orientations=24)
    assert ori.shape == (H, W, 2)
    assert conf.shape == (H, W)
    # Interior pixels should have strong confidence and tangent mostly vertical (|ty| > 0.85)
    interior = np.abs(ori[24:-24, 24:-24, 1])
    assert float(np.median(interior)) > 0.85
    assert float(np.median(conf[24:-24, 24:-24])) > 0.15


def test_multiview_hair_volume_v3_and_archetype_classification() -> None:
    verts, faces, scalp = _make_sphere_head_and_scalp()
    hc = scalp.head_center

    # Case A: short spiky style (tight halo, zero below-ear hang)
    views_s, refs_s, gx_s, cf_s = [], [], [], []
    for nm, yaw in (("front", 0.0), ("45", -35.0), ("profile", -75.0), ("back", 180.0)):
        vm, rgb = _make_orbit_view(nm, hc, yaw, hair_r_px=28, hair_y_drop_px=0, cy_frac=0.33)
        gxy, gcf = extract_dog_gabor_orientation(rgb, vm.hair_mask, n_orientations=16)
        views_s.append(vm); refs_s.append(rgb); gx_s.append(gxy); cf_s.append(gcf)
    vol_s, bsdf_s, ear_pts = build_multiview_hair_volume_v3(views_s, verts, faces, scalp, grid_res=40, far_air_dilate_px=8)
    assert vol_s.occ_hair_only.any()
    assert bsdf_s.shape == (40, 40, 40)
    assert len(ear_pts) > 0
    st_s = analyze_hairstyle_geometry(vol_s, scalp, views_s, refs_s, gx_s, cf_s, verts)
    assert st_s.archetype == "spiky_short"
    assert not st_s.has_part

    # Case B: draped style (long below-ear hang)
    views_d, refs_d, gx_d, cf_d = [], [], [], []
    for nm, yaw in (("front", 0.0), ("45", -35.0), ("profile", -75.0), ("back", 180.0)):
        vm, rgb = _make_orbit_view(nm, hc, yaw, hair_r_px=38, hair_y_drop_px=32)
        gxy, gcf = extract_dog_gabor_orientation(rgb, vm.hair_mask, n_orientations=16)
        views_d.append(vm); refs_d.append(rgb); gx_d.append(gxy); cf_d.append(gcf)
    vol_d, _, _ = build_multiview_hair_volume_v3(views_d, verts, faces, scalp, grid_res=40, far_air_dilate_px=8)
    st_d = analyze_hairstyle_geometry(vol_d, scalp, views_d, refs_d, gx_d, cf_d, verts)
    assert st_d.archetype in ("draped", "medium_layered")
    assert st_d.below_ear_hang_m > st_s.below_ear_hang_m


def test_expand_4layer_and_bake_albedo_v3_invariants() -> None:
    verts, faces, scalp = _make_sphere_head_and_scalp()
    hc = scalp.head_center
    views, refs = [], []
    for nm, yaw in (("front", 0.0), ("profile", -80.0), ("back", 180.0)):
        vm, rgb = _make_orbit_view(nm, hc, yaw, hair_r_px=36, hair_y_drop_px=18)
        views.append(vm); refs.append(rgb)
    vol, bsdf, ear_pts = build_multiview_hair_volume_v3(views, verts, faces, scalp, grid_res=32, far_air_dilate_px=8)

    # Synthetic 32 smooth outward-and-down guides pinned to scalp
    n_g, n_ctrl = 32, 6
    idx = np.linspace(0, len(scalp.scalp_verts_world) - 1, n_g, dtype=int)
    g_roots = scalp.scalp_verts_world[idx]
    g_norms = scalp.scalp_normals_world[idx]
    g_uv = scalp.scalp_uv[idx]
    ctrl = np.zeros((n_g, n_ctrl, 3), dtype=np.float32)
    for k in range(n_ctrl):
        frac = k / float(n_ctrl - 1)
        ctrl[:, k, :] = g_roots + g_norms * (0.015 * frac) + np.array([0.0, 0.0, -0.08 * frac * frac], np.float32)

    style = HairstyleAnalysis(
        archetype="draped", has_part=True, part_x_m=0.01, sweep_sign=-1.0,
        crown_loft_m=0.02, below_ear_hang_m=0.08, z_hair_min=float(hc[2] - 0.09),
        z_hair_max=float(hc[2] + 0.12), mean_shell_thickness_m=0.03, color_var_lab=15.0,
    )
    strands, c_idx, c_w, layers, meta = expand_4layer_salon_strands_v3(
        ctrl, g_roots, g_norms, g_uv, scalp, vol, bsdf, ear_pts, style,
        n_strands=512, n_eval=12, n_meso_clumps=16, seed=7,
    )
    assert strands.shape == (512, 12, 3)
    assert c_idx.shape == (512, 3)
    assert np.allclose(c_w.sum(axis=1), 1.0, atol=1e-4)
    assert set(np.unique(layers).tolist()).issubset({0, 1, 2, 3})
    assert meta["root_drift_mm"] == 0.0

    rgb_lin, binfo = bake_multiview_strand_albedo_v3(strands, views, refs, hc, strand_layer=layers, gamma_inv_cycles=0.85, seed=7)
    assert rgb_lin.shape == (512, 12, 3)
    assert float(rgb_lin.min()) >= 0.01
    assert float(rgb_lin.max()) <= 0.99
    assert "gamut_lo_lin" in binfo and "gamut_hi_lin" in binfo


def test_calibrate_cosserat_and_motion_v2_dyn_gate_compat(tmp_path: Path) -> None:
    # Short spiky hair must be calibrated stiffer with lower drag than long draped hair!
    n_g, K = 16, 12
    short_g = np.zeros((n_g, K, 3), dtype=np.float32)
    long_g = np.zeros((n_g, K, 3), dtype=np.float32)
    t_lin = np.linspace(0.0, 1.0, K, dtype=np.float32)
    short_g[:, :, 2] = 0.08 + 0.045 * t_lin[None, :]
    long_g[:, :, 2] = 0.08 - 0.22 * t_lin[None, :]
    c_spiky = calibrate_cosserat_config_for_hairstyle(short_g, archetype="spiky_short")
    c_draped = calibrate_cosserat_config_for_hairstyle(long_g, archetype="draped")
    assert c_spiky.k_bend_twist > c_draped.k_bend_twist
    assert c_spiky.drag_coeff < c_draped.drag_coeff

    # HairMotionNetV2 save/load roundtrip + legacy checkpoint (missing dyn_gate) compatibility + fail-closed check
    model = HairMotionNetV2(n_pts=12, n_modes=6, hidden_dim=32)
    ckpt_p = tmp_path / "m_v2.pt"
    save_motion_v2_weights(ckpt_p, model)
    loaded = load_motion_v2_weights(ckpt_p, device="cpu")
    assert loaded.param_count == model.param_count

    # Simulate legacy checkpoint without dyn_gate -> must still load cleanly!
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    raw["state_dict_fp16"].pop("dyn_gate.weight")
    raw["state_dict_fp16"].pop("dyn_gate.bias")
    legacy_p = tmp_path / "m_v2_legacy.pt"
    torch.save(raw, legacy_p)
    loaded_leg = load_motion_v2_weights(legacy_p, device="cpu")
    assert loaded_leg.param_count == model.param_count

    # Corrupt checkpoint missing core weights -> MUST fail closed!
    raw["state_dict_fp16"].pop("gru.weight_ih")
    bad_p = tmp_path / "m_v2_bad.pt"
    torch.save(raw, bad_p)
    with pytest.raises(RuntimeError, match="Incompatible HairMotionNetV2"):
        load_motion_v2_weights(bad_p, device="cpu")


def test_spectral_pca_prior_conditioning_coarse_fine_and_losses() -> None:
    # 1. Conditioning maps: [orientation, seg (1/0.5/0), depth, signed direction]
    H, W = 128, 128
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    stripes = (128.0 + 60.0 * np.sin(2.0 * math.pi * xx / 8.0)).clip(0, 255).astype(np.uint8)
    rgb = np.stack([stripes, stripes, stripes], axis=-1)
    hm = ((((xx - 64.0) / 36.0) ** 2 + ((yy - 46.0) / 32.0) ** 2) <= 1.0).astype(np.float32)
    bm = ((((xx - 64.0) / 40.0) ** 2 + ((yy - 68.0) / 48.0) ** 2) <= 1.0).astype(np.float32)
    depth = (0.75 + 0.12 * (yy / H)).astype(np.float32)

    cmap = extract_hair_conditioning_maps(rgb, hm, bm, depth, head_center_px=(64.0, 56.0), out_size=128)
    enc_t = cmap.to_encoder_tensor(include_direction=False)
    enc_t5 = cmap.to_encoder_tensor(include_direction=True)
    assert enc_t.shape == (3, 128, 128)
    assert enc_t5.shape == (5, 128, 128)
    # Hair pixels must have seg=1.0, body-only pixels must have seg=0.5, background=0.0
    assert float(cmap.seg_map[hm > 0.5].min()) >= 0.99
    body_only = (bm > 0.5) & (hm < 0.5)
    assert np.allclose(cmap.seg_map[body_only], 0.5, atol=1e-4)
    assert float(cmap.seg_map[(bm < 0.5) & (hm < 0.5)].max()) == 0.0
    # Signed direction below crown should point predominantly downward (+Y)
    lower_hair = (hm > 0.5) & (yy > 56.0)
    assert float(np.median(cmap.direction_map[lower_hair, 1])) > 0.7

    # 2. Clean-room rFFT Spectral PCA basis (1..10 coarse / 11..64 fine) roundtrip accuracy
    basis = build_procedural_spectral_pca_basis(n_points=32, n_coarse=10, n_fine=54, n_synthetic_strands=480, seed=11)
    assert basis.basis_spec.shape[0] == 64
    t = torch.linspace(1.0 / 31.0, 1.0, 31)
    sample_local = torch.stack([
        0.04 * t + 0.008 * torch.sin(4.0 * math.pi * t),
        0.02 * (t ** 2),
        -0.22 * t,
    ], dim=-1).unsqueeze(0)
    c64 = encode_strands_to_spectral_pca(sample_local, basis, n_components=64)
    rec_c10 = decode_spectral_pca_strands(c64, basis, n_active_components=10)[:, 1:, :]
    rec_c64 = decode_spectral_pca_strands(c64, basis, n_active_components=64)[:, 1:, :]
    err10 = float((rec_c10 - sample_local).abs().mean())
    err64 = float((rec_c64 - sample_local).abs().mean())
    assert err64 < err10 and err64 < 0.004

    # 3. Dual-Branch Coarse/Fine ViT + Learned-UV Decoder (PCA 1..10 + Baldness Map & Fine PCA 11..64)
    net = CoarseFineHairPriorNet(in_channels=3, embed_dim=64, num_heads=4, num_blocks=1, uv_size=16, n_coarse=10, n_fine=54, decoder_ch=48, zero_init_fine=True)
    fg_t = torch.from_numpy(cmap.attention_fg)[None, None]
    pred = net(enc_t.unsqueeze(0), fg_mask=fg_t)
    assert pred.pca_coarse.shape == (1, 10, 16, 16)
    assert pred.pca_fine.shape == (1, 54, 16, 16)
    assert pred.pca_full.shape == (1, 64, 16, 16)
    assert pred.baldness_map.shape == (1, 1, 16, 16)
    assert float(pred.baldness_map.detach().min()) >= 0.0 and float(pred.baldness_map.detach().max()) <= 1.0
    # Zero-initialized fine head starts strictly at zero delta over coarse prior
    assert float(pred.pca_fine.detach().abs().max()) < 1e-6

    # 4. Decode UV grid -> Similarity-Aware Part-Preserving UV Upsampling + Gradient Flow
    roots_lo = torch.zeros((1, 16 * 16, 3))
    strands_lo = decode_spectral_pca_strands(pred.pca_full, basis, roots=roots_lo, scale_map=pred.scale_map, n_active_components=64)
    assert strands_lo.shape == (1, 256, 32, 3)
    strands_uv_local = (strands_lo[:, :, 1:, :] - strands_lo[:, :, :1, :]).reshape(1, 16, 16, 31, 3)
    roots_hi = torch.zeros((1, 32, 32, 3))
    st_hi, bald_hi, act_hi = upsample_uv_strands_similarity_aware(strands_uv_local, roots_hi, pred.baldness_map, baldness_threshold=0.2)
    assert st_hi.shape == (1, 32, 32, 32, 3)
    assert bald_hi.shape == (1, 1, 32, 32)
    assert act_hi.shape == (1, 32, 32)

    # Verify progressive unfreezing schedule and differentiable projection losses
    assert progressive_pca_active_components(0, coarse_warmup_steps=50) == 10
    assert progressive_pca_active_components(500, coarse_warmup_steps=50, unfreeze_every=5) == 64
    p_dir = torch.zeros((1, 32, 32, 2), requires_grad=True)
    gt_dir = torch.tensor([0.0, 1.0]).view(1, 1, 1, 2).expand(1, 32, 32, 2)
    m_32 = torch.ones((1, 32, 32))
    l_dir = directed_strand_orientation_loss(p_dir + torch.tensor([0.0, -1.0]), gt_dir, m_32)
    l_same = directed_strand_orientation_loss(torch.tensor([0.0, 1.0]).view(1, 1, 1, 2).expand(1, 32, 32, 2), gt_dir, m_32)
    assert float(l_dir.detach()) > 1.9 and float(l_same.detach()) < 1e-5
    p_dep = torch.linspace(0.2, 0.9, 32 * 32).reshape(1, 32, 32).requires_grad_(True)
    l_dep = normalized_relative_depth_loss(p_dep, torch.zeros((1, 32, 32)), m_32)
    (l_dir + l_dep + st_hi.pow(2).mean()).backward()
    assert p_dir.grad is not None and p_dep.grad is not None
    assert net.coarse_pca_head[0].weight.grad is not None
    assert net.fine_pca_out.weight.grad is not None


def test_scalp_rectified_flow_follicle_decoder_deform_and_ue5_abc_export(tmp_path: Path) -> None:
    # 1. GPU/CPU Jump-Flooding nearest_fill propagates visible features across occluded UV texels
    feat = torch.zeros((1, 4, 16, 16), dtype=torch.float32)
    vis = torch.zeros((1, 1, 16, 16), dtype=torch.bool)
    feat[0, :, 2, 2] = torch.tensor([1.0, 2.0, 3.0, 4.0])
    feat[0, :, 13, 13] = torch.tensor([9.0, 8.0, 7.0, 6.0])
    vis[0, 0, 2, 2] = True
    vis[0, 0, 13, 13] = True
    filled = jump_flood_nearest_fill(feat, vis)
    assert torch.allclose(filled[0, :, 0, 0], torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.allclose(filled[0, :, 15, 15], torch.tensor([9.0, 8.0, 7.0, 6.0]))

    # 2. Scalp-UV Image Conditioning -> Rectified Flow UNet -> Latent Scalp Field Z
    G = 16
    ys, xs = torch.meshgrid(torch.linspace(-0.08, 0.08, G), torch.linspace(-0.08, 0.08, G), indexing="ij")
    grid_pos = torch.stack([xs, ys, torch.full_like(xs, 1.62)], dim=-1)
    grid_nrm = torch.stack([xs * 3.0, ys * 3.0, torch.ones_like(xs)], dim=-1)
    grid_mask = (xs.pow(2) + ys.pow(2)) <= (0.075 ** 2)
    cond_net = ScalpUVConditioner(grid_pos, grid_nrm, grid_mask, in_ch=3, feat_dim=32, pe_freqs=3)

    img = torch.rand((1, 3, 128, 128))
    K = torch.tensor([[[180.0, 0.0, 64.0], [0.0, 180.0, 64.0], [0.0, 0.0, 1.0]]])
    R = torch.eye(3).unsqueeze(0)
    t = torch.tensor([[0.0, -1.60, 0.70]])
    c_dict = cond_net(img, K, R, t)
    assert c_dict["cond"].shape == (1, cond_net.out_channels, G, G)
    assert c_dict["cam"].shape == (1, 16)

    flow = ScalpRectifiedFlowUNet(latent_ch=16, cond_in_ch=cond_net.out_channels, cls_dim=32, ctx_dim=32, cam_dim=16, base_ch=32)
    z0 = torch.randn((1, 16, G, G))
    z1 = torch.randn((1, 16, G, G))
    t_rf = torch.tensor([0.5])
    v_pred = flow(0.5 * z0 + 0.5 * z1, t_rf, cond=c_dict["cond"], cls_tok=c_dict["cls"], tokens=c_dict["tokens"], cam=c_dict["cam"])
    l_rf = rectified_flow_velocity_loss(v_pred, z0, z1, cond_net.uv_mask)
    assert float(l_rf.detach()) >= 0.0
    z_samp = sample_scalp_rectified_flow(flow, z0, cond_dict=c_dict, n_steps=4, uv_mask=cond_net.uv_mask)
    assert z_samp.shape == (1, 16, G, G)

    # 3. Stage-1 Rasterize Strands -> ScalpFieldVariationalEncoder + Follicle Forward Decoder (Eq. 6-10!)
    dec = FollicleForwardDecoder(latent_ch=16, n_points=12, hidden_dim=64, n_layers=2, pe_freqs=4, desc_dim=2)
    fol_uv = torch.rand((32, 2))
    fol_pos = torch.stack([torch.linspace(-0.06, 0.06, 32), torch.zeros(32), torch.full((32,), 1.62)], dim=-1)
    fol_nrm = torch.tensor([0.0, 0.0, 1.0]).expand(32, 3)
    groom = dec(z_samp.requires_grad_(True), fol_uv, fol_pos, fol_nrm)
    assert groom.strands.shape == (1, 32, 12, 3)
    assert groom.export_descriptors.shape == (1, 32, 2)
    # Exact 0.0 mm root pinning via forward integration!
    assert torch.allclose(groom.strands[0, :, 0, :], fol_pos, atol=1e-6)
    assert torch.allclose(groom.length_weights.sum(dim=-1), torch.ones((1, 32)), atol=1e-5)

    # Verify Stage-1 UV rasterization + Variational Field Encoder + full Eq. (10) objective!
    gt_occ = torch.ones((1, 32), dtype=torch.bool)
    gt_strands = groom.strands.detach()
    raw_uv = rasterize_strands_to_scalp_uv_field(gt_occ, gt_strands, fol_uv, grid_mask, fol_frames=build_follicle_local_frames(fol_nrm))
    assert raw_uv.shape == (1, 4 * 12 - 1, G, G)
    field_enc = ScalpFieldVariationalEncoder(in_ch=raw_uv.shape[1], latent_ch=16, hidden_ch=32, n_blocks=2)
    mu_z, lv_z = field_enc(raw_uv)
    z1_ae = field_enc.reparameterize(mu_z, lv_z)
    l_kl = field_enc.kl_divergence(mu_z, lv_z, cond_net.uv_mask)
    t_ln = sample_logit_normal_timesteps(1, device="cpu")
    assert 0.0 < float(t_ln[0]) < 1.0
    l_coarse = coarse_latent_consistency_loss(z1_ae, z1, cond_net.uv_mask, pool_stride=4)
    st_losses = compute_strand_supervision_losses(groom, gt_occ, gt_strands)
    priors = compute_follicle_validity_priors(groom, fol_nrm)
    l_tot = compute_total_safehair_objective(l_rf=l_rf, strand_losses=st_losses, valid_losses=priors) + 0.01 * l_kl + 0.05 * l_coarse
    l_tot.backward()
    assert flow.d1.conv1.weight.grad is not None and field_enc.stem.weight.grad is not None

    # 4. Smooth 3D Strand Deform Field preserves exact 0.0 mm root pinning + gradients
    st_in = groom.strands[0].detach()
    deform = SmoothStrandDeformField((-0.25, -0.25, 1.20), (0.25, 0.25, 1.85), disp_grid=(6, 6, 6), len_grid=(4, 4, 4))
    with torch.no_grad():
        deform.D.fill_(0.015)
        deform.lam.fill_(0.05)
    st_def = deform(st_in)
    assert torch.allclose(st_def[:, 0, :], st_in[:, 0, :], atol=1e-6)
    assert float((st_def[:, -1, :] - st_in[:, -1, :]).detach().abs().max()) > 0.005
    tv_d, tv_l = deform.smoothness_loss()
    (st_def.pow(2).mean() + tv_d + tv_l).backward()
    assert deform.D.grad is not None and deform.lam.grad is not None

    # 5. Joint Guide Families + Zero-SDK Pure-Python Unreal Engine 5 Groom Alembic (.abc Ogawa v1) Export!
    st_np = st_in.numpy()
    uv_np = fol_uv.numpy()
    g_idx, assign = build_joint_guide_families(st_np, uv_np, n_guides=8, seed=3)
    assert g_idx.shape == (8,) and assign.shape == (32,)
    abc_p = tmp_path / "test_ue5_groom.abc"
    info = export_ue_groom_alembic(abc_p, st_np[g_idx], st_np, guide_uv=uv_np[g_idx], render_uv=uv_np)
    assert abc_p.exists() and info["guide_count"] == 8 and info["render_strand_count"] == 32
    raw_bytes = abc_p.read_bytes()
    assert raw_bytes[:5] == b"Ogawa"
    assert b"AbcGeom_Curve_v2" in raw_bytes
    assert b"groom_root_uv" in raw_bytes and b"groom_guide" in raw_bytes and b"groom_color" in raw_bytes

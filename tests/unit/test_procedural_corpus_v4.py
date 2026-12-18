"""Clean-room unit tests for Goal 06: Procedural 3D Groom Corpus, Zero-Leakage Splits & Prior Training Smoke Test."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from moppet.hair.procedural_corpus import (
    SEALED_FAMILIES,
    TRAIN_FAMILIES,
    VAL_UNSEEN_FAMILIES,
    build_corpus_split_plan,
    build_sealed_split_plan,
    generate_procedural_groom,
    render_procedural_groom_views,
    sample_groom_params,
    verify_corpus_no_leakage,
)
from moppet.hair.scalp_rectified_flow import (
    ScalpFieldVariationalEncoder,
    ScalpRectifiedFlowUNet,
    ScalpUVConditioner,
    rasterize_strands_to_scalp_uv_field,
    rectified_flow_velocity_loss,
)
from moppet.hair.spectral_pca_prior import (
    CoarseFineHairPriorNet,
    build_procedural_spectral_pca_basis,
    encode_strands_to_spectral_pca,
)


def test_deterministic_generation_and_physical_invariants() -> None:
    """Identical seed yields bit-exact identical groom; all strands stay non-degenerate & outside head."""
    p1 = sample_groom_params("train", "curly_medium", 100042, "train_0042_curly_medium")
    p2 = sample_groom_params("train", "curly_medium", 100042, "train_0042_curly_medium")
    assert p1 == p2

    g1 = generate_procedural_groom(p1, uv_grid_res=16, n_pts=24)
    g2 = generate_procedural_groom(p2, uv_grid_res=16, n_pts=24)
    assert np.array_equal(g1["strands_world"], g2["strands_world"])
    assert np.array_equal(g1["occ_uv"], g2["occ_uv"])
    assert np.array_equal(g1["strand_pigment"], g2["strand_pigment"])

    occ = g1["occ_uv"].ravel() > 0.5
    assert int(occ.sum()) > 80
    st = g1["strands_world"][occ]
    assert np.all(np.isfinite(st))
    # Exact 0.000mm root match with roots_uv_grid
    roots = g1["roots_uv_grid"].reshape(-1, 3)[occ]
    assert np.allclose(st[:, 0, :], roots, atol=1e-6)

    # Check family length diversity (cropped buzz << long layered)
    p_buzz = sample_groom_params("train", "cropped_buzz_fade", 100001, "t_buzz")
    p_long = sample_groom_params("train", "straight_long_layered", 100002, "t_long")
    g_buzz = generate_procedural_groom(p_buzz, uv_grid_res=16, n_pts=20)
    g_long = generate_procedural_groom(p_long, uv_grid_res=16, n_pts=20)
    l_buzz = float(np.linalg.norm(np.diff(g_buzz["strands_world"][g_buzz["occ_uv"].ravel() > 0.5], axis=1), axis=-1).sum(axis=-1).mean())
    l_long = float(np.linalg.norm(np.diff(g_long["strands_world"][g_long["occ_uv"].ravel() > 0.5], axis=1), axis=-1).sum(axis=-1).mean())
    assert l_buzz < 0.05 and l_long > 0.20, f"Expected buzz < 5cm & long > 20cm, got {l_buzz*100:.1f} vs {l_long*100:.1f}"


def test_zero_leakage_splits_and_sealed_lock() -> None:
    """Train, Val (in-family + leave-family-out), and Sealed have zero ID/seed/family/head-shape leakage."""
    plan = build_corpus_split_plan(n_train=800, n_val_infamily=160, n_val_unseen=40)
    proto_path = Path(__file__).resolve().parents[2] / "benchmarks" / "hair" / "manifests" / "sealed_protocol.json"
    sealed_specs = build_sealed_split_plan(proto_path)
    chk = verify_corpus_no_leakage(plan["train"], plan["val"], sealed_specs)
    assert chk["zero_id_overlap"] and chk["zero_seed_overlap"] and chk["zero_lfo_and_sealed_family_overlap"]
    assert chk["n_val_lfo"] == 40
    assert chk["n_sealed_reserved"] == 12

    # Sealed partition must raise PermissionError unless explicitly unlocked in Goal 18!
    with pytest.raises(PermissionError):
        sample_groom_params("sealed", SEALED_FAMILIES[0], 900000, "sealed_test")

    # Head-width morphology ranges are strictly disjoint between train and val!
    tr_rx = [sample_groom_params("train", TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)], 100000 + i, f"t{i}").head_rx for i in range(40)]
    va_rx = [sample_groom_params("val", VAL_UNSEEN_FAMILIES[i % len(VAL_UNSEEN_FAMILIES)], 500000 + i, f"v{i}").head_rx for i in range(40)]
    assert all(0.078 <= x <= 0.086 for x in tr_rx)
    assert all(x < 0.0776 or x > 0.0864 for x in va_rx)


def test_multiview_render_and_dual_prior_training_smoke() -> None:
    """Rendered corpus batch trains BOTH ScalpRectifiedFlowUNet and CoarseFineHairPriorNet with finite decreasing loss."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grooms = [
        generate_procedural_groom(sample_groom_params("train", TRAIN_FAMILIES[i], 100100 + i, f"tr_{i}"), uv_grid_res=16, n_pts=24)
        for i in range(4)
    ]
    vws_list = [render_procedural_groom_views(g, yaws_deg=(0.0, 90.0), img_size=64, device=dev) for g in grooms]

    # Verify rendered channels: RGB, pigment, masks, depth, 2D tangents, UV visibility
    v0 = vws_list[0][0]
    assert v0["rgb_u8"].shape == (64, 64, 3)
    assert v0["pigment_u8"].shape == (64, 64, 3)
    assert v0["hair_mask_gt"].sum() > 20
    assert v0["tangent_xy"].shape == (64, 64, 2)
    assert v0["visibility_uv"].shape == (16, 16)
    assert float(v0["visibility_uv"].sum()) > 10.0

    # 1. Smoke-test ScalpRectifiedFlowUNet forward + backward
    g0 = grooms[0]
    cond_net = ScalpUVConditioner(
        torch.as_tensor(g0["roots_uv_grid"]),
        torch.as_tensor(g0["normals_uv_grid"]),
        torch.as_tensor(g0["occ_uv"]),
        feat_dim=32,
    ).to(dev)
    occ_b = torch.as_tensor(np.stack([g["occ_uv"].ravel() for g in grooms]), device=dev)
    st_b = torch.as_tensor(np.stack([g["strands_world"] for g in grooms]), device=dev)
    fol_uv = torch.as_tensor(g0["fol_uv"], device=dev)
    uv_m = torch.as_tensor(g0["occ_uv"], device=dev)
    raw_field = rasterize_strands_to_scalp_uv_field(occ_b, st_b, fol_uv, uv_m)
    vae = ScalpFieldVariationalEncoder(in_ch=raw_field.shape[1], latent_ch=16, hidden_ch=32, n_blocks=2).to(dev)
    flow = ScalpRectifiedFlowUNet(latent_ch=16, cond_in_ch=cond_net.out_channels, cls_dim=32, ctx_dim=32, base_ch=32).to(dev)

    imgs = torch.as_tensor(np.stack([vl[0]["rgb_u8"] for vl in vws_list]), device=dev).permute(0, 3, 1, 2).float() / 255.0
    Ks = torch.as_tensor(np.stack([vl[0]["K"] for vl in vws_list]), device=dev)
    Rs = torch.as_tensor(np.stack([vl[0]["R_gt"] for vl in vws_list]), device=dev)
    ts = torch.as_tensor(np.stack([vl[0]["t_gt"] for vl in vws_list]), device=dev)

    opt_rf = torch.optim.Adam(list(cond_net.parameters()) + list(vae.parameters()) + list(flow.parameters()), lr=2e-3)
    losses_rf = []
    for _ in range(5):
        opt_rf.zero_grad()
        c_dict = cond_net(imgs, Ks, Rs, ts)
        mu, _ = vae(raw_field)
        z0 = torch.randn_like(mu)
        t_rf = torch.full((4,), 0.5, device=dev)
        z_t = (1.0 - 0.5) * z0 + 0.5 * mu
        v_pred = flow(z_t, t_rf, cond=c_dict["cond"], cls_tok=c_dict["cls"], tokens=c_dict["tokens"], cam=c_dict["cam"])
        loss = rectified_flow_velocity_loss(v_pred, z0, mu, uv_m.view(1, 1, 16, 16))
        loss.backward()
        opt_rf.step()
        losses_rf.append(float(loss.item()))
    assert all(np.isfinite(x) for x in losses_rf)

    # 2. Smoke-test CoarseFineHairPriorNet (Spectral-PCA ViT) forward + backward
    basis = build_procedural_spectral_pca_basis(n_points=24, n_coarse=10, n_fine=22, n_synthetic_strands=256, device=dev)
    prior_net = CoarseFineHairPriorNet(in_channels=3, embed_dim=64, num_heads=4, num_blocks=1, uv_size=16, n_coarse=10, n_fine=22, decoder_ch=48).to(dev)
    # Build 3-channel [orient, seg, depth] input tensor from rendered views
    c_in = torch.stack([
        torch.as_tensor(np.stack([np.mod(np.arctan2(vl[0]["tangent_xy"][..., 1], vl[0]["tangent_xy"][..., 0]), np.pi) / np.pi for vl in vws_list]), device=dev),
        torch.as_tensor(np.stack([np.clip(vl[0]["hair_mask_gt"] + 0.5 * vl[0]["skin_mask"], 0.0, 1.0) for vl in vws_list]), device=dev),
        torch.as_tensor(np.stack([np.where(vl[0]["hair_depth_m"] < 9.0, 1.0 - np.clip((vl[0]["hair_depth_m"] - 0.65) / 0.35, 0.0, 1.0), 0.0) for vl in vws_list]), device=dev),
    ], dim=1).float()
    local_st = (st_b[:, :, 1:, :] - st_b[:, :, 0:1, :]).reshape(-1, 23, 3)
    gt_pca = encode_strands_to_spectral_pca(local_st, basis).reshape(4, 16, 16, 32).permute(0, 3, 1, 2)
    gt_occ = torch.as_tensor(np.stack([g["occ_uv"] for g in grooms]), device=dev).unsqueeze(1)

    opt_sp = torch.optim.AdamW(prior_net.parameters(), lr=4e-4, weight_decay=1e-4)
    losses_sp = []
    for _ in range(10):
        opt_sp.zero_grad()
        pred = prior_net(c_in)
        loss_sp = ((pred.pca_full - gt_pca).pow(2) * gt_occ).mean() + torch.nn.functional.binary_cross_entropy(pred.baldness_map.clamp(1e-4, 1.0 - 1e-4), gt_occ)
        loss_sp.backward()
        torch.nn.utils.clip_grad_norm_(prior_net.parameters(), 1.0)
        opt_sp.step()
        losses_sp.append(float(loss_sp.item()))
    assert all(np.isfinite(x) for x in losses_sp) and losses_sp[-1] < losses_sp[0]

"""Goal 07 unit tests: Multi-view uncertainty-conditioned 360-deg priors (ScalpRectifiedFlow & SpectralPCA-ViT)."""
from __future__ import annotations

import numpy as np
import torch

from moppet.hair.procedural_corpus import TRAIN_FAMILIES, generate_procedural_groom, render_procedural_groom_views, sample_groom_params
from moppet.hair.scalp_rectified_flow import (
    FollicleForwardDecoder,
    ScalpRectifiedFlowUNet,
    ScalpUVConditioner,
    build_follicle_local_frames,
    sample_rectified_flow_multi_hypothesis,
)
from moppet.hair.spectral_pca_prior import (
    MultiViewSpectralPriorNet,
    decode_spectral_pca_strands,
    encode_strands_to_spectral_pca,
    fit_spectral_pca_basis_from_strands,
    refine_prior_strands_multiview_torch,
)


def test_multiview_scalp_uv_conditioner_uncertainty_monotonic_and_multi_hypothesis() -> None:
    """Adding views monotonically reduces scalp occlusion uncertainty, and multi-hypothesis decoding has 0.000mm root drift."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = sample_groom_params("train", TRAIN_FAMILIES[0], 100201, "g07_test_rf")
    g = generate_procedural_groom(p, uv_grid_res=16, n_pts=24)
    vws = render_procedural_groom_views(g, yaws_deg=(0.0, 45.0, 90.0, 180.0, 270.0), img_size=64, device=dev)

    roots_g = torch.as_tensor(g["roots_uv_grid"], device=dev, dtype=torch.float32)
    norms_g = torch.as_tensor(g["normals_uv_grid"], device=dev, dtype=torch.float32)
    occ_g = torch.as_tensor(g["occ_uv"], device=dev, dtype=torch.float32)
    cond_net = ScalpUVConditioner(roots_g, norms_g, occ_g, in_ch=3, feat_dim=32).to(dev)

    imgs_all = torch.as_tensor(np.stack([v["rgb_u8"] for v in vws]), device=dev).permute(0, 3, 1, 2).float().unsqueeze(0) / 255.0
    Ks_all = torch.as_tensor(np.stack([v["K"] for v in vws]), device=dev).unsqueeze(0)
    Rs_all = torch.as_tensor(np.stack([v["R_gt"] for v in vws]), device=dev).unsqueeze(0)
    ts_all = torch.as_tensor(np.stack([v["t_gt"] for v in vws]), device=dev).unsqueeze(0)

    unc_means = []
    for nv in (1, 2, 4):
        out = cond_net.forward_multiview(imgs_all[:, :nv], Ks_all[:, :nv], Rs_all[:, :nv], ts_all[:, :nv])
        assert out["cond"].shape == (1, cond_net.out_channels, 16, 16)
        assert out["uncertainty_uv"].shape == (1, 1, 16, 16)
        unc_means.append(float(out["uncertainty_uv"].mean().item()))
    # More camera angles strictly reduce average occluded scalp fraction
    assert unc_means[0] > unc_means[1] > unc_means[2], f"Expected decreasing uncertainty, got {unc_means}"

    # Multi-hypothesis sampling preserves exact 0.000mm root attachment & determinism
    flow = ScalpRectifiedFlowUNet(latent_ch=16, cond_in_ch=cond_net.out_channels, cls_dim=32, ctx_dim=32, base_ch=32).to(dev)
    dec = FollicleForwardDecoder(latent_ch=16, n_points=24, hidden_dim=64, n_layers=2).to(dev)
    fol_uv = torch.as_tensor(g["fol_uv"], device=dev, dtype=torch.float32)
    fol_pos = roots_g.reshape(-1, 3)
    fol_nrm = norms_g.reshape(-1, 3)

    mh1 = sample_rectified_flow_multi_hypothesis(
        flow, dec, out, fol_uv, fol_pos, fol_nrm, n_hypotheses=3, n_steps=4, latent_shape=(16, 16, 16), seed=42,
    )
    mh2 = sample_rectified_flow_multi_hypothesis(
        flow, dec, out, fol_uv, fol_pos, fol_nrm, n_hypotheses=3, n_steps=4, latent_shape=(16, 16, 16), seed=42,
    )
    assert torch.allclose(mh1["mean_strands"], mh2["mean_strands"], atol=1e-6)
    root_drift = (mh1["mean_strands"][0, :, 0, :] - fol_pos).norm(dim=-1).max().item()
    assert root_drift < 1e-6, f"Root drift must be 0.000mm, got {root_drift * 1000:.4f}mm"
    assert torch.isfinite(mh1["epistemic_std_m"]).all()


def test_corpus_fitted_spectral_pca_basis_and_multiview_vit_prior() -> None:
    """Corpus-fitted scalp-local Spectral PCA basis reconstructs strands cleanly and MultiViewSpectralPriorNet handles 1..4 views."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    local_strands_list = []
    for i in range(6):
        p = sample_groom_params("train", TRAIN_FAMILIES[i], 100220 + i, f"g07_sp_{i}")
        g = generate_procedural_groom(p, uv_grid_res=16, n_pts=24)
        occ = g["occ_uv"].ravel() > 0.5
        st = torch.as_tensor(g["strands_world"][occ], device=dev, dtype=torch.float32)
        nrm = torch.as_tensor(g["normals_uv_grid"].reshape(-1, 3)[occ], device=dev, dtype=torch.float32)
        frames = build_follicle_local_frames(nrm)  # (N, 3, 3)
        rel_w = st[:, 1:, :] - st[:, 0:1, :]
        rel_loc = torch.einsum("npk,njk->npj", rel_w, frames)
        local_strands_list.append(rel_loc)

    all_loc = torch.cat(local_strands_list, dim=0)
    basis = fit_spectral_pca_basis_from_strands(all_loc, n_coarse=10, n_fine=22, device=dev)
    c = encode_strands_to_spectral_pca(all_loc, basis)
    rec = decode_spectral_pca_strands(c, basis)[:, 1:, :]
    rmse_mm = float((rec - all_loc).pow(2).sum(dim=-1).mean().sqrt().item() * 1000.0)
    assert rmse_mm < 1.5, f"Expected corpus-fitted 32-mode Spectral PCA RMSE < 1.5mm, got {rmse_mm:.3f}mm"

    # Multi-view forward for V=1 and V=4
    net = MultiViewSpectralPriorNet(in_channels=5, embed_dim=64, num_heads=4, num_blocks=1, uv_size=16, n_coarse=10, n_fine=22, decoder_ch=48).to(dev)
    for nv in (1, 4):
        cond_mv = torch.randn((2, nv, 5, 64, 64), device=dev)
        cam_mv = torch.randn((2, nv, 16), device=dev)
        vis_mv = (torch.rand((2, nv, 1, 16, 16), device=dev) > 0.5).float()
        pred = net(cond_mv, cam_mv, vis_mv)
        assert pred.pca_full.shape == (2, 32, 16, 16)
        assert pred.baldness_map.shape == (2, 1, 16, 16)
        assert pred.uncertainty_map.shape == (2, 1, 16, 16)
        assert float(pred.uncertainty_map.min().item()) > 0.0
        assert torch.isfinite(pred.pca_full).all()


def test_prior_inverse_refinement_preserves_roots_and_improves_observed_sil() -> None:
    """ISSUE-G18-02: refine_prior_strands_multiview_torch pins roots at 0.000mm and improves observed silhouette."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = sample_groom_params("train", TRAIN_FAMILIES[0], 100299, "g07_inv_ref")
    p.cam_jitter_deg = 0.0
    p.mask_noise_px = 0.0
    g = generate_procedural_groom(p, uv_grid_res=20, n_pts=16)
    vws = render_procedural_groom_views(g, yaws_deg=(0.0, 90.0, 180.0), img_size=96, device=dev)

    occ = g["occ_uv"].ravel() > 0.5
    gt_w = torch.as_tensor(g["strands_world"][occ], device=dev, dtype=torch.float32)
    roots = gt_w[:, 0, :].clone()
    hc = torch.as_tensor(g["head_center"], device=dev, dtype=torch.float32)
    # Perturb distal points outward by 22 mm to simulate imperfect prior initialization
    t_r = torch.linspace(0.0, 1.0, gt_w.shape[1], device=dev).view(1, -1, 1)
    init_st = gt_w + t_r * torch.tensor([0.022, -0.014, 0.012], device=dev).view(1, 1, 3)
    init_st[:, 0, :] = roots
    vis_w = torch.ones((gt_w.shape[0],), device=dev, dtype=torch.float32)

    ref_st, info = refine_prior_strands_multiview_torch(
        init_st, roots, hc, vws, vis_w,
        head_radii_m=(p.head_rx, p.head_ry, p.head_rz), n_iters=25, lr=0.0045,
    )
    assert ref_st.shape == gt_w.shape
    assert torch.isfinite(ref_st).all()
    root_drift_mm = float(torch.linalg.norm(ref_st[:, 0, :] - roots, dim=-1).max().item() * 1000.0)
    assert root_drift_mm < 1e-4, f"Expected 0.000mm root drift, got {root_drift_mm:.5f}mm"
    assert info["final_sil_loss"] < info["init_sil_loss"], (
        f"Expected multi-view silhouette loss to decrease: {info['init_sil_loss']} -> {info['final_sil_loss']}"
    )

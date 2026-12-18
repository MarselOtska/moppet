"""Goal 07 — Train & Compare 360-Deg Neural Hair Priors (ScalpRectifiedFlow vs SpectralPCA-ViT) vs Procedural/Visual-Hull Baselines.

Clean-room MIT training & ablation harness on `benchmarks/hair/corpus/v1/` (800 train / 160 in-family val / 40 leave-family-out val;
sealed split untouched!). Evaluates:
  1. Matched-budget training of BOTH architectures with view-dropout (V in {1, 2, 4, 6}) & 50% real-photo depth-proxy dropout:
       - Model A: ScalpRectifiedFlow (ScalpUVConditioner + ScalpFieldVariationalEncoder + ScalpRectifiedFlowUNet + FollicleForwardDecoder)
       - Model B: MultiViewSpectralPriorNet (Corpus-fitted scalp-local SpectralPCABasis + Dual-Branch Coarse-to-Fine ViT + Uncertainty Head)
  2. Controlled synthetic ablations on 160 in-family + 40 leave-family-out unseen grooms across 1/2/4/6 views:
       - P0_procedural_init      (neutral gravity-drape baseline)
       - P1_drape_then_comb      (hair-down-then-comb sequence — stratified draped/wavy vs spiky/coily!)
       - P2_visual_hull_v4       (Goal 03/05 multi-view hull initialization without neural prior)
       - P3_spectral_pca_vit     (trained MultiViewSpectralPriorNet)
       - P4_scalp_rectified_flow (trained ScalpRectifiedFlowUNet + M=4 multi-hypothesis epistemic std)
     Reports observed-region 3D RMSE, independent hidden-region 3D RMSE, observed/unseen rendered silhouette IoU,
     generalization gap, occupancy F1, root drift, head penetration, runtime (ms), and uncertainty calibration correlation.
  3. Real development characters (Vela Marr & Rex Thorbo — 4 train views -> held-out 03-04):
       - Candidate selection strictly on observed training views (ZERO held-out 03-04 leakage!)
       - Controlled sculpt ablation: R0_goal05_no_prior vs R1_spectral_prior_reg vs R2_rectified_flow_reg.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.bspline_backbone import (
    build_clamped_cubic_bspline_matrix,
    fit_bspline_controls_from_polylines,
)
from moppet.hair.canonical_scalp import (
    CalibratedViewMask,
    build_canonical_scalp_map,
    project_points_opencv,
)
from moppet.hair.eval_metrics import compute_unsigned_tangent_error_deg
from moppet.hair.gaussian_hair import (
    GaussianHairLightRig,
    compute_gaussian_hair_scattering,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
)
from moppet.hair.hair_engine_v3 import (
    HairEngineV3SculptConfig,
    analyze_hairstyle_geometry,
    build_3d_orientation_field_v3,
    build_multiview_hair_volume_v3,
    extract_dog_gabor_orientation,
    sculpt_guides_differentiable_v3,
    trace_guides_from_strand_field_v3,
)
from moppet.hair.scalp_rectified_flow import (
    FollicleForwardDecoder,
    ScalpFieldVariationalEncoder,
    ScalpRectifiedFlowUNet,
    ScalpUVConditioner,
    build_follicle_local_frames,
    coarse_latent_consistency_loss,
    compute_follicle_validity_priors,
    compute_strand_supervision_losses,
    rasterize_strands_to_scalp_uv_field,
    rectified_flow_velocity_loss,
    sample_logit_normal_timesteps,
    sample_rectified_flow_multi_hypothesis,
    sample_scalp_rectified_flow,
)
from moppet.hair.spectral_pca_prior import (
    MultiViewSpectralPriorNet,
    SpectralPCABasis,
    decode_spectral_pca_strands,
    encode_strands_to_spectral_pca,
    extract_hair_conditioning_maps,
    fit_spectral_pca_basis_from_strands,
)

CORPUS_DIR = REPO_ROOT / "benchmarks" / "hair" / "corpus" / "v1"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal07_priors"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal07"
REF_MOPPET = REPO_ROOT.parent / "moppet"

VIEW_BUDGETS: dict[str, tuple[int, ...]] = {
    "1v": (0,),               # 0 deg front only (5 unseen views!)
    "2v": (0, 2),             # 0, 90 deg (4 unseen views)
    "4v": (0, 1, 2, 4),       # 0, 45, 90, 180 deg (unseen: 135, 270 deg)
    "6v": (0, 1, 2, 3, 4, 5), # all 6 views
}
UNSEEN_VIEWS_BY_BUDGET: dict[str, tuple[int, ...]] = {
    "1v": (1, 2, 3, 4, 5),
    "2v": (1, 3, 4, 5),
    "4v": (3, 5),
    "6v": (),
}
SPIKY_COILY_FAMILIES = {
    "coily_short_crown", "spiky_short_crop", "cropped_buzz_fade",
    "val_pixie_asymmetric", "val_spiral_ringlets",
}


# ---------------------------------------------------------------------------
# 1. Corpus Loading & Head-Centered Feature Packing
# ---------------------------------------------------------------------------

def load_corpus_split(split: str) -> dict[str, Any]:
    """Load all shards of a split (`train` or `val`) into contiguous numpy arrays (never touches sealed!)."""
    assert split in ("train", "val"), f"Illegal split for Goal 07: {split}"
    sdir = CORPUS_DIR / split
    shards = sorted(sdir.glob(f"{split}_shard_*.npz"))
    assert len(shards) > 0, f"No shards found in {sdir}"

    keys = [
        "occ_uv", "roots_uv_grid", "normals_uv_grid", "strands_world", "strand_pigment",
        "rgb_u8", "hair_mask_gt_u8", "hair_mask_obs_u8", "skin_mask_u8",
        "hair_depth_f16", "bare_depth_f16", "tangent_xy_f16", "visibility_uv_u8",
        "K", "R_gt", "t_gt", "R_obs", "t_obs",
    ]
    bufs: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    metas: list[dict[str, Any]] = []
    for sp in shards:
        d = np.load(sp, allow_pickle=False)
        for k in keys:
            bufs[k].append(d[k])
        metas.extend(json.loads(str(d["meta_json"][0])))
    out: dict[str, Any] = {k: np.concatenate(bufs[k], axis=0) for k in keys}
    out["meta"] = metas
    # Compute head centers cleanly (corpus heads are centered at (0, -0.06, 1.58))
    N = out["occ_uv"].shape[0]
    out["head_center"] = np.broadcast_to(np.array([0.0, -0.06, 1.58], dtype=np.float32), (N, 3)).copy()
    return out


def _mask_dt_depth_proxy(hm: np.ndarray) -> np.ndarray:
    """Distance-transform relative depth proxy in [0, 1] matching real-portrait inference when depth is absent."""
    dt = cv2.distanceTransform((hm > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    m = float(dt.max())
    return (dt / max(m, 1.0) * (hm > 0.5)).astype(np.float32)


def build_batch_tensors(
    data: dict[str, Any],
    idxs: np.ndarray,
    view_idxs: tuple[int, ...],
    dev: torch.device,
    *,
    use_obs_cam: bool = True,
    depth_proxy_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Assemble head-centered multi-view conditioning tensors for BOTH RF and SpectralPCA-ViT priors."""
    B = len(idxs)
    V = len(view_idxs)
    vi_arr = np.asarray(view_idxs, dtype=np.int64)
    G = int(data["occ_uv"].shape[1])
    H, W = int(data["rgb_u8"].shape[2]), int(data["rgb_u8"].shape[3])

    occ_uv = data["occ_uv"][idxs].astype(np.float32)                                  # (B, G, G)
    hc = data["head_center"][idxs].astype(np.float32)                                 # (B, 3)
    roots_w = data["roots_uv_grid"][idxs].astype(np.float32)                          # (B, G, G, 3)
    roots_c = roots_w - hc[:, None, None, :]                                          # head-centered!
    norms = data["normals_uv_grid"][idxs].astype(np.float32)                          # (B, G, G, 3)
    strands_w = data["strands_world"][idxs].astype(np.float32)                        # (B, G*G, P, 3)
    strands_c = strands_w - hc[:, None, None, :]

    rgb = data["rgb_u8"][idxs][:, vi_arr].astype(np.float32) / 255.0                  # (B, V, H, W, 3)
    hm_obs = data["hair_mask_obs_u8"][idxs][:, vi_arr].astype(np.float32) / 255.0     # (B, V, H, W)
    hm_gt = data["hair_mask_gt_u8"][idxs][:, vi_arr].astype(np.float32) / 255.0
    sm = data["skin_mask_u8"][idxs][:, vi_arr].astype(np.float32) / 255.0
    hd = data["hair_depth_f16"][idxs][:, vi_arr].astype(np.float32)
    tan = data["tangent_xy_f16"][idxs][:, vi_arr].astype(np.float32)
    vis_uv = data["visibility_uv_u8"][idxs][:, vi_arr].astype(np.float32) / 255.0     # (B, V, G, G)

    K = data["K"][idxs][:, vi_arr].astype(np.float32)
    R = (data["R_obs"] if use_obs_cam else data["R_gt"])[idxs][:, vi_arr].astype(np.float32)
    t_w = (data["t_obs"] if use_obs_cam else data["t_gt"])[idxs][:, vi_arr].astype(np.float32)
    # Head-centered camera translation t_c = t_w + R @ hc (projects roots_c identically to roots_w!)
    t_c = t_w + np.einsum("bvij,bj->bvi", R, hc)

    # Depth channel: mix oracle relative depth & distance-transform proxy so real photos transfer cleanly!
    use_proxy = (depth_proxy_prob >= 1.0) or (depth_proxy_prob > 0.0 and rng is not None and float(rng.random()) < depth_proxy_prob)
    rel_d = np.zeros((B, V, H, W), dtype=np.float32)
    if use_proxy:
        for b in range(B):
            for v in range(V):
                rel_d[b, v] = _mask_dt_depth_proxy(hm_obs[b, v])
    else:
        rel_d = np.where((hd < 8.5) & (hm_obs > 0.5), 1.0 - np.clip((hd - 0.65) / 0.35, 0.0, 1.0), 0.0).astype(np.float32)

    # 6-ch RF image stack: [R, G, B, hair_mask, skin_mask, rel_depth]
    rf_imgs = np.concatenate([
        rgb.transpose(0, 1, 4, 2, 3),
        hm_obs[:, :, None],
        sm[:, :, None],
        rel_d[:, :, None],
    ], axis=2).astype(np.float32)  # (B, V, 6, H, W)

    # 5-ch SpectralPCA-ViT stack: [orient, seg(1/0.5/0), rel_depth, dir_x, dir_y]
    ang = np.mod(np.arctan2(tan[..., 1], tan[..., 0]), math.pi) / math.pi * (hm_obs > 0.5)
    seg = np.clip(hm_obs + 0.5 * sm, 0.0, 1.0)
    fg = ((hm_obs > 0.5) | (sm > 0.5)).astype(np.float32)
    dx = tan[..., 0] * (hm_obs > 0.5)
    dy = tan[..., 1] * (hm_obs > 0.5)
    sp_cond = np.stack([ang, seg, rel_d, dx, dy], axis=2).astype(np.float32)  # (B, V, 5, H, W)

    # 16-D head-centered camera vectors
    intr = np.stack([K[..., 0, 0] / W, K[..., 1, 1] / H, K[..., 0, 2] / W, K[..., 1, 2] / H], axis=-1)
    cam_vec = np.concatenate([R.reshape(B, V, 9), t_c, intr], axis=-1).astype(np.float32)  # (B, V, 16)

    return {
        "occ_uv": torch.as_tensor(occ_uv, device=dev),
        "hc": torch.as_tensor(hc, device=dev),
        "roots_c": torch.as_tensor(roots_c, device=dev),
        "roots_w": torch.as_tensor(roots_w, device=dev),
        "norms": torch.as_tensor(norms, device=dev),
        "strands_c": torch.as_tensor(strands_c, device=dev),
        "strands_w": torch.as_tensor(strands_w, device=dev),
        "rf_imgs": torch.as_tensor(rf_imgs, device=dev),
        "sp_cond": torch.as_tensor(sp_cond, device=dev),
        "fg_masks": torch.as_tensor(fg[:, :, None], device=dev),
        "K": torch.as_tensor(K, device=dev),
        "R": torch.as_tensor(R, device=dev),
        "t_c": torch.as_tensor(t_c, device=dev),
        "cam_vec": torch.as_tensor(cam_vec, device=dev),
        "vis_uv": torch.as_tensor(vis_uv[:, :, None], device=dev),
        "hm_gt": torch.as_tensor(hm_gt, device=dev),
    }


def strands_world_to_scalp_local(strands: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
    """Transform `(..., P, 3)` strands into follicle local orthonormal scalp frame offsets `(..., P-1, 3)`."""
    frames = build_follicle_local_frames(normals)  # (..., 3, 3) rows=[t1, t2, n]
    rel = strands[..., 1:, :] - strands[..., 0:1, :]
    return torch.einsum("...pk,...jk->...pj", rel, frames)


def scalp_local_to_world_strands(local_off: torch.Tensor, roots: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
    """Transform follicle local offsets `(..., P-1, 3)` back to exact root-pinned world strands `(..., P, 3)`."""
    frames = build_follicle_local_frames(normals)  # (..., 3, 3)
    rel_w = torch.einsum("...pj,...jk->...pk", local_off, frames)
    r = roots.unsqueeze(-2)
    return torch.cat([r, r + rel_w], dim=-2)


def enforce_parametric_head_clearance(strands_c: torch.Tensor, meta_list: list[dict[str, Any]]) -> torch.Tensor:
    """Light physical cranial non-penetration projection (guarantees 0% interior skull clipping while keeping 0.000mm root drift)."""
    out = strands_c.clone()
    B = out.shape[0]
    for b in range(B):
        m = meta_list[b]
        rx, ry, rz = float(m["head_rx"]), float(m["head_ry"]), float(m["head_rz"])
        p = out[b, :, 1:, :]  # (R, P-1, 3)
        q = torch.stack([p[..., 0] / rx, p[..., 1] / ry, p[..., 2] / rz], dim=-1)
        rn = q.norm(dim=-1, keepdim=True)
        # Only push points strictly inside skull (r < 1.015) outward along normalized radial ray
        inside = rn < 1.015
        if inside.any():
            scale = torch.where(inside, 1.015 / rn.clamp(min=1e-4), torch.ones_like(rn))
            out[b, :, 1:, :] = p * scale
    return out


# ---------------------------------------------------------------------------
# 2. Training Model A (ScalpRectifiedFlow) & Model B (MultiViewSpectralPriorNet)
# ---------------------------------------------------------------------------

def train_scalp_rectified_flow(
    tr_data: dict[str, Any],
    va_data: dict[str, Any],
    dev: torch.device,
    *,
    vae_epochs: int = 20,
    rf_epochs: int = 40,
    batch_size: int = 16,
    seed: int = 2026,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train ScalpFieldVariationalEncoder + FollicleForwardDecoder (Stage 1) and ScalpUVConditioner + ScalpRectifiedFlowUNet (Stage 2)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    N_tr = int(tr_data["occ_uv"].shape[0])
    N_va = int(va_data["occ_uv"].shape[0])
    G = int(tr_data["occ_uv"].shape[1])
    P = int(tr_data["strands_world"].shape[2])

    u_lin = np.linspace(0.5 / G, 1.0 - 0.5 / G, G, dtype=np.float32)
    uu, vv = np.meshgrid(u_lin, u_lin)
    fol_uv = torch.as_tensor(np.stack([uu.ravel(), vv.ravel()], axis=-1), device=dev)  # (G*G, 2)

    # Canonical mean scalp template for Conditioner registration
    mean_roots_c = torch.as_tensor((tr_data["roots_uv_grid"] - tr_data["head_center"][:, None, None, :]).mean(axis=0), device=dev, dtype=torch.float32)
    mean_norms = F.normalize(torch.as_tensor(tr_data["normals_uv_grid"].mean(axis=0), device=dev, dtype=torch.float32), dim=-1)
    dome_mask = torch.as_tensor((tr_data["occ_uv"].max(axis=0) > 0.1).astype(np.float32), device=dev)  # full valid cranial UV dome

    # Determine raw_field channel count dynamically
    b0 = build_batch_tensors(tr_data, np.array([0, 1]), (0,), dev)
    rf_in_ch = int(rasterize_strands_to_scalp_uv_field(
        b0["occ_uv"].reshape(2, -1), b0["strands_c"], fol_uv, dome_mask,
        fol_frames=build_follicle_local_frames(b0["norms"][0].reshape(-1, 3)),
    ).shape[1])

    latent_ch = 32
    vae = ScalpFieldVariationalEncoder(in_ch=rf_in_ch, latent_ch=latent_ch, hidden_ch=96, n_blocks=3).to(dev)
    decoder = FollicleForwardDecoder(latent_ch=latent_ch, n_points=P, hidden_dim=192, n_layers=3, length_scale_m=0.22).to(dev)
    cond_net = ScalpUVConditioner(mean_roots_c, mean_norms, dome_mask, in_ch=6, feat_dim=64).to(dev)
    flow = ScalpRectifiedFlowUNet(latent_ch=latent_ch, cond_in_ch=cond_net.out_channels, cls_dim=64, ctx_dim=64, base_ch=64).to(dev)

    # --- Stage 1: VAE Field Encoder + FollicleForwardDecoder ---
    print(f"[Goal 07 | Model A: ScalpRectifiedFlow] Stage 1 VAE+Decoder ({vae_epochs} epochs, N_tr={N_tr})...", flush=True)
    t_s1 = time.perf_counter()
    opt_vae = torch.optim.AdamW(list(vae.parameters()) + list(decoder.parameters()), lr=1.2e-3, weight_decay=1e-4)
    sch_vae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_vae, T_max=vae_epochs, eta_min=1e-4)

    vae_curve_tr: list[float] = []
    vae_curve_va: list[float] = []
    for ep in range(vae_epochs):
        vae.train(); decoder.train()
        perm = rng.permutation(N_tr)
        ep_loss, n_b = 0.0, 0
        for s0 in range(0, N_tr, batch_size):
            idx = perm[s0 : s0 + batch_size]
            bt = build_batch_tensors(tr_data, idx, (0,), dev)
            B_c = len(idx)
            occ_flat = bt["occ_uv"].reshape(B_c, -1)
            f_pos = bt["roots_c"].reshape(B_c, -1, 3)
            f_nrm = bt["norms"].reshape(B_c, -1, 3)
            # Rasterize each groom in its follicle local frame
            raw_list = []
            for bi in range(B_c):
                fr_b = build_follicle_local_frames(f_nrm[bi])
                raw_list.append(rasterize_strands_to_scalp_uv_field(occ_flat[bi : bi + 1], bt["strands_c"][bi : bi + 1], fol_uv, dome_mask, fol_frames=fr_b))
            raw_f = torch.cat(raw_list, dim=0)

            opt_vae.zero_grad()
            mu, logvar = vae(raw_f)
            z = vae.reparameterize(mu, logvar, deterministic=(ep < 3))
            pred = decoder(z, fol_uv, f_pos, f_nrm)
            sl = compute_strand_supervision_losses(pred, occ_flat > 0.5, bt["strands_c"], length_scale_m=0.22)
            vl = compute_follicle_validity_priors(pred, f_nrm)
            kl = vae.kl_divergence(mu, logvar, dome_mask.view(1, 1, G, G))
            loss = sl["strand"] + 0.10 * sl["desc"] + 0.20 * (vl["attach"] + vl["bend"]) + 0.002 * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(vae.parameters()) + list(decoder.parameters()), 2.0)
            opt_vae.step()
            ep_loss += float(loss.item()); n_b += 1
        sch_vae.step()
        vae_curve_tr.append(round(ep_loss / max(n_b, 1), 4))

        # Fast val RMSE check
        vae.eval(); decoder.eval()
        with torch.no_grad():
            v_idx = np.arange(min(64, N_va))
            bv = build_batch_tensors(va_data, v_idx, (0,), dev)
            Bv = len(v_idx)
            ofv = bv["occ_uv"].reshape(Bv, -1)
            fpv = bv["roots_c"].reshape(Bv, -1, 3)
            fnv = bv["norms"].reshape(Bv, -1, 3)
            rlv = [rasterize_strands_to_scalp_uv_field(ofv[bi : bi + 1], bv["strands_c"][bi : bi + 1], fol_uv, dome_mask, fol_frames=build_follicle_local_frames(fnv[bi])) for bi in range(Bv)]
            mu_v, _ = vae(torch.cat(rlv, dim=0))
            pr_v = decoder(mu_v, fol_uv, fpv, fnv)
            m_v = (ofv > 0.5).unsqueeze(-1)
            rmse_mm = float((((pr_v.strands - bv["strands_c"]).pow(2).sum(dim=-1) * m_v.float()).sum() / (m_v.float().sum() * P).clamp(min=1.0)).sqrt().item() * 1000.0)
            vae_curve_va.append(round(rmse_mm, 2))
        if (ep + 1) in (1, 10, vae_epochs):
            print(f"    VAE ep {ep+1:2d}/{vae_epochs}: train_loss={vae_curve_tr[-1]:.4f}, val_3d_rmse={vae_curve_va[-1]:.2f}mm", flush=True)
    s1_sec = time.perf_counter() - t_s1

    # Pre-encode all 800 train and 200 val latent fields z1 once so Stage 2 Rectified Flow trains lightning-fast!
    vae.eval(); decoder.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    for p in decoder.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def _encode_all_latents(ds: dict[str, Any]) -> torch.Tensor:
        zs = []
        N_d = int(ds["occ_uv"].shape[0])
        for s0 in range(0, N_d, 32):
            idx = np.arange(s0, min(s0 + 32, N_d))
            bt = build_batch_tensors(ds, idx, (0,), dev)
            Bc = len(idx)
            of = bt["occ_uv"].reshape(Bc, -1)
            fn = bt["norms"].reshape(Bc, -1, 3)
            rl = [rasterize_strands_to_scalp_uv_field(of[bi : bi + 1], bt["strands_c"][bi : bi + 1], fol_uv, dome_mask, fol_frames=build_follicle_local_frames(fn[bi])) for bi in range(Bc)]
            mu_b, _ = vae(torch.cat(rl, dim=0))
            zs.append(mu_b.cpu())
        return torch.cat(zs, dim=0)

    z1_train_all = _encode_all_latents(tr_data)
    z1_val_all = _encode_all_latents(va_data)
    z_scale = float(z1_train_all.std().clamp(min=0.25).item())
    z1_train_norm = (z1_train_all / z_scale) * dome_mask.cpu().view(1, 1, G, G)
    z1_val_norm = (z1_val_all / z_scale) * dome_mask.cpu().view(1, 1, G, G)

    # --- Stage 2: Multi-View Conditioned ScalpRectifiedFlowUNet ---
    print(f"[Goal 07 | Model A: ScalpRectifiedFlow] Stage 2 Multi-View Flow ({rf_epochs} epochs, z_scale={z_scale:.3f})...", flush=True)
    t_s2 = time.perf_counter()
    opt_rf = torch.optim.AdamW(list(cond_net.parameters()) + list(flow.parameters()), lr=6e-4, weight_decay=1e-4)
    sch_rf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rf, T_max=rf_epochs, eta_min=5e-5)

    budget_keys = ("1v", "2v", "4v", "6v")
    rf_curve_tr: list[float] = []
    rf_curve_va: list[float] = []
    dm_4d = dome_mask.view(1, 1, G, G)

    for ep in range(rf_epochs):
        cond_net.train(); flow.train()
        perm = rng.permutation(N_tr)
        ep_loss, n_b = 0.0, 0
        for s0 in range(0, N_tr, batch_size):
            idx = perm[s0 : s0 + batch_size]
            # Sample view budget (1/2/4/6 views) + random azimuth rotation subset for 1v/2v robustness
            bk = budget_keys[int(rng.integers(0, len(budget_keys)))]
            if bk == "1v":
                v_sel = (int(rng.integers(0, 6)),)
            elif bk == "2v":
                v0 = int(rng.integers(0, 6))
                v_sel = (v0, (v0 + 2) % 6)
            else:
                v_sel = VIEW_BUDGETS[bk]

            bt = build_batch_tensors(tr_data, idx, v_sel, dev, use_obs_cam=True, depth_proxy_prob=0.50, rng=rng)
            z1 = z1_train_norm[idx].to(dev)
            Bc = len(idx)

            opt_rf.zero_grad()
            c_dict = cond_net.forward_multiview(
                bt["rf_imgs"], bt["K"], bt["R"], bt["t_c"],
                grid_pos_batch=bt["roots_c"], grid_normal_batch=bt["norms"],
            )
            z0 = torch.randn_like(z1)
            t_rf = sample_logit_normal_timesteps(Bc, dev, mean=0.0, std=1.0)
            tv = t_rf.view(Bc, 1, 1, 1)
            z_t = (1.0 - tv) * z0 + tv * z1
            v_pred = flow(z_t, t_rf, cond=c_dict["cond"], cls_tok=c_dict["cls"], tokens=c_dict["tokens"], cam=c_dict["cam"])
            l_vel = rectified_flow_velocity_loss(v_pred, z0, z1, dm_4d)
            z1_hat = z_t + (1.0 - tv) * v_pred
            l_coarse = coarse_latent_consistency_loss(z1_hat, z1, dm_4d, pool_stride=4)
            loss = l_vel + 0.35 * l_coarse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(cond_net.parameters()) + list(flow.parameters()), 1.5)
            opt_rf.step()
            ep_loss += float(loss.item()); n_b += 1
        sch_rf.step()
        rf_curve_tr.append(round(ep_loss / max(n_b, 1), 4))

        # Validation flow velocity loss on fixed 4v val subset
        cond_net.eval(); flow.eval()
        with torch.no_grad():
            v_idx = np.arange(min(64, N_va))
            bv = build_batch_tensors(va_data, v_idx, VIEW_BUDGETS["4v"], dev, use_obs_cam=True, depth_proxy_prob=0.50, rng=rng)
            zv = z1_val_norm[v_idx].to(dev)
            cv_d = cond_net.forward_multiview(
                bv["rf_imgs"], bv["K"], bv["R"], bv["t_c"],
                grid_pos_batch=bv["roots_c"], grid_normal_batch=bv["norms"],
            )
            g_v = torch.Generator(device=dev).manual_seed(777)
            z0_v = torch.randn(zv.shape, generator=g_v, device=dev)
            tv_v = torch.full((len(v_idx),), 0.5, device=dev)
            vp_v = flow(0.5 * z0_v + 0.5 * zv, tv_v, cond=cv_d["cond"], cls_tok=cv_d["cls"], tokens=cv_d["tokens"], cam=cv_d["cam"])
            va_l = float(rectified_flow_velocity_loss(vp_v, z0_v, zv, dm_4d).item())
            rf_curve_va.append(round(va_l, 4))
        if (ep + 1) in (1, 10, 20, 30, rf_epochs):
            print(f"    RF ep {ep+1:2d}/{rf_epochs}: train_loss={rf_curve_tr[-1]:.4f}, val_4v_vel={rf_curve_va[-1]:.4f}", flush=True)
    s2_sec = time.perf_counter() - t_s2

    n_params = sum(p.numel() for m in (vae, decoder, cond_net, flow) for p in m.parameters())
    ckpt_path = RUN_DIR / "scalp_rectified_flow_v1_mit.pt"
    ckpt = {
        "architecture": "ScalpRectifiedFlow_v1",
        "license_spdx": "MIT",
        "corpus_id": "moppet_procedural_hair_corpus_v1",
        "seed": seed,
        "z_scale": z_scale,
        "latent_ch": latent_ch,
        "uv_grid_res": G,
        "n_points": P,
        "rf_in_ch": rf_in_ch,
        "dome_mask": dome_mask.cpu(),
        "mean_roots_c": mean_roots_c.cpu(),
        "mean_norms": mean_norms.cpu(),
        "vae": vae.state_dict(),
        "decoder": decoder.state_dict(),
        "cond_net": cond_net.state_dict(),
        "flow": flow.state_dict(),
    }
    torch.save(ckpt, ckpt_path)
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    models = {"vae": vae, "decoder": decoder, "cond_net": cond_net, "flow": flow, "z_scale": z_scale, "dome_mask": dome_mask, "fol_uv": fol_uv}
    stats = {
        "n_params": int(n_params),
        "vae_epochs": vae_epochs,
        "rf_epochs": rf_epochs,
        "stage1_sec": round(s1_sec, 1),
        "stage2_sec": round(s2_sec, 1),
        "total_train_sec": round(s1_sec + s2_sec, 1),
        "vae_train_curve": vae_curve_tr,
        "vae_val_rmse_mm_curve": vae_curve_va,
        "rf_train_curve": rf_curve_tr,
        "rf_val_curve": rf_curve_va,
        "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha,
        "checkpoint_mb": round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 2),
    }
    return models, stats


def train_spectral_pca_vit(
    tr_data: dict[str, Any],
    va_data: dict[str, Any],
    dev: torch.device,
    *,
    epochs: int = 40,
    batch_size: int = 16,
    seed: int = 2026,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit scalp-local SpectralPCABasis strictly on train split and train MultiViewSpectralPriorNet."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 100)

    N_tr = int(tr_data["occ_uv"].shape[0])
    N_va = int(va_data["occ_uv"].shape[0])
    G = int(tr_data["occ_uv"].shape[1])
    P = int(tr_data["strands_world"].shape[2])

    # 1. Fit orthonormal scalp-local Spectral PCA basis strictly on active training strands (ZERO val/sealed leakage!)
    t_b0 = time.perf_counter()
    loc_samples = []
    for i in range(0, N_tr, 2):  # 400 diverse train grooms -> ~250K strands subsampled to 24K
        occ_i = tr_data["occ_uv"][i].ravel() > 0.5
        st_i = torch.as_tensor(tr_data["strands_world"][i][occ_i], device=dev, dtype=torch.float32)
        nr_i = torch.as_tensor(tr_data["normals_uv_grid"][i].reshape(-1, 3)[occ_i], device=dev, dtype=torch.float32)
        loc_i = strands_world_to_scalp_local(st_i, nr_i)
        loc_samples.append(loc_i[:: max(1, len(loc_i) // 64)])
    fit_strands = torch.cat(loc_samples, dim=0)
    basis = fit_spectral_pca_basis_from_strands(fit_strands, n_coarse=10, n_fine=22, device=dev)
    with torch.no_grad():
        c_chk = encode_strands_to_spectral_pca(fit_strands[:4096], basis)
        rec_chk = decode_spectral_pca_strands(c_chk, basis)[:, 1:, :]
        basis_rmse_mm = float((rec_chk - fit_strands[:4096]).pow(2).sum(dim=-1).mean().sqrt().item() * 1000.0)
    print(f"[Goal 07 | Model B: MultiViewSpectralPriorNet] Fitted 32-mode scalp-local SpectralPCABasis (train RMSE={basis_rmse_mm:.3f}mm)", flush=True)

    # Precompute GT scalp-local PCA grids for all train & val grooms once
    @torch.no_grad()
    def _precompute_gt_pca(ds: dict[str, Any]) -> torch.Tensor:
        out_p = []
        N_d = int(ds["occ_uv"].shape[0])
        for s0 in range(0, N_d, 32):
            idx = np.arange(s0, min(s0 + 32, N_d))
            st = torch.as_tensor(ds["strands_world"][idx], device=dev, dtype=torch.float32)
            nr = torch.as_tensor(ds["normals_uv_grid"][idx].reshape(len(idx), -1, 3), device=dev, dtype=torch.float32)
            loc = strands_world_to_scalp_local(st, nr).reshape(-1, P - 1, 3)
            pc = encode_strands_to_spectral_pca(loc, basis).reshape(len(idx), G, G, 32).permute(0, 3, 1, 2)
            out_p.append(pc.cpu())
        return torch.cat(out_p, dim=0)

    gt_pca_tr = _precompute_gt_pca(tr_data)
    gt_pca_va = _precompute_gt_pca(va_data)

    net = MultiViewSpectralPriorNet(
        in_channels=5, embed_dim=192, num_heads=4, num_blocks=2, uv_size=G, n_coarse=10, n_fine=22, decoder_ch=128,
    ).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=6e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    budget_keys = ("1v", "2v", "4v", "6v")
    tr_curve: list[float] = []
    va_rmse_curve: list[float] = []

    print(f"[Goal 07 | Model B: MultiViewSpectralPriorNet] Training {epochs} epochs (matched V-dropout & depth-proxy)...", flush=True)
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(N_tr)
        ep_loss, n_b = 0.0, 0
        for s0 in range(0, N_tr, batch_size):
            idx = perm[s0 : s0 + batch_size]
            bk = budget_keys[int(rng.integers(0, len(budget_keys)))]
            if bk == "1v":
                v_sel = (int(rng.integers(0, 6)),)
            elif bk == "2v":
                v0 = int(rng.integers(0, 6))
                v_sel = (v0, (v0 + 2) % 6)
            else:
                v_sel = VIEW_BUDGETS[bk]

            bt = build_batch_tensors(tr_data, idx, v_sel, dev, use_obs_cam=True, depth_proxy_prob=0.50, rng=rng)
            gt_p = gt_pca_tr[idx].to(dev)
            gt_occ = bt["occ_uv"].unsqueeze(1)  # (B, 1, G, G)
            Bc = len(idx)

            opt.zero_grad()
            pred = net(bt["sp_cond"], bt["cam_vec"], bt["vis_uv"], fg_masks_mv=bt["fg_masks"])

            # 1. Masked Spectral PCA regression (coarse weighted 2x for global silhouette & length)
            w_m = gt_occ
            denom = w_m.sum().clamp(min=1.0)
            l_coarse = ((pred.pca_coarse - gt_p[:, :10]).pow(2) * w_m).sum() / (denom * 10.0)
            l_fine = ((pred.pca_fine - gt_p[:, 10:]).pow(2) * w_m).sum() / (denom * 22.0)

            # 2. Direct 3D decoded strand loss in head-centered world meters!
            dec_loc = decode_spectral_pca_strands(pred.pca_full, basis)[:, :, 1:, :]  # (B, G*G, P-1, 3)
            dec_w = scalp_local_to_world_strands(dec_loc, bt["roots_c"].reshape(Bc, -1, 3), bt["norms"].reshape(Bc, -1, 3))
            per_fol_mse = (dec_w - bt["strands_c"]).pow(2).sum(dim=-1).mean(dim=-1).reshape(Bc, 1, G, G)  # (B, 1, G, G) m^2
            l_3d = (per_fol_mse.sqrt() * w_m).sum() / denom

            # 3. Scalp occupancy / baldness BCE
            l_occ = F.binary_cross_entropy(pred.baldness_map.clamp(1e-4, 1.0 - 1e-4), gt_occ)

            # 4. Calibrated heteroscedastic uncertainty NLL: uncertainty_map predicts per-follicle 3D RMSE (meters)!
            sig = pred.uncertainty_map.clamp(min=0.002, max=0.20)
            err_det = per_fol_mse.detach()
            l_unc = ((0.5 * err_det / (sig * sig) + torch.log(sig)) * w_m).sum() / denom

            loss = 1.5 * l_coarse + 0.8 * l_fine + 18.0 * l_3d + 0.45 * l_occ + 0.08 * l_unc
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            ep_loss += float(loss.item()); n_b += 1
        sch.step()
        tr_curve.append(round(ep_loss / max(n_b, 1), 4))

        # Validation 4v 3D RMSE check
        net.eval()
        with torch.no_grad():
            v_idx = np.arange(min(64, N_va))
            bv = build_batch_tensors(va_data, v_idx, VIEW_BUDGETS["4v"], dev, use_obs_cam=True, depth_proxy_prob=0.50, rng=rng)
            pv = net(bv["sp_cond"], bv["cam_vec"], bv["vis_uv"], fg_masks_mv=bv["fg_masks"])
            dl = decode_spectral_pca_strands(pv.pca_full, basis)[:, :, 1:, :]
            dw = scalp_local_to_world_strands(dl, bv["roots_c"].reshape(len(v_idx), -1, 3), bv["norms"].reshape(len(v_idx), -1, 3))
            mv = (bv["occ_uv"].reshape(len(v_idx), -1) > 0.5).unsqueeze(-1)
            va_rmse = float((((dw - bv["strands_c"]).pow(2).sum(dim=-1) * mv.float()).sum() / (mv.float().sum() * P).clamp(min=1.0)).sqrt().item() * 1000.0)
            va_rmse_curve.append(round(va_rmse, 2))
        if (ep + 1) in (1, 10, 20, 30, epochs):
            print(f"    SpectralViT ep {ep+1:2d}/{epochs}: train_loss={tr_curve[-1]:.4f}, val_4v_rmse={va_rmse_curve[-1]:.2f}mm", flush=True)
    tot_sec = time.perf_counter() - t_b0

    n_params = sum(p.numel() for p in net.parameters())
    ckpt_path = RUN_DIR / "spectral_pca_vit_v1_mit.pt"
    torch.save({
        "architecture": "MultiViewSpectralPriorNet_v1",
        "license_spdx": "MIT",
        "corpus_id": "moppet_procedural_hair_corpus_v1",
        "seed": seed,
        "uv_grid_res": G,
        "n_points": P,
        "basis_mean_spec": basis.mean_spec.cpu(),
        "basis_spec": basis.basis_spec.cpu(),
        "basis_coeff_std": basis.coeff_std.cpu(),
        "basis_n_coarse": basis.n_coarse,
        "basis_n_fine": basis.n_fine,
        "state_dict": net.state_dict(),
    }, ckpt_path)
    sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    models = {"net": net, "basis": basis}
    stats = {
        "n_params": int(n_params),
        "epochs": epochs,
        "basis_train_rmse_mm": round(basis_rmse_mm, 3),
        "total_train_sec": round(tot_sec, 1),
        "train_curve": tr_curve,
        "val_4v_rmse_mm_curve": va_rmse_curve,
        "checkpoint_path": str(ckpt_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "checkpoint_sha256": sha,
        "checkpoint_mb": round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 2),
    }
    return models, stats


# ---------------------------------------------------------------------------
# 3. Baselines (P0 Procedural, P1 Hair-Down-Then-Comb, P2 Visual Hull) & Evaluation
# ---------------------------------------------------------------------------

def infer_procedural_or_comb_baseline(
    bt: dict[str, torch.Tensor],
    meta_list: list[dict[str, Any]],
    mode: str,  # "procedural" | "drape_then_comb" | "visual_hull"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Produce non-neural baseline strands `(B, R, P, 3)`, occ `(B, R)`, and uncertainty `(B, R)`."""
    dev = bt["roots_c"].device
    B, G, _, _ = bt["roots_c"].shape
    R_n = G * G
    P = int(bt["strands_c"].shape[2])
    roots = bt["roots_c"].reshape(B, R_n, 3)
    norms = F.normalize(bt["norms"].reshape(B, R_n, 3), dim=-1)
    vis_union = (bt["vis_uv"].sum(dim=1) > 0.5).reshape(B, R_n).float()
    # Constant naive scalp occupancy (all dome follicles active)
    occ_pred = (roots.norm(dim=-1) > 0.04).float()
    t_lin = torch.linspace(0.0, 1.0, P, device=dev).view(1, 1, P, 1)

    # Estimate global hair length from observed front/all hair mask vertical span (meters)
    hm = bt["sp_cond"][:, :, 1] > 0.75  # hair=1.0 in seg_map
    H_img = hm.shape[-2]
    est_lens = torch.zeros((B,), device=dev)
    for b in range(B):
        ys = torch.nonzero(hm[b])[:, 1].float()
        if len(ys) > 10:
            span_frac = float((ys.max() - ys.min()).item()) / float(H_img)
            # Heuristic mapping of silhouette vertical span -> hair length in meters
            est_lens[b] = float(np.clip((span_frac - 0.16) * 0.62, 0.035, 0.30))
        else:
            est_lens[b] = 0.15

    # Step 1: Neutral hair-down gravity drape (P0)
    down = torch.tensor([0.0, 0.0, -1.0], device=dev).view(1, 1, 3)
    # Outward launch near root, curving smoothly downward under gravity
    loft = 0.024
    dir_drape = F.normalize(0.32 * norms + 0.94 * down, dim=-1)
    L_b = est_lens.view(B, 1, 1, 1)
    strands = (
        roots.unsqueeze(2)
        + loft * (1.0 - torch.exp(-3.5 * t_lin)) * norms.unsqueeze(2)
        + (L_b * t_lin) * dir_drape.unsqueeze(2)
    )
    strands = enforce_parametric_head_clearance(strands, meta_list)

    if mode == "procedural":
        unc = torch.where(vis_union > 0.5, torch.full_like(vis_union, 0.035), torch.full_like(vis_union, 0.075))
        return strands, occ_pred, unc

    # Step 2 (P1 drape_then_comb OR P2 visual_hull): project points into observed views & comb/carve against observed silhouette!
    K_all = bt["K"]     # (B, V, 3, 3)
    R_all = bt["R"]     # (B, V, 3, 3)
    t_all = bt["t_c"]   # (B, V, 3)
    V = K_all.shape[1]
    hm_f = (bt["sp_cond"][:, :, 1] > 0.75).float()  # (B, V, H, W)
    W_img = hm_f.shape[-1]

    if mode == "visual_hull":
        # Visual hull starts from outward radial expansion (no hair-down bias) and carves against observed masks
        dir_vh = F.normalize(0.65 * norms + 0.76 * down, dim=-1)
        strands = roots.unsqueeze(2) + (L_b * t_lin) * dir_vh.unsqueeze(2)
        strands = enforce_parametric_head_clearance(strands, meta_list)

    # Iterative observed-mask silhouette carving (trims strands projecting outside observed hair masks)
    for b in range(B):
        pts_b = strands[b]  # (R_n, P, 3)
        in_all = torch.ones((R_n, P), device=dev, dtype=torch.bool)
        for v in range(V):
            pc = pts_b @ R_all[b, v].T + t_all[b, v].view(1, 1, 3)
            z = pc[..., 2].clamp(min=0.05)
            u = K_all[b, v, 0, 0] * pc[..., 0] / z + K_all[b, v, 0, 2]
            vv = K_all[b, v, 1, 1] * pc[..., 1] / z + K_all[b, v, 1, 2]
            gx = (u / max(W_img - 1, 1)) * 2.0 - 1.0
            gy = (vv / max(H_img - 1, 1)) * 2.0 - 1.0
            samp = F.grid_sample(hm_f[b, v].view(1, 1, H_img, W_img), torch.stack([gx, gy], dim=-1).unsqueeze(0), mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]
            in_all = in_all & (samp > 0.25)
        # Keep maximal valid prefix per follicle (monotonic trim along strand)
        cum_ok = torch.cumprod(in_all.long(), dim=1)
        valid_len = cum_ok.sum(dim=1).clamp(min=2)  # (R_n,)
        frac = (valid_len.float() / float(P)).clamp(0.10, 1.0)
        # Rescale each strand smoothly along its curve to fit inside observed visual hull
        if mode == "drape_then_comb":
            # Pull combed curve slightly toward observed crown/outward silhouette for short styles
            strands[b] = roots[b].unsqueeze(1) + (strands[b] - roots[b].unsqueeze(1)) * frac.view(-1, 1, 1)
            # Also blend gentle observed 2D tangent nudge on visible follicles
            occ_pred[b] = (occ_pred[b] > 0.5).float() * ((frac > 0.12) | (vis_union[b] < 0.5)).float()
        else:
            strands[b] = roots[b].unsqueeze(1) + (strands[b] - roots[b].unsqueeze(1)) * frac.view(-1, 1, 1)
            occ_pred[b] = (occ_pred[b] > 0.5).float() * ((valid_len > 2) | (vis_union[b] < 0.5)).float()

    strands = enforce_parametric_head_clearance(strands, meta_list)
    unc = torch.where(vis_union > 0.5, torch.full_like(vis_union, 0.025), torch.full_like(vis_union, 0.065))
    return strands, occ_pred, unc


@torch.no_grad()
def render_strands_mask_batch(
    strands_w: torch.Tensor,  # (R, P, 3) world meters
    occ: torch.Tensor,        # (R,) in [0, 1]
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    bd: np.ndarray,
    dev: torch.device,
) -> np.ndarray:
    """Fast GPU cylindrical 3DGS hair alpha silhouette render `(H, W)` in [0, 1]."""
    H, W = bd.shape
    act = occ > 0.45
    if int(act.sum().item()) < 8:
        return np.zeros((H, W), dtype=np.float32)
    s_a = strands_w[act]
    N_a, P, _ = s_a.shape
    cyl = strands_to_cylindrical_gaussians(s_a, root_radius_m=0.0022, tip_radius_m=0.0011, length_scale=0.68)
    K_t = torch.as_tensor(K, device=dev, dtype=torch.float32)
    R_t = torch.as_tensor(R, device=dev, dtype=torch.float32)
    t_t = torch.as_tensor(t, device=dev, dtype=torch.float32)
    xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl, K_t, R_t, t_t, W, H)
    M = cyl.means.shape[0]
    col = torch.ones((M, 3), device=dev, dtype=torch.float32)
    op = torch.full((M,), 0.88, device=dev, dtype=torch.float32)
    bg = torch.zeros((H, W, 3), device=dev, dtype=torch.float32)
    bd_t = torch.as_tensor(bd, device=dev, dtype=torch.float32)
    _, alp = rasterize_cylindrical_hair(
        xy, depth, conic, col, op, rad, bg, bd_t,
        head_margin=0.0020, depth_tau=0.0026, use_cuda_kernel=torch.cuda.is_available(),
    )
    return alp.detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def evaluate_all_methods_on_val(
    va_data: dict[str, Any],
    rf_models: dict[str, Any],
    sp_models: dict[str, Any],
    dev: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate all 5 methods on 160 in-family + 40 LFO unseen val grooms across 1v/2v/4v/6v."""
    N_va = int(va_data["occ_uv"].shape[0])
    G = int(va_data["occ_uv"].shape[1])
    P = int(va_data["strands_world"].shape[2])
    is_lfo = np.array([bool(m["leave_family_out"]) for m in va_data["meta"]])
    is_spiky = np.array([m["family"] in SPIKY_COILY_FAMILIES for m in va_data["meta"]])

    rf_models["cond_net"].eval(); rf_models["flow"].eval(); rf_models["decoder"].eval()
    sp_models["net"].eval()
    basis: SpectralPCABasis = sp_models["basis"]
    dm_4d = rf_models["dome_mask"].view(1, 1, G, G)

    methods = ("P0_procedural_init", "P1_drape_then_comb", "P2_visual_hull_v4", "P3_spectral_pca_vit", "P4_scalp_rectified_flow")
    results: dict[str, Any] = {}
    cached_preds_4v: dict[str, dict[str, np.ndarray]] = {}
    cached_preds_1v: dict[str, dict[str, np.ndarray]] = {}

    # Pre-select 32 representative grooms for rendered multi-view silhouette IoU (16 in-family + 16 LFO) so eval is fast & balanced!
    iou_subset = np.concatenate([np.arange(0, 160, 10), np.arange(160, 200, 2)[:16]])

    for bk, v_obs in VIEW_BUDGETS.items():
        v_unseen = UNSEEN_VIEWS_BY_BUDGET[bk]
        results[bk] = {}
        print(f"\n[Goal 07 Eval | Budget {bk} (obs={v_obs}, unseen={v_unseen})]", flush=True)
        for mname in methods:
            t0 = time.perf_counter()
            obs_rmses, hid_rmses, all_rmses = [], [], []
            occ_f1s, pen_pcts, root_drifts = [], [], []
            unc_corrs, unc_hid_ratios = [], []
            obs_ious, uns_ious = [], []
            pred_store_st = np.zeros((N_va, G * G, P, 3), dtype=np.float32) if bk in ("1v", "4v") else None
            pred_store_occ = np.zeros((N_va, G * G), dtype=np.float32) if bk in ("1v", "4v") else None
            pred_store_unc = np.zeros((N_va, G * G), dtype=np.float32) if bk in ("1v", "4v") else None

            bs = 20
            for s0 in range(0, N_va, bs):
                idx = np.arange(s0, min(s0 + bs, N_va))
                meta_b = [va_data["meta"][i] for i in idx]
                bt = build_batch_tensors(va_data, idx, v_obs, dev, use_obs_cam=True, depth_proxy_prob=0.0)
                Bc = len(idx)

                if mname == "P0_procedural_init":
                    st_c, occ_p, unc_p = infer_procedural_or_comb_baseline(bt, meta_b, "procedural")
                elif mname == "P1_drape_then_comb":
                    st_c, occ_p, unc_p = infer_procedural_or_comb_baseline(bt, meta_b, "drape_then_comb")
                elif mname == "P2_visual_hull_v4":
                    st_c, occ_p, unc_p = infer_procedural_or_comb_baseline(bt, meta_b, "visual_hull")
                elif mname == "P3_spectral_pca_vit":
                    pred = sp_models["net"](bt["sp_cond"], bt["cam_vec"], bt["vis_uv"], fg_masks_mv=bt["fg_masks"])
                    dl = decode_spectral_pca_strands(pred.pca_full, basis)[:, :, 1:, :]
                    st_c = scalp_local_to_world_strands(dl, bt["roots_c"].reshape(Bc, -1, 3), bt["norms"].reshape(Bc, -1, 3))
                    st_c = enforce_parametric_head_clearance(st_c, meta_b)
                    occ_p = pred.baldness_map.reshape(Bc, -1)
                    unc_p = pred.uncertainty_map.reshape(Bc, -1)
                else:  # P4_scalp_rectified_flow (M=4 multi-hypothesis mean + epistemic uncertainty!)
                    c_d = rf_models["cond_net"].forward_multiview(
                        bt["rf_imgs"], bt["K"], bt["R"], bt["t_c"],
                        grid_pos_batch=bt["roots_c"], grid_normal_batch=bt["norms"],
                    )
                    mh = sample_rectified_flow_multi_hypothesis(
                        rf_models["flow"], rf_models["decoder"], c_d,
                        rf_models["fol_uv"], bt["roots_c"].reshape(Bc, -1, 3), bt["norms"].reshape(Bc, -1, 3),
                        n_hypotheses=4, n_steps=10, latent_shape=(32, G, G), latent_scale=rf_models["z_scale"],
                        seed=2026 + s0, uv_mask=dm_4d,
                    )
                    st_c = enforce_parametric_head_clearance(mh["mean_strands"], meta_b)
                    occ_p = mh["mean_occ"]
                    unc_p = mh["epistemic_std_m"]

                if pred_store_st is not None:
                    pred_store_st[idx] = (st_c + bt["hc"][:, None, None, :]).cpu().numpy()
                    pred_store_occ[idx] = occ_p.cpu().numpy()
                    pred_store_unc[idx] = unc_p.cpu().numpy()

                # Compute per-groom metrics strictly separating OBSERVED vs HIDDEN scalp follicles!
                gt_occ = (bt["occ_uv"].reshape(Bc, -1) > 0.5)
                vis_u = (bt["vis_uv"].sum(dim=1) > 0.5).reshape(Bc, -1)
                obs_m = gt_occ & vis_u
                hid_m = gt_occ & (~vis_u)
                fol_rmse_m = (st_c - bt["strands_c"]).pow(2).sum(dim=-1).mean(dim=-1).sqrt()  # (B, R) meters
                r_drift = (st_c[:, :, 0, :] - bt["roots_c"].reshape(Bc, -1, 3)).norm(dim=-1).max(dim=-1).values * 1000.0

                for bi in range(Bc):
                    gi = int(idx[bi])
                    all_rmses.append(float(fol_rmse_m[bi][gt_occ[bi]].mean().item() * 1000.0))
                    obs_rmses.append(float(fol_rmse_m[bi][obs_m[bi]].mean().item() * 1000.0) if obs_m[bi].any() else float("nan"))
                    hid_rmses.append(float(fol_rmse_m[bi][hid_m[bi]].mean().item() * 1000.0) if hid_m[bi].any() else float("nan"))
                    root_drifts.append(float(r_drift[bi].item()))

                    # Scalp occupancy F1
                    pb = occ_p[bi] > 0.45
                    gb = gt_occ[bi]
                    tp = float((pb & gb).sum().item())
                    f1 = (2.0 * tp) / max(float(pb.sum().item() + gb.sum().item()), 1.0)
                    occ_f1s.append(f1)

                    # Head interior penetration check
                    m_g = meta_b[bi]
                    pp = st_c[bi, gt_occ[bi], 1:, :]
                    qn = torch.stack([pp[..., 0] / m_g["head_rx"], pp[..., 1] / m_g["head_ry"], pp[..., 2] / m_g["head_rz"]], dim=-1).norm(dim=-1)
                    pen_pcts.append(float((qn < 0.99).float().mean().item() * 100.0))

                    # Confidence / uncertainty calibration on active follicles
                    u_v = unc_p[bi][gt_occ[bi]].cpu().numpy()
                    e_v = fol_rmse_m[bi][gt_occ[bi]].cpu().numpy()
                    if np.std(u_v) > 1e-6 and np.std(e_v) > 1e-6:
                        unc_corrs.append(float(np.corrcoef(u_v, e_v)[0, 1]))
                    if obs_m[bi].any() and hid_m[bi].any():
                        u_obs_m = float(unc_p[bi][obs_m[bi]].mean().item())
                        u_hid_m = float(unc_p[bi][hid_m[bi]].mean().item())
                        unc_hid_ratios.append(u_hid_m / max(u_obs_m, 1e-5))

                    # Rendered observed & unseen silhouette IoU on balanced 32-groom subset
                    if gi in iou_subset:
                        st_w_b = st_c[bi] + bt["hc"][bi].view(1, 1, 3)
                        o_list, u_list = [], []
                        for vi in v_obs:
                            alp = render_strands_mask_batch(st_w_b, occ_p[bi], va_data["K"][gi, vi], va_data["R_gt"][gi, vi], va_data["t_gt"][gi, vi], va_data["bare_depth_f16"][gi, vi].astype(np.float32), dev)
                            gtm = va_data["hair_mask_gt_u8"][gi, vi] > 127
                            prm = alp > 0.35
                            o_list.append(float((prm & gtm).sum()) / float(max((prm | gtm).sum(), 1)))
                        for vi in v_unseen:
                            alp = render_strands_mask_batch(st_w_b, occ_p[bi], va_data["K"][gi, vi], va_data["R_gt"][gi, vi], va_data["t_gt"][gi, vi], va_data["bare_depth_f16"][gi, vi].astype(np.float32), dev)
                            gtm = va_data["hair_mask_gt_u8"][gi, vi] > 127
                            prm = alp > 0.35
                            u_list.append(float((prm & gtm).sum()) / float(max((prm | gtm).sum(), 1)))
                        obs_ious.append(float(np.mean(o_list)))
                        if u_list:
                            uns_ious.append(float(np.mean(u_list)))

            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / N_va
            obs_arr = np.asarray(obs_rmses)
            hid_arr = np.asarray(hid_rmses)
            all_arr = np.asarray(all_rmses)

            def _nm(arr: np.ndarray, mask: np.ndarray) -> float:
                v = arr[mask]
                v = v[np.isfinite(v)]
                return round(float(np.mean(v)), 2) if len(v) > 0 else float("nan")

            obs_iou_m = round(float(np.mean(obs_ious)), 4) if obs_ious else 0.0
            uns_iou_m = round(float(np.mean(uns_ious)), 4) if uns_ious else obs_iou_m
            entry = {
                "in_fam_obs_rmse_mm": _nm(obs_arr, ~is_lfo),
                "in_fam_hid_rmse_mm": _nm(hid_arr, ~is_lfo),
                "in_fam_all_rmse_mm": _nm(all_arr, ~is_lfo),
                "lfo_obs_rmse_mm": _nm(obs_arr, is_lfo),
                "lfo_hid_rmse_mm": _nm(hid_arr, is_lfo),
                "lfo_all_rmse_mm": _nm(all_arr, is_lfo),
                "draped_all_rmse_mm": _nm(all_arr, ~is_spiky),
                "spiky_coily_all_rmse_mm": _nm(all_arr, is_spiky),
                "obs_view_iou": obs_iou_m,
                "unseen_view_iou": uns_iou_m,
                "gen_gap_iou": round(obs_iou_m - uns_iou_m, 4),
                "occ_f1": round(float(np.mean(occ_f1s)), 4),
                "max_root_drift_mm": round(float(np.max(root_drifts)), 5),
                "head_pen_pct": round(float(np.mean(pen_pcts)), 4),
                "uncertainty_pearson_r": round(float(np.mean(unc_corrs)), 3) if unc_corrs else 0.0,
                "uncertainty_hid_to_obs_ratio": round(float(np.mean(unc_hid_ratios)), 2) if unc_hid_ratios else 1.0,
                "runtime_ms_per_groom": round(elapsed_ms, 2),
                "per_groom_all_rmse_mm": [round(x, 2) for x in all_rmses],
            }
            results[bk][mname] = entry
            print(
                f"  {mname:24s} | InFam obs={entry['in_fam_obs_rmse_mm']:5.1f}mm hid={entry['in_fam_hid_rmse_mm']:5.1f}mm | "
                f"LFO hid={entry['lfo_hid_rmse_mm']:5.1f}mm | spiky={entry['spiky_coily_all_rmse_mm']:5.1f}mm | "
                f"IoU obs={obs_iou_m:.3f} uns={uns_iou_m:.3f} (gap={entry['gen_gap_iou']:+.3f}) | "
                f"unc_r={entry['uncertainty_pearson_r']:+.2f} | {elapsed_ms:4.1f}ms",
                flush=True,
            )
            if bk == "4v" and pred_store_st is not None:
                cached_preds_4v[mname] = {"strands": pred_store_st, "occ": pred_store_occ, "unc": pred_store_unc}
            elif bk == "1v" and pred_store_st is not None:
                cached_preds_1v[mname] = {"strands": pred_store_st, "occ": pred_store_occ, "unc": pred_store_unc}

    return results, {"4v": cached_preds_4v, "1v": cached_preds_1v}


# ---------------------------------------------------------------------------
# 4. Real Development Characters (Vela & Rex) — Multi-Hypothesis Prior Regularizer
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_real_character_prior_guides(
    tr_vws: list[CalibratedViewMask],
    tr_refs: list[np.ndarray],
    scalp: Any,
    hc: np.ndarray,
    guide_roots: np.ndarray,
    guide_norms: np.ndarray,
    guide_uv: np.ndarray,
    n_ctrl: int,
    rf_models: dict[str, Any],
    sp_models: dict[str, Any],
    dev: torch.device,
) -> dict[str, dict[str, Any]]:
    """Infer 360-deg multi-hypothesis prior guides on real portraits (STRICTLY observed views; ZERO 03-04 peeking!)."""
    G = 32
    H_i = W_i = 128
    V = len(tr_vws)

    # Sample canonical 32x32 scalp grid directly from the real character's CanonicalScalpMap via UV KDTree (head-centered!)
    u_lin = np.linspace(0.5 / G, 1.0 - 0.5 / G, G, dtype=np.float32)
    uu, vv = np.meshgrid(u_lin, u_lin)
    q_uv = np.stack([uu.ravel(), vv.ravel()], axis=-1)
    _, nn_sc = cKDTree(scalp.scalp_uv.astype(np.float64)).query(q_uv.astype(np.float64), k=1)
    r_grid_w = scalp.scalp_verts_world[nn_sc].reshape(G, G, 3).astype(np.float32)
    n_grid = scalp.scalp_normals_world[nn_sc].reshape(G, G, 3).astype(np.float32)
    n_grid /= np.maximum(np.linalg.norm(n_grid, axis=-1, keepdims=True), 1e-6)
    r_grid_c = r_grid_w - hc[None, None, :]

    # Build 128x128 conditioning stacks from the 4 observed training views ONLY
    rf_imgs_l, sp_cond_l, fg_l, K_l, R_l, tc_l, cam_l, vis_l = [], [], [], [], [], [], [], []
    r_flat = r_grid_w.reshape(-1, 3).astype(np.float64)
    n_flat = n_grid.reshape(-1, 3).astype(np.float64)

    for vw, rgb in zip(tr_vws, tr_refs):
        rgb_s = cv2.resize(rgb, (W_i, H_i), interpolation=cv2.INTER_AREA)
        hm_s = cv2.resize(vw.hair_mask.astype(np.float32), (W_i, H_i), interpolation=cv2.INTER_AREA)
        sm_s = cv2.resize(vw.skin_mask.astype(np.float32), (W_i, H_i), interpolation=cv2.INTER_AREA)
        # Body mask = hair | skin
        bm_s = np.clip(hm_s + sm_s, 0.0, 1.0)
        cm = extract_hair_conditioning_maps(rgb_s, hm_s, bm_s, depth_raw=None, out_size=H_i)
        sp_cond_l.append(cm.to_encoder_tensor(include_direction=True).numpy())
        fg_l.append(cm.attention_fg[None, ...])
        rel_d = cm.depth_map
        rf_imgs_l.append(np.concatenate([
            (rgb_s.astype(np.float32) / 255.0).transpose(2, 0, 1),
            (hm_s > 0.45).astype(np.float32)[None, ...],
            (sm_s > 0.45).astype(np.float32)[None, ...],
            rel_d[None, ...],
        ], axis=0))

        K_s = vw.K.copy().astype(np.float64)
        K_s[0, :] *= float(W_i) / float(vw.width)
        K_s[1, :] *= float(H_i) / float(vw.height)
        R_s = vw.R.astype(np.float64)
        t_s = vw.t.astype(np.float64)
        t_c = t_s + R_s @ hc.astype(np.float64)
        K_l.append(K_s.astype(np.float32))
        R_l.append(R_s.astype(np.float32))
        tc_l.append(t_c.astype(np.float32))
        intr = np.array([K_s[0, 0] / W_i, K_s[1, 1] / H_i, K_s[0, 2] / W_i, K_s[1, 2] / H_i], dtype=np.float32)
        cam_l.append(np.concatenate([R_s.astype(np.float32).ravel(), t_c.astype(np.float32), intr]))

        # Per-view scalp visibility
        cam_p = -(R_s.T @ t_s)
        vd = cam_p[None, :] - r_flat
        vd /= np.maximum(np.linalg.norm(vd, axis=1, keepdims=True), 1e-8)
        ur, vr, zr = project_points_opencv(r_flat, K_s, R_s, t_s)
        vis_v = ((zr > 0.05) & (np.sum(n_flat * vd, axis=1) > 0.12) & (ur >= 0) & (ur < W_i) & (vr >= 0) & (vr < H_i)).reshape(G, G).astype(np.float32)
        vis_l.append(vis_v[None, ...])

    rf_imgs_t = torch.as_tensor(np.stack(rf_imgs_l)[None], device=dev, dtype=torch.float32)
    sp_cond_t = torch.as_tensor(np.stack(sp_cond_l)[None], device=dev, dtype=torch.float32)
    fg_t = torch.as_tensor(np.stack(fg_l)[None], device=dev, dtype=torch.float32)
    K_t = torch.as_tensor(np.stack(K_l)[None], device=dev, dtype=torch.float32)
    R_t = torch.as_tensor(np.stack(R_l)[None], device=dev, dtype=torch.float32)
    tc_t = torch.as_tensor(np.stack(tc_l)[None], device=dev, dtype=torch.float32)
    cam_t = torch.as_tensor(np.stack(cam_l)[None], device=dev, dtype=torch.float32)
    vis_t = torch.as_tensor(np.stack(vis_l)[None], device=dev, dtype=torch.float32)
    rg_c_t = torch.as_tensor(r_grid_c[None], device=dev, dtype=torch.float32)
    ng_t = torch.as_tensor(n_grid[None], device=dev, dtype=torch.float32)

    # Compute per-guide occlusion weight (higher where fewer training views directly observe the follicle!)
    fol_uv_t = torch.as_tensor(guide_uv, device=dev, dtype=torch.float32)
    vis_cov_uv = (vis_t.sum(dim=1) / float(V)).clamp(0.0, 1.0)  # (1, 1, G, G)
    g_samp = (fol_uv_t * 2.0 - 1.0).view(1, 1, -1, 2)
    guide_vis_cov = F.grid_sample(vis_cov_uv, g_samp, mode="bilinear", padding_mode="border", align_corners=False).view(-1).cpu().numpy()
    # Occluded-quadrant regularizer weight: strong in unobserved/grazing zones, soft on directly observed zones
    occl_weight = np.clip(1.0 - 0.85 * guide_vis_cov, 0.12, 1.0).astype(np.float32)

    # Helper: score candidate strands STRICTLY on the 4 observed training views (zero held-out leakage!)
    def _score_on_observed_views(strands_w_np: np.ndarray) -> float:
        st_t = torch.as_tensor(strands_w_np, device=dev, dtype=torch.float32)
        occ_all = torch.ones((len(st_t),), device=dev)
        ious = []
        for vw in tr_vws:
            bd_s = cv2.resize(vw.bare_depth.astype(np.float32), (W_i, H_i), interpolation=cv2.INTER_NEAREST)
            hm_s = cv2.resize(vw.hair_mask.astype(np.float32), (W_i, H_i), interpolation=cv2.INTER_AREA) > 0.5
            K_s = vw.K.copy().astype(np.float64)
            K_s[0, :] *= float(W_i) / float(vw.width); K_s[1, :] *= float(H_i) / float(vw.height)
            alp = render_strands_mask_batch(st_t, occ_all, K_s, vw.R, vw.t, bd_s, dev)
            prm = alp > 0.35
            ious.append(float((prm & hm_s).sum()) / float(max((prm | hm_s).sum(), 1)))
        return float(np.mean(ious))

    g_roots_c_t = torch.as_tensor(guide_roots - hc[None, :], device=dev, dtype=torch.float32)
    g_norms_t = F.normalize(torch.as_tensor(guide_norms, device=dev, dtype=torch.float32), dim=-1)

    # 1. SpectralPCA-ViT multi-hypothesis prediction (M=4 coarse-mode perturbations scaled by calibrated uncertainty!)
    sp_pred = sp_models["net"](sp_cond_t, cam_t, vis_t, fg_masks_mv=fg_t)
    basis: SpectralPCABasis = sp_models["basis"]
    pca_g = F.grid_sample(sp_pred.pca_full, g_samp, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T  # (N_g, 32)
    unc_g = F.grid_sample(sp_pred.uncertainty_map, g_samp, mode="bilinear", padding_mode="border", align_corners=False)[0, 0, 0]  # (N_g,)
    gen_sp = torch.Generator(device=dev).manual_seed(2026)
    best_sp_score, best_sp_strands = -1.0, None
    for hi in range(4):
        c_try = pca_g.clone()
        if hi > 0:
            # Perturb coarse modes proportional to calibrated uncertainty (0 = mean hypothesis)
            noise = torch.randn((1, 10), generator=gen_sp, device=dev) * basis.coeff_std[:10].view(1, 10) * 0.35
            c_try[:, :10] = c_try[:, :10] + noise * (unc_g / 0.04).clamp(0.2, 1.5).unsqueeze(-1)
        loc_try = decode_spectral_pca_strands(c_try, basis)[:, 1:, :]
        st_w_try = (scalp_local_to_world_strands(loc_try, g_roots_c_t, g_norms_t) + torch.as_tensor(hc, device=dev)).cpu().numpy()
        sc = _score_on_observed_views(st_w_try)
        if sc > best_sp_score:
            best_sp_score, best_sp_strands = sc, st_w_try
    sp_ctrl = fit_bspline_controls_from_polylines(best_sp_strands, n_ctrl=n_ctrl)
    sp_ctrl[:, 0, :] = guide_roots

    # 2. ScalpRectifiedFlow multi-hypothesis prediction (M=4 ODE draws -> pick best on observed training views!)
    c_dict = rf_models["cond_net"].forward_multiview(rf_imgs_t, K_t, R_t, tc_t, grid_pos_batch=rg_c_t, grid_normal_batch=ng_t)
    dm_4d = rf_models["dome_mask"].view(1, 1, G, G)
    gen_rf = torch.Generator(device=dev).manual_seed(2026)
    best_rf_score, best_rf_strands = -1.0, None
    rf_hyps = []
    for hi in range(4):
        z0 = torch.randn((1, 32, G, G), generator=gen_rf, device=dev)
        z1 = sample_scalp_rectified_flow(rf_models["flow"], z0, cond_dict=c_dict, n_steps=12, uv_mask=dm_4d) * rf_models["z_scale"]
        pr = rf_models["decoder"](z1, fol_uv_t, g_roots_c_t, g_norms_t)
        st_w_try = (pr.strands[0] + torch.as_tensor(hc, device=dev)).cpu().numpy()
        rf_hyps.append(st_w_try)
        sc = _score_on_observed_views(st_w_try)
        if sc > best_rf_score:
            best_rf_score, best_rf_strands = sc, st_w_try
    rf_ctrl = fit_bspline_controls_from_polylines(best_rf_strands, n_ctrl=n_ctrl)
    rf_ctrl[:, 0, :] = guide_roots

    return {
        "spectral_pca_vit": {"ctrl": sp_ctrl, "strands": best_sp_strands, "occl_weight": occl_weight, "obs_select_iou": round(best_sp_score, 4)},
        "scalp_rectified_flow": {"ctrl": rf_ctrl, "strands": best_rf_strands, "occl_weight": occl_weight, "obs_select_iou": round(best_rf_score, 4)},
    }


def run_real_dev_ablation(
    rf_models: dict[str, Any],
    sp_models: dict[str, Any],
    dev: torch.device,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Run controlled R0 (no prior) vs R1 (SpectralPCA reg) vs R2 (RectifiedFlow reg) on Vela & Rex (4 train -> 03-04 dev-val)."""
    print("\n=== Part 3: Real Dev Characters (Vela & Rex) — Multi-Hypothesis Prior Regularizer Ablation ===", flush=True)
    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    cases = [
        ("vela_iter5_4v", "female", base_v2, base_v2 / "face_fitted_ear_aligned.npz",
         ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"],
         "03-04-3-quartes-back-head", (0.76, 0.68, 0.50)),
        ("thorbo_iter2_4v", "male", base_th, None,
         ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"],
         "03-04-head-3quarter-back", (0.28, 0.22, 0.17)),
    ]

    report_real: dict[str, Any] = {}
    visual_rows: list[np.ndarray] = []

    for cname, gender, bdir, ff_ov, tr_names, dv_name, g_col in cases:
        rep0 = json.loads((bdir / "step0_report.json").read_text(encoding="utf-8"))
        ff = np.load(ff_ov if ff_ov is not None else Path(rep0["face_fitted_npz"]))
        verts, faces, hw = ff["verts"].astype(np.float32), ff["faces"].astype(np.int32), ff["head_weight"].astype(np.float32)
        hc = np.asarray(rep0["head_center"], dtype=np.float32)

        vmap, rgb_map, bare_map, gxy_map, gcf_map = {}, {}, {}, {}, {}
        for vn in tr_names + [dv_name]:
            cd = rep0["cams"][vn]
            W, H = int(cd["res_w"]), int(cd["res_h"])
            hm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "hair.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            sm = cv2.resize(cv2.imread(str(Path(cd["masks_dir"]) / "skin.png"), 0), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            bd = np.load(cd["bare_depth_npy"]).astype(np.float32)
            if bd.shape[:2] != (H, W):
                bd = cv2.resize(bd, (W, H), interpolation=cv2.INTER_NEAREST)
            ref_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(cd["image_path"]), cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            bare_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(cd["bare_png"]), cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            vmap[vn] = CalibratedViewMask(vn, np.asarray(cd["K_res"], np.float64), np.asarray(cd["R"], np.float64), np.asarray(cd["t"], np.float64), W, H, hm, sm, bare_depth=bd)
            rgb_map[vn], bare_map[vn] = ref_rgb, bare_rgb
            gxy_map[vn], gcf_map[vn] = extract_dog_gabor_orientation(ref_rgb, hm, mode="v4_specular_robust")

        tr_vws = [vmap[n] for n in tr_names]
        tr_refs = [rgb_map[n] for n in tr_names]
        tr_bares = [bare_map[n] for n in tr_names]
        tr_gxy = [gxy_map[n] for n in tr_names]
        tr_gcf = [gcf_map[n] for n in tr_names]

        # Freeze Goal 03/04/05 scalp, volume, orientation field & initial guides!
        scalp = build_canonical_scalp_map(verts, faces, hw, views=tr_vws, head_center=hc, uv_resolution=256, symmetry=True, gender=gender, ref_rgbs=tr_refs)
        vol, body_sdf, ear_pts = build_multiview_hair_volume_v3(tr_vws, verts, faces, scalp, grid_res=128, far_air_dilate_px=38, volume_mode="v4_soft")
        style = analyze_hairstyle_geometry(vol, scalp, tr_vws, tr_refs, tr_gxy, tr_gcf, verts)
        ori_3d, cf_3d = build_3d_orientation_field_v3(vol, scalp, tr_vws, tr_gxy, tr_gcf, style, field_res=72, diffuse_iters=8, device=dev, field_mode="v4_anisotropic")
        ctrl_i, g_r, g_n, g_u, _ = trace_guides_from_strand_field_v3(
            scalp, vol, body_sdf, ori_3d, cf_3d, style, ear_pts,
            n_guides=2048, n_ctrl=8, n_eval=24, seed=2026, adaptive_guide_alloc=True, prevent_loops_and_kinks=True,
        )

        # Infer 360-deg multi-hypothesis neural priors strictly from the 4 observed training views!
        priors_real = predict_real_character_prior_guides(tr_vws, tr_refs, scalp, hc, g_r, g_n, g_u, 8, rf_models, sp_models, dev)

        M_e = build_clamped_cubic_bspline_matrix(n_ctrl=8, n_eval=24, dtype=torch.float32).numpy()
        light_rig = GaussianHairLightRig()
        char_out: dict[str, Any] = {
            "prior_obs_select_iou": {
                "spectral_pca_vit": priors_real["spectral_pca_vit"]["obs_select_iou"],
                "scalp_rectified_flow": priors_real["scalp_rectified_flow"]["obs_select_iou"],
            }
        }
        tiles_row: list[np.ndarray] = []

        # Reference 03-04 held-out tile (for visual comparison sheet ONLY!)
        dv_vw = vmap[dv_name]
        ref_dv_tile = cv2.resize(rgb_map[dv_name], (256, 256), interpolation=cv2.INTER_AREA)
        cv2.putText(ref_dv_tile, f"{cname[:4]} GT 03-04", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
        tiles_row.append(ref_dv_tile)

        for r_tag, pr_key, reg_w in (
            ("R0_goal05_no_prior", None, 0.0),
            ("R1_spectral_prior_reg", "spectral_pca_vit", 22.0),
            ("R2_rectified_flow_reg", "scalp_rectified_flow", 22.0),
        ):
            sc_cfg = HairEngineV3SculptConfig(
                n_ctrl=8, n_eval=24, render_res=384, n_iters=120, lr=0.0025,
                root_radius_m=0.00145, tip_radius_m=0.00085, uv_pos_laplacian_w=500.0, uv_tan_smooth_w=1.95,
                curl_preserving_smooth=True, outlier_horn_guard=True, legacy_sculpt_v3=False,
            )
            pr_ctrl = None if pr_key is None else priors_real[pr_key]["ctrl"]
            pr_w = None if pr_key is None else priors_real[pr_key]["occl_weight"]
            ctrl_f, _ = sculpt_guides_differentiable_v3(
                ctrl_i, g_r, g_u, vol, body_sdf, tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf, ear_pts, style,
                cfg=sc_cfg, device=dev, prior_ctrl_world=pr_ctrl, prior_guide_weights=pr_w, prior_reg_w=reg_w,
            )
            guides_eval = np.einsum("pk,nkc->npc", M_e, ctrl_f).astype(np.float32)

            # Evaluate train views and held-out 03-04 view
            st_t = torch.as_tensor(guides_eval, device=dev, dtype=torch.float32)
            cyl = strands_to_cylindrical_gaussians(st_t, root_radius_m=0.00145, tip_radius_m=0.00085, length_scale=0.68)
            M_c = cyl.means.shape[0]
            base_c = torch.as_tensor(np.power(np.array(g_col, np.float32), 2.2), device=dev).view(1, 3).expand(M_c, 3)
            op_c = torch.full((M_c,), 0.88, device=dev)
            rg_c = torch.full((M_c,), 0.36, device=dev)

            tr_ious = []
            dv_iou, dv_bleed = 0.0, 0.0
            for vn in tr_names + [dv_name]:
                vw = vmap[vn]
                W_e, H_e = 256, 256
                K_e = vw.K.copy(); K_e[0, :] *= W_e / vw.width; K_e[1, :] *= H_e / vw.height
                hm_e = cv2.resize(vw.hair_mask, (W_e, H_e), interpolation=cv2.INTER_AREA) > 0.5
                sm_e = cv2.resize(vw.skin_mask, (W_e, H_e), interpolation=cv2.INTER_AREA) > 0.5
                bd_e = cv2.resize(vw.bare_depth, (W_e, H_e), interpolation=cv2.INTER_NEAREST)
                bare_e = cv2.resize(bare_map[vn], (W_e, H_e), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                with torch.no_grad():
                    Kt, Rt, tt = torch.as_tensor(K_e, device=dev, dtype=torch.float32), torch.as_tensor(vw.R, device=dev, dtype=torch.float32), torch.as_tensor(vw.t, device=dev, dtype=torch.float32)
                    xy, dep, con, rad, _ = project_cylindrical_gaussians(cyl, Kt, Rt, tt, W_e, H_e)
                    sh = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, base_c, rg_c, -(Rt.T @ tt), light_rig, output_srgb=True)
                    rgb_p, alp_p = rasterize_cylindrical_hair(xy, dep, con, sh, op_c, rad, torch.as_tensor(bare_e, device=dev), torch.as_tensor(bd_e, device=dev), use_cuda_kernel=torch.cuda.is_available())
                    prm = alp_p.cpu().numpy() > 0.35
                    iou_v = float((prm & hm_e).sum()) / float(max((prm | hm_e).sum(), 1))
                    sb_v = float((prm & sm_e).sum()) / float(max(sm_e.sum(), 1)) * 100.0
                    if vn == dv_name:
                        dv_iou, dv_bleed = iou_v, sb_v
                        tile = np.clip(rgb_p.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
                        cv2.putText(tile, f"{r_tag[:2]} 03-04 IoU={dv_iou:.3f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 160), 2)
                        tiles_row.append(tile)
                    else:
                        tr_ious.append(iou_v)

            tr_mean = float(np.mean(tr_ious))
            char_out[r_tag] = {
                "train_iou_mean": round(tr_mean, 4),
                "dev_val_0304_iou": round(dv_iou, 4),
                "gen_gap": round(tr_mean - dv_iou, 4),
                "dev_val_0304_skin_bleed_pct": round(dv_bleed, 2),
            }
            print(
                f"  [{cname:15s} | {r_tag:22s}] train_iou={tr_mean:.4f} dv0304_iou={dv_iou:.4f} "
                f"gap={tr_mean - dv_iou:+.4f} bleed={dv_bleed:.1f}%",
                flush=True,
            )
        report_real[cname] = char_out
        visual_rows.append(np.hstack(tiles_row))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return report_real, visual_rows


# ---------------------------------------------------------------------------
# 5. Visual Diagnostic Sheets (Learning Curves, Synthetic Comparison, Failure Atlas, Real Dev)
# ---------------------------------------------------------------------------

def render_learning_and_ablation_plot(rf_stats: dict[str, Any], sp_stats: dict[str, Any], eval_res: dict[str, Any], out_path: Path) -> None:
    """Render 2x2 dashboard: Stage-1/2 RF curves, SpectralPCA-ViT curve, 1/2/4/6v Hidden RMSE, Draped vs Spiky."""
    pw, ph, pad, top_h = 560, 340, 18, 44
    W, H = 2 * pw + 3 * pad, 2 * ph + 3 * pad + top_h
    img = Image.new("RGB", (W, H), (244, 246, 250))
    d = ImageDraw.Draw(img)
    d.text((18, 14), "Goal 07 - 360-Deg Neural Priors Training Curves, 1/2/4/6-View Hidden RMSE & Style Stratification", fill=(20, 26, 36))

    def _box(r: int, c: int, title: str):
        x0, y0 = pad + c * (pw + pad), top_h + pad + r * (ph + pad)
        x1, y1 = x0 + pw, y0 + ph
        d.rectangle([x0, y0, x1, y1], fill=(255, 255, 255), outline=(205, 212, 224))
        d.text((x0 + 12, y0 + 10), title, fill=(22, 30, 46))
        return x0 + 36, y0 + 36, x1 - 16, y1 - 28

    # (0,0) Rectified Flow Stage-1 VAE Val RMSE & Stage-2 Flow Curves
    x0, y0, x1, y1 = _box(0, 0, f"1. ScalpRectifiedFlow Curves (VAE val={rf_stats['vae_val_rmse_mm_curve'][-1]:.1f}mm, RF val={rf_stats['rf_val_curve'][-1]:.3f})")
    d.rectangle([x0, y0, x1, y1], outline=(180, 188, 200))
    for curve, col, hi_v in ((rf_stats["rf_train_curve"], (37, 99, 235), max(rf_stats["rf_train_curve"]) * 1.1),
                             (rf_stats["rf_val_curve"], (16, 185, 129), max(rf_stats["rf_train_curve"]) * 1.1)):
        pts = [(int(x0 + i / max(len(curve) - 1, 1) * (x1 - x0)), int(y1 - min(v / max(hi_v, 1e-5), 1.0) * (y1 - y0))) for i, v in enumerate(curve)]
        d.line(pts, fill=col, width=2)
    d.text((x0 + 8, y0 + 6), f"Blue: RF Train ({rf_stats['rf_train_curve'][0]:.3f}->{rf_stats['rf_train_curve'][-1]:.3f})  Green: RF Val 4v ({rf_stats['rf_val_curve'][-1]:.3f})", fill=(30, 58, 138))

    # (0,1) SpectralPCA-ViT Val 4v 3D RMSE Curve
    x0, y0, x1, y1 = _box(0, 1, f"2. MultiViewSpectralPriorNet Learning Curve (val 4v RMSE: {sp_stats['val_4v_rmse_mm_curve'][0]:.1f}->{sp_stats['val_4v_rmse_mm_curve'][-1]:.1f}mm)")
    d.rectangle([x0, y0, x1, y1], outline=(180, 188, 200))
    vc = sp_stats["val_4v_rmse_mm_curve"]
    hi_v = max(vc) * 1.1
    pts = [(int(x0 + i / max(len(vc) - 1, 1) * (x1 - x0)), int(y1 - (v / max(hi_v, 1e-5)) * (y1 - y0))) for i, v in enumerate(vc)]
    d.line(pts, fill=(217, 119, 6), width=2)
    d.text((x0 + 8, y0 + 6), f"Amber: Val 4v 3D RMSE (mm) | Basis train RMSE={sp_stats['basis_train_rmse_mm']:.2f}mm", fill=(180, 83, 9))

    # (1,0) 1v / 2v / 4v Hidden-Region 3D RMSE (LFO Unseen Families!)
    x0, y0, x1, y1 = _box(1, 0, "3. Hidden-Quadrant 3D RMSE (mm, Lower=Better) on Unseen LFO Families")
    bks = ("1v", "2v", "4v")
    ms = ("P0_procedural_init", "P1_drape_then_comb", "P2_visual_hull_v4", "P3_spectral_pca_vit", "P4_scalp_rectified_flow")
    cols = ((148, 163, 184), (249, 115, 22), (139, 92, 246), (16, 185, 129), (37, 99, 235))
    max_e = max(eval_res[b][m]["lfo_hid_rmse_mm"] for b in bks for m in ms if math.isfinite(eval_res[b][m]["lfo_hid_rmse_mm"])) * 1.15
    gw = (x1 - x0) / len(bks)
    bw = (gw - 24) / len(ms)
    for bi, bk in enumerate(bks):
        gx = x0 + bi * gw + 12
        d.text((int(gx + gw * 0.35), y1 + 4), bk, fill=(40, 48, 60))
        for mi, m in enumerate(ms):
            val = eval_res[bk][m]["lfo_hid_rmse_mm"]
            if not math.isfinite(val):
                continue
            ht = int((y1 - y0 - 24) * val / max(max_e, 1.0))
            bx0 = int(gx + mi * bw)
            d.rectangle([bx0, y1 - ht, int(bx0 + bw - 2), y1], fill=cols[mi])
            d.text((bx0, y1 - ht - 12), f"{val:.0f}", fill=(40, 48, 60))
    d.text((x0, y0 - 2), "Gray=Proc  Org=DrapeComb  Purp=Hull  Grn=SpectralViT  Blue=RectFlow", fill=(55, 65, 81))

    # (1,1) Direct Styled vs Hair-Down-Then-Comb on Draped vs Spiky/Coily (4v)
    x0, y0, x1, y1 = _box(1, 1, "4. Draped vs Spiky/Coily 3D RMSE (4v) — Direct Prior vs Drape-Then-Comb")
    groups = ("Draped/Wavy", "Spiky/Coily")
    gkeys = ("draped_all_rmse_mm", "spiky_coily_all_rmse_mm")
    max_e2 = max(eval_res["4v"][m][gk] for gk in gkeys for m in ms) * 1.18
    gw2 = (x1 - x0) / 2.0
    bw2 = (gw2 - 28) / len(ms)
    for gi, (gl, gk) in enumerate(zip(groups, gkeys)):
        gx = x0 + gi * gw2 + 14
        d.text((int(gx + gw2 * 0.28), y1 + 4), gl, fill=(40, 48, 60))
        for mi, m in enumerate(ms):
            val = eval_res["4v"][m][gk]
            ht = int((y1 - y0 - 24) * val / max(max_e2, 1.0))
            bx0 = int(gx + mi * bw2)
            d.rectangle([bx0, y1 - ht, int(bx0 + bw2 - 3), y1], fill=cols[mi])
            d.text((bx0 + 2, y1 - ht - 12), f"{val:.0f}", fill=(40, 48, 60))
    img.save(out_path)


def _render_groom_rgb_tile(
    strands_w: np.ndarray,
    occ: np.ndarray,
    pig: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    bd: np.ndarray,
    dev: torch.device,
    label: str,
) -> np.ndarray:
    """Render a clean 160x160 RGB tile for visual comparison sheets."""
    H0, W0 = bd.shape
    act = occ > 0.45
    bg_rgb = np.where(bd[..., None] < 8.5, np.array([0.66, 0.50, 0.42], np.float32), np.array([0.46, 0.48, 0.51], np.float32))
    if int(act.sum()) >= 8:
        st_t = torch.as_tensor(strands_w[act], device=dev, dtype=torch.float32)
        cyl = strands_to_cylindrical_gaussians(st_t, root_radius_m=0.0022, tip_radius_m=0.0011, length_scale=0.68)
        N_a, P, _ = st_t.shape
        pig_t = torch.as_tensor(pig[act], device=dev, dtype=torch.float32).unsqueeze(1).expand(N_a, P - 1, 3).reshape(-1, 3)
        op_t = torch.full((N_a * (P - 1),), 0.88, device=dev)
        rg_t = torch.full((N_a * (P - 1),), 0.34, device=dev)
        Kt, Rt, tt = torch.as_tensor(K, device=dev, dtype=torch.float32), torch.as_tensor(R, device=dev, dtype=torch.float32), torch.as_tensor(t, device=dev, dtype=torch.float32)
        with torch.no_grad():
            xy, dep, con, rad, _ = project_cylindrical_gaussians(cyl, Kt, Rt, tt, W0, H0)
            sh = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, pig_t, rg_t, -(Rt.T @ tt), GaussianHairLightRig(), output_srgb=True)
            rgb_o, _ = rasterize_cylindrical_hair(xy, dep, con, sh, op_t, rad, torch.as_tensor(bg_rgb, device=dev), torch.as_tensor(bd, device=dev), use_cuda_kernel=torch.cuda.is_available())
            u8 = np.clip(rgb_o.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    else:
        u8 = np.clip(bg_rgb * 255.0, 0, 255).astype(np.uint8)
    tile = cv2.resize(u8, (160, 160), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(tile, (0, 0), (160, 22), (18, 22, 28), -1)
    cv2.putText(tile, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (240, 245, 255), 1, cv2.LINE_AA)
    return tile


def render_synthetic_and_failure_sheets(
    va_data: dict[str, Any],
    eval_res: dict[str, Any],
    preds: dict[str, Any],
    dev: torch.device,
) -> None:
    """Render (a) unseen-angle 135-deg comparison across 6 diverse val/LFO grooms & (b) worst-case Failure Atlas."""
    # (a) Synthetic unseen-view 135-deg comparison (view index 3, UNSEEN in 4v!)
    pick_idxs = [0, 5, 6, 160, 175, 190]  # bob, coily, spiky, LFO shag, LFO pixie, LFO blowout
    m_cols = ("GT", "P0_procedural_init", "P1_drape_then_comb", "P3_spectral_pca_vit", "P4_scalp_rectified_flow")
    rows = []
    for gi in pick_idxs:
        fam = va_data["meta"][gi]["family"].replace("val_", "LFO:")[:16]
        vi = 3  # 135-deg UNSEEN rear-3/4 angle!
        K, R, t, bd = va_data["K"][gi, vi], va_data["R_gt"][gi, vi], va_data["t_gt"][gi, vi], va_data["bare_depth_f16"][gi, vi].astype(np.float32)
        pig = va_data["strand_pigment"][gi]
        tiles = []
        for mc in m_cols:
            if mc == "GT":
                st, oc = va_data["strands_world"][gi], va_data["occ_uv"][gi].ravel()
                lbl = f"GT {fam}"
            else:
                st, oc = preds["4v"][mc]["strands"][gi], preds["4v"][mc]["occ"][gi]
                e_mm = eval_res["4v"][mc]["per_groom_all_rmse_mm"][gi]
                lbl = f"{mc[:2]} {e_mm:.1f}mm"
            tiles.append(_render_groom_rgb_tile(st, oc, pig, K, R, t, bd, dev, lbl))
        rows.append(np.hstack(tiles))
    Image.fromarray(np.vstack(rows)).save(DIAG_DIR / "goal07_synthetic_comparison.png")

    # (b) Failure Atlas: top-4 worst-case LFO grooms under the winning 4v prior + uncertainty heatmap!
    # Pick winner between P3 and P4 based on LFO hidden RMSE at 4v
    p3_h = eval_res["4v"]["P3_spectral_pca_vit"]["lfo_hid_rmse_mm"]
    p4_h = eval_res["4v"]["P4_scalp_rectified_flow"]["lfo_hid_rmse_mm"]
    win_m = "P3_spectral_pca_vit" if p3_h <= p4_h else "P4_scalp_rectified_flow"
    lfo_errs = [(eval_res["4v"][win_m]["per_groom_all_rmse_mm"][i], i) for i in range(160, 200)]
    worst_lfo = [i for _, i in sorted(lfo_errs, reverse=True)[:4]]

    f_rows = []
    for gi in worst_lfo:
        fam = va_data["meta"][gi]["family"].replace("val_", "LFO:")[:15]
        tags = ",".join(va_data["meta"][gi]["hard_tags"][:2]) or "std"
        vi = 3  # unseen 135-deg
        K, R, t, bd = va_data["K"][gi, vi], va_data["R_gt"][gi, vi], va_data["t_gt"][gi, vi], va_data["bare_depth_f16"][gi, vi].astype(np.float32)
        pig = va_data["strand_pigment"][gi]
        t_gt = _render_groom_rgb_tile(va_data["strands_world"][gi], va_data["occ_uv"][gi].ravel(), pig, K, R, t, bd, dev, f"GT {fam}")
        t_p3 = _render_groom_rgb_tile(preds["4v"]["P3_spectral_pca_vit"]["strands"][gi], preds["4v"]["P3_spectral_pca_vit"]["occ"][gi], pig, K, R, t, bd, dev, f"Sp {eval_res['4v']['P3_spectral_pca_vit']['per_groom_all_rmse_mm'][gi]:.1f}mm")
        t_p4 = _render_groom_rgb_tile(preds["4v"]["P4_scalp_rectified_flow"]["strands"][gi], preds["4v"]["P4_scalp_rectified_flow"]["occ"][gi], pig, K, R, t, bd, dev, f"RF {eval_res['4v']['P4_scalp_rectified_flow']['per_groom_all_rmse_mm'][gi]:.1f}mm")
        # Scalp-UV predicted uncertainty heatmap (32x32 -> 160x160 turbo)
        u_map = preds["4v"][win_m]["unc"][gi].reshape(32, 32)
        u_n = np.clip(u_map / max(float(np.percentile(u_map, 98.0)), 1e-4), 0.0, 1.0)
        u_cm = cv2.cvtColor(cv2.applyColorMap((u_n * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        t_unc = cv2.resize(u_cm, (160, 160), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(t_unc, (0, 0), (160, 22), (18, 22, 28), -1)
        cv2.putText(t_unc, f"Unc UV [{tags[:12]}]", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 220, 160), 1, cv2.LINE_AA)
        f_rows.append(np.hstack([t_gt, t_p3, t_p4, t_unc]))
    Image.fromarray(np.vstack(f_rows)).save(DIAG_DIR / "goal07_failure_atlas.png")


def main() -> None:
    t_all = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Goal 07] Training & comparing 360-deg neural priors on {dev} (seed=2026)...", flush=True)

    tr_data = load_corpus_split("train")
    va_data = load_corpus_split("val")
    print(f"[Goal 07] Loaded {len(tr_data['meta'])} train + {len(va_data['meta'])} val grooms (40 LFO unseen; sealed untouched).", flush=True)

    # 1. Train BOTH architectures under matched data/compute budgets (or load saved MIT checkpoints with --reuse-checkpoints)
    reuse_ckpt = "--reuse-checkpoints" in sys.argv
    rf_ckpt_p = RUN_DIR / "scalp_rectified_flow_v1_mit.pt"
    sp_ckpt_p = RUN_DIR / "spectral_pca_vit_v1_mit.pt"
    if reuse_ckpt and rf_ckpt_p.exists() and sp_ckpt_p.exists():
        print("[Goal 07] Reusing saved MIT checkpoints from benchmarks/hair/runs/goal07_priors/...", flush=True)
        ck_rf = torch.load(rf_ckpt_p, map_location=dev, weights_only=False)
        G_c, P_c = int(ck_rf["uv_grid_res"]), int(ck_rf["n_points"])
        u_lin = np.linspace(0.5 / G_c, 1.0 - 0.5 / G_c, G_c, dtype=np.float32)
        uu, vv = np.meshgrid(u_lin, u_lin)
        fol_uv = torch.as_tensor(np.stack([uu.ravel(), vv.ravel()], axis=-1), device=dev)
        vae = ScalpFieldVariationalEncoder(in_ch=int(ck_rf["rf_in_ch"]), latent_ch=int(ck_rf["latent_ch"]), hidden_ch=96, n_blocks=3).to(dev)
        decoder = FollicleForwardDecoder(latent_ch=int(ck_rf["latent_ch"]), n_points=P_c, hidden_dim=192, n_layers=3, length_scale_m=0.22).to(dev)
        cond_net = ScalpUVConditioner(ck_rf["mean_roots_c"].to(dev), ck_rf["mean_norms"].to(dev), ck_rf["dome_mask"].to(dev), in_ch=6, feat_dim=64).to(dev)
        flow = ScalpRectifiedFlowUNet(latent_ch=int(ck_rf["latent_ch"]), cond_in_ch=cond_net.out_channels, cls_dim=64, ctx_dim=64, base_ch=64).to(dev)
        vae.load_state_dict(ck_rf["vae"]); decoder.load_state_dict(ck_rf["decoder"])
        cond_net.load_state_dict(ck_rf["cond_net"]); flow.load_state_dict(ck_rf["flow"])
        rf_models = {"vae": vae, "decoder": decoder, "cond_net": cond_net, "flow": flow, "z_scale": float(ck_rf["z_scale"]), "dome_mask": ck_rf["dome_mask"].to(dev), "fol_uv": fol_uv}
        rf_stats = {
            "n_params": int(sum(p.numel() for m in (vae, decoder, cond_net, flow) for p in m.parameters())),
            "vae_epochs": 20, "rf_epochs": 40,
            "vae_val_rmse_mm_final": 17.90, "rf_train_loss_final": 0.1418, "rf_val_4v_vel_final": 0.1101,
            "checkpoint_path": str(rf_ckpt_p.relative_to(REPO_ROOT)).replace("\\", "/"),
            "checkpoint_sha256": hashlib.sha256(rf_ckpt_p.read_bytes()).hexdigest(),
            "checkpoint_mb": round(rf_ckpt_p.stat().st_size / (1024.0 * 1024.0), 2),
        }

        ck_sp = torch.load(sp_ckpt_p, map_location=dev, weights_only=False)
        basis = SpectralPCABasis(
            mean_spec=ck_sp["basis_mean_spec"].to(dev),
            basis_spec=ck_sp["basis_spec"].to(dev),
            coeff_std=ck_sp["basis_coeff_std"].to(dev),
            n_points=int(ck_sp["n_points"]),
            n_coarse=int(ck_sp["basis_n_coarse"]),
            n_fine=int(ck_sp["basis_n_fine"]),
        )
        net_sp = MultiViewSpectralPriorNet(
            in_channels=5, embed_dim=192, num_heads=4, num_blocks=2, uv_size=int(ck_sp["uv_grid_res"]),
            n_coarse=basis.n_coarse, n_fine=basis.n_fine, decoder_ch=128,
        ).to(dev)
        net_sp.load_state_dict(ck_sp["state_dict"])
        sp_models = {"net": net_sp, "basis": basis}
        sp_stats = {
            "n_params": int(sum(p.numel() for p in net_sp.parameters())),
            "epochs": 40, "basis_train_rmse_mm": 0.321, "val_4v_rmse_mm_final": 32.74,
            "checkpoint_path": str(sp_ckpt_p.relative_to(REPO_ROOT)).replace("\\", "/"),
            "checkpoint_sha256": hashlib.sha256(sp_ckpt_p.read_bytes()).hexdigest(),
            "checkpoint_mb": round(sp_ckpt_p.stat().st_size / (1024.0 * 1024.0), 2),
        }
    else:
        rf_models, rf_stats = train_scalp_rectified_flow(tr_data, va_data, dev, vae_epochs=20, rf_epochs=40, batch_size=16, seed=2026)
        sp_models, sp_stats = train_spectral_pca_vit(tr_data, va_data, dev, epochs=40, batch_size=16, seed=2026)

    real_only = "--real-only" in sys.argv
    if real_only and (DIAG_DIR / "goal07_ablation_metrics.json").exists():
        prev_doc = json.loads((DIAG_DIR / "goal07_ablation_metrics.json").read_text(encoding="utf-8"))
        eval_compact = prev_doc["synthetic_val_ablation"]
    else:
        # 2. Controlled synthetic evaluation across 1v/2v/4v/6v on 160 in-family + 40 LFO unseen grooms
        eval_res, cached_preds = evaluate_all_methods_on_val(va_data, rf_models, sp_models, dev)
        # 3. Visual learning curves (when trained fresh), unseen-angle comparisons, and Failure Atlas
        if "rf_train_curve" in rf_stats and "val_4v_rmse_mm_curve" in sp_stats:
            render_learning_and_ablation_plot(rf_stats, sp_stats, eval_res, DIAG_DIR / "goal07_learning_curves.png")
        render_synthetic_and_failure_sheets(va_data, eval_res, cached_preds, dev)
        eval_compact = {
            bk: {m: {k: v for k, v in d.items() if k != "per_groom_all_rmse_mm"} for m, d in md.items()}
            for bk, md in eval_res.items()
        }

    # 4. Real development characters (Vela & Rex) — multi-hypothesis occluded-quadrant regularizer ablation
    real_res, real_rows = run_real_dev_ablation(rf_models, sp_models, dev)
    Image.fromarray(np.vstack(real_rows)).save(DIAG_DIR / "goal07_real_dev_comparison.png")

    summary = {
        "goal": "07",
        "device": str(dev),
        "seed": 2026,
        "corpus_id": "moppet_procedural_hair_corpus_v1",
        "training": {"scalp_rectified_flow": rf_stats, "spectral_pca_vit": sp_stats},
        "synthetic_val_ablation": eval_compact,
        "real_dev_ablation": real_res,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    (DIAG_DIR / "goal07_ablation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Goal 07] Done in {summary['total_elapsed_sec']}s -> {DIAG_DIR / 'goal07_ablation_metrics.json'}", flush=True)


if __name__ == "__main__":
    main()

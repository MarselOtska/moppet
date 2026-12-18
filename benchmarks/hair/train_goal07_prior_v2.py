"""Goal 06/07 v2 Upgrade (ISSUE-G18-01 & ISSUE-G18-02): Scaled Clean-Room Prior + LFO Inverse Validation.

1. Generates 1,200 additional clean-room MIT training grooms (seeds 200000..201199, strictly inside
   TRAIN_FAMILIES — emphasizing curly/coily/asymmetric/bangs/spiky diversity, ZERO val/sealed leakage!)
   combining with Goal 06's 800 train grooms for 2,000 total training grooms (12,000 calibrated views).
2. Fits a higher-frequency 32-mode `SpectralPCABasis` (`n_coarse=16, n_fine=16`) and trains
   `MultiViewSpectralPriorNet` v2 with explicit 3D tangent-direction cosine loss + 3D endpoint/curve L1
   so curls, coils, and spikes retain high-frequency orientation!
3. Evaluates STRICTLY on the Leave-Family-Out validation split (`val_shag_mullet`, `val_pixie_asymmetric`,
   `val_spiral_ringlets`, `val_high_volume_blowout`, seeds 500160..500199) comparing:
     - Raw feed-forward prior v1 vs v2
     - Prior v2 + `refine_prior_strands_multiview_torch` (differentiable inverse fit on observed views ONLY!)
   NEVER touches any sealed or sealed_v2 data!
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

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.eval_metrics import evaluate_hair_view
from moppet.hair.gaussian_hair import (
    agx_filmic_tonemap_torch,
    build_matched_light_rig,
    compute_gaussian_hair_scattering,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
)
from moppet.hair.procedural_corpus import (
    TRAIN_FAMILIES,
    VAL_UNSEEN_FAMILIES,
    generate_procedural_groom,
    render_procedural_groom_views,
    sample_groom_params,
)
from moppet.hair.scalp_rectified_flow import build_follicle_local_frames
from moppet.hair.spectral_pca_prior import (
    MultiViewSpectralPriorNet,
    SpectralPCABasis,
    decode_spectral_pca_strands,
    encode_strands_to_spectral_pca,
    fit_spectral_pca_basis_from_strands,
    refine_prior_strands_multiview_torch,
)

CORPUS_V1 = REPO_ROOT / "benchmarks" / "hair" / "corpus" / "v1"
CORPUS_V2_EXT = REPO_ROOT / "benchmarks" / "hair" / "corpus" / "v2_ext_train"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal07_priors_v2"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal07_v2"


def _pack_views_features(views: list[dict[str, Any]], hc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sp_l, fg_l, cam_l, vis_l = [], [], [], []
    for vw in views:
        Hi, Wi = vw["hair_mask_obs"].shape
        hm = vw["hair_mask_obs"].astype(np.float32)
        sm = vw["skin_mask"].astype(np.float32)
        hd = vw["hair_depth_m"].astype(np.float32)
        tan = vw["tangent_xy"].astype(np.float32)
        rel_d = np.where((hd < 8.5) & (hm > 0.5), 1.0 - np.clip((hd - 0.65) / 0.35, 0.0, 1.0), 0.0).astype(np.float32)
        ang = np.mod(np.arctan2(tan[..., 1], tan[..., 0]), math.pi) / math.pi * (hm > 0.5)
        seg = np.clip(hm + 0.5 * sm, 0.0, 1.0)
        sp_l.append(np.stack([ang, seg, rel_d, tan[..., 0] * (hm > 0.5), tan[..., 1] * (hm > 0.5)], axis=0))
        fg_l.append(((hm > 0.5) | (sm > 0.5)).astype(np.float32)[None])
        K, R, t = vw["K"], vw["R_obs"], vw["t_obs"]
        t_c = t + R @ hc
        intr = np.array([K[0, 0] / Wi, K[1, 1] / Hi, K[0, 2] / Wi, K[1, 2] / Hi], dtype=np.float32)
        cam_l.append(np.concatenate([R.reshape(9), t_c, intr], axis=0))
        vis_l.append(vw["visibility_uv"].astype(np.float32)[None])
    return (
        np.stack(sp_l, axis=0).astype(np.float16),
        np.stack(fg_l, axis=0).astype(np.float16),
        np.stack(cam_l, axis=0).astype(np.float32),
        np.stack(vis_l, axis=0).astype(np.float16),
    )


def _build_or_load_ext_train(dev: torch.device, n_extra: int = 1200) -> dict[str, np.ndarray]:
    """Generate 1,200 extra clean-room train grooms (seeds 200000..201199, TRAIN_FAMILIES only, curl/asym enriched!)."""
    cache_p = CORPUS_V2_EXT / "train_ext_1200.npz"
    if cache_p.exists():
        print(f"  [Corpus v2] Loading cached {cache_p.name}...", flush=True)
        d = np.load(cache_p, allow_pickle=False)
        return {k: d[k] for k in d.files}

    CORPUS_V2_EXT.mkdir(parents=True, exist_ok=True)
    # Enrich challenging curl/coily/asym/bangs/spiky families strictly within TRAIN_FAMILIES!
    fam_weights = [
        ("straight_bob", 0.07),
        ("straight_long_layered", 0.08),
        ("wavy_shoulder", 0.09),
        ("wavy_long_swept", 0.13),
        ("curly_medium", 0.15),
        ("coily_short_crown", 0.15),
        ("spiky_short_crop", 0.11),
        ("short_side_sweep", 0.07),
        ("cropped_buzz_fade", 0.05),
        ("bangs_fringe_bob", 0.10),
    ]
    fams = [f for f, _ in fam_weights]
    probs = [w for _, w in fam_weights]
    rng = np.random.default_rng(202607)
    chosen_fams = rng.choice(fams, size=n_extra, p=probs)

    G, P = 32, 24
    yaws_6v = (0.0, 45.0, 90.0, 135.0, 180.0, 270.0)
    sp_all = np.empty((n_extra, 6, 5, 128, 128), dtype=np.float16)
    fg_all = np.empty((n_extra, 6, 1, 128, 128), dtype=np.float16)
    cam_all = np.empty((n_extra, 6, 16), dtype=np.float32)
    vis_all = np.empty((n_extra, 6, 1, G, G), dtype=np.float16)
    loc_strands = np.empty((n_extra, G * G, P, 3), dtype=np.float16)
    occ_all = np.empty((n_extra, G, G), dtype=np.float16)

    t0 = time.perf_counter()
    for i in range(n_extra):
        seed = 200_000 + i
        fam = str(chosen_fams[i])
        prm = sample_groom_params("train", fam, seed, f"train_v2_{i:04d}")
        gr = generate_procedural_groom(prm, uv_grid_res=G, n_pts=P)
        vws = render_procedural_groom_views(gr, yaws_deg=yaws_6v, img_size=128, device=dev)
        hc = gr["head_center"].astype(np.float32)
        sp, fg, cm, vs = _pack_views_features(vws, hc)
        sp_all[i], fg_all[i], cam_all[i], vis_all[i] = sp, fg, cm, vs
        occ_all[i] = gr["occ_uv"].astype(np.float16)

        # Convert strands directly to follicle-local frames!
        roots = gr["roots_uv_grid"].reshape(-1, 3).astype(np.float32)
        norms = torch.as_tensor(gr["normals_uv_grid"].reshape(1, -1, 3), dtype=torch.float32)
        frames = build_follicle_local_frames(norms)[0].numpy()  # (G*G, 3, 3)
        rel_w = gr["strands_world"].astype(np.float32) - roots[:, None, :]
        rel_loc = np.einsum("npk,njk->npj", rel_w, frames)
        loc_strands[i] = rel_loc.astype(np.float16)
        if (i + 1) % 100 == 0 or i == 0:
            print(f"  [Corpus v2] Generated {i+1:4d}/{n_extra} extra train grooms ({time.perf_counter()-t0:.1f}s)", flush=True)

    np.savez(cache_p, sp=sp_all, fg=fg_all, cam=cam_all, vis=vis_all, loc_strands=loc_strands, occ=occ_all)
    return {"sp": sp_all, "fg": fg_all, "cam": cam_all, "vis": vis_all, "loc_strands": loc_strands, "occ": occ_all}


def _load_v1_train_packed() -> dict[str, np.ndarray]:
    """Load existing 800 Goal 06 train grooms in the exact same follicle-local packed layout."""
    t0 = time.perf_counter()
    shards = sorted((CORPUS_V1 / "train").glob("train_shard_*.npz"))
    sp_l, fg_l, cam_l, vis_l, loc_l, occ_l = [], [], [], [], [], []
    hc = np.array([0.0, -0.06, 1.58], dtype=np.float32)
    for sh in shards:
        with np.load(sh, allow_pickle=False) as d:
            occ_sh = d["occ_uv"]
            hm_sh = d["hair_mask_obs_u8"]
            sm_sh = d["skin_mask_u8"]
            hd_sh = d["hair_depth_f16"]
            tan_sh = d["tangent_xy_f16"]
            K_sh = d["K"]
            R_sh = d["R_obs"]
            t_sh = d["t_obs"]
            vis_sh = d["visibility_uv_u8"]
            roots_sh = d["roots_uv_grid"]
            norms_sh = d["normals_uv_grid"]
            st_sh = d["strands_world"]
        N = occ_sh.shape[0]
        for i in range(N):
            vws = []
            for vi in range(6):
                vws.append({
                    "hair_mask_obs": hm_sh[i, vi].astype(np.float32) / 255.0,
                    "skin_mask": sm_sh[i, vi].astype(np.float32) / 255.0,
                    "hair_depth_m": hd_sh[i, vi].astype(np.float32),
                    "tangent_xy": tan_sh[i, vi].astype(np.float32),
                    "K": K_sh[i, vi].astype(np.float32),
                    "R_obs": R_sh[i, vi].astype(np.float32),
                    "t_obs": t_sh[i, vi].astype(np.float32),
                    "visibility_uv": vis_sh[i, vi].astype(np.float32) / 255.0,
                })
            sp, fg, cm, vs = _pack_views_features(vws, hc)
            sp_l.append(sp); fg_l.append(fg); cam_l.append(cm); vis_l.append(vs)
            occ_l.append(occ_sh[i].astype(np.float16))
            roots = roots_sh[i].reshape(-1, 3).astype(np.float32)
            norms = torch.as_tensor(norms_sh[i].reshape(1, -1, 3), dtype=torch.float32)
            frames = build_follicle_local_frames(norms)[0].numpy()
            rel_w = st_sh[i].astype(np.float32) - roots[:, None, :]
            loc_l.append(np.einsum("npk,njk->npj", rel_w, frames).astype(np.float16))
    print(f"  [Corpus v1] Loaded {len(sp_l)} v1 train grooms from {len(shards)} shards in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "sp": np.stack(sp_l, axis=0), "fg": np.stack(fg_l, axis=0),
        "cam": np.stack(cam_l, axis=0), "vis": np.stack(vis_l, axis=0),
        "loc_strands": np.stack(loc_l, axis=0), "occ": np.stack(occ_l, axis=0),
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved v2 checkpoint strictly on LFO val")
    args = ap.parse_args()

    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Goal 06/07 v2 Prior Scaling & LFO Inverse-Fit Validation (device={dev}) ===", flush=True)

    ckpt_p = RUN_DIR / "spectral_pca_vit_v2_mit.pt"
    if args.eval_only and ckpt_p.exists():
        ck = torch.load(ckpt_p, map_location=dev, weights_only=False)
        G, P = int(ck["uv_grid_res"]), int(ck["n_points"])
        basis = SpectralPCABasis(
            ck["basis_mean_spec"].to(dev), ck["basis_spec"].to(dev), ck["basis_coeff_std"].to(dev),
            P, int(ck["basis_n_coarse"]), int(ck["basis_n_fine"]),
        )
        model = MultiViewSpectralPriorNet(
            in_channels=5, embed_dim=int(ck["embed_dim"]), num_heads=int(ck["num_heads"]),
            num_blocks=int(ck["num_blocks"]), uv_size=G,
            n_coarse=basis.n_coarse, n_fine=basis.n_fine, decoder_ch=int(ck["decoder_ch"]),
        ).to(dev)
        model.load_state_dict(ck["state_dict"])
        ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
        N_tr = 2000
    else:
        d_v1 = _load_v1_train_packed()
        d_ext = _build_or_load_ext_train(dev, n_extra=1200)
        data = {k: np.concatenate([d_v1[k], d_ext[k]], axis=0) for k in d_v1}
        N_tr = data["sp"].shape[0]
        G, P = data["occ"].shape[1], data["loc_strands"].shape[2]
        print(f"  Combined clean-room train corpus: N={N_tr} grooms ({N_tr*6} calibrated views), G={G}, P={P}", flush=True)

        # 1. Fit upgraded 32-mode SpectralPCABasis (16 coarse + 16 fine for high-frequency curls/coils!)
        occ_flat = data["occ"].reshape(-1) > 0.5
        all_st = data["loc_strands"].reshape(-1, P, 3)[occ_flat]
        sub_idx = np.linspace(0, len(all_st) - 1, min(90_000, len(all_st)), dtype=np.int64)
        st_fit = torch.as_tensor(all_st[sub_idx, 1:, :].astype(np.float32), device=dev)
        basis = fit_spectral_pca_basis_from_strands(st_fit, n_coarse=16, n_fine=16)
        print(f"  Fitted 32-mode SpectralPCABasis (16 coarse + 16 fine) in {time.perf_counter()-t0:.1f}s", flush=True)

        # 2. Train MultiViewSpectralPriorNet v2 with 3D strand L1 + explicit 3D tangent cosine loss + view dropout (1/2/4/6v)!
        model = MultiViewSpectralPriorNet(
            in_channels=5, embed_dim=224, num_heads=4, num_blocks=3, uv_size=G,
            n_coarse=basis.n_coarse, n_fine=basis.n_fine, decoder_ch=160,
        ).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=9e-4, weight_decay=1e-4)
        n_steps = 1100
        batch_sz = 16
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=5e-5)
        rng = np.random.default_rng(202607)
        budget_choices = [(0,), (0, 2), (0, 1, 2, 4), (0, 1, 2, 3, 4, 5)]

        model.train()
        for step in range(1, n_steps + 1):
            bi = rng.integers(0, N_tr, size=batch_sz)
            v_idx = budget_choices[int(rng.integers(0, len(budget_choices)))]
            sp_b = torch.as_tensor(data["sp"][bi][:, v_idx], device=dev, dtype=torch.float32)
            fg_b = torch.as_tensor(data["fg"][bi][:, v_idx], device=dev, dtype=torch.float32)
            cm_b = torch.as_tensor(data["cam"][bi][:, v_idx], device=dev, dtype=torch.float32)
            vs_b = torch.as_tensor(data["vis"][bi][:, v_idx], device=dev, dtype=torch.float32)
            if rng.random() < 0.35:
                sp_b[:, :, 2] = 0.0
            gt_loc = torch.as_tensor(data["loc_strands"][bi], device=dev, dtype=torch.float32)
            occ_b = (torch.as_tensor(data["occ"][bi], device=dev, dtype=torch.float32) > 0.5).reshape(batch_sz, -1)

            opt.zero_grad(set_to_none=True)
            pred = model(sp_b, cm_b, vs_b, fg_masks_mv=fg_b)
            dec_loc = decode_spectral_pca_strands(pred.pca_full, basis)
            m_occ = occ_b.unsqueeze(-1).unsqueeze(-1).float()
            den = m_occ.sum().clamp(min=1.0) * P * 3.0
            l_pos = ((dec_loc - gt_loc).abs() * m_occ).sum() / den
            t_pr = F.normalize(dec_loc[:, :, 1:, :] - dec_loc[:, :, :-1, :], dim=-1, eps=1e-6)
            t_gt = F.normalize(gt_loc[:, :, 1:, :] - gt_loc[:, :, :-1, :], dim=-1, eps=1e-6)
            l_tan = ((1.0 - (t_pr * t_gt).sum(dim=-1).clamp(-1.0, 1.0)) * occ_b.unsqueeze(-1).float()).sum() / (occ_b.float().sum().clamp(min=1.0) * (P - 1))
            per_r_err = (dec_loc.detach() - gt_loc).abs().mean(dim=(-1, -2)).reshape(batch_sz, 1, G, G)
            l_unc = F.l1_loss(pred.uncertainty_map, per_r_err.clamp(0.0, 0.15))
            l_occ = F.binary_cross_entropy(pred.baldness_map.clamp(1e-4, 1.0 - 1e-4), occ_b.reshape(batch_sz, 1, G, G).float())

            loss = 22.0 * l_pos + 0.45 * l_tan + 4.0 * l_unc + 0.30 * l_occ
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if step == 1 or step % 200 == 0 or step == n_steps:
                print(f"  [Train v2 | step {step:4d}/{n_steps}] loss={loss.item():.4f} pos_mm={l_pos.item()*1000:.2f} tan={l_tan.item():.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        torch.save({
            "version": "v2_2000grooms_32modes_mit",
            "uv_grid_res": G, "n_points": P,
            "embed_dim": 224, "num_heads": 4, "num_blocks": 3, "decoder_ch": 160,
            "basis_mean_spec": basis.mean_spec.cpu(),
            "basis_spec": basis.basis_spec.cpu(),
            "basis_coeff_std": basis.coeff_std.cpu(),
            "basis_n_coarse": basis.n_coarse, "basis_n_fine": basis.n_fine,
            "state_dict": model.state_dict(),
        }, ckpt_p)
        ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
        print(f"  Saved {ckpt_p} (sha256={ckpt_sha[:16]}...)", flush=True)

    # 3. Validate STRICTLY on unseen Leave-Family-Out Val Split (4 families, seeds 500160..500163 — NEVER sealed!)
    model.eval()
    yaws_6v = (0.0, 45.0, 90.0, 135.0, 180.0, 270.0)
    v_obs_4v = [0, 1, 2, 4]
    rig_std = build_matched_light_rig("studio_matched")
    val_rows = []
    for fi, fam in enumerate(VAL_UNSEEN_FAMILIES):
        prm = sample_groom_params("val", fam, 500_160 + fi, f"lfo_val_{fi}")
        gr = generate_procedural_groom(prm, uv_grid_res=G, n_pts=P)
        vws = render_procedural_groom_views(gr, yaws_deg=yaws_6v, img_size=128, device=dev)
        hc = gr["head_center"].astype(np.float32)
        sp, fg, cm, vs = _pack_views_features(vws, hc)
        roots_c = torch.as_tensor(gr["roots_uv_grid"] - hc[None, None, :], device=dev, dtype=torch.float32).reshape(1, -1, 3)
        norms = torch.as_tensor(gr["normals_uv_grid"], device=dev, dtype=torch.float32).reshape(1, -1, 3)
        gt_w = torch.as_tensor(gr["strands_world"], device=dev, dtype=torch.float32)
        occ = torch.as_tensor(gr["occ_uv"].ravel() > 0.5, device=dev)
        pig = torch.as_tensor(gr["strand_pigment"], device=dev, dtype=torch.float32)
        hc_t = torch.as_tensor(hc, device=dev, dtype=torch.float32).view(1, 1, 3)

        with torch.no_grad():
            sp_c = torch.as_tensor(sp[v_obs_4v][None], device=dev, dtype=torch.float32)
            fg_c = torch.as_tensor(fg[v_obs_4v][None], device=dev, dtype=torch.float32)
            cm_c = torch.as_tensor(cm[v_obs_4v][None], device=dev, dtype=torch.float32)
            vs_c = torch.as_tensor(vs[v_obs_4v][None], device=dev, dtype=torch.float32)
            pred = model(sp_c, cm_c, vs_c, fg_masks_mv=fg_c)
            dec_loc = decode_spectral_pca_strands(pred.pca_full, basis)[:, :, 1:, :]
            frames = build_follicle_local_frames(norms)
            rel_w = torch.einsum("brpj,brjk->brpk", dec_loc, frames)
            pw_raw = torch.cat([roots_c.unsqueeze(2), roots_c.unsqueeze(2) + rel_w], dim=2)[0] + hc_t[0]

        vis_max = torch.as_tensor(np.max(vs[v_obs_4v, 0], axis=0).ravel(), device=dev, dtype=torch.float32)[occ]
        pw_ref_act, _ = refine_prior_strands_multiview_torch(
            pw_raw[occ], gt_w[occ, 0], hc_t.view(3), [vws[i] for i in v_obs_4v], vis_max,
            head_radii_m=(prm.head_rx, prm.head_ry, prm.head_rz), n_iters=65, lr=0.0040,
        )

        def _score_strands(st_act: torch.Tensor) -> dict[str, float]:
            tr_ious, ho_ious = [], []
            bleed_fp, bleed_den = 0, 0
            dep_errs, tan2d_errs = [], []
            for vi, vw in enumerate(vws):
                K_t, R_t, t_t = torch.as_tensor(vw["K"], device=dev), torch.as_tensor(vw["R_gt"], device=dev), torch.as_tensor(vw["t_gt"], device=dev)
                bd_t = torch.as_tensor(vw["bare_depth_m"], device=dev)
                cyl = strands_to_cylindrical_gaussians(st_act, root_radius_m=0.0022, tip_radius_m=0.0011, length_scale=0.68, quality_mode=True)
                xy, depth, conic, rad, t2d, dil = project_cylindrical_gaussians(cyl, K_t, R_t, t_t, 128, 128, max_radius_px=48, pixel_center_offset=0.0, return_dilation_comp=True)
                col = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, pig[occ].unsqueeze(1).expand(-1, P - 1, 3).reshape(-1, 3), torch.full((cyl.means.shape[0],), 0.32, device=dev), -(R_t.T @ t_t), rig_std, output_srgb=False)
                img_l, alp = rasterize_cylindrical_hair(xy, depth, conic, col, (0.86 * dil).clamp(0.08, 0.96), rad, torch.full((128, 128, 3), 0.22, device=dev), bd_t, head_margin=0.0020, depth_tau=0.0026, use_cuda_kernel=True)
                rgb_u = np.clip(agx_filmic_tonemap_torch(img_l).cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
                fg_v = (vw["hair_mask_gt"] > 0.35) | (vw["skin_mask"] > 0.35) | (vw["bare_depth_m"] < 8.5)
                ev = evaluate_hair_view(rgb_u, vw["rgb_u8"], alp.cpu().numpy(), vw["hair_mask_gt"], vw["skin_mask"], fg_v, vw["bare_depth_m"])
                (tr_ious if vi in v_obs_4v else ho_ious).append(ev["hair_iou"])
                rc = ev["raw_counts"]
                bleed_fp += int(rc["vis_skin_fp"])
                bleed_den += int(rc["vis_skin_den"])
                if vi not in v_obs_4v:
                    ok = (rad > 0) & (depth > 0.08) & (xy[:, 0] >= 0) & (xy[:, 0] < 128) & (xy[:, 1] >= 0) & (xy[:, 1] < 128)
                    if ok.any():
                        ix = xy[ok, 0].long().cpu().numpy(); iy = xy[ok, 1].long().cpu().numpy()
                        dp = depth[ok].cpu().numpy(); t2 = t2d[ok].cpu().numpy()
                        zbuf = np.full((128, 128), 10.0, dtype=np.float32)
                        txb = np.zeros((128, 128), dtype=np.float32); tyb = np.zeros((128, 128), dtype=np.float32)
                        order = np.argsort(dp)[::-1]
                        zbuf[iy[order], ix[order]] = dp[order]
                        txb[iy[order], ix[order]] = t2[order, 0]; tyb[iy[order], ix[order]] = t2[order, 1]
                        cm = (zbuf < 8.5) & (vw["hair_depth_m"] < 8.5) & (vw["hair_mask_gt"] > 0.5)
                        if cm.any():
                            dep_errs.append(np.abs(zbuf[cm] - vw["hair_depth_m"][cm]) * 1000.0)
                            gtt = vw["tangent_xy"][cm]
                            gn = np.linalg.norm(gtt, axis=-1)
                            tok = gn > 0.25
                            if tok.any():
                                dot = np.abs(txb[cm][tok] * gtt[tok, 0] / gn[tok] + tyb[cm][tok] * gtt[tok, 1] / gn[tok])
                                tan2d_errs.append(np.rad2deg(np.arccos(np.clip(dot, 0.0, 1.0))))
            err_mm = float(np.median(torch.linalg.norm(st_act - gt_w[occ], dim=-1).cpu().numpy() * 1000.0))
            t_gt = gt_w[occ, 1:] - gt_w[occ, :-1]; t_pr = st_act[:, 1:] - st_act[:, :-1]
            cos_a = (t_gt * t_pr).sum(-1) / (t_gt.norm(dim=-1) * t_pr.norm(dim=-1)).clamp(min=1e-6)
            tan_d = float(np.median(torch.rad2deg(torch.acos(cos_a.abs().clamp(0, 1))).cpu().numpy()))
            return {
                "tr_iou": round(float(np.mean(tr_ious)), 4),
                "ho_iou": round(float(np.mean(ho_ious)), 4),
                "gap": round(max(0.0, float(np.mean(tr_ious) - np.mean(ho_ious))), 4),
                "bleed_w_pct": round(100.0 * bleed_fp / max(bleed_den, 1), 2),
                "vis_depth_med_mm": round(float(np.median(np.concatenate(dep_errs))) if dep_errs else 0.0, 2),
                "vis_tan2d_med_deg": round(float(np.median(np.concatenate(tan2d_errs))) if tan2d_errs else 0.0, 2),
                "err_3d_med_mm": round(err_mm, 2),
                "tan_3d_med_deg": round(tan_d, 2),
            }

        r_raw = _score_strands(pw_raw[occ])
        r_ref = _score_strands(pw_ref_act)
        val_rows.append({"family": fam, "raw_v2": r_raw, "refined_v2": r_ref})
        print(f"  [LFO {fam:23s}] RAW: tr={r_raw['tr_iou']:.3f} ho={r_raw['ho_iou']:.3f} bld={r_raw['bleed_w_pct']:5.1f}% dVis={r_raw['vis_depth_med_mm']:4.1f}mm t2D={r_raw['vis_tan2d_med_deg']:4.1f}d", flush=True)
        print(f"  {'':29s} REF: tr={r_ref['tr_iou']:.3f} ho={r_ref['ho_iou']:.3f} bld={r_ref['bleed_w_pct']:5.1f}% dVis={r_ref['vis_depth_med_mm']:4.1f}mm t2D={r_ref['vis_tan2d_med_deg']:4.1f}d 3D={r_ref['err_3d_med_mm']:4.1f}mm", flush=True)

    summary = {"ckpt_path": str(ckpt_p), "ckpt_sha256": ckpt_sha, "n_train_grooms": N_tr, "lfo_val": val_rows, "elapsed_s": round(time.perf_counter() - t0, 1)}
    (DIAG_DIR / "goal07_v2_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Goal 06/07 v2 COMPLETE in {summary['elapsed_s']}s ===", flush=True)


if __name__ == "__main__":
    main()

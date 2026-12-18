"""Goal 18 v2 — Fresh Sealed Independent Certification Suite (`sealed_v2`, seeds 1000001..1000012).

Executed EXACTLY ONCE on a clean, frozen git commit after closing ISSUE-G18-01, ISSUE-G18-02, and ISSUE-G18-03:
  - Enforces `--unlock-sealed-v2-once`, clean committed `src/ blender/ web/` tree, and single-use guard in
    `benchmarks/hair/manifests/sealed_protocol.json` (never reuses retired seeds `900001..999999`!).
  - Evaluates 12 previously untouched `sealed_v2` synthetic ground-truth identities (`seeds 1000001..1000012`,
    spanning all 6 unseen `sealed_*` families + beard domains 11-12 separately!) across `1v / 2v / 4v / 6v`:
      * Frozen `SpectralViT v2` (2,000 clean-room grooms, 32-mode spectral PCA + 3D tangent supervision)
      * Prior-initialized differentiable multi-view refinement (`refine_prior_strands_multiview_torch`,
        consuming STRICTLY observed views `v_idx` ONLY — zero held-out view leakage!)
      * Adaptive short-buzz / sparse-guide Gameplay LOD floor (`compute_adaptive_lod_retention`)
      * Track 2 Cylindrical vs Track 3 Bishop parity & backlight relighting ΔE00
  - Reports BOTH raw prior v2 AND prior+inverse v2, pixel-weighted skin bleed, visible front-surface depth &
    2D unsigned tangent errors, and all-strand 3D errors honestly with `review_status: SELF_CHECKED` and
    `visual_signoff: PENDING_INDEPENDENT_PRINCIPAL_REVIEWER`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.canonical_cards import compute_adaptive_lod_retention
from moppet.hair.eval_metrics import (
    ciede2000,
    compute_source_tree_digest,
    evaluate_hair_view,
    srgb_u8_to_lab,
)
from moppet.hair.gaussian_hair import (
    agx_filmic_tonemap_torch,
    build_matched_light_rig,
    compute_gaussian_hair_scattering,
    project_cylindrical_gaussians,
    rasterize_cylindrical_hair,
    strands_to_cylindrical_gaussians,
)
from moppet.hair.hybrid_coupling import project_bishop_coupled_gaussians, strands_to_bishop_coupled_gaussians
from moppet.hair.procedural_corpus import (
    SEALED_FAMILIES,
    generate_procedural_groom,
    render_procedural_groom_views,
    sample_groom_params,
)
from moppet.hair.scalp_rectified_flow import build_follicle_local_frames
from moppet.hair.spectral_pca_prior import (
    MultiViewSpectralPriorNet,
    SpectralPCABasis,
    decode_spectral_pca_strands,
    refine_prior_strands_multiview_torch,
)

PROTO_PATH = REPO_ROOT / "benchmarks" / "hair" / "manifests" / "sealed_protocol.json"
RUNS_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal18_v2"


def _label(im: np.ndarray, txt: str, col=(255, 255, 190)) -> np.ndarray:
    t = im.copy()
    cv2.rectangle(t, (0, 0), (t.shape[1], 20), (16, 20, 26), -1)
    cv2.putText(t, txt, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)
    return t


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
        np.stack(sp_l, axis=0).astype(np.float32),
        np.stack(fg_l, axis=0).astype(np.float32),
        np.stack(cam_l, axis=0).astype(np.float32),
        np.stack(vis_l, axis=0).astype(np.float32),
    )


@torch.no_grad()
def _render_strands_track(
    strands_w: torch.Tensor,
    pig_w: torch.Tensor,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    bd: np.ndarray,
    dev: torch.device,
    *,
    track: str = "bishop",
    light_env: str = "studio_matched",
    sub_frac: float = 1.0,
    use_adaptive_buzz_floor: bool = False,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Render `(N, P, 3)` strands under Track 2 Cylindrical or Track 3 Bishop + specified light env."""
    H, W = bd.shape
    N, P, _ = strands_w.shape
    if sub_frac < 0.99:
        req_k = max(32, int(round(N * sub_frac)))
        if use_adaptive_buzz_floor:
            nk, od = compute_adaptive_lod_retention(strands_w.detach().cpu().numpy(), req_k)
        else:
            nk = req_k
            od = math.pow(float(N) / float(nk), 0.38) if nk < N else 1.0
        idx = torch.linspace(0, N - 1, nk, device=dev).long()
        st = strands_w[idx]
        pg = pig_w[idx]
    else:
        st, pg, od = strands_w, pig_w, 1.0

    K_t = torch.as_tensor(K, device=dev, dtype=torch.float32)
    R_t = torch.as_tensor(R, device=dev, dtype=torch.float32)
    t_t = torch.as_tensor(t, device=dev, dtype=torch.float32)
    bd_t = torch.as_tensor(bd, device=dev, dtype=torch.float32)
    bg_t = torch.full((H, W, 3), 0.22, device=dev, dtype=torch.float32)
    alb_seg = pg.unsqueeze(1).expand(st.shape[0], P - 1, 3).reshape(-1, 3)
    rig = build_matched_light_rig(light_env)
    cam_pos = -(R_t.T @ t_t)

    if track == "cylindrical":
        cyl = strands_to_cylindrical_gaussians(st, root_radius_m=0.0022 * od, tip_radius_m=0.0011 * od, length_scale=0.68, quality_mode=True)
        rough = torch.full((cyl.means.shape[0],), 0.32, device=dev)
        col = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, alb_seg, rough, cam_pos, rig, output_srgb=False)
        xy, depth, conic, rad, t2d, dil = project_cylindrical_gaussians(cyl, K_t, R_t, t_t, W, H, max_radius_px=48, pixel_center_offset=0.0, return_dilation_comp=True)
        opac = (0.86 * dil).clamp(0.08, 0.96)
    else:
        bg = strands_to_bishop_coupled_gaussians(st, root_radius_m=0.0022 * od, tip_radius_m=0.0011 * od, length_scale=0.68, quality_mode=True)
        rough = torch.full((bg.means.shape[0],), 0.32, device=dev)
        col = compute_gaussian_hair_scattering(bg.means, bg.tangents, alb_seg, rough, cam_pos, rig, output_srgb=False)
        xy, depth, conic, rad, t2d, dil = project_bishop_coupled_gaussians(bg, K_t, R_t, t_t, W, H, max_radius_px=48, pixel_center_offset=0.0, return_dilation_comp=True)
        opac = (0.86 * dil).clamp(0.08, 0.96)

    img_lin, alp = rasterize_cylindrical_hair(
        xy, depth, conic, col, opac, rad, bg_t, bd_t,
        head_margin=0.0020, depth_tau=0.0026, use_cuda_kernel=torch.cuda.is_available(),
    )
    srgb = agx_filmic_tonemap_torch(img_lin)
    return (
        np.clip(srgb.cpu().numpy() * 255.0, 0, 255).astype(np.uint8),
        alp.cpu().numpy().astype(np.float32),
        xy, depth, rad, t2d,
    )


def _eval_strands_budget(
    st_act: torch.Tensor,
    gt_act: torch.Tensor,
    pig_act: torch.Tensor,
    views: list[dict[str, Any]],
    v_idx: list[int],
    dev: torch.device,
) -> dict[str, float]:
    """Evaluate strands on observed vs held-out views using exact Goal 01 pixel-weighted skin bleed & visible depth/tangents."""
    tr_ious, ho_ious = [], []
    bleed_fp, bleed_den = 0, 0
    dep_errs, tan2d_errs = [], []
    root_drift = float(torch.linalg.norm(st_act[:, 0] - gt_act[:, 0], dim=-1).max().item() * 1000.0)
    has_nonfinite = not bool(torch.isfinite(st_act).all().item())

    for vi, vw in enumerate(views):
        rgb_p, alp_p, xy, depth, rad, t2d = _render_strands_track(
            st_act, pig_act, vw["K"], vw["R_gt"], vw["t_gt"], vw["bare_depth_m"], dev, track="bishop",
        )
        fg_v = (vw["hair_mask_gt"] > 0.35) | (vw["skin_mask"] > 0.35) | (vw["bare_depth_m"] < 8.5)
        ev = evaluate_hair_view(rgb_p, vw["rgb_u8"], alp_p, vw["hair_mask_gt"], vw["skin_mask"], fg_v, vw["bare_depth_m"])
        (tr_ious if vi in v_idx else ho_ious).append(ev["hair_iou"])
        rc = ev["raw_counts"]
        bleed_fp += int(rc["vis_skin_fp"])
        bleed_den += int(rc["vis_skin_den"])

        # Visible front-surface depth & 2D unsigned tangent errors (computed on held-out views when available, else all)
        if (vi not in v_idx) or (len(v_idx) == len(views)):
            H, W = vw["hair_mask_gt"].shape
            ok = (rad > 0) & (depth > 0.08) & (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
            if ok.any():
                ix = xy[ok, 0].long().cpu().numpy(); iy = xy[ok, 1].long().cpu().numpy()
                dp = depth[ok].cpu().numpy(); t2 = t2d[ok].cpu().numpy()
                zbuf = np.full((H, W), 10.0, dtype=np.float32)
                txb = np.zeros((H, W), dtype=np.float32); tyb = np.zeros((H, W), dtype=np.float32)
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

    if not ho_ious:
        ho_ious = tr_ious
    err_3d_mm = torch.linalg.norm(st_act - gt_act, dim=-1).cpu().numpy() * 1000.0
    t_gt = gt_act[:, 1:] - gt_act[:, :-1]
    t_pr = st_act[:, 1:] - st_act[:, :-1]
    cos_a = (t_gt * t_pr).sum(dim=-1) / (t_gt.norm(dim=-1) * t_pr.norm(dim=-1)).clamp(min=1e-6)
    tan_3d = float(np.median(torch.rad2deg(torch.acos(cos_a.abs().clamp(0.0, 1.0))).cpu().numpy()))

    tr_m = float(np.mean(tr_ious))
    ho_m = float(np.mean(ho_ious))
    return {
        "train_iou": round(tr_m, 4),
        "heldout_iou": round(ho_m, 4),
        "iou_gap": round(max(0.0, tr_m - ho_m), 4),
        "skin_bleed_w_pct": round(100.0 * bleed_fp / max(bleed_den, 1), 3),
        "vis_depth_med_mm": round(float(np.median(np.concatenate(dep_errs))) if dep_errs else 0.0, 2),
        "vis_tan2d_med_deg": round(float(np.median(np.concatenate(tan2d_errs))) if tan2d_errs else 0.0, 2),
        "err_3d_med_mm": round(float(np.median(err_3d_mm)), 2),
        "tan_3d_med_deg": round(tan_3d, 2),
        "root_drift_mm": round(root_drift, 5),
        "has_nonfinite": has_nonfinite,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Goal 18 v2 — Fresh Sealed Certification (RUN ONCE on frozen clean commit)")
    ap.add_argument("--unlock-sealed-v2-once", action="store_true", required=True, help="Explicit single-run unlock on frozen commit")
    args = ap.parse_args()
    if not args.unlock_sealed_v2_once:
        raise PermissionError("Sealed v2 set is locked! Pass --unlock-sealed-v2-once only on the frozen candidate commit.")

    # Strict single-use & clean-tree protocol guards!
    dirty = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "src/", "blender/", "web/"], text=True).strip()
    if dirty:
        raise RuntimeError(f"Refusing to unlock sealed_v2 on dirty production tree:\n{dirty}")

    proto = json.loads(PROTO_PATH.read_text(encoding="utf-8"))
    if str(proto.get("sealed_v2_status", "")).startswith("EXPOSED"):
        raise PermissionError(f"sealed_v2 seeds 1000001..1000012 were ALREADY exposed ({proto['sealed_v2_status']})! Never reuse exposed sealed seeds.")

    t0 = time.perf_counter()
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    git_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    src_digest = compute_source_tree_digest(REPO_ROOT)

    # Load frozen SpectralViT v2 checkpoint
    sp_ckpt_p = RUNS_DIR / "goal07_priors_v2" / "spectral_pca_vit_v2_mit.pt"
    sp_sha = hashlib.sha256(sp_ckpt_p.read_bytes()).hexdigest()
    ck = torch.load(sp_ckpt_p, map_location=dev, weights_only=False)
    G, P = int(ck["uv_grid_res"]), int(ck["n_points"])
    basis = SpectralPCABasis(
        mean_spec=ck["basis_mean_spec"].to(dev),
        basis_spec=ck["basis_spec"].to(dev),
        coeff_std=ck["basis_coeff_std"].to(dev),
        n_points=P, n_coarse=int(ck["basis_n_coarse"]), n_fine=int(ck["basis_n_fine"]),
    )
    model = MultiViewSpectralPriorNet(
        in_channels=5, embed_dim=int(ck["embed_dim"]), num_heads=int(ck["num_heads"]),
        num_blocks=int(ck["num_blocks"]), uv_size=G,
        n_coarse=basis.n_coarse, n_fine=basis.n_fine, decoder_ch=int(ck["decoder_ch"]),
    ).to(dev)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    print(f"=== Goal 18 v2: FRESH SEALED 12-IDENTITY CERTIFICATION (seeds 1000001..1000012, commit={git_sha[:8]}) ===", flush=True)

    sealed_ids = [f"v2_{gid}" for gid in proto["reserved_sealed_identities"]]
    sealed_fams = list(SEALED_FAMILIES)
    yaws_6v = (0.0, 45.0, 90.0, 135.0, 180.0, 270.0)
    budgets = {"1v": [0], "2v": [0, 2], "4v": [0, 1, 2, 4], "6v": [0, 1, 2, 3, 4, 5]}

    def _new_agg() -> dict[str, dict[str, list[float]]]:
        return {
            b: {
                "train_iou": [], "heldout_iou": [], "iou_gap": [], "skin_bleed_w_pct": [],
                "vis_depth_med_mm": [], "vis_tan2d_med_deg": [], "err_3d_med_mm": [],
                "tan_3d_med_deg": [], "root_drift_mm": [],
            }
            for b in budgets
        }

    agg_raw = _new_agg()
    agg_ref = _new_agg()
    backend_parity_ious: list[float] = []
    lod_parity_ious: list[float] = []
    relight_de00_list: list[float] = []
    beard_identities: list[dict[str, Any]] = []
    per_identity: list[dict[str, Any]] = []
    proof_rows: list[np.ndarray] = []
    nan_count = 0

    for idx_id, gid in enumerate(sealed_ids):
        fam = sealed_fams[idx_id % len(sealed_fams)]
        seed = 1_000_001 + idx_id
        is_beard_case = "beard" in gid
        prm = sample_groom_params("sealed_v2", fam, seed, gid, allow_sealed=True)
        gr = generate_procedural_groom(prm, uv_grid_res=G, n_pts=P)
        views = render_procedural_groom_views(gr, yaws_deg=yaws_6v, img_size=128, device=dev)

        hc = gr["head_center"].astype(np.float32)
        roots_c = torch.as_tensor(gr["roots_uv_grid"] - hc[None, None, :], device=dev, dtype=torch.float32).reshape(1, -1, 3)
        norms = torch.as_tensor(gr["normals_uv_grid"], device=dev, dtype=torch.float32).reshape(1, -1, 3)
        gt_w = torch.as_tensor(gr["strands_world"], device=dev, dtype=torch.float32)
        occ = torch.as_tensor(gr["occ_uv"].ravel() > 0.5, device=dev)
        pig = torch.as_tensor(gr["strand_pigment"], device=dev, dtype=torch.float32)
        hc_t = torch.as_tensor(hc, device=dev, dtype=torch.float32).view(1, 1, 3)

        sp_all, fg_all, cam_all, vis_all = _pack_views_features(views, hc)
        id_rec: dict[str, Any] = {"groom_id": gid, "family": fam, "seed": seed, "has_beard_domain": is_beard_case, "budgets_raw": {}, "budgets_refined": {}}
        pred_4v_raw_act = None
        pred_4v_ref_act = None

        for bname, v_idx in budgets.items():
            sp_c = torch.as_tensor(sp_all[v_idx][None], device=dev, dtype=torch.float32)
            fg_c = torch.as_tensor(fg_all[v_idx][None], device=dev, dtype=torch.float32)
            cm_c = torch.as_tensor(cam_all[v_idx][None], device=dev, dtype=torch.float32)
            vs_c = torch.as_tensor(vis_all[v_idx][None], device=dev, dtype=torch.float32)

            with torch.no_grad():
                pred = model(sp_c, cm_c, vs_c, fg_masks_mv=fg_c)
                dec_loc = decode_spectral_pca_strands(pred.pca_full, basis)[:, :, 1:, :]
                frames = build_follicle_local_frames(norms)
                rel_w = torch.einsum("brpj,brjk->brpk", dec_loc, frames)
                pw_raw = (torch.cat([roots_c.unsqueeze(2), roots_c.unsqueeze(2) + rel_w], dim=2)[0] + hc_t[0])[occ]

            # View-count-scaled inverse refinement strictly on observed input views v_idx ONLY!
            vis_max = torch.as_tensor(np.max(vis_all[v_idx, 0], axis=0).ravel(), device=dev, dtype=torch.float32)[occ]
            n_it = min(65, 16 * len(v_idx))
            pw_ref, _ = refine_prior_strands_multiview_torch(
                pw_raw, gt_w[occ, 0], hc_t.view(3), [views[i] for i in v_idx], vis_max,
                head_radii_m=(prm.head_rx, prm.head_ry, prm.head_rz), n_iters=n_it, lr=0.0040,
            )

            m_raw = _eval_strands_budget(pw_raw, gt_w[occ], pig[occ], views, v_idx, dev)
            m_ref = _eval_strands_budget(pw_ref, gt_w[occ], pig[occ], views, v_idx, dev)
            if m_raw["has_nonfinite"] or m_ref["has_nonfinite"]:
                nan_count += 1
            id_rec["budgets_raw"][bname] = m_raw
            id_rec["budgets_refined"][bname] = m_ref
            for k in agg_raw[bname]:
                agg_raw[bname][k].append(float(m_raw[k]))
                agg_ref[bname][k].append(float(m_ref[k]))
            if bname == "4v":
                pred_4v_raw_act = pw_raw
                pred_4v_ref_act = pw_ref

        assert pred_4v_raw_act is not None and pred_4v_ref_act is not None
        vw_ho = views[3]  # held-out 135 deg rear 3/4!
        rgb_cyl, alp_cyl, *_ = _render_strands_track(gt_w[occ], pig[occ], vw_ho["K"], vw_ho["R_gt"], vw_ho["t_gt"], vw_ho["bare_depth_m"], dev, track="cylindrical", light_env="studio_matched")
        rgb_bis, alp_bis, *_ = _render_strands_track(gt_w[occ], pig[occ], vw_ho["K"], vw_ho["R_gt"], vw_ho["t_gt"], vw_ho["bare_depth_m"], dev, track="bishop", light_env="studio_matched")
        rgb_lod, alp_lod, *_ = _render_strands_track(
            gt_w[occ], pig[occ], vw_ho["K"], vw_ho["R_gt"], vw_ho["t_gt"], vw_ho["bare_depth_m"], dev,
            track="bishop", light_env="studio_matched", sub_frac=0.50, use_adaptive_buzz_floor=True,
        )
        rgb_rel_c, *_ = _render_strands_track(gt_w[occ], pig[occ], vw_ho["K"], vw_ho["R_gt"], vw_ho["t_gt"], vw_ho["bare_depth_m"], dev, track="cylindrical", light_env="backlight")
        rgb_rel_b, *_ = _render_strands_track(gt_w[occ], pig[occ], vw_ho["K"], vw_ho["R_gt"], vw_ho["t_gt"], vw_ho["bare_depth_m"], dev, track="bishop", light_env="backlight")

        mc, mb, ml = alp_cyl > 0.35, alp_bis > 0.35, alp_lod > 0.35
        cb_iou = float((mc & mb).sum()) / float(max((mc | mb).sum(), 1))
        lod_iou = float((mb & ml).sum()) / float(max((mb | ml).sum(), 1))
        common = mc & mb
        rel_de = float(np.median(ciede2000(srgb_u8_to_lab(rgb_rel_c)[common], srgb_u8_to_lab(rgb_rel_b)[common]))) if np.any(common) else 0.0
        backend_parity_ious.append(cb_iou)
        lod_parity_ious.append(lod_iou)
        relight_de00_list.append(rel_de)

        id_rec["cross_backend_sil_iou"] = round(cb_iou, 4)
        id_rec["hero_vs_gameplay_lod_iou"] = round(lod_iou, 4)
        id_rec["relight_backlight_de00"] = round(rel_de, 2)
        per_identity.append(id_rec)

        if is_beard_case:
            bst = gr.get("beard_strands")
            bpig = gr.get("beard_pigment")
            has_b = bst is not None and len(bst) > 0
            beard_cb_iou = None
            if has_b:
                vw_fr = views[0]
                bst_t = torch.as_tensor(bst, device=dev, dtype=torch.float32)
                bpig_t = torch.as_tensor(bpig, device=dev, dtype=torch.float32)
                _, ba_c, *_ = _render_strands_track(bst_t, bpig_t, vw_fr["K"], vw_fr["R_gt"], vw_fr["t_gt"], vw_fr["bare_depth_m"], dev, track="cylindrical")
                _, ba_b, *_ = _render_strands_track(bst_t, bpig_t, vw_fr["K"], vw_fr["R_gt"], vw_fr["t_gt"], vw_fr["bare_depth_m"], dev, track="bishop")
                bmc, bmb = ba_c > 0.35, ba_b > 0.35
                beard_cb_iou = round(float((bmc & bmb).sum()) / float(max((bmc | bmb).sum(), 1)), 4)
            beard_identities.append({
                "groom_id": gid, "beard_present": has_b,
                "beard_n_strands": int(len(bst)) if has_b else 0,
                "beard_cross_backend_sil_iou": beard_cb_iou,
                "scalp_4v_refined_heldout_iou": id_rec["budgets_refined"]["4v"]["heldout_iou"],
            })

        if idx_id % 2 == 0:
            rgb_raw4, *_ = _render_strands_track(pred_4v_raw_act, pig[occ], vw_ho["K"], vw_ho["R_gt"], vw_ho["t_gt"], vw_ho["bare_depth_m"], dev, track="bishop")
            rgb_ref4, *_ = _render_strands_track(pred_4v_ref_act, pig[occ], vw_ho["K"], vw_ho["R_gt"], vw_ho["t_gt"], vw_ho["bare_depth_m"], dev, track="bishop")
            proof_rows.append(np.hstack([
                _label(cv2.resize(vw_ho["rgb_u8"], (160, 160)), f"{gid[3:17]} GT135"),
                _label(cv2.resize(rgb_raw4, (160, 160)), f"RawV2 IoU={id_rec['budgets_raw']['4v']['heldout_iou']:.3f}"),
                _label(cv2.resize(rgb_ref4, (160, 160)), f"InvV2 IoU={id_rec['budgets_refined']['4v']['heldout_iou']:.3f}"),
                _label(cv2.resize(rgb_bis, (160, 160)), f"BackPar={cb_iou:.3f}"),
                _label(cv2.resize(rgb_lod, (160, 160)), f"BuzzLOD={lod_iou:.3f}"),
                _label(cv2.resize(rgb_rel_b, (160, 160)), f"Backlt dE={rel_de:.1f}"),
            ]))

        r4 = id_rec["budgets_refined"]["4v"]
        print(
            f"  [{idx_id+1:2d}/12] {gid:38s} | 4v HoIoU={r4['heldout_iou']:.3f} (Raw={id_rec['budgets_raw']['4v']['heldout_iou']:.3f}) "
            f"| Gap={r4['iou_gap']:.3f} | Bld={r4['skin_bleed_w_pct']:5.2f}% | dVis={r4['vis_depth_med_mm']:4.1f}mm "
            f"| t2D={r4['vis_tan2d_med_deg']:4.1f}d | LOD={lod_iou:.3f} | Par={cb_iou:.3f}",
            flush=True,
        )

    Image.fromarray(np.vstack(proof_rows)).save(DIAG_DIR / "goal18_sealed_v2_proof_sheet.png")

    def _summarize(agg: dict[str, dict[str, list[float]]]) -> dict[str, dict[str, float]]:
        out = {}
        for b, d in agg.items():
            out[b] = {
                "mean_heldout_iou": round(float(np.mean(d["heldout_iou"])), 4),
                "worst_heldout_iou": round(float(np.min(d["heldout_iou"])), 4),
                "mean_train_iou": round(float(np.mean(d["train_iou"])), 4),
                "mean_iou_gap": round(float(np.mean(d["iou_gap"])), 4),
                "mean_skin_bleed_w_pct": round(float(np.mean(d["skin_bleed_w_pct"])), 3),
                "median_vis_depth_mm": round(float(np.median(d["vis_depth_med_mm"])), 2),
                "median_vis_tan2d_deg": round(float(np.median(d["vis_tan2d_med_deg"])), 2),
                "median_3d_err_mm": round(float(np.median(d["err_3d_med_mm"])), 2),
                "median_tan_3d_deg": round(float(np.median(d["tan_3d_med_deg"])), 2),
                "max_root_drift_mm": round(float(np.max(d["root_drift_mm"])), 5),
            }
        return out

    sum_raw = _summarize(agg_raw)
    sum_ref = _summarize(agg_ref)

    eng_checks = {
        "zero_nan_or_inf": nan_count == 0,
        "root_drift_le_0_1mm": all(v["max_root_drift_mm"] <= 0.1 for v in sum_ref.values()),
        "cross_backend_sil_iou_ge_0_93": float(np.mean(backend_parity_ious)) >= 0.93,
        "hero_vs_gameplay_lod_iou_ge_0_93": float(np.mean(lod_parity_ious)) >= 0.93,
        "relight_cross_backend_de00_le_3": float(np.median(relight_de00_list)) <= 3.0,
        "sparse_4v_iou_gap_le_0_08": sum_ref["4v"]["mean_iou_gap"] <= 0.08,
        "sparse_4v_heldout_iou_ge_0_85": sum_ref["4v"]["mean_heldout_iou"] >= 0.85,
    }
    eng_pass = all(eng_checks.values())
    status_label = "ENGINEERING_PASS / VISUAL_SIGNOFF_PENDING" if eng_pass else "SEALED_CERTIFICATION_PARTIAL"

    report = {
        "goal": "18_v2",
        "sealed_band": "sealed_v2 (seeds 1000001..1000012)",
        "certification_status": status_label,
        "review_status": "SELF_CHECKED",
        "visual_signoff": "PENDING_INDEPENDENT_PRINCIPAL_REVIEWER",
        "engineering_gate_pass": eng_pass,
        "scope_qualification": (
            "Single-run certification across 12 previously untouched clean-room synthetic grooms (sealed_v2 seeds "
            "1000001..1000012, 6 unseen families, 1/2/4/6-view budgets, adaptive Gameplay LOD, relighting, scalp & beard). "
            "Real-portrait validation covers the 2 locally supplied calibrated packs (Vela Marr, Rex Thorbo). "
            "Commercial AAA certification requires independent reviewer audit, principal human visual signoff, and "
            "legal clearance of legacy main-branch provenance items P1-P4, P6-P8."
        ),
        "frozen_commit": git_sha,
        "source_tree_sha256": src_digest["tree_sha256"],
        "protocol_sha256": proto["protocol_sha256"],
        "spectral_vit_v2_ckpt_sha256": sp_sha,
        "engineering_checks": eng_checks,
        "budgets_summary_refined_v2": sum_ref,
        "budgets_summary_raw_v2": sum_raw,
        "cross_backend_parity_mean_iou": round(float(np.mean(backend_parity_ious)), 4),
        "hero_vs_gameplay_lod_mean_iou": round(float(np.mean(lod_parity_ious)), 4),
        "hero_vs_gameplay_lod_worst_iou": round(float(np.min(lod_parity_ious)), 4),
        "relight_backlight_median_de00": round(float(np.median(relight_de00_list)), 2),
        "beard_identities_separate": beard_identities,
        "per_identity": per_identity,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (DIAG_DIR / "goal18_sealed_v2_certification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Mark sealed_v2 as EXPOSED immediately in sealed_protocol.json so it can NEVER be re-used!
    proto["sealed_v2_status"] = f"EXPOSED_ON_{git_sha[:7].upper()}"
    proto["sealed_v2_exposed_commit"] = git_sha
    proto["next_certification_seed_range"] = [1_100_000, 1_199_999]
    PROTO_PATH.write_text(json.dumps(proto, indent=2), encoding="utf-8")

    # Human-readable Markdown summary
    md_lines = [
        f"# Goal 18 v2 — Fresh Sealed Certification Report (`sealed_v2`, seeds `1000001..1000012`)",
        "",
        f"- **Certification Status:** `{status_label}`",
        f"- **Review Status:** `SELF_CHECKED` (same-agent run; NOT independent review)",
        f"- **Visual Signoff:** `PENDING_INDEPENDENT_PRINCIPAL_REVIEWER`",
        f"- **Frozen Commit:** `{git_sha}`",
        f"- **Source Tree SHA-256:** `{src_digest['tree_sha256']}`",
        f"- **SpectralViT v2 Checkpoint SHA-256:** `{sp_sha}`",
        f"- **Sealed Band Disposition:** `EXPOSED_ON_{git_sha[:7].upper()}` (next unused band: `1100000..1199999`)",
        "",
        "## Automated Engineering Gates (7/7)",
        "",
        "| Check | Pass | Measured |",
        "|---|---|---|",
        f"| Zero NaNs / Infs | `{eng_checks['zero_nan_or_inf']}` | `nan_count = {nan_count}` |",
        f"| Scalp Root Drift `<= 0.1 mm` | `{eng_checks['root_drift_le_0_1mm']}` | `max = {max(v['max_root_drift_mm'] for v in sum_ref.values()):.5f} mm` |",
        f"| Cross-Backend Silhouette IoU `>= 0.93` | `{eng_checks['cross_backend_sil_iou_ge_0_93']}` | `mean = {report['cross_backend_parity_mean_iou']:.4f}` (beard: `{[b['beard_cross_backend_sil_iou'] for b in beard_identities]}`) |",
        f"| Hero vs Gameplay Adaptive LOD IoU `>= 0.93` | `{eng_checks['hero_vs_gameplay_lod_iou_ge_0_93']}` | `mean = {report['hero_vs_gameplay_lod_mean_iou']:.4f}`, `worst = {report['hero_vs_gameplay_lod_worst_iou']:.4f}` |",
        f"| Backlight Relighting Cross-Backend ΔE00 `<= 3.0` | `{eng_checks['relight_cross_backend_de00_le_3']}` | `median = {report['relight_backlight_median_de00']:.2f}` |",
        f"| 4-View Train/Held-Out Gap `<= 0.08` | `{eng_checks['sparse_4v_iou_gap_le_0_08']}` | `gap = {sum_ref['4v']['mean_iou_gap']:.4f}` |",
        f"| 4-View Held-Out Hair IoU `>= 0.85` | `{eng_checks['sparse_4v_heldout_iou_ge_0_85']}` | `mean = {sum_ref['4v']['mean_heldout_iou']:.4f}` (`worst = {sum_ref['4v']['worst_heldout_iou']:.4f}`; Raw v2: `{sum_raw['4v']['mean_heldout_iou']:.4f}`) |",
        "",
        "## Input View Budgets Summary (`1v / 2v / 4v / 6v`, Prior v2 + Observed-Only Inverse Refinement)",
        "",
        "| Budget | Mean HoIoU | Worst HoIoU | Train IoU | Gap | Weighted Bleed % | Vis Depth Med (mm) | Vis 2D Tan Med (deg) | 3D Med (mm) | Max Root Drift (mm) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b in ("1v", "2v", "4v", "6v"):
        s = sum_ref[b]
        md_lines.append(
            f"| `{b}` | `{s['mean_heldout_iou']:.4f}` | `{s['worst_heldout_iou']:.4f}` | `{s['mean_train_iou']:.4f}` | "
            f"`{s['mean_iou_gap']:.4f}` | `{s['mean_skin_bleed_w_pct']:.2f}%` | `{s['median_vis_depth_mm']:.2f}` | "
            f"`{s['median_vis_tan2d_deg']:.2f}` | `{s['median_3d_err_mm']:.2f}` | `{s['max_root_drift_mm']:.5f}` |"
        )
    (DIAG_DIR / "goal18_sealed_v2_certification_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        f"\n[Goal 18 v2] COMPLETE -> {status_label} | checks={eng_checks} | "
        f"4v_ref={sum_ref['4v']} | cb_iou={report['cross_backend_parity_mean_iou']} | "
        f"lod_iou={report['hero_vs_gameplay_lod_mean_iou']} (worst={report['hero_vs_gameplay_lod_worst_iou']})",
        flush=True,
    )


if __name__ == "__main__":
    main()

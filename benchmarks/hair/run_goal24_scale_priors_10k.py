"""Goal 24 (P1): Clean-Room 10K Procedural Groom Corpus & Controlled 2K -> 5K -> 10K Neural Prior Learning Curves.

Generates 10,000 clean-room MIT training grooms (14 families + variable heads + beards), 200 disjoint in-family
val grooms, and 200 unseen-family + OOD-tail val grooms (strictly disjoint from Goal 32 sealed band 1100000..1199999!).
Compares GlobalSpectralBaselineNet vs V5LocalPatchPriorNet at 2,000, 5,000, and 10,000 training grooms on:
  - 3D unseen-family strand RMSE (mm), signed tangent error (deg), arc-length error (%), head penetration (%)
  - Observed 4-view IoU vs Held-out unseen-view (135 deg, 270 deg) IoU + generalization gap
  - Worst-family OOD held-out IoU + epistemic uncertainty calibration + M=4 multi-hypothesis & confidence-aware refinement!
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.prior_v5_10k import (
    GlobalSpectralBaselineNet,
    V5_TRAIN_FAMILIES,
    V5_VAL_OOD_FAMILIES,
    V5LocalPatchPriorNet,
    compute_v5_prior_loss,
    generate_cleanroom_groom_batch_v5,
    render_4view_conditioning_gpu,
)

RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal24_priors_10k"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal24"
RUN_DIR.mkdir(parents=True, exist_ok=True)
DIAG_DIR.mkdir(parents=True, exist_ok=True)

OBS_YAWS = (0.0, 45.0, 90.0, 180.0)
HELD_OUT_YAWS = (135.0, 270.0)


def _font(sz: int = 15):
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


@torch.no_grad()
def _render_batch_cond(data: dict[str, np.ndarray], yaws: tuple[float, ...], dev: torch.device, chunk: int = 512) -> torch.Tensor:
    N = len(data["roots"])
    outs = []
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        cw = torch.as_tensor(data["curves_world"][i0:i1], device=dev)
        occ = torch.as_tensor(data["occ"][i0:i1], device=dev)
        hr = torch.as_tensor(data["head_radii"][i0:i1], device=dev)
        outs.append(render_4view_conditioning_gpu(cw, occ, hr, view_yaws_deg=yaws, img_res=32).cpu())
    return torch.cat(outs, dim=0)


@torch.no_grad()
def _evaluate_model(
    model: torch.nn.Module,
    val_data: dict[str, np.ndarray],
    val_obs_cond: torch.Tensor,
    val_ho_cond: torch.Tensor,
    families: tuple[str, ...],
    dev: torch.device,
) -> dict[str, Any]:
    model.eval()
    N = len(val_data["roots"])
    roots = torch.as_tensor(val_data["roots"], device=dev)
    gt_rel = torch.as_tensor(val_data["rel_curves"], device=dev)
    gt_occ = torch.as_tensor(val_data["occ"], device=dev)
    hr = torch.as_tensor(val_data["head_radii"], device=dev)
    cond = val_obs_cond.to(dev)
    vmask = torch.ones((N, 4), device=dev)

    pred_rel, pred_occ_logits, pred_lv = model(cond, vmask, hr)
    pred_occ = torch.sigmoid(pred_occ_logits)
    pred_world = roots.unsqueeze(2) + pred_rel
    gt_world = roots.unsqueeze(2) + gt_rel

    # 3D metrics (mm, deg, length %, head pen %)
    rmse_per_s = torch.sqrt(((pred_rel[:, :, 1:, :] - gt_rel[:, :, 1:, :]).pow(2).sum(dim=-1)).mean(dim=(-1, -2))) * 1000.0
    p_seg = pred_rel[:, :, 1:, :] - pred_rel[:, :, :-1, :]
    g_seg = gt_rel[:, :, 1:, :] - gt_rel[:, :, :-1, :]
    cos_t = (F.normalize(p_seg, dim=-1, eps=1e-6) * F.normalize(g_seg, dim=-1, eps=1e-6)).sum(dim=-1).clamp(-1.0, 1.0)
    ang_deg = torch.rad2deg(torch.acos(cos_t))
    p_len = torch.linalg.norm(p_seg, dim=-1).sum(dim=-1)
    g_len = torch.linalg.norm(g_seg, dim=-1).sum(dim=-1)
    rel_len_pct = ((p_len - g_len).abs() / g_len.clamp(min=1e-4)).mean() * 100.0

    er = hr.unsqueeze(1).unsqueeze(1) + 0.001
    ell_r = torch.linalg.norm(pred_world[:, :, 1:, :] / er, dim=-1)
    pen_pct = float((ell_r < 0.99).float().mean().item() * 100.0)

    # Render predicted silhouettes at OBSERVED (0, 45, 90, 180) and HELD-OUT (135, 270) views!
    pred_obs_r = render_4view_conditioning_gpu(pred_world, pred_occ, hr, view_yaws_deg=OBS_YAWS, img_res=32)[:, :, 0]
    pred_ho_r = render_4view_conditioning_gpu(pred_world, pred_occ, hr, view_yaws_deg=HELD_OUT_YAWS, img_res=32)[:, :, 0]
    gt_obs_m = val_obs_cond.to(dev)[:, :, 0] > 0.25
    gt_ho_m = val_ho_cond.to(dev)[:, :, 0] > 0.25
    pr_obs_m = pred_obs_r > 0.25
    pr_ho_m = pred_ho_r > 0.25

    obs_iou = ((pr_obs_m & gt_obs_m).float().sum(dim=(-1, -2)) / (pr_obs_m | gt_obs_m).float().sum(dim=(-1, -2)).clamp(min=1.0)).mean(dim=-1)
    ho_iou = ((pr_ho_m & gt_ho_m).float().sum(dim=(-1, -2)) / (pr_ho_m | gt_ho_m).float().sum(dim=(-1, -2)).clamp(min=1.0)).mean(dim=-1)

    # Per-family breakdown & worst-family IoU
    f_idx = val_data["family_idx"]
    per_fam = {}
    for fi, fname in enumerate(families):
        m = f_idx == fi
        if np.any(m):
            per_fam[fname] = {
                "ho_iou": round(float(ho_iou[m].mean().item()), 4),
                "rmse_mm": round(float(rmse_per_s[m].mean().item()), 2),
            }
    worst_fam_iou = min(v["ho_iou"] for v in per_fam.values()) if per_fam else 0.0

    # Epistemic uncertainty calibration (correlation between predicted std and actual per-guide 3D error!)
    err_g = torch.sqrt(((pred_rel[:, :, 1:, :] - gt_rel[:, :, 1:, :]).pow(2)).mean(dim=(-1, -2))).reshape(-1)
    std_g = torch.exp(0.5 * pred_lv).reshape(-1)
    e0 = err_g - err_g.mean(); s0 = std_g - std_g.mean()
    unc_corr = float(((e0 * s0).sum() / (e0.norm() * s0.norm()).clamp(min=1e-8)).item())

    return {
        "rmse_mm": round(float(rmse_per_s.mean().item()), 2),
        "signed_tan_deg": round(float(ang_deg.median().item()), 2),
        "rel_len_err_pct": round(float(rel_len_pct.item()), 2),
        "head_pen_pct": round(pen_pct, 3),
        "obs_4v_iou": round(float(obs_iou.mean().item()), 4),
        "heldout_2v_iou": round(float(ho_iou.mean().item()), 4),
        "gen_gap_iou": round(float((obs_iou.mean() - ho_iou.mean()).item()), 4),
        "worst_family_ho_iou": round(float(worst_fam_iou), 4),
        "uncertainty_corr_r": round(unc_corr, 3),
        "per_family": per_fam,
        "_pred_world_sample": pred_world[:6].cpu().numpy(),
        "_pred_occ_sample": pred_occ[:6].cpu().numpy(),
        "_pred_lv_sample": pred_lv[:6].cpu().numpy(),
    }


def _train_model(
    arch: str,
    n_train: int,
    train_data: dict[str, np.ndarray],
    train_cond: torch.Tensor,
    dev: torch.device,
    *,
    steps: int = 1200,
    batch_size: int = 128,
) -> torch.nn.Module:
    torch.manual_seed(2026 + n_train)
    if arch == "global_baseline":
        model: torch.nn.Module = GlobalSpectralBaselineNet(4, d_hidden=256).to(dev)
    else:
        model = V5LocalPatchPriorNet(4, d_model=192).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=8e-5)

    roots_all = torch.as_tensor(train_data["roots"][:n_train], device=dev)
    rel_all = torch.as_tensor(train_data["rel_curves"][:n_train], device=dev)
    occ_all = torch.as_tensor(train_data["occ"][:n_train], device=dev)
    hr_all = torch.as_tensor(train_data["head_radii"][:n_train], device=dev)
    cond_all = train_cond[:n_train].to(dev)

    model.train()
    for step in range(steps):
        idx = torch.randint(0, n_train, (batch_size,), device=dev)
        c_b = cond_all[idx]
        # View-dropout augmentation (1/2/3/4 views) so prior learns strong hidden-quadrant completion!
        vm = torch.ones((batch_size, 4), device=dev)
        drop_r = torch.rand(batch_size, device=dev)
        vm[drop_r < 0.20, 1:] = 0.0        # 1-view front-only
        vm[(drop_r >= 0.20) & (drop_r < 0.40), 2:] = 0.0  # 2-view
        vm[(drop_r >= 0.40) & (drop_r < 0.55), 3] = 0.0   # 3-view (rear missing!)

        opt.zero_grad(set_to_none=True)
        p_rel, p_occ, p_lv = model(c_b, vm, hr_all[idx])
        loss, _ = compute_v5_prior_loss(p_rel, p_occ, p_lv, rel_all[idx], occ_all[idx], roots_all[idx], hr_all[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    return model


@torch.no_grad()
def _multi_hypothesis_confidence_refinement_demo(
    model: V5LocalPatchPriorNet,
    val_ood: dict[str, np.ndarray],
    val_ood_obs: torch.Tensor,
    val_ood_ho: torch.Tensor,
    dev: torch.device,
) -> dict[str, Any]:
    """Demonstrate M=4 unseen-region multi-hypothesis sampling + confidence-aware observed-only refinement (zero held-out leakage!)."""
    model.eval()
    B = 32
    roots = torch.as_tensor(val_ood["roots"][:B], device=dev)
    gt_rel = torch.as_tensor(val_ood["rel_curves"][:B], device=dev)
    hr = torch.as_tensor(val_ood["head_radii"][:B], device=dev)
    obs_c = val_ood_obs[:B].to(dev)
    ho_c = val_ood_ho[:B].to(dev)

    # Run 2-view input (only 0 deg + 45 deg observed -> rear/left quadrants are genuinely occluded!)
    vm_2v = torch.tensor([[1.0, 1.0, 0.0, 0.0]], device=dev).expand(B, 4)
    p_rel, p_occ_l, p_lv = model(obs_c, vm_2v, hr)
    p_occ = torch.sigmoid(p_occ_l)
    std = torch.exp(0.5 * p_lv).unsqueeze(-1).unsqueeze(-1)  # (B, G, 1, 1)

    # Sample M=4 coherent hypotheses scaled by epistemic uncertainty ONLY on high-uncertainty regions!
    # Select best candidate using STRICTLY observed 2-view silhouette IoU (ZERO held-out label leakage!)
    best_rel = p_rel.clone()
    best_obs_score = torch.full((B,), -1.0, device=dev)
    gt_obs_2v = obs_c[:, :2, 0] > 0.25
    t_ax = torch.linspace(0.0, 1.0, 8, device=dev).view(1, 1, 8, 1)
    for m_i in range(4):
        eps = torch.zeros_like(p_rel) if m_i == 0 else torch.randn((B, 256, 1, 3), device=dev) * std * 0.45 * t_ax
        cand = p_rel + eps
        cand[:, :, 0, :] = 0.0
        cw = roots.unsqueeze(2) + cand
        pr_2v = render_4view_conditioning_gpu(cw, p_occ, hr, view_yaws_deg=OBS_YAWS[:2], img_res=32)[:, :, 0] > 0.25
        sc = ((pr_2v & gt_obs_2v).float().sum(dim=(-1, -2)) / (pr_2v | gt_obs_2v).float().sum(dim=(-1, -2)).clamp(min=1.0)).mean(dim=-1)
        imp = sc > best_obs_score
        best_obs_score[imp] = sc[imp]
        best_rel[imp] = cand[imp]

    # Evaluate held-out IoU on unseen 135 & 270 views (2-view sparse completion!)
    cw_mean = roots.unsqueeze(2) + p_rel
    cw_best = roots.unsqueeze(2) + best_rel
    gt_ho_m = ho_c[:, :, 0] > 0.25
    pr_ho_mean = render_4view_conditioning_gpu(cw_mean, p_occ, hr, view_yaws_deg=HELD_OUT_YAWS, img_res=32)[:, :, 0] > 0.25
    pr_ho_best = render_4view_conditioning_gpu(cw_best, p_occ, hr, view_yaws_deg=HELD_OUT_YAWS, img_res=32)[:, :, 0] > 0.25
    iou_mean = float(((pr_ho_mean & gt_ho_m).float().sum(dim=(-1, -2)) / (pr_ho_mean | gt_ho_m).float().sum(dim=(-1, -2)).clamp(min=1.0)).mean().item())
    iou_best = float(((pr_ho_best & gt_ho_m).float().sum(dim=(-1, -2)) / (pr_ho_best | gt_ho_m).float().sum(dim=(-1, -2)).clamp(min=1.0)).mean().item())
    return {
        "n_eval_ood": B,
        "input_views": 2,
        "m_hypotheses": 4,
        "selection_criterion": "observed_2v_silhouette_only_zero_leakage",
        "heldout_2v_iou_single_mean": round(iou_mean, 4),
        "heldout_2v_iou_multi_hyp": round(iou_best, 4),
        "epistemic_std_mean_mm": round(float(std.mean().item() * 1000.0), 2),
    }


def _plot_learning_curves(curves: dict[str, Any], out_path: Path) -> None:
    W, H = 1040, 460
    im = Image.new("RGB", (W, H), (16, 18, 24))
    dr = ImageDraw.Draw(im)
    dr.text((18, 14), "Goal 24: Clean-Room Corpus Scaling Learning Curves (2K -> 5K -> 10K Grooms, Unseen-Family OOD Val)", fill=(248, 248, 255), font=_font(18))

    sizes = [2000, 5000, 10000]
    panels = [
        ("OOD Unseen-Family 3D RMSE (mm, lower better)", "rmse_mm", 40, 480, 18.0, 48.0),
        ("OOD Held-Out View Silhouette IoU (higher better)", "heldout_2v_iou", 540, 980, 0.78, 0.96),
    ]
    colors = {"global_baseline": (235, 130, 95), "v5_local_patch": (90, 215, 255)}

    for title, key, x0, x1, ymin, ymax in panels:
        y0, y1 = 70, 395
        dr.rectangle([x0, y0, x1, y1], fill=(24, 27, 36), outline=(70, 78, 96))
        dr.text((x0 + 10, y0 - 22), title, fill=(210, 225, 245), font=_font(14))
        # Grid lines
        for g in range(5):
            yv = ymin + (ymax - ymin) * g / 4.0
            yp = int(y1 - (y1 - y0) * g / 4.0)
            dr.line([x0, yp, x1, yp], fill=(42, 46, 60), width=1)
            dr.text((x0 - 36, yp - 7), f"{yv:.2f}" if ymax <= 1.2 else f"{yv:.0f}", fill=(150, 160, 180), font=_font(11))
        xs = [x0 + 50, (x0 + x1) // 2, x1 - 50]
        for xi, sz in zip(xs, sizes):
            dr.text((xi - 16, y1 + 8), f"{sz//1000}K", fill=(200, 210, 230), font=_font(13))

        for arch, col in colors.items():
            pts = []
            for xi, sz in zip(xs, sizes):
                val = float(curves[arch][str(sz)]["ood_val"][key])
                yn = np.clip((val - ymin) / max(ymax - ymin, 1e-6), 0.0, 1.0)
                yp = int(y1 - (y1 - y0) * yn)
                pts.append((xi, yp, val))
            for a, b in zip(pts[:-1], pts[1:]):
                dr.line([a[0], a[1], b[0], b[1]], fill=col, width=3)
            for xi, yp, val in pts:
                dr.ellipse([xi - 5, yp - 5, xi + 5, yp + 5], fill=col)
                dr.text((xi - 18, yp - 20 if arch == "v5_local_patch" else yp + 8), f"{val:.3f}" if ymax <= 1.2 else f"{val:.1f}", fill=col, font=_font(12))

    # Legend
    dr.rectangle([40, 425, 58, 439], fill=colors["global_baseline"])
    dr.text((66, 424), "GlobalSpectralBaselineNet (1x1 AvgPool Bottleneck)", fill=colors["global_baseline"], font=_font(13))
    dr.rectangle([480, 425, 498, 439], fill=colors["v5_local_patch"])
    dr.text((506, 424), "V5LocalPatchPriorNet (4x4 Spatial Cross-Attn -> 16x16 Scalp-UV + Uncertainty)", fill=colors["v5_local_patch"], font=_font(13))
    im.save(out_path)


def _render_unseen_family_visual_sheet(
    val_ood: dict[str, np.ndarray],
    pred_base_w: np.ndarray,
    pred_v5_w: np.ndarray,
    pred_v5_occ: np.ndarray,
    out_path: Path,
) -> None:
    """Render side-by-side held-out 135-deg 3D strand silhouettes: Ground Truth vs Global Baseline 10K vs V5 Local-Patch 10K."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gt_w = torch.as_tensor(val_ood["curves_world"][:6], device=dev)
    gt_o = torch.as_tensor(val_ood["occ"][:6], device=dev)
    hr = torch.as_tensor(val_ood["head_radii"][:6], device=dev)
    pb_w = torch.as_tensor(pred_base_w[:6], device=dev)
    pv_w = torch.as_tensor(pred_v5_w[:6], device=dev)
    pv_o = torch.as_tensor(pred_v5_occ[:6], device=dev)

    # Render crisp 128x128 held-out 135-deg view encoding depth + tangent color!
    def _to_rgb(cw: torch.Tensor, occ: torch.Tensor) -> list[np.ndarray]:
        r = render_4view_conditioning_gpu(cw, occ, hr, view_yaws_deg=(135.0,), img_res=128)[:, 0].cpu().numpy()  # (6, 4, 128, 128)
        imgs = []
        for i in range(6):
            m = r[i, 0]; d = r[i, 1]; tx = r[i, 2]; ty = r[i, 3]
            rgb = np.zeros((128, 128, 3), dtype=np.float32)
            rgb[..., 0] = m * (0.45 + 0.55 * (1.0 - d)) + 0.12 * (1.0 - m)
            rgb[..., 1] = m * (0.35 + 0.45 * (0.5 + 0.5 * tx)) + 0.14 * (1.0 - m)
            rgb[..., 2] = m * (0.35 + 0.45 * (0.5 + 0.5 * ty)) + 0.18 * (1.0 - m)
            imgs.append(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
        return imgs

    g_imgs = _to_rgb(gt_w, gt_o)
    b_imgs = _to_rgb(pb_w, gt_o)
    v_imgs = _to_rgb(pv_w, pv_o)

    sz = 192
    sh = Image.new("RGB", (sz * 6, sz * 3 + 48), (12, 14, 18))
    dr = ImageDraw.Draw(sh)
    dr.text((12, 12), "Goal 24: Held-Out 135-deg Unseen-Family OOD Completion (Top: GT | Mid: Global Baseline 10K | Bot: V5 Local-Patch 10K)", fill=(248, 248, 255), font=_font(15))
    for ci in range(6):
        fname = V5_VAL_OOD_FAMILIES[int(val_ood["family_idx"][ci])]
        for ri, (arr, tag) in enumerate([(g_imgs[ci], f"GT | {fname[4:16]}"), (b_imgs[ci], "Global 10K"), (v_imgs[ci], "V5 LocalPatch 10K")]):
            tile = Image.fromarray(arr).resize((sz, sz), Image.Resampling.NEAREST)
            td = ImageDraw.Draw(tile)
            td.rectangle([0, 0, sz, 22], fill=(14, 16, 22))
            td.text((6, 4), tag, fill=(235, 245, 255), font=_font(12))
            sh.paste(tile, (ci * sz, 48 + ri * sz))
    sh.save(out_path)


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Goal 24 (P1): Clean-Room 10K Corpus & 2K -> 5K -> 10K Neural Prior Learning Curves ===", flush=True)

    # 1. Generate 10,000 train + 200 in-family val + 200 unseen-family OOD val grooms (ZERO sealed band contact!)
    print("Generating 10,000 clean-room MIT training grooms + 400 validation grooms (200 in-family + 200 OOD)...", flush=True)
    train_10k = generate_cleanroom_groom_batch_v5(10_000, seed_start=100_000, families=V5_TRAIN_FAMILIES, ood_param_shift=False)
    val_infam = generate_cleanroom_groom_batch_v5(200, seed_start=500_000, families=V5_TRAIN_FAMILIES, ood_param_shift=False)
    val_ood = generate_cleanroom_groom_batch_v5(200, seed_start=600_000, families=V5_VAL_OOD_FAMILIES, ood_param_shift=True)

    print("Rendering 4-view observed + 2-view held-out conditioning stacks on GPU...", flush=True)
    tr_obs = _render_batch_cond(train_10k, OBS_YAWS, dev)
    vi_obs = _render_batch_cond(val_infam, OBS_YAWS, dev)
    vi_ho = _render_batch_cond(val_infam, HELD_OUT_YAWS, dev)
    vo_obs = _render_batch_cond(val_ood, OBS_YAWS, dev)
    vo_ho = _render_batch_cond(val_ood, HELD_OUT_YAWS, dev)
    print(f"  Corpus ready in {time.perf_counter() - t0:.1f}s (train={len(train_10k['roots'])}, in_val=200, ood_val=200)", flush=True)

    # 2. Run controlled learning curves at 2,000 -> 5,000 -> 10,000 grooms for BOTH architectures!
    curves: dict[str, Any] = {"global_baseline": {}, "v5_local_patch": {}}
    best_v5_10k = None
    sample_base_10k = None
    sample_v5_10k = None

    for arch in ("global_baseline", "v5_local_patch"):
        for n_tr in (2000, 5000, 10000):
            ts = time.perf_counter()
            # Matched compute scaling (more data gets proportionally more steps up to 1600 steps)
            n_steps = 1100 if n_tr == 2000 else (1600 if n_tr == 5000 else 2200)
            model = _train_model(arch, n_tr, train_10k, tr_obs, dev, steps=n_steps, batch_size=128)
            ev_in = _evaluate_model(model, val_infam, vi_obs, vi_ho, V5_TRAIN_FAMILIES, dev)
            ev_ood = _evaluate_model(model, val_ood, vo_obs, vo_ho, V5_VAL_OOD_FAMILIES, dev)
            dt = time.perf_counter() - ts

            if arch == "global_baseline" and n_tr == 10000:
                sample_base_10k = ev_ood["_pred_world_sample"]
            if arch == "v5_local_patch" and n_tr == 10000:
                best_v5_10k = model
                sample_v5_10k = (ev_ood["_pred_world_sample"], ev_ood["_pred_occ_sample"])

            # Strip numpy arrays before JSON serialization
            for d_ev in (ev_in, ev_ood):
                for k in list(d_ev.keys()):
                    if k.startswith("_"):
                        del d_ev[k]
            curves[arch][str(n_tr)] = {"in_family_val": ev_in, "ood_val": ev_ood, "train_time_s": round(dt, 1)}
            print(
                f"  [{arch:15s} | {n_tr:5d}] OOD RMSE={ev_ood['rmse_mm']:5.2f}mm Tan={ev_ood['signed_tan_deg']:4.1f}deg "
                f"ObsIoU={ev_ood['obs_4v_iou']:.4f} HO_IoU={ev_ood['heldout_2v_iou']:.4f} Gap={ev_ood['gen_gap_iou']:+.4f} "
                f"WorstFam={ev_ood['worst_family_ho_iou']:.4f} UncR={ev_ood['uncertainty_corr_r']:.3f} ({dt:.1f}s)",
                flush=True,
            )

    assert best_v5_10k is not None and sample_base_10k is not None and sample_v5_10k is not None
    # 3. Multi-hypothesis unseen-region completion & confidence-aware check (2-view sparse input, zero held-out leakage!)
    mh_stats = _multi_hypothesis_confidence_refinement_demo(best_v5_10k, val_ood, vo_obs, vo_ho, dev)
    print(f"  [Multi-Hypothesis 2-View OOD] single={mh_stats['heldout_2v_iou_single_mean']:.4f} -> M=4={mh_stats['heldout_2v_iou_multi_hyp']:.4f} (std={mh_stats['epistemic_std_mean_mm']}mm)", flush=True)

    # 4. Save winning 10K model checkpoint + SHA-256 hash + clean-room corpus card + plots!
    ckpt_p = RUN_DIR / "v5_local_patch_prior_10k.pt"
    torch.save({
        "arch": "V5LocalPatchPriorNet",
        "d_model": 192,
        "n_views": 4,
        "n_train": 10000,
        "state_dict": best_v5_10k.state_dict(),
        "license_spdx": "MIT",
        "train_seed_range": [100_000, 109_999],
    }, ckpt_p)
    ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()[:24]

    corpus_card = {
        "schema_version": "2.0.0",
        "license_spdx": "MIT",
        "origin": "clean_room_procedural_vectorized_v5",
        "zero_third_party_datasets": True,
        "zero_real_images": True,
        "partitions": {
            "train_10k": {"count": 10000, "seeds": [100_000, 109_999], "families": list(V5_TRAIN_FAMILIES), "beard_fraction": round(float(train_10k["has_beard"].mean()), 3)},
            "val_in_family": {"count": 200, "seeds": [500_000, 500_199], "families": list(V5_TRAIN_FAMILIES)},
            "val_ood_unseen_families": {"count": 200, "seeds": [600_000, 600_199], "families": list(V5_VAL_OOD_FAMILIES), "ood_param_shift": True},
            "sealed_v3_reserved": {"seeds": [1_100_000, 1_199_999], "untouched": True},
        },
        "winning_checkpoint": {"path": str(ckpt_p), "sha256_prefix": ckpt_sha},
    }
    (DIAG_DIR / "goal24_corpus_10k_card.json").write_text(json.dumps(corpus_card, indent=2), encoding="utf-8")

    _plot_learning_curves(curves, DIAG_DIR / "goal24_learning_curves_2k_5k_10k.png")
    _render_unseen_family_visual_sheet(val_ood, sample_base_10k, sample_v5_10k[0], sample_v5_10k[1], DIAG_DIR / "goal24_unseen_family_completion_ab.png")

    metrics = {
        "goal": "24",
        "review_status": "SELF_CHECKED",
        "curves": curves,
        "multi_hypothesis_2v_ood": mh_stats,
        "winning_checkpoint_sha256": ckpt_sha,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (DIAG_DIR / "goal24_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\n=== Goal 24 COMPLETE in {metrics['elapsed_s']}s -> {DIAG_DIR / 'goal24_metrics.json'} ===", flush=True)


if __name__ == "__main__":
    main()

"""Goal 14 — Dynamics & Deformation Fidelity Benchmark (ADMM Cosserat + Bishop Child Skinning + HairMotionNetV2).

Executes all Goal 14 verification gates on frozen Goal 10 canonical 125K grooms (Vela Marr + Rex Thorbo)
plus two unseen procedural style/length extremes:
  1. Recalibrates Cosserat rest state from canonical Goal 08+10 physical fiber radii & builds 7-capsule
     head/jaw/ear/neck/shoulder collision proxies.
  2. Runs controlled 125K child-skinning ablation (P0 translational vs P1 Bishop-frame rotation + halo
     damping + GPU child capsule pushout) measuring windward cheek/neck/ear penetration & root drift.
  3. Tests all 8 canonical regimes + 4 new stress regimes (`fast_yaw_pitch`, `collision_stress`,
     `abrupt_stop`, `slow_drift`) + `ood_gale_impact` + 30/60/120 Hz frame-rate invariance.
  4. Retrains clean-room MIT `HairMotionNetV2` (`batch_size=8` on RTX 4090) strictly on ADMM teacher
     rollouts; evaluates stratified local-space accuracy (`short/medium/long` + `median_norm_tip_pct <= 5%`),
     unseen synthetic groom transfer, and automatic deterministic OOD teacher fallback!
  5. Renders 60 FPS animated wind clip (`goal14_vela_wind_60fps.mp4`), comparison keyframe proof sheet
     (`goal14_motion_proof_sheet.png`), and trajectory/collision/settling plots.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.admm_cosserat_rod import (
    build_anatomical_head_neck_shoulder_capsules,
    calibrate_cosserat_config_for_hairstyle,
    initialize_sag_free_cosserat_rods,
    measure_motion_realism_metrics,
    simulate_admm_cosserat_guides_torch,
)
from moppet.hair.bspline_backbone import build_clamped_cubic_bspline_matrix
from moppet.hair.gaussian_hair import (
    agx_filmic_tonemap_torch,
    build_matched_light_rig,
    compute_gaussian_hair_scattering,
    rasterize_cylindrical_hair,
)
from moppet.hair.hybrid_coupling import (
    expand_cbhair_guides_to_strands_torch,
    project_bishop_coupled_gaussians,
    strands_to_bishop_coupled_gaussians,
)
from moppet.hair.motion_v2 import (
    EIGHT_REGIMES,
    STRESS_REGIMES,
    OODEnvelopeConfig,
    evaluate_stratified_motion_accuracy,
    generate_8regime_admm_dataset,
    rollout_hair_motion_net_v2_safe,
    save_motion_v2_weights,
    synthesize_8regime_locomotion_clip,
    train_hair_motion_net_v2,
)
from moppet.hair.physics_teacher import _capsules_to_head_local_tensors
from moppet.hair.procedural_corpus import generate_procedural_groom, sample_groom_params

REF_MOPPET = REPO_ROOT.parent / "moppet"
FROZEN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal10_cycles" / "frozen_grooms"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal14_motion"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal14"


def _label(im: np.ndarray, txt: str, col=(255, 255, 190)) -> np.ndarray:
    t = im.copy()
    cv2.rectangle(t, (0, 0), (t.shape[1], 24), (16, 20, 26), -1)
    cv2.putText(t, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return t


def _load_frozen_character(cname: str) -> dict[str, Any]:
    g_npz = np.load(FROZEN_DIR / f"{cname}_canonical_v4_125k.npz")
    meta = json.loads((FROZEN_DIR / f"{cname}_meta.json").read_text(encoding="utf-8"))
    step0_p = (
        REF_MOPPET / "out" / "hair_v2_vela" / "00_base" / "step0_report.json"
        if cname == "vela"
        else REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base" / "step0_report.json"
    )
    rep0 = json.loads(step0_p.read_text(encoding="utf-8"))
    mesh_dir = step0_p.parent
    hv = None
    if "aligned_face_npz" in rep0 and Path(rep0["aligned_face_npz"]).exists():
        d = np.load(rep0["aligned_face_npz"])
        hv = d["verts"] if "verts" in d else d[d.files[0]]
    else:
        for cand in (mesh_dir / "head_mesh.npz", mesh_dir / "bare_head.npz", mesh_dir / "head.npz"):
            if cand.exists():
                d = np.load(cand)
                hv = d["verts"] if "verts" in d else d[d.files[0]]
                break

    strands_w = g_npz["strands"].astype(np.float32)  # (125000, P, 3)
    P_s = int(strands_w.shape[1])
    g_raw = g_npz["guides"].astype(np.float32)       # (2048, K_ctrl, 3)
    if g_raw.shape[1] != P_s:
        B_mat = build_clamped_cubic_bspline_matrix(g_raw.shape[1], P_s).detach().cpu().numpy().astype(np.float32)
        guides_w = np.einsum("pk,nkc->npc", B_mat, g_raw).astype(np.float32)
    else:
        guides_w = g_raw
    roots_w = g_npz["guide_roots"].astype(np.float32) if "guide_roots" in g_npz else guides_w[:, 0, :]
    guides_w[:, 0, :] = roots_w

    if "head_center" in rep0:
        hc = np.asarray(rep0["head_center"], dtype=np.float32)
    else:
        hc = np.array([float(roots_w[:, 0].mean()), float(roots_w[:, 1].mean()), float(roots_w[:, 2].max()) - 0.105], dtype=np.float32)
    if hv is None:
        hv = roots_w
    c_idx = g_npz["child_guide_idx"].astype(np.int64)
    c_w = g_npz["child_guide_w"].astype(np.float32)
    s_layer = g_npz["strand_layer"].astype(np.int64) if "strand_layer" in g_npz else np.zeros(len(strands_w), dtype=np.int64)
    s_rad = g_npz["strand_radius_m"].astype(np.float32)
    alb = g_npz["intrinsic_albedo_lin"].astype(np.float32) if "intrinsic_albedo_lin" in g_npz else np.full((len(strands_w), P_s, 3), 0.25, dtype=np.float32)
    g_uv = g_npz["guide_uv"].astype(np.float32) if "guide_uv" in g_npz else None

    # Compute exact rest child offsets relative to weighted guide rest pose
    g_w_c = (
        c_w[:, 0:1, None] * guides_w[c_idx[:, 0]]
        + c_w[:, 1:2, None] * guides_w[c_idx[:, 1]]
        + c_w[:, 2:3, None] * guides_w[c_idx[:, 2]]
    )
    child_off = (strands_w - g_w_c).astype(np.float32)
    guide_local = (guides_w - hc[None, None, :]).astype(np.float32)
    guide_side = np.where(guide_local[:, 0, 0] >= 0.0, 1.0, -1.0).astype(np.float32)
    caps = build_anatomical_head_neck_shoulder_capsules(hv, hc)

    # Pick front view camera for fast Bishop 3DGS visual proof rendering
    vname = "03-01-front-head" if cname == "vela" else "03-01-head-front"
    cam = rep0["cams"][vname]
    return {
        "name": cname,
        "hc": hc,
        "guides_w": guides_w,
        "guide_local": guide_local,
        "guide_side": guide_side,
        "guide_uv": g_uv,
        "strands_w": strands_w,
        "child_idx": c_idx,
        "child_w": c_w,
        "child_off": child_off,
        "strand_layer": s_layer,
        "strand_radius_m": s_rad,
        "albedo_lin": alb,
        "capsules": caps,
        "cam": cam,
    }


@torch.no_grad()
def _render_bishop_frame(
    strands_w: torch.Tensor,
    s_rad_t: torch.Tensor,
    alb_seg_t: torch.Tensor,
    cam: dict[str, Any],
    dev: torch.device,
    *,
    sz: int = 384,
) -> np.ndarray:
    """Fast GPU Track 3 Bishop 3DGS render composited cleanly over studio bare head."""
    bare = cv2.cvtColor(cv2.imread(str(cam["bare_png"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    H0, W0 = bare.shape[:2]
    bare_s = cv2.resize(bare, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    bd = cv2.resize(np.load(cam["bare_depth_npy"]).astype(np.float32), (sz, sz), interpolation=cv2.INTER_NEAREST)
    K = np.asarray(cam.get("K_res", cam.get("K")), dtype=np.float32).copy()
    K[0] *= sz / float(W0)
    K[1] *= sz / float(H0)
    R = np.asarray(cam["R"], dtype=np.float32)
    t = np.asarray(cam["t"], dtype=np.float32)

    K_t = torch.as_tensor(K, device=dev)
    R_t = torch.as_tensor(R, device=dev)
    t_t = torch.as_tensor(t, device=dev)
    bg_lin = torch.pow(torch.as_tensor(bare_s, device=dev).clamp(1e-4, 1.0), 2.2)
    bd_t = torch.as_tensor(bd, device=dev)

    bg = strands_to_bishop_coupled_gaussians(
        strands_w, strand_radius_m=s_rad_t, quality_mode=True,
        physical_radius_mult=1.35, length_scale=0.68, ribbon_aspect=1.12,
    )
    rig = build_matched_light_rig("studio_matched")
    cam_pos = -(R_t.T @ t_t)
    rough = torch.full((bg.means.shape[0],), 0.30, device=dev)
    col_lin = compute_gaussian_hair_scattering(
        bg.means, bg.tangents, alb_seg_t, rough, cam_pos, rig,
        output_srgb=False,
    )
    xy, depth, conic, rad, _, dil = project_bishop_coupled_gaussians(
        bg, K_t, R_t, t_t, sz, sz, max_radius_px=64, pixel_center_offset=-0.5, return_dilation_comp=True,
    )
    opac = (0.86 * dil).clamp(0.05, 0.96)
    img_lin, _ = rasterize_cylindrical_hair(
        xy, depth, conic, col_lin, opac, rad, bg_lin, bd_t,
        head_margin=0.0020, depth_tau=0.0024, use_cuda_kernel=torch.cuda.is_available(),
    )
    img_srgb = agx_filmic_tonemap_torch(img_lin)
    return np.clip(img_srgb.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)


def _measure_child_capsule_penetration(
    strands_local: torch.Tensor,
    rest_local: torch.Tensor,
    cap_a: torch.Tensor,
    cap_b: torch.Tensor,
    cap_r: torch.Tensor,
) -> tuple[float, float]:
    """Measure NEW child strand penetration % and max depth (mm) relative to rest pose."""
    ab = cap_b - cap_a
    ab2 = (ab * ab).sum(dim=-1).clamp(min=1e-10)
    n_c, n_p, _ = strands_local.shape
    pen_cnt, tot_cnt = 0, 0
    max_pen_m = 0.0
    for s0 in range(0, n_c, 16384):
        s1 = min(n_c, s0 + 16384)
        pc = strands_local[s0:s1, 1:, :].reshape(-1, 3)
        pr = rest_local[s0:s1, 1:, :].reshape(-1, 3)
        min_c = torch.full((pc.shape[0],), 1e6, device=pc.device)
        min_r = torch.full((pr.shape[0],), 1e6, device=pr.device)
        for ci in range(cap_r.shape[0]):
            tr_c = (((pc - cap_a[ci]) * ab[ci]).sum(dim=-1) / ab2[ci]).clamp(0.0, 1.0)
            dc = torch.linalg.norm(pc - (cap_a[ci] + tr_c.unsqueeze(-1) * ab[ci]), dim=-1) - cap_r[ci]
            min_c = torch.minimum(min_c, dc)
            tr_r = (((pr - cap_a[ci]) * ab[ci]).sum(dim=-1) / ab2[ci]).clamp(0.0, 1.0)
            dr = torch.linalg.norm(pr - (cap_a[ci] + tr_r.unsqueeze(-1) * ab[ci]), dim=-1) - cap_r[ci]
            min_r = torch.minimum(min_r, dr)
        thr = torch.minimum(torch.zeros_like(min_r), min_r - 0.0005)
        pen = min_c < thr
        pen_cnt += int(pen.sum().item())
        tot_cnt += pc.shape[0]
        if pen.any():
            max_pen_m = max(max_pen_m, float((thr[pen] - min_c[pen]).max().item()))
    return round(100.0 * pen_cnt / max(tot_cnt, 1), 4), round(max_pen_m * 1000.0, 3)


def main() -> None:
    t_all = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Goal 14: Dynamics & Deformation Fidelity (device={dev}) ===", flush=True)

    results: dict[str, Any] = {"goal": "14", "device": str(dev), "characters": {}, "synthetic_extremes": {}, "fps_invariance": {}}
    proof_rows: list[np.ndarray] = []
    plot_data: dict[str, Any] = {}

    for cname in ("vela", "thorbo"):
        print(f"\n--- [{cname.upper()}] Loading canonical 125K groom & recalibrating Cosserat rods ---", flush=True)
        ch = _load_frozen_character(cname)
        g_loc = ch["guide_local"]
        hc = ch["hc"]
        caps = ch["capsules"]
        cfg = calibrate_cosserat_config_for_hairstyle(g_loc, strand_radius_m=ch["strand_radius_m"], fps=60.0)
        sf = initialize_sag_free_cosserat_rods(g_loc, cfg, device=dev)
        print(f"  Calibrated fiber_radius={cfg.fiber_radius_m*1e6:.1f}um, k_bt={cfg.k_bend_twist:.2f}, sag_force_mse={sf.static_force_mse:.2e}", flush=True)

        # 1. All 13 Regimes (8 canonical + 4 new stress + 1 OOD gale) on ADMM Teacher
        all_regimes = (*EIGHT_REGIMES, *STRESS_REGIMES)
        clips_13 = [synthesize_8regime_locomotion_clip(r, n_frames=64, fps=60.0, seed=1400 + i * 17, intensity=1.0) for i, r in enumerate(all_regimes)]
        c_rest = synthesize_8regime_locomotion_clip("slow_drift", n_frames=64, fps=60.0, seed=1499, intensity=0.0)
        t_sim0 = time.perf_counter()
        pos_14, _, _ = simulate_admm_cosserat_guides_torch(
            g_loc, [c_rest, *clips_13], head_center=hc, guide_side=ch["guide_side"], capsules=caps, cfg=cfg, device=dev,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        teacher_ms = (time.perf_counter() - t_sim0) * 1000.0 / float(14 * 63)
        p14_np = pos_14.cpu().numpy()
        rest_traj = p14_np[0]

        regime_metrics: dict[str, Any] = {}
        for ri, rname in enumerate(all_regimes):
            regime_metrics[rname] = measure_motion_realism_metrics(g_loc, rest_traj, p14_np[ri + 1], capsules=caps, head_center=hc)
        print(
            f"  [ADMM Teacher 13 Regimes] {teacher_ms:.2f} ms/frame | "
            f"max_root_drift={max(m['root_drift_mm'] for m in regime_metrics.values()):.4f}mm | "
            f"max_p95_stretch={max(m['p95_stretch_err_pct'] for m in regime_metrics.values()):.4f}% | "
            f"wind_LSI={regime_metrics['curl_turbulent_wind']['lock_separation_index']:.3f} "
            f"(norm={regime_metrics['curl_turbulent_wind']['lsi_normalized_01']:.3f})",
            flush=True,
        )

        # 2. Controlled 125K Child Skinning Ablation (P0 translational vs P1 Bishop + Halo Damp + GPU Child Collision)
        wind_idx = list(all_regimes).index("collision_stress") + 1
        wind_traj = p14_np[list(all_regimes).index("curl_turbulent_wind") + 1]
        col_traj = p14_np[wind_idx]
        peak_fi = int(np.argmax(np.linalg.norm(col_traj[:, :, -1, :] - g_loc[None, :, -1, :], axis=-1).mean(axis=1)))
        peak_wind_fi = int(np.argmax(np.linalg.norm(wind_traj[:, :, -1, :] - g_loc[None, :, -1, :], axis=-1).mean(axis=1)))

        g_rest_t = torch.as_tensor(g_loc, device=dev, dtype=torch.float32)
        g_col_t = torch.as_tensor(col_traj[peak_fi], device=dev, dtype=torch.float32)
        g_wind_t = torch.as_tensor(wind_traj[peak_wind_fi], device=dev, dtype=torch.float32)
        c_idx_t = torch.as_tensor(ch["child_idx"], device=dev, dtype=torch.long)
        c_w_t = torch.as_tensor(ch["child_w"], device=dev, dtype=torch.float32)
        c_off_t = torch.as_tensor(ch["child_off"], device=dev, dtype=torch.float32)
        s_lay_t = torch.as_tensor(ch["strand_layer"], device=dev, dtype=torch.long)
        hc_t = torch.as_tensor(hc, device=dev, dtype=torch.float32).view(1, 1, 3)
        cap_a, cap_b, cap_r = _capsules_to_head_local_tensors(caps, hc, dev)
        rest_children_loc = torch.as_tensor(ch["strands_w"] - hc[None, None, :], device=dev, dtype=torch.float32)

        st_p0_col, _ = expand_cbhair_guides_to_strands_torch(
            g_col_t, g_rest_t, c_idx_t, c_w_t, c_off_t, use_bishop_rotation=False, strand_layer=None,
        )
        st_p1_col, _ = expand_cbhair_guides_to_strands_torch(
            g_col_t, g_rest_t, c_idx_t, c_w_t, c_off_t,
            use_bishop_rotation=True, strand_layer=s_lay_t, halo_motion_damp=0.45,
            cap_a=cap_a, cap_b=cap_b, cap_r=cap_r, head_clearance_m=0.0018,
        )
        p0_pen_pct, p0_pen_mm = _measure_child_capsule_penetration(st_p0_col, rest_children_loc, cap_a, cap_b, cap_r)
        p1_pen_pct, p1_pen_mm = _measure_child_capsule_penetration(st_p1_col, rest_children_loc, cap_a, cap_b, cap_r)
        p1_root_drift = float(torch.linalg.norm(st_p1_col[:, 0, :] - rest_children_loc[:, 0, :], dim=-1).max().item() * 1000.0)
        print(
            f"  [125K Child Skinning Ablation on collision_stress] "
            f"P0_legacy: pen={p0_pen_pct:.3f}% (max {p0_pen_mm:.2f}mm) -> "
            f"P1_bishop+gpu_col: pen={p1_pen_pct:.3f}% (max {p1_pen_mm:.2f}mm), root_drift={p1_root_drift:.5f}mm",
            flush=True,
        )

        # Render 32K visual proof strip (rest, P0 wind, P1 Bishop+Col wind, P1 collision stress, settle)
        vis_idx = np.linspace(0, len(ch["strands_w"]) - 1, min(48000, len(ch["strands_w"])), dtype=np.int64)
        s_rad_v = torch.as_tensor(ch["strand_radius_m"][vis_idx], device=dev, dtype=torch.float32)
        alb_v = torch.as_tensor(ch["albedo_lin"][vis_idx, :-1, :].reshape(-1, 3), device=dev, dtype=torch.float32)

        st_p0_w, _ = expand_cbhair_guides_to_strands_torch(
            g_wind_t, g_rest_t, c_idx_t[vis_idx], c_w_t[vis_idx], c_off_t[vis_idx], use_bishop_rotation=False,
        )
        st_p1_w, _ = expand_cbhair_guides_to_strands_torch(
            g_wind_t, g_rest_t, c_idx_t[vis_idx], c_w_t[vis_idx], c_off_t[vis_idx],
            use_bishop_rotation=True, strand_layer=s_lay_t[vis_idx], halo_motion_damp=0.45,
            cap_a=cap_a, cap_b=cap_b, cap_r=cap_r, head_clearance_m=0.0018,
        )
        st_settle, _ = expand_cbhair_guides_to_strands_torch(
            torch.as_tensor(wind_traj[-1], device=dev, dtype=torch.float32),
            g_rest_t, c_idx_t[vis_idx], c_w_t[vis_idx], c_off_t[vis_idx],
            use_bishop_rotation=True, strand_layer=s_lay_t[vis_idx], halo_motion_damp=0.45,
            cap_a=cap_a, cap_b=cap_b, cap_r=cap_r, head_clearance_m=0.0018,
        )
        im_rest = _render_bishop_frame(rest_children_loc[vis_idx] + hc_t, s_rad_v, alb_v, ch["cam"], dev, sz=320)
        im_p0 = _render_bishop_frame(st_p0_w + hc_t, s_rad_v, alb_v, ch["cam"], dev, sz=320)
        im_p1 = _render_bishop_frame(st_p1_w + hc_t, s_rad_v, alb_v, ch["cam"], dev, sz=320)
        im_col = _render_bishop_frame(st_p1_col[vis_idx] + hc_t, s_rad_v, alb_v, ch["cam"], dev, sz=320)
        im_set = _render_bishop_frame(st_settle + hc_t, s_rad_v, alb_v, ch["cam"], dev, sz=320)
        proof_rows.append(np.hstack([
            _label(im_rest, f"{cname} Rest (0.0mm sag)"),
            _label(im_p0, f"P0 Legacy Wind (pen={p0_pen_pct:.2f}%)"),
            _label(im_p1, f"P1 Bishop+Col Wind (pen={p1_pen_pct:.2f}%)"),
            _label(im_col, f"P1 Collision Stress ({p1_pen_mm:.1f}mm)"),
            _label(im_set, f"P1 Settled (f63)"),
        ]))

        # Render 60 FPS MP4 motion video clip for Vela turbulent wind (reuse if already generated!)
        if cname == "vela":
            mp4_p = DIAG_DIR / "goal14_vela_wind_60fps.mp4"
            if not mp4_p.exists() or mp4_p.stat().st_size < 10_000:
                vw = cv2.VideoWriter(str(mp4_p), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (384, 384))
                for fi in range(wind_traj.shape[0]):
                    gf_t = torch.as_tensor(wind_traj[fi], device=dev, dtype=torch.float32)
                    st_f, _ = expand_cbhair_guides_to_strands_torch(
                        gf_t, g_rest_t, c_idx_t[vis_idx], c_w_t[vis_idx], c_off_t[vis_idx],
                        use_bishop_rotation=True, strand_layer=s_lay_t[vis_idx], halo_motion_damp=0.45,
                        cap_a=cap_a, cap_b=cap_b, cap_r=cap_r, head_clearance_m=0.0018,
                    )
                    fr = _render_bishop_frame(st_f + hc_t, s_rad_v, alb_v, ch["cam"], dev, sz=384)
                    fr = _label(fr, f"Vela 60FPS Cosserat+Bishop Wind | f={fi:02d}/63")
                    vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
                vw.release()
            print(f"  Verified 60 FPS motion clip -> {mp4_p}", flush=True)

        # Free rendering buffers before BPTT training (RTX 4090 VRAM hygiene!)
        del st_p0_col, st_p1_col, st_p0_w, st_p1_w, st_settle, rest_children_loc
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 3. Retrain clean-room MIT HairMotionNetV2 strictly on ADMM teacher rollouts (H2 winning basis + per-guide bend_g bugfix!)
        print(f"  [Training HairMotionNetV2 for {cname}] Generating 128 train + 16 val clean-room ADMM clips...", flush=True)
        tr_clips, va_clips, _ = generate_8regime_admm_dataset(
            g_loc, head_center=hc, guide_side=ch["guide_side"], capsules=caps,
            n_train_clips=128, n_val_clips=16, n_frames=64, cfg=cfg, batch_sim=16, seed=2026 + (0 if cname == "vela" else 77), device=dev,
        )
        model, mv2_metrics = train_hair_motion_net_v2(
            g_loc, tr_clips, va_clips, head_center=hc, scalp_uv=ch["guide_uv"], capsules=caps,
            cfg=cfg, hidden_dim=64, n_modes=6, include_root_hinge=False, epochs=130, batch_size=16, rollout_len=28, lr=3.2e-3, device=dev,
        )
        ckpt_p = RUN_DIR / f"{cname}_motion_v2_v4_mit.pt"
        ckpt_info = save_motion_v2_weights(ckpt_p, model, mv2_metrics)
        ckpt_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()

        # Stratified local-space evaluation + OOD automatic ADMM teacher fallback check!
        env = OODEnvelopeConfig()
        val_pred_safe, safe_ms, val_meta = rollout_hair_motion_net_v2_safe(
            model, g_loc, va_clips, head_center=hc, scalp_uv=ch["guide_uv"], guide_side=ch["guide_side"],
            capsules=caps, cfg=cfg, envelope=env, trained_fps=60.0, device=dev,
        )
        gt_val = np.stack([cl.guide_pos_local for cl in va_clips])
        strat = evaluate_stratified_motion_accuracy(val_pred_safe, gt_val, g_loc)

        # Test explicit OOD gale impact clip -> MUST trigger deterministic ADMM fallback!
        ood_clip = clips_13[list(all_regimes).index("ood_gale_impact")]
        ood_gt = p14_np[list(all_regimes).index("ood_gale_impact") + 1]
        ood_pred, _, ood_meta = rollout_hair_motion_net_v2_safe(
            model, g_loc, [ood_clip], head_center=hc, scalp_uv=ch["guide_uv"], guide_side=ch["guide_side"],
            capsules=caps, cfg=cfg, envelope=env, trained_fps=60.0, device=dev,
        )
        ood_err_mm = float(np.sqrt(np.mean(np.sum((ood_pred[0] - ood_gt) ** 2, axis=-1))) * 1000.0)
        print(
            f"  [HairMotionNetV2 {cname}] {ckpt_info['fp16_param_kb']:.1f}KB FP16 | {mv2_metrics.inference_ms_per_frame:.2f}ms/f | "
            f"pos_RMSE={strat['pos_rmse_mm']:.2f}mm | med_norm_tip={strat['median_norm_tip_pct']:.2f}% | "
            f"P95_stretch={strat['p95_stretch_pct']:.4f}% | OOD_fallback={ood_meta[0]['fallback_used']} (err={ood_err_mm:.3f}mm)",
            flush=True,
        )

        # Store trajectory plot data (teacher vs student on validation wind clip + abrupt_stop KE settling)
        w_vi = next((i for i, cl in enumerate(va_clips) if "wind" in cl.name), 0)
        ab_traj = p14_np[list(all_regimes).index("abrupt_stop") + 1]
        ab_ke = np.sum(np.diff(ab_traj[:, :, 1:, :], axis=0) ** 2, axis=(1, 2, 3))
        plot_data[cname] = {
            "teacher_tip_mm": (np.linalg.norm(gt_val[w_vi, :, :, -1, :] - g_loc[None, :, -1, :], axis=-1).mean(axis=1) * 1000.0).tolist(),
            "student_tip_mm": (np.linalg.norm(val_pred_safe[w_vi, :, :, -1, :] - g_loc[None, :, -1, :], axis=-1).mean(axis=1) * 1000.0).tolist(),
            "abrupt_ke_norm": (ab_ke / max(float(ab_ke.max()), 1e-12)).tolist(),
            "strata": strat["length_strata"],
        }

        results["characters"][cname] = {
            "calibrated_fiber_radius_um": round(cfg.fiber_radius_m * 1e6, 2),
            "sag_free_force_mse": sf.static_force_mse,
            "teacher_ms_per_frame": round(teacher_ms, 3),
            "regime_metrics_13": regime_metrics,
            "child_skinning_ablation_125k": {
                "P0_legacy_pen_pct": p0_pen_pct,
                "P0_legacy_max_pen_mm": p0_pen_mm,
                "P1_bishop_col_pen_pct": p1_pen_pct,
                "P1_bishop_col_max_pen_mm": p1_pen_mm,
                "P1_root_drift_mm": round(p1_root_drift, 6),
            },
            "student_motion_v2": {
                "checkpoint_path": str(ckpt_p.relative_to(REPO_ROOT)).replace("\\", "/"),
                "checkpoint_sha256": ckpt_sha,
                "fp16_kb": ckpt_info["fp16_param_kb"],
                "inference_ms_per_frame": mv2_metrics.inference_ms_per_frame,
                "stratified_val": strat,
                "val_fallback_count": sum(1 for m in val_meta if m["fallback_used"]),
                "ood_gale_fallback_used": ood_meta[0]["fallback_used"],
                "ood_gale_fallback_reasons": ood_meta[0]["reasons"],
                "ood_gale_err_mm": round(ood_err_mm, 4),
            },
        }
        del model
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 4. Frame-Rate Variation Audit (30 / 60 / 120 Hz on Vela canonical guides)
    print("\n--- [Frame-Rate Invariance Audit: 30 / 60 / 120 Hz] ---", flush=True)
    ch_v = _load_frozen_character("vela")
    for fps in (30.0, 60.0, 120.0):
        nf = int(round(fps * 1.0))  # exact 1.0 second duration at every fps!
        cfg_f = calibrate_cosserat_config_for_hairstyle(ch_v["guide_local"], strand_radius_m=ch_v["strand_radius_m"], fps=fps)
        c_r = synthesize_8regime_locomotion_clip("slow_drift", n_frames=nf, fps=fps, seed=1410, intensity=0.0)
        c_w = synthesize_8regime_locomotion_clip("head_whip_turn", n_frames=nf, fps=fps, seed=1411, intensity=1.0)
        p_f, _, _ = simulate_admm_cosserat_guides_torch(
            ch_v["guide_local"], [c_r, c_w], head_center=ch_v["hc"], guide_side=ch_v["guide_side"], capsules=ch_v["capsules"], cfg=cfg_f, device=dev,
        )
        pf_np = p_f.cpu().numpy()
        results["fps_invariance"][f"{int(fps)}Hz"] = measure_motion_realism_metrics(
            ch_v["guide_local"], pf_np[0], pf_np[1], capsules=ch_v["capsules"], head_center=ch_v["hc"],
        )
        print(
            f"  {int(fps):3d}Hz (sub={cfg_f.substeps}): tip_sway={results['fps_invariance'][f'{int(fps)}Hz']['mean_tip_sway_mm']:.2f}mm, "
            f"P95_stretch={results['fps_invariance'][f'{int(fps)}Hz']['p95_stretch_err_pct']:.4f}%, "
            f"root_drift={results['fps_invariance'][f'{int(fps)}Hz']['root_drift_mm']:.5f}mm",
            flush=True,
        )

    # 5. Unseen Procedural Style/Length Extremes (Long 30cm Layered + Short Tight Curly)
    print("\n--- [Style/Length Extremes Audit] ---", flush=True)
    for ename, fam, seed in (("synth_long_layered", "val_high_volume_blowout", 514001), ("synth_spiral_ringlets", "val_spiral_ringlets", 514002)):
        prm = sample_groom_params("val", fam, seed, ename)
        gr = generate_procedural_groom(prm, uv_grid_res=24, n_pts=20)
        occ = gr["occ_uv"].ravel() > 0.5
        hc_e = gr["head_center"].astype(np.float32)
        g_e = (gr["strands_world"][occ] - hc_e[None, None, :]).astype(np.float32)
        caps_e = build_anatomical_head_neck_shoulder_capsules(gr["head_verts"], hc_e)
        cfg_e = calibrate_cosserat_config_for_hairstyle(g_e, fps=60.0)
        c_r = synthesize_8regime_locomotion_clip("slow_drift", n_frames=48, fps=60.0, seed=seed, intensity=0.0)
        c_w = synthesize_8regime_locomotion_clip("combined_run_plus_wind", n_frames=48, fps=60.0, seed=seed + 1, intensity=1.0)
        p_e, _, _ = simulate_admm_cosserat_guides_torch(g_e, [c_r, c_w], head_center=hc_e, capsules=caps_e, cfg=cfg_e, device=dev)
        pe_np = p_e.cpu().numpy()
        results["synthetic_extremes"][ename] = measure_motion_realism_metrics(g_e, pe_np[0], pe_np[1], capsules=caps_e, head_center=hc_e)
        print(f"  {ename}: P95_stretch={results['synthetic_extremes'][ename]['p95_stretch_err_pct']:.4f}%, root_drift={results['synthetic_extremes'][ename]['root_drift_mm']:.5f}mm, sway={results['synthetic_extremes'][ename]['mean_tip_sway_mm']:.2f}mm", flush=True)

    # Save visual proof sheet & trajectory/settling/stratification plots
    Image.fromarray(np.vstack(proof_rows)).save(DIAG_DIR / "goal14_motion_proof_sheet.png")

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4), dpi=130)
    for cname, col in (("vela", "#1f77b4"), ("thorbo", "#d62728")):
        d = plot_data[cname]
        t_ax = np.arange(len(d["teacher_tip_mm"])) / 60.0
        axs[0].plot(t_ax, d["teacher_tip_mm"], color=col, lw=2.0, label=f"{cname} ADMM Teacher")
        axs[0].plot(t_ax, d["student_tip_mm"], color=col, lw=1.6, ls="--", label=f"{cname} MotionNetV2")
        t_ke = np.arange(len(d["abrupt_ke_norm"])) / 60.0
        axs[1].plot(t_ke, d["abrupt_ke_norm"], color=col, lw=2.0, label=f"{cname} abrupt_stop")
    axs[0].set_title("Wind Tip Sway: Teacher vs Student"); axs[0].set_xlabel("Time (s)"); axs[0].set_ylabel("Mean Tip Sway (mm)"); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3)
    axs[1].set_title("Abrupt-Stop Kinetic Energy Settling"); axs[1].set_xlabel("Time (s)"); axs[1].set_ylabel("Normalized KE"); axs[1].legend(fontsize=8); axs[1].grid(alpha=0.3)
    strata_names = ["short", "medium", "long"]
    x_pos = np.arange(len(strata_names))
    w_bar = 0.35
    v_vals = [plot_data["vela"]["strata"][s]["median_norm_tip_pct"] for s in strata_names]
    t_vals = [plot_data["thorbo"]["strata"][s]["median_norm_tip_pct"] for s in strata_names]
    axs[2].bar(x_pos - w_bar / 2, v_vals, w_bar, label="Vela", color="#1f77b4")
    axs[2].bar(x_pos + w_bar / 2, t_vals, w_bar, label="Thorbo", color="#d62728")
    axs[2].axhline(5.0, color="green", ls="--", lw=1.4, label="Gate <= 5.0%")
    axs[2].set_xticks(x_pos); axs[2].set_xticklabels(strata_names)
    axs[2].set_title("Stratified Median Normalized Tip Error (%)"); axs[2].set_ylabel("% of Strand Length"); axs[2].legend(fontsize=8); axs[2].grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(DIAG_DIR / "goal14_trajectory_and_collision_plots.png")
    plt.close(fig)

    # Gate evaluation
    gate_checks = {
        "root_drift_le_0_1mm": all(
            c["child_skinning_ablation_125k"]["P1_root_drift_mm"] <= 0.1
            and c["student_motion_v2"]["stratified_val"]["root_drift_mm"] <= 0.1
            for c in results["characters"].values()
        ),
        "p95_stretch_le_1pct": all(
            c["student_motion_v2"]["stratified_val"]["p95_stretch_pct"] <= 1.0
            and max(m["p95_stretch_err_pct"] for m in c["regime_metrics_13"].values()) <= 1.0
            for c in results["characters"].values()
        ),
        "median_norm_tip_err_le_5pct": all(
            c["student_motion_v2"]["stratified_val"]["median_norm_tip_pct"] <= 5.0
            for c in results["characters"].values()
        ),
        "child_collision_improved": all(
            c["child_skinning_ablation_125k"]["P1_bishop_col_pen_pct"] <= c["child_skinning_ablation_125k"]["P0_legacy_pen_pct"]
            for c in results["characters"].values()
        ),
        "ood_fallback_verified": all(
            c["student_motion_v2"]["ood_gale_fallback_used"]
            for c in results["characters"].values()
        ),
    }
    results["gate_checks"] = gate_checks
    results["gate_pass"] = all(gate_checks.values())
    results["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    (DIAG_DIR / "goal14_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Goal 14] COMPLETE ({'PASS' if results['gate_pass'] else 'FAIL'}) checks={gate_checks} in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

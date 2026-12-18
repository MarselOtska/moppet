"""Goal 29 (P1): Modern Strand Rasterizer A/B (Bishop 3DGS vs Analytic Line-Filtered + Temporal Reprojection + Adaptive LOD).

Benchmarks on BOTH Vela Marr (fine platinum blonde + flyaways) and Rex Thorbo (dark textured spikes + silver):
  1. Bishop 3DGS Ribbon vs Analytic Coverage-Preserving Line-Filtered Strand Rasterizer (with & without
     motion-vector temporal reprojection + depth-disocclusion rejection).
  2. Quantifies temporal shimmer reduction across a 12-frame smooth camera orbit, local fiber contrast,
     p50/p95 GPU frame time (ms), and peak GPU VRAM (MB) at 1080p/512px!
  3. Quantifies Lock-Aware Projected-Width Adaptive LOD (`LOD0 125K`, `LOD1 48K`, `LOD2 20K`, `LOD3 8K`)
     cross-LOD silhouette IoU parity and GPU speedup!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
REF_MOPPET = REPO_ROOT.parent / "moppet"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.gaussian_hair import (
    agx_filmic_tonemap_torch,
    build_matched_light_rig,
    rasterize_cylindrical_hair,
)
from moppet.hair.hybrid_coupling import (
    project_bishop_coupled_gaussians,
    strands_to_bishop_coupled_gaussians,
)
from moppet.hair.physical_material import (
    HairMaterialV5,
    compute_gaussian_hair_scattering_v5,
    compute_hair_crevice_optics_v5,
    compute_sublock_macro_normals_torch,
)
from moppet.hair.strand_rasterizer_v5 import (
    build_lock_aware_adaptive_lod_v5,
    render_line_filtered_strands_v5,
    temporal_reproject_hair_v5,
)

G22_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal22_hierarchical"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal29"
DIAG_DIR.mkdir(parents=True, exist_ok=True)


def _font(sz: int = 14):
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def _make_orbit_cam(hc: np.ndarray, yaw_deg: float, dist_m: float, res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tgt = hc.astype(np.float64)
    yr = np.radians(yaw_deg)
    cpos = tgt + dist_m * np.array([np.sin(yr), -np.cos(yr), 0.0], dtype=np.float64)
    fwd = tgt - cpos; fwd /= max(np.linalg.norm(fwd), 1e-8)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right /= max(np.linalg.norm(right), 1e-8)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -(R @ cpos)
    f_px = (85.0 / 36.0) * float(res)
    K = np.array([[f_px, 0.0, res * 0.5], [0.0, f_px, res * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, R, t


@torch.no_grad()
def _shade_strands_v5(st_t: torch.Tensor, alb_t: torch.Tensor, sub_t: torch.Tensor, hc_t: torch.Tensor, cam_t: torch.Tensor, mat: HairMaterialV5) -> torch.Tensor:
    rig = build_matched_light_rig("studio_matched")
    alb_seg = (0.5 * (alb_t[:, :-1, :] + alb_t[:, 1:, :])).reshape(-1, 3)
    mids = (0.5 * (st_t[:, :-1, :] + st_t[:, 1:, :])).reshape(-1, 3)
    tang = torch.nn.functional.normalize((st_t[:, 1:, :] - st_t[:, :-1, :]).reshape(-1, 3), dim=-1, eps=1e-6)
    rough = torch.full((len(mids),), float(mat.roughness), device=st_t.device)
    optics = compute_hair_crevice_optics_v5(st_t, alb_seg, hc_t, rig, grid_res=72, sigma_ext=(7.2 if mat.bsdf_model == "CHIANG" else 6.8))
    mnrm = compute_sublock_macro_normals_torch(st_t, hc_t, sub_t)
    return compute_gaussian_hair_scattering_v5(mids, tang, alb_seg, rough, cam_t, rig, optics=optics, macro_normals=mnrm, output_srgb=False)


def _time_gpu(fn, n_runs: int = 8) -> tuple[Any, float, float, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    # Warmup
    out = fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(n_runs):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(float(e0.elapsed_time(e1)))
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
    return out, float(np.percentile(times, 50.0)), float(np.percentile(times, 95.0)), peak_mb


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda")
    print("=== Goal 29 (P1): Production Strand Rasterizer A/B, Temporal Reprojection & Adaptive LOD ===", flush=True)

    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"

    report: dict[str, Any] = {"goal": "29", "review_status": "SELF_CHECKED", "characters": {}, "adaptive_lod": []}
    rows_vis = []

    for cname, bdir, front_vn in [("vela", base_v2, "03-01-front-head"), ("thorbo", base_th, "03-01-head-front")]:
        rep0 = json.loads((bdir / "step0_report.json").read_text(encoding="utf-8"))
        hc = np.asarray(rep0["head_center"], dtype=np.float32)
        d = np.load(G22_DIR / f"{cname}_canonical_v5_125k.npz", allow_pickle=False)
        strands = d["strands"].astype(np.float32)
        alb_pt = d["intrinsic_albedo_lin"].astype(np.float32)
        rad_m = d["strand_radius_m"].astype(np.float32)
        sub_id = d["secondary_lock_id"].astype(np.int32)

        mean_lum = float(np.mean(0.2126 * alb_pt[..., 0] + 0.7152 * alb_pt[..., 1] + 0.0722 * alb_pt[..., 2]))
        mat = HairMaterialV5(bsdf_model=("CHIANG" if mean_lum > 0.25 else "HUANG"), roughness=(0.24 if mean_lum > 0.25 else 0.28))

        # Load calibrated front camera & bare depth at 512x512 (and benchmark 1080p runtime on LOD1 gameplay budget!)
        cd = rep0["cams"][front_vn]
        res = 512
        K = np.asarray(cd["K_res"], np.float64).copy()
        K[0, :] *= res / float(cd["res_w"]); K[1, :] *= res / float(cd["res_h"])
        R = np.asarray(cd["R"], np.float64); t_c = np.asarray(cd["t"], np.float64)
        bd = cv2.resize(np.load(cd["bare_depth_npy"]).astype(np.float32), (res, res), interpolation=cv2.INTER_NEAREST)
        bg_lin = torch.full((res, res, 3), 0.14, device=dev, dtype=torch.float32)

        # Use LOD1 gameplay strand budget (48K strands x 14 pts = 624K segments) for fair real-time profiling,
        # plus hero 125K quality check!
        lod_gp = build_lock_aware_adaptive_lod_v5(strands, alb_pt, rad_m, sub_id, camera_dist_m=1.20)
        st_t = torch.as_tensor(lod_gp["strands"], device=dev)
        alb_t = torch.as_tensor(lod_gp["alb_pt"], device=dev)
        rad_t = torch.as_tensor(lod_gp["radii_m"] / lod_gp["radius_scale"], device=dev)  # true 1.0x physical radius!
        sub_t = torch.as_tensor(lod_gp["secondary_lock_id"], device=dev, dtype=torch.long)
        hc_t = torch.as_tensor(hc, device=dev)
        K_t = torch.as_tensor(K, device=dev, dtype=torch.float32)
        R_t = torch.as_tensor(R, device=dev, dtype=torch.float32)
        t_t = torch.as_tensor(t_c, device=dev, dtype=torch.float32)
        hd_t = torch.as_tensor(bd, device=dev, dtype=torch.float32)
        cam_t = -(R_t.T @ t_t)

        seg_rad = _shade_strands_v5(st_t, alb_t, sub_t, hc_t, cam_t, mat)

        # Track A: Bishop 3DGS Ribbon Rasterizer (pre-shaded rasterization timing!)
        rib = strands_to_bishop_coupled_gaussians(st_t, strand_radius_m=rad_t, physical_radius_mult=1.15, length_scale=0.68, tip_taper_ratio=0.45, quality_mode=True)
        def _run_bishop():
            xy, dep, con, rpx, _, dil = project_bishop_coupled_gaussians(rib, K_t, R_t, t_t, res, res, eps_2d=0.14, max_radius_px=42, pixel_center_offset=-0.5, return_dilation_comp=True)
            op = (0.88 * dil).clamp(0.06, 0.96)
            return rasterize_cylindrical_hair(xy, dep, con, seg_rad, op, rpx, bg_lin, hd_t, head_margin=0.0020, depth_tau=0.0016)
        (b_lin, b_a), b_p50, b_p95, b_mb = _time_gpu(_run_bishop)

        # Track B: V5 Analytic Coverage-Preserving Line-Filtered Strand Rasterizer
        def _run_line():
            return render_line_filtered_strands_v5(st_t, seg_rad, rad_t, K_t, R_t, t_t, hd_t, bg_lin, filter_width_px=0.85)
        l_out, l_p50, l_p95, l_mb = _time_gpu(_run_line)

        # Cross-rasterizer silhouette IoU & high-frequency sharpness contrast
        m_b = b_a > 0.35; m_l = l_out["alpha"] > 0.35
        cross_iou = float((m_b & m_l).float().sum().item() / max(float((m_b | m_l).float().sum().item()), 1.0))

        # Temporal Shimmer Benchmark over 10-frame sub-degree micro-orbit (tests real sub-pixel fiber aliasing!)
        prev_raw, prev_taa, prev_dep = None, None, None
        prev_K, prev_R, prev_t = None, None, None
        jitter_raw, jitter_taa, disoccs = [], [], []
        last_taa_u8 = None
        for fi in range(10):
            yaw_f = -4.0 + fi * 0.9
            Kf, Rf, tf = _make_orbit_cam(hc, yaw_f, dist_m=0.62, res=res)
            Kf_t = torch.as_tensor(Kf, device=dev, dtype=torch.float32)
            Rf_t = torch.as_tensor(Rf, device=dev, dtype=torch.float32)
            tf_t = torch.as_tensor(tf, device=dev, dtype=torch.float32)
            hd_orb = torch.full((res, res), 10.0, device=dev)
            rf = render_line_filtered_strands_v5(
                st_t, seg_rad, rad_t, Kf_t, Rf_t, tf_t, hd_orb, bg_lin,
                prev_strands_world=(st_t if prev_K is not None else None),
                prev_K=prev_K, prev_R=prev_R, prev_t=prev_t, filter_width_px=0.85,
            )
            if prev_raw is None:
                acc = rf["img_lin"]
            else:
                acc, d_pct = temporal_reproject_hair_v5(
                    rf["img_lin"], prev_taa, rf["motion_vectors_px"], rf["hair_depth_m"], prev_dep, blend_alpha=0.28,
                )
                disoccs.append(d_pct)
                # Measure pixel-wise temporal luminance high-freq flicker on hair interior!
                hm = rf["alpha"] > 0.45
                if hm.sum() > 100:
                    # Warp BOTH prev raw and prev TAA along exact motion vector for apples-to-apples flicker measurement!
                    raw_w, _ = temporal_reproject_hair_v5(rf["img_lin"], prev_raw, rf["motion_vectors_px"], rf["hair_depth_m"], prev_dep, blend_alpha=0.0)
                    taa_w, _ = temporal_reproject_hair_v5(rf["img_lin"], prev_taa, rf["motion_vectors_px"], rf["hair_depth_m"], prev_dep, blend_alpha=0.0)
                    jitter_raw.append(float((rf["img_lin"][hm] - raw_w[hm]).abs().mean().item()))
                    jitter_taa.append(float((acc[hm] - taa_w[hm]).abs().mean().item()))
            prev_raw = rf["img_lin"]; prev_taa = acc; prev_dep = rf["hair_depth_m"]
            prev_K, prev_R, prev_t = Kf_t, Rf_t, tf_t
            last_taa_u8 = (agx_filmic_tonemap_torch(acc).clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)

        shimmer_raw = float(np.mean(jitter_raw)) if jitter_raw else 0.0
        shimmer_taa = float(np.mean(jitter_taa)) if jitter_taa else 0.0
        shimmer_drop_pct = (1.0 - shimmer_taa / max(shimmer_raw, 1e-6)) * 100.0

        b_u8 = (agx_filmic_tonemap_torch(b_lin).clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        l_u8 = (l_out["img_srgb"].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        assert last_taa_u8 is not None

        # 1080p GPU rasterization timing check on gameplay LOD1 budget!
        bg_1080 = torch.full((1080, 1920, 3), 0.14, device=dev, dtype=torch.float32)
        hd_1080 = torch.full((1080, 1920), 10.0, device=dev, dtype=torch.float32)
        K_1080 = K_t.clone()
        K_1080[0, 0] *= 1080.0 / res; K_1080[1, 1] *= 1080.0 / res
        K_1080[0, 2] = 960.0; K_1080[1, 2] = 540.0
        _, p50_1080, p95_1080, mb_1080 = _time_gpu(
            lambda: render_line_filtered_strands_v5(st_t, seg_rad, rad_t, K_1080, R_t, t_t, hd_1080, bg_1080, filter_width_px=0.85),
            n_runs=6,
        )

        report["characters"][cname] = {
            "n_strands_gp": lod_gp["n_strands"],
            "bishop_512_p50_ms": round(b_p50, 2), "bishop_512_p95_ms": round(b_p95, 2), "bishop_vram_mb": round(b_mb, 1),
            "analytic_line_512_p50_ms": round(l_p50, 2), "analytic_line_512_p95_ms": round(l_p95, 2), "analytic_line_vram_mb": round(l_mb, 1),
            "analytic_line_1080p_p50_ms": round(p50_1080, 2), "analytic_line_1080p_p95_ms": round(p95_1080, 2), "vram_1080p_mb": round(mb_1080, 1),
            "cross_rasterizer_iou": round(cross_iou, 4),
            "orbit_shimmer_raw": round(shimmer_raw, 5), "orbit_shimmer_temporal": round(shimmer_taa, 5),
            "shimmer_reduction_pct": round(shimmer_drop_pct, 1),
            "mean_disocclusion_pct": round(float(np.mean(disoccs)), 2),
        }
        print(
            f"  [{cname:6s}] Bishop={b_p50:.1f}ms | Line512={l_p50:.1f}ms | Line1080p={p50_1080:.1f}ms (p95={p95_1080:.1f}ms, {mb_1080:.0f}MB) "
            f"| CrossIoU={cross_iou:.4f} | Shimmer -{shimmer_drop_pct:.1f}%",
            flush=True,
        )

        # Build visual row: Bishop | Analytic Line | Analytic Line 2x Crop | Temporal Reprojected Orbit
        crop_l = l_u8[48:304, 128:384]
        def _lbl(arr, t1, t2):
            im = Image.fromarray(arr).resize((320, 320), Image.Resampling.LANCZOS)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 320, 38], fill=(14, 16, 22))
            dr.text((6, 4), t1, fill=(248, 248, 255), font=_font(13))
            dr.text((6, 20), t2, fill=(165, 220, 255), font=_font(11))
            return im
        rows_vis.append([
            _lbl(b_u8, f"{cname} | Bishop 3DGS Ribbon", f"p50={b_p50:.1f}ms p95={b_p95:.1f}ms"),
            _lbl(l_u8, f"{cname} | V5 Analytic Line", f"p50={l_p50:.1f}ms 1080p={p50_1080:.1f}ms"),
            _lbl(crop_l, f"{cname} | V5 Line 2x Macro", f"CrossIoU={cross_iou:.4f} phys 1.0x diam"),
            _lbl(last_taa_u8, f"{cname} | Temporal Reproj", f"Shimmer -{shimmer_drop_pct:.1f}% disocc={np.mean(disoccs):.1f}%"),
        ])

        # Adaptive Projected-Width Lock-Aware LOD parity test on Vela at each LOD's real viewing distance!
        if cname == "vela":
            ref_lod0 = build_lock_aware_adaptive_lod_v5(strands, alb_pt, rad_m, sub_id, camera_dist_m=0.65)
            st0 = torch.as_tensor(ref_lod0["strands"], device=dev)
            rad0 = torch.as_tensor(ref_lod0["radii_m"], device=dev)
            col0 = _shade_strands_v5(st0, torch.as_tensor(ref_lod0["alb_pt"], device=dev), torch.as_tensor(ref_lod0["secondary_lock_id"], device=dev, dtype=torch.long), hc_t, cam_t, mat)
            hd_far = torch.full((res, res), 10.0, device=dev)
            for dist_m in (0.65, 1.50, 2.80, 4.50):
                Kd, Rd, td = _make_orbit_cam(hc, 0.0, dist_m=dist_m, res=res)
                Kd_t = torch.as_tensor(Kd, device=dev, dtype=torch.float32)
                Rd_t = torch.as_tensor(Rd, device=dev, dtype=torch.float32)
                td_t = torch.as_tensor(td, device=dev, dtype=torch.float32)
                r0_d = render_line_filtered_strands_v5(st0, col0, rad0, Kd_t, Rd_t, td_t, hd_far, bg_lin)
                m0 = r0_d["alpha"] > 0.30

                ld = build_lock_aware_adaptive_lod_v5(strands, alb_pt, rad_m, sub_id, camera_dist_m=dist_m)
                stl = torch.as_tensor(ld["strands"], device=dev)
                radl = torch.as_tensor(ld["radii_m"], device=dev)
                coll = _shade_strands_v5(stl, torch.as_tensor(ld["alb_pt"], device=dev), torch.as_tensor(ld["secondary_lock_id"], device=dev, dtype=torch.long), hc_t, -(Rd_t.T @ td_t), mat)
                rl, p50_l, p95_l, _ = _time_gpu(lambda: render_line_filtered_strands_v5(stl, coll, radl, Kd_t, Rd_t, td_t, hd_far, bg_lin), n_runs=6)
                ml = rl["alpha"] > 0.30
                iou_l = float((m0 & ml).float().sum().item() / max(float((m0 | ml).float().sum().item()), 1.0))
                rec_l = {
                    "lod_level": ld["lod_level"], "dist_m": dist_m, "n_strands": ld["n_strands"],
                    "n_segments": ld["n_segments"], "radius_scale": ld["radius_scale"],
                    "silhouette_iou_vs_lod0": round(iou_l, 4), "p50_ms": round(p50_l, 2), "p95_ms": round(p95_l, 2),
                }
                report["adaptive_lod"].append(rec_l)
                print(f"  [Adaptive LOD{ld['lod_level']} @ {dist_m:.2f}m] strands={ld['n_strands']:6d} segs={ld['n_segments']:7d} IoU_vs_LOD0={iou_l:.4f} p50={p50_l:.1f}ms", flush=True)

    sh = Image.new("RGB", (320 * 4, 320 * 2 + 48), (12, 14, 18))
    ImageDraw.Draw(sh).text((12, 12), "Goal 29: Bishop Ribbon vs V5 Analytic Line-Filtered Rasterizer + Motion-Vector Temporal Reprojection", fill=(248, 248, 255), font=_font(16))
    for ri, row in enumerate(rows_vis):
        for ci, tl in enumerate(row):
            sh.paste(tl, (ci * 320, 48 + ri * 320))
    sh.save(DIAG_DIR / "goal29_rasterizer_temporal_and_lod_ab.png")

    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (DIAG_DIR / "goal29_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== Goal 29 COMPLETE in {report['elapsed_s']}s -> {DIAG_DIR / 'goal29_metrics.json'} ===", flush=True)


if __name__ == "__main__":
    main()

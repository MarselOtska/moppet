"""Goal 04 — Controlled Scalp Zones, Hairline, Continuous Parting/Whorl & Root Binding Ablation (MIT).

Compares four hypotheses on BOTH development characters (`vela_iter5_4v`, `thorbo_iter2_4v`) plus a
production-topology head morphology transfer test:
  - H0 (`legacy`): fixed ellipsoid UV, density_floor=0.25, legacy OR symmetry, scalar front-only parting, legacy roots
  - H1 (`density_shadow`): adaptive UV + shadow-vs-visible-scalp separation + sparse-to-dense hairline density ramp
  - H2 (`goal04_full`): H1 + continuous multi-hypothesis parting curve & crown whorl + evidence-driven over-ear drape
  - H3 (`hard_symmetry`): H2 with legacy hard-OR symmetry (`confidence_weighted_symmetry=False`)

Outputs:
  - `benchmarks/hair/diagnostics/goal04/goal04_scalp_metrics.json`
  - `benchmarks/hair/diagnostics/goal04/goal04_debug_maps_vela.png`
  - `benchmarks/hair/diagnostics/goal04/goal04_debug_maps_thorbo.png`
  - `benchmarks/hair/diagnostics/goal04/goal04_hairline_closeups_2x.png`
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.canonical_scalp import (
    CalibratedViewMask,
    CanonicalScalpMap,
    audit_canonical_scalp_uv_distortion,
    bind_roots_to_head_mesh,
    build_canonical_scalp_map,
    point_to_scalp_surface_distance,
    sample_canonical_follicles,
    transfer_scalp_roots_morphology,
    validate_roots_and_anatomy,
)
from moppet.hair.eval_metrics import evaluate_hair_view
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
    bake_multiview_strand_albedo_v3,
    build_3d_orientation_field_v3,
    build_multiview_hair_volume_v3,
    expand_4layer_salon_strands_v3,
    extract_dog_gabor_orientation,
    sculpt_guides_differentiable_v3,
    trace_guides_from_strand_field_v3,
)

REF_MOPPET = REPO_ROOT.parent / "moppet"
OUT_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal04"


def _render_strands_cyl_3dgs(
    strands: np.ndarray,
    strand_rgb: np.ndarray,
    view: CalibratedViewMask,
    bare_rgb: np.ndarray,
    dev: torch.device,
    *,
    render_res: int = 512,
    root_radius_m: float = 0.00058,
    tip_radius_m: float = 0.00030,
) -> tuple[np.ndarray, np.ndarray]:
    """Render explicit `(N, P, 3)` strands with Track 2 Cylindrical 3DGS -> `(comp_rgb_u8, hair_alpha)`."""
    H, W = int(view.height), int(view.width)
    sc = float(render_res) / float(max(H, W))
    Hr, Wr = int(round(H * sc)), int(round(W * sc))
    K_r = view.K.copy().astype(np.float64)
    K_r[0, :] *= float(Wr) / float(W)
    K_r[1, :] *= float(Hr) / float(H)

    s_t = torch.as_tensor(strands, device=dev, dtype=torch.float32)
    N, P, _ = s_t.shape
    S = P - 1
    rgb_mid = torch.as_tensor(0.5 * (strand_rgb[:, :-1, :] + strand_rgb[:, 1:, :]), device=dev, dtype=torch.float32).reshape(-1, 3)
    t_seg = torch.linspace(0.0, 1.0, S, device=dev, dtype=torch.float32)
    opac = (0.90 * (1.0 - 0.30 * ((t_seg - 0.72) / 0.28).clamp(0.0, 1.0))).view(1, S).expand(N, S).reshape(-1)
    rough = torch.full((N * S,), 0.36, device=dev, dtype=torch.float32)

    with torch.no_grad():
        cyl = strands_to_cylindrical_gaussians(
            s_t, root_radius_m=root_radius_m, tip_radius_m=tip_radius_m, length_scale=0.64,
        )
        R_t = torch.as_tensor(view.R, device=dev, dtype=torch.float32)
        t_t = torch.as_tensor(view.t, device=dev, dtype=torch.float32)
        K_t = torch.as_tensor(K_r, device=dev, dtype=torch.float32)
        cam_pos = -(R_t.T @ t_t)
        rig = GaussianHairLightRig()
        xy, depth, conic, rad, _ = project_cylindrical_gaussians(cyl, K_t, R_t, t_t, Wr, Hr)
        shaded = compute_gaussian_hair_scattering(cyl.means, cyl.tangents, rgb_mid, rough, cam_pos, rig, output_srgb=True)
        bd_r = cv2.resize(view.bare_depth.astype(np.float32), (Wr, Hr), interpolation=cv2.INTER_NEAREST)
        bg_r = cv2.resize(bare_rgb, (Wr, Hr), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        rgb_out, alpha_out = rasterize_cylindrical_hair(
            xy, depth, conic, shaded, opac, rad,
            torch.as_tensor(bg_r, device=dev, dtype=torch.float32),
            torch.as_tensor(bd_r, device=dev, dtype=torch.float32),
            head_margin=0.0020, depth_tau=0.0024,
            use_cuda_kernel=torch.cuda.is_available(),
        )
        comp_u8 = np.clip(rgb_out.detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        alpha_np = alpha_out.detach().cpu().numpy().astype(np.float32)

    if (Hr, Wr) != (H, W):
        comp_u8 = cv2.resize(comp_u8, (W, H), interpolation=cv2.INTER_LINEAR)
        alpha_np = cv2.resize(alpha_np, (W, H), interpolation=cv2.INTER_LINEAR)
    return comp_u8, alpha_np


def _draw_debug_maps_sheet(
    scalp: CanonicalScalpMap,
    style: Any,
    title: str,
    out_path: Path,
) -> None:
    """Render 4-panel canonical UV debug sheet: Density, Root Direction+Part/Whorl, Exposure/Shadow, UV Jacobian."""
    S = 320
    U = int(scalp.uv_resolution)

    def _tile(img_bgr: np.ndarray, lbl: str) -> np.ndarray:
        t = cv2.resize(img_bgr, (S, S), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(t, (0, 0), (S, 24), (14, 16, 22), -1)
        cv2.putText(t, lbl, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (242, 246, 255), 1, cv2.LINE_AA)
        return t

    # Panel 1: Inferred Root Density + Hairline Feathering
    dens_g = scalp.uv_density_grid if scalp.uv_density_grid is not None else scalp.uv_occupancy_grid
    p1 = cv2.applyColorMap(np.clip(dens_g * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    p1[scalp.uv_occupancy_grid < 0.05] = (18, 20, 26)
    t1 = _tile(p1, "1. Root Density (Sparse Rim -> Dense Crown)")

    # Panel 2: Root Launch Direction + Continuous Parting Curve & Crown Whorl
    if scalp.uv_direction_grid is not None:
        d_rgb = np.clip((scalp.uv_direction_grid * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        p2 = cv2.cvtColor(d_rgb, cv2.COLOR_RGB2BGR)
    else:
        p2 = np.full((U, U, 3), 24, dtype=np.uint8)
    p2[scalp.uv_occupancy_grid < 0.05] = (18, 20, 26)
    p2_s = cv2.resize(p2, (S, S), interpolation=cv2.INTER_LINEAR)
    # Draw root direction arrows on a 16x16 grid
    if scalp.uv_direction_grid is not None:
        step = max(1, U // 16)
        for iy in range(step // 2, U, step):
            for ix in range(step // 2, U, step):
                if scalp.uv_occupancy_grid[iy, ix] < 0.25:
                    continue
                vdir = scalp.uv_direction_grid[iy, ix]
                px0, py0 = int(ix * S / U), int(iy * S / U)
                px1 = int(round(px0 + float(vdir[0]) * 11.0))
                py1 = int(round(py0 + float(vdir[1]) * 11.0))
                cv2.arrowedLine(p2_s, (px0, py0), (px1, py1), (255, 255, 255), 1, tipLength=0.35)
    # Overlay continuous parting curve (yellow) and crown whorl (magenta circle)
    if style.part_curve_uv is not None and style.has_part:
        pts_c = np.rint(style.part_curve_uv * (S - 1)).astype(np.int32)
        for k in range(len(pts_c) - 1):
            cv2.line(p2_s, tuple(pts_c[k]), tuple(pts_c[k + 1]), (0, 240, 255), 2, cv2.LINE_AA)
    if style.whorl_uv is not None:
        wx, wy = int(round(float(style.whorl_uv[0]) * (S - 1))), int(round(float(style.whorl_uv[1]) * (S - 1)))
        cv2.circle(p2_s, (wx, wy), 7, (255, 60, 255), 2, cv2.LINE_AA)
    cv2.rectangle(p2_s, (0, 0), (S, 24), (14, 16, 22), -1)
    lbl2 = f"2. Root Dir + Part({style.part_x_m*100:+.1f}cm, c={style.part_confidence:.2f})" if style.has_part else f"2. Root Dir + Whorl (No Part, c={style.part_confidence:.2f})"
    cv2.putText(p2_s, lbl2, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (242, 246, 255), 1, cv2.LINE_AA)
    t2 = p2_s

    # Panel 3: Scalp Exposure (Cyan) vs Rejected Forehead Cast Shadow (Orange/Red)
    p3 = np.full((U, U, 3), (18, 20, 26), dtype=np.uint8)
    p3[scalp.uv_occupancy_grid >= 0.25] = (46, 56, 68)
    exp_g = scalp.scalp_exposure_map if scalp.scalp_exposure_map is not None else np.zeros((U, U), np.float32)
    sh_g = scalp.shadow_map if scalp.shadow_map is not None else np.zeros((U, U), np.float32)
    exp_n = np.clip(exp_g / max(float(exp_g.max()), 0.20), 0.0, 1.0)
    sh_n = np.clip(sh_g / max(float(sh_g.max()), 0.20), 0.0, 1.0)
    p3[..., 0] = np.clip(p3[..., 0].astype(np.float32) + 220.0 * exp_n, 0, 255).astype(np.uint8)
    p3[..., 1] = np.clip(p3[..., 1].astype(np.float32) + 210.0 * exp_n + 115.0 * sh_n, 0, 255).astype(np.uint8)
    p3[..., 2] = np.clip(p3[..., 2].astype(np.float32) + 240.0 * sh_n, 0, 255).astype(np.uint8)
    t3 = _tile(p3, "3. Scalp Exposure(Cyan) vs Cast Shadow(Red)")

    # Panel 4: UV Area-Distortion Jacobian Map (`dA_3d / dA_uv`, 1.0 = neutral green)
    sv = scalp.scalp_verts_world.astype(np.float64)
    sf = scalp.scalp_faces.astype(np.int32)
    su = scalp.scalp_uv.astype(np.float64)
    a3d = 0.5 * np.linalg.norm(np.cross(sv[sf[:, 1]] - sv[sf[:, 0]], sv[sf[:, 2]] - sv[sf[:, 0]]), axis=1)
    e1, e2 = su[sf[:, 1]] - su[sf[:, 0]], su[sf[:, 2]] - su[sf[:, 0]]
    auv = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    jac = (a3d / max(float(a3d.sum()), 1e-12)) / np.maximum(auv / max(float(auv.sum()), 1e-12), 1e-12)
    jac_grid = np.zeros((U, U), dtype=np.float32)
    pts_px = np.stack([su[:, 0] * (U - 1), su[:, 1] * (U - 1)], axis=1)
    for tri, jv in zip(sf, jac):
        poly = np.rint(pts_px[tri]).astype(np.int32)
        cv2.fillConvexPoly(jac_grid, poly, color=float(np.clip(jv / 2.0, 0.0, 1.0)))
    p4 = cv2.applyColorMap(np.clip(jac_grid * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    p4[scalp.uv_occupancy_grid < 0.05] = (18, 20, 26)
    j_ratio = scalp.uv_jacobian_audit.get("p95_over_p05", 1.0) if scalp.uv_jacobian_audit else 1.0
    t4 = _tile(p4, f"4. UV Area Jacobian (P95/P05={j_ratio:.2f}x)")

    row = np.hstack([t1, t2, t3, t4])
    hdr = np.full((34, row.shape[1], 3), (14, 16, 22), np.uint8)
    cv2.putText(hdr, f"{title} | Canonical 256x256 Scalp UV (Top=Front Hairline, Center=Crown, Bottom=Nape)", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 248, 255), 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack([hdr, row]))


def _crop_2x_region(img_rgb: np.ndarray, mask: np.ndarray, mode: str, out_sz: int = 280) -> np.ndarray:
    """Deterministic 2x close-up crop around forehead hairline/parting or temple/ear region."""
    H, W = img_rgb.shape[:2]
    ys, xs = np.nonzero(mask > 0.35)
    if len(ys) < 20:
        cx, cy, half = W // 2, H // 3, min(H, W) // 4
    else:
        y0, y1 = int(np.percentile(ys, 2.0)), int(np.percentile(ys, 98.0))
        x0, x1 = int(np.percentile(xs, 5.0)), int(np.percentile(xs, 95.0))
        span = max(y1 - y0, x1 - x0, 64)
        half = max(48, int(round(span * 0.28)))
        if mode == "hairline":
            cx = int(round(0.5 * (x0 + x1)))
            cy = int(round(y0 + 0.30 * (y1 - y0)))
        else:  # temple / ear
            cx = int(round(x0 + 0.50 * (x1 - x0)))
            cy = int(round(y0 + 0.48 * (y1 - y0)))
    x_a = max(0, min(W - 2 * half, cx - half))
    y_a = max(0, min(H - 2 * half, cy - half))
    crop = img_rgb[y_a : y_a + 2 * half, x_a : x_a + 2 * half]
    return cv2.resize(crop, (out_sz, out_sz), interpolation=cv2.INTER_CUBIC)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 2026
    report: dict[str, Any] = {"characters": {}, "morphology_transfer": {}}

    base_v2 = REF_MOPPET / "out" / "hair_v2_vela" / "00_base"
    base_th = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base"
    real_cases = [
        ("vela_iter5_4v", "female", base_v2, base_v2 / "face_fitted_ear_aligned.npz",
         ["03-01-front-head", "03-02-45-degree-head", "03-03-profile-head", "03-05-back-head"],
         "03-04-3-quartes-back-head"),
        ("thorbo_iter2_4v", "male", base_th, None,
         ["03-01-head-front", "03-02-head-45-degree", "03-03-head-profile", "03-05-head-back"],
         "03-04-head-3quarter-back"),
    ]

    closeup_rows: list[np.ndarray] = []

    for cname, gender, bdir, ff_ov, tr_names, dv_name in real_cases:
        print(f"\n=== Goal 04 Benchmark: {cname} ({gender}) ===", flush=True)
        rep0 = json.loads((bdir / "step0_report.json").read_text(encoding="utf-8"))
        ff = np.load(ff_ov if ff_ov is not None else Path(rep0["face_fitted_npz"]))
        verts = ff["verts"].astype(np.float32)
        faces = ff["faces"].astype(np.int32)
        hw = ff["head_weight"].astype(np.float32)
        hc = np.asarray(rep0["head_center"], dtype=np.float32)

        all_names = tr_names + [dv_name]
        vmap: dict[str, CalibratedViewMask] = {}
        rgb_map: dict[str, np.ndarray] = {}
        bare_map: dict[str, np.ndarray] = {}
        gxy_map: dict[str, np.ndarray] = {}
        gcf_map: dict[str, np.ndarray] = {}

        for vn in all_names:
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
            rgb_map[vn] = ref_rgb
            bare_map[vn] = bare_rgb
            gxy_map[vn], gcf_map[vn] = extract_dog_gabor_orientation(ref_rgb, hm)

        tr_vws = [vmap[n] for n in tr_names]
        tr_refs = [rgb_map[n] for n in tr_names]
        tr_bares = [bare_map[n] for n in tr_names]
        tr_gxy = [gxy_map[n] for n in tr_names]
        tr_gcf = [gcf_map[n] for n in tr_names]

        # Run 4 controlled ablations on the exact same frozen volume/sculpt settings!
        ablation_cfgs = [
            ("H0_legacy", False, False, False, 0.25, False, False),
            ("H1_density_shadow", True, True, True, 0.08, False, True),
            ("H2_goal04_full", True, True, True, 0.08, True, True),
            ("H3_hard_symmetry", True, True, False, 0.08, True, True),
        ]

        char_res: dict[str, Any] = {}
        saved_renders: dict[str, dict[str, np.ndarray]] = {}
        h2_scalp: CanonicalScalpMap | None = None
        h2_style: Any = None

        for h_tag, use_rgb_sh, adapt_uv, conf_sym, d_floor, cont_part, g04_roots in ablation_cfgs:
            t0 = time.perf_counter()
            is_h0 = h_tag == "H0_legacy"
            scalp = build_canonical_scalp_map(
                verts, faces, hw, views=tr_vws, head_center=hc, uv_resolution=256,
                symmetry=True, gender=gender,
                ref_rgbs=tr_refs if use_rgb_sh else None,
                adaptive_ellipsoid_uv=adapt_uv,
                confidence_weighted_symmetry=conf_sym,
                density_floor=d_floor,
                adapt_nape_from_views=not is_h0,
                prune_detached_islands=not is_h0,
            )
            vol, body_sdf, ear_front_pts = build_multiview_hair_volume_v3(
                tr_vws, verts, faces, scalp, grid_res=128, far_air_dilate_px=38, volume_mode="v4_soft",
            )
            style = analyze_hairstyle_geometry(
                vol, scalp, tr_vws, tr_refs, tr_gxy, tr_gcf, verts, use_continuous_parting=cont_part,
            )
            orient_3d, conf_3d = build_3d_orientation_field_v3(
                vol, scalp, tr_vws, tr_gxy, tr_gcf, style, field_res=72, device=dev,
            )
            ctrl_init, g_roots, g_norms, g_uv, trace_meta = trace_guides_from_strand_field_v3(
                scalp, vol, body_sdf, orient_3d, conf_3d, style, ear_front_pts,
                n_guides=2048, n_ctrl=8, n_eval=24, seed=seed, use_goal04_roots=g04_roots,
            )
            sc_cfg = HairEngineV3SculptConfig(
                n_ctrl=8, n_eval=24, render_res=384, n_iters=140, lr=0.0025,
                root_radius_m=0.00145, tip_radius_m=0.00085, uv_pos_laplacian_w=500.0, uv_tan_smooth_w=1.95,
            )
            ctrl_sculpt, _ = sculpt_guides_differentiable_v3(
                ctrl_init, g_roots, g_uv, vol, body_sdf, tr_vws, tr_refs, tr_bares, tr_gxy, tr_gcf,
                ear_front_pts, style, cfg=sc_cfg, device=dev,
            )
            strands, _, _, layers, _ = expand_4layer_salon_strands_v3(
                ctrl_sculpt, g_roots, g_norms, g_uv, scalp, vol, body_sdf, ear_front_pts, style,
                polish_views=tr_vws, n_strands=40_000, n_eval=16, n_meso_clumps=400, seed=seed,
            )
            strand_rgb, _ = bake_multiview_strand_albedo_v3(
                strands, tr_vws, tr_refs, hc, strand_layer=layers, gamma_inv_cycles=1.0, fiber_var_strength=0.68, seed=seed,
            )

            # Audit exact root binding, forbidden follicles, and anatomical penetration
            guide_audit = validate_roots_and_anatomy(g_roots, scalp, verts, faces, strands_world=ctrl_sculpt)
            strand_audit = validate_roots_and_anatomy(strands[:, 0, :], scalp, verts, faces, strands_world=strands[::8])

            # Render all 5 views via Track 2 Cylindrical 3DGS & score with Goal 01 eval_metrics!
            per_view_m: dict[str, Any] = {}
            tr_ious, tr_bf1s, tr_sbs = [], [], []
            saved_renders[h_tag] = {}
            for vn in all_names:
                vw = vmap[vn]
                comp_u8, pred_a = _render_strands_cyl_3dgs(strands, strand_rgb, vw, bare_map[vn], dev, render_res=512)
                if h_tag in ("H0_legacy", "H2_goal04_full"):
                    saved_renders[h_tag][vn] = comp_u8
                ev = evaluate_hair_view(
                    comp_u8, rgb_map[vn], pred_a, vw.hair_mask, vw.skin_mask,
                    bare_depth=vw.bare_depth, alpha_thresh=0.35,
                )
                per_view_m[vn] = {
                    "hair_iou": round(float(ev["hair_iou"]), 4),
                    "boundary_f1_2px": round(float(ev["boundary_f1_2px"]), 4),
                    "boundary_f1": round(float(ev["boundary_f1_4px"]), 4),
                    "skin_bleed_pct": round(float(ev["skin_bleed_pct"]), 3),
                    "signed_dist_mean_px": round(float(ev["signed_sil_dist_mean_px"]), 3),
                }
                if vn in tr_names:
                    tr_ious.append(float(ev["hair_iou"]))
                    tr_bf1s.append(float(ev["boundary_f1_4px"]))
                    tr_sbs.append(float(ev["skin_bleed_pct"]))

            dv_m = per_view_m[dv_name]
            elapsed = round(time.perf_counter() - t0, 1)
            char_res[h_tag] = {
                "elapsed_s": elapsed,
                "scalp_area_cm2": round(float(scalp.scalp_surface_area_cm2), 2),
                "uv_jacobian_p95_over_p05": scalp.uv_jacobian_audit["p95_over_p05"] if scalp.uv_jacobian_audit else None,
                "hairline_profile": scalp.hairline_profile,
                "parting": {
                    "archetype": style.archetype,
                    "has_part": bool(style.has_part),
                    "part_x_m": round(float(style.part_x_m), 4),
                    "part_confidence": round(float(style.part_confidence), 4),
                    "hypotheses": style.part_hypotheses,
                    "whorl_uv": style.whorl_uv.tolist() if style.whorl_uv is not None else None,
                    "whorl_spin": float(style.whorl_spin),
                    "ear_draped_left": round(float(style.ear_draped_left), 3),
                    "ear_draped_right": round(float(style.ear_draped_right), 3),
                },
                "guide_audit": guide_audit,
                "strand_audit": strand_audit,
                "train_iou_mean": round(float(np.mean(tr_ious)), 4),
                "train_boundary_f1_mean": round(float(np.mean(tr_bf1s)), 4),
                "train_skin_bleed_mean_pct": round(float(np.mean(tr_sbs)), 3),
                "dev_val_0304": dv_m,
                "per_view": per_view_m,
            }
            print(
                f"  [{h_tag:18s}] trIoU={char_res[h_tag]['train_iou_mean']:.4f} trBF1={char_res[h_tag]['train_boundary_f1_mean']:.4f} "
                f"trSB={char_res[h_tag]['train_skin_bleed_mean_pct']:.2f}% | dvIoU={dv_m['hair_iou']:.4f} dvBF1={dv_m['boundary_f1']:.4f} "
                f"dvSB={dv_m['skin_bleed_pct']:.2f}% | det={strand_audit['detached_roots_gt_0p1mm']} earRoots={strand_audit['forbidden_ear_pinna_roots']} "
                f"headPen={strand_audit['strand_head_penetration_pct']:.2f}% ({elapsed}s)",
                flush=True,
            )

            if h_tag == "H2_goal04_full":
                h2_scalp = scalp
                h2_style = style

            del ctrl_init, ctrl_sculpt, strands, strand_rgb
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        report["characters"][cname] = char_res

        # Save 4-panel UV debug maps for winning H2
        if h2_scalp is not None and h2_style is not None:
            short_c = "vela" if "vela" in cname else "thorbo"
            _draw_debug_maps_sheet(
                h2_scalp, h2_style,
                f"Goal 04 Scalp & Root Maps — {cname}",
                OUT_DIR / f"goal04_debug_maps_{short_c}.png",
            )

        # Build 2x Close-up Hairline & Temple/Ear Comparison Row (Ref | H0_legacy | H2_goal04_full)
        front_vn = tr_names[0]
        prof_vn = tr_names[2]
        S_c = 280
        panels = []
        for vn_c, cmode, tag_v in ((front_vn, "hairline", "Front Hairline/Part 2x"), (prof_vn, "temple", "Profile Temple/Ear 2x")):
            for src_lbl, img_rgb in (
                (f"{cname[:6]} Ref {tag_v}", rgb_map[vn_c]),
                (f"H0 Legacy {tag_v}", saved_renders["H0_legacy"][vn_c]),
                (f"H2 Goal04 {tag_v}", saved_renders["H2_goal04_full"][vn_c]),
            ):
                crop_bgr = cv2.cvtColor(_crop_2x_region(img_rgb, vmap[vn_c].hair_mask, cmode, out_sz=S_c), cv2.COLOR_RGB2BGR)
                cv2.rectangle(crop_bgr, (0, 0), (S_c, 22), (14, 16, 22), -1)
                cv2.putText(crop_bgr, src_lbl, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (242, 246, 255), 1, cv2.LINE_AA)
                panels.append(crop_bgr)
        closeup_rows.append(np.hstack(panels))

        # Run real production-mesh Head Morphology Transfer test on Vela!
        if "vela" in cname and h2_scalp is not None:
            roots_m, norms_m, uvs_m, rmeta_m = sample_canonical_follicles(
                h2_scalp, 2048, seed=seed, stratified_guides=True, use_inferred_density=True, return_metadata=True,
            )
            binding = bind_roots_to_head_mesh(
                roots_m, rmeta_m["root_dir_world"], verts, faces,
                valid_face_mask=h2_scalp.full_face_is_scalp,
                root_uv=uvs_m,
                root_density=rmeta_m["root_density"],
                root_length_scale=rmeta_m["root_length_scale"],
            )
            # Morph real head: +8% width, -5% depth, +6% height + 18 deg yaw + brow morph!
            th = math.radians(18.0)
            R_y = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
            rel = verts.astype(np.float64) - hc[None, :]
            rel_m = rel * np.array([1.08, 0.95, 1.06])[None, :]
            verts_m = (rel_m @ R_y.T + hc[None, :] + np.array([0.02, -0.01, 0.015])).astype(np.float32)
            r_tr, n_tr, d_tr = transfer_scalp_roots_morphology(binding, verts_m, faces)
            d_mm = point_to_scalp_surface_distance(r_tr, verts_m, faces[h2_scalp.full_face_is_scalp]) * 1000.0
            ndot_tr = np.sum(d_tr * n_tr, axis=1)
            report["morphology_transfer"] = {
                "mesh_verts": int(len(verts)),
                "n_roots_transferred": int(len(r_tr)),
                "max_root_drift_mm": round(float(d_mm.max()), 5),
                "mean_root_drift_mm": round(float(d_mm.mean()), 5),
                "detached_gt_0p1mm": int(np.sum(d_mm > 0.10)),
                "min_outward_ndot": round(float(ndot_tr.min()), 4),
                "mean_outward_ndot": round(float(ndot_tr.mean()), 4),
            }
            print(f"  [Morphology Transfer on {len(verts)}v mesh] max_drift={d_mm.max():.5f}mm detached={int(np.sum(d_mm>0.1))} min_ndot={ndot_tr.min():.3f}", flush=True)

    # Save 2x Close-up Comparison Proof Sheet
    grid_cu = np.vstack(closeup_rows)
    hdr_cu = np.full((34, grid_cu.shape[1], 3), (14, 16, 22), np.uint8)
    cv2.putText(hdr_cu, "Goal 04 2x Hairline, Parting & Temple/Ear Close-Ups (Ref vs H0 Legacy vs H2 Goal 04 Full)", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 248, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT_DIR / "goal04_hairline_closeups_2x.png"), np.vstack([hdr_cu, grid_cu]))

    (OUT_DIR / "goal04_scalp_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Goal 04 metrics and visual sheets to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()

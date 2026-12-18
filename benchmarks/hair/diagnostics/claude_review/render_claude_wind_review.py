"""Review & Wind Render Pipeline for claude-moppet grooms (Vela Marr & Rex Thorbo).

Strictly READ-ONLY against C:\\Users\\Public\\Documents\\Github\\model-workflow\\claude-moppet.
Writes all outputs inside agy-crybaby\\benchmarks\\hair\\diagnostics\\claude_review\\.

Two-stage execution for strict RTX 4090 GPU hygiene:
  Stage 1 (`--stage sim_3dgs`):
    - Loads Claude's actual fitted Vela Marr (`vela_iter5`) & Rex Thorbo (`thorbo_iter2`)
      grooms from `claude-moppet/benchmarks/hair/runs/baseline-00-r1/`.
    - Runs `claude-moppet`'s ADMM Cosserat Rod wind simulation (`admm_cosserat_rod.py`)
      with Rest (0 m/s) -> Moderate Side Wind (4.5 m/s) -> Strong Turbulent Gust (8.5 m/s)
      -> Swirl & Settle.
    - Propagates guide deformation to all 125,000 child strands via `claude-moppet`'s
      `expand_cbhair_guides_to_strands_torch` (exact 0.000 mm root pinning + Bishop frames).
    - Computes quantitative physics & geometry metrics (static sag, stretch error, LSI,
      tip sway, root drift, head-mesh penetration %).
    - Saves wind-deformed 125K `.npz` strand snapshots for Cycles OptiX.
    - Renders Track 3 Bishop-Coupled 3DGS (`768x768`, 4 views x 3 wind states) and
      24-frame animated wind GIFs (`claude_vela_wind_anim.gif`, `claude_thorbo_wind_anim.gif`).
    - Exits cleanly so 100% of PyTorch CUDA VRAM is freed before Blender Cycles starts.

  Stage 2 (`--stage cycles_sheets`):
    - Invokes Blender 5.3 Cycles OptiX via `claude-moppet/blender/render_studio_hair_cycles.py`
      using each run's exact studio lighting, head blend, and hair material settings:
        * 768x768 (64 spp) across 4 views x 3 wind states (Rest, 4.5 m/s, 8.5 m/s)
        * 1024x1024 (64 spp) hero wind gust beauty render (45-deg view @ 8.5 m/s)
    - Composes annotated high-res comparison contact sheets:
        * `claude_vela_wind_sheet.png` + `claude_vela_wind_gust_cycles.png`
        * `claude_thorbo_wind_sheet.png` + `claude_thorbo_wind_gust_cycles.png`
    - Saves `claude_wind_metrics.json`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

CLAUDE_ROOT = Path(r"C:\Users\Public\Documents\Github\model-workflow\claude-moppet")
REVIEW_DIR = Path(r"C:\Users\Public\Documents\Github\model-workflow\agy-crybaby\benchmarks\hair\diagnostics\claude_review")
TMP_DIR = REVIEW_DIR / "_tmp"

CHARACTERS: dict[str, dict[str, Any]] = {
    "vela": {
        "display_name": "Vela Marr (claude-moppet baseline-00-r1 / vela_iter5)",
        "short_name": "Vela Marr",
        "run_key": "vela_iter5",
        "archetype": "draped",
        "case_json": CLAUDE_ROOT / "benchmarks/hair/manifests/cases/vela_4v.json",
        "run_out_dir": CLAUDE_ROOT / "benchmarks/hair/runs/baseline-00-r1/vela_iter5/output",
        "track1_npz": CLAUDE_ROOT / "benchmarks/hair/runs/baseline-00-r1/vela_iter5/output/02_track1_cycles/vela_iter5_track1_125k.npz",
        "track2_npz": CLAUDE_ROOT / "benchmarks/hair/runs/baseline-00-r1/vela_iter5/output/03_track2_gaussianhair/vela_iter5_track2_state.npz",
        "cycles_in_json": CLAUDE_ROOT / "benchmarks/hair/runs/baseline-00-r1/vela_iter5/output/02_track1_cycles/_track1_cycles_in.json",
        "views": [
            ("03-01-front-head", "Front [fit]"),
            ("03-02-45-degree-head", "45 deg [fit]"),
            ("03-03-profile-head", "Profile [fit]"),
            ("03-04-3-quartes-back-head", "Rear 3/4 [dev-val]"),
        ],
        "hero_view": "03-02-45-degree-head",
        "anim_views": ["03-01-front-head", "03-02-45-degree-head"],
    },
    "thorbo": {
        "display_name": "Rex Thorbo (claude-moppet baseline-00-r1 / thorbo_iter2)",
        "short_name": "Rex Thorbo",
        "run_key": "thorbo_iter2",
        "archetype": "spiky_short",
        "case_json": CLAUDE_ROOT / "benchmarks/hair/manifests/cases/rex_4v.json",
        "run_out_dir": CLAUDE_ROOT / "benchmarks/hair/runs/baseline-00-r1/thorbo_iter2/output",
        "track1_npz": CLAUDE_ROOT / "benchmarks/hair/runs/baseline-00-r1/thorbo_iter2/output/02_track1_cycles/thorbo_iter2_track1_125k.npz",
        "track2_npz": CLAUDE_ROOT / "benchmarks/hair/runs/baseline-00-r1/thorbo_iter2/output/03_track2_gaussianhair/thorbo_iter2_track2_state.npz",
        "cycles_in_json": CLAUDE_ROOT / "benchmarks/hair/runs/baseline-00-r1/thorbo_iter2/output/02_track1_cycles/_track1_cycles_in.json",
        "views": [
            ("03-01-head-front", "Front [fit]"),
            ("03-02-head-45-degree", "45 deg [fit]"),
            ("03-03-head-profile", "Profile [fit]"),
            ("03-04-head-3quarter-back", "Rear 3/4 [dev-val]"),
        ],
        "hero_view": "03-02-head-45-degree",
        "anim_views": ["03-01-head-front", "03-02-head-45-degree"],
    },
}

WIND_STATES = [
    ("rest", "Rest (0.0 m/s)", 0),
    ("gust1", "Moderate Side Wind (4.5 m/s)", 32),
    ("gust2", "Strong Turbulent Gust (8.5 m/s)", 58),
]


def _reparam_uniform_guides(g_pts: np.ndarray) -> np.ndarray:
    """Exact arc-length reparameterization from claude-moppet legacy driver."""
    N, K, _ = g_pts.shape
    out = np.empty_like(g_pts, dtype=np.float32)
    u_dst = np.linspace(0.0, 1.0, K)
    for i in range(N):
        p = g_pts[i].astype(np.float64)
        segs = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(segs)])
        tot = float(s[-1])
        if tot < 0.008:
            d = p[-1] - p[0]
            dn = float(np.linalg.norm(d))
            d = (d / dn) if dn > 1e-5 else np.array([0.0, 0.0, -1.0])
            out[i] = (p[0:1] + u_dst[:, None] * 0.012 * d[None, :]).astype(np.float32)
        else:
            sn = s / tot
            for c in range(3):
                out[i, :, c] = np.interp(u_dst, sn, p[:, c])
    out[:, 0, :] = g_pts[:, 0, :]
    return out


def _build_head_neck_capsules(hc: np.ndarray):
    from moppet.rig.collision_shapes import CapsuleCollider

    c = np.asarray(hc, dtype=np.float32)
    return [
        CapsuleCollider(bone_name="head", p0=c + np.array([0.0, -0.005, -0.035], np.float32), p1=c + np.array([0.0, 0.005, 0.048], np.float32), radius_m=0.076),
        CapsuleCollider(bone_name="neck", p0=c + np.array([0.0, 0.005, -0.155], np.float32), p1=c + np.array([0.0, -0.002, -0.055], np.float32), radius_m=0.052),
        CapsuleCollider(bone_name="chest", p0=c + np.array([-0.14, 0.01, -0.21], np.float32), p1=c + np.array([0.14, 0.01, -0.21], np.float32), radius_m=0.072),
    ]


def _smoothstep(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def build_staged_wind_clip(n_frames: int = 96, fps: float = 60.0):
    """Build deterministic stationary-head wind clip:
      0..8:   Rest (0.0 m/s)
      8..34:  Moderate Side Wind (ramp to 4.5 m/s, steady plateau around frame 32)
      34..62: Strong Turbulent Gust (surge to 8.5 m/s, peak around frame 58)
      62..96: Swirl & Settle (8.5 -> 1.2 m/s while azimuth rotates gently)
    Returns (rest_clip, wind_clip, wind_speed_per_frame, phase_labels).
    """
    from moppet.hair.physics_teacher import MotionClip

    T = int(n_frames)
    eye3 = np.broadcast_to(np.eye(3, dtype=np.float32), (T, 3, 3)).copy()
    zeros = np.zeros((T, 3), dtype=np.float32)
    grav = np.tile(np.array([[0.0, 0.0, -9.81]], dtype=np.float32), (T, 1))

    fi = np.arange(T, dtype=np.float64)
    speed = np.zeros(T, dtype=np.float64)
    # Ramp 0 -> 4.5 over frames 8..22, plateau 4.5 over 22..34
    r1 = _smoothstep((fi - 8.0) / 14.0)
    # Surge 4.5 -> 8.5 over frames 35..50, plateau 8.5 over 50..62
    r2 = _smoothstep((fi - 35.0) / 15.0)
    # Subside 8.5 -> 1.0 over frames 62..92
    r3 = _smoothstep((fi - 62.0) / 30.0)

    speed = 4.5 * r1 + 4.0 * r2 - 7.5 * r3
    speed = np.clip(speed, 0.0, 8.5)
    speed[:8] = 0.0

    # Wind direction: blowing from character's right (-X) toward character's left (+X), slightly rear (+Y) & upward (+Z)
    # Gently swirls azimuth during strong gust and settle so both front/45/profile/rear-3/4 show clear flow
    az_deg = 16.0 + 14.0 * r2 + 28.0 * r3  # degrees from +X toward +Y
    el_deg = 10.0 + 6.0 * r2 - 8.0 * r3
    az = np.radians(az_deg)
    el = np.radians(el_deg)
    wx = speed * np.cos(el) * np.cos(az)
    wy = speed * np.cos(el) * np.sin(az)
    wz = speed * np.sin(el)
    wind_local = np.stack([wx, wy, wz], axis=-1).astype(np.float32)

    phases = []
    for i in range(T):
        if i < 8:
            phases.append("Rest")
        elif i < 35:
            phases.append("Moderate Side Wind")
        elif i < 63:
            phases.append("Strong Turbulent Gust")
        else:
            phases.append("Swirl & Settle")

    rest_clip = MotionClip(
        name="static_rest",
        head_rot_world=eye3,
        head_pos_world=zeros.copy(),
        head_acc_local=zeros.copy(),
        head_ang_vel=zeros.copy(),
        head_ang_acc=zeros.copy(),
        gravity_local=grav.copy(),
        wind_local=zeros.copy(),
    )
    wind_clip = MotionClip(
        name="staged_turbulent_wind",
        head_rot_world=eye3.copy(),
        head_pos_world=zeros.copy(),
        head_acc_local=zeros.copy(),
        head_ang_vel=zeros.copy(),
        head_ang_acc=zeros.copy(),
        gravity_local=grav.copy(),
        wind_local=wind_local,
    )
    return rest_clip, wind_clip, speed, phases


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    return (vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)).astype(np.float64)


def measure_head_penetration(strands: np.ndarray, head_verts: np.ndarray, head_normals: np.ndarray, tree: cKDTree) -> dict[str, float]:
    # Check non-root knots (k >= 1); subsample 25,000 strands uniformly for fast accurate estimate (<0.5s)
    step = max(1, len(strands) // 25_000)
    pts = strands[::step, 1:, :].reshape(-1, 3).astype(np.float64)
    d, nn = tree.query(pts, k=1)
    signed_mm = np.sum((pts - head_verts[nn]) * head_normals[nn], axis=1) * 1000.0
    pen_1mm = (d < 0.030) & (signed_mm < -1.0)
    pen_2mm = (d < 0.030) & (signed_mm < -2.0)
    worst_mm = float(signed_mm[d < 0.030].min()) if np.any(d < 0.030) else 0.0
    return {
        "pen_gt_1mm_pct": round(float(pen_1mm.mean() * 100.0), 3),
        "pen_gt_2mm_pct": round(float(pen_2mm.mean() * 100.0), 3),
        "deepest_pen_mm": round(worst_mm, 2),
    }


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\calibri.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _load_font_bold(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\calibrib.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return _load_font(size)


def run_stage_sim_3dgs() -> None:
    import torch

    from moppet.hair.admm_cosserat_rod import (
        calibrate_cosserat_config_for_hairstyle,
        measure_motion_realism_metrics,
        simulate_admm_cosserat_guides_torch,
    )
    from moppet.hair.bspline_backbone import build_clamped_cubic_bspline_matrix, evaluate_bspline_strands
    from moppet.hair.gaussian_hair import (
        GaussianHairLightRig,
        compute_gaussian_hair_scattering,
        rasterize_cylindrical_hair,
    )
    from moppet.hair.hybrid_coupling import (
        AmortizedHairTransmittanceCache,
        build_transverse_neighbor_rest_graph,
        compute_transverse_lock_strain_torch,
        expand_cbhair_guides_to_strands_torch,
        project_bishop_coupled_gaussians,
        strands_to_bishop_coupled_gaussians,
    )

    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    legacy_params = json.loads((CLAUDE_ROOT / "benchmarks/hair/manifests/legacy_render_params.json").read_text(encoding="utf-8"))["runs"]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[stage1 sim_3dgs] device={dev} | PYTHONPATH={sys.path[0]}", flush=True)

    rest_clip, wind_clip, wind_speeds, phases = build_staged_wind_clip(n_frames=96, fps=60.0)
    all_metrics: dict[str, Any] = {}

    for ck, spec in CHARACTERS.items():
        t0 = time.perf_counter()
        print(f"\n================ {spec['display_name']} ================", flush=True)
        case = json.loads(spec["case_json"].read_text(encoding="utf-8"))
        hc = np.asarray(case["head_center"], dtype=np.float32)
        hc_t = torch.as_tensor(hc, device=dev, dtype=torch.float32)
        lp = legacy_params[spec["run_key"]]
        bp = lp["bishop"]

        # Load exact float32 strands from Track 1 + refined guides & Track 2/3 fitted appearance
        with np.load(spec["track1_npz"], allow_pickle=False) as z1:
            strands_rest = z1["strands"].astype(np.float32)          # (125000, 16, 3)
            strand_rgb_lin = z1["strand_rgb_lin"].astype(np.float16)  # (125000, 16, 3)
            c_idx_np = z1["child_guide_idx"].astype(np.int32)
            c_w_np = z1["child_guide_w"].astype(np.float32)
            strand_layer = z1["strand_layer"].astype(np.uint8)
        with np.load(spec["track2_npz"], allow_pickle=False) as z2:
            g_ctrl_ref = z2["guide_ctrl_refined"].astype(np.float32)  # (2048, 8, 3)
            g_roots = z2["guide_roots"].astype(np.float32)
            albedo_lin = z2["albedo_lin"].astype(np.float32)          # (125000, 15, 3)
            opac_np = z2["opac"].astype(np.float32)                   # (125000, 15)
            rad_mult_np = z2["rad_mult"].astype(np.float32)           # (125000, 15)
            rough_np = z2["roughness"].astype(np.float32)             # (125000, 15)

        n_strands, n_pts, _ = strands_rest.shape
        n_seg = n_pts - 1
        print(f"  Loaded {n_strands:,} strands x {n_pts} pts, {len(g_ctrl_ref):,} guides", flush=True)

        # Load head mesh for penetration check
        head_npz = np.load(CLAUDE_ROOT / case["head_mesh"], allow_pickle=False)
        head_verts = head_npz["verts"].astype(np.float64)
        head_faces = head_npz["faces"].astype(np.int32)
        head_norms = compute_vertex_normals(head_verts, head_faces)
        head_tree = cKDTree(head_verts)

        # Evaluate refined guides at 16 knots & uniform arc-length reparameterize
        M_g16 = build_clamped_cubic_bspline_matrix(g_ctrl_ref.shape[1], n_pts, device=dev)
        g_rest_16_raw = evaluate_bspline_strands(torch.as_tensor(g_ctrl_ref, device=dev), M_g16).cpu().numpy()
        g_rest_16_np = _reparam_uniform_guides(g_rest_16_raw)
        g_rest_loc = (g_rest_16_np - hc[None, None, :]).astype(np.float32)

        # Infer parting side from root X (symmetric around head_center X)
        g_side = np.where(g_roots[:, 0] >= float(hc[0]), 1, -1).astype(np.int32)
        caps = _build_head_neck_capsules(hc)
        c_cfg = calibrate_cosserat_config_for_hairstyle(g_rest_loc, archetype=spec["archetype"])
        print(
            f"  ADMM config ({spec['archetype']}): k_bt={c_cfg.k_bend_twist}, drag={c_cfg.drag_coeff}, "
            f"turb={c_cfg.turbulence_strength}, het={c_cfg.heterogeneity}, shield={c_cfg.wind_shielding}",
            flush=True,
        )

        # Simulate Rest + Staged Wind clips on GPU
        pos_h, _, sf_state = simulate_admm_cosserat_guides_torch(
            g_rest_loc,
            [rest_clip, wind_clip],
            head_center=hc,
            guide_side=g_side,
            capsules=caps,
            cfg=c_cfg,
            device=dev,
        )
        rest_traj = pos_h[0].cpu().numpy()  # (T, G, 16, 3)
        wind_traj = pos_h[1].cpu().numpy()  # (T, G, 16, 3)
        phys_m = measure_motion_realism_metrics(g_rest_loc, rest_traj, wind_traj)

        # Per-state tip sway
        state_sway: dict[str, dict[str, float]] = {}
        for sk, slabel, fi in WIND_STATES:
            td = np.linalg.norm(wind_traj[fi, :, -1, :] - g_rest_loc[:, -1, :], axis=-1) * 1000.0
            state_sway[sk] = {
                "frame": fi,
                "wind_m_s": round(float(wind_speeds[fi]), 2),
                "mean_tip_sway_mm": round(float(td.mean()), 2),
                "p95_tip_sway_mm": round(float(np.percentile(td, 95)), 2),
                "max_tip_sway_mm": round(float(td.max()), 2),
            }
        print(f"  ADMM realism metrics: {phys_m}", flush=True)
        print(f"  Per-state tip sway: {state_sway}", flush=True)

        # Build exact child rest offsets on GPU for ALL 125K strands
        g_rest_16_t = torch.as_tensor(g_rest_16_np, device=dev, dtype=torch.float32)
        st_rest_t = torch.as_tensor(strands_rest, device=dev, dtype=torch.float32)
        c_idx_t = torch.as_tensor(c_idx_np, device=dev, dtype=torch.long)
        c_w_t = torch.as_tensor(c_w_np, device=dev, dtype=torch.float32)
        g_interp_all = (
            c_w_t[:, 0:1, None] * g_rest_16_t[c_idx_t[:, 0]]
            + c_w_t[:, 1:2, None] * g_rest_16_t[c_idx_t[:, 1]]
            + c_w_t[:, 2:3, None] * g_rest_16_t[c_idx_t[:, 2]]
        )
        child_off_all = st_rest_t - g_interp_all

        # Save wind-deformed 125K `.npz` for Cycles OptiX + measure child root drift & penetration
        wind_npz_dir = TMP_DIR / "wind_npz" / ck
        wind_npz_dir.mkdir(parents=True, exist_ok=True)
        state_geom_metrics: dict[str, Any] = {}
        with torch.no_grad():
            for sk, slabel, fi in WIND_STATES:
                if fi == 0:
                    st_w_np = strands_rest
                else:
                    g_w = pos_h[1, fi] + hc_t.view(1, 1, 3)
                    st_w, _ = expand_cbhair_guides_to_strands_torch(g_w, g_rest_16_t, c_idx_t, c_w_t, child_off_all)
                    st_w_np = st_w.cpu().numpy().astype(np.float32)
                    del st_w
                child_root_drift_mm = float(np.linalg.norm(st_w_np[:, 0, :] - strands_rest[:, 0, :], axis=-1).max() * 1000.0)
                pen_m = measure_head_penetration(st_w_np, head_verts, head_norms, head_tree)
                state_geom_metrics[sk] = {
                    **state_sway[sk],
                    "child_root_drift_max_mm": round(child_root_drift_mm, 5),
                    **pen_m,
                }
                np.savez(
                    wind_npz_dir / f"{ck}_{sk}_125k.npz",
                    strands=st_w_np,
                    strand_rgb_lin=strand_rgb_lin,
                    child_guide_idx=c_idx_np,
                    child_guide_w=c_w_np,
                    strand_layer=strand_layer,
                )
                print(f"  Saved {ck}_{sk}_125k.npz | root_drift={child_root_drift_mm:.5f}mm | pen={pen_m}", flush=True)

        # Render Track 3 Bishop-Coupled 3DGS (64K strands, exact legacy_render_params.json settings!)
        n_t3 = int(bp["n_strands"])
        sel_t3 = np.linspace(0, n_strands - 1, n_t3, dtype=np.int64)
        c_idx_t3 = c_idx_t[sel_t3]
        c_w_t3 = c_w_t[sel_t3]
        child_off_t3 = child_off_all[sel_t3]
        al_t3 = torch.as_tensor(albedo_lin[sel_t3].reshape(-1, 3), device=dev, dtype=torch.float32)
        rg_t3 = torch.as_tensor(rough_np[sel_t3].reshape(-1), device=dev, dtype=torch.float32)
        op_t3 = torch.as_tensor(opac_np[sel_t3], device=dev, dtype=torch.float32)
        rm_t3 = torch.as_tensor(rad_mult_np[sel_t3], device=dev, dtype=torch.float32)

        nbr_i_np, rest_nd_np = build_transverse_neighbor_rest_graph(g_rest_16_np, k_nbr=4)
        nbr_i_t = torch.as_tensor(nbr_i_np, device=dev, dtype=torch.long)
        rest_nd_t = torch.as_tensor(rest_nd_np, device=dev, dtype=torch.float32)
        light_rig = GaussianHairLightRig()

        # Preload view cameras, bare renders, bare depth for 4 evaluation views
        v_gpu: dict[str, dict[str, Any]] = {}
        for vn, _ in spec["views"]:
            vd = case["views"][vn]
            w, h = int(vd["width"]), int(vd["height"])
            bare = cv2.cvtColor(
                cv2.resize(cv2.imread(str(CLAUDE_ROOT / vd["bare_image"]), cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            bd = np.load(CLAUDE_ROOT / vd["bare_depth"]).astype(np.float32)
            if bd.shape[:2] != (h, w):
                bd = cv2.resize(bd, (w, h), interpolation=cv2.INTER_NEAREST)
            K = np.asarray(vd["K"], dtype=np.float64)
            R = np.asarray(vd["R"], dtype=np.float64)
            t = np.asarray(vd["t"], dtype=np.float64)
            cam_pos = -R.T @ t
            v_gpu[vn] = {
                "W": w, "H": h,
                "K": torch.as_tensor(K, device=dev, dtype=torch.float32),
                "R": torch.as_tensor(R, device=dev, dtype=torch.float32),
                "t": torch.as_tensor(t, device=dev, dtype=torch.float32),
                "cam_pos": torch.as_tensor(cam_pos, device=dev, dtype=torch.float32),
                "bare": torch.as_tensor(bare.astype(np.float32) / 255.0, device=dev, dtype=torch.float32),
                "bd": torch.as_tensor(bd, device=dev, dtype=torch.float32),
            }

        t3_out_dir = TMP_DIR / "track3_3dgs" / ck
        t3_out_dir.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for sk, _, fi in WIND_STATES:
                g_w = g_rest_16_t if fi == 0 else (pos_h[1, fi] + hc_t.view(1, 1, 3))
                st_w, q_w = expand_cbhair_guides_to_strands_torch(g_w, g_rest_16_t, c_idx_t3, c_w_t3, child_off_t3)
                eps_g = compute_transverse_lock_strain_torch(g_w, nbr_i_t, rest_nd_t)
                eps_c = c_w_t3[:, 0:1] * eps_g[c_idx_t3[:, 0]] + c_w_t3[:, 1:2] * eps_g[c_idx_t3[:, 1]] + c_w_t3[:, 2:3] * eps_g[c_idx_t3[:, 2]]
                tx_cache = AmortizedHairTransmittanceCache(light_rig, ema_alpha=1.0, update_every=1)
                td_w, tm_w = tx_cache.update(st_w, hc_t)
                bg_w = strands_to_bishop_coupled_gaussians(
                    st_w,
                    q_bishop=q_w,
                    strain_per_seg=eps_c,
                    root_radius_m=float(bp["root_radius_m"]),
                    tip_radius_m=float(bp["tip_radius_m"]),
                    ribbon_aspect=float(bp["ribbon_aspect"]),
                    max_strain_widen=0.25,
                    radius_mult=rm_t3,
                    max_radius_m=float(bp["max_radius_m"]),
                )
                op_eff = (op_t3 * (1.0 - 0.12 * eps_c)).reshape(-1)
                for vn, _ in spec["views"]:
                    vp = v_gpu[vn]
                    xy, depth, conic, rad, _ = project_bishop_coupled_gaussians(bg_w, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
                    rgb_w = compute_gaussian_hair_scattering(
                        bg_w.means, bg_w.tangents, al_t3, rg_t3, vp["cam_pos"], light_rig,
                        t_dir_lights=td_w, t_ms_lights=tm_w, output_srgb=True,
                    )
                    img_p, _ = rasterize_cylindrical_hair(
                        xy, depth, conic, rgb_w, op_eff, rad, vp["bare"], vp["bd"],
                        head_margin=float(lp["head_margin_m"]), depth_tau=float(lp["depth_tau_m"]),
                    )
                    im_u8 = (img_p.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
                    cv2.imwrite(str(t3_out_dir / f"bishop_{sk}_{vn}.png"), cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))

            # Render 24-frame animated wind GIF (Front + 45 deg side-by-side @ 512px each = 1024x512)
            print(f"  Rendering 24-frame Track 3 Bishop wind GIF for {ck}...", flush=True)
            tx_anim = AmortizedHairTransmittanceCache(light_rig, ema_alpha=0.70, update_every=1)
            gif_frames: list[Image.Image] = []
            font_h = _load_font_bold(20)
            font_s = _load_font(16)
            frame_indices = np.linspace(0, len(wind_speeds) - 1, 24, dtype=int)
            for idx_k, fi in enumerate(frame_indices):
                g_w = g_rest_16_t if fi == 0 else (pos_h[1, int(fi)] + hc_t.view(1, 1, 3))
                st_w, q_w = expand_cbhair_guides_to_strands_torch(g_w, g_rest_16_t, c_idx_t3, c_w_t3, child_off_t3)
                eps_g = compute_transverse_lock_strain_torch(g_w, nbr_i_t, rest_nd_t)
                eps_c = c_w_t3[:, 0:1] * eps_g[c_idx_t3[:, 0]] + c_w_t3[:, 1:2] * eps_g[c_idx_t3[:, 1]] + c_w_t3[:, 2:3] * eps_g[c_idx_t3[:, 2]]
                td_w, tm_w = tx_anim.update(st_w, hc_t)
                bg_w = strands_to_bishop_coupled_gaussians(
                    st_w,
                    q_bishop=q_w,
                    strain_per_seg=eps_c,
                    root_radius_m=float(bp["root_radius_m"]),
                    tip_radius_m=float(bp["tip_radius_m"]),
                    ribbon_aspect=float(bp["ribbon_aspect"]),
                    max_strain_widen=0.25,
                    radius_mult=rm_t3,
                    max_radius_m=float(bp["max_radius_m"]),
                )
                op_eff = (op_t3 * (1.0 - 0.12 * eps_c)).reshape(-1)
                panels = []
                for vn in spec["anim_views"]:
                    vp = v_gpu[vn]
                    xy, depth, conic, rad, _ = project_bishop_coupled_gaussians(bg_w, vp["K"], vp["R"], vp["t"], vp["W"], vp["H"])
                    rgb_w = compute_gaussian_hair_scattering(
                        bg_w.means, bg_w.tangents, al_t3, rg_t3, vp["cam_pos"], light_rig,
                        t_dir_lights=td_w, t_ms_lights=tm_w, output_srgb=True,
                    )
                    img_p, _ = rasterize_cylindrical_hair(
                        xy, depth, conic, rgb_w, op_eff, rad, vp["bare"], vp["bd"],
                        head_margin=float(lp["head_margin_m"]), depth_tau=float(lp["depth_tau_m"]),
                    )
                    im_u8 = (img_p.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
                    panels.append(cv2.resize(im_u8, (512, 512), interpolation=cv2.INTER_AREA))
                canvas = Image.new("RGB", (1024, 558), (22, 24, 30))
                canvas.paste(Image.fromarray(panels[0]), (0, 46))
                canvas.paste(Image.fromarray(panels[1]), (512, 46))
                drw = ImageDraw.Draw(canvas)
                sway_mm = float(np.linalg.norm(wind_traj[int(fi), :, -1, :] - g_rest_loc[:, -1, :], axis=-1).mean() * 1000.0)
                drw.text(
                    (14, 10),
                    f"{spec['short_name']} (claude-moppet) | Track 3 Bishop 3DGS | {phases[int(fi)]} | Wind: {wind_speeds[int(fi)]:.1f} m/s | Mean Tip Sway: {sway_mm:.1f} mm",
                    fill=(240, 244, 250),
                    font=font_h,
                )
                # Subtle wind direction arrow bar at bottom-left
                w_bar = int(180 * (wind_speeds[int(fi)] / 8.5))
                drw.rectangle([16, 528, 200, 544], fill=(45, 48, 58))
                if w_bar > 0:
                    drw.rectangle([16, 528, 16 + w_bar, 544], fill=(80, 195, 255))
                drw.text((210, 525), f"Frame {int(fi):02d}/95  ({wind_speeds[int(fi)]:.1f} m/s -> +X)", fill=(230, 235, 245), font=font_s)
                gif_frames.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=256))

            gif_path = REVIEW_DIR / f"claude_{ck}_wind_anim.gif"
            gif_frames[0].save(
                gif_path,
                save_all=True,
                append_images=gif_frames[1:],
                duration=100,
                loop=0,
                optimize=False,
            )
            print(f"  Saved animated GIF: {gif_path} ({gif_path.stat().st_size / 1024:.0f} KB)", flush=True)

        all_metrics[ck] = {
            "character": spec["display_name"],
            "n_strands": int(n_strands),
            "n_guides": int(len(g_ctrl_ref)),
            "cosserat_config": {
                "archetype": spec["archetype"],
                "k_bend_twist": c_cfg.k_bend_twist,
                "k_stretch_shear": c_cfg.k_stretch_shear,
                "drag_coeff": c_cfg.drag_coeff,
                "turbulence_strength": c_cfg.turbulence_strength,
                "heterogeneity": c_cfg.heterogeneity,
                "wind_shielding": c_cfg.wind_shielding,
            },
            "admm_realism": phys_m,
            "states": state_geom_metrics,
            "stage1_elapsed_s": round(time.perf_counter() - t0, 2),
        }

        # Explicit GPU tensor teardown between characters
        del pos_h, g_rest_16_t, st_rest_t, c_idx_t, c_w_t, g_interp_all, child_off_all
        del c_idx_t3, c_w_t3, child_off_t3, al_t3, rg_t3, op_t3, rm_t3, nbr_i_t, rest_nd_t, v_gpu
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    metrics_path = REVIEW_DIR / "claude_wind_metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\n[stage1 sim_3dgs] DONE. Metrics written to {metrics_path}", flush=True)


def _run_blender_cycles(in_cfg: dict[str, Any], work_dir: Path, tag: str) -> dict[str, Any]:
    from moppet.core.paths import find_blender

    blender = find_blender()
    if blender is None:
        raise RuntimeError("Blender executable not found!")
    work_dir.mkdir(parents=True, exist_ok=True)
    in_j = work_dir / f"_{tag}_in.json"
    out_j = work_dir / f"_{tag}_out.json"
    in_j.write_text(json.dumps(in_cfg, indent=2), encoding="utf-8")
    script_p = CLAUDE_ROOT / "blender/render_studio_hair_cycles.py"
    cmd = [
        str(blender), "-b", "--factory-startup", "--python-exit-code", "1",
        "-P", str(script_p), "--", str(in_j), str(out_j),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    dt = time.perf_counter() - t0
    (work_dir / f"_{tag}_blender.log").write_text(
        proc.stdout[-20000:] + "\n--- STDERR ---\n" + proc.stderr[-5000:], encoding="utf-8"
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Blender Cycles failed for {tag} (rc={proc.returncode}); log: {work_dir / f'_{tag}_blender.log'}")
    res = json.loads(out_j.read_text(encoding="utf-8")) if out_j.exists() else {}
    print(f"  [Cycles {tag}] finished in {dt:.1f}s (backend={res.get('backend')})", flush=True)
    return res


def _compose_contact_sheet(
    ck: str,
    spec: dict[str, Any],
    case: dict[str, Any],
    metrics: dict[str, Any],
    cycles_dir: Path,
    t3_dir: Path,
    out_path: Path,
) -> None:
    CELL = 512
    LEFT_W = 285
    HEADER_H = 128
    COL_HDR_H = 42
    PAD = 8

    views = spec["views"]
    n_cols = len(views)
    row_specs = [
        ("Reference Photos", ["Studio Reference", "Col 4 = Held-Out", "(dev_validation)"], (135, 195, 255), "ref", None),
        ("Track 1 Cycles\nRest (0.0 m/s)", [
            "Blender 5.3 OptiX",
            "125K Explicit Curves",
            f"Sag: {metrics['admm_realism']['static_rest_sag_mean_mm']:.3f} mm",
            f"Pen>1mm: {metrics['states']['rest']['pen_gt_1mm_pct']:.2f}%",
        ], (100, 220, 155), "cycles", "rest"),
        ("Track 1 Cycles\nWind 4.5 m/s", [
            "Moderate Side Wind",
            f"Mean Sway: {metrics['states']['gust1']['mean_tip_sway_mm']:.1f} mm",
            f"Peak Sway: {metrics['states']['gust1']['max_tip_sway_mm']:.1f} mm",
            f"Root Drift: {metrics['states']['gust1']['child_root_drift_max_mm']:.4f} mm",
            f"Pen>1mm: {metrics['states']['gust1']['pen_gt_1mm_pct']:.2f}%",
        ], (120, 210, 255), "cycles", "gust1"),
        ("Track 1 Cycles\nGust 8.5 m/s", [
            "Strong Turbulent Gust",
            f"Mean Sway: {metrics['states']['gust2']['mean_tip_sway_mm']:.1f} mm",
            f"Peak Sway: {metrics['states']['gust2']['max_tip_sway_mm']:.1f} mm",
            f"LSI: {metrics['admm_realism']['lock_separation_index']:.3f}",
            f"Pen>1mm: {metrics['states']['gust2']['pen_gt_1mm_pct']:.2f}%",
        ], (255, 180, 90), "cycles", "gust2"),
        ("Track 3 Bishop 3DGS\nGust 8.5 m/s", [
            "64K Bishop Ribbons",
            "Strain-Coupled 3DGS",
            "Same Frame (f=58)",
            "Cycles vs 3DGS Look",
        ], (235, 130, 245), "bishop", "gust2"),
    ]
    n_rows = len(row_specs)

    total_w = LEFT_W + n_cols * (CELL + PAD) + PAD
    total_h = HEADER_H + COL_HDR_H + n_rows * (CELL + PAD) + PAD
    sheet = Image.new("RGB", (total_w, total_h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)

    f_title = _load_font_bold(28)
    f_sub = _load_font(18)
    f_col = _load_font_bold(20)
    f_row = _load_font_bold(20)
    f_meta = _load_font(16)

    # Top banner
    draw.rectangle([0, 0, total_w, HEADER_H], fill=(26, 30, 40))
    draw.text((20, 14), f"Claude Branch Wind Review — {spec['display_name']}", fill=(245, 248, 255), font=f_title)
    ar = metrics["admm_realism"]
    s1 = metrics["states"]["gust1"]
    s2 = metrics["states"]["gust2"]
    draw.text(
        (20, 54),
        f"Source: claude-moppet (commit d2bc76f, baseline-00-r1) | ADMM Cosserat Rod Wind (0 -> 4.5 -> 8.5 m/s) -> 125K Child Coupling",
        fill=(185, 200, 225),
        font=f_sub,
    )
    draw.text(
        (20, 84),
        f"Physics: Rest Sag={ar['static_rest_sag_mean_mm']:.3f}mm | Stretch={ar['mean_stretch_err_pct']:.3f}% (max {ar['max_stretch_err_pct']:.2f}%) | "
        f"LSI={ar['lock_separation_index']:.3f} | Gust1 Sway={s1['mean_tip_sway_mm']:.1f}/{s1['max_tip_sway_mm']:.1f}mm | "
        f"Gust2 Sway={s2['mean_tip_sway_mm']:.1f}/{s2['max_tip_sway_mm']:.1f}mm | Root Drift={ar['root_drift_mm']:.4f}mm",
        fill=(140, 225, 190),
        font=f_sub,
    )

    # Column headers
    for ci, (vn, clabel) in enumerate(views):
        x0 = LEFT_W + ci * (CELL + PAD) + PAD
        draw.rectangle([x0, HEADER_H + 4, x0 + CELL, HEADER_H + COL_HDR_H - 4], fill=(32, 36, 48))
        col_fill = (255, 205, 120) if "dev-val" in clabel else (225, 232, 245)
        draw.text((x0 + 14, HEADER_H + 10), f"{clabel}  ({vn})", fill=col_fill, font=f_col)

    # Rows
    for ri, (rtitle, bullets, accent, mode, sk) in enumerate(row_specs):
        y0 = HEADER_H + COL_HDR_H + ri * (CELL + PAD) + PAD
        draw.rectangle([8, y0, LEFT_W - 8, y0 + CELL], fill=(26, 29, 38))
        draw.rectangle([8, y0, 14, y0 + CELL], fill=accent)
        ty = y0 + 20
        for ln in rtitle.split("\n"):
            draw.text((26, ty), ln, fill=accent, font=f_row)
            ty += 28
        ty += 16
        for b in bullets:
            draw.text((26, ty), b, fill=(215, 222, 235), font=f_meta)
            ty += 26

        for ci, (vn, _) in enumerate(views):
            x0 = LEFT_W + ci * (CELL + PAD) + PAD
            if mode == "ref":
                img_p = CLAUDE_ROOT / case["views"][vn]["image"]
            elif mode == "cycles":
                img_p = cycles_dir / f"cycles_{sk}_{vn}.png"
            else:
                img_p = t3_dir / f"bishop_{sk}_{vn}.png"
            im = Image.open(img_p).convert("RGB").resize((CELL, CELL), Image.Resampling.LANCZOS)
            sheet.paste(im, (x0, y0))

    sheet.save(out_path, optimize=True)
    print(f"  Saved contact sheet: {out_path} ({sheet.size[0]}x{sheet.size[1]}, {out_path.stat().st_size / 1024:.0f} KB)", flush=True)


def run_stage_cycles_sheets() -> None:
    metrics_path = REVIEW_DIR / "claude_wind_metrics.json"
    all_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    for ck, spec in CHARACTERS.items():
        t0 = time.perf_counter()
        print(f"\n================ Cycles OptiX: {spec['display_name']} ================", flush=True)
        case = json.loads(spec["case_json"].read_text(encoding="utf-8"))
        base_cycles_cfg = json.loads(spec["cycles_in_json"].read_text(encoding="utf-8"))
        view_names = [vn for vn, _ in spec["views"]]
        wind_npz_dir = TMP_DIR / "wind_npz" / ck
        cycles_out_dir = TMP_DIR / "cycles_768" / ck
        cycles_out_dir.mkdir(parents=True, exist_ok=True)

        # Render 3 wind states x 4 views @ 768x768, 64 spp Cycles OptiX
        for sk, _, _ in WIND_STATES:
            cfg = dict(base_cycles_cfg)
            cfg.pop("out_blend", None)
            cfg["strands_npz"] = str(wind_npz_dir / f"{ck}_{sk}_125k.npz")
            cfg["out_dir"] = str(cycles_out_dir)
            cfg["res"] = 768
            cfg["samples"] = 64
            cfg["prefix"] = f"cycles_{sk}"
            cfg["view_names"] = view_names
            _run_blender_cycles(cfg, TMP_DIR / "cycles_logs" / ck, f"{ck}_{sk}_768")

        # Render 1024x1024 hero wind gust beauty frame (45 deg view @ 8.5 m/s)
        hero_dir = TMP_DIR / "cycles_hero_1024" / ck
        hero_cfg = dict(base_cycles_cfg)
        hero_cfg.pop("out_blend", None)
        hero_cfg["strands_npz"] = str(wind_npz_dir / f"{ck}_gust2_125k.npz")
        hero_cfg["out_dir"] = str(hero_dir)
        hero_cfg["res"] = 1024
        hero_cfg["samples"] = 64
        hero_cfg["prefix"] = f"hero_{ck}_gust2"
        hero_cfg["view_names"] = [spec["hero_view"]]
        _run_blender_cycles(hero_cfg, TMP_DIR / "cycles_logs" / ck, f"{ck}_hero_1024")

        hero_src = hero_dir / f"hero_{ck}_gust2_{spec['hero_view']}.png"
        hero_dst = REVIEW_DIR / f"claude_{ck}_wind_gust_cycles.png"
        hero_dst.write_bytes(hero_src.read_bytes())
        print(f"  Saved 1024px Cycles hero wind render: {hero_dst}", flush=True)

        # Compose annotated contact sheet
        sheet_dst = REVIEW_DIR / f"claude_{ck}_wind_sheet.png"
        _compose_contact_sheet(
            ck,
            spec,
            case,
            all_metrics[ck],
            cycles_out_dir,
            TMP_DIR / "track3_3dgs" / ck,
            sheet_dst,
        )
        all_metrics[ck]["stage2_cycles_elapsed_s"] = round(time.perf_counter() - t0, 2)

    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print("\n[stage2 cycles_sheets] ALL RENDERS & SHEETS COMPLETE.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("sim_3dgs", "cycles_sheets"), required=True)
    args = ap.parse_args()
    if args.stage == "sim_3dgs":
        run_stage_sim_3dgs()
    else:
        run_stage_cycles_sheets()


if __name__ == "__main__":
    main()

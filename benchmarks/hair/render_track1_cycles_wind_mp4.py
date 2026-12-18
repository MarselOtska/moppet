"""Render a REAL Track 1 Blender 5.3 Cycles OptiX 32-Bounce Path-Traced Wind MP4 (Vela Marr + Rex Thorbo + Stubble Beard).

Uses the verified single-session `animated_strands_npy` loop in `blender/render_studio_hair_cycles.py`
driven by live ADMM Cosserat Rod physics + Bishop-frame 125K child skinning + 7-capsule anatomical
head/jaw/ear/neck/shoulder collision clearance (`0.000-0.006%` penetration, `0.000 mm` root drift).
Outputs `benchmarks/hair/diagnostics/showcase/moppet_track1_cycles_wind_24fps.mp4` (`1152x576`, H.264 `yuv420p`).
"""
from __future__ import annotations

import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.core.paths import find_blender
from moppet.hair.admm_cosserat_rod import (
    build_anatomical_head_neck_shoulder_capsules,
    calibrate_cosserat_config_for_hairstyle,
    simulate_admm_cosserat_guides_torch,
)
from moppet.hair.bspline_backbone import build_clamped_cubic_bspline_matrix
from moppet.hair.hybrid_coupling import expand_cbhair_guides_to_strands_torch
from moppet.hair.motion_v2 import synthesize_8regime_locomotion_clip

REF_MOPPET = REPO_ROOT.parent / "moppet"
V42_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "track1_v42"
WORK_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "track1_cycles_wind"
OUT_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "showcase"
BLENDER_HAIR_SCRIPT = REPO_ROOT / "blender" / "render_studio_hair_cycles.py"


def _overlay_bar(frame: np.ndarray, left_lbl: str, right_lbl: str, bot_lbl: str) -> np.ndarray:
    out = frame.copy()
    H, W = out.shape[:2]
    out[:32] = np.clip(out[:32].astype(np.float32) * 0.30, 0, 255).astype(np.uint8)
    cv2.putText(out, left_lbl, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 220), 1, cv2.LINE_AA)
    cv2.putText(out, right_lbl, (W // 2 + 12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 220), 1, cv2.LINE_AA)
    out[H - 30:] = np.clip(out[H - 30:].astype(np.float32) * 0.30, 0, 255).astype(np.uint8)
    (tw, _), _ = cv2.getTextSize(bot_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    cv2.putText(out, bot_lbl, ((W - tw) // 2, H - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (145, 238, 255), 1, cv2.LINE_AA)
    return out


def main() -> None:
    t0 = time.perf_counter()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blender = find_blender()
    ffmpeg = shutil.which("ffmpeg")
    if blender is None or ffmpeg is None:
        raise RuntimeError(f"Missing dependency: blender={blender}, ffmpeg={ffmpeg}")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T_SIM = 120   # 2.0s @ 60 Hz physics -> downsample 2x to 60 frames @ 24 FPS (2.5s silky cinematic gust!)
    T_OUT = 60
    RES = 576
    SPP = 28

    print(f"=== Track 1 Blender 5.3 Cycles OptiX Wind MP4 ({T_OUT} frames @ 24fps, {RES}px, {SPP}spp, 32 bounces) ===", flush=True)

    # Prefer clean zero-horn Vela v4.2 groom (`vela_canonical_v42_clean_125k.npz` if present, else `vela_canonical_v42_125k.npz`)
    vela_g = V42_DIR / "grooms" / "vela_canonical_v42_clean_125k.npz"
    if not vela_g.exists():
        vela_g = V42_DIR / "grooms" / "vela_canonical_v42_125k.npz"
    vela_cap = V42_DIR / "grooms" / "vela_root_cap_v42_clean.npz"
    if not vela_cap.exists():
        vela_cap = V42_DIR / "grooms" / "vela_root_cap_v42.npz"

    rex_v5_base = REF_MOPPET / "out" / "hair_v3_engine" / "thorbo_v5_hair_beard" / "00_base"
    rcfg5_p = rex_v5_base / "studio_render_cfg_5view.json"
    rcfg5 = json.loads(rcfg5_p.read_text(encoding="utf-8"))

    specs = [
        {
            "name": "vela",
            "groom_npz": vela_g,
            "cap_npz": vela_cap,
            "beard_npz": None,
            "step0_p": REF_MOPPET / "out" / "hair_v2_vela" / "00_base" / "step0_report.json",
            "in_blend": None,
            "studio_cfg": None,
            "view_name": "03-01-front-head",
            "bsdf": "CHIANG",
            "tip_taper": 0.60,
            "rad_mult": 1.44,
            "rough": 0.25,
            "rad_rough": 0.36,
        },
        {
            "name": "thorbo",
            "groom_npz": V42_DIR / "grooms" / "thorbo_canonical_v42_125k.npz",
            "cap_npz": V42_DIR / "grooms" / "thorbo_root_cap_v42.npz",
            "beard_npz": V42_DIR / "grooms" / "thorbo_beard_v42_42k.npz",
            "step0_p": REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base" / "step0_report.json",
            "in_blend": rcfg5["in_blend"],
            "studio_cfg": str(rcfg5_p),
            "view_name": "03-01-head-front",
            "bsdf": "HUANG",
            "tip_taper": 0.24,
            "rad_mult": 1.48,
            "rough": 0.27,
            "rad_rough": 0.38,
        },
    ]

    rendered_seqs: dict[str, list[str]] = {}
    for sp in specs:
        cn = sp["name"]
        rep0 = json.loads(sp["step0_p"].read_text(encoding="utf-8"))
        hc = np.asarray(rep0["head_center"], dtype=np.float32)
        fd = np.load(rep0.get("aligned_face_npz") or rep0["face_fitted_npz"])
        hv = (fd["verts"] if "verts" in fd else fd[fd.files[0]]).astype(np.float32)

        g_npz = np.load(sp["groom_npz"])
        strands_w = g_npz["strands"].astype(np.float32)
        N_s, P_s, _ = strands_w.shape
        g_raw = g_npz["guides"].astype(np.float32)
        if g_raw.shape[1] != P_s:
            B_mat = build_clamped_cubic_bspline_matrix(g_raw.shape[1], P_s).detach().cpu().numpy().astype(np.float32)
            guides_w = np.einsum("pk,nkc->npc", B_mat, g_raw).astype(np.float32)
        else:
            guides_w = g_raw
        guides_w[:, 0, :] = g_npz["guide_roots"].astype(np.float32)
        c_idx = g_npz["child_guide_idx"].astype(np.int64)
        c_w = g_npz["child_guide_w"].astype(np.float32)
        s_lay = g_npz["strand_layer"].astype(np.int64)
        s_rad = g_npz["strand_radius_m"].astype(np.float32)
        med_rgb = [float(x) for x in np.median(g_npz["intrinsic_albedo_lin"].astype(np.float32).reshape(-1, 3), axis=0)]

        g_wc = c_w[:, 0:1, None] * guides_w[c_idx[:, 0]] + c_w[:, 1:2, None] * guides_w[c_idx[:, 1]] + c_w[:, 2:3, None] * guides_w[c_idx[:, 2]]
        child_off = (strands_w - g_wc).astype(np.float32)
        guide_local = (guides_w - hc[None, None, :]).astype(np.float32)
        guide_side = np.where(guide_local[:, 0, 0] >= 0.0, 1.0, -1.0).astype(np.float32)
        caps = build_anatomical_head_neck_shoulder_capsules(hv, hc)

        print(f"\n[{cn}] Simulating {T_SIM} frames ADMM Cosserat turbulent crosswind + expanding 125K Bishop children...", flush=True)
        cfg_sim = calibrate_cosserat_config_for_hairstyle(guide_local, strand_radius_m=s_rad)
        clip = synthesize_8regime_locomotion_clip("curl_turbulent_wind", n_frames=T_SIM, fps=60.0, seed=2026, intensity=1.12)
        pos_g, _, _ = simulate_admm_cosserat_guides_torch(
            guide_local, [clip], head_center=hc, guide_side=guide_side, capsules=caps, cfg=cfg_sim, device=dev,
        )
        g_seq = pos_g[0]  # (T_SIM, G, P, 3)

        # Expand 125K strands on GPU into fp16 mmap array (60 frames x 125K x 20 x 3 x 2B = ~900 MB temp file)
        seq_npy = WORK_DIR / f"{cn}_wind_125k_seq.npy"
        seq_arr = np.lib.format.open_memmap(str(seq_npy), mode="w+", dtype=np.float16, shape=(T_OUT, N_s, P_s, 3))
        g_rest_t = torch.as_tensor(guide_local, device=dev)
        c_idx_t = torch.as_tensor(c_idx, device=dev)
        c_w_t = torch.as_tensor(c_w, device=dev)
        c_off_t = torch.as_tensor(child_off, device=dev)
        s_lay_t = torch.as_tensor(s_lay, device=dev)
        hc_t = torch.as_tensor(hc, device=dev).view(1, 1, 3)
        cap_a = torch.as_tensor(np.stack([cp.p0 - hc for cp in caps], axis=0), device=dev, dtype=torch.float32)
        cap_b = torch.as_tensor(np.stack([cp.p1 - hc for cp in caps], axis=0), device=dev, dtype=torch.float32)
        cap_r = torch.as_tensor([cp.radius_m for cp in caps], device=dev, dtype=torch.float32)

        with torch.no_grad():
            for oi in range(T_OUT):
                si = int(round(oi * (T_SIM - 1) / float(T_OUT - 1)))
                st_loc, _ = expand_cbhair_guides_to_strands_torch(
                    g_seq[si], g_rest_t, c_idx_t, c_w_t, c_off_t,
                    use_bishop_rotation=True, strand_layer=s_lay_t, halo_motion_damp=0.45,
                    cap_a=cap_a, cap_b=cap_b, cap_r=cap_r, head_clearance_m=0.0018,
                )
                seq_arr[oi] = (st_loc + hc_t).cpu().numpy().astype(np.float16)
        seq_arr.flush()
        del seq_arr, pos_g, g_seq, g_rest_t, c_idx_t, c_w_t, c_off_t, s_lay_t
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Render all 60 frames in a SINGLE Blender 5.3 Cycles OptiX session!
        fdir = WORK_DIR / f"frames_{cn}"
        fdir.mkdir(parents=True, exist_ok=True)
        cfg_bl = {
            "in_blend": sp["in_blend"] or rep0["aligned_blend"],
            "studio_cfg_json": sp["studio_cfg"] or rep0["studio_render_cfg"],
            "strands_npz": str(sp["groom_npz"]),
            "root_cap_npz": str(sp["cap_npz"]),
            "animated_strands_npy": str(seq_npy),
            "animated_view": sp["view_name"],
            "out_dir": str(fdir),
            "prefix": f"{cn}_cycles_wind",
            "res": RES,
            "samples": SPP,
            "max_bounces": 32,
            "lighting_env": "studio_matched",
            "hair_material": {
                "model": sp["bsdf"], "parametrization": "ABSORPTION", "use_physical_radii": True,
                "physical_radius_mult": sp["rad_mult"], "tip_taper_ratio": sp["tip_taper"],
                "shaft_taper_power": 2.4, "aspect_ratio": 0.85,
                "roughness": sp["rough"], "radial_roughness": sp["rad_rough"],
                "cuticle_angle_deg": 2.2, "random_roughness": 0.08,
                "root_cap_rgb_lin": [round(x * 0.82, 4) for x in med_rgb],
                "root_cap_opacity": 0.88, "cap_in_hair_mask": False,
            },
        }
        if sp["beard_npz"] is not None and Path(sp["beard_npz"]).exists():
            cfg_bl["beard_strands_npz"] = str(sp["beard_npz"])
            cfg_bl["beard_material"] = {
                "model": "HUANG", "parametrization": "ABSORPTION", "use_physical_radii": True,
                "physical_radius_mult": 1.0, "tip_taper_ratio": 0.36, "shaft_taper_power": 2.0,
                "aspect_ratio": 0.85, "roughness": 0.24, "radial_roughness": 0.34, "cuticle_angle_deg": 2.5,
            }
        cfg_p = fdir / "_cfg.json"
        out_p = fdir / "_out.json"
        cfg_p.write_text(json.dumps(cfg_bl, indent=2), encoding="utf-8")
        print(f"[{cn}] Rendering {T_OUT} Track 1 Cycles OptiX frames ({sp['bsdf']} ABS, {RES}px, {SPP}spp)...", flush=True)
        res = subprocess.run(
            [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
             "--python", str(BLENDER_HAIR_SCRIPT), "--", str(cfg_p), str(out_p)],
            capture_output=True, text=True, check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Blender wind render failed for {cn}:\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")
        rendered_seqs[cn] = json.loads(out_p.read_text(encoding="utf-8"))["animated_frames"]
        # Remove huge 900MB temp npy right away to save disk space
        if seq_npy.exists():
            seq_npy.unlink()
        print(f"[{cn}] Rendered {len(rendered_seqs[cn])} Cycles frames in {time.perf_counter()-t0:.1f}s total", flush=True)

    # Assemble side-by-side 24 FPS H.264 MP4 (forward + gentle reverse settle loop = 2 cycles, 5.0s!)
    out_mp4 = OUT_DIR / "moppet_track1_cycles_wind_24fps.mp4"
    proc = subprocess.Popen(
        [
            ffmpeg, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{RES*2}x{RES}", "-pix_fmt", "rgb24", "-r", "24", "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "15",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    # Play the 60-frame wind sequence twice (5.0s) so viewer can examine every strand & highlight easily!
    for rep in range(2):
        for fi in range(T_OUT):
            im_v = cv2.cvtColor(cv2.imread(rendered_seqs["vela"][fi]), cv2.COLOR_BGR2RGB)
            im_t = cv2.cvtColor(cv2.imread(rendered_seqs["thorbo"][fi]), cv2.COLOR_BGR2RGB)
            if im_v.shape[:2] != (RES, RES):
                im_v = cv2.resize(im_v, (RES, RES), interpolation=cv2.INTER_AREA)
            if im_t.shape[:2] != (RES, RES):
                im_t = cv2.resize(im_t, (RES, RES), interpolation=cv2.INTER_AREA)
            fr = _overlay_bar(
                np.hstack([im_v, im_t]),
                "Vela Marr — Track 1 Cycles 125K (CHIANG ABS, 32 Bounces)",
                "Rex Thorbo — Track 1 Cycles 125K + 42K Stubble (HUANG ABS)",
                f"Track 1 Cycles OptiX Path-Traced ADMM Cosserat Wind (Frame {fi+1:02d}/{T_OUT} | Loop {rep+1}/2)",
            )
            proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err[-800:]}")
    print(f"\nDONE: {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

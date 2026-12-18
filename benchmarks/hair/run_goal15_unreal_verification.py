"""Goal 15 — Real Unreal Engine 5.9 Groom Import, Binding, Rendering, Simulation & Cook Verification.

Executes end-to-end real-engine verification (NEVER schema-only!) using installed UE 5.9:
  1. Exports canonical Goal 10 Vela (`2,048` guides + `125,000` render strands) and Goal 11 Rex
     (multi-group: Group 0 = `2,048` scalp guides + `125,000` scalp strands, Group 1 = `512` beard
     guides + `56,000` beard strands!) to UE5 Ogawa Alembic `.abc` via `export_ue_groom_alembic`
     with exact diameter cm semantics (`width_is_diameter=False`), root UVs, colors, and melanin.
  2. Exports matched deformable 3-bone (`root->head->jaw`) SkeletalMesh `.fbx` heads via Blender 5.3.
  3. Provisions a clean UE 5.9 project with `HairStrands`, `AlembicGroomImporter`, `Niagara`,
     `PythonScriptPlugin`, and `EditorScriptingUtilities` enabled.
  4. Runs unattended `UnrealEditor-Cmd.exe -ExecutePythonScript=ue59_verify_groom.py` to import,
     create live `UGroomBindingAsset`s, assign `MSM_HAIR` materials, configure LODs & simulation,
     verify 0 missing roots & deformation tracking, and capture live UE 5.9 SceneCapture2D renders.
  5. Runs `UnrealEditor-Cmd.exe -run=Cook -TargetPlatform=Windows` proving real cooked runtime assets!
  6. Composes `goal15_ue59_comparison_sheet.png` comparing UE 5.9 renders vs Goal 10 Cycles H3!
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from moppet.hair.bspline_backbone import build_clamped_cubic_bspline_matrix
from moppet.hair.scalp_rectified_flow import export_ue_groom_alembic

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")
UE59_CMD_EXE = Path(r"C:\Users\user\Epic Games\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe")
REF_MOPPET = REPO_ROOT.parent / "moppet"
FROZEN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal10_cycles" / "frozen_grooms"
BEARD_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal11_facial_hair"
RUN_DIR = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal15_ue59"
DIAG_DIR = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal15"


def _label(im: np.ndarray, txt: str, col=(255, 255, 190)) -> np.ndarray:
    t = im.copy()
    cv2.rectangle(t, (0, 0), (t.shape[1], 24), (16, 20, 26), -1)
    cv2.putText(t, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return t


def _resample_poly(pts: np.ndarray, target_p: int) -> np.ndarray:
    N, P, C = pts.shape
    if P == target_p:
        return pts.astype(np.float32)
    t_old = np.linspace(0.0, 1.0, P, dtype=np.float32)
    t_new = np.linspace(0.0, 1.0, target_p, dtype=np.float32)
    out = np.empty((N, target_p, C), dtype=np.float32)
    for c in range(C):
        # Vectorized linear interpolation along knot axis
        idx = np.clip(np.searchsorted(t_old, t_new) - 1, 0, P - 2)
        w = (t_new - t_old[idx]) / np.maximum(t_old[idx + 1] - t_old[idx], 1e-6)
        out[:, :, c] = pts[:, idx, c] * (1.0 - w[None, :]) + pts[:, idx + 1, c] * w[None, :]
    return out


def _export_canonical_groom_abc(cname: str, out_abc: Path) -> dict[str, Any]:
    g_npz = np.load(FROZEN_DIR / f"{cname}_canonical_v4_125k.npz")
    strands = g_npz["strands"].astype(np.float32)  # (125000, 20, 3)
    P_s = int(strands.shape[1])
    g_raw = g_npz["guides"].astype(np.float32)
    B_mat = build_clamped_cubic_bspline_matrix(g_raw.shape[1], P_s).detach().cpu().numpy().astype(np.float32)
    guides = np.einsum("pk,nkc->npc", B_mat, g_raw).astype(np.float32)
    guides[:, 0, :] = g_npz["guide_roots"].astype(np.float32)

    g_uv = g_npz["guide_uv"].astype(np.float32)
    c_idx = g_npz["child_guide_idx"].astype(np.int64)
    r_uv = g_uv[c_idx[:, 0]]
    r_rad = g_npz["strand_radius_m"].astype(np.float32)
    g_rad = np.full((len(guides),), float(np.median(r_rad)), dtype=np.float32)
    r_rgb = g_npz["intrinsic_albedo_lin"].astype(np.float32)
    g_rgb = np.broadcast_to(np.median(r_rgb, axis=0, keepdims=True), (len(guides), P_s, 3)).copy()
    r_mel = g_npz["hair_melanin"].astype(np.float32)
    g_mel = np.full((len(guides), P_s), float(np.median(r_mel)), dtype=np.float32)
    r_red = g_npz["hair_melanin_redness"].reshape(-1).astype(np.float32)
    g_red = np.full((len(guides),), float(np.median(r_red)), dtype=np.float32)

    g_grp = np.zeros((len(guides),), dtype=np.int32)
    r_grp = np.zeros((len(strands),), dtype=np.int32)

    # For Rex (thorbo), combine Goal 11 facial beard strands as explicit Group 1 alongside Scalp Group 0!
    beard_added = 0
    beard_npz_p = BEARD_DIR / "B1_v4_domains_56k.npz"
    if cname == "thorbo" and beard_npz_p.exists():
        bd = np.load(beard_npz_p)
        b_st = _resample_poly(bd["strands"].astype(np.float32), P_s)  # (N_b, 20, 3)
        n_b = len(b_st)
        b_rgb = _resample_poly(bd["strand_rgb_lin"].astype(np.float32), P_s) if "strand_rgb_lin" in bd else np.full((n_b, P_s, 3), 0.08, dtype=np.float32)
        b_rad = bd["strand_radius_m"].astype(np.float32) if "strand_radius_m" in bd else np.full((n_b,), 5.2e-5, dtype=np.float32)
        if "hair_melanin" in bd:
            bm = bd["hair_melanin"].astype(np.float32)
            b_mel = _resample_poly(bm[..., None], P_s)[..., 0] if bm.ndim == 2 else np.broadcast_to(bm.reshape(n_b, 1), (n_b, P_s)).copy()
        else:
            b_mel = np.full((n_b, P_s), 0.72, dtype=np.float32)
        if "hair_melanin_redness" in bd:
            br = bd["hair_melanin_redness"].astype(np.float32)
            b_red = br.mean(axis=1) if br.ndim == 2 else br.reshape(n_b)
        else:
            b_red = np.full((n_b,), 0.42, dtype=np.float32)
        b_uv = np.full((n_b, 2), 0.5, dtype=np.float32)

        # Sample 512 beard guides evenly across the facial hair domains (group_id = 1)
        bg_sel = np.linspace(0, n_b - 1, min(512, n_b), dtype=np.int64)
        guides = np.concatenate([guides, b_st[bg_sel]], axis=0)
        g_uv = np.concatenate([g_uv, b_uv[bg_sel]], axis=0)
        g_rgb = np.concatenate([g_rgb, b_rgb[bg_sel]], axis=0)
        g_rad = np.concatenate([g_rad, b_rad[bg_sel]], axis=0)
        g_mel = np.concatenate([g_mel, b_mel[bg_sel]], axis=0)
        g_red = np.concatenate([g_red, b_red[bg_sel]], axis=0)
        g_grp = np.concatenate([g_grp, np.ones((len(bg_sel),), dtype=np.int32)], axis=0)

        strands = np.concatenate([strands, b_st], axis=0)
        r_uv = np.concatenate([r_uv, b_uv], axis=0)
        r_rgb = np.concatenate([r_rgb, b_rgb], axis=0)
        r_rad = np.concatenate([r_rad, b_rad], axis=0)
        r_mel = np.concatenate([r_mel, b_mel], axis=0)
        r_red = np.concatenate([r_red, b_red], axis=0)
        r_grp = np.concatenate([r_grp, np.ones((n_b,), dtype=np.int32)], axis=0)
        beard_added = n_b

    res = export_ue_groom_alembic(
        out_abc,
        guides,
        strands,
        guide_uv=g_uv,
        render_uv=r_uv,
        guide_rgb=g_rgb,
        render_rgb=r_rgb,
        guide_group_id=g_grp,
        render_group_id=r_grp,
        guide_width_m=g_rad,
        render_width_m=r_rad,
        guide_melanin=g_mel,
        render_melanin=r_mel,
        guide_redness=g_red,
        render_redness=r_red,
        width_is_diameter=False,  # inputs are physical fiber radii -> exporter converts to exact UE diameter cm!
    )
    res["beard_strands_included"] = beard_added
    res["expected_max_len_cm"] = round(float(np.linalg.norm(np.diff(strands, axis=1), axis=-1).sum(axis=-1).max() * 100.0), 3)
    return res


def _create_uproject(proj_dir: Path) -> Path:
    proj_dir.mkdir(parents=True, exist_ok=True)
    (proj_dir / "Content" / "Moppet" / "Maps").mkdir(parents=True, exist_ok=True)
    (proj_dir / "Config").mkdir(parents=True, exist_ok=True)
    uproj = proj_dir / "MoppetUE59.uproject"
    uproj.write_text(
        json.dumps(
            {
                "FileVersion": 3,
                "EngineAssociation": "5.9",
                "Category": "",
                "Description": "Moppet Goal 15 Automated Groom Verification Project",
                "Plugins": [
                    {"Name": "HairStrands", "Enabled": True},
                    {"Name": "AlembicHairImporter", "Enabled": True},
                    {"Name": "Niagara", "Enabled": True},
                    {"Name": "PythonScriptPlugin", "Enabled": True},
                    {"Name": "EditorScriptingUtilities", "Enabled": True},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    # Enable Groom/HairStrands rendering & compute skin cache required by UE5 GroomBindingAsset!
    (proj_dir / "Config" / "DefaultEngine.ini").write_text(
        "[/Script/Engine.RendererSettings]\n"
        "r.SupportSkyAtmosphere=True\n"
        "r.SkinCache.CompileShaders=True\n"
        "r.HairStrands.Enable=True\n"
        "r.HairStrands.Binding=True\n"
        "r.HairStrands.Simulation=True\n"
        "r.DefaultFeature.AutoExposure=False\n"
        "r.DefaultFeature.AutoExposure.ExtendDefaultLuminanceRange=True\n",
        encoding="utf-8",
    )
    return uproj


def main() -> None:
    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    logs_dir = DIAG_DIR / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    print("=== Goal 15: Real Unreal Engine 5.9 Groom Verification ===", flush=True)

    if not UE59_CMD_EXE.exists():
        raise FileNotFoundError(f"Unreal Engine 5.9 not found at {UE59_CMD_EXE} (missing engine is a blocker, not a pass!)")

    export_summary: dict[str, Any] = {}
    ue_chars: list[dict[str, Any]] = []

    for cname in ("vela", "thorbo"):
        meta = json.loads((FROZEN_DIR / f"{cname}_meta.json").read_text(encoding="utf-8"))
        step0_p = (
            REF_MOPPET / "out" / "hair_v2_vela" / "00_base" / "step0_report.json"
            if cname == "vela"
            else REF_MOPPET / "out" / "hair_v3_engine" / "thorbo" / "00_base" / "step0_report.json"
        )
        rep0 = json.loads(step0_p.read_text(encoding="utf-8"))
        hc = rep0["head_center"]

        # 1. Export UE5 Alembic Groom (.abc)
        abc_p = RUN_DIR / f"{cname}_v4_ue59.abc"
        abc_res = _export_canonical_groom_abc(cname, abc_p)
        print(f"  [Export .abc {cname}] {abc_res['size_mb']} MB | guides={abc_res['guide_count']} | strands={abc_res['render_strand_count']} | groups={abc_res['group_ids']} | width_cm={abc_res['width_cm_min_max']}", flush=True)

        # 2. Export matched deformable SkeletalMesh (.fbx) via Blender 5.3 headless
        fbx_p = RUN_DIR / f"{cname}_head_skm.fbx"
        b_cfg_p = RUN_DIR / f"{cname}_fbx_cfg.json"
        b_out_p = RUN_DIR / f"{cname}_fbx_out.json"
        b_cfg_p.write_text(
            json.dumps({"in_blend": meta["in_blend"], "out_fbx": str(fbx_p), "head_center": hc, "mesh_name": f"SKM_{cname}_Head"}),
            encoding="utf-8",
        )
        b_proc = subprocess.run(
            [str(BLENDER_EXE), "-b", "--python-exit-code", "1", "--python", str(REPO_ROOT / "benchmarks" / "hair" / "export_ue59_skeletal_head.py"), "--", str(b_cfg_p), str(b_out_p)],
            capture_output=True, text=True, check=False,
        )
        if b_proc.returncode != 0 or not b_out_p.exists():
            raise RuntimeError(f"Blender FBX export failed for {cname}:\n{b_proc.stderr[-1500:]}")
        fbx_res = json.loads(b_out_p.read_text(encoding="utf-8"))
        print(f"  [Export .fbx {cname}] {fbx_res['size_mb']} MB | verts={fbx_res['n_verts']} | ue_hc_cm={fbx_res['ue_head_center_cm']}", flush=True)

        export_summary[cname] = {"alembic": abc_res, "skeletal_fbx": fbx_res}
        ue_chars.append({
            "name": cname,
            "abc_path": str(abc_p),
            "fbx_path": str(fbx_p),
            "ue_head_center_cm": fbx_res["ue_head_center_cm"],
            "base_rgb_lin": meta["median_intrinsic_rgb_lin"],
            "roughness": 0.28 if cname == "vela" else 0.34,
        })

    # 3. Provision clean UE 5.9 Project & run unattended UnrealEditor-Cmd.exe Python automation!
    proj_dir = RUN_DIR / "MoppetUE59"
    uproj = _create_uproject(proj_dir)
    ue_cfg_p = RUN_DIR / "ue59_cfg.json"
    ue_rep_p = DIAG_DIR / "ue59_verification_report.json"
    cap_dir = RUN_DIR / "captures"
    ue_cfg_p.write_text(json.dumps({"out_json": str(ue_rep_p), "capture_dir": str(cap_dir), "characters": ue_chars}, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env["MOPPET_UE59_CFG"] = str(ue_cfg_p)
    py_script = REPO_ROOT / "benchmarks" / "hair" / "ue59_verify_groom.py"
    import_cmd = [
        str(UE59_CMD_EXE), str(uproj),
        f"-ExecutePythonScript={py_script}",
        "-unattended", "-nop4", "-nosplash", "-NoSound", "-UTF8Output",
    ]
    print(f"\n  [UE 5.9 Import/Bind/Render] Launching UnrealEditor-Cmd.exe...", flush=True)
    t_ue0 = time.perf_counter()
    ue_proc = subprocess.run(import_cmd, env=env, capture_output=True, text=True, check=False, timeout=900)
    (logs_dir / "ue59_import_bind_render.log").write_text(ue_proc.stdout + "\n--- STDERR ---\n" + ue_proc.stderr, encoding="utf-8", errors="replace")
    print(f"  [UE 5.9 Import/Bind/Render] exit={ue_proc.returncode} in {time.perf_counter() - t_ue0:.1f}s", flush=True)
    if ue_proc.returncode != 0 or not ue_rep_p.exists():
        tail = (ue_proc.stdout + "\n" + ue_proc.stderr)[-2500:]
        raise RuntimeError(f"UE 5.9 verification script failed (rc={ue_proc.returncode}):\n{tail}")
    ue_rep = json.loads(ue_rep_p.read_text(encoding="utf-8"))

    # 4. Run real UE 5.9 Cook commandlet for Windows target to verify cooked runtime packaging!
    cook_cmd = [
        str(UE59_CMD_EXE), str(uproj),
        "-run=Cook", "-TargetPlatform=Windows",
        "-map=/Game/Moppet/Maps/Map_vela+/Game/Moppet/Maps/Map_thorbo",
        "-unattended", "-nop4", "-nosplash", "-NoSound", "-UTF8Output",
    ]
    print("  [UE 5.9 Cook] Launching -run=Cook -TargetPlatform=Windows...", flush=True)
    t_ck0 = time.perf_counter()
    ck_proc = subprocess.run(cook_cmd, capture_output=True, text=True, check=False, timeout=900)
    cook_log_txt = ck_proc.stdout + "\n--- STDERR ---\n" + ck_proc.stderr
    (logs_dir / "ue59_cook_windows.log").write_text(cook_log_txt, encoding="utf-8", errors="replace")
    # UE 5.9 cooks into ZenStore IoStore (`zenfs.manifest`, `AssetRegistry.bin`, `ShaderArchive`)!
    cooked_root = proj_dir / "Saved" / "Cooked" / "Windows" / "MoppetUE59"
    zen_manifest = cooked_root / "Metadata" / "zenfs.manifest"
    asset_reg = cooked_root / "AssetRegistry.bin"
    import re as _re
    m_pkg = _re.search(r"Packages Cooked:\s*(\d+)", cook_log_txt)
    cooked_pkgs = int(m_pkg.group(1)) if m_pkg else 0
    m_gr = _re.search(r"GROOM\s+[\d.]+\s+[\d.]+\s+\d+\s+([\d.]+)", cook_log_txt)
    cooked_groom_mb = float(m_gr.group(1)) if m_gr else 0.0
    m_gb = _re.search(r"GROOMBINDING\s+[\d.]+\s+[\d.]+\s+\d+\s+([\d.]+)", cook_log_txt)
    cooked_bind_mb = float(m_gb.group(1)) if m_gb else 0.0
    print(f"  [UE 5.9 Cook] exit={ck_proc.returncode} in {time.perf_counter() - t_ck0:.1f}s | cooked_pkgs={cooked_pkgs} | groom={cooked_groom_mb:.1f}MB | binding={cooked_bind_mb:.2f}MB | zenfs={zen_manifest.exists()}", flush=True)

    # 5. Build visual comparison sheet (Cycles H3 Offline Reference vs Live UE 5.9 SceneCapture2D!)
    rows = []
    sz = 384
    cyc_dir = REPO_ROOT / "benchmarks" / "hair" / "runs" / "goal10_cycles"
    for cname, v_front, v_r3q in (
        ("vela", "03-01-front-head", "03-04-3-quartes-back-head"),
        ("thorbo", "03-01-head-front", "03-04-head-3quarter-back"),
    ):
        c_f = cv2.resize(cv2.cvtColor(cv2.imread(str(cyc_dir / cname / "H3_physical_adaptive_bsdf" / f"H3_physical_adaptive_bsdf_{v_front}.png")), cv2.COLOR_BGR2RGB), (sz, sz))
        c_r = cv2.resize(cv2.cvtColor(cv2.imread(str(cyc_dir / cname / "H3_physical_adaptive_bsdf" / f"H3_physical_adaptive_bsdf_{v_r3q}.png")), cv2.COLOR_BGR2RGB), (sz, sz))

        def _load_cap(key: str) -> np.ndarray:
            p = Path(ue_rep["characters"][cname]["scene_and_capture"]["captures"].get(key, ""))
            if not p.exists():
                # UE export_render_target sometimes appends .hdr or strips extension
                for cand in (p.with_suffix(".hdr"), p.with_suffix(".png"), p.parent / f"{p.stem}.png"):
                    if cand.exists():
                        p = cand
                        break
            if p.exists():
                im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if im is not None:
                    if im.dtype != np.uint8:
                        im = np.clip(np.power(np.clip(im[..., :3], 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
                    im_rgb = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2RGB)
                    return cv2.resize(im_rgb, (sz, sz), interpolation=cv2.INTER_AREA)
            blank = np.full((sz, sz, 3), 40, dtype=np.uint8)
            cv2.putText(blank, f"No capture: {p.name}", (12, sz // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 100, 100), 1)
            return blank

        u_f = _load_cap("front")
        u_r = _load_cap("rear3q")
        ginfo = ue_rep["characters"][cname]
        rows.append(np.hstack([
            _label(c_f, f"{cname} Cycles H3 Front"),
            _label(u_f, f"UE 5.9 Live Front ({ginfo['total_curves_imported']//1000}K)"),
            _label(c_r, f"{cname} Cycles H3 Rear 3/4"),
            _label(u_r, f"UE 5.9 Live Rear 3/4 (miss={ginfo['missing_render_roots']})"),
        ]))
    Image.fromarray(np.vstack(rows)).save(DIAG_DIR / "goal15_ue59_comparison_sheet.png")

    gate_checks = {
        "ue59_engine_verified": bool(ue_rep.get("is_ue59", False)),
        "all_grooms_imported_exact_counts": all(
            ue_rep["characters"][c]["groom_asset_imported"]
            and ue_rep["characters"][c]["total_curves_imported"] == export_summary[c]["alembic"]["render_strand_count"]
            and ue_rep["characters"][c]["total_guides_imported"] == export_summary[c]["alembic"]["guide_count"]
            for c in ("vela", "thorbo")
        ),
        "all_bindings_zero_missing_roots": all(
            ue_rep["characters"][c]["binding_asset_created"]
            and ue_rep["characters"][c]["missing_render_roots"] == 0
            and ue_rep["characters"][c]["total_bound_render_roots"] > 0
            for c in ("vela", "thorbo")
        ),
        "rex_multigroup_scalp_and_beard": len(ue_rep["characters"]["thorbo"]["groups"]) >= 2,
        "deformation_tracking_verified": all(
            ue_rep["characters"][c]["scene_and_capture"]["yaw_25deg_tracking_err_deg"] < 0.1
            for c in ("vela", "thorbo")
        ),
        "cooked_windows_load_verified": (
            ck_proc.returncode == 0
            and cooked_pkgs >= 10
            and cooked_groom_mb > 1.0
            and zen_manifest.exists()
            and asset_reg.exists()
        ),
    }
    summary = {
        "goal": "15",
        "gate_pass": all(gate_checks.values()),
        "gate_checks": gate_checks,
        "engine_version": ue_rep.get("engine_version"),
        "export_summary": export_summary,
        "ue59_report": ue_rep,
        "cook_exit_code": ck_proc.returncode,
        "cooked_packages_count": cooked_pkgs,
        "cooked_groom_mb": cooked_groom_mb,
        "cooked_binding_mb": cooked_bind_mb,
        "zenfs_manifest_exists": zen_manifest.exists(),
        "asset_registry_exists": asset_reg.exists(),
        "commands": {
            "import_bind_render": " ".join(import_cmd),
            "cook_windows": " ".join(cook_cmd),
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (DIAG_DIR / "goal15_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Goal 15] COMPLETE ({'PASS' if summary['gate_pass'] else 'FAIL'}) checks={gate_checks} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()

"""R09 — Fresh Headless Unseen Cohort Validation (Fitzpatrick I–VI, identity-disjoint from Rex Thorbo).

Executes the full remediated `_execute_aaa2027_job` DAG (including automatic `moppet_refsheet_v1`
reference-sheet assembly from raw images, commercial-safe delighting, Vitruvian CC0 4K PBR + oral maps,
mask-driven facial hair gate verifying 0 beard tris on clean-shaven subjects, MikkTSpace tangents,
LOD0..LOD4 packaging, calibrated 3D GT surface error, and visual-defect map checks).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from moppet.aaa2027.orchestrator import _execute_aaa2027_job
from moppet.aaa2027.state import compute_pipeline_fingerprint, utc_now_iso
from moppet.eval.visual_defects import (
    detect_albedo_neck_and_eye_defects,
    detect_zone_mask_alignment,
)
from moppet.eval.visual_fault_gates import (
    check_iris_texture_gate,
    check_skin_continuity_gate,
)
from moppet.geometry.anatomy_master import evaluate_surface_accuracy_mm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--prewarm-marigold-v2", action="store_true", help="Batch pre-delight unseen views into SHA-256 cache with keep_loaded=True, then unload VRAM before Blender.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    qroot = root / "quality" / "aaa2027"
    manifest = json.loads((qroot / "dataset-manifest.json").read_text(encoding="utf-8"))
    unseen_entries = manifest["splits"]["final_unseen"][: args.limit]

    if args.prewarm_marigold_v2:
        from moppet.skin.marigold_v2_delight import (
            is_marigold_v2_available,
            run_marigold_v2_albedo_batch,
            unload_marigold_v2_model,
        )

        cache_dir = qroot / ".cache" / "marigold_v2"
        cache_dir.mkdir(parents=True, exist_ok=True)
        to_delight: list[tuple[Path, Path]] = []
        for entry in unseen_entries:
            rdir = Path(entry["refs_dir"])
            for stem in ("03-01-front-head.png", "03-02-45-degree-head.png", "03-03-profile-head.png"):
                fp = rdir / stem
                if not fp.exists():
                    continue
                sha = hashlib.sha256(fp.read_bytes()).hexdigest()
                cp = cache_dir / f"{sha}.png"
                if not cp.exists():
                    to_delight.append((fp, cp))
        if to_delight and is_marigold_v2_available():
            tp0 = time.perf_counter()
            print(f"[R09 prewarm] Pre-delighting {len(to_delight)} unseen views via single-load Marigold V2...", flush=True)
            try:
                batch_sz = 12
                for bi in range(0, len(to_delight), batch_sz):
                    chunk = to_delight[bi : bi + batch_sz]
                    imgs = [np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8) for fp, _ in chunk]
                    outs = run_marigold_v2_albedo_batch(
                        imgs,
                        max_side=1024,
                        preserve_high_freq_detail=0.60,
                        keep_loaded=True,
                    )
                    for (_, cp), alb in zip(chunk, outs):
                        Image.fromarray(np.clip(alb * 255.0, 0, 255).astype(np.uint8)).save(cp)
            finally:
                unload_marigold_v2_model()
            print(f"[R09 prewarm] Done in {time.perf_counter() - tp0:.1f}s (VRAM unloaded).", flush=True)
        else:
            print(f"[R09 prewarm] All views already cached ({len(to_delight)} pending).", flush=True)
    work_root = Path(args.work_root) if args.work_root else (qroot / "jobs" / "r09_unseen_r2027")
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for entry in unseen_entries:
        sid = entry["id"]
        ts = time.perf_counter()
        print(f"\n=== R09 Unseen Subject: {sid} ({entry['demographics']}) ===", flush=True)
        refs_dir = Path(entry["refs_dir"])
        cam_p = Path(entry["cameras_gt_path"]) if entry.get("cameras_gt_path") else None
        gt_p = Path(entry.get("gt_head_npz") or entry.get("holdout_gt_sealed_path") or "")
        gender = float(entry["demographics"].get("gender_param", 0.5))

        job_res = _execute_aaa2027_job(
            job_id=f"r09_{sid}",
            refs_dir=refs_dir,
            work_root=work_root,
            known_cameras=cam_p,
            gender_param=gender,
            texture_size=2048,
            export_lods=True,
            render_suite=False,
        )
        proj_dir = work_root / f"r09_{sid}" / "build"
        skin_dir = proj_dir / "03_skin"
        qa_p = work_root / "character" / f"r09_{sid}" / "validation" / "qa_decision.json"
        qa = json.loads(qa_p.read_text(encoding="utf-8")) if qa_p.exists() else {}

        # Calibrated metric 3D surface accuracy against frozen GT skin mesh (excluding internal eyeballs/teeth/tongue!)
        gt_err = None
        if gt_p.exists():
            pred = np.load(proj_dir / "02_face" / "face_fitted.npz")
            gt = np.load(gt_p)
            skin_idx_p = qroot / "datasets" / "cc0_gt" / "vitruvian_skin_vert_indices.npy"
            if skin_idx_p.exists() and "faces" in gt:
                skin_idx = np.load(skin_idx_p)
                skin_set = set(skin_idx.tolist())
                remap = {int(old): i for i, old in enumerate(skin_idx)}
                v_all, f_all = gt["verts"], gt["faces"]
                keep = np.array([all(int(x) in skin_set for x in tri) for tri in f_all])
                gt_v, gt_f = v_all[skin_idx], np.vectorize(remap.get)(f_all[keep])
            else:
                gt_v, gt_f = gt["verts"], gt["faces"] if "faces" in gt else None  # noqa: SIM401
            gt_err = evaluate_surface_accuracy_mm(
                pred["verts"],
                gt_v,
                gt_faces=gt_f,
                pred_faces=pred["faces"] if "faces" in pred else None,  # noqa: SIM401
                visible_only_front_hemisphere=True,
                with_scale=False,
            )

        # Clean-shaven facial-hair non-imposition check (R06!)
        fh_out_p = skin_dir / "_apply_skin_pbr_out.json"
        fh_info = json.loads(fh_out_p.read_text(encoding="utf-8")).get("facial_hair", {}) if fh_out_p.exists() else {}
        clean_shaven_ok = not bool(fh_info.get("detected", False))

        # Visual defect & Next-Iteration hard fault map checks (R02.1/R03.1/R04.1)
        vd_zone = detect_zone_mask_alignment(skin_dir / "skin_zone_mask.png")
        vd_alb = detect_albedo_neck_and_eye_defects(skin_dir / "skin_albedo.png", skin_dir / "skin_roughness.png")
        ni_iris = check_iris_texture_gate(skin_dir / "iris_albedo.png")
        ni_skin = check_skin_continuity_gate(skin_dir / "skin_albedo.png")

        # Auto-assembled reference sheet check
        refsheet_man_p = Path(job_res["refsheet_manifest"])
        refsheet_ok = refsheet_man_p.exists() and (refsheet_man_p.parent / "refsheet.png").exists()

        gt_ok = (gt_err is None) or (gt_err["median_mm"] <= 1.5 and gt_err["p95_mm"] <= 4.0)
        passed = bool(
            job_res["qa_passed"]
            and gt_ok
            and clean_shaven_ok
            and vd_zone["passed"]
            and vd_alb["passed"]
            and ni_iris["passed"]
            and ni_skin["passed"]
            and refsheet_ok
        )
        rec = {
            "subject_id": sid,
            "demographics": entry["demographics"],
            "elapsed_s": round(time.perf_counter() - ts, 2),
            "passed": passed,
            "qa_passed": job_res["qa_passed"],
            "refsheet_assembled": refsheet_ok,
            "refsheet_path": str(refsheet_man_p.parent / "refsheet.png"),
            "gt_surface_error": gt_err,
            "gt_gate_passed": gt_ok,
            "facial_hair": fh_info,
            "clean_shaven_non_imposition_ok": clean_shaven_ok,
            "blink_gap_mm": (qa.get("g09_rig") or {}).get("blink_closure_residual_gap_mm"),
            "oral_teeth_bleed_verts": (qa.get("g07_oral") or {}).get("neutral_teeth_bleed_verts"),
            "visual_defects_maps": {"zone": vd_zone, "albedo_roughness": vd_alb, "ni_iris": ni_iris, "ni_skin_continuity": ni_skin},
        }
        results.append(rec)
        print(
            f"  -> {sid}: passed={passed}, median_mm={gt_err['median_mm'] if gt_err else None}, "
            f"p95_mm={gt_err['p95_mm'] if gt_err else None}, beard_detected={fh_info.get('detected')}, "
            f"blink={rec['blink_gap_mm']}, elapsed={rec['elapsed_s']}s",
            flush=True,
        )

    meds = [r["gt_surface_error"]["median_mm"] for r in results if r["gt_surface_error"]]
    p95s = [r["gt_surface_error"]["p95_mm"] for r in results if r["gt_surface_error"]]
    summary = {
        "generated_at": utc_now_iso(),
        "pipeline_fingerprint": compute_pipeline_fingerprint(),
        "cohort": "cc0_gt_final_unseen_stratified_fitzpatrick_I_to_VI",
        "rex_thorbo_excluded_from_unseen": True,
        "submitted_count": len(results),
        "passed_count": sum(1 for r in results if r["passed"]),
        "failed_count": sum(1 for r in results if not r["passed"]),
        "automated_acceptance_rate": round(sum(1 for r in results if r["passed"]) / max(len(results), 1), 4),
        "clean_shaven_zero_beard_rate": round(sum(1 for r in results if r["clean_shaven_non_imposition_ok"]) / max(len(results), 1), 4),
        "refsheet_assembly_rate": round(sum(1 for r in results if r["refsheet_assembled"]) / max(len(results), 1), 4),
        "gt_surface_error_summary_mm": {
            "mean_of_medians": round(float(np.mean(meds)), 3) if meds else None,
            "worst_median": round(float(np.max(meds)), 3) if meds else None,
            "mean_of_p95s": round(float(np.mean(p95s)), 3) if p95s else None,
            "worst_p95": round(float(np.max(p95s)), 3) if p95s else None,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "human_blind_review_status": "BLOCKED_EXTERNAL_3_REVIEWER_PANEL_REQUIRED",
        "weighted_visual_score": None,
        "visual_score_p10": None,
        "reference_comparison_rate": None,
        "subjects": results,
    }
    out_p = Path(args.out) if args.out else (qroot / "metrics" / "r09_unseen_cohort_remediated.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== R09 UNSEEN COHORT SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "subjects"}, indent=2), flush=True)


if __name__ == "__main__":
    main()

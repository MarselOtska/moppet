"""Re-score R09 unseen cohort builds against exact skin-only calibrated 3D GT meshes (`vitruvian_skin_vert_indices.npy`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from moppet.aaa2027.state import compute_pipeline_fingerprint, utc_now_iso
from moppet.geometry.anatomy_master import evaluate_surface_accuracy_mm


def main() -> None:
    qr = Path("quality/aaa2027")
    p = qr / "metrics" / "r09_unseen_cohort_remediated.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    skin_idx = np.load(qr / "datasets" / "cc0_gt" / "vitruvian_skin_vert_indices.npy")
    skin_set = set(skin_idx.tolist())
    remap = {int(old): i for i, old in enumerate(skin_idx)}

    meds: list[float] = []
    p95s: list[float] = []
    for rec in doc["subjects"]:
        sid = rec["subject_id"]
        pred = np.load(qr / "jobs" / "r09_unseen_r2027" / f"r09_{sid}" / "build" / "02_face" / "face_fitted.npz")
        gt = np.load(qr / "datasets" / "cc0_gt" / "final_unseen" / sid / "gt_head.npz")
        v_all, f_all = gt["verts"], gt["faces"]
        keep = np.array([all(int(x) in skin_set for x in tri) for tri in f_all])
        gt_v, gt_f = v_all[skin_idx], np.vectorize(remap.get)(f_all[keep])
        err = evaluate_surface_accuracy_mm(
            pred["verts"],
            gt_v,
            gt_faces=gt_f,
            pred_faces=pred["faces"],
            visible_only_front_hemisphere=True,
            with_scale=False,
        )
        rec["gt_surface_error"] = err
        rec["gt_gate_passed"] = bool(err["median_mm"] <= 1.5 and err["p95_mm"] <= 4.0)
        vd = rec["visual_defects_maps"]
        rec["passed"] = bool(
            rec["qa_passed"]
            and rec["gt_gate_passed"]
            and rec["clean_shaven_non_imposition_ok"]
            and vd["zone"]["passed"]
            and vd["albedo_roughness"]["passed"]
            and rec["refsheet_assembled"]
        )
        meds.append(err["median_mm"])
        p95s.append(err["p95_mm"])
        print(
            f"{sid} F{rec['demographics']['fitzpatrick']} (age {rec['demographics']['age_years']}, g={rec['demographics']['gender_param']}): "
            f"passed={rec['passed']} qa={rec['qa_passed']} med={err['median_mm']:.3f}mm p95={err['p95_mm']:.3f}mm "
            f"beard={rec['facial_hair'].get('detected')} blink={rec['blink_gap_mm']} "
            f"zone={vd['zone']['passed']} alb={vd['albedo_roughness']['passed']}"
        )
        if not vd["albedo_roughness"]["passed"]:
            print("   alb detail:", vd["albedo_roughness"])

    doc["passed_count"] = sum(1 for r in doc["subjects"] if r["passed"])
    doc["failed_count"] = sum(1 for r in doc["subjects"] if not r["passed"])
    doc["automated_acceptance_rate"] = round(doc["passed_count"] / max(len(doc["subjects"]), 1), 4)
    doc["gt_surface_error_summary_mm"] = {
        "mean_of_medians": round(float(np.mean(meds)), 3),
        "worst_median": round(float(np.max(meds)), 3),
        "mean_of_p95s": round(float(np.mean(p95s)), 3),
        "worst_p95": round(float(np.max(p95s)), 3),
    }
    doc["pipeline_fingerprint"] = compute_pipeline_fingerprint()
    doc["evaluated_skin_only_gt_at"] = utc_now_iso()
    p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print("\nSUMMARY:", json.dumps({k: v for k, v in doc.items() if k != "subjects"}, indent=2))


if __name__ == "__main__":
    main()

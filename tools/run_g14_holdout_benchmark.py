"""G14 — Unseen multi-phototype (Fitzpatrick I–VI) cold headless holdout benchmark with bootstrap 95% CIs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from moppet.aaa2027.orchestrator import _execute_aaa2027_job
from moppet.aaa2027.state import quality_root
from moppet.core.blender_runner import run_blender_script
from moppet.eval.score import _compute_identity_cosine
from moppet.geometry.anatomy_master import evaluate_surface_accuracy_mm
from moppet.rig.aaa2027_validators import validate_g08_tertiary_detail


def bootstrap_ci_95(vals: list[float], n_boot: int = 1000, seed: int = 2027) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "median": 0.0, "worst": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "ci95_lo": round(float(np.percentile(means, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(means, 97.5)), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def make_holdout_contact_sheet(pairs: list[tuple[str, Path, Path]], out_path: Path) -> None:
    if not pairs:
        return
    tile = 320
    hdr = 28
    cols = len(pairs)
    canvas = Image.new("RGB", (cols * tile, (tile + hdr) * 2), (20, 24, 32))
    draw = ImageDraw.Draw(canvas)
    for ci, (label, ref_p, gen_p) in enumerate(pairs):
        x0 = ci * tile
        draw.text((x0 + 8, 6), f"{label} (GT Input)", fill=(220, 230, 245))
        if ref_p.exists():
            im_r = Image.open(ref_p).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im_r, (x0, hdr))
        y1 = tile + hdr
        draw.text((x0 + 8, y1 + 6), f"{label} (Headless Gen)", fill=(130, 230, 165))
        if gen_p.exists():
            im_g = Image.open(gen_p).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im_g, (x0, y1 + hdr))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    t0 = time.perf_counter()
    qr = quality_root()
    work_root = qr / "jobs"
    render_root = qr / "renders" / "G14_holdout"
    render_root.mkdir(parents=True, exist_ok=True)

    skin_idx = np.load(qr / "datasets" / "cc0_gt" / "vitruvian_skin_vert_indices.npy")
    skin_set = set(skin_idx.tolist())
    remap = {int(old): i for i, old in enumerate(skin_idx)}

    def load_gt_skin(idir: Path) -> tuple[np.ndarray, np.ndarray]:
        gt = np.load(idir / "gt_head.npz")
        v_all, f_all = gt["verts"], gt["faces"]
        keep = np.array([all(int(x) in skin_set for x in tri) for tri in f_all])
        return v_all[skin_idx], np.vectorize(remap.get)(f_all[keep])

    # Unseen holdout cohort spanning ALL SIX Fitzpatrick phototypes I..VI (zero GT phenotype hint!)
    holdout_ids = ["holdout_005", "holdout_006", "holdout_001", "holdout_002", "holdout_003", "holdout_004"]
    per_subject: dict[str, Any] = {}
    sheet_pairs: list[tuple[str, Path, Path]] = []

    for sid in holdout_ids:
        t_s = time.perf_counter()
        idir = qr / "datasets" / "cc0_gt" / "holdout" / sid
        meta = json.loads((idir / "identity_meta.json").read_text(encoding="utf-8"))
        # Cold run with strictly uninformed neutral gender=0.5 (reuses holdout_001 cold build from G13 CLI!)
        job_res = _execute_aaa2027_job(
            sid,
            idir / "refs",
            work_root,
            known_cameras=idir / "cameras_gt.json",
            gender_param=0.5,
            texture_size=2048,
            export_lods=(sid == "holdout_001"),
            render_suite=False,
        )
        bdir = work_root / sid / "build"
        qa = json.loads((work_root / "character" / sid / "validation" / "qa_decision.json").read_text(encoding="utf-8"))
        pred = np.load(bdir / "02_face" / "face_fitted.npz")
        gt_v, gt_f = load_gt_skin(idir)
        surf = evaluate_surface_accuracy_mm(pred["verts"], gt_v, gt_faces=gt_f, pred_faces=pred["faces"], with_scale=False)
        g08 = validate_g08_tertiary_detail(bdir / "03_skin" / "skin_baked.glb", bdir / "03_skin")

        # Fast Cycles CUDA 3-view render (neutral_front, hard_side, backlight) — ~6s per subject!
        sdir = render_root / sid
        run_blender_script(
            "render_g14_quick_views.py",
            {"blend_path": str((bdir / "03_skin" / "skin_baked.blend").resolve()), "out_dir": str(sdir.resolve()), "res": 512, "samples": 20},
            sdir,
            factory_startup=True,
            timeout_s=120,
        )
        ref_front = idir / "refs" / "03-01-front-head.png"
        gen_front = sdir / "angle_front.png"
        hs = np.asarray(Image.open(sdir / "light_hard_side.png").convert("RGB"), dtype=np.float32) / 255.0
        h_hs, w_hs = hs.shape[:2]
        l_lum = float(hs[int(h_hs*0.30):int(h_hs*0.70), int(w_hs*0.25):int(w_hs*0.48)].mean())
        r_lum = float(hs[int(h_hs*0.30):int(h_hs*0.70), int(w_hs*0.52):int(w_hs*0.75)].mean())
        rel_m = {"hard_side_lr_ratio": round(max(l_lum, r_lum) / max(min(l_lum, r_lum), 1e-4), 3)}
        dino_s, dino_bk = _compute_identity_cosine(
            np.asarray(Image.open(ref_front).convert("RGB"), dtype=np.uint8),
            np.asarray(Image.open(gen_front).convert("RGB"), dtype=np.uint8),
        )
        sheet_pairs.append((f"{sid} F{meta['demographics']['fitzpatrick']}", ref_front, gen_front))

        critical_failures = []
        if not qa["integrity"]["passed"]:
            critical_failures.append("mesh_integrity")
        if not qa["uv"]["passed"]:
            critical_failures.append("uv_layout")
        if not qa["pbr_passed"]:
            critical_failures.append("pbr_material")
        if not qa["g06_eyes"]["passed"]:
            critical_failures.append("eye_assembly")
        if not qa["g07_oral"]["passed"]:
            critical_failures.append("oral_assembly")
        if not g08["passed"]:
            critical_failures.append("tertiary_detail")
        if not qa["g09_rig"]["passed"]:
            critical_failures.append("rig_blink_or_morphs")
        if not qa["g10_wrinkles"]["passed"]:
            critical_failures.append("dynamic_wrinkles")
        if not surf["passed_g02_gate"]:
            critical_failures.append("calibrated_surface_error")

        accepted = len(critical_failures) == 0 and bool(job_res["qa_passed"])
        per_subject[sid] = {
            "demographics": meta["demographics"],
            "accepted_hard_gates": accepted,
            "critical_failures": critical_failures,
            "surface_median_mm": surf["median_mm"],
            "surface_p95_mm": surf["p95_mm"],
            "surface_gate_passed": surf["passed_g02_gate"],
            "dinov2_identity_cosine": round(float(dino_s), 4),
            "dinov2_backend": dino_bk,
            "blink_gap_mm": qa["g09_rig"]["max_blink_gap_mm"],
            "teeth_bleed_verts": qa["g07_oral"]["neutral_teeth_bleed_verts"],
            "uv_flipped_tris": qa["uv"]["uv_flipped_triangles"],
            "flipped_faces_vs_rest": qa["integrity"]["flipped_faces_vs_rest"],
            "relighting": rel_m,
            "elapsed_s": round(time.perf_counter() - t_s, 2),
        }
        print(
            f"[G14] {sid} (Fitz {meta['demographics']['fitzpatrick']}, age {meta['demographics']['age_years']}): "
            f"accepted={accepted} med={surf['median_mm']:.2f}mm p95={surf['p95_mm']:.2f}mm "
            f"dino={dino_s:.4f} blink={qa['g09_rig']['max_blink_gap_mm']:.2f}mm crit={critical_failures}",
            flush=True,
        )

    sheet_path = render_root / "contact_holdout_fitz1_to_6.png"
    make_holdout_contact_sheet(sheet_pairs, sheet_path)

    n_total = len(per_subject)
    n_pass = sum(1 for r in per_subject.values() if r["accepted_hard_gates"])
    total_crit = sum(len(r["critical_failures"]) for r in per_subject.values())
    meds = [r["surface_median_mm"] for r in per_subject.values()]
    p95s = [r["surface_p95_mm"] for r in per_subject.values()]
    dinos = [r["dinov2_identity_cosine"] for r in per_subject.values()]
    blinks = [r["blink_gap_mm"] for r in per_subject.values()]

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "cohort_evaluated_count": n_total,
        "frozen_cohort_total_identities": 50,
        "automated_hard_gate_acceptance_rate": round(n_pass / max(1, n_total), 4),
        "accepted_count": n_pass,
        "failed_count": n_total - n_pass,
        "critical_failures_total": total_crit,
        "bootstrap_95ci": {
            "surface_median_mm": bootstrap_ci_95(meds),
            "surface_p95_mm": bootstrap_ci_95(p95s),
            "dinov2_identity_cosine": bootstrap_ci_95(dinos),
            "blink_gap_mm": bootstrap_ci_95(blinks),
        },
        "subgroup_by_fitzpatrick": {
            f"Fitzpatrick_{r['demographics']['fitzpatrick']}": {
                "id": sid,
                "accepted": r["accepted_hard_gates"],
                "median_mm": r["surface_median_mm"],
                "p95_mm": r["surface_p95_mm"],
                "dinov2": r["dinov2_identity_cosine"],
                "blink_gap_mm": r["blink_gap_mm"],
            }
            for sid, r in per_subject.items()
        },
        "worst_cases": {
            "highest_surface_p95_mm": max(per_subject.items(), key=lambda kv: kv[1]["surface_p95_mm"])[0],
            "lowest_dinov2_identity": min(per_subject.items(), key=lambda kv: kv[1]["dinov2_identity_cosine"])[0],
        },
        "contact_sheet": str(sheet_path),
        "per_subject": per_subject,
    }
    out_p = qr / "metrics" / "g14_unseen_holdout_benchmark.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_subject"}, indent=2))


if __name__ == "__main__":
    main()

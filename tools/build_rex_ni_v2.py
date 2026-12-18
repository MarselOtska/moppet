"""Build Next-Iteration Delta Candidate `rex_thorbo_ni_v2` cleanly from original identity references I01-I11.

Strictly enforces the Next-Iteration Reference Hierarchy:
  - Uses ONLY original high-res user-supplied references I01-I11 (`eval/synthetic/subj_1003/refs/`).
  - Never uses synthetic S01-S06 turnaround sheets as conditioning inputs.
  - Preserves ALL previous golden assets (`rex_thorbo_ni_v1`, `rex_thorbo_r2027`, `rex_thorbo_aaa2027`) completely untouched.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from moppet.export.aaa2027_packager import export_runtime_lod_chain
from moppet.ingest.refsheet import assemble_reference_sheet
from moppet.pipeline import MoppetProject

SELECTED_REFS = [
    "01-master-headshot.png",            # I01
    "03-01-head-front.png",              # I02
    "03-02-head-45-degree.png",          # I03
    "03-03-head-profile.png",            # I04
    "03-04-head-3quarter-back.png",      # I05
    "03-05-head-back.png",               # I06
    "04-01-face-neutral.png",            # I07
    "06-04-left-eye.png",                # I08_EYE_L (true blue-gray iris macro)
    "06-05-right-eye.png",               # I09_EYE_R
    "04-08-face-eyes-closed.png",        # I10_BLINK (true eyelid skin tone)
    "06-06-teeth-and-mouth-interior.png", # I11_MOUTH
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-stage", default="ingest", choices=["ingest", "base", "fit_face", "skin"])
    args = ap.parse_args()
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    src_refs = root / "eval" / "synthetic" / "subj_1003" / "refs"
    stage_refs = root / "quality" / "next-iteration" / "conditioning" / "rex_thorbo_i01_i11_v2"
    proj_dir = root / "quality" / "aaa2027" / "golden-assets" / "rex_thorbo_ni_v2"

    stages = ["ingest", "base", "fit_face", "skin"]
    start_idx = stages.index(args.from_stage)
    if start_idx == 0:
        if stage_refs.exists():
            shutil.rmtree(stage_refs)
        stage_refs.mkdir(parents=True, exist_ok=True)
        for fname in SELECTED_REFS:
            sp = src_refs / fname
            if not sp.exists():
                raise FileNotFoundError(f"Missing mandatory original reference: {sp}")
            shutil.copy2(sp, stage_refs / fname)
        refsheet_dir = root / "quality" / "next-iteration" / "conditioning" / "rex_thorbo_refsheet_i01_i11_v2"
        assemble_reference_sheet(stage_refs, refsheet_dir, subject_id="rex_thorbo_i01_i11_v2")
        if proj_dir.exists():
            shutil.rmtree(proj_dir)
        proj = MoppetProject(proj_dir)
        proj.init_recipe(
            stage_refs,
            name="rex_thorbo_ni_v2",
            base={
                "adapter": "vitruvian_cc0_v1",
                "subdiv_level": 1,
                "phenotype": {"gender": 1.0},
                "include_3d_brows": True,
                "include_3d_lashes": True,
                "include_4layer_eyes": True,
            },
            face={
                "enable_nricp": False,
                "enable_diff_refine": True,
                "refine_steps": 160,
                "w_symmetry": 0.26,
                "anatomy_detail_strength": 0.42,
                "solve_profile_camera": True,
                "fit_neck_shoulders": True,
                "neck_tee_allowance_mm": 3.5,
                "enable_sculpt_cycles": False,
            },
            skin={
                "texture_size": 4096,
                "refine_masks_with_geometry": True,
                "enable_bald_finish": True,
                "symmetry_deshadow_strength": 0.85,
                "scalp_mottle_strength": 0.78,
                "detail_band_gains": [1.04, 1.01, 1.0, 1.0],
                "smooth_roughness_hairline": True,
                "bake_agx_grade": False,
                "macro_normal_strength": 0.24,
                "pore_normal_strength": 0.42,
                "enable_dynamic_wrinkles": True,
                "blink_lid_blend": 0.85,
                "brow_skin_suppression": 0.78,
                "sss_strength": 0.36,
            },
        )
    else:
        proj = MoppetProject(proj_dir)

    timings: dict[str, float] = {}
    for stage in stages[start_idx:]:
        ts = time.perf_counter()
        print(f"=== Running stage: {stage} ===", flush=True)
        proj.run_stage(stage)
        timings[stage] = round(time.perf_counter() - ts, 2)
        print(f"=== Completed {stage} in {timings[stage]}s ===", flush=True)

    ts = time.perf_counter()
    print("=== Exporting runtime LOD0..LOD4 chain ===", flush=True)
    lod_res = export_runtime_lod_chain(
        proj_dir / "03_skin" / "skin_baked.blend",
        proj_dir / "runtime",
        prefix="hero",
        material_extras_json=proj_dir / "03_skin" / "material_extras.json",
    )
    timings["lod_chain"] = round(time.perf_counter() - ts, 2)
    timings["total_s"] = round(time.perf_counter() - t0, 2)

    skin_rep = json.loads((proj_dir / "03_skin" / "skin_bake_report.json").read_text(encoding="utf-8"))
    summary = {
        "project_dir": str(proj_dir),
        "refs_dir": str(stage_refs),
        "conditioning_files": SELECTED_REFS,
        "timings_s": timings,
        "views_used": skin_rep.get("views_used"),
        "beard_decomp": skin_rep.get("beard_decomp"),
        "pbr_validation": skin_rep.get("pbr_validation"),
        "lod_gate_passed": lod_res.get("passed_g12_lod_gate"),
        "lods": {
            v.get("name", f"lod{i}"): {
                "tris": v.get("total_triangles"),
                "head_tris": v.get("head_neck_triangles"),
                "size_mb": v.get("file_size_mib"),
                "gpu_mib": v.get("estimated_resident_gpu_mib_bc7"),
            }
            for i, v in enumerate(lod_res.get("lods") or [])
        },
    }
    (proj_dir / "ni_v2_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

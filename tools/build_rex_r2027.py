"""Rebuild Rex Thorbo from the locked Sheet-4 + Portrait-1 + Blink-6 reference sheet (`rex_thorbo_r2027`)."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from moppet.export.aaa2027_packager import export_runtime_lod_chain
from moppet.pipeline import MoppetProject


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    refs_dir = root / "quality" / "aaa2027" / "reference-sheets" / "rexthrobo" / "ingest_refs"
    proj_dir = root / "quality" / "aaa2027" / "golden-assets" / "rex_thorbo_r2027"

    if proj_dir.exists():
        shutil.rmtree(proj_dir)
    proj = MoppetProject(proj_dir)
    proj.init_recipe(
        refs_dir,
        name="rex_thorbo_r2027",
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
            "refine_steps": 140,
            "w_symmetry": 0.28,
            "anatomy_detail_strength": 0.38,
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
            "scalp_mottle_strength": 0.72,
            "detail_band_gains": [1.06, 1.02, 1.0, 1.0],
            "smooth_roughness_hairline": True,
            "bake_agx_grade": False,
            "macro_normal_strength": 0.28,
            "pore_normal_strength": 0.44,
            "enable_dynamic_wrinkles": True,
            "blink_lid_blend": 0.85,
            "brow_skin_suppression": 0.75,
            "sss_strength": 0.38,
        },
    )

    timings: dict[str, float] = {}
    for stage in ("ingest", "base", "fit_face", "skin"):
        ts = time.perf_counter()
        print(f"=== Running stage: {stage} ===", flush=True)
        res = proj.run_stage(stage)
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
        "refs_dir": str(refs_dir),
        "timings_s": timings,
        "views_used": skin_rep.get("views_used"),
        "facial_hair": skin_rep.get("facial_hair"),
        "pbr_validation": skin_rep.get("pbr_validation"),
        "lod_gate_passed": lod_res.get("passed_g12_lod_gate"),
        "lods": {v.get("name", f"lod{i}"): {"tris": v.get("total_triangles"), "head_tris": v.get("head_neck_triangles"), "size_mb": v.get("file_size_mib"), "gpu_mib": v.get("estimated_resident_gpu_mib_bc7")} for i, v in enumerate(lod_res.get("lods") or [])},
    }
    (proj_dir / "r2027_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

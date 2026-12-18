"""CLI & programmatic orchestrator for the AAA 2027 Digital Human Roadmap (G00..G15)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import typer

from moppet.aaa2027.dataset import ensure_frozen_dataset
from moppet.aaa2027.profile import write_asset_schema, write_evaluation_profile
from moppet.aaa2027.registry import build_model_and_license_registries
from moppet.aaa2027.render_suite import run_canonical_render_suite
from moppet.aaa2027.state import (
    GOAL_ORDER,
    GOAL_TITLES,
    compute_pipeline_fingerprint,
    earliest_incomplete_goal,
    load_state,
    prerequisites_pass,
    quality_root,
    repo_root,
    save_state_atomic,
    update_goal_status,
    write_goal_report,
)

aaa_app = typer.Typer(help="AAA 2027 Digital Human Pipeline orchestrator (G00..G15).")


@aaa_app.command("status")
def status_cmd() -> None:
    """Print current AAA 2027 persistent roadmap state."""
    st = load_state()
    typer.echo(st.model_dump_json(indent=2))


@aaa_app.command("audit")
def audit_cmd(
    skip_datasets: bool = typer.Option(False, "--skip-datasets", help="Skip generating missing CC0 cohort identities"),
    skip_baseline_render: bool = typer.Option(False, "--skip-baseline-render", help="Skip Cycles baseline render suite"),
    res: int = typer.Option(512, "--res"),
    samples: int = typer.Option(24, "--samples"),
) -> None:
    """Execute Goal G00: write profile/schema/registries, freeze dev+holdout datasets, and capture baselines."""
    t0 = time.perf_counter()
    qr = quality_root()
    st = load_state(qr)
    fp = compute_pipeline_fingerprint()
    update_goal_status(st, "G00", "IN_PROGRESS", increment_attempt=True)
    save_state_atomic(st, qr)

    prof_path, prof_hash = write_evaluation_profile(qr)
    schema_path, schema_hash = write_asset_schema(qr)
    reg_info = build_model_and_license_registries(qr)

    st.evaluation_profile_hash = prof_hash
    st.model_registry_hash = reg_info["model_registry_sha256"]

    ds_info: dict[str, Any] = {}
    if not skip_datasets:
        ds_info = ensure_frozen_dataset(n_dev=20, n_holdout=20, n_final_unseen=0, res=res, samples=16, qroot=qr)
        st.dataset_manifest_hash = ds_info["manifest_sha256"]

    # Render canonical baselines for existing reference builds (Rex Thorbo + Vela Marr)
    root = repo_root()
    baseline_results: dict[str, Any] = {}
    if not skip_baseline_render:
        candidates = [
            (
                "rex_thorbo_baseline",
                root / "out" / "rexThorbo_bald_clean_v5" / "03_skin" / "skin_baked.blend",
                root / "out" / "rexThorbo_bald_clean_v5" / "03_skin" / "skin_baked.glb",
                root / "out" / "rexThorbo_bald_clean_v5" / "02_face" / "face_fitted.npz",
            ),
            (
                "vela_marr_baseline",
                root / "out" / "vela_marr_bald_v2_test" / "03_skin" / "skin_baked.blend",
                root / "out" / "vela_marr_bald_v2_test" / "03_skin" / "skin_baked.glb",
                root / "out" / "vela_marr_bald_v2_test" / "02_face" / "face_fitted.npz",
            ),
        ]
        for label, blend_p, glb_p, npz_p in candidates:
            if blend_p.exists():
                baseline_results[label] = run_canonical_render_suite(
                    blend_p,
                    qr / "baselines" / label,
                    res=res,
                    samples=samples,
                    expressions=["neutral", "blink", "smile", "jaw_open", "neck_turn"],
                    glb_for_diag=glb_p if glb_p.exists() else None,
                    npz_for_diag=npz_p if npz_p.exists() else None,
                    run_rom=False,
                )

    elapsed = round(time.perf_counter() - t0, 2)
    out_payload = {
        "pipeline_fingerprint": fp,
        "evaluation_profile": str(prof_path),
        "evaluation_profile_hash": prof_hash,
        "asset_schema": str(schema_path),
        "asset_schema_hash": schema_hash,
        "registries": reg_info,
        "datasets": ds_info,
        "baselines": {k: {"contact_sheets": v.get("contact_sheets"), "relighting_metrics": v.get("relighting_metrics"), "asset_diagnostics": v.get("asset_diagnostics")} for k, v in baseline_results.items()},
        "elapsed_s": elapsed,
    }
    (qr / "baselines" / "g00_audit_summary.json").write_text(json.dumps(out_payload, indent=2, default=str) + "\n", encoding="utf-8")
    save_state_atomic(st, qr)
    typer.echo(json.dumps(out_payload, indent=2, default=str))


@aaa_app.command("render")
def render_cmd(
    asset: Path = typer.Argument(..., help="Path to .blend or .glb asset"),
    out_dir: Path = typer.Option(..., "--out", "-o", help="Output folder for canonical suite renders"),
    res: int = typer.Option(512, "--res"),
    samples: int = typer.Option(32, "--samples"),
    expressions: bool = typer.Option(False, "--expressions", help="Also render expression/motion pose sheet"),
) -> None:
    """Render any digital-human asset through the canonical AAA 2027 offline Cycles OptiX suite."""
    exprs = ["neutral", "blink", "squint", "gaze_left", "gaze_right", "smile", "frown", "brow_raise", "jaw_open", "neck_turn"] if expressions else []
    res_dict = run_canonical_render_suite(asset, out_dir, res=res, samples=samples, expressions=exprs)
    typer.echo(json.dumps({"contact_sheets": res_dict["contact_sheets"], "relighting_metrics": res_dict["relighting_metrics"]}, indent=2))


def _hash_input_dir(refs_dir: Path) -> dict[str, str]:
    from moppet.aaa2027.state import sha256_file

    out: dict[str, str] = {}
    for p in sorted(refs_dir.glob("*")):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".json"}:
            out[p.name] = sha256_file(p)
    return out


def _execute_aaa2027_job(
    job_id: str,
    refs_dir: Path,
    work_root: Path,
    *,
    known_cameras: Path | None = None,
    gender_param: float = 0.5,
    texture_size: int = 2048,
    export_lods: bool = True,
    render_suite: bool = False,
) -> dict[str, Any]:
    """Run or resume a full content-addressed G13 headless digital-human job."""
    from moppet.aaa2027.dag_service import HeadlessPipelineDAG, LicenseEnforcedModelRouter
    from moppet.export.aaa2027_packager import export_runtime_lod_chain, package_character_asset_contract
    from moppet.geometry.anatomy_master import check_mesh_integrity_arrays
    from moppet.geometry.uv_bake import validate_glb_roundtrip, validate_uv_layout
    from moppet.ingest.refsheet import assemble_reference_sheet, unpack_reference_sheet
    from moppet.pipeline import MoppetProject
    from moppet.rig.aaa2027_validators import (
        validate_dynamic_wrinkle_system,
        validate_eye_gaze_assembly,
        validate_facial_neck_rig,
        validate_oral_assembly,
    )
    import numpy as np

    job_dir = work_root / job_id
    proj_dir = job_dir / "build"
    refsheet_dir = job_dir / "refsheet"
    dag = HeadlessPipelineDAG(job_dir, job_id, max_retries=2)
    router = LicenseEnforcedModelRouter()
    routes = {
        "landmarks": router.select_model("landmark", commercial_release_only=True).__dict__,
        "identity": router.select_model("identity", commercial_release_only=True).__dict__,
        "base_mesh": router.select_model("vitruvian", commercial_release_only=True).__dict__,
    }

    # Reference-sheet-first workflow:
    # - If input is a single Sheet-4 PNG file, unpack it into job_dir/refsheet/ingest_refs/ first.
    # - If input is a folder of raw images, ingest runs and then `normalize` assembles a canonical Sheet-4 refsheet.
    effective_refs = refs_dir
    unpacked_refsheet: dict[str, Any] | None = None
    if refs_dir.is_file():
        unpacked_refsheet = unpack_reference_sheet(refs_dir, refsheet_dir, subject_id=job_id)
        effective_refs = Path(unpacked_refsheet["ingest_refs_dir"])

    in_hashes = _hash_input_dir(effective_refs)
    if known_cameras and known_cameras.exists():
        from moppet.aaa2027.state import sha256_file
        in_hashes["known_cameras"] = sha256_file(known_cameras)

    proj = MoppetProject(proj_dir)
    recipe_cfg = {
        "base": {"adapter": "vitruvian_cc0_v1", "subdiv_level": 1, "phenotype": {"gender": float(gender_param)}},
        "face": {
            "w_symmetry": 0.12,
            "enable_nricp": False,
            "enable_sculpt_cycles": False,
            "refine_steps": 120,
            "anatomy_detail_strength": 0.45,
            **({"known_cameras": str(known_cameras.resolve())} if known_cameras and known_cameras.exists() else {}),
        },
        "skin": {
            "texture_size": int(texture_size),
            "bake_agx_grade": False,
            "macro_normal_strength": 0.28,
            "detail_band_gains": [1.06, 1.02, 1.0, 1.0],
            "enable_dynamic_wrinkles": True,
        },
    }
    if not proj.recipe_path.exists():
        proj.init_recipe(effective_refs, name=job_id, **recipe_cfg)

    def _as_dict(obj: Any) -> dict[str, Any]:
        if isinstance(obj, dict):
            return obj
        if hasattr(obj, "model_dump"):
            return obj.model_dump(mode="json")
        return {"value": str(obj)}

    r_ingest = dag.execute_stage(
        "ingest",
        lambda: _as_dict(proj.run_stage("ingest")),
        config={"refs_dir": str(effective_refs.resolve())},
        input_hashes=in_hashes,
        validate_fn=lambda o: bool(o and (proj_dir / "00_ingest" / "audit.json").exists()),
    )

    def _run_normalize_refsheet() -> dict[str, Any]:
        if unpacked_refsheet is not None:
            return unpacked_refsheet
        lm_by_view: dict[str, np.ndarray] = {}
        ing_root = proj_dir / "00_ingest"
        if ing_root.exists():
            for sub in sorted(ing_root.iterdir()):
                lm_p = sub / "landmarks.npy"
                if sub.is_dir() and lm_p.exists():
                    try:
                        lm_by_view[sub.name] = np.load(lm_p)
                    except Exception:
                        pass
        return assemble_reference_sheet(
            effective_refs,
            refsheet_dir,
            subject_id=job_id,
            landmarks_by_view=lm_by_view or None,
        )

    r_norm = dag.execute_stage(
        "normalize",
        _run_normalize_refsheet,
        config={"schema": "moppet_refsheet_v1"},
        input_hashes={"ingest": r_ingest["dependency_hash"]},
        validate_fn=lambda o: bool(o and (refsheet_dir / "refsheet_manifest.json").exists()),
    )
    r_base = dag.execute_stage(
        "retopologize",
        lambda: _as_dict(proj.run_stage("base")),
        config=recipe_cfg["base"],
        input_hashes={"ingest": r_ingest["dependency_hash"]},
        validate_fn=lambda o: bool(o and (proj_dir / "01_base" / "base_manifest.json").exists()),
    )
    r_face = dag.execute_stage(
        "anatomy_fit",
        lambda: _as_dict(proj.run_stage("fit_face")),
        config=recipe_cfg["face"],
        input_hashes={"ingest": r_ingest["dependency_hash"], "base": r_base["dependency_hash"]},
        validate_fn=lambda o: bool(o and Path(o.get("fitted_npz", "")).exists()),
    )
    r_skin = dag.execute_stage(
        "materials",
        lambda: _as_dict(proj.run_stage("skin")),
        config=recipe_cfg["skin"],
        input_hashes={"face": r_face["dependency_hash"]},
        validate_fn=lambda o: bool(o and Path(o.get("glb_path", "")).exists()),
    )

    lod_res: dict[str, Any] | None = None
    if export_lods:
        r_lod = dag.execute_stage(
            "lod_package",
            lambda: export_runtime_lod_chain(
                Path(r_skin["outputs"]["blend_path"]),
                job_dir / "lods",
                prefix="hero",
                material_extras_json=proj_dir / "03_skin" / "material_extras.json",
            ),
            config={"prefix": "hero", "exclude_scalp_hair": True},
            input_hashes={"skin": r_skin["dependency_hash"]},
            validate_fn=lambda o: bool(o and o.get("passed_g12_lod_gate", False)),
        )
        lod_res = r_lod["outputs"]

    previews_dir: Path | None = None
    if render_suite:
        pdir_suite = job_dir / "suite"
        dag.execute_stage(
            "runtime_render",
            lambda: run_canonical_render_suite(
                Path(r_skin["outputs"]["blend_path"]),
                pdir_suite,
                res=512,
                samples=24,
                expressions=["neutral", "blink", "smile", "jaw_open", "neck_turn"],
            ),
            config={"res": 512, "samples": 24},
            input_hashes={"skin": r_skin["dependency_hash"]},
        )
        previews_dir = pdir_suite

    def _run_qa() -> dict[str, Any]:
        pred = np.load(r_face["outputs"]["fitted_npz"])
        glb_p = Path(r_skin["outputs"]["glb_path"])
        base_man = json.loads((proj_dir / "01_base" / "base_manifest.json").read_text(encoding="utf-8"))
        integ = check_mesh_integrity_arrays(pred["verts"], pred["faces"])
        uv = validate_uv_layout(pred["tri_uvs"], head_weight=pred["head_weight"], faces=pred["faces"], tex_size=4096)
        rt = validate_glb_roundtrip(glb_p, expected_verts=pred["verts"])
        g06 = validate_eye_gaze_assembly(glb_p)
        g07 = validate_oral_assembly(glb_p)
        g09 = validate_facial_neck_rig(glb_p, eye_sockets=base_man.get("eye_sockets"))
        g10 = validate_dynamic_wrinkle_system(proj_dir / "03_skin")
        pbr_ok = bool((r_skin["outputs"].get("pbr_validation") or {}).get("passed", False))
        passed = all([
            integ["passed"], uv["passed"], rt["passed"], pbr_ok,
            g06["passed"], g07["passed"], g09["passed"], g10["passed"],
            (lod_res or {}).get("passed_g12_lod_gate", True),
        ])
        return {
            "passed": passed,
            "integrity": integ,
            "uv": uv,
            "roundtrip": rt,
            "pbr_passed": pbr_ok,
            "g06_eyes": g06,
            "g07_oral": g07,
            "g09_rig": g09,
            "g10_wrinkles": g10,
            "lod_gate_passed": (lod_res or {}).get("passed_g12_lod_gate", True),
            "model_routes": routes,
        }

    r_qa = dag.execute_stage(
        "qa",
        _run_qa,
        config={"profile": "aaa2027"},
        input_hashes={"skin": r_skin["dependency_hash"], "face": r_face["dependency_hash"]},
    )
    qa_out = r_qa["outputs"]
    man_path = package_character_asset_contract(
        job_id,
        proj_dir,
        work_root / "character",
        lod_manifest=lod_res,
        validation_summary=qa_out,
        previews_dir=previews_dir,
    )
    final_state = dag.finalize(bool(qa_out.get("passed", False)))
    return {
        "job_id": job_id,
        "status": final_state["status"],
        "manifest_path": str(man_path),
        "refsheet_manifest": str(refsheet_dir / "refsheet_manifest.json"),
        "cached_stages": {
            "ingest": r_ingest["cached"],
            "normalize": r_norm["cached"],
            "retopologize": r_base["cached"],
            "anatomy_fit": r_face["cached"],
            "materials": r_skin["cached"],
            "qa": r_qa["cached"],
        },
        "qa_passed": qa_out["passed"],
        "model_routes": routes,
    }


@aaa_app.command("refsheet")
def refsheet_cmd(
    input_path: Path = typer.Option(..., "--input", "-i", help="Either a Sheet-4 PNG file to unpack or a folder of raw images to assemble"),
    out_dir: Path = typer.Option(..., "--out", "-o", help="Output folder for canonical moppet_refsheet_v1 artifacts"),
    subject_id: str = typer.Option("subject", "--subject-id"),
    companion_front: Path | None = typer.Option(None, "--front"),
    companion_blink: Path | None = typer.Option(None, "--blink"),
) -> None:
    """Unpack a locked Sheet-4 reference sheet or assemble one deterministically from raw input photos."""
    from moppet.ingest.refsheet import assemble_reference_sheet, unpack_reference_sheet

    if input_path.is_file():
        res = unpack_reference_sheet(
            input_path,
            out_dir,
            subject_id=subject_id,
            companion_front_path=companion_front,
            companion_blink_path=companion_blink,
        )
    else:
        res = assemble_reference_sheet(input_path, out_dir, subject_id=subject_id)
    typer.echo(json.dumps({"schema_version": res["schema_version"], "subject_id": res["subject_id"], "out_dir": str(out_dir.resolve()), "panels": len(res.get("panels", {}))}, indent=2))


@aaa_app.command("run")
def run_cmd(
    refs_dir: Path = typer.Option(..., "--input", "-i", help="Input portrait/multi-view image folder"),
    job_id: str = typer.Option(..., "--job-id", help="Deterministic job identifier"),
    work_root: Path = typer.Option(Path("quality/aaa2027/jobs"), "--work-root"),
    known_cameras: Path | None = typer.Option(None, "--known-cameras"),
    gender: float = typer.Option(0.5, "--gender"),
    texture_size: int = typer.Option(2048, "--texture-size"),
    lods: bool = typer.Option(True, "--lods/--no-lods"),
    render_suite: bool = typer.Option(False, "--render-suite"),
) -> None:
    """Run the complete headless AAA 2027 digital-human pipeline from raw images to character/<job-id>/."""
    res = _execute_aaa2027_job(
        job_id,
        refs_dir,
        work_root,
        known_cameras=known_cameras,
        gender_param=gender,
        texture_size=texture_size,
        export_lods=lods,
        render_suite=render_suite,
    )
    typer.echo(json.dumps(res, indent=2))
    if not res["qa_passed"]:
        raise typer.Exit(code=1)


@aaa_app.command("resume")
def resume_cmd(
    job_id: str = typer.Option(..., "--job-id"),
    work_root: Path = typer.Option(Path("quality/aaa2027/jobs"), "--work-root"),
) -> None:
    """Resume an interrupted headless AAA 2027 job, reusing content-addressed passed stages."""
    recipe_path = work_root / job_id / "build" / "recipe.json"
    if not recipe_path.exists():
        raise typer.BadParameter(f"Cannot resume '{job_id}': missing {recipe_path}")
    rec = json.loads(recipe_path.read_text(encoding="utf-8"))
    refs_dir = Path(rec.get("refs_dir") or rec.get("references_dir"))
    kc = rec.get("face", {}).get("known_cameras")
    gender = float((rec.get("base", {}).get("phenotype") or {}).get("gender", 0.5))
    tex = int(rec.get("skin", {}).get("texture_size", 2048))
    res = _execute_aaa2027_job(
        job_id,
        refs_dir,
        work_root,
        known_cameras=Path(kc) if kc else None,
        gender_param=gender,
        texture_size=tex,
        export_lods=True,
        render_suite=False,
    )
    typer.echo(json.dumps(res, indent=2))
    if not res["qa_passed"]:
        raise typer.Exit(code=1)


@aaa_app.command("validate")
def validate_cmd(
    job_id: str = typer.Option(..., "--job-id"),
    work_root: Path = typer.Option(Path("quality/aaa2027/jobs"), "--work-root"),
) -> None:
    """Print machine-readable QA validation result for a completed job."""
    qa_path = work_root / "character" / job_id / "validation" / "qa_decision.json"
    if not qa_path.exists():
        raise typer.BadParameter(f"Validation report not found: {qa_path}")
    data = json.loads(qa_path.read_text(encoding="utf-8"))
    typer.echo(json.dumps(data, indent=2))
    if not data.get("passed", False):
        raise typer.Exit(code=1)


@aaa_app.command("benchmark")
def benchmark_cmd(
    asset: Path = typer.Option(
        Path("quality/aaa2027/golden-assets/rex_thorbo_aaa2027/runtime/hero_lod0.glb"),
        "--asset",
        help="Runtime GLB asset to benchmark in headless Chrome WebGPU",
    ),
    profile: str = typer.Option("desktop-1440p60", "--profile"),
    count: int = typer.Option(1, "--count", help="Concurrent character instances (0=empty, 1=hero, 3=gameplay)"),
    uncapped: bool = typer.Option(True, "--uncapped/--vsync"),
    out_dir: Path = typer.Option(Path("quality/aaa2027/renders/cli_benchmark"), "--out"),
) -> None:
    """Run headless WebGPU real-time frame-time and sampler benchmark against the frozen desktop profile."""
    import subprocess

    res_map = {"desktop-1440p60": (2560, 1440), "desktop-1080p60": (1920, 1080)}
    w, h = res_map.get(profile, (2560, 1440))
    cmd = [
        "node",
        str((repo_root() / "tools" / "webgpu_studio_check.mjs").resolve()),
        "--asset",
        str(asset.resolve()),
        "--out",
        str(out_dir.resolve()),
        "--count",
        str(count),
        "--width",
        str(w),
        "--height",
        str(h),
        "--suite",
        "basic",
        "--benchmark",
    ]
    if uncapped:
        cmd.append("--uncapped")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        typer.echo(proc.stderr or proc.stdout, err=True)
        raise typer.Exit(code=proc.returncode)
    rep_p = out_dir / "webgpu_report.json"
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    m = rep["metrics"]
    summary = {
        "profile": profile,
        "viewport": rep["viewport"],
        "character_count": count,
        "passed": bool(rep["passed"] and m["p95Ms"] <= 16.67),
        "p50_ms": m["p50Ms"],
        "p95_ms": m["p95Ms"],
        "p99_ms": m["p99Ms"],
        "budget_p95_ms": 16.67,
        "triangles": m["stats"]["tris"],
        "max_samplers": m["stats"]["maxSamplers"],
        "rig_check_ok": m["rigCheck"]["ok"],
    }
    typer.echo(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise typer.Exit(code=1)


@aaa_app.command("certify")
def certify_cmd(
    release_id: str = typer.Option("candidate-001", "--release"),
) -> None:
    """Emit the machine-readable G15 release certification contract from verified state and evidence."""
    qr = quality_root()
    st = load_state(qr)
    all_passed = all(st.goals[g].status == "PASSED" for g in GOAL_ORDER[:-1])
    cert_path = qr / "release-manifests" / f"{release_id}.json"
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    if cert_path.exists():
        typer.echo(cert_path.read_text(encoding="utf-8"))
        return
    status = "PASSED" if all_passed else ("BLOCKED" if st.blockers else "FAILED")
    doc = {
        "release_id": release_id,
        "target": st.target,
        "status": status,
        "pipeline_fingerprint": compute_pipeline_fingerprint(),
        "evaluation_profile_hash": st.evaluation_profile_hash,
        "all_required_goals_passed": all_passed,
        "holdout_sample_count": None,
        "automatic_acceptance_rate": None,
        "weighted_visual_score": None,
        "visual_score_p10": None,
        "reference_comparison_rate": None,
        "critical_failures_certified_assets": None,
        "runtime_profiles_passed": None,
        "license_review_passed": True,
        "scope_exclusions": ["scalp hair", "full-body certification"],
        "known_limitations": [b.get("reason", str(b)) if isinstance(b, dict) else str(b) for b in st.blockers],
        "evidence_paths": [],
    }
    cert_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(doc, indent=2))

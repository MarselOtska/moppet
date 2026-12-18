"""Typer CLI for moppet."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from moppet.base.manifest import DEFAULT_REGISTRY
import moppet.base.mpfb2_hd_adapter  # noqa: F401
import moppet.base.vitruvian_cc0_adapter  # noqa: F401
from moppet.base.species_registry import DEFAULT_SPECIES_REGISTRY
from moppet.core.gpu_guard import get_gpu_status
from moppet.core.paths import (
    find_blender,
    find_direct3d_v3_models,
    find_jolteon_gpu,
    find_mediapipe_face_model,
    find_shared_models_dir,
    find_workbench_dir,
)
from moppet.core.rust_accel import rust_status
from moppet.aaa2027.orchestrator import aaa_app
from moppet.hair.benchmark_cli import hairbench_app
from moppet.pipeline import MoppetProject

app = typer.Typer(help="moppet: Agentic realistic character creation engine.")
app.add_typer(aaa_app, name="aaa2027")
app.add_typer(hairbench_app, name="hairbench")


@app.command()
def doctor() -> None:
    """Check Blender, GPU, ComfyUI queue, local shared models, Workbench, and adapters."""
    gpu = get_gpu_status()
    info = {
        "blender": str(find_blender() or "NOT FOUND"),
        "mediapipe_model": str(find_mediapipe_face_model() or "NOT FOUND"),
        "shared_models": str(find_shared_models_dir() or "NOT FOUND"),
        "direct3d_v3_models": {k: str(v) for k, v in find_direct3d_v3_models().items()},
        "workbench": str(find_workbench_dir() or "NOT FOUND"),
        "jolteon": str(find_jolteon_gpu() or "NOT FOUND"),
        "adapters": DEFAULT_REGISTRY.list_adapters(),
        "species_tiers": [getattr(p.tier, "value", str(p.tier)) for p in DEFAULT_SPECIES_REGISTRY.list_profiles()],
        "rust_core": rust_status(),
        "cuda_available": gpu.cuda_available,
        "vram_free_mb": gpu.vram_free_mb,
        "vram_total_mb": gpu.vram_total_mb,
        "comfy_busy": gpu.comfy_busy,
    }
    typer.echo(json.dumps(info, indent=2))


@app.command()
def init(
    project_dir: Path = typer.Argument(..., help="Directory for character build artifacts"),
    refs_dir: Path = typer.Argument(..., help="Folder containing reference images"),
    name: str = typer.Option("character", "--name", "-n"),
    source_blend: Path | None = typer.Option(None, "--source-blend", help="Optional prebuilt MPFB2 .blend seed"),
    coarse_target: Path | None = typer.Option(None, "--coarse-target", help="Optional MIT Pixal3D/TRELLIS.2 head .glb"),
    ref_edit_model: str = typer.Option(
        "nano_banana",
        "--ref-edit-model",
        help="Pluggable reference-alignment model: nano_banana | moss | gpt_image_2_6 | custom_comfy (Qwen 2.1 disabled)",
    ),
) -> None:
    """Initialize a new moppet character recipe."""
    from moppet.priors.ref_align import validate_ref_edit_backend

    backend = validate_ref_edit_backend(ref_edit_model)
    proj = MoppetProject(project_dir)
    overrides: dict = {"hair": {"ref_edit_model": backend}}
    if source_blend is not None:
        overrides["base"] = {"source_blend_path": str(source_blend.resolve())}
    if coarse_target is not None:
        overrides["face"] = {"coarse_target_mesh": str(coarse_target.resolve())}
    recipe = proj.init_recipe(refs_dir, name=name, **overrides)
    typer.echo(f"Initialized {proj.recipe_path} for '{recipe.name}' (ref_edit_model={backend})")


@app.command("models")
def models_cmd() -> None:
    """List pluggable reference-alignment & 3D hair shell models (CLI & Workbench picker metadata)."""
    from moppet.priors.ref_align import list_ref_edit_models

    typer.echo(
        json.dumps(
            {
                "ref_edit_models": list_ref_edit_models(),
                "hair_shell_models": [
                    {
                        "id": "pixal3d",
                        "label": "Pixal3D Multi-View (Local ComfyUI)",
                        "license": "MIT (Approved)",
                        "commercial_ok": True,
                        "local": True,
                    },
                    {
                        "id": "omega_hair_hull",
                        "label": "Omega_hair 128^3 Visual Hull (Built-in)",
                        "license": "MIT",
                        "commercial_ok": True,
                        "local": True,
                    },
                ],
                "disabled_models": [
                    {"id": "qwen_image_2_1", "reason": "Non-commercial license as-is (retired)."}
                ],
            },
            indent=2,
        )
    )


@app.command()
def build(
    project_dir: Path = typer.Argument(...),
    from_stage: str = typer.Option("ingest", "--from"),
    to_stage: str = typer.Option("eval", "--to"),
    cpu_only: bool = typer.Option(False, "--cpu-only", help="Skip CUDA Marigold and use deterministic CPU fallback"),
    gpu_policy: str = typer.Option("fail_fast", "--gpu-policy"),
    pipe: str = typer.Option("standard", "--pipe", help="face-fit pipe: standard | deterministic (see README, Pipes)"),
) -> None:
    """Run one or more moppet stages."""
    from moppet.pipeline import set_fit_pipe

    set_fit_pipe(pipe)
    proj = MoppetProject(project_dir)
    res = proj.build(from_stage=from_stage, to_stage=to_stage, use_gpu_marigold=not cpu_only, gpu_policy=gpu_policy)
    typer.echo(json.dumps({"completed": list(res.keys())}, indent=2))


@app.command()
def deliver(
    project_dir: Path = typer.Argument(...),
    out_dir: Path | None = typer.Option(None, "--out"),
    frames: int = typer.Option(24, "--frames"),
) -> None:
    """Write the per-subject deliverables of a finished build: glb + FBX + USD exports, turntable (gif + contact sheet), overlay/silhouette-error heatmaps, metrics JSON."""
    import sys
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "eval"))
    import make_deliverables
    make_deliverables.main(str(project_dir), str(out_dir) if out_dir else None, frames=frames)


@app.command()
def refine(
    project_dir: Path = typer.Argument(...),
    section: str = typer.Argument(..., help="Recipe section: base | face | skin | hair"),
    patch_json: str | None = typer.Argument(None, help="JSON object or @path/to/patch.json"),
    set_kv: list[str] = typer.Option([], "--set", "-s", help="Key=value overrides (PowerShell-safe)"),
    rebuild: bool = typer.Option(True, "--rebuild/--no-rebuild"),
) -> None:
    """Apply semantic parameter updates and rebuild from the affected stage through eval."""
    proj = MoppetProject(project_dir)
    updates: dict = {}
    if patch_json:
        if patch_json.startswith("@"):
            updates.update(json.loads(Path(patch_json[1:]).read_text(encoding="utf-8")))
        else:
            updates.update(json.loads(patch_json))
    for item in set_kv:
        if "=" not in item:
            raise typer.BadParameter(f"Expected key=value, got '{item}'")
        k, v = item.split("=", 1)
        try:
            updates[k.strip()] = json.loads(v)
        except Exception:
            updates[k.strip()] = v
    proj.patch_recipe(section, updates)
    stage_map = {"base": "base", "face": "fit_face", "skin": "skin", "hair": "hair"}
    if rebuild:
        res = proj.build(from_stage=stage_map[section], to_stage="eval")
        typer.echo(json.dumps({"refined": section, "rebuilt": list(res.keys())}, indent=2))
    else:
        typer.echo(json.dumps({"refined": section, "rebuilt": []}, indent=2))


@app.command("morphs")
def morphs_cmd(
    query: str | None = typer.Option(None, "--query", "-q", help="Substring search filter"),
    category: str | None = typer.Option(None, "--category", "-c", help="Category filter"),
) -> None:
    """List and search the CC0 Vitruvian parametric morph bank."""
    from moppet.base.morph_bank import discover_vitruvian_morphs

    bank = discover_vitruvian_morphs()
    matches = bank.search(query=query, category=category)
    typer.echo(
        json.dumps(
            {
                "total_morphs": len(bank),
                "matched": len(matches),
                "categories": bank.category_counts(),
                "sample": [
                    {"name": e.name, "category": e.category, "min": e.min_val, "max": e.max_val}
                    for e in matches[:40]
                ],
            },
            indent=2,
        )
    )


@app.command("lipsync")
def lipsync_cmd(
    out_json: Path = typer.Argument(..., help="Output path for generated ARKit-52 + 15-viseme lip-sync JSON"),
    transcript: str | None = typer.Option(None, "--transcript", "-t", help="Optional spoken transcript text"),
    audio: Path | None = typer.Option(None, "--audio", "-a", help="Optional WAV audio file"),
    fps: float = typer.Option(30.0, "--fps"),
) -> None:
    """Generate a co-articulated diphone 15-viseme + ARKit-52 lip-sync animation track."""
    from moppet.anim.lipsync import generate_lipsync_track

    if audio is not None and not audio.exists():
        raise typer.BadParameter(f"Audio file does not exist: {audio}")
    if audio is None and not (transcript and transcript.strip()):
        raise typer.BadParameter("Provide --audio <wav> and/or --transcript <text>.")

    track = generate_lipsync_track(audio_path=audio, transcript=transcript or "", fps=fps)
    track.save_json(out_json)
    typer.echo(
        json.dumps(
            {
                "out_json": str(out_json.resolve()),
                "duration_s": round(track.duration_s, 3),
                "n_frames": track.n_frames,
                "fps": track.fps,
                "n_segments": len(track.segments),
                "backend": getattr(track, "backend", "unknown"),
            },
            indent=2,
        )
    )


@app.command("species")
def species_cmd() -> None:
    """List supported 4-tier species profiles in the clean-room species registry."""
    profiles = [p.to_dict() for p in DEFAULT_SPECIES_REGISTRY.list_profiles()]
    typer.echo(json.dumps({"profiles": profiles}, indent=2))


@app.command("render-passes")
def render_passes_cmd(
    project_dir: Path = typer.Argument(..., help="Character project directory"),
    out_dir: Path | None = typer.Option(None, "--out"),
    res: int = typer.Option(512, "--res"),
) -> None:
    """Render aligned ControlNet multi-pass sheets (beauty, normal, depth16, canny, openpose, material_id)."""
    import numpy as np
    import trimesh
    from moppet.eval.render_passes import default_turnaround_cameras, render_multipass_cpu

    proj = MoppetProject(project_dir)
    glb = proj.hair_dir / "character_final.glb"
    if not glb.exists():
        glb = proj.skin_dir / "skin_baked.glb"
    if not glb.exists():
        raise typer.BadParameter(f"No exported character GLB found in {project_dir}")

    scene = trimesh.load(str(glb))
    verts_l, faces_l, off = [], [], 0
    geoms = list(scene.geometry.values()) if hasattr(scene, "geometry") else [scene]
    for g in geoms:
        v = np.asarray(g.vertices, dtype=np.float32)
        v_zup = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
        f = np.asarray(g.faces, dtype=np.uint32) + np.uint32(off)
        verts_l.append(v_zup)
        faces_l.append(f)
        off += len(v_zup)
    verts = np.concatenate(verts_l, axis=0)
    faces = np.concatenate(faces_l, axis=0)
    cams = default_turnaround_cameras(verts, res=(res, res))
    target_out = out_dir if out_dir is not None else (proj.root / "06_deliver" / "render_passes")
    manifest = render_multipass_cpu(verts, faces, cams, target_out, res=(res, res))
    typer.echo(json.dumps({"manifest_path": manifest["manifest_path"], "views": list(manifest["views"].keys())}, indent=2))


@app.command("export-lod")
def export_lod_cmd(
    project_dir: Path = typer.Argument(..., help="Character project directory"),
    role: str = typer.Option("hero", "--role", help="cinematic | hero | multiplayer | crowd"),
    autosetup: bool = typer.Option(True, "--autosetup/--no-autosetup"),
) -> None:
    """Export Role LOD metadata sidecar (`character.moppet.json`) and Blender/UE5/Unity Auto-Setup scripts."""
    from moppet.export.engine_autosetup import generate_all_autosetup_scripts
    from moppet.export.lod_baker import write_moppet_sidecar

    proj = MoppetProject(project_dir)
    recipe = proj.load_recipe()
    species_tier = "humanoid"
    if (proj.base_dir / "base_manifest.json").exists():
        try:
            manifest = proj.load_manifest()
            species_tier = str(getattr(manifest, "species_tier", "humanoid") or "humanoid")
        except Exception:
            pass
    out_dir = proj.root / "06_deliver"
    out_dir.mkdir(parents=True, exist_ok=True)
    sidecar = write_moppet_sidecar(
        out_dir / "character.moppet.json",
        recipe.name,
        role=role,
        species_tier=species_tier,
    )
    scripts = generate_all_autosetup_scripts(sidecar, out_dir / "autosetup") if autosetup else {}
    typer.echo(
        json.dumps(
            {"sidecar": str(sidecar), "autosetup_scripts": {k: str(v) for k, v in scripts.items()}},
            indent=2,
        )
    )


@app.command("studio-bald")
def studio_bald_cmd(
    project_dir: Path = typer.Argument(..., help="Character project directory (completed through Stage 3 `skin`)"),
    res: int = typer.Option(768, "--res", help="Render width/height in pixels"),
    samples: int = typer.Option(64, "--samples", help="Cycles GPU path-tracing samples"),
    solve_lights: bool = typer.Option(False, "--solve-lights", help="Solve 7-light softbox energies + per-view exposure via AgX LUT"),
    torso_scan: bool = typer.Option(False, "--torso-scan", help="Scan render-only torso yaw on Profile view against hair-free lower silhouette"),
    rig_follow_camera: bool = typer.Option(False, "--rig-follow-camera", help="Rotate 7-light rig with camera azimuth (turntable reference packs)"),
    rig_mirror: bool = typer.Option(False, "--rig-mirror", help="Mirror key light to camera-left when --rig-follow-camera is enabled"),
    tee: bool = typer.Option(True, "--tee/--no-tee", help="Fit charcoal studio crew-neck tee"),
    reuse_back_cam: bool = typer.Option(False, "--reuse-back-cam", help="Reuse existing 03_skin/back_cam_calibrated.json"),
    tag: str = typer.Option("", "--tag", help="Optional filename suffix tag so QA passes do not overwrite prior sheets"),
) -> None:
    """Calibrate Back camera, render Cycles OptiX bare-head turnaround + View-Z depth, and stitch bald QA parity sheet."""
    from moppet.eval.studio_bald import run_studio_bald_pass

    res_dict = run_studio_bald_pass(
        project_dir,
        res=res,
        samples=samples,
        solve_lights=solve_lights,
        torso_scan=torso_scan,
        rig_follow_camera=rig_follow_camera if rig_follow_camera else None,
        rig_mirror=rig_mirror if rig_mirror else None,
        tee=tee,
        reuse_back_cam=reuse_back_cam,
        tag=tag,
    )
    typer.echo(json.dumps(res_dict["qa"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    app()

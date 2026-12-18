"""G12 / G13 — Multi-LOD GLB exporter, runtime memory estimator, and canonical `character/<job-id>/` asset packager."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from moppet.aaa2027.state import (
    compute_pipeline_fingerprint,
    sha256_file,
    utc_now_iso,
)
from moppet.core.blender_runner import run_blender_script
from moppet.core.mesh_io import patch_glb_moppet_materials


def export_runtime_lod_chain(
    skin_blend: Path,
    out_dir: Path,
    *,
    prefix: str = "hero",
    material_extras_json: Path | None = None,
    exclude_scalp_hair: bool = True,
    v4_finalize: bool = True,
) -> dict[str, Any]:
    """Export LOD0..LOD4 progressive runtime GLBs and restore `extras.moppet` onto LOD0..LOD2.

    With `v4_finalize` (default) the Plan V4 A02/A04 geometric pass (runtime_finalize) then runs on
    every exported LOD that has a skinned body: rest and per-target skin crossings, and eyelid targets
    solved against the globe. LODs without facial targets are left as exported."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_blender_script(
        "export_lod_chain.py",
        {
            "in_blend": str(Path(skin_blend).resolve()),
            "out_dir": str(out_dir),
            "prefix": prefix,
            "exclude_scalp_hair": exclude_scalp_hair,
        },
        out_dir,
        factory_startup=True,
        timeout_s=360,
    )
    payload = res.payload
    lods = payload.get("lods", [])

    # Restore moppet shader sidecars/aux maps onto LOD0..LOD2 (LOD3/LOD4 use lean portable PBR fallback!)
    if material_extras_json and material_extras_json.exists():
        me_doc = json.loads(material_extras_json.read_text(encoding="utf-8"))
        mat_extras = me_doc.get("mat_extras") or {}
        aux_imgs = {
            slot: {k: Path(v) for k, v in imgs.items() if Path(v).exists()}
            for slot, imgs in (me_doc.get("aux_images") or {}).items()
        }
        for rec in lods:
            if rec["lod"] <= 2 and Path(rec["glb_path"]).exists():
                patch_glb_moppet_materials(
                    Path(rec["glb_path"]),
                    Path(rec["glb_path"]),
                    mat_extras,
                    aux_images=aux_imgs if rec["lod"] <= 1 else None,
                )
                rec["file_size_mib"] = round(Path(rec["glb_path"]).stat().st_size / (1024.0 * 1024.0), 3)

    v4_report: dict[str, Any] | None = None
    if v4_finalize and lods:
        import time as _time

        from moppet.aaa2027.v4.runtime_finalize import finalize_glb

        t0 = _time.perf_counter()
        v4_report = {}
        for rec in lods:
            p = Path(rec["glb_path"])
            if p.exists():
                v4_report[p.name] = finalize_glb(p)
                rec["file_size_mib"] = round(p.stat().st_size / (1024.0 * 1024.0), 3)
        v4_report["seconds"] = round(_time.perf_counter() - t0, 1)
        (out_dir / "v4_finalize_report.json").write_text(json.dumps(v4_report, indent=1, default=str) + "\n", encoding="utf-8")

    # Verify strictly declining triangle counts & resident GPU memory <= 256 MiB hero budget
    tris_seq = [int(r["total_triangles"]) for r in lods]
    monotonic_tris = all(tris_seq[i] > tris_seq[i + 1] for i in range(len(tris_seq) - 1)) if len(tris_seq) >= 2 else False
    lod0_mem = float(lods[0]["estimated_resident_gpu_mib_bc7"]) if lods else 999.0
    passed = bool(len(lods) == 5 and monotonic_tris and lod0_mem <= 256.0)

    manifest = {
        "schema_version": "aaa2027.lods.v1",
        "generated_at": utc_now_iso(),
        "lods": lods,
        "hysteresis_margin": 0.04,
        "monotonic_triangle_decline": monotonic_tris,
        "lod0_resident_gpu_mib": lod0_mem,
        "hero_budget_mib": 256.0,
        "passed_g12_lod_gate": passed,
        "v4_finalize": ({"seconds": v4_report["seconds"], "report": "v4_finalize_report.json"} if v4_report else None),
    }
    (out_dir / "lod_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def package_character_asset_contract(
    job_id: str,
    project_dir: Path,
    dest_root: Path,
    *,
    lod_manifest: dict[str, Any] | None = None,
    validation_summary: dict[str, Any] | None = None,
    previews_dir: Path | None = None,
    licenses: list[str] | None = None,
) -> Path:
    """Assemble the canonical G13 `character/<job-id>/` production asset contract directory."""
    pdir = Path(project_dir).resolve()
    cdir = Path(dest_root).resolve() / job_id
    for sub in ("source", "master", "materials", "geometry", "rig", "runtime", "previews", "validation"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    # 1. Protected source provenance pointer only (never copy raw biometric imagery into public export!)
    prov_src = pdir / "00_ingest" / "source_provenance.json"
    if prov_src.exists():
        shutil.copy2(prov_src, cdir / "source" / "source_provenance.json")

    # 2. Master geometry & maps
    for fname in ("face_fitted.npz", "confidence_field.npy", "region_labels.npy", "anatomy_diagnostics.json"):
        fp = pdir / "02_face" / fname
        if fp.exists():
            shutil.copy2(fp, cdir / "master" / fname)

    # 3. Materials metadata & sidecars
    for fname in ("material_metadata.json", "material_extras.json", "skin_bake_report.json"):
        fp = pdir / "03_skin" / fname
        if fp.exists():
            shutil.copy2(fp, cdir / "materials" / fname)

    # 4. Geometry / LODs & Runtime bundle
    if lod_manifest:
        (cdir / "geometry" / "lod_manifest.json").write_text(json.dumps(lod_manifest, indent=2) + "\n", encoding="utf-8")
        for rec in lod_manifest.get("lods", []):
            src_g = Path(rec["glb_path"])
            if src_g.exists():
                shutil.copy2(src_g, cdir / "runtime" / src_g.name)
    else:
        skin_glb = pdir / "03_skin" / "skin_baked.glb"
        if skin_glb.exists():
            shutil.copy2(skin_glb, cdir / "runtime" / "hero_lod0.glb")

    # 5. Rig manifest
    base_man = pdir / "01_base" / "base_manifest.json"
    if base_man.exists():
        bm = json.loads(base_man.read_text(encoding="utf-8"))
        (cdir / "rig" / "rig_contract.json").write_text(
            json.dumps({"rig_spec": bm.get("rig_spec"), "morph_names": bm.get("morph_names", [])}, indent=2) + "\n",
            encoding="utf-8",
        )

    # 6. Previews
    if previews_dir and previews_dir.exists():
        for png in sorted(previews_dir.glob("*.png"))[:12]:
            shutil.copy2(png, cdir / "previews" / png.name)

    # 7. Validation summary
    if validation_summary:
        (cdir / "validation" / "qa_decision.json").write_text(
            json.dumps(validation_summary, indent=2, default=str) + "\n", encoding="utf-8"
        )

    # 8. Top-level content-addressed manifest.json
    runtime_hashes = {
        p.name: sha256_file(p) for p in sorted((cdir / "runtime").glob("*.glb"))
    }
    manifest = {
        "schema_version": "aaa2027.character.v1",
        "job_id": job_id,
        "generated_at": utc_now_iso(),
        "target": "AAA2027_HEAD_NO_SCALP_HAIR",
        "pipeline_fingerprint": compute_pipeline_fingerprint(),
        "metric_scale": "1.0 unit = 1 metre",
        "scope_exclusions": ["scalp_hair", "full_body_certification"],
        "licenses": licenses or ["CC0-1.0 (Vitruvian base)", "Apache-2.0 (MediaPipe, DINOv2)", "MIT (directed-lighting)"],
        "runtime_glb_sha256": runtime_hashes,
        "validation_passed": bool((validation_summary or {}).get("passed", False)),
    }
    man_path = cdir / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return man_path

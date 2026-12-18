"""Model and license registry with SHA-256 verification and commercial-use quarantine."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from typing import Any

from moppet.aaa2027.state import (
    ensure_workspace_dirs,
    repo_root,
    sha256_file,
    utc_now_iso,
)
from moppet.core.paths import (
    find_blender,
    find_direct3d_v3_models,
    find_mediapipe_face_model,
    find_shared_models_dir,
)


def _safe_hash(p: Path | None) -> str | None:
    if p is None or not p.exists() or not p.is_file():
        return None
    try:
        return sha256_file(p)
    except OSError:
        return None


def _dir_manifest_hash(d: Path, patterns: tuple[str, ...]) -> dict[str, Any]:
    if not d.exists():
        return {"present": False, "file_count": 0, "total_bytes": 0}
    files: list[Path] = []
    for pat in patterns:
        files.extend(d.rglob(pat))
    uniq = sorted({f for f in files if f.is_file()})
    total = sum(f.stat().st_size for f in uniq)
    return {
        "present": True,
        "path": str(d),
        "file_count": len(uniq),
        "total_bytes": total,
    }


def build_model_and_license_registries(qroot: Path | None = None) -> dict[str, Any]:
    """Audit all active & candidate models, base assets, and runtime dependencies."""
    root = repo_root()
    qr = ensure_workspace_dirs(qroot)
    mp_path = find_mediapipe_face_model()
    blender_path = find_blender()
    vit_dir = root / ".cache" / "vitruvian_cc0"
    rust_dll = root / "rust" / "moppet_core" / "target" / "release" / "moppet_core.dll"
    body_seed = root.parent / "spikes" / "humanoid-a" / "body.blend"

    models: list[dict[str, Any]] = [
        {
            "id": "mediapipe_face_landmarker",
            "category": "model_weights",
            "stage": "G01_ingest",
            "source": "Google MediaPipe FaceLandmarker v2",
            "local_path": str(mp_path) if mp_path else None,
            "sha256": _safe_hash(mp_path),
            "license": "Apache-2.0",
            "classification": "OPEN_WEIGHTS_PERMISSIVE",
            "commercial_redistribution_ok": True,
            "quarantined_from_release": False,
            "vram_mb": 0,
            "precision": "fp32_cpu",
            "input_contract": "RGB portrait image",
            "output_contract": "478 2D+3D landmarks + 52 blendshape scores + head pose matrix",
        },
        {
            "id": "dinov2_large",
            "category": "model_weights",
            "stage": "G01_G14_identity_eval",
            "source": "facebook/dinov2-large (Hugging Face)",
            "local_path": "hf_cache:facebook/dinov2-large",
            "sha256": None,
            "license": "Apache-2.0",
            "classification": "OPEN_WEIGHTS_PERMISSIVE",
            "commercial_redistribution_ok": True,
            "quarantined_from_release": False,
            "vram_mb": 1600,
            "precision": "fp16",
            "input_contract": "Normalized RGB crop 224x224+",
            "output_contract": "1024-d L2-normalized visual identity embedding",
        },
        {
            "id": "vitruvian_cc0_base",
            "category": "base_mesh_and_textures",
            "stage": "G02_G03_G04_G07_G08_G09",
            "source": "Upliner/CharMorph-Vitruvian (Sean Buckley & Olaf Delgado-Friedrichs)",
            "local_path": str(vit_dir) if vit_dir.exists() else None,
            "sha256": _safe_hash(vit_dir / "char.blend") if vit_dir.exists() else None,
            "asset_summary": _dir_manifest_hash(vit_dir, ("*.blend", "*.exr", "*.npz", "*.yaml")),
            "license": "CC0-1.0",
            "classification": "CC0_PUBLIC_DOMAIN",
            "commercial_redistribution_ok": True,
            "quarantined_from_release": False,
            "notes": "Assets only (CC0); ZERO GPL CharMorph add-on Python code used.",
        },
        {
            "id": "mpfb2_hd_base",
            "category": "base_mesh",
            "stage": "G02_G03_legacy_adapter",
            "source": "MakeHuman / MPFB2 CC0 mesh + 67 ARKit/viseme targets",
            "local_path": str(body_seed) if body_seed.exists() else None,
            "sha256": _safe_hash(body_seed),
            "license": "CC0-1.0 (verify individual target provenance before commercial ship)",
            "classification": "CC0_VERIFY_PROVENANCE",
            "commercial_redistribution_ok": True,
            "quarantined_from_release": False,
            "notes": "Base mesh & rigs CC0; target provenance check noted in LICENSES.md. Vitruvian CC0 is primary AAA 2027 base.",
        },
        {
            "id": "marigold_v2_albedo",
            "category": "model_weights",
            "stage": "G04_R02_1_intrinsic_albedo_delighting",
            "source": "huawei-bayerlab/marigold-v2-0 (albedo) + Qwen/Qwen-Image-Edit-2509",
            "local_path": "hf_cache:huawei-bayerlab/marigold-v2-0",
            "sha256": None,
            "license": "Apache-2.0 (both Marigold V2 albedo weights & Qwen-Image-Edit-2509 base)",
            "classification": "OSI_PERMISSIVE_APACHE2",
            "commercial_redistribution_ok": True,
            "quarantined_from_release": False,
            "vram_mb": 17000,
            "precision": "nf4+bf16",
            "notes": "Single-step rectified-flow intrinsic albedo predictor (ACM TOG / SIGGRAPH Asia 2026); uses precomputed text embeddings (zero text encoder loaded).",
        },
        {
            "id": "marigold_normals_and_iid_v1_1",
            "category": "model_weights",
            "stage": "G01_G02_G04_optional_monocular_prior",
            "source": "prs-eth/marigold-normals-v1-1 & prs-eth/marigold-iid-appearance-v1-1",
            "local_path": "hf_cache:prs-eth/marigold-*",
            "sha256": None,
            "license": "Code Apache-2.0; Weights CreativeML OpenRAIL++-M (SD2-derived)",
            "classification": "OPEN_WEIGHTS_RESTRICTED_USE_POLICY",
            "commercial_redistribution_ok": False,
            "quarantined_from_release": True,
            "vram_mb": 4200,
            "precision": "fp16",
            "notes": "OpenRAIL++ imposes use-based restrictions; quarantined from pure-permissive release candidates. First-party deterministic delighting/normal extraction works with --cpu-only / zero OpenRAIL weights.",
        },
        {
            "id": "pixal3d_mv",
            "category": "model_weights",
            "stage": "G02_optional_coarse_prior",
            "source": "Comfy-Org/Pixal3D (TencentARC/Pixal3D)",
            "local_path": str(find_shared_models_dir()) if find_shared_models_dir() else None,
            "sha256": None,
            "license": "MIT (Owner Approved 2026-12-10; incorporates DINOv3 License + NAF Apache-2.0)",
            "classification": "OPEN_WEIGHTS_OWNER_APPROVED_VERIFY_UPSTREAM",
            "commercial_redistribution_ok": True,
            "quarantined_from_release": False,
            "vram_mb": 9500,
            "precision": "bf16",
        },
        {
            "id": "direct3d_v3_1_1",
            "category": "model_weights",
            "stage": "G02_highres_multiview_voxel_refiner",
            "source": "Comfy-Org/Direct3D-v3 (wushuang98/Direct3D-V3 + facebook/dinov3-vith16plus-pretrain-lvd1689m)",
            "local_path": str(find_shared_models_dir()) if find_shared_models_dir() else None,
            "local_files": {k: str(v) for k, v in find_direct3d_v3_models().items()},
            "file_sha256": {k: _safe_hash(v) for k, v in find_direct3d_v3_models().items()},
            "sha256": None,
            "license": "MIT (wushuang98/Direct3D-V3; Owner Approved Comfy-Org repackage 2026-12-12) + DINOv3 License (facebook/dinov3-vith16plus)",
            "classification": "OPEN_WEIGHTS_OWNER_APPROVED_VERIFY_UPSTREAM",
            "commercial_redistribution_ok": True,
            "quarantined_from_release": False,
            "vram_mb": 11500,
            "precision": "int8_convrot+bf16",
            "input_contract": "Aligned coarse 3D head mesh + front image (+ optional left/right/back orthographic images & foreground masks)",
            "output_contract": "512 -> 1024 -> 1536 latent-free sparse voxel refined SDF mesh (Surface Nets) in input mesh coordinate frame",
        },
        {
            "id": "qwen_image_2_1_edit",
            "category": "model_weights",
            "stage": "quarantined",
            "source": "Qwen-Image 2.1 Edit",
            "local_path": None,
            "sha256": None,
            "license": "Non-Commercial",
            "classification": "NON_COMMERCIAL_QUARANTINED",
            "commercial_redistribution_ok": False,
            "quarantined_from_release": True,
            "notes": "Explicitly disabled in code and CLI.",
        },
        {
            "id": "blip_3d_and_hunyuan3d",
            "category": "model_weights",
            "stage": "quarantined",
            "source": "Local test-only benchmark candidates (BLIP3D / Hunyuan3D)",
            "local_path": None,
            "sha256": None,
            "license": "CC BY-NC 4.0 / Community License (TEST ONLY)",
            "classification": "NON_COMMERCIAL_QUARANTINED",
            "commercial_redistribution_ok": False,
            "quarantined_from_release": True,
            "notes": "Never invoked by release pipeline. Direct3D-v3 separated into direct3d_v3_1_1 (MIT + DINOv3).",
        },
    ]

    software: list[dict[str, Any]] = [
        {
            "id": "moppet_python",
            "license": "MIT",
            "classification": "OSI_APPROVED_SOFTWARE",
            "commercial_ok": True,
            "path": str(root / "src" / "moppet"),
        },
        {
            "id": "moppet_core_rust",
            "license": "MIT",
            "classification": "OSI_APPROVED_SOFTWARE",
            "commercial_ok": True,
            "path": str(rust_dll),
            "sha256": _safe_hash(rust_dll),
        },
        {
            "id": "directed_lighting",
            "license": "MIT",
            "classification": "OSI_APPROVED_SOFTWARE",
            "commercial_ok": True,
            "path": str(root.parents[1] / "directed-kit" / "directed-lighting"),
            "version": "0.3.0",
        },
        {
            "id": "three_js_r187",
            "license": "MIT",
            "classification": "OSI_APPROVED_SOFTWARE",
            "commercial_ok": True,
            "version": "0.187.0",
        },
        {
            "id": "directed_workbench",
            "license": "GPL-3.0-or-later (dev/review host tool only; generated assets unencumbered)",
            "classification": "OSI_APPROVED_COPYLEFT_TOOL",
            "commercial_ok": True,
            "path": str(root.parent / "Workbench"),
        },
        {
            "id": "blender_5_3",
            "license": "GPL-3.0-or-later (offline authoring/reference tool only; exported assets unencumbered)",
            "classification": "OSI_APPROVED_COPYLEFT_TOOL",
            "commercial_ok": True,
            "path": str(blender_path) if blender_path else None,
        },
        {
            "id": "pytorch_numpy_scipy_opencv_trimesh_pillow",
            "license": "BSD-3-Clause / Apache-2.0 / MIT",
            "classification": "OSI_APPROVED_SOFTWARE",
            "commercial_ok": True,
        },
    ]

    model_registry = {
        "schema_version": "1.0.0",
        "generated_at": utc_now_iso(),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "blender": str(blender_path) if blender_path else None,
        },
        "models": models,
    }
    license_manifest = {
        "schema_version": "1.0.0",
        "generated_at": utc_now_iso(),
        "release_policy": "Only commercial_redistribution_ok=True and quarantined_from_release=False models/assets may execute in certified release candidates.",
        "release_eligible_models": [m["id"] for m in models if not m["quarantined_from_release"] and m["commercial_redistribution_ok"]],
        "quarantined_models": [m["id"] for m in models if m["quarantined_from_release"]],
        "software_dependencies": software,
        "proprietary_assets_used": [],
    }

    mr_path = qr / "model-registry.json"
    lm_path = qr / "license-manifest.json"
    mr_path.write_text(json.dumps(model_registry, indent=2) + "\n", encoding="utf-8")
    lm_path.write_text(json.dumps(license_manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "model_registry_path": str(mr_path),
        "model_registry_sha256": sha256_file(mr_path),
        "license_manifest_path": str(lm_path),
        "license_manifest_sha256": sha256_file(lm_path),
        "release_eligible_count": len(license_manifest["release_eligible_models"]),
        "quarantined_count": len(license_manifest["quarantined_models"]),
    }

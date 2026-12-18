"""Headless Comfy-Org/Direct3D-v3 (512 -> 1024 -> 1536) multi-view sparse-voxel mesh refiner adapter.

Targets the native ComfyUI Direct3D-v3 nodes (`Direct3DV3Conditioning`, `Direct3DV3UpsampleStage`,
`Direct3DV3Decode`, `Load3DAdvanced`, `Get3DComponents`, `MeshSmoothNormals`, `SaveGLB`) using
`Comfy-Org/Direct3D-v3` weights (`MIT` + `DINOv3 License`) discovered via `find_direct3d_v3_models()`.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from moppet.core.gpu_guard import query_comfy_queue
from moppet.core.paths import find_direct3d_v3_models, package_root

DEFAULT_COMFY_URLS: tuple[str, ...] = ("http://127.0.0.1:8188", "http://127.0.0.1:8000")
REQUIRED_DIRECT3D_NODES: tuple[str, ...] = (
    "CLIPVisionLoader",
    "UNETLoader",
    "LoadImage",
    "Load3DAdvanced",
    "Get3DComponents",
    "Direct3DV3Conditioning",
    "Direct3DV3UpsampleStage",
    "Direct3DV3Decode",
    "KSampler",
    "MeshSmoothNormals",
    "SaveGLB",
)


@dataclass(frozen=True)
class Direct3DV3Config:
    """Deterministic 3-stage sparse-voxel SDF refinement cascade configuration."""

    stages: tuple[int, ...] = (512, 1024, 1536)
    denoise_by_stage: dict[int, float] = field(default_factory=lambda: {512: 0.65, 1024: 0.50, 1536: 0.40})
    steps_by_stage: dict[int, int] = field(default_factory=lambda: {512: 25, 1024: 20, 1536: 15})
    cfg_by_stage: dict[int, float] = field(default_factory=lambda: {512: 4.0, 1024: 3.5, 1536: 3.0})
    sampler_name: str = "euler"
    scheduler: str = "simple"
    seed: int = 42
    weight_dtype: str = "default"
    crease_angle_deg: float = 180.0
    filename_prefix: str = "moppet/direct3d_v3_1536"


def check_external_gpu_lock() -> dict[str, Any] | None:
    """Read-only check of the shared Hair V7 GPU lock file before dispatching GPU inference."""
    lock_path = package_root() / ".cache" / "moppet-hair-v7" / "locks" / "gpu" / "owner.json"
    if not lock_path.exists():
        return None
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"raw": data}
    except (OSError, ValueError):
        return {"error": "unreadable_lock_file", "path": str(lock_path)}


def resolve_direct3d_v3_weight_names(models: dict[str, Path] | None = None) -> dict[str, str]:
    """Return ComfyUI widget filenames for discovered Direct3D-v3 weights (or canonical v1.1 defaults)."""
    discovered = models if models is not None else find_direct3d_v3_models()
    return {
        "clip_vision": discovered["clip_vision"].name if "clip_vision" in discovered else "dino_v3_vit_h_bf16.safetensors",
        "stage_512": discovered["stage_512"].name if "stage_512" in discovered else "direct3d_v3_1.1_512_int8_convrot.safetensors",
        "stage_1024": discovered["stage_1024"].name if "stage_1024" in discovered else "direct3d_v3_1.1_1024_int8_convrot.safetensors",
        "stage_1536": discovered["stage_1536"].name if "stage_1536" in discovered else "direct3d_v3_1.1_1536_int8_convrot.safetensors",
    }


def build_direct3d_v3_comfy_prompt(
    coarse_mesh_rel: str,
    front_image_rel: str,
    *,
    left_image_rel: str | None = None,
    right_image_rel: str | None = None,
    back_image_rel: str | None = None,
    config: Direct3DV3Config | None = None,
    weight_names: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build a valid ComfyUI API prompt graph for multi-view Direct3D-v3 512->1024->1536 refinement."""
    cfg = config or Direct3DV3Config()
    if not cfg.stages or any(s not in (512, 1024, 1536) for s in cfg.stages):
        raise ValueError(f"Unsupported Direct3D-v3 stages: {cfg.stages}; expected subset of (512, 1024, 1536)")
    ordered_stages = tuple(sorted(cfg.stages))
    weights = weight_names or resolve_direct3d_v3_weight_names()

    prompt: dict[str, dict[str, Any]] = {
        "1": {
            "class_type": "CLIPVisionLoader",
            "inputs": {"clip_name": weights["clip_vision"]},
            "_meta": {"title": "Load DINOv3 ViT-H"},
        },
        "2": {
            "class_type": "Load3DAdvanced",
            "inputs": {
                "model_file": coarse_mesh_rel,
                "viewport_state": {},
                "width": 1024,
                "height": 1024,
            },
            "_meta": {"title": "Load Coarse Head Mesh"},
        },
        "3": {
            "class_type": "Get3DComponents",
            "inputs": {"model_3d": ["2", 0]},
            "_meta": {"title": "Extract Coarse MESH"},
        },
        "4": {
            "class_type": "LoadImage",
            "inputs": {"image": front_image_rel},
            "_meta": {"title": "Front Reference Image"},
        },
    }

    cond_inputs: dict[str, Any] = {
        "clip_vision": ["1", 0],
        "resolution": str(ordered_stages[0]),
        "mesh": ["3", 0],
        "front_image": ["4", 0],
        "front_mask": ["4", 1],
    }

    next_id = 5
    for side, rel_img in (("left", left_image_rel), ("right", right_image_rel), ("back", back_image_rel)):
        if rel_img:
            nid = str(next_id)
            next_id += 1
            prompt[nid] = {
                "class_type": "LoadImage",
                "inputs": {"image": rel_img},
                "_meta": {"title": f"{side.capitalize()} Reference Image"},
            }
            cond_inputs[f"{side}_image"] = [nid, 0]
            cond_inputs[f"{side}_mask"] = [nid, 1]

    cond_node_id = str(next_id)
    next_id += 1
    prompt[cond_node_id] = {
        "class_type": "Direct3DV3Conditioning",
        "inputs": cond_inputs,
        "_meta": {"title": f"Direct3D-V3 Conditioning ({ordered_stages[0]})"},
    }

    prev_pos_ref: list[Any] = [cond_node_id, 0]
    prev_neg_ref: list[Any] = [cond_node_id, 1]
    prev_lat_ref: list[Any] = [cond_node_id, 2]

    for stage_idx, res in enumerate(ordered_stages):
        unet_id = str(next_id)
        next_id += 1
        prompt[unet_id] = {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": weights[f"stage_{res}"],
                "weight_dtype": cfg.weight_dtype,
            },
            "_meta": {"title": f"Load Direct3D-V3 {res}"},
        }

        if stage_idx > 0:
            up_id = str(next_id)
            next_id += 1
            prompt[up_id] = {
                "class_type": "Direct3DV3UpsampleStage",
                "inputs": {
                    "positive": prev_pos_ref,
                    "samples": prev_lat_ref,
                    "resolution": str(res),
                },
                "_meta": {"title": f"Direct3D-V3 Upsample ({res})"},
            }
            prev_pos_ref = [up_id, 0]
            prev_neg_ref = [up_id, 1]
            prev_lat_ref = [up_id, 2]

        ks_id = str(next_id)
        next_id += 1
        prompt[ks_id] = {
            "class_type": "KSampler",
            "inputs": {
                "model": [unet_id, 0],
                "positive": prev_pos_ref,
                "negative": prev_neg_ref,
                "latent_image": prev_lat_ref,
                "seed": int(cfg.seed + stage_idx),
                "steps": int(cfg.steps_by_stage.get(res, 20)),
                "cfg": float(cfg.cfg_by_stage.get(res, 3.5)),
                "sampler_name": cfg.sampler_name,
                "scheduler": cfg.scheduler,
                "denoise": float(cfg.denoise_by_stage.get(res, 0.5)),
            },
            "_meta": {"title": f"Direct3D-V3 KSampler ({res})"},
        }
        prev_lat_ref = [ks_id, 0]

    decode_id = str(next_id)
    next_id += 1
    prompt[decode_id] = {
        "class_type": "Direct3DV3Decode",
        "inputs": {"samples": prev_lat_ref},
        "_meta": {"title": "Direct3D-V3 Decode Surface Nets"},
    }

    smooth_id = str(next_id)
    next_id += 1
    prompt[smooth_id] = {
        "class_type": "MeshSmoothNormals",
        "inputs": {
            "mesh": [decode_id, 0],
            "crease_angle": float(cfg.crease_angle_deg),
        },
        "_meta": {"title": "Smooth Refined Mesh Normals"},
    }

    save_id = str(next_id)
    prompt[save_id] = {
        "class_type": "SaveGLB",
        "inputs": {
            "mesh": [smooth_id, 0],
            "filename_prefix": cfg.filename_prefix,
        },
        "_meta": {"title": "Save Direct3D-V3 Refined GLB"},
    }
    return prompt


def probe_comfy_direct3d_v3(urls: tuple[str, ...] = DEFAULT_COMFY_URLS, timeout_s: float = 2.0) -> dict[str, Any]:
    """Check if a local ComfyUI server is reachable and exposes all required Direct3D-v3 nodes."""
    for base in urls:
        clean = base.rstrip("/")
        try:
            with urllib.request.urlopen(f"{clean}/object_info", timeout=timeout_s) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            missing = [n for n in REQUIRED_DIRECT3D_NODES if n not in info]
            return {
                "online": True,
                "url": clean,
                "ready": len(missing) == 0,
                "missing_nodes": missing,
            }
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            continue
    return {
        "online": False,
        "url": None,
        "ready": False,
        "missing_nodes": list(REQUIRED_DIRECT3D_NODES),
        "code": "ERR_COMFY_OFFLINE",
        "hint": "Start ComfyUI Desktop (Battlestation) on 127.0.0.1:8188 or 127.0.0.1:8000 before queueing Direct3D-v3 jobs.",
    }


def queue_direct3d_v3_refinement(
    coarse_mesh_rel: str,
    front_image_rel: str,
    *,
    left_image_rel: str | None = None,
    right_image_rel: str | None = None,
    back_image_rel: str | None = None,
    config: Direct3DV3Config | None = None,
    comfy_urls: tuple[str, ...] = DEFAULT_COMFY_URLS,
    poll_timeout_s: float = 900.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate weights, GPU lock, and ComfyUI server, then queue and poll Direct3D-v3 refinement."""
    models = find_direct3d_v3_models()
    cfg = config or Direct3DV3Config()
    required_keys = ["clip_vision"] + [f"stage_{s}" for s in cfg.stages]
    missing_weights = [k for k in required_keys if k not in models]
    prompt = build_direct3d_v3_comfy_prompt(
        coarse_mesh_rel,
        front_image_rel,
        left_image_rel=left_image_rel,
        right_image_rel=right_image_rel,
        back_image_rel=back_image_rel,
        config=cfg,
        weight_names=resolve_direct3d_v3_weight_names(models),
    )
    if dry_run:
        return {
            "ok": len(missing_weights) == 0,
            "dry_run": True,
            "missing_weights": missing_weights,
            "models": {k: str(v) for k, v in models.items()},
            "prompt": prompt,
        }
    if missing_weights:
        return {"ok": False, "code": "ERR_WEIGHTS_MISSING", "missing_weights": missing_weights}

    lock = check_external_gpu_lock()
    if lock is not None:
        return {"ok": False, "code": "ERR_GPU_LOCKED", "lock": lock}

    probe = probe_comfy_direct3d_v3(comfy_urls)
    if not probe["online"]:
        return {"ok": False, "code": "ERR_COMFY_OFFLINE", "probe": probe}
    if not probe["ready"]:
        return {"ok": False, "code": "ERR_NODES_MISSING", "probe": probe}

    base_url = str(probe["url"])
    running, pending = query_comfy_queue(base_url)
    if running + pending > 0:
        return {"ok": False, "code": "ERR_COMFY_BUSY", "running": running, "pending": pending, "url": base_url}

    body = json.dumps({"prompt": prompt}).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/prompt", data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        queued = json.loads(resp.read().decode("utf-8"))
    prompt_id = queued.get("prompt_id")
    if not prompt_id:
        return {"ok": False, "code": "ERR_PROMPT_REJECTED", "response": queued}

    deadline = time.monotonic() + poll_timeout_s
    while time.monotonic() < deadline:
        time.sleep(2.0)
        with urllib.request.urlopen(f"{base_url}/history/{prompt_id}", timeout=15) as resp:
            hist = json.loads(resp.read().decode("utf-8"))
        if prompt_id in hist:
            entry = hist[prompt_id]
            outputs = entry.get("outputs", {})
            saved: list[dict[str, Any]] = []
            for node_out in outputs.values():
                if isinstance(node_out, dict):
                    for vals in node_out.values():
                        if isinstance(vals, list):
                            saved.extend(v for v in vals if isinstance(v, dict) and "filename" in v)
            return {
                "ok": True,
                "prompt_id": prompt_id,
                "url": base_url,
                "saved_files": saved,
                "status": entry.get("status"),
            }
    return {"ok": False, "code": "ERR_TIMEOUT", "prompt_id": prompt_id, "url": base_url}

"""WP 2 (FT-2): Headless ComfyUI runner for MIT Pixal3D (SV & MV) geometry-only prior export.

Uploads input reference view(s) over ComfyUI HTTP API (`POST /upload/image`), queues the
official Pixal3D 3-stage shape pipeline (Structure -> 512 Shape -> 1024 Upsample ->
VaeDecodeShapeTrellis -> DecimateMesh -> SaveGLB, skipping slow texture baking unless
`--with-texture` is passed), and downloads the resulting `.glb` via `GET /view`.

Usage:
    python -m moppet.priors.run_pixal3d --name gt2001_sv --front eval/synthetic_gt/gt_2001/refs/03-01-front-head.png --out out/ft_pixal3d/raw/gt2001_sv.glb
    python -m moppet.priors.run_pixal3d --name gt2001_mv --front ... --left ... --back ... --right ... --out out/ft_pixal3d/raw/gt2001_mv.glb
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import pathlib
import sys
import time
import urllib.parse
import urllib.request
import uuid
from typing import Any


def upload_image(url: str, img_path: pathlib.Path, subfolder: str = "ft_pixal3d") -> str:
    """Upload a local PNG/JPG to ComfyUI via multipart POST /upload/image and return its ComfyUI ref name."""
    boundary = f"----MoppetBoundary{uuid.uuid4().hex}"
    filename = img_path.name
    ctype = mimetypes.guess_type(filename)[0] or "image/png"
    raw = img_path.read_bytes()

    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"subfolder\"\r\n\r\n{subfolder}\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n".encode(),
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode()
        + raw
        + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    body = b"".join(parts)
    req = urllib.request.Request(
        f"{url.rstrip('/')}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=60).read())
    sub = resp.get("subfolder", "")
    name = resp["name"]
    return f"{sub}/{name}" if sub else name


def build_pixal3d_prompt(
    *,
    name: str,
    front_ref: str,
    left_ref: str | None = None,
    back_ref: str | None = None,
    right_ref: str | None = None,
    fov: float = 18.0,
    target_faces: int = 120000,
    seed: int = 42,
    shape_res: int = 1024,
) -> dict[str, Any]:
    """Build a minimal 100%-official ComfyUI prompt graph for Pixal3D SV or MV shape generation."""
    is_mv = any(x is not None for x in (left_ref, back_ref, right_ref))
    unet = "pixal3d_multiview_int8_convrot.safetensors" if is_mv else "pixal3d_int8_convrot.safetensors"

    p: dict[str, Any] = {
        "10": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "11": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "dino_v3_L_naf_fp32.safetensors"}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": "trellis_2_shape_vae_bf16.safetensors"}},
        "13": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet.safetensors"}},
        "20": {"class_type": "LoadImage", "inputs": {"image": front_ref}},
        "21": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["13", 0], "image": ["20", 0]}},
    }

    frame_inputs: dict[str, Any] = {
        "mode": "match_height",
        "size": 1024,
        "pad_factor": 1.1,
        "front_image": ["20", 0],
        "front_mask": ["21", 0],
    }

    if is_mv:
        side_map = [("left", left_ref, "22", "23"), ("back", back_ref, "24", "25"), ("right", right_ref, "26", "27")]
        for key, ref, lid, mid in side_map:
            if ref is not None:
                p[lid] = {"class_type": "LoadImage", "inputs": {"image": ref}}
                p[mid] = {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["13", 0], "image": [lid, 0]}}
                frame_inputs[f"{key}_image"] = [lid, 0]
                frame_inputs[f"{key}_mask"] = [mid, 0]
        p["30"] = {"class_type": "Asset3DFrameViews", "inputs": frame_inputs}
        cond_inputs: dict[str, Any] = {"clip_vision_model": ["11", 0], "fov": float(fov), "front": ["30", 0]}
        if left_ref is not None:
            cond_inputs["left"] = ["30", 1]
        if back_ref is not None:
            cond_inputs["back"] = ["30", 2]
        if right_ref is not None:
            cond_inputs["right"] = ["30", 3]
        p["31"] = {"class_type": "Pixal3DMultiViewConditioning", "inputs": cond_inputs}
    else:
        p["30"] = {"class_type": "Asset3DFrameViews", "inputs": frame_inputs}
        p["31"] = {
            "class_type": "Pixal3DConditioning",
            "inputs": {
                "clip_vision_model": ["11", 0],
                "image": ["30", 0],
                "camera_angle_x": float(fov),
            },
        }

    # Stage 1: Sparse structure (32^3)
    p["40"] = {"class_type": "EmptyTrellis2LatentStructure", "inputs": {"batch_size": 1}}
    p["41"] = {"class_type": "CFGOverride", "inputs": {"cfg": 1, "start_percent": 0.667, "end_percent": 1.0, "model": ["10", 0]}}
    p["42"] = {"class_type": "RescaleCFG", "inputs": {"multiplier": 0.7, "model": ["41", 0]}}
    p["43"] = {"class_type": "ModelSamplingSD3", "inputs": {"shift": 5, "model": ["42", 0]}}
    p["44"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": seed + 14,
            "steps": 12,
            "cfg": 7.5,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
            "model": ["43", 0],
            "positive": ["31", 0],
            "negative": ["31", 1],
            "latent_image": ["40", 0],
        },
    }
    p["45"] = {"class_type": "VaeDecodeStructureTrellis2", "inputs": {"resolution": "32", "samples": ["44", 0], "vae": ["12", 0]}}

    # Stage 2: Coarse shape latent (512)
    p["50"] = {"class_type": "Trellis2ShapeStage", "inputs": {"positive": ["31", 0], "negative": ["31", 1], "voxel": ["45", 0]}}
    p["51"] = {"class_type": "CFGOverride", "inputs": {"cfg": 1, "start_percent": 0.769, "end_percent": 1.0, "model": ["10", 0]}}
    p["52"] = {"class_type": "RescaleCFG", "inputs": {"multiplier": 0.5, "model": ["51", 0]}}
    p["53"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": seed,
            "steps": 20,
            "cfg": 7.5,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
            "model": ["52", 0],
            "positive": ["50", 0],
            "negative": ["50", 1],
            "latent_image": ["50", 2],
        },
    }

    # Stage 3: High-res shape upsample (1024) -> Decode -> Decimate -> SaveGLB
    if shape_res >= 1024:
        p["60"] = {
            "class_type": "Trellis2UpsampleStage",
            "inputs": {
                "target_resolution": int(shape_res),
                "positive": ["50", 0],
                "negative": ["50", 1],
                "shape_latent": ["53", 0],
                "vae": ["12", 0],
            },
        }
        p["61"] = {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": 12,
                "cfg": 7.5,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["52", 0],
                "positive": ["60", 0],
                "negative": ["60", 1],
                "latent_image": ["60", 2],
            },
        }
        decode_src = ["61", 0]
    else:
        decode_src = ["53", 0]

    p["70"] = {"class_type": "VaeDecodeShapeTrellis", "inputs": {"samples": decode_src, "vae": ["12", 0]}}
    # CRITICAL: VaeDecodeShapeTrellis emits raw unwelded O-Voxel soup; MUST run RemeshMesh (solid) BEFORE DecimateMesh!
    p["705"] = {
        "class_type": "RemeshMesh",
        "inputs": {
            "resolution": 768,
            "sign_mode": "solid",
            "sign_mode.fill": 20,
            "sign_mode.qef": False,
            "band": 1,
            "project_back": 0,
            "fix_poles": False,
            "smooth_iters": 12,
            "drop_small_components": 0.01,
            "precluster_max_verts": 20000000,
            "mesh": ["70", 0],
        },
    }
    p["71"] = {
        "class_type": "DecimateMesh",
        "inputs": {"target_face_count": int(target_faces), "placement_mode": "midpoint", "mesh": ["705", 0]},
    }
    p["72"] = {"class_type": "MeshSmoothNormals", "inputs": {"crease_angle": 180, "mesh": ["71", 0]}}
    p["73"] = {"class_type": "SaveGLB", "inputs": {"mesh": ["72", 0], "filename_prefix": f"3d/ft_pixal3d_{name}"}}
    return p


def run_job(
    *,
    url: str,
    name: str,
    front: pathlib.Path,
    out_glb: pathlib.Path,
    left: pathlib.Path | None = None,
    back: pathlib.Path | None = None,
    right: pathlib.Path | None = None,
    fov: float = 18.0,
    target_faces: int = 120000,
    seed: int = 42,
    shape_res: int = 1024,
    timeout_s: int = 600,
) -> pathlib.Path:
    t0 = time.time()
    sub = f"ft_pixal3d/{name}"
    f_ref = upload_image(url, front, sub)
    l_ref = upload_image(url, left, sub) if left else None
    b_ref = upload_image(url, back, sub) if back else None
    r_ref = upload_image(url, right, sub) if right else None

    prompt = build_pixal3d_prompt(
        name=name,
        front_ref=f_ref,
        left_ref=l_ref,
        back_ref=b_ref,
        right_ref=r_ref,
        fov=fov,
        target_faces=target_faces,
        seed=seed,
        shape_res=shape_res,
    )
    req = urllib.request.Request(
        f"{url.rstrip('/')}/prompt",
        data=json.dumps({"prompt": prompt}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    reply = json.loads(urllib.request.urlopen(req, timeout=60).read())
    if reply.get("node_errors"):
        raise RuntimeError(f"ComfyUI node_errors: {json.dumps(reply['node_errors'])[:2000]}")
    pid = reply["prompt_id"]
    mode = "MV" if any(x is not None for x in (left, back, right)) else "SV"
    print(f"[run_pixal3d] queued {name} ({mode}, fov={fov}, res={shape_res}) -> prompt_id={pid}", flush=True)

    entry = None
    while True:
        hist = json.loads(urllib.request.urlopen(f"{url.rstrip('/')}/history/{pid}", timeout=30).read())
        entry = hist.get(pid)
        if entry and entry.get("status", {}).get("status_str"):
            break
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"ComfyUI prompt {pid} timed out after {timeout_s}s")
        time.sleep(3)

    if entry["status"]["status_str"] != "success":
        errs = [m[1] for m in entry["status"].get("messages", []) if m[0] == "execution_error"]
        raise RuntimeError(f"ComfyUI execution failed: {json.dumps(errs)[:2500]}")

    glbs = [
        item
        for out in entry.get("outputs", {}).values()
        for items in out.values()
        if isinstance(items, list)
        for item in items
        if isinstance(item, dict) and str(item.get("filename", "")).endswith(".glb")
    ]
    if not glbs:
        raise RuntimeError(f"No .glb output found in ComfyUI history: {json.dumps(entry.get('outputs', {}))[:1000]}")

    g = glbs[0]
    qs = urllib.parse.urlencode(
        {"filename": g["filename"], "subfolder": g.get("subfolder", ""), "type": g.get("type", "output")}
    )
    glb_bytes = urllib.request.urlopen(f"{url.rstrip('/')}/view?{qs}", timeout=120).read()
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(glb_bytes)
    print(
        f"[run_pixal3d] {name} DONE in {time.time() - t0:.1f}s -> {out_glb} ({len(glb_bytes)/1e6:.2f} MB)",
        flush=True,
    )
    return out_glb


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Pixal3D SV/MV shape generation via local ComfyUI HTTP API.")
    ap.add_argument("--name", required=True)
    ap.add_argument("--front", required=True)
    ap.add_argument("--left", default=None)
    ap.add_argument("--back", default=None)
    ap.add_argument("--right", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8188")
    ap.add_argument("--fov", type=float, default=18.0)
    ap.add_argument("--faces", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    run_job(
        url=args.url,
        name=args.name,
        front=pathlib.Path(args.front),
        left=pathlib.Path(args.left) if args.left else None,
        back=pathlib.Path(args.back) if args.back else None,
        right=pathlib.Path(args.right) if args.right else None,
        out_glb=pathlib.Path(args.out),
        fov=args.fov,
        target_faces=args.faces,
        seed=args.seed,
        shape_res=args.res,
        timeout_s=args.timeout,
    )


if __name__ == "__main__":
    main()

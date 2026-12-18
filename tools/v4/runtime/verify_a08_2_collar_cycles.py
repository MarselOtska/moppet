"""A08.2 End-to-End Verification: Isolated 4K `03_skin` Bakes + Matched `skin05` Cycles Renders.

Stages read-only copies of `00_ingest` & `02_face` into gitignored `out/a08_2_collar_verify/{rex,vela}`
(guaranteeing ZERO writes to `quality/aaa2027/v4/A02/**` or `.cache/moppet-head-v4/**`), runs the
real `run_bake_skin_pbr` stage on both Vitruvian (Rex) and MPFB2 (Vela Marr), measures before/after
diagonal mesh-edge collar DeltaE, nape band step, neck-stubble cleanup, and Vela baked-brow residual,
and renders matched Cycles OptiX 64-sample AgX views matching Codex's `skin05` lighting & camera spec.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from moppet.core.paths import find_blender
from moppet.schema import BaseTopologyManifest, IngestAudit, SkinParams
from moppet.skin.collar_continuity import measure_collar_diagonal_step_de
from moppet.stages.bake_skin_pbr import run_bake_skin_pbr

SUBJECTS: dict[str, dict[str, Any]] = {
    "rex": {
        "label": "Rex Thorbo (vitruvian_cc0_v1)",
        "baseline_proj": REPO_ROOT / "quality/aaa2027/v4/A02/candidates/pipe_rex_thorbo_deterministic",
        "codex_albedo": REPO_ROOT / ".cache/moppet-head-v4/codex/runs/rex00/03_skin/skin_albedo.png",
    },
    "vela": {
        "label": "Vela Marr (mpfb2_hd_v1)",
        "baseline_proj": REPO_ROOT / "quality/aaa2027/v4/A02/candidates/pipe_vela_marr_deterministic",
        "codex_albedo": REPO_ROOT / ".cache/moppet-head-v4/codex/runs/vela00c/03_skin/skin_albedo.png",
    },
}

STAGE_ROOT = REPO_ROOT / "out" / "a08_2_collar_verify"
EVIDENCE_DIR = REPO_ROOT / "quality" / "aaa2027" / "v4" / "runtime" / "a08_2_collar"
GPU_LOCK_PATH = REPO_ROOT / ".cache" / "moppet-hair-v7" / "locks" / "gpu" / "owner.json"

CYCLES_VIEWS = [
    {"name": "yaw+000", "yaw": 0},
    {"name": "yaw+045", "yaw": 45},
    {"name": "yaw-045", "yaw": -45},
    {"name": "yaw+180", "yaw": 180},
    {"name": "lower_macro", "yaw": 0, "shift": [0.0, 0.0, -0.079], "dist": 0.38},
    {"name": "brow_macro", "yaw": 0, "shift": [0.0, 0.0, 0.008], "dist": 0.34},
]

BLENDER_CYCLES_SCRIPT = r'''"""Headless Blender 5.3 Cycles OptiX renderer matching Codex's `skin05` lighting & camera spec."""
import hashlib
import json
import sys
import time
from math import cos, radians, sin
from pathlib import Path

import bpy
from mathutils import Vector

spec_path = Path(sys.argv[sys.argv.index("--") + 1])
spec = json.loads(spec_path.read_text("utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def aim(obj, loc, target):
    obj.location = Vector(loc)
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def make_disk_light(title):
    data = bpy.data.lights.new(title, "AREA")
    obj = bpy.data.objects.new(title, data)
    bpy.context.scene.collection.objects.link(obj)
    data.shape = "DISK"
    return obj


for job in spec["jobs"]:
    in_blend = Path(job["blend"])
    manifest_p = Path(job["manifest"])
    out_dir = Path(job["out"])
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(in_blend), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    for obj in list(scene.objects):
        if obj.type in {"LIGHT", "CAMERA"}:
            bpy.data.objects.remove(obj, do_unlink=True)

    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    devs = []
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
        if device.use:
            devs.append(f"{device.name} {device.type}")
    if devs:
        scene.cycles.device = "GPU"
    else:
        devs = ["CPU"]
        scene.cycles.device = "CPU"

    scene.cycles.samples = int(spec.get("samples", 64))
    scene.cycles.seed = 123
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 6
    scene.cycles.transparent_max_bounces = 16
    scene.render.use_persistent_data = True
    scene.render.resolution_percentage = 100
    res = spec.get("resolution", [1024, 1024])
    scene.render.resolution_x, scene.render.resolution_y = int(res[0]), int(res[1])
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.use_border = False
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = bpy.data.worlds.new("a08_2_skin05")
    world.use_nodes = True
    scene.world = world
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.20, 0.20, 0.20, 1.0)
    bg.inputs["Strength"].default_value = 0.56

    key, fill, rim = map(make_disk_light, ["key", "fill", "rim"])
    cam_data = bpy.data.cameras.new("portrait")
    cam = bpy.data.objects.new("portrait", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_data.lens = 85.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.005
    cam_data.clip_end = 15.0

    manifest = json.loads(manifest_p.read_text("utf-8"))
    eyes = manifest["eye_sockets"]
    center = sum([Vector(eyes[k]["center"]) for k in ("left", "right")], Vector()) / 2.0
    target = center - Vector((0.0, 0.0, 0.005))

    default_rig = [
        [[-0.47, -0.57, 0.49], 18.0, 0.51],
        [[0.52, -0.45, 0.18], 7.0, 0.46],
        [[0.16, 0.48, 0.36], 10.0, 0.38],
    ]
    receipt = {
        "blend": str(in_blend),
        "blend_sha256": sha256_file(in_blend),
        "blender": bpy.app.version_string,
        "devices": devs,
        "samples": scene.cycles.samples,
        "view_transform": "AgX",
        "frames": {},
    }
    for view in spec["views"]:
        vname = view["name"]
        out_png = out_dir / f"{vname}.png"
        t0 = time.monotonic()
        yaw = radians(float(view.get("yaw", 0.0)))
        elev = radians(float(view.get("elevation", 0.0)))
        look = target + Vector(view.get("shift", [0.0, 0.0, 0.0]))
        dist = float(view.get("dist", 0.85))
        cam_loc = look + dist * Vector((sin(yaw) * cos(elev), -cos(yaw) * cos(elev), sin(elev)))
        aim(cam, cam_loc, look)
        # Rotate rig with camera when rendering yaw+180 posterior nape so back of neck/shoulders are well lit!
        rig_angle = radians(180.0 if abs(float(view.get("yaw", 0.0))) >= 150.0 else 0.0)
        for lamp, (xyz, power, size) in zip([key, fill, rim], default_rig):
            x, y, z = xyz
            lx = cos(rig_angle) * x - sin(rig_angle) * y
            ly = sin(rig_angle) * x + cos(rig_angle) * y
            aim(lamp, target + Vector((lx, ly, z)), target)
            lamp.data.energy = power
            lamp.data.size = size
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        receipt["frames"][vname] = {
            "png_sha256": sha256_file(out_png),
            "seconds": round(time.monotonic() - t0, 3),
        }
        print("RENDERED", out_png, flush=True)
    (out_dir / "frames.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
'''


def _rewrite_prefix_recursive(obj: Any, old_prefix: str, new_prefix: str) -> Any:
    if isinstance(obj, str):
        norm_old_bs = old_prefix.replace("/", "\\")
        norm_old_fs = old_prefix.replace("\\", "/")
        if obj.startswith(norm_old_bs):
            return new_prefix.replace("/", "\\") + obj[len(norm_old_bs) :]
        if obj.startswith(norm_old_fs):
            return new_prefix.replace("\\", "/") + obj[len(norm_old_fs) :]
        return obj
    if isinstance(obj, list):
        return [_rewrite_prefix_recursive(v, old_prefix, new_prefix) for v in obj]
    if isinstance(obj, dict):
        return {k: _rewrite_prefix_recursive(v, old_prefix, new_prefix) for k, v in obj.items()}
    return obj


def _stage_isolated_project(slug: str, src_proj: Path) -> tuple[Path, Path, Path, SkinParams]:
    stage_dir = STAGE_ROOT / slug
    ingest_dst = stage_dir / "00_ingest"
    face_dst = stage_dir / "02_face"
    skin_dst = stage_dir / "03_skin"

    if ingest_dst.exists():
        shutil.rmtree(ingest_dst)
    if face_dst.exists():
        shutil.rmtree(face_dst)
    skin_dst.mkdir(parents=True, exist_ok=True)

    src_ingest = src_proj / "00_ingest"
    shutil.copytree(src_ingest, ingest_dst)

    # Rewrite any `masks_dir` / `00_ingest` paths inside staged audit.json so ZERO writes ever hit src_proj!
    old_ingest_s = str(src_ingest.resolve())
    new_ingest_s = str(ingest_dst.resolve())
    audit_raw = json.loads((ingest_dst / "audit.json").read_text(encoding="utf-8"))
    audit_rewritten = _rewrite_prefix_recursive(audit_raw, old_ingest_s, new_ingest_s)
    # Also handle any alternate drive/root prefixes pointing at the old ingest folder by checking relative suffix
    for v in audit_rewritten.get("views", []):
        md = v.get("masks_dir")
        if md and not str(Path(md).resolve()).startswith(new_ingest_s):
            parts = Path(md).parts
            if "00_ingest" in parts:
                idx = parts.index("00_ingest")
                v["masks_dir"] = str(ingest_dst.joinpath(*parts[idx + 1 :]))
    (ingest_dst / "audit.json").write_text(json.dumps(audit_rewritten, indent=2), encoding="utf-8")

    face_dst.mkdir(parents=True, exist_ok=True)
    src_face = src_proj / "02_face"
    for fname in ("face_fitted.npz", "face_fitted.blend"):
        shutil.copy2(src_face / fname, face_dst / fname)
    cam_raw = json.loads((src_face / "cameras.json").read_text(encoding="utf-8"))
    cam_rewritten = _rewrite_prefix_recursive(cam_raw, old_ingest_s, new_ingest_s)
    for cdata in cam_rewritten.values():
        md = cdata.get("masks_dir")
        if md and not str(Path(md).resolve()).startswith(new_ingest_s):
            parts = Path(md).parts
            if "00_ingest" in parts:
                idx = parts.index("00_ingest")
                cdata["masks_dir"] = str(ingest_dst.joinpath(*parts[idx + 1 :]))
    (face_dst / "cameras.json").write_text(json.dumps(cam_rewritten, indent=2), encoding="utf-8")

    recipe = json.loads((src_proj / "recipe.json").read_text(encoding="utf-8"))
    skin_params = SkinParams.model_validate(recipe["skin"])
    return ingest_dst / "audit.json", face_dst, skin_dst, skin_params


def _load_rgb_f32(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def _measure_nape_band_step_de(albedo_srgb: np.ndarray) -> dict[str, float]:
    """Measure the exact posterior nape window (`y=2320..2600` vs `y=2100..2300` at 4K) where
    the stale pre-finish `lat_post_scm` cutout previously punched grey shoulder bands."""
    h, w = albedo_srgb.shape[:2]
    y_a0, y_a1 = round(h * 2100 / 4096), round(h * 2300 / 4096)
    y_b0, y_b1 = round(h * 2320 / 4096), round(h * 2600 / 4096)
    x0, x1 = round(w * 200 / 4096), round(w * 900 / 4096)
    patch_above = albedo_srgb[y_a0:y_a1, x0:x1]
    patch_band = albedo_srgb[y_b0:y_b1, x0:x1]
    med_a = np.median(patch_above.reshape(-1, 3), axis=0)
    med_b = np.median(patch_band.reshape(-1, 3), axis=0)
    lab_a = cv2.cvtColor(np.clip(med_a.reshape(1, 1, 3) * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    lab_b = cv2.cvtColor(np.clip(med_b.reshape(1, 1, 3) * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    # Convert OpenCV 8-bit Lab back to CIE L*a*b* scale
    cie_a = np.array([lab_a[0] * (100.0 / 255.0), lab_a[1] - 128.0, lab_a[2] - 128.0])
    cie_b = np.array([lab_b[0] * (100.0 / 255.0), lab_b[1] - 128.0, lab_b[2] - 128.0])
    return {
        "above_median_rgb": [round(float(c), 4) for c in med_a],
        "band_median_rgb": [round(float(c), 4) for c in med_b],
        "nape_band_step_de": round(float(np.linalg.norm(cie_a - cie_b)), 4),
    }


def _measure_brow_and_eyeshadow(
    albedo_srgb: np.ndarray,
    dbg_npz: Path,
    manifest: BaseTopologyManifest,
) -> dict[str, Any]:
    d = np.load(dbg_npz)
    pos = d["pos"].astype(np.float32)
    hw = d["hw"].astype(np.float32)
    s = pos.shape[0]
    alb_s = cv2.resize(albedo_srgb, (s, s), interpolation=cv2.INTER_AREA)
    cl = np.asarray(manifest.eye_sockets["left"].center, dtype=np.float32)
    cr = np.asarray(manifest.eye_sockets["right"].center, dtype=np.float32)
    em = 0.5 * (cl + cr)
    ipd = max(float(np.linalg.norm(cl - cr)), 0.056)
    adx = np.abs(pos[..., 0] - em[0]) / ipd
    dy = (pos[..., 1] - em[1]) / ipd
    dz = (pos[..., 2] - em[2]) / ipd
    fore = (hw > 0.5) & (adx < 0.72) & (dz > 0.72) & (dz < 1.20) & (dy < 0.14)
    fm = np.median(alb_s[fore], axis=0)
    brow_zone = (hw > 0.5) & (adx > 0.16) & (adx < 0.92) & (dz >= 0.35) & (dz <= 0.50) & (dy < 0.14)
    eye_zone = (hw > 0.5) & (adx > 0.16) & (adx < 0.92) & (dz >= 0.12) & (dz <= 0.22) & (dy < 0.14)
    out: dict[str, Any] = {"fore_med_rgb": [round(float(c), 4) for c in fm]}
    if np.any(brow_zone):
        bv = alb_s[brow_zone]
        tan = (bv[:, 0] - bv[:, 2]) - (fm[0] - fm[2])
        diff = np.linalg.norm(bv - fm[None, :], axis=-1)
        out["brow_p90_tan_shift"] = round(float(np.percentile(tan, 90)), 4)
        out["brow_p90_rgb_diff"] = round(float(np.percentile(diff, 90)), 4)
    if np.any(eye_zone):
        ev = alb_s[eye_zone]
        out["eyeshadow_med_rgb"] = [round(float(c), 4) for c in np.median(ev, axis=0)]
    return out


def _compose_paired_sheet(
    title: str,
    before_dir: Path,
    after_dir: Path,
    views: list[str],
    out_path: Path,
    tile: int = 512,
) -> None:
    cols = len(views)
    pad = 8
    header = 34
    row_lbl = 24
    w = cols * tile + (cols + 1) * pad
    h = header + 2 * (tile + row_lbl + pad) + pad
    canvas = Image.new("RGB", (w, h), (26, 26, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title, fill=(240, 240, 245))

    for row_idx, (rlabel, rdir) in enumerate([("BEFORE (baseline 03_skin)", before_dir), ("AFTER (A08.2 03_skin)", after_dir)]):
        y0 = header + row_idx * (tile + row_lbl + pad)
        draw.text((12, y0 + 2), rlabel, fill=(220, 225, 235) if row_idx == 0 else (140, 245, 175))
        for ci, vname in enumerate(views):
            x0 = pad + ci * (tile + pad)
            img_p = rdir / f"{vname}.png"
            if img_p.exists():
                im = Image.open(img_p).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                canvas.paste(im, (x0, y0 + row_lbl))
            draw.rectangle([x0, y0 + row_lbl, x0 + 135, y0 + row_lbl + 20], fill=(18, 18, 22))
            draw.text((x0 + 6, y0 + row_lbl + 4), vname, fill=(235, 235, 240))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _compose_uv_diagnostic(metrics: dict[str, Any], out_path: Path, tile: int = 512) -> None:
    entries = [
        ("Rex BEFORE albedo", SUBJECTS["rex"]["baseline_proj"] / "03_skin/skin_albedo.png"),
        ("Rex A08.2 albedo", STAGE_ROOT / "rex/03_skin/skin_albedo.png"),
        ("Rex A08.2 confidence", STAGE_ROOT / "rex/03_skin/skin_confidence.png"),
        ("Vela BEFORE albedo", SUBJECTS["vela"]["baseline_proj"] / "03_skin/skin_albedo.png"),
        ("Vela A08.2 albedo", STAGE_ROOT / "vela/03_skin/skin_albedo.png"),
        ("Vela A08.2 confidence", STAGE_ROOT / "vela/03_skin/skin_confidence.png"),
    ]
    pad = 8
    header = 34
    lbl = 22
    w = 3 * tile + 4 * pad
    h = header + 2 * (tile + lbl + pad) + pad
    canvas = Image.new("RGB", (w, h), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), "A08.2 UV Albedo & Confidence Diagnostics (Rex Vitruvian + Vela MPFB2)", fill=(240, 240, 245))
    for idx, (label, path) in enumerate(entries):
        r, c = divmod(idx, 3)
        x0 = pad + c * (tile + pad)
        y0 = header + r * (tile + lbl + pad)
        draw.text((x0 + 4, y0 + 2), label, fill=(210, 220, 235))
        if path.exists():
            im = Image.open(path).convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0 + lbl))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify A08.2 upstream 03_skin fixes on Rex & Vela.")
    parser.add_argument("--skip-bake", action="store_true", help="Reuse existing staged 03_skin outputs.")
    parser.add_argument("--skip-render", action="store_true", help="Skip Blender Cycles rendering.")
    parser.add_argument("--samples", type=int, default=64)
    args = parser.parse_args()

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"subjects": {}}

    for slug, info in SUBJECTS.items():
        src_proj: Path = info["baseline_proj"]
        manifest = BaseTopologyManifest.model_validate_json(
            (src_proj / "01_base/base_manifest.json").read_text(encoding="utf-8")
        )
        t0 = time.monotonic()
        if not args.skip_bake or not (STAGE_ROOT / slug / "03_skin/skin_bake_report.json").exists():
            audit_p, face_dst, skin_dst, skin_params = _stage_isolated_project(slug, src_proj)
            audit = IngestAudit.model_validate_json(audit_p.read_text(encoding="utf-8"))
            print(f"\n=== [A08.2] Baking 4K 03_skin for {slug} ({info['label']}) ===", flush=True)
            bake_rep = run_bake_skin_pbr(manifest, audit, face_dst, skin_params, skin_dst)
            bake_sec = round(time.monotonic() - t0, 2)
        else:
            skin_dst = STAGE_ROOT / slug / "03_skin"
            bake_rep = json.loads((skin_dst / "skin_bake_report.json").read_text(encoding="utf-8"))
            bake_sec = 0.0

        npz = np.load(src_proj / "02_face/face_fitted.npz")
        verts = npz["verts"].astype(np.float32)
        faces = npz["faces"].astype(np.int64)
        tri_uvs = npz["tri_uvs"].astype(np.float32)
        head_weight = npz["head_weight"].astype(np.float32)

        alb_before = _load_rgb_f32(src_proj / "03_skin/skin_albedo.png")
        alb_after = _load_rgb_f32(skin_dst / "skin_albedo.png")
        collar_before = measure_collar_diagonal_step_de(verts, faces, tri_uvs, head_weight, alb_before)
        collar_after = measure_collar_diagonal_step_de(verts, faces, tri_uvs, head_weight, alb_after)

        codex_collar = None
        codex_p: Path = info["codex_albedo"]
        if codex_p.exists():
            codex_collar = measure_collar_diagonal_step_de(verts, faces, tri_uvs, head_weight, _load_rgb_f32(codex_p))

        brow_before = _measure_brow_and_eyeshadow(alb_before, src_proj / "03_skin/_bake_debug.npz", manifest)
        brow_after = _measure_brow_and_eyeshadow(alb_after, skin_dst / "_bake_debug.npz", manifest)

        sub_entry: dict[str, Any] = {
            "label": info["label"],
            "adapter_id": manifest.adapter_id,
            "bake_seconds": bake_sec,
            "body_harmonize_delta_e_before": bake_rep.get("body_harmonize_delta_e_before"),
            "body_harmonize_delta_e_after": bake_rep.get("body_harmonize_delta_e_after"),
            "collar_before_a02": collar_before,
            "collar_before_codex": codex_collar,
            "collar_after_a08_2": collar_after,
            "beard_decomp": bake_rep.get("beard_decomp"),
            "brow_suppression": bake_rep.get("brow_suppression"),
            "brow_eyeshadow_before": brow_before,
            "brow_eyeshadow_after": brow_after,
        }
        if slug == "rex":
            sub_entry["nape_band_before"] = _measure_nape_band_step_de(alb_before)
            sub_entry["nape_band_after"] = _measure_nape_band_step_de(alb_after)

        summary["subjects"][slug] = sub_entry
        print(f"[A08.2:{slug}] collar_before_a02={collar_before}", flush=True)
        print(f"[A08.2:{slug}] collar_after_a08_2={collar_after}", flush=True)
        print(f"[A08.2:{slug}] body_de_after={bake_rep.get('body_harmonize_delta_e_after')} brow_after={brow_after}", flush=True)

    if not args.skip_render:
        if GPU_LOCK_PATH.exists():
            raise RuntimeError(f"GPU lock active at {GPU_LOCK_PATH}; aborting Cycles render.")
        blender = find_blender()
        if blender is None:
            raise RuntimeError("Blender executable not found.")

        script_file = STAGE_ROOT / "_render_cycles_skin05.py"
        spec_file = STAGE_ROOT / "_render_cycles_skin05.json"
        script_file.write_text(BLENDER_CYCLES_SCRIPT, encoding="utf-8")

        jobs = []
        for slug, info in SUBJECTS.items():
            src_proj = info["baseline_proj"]
            manifest_p = src_proj / "01_base/base_manifest.json"
            jobs.append(
                {
                    "blend": str(src_proj / "03_skin/skin_baked.blend"),
                    "manifest": str(manifest_p),
                    "out": str(STAGE_ROOT / "renders" / f"{slug}_before"),
                }
            )
            jobs.append(
                {
                    "blend": str(STAGE_ROOT / slug / "03_skin/skin_baked.blend"),
                    "manifest": str(manifest_p),
                    "out": str(STAGE_ROOT / "renders" / f"{slug}_after"),
                }
            )

        spec = {
            "samples": int(args.samples),
            "resolution": [1024, 1024],
            "views": CYCLES_VIEWS,
            "jobs": jobs,
        }
        spec_file.write_text(json.dumps(spec, indent=2), encoding="utf-8")

        optix_cache = REPO_ROOT / "quality" / ".optix_cache"
        optix_cache.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.setdefault("OPTIX_CACHE_PATH", str(optix_cache))

        print("\n=== [A08.2] Rendering matched Cycles OptiX 64-sample AgX views ===", flush=True)
        proc = subprocess.run(
            [str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script_file), "--", str(spec_file)],
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Cycles verification render failed (exit {proc.returncode})")

        vnames = [v["name"] for v in CYCLES_VIEWS]
        for slug, info in SUBJECTS.items():
            sheet_p = EVIDENCE_DIR / f"{slug}_a08_2_paired_cycles.png"
            _compose_paired_sheet(
                f"A08.2 Paired Cycles (64 spp AgX 85mm): {info['label']}",
                STAGE_ROOT / "renders" / f"{slug}_before",
                STAGE_ROOT / "renders" / f"{slug}_after",
                vnames,
                sheet_p,
                tile=480,
            )
            summary["subjects"][slug]["paired_cycles_sheet"] = str(sheet_p.relative_to(REPO_ROOT))
            # Also copy key individual after renders for high-res macro inspection
            for keep_v in ("yaw+000", "yaw+045", "yaw+180", "lower_macro", "brow_macro"):
                src_v = STAGE_ROOT / "renders" / f"{slug}_after" / f"{keep_v}.png"
                if src_v.exists():
                    shutil.copy2(src_v, EVIDENCE_DIR / f"{slug}_a08_2_{keep_v}.png")

    diag_uv_p = EVIDENCE_DIR / "uv_collar_confidence_diagnostic.png"
    _compose_uv_diagnostic(summary, diag_uv_p, tile=512)
    summary["uv_diagnostic_sheet"] = str(diag_uv_p.relative_to(REPO_ROOT))

    # Hash final artifacts for provenance
    hashes: dict[str, str] = {}
    for p in sorted(EVIDENCE_DIR.glob("*.png")):
        hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    summary["artifact_sha256"] = hashes

    metrics_p = EVIDENCE_DIR / "a08_2_collar_metrics.json"
    metrics_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[A08.2] Saved metrics -> {metrics_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

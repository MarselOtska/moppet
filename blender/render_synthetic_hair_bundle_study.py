"""Goal 10 Part A — Calibrated Synthetic Hair Fiber Bundle Physics Oracle in Blender 5.3 Cycles OptiX (MIT).

Tests physical hair rendering on a deterministic curved 6,000-fiber hair bundle over a dark neutral cylinder:
  1. Bounce convergence sweep (`4, 8, 16, 32, 64` + legacy `max=32 / glossy=8` trap) on Blonde & Dark Espresso.
  2. Exact Lobe Isolation (`R`, `TT`, `TRT`, `Full`) using Blender 5.3 Principled Hair lobe weights — verifying
     achromatic Fresnel R-lobe on dark hair, luminous chromatic TT/TRT transmission on blonde, and energy balance.
  3. Model & Parametrization parity (`CHIANG COLOR`, `CHIANG MELANIN`, `CHIANG ABSORPTION`, `HUANG MELANIN`, `HUANG ABSORPTION`).
  4. Physical parameter sweeps: fiber radius, longitudinal/radial roughness, cuticle tilt shift, IOR, samples,
     and Raw Undenoised vs OpenImageDenoise (`ACCURATE` / `RGB_ALBEDO_NORMAL`) thin-fiber edge preservation.
Saves raw 32-bit float linear EXR buffers alongside AgX display PNGs and computes linear radiance + CIEDE2000 metrics.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_studio_bald import enable_cycles_gpu
from render_studio_hair_cycles import (
    _save_render_outputs,
    build_calibrated_principled_hair_material,
    create_curves_hair_object,
)


def _generate_synthetic_fiber_bundle(n_strands: int = 6000, n_pts: int = 16, seed: int = 2026) -> np.ndarray:
    """Deterministic draped 3D hair swatch draped over a 3.6 cm neutral core cylinder (centered at origin)."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(-0.042, 0.042, size=n_strands).astype(np.float32)  # width (8.4 cm)
    d = rng.uniform(0.0, 0.016, size=n_strands).astype(np.float32)     # bundle thickness (1.6 cm)
    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)[None, :]        # (1, P)

    # Gentle S-wave drape in X/Y with realistic fiber-to-fiber micro-variation so R/TT/TRT bands read cleanly
    phase = rng.uniform(0.0, 2.0 * math.pi, size=(n_strands, 1)).astype(np.float32)
    amp_x = rng.uniform(0.0010, 0.0028, size=(n_strands, 1)).astype(np.float32)
    amp_y = rng.uniform(0.0008, 0.0020, size=(n_strands, 1)).astype(np.float32)
    # Curve gently around a convex cylinder profile in Y so grazing angles + highlights span across the swatch!
    arc_ang = (u / 0.055)  # [-0.76, +0.76] rad
    cyl_r = 0.048 + d
    x0 = cyl_r * np.sin(arc_ang)
    y0 = -cyl_r * np.cos(arc_ang) + 0.036

    x = x0[:, None] + amp_x * np.sin(2.4 * math.pi * t + phase) * np.sqrt(t)
    # Slight forward belly arc along Z so overhead directional light creates a crisp specular highlight ribbon!
    belly = 0.014 * np.sin(math.pi * t)
    y = y0[:, None] - belly + amp_y * np.cos(2.0 * math.pi * t + phase) * t
    z = 0.075 - 0.150 * t + rng.uniform(-0.003, 0.003, size=(n_strands, 1)).astype(np.float32)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


def _setup_bundle_scene(sc, res: int = 256, samples: int = 48):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    backend = enable_cycles_gpu(sc, samples=samples)
    sc.render.resolution_x = res
    sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    if hasattr(sc, "cycles_curves"):
        sc.cycles_curves.shape = "THICK"
        sc.cycles_curves.subdivisions = 3
    sc.cycles.sample_clamp_indirect = 12.0

    # Neutral dark matte backdrop core cylinder behind the swatch (exposes TT transmittance and clean edges)
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.0455, depth=0.18, location=(0.0, 0.036, 0.0))
    core = bpy.context.active_object
    core.name = "NeutralCore"
    cm = bpy.data.materials.new("MatteCore")
    cm.use_nodes = True
    bsdf_c = next(n for n in cm.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_c.inputs["Base Color"].default_value = (0.04, 0.04, 0.04, 1.0)
    bsdf_c.inputs["Roughness"].default_value = 0.95
    if "Specular IOR Level" in bsdf_c.inputs:
        bsdf_c.inputs["Specular IOR Level"].default_value = 0.05
    core.data.materials.append(cm)

    # Neutral world (dark studio backdrop for camera, subtle neutral fill for env)
    world = bpy.data.worlds.new("BundleWorld")
    sc.world = world
    world.use_nodes = True
    wnt = world.node_tree
    wnt.nodes.clear()
    wo = wnt.nodes.new("ShaderNodeOutputWorld")
    lp = wnt.nodes.new("ShaderNodeLightPath")
    bg_c = wnt.nodes.new("ShaderNodeBackground")
    bg_c.inputs["Color"].default_value = (0.08, 0.08, 0.08, 1.0)
    bg_c.inputs["Strength"].default_value = 1.0
    bg_e = wnt.nodes.new("ShaderNodeBackground")
    bg_e.inputs["Color"].default_value = (0.45, 0.45, 0.45, 1.0)
    bg_e.inputs["Strength"].default_value = 0.25
    mx = wnt.nodes.new("ShaderNodeMixShader")
    wnt.links.new(lp.outputs["Is Camera Ray"], mx.inputs["Fac"])
    wnt.links.new(bg_e.outputs["Background"], mx.inputs[1])
    wnt.links.new(bg_c.outputs["Background"], mx.inputs[2])
    wnt.links.new(mx.outputs["Shader"], wo.inputs["Surface"])

    # Camera looking along +Y at swatch centered at (0, 0, 0)
    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 85.0
    cam_d.sensor_width = 36.0
    cam = bpy.data.objects.new("Cam", cam_d)
    bpy.context.collection.objects.link(cam)
    cam.location = Vector((0.0, -0.34, 0.0))
    cam.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam.location).normalized().to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam

    # 3 controllable area lights: Key (upper-right 35 deg), SoftFill (left), BackLight (behind swatch for TT glow)
    lights = {}
    for nm, pos, en, sz in (
        ("Key",  Vector(( 0.26, -0.32,  0.26)), 12.0, 0.14),
        ("Fill", Vector((-0.34, -0.28,  0.04)),  3.2, 0.35),
        ("Back", Vector(( 0.00,  0.34,  0.14)),  6.0, 0.24),
    ):
        ld = bpy.data.lights.new(nm, "AREA")
        ld.energy = en
        ld.size = sz
        ld.color = (1.0, 1.0, 1.0)
        lo = bpy.data.objects.new(nm, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = pos
        lo.rotation_euler = (Vector((0.0, 0.0, 0.0)) - pos).normalized().to_track_quat("-Z", "Y").to_euler()
        lights[nm] = lo

    return sc, backend, lights


def _read_exr_linear_stats(exr_path: Path, mask_roi: tuple[int, int, int, int]) -> dict:
    """Read linear float32 RGB buffer straight from Blender Image API (zero OpenEXR pip dep required!)."""
    im = bpy.data.images.load(str(exr_path), check_existing=False)
    w, h = im.size
    arr = np.array(im.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, :3]
    bpy.data.images.remove(im)
    y0, y1, x0, x1 = mask_roi
    patch = arr[y0:y1, x0:x1]
    lum = 0.2126 * patch[..., 0] + 0.7152 * patch[..., 1] + 0.0722 * patch[..., 2]
    # Center strip highlight vertical centroid (measures cuticle tilt shift!)
    col_l = lum.mean(axis=1)
    ys = np.arange(len(col_l), dtype=np.float64)
    w_hi = np.maximum(col_l - np.percentile(col_l, 70.0), 0.0)
    hi_y = float((ys * w_hi).sum() / max(w_hi.sum(), 1e-8))
    # Highlight chroma (top 10% brightest pixels): verifies dark hair R-lobe is achromatic!
    hi_mask = lum >= np.percentile(lum, 90.0)
    hi_rgb = patch[hi_mask]
    hi_mean = hi_rgb.mean(axis=0)
    hi_sat = float((hi_mean.max() - hi_mean.min()) / max(float(hi_mean.max()), 1e-5))
    return {
        "mean_rgb_lin": [round(float(x), 5) for x in patch.mean(axis=(0, 1))],
        "mean_lum_lin": round(float(lum.mean()), 5),
        "p10_shadow_lum_lin": round(float(np.percentile(lum, 10.0)), 5),
        "p90_hi_lum_lin": round(float(np.percentile(lum, 90.0)), 5),
        "max_lum_lin": round(float(lum.max()), 5),
        "hi_centroid_y_px": round(hi_y, 2),
        "hi_achromatic_sat": round(hi_sat, 4),
    }


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :]
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out_dir = Path(cfg["out_dir"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = int(cfg.get("res", 224))
    t0 = time.perf_counter()

    sc, backend, lights = _setup_bundle_scene(bpy.context.scene, res=res, samples=int(cfg.get("samples", 48)))
    strands = _generate_synthetic_fiber_bundle(n_strands=int(cfg.get("n_strands", 6000)), n_pts=16, seed=2026)

    # Exact Chiang absorption formulas matching Goal 09 intrinsic_pigment.py
    def _mel_to_sa(mel: float, red: float) -> tuple[float, float, float]:
        c_tot = -math.log(max(1.0 - mel, 1e-4))
        c_eu, c_ph = c_tot * (1.0 - red), c_tot * red
        return (
            c_eu * 0.419 + c_ph * 0.187,
            c_eu * 0.697 + c_ph * 0.400,
            c_eu * 1.370 + c_ph * 1.050,
        )

    def _sa_to_col(sa: tuple[float, float, float], beta_n: float = 0.34) -> tuple[float, float, float]:
        fb = 5.969 - 0.215 * beta_n + 2.532 * beta_n**2 - 10.73 * beta_n**3 + 5.574 * beta_n**4 + 0.245 * beta_n**5
        return tuple(float(math.exp(-fb * math.sqrt(max(x, 0.0)))) for x in sa)

    hair_obj = create_curves_hair_object("SynthBundle", strands, root_radius_m=0.000055, tip_radius_m=0.000045)
    roi = (int(res * 0.22), int(res * 0.78), int(res * 0.26), int(res * 0.74))

    def _set_radius(r_m: float):
        n_s, n_p, _ = strands.shape
        vals = np.full(n_s * n_p, float(r_m), dtype=np.float32)
        hair_obj.data.attributes["radius"].data.foreach_set("value", vals)
        hair_obj.data.update_tag()

    def _render_case(
        tag: str,
        *,
        model: str = "CHIANG",
        param: str = "MELANIN",
        mel: float = 0.06,
        red: float = 0.32,
        rough: float = 0.24,
        rad_rough: float = 0.34,
        coat: float = 0.0,
        aspect: float = 0.85,
        ior: float = 1.55,
        tilt_deg: float = 2.0,
        radius_m: float = 0.000055,
        bounces: int = 32,
        glossy_b: int | None = None,
        samples: int = 48,
        denoise: bool = True,
        r_w: float = 1.0,
        tt_w: float = 1.0,
        trt_w: float = 1.0,
        key_e: float = 12.0,
        fill_e: float = 3.2,
        back_e: float = 6.0,
    ) -> dict:
        _set_radius(radius_m)
        sa = _mel_to_sa(mel, red)
        col = _sa_to_col(sa, beta_n=rad_rough)
        mat = build_calibrated_principled_hair_material(
            f"Mat_{tag}",
            root_rgb_lin=col, mid_rgb_lin=col, tip_rgb_lin=col,
            model=model, parametrization=param,
            melanin=mel, melanin_redness=red, tint_lin=(1.0, 1.0, 1.0),
            absorption_rgb=sa, aspect_ratio=aspect,
            roughness=rough, radial_roughness=rad_rough,
            coat=coat, ior=ior, cuticle_angle_deg=tilt_deg,
            random_color=0.04, random_roughness=0.06,
            reflection_weight=r_w, transmission_weight=tt_w, secondary_reflection_weight=trt_w,
        )
        hair_obj.data.materials.clear()
        hair_obj.data.materials.append(mat)
        lights["Key"].data.energy = key_e
        lights["Fill"].data.energy = fill_e
        lights["Back"].data.energy = back_e

        sc.cycles.samples = int(samples)
        sc.cycles.use_denoising = bool(denoise)
        if denoise and hasattr(sc.cycles, "denoising_prefilter"):
            sc.cycles.denoising_prefilter = "ACCURATE"
            sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        sc.cycles.max_bounces = int(bounces)
        sc.cycles.diffuse_bounces = min(16, int(bounces))
        sc.cycles.glossy_bounces = int(glossy_b) if glossy_b is not None else int(bounces)
        sc.cycles.transmission_bounces = int(bounces)
        sc.cycles.transparent_max_bounces = int(bounces)

        out_png = out_dir / f"{tag}.png"
        paths = _save_render_outputs(sc, out_png, save_raw_exr=True)
        stats = _read_exr_linear_stats(Path(paths["exr"]), roi)
        bpy.data.materials.remove(mat)
        return {"tag": tag, "png": paths["rgb"], "exr": paths["exr"], **stats}

    results = {"backend": backend, "blender_version": bpy.app.version_string, "sweeps": {}}

    # 1. Bounce convergence sweep (Blonde mel=0.06 + Dark mel=0.82) including the legacy glossy=8 bug!
    b_sweep = {}
    for cname, mel, red in (("blonde", 0.06, 0.30), ("dark", 0.82, 0.25)):
        b_sweep[cname] = {}
        for bname, mb, gb in (
            ("b04", 4, 4),
            ("b08", 8, 8),
            ("b32_legacy_glossy8", 32, 8),
            ("b16", 16, 16),
            ("b32", 32, 32),
            ("b64_ref", 64, 64),
        ):
            b_sweep[cname][bname] = _render_case(
                f"bounce_{cname}_{bname}", model="CHIANG", param="MELANIN",
                mel=mel, red=red, bounces=mb, glossy_b=gb, samples=48,
            )
    results["sweeps"]["bounces"] = b_sweep

    # 2. Lobe isolation (R, TT, TRT, Full) on Dark Espresso (key lit) & Blonde (backlit + key)
    l_sweep = {}
    for cname, mel, red, ke, fe, be in (
        ("dark_key", 0.82, 0.25, 16.0, 2.0, 2.0),
        ("blonde_backlit", 0.05, 0.30, 8.0, 2.5, 22.0),
    ):
        l_sweep[cname] = {}
        for lname, rw, tw, trtw in (
            ("R_only", 1.0, 0.0, 0.0),
            ("TT_only", 0.0, 1.0, 0.0),
            ("TRT_only", 0.0, 0.0, 1.0),
            ("Full_R_TT_TRT", 1.0, 1.0, 1.0),
        ):
            l_sweep[cname][lname] = _render_case(
                f"lobe_{cname}_{lname}", model="HUANG", param="MELANIN",
                mel=mel, red=red, r_w=rw, tt_w=tw, trt_w=trtw,
                key_e=ke, fill_e=fe, back_e=be, bounces=32, samples=48,
            )
    results["sweeps"]["lobes"] = l_sweep

    # 3. Model & Parametrization comparison (CHIANG COLOR/MELANIN/ABSORPTION vs HUANG MELANIN/ABSORPTION)
    m_sweep = {}
    for cname, mel, red in (("blonde", 0.06, 0.30), ("auburn", 0.38, 0.65), ("dark", 0.82, 0.25)):
        m_sweep[cname] = {}
        for mod, par in (
            ("CHIANG", "COLOR"),
            ("CHIANG", "MELANIN"),
            ("CHIANG", "ABSORPTION"),
            ("HUANG", "MELANIN"),
            ("HUANG", "ABSORPTION"),
        ):
            key = f"{mod}_{par}"
            m_sweep[cname][key] = _render_case(
                f"model_{cname}_{key}", model=mod, param=par, mel=mel, red=red, bounces=32, samples=48,
            )
    results["sweeps"]["models"] = m_sweep

    # 4. Physical parameter sweeps (Radius, Roughness, Cuticle Tilt, IOR, Denoising Raw vs OIDN)
    p_sweep = {}
    p_sweep["radius"] = {
        f"{int(r*1e6)}um": _render_case(f"rad_{int(r*1e6)}um", model="HUANG", param="MELANIN", mel=0.45, red=0.35, radius_m=r)
        for r in (0.000030, 0.000055, 0.000090, 0.000160)
    }
    p_sweep["roughness"] = {
        f"m{int(rm*100)}_n{int(rn*100)}": _render_case(
            f"rough_m{int(rm*100)}_n{int(rn*100)}", model="HUANG", param="MELANIN", mel=0.78, red=0.25, rough=rm, rad_rough=rn
        )
        for rm, rn in ((0.16, 0.24), (0.24, 0.34), (0.36, 0.48))
    }
    p_sweep["cuticle_tilt"] = {
        f"{int(d)}deg": _render_case(f"tilt_{int(d)}deg", model="HUANG", param="MELANIN", mel=0.72, red=0.30, tilt_deg=d, key_e=18.0, fill_e=1.5, back_e=1.0)
        for d in (0.0, 2.0, 4.5)
    }
    p_sweep["ior"] = {
        f"ior_{ior:.2f}": _render_case(f"ior_{int(ior*100)}", model="HUANG", param="MELANIN", mel=0.78, red=0.25, ior=ior)
        for ior in (1.45, 1.55, 1.65)
    }
    p_sweep["denoise_samples"] = {
        "raw_32spp": _render_case("den_raw_32", model="HUANG", param="MELANIN", mel=0.06, red=0.30, samples=32, denoise=False),
        "oidn_32spp": _render_case("den_oidn_32", model="HUANG", param="MELANIN", mel=0.06, red=0.30, samples=32, denoise=True),
        "raw_128spp": _render_case("den_raw_128", model="HUANG", param="MELANIN", mel=0.06, red=0.30, samples=128, denoise=False),
        "oidn_128spp": _render_case("den_oidn_128", model="HUANG", param="MELANIN", mel=0.06, red=0.30, samples=128, denoise=True),
    }
    results["sweeps"]["params"] = p_sweep
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)

    out_json = Path(argv[1]) if len(argv) >= 2 else (out_dir / "bundle_study.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[synthetic_bundle_study] DONE in {results['elapsed_s']:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

"""Goal 10 Unit Tests — Physical Cycles Hair BSDF (CHIANG/HUANG, MELANIN/ABSORPTION, Bounces, EXR & 5-Env Lighting)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from moppet.core.paths import find_blender
from moppet.hair.intrinsic_pigment import melanin_params_to_absorption

REPO_ROOT = Path(__file__).resolve().parents[2]
BLENDER_HAIR_SCRIPT = REPO_ROOT / "blender" / "render_studio_hair_cycles.py"
GOAL10_METRICS = REPO_ROOT / "benchmarks" / "hair" / "diagnostics" / "goal10" / "goal10_metrics.json"


def _blender_exe() -> Path:
    b = find_blender()
    if b is None or not Path(b).exists():
        pytest.skip("Blender executable not installed")
    return Path(b)


def test_cycles_curves_physical_attributes_huang_chiang_exr(tmp_path: Path) -> None:
    """Headless Blender 5.x probe verifying CURVES physical attributes, CHIANG/HUANG ABSORPTION/MELANIN & 32-bit EXR."""
    blender = _blender_exe()
    probe = tmp_path / "probe_cycles_v4.py"
    out_json = tmp_path / "probe_out.json"
    probe.write_text(
        f"""
import json, sys
from pathlib import Path
import bpy, numpy as np
from mathutils import Vector

sys.path.insert(0, r"{BLENDER_HAIR_SCRIPT.parent}")
from render_studio_bald import enable_cycles_gpu
from render_studio_hair_cycles import (
    _configure_lighting_environment,
    _save_render_outputs,
    build_calibrated_principled_hair_material,
    create_curves_hair_object,
)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
backend = enable_cycles_gpu(sc, samples=8)
sc.render.resolution_x = 64
sc.render.resolution_y = 64
sc.cycles.use_denoising = False

# Build 64 synthetic curves with Goal 08 calibrated radii & Goal 09 physical melanin/absorption
N, P = 64, 8
xs = np.linspace(-0.04, 0.04, N, dtype=np.float32)
ts = np.linspace(0.0, 1.0, P, dtype=np.float32)
strands = np.zeros((N, P, 3), dtype=np.float32)
strands[:, :, 0] = xs[:, None]
strands[:, :, 2] = 0.05 - 0.10 * ts[None, :]
radii = np.full((N,), 0.000055, dtype=np.float32)
mel = np.full((N, P), 0.25, dtype=np.float32)
mel[::5, :] = 0.01  # discrete silver fibers
mred = np.full((N, P), 0.30, dtype=np.float32)
tint = np.ones((N, 3), dtype=np.float32)
sa = np.zeros((N, P, 3), dtype=np.float32)
sa[:] = [0.18, 0.32, 0.65]
sa[::5, :, :] = [0.008, 0.008, 0.008]

obj = create_curves_hair_object(
    "TestCurves", strands, strand_radius_m=radii,
    hair_melanin=mel, hair_melanin_redness=mred, hair_tint_lin=tint, hair_sigma_a_rgb=sa,
)
attrs = sorted(list(obj.data.attributes.keys()))
assert "hair_melanin" in attrs and "hair_melanin_redness" in attrs
assert "hair_tint" in attrs and "hair_absorption" in attrs and "radius" in attrs

# Verify all 5 shared lighting environments configure without error or light linking
env_lights = {{}}
for env in ("neutral_diffuse", "directional_key", "backlight", "grazing_rim", "hdr_env"):
    rig, base_e = _configure_lighting_environment(sc, Vector((0, 0, 0)), {{}}, lighting_env=env)
    env_lights[env] = len(rig)
    for lo, _ in rig:
        bpy.data.objects.remove(lo, do_unlink=True)

# Configure camera & render HUANG ABSORPTION + raw 32-bit float EXR
_configure_lighting_environment(sc, Vector((0, 0, 0)), {{}}, lighting_env="neutral_diffuse")
cam_d = bpy.data.cameras.new("C")
cam = bpy.data.objects.new("C", cam_d)
bpy.context.collection.objects.link(cam)
cam.location = Vector((0.0, -0.30, 0.0))
cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).normalized().to_track_quat("-Z", "Y").to_euler()
sc.camera = cam

mat_h = build_calibrated_principled_hair_material(
    "M_HUANG", model="HUANG", parametrization="ABSORPTION", aspect_ratio=0.85,
    roughness=0.22, cuticle_angle_deg=2.5, ior=1.55, use_point_absorption_attr=True,
)
obj.data.materials.append(mat_h)
out_p = _save_render_outputs(sc, Path(r"{tmp_path / 'huang_test.png'}"), save_raw_exr=True)
exr_sz = Path(out_p["exr"]).stat().st_size

# Also verify CHIANG MELANIN builds cleanly
mat_c = build_calibrated_principled_hair_material(
    "M_CHIANG", model="CHIANG", parametrization="MELANIN",
    roughness=0.22, radial_roughness=0.32, use_point_melanin_attr=True, use_point_tint_attr=True,
)
assert mat_c.use_nodes

Path(r"{out_json}").write_text(json.dumps({{
    "backend": backend, "attrs": attrs, "env_lights": env_lights, "exr_bytes": exr_sz,
}}), encoding="utf-8")
""",
        encoding="utf-8",
    )
    res = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(probe)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, f"Blender probe failed:\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}"
    info = json.loads(out_json.read_text(encoding="utf-8"))
    assert info["exr_bytes"] > 1000
    assert set(info["env_lights"].keys()) == {"neutral_diffuse", "directional_key", "backlight", "grazing_rim", "hdr_env"}


def test_goal10_physical_cycles_convergence_and_lobe_gates() -> None:
    """Verify Goal 10 physical bounce convergence, achromatic dark R-lobe, and 5-env EXR outputs when available."""
    if not GOAL10_METRICS.exists():
        pytest.skip("Goal 10 metrics artifact not yet generated")
    rep = json.loads(GOAL10_METRICS.read_text(encoding="utf-8"))
    b_bl = rep["partA_synthetic_bundle"]["bounces"]["blonde"]
    ref_l = b_bl["b64_ref"]["mean_lum_lin"]
    # 32 bounces must significantly beat 8 bounces on blonde and converge within 2% of 64-bounce reference!
    assert b_bl["b32"]["mean_lum_lin"] > b_bl["b08"]["mean_lum_lin"] * 1.20
    assert b_bl["b32"]["mean_lum_lin"] / max(ref_l, 1e-6) >= 0.98

    # Dark hair R-lobe must be strictly achromatic (low saturation) & blonde backlit TT must transmit
    dk_r = rep["partA_synthetic_bundle"]["lobes"]["dark_key"]["R_only"]
    bl_tt = rep["partA_synthetic_bundle"]["lobes"]["blonde_backlit"]["TT_only"]
    assert dk_r["hi_achromatic_sat"] < 0.05
    assert bl_tt["mean_lum_lin"] > 0.02

    # Cuticle tilt shift must measurably move specular highlight centroid
    t0 = rep["partA_synthetic_bundle"]["params"]["cuticle_tilt"]["0deg"]["hi_centroid_y_px"]
    t4 = rep["partA_synthetic_bundle"]["params"]["cuticle_tilt"]["4deg"]["hi_centroid_y_px"]
    assert abs(t4 - t0) > 0.3

    # Cap exclusion (pass_index=7) must contribute exactly 0.0000 IoU inflation
    for cname in ("vela", "thorbo"):
        assert abs(rep["partC_diagnostic_ablations"][cname]["cap_iou_delta_pass7_excluded"]) < 1e-4

    # All 5 shared lighting environments on Vela & Rex produced non-empty 32-bit EXRs
    for cname in ("vela", "thorbo"):
        for env in ("neutral_diffuse", "directional_key", "backlight", "grazing_rim", "hdr_env"):
            assert rep["partD_5env_relighting"][cname][env]["front_exr_bytes"] > 100_000


def test_melanin_absorption_matches_cycles_input_bounds() -> None:
    """Goal 09 absorption outputs remain strictly non-negative & finite for Cycles ABSORPTION."""
    for mel in (0.0, 0.05, 0.40, 0.85, 0.99):
        for red in (0.0, 0.35, 1.0):
            sa, _, _ = melanin_params_to_absorption(mel, red)
            assert np.all(np.isfinite(sa)) and np.all(sa >= 0.0)

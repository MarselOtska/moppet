"""Plan V4 A11 / A11.2 Pre-Integration & Multi-Identity Cohort Bundle Verification Tests.

Validates:
  1. All 22 unified `v4-a11-preint` (Rex Thorbo, Vitruvian CC0 bearded male) `moppet.v4.evidence/1`
     records are accepted, pass their thresholds, and reference one single `hero_lod0.glb` SHA-256.
  2. All 22 unified `v4-a11-vela-marr` (Vela Marr, MPFB2 clean-shaven female) `moppet.v4.evidence/1`
     records are accepted, pass their thresholds, reference one single `hero_lod0.glb` SHA-256,
     and enforce the clean-shaven invariant (0 beard/stubble meshes imposed).
  3. Real `2560x1440` RTX 4090 WebGPU performance telemetry satisfies hardware WebGPU, 1x/3x 60 FPS,
     incremental hero (`<= 2.0 ms`), pre-warmed resident bidirectional LOD0..4..0 sweep (`<= 16.67 ms`),
     automatic screen-height hysteresis, morph array (`<= 256 MiB`), sampler (`<= 16`), and zero-fallback budgets.
  4. Commercial license manifest & model registry quarantine every restricted/non-commercial model.
  5. Frozen `evaluation-profile.yaml` SHA-256 remains unmodified.
"""

from __future__ import annotations

import json
from pathlib import Path

from moppet.aaa2027.v4.criteria import PROFILE_PATH, sha256_file
from moppet.aaa2027.v4.evidence import check_record, disposition

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = ROOT / "quality" / "aaa2027" / "v4" / "runtime"
A11_DIR = RUNTIME_DIR / "a11_preint"
A11_EVIDENCE_DIR = RUNTIME_DIR / "evidence" / "v4-a11-preint"
VELA_DIR = RUNTIME_DIR / "a11_vela_marr"
VELA_EVIDENCE_DIR = RUNTIME_DIR / "evidence" / "v4-a11-vela-marr"
MODEL_REGISTRY = ROOT / "quality" / "aaa2027" / "model-registry.json"
LICENSE_MANIFEST = ROOT / "quality" / "aaa2027" / "license-manifest.json"
FROZEN_EVAL_PROFILE_SHA256 = "040c701afb88f951ed8a0a1e0c5c0c8b0ffbbe5ab99e924fbc6dcaceaeafc916"

EXPECTED_22_CRITERIA = (
    "A00.camera.preset_angle_max_err_deg",
    "A00.aov.radiance_vs_parameter_labelled",
    "A03.control_order.max_abs_weight_delta",
    "A04.eye.assembly_well_formed",
    "A05.oral.parts_labelled",
    "A05.oral.teeth_gums_tris",
    "A05.oral.tongue_tris",
    "A05.oral.dental_nonrigid_mm",
    "A05.oral.open_pose_penetration_mm",
    "A06.wrinkle.neutral_lab_de",
    "A06.wrinkle.normal_delta_deg",
    "A06.wrinkle.asymmetry_ratio",
    "A07.lod.facial_controls_retained",
    "A07.lod.facial_fiber_continuity",
    "A07.lod.oral_present",
    "A07.lod.silhouette_iou_min",
    "A07.mem.morph_texture_mib",
    "A07.mem.reload_growth_pct",
    "A07.mem.reload_texture_count_growth",
    "A08.skin.uv_seam_de_p99",
    "A08.skin.neck_band_de_max",
    "A09.brow.max_root_gap_mm",
)


def _assert_22_records_single_sha(meta_dir: Path, ev_dir: Path) -> dict:
    assert sha256_file(PROFILE_PATH) == FROZEN_EVAL_PROFILE_SHA256
    lod_manifest = json.loads((meta_dir / "lod_manifest.json").read_text(encoding="utf-8"))
    expected_lod0_sha = lod_manifest["lods"][0]["sha256"]

    seen_shas: set[str] = set()
    for cid in EXPECTED_22_CRITERIA:
        p = ev_dir / f"{cid}.json"
        assert p.is_file(), f"Missing evidence record: {p}"
        rec = json.loads(p.read_text(encoding="utf-8"))
        chk = check_record(rec)
        assert chk.accepted is True, f"{cid} rejected: {chk.reasons}"
        assert chk.outcome == "pass", f"{cid} failed: {rec['value']}"
        assert disposition([rec], cid)["disposition"] == "SELF_CHECKED_PASS"
        seen_shas.add(rec["subject"]["sha256"])

    assert seen_shas == {expected_lod0_sha}, f"Expected unified SHA-256 {expected_lod0_sha}, got {seen_shas}"
    return json.loads((meta_dir / "verification_metrics.json").read_text(encoding="utf-8"))


def test_v4_a11_preint_22_unified_evidence_records_pass_on_single_sha256() -> None:
    metrics = _assert_22_records_single_sha(A11_DIR, A11_EVIDENCE_DIR)
    assert metrics["page_errors"] == []
    assert metrics["split_body_material_audit"]["fallback_count"] == 0
    assert metrics["split_body_material_audit"]["body_shader"] == "skin"
    assert metrics["split_body_material_audit"]["torso_shader"] == "skin"
    assert metrics["a05_oral"]["closed_mouth_bleed_pixels"] == 0
    assert metrics["a09_fibers"]["beard_shimmer_16f"]["mean_mad"] <= 0.015
    assert metrics["a10_optics_and_cycles"]["neutral_cycles_vs_webgpu_mean_lab_de"] <= 6.5
    assert metrics["a10_optics_and_cycles"]["backlit_ear_luma_ratio"] >= 1.15
    assert metrics["a10_optics_and_cycles"]["zero_light_skin_max"] <= 1e-4

    build = json.loads((A11_DIR / "candidate_build.json").read_text(encoding="utf-8"))
    tex_clean = build["lod0_split_stats"]["texture_vram_cleanup"]
    assert tex_clean["textures_after"] < tex_clean["textures_before"]
    assert tex_clean["images_after"] < tex_clean["images_before"]


def test_v4_a11_vela_marr_22_unified_evidence_records_and_clean_shaven_invariant() -> None:
    metrics = _assert_22_records_single_sha(VELA_DIR, VELA_EVIDENCE_DIR)
    assert metrics["identity"] == "vela_marr"
    assert metrics["page_errors"] == []
    assert metrics["clean_shaven_invariant"]["passed"] is True
    assert metrics["clean_shaven_invariant"]["static_beard_mesh_count"] == 0
    assert metrics["clean_shaven_invariant"]["live_beard_mesh_count"] == 0
    assert metrics["split_body_material_audit"]["fallback_count"] == 0
    assert metrics["split_body_material_audit"]["body_shader"] == "skin"
    assert metrics["split_body_material_audit"]["torso_shader"] == "skin"
    assert metrics["a05_oral"]["closed_mouth_bleed_pixels"] == 0
    assert metrics["a10_optics_and_cycles"]["neutral_cycles_vs_webgpu_mean_lab_de"] <= 6.5
    assert metrics["a10_optics_and_cycles"]["backlit_ear_luma_ratio"] >= 1.15
    assert metrics["a10_optics_and_cycles"]["zero_light_skin_max"] <= 1e-4


def test_v4_a11_preint_1440p_webgpu_perf_budgets_and_resident_lod_sweep() -> None:
    perf = json.loads((A11_DIR / "perf_1440p_metrics.json").read_text(encoding="utf-8"))
    assert perf["page_errors"] == []
    assert perf["viewport"] == {"width": 2560, "height": 1440, "pixel_ratio": 1}

    adapter = perf["hardware"]["webgpu_adapter"]
    assert adapter["webgpu_available"] is True
    assert adapter["is_fallback_adapter"] is False
    assert adapter["backend_type"] == "WebGPUBackend"

    verdict = perf["budget_verdict"]
    assert verdict["resolution_exact_2560x1440"] is True
    assert verdict["hardware_webgpu_verified"] is True
    assert verdict["whole_scene_1x_talking_p95_le_16_67ms"] is True
    assert verdict["whole_scene_3x_talking_p95_le_16_67ms"] is True
    assert verdict["bidirectional_lod_sweep_p95_le_16_67ms"] is True
    assert verdict["auto_lod_hysteresis_verified"] is True
    assert verdict["max_resident_lod_switch_ms"] <= 5.0
    assert verdict["incremental_hero_p95_le_2_0ms"] is True
    assert verdict["hero_morph_array_le_256_mib"] is True
    assert isinstance(verdict["incremental_hero_logical_bytes"], int)
    assert verdict["incremental_hero_logical_bytes"] > 0
    assert verdict["incremental_hero_logical_total_le_256_mib"] is True
    assert verdict["incremental_hero_logical_total_mib"] <= 256.0
    assert verdict["max_samplers_le_16"] is True
    assert verdict["zero_fallback_materials"] is True
    assert verdict["zero_page_errors"] is True

    for wk_key in ("empty_0x", "hero_1x_static", "hero_1x_talking_orbit", "heroes_3x_talking_gameplay"):
        wk = perf["workloads"][wk_key]
        assert wk["raw_live_bytes"]["combined_total"] > 0
        assert wk["gpu_queue_drained_frame_ms"]["n"] >= 1
        assert wk["gpu_queue_drained_frame_ms"]["p95"] > 0.0

    sweep = perf["workloads"]["bidirectional_lod_sweep"]
    assert len(sweep) == 9
    assert all(row["raf_p95_ms"] <= 16.67 for row in sweep)


def test_v4_a11_preint_commercial_license_compliance_and_quarantine() -> None:
    reg = json.loads(MODEL_REGISTRY.read_text(encoding="utf-8"))
    lic = json.loads(LICENSE_MANIFEST.read_text(encoding="utf-8"))

    by_id = {m["id"]: m for m in reg["models"]}
    for mid in lic["release_eligible_models"]:
        assert mid in by_id, f"Release-eligible model missing from registry: {mid}"
        assert by_id[mid]["commercial_redistribution_ok"] is True, mid
        assert by_id[mid]["quarantined_from_release"] is False, mid

    for mid in lic["quarantined_models"]:
        assert mid in by_id, f"Quarantined model missing from registry: {mid}"
        assert by_id[mid]["quarantined_from_release"] is True, mid
        assert mid not in lic["release_eligible_models"]

    assert (A11_DIR / "A11_PREINTEGRATION_REPORT.md").is_file()

"""Plan V4 A00 Runtime Evidence & Analytic Fixture Verification (CB-08, CB-16, CB-17, CB-20)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from moppet.aaa2027.v4.criteria import PROFILE_PATH, sha256_file
from moppet.aaa2027.v4.evidence import check_record, disposition

ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = ROOT / "quality" / "aaa2027" / "v4" / "runtime"
EVIDENCE_DIR = RUNTIME_DIR / "evidence"
FORMA_EVIDENCE_DIR = EVIDENCE_DIR / "forma-workflow"
WORKTREE_EVIDENCE_DIR = EVIDENCE_DIR / "v4-a00-runtime"
CANONICAL_SCENE = ROOT / "quality" / "aaa2027" / "v4" / "A00" / "canonical_scene.json"

FROZEN_EVAL_PROFILE_SHA256 = "040c701afb88f951ed8a0a1e0c5c0c8b0ffbbe5ab99e924fbc6dcaceaeafc916"


def test_v4_a00_runtime_frozen_profiles_unchanged() -> None:
    assert sha256_file(PROFILE_PATH) == FROZEN_EVAL_PROFILE_SHA256
    assert (ROOT / "eval" / "thresholds.yaml").is_file()


def test_v4_a00_runtime_ni_v2_p0_and_p1_fixtures_fail_truthfully() -> None:
    """On preserved NI v2, CB-08, CB-16, and CB-17 runtime records must be accepted and compute SELF_CHECKED_FAIL."""
    expected_failing = (
        "A03.control_order.max_abs_weight_delta",
        "A07.mem.morph_texture_mib",
        "A07.mem.reload_texture_count_growth",
        "A07.mem.reload_growth_pct",
    )
    for cid in expected_failing:
        p = EVIDENCE_DIR / f"{cid}.json"
        assert p.is_file(), f"Missing runtime evidence record: {p}"
        rec = json.loads(p.read_text(encoding="utf-8"))
        chk = check_record(rec)
        assert chk.accepted is True, f"{cid} rejected: {chk.reasons}"
        assert chk.outcome == "fail", f"{cid} must FAIL on preserved NI v2, got {chk.outcome}"
        disp = disposition([rec], cid)
        assert disp["disposition"] == "SELF_CHECKED_FAIL", disp

    # Verify concrete magnitude sanity against audited NI v2 findings
    cb08 = json.loads((RUNTIME_DIR / "cb08" / "cb08_report.json").read_text(encoding="utf-8"))
    assert cb08["worst_max_abs_weight_delta"] > 0.5
    assert cb08["pair_1_gaze_down_15_and_neutral"]["image_diff"]["changed_px_frac_gt_002"] > 0.01

    cb16 = json.loads((RUNTIME_DIR / "cb16" / "cb16_report.json").read_text(encoding="utf-8"))
    assert cb16["totalInterceptedMorphMiB"] > 256.0
    assert abs(cb16["totalFormulaMorphMiB"] - 317.775) < 1.0

    cb17 = json.loads((RUNTIME_DIR / "cb17" / "cb17_report.json").read_text(encoding="utf-8"))
    assert cb17["summary"]["rendererTextureCountGrowth"] > 0
    assert cb17["summary"]["liveGpuTotalGrowthPct"] > 5.0


def test_v4_a00_runtime_forma_workflow_vs_v4_a00_runtime_subfolders() -> None:
    """Subfolder separation: forma-workflow baseline records all FAIL while v4-a00-runtime fixes all PASS."""
    forma_failing = (
        "A00.camera.preset_angle_max_err_deg",
        "A00.aov.radiance_vs_parameter_labelled",
        "A03.control_order.max_abs_weight_delta",
        "A07.mem.morph_texture_mib",
        "A07.mem.reload_texture_count_growth",
        "A07.mem.reload_growth_pct",
    )
    for cid in forma_failing:
        p = FORMA_EVIDENCE_DIR / f"{cid}.json"
        assert p.is_file(), f"Missing forma-workflow baseline record: {p}"
        rec = json.loads(p.read_text(encoding="utf-8"))
        chk = check_record(rec)
        assert chk.accepted is True, f"{cid} (forma-workflow) rejected: {chk.reasons}"
        assert chk.outcome == "fail", f"{cid} must FAIL on unmodified forma-workflow, got {chk.outcome}"
        assert disposition([rec], cid)["disposition"] == "SELF_CHECKED_FAIL"

    wt_passing = (
        "A00.camera.preset_angle_max_err_deg",
        "A00.aov.radiance_vs_parameter_labelled",
        "A03.control_order.max_abs_weight_delta",
        "A07.mem.reload_texture_count_growth",
        "A07.mem.reload_growth_pct",
    )
    for cid in wt_passing:
        p = WORKTREE_EVIDENCE_DIR / f"{cid}.json"
        assert p.is_file(), f"Missing v4-a00-runtime record: {p}"
        rec = json.loads(p.read_text(encoding="utf-8"))
        chk = check_record(rec)
        assert chk.accepted is True, f"{cid} (v4-a00-runtime) rejected: {chk.reasons}"
        assert chk.outcome == "pass", f"{cid} must PASS on v4-a00-runtime, got {chk.outcome}"
        assert disposition([rec], cid)["disposition"] == "SELF_CHECKED_PASS"

    cb08_wt = json.loads((RUNTIME_DIR / "cb08" / "cb08_worktree_report.json").read_text(encoding="utf-8"))
    assert cb08_wt["worst_max_abs_weight_delta"] <= 1e-6
    assert cb08_wt["pageErrors"] == []

    cb17_wt = json.loads((RUNTIME_DIR / "cb17" / "cb17_worktree_report.json").read_text(encoding="utf-8"))
    assert cb17_wt["summary"]["rendererTextureCountGrowth"] == 0
    assert cb17_wt["summary"]["liveGpuTextureCountGrowth"] == 0
    assert cb17_wt["summary"]["liveGpuTotalGrowthPct"] <= 5.0
    assert cb17_wt["summary"]["unloadDeltaVsEmptyTextures"] == 0
    assert abs(cb17_wt["summary"]["unloadDeltaVsEmptyMiB"]) <= 0.05
    assert cb17_wt["pageErrors"] == []


def test_v4_a00_runtime_cb20_camera_and_aov_parity_plus_analytic_pinhole() -> None:
    """Verify baseline forma-workflow reproduces 3 deg CB-20 error while v4-a00-runtime achieves 0 deg + AOV labels."""
    cb20 = json.loads((RUNTIME_DIR / "cb20" / "cb20_report.json").read_text(encoding="utf-8"))
    canonical = json.loads(CANONICAL_SCENE.read_text(encoding="utf-8"))

    # Baseline reproduces the audited 42-deg (3.0 deg error) & 28-deg VFOV deviation
    base = cb20["baseline_forma_workflow"]
    assert abs(base["maxYawErrDeg"] - 3.0) < 0.05
    assert base["maxHfovErrDeg"] > 3.5
    assert base["hasAovCatalog"] is False

    # Worktree v4-a00-runtime matches canonical_scene.json (85mm/36mm -> 23.913 deg HFOV at 0.85m, exact +/-45 deg)
    wt = cb20["v4_a00_runtime_worktree"]
    assert wt["maxYawErrDeg"] < 0.01
    assert wt["maxHfovErrDeg"] < 0.01
    assert wt["analyticPinholeCheck"]["maxNdcErr"] < 1e-4
    assert abs(wt["views"]["front"]["distanceM"] - canonical["camera"]["portrait_distance_m"]) < 1e-3
    assert abs(wt["closeupCanonical"]["distanceM"] - canonical["camera"]["closeup_distance_m"]) < 1e-3
    assert wt["aovRadiancesVsParamLabelled"] is True
    assert wt["pageErrors"] == [] and wt["consoleErrors"] == []

    # Analytic verification of 85mm on 36mm horizontal sensor
    expected_hfov_deg = math.degrees(2.0 * math.atan(36.0 / (2.0 * 85.0)))
    assert abs(wt["views"]["front"]["hfovDeg"] - expected_hfov_deg) < 0.01
    assert abs(wt["views"]["front"]["focalMm36"] - 85.0) < 0.05


def test_v4_a00_runtime_rejects_fabricated_or_stale_evidence_records() -> None:
    """Tampered hash, stale evaluator hash, wrong profile hash, or fabricated PASS decision must be rejected."""
    p = EVIDENCE_DIR / "A03.control_order.max_abs_weight_delta.json"
    rec = json.loads(p.read_text(encoding="utf-8"))

    # 1. Claiming decision='pass' while measured value fails threshold -> rejected
    bad_claim = copy.deepcopy(rec)
    bad_claim["decision"] = "pass"
    chk_claim = check_record(bad_claim)
    assert chk_claim.accepted is False

    # 2. Wrong profile hash -> rejected
    bad_prof = copy.deepcopy(rec)
    bad_prof["profile_sha256"] = "0" * 64
    chk_prof = check_record(bad_prof)
    assert chk_prof.accepted is False

    # 3. Stale evaluator hash -> rejected
    bad_ev = copy.deepcopy(rec)
    bad_ev["evaluator"]["source_sha256"] = "f" * 64
    chk_ev = check_record(bad_ev)
    assert chk_ev.accepted is False

    # 4. Wrong subject asset hash -> rejected
    bad_subj = copy.deepcopy(rec)
    bad_subj["subject"]["sha256"] = "a" * 64
    chk_subj = check_record(bad_subj)
    assert chk_subj.accepted is False

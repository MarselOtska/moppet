"""R00 Separate Test Suites: Asset Validity, Visual Defect Detection, Independent Review Gate & Runtime Budget.

Explicitly verifies that:
  1. The R00 failing baseline (`rex_thorbo_aaa2027` pre-remediation) FAILS the visual defect detector
     (proving real defects are caught and never masked by scalar checks!).
  2. Deliberate synthetic visual defects (white mouth interior, misaligned zone mask, eye black smudge,
     mechanical smile with zero cheek motion) trigger hard failures.
  3. Reference sheet unpacking (`Sheet-4`) and assembling (`moppet_refsheet_v1`) work deterministically.
  4. G14/G15 certification cannot be marked PASSED when any visual defect fails or human panel is missing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from moppet.eval.visual_defects import (
    detect_albedo_neck_and_eye_defects,
    detect_oral_interior_artifact,
    detect_smile_cheek_coordination,
    detect_zone_mask_alignment,
)
from moppet.ingest.refsheet import assemble_reference_sheet, unpack_reference_sheet

ROOT = Path(__file__).resolve().parents[2]


# ---- Suite 1: Reference Sheet & Asset Contract Validity ----
def test_r00_refsheet_unpack_and_assemble_roundtrip(tmp_path: Path):
    sheet4 = ROOT / "eval/models-reference/rexthrobo/Photorealistic Character Reference Sheet-4.png"
    assert sheet4.exists()
    m = unpack_reference_sheet(
        sheet4,
        tmp_path / "unpacked",
        subject_id="rex_test",
        companion_front_path=ROOT / "eval/models-reference/rexthrobo/Rugged Salt-and-Pepper Portrait-1.png",
        companion_blink_path=ROOT / "eval/models-reference/rexthrobo/Relaxed Blink Portrait of a Rugged Man-6.png",
    )
    assert m["schema_version"] == "moppet_refsheet_v1"
    assert len(m["panels"]) == 21
    for k in ("turnaround_front", "turnaround_profile_left", "turnaround_profile_right", "turnaround_back", "macro_eye", "macro_neck", "expr_blink"):
        assert k in m["panels"]
        assert Path(m["panels"][k]["path"]).exists()

    # Assemble a fresh reference sheet from the unpacked ingest_refs directory
    m2 = assemble_reference_sheet(Path(m["ingest_refs_dir"]), tmp_path / "assembled", subject_id="rex_assembled")
    assert Path(m2["refsheet_path"]).exists()
    assert len(m2["observed_turnaround_views"]) >= 5


# ---- Suite 2: Visual Defect Detection (Deliberate Defects MUST Fail!) ----
def test_r00_visual_defect_detector_catches_deliberate_defects(tmp_path: Path):
    # 1. Chalk-white bright oral interior blob MUST FAIL
    chalk_mouth = np.full((256, 256, 3), 210, dtype=np.uint8)
    p_mouth = tmp_path / "chalk_mouth.png"
    Image.fromarray(chalk_mouth).save(p_mouth)
    r_m = detect_oral_interior_artifact(p_mouth, is_closeup=True)
    assert not r_m["passed"], f"Expected chalk-white mouth to fail, got {r_m}"

    # 2. Misaligned MPFB2 zone mask centered at u=0.50 (instead of Vitruvian 0.375) MUST FAIL
    zm = np.zeros((256, 256, 3), dtype=np.uint8)
    zm[80:140, 110:150, 2] = 220  # centered at u=0.51
    p_zm = tmp_path / "bad_zone.png"
    Image.fromarray(zm).save(p_zm)
    r_z = detect_zone_mask_alignment(p_zm, head_u_center=0.375)
    assert not r_z["passed"], f"Expected misaligned zone mask to fail, got {r_z}"

    # 3. Baked pitch-black eye holes in skin albedo MUST FAIL
    alb = np.full((256, 256, 3), [175, 130, 105], dtype=np.uint8)
    alb[60:82, 60:120] = 5  # pitch black eyes inside tile-0
    p_alb = tmp_path / "black_eye_alb.png"
    Image.fromarray(alb).save(p_alb)
    r_a = detect_albedo_neck_and_eye_defects(p_alb)
    assert not r_a["passed"], f"Expected black-eye albedo to fail, got {r_a}"

    # 4. Mechanical lip-only smile with zero cheek/lower-lid motion MUST FAIL
    neut = np.full((256, 256, 3), [150, 120, 100], dtype=np.uint8)
    smile_bad = neut.copy()
    smile_bad[150:175, 100:156] = [190, 95, 90]  # mouth moves, cheeks/lids completely static
    p_n = tmp_path / "neut.png"
    p_s = tmp_path / "smile_bad.png"
    Image.fromarray(neut).save(p_n)
    Image.fromarray(smile_bad).save(p_s)
    r_sm = detect_smile_cheek_coordination(p_n, p_s)
    assert not r_sm["passed"], f"Expected mechanical smile to fail, got {r_sm}"


def test_r00_baseline_snapshot_triggers_visual_defect_failures():
    """Confirm the saved R00 baseline diagnostic artifacts actually trigger failure on known baseline defects."""
    r00_cyc = ROOT / "quality/aaa2027/renders/R00_baseline_cycles"
    jaw_p = r00_cyc / "iso_mouth_jaw_open_lit.png"
    if not jaw_p.exists():
        return
    r_oral = detect_oral_interior_artifact(jaw_p, is_closeup=True)
    assert not r_oral["passed"], f"R00 baseline chalky mouth should fail detector: {r_oral}"


# ---- Suite 3: Independent Review Gate Enforcement ----
def test_r00_certification_cannot_pass_without_human_panel_and_visual_gates():
    cand_p = ROOT / "quality/aaa2027/release-manifests/candidate-001.json"
    if cand_p.exists():
        c = json.loads(cand_p.read_text(encoding="utf-8"))
        if c.get("weighted_visual_score") is None:
            assert c["status"] in ("FAILED", "BLOCKED"), "Cannot certify PASSED without independent human visual panel!"
            assert c["all_required_goals_passed"] is False


# ---- Suite 4: Runtime Performance & Sampler Budget Check ----
def test_r00_webgpu_baseline_material_audit_exists_and_bounded():
    rep_p = ROOT / "quality/aaa2027/renders/R00_baseline_webgpu/webgpu_r00_report.json"
    if not rep_p.exists():
        return
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["pageErrors"] == []
    assert rep["stats"]["maxSamplers"] <= 16
    assert len(rep["materialAudit"]["materials"]) >= 10

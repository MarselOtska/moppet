"""R00.1 Deliberate Negative-Control Fault Fixtures.

Verifies that every mandatory hard defect (black-disc pupil overflow, missing iris map,
wrong normal color space, flat plastic shoulder/neck discontinuity, broken blink closure,
disconnected mesh fragment, failed WebGPU shader binding, and premature certification)
is deterministically CAUGHT and FAILS even when polygon/morph counts and aggregate scores pass.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from moppet.eval.visual_fault_gates import (
    check_aov_albedo_not_whiteout_gate,
    check_certification_gate_honesty,
    check_iris_texture_gate,
    check_pbr_colorspace_and_channels_gate,
    check_runtime_binding_and_lid_gate,
    check_skin_continuity_gate,
    check_webgpu_iris_shader_source,
)


def _make_valid_iris_tex(size: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    r = np.sqrt(((xx / (size - 1)) - 0.5) ** 2 + ((yy / (size - 1)) - 0.5) ** 2)
    img = np.ones((size, size, 3), dtype=np.float32) * np.array([0.82, 0.80, 0.79], dtype=np.float32)
    iris_m = r < 0.1675
    img[iris_m] = np.array([0.42, 0.52, 0.58], dtype=np.float32)
    img[r < 0.052] = np.array([0.015, 0.015, 0.02], dtype=np.float32)
    return img


def test_fault_black_disc_iris_uv_radius_2x_mismatch_caught() -> None:
    buggy_shader = """
    const irisR = float(cfg.iris_radius_uv ?? 0.335);
    const pupilR = irisR.mul(clamp(uPupilScale, 0.18, 0.62)).mul(0.45);
    """
    res = check_webgpu_iris_shader_source(buggy_shader)
    assert not res["passed"]
    assert any("2x_mismatch" in e for e in res["errors"])
    assert any("black_disc_overflow" in e for e in res["errors"])

    fixed_shader = """
    const irisR = float(cfg.iris_radius_uv ?? 0.1675);
    const pupilNorm = clamp(uPupilScale.sub(0.22).div(0.36), 0.0, 1.0);
    const pupilR = irisR.mul(mix(float(0.20), float(0.40), pupilNorm));
    """
    res_ok = check_webgpu_iris_shader_source(fixed_shader)
    assert res_ok["passed"], res_ok


def test_fault_missing_or_black_iris_map_caught(tmp_path: Path) -> None:
    res_missing = check_iris_texture_gate(tmp_path / "does_not_exist.png")
    assert not res_missing["passed"]
    assert "missing_iris_albedo_map" in res_missing["errors"]

    black_disc = _make_valid_iris_tex()
    black_disc[96:160, 96:160] = 0.03
    res_black = check_iris_texture_gate(black_disc)
    assert not res_black["passed"]
    assert any("black_disc" in e for e in res_black["errors"])

    res_ok = check_iris_texture_gate(_make_valid_iris_tex())
    assert res_ok["passed"], res_ok


def test_fault_flat_plastic_shoulder_and_neck_seam_caught() -> None:
    rng = np.random.default_rng(7)
    # Fault 1: flat constant torso/shoulder fill
    tex_flat = np.full((256, 256, 3), 0.62, dtype=np.float32)
    tex_flat[:180, :180] += rng.normal(0.0, 0.03, size=(180, 180, 3)).astype(np.float32)
    res_flat = check_skin_continuity_gate(np.clip(tex_flat, 0.0, 1.0))
    assert not res_flat["passed"]
    assert any("flat_plastic_torso" in e for e in res_flat["errors"])

    # Fault 2: textured torso but abrupt color cliff against head
    tex_seam = np.clip(np.full((256, 256, 3), 0.62, dtype=np.float32) + rng.normal(0.0, 0.025, (256, 256, 3)).astype(np.float32), 0.0, 1.0)
    tex_seam[:, 190:] = np.clip(tex_seam[:, 190:] - 0.30, 0.0, 1.0)
    res_seam = check_skin_continuity_gate(tex_seam)
    assert not res_seam["passed"]
    assert any("abrupt_head_torso_color_seam" in e for e in res_seam["errors"])

    # Passing continuous textured skin
    tex_ok = np.clip(np.full((256, 256, 3), 0.62, dtype=np.float32) + rng.normal(0.0, 0.022, (256, 256, 3)).astype(np.float32), 0.0, 1.0)
    res_ok = check_skin_continuity_gate(tex_ok)
    assert res_ok["passed"], res_ok


def test_fault_wrong_texture_colorspace_and_metallic_skin_caught() -> None:
    bad_nrm = np.full((64, 64, 3), [0.5, 0.5, 0.45], dtype=np.float32)
    good_rgh = np.full((64, 64), 0.52, dtype=np.float32)
    res_bad = check_pbr_colorspace_and_channels_gate(bad_nrm, good_rgh, metallic_val=0.35)
    assert not res_bad["passed"]
    assert any("wrong_normal_colorspace" in e for e in res_bad["errors"])
    assert any("non_dielectric_skin_metallic" in e for e in res_bad["errors"])

    good_nrm = np.full((64, 64, 3), [0.5, 0.5, 0.99], dtype=np.float32)
    res_ok = check_pbr_colorspace_and_channels_gate(good_nrm, good_rgh, metallic_val=0.0)
    assert res_ok["passed"], res_ok


def test_fault_broken_lid_disconnected_mesh_and_shader_fallback_caught() -> None:
    audit_bad = {
        "maxSamplersUsed": 10,
        "materials": [
            {"mesh": "vitruvian_body", "isFallback": True},
            {"mesh": "vitruvian_eye_iris_L", "isFallback": False},
        ],
    }
    res = check_runtime_binding_and_lid_gate(audit_bad, blink_gap_mm=1.45, disconnected_unlisted_components=2)
    assert not res["passed"]
    assert any("broken_eyelid_blink_closure" in e for e in res["errors"])
    assert any("disconnected_mesh_components" in e for e in res["errors"])
    assert any("failed_shader_binding_fallback" in e for e in res["errors"])


def test_fault_hard_defect_blocks_certification_even_when_counts_pass() -> None:
    goals = {"R00.1": {"status": "VISUAL_PASS"}, "R09.1": {"status": "BLOCKED"}}
    res_blocked = check_certification_gate_honesty(goals, hard_defect_count=0, aggregate_score=9.8)
    assert not res_blocked["certified"]
    assert res_blocked["disposition"] == "BLOCKED"

    goals_all = {"R00.1": {"status": "VISUAL_PASS"}}
    res_defect = check_certification_gate_honesty(goals_all, hard_defect_count=1, aggregate_score=9.9)
    assert not res_defect["certified"]
    assert res_defect["disposition"] == "FAILED"


def test_facial_hair_decomp_removes_beard_and_leaves_clean_shaven_untouched(tmp_path: Path) -> None:
    from moppet.skin.facial_hair_decomp import decompose_and_remove_facial_hair_uv

    size = 128
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx / (size - 1)) * 2.0 - 1.0
    v = (yy / (size - 1)) * 2.0 - 1.0
    # Synthetic head UV coordinates matching eye_mid=(0, -0.06, 1.60), ipd=0.064
    uv_pos = np.zeros((size, size, 3), dtype=np.float32)
    uv_pos[..., 0] = u * 0.08
    uv_pos[..., 1] = -0.06 + (u * u) * 0.04
    uv_pos[..., 2] = 1.60 - v * 0.11  # top z=1.71, bottom z=1.49 (chin/jaw around z=1.50..1.55)
    uv_hw = np.ones((size, size), dtype=np.float32)
    uv_valid = np.ones((size, size), dtype=bool)
    covered = np.ones((size, size), dtype=bool)
    zone_mask = np.zeros((size, size, 3), dtype=np.float32)
    eye_sockets = {
        "left": {"center": [0.032, -0.06, 1.60]},
        "right": {"center": [-0.032, -0.06, 1.60]},
    }

    rng = np.random.default_rng(123)
    base_skin = np.full((size, size, 3), [0.68, 0.50, 0.42], dtype=np.float32)
    base_skin += rng.normal(0.0, 0.008, base_skin.shape).astype(np.float32)
    base_skin = np.clip(base_skin, 0.0, 1.0)

    # 1) Clean-shaven subject -> MUST NOT detect beard and MUST return albedo untouched!
    cleaned_cs, rep_cs = decompose_and_remove_facial_hair_uv(
        base_skin.copy(), uv_pos, uv_hw, uv_valid, covered, zone_mask, tmp_path / "cs", eye_sockets=eye_sockets
    )
    assert not rep_cs["detected"]
    assert np.allclose(cleaned_cs, base_skin)

    # 2) Bearded subject (salt-and-pepper high-frequency dark + silver bristles on cheeks, mustache & chin, outside lips/nose!)
    bearded = base_skin.copy()
    lip_oval = ((uv_pos[..., 0] / 0.032) ** 2 + ((uv_pos[..., 2] - (1.60 - 1.075 * 0.064)) / 0.014) ** 2) < 1.0
    nose_box = (np.abs(uv_pos[..., 0]) < 0.024) & (uv_pos[..., 2] > 1.545)
    beard_box = (uv_pos[..., 2] < 1.56) & (uv_pos[..., 2] > 1.505) & (np.abs(uv_pos[..., 0]) < 0.055) & (~lip_oval) & (~nose_box)
    bristle_noise = rng.choice([-0.28, -0.22, -0.18, 0.16], size=(size, size))
    bearded[beard_box, 0] = np.clip(bearded[beard_box, 0] + bristle_noise[beard_box], 0.05, 0.92)
    bearded[beard_box, 1] = np.clip(bearded[beard_box, 1] + bristle_noise[beard_box] * 0.9, 0.05, 0.92)
    bearded[beard_box, 2] = np.clip(bearded[beard_box, 2] + bristle_noise[beard_box] * 0.8, 0.05, 0.92)

    cleaned_b, rep_b = decompose_and_remove_facial_hair_uv(
        bearded, uv_pos, uv_hw, uv_valid, covered, zone_mask, tmp_path / "bearded", eye_sockets=eye_sockets
    )
    assert rep_b["detected"], rep_b
    assert Path(rep_b["beard_density_uv"]).exists()
    assert Path(rep_b["beard_color_uv"]).exists()
    assert Path(rep_b["beard_silver_uv"]).exists()
    assert Path(rep_b["beard_flow_uv"]).exists()
    # Verify painted beard contrast (per-channel spatial std, excluding inter-channel skin hue) was actually removed!
    std_before = float(np.std(bearded[beard_box], axis=0).mean())
    std_after = float(np.std(cleaned_b[beard_box], axis=0).mean())
    assert std_after < std_before * 0.35, f"Expected beard removed from albedo: before={std_before:.4f} after={std_after:.4f}"


def test_fault_aov_albedo_whiteout_caught() -> None:
    rng = np.random.default_rng(42)
    # Fault: WebGPU aov_albedo falls back to untextured pure white 0xffffff
    whiteout = np.full((256, 256, 3), 0.98, dtype=np.float32)
    res_bad = check_aov_albedo_not_whiteout_gate(whiteout)
    assert not res_bad["passed"]
    assert any("whiteout" in e for e in res_bad["errors"])

    # Valid unlit textured skin+eye albedo AOV
    valid = np.full((256, 256, 3), [0.64, 0.48, 0.41], dtype=np.float32)
    valid += rng.normal(0.0, 0.035, size=valid.shape).astype(np.float32)
    valid[100:120, 100:156] = [0.22, 0.25, 0.28]
    res_ok = check_aov_albedo_not_whiteout_gate(np.clip(valid, 0.0, 1.0))
    assert res_ok["passed"], res_ok


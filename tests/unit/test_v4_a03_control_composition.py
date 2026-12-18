"""Plan V4 A03 — Deterministic control composition, JS/Python parity, and exported-GLB non-UI sweep tests (CB-08)."""

from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from moppet.aaa2027.v4.glb_scene import Scene, load_scene
from moppet.anim.lipsync import (
    CANONICAL_VISEMES_15,
    VISEME_TO_ARKIT,
    generate_lipsync_track,
)
from moppet.rig.control_composition import (
    EXPRESSION_PRESETS,
    GAZE_LIMITS,
    SINGLE_DRIVE_SPEECH_ALLOWED_KEYS,
    VISEME_PRESETS,
    _euler_yxz_to_quat,
    _mat_to_quat,
    _quat_conj,
    _quat_mul,
    _quat_norm,
    compose_rig_state,
    compute_glb_joint_rotations,
    create_initial_control_state,
    diff_evaluated_rig_states,
    evaluate_corrective_morphs,
    evaluate_exported_glb_controls,
    reduce_control_action,
    reduce_control_sequence,
    sample_single_drive_speech_at,
    sample_timed_speech_at,
    sanitize_single_drive_speech_weights,
)

ROOT = Path(__file__).resolve().parents[2]
NI_V2_GLB = ROOT / "quality" / "aaa2027" / "golden-assets" / "rex_thorbo_ni_v2" / "runtime" / "hero_lod0.glb"
JS_REDUCER = ROOT.parent / "Workbench-antigravity" / "plugins" / "moppet" / "web" / "control-reducer.js"


def _random_action_set(rng: random.Random) -> list[dict[str, Any]]:
    exprs = ["neutral", "smile", "frown", "squint", "brow_raise", "asymmetric", "jaw_open", "pucker", "lip_press"]
    visemes = [None, "viseme_aa", "viseme_O", "viseme_EE", "viseme_FF", "viseme_MM"]
    acts: list[dict[str, Any]] = [
        {"type": "SET_EXPRESSION", "name": rng.choice(exprs)},
        {"type": "SET_VISEME", "viseme": rng.choice(visemes)},
        {"type": "SET_BLINK", "value": None if rng.random() < 0.3 else {"left": round(rng.random(), 4), "right": round(rng.random(), 4)}},
        {"type": "SET_GAZE", "gazeH": round(rng.uniform(-25.0, 25.0), 3), "gazeV": round(rng.uniform(-15.0, 15.0), 3)},
        {"type": "SET_CONVERGENCE", "deg": None if rng.random() < 0.45 else round(rng.uniform(-2.0, 8.0), 3)},
        {"type": "SET_NECK", "neckYaw": round(rng.uniform(-35.0, 35.0), 3), "neckPitch": round(rng.uniform(-20.0, 20.0), 3), "neckTilt": round(rng.uniform(-15.0, 15.0), 3)},
        {"type": "SET_PUPIL", "pupilScale": round(rng.uniform(0.15, 0.85), 4)},
        {"type": "SET_SSS", "skinSubsurface": round(rng.random(), 4)},
    ]
    if rng.random() < 0.45:
        acts.append({"type": "SET_EYE_GAZE", "eye": "left", "h": round(rng.uniform(-25.0, 25.0), 3), "v": round(rng.uniform(-15.0, 15.0), 3)})
    if rng.random() < 0.45:
        acts.append({"type": "SET_EYE_GAZE", "eye": "right", "h": round(rng.uniform(-25.0, 25.0), 3), "v": round(rng.uniform(-15.0, 15.0), 3)})
    return acts


def _max_composed_delta(a: dict[str, Any], b: dict[str, Any]) -> float:
    max_d = 0.0
    for k in set(a["morphWeights"]) | set(b["morphWeights"]):
        max_d = max(max_d, abs(float(a["morphWeights"].get(k, 0.0)) - float(b["morphWeights"].get(k, 0.0))))
    for bn in a["bones"]:
        for i in range(3):
            max_d = max(max_d, abs(float(a["bones"][bn]["eulerRad"][i]) - float(b["bones"][bn]["eulerRad"][i])))
    for k in ("leftH", "leftV", "rightH", "rightV"):
        max_d = max(max_d, abs(float(a["eyeAnglesDeg"][k]) - float(b["eyeAnglesDeg"][k])))
    for i in range(3):
        max_d = max(max_d, abs(float(a["wrinkleWeights"][i]) - float(b["wrinkleWeights"][i])))
        if "wrinkleWeightsLR" in a and "wrinkleWeightsLR" in b:
            max_d = max(max_d, abs(float(a["wrinkleWeightsLR"]["left"][i]) - float(b["wrinkleWeightsLR"]["left"][i])))
            max_d = max(max_d, abs(float(a["wrinkleWeightsLR"]["right"][i]) - float(b["wrinkleWeightsLR"]["right"][i])))
    max_d = max(max_d, abs(float(a["convergenceDeg"]) - float(b["convergenceDeg"])))
    max_d = max(max_d, abs(float(a["pupilScale"]) - float(b["pupilScale"])))
    max_d = max(max_d, abs(float(a["skinSubsurface"]) - float(b["skinSubsurface"])))
    return max_d


def test_a03_python_reducer_commutativity_and_idempotent_reset() -> None:
    rng = random.Random(20261212)
    for trial in range(100):
        acts = _random_action_set(rng)
        ref = compose_rig_state(reduce_control_sequence(acts))
        p1 = list(acts)
        p2 = list(acts)
        rng.shuffle(p1)
        rng.shuffle(p2)
        c1 = compose_rig_state(reduce_control_sequence(p1))
        c2 = compose_rig_state(reduce_control_sequence(p2))
        assert _max_composed_delta(ref, c1) <= 1e-12, f"trial {trial} perm1 diverged"
        assert _max_composed_delta(ref, c2) <= 1e-12, f"trial {trial} perm2 diverged"

    dirty = reduce_control_sequence(_random_action_set(rng))
    once = reduce_control_action(dirty, {"type": "RESET_NEUTRAL_POSE"})
    twice = reduce_control_action(once, {"type": "RESET_NEUTRAL_POSE"})
    assert once == create_initial_control_state()
    assert twice == once
    c_zero = compose_rig_state(once)
    assert c_zero["morphWeights"] == {}
    assert c_zero["wrinkleWeights"] == [0.0, 0.0, 0.0]
    assert c_zero["convergenceDeg"] == 0.0


def test_a03_python_js_cross_runtime_exact_parity() -> None:
    if not JS_REDUCER.is_file() or shutil.which("node") is None:
        pytest.skip("Workbench-antigravity JS reducer or node runtime unavailable")

    rng = random.Random(4242)
    sequences: list[list[dict[str, Any]]] = [
        [{"type": "SET_GAZE", "gazeH": 0, "gazeV": -15}, {"type": "SET_EXPRESSION", "name": "neutral"}],
        [{"type": "SET_GAZE", "gazeH": 25, "gazeV": 15}, {"type": "SET_CONVERGENCE", "deg": 8.0}],
        [{"type": "SET_EYE_GAZE", "eye": "left", "h": 20, "v": -12}, {"type": "SET_EYE_GAZE", "eye": "right", "h": -18, "v": 10}, {"type": "SET_CONVERGENCE", "deg": 0.0}],
    ]
    sequences.extend(_random_action_set(rng) for _ in range(47))

    script = (
        f"import {{ createInitialControlState, reduceControlAction, composeRigState }} from {json.dumps(JS_REDUCER.as_uri())};\n"
        "const chunks = [];\n"
        "for await (const c of process.stdin) chunks.push(c);\n"
        "const seqs = JSON.parse(Buffer.concat(chunks).toString('utf8'));\n"
        "const out = seqs.map((acts) => {\n"
        "  let st = createInitialControlState();\n"
        "  for (const a of acts) st = reduceControlAction(st, a);\n"
        "  return composeRigState(st);\n"
        "});\n"
        "process.stdout.write(JSON.stringify(out));\n"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        input=json.dumps(sequences),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    js_results = json.loads(proc.stdout)
    assert len(js_results) == len(sequences)
    for idx, (acts, js_c) in enumerate(zip(sequences, js_results, strict=True)):
        py_c = compose_rig_state(reduce_control_sequence(acts))
        delta = _max_composed_delta(py_c, js_c)
        assert delta <= 1e-12, f"JS/Python parity mismatch at sequence {idx}: delta={delta}"


def test_a03_exported_glb_non_ui_sweep_and_order_invariance() -> None:
    if not NI_V2_GLB.is_file():
        pytest.skip("golden NI v2 hero_lod0.glb absent")

    sc = load_scene(NI_V2_GLB)

    # 1. Paired gaze sweep: H in [-25, -15, 0, 15, 25] x V in [-15, -7.5, 0, 7.5, 15] (25 states)
    for h in (-25.0, -15.0, 0.0, 15.0, 25.0):
        for v in (-15.0, -7.5, 0.0, 7.5, 15.0):
            ev = evaluate_exported_glb_controls(
                NI_V2_GLB,
                [{"type": "SET_GAZE", "gazeH": h, "gazeV": v}],
                scene=sc,
                compute_posed_stats=False,
            )
            ang = ev["composed"]["eyeAnglesDeg"]
            assert GAZE_LIMITS["minH"] <= ang["leftH"] <= GAZE_LIMITS["maxH"]
            assert GAZE_LIMITS["minH"] <= ang["rightH"] <= GAZE_LIMITS["maxH"]
            assert ang["leftV"] == v and ang["rightV"] == v
            assert "eye_l" in ev["bones"] and "eye_r" in ev["bones"]

    # 2. Independent single-eye gaze sweeps (±25 H, ±15 V)
    for eye, h, v in (
        ("left", -25.0, 0.0),
        ("left", 25.0, 0.0),
        ("left", 0.0, -15.0),
        ("left", 0.0, 15.0),
        ("right", -25.0, 0.0),
        ("right", 25.0, 0.0),
        ("right", 0.0, -15.0),
        ("right", 0.0, 15.0),
    ):
        ev = evaluate_exported_glb_controls(
            NI_V2_GLB,
            [{"type": "SET_CONVERGENCE", "deg": 0.0}, {"type": "SET_EYE_GAZE", "eye": eye, "h": h, "v": v}],
            scene=sc,
            compute_posed_stats=False,
        )
        ang = ev["composed"]["eyeAnglesDeg"]
        if eye == "left":
            assert ang["leftH"] == h and ang["leftV"] == v and ang["rightH"] == 0.0 and ang["rightV"] == 0.0
        else:
            assert ang["rightH"] == h and ang["rightV"] == v and ang["leftH"] == 0.0 and ang["leftV"] == 0.0

    # 3. Near/far convergence and pupil controls on exported GLB
    far_ev = evaluate_exported_glb_controls(NI_V2_GLB, [{"type": "SET_CONVERGENCE", "deg": 0.0}], scene=sc)
    near_ev = evaluate_exported_glb_controls(NI_V2_GLB, [{"type": "SET_CONVERGENCE", "deg": 6.0}], scene=sc)
    assert far_ev["composed"]["eyeAnglesDeg"]["leftH"] == 0.0
    assert near_ev["composed"]["eyeAnglesDeg"]["leftH"] == -6.0
    assert near_ev["composed"]["eyeAnglesDeg"]["rightH"] == 6.0
    assert near_ev["posed_stats"]["iris_left_disp_mm"] > 0.2
    assert near_ev["posed_stats"]["iris_right_disp_mm"] > 0.2

    p_lo = evaluate_exported_glb_controls(NI_V2_GLB, [{"type": "SET_PUPIL", "pupilScale": 0.15}], scene=sc, compute_posed_stats=False)
    p_hi = evaluate_exported_glb_controls(NI_V2_GLB, [{"type": "SET_PUPIL", "pupilScale": 0.85}], scene=sc, compute_posed_stats=False)
    assert p_lo["composed"]["pupilScale"] == 0.15 and p_hi["composed"]["pupilScale"] == 0.85
    assert diff_evaluated_rig_states(p_lo, p_hi)["max_abs_combined_delta"] == 0.0

    # 4. Full order-invariance on exported GLB across speech, blink, squint, gaze, and reset
    combo_actions = [
        {"type": "SET_EXPRESSION", "name": "squint"},
        {"type": "SET_VISEME", "viseme": "viseme_aa"},
        {"type": "SET_BLINK", "value": 0.75},
        {"type": "SET_GAZE", "gazeH": 18.0, "gazeV": -12.0},
        {"type": "SET_NECK", "neckYaw": -12.0, "neckTilt": 5.0},
    ]
    ev_fwd = evaluate_exported_glb_controls(NI_V2_GLB, combo_actions, scene=sc)
    ev_rev = evaluate_exported_glb_controls(NI_V2_GLB, list(reversed(combo_actions)), scene=sc)
    d_combo = diff_evaluated_rig_states(ev_fwd, ev_rev)
    assert d_combo["max_abs_morph_delta"] == 0.0
    assert d_combo["max_abs_quat_delta"] <= 1e-12
    assert d_combo["max_abs_disp_mm_delta"] == 0.0
    assert ev_fwd["posed_stats"]["head_max_disp_mm"] > 5.0

    # Reset after arbitrary combo restores neutral identically
    ev_rst = evaluate_exported_glb_controls(NI_V2_GLB, [*combo_actions, {"type": "RESET_NEUTRAL_POSE"}], scene=sc)
    ev_clean = evaluate_exported_glb_controls(NI_V2_GLB, [], scene=sc)
    assert diff_evaluated_rig_states(ev_rst, ev_clean)["max_abs_combined_delta"] <= 1e-12
    assert ev_rst["posed_stats"]["head_max_disp_mm"] == 0.0


def test_a03_1_pose_space_correctives_and_js_parity() -> None:
    assert evaluate_corrective_morphs({"jawOpen": 0.8}, None) == {}
    assert evaluate_corrective_morphs({"jawOpen": 0.8}, {}) == {}

    spec = {
        "corr_smile_jaw": {"mode": "product", "drivers": {"mouthSmileLeft": 0.8, "jawOpen": 0.6}},
        "corr_blink_mid": {
            "mode": "inbetween",
            "drivers": {"eyeBlinkLeft": 1.0},
            "keys": [[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]],
        },
        "corr_bad_zero_def": {"mode": "product", "drivers": {"jawOpen": 0.0}},
        "jawOpen": {"mode": "product", "drivers": {"mouthSmileLeft": 0.5}},
    }

    cases = [
        {"mouthSmileLeft": 1.0, "jawOpen": 0.3, "eyeBlinkLeft": 0.5},
        {"mouthSmileLeft": 0.4, "jawOpen": 0.6, "eyeBlinkLeft": 0.25},
        {"mouthSmileLeft": 0.8, "jawOpen": 0.6, "eyeBlinkLeft": 0.75},
        {"eyeBlinkLeft": 1.0},
        {},
    ]
    r0 = evaluate_corrective_morphs(cases[0], spec)
    assert abs(r0["corr_smile_jaw"] - 0.5) < 1e-12
    assert abs(r0["corr_blink_mid"] - 1.0) < 1e-12
    assert "corr_bad_zero_def" not in r0
    assert "jawOpen" not in r0

    if JS_REDUCER.is_file() and shutil.which("node") is not None:
        script = (
            f"import {{ evaluateCorrectiveMorphs }} from {json.dumps(JS_REDUCER.as_uri())};\n"
            "const chunks = [];\n"
            "for await (const c of process.stdin) chunks.push(c);\n"
            "const { cases, spec } = JSON.parse(Buffer.concat(chunks).toString('utf8'));\n"
            "process.stdout.write(JSON.stringify(cases.map((c) => evaluateCorrectiveMorphs(c, spec))));\n"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            input=json.dumps({"cases": cases, "spec": spec}),
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        js_out = json.loads(proc.stdout)
        for idx, (c_map, js_r) in enumerate(zip(cases, js_out, strict=True)):
            py_r = evaluate_corrective_morphs(c_map, spec)
            assert set(py_r.keys()) == set(js_r.keys()), f"case {idx} key mismatch: {py_r} vs {js_r}"
            for k in py_r:
                assert abs(py_r[k] - float(js_r[k])) <= 1e-12, f"case {idx} key {k}: {py_r[k]} vs {js_r[k]}"


def test_a03_2_single_drive_speech_articulation_priority_and_blink_squint_js_parity() -> None:
    allowed = set(SINGLE_DRIVE_SPEECH_ALLOWED_KEYS)
    for i in range(41):
        w = sample_single_drive_speech_at(0.1 * i)
        assert set(w.keys()).issubset(allowed)
        assert all(not k.startswith("viseme_") for k in w)
        assert w.get("mouthClose", 0.0) <= w.get("jawOpen", 0.0) + 1e-9

    cleaned = sanitize_single_drive_speech_weights(
        {"jawOpen": 0.4, "mouthClose": 0.9, "viseme_aa": 0.9, "eyeBlinkLeft": 0.7, "browInnerUp": 0.5, "mouthFunnel": 0.6}
    )
    assert cleaned == {"jawOpen": 0.4, "mouthClose": 0.4, "mouthFunnel": 0.6}

    seqs: list[list[dict[str, Any]]] = [
        [
            {"type": "SET_EXPRESSION", "name": "smile"},
            {"type": "SET_SPEECH_FRAME", "weights": sample_single_drive_speech_at(2.65), "singleDrive": True},
        ],
        [
            {"type": "SET_SPEECH_FRAME", "weights": sample_single_drive_speech_at(2.65), "singleDrive": True},
            {"type": "SET_EXPRESSION", "name": "smile"},
        ],
        [
            {"type": "SET_EXPRESSION", "name": "jaw_open"},
            {"type": "SET_SPEECH_FRAME", "weights": {"mouthPressLeft": 0.85, "mouthPressRight": 0.85}, "singleDrive": True},
        ],
        [
            {"type": "SET_BLINK", "value": {"left": 1.0, "right": 0.0}},
            {"type": "SET_SPEECH_FRAME", "weights": sample_single_drive_speech_at(0.80), "singleDrive": True},
            {"type": "SET_MORPH_WEIGHTS", "weights": {"eyeSquintLeft": 0.35}},
        ],
    ]
    c0 = compose_rig_state(reduce_control_sequence(seqs[0]))
    c1 = compose_rig_state(reduce_control_sequence(seqs[1]))
    assert c0 == c1
    assert c0["morphWeights"]["jawOpen"] == pytest.approx(0.44)
    assert c0["morphWeights"]["mouthSmileLeft"] < 0.45

    c_seal = compose_rig_state(reduce_control_sequence(seqs[2]))
    assert "jawOpen" not in c_seal["morphWeights"]

    c_wink = compose_rig_state(reduce_control_sequence(seqs[3]))
    assert c_wink["morphWeights"]["eyeBlinkLeft"] == 1.0
    assert "eyeBlinkRight" not in c_wink["morphWeights"]
    assert c_wink["morphWeights"]["eyeSquintLeft"] <= 0.04

    if JS_REDUCER.is_file() and shutil.which("node") is not None:
        script = (
            f"import {{ createInitialControlState, reduceControlAction, composeRigState }} from {json.dumps(JS_REDUCER.as_uri())};\n"
            "const chunks = [];\n"
            "for await (const c of process.stdin) chunks.push(c);\n"
            "const seqs = JSON.parse(Buffer.concat(chunks).toString('utf8'));\n"
            "const out = seqs.map((acts) => {\n"
            "  let st = createInitialControlState();\n"
            "  for (const a of acts) st = reduceControlAction(st, a);\n"
            "  return composeRigState(st);\n"
            "});\n"
            "process.stdout.write(JSON.stringify(out));\n"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            input=json.dumps(seqs),
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        js_out = json.loads(proc.stdout)
        for idx, (acts, js_c) in enumerate(zip(seqs, js_out, strict=True)):
            py_c = compose_rig_state(reduce_control_sequence(acts))
            assert set(py_c["morphWeights"].keys()) == set(js_c["morphWeights"].keys()), f"seq {idx}"
            for k, v in py_c["morphWeights"].items():
                assert abs(v - float(js_c["morphWeights"][k])) <= 1e-12, f"seq {idx} key {k}"


def test_a03_unconditional_mouth_close_clamp_bilabial_and_js_parity() -> None:
    # Bilabial/lip-press presets omit mouthClose so jawOpen==0 never triggers upward lip interpenetration
    assert "mouthClose" not in VISEME_PRESETS["viseme_MM"]
    assert VISEME_PRESETS["viseme_MM"]["mouthPressLeft"] == pytest.approx(0.65)
    assert VISEME_PRESETS["viseme_MM"]["mouthPressRight"] == pytest.approx(0.65)
    assert VISEME_PRESETS["viseme_MM"]["mouthRollUpper"] == pytest.approx(0.22)
    assert VISEME_PRESETS["viseme_MM"]["mouthRollLower"] == pytest.approx(0.22)

    assert "mouthClose" not in EXPRESSION_PRESETS["lip_press"]
    assert EXPRESSION_PRESETS["lip_press"] == {"mouthPressLeft": 0.88, "mouthPressRight": 0.88}

    mm_timed = sample_timed_speech_at(0.35)
    assert "mouthClose" not in mm_timed
    assert "jawOpen" not in mm_timed
    assert mm_timed["mouthPressLeft"] == pytest.approx(0.65)
    assert mm_timed["mouthPressRight"] == pytest.approx(0.65)

    scenarios: list[list[dict[str, Any]]] = [
        # 0: viseme_MM via SET_VISEME
        [{"type": "SET_VISEME", "viseme": "viseme_MM"}],
        # 1: viseme_MM via SET_EXPRESSION
        [{"type": "SET_EXPRESSION", "name": "viseme_MM"}],
        # 2: lip_press via SET_EXPRESSION
        [{"type": "SET_EXPRESSION", "name": "lip_press"}],
        # 3: legacy SET_SPEECH_FRAME (singleDriveSpeech=False) with mouthClose > jawOpen
        [
            {"type": "SET_EXPRESSION", "name": "speech"},
            {"type": "SET_SPEECH_FRAME", "weights": {"jawOpen": 0.20, "mouthClose": 0.85}, "singleDrive": False},
        ],
        # 4: legacy SET_SPEECH_FRAME (singleDriveSpeech=False) with jawOpen == 0
        [
            {"type": "SET_EXPRESSION", "name": "speech"},
            {"type": "SET_SPEECH_FRAME", "weights": {"mouthClose": 0.85}, "singleDrive": False},
        ],
        # 5: customMorphOverrides mouthClose=0.90 with jawOpen == 0
        [{"type": "SET_MORPH_WEIGHTS", "weights": {"mouthClose": 0.90}}],
        # 6: paired jawOpen=0.45, mouthClose=0.45 via customMorphOverrides
        [{"type": "SET_MORPH_WEIGHTS", "weights": {"jawOpen": 0.45, "mouthClose": 0.45}}],
        # 7: paired jawOpen=0.45, mouthClose=0.45 via legacy SET_SPEECH_FRAME
        [
            {"type": "SET_EXPRESSION", "name": "speech"},
            {"type": "SET_SPEECH_FRAME", "weights": {"jawOpen": 0.45, "mouthClose": 0.45}, "singleDrive": False},
        ],
        # 8: paired jawOpen=0.45, mouthClose=0.45 via singleDrive SET_SPEECH_FRAME
        [
            {"type": "SET_EXPRESSION", "name": "neutral"},
            {"type": "SET_SPEECH_FRAME", "weights": {"jawOpen": 0.45, "mouthClose": 0.45}, "singleDrive": True},
        ],
        # 9: raw viseme override dict with mouthClose > jawOpen
        [{"type": "SET_VISEME", "viseme": {"jawOpen": 0.15, "mouthClose": 0.70}}],
    ]

    states = [reduce_control_sequence(acts) for acts in scenarios]
    composed = [compose_rig_state(st) for st in states]

    # viseme_MM and lip_press emit zero mouthClose
    for idx in (0, 1, 2):
        assert "mouthClose" not in composed[idx]["morphWeights"], f"scenario {idx} leaked mouthClose"
    assert composed[0]["morphWeights"]["mouthPressLeft"] == pytest.approx(0.65)
    assert composed[0]["morphWeights"]["mouthRollUpper"] == pytest.approx(0.22)
    assert composed[2]["morphWeights"]["mouthPressLeft"] == pytest.approx(0.88)
    assert composed[2]["morphWeights"]["mouthPressRight"] == pytest.approx(0.88)

    # Legacy SET_SPEECH_FRAME (singleDriveSpeech=False) clamps mouthClose <= jawOpen
    assert states[3]["singleDriveSpeech"] is False
    assert composed[3]["morphWeights"]["jawOpen"] == pytest.approx(0.20)
    assert composed[3]["morphWeights"]["mouthClose"] == pytest.approx(0.20)
    assert states[4]["singleDriveSpeech"] is False
    assert "mouthClose" not in composed[4]["morphWeights"]

    # customMorphOverrides {mouthClose: 0.90} with jawOpen == 0 omits mouthClose
    assert "mouthClose" not in composed[5]["morphWeights"]

    # Paired {jawOpen: 0.45, mouthClose: 0.45} preserves mouthClose == 0.45 across all paths
    for idx in (6, 7, 8):
        assert composed[idx]["morphWeights"]["jawOpen"] == pytest.approx(0.45)
        assert composed[idx]["morphWeights"]["mouthClose"] == pytest.approx(0.45)

    # Raw viseme override clamps mouthClose <= jawOpen
    assert composed[9]["morphWeights"]["jawOpen"] == pytest.approx(0.15)
    assert composed[9]["morphWeights"]["mouthClose"] == pytest.approx(0.15)

    # Exact 1:1 Python/JS parity (<= 1e-12) across all scenarios + timed speech sample
    if JS_REDUCER.is_file() and shutil.which("node") is not None:
        script = (
            f"import {{ createInitialControlState, reduceControlAction, composeRigState, sampleTimedSpeechAt }} from {json.dumps(JS_REDUCER.as_uri())};\n"
            "const chunks = [];\n"
            "for await (const c of process.stdin) chunks.push(c);\n"
            "const seqs = JSON.parse(Buffer.concat(chunks).toString('utf8'));\n"
            "const composed = seqs.map((acts) => {\n"
            "  let st = createInitialControlState();\n"
            "  for (const a of acts) st = reduceControlAction(st, a);\n"
            "  return composeRigState(st);\n"
            "});\n"
            "process.stdout.write(JSON.stringify({ composed, mmTimed: sampleTimedSpeechAt(0.35) }));\n"
        )
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            input=json.dumps(scenarios),
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        js_payload = json.loads(proc.stdout)
        js_composed = js_payload["composed"]
        js_mm_timed = js_payload["mmTimed"]

        assert set(mm_timed.keys()) == set(js_mm_timed.keys())
        for k, v in mm_timed.items():
            assert abs(v - float(js_mm_timed[k])) <= 1e-12

        for idx, (py_c, js_c) in enumerate(zip(composed, js_composed, strict=True)):
            assert set(py_c["morphWeights"].keys()) == set(js_c["morphWeights"].keys()), f"scenario {idx}"
            assert _max_composed_delta(py_c, js_c) <= 1e-12, f"scenario {idx} parity mismatch"


def test_a03_lipsync_viseme_map_and_frames_enforce_mouth_close_le_jaw_open() -> None:
    assert "mouthClose" not in VISEME_TO_ARKIT["PP"]
    assert VISEME_TO_ARKIT["PP"]["mouthPressLeft"] > 0.0
    assert VISEME_TO_ARKIT["PP"]["mouthPressRight"] > 0.0
    assert VISEME_TO_ARKIT["PP"]["mouthRollUpper"] > 0.0
    assert VISEME_TO_ARKIT["PP"]["mouthRollLower"] > 0.0

    for viseme in CANONICAL_VISEMES_15:
        mapping = VISEME_TO_ARKIT[viseme]
        assert mapping.get("mouthClose", 0.0) <= mapping.get("jawOpen", 0.0), (
            f"VISEME_TO_ARKIT[{viseme!r}] violates mouthClose <= jawOpen"
        )

    for transcript in (
        "mama papa baby bump",
        "noon linen singing none",
        "Hello world, please show our smooth vocal motion!",
    ):
        track = generate_lipsync_track(transcript=transcript, fps=30.0)
        jaw = track.arkit_curves["jawOpen"]
        close = track.arkit_curves.get("mouthClose")
        if close is not None:
            assert bool(np.all(close <= jaw)), f"mouthClose exceeded jawOpen for {transcript!r}"

    sr = 16000
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.0 * t)) * (t > 0.1) * (t < 1.4)
    audio = (0.35 * env * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
    track_audio = generate_lipsync_track(audio_samples=audio, sample_rate=sr, fps=30.0)
    close_audio = track_audio.arkit_curves.get("mouthClose")
    if close_audio is not None:
        assert bool(np.all(close_audio <= track_audio.arkit_curves["jawOpen"]))


def _quat_ang_deg(a: np.ndarray, b: np.ndarray) -> float:
    qa = _quat_norm(a)
    qb = _quat_norm(b)
    s = -1.0 if float(np.dot(qa, qb)) < 0.0 else 1.0
    return math.degrees(2.0 * math.atan2(float(np.linalg.norm(qa - s * qb)), float(np.linalg.norm(qa + s * qb))))


def _ref_3bone_world_delta(composed: dict[str, Any]) -> np.ndarray:
    q_acc = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    for b in ("neck_01", "neck_02", "head"):
        ex, ey, ez = composed["bones"][b]["eulerRad"]
        q_acc = _quat_norm(_quat_mul(_euler_yxz_to_quat(float(ex), float(ey), float(ez)), q_acc))
    return q_acc


def _syn_scene(nodes: list[dict[str, Any]], parents: dict[int, int], skins: list[dict[str, Any]] | None = None) -> Scene:
    return Scene(path=Path("synthetic_a03.glb"), gltf={"nodes": nodes, "skins": skins or []}, prims=[], parents=parents)


def test_a03_neck_lineage_3_2_1_0_chains_siblings_mixed_roots_parent_gaze_and_reset() -> None:
    """Verify exact 3-bone reference parity on isolated & mixed 3-DOF poses across 3/2/1-bone lineages,
    zero motion on missing-head rigs & decorative siblings, rotated parent invariance, eye gaze parity,
    mixed roots, neutral reset, and rapid sequential updates."""
    poses = [
        {"neckYaw": 25.0, "neckPitch": 0.0, "neckTilt": 0.0, "gazeH": 0.0, "gazeV": 0.0},
        {"neckYaw": 0.0, "neckPitch": 20.0, "neckTilt": 0.0, "gazeH": 0.0, "gazeV": 0.0},
        {"neckYaw": 0.0, "neckPitch": 0.0, "neckTilt": 20.0, "gazeH": 0.0, "gazeV": 0.0},
        {"neckYaw": 25.0, "neckPitch": 15.0, "neckTilt": 12.0, "gazeH": -15.0, "gazeV": 6.0},
        {"neckYaw": -45.0, "neckPitch": -20.0, "neckTilt": 25.0, "gazeH": 18.0, "gazeV": -10.0},
    ]
    q_parent_rot = _euler_yxz_to_quat(math.radians(14.0), math.radians(-37.0), math.radians(9.0)).tolist()
    q_bone_rest = _euler_yxz_to_quat(math.radians(-6.0), math.radians(11.0), math.radians(-4.0)).tolist()

    sc_3b = _syn_scene(
        [
            {"name": "spine_03", "rotation": q_parent_rot},
            {"name": "neck_01", "rotation": q_bone_rest},
            {"name": "neck_02", "rotation": [0, 0, 0, 1]},
            {"name": "head", "rotation": q_bone_rest},
            {"name": "eye_l", "rotation": [0, 0, 0, 1]},
            {"name": "eye_r", "rotation": [0, 0, 0, 1]},
        ],
        {1: 0, 2: 1, 3: 2, 4: 3, 5: 3},
        [{"joints": [0, 1, 2, 3, 4, 5]}],
    )
    sc_2b_n1h = _syn_scene(
        [
            {"name": "spine_03", "rotation": q_parent_rot},
            {"name": "neck_01", "rotation": q_bone_rest},
            {"name": "head", "rotation": q_bone_rest},
            {"name": "eye_l", "rotation": [0, 0, 0, 1]},
            {"name": "eye_r", "rotation": [0, 0, 0, 1]},
        ],
        {1: 0, 2: 1, 3: 2, 4: 2},
        [{"joints": [0, 1, 2, 3, 4]}],
    )
    sc_2b_n2h = _syn_scene(
        [
            {"name": "spine_03", "rotation": q_parent_rot},
            {"name": "neck_02", "rotation": q_bone_rest},
            {"name": "head", "rotation": q_bone_rest},
            {"name": "eye_l", "rotation": [0, 0, 0, 1]},
            {"name": "eye_r", "rotation": [0, 0, 0, 1]},
        ],
        {1: 0, 2: 1, 3: 2, 4: 2},
        [{"joints": [0, 1, 2, 3, 4]}],
    )
    sc_1b = _syn_scene(
        [
            {"name": "spine_03", "rotation": q_parent_rot},
            {"name": "head", "rotation": q_bone_rest},
            {"name": "eye_l", "rotation": [0, 0, 0, 1]},
            {"name": "eye_r", "rotation": [0, 0, 0, 1]},
        ],
        {1: 0, 2: 1, 3: 1},
        [{"joints": [0, 1, 2, 3]}],
    )
    # 0-bone / missing-head torso rig (must receive zero neck/head motion)
    sc_nohead = _syn_scene(
        [
            {"name": "spine_03", "rotation": q_parent_rot},
            {"name": "neck_01", "rotation": q_bone_rest},
            {"name": "neck_02", "rotation": [0, 0, 0, 1]},
        ],
        {1: 0, 2: 1},
        [{"joints": [0, 1, 2]}],
    )
    # Off-lineage decorative sibling named neck_02 under spine_03 + unskinned decorative prop named head.001
    sc_sibling = _syn_scene(
        [
            {"name": "spine_03", "rotation": q_parent_rot},
            {"name": "neck_01", "rotation": q_bone_rest},
            {"name": "head", "rotation": q_bone_rest},
            {"name": "neck_02", "rotation": [0, 0, 0, 1]},
            {"name": "head.001", "rotation": [0, 0, 0, 1]},
        ],
        {1: 0, 2: 1, 3: 0, 4: 0},
        [{"joints": [0, 1, 2, 3]}],
    )
    # Mixed roots in one Scene: Root A (3-bone, rotated parent) + Root B (2-bone)
    sc_mixed = _syn_scene(
        [
            {"name": "rootA", "rotation": q_parent_rot},
            {"name": "neck_01", "rotation": q_bone_rest},
            {"name": "neck_02", "rotation": [0, 0, 0, 1]},
            {"name": "head", "rotation": q_bone_rest},
            {"name": "rootB", "rotation": [0, 0, 0, 1]},
            {"name": "neck_01.001", "rotation": [0, 0, 0, 1]},
            {"name": "head.001", "rotation": [0, 0, 0, 1]},
        ],
        {1: 0, 2: 1, 3: 2, 5: 4, 6: 5},
        [{"joints": [0, 1, 2, 3]}, {"joints": [4, 5, 6]}],
    )

    for p in poses:
        st = reduce_control_action(
            create_initial_control_state(),
            {"type": "SET_NECK", "neckYaw": p["neckYaw"], "neckPitch": p["neckPitch"], "neckTilt": p["neckTilt"]},
        )
        st = reduce_control_action(st, {"type": "SET_GAZE", "gazeH": p["gazeH"], "gazeV": p["gazeV"]})
        comp = compose_rig_state(st)
        q_ref3 = _ref_3bone_world_delta(comp)

        for sc, h_idx, el_idx in [
            (sc_3b, 3, 4),
            (sc_2b_n1h, 2, 3),
            (sc_2b_n2h, 2, 3),
            (sc_1b, 1, 2),
        ]:
            w0 = sc.world_matrices({})
            jrot, tel = compute_glb_joint_rotations(sc, comp)
            w1 = sc.world_matrices(jrot)
            q_hd = _quat_norm(_quat_mul(_mat_to_quat(w1[h_idx]), _quat_conj(_mat_to_quat(w0[h_idx]))))
            assert _quat_ang_deg(q_hd, q_ref3) < 1e-9
            assert "head" in tel
            ge = comp["bones"]["eye_l"]["eulerRad"]
            q_el_exp = _quat_norm(_quat_mul(_euler_yxz_to_quat(*ge), _quat_mul(q_ref3, _mat_to_quat(w0[el_idx]))))
            assert _quat_ang_deg(_mat_to_quat(w1[el_idx]), q_el_exp) < 1e-9

        # Missing-head rig -> zero motion
        j_nh, tel_nh = compute_glb_joint_rotations(sc_nohead, comp)
        assert j_nh == {}
        assert tel_nh == {}

        # Decorative off-lineage sibling neck_02 & unskinned head.001 -> zero motion; driven head hits exact 3-bone ref
        w0_s = sc_sibling.world_matrices({})
        j_s, tel_s = compute_glb_joint_rotations(sc_sibling, comp)
        assert "neck_02" not in j_s
        assert "head.001" not in j_s
        assert "neck_02" not in tel_s
        w1_s = sc_sibling.world_matrices(j_s)
        q_hd_s = _quat_norm(_quat_mul(_mat_to_quat(w1_s[2]), _quat_conj(_mat_to_quat(w0_s[2]))))
        assert _quat_ang_deg(q_hd_s, q_ref3) < 1e-9

        # Mixed roots in one Scene -> both Root A (3-bone) and Root B (2-bone) match 3-bone ref exactly
        w0_m = sc_mixed.world_matrices({})
        j_m, _ = compute_glb_joint_rotations(sc_mixed, comp)
        w1_m = sc_mixed.world_matrices(j_m)
        q_a = _quat_norm(_quat_mul(_mat_to_quat(w1_m[3]), _quat_conj(_mat_to_quat(w0_m[3]))))
        q_b = _quat_norm(_quat_mul(_mat_to_quat(w1_m[6]), _quat_conj(_mat_to_quat(w0_m[6]))))
        assert _quat_ang_deg(q_a, q_ref3) < 1e-9
        assert _quat_ang_deg(q_b, q_ref3) < 1e-9

    # Rapid sequential updates + neutral reset invariance
    st_seq = create_initial_control_state()
    for p in poses:
        st_seq = reduce_control_action(
            st_seq,
            {"type": "SET_NECK", "neckYaw": p["neckYaw"], "neckPitch": p["neckPitch"], "neckTilt": p["neckTilt"]},
        )
        st_seq = reduce_control_action(st_seq, {"type": "SET_GAZE", "gazeH": p["gazeH"], "gazeV": p["gazeV"]})
        compute_glb_joint_rotations(sc_2b_n1h, compose_rig_state(st_seq))
    st_reset = reduce_control_action(st_seq, {"type": "RESET_NEUTRAL_POSE"})
    j_reset, tel_reset = compute_glb_joint_rotations(sc_2b_n1h, compose_rig_state(st_reset))
    assert j_reset == {}
    w0_2b = sc_2b_n1h.world_matrices({})
    assert _quat_ang_deg(np.array(tel_reset["head"]["worldQuat"]), _mat_to_quat(w0_2b[2])) < 1e-12


def test_a03_round2_twin_split_eyes_and_ambiguous_node_name_safety() -> None:
    """Regressions for Codex 024916Z: twin sibling skeletons under one root, split eye skins,
    explicit ValueError on duplicate glTF node names when Scene lacks node_overrides, and exact
    int-index resolution when Scene exposes node_overrides (plus neutral reset)."""
    import pytest

    from moppet.aaa2027.v4.glb_scene import _local

    q_r0 = _euler_yxz_to_quat(math.radians(11.0), math.radians(-23.0), math.radians(7.0)).tolist()
    q_r1 = _euler_yxz_to_quat(math.radians(-8.0), math.radians(17.0), math.radians(-5.0)).tolist()

    st = reduce_control_action(
        create_initial_control_state(),
        {"type": "SET_NECK", "neckYaw": 60.0, "neckPitch": 30.0, "neckTilt": -35.0},
    )
    st = reduce_control_action(st, {"type": "SET_GAZE", "gazeH": 21.0, "gazeV": -15.0})
    st["convergenceOverrideDeg"] = 0.0
    comp = compose_rig_state(st)
    q_ref3 = _ref_3bone_world_delta(comp)
    q_el_d = _euler_yxz_to_quat(*comp["bones"]["eye_l"]["eulerRad"])
    q_er_d = _euler_yxz_to_quat(*comp["bones"]["eye_r"]["eulerRad"])

    # 1. twin: two independent sibling skeletons under ONE shared root node 0
    sc_twin = _syn_scene(
        [
            {"name": "root", "rotation": q_r0},
            {"name": "rig0", "rotation": q_r1},
            {"name": "neck_01", "rotation": q_r0},
            {"name": "head", "rotation": q_r1},
            {"name": "eye_l", "rotation": q_r0},
            {"name": "eye_r", "rotation": q_r1},
            {"name": "rig1", "rotation": q_r0},
            {"name": "neck_01.002", "rotation": q_r1},
            {"name": "head.002", "rotation": q_r0},
            {"name": "eye_l.002", "rotation": q_r1},
            {"name": "eye_r.002", "rotation": q_r0},
        ],
        {1: 0, 2: 1, 3: 2, 4: 3, 5: 3, 6: 0, 7: 6, 8: 7, 9: 8, 10: 8},
        [{"joints": [2, 3, 4, 5]}, {"joints": [7, 8, 9, 10]}],
    )
    w0_t = sc_twin.world_matrices({})
    jt, _ = compute_glb_joint_rotations(sc_twin, comp)
    w1_t = sc_twin.world_matrices(jt)
    for h_i, el_i, er_i in [(3, 4, 5), (8, 9, 10)]:
        q_h = _quat_norm(_quat_mul(_mat_to_quat(w1_t[h_i]), _quat_conj(_mat_to_quat(w0_t[h_i]))))
        assert _quat_ang_deg(q_h, q_ref3) < 1e-9
        assert _quat_ang_deg(_mat_to_quat(w1_t[el_i]), _quat_norm(_quat_mul(q_el_d, _quat_mul(q_ref3, _mat_to_quat(w0_t[el_i]))))) < 1e-9
        assert _quat_ang_deg(_mat_to_quat(w1_t[er_i]), _quat_norm(_quat_mul(q_er_d, _quat_mul(q_ref3, _mat_to_quat(w0_t[er_i]))))) < 1e-9

    # 2. splitEyes: skin 0 has [neck_01, head], skin 1 has [head, eye_l, eye_r]
    sc_split = _syn_scene(
        [
            {"name": "root", "rotation": q_r0},
            {"name": "neck_01", "rotation": q_r1},
            {"name": "head", "rotation": q_r0},
            {"name": "eye_l", "rotation": q_r1},
            {"name": "eye_r", "rotation": q_r0},
        ],
        {1: 0, 2: 1, 3: 2, 4: 2},
        [{"joints": [1, 2]}, {"joints": [2, 3, 4]}],
    )
    w0_sp = sc_split.world_matrices({})
    jsp, _ = compute_glb_joint_rotations(sc_split, comp)
    w1_sp = sc_split.world_matrices(jsp)
    assert _quat_ang_deg(_quat_norm(_quat_mul(_mat_to_quat(w1_sp[2]), _quat_conj(_mat_to_quat(w0_sp[2])))), q_ref3) < 1e-9
    assert _quat_ang_deg(_mat_to_quat(w1_sp[3]), _quat_norm(_quat_mul(q_el_d, _quat_mul(q_ref3, _mat_to_quat(w0_sp[3]))))) < 1e-9
    assert _quat_ang_deg(_mat_to_quat(w1_sp[4]), _quat_norm(_quat_mul(q_er_d, _quat_mul(q_ref3, _mat_to_quat(w0_sp[4]))))) < 1e-9

    # 3. Duplicate unskinned prop names (propLast / propFirst / propNeckLast / propEyesLast)
    class _LegacyScene(Scene):
        """Force legacy str-only Scene without node_overrides."""

        node_overrides = None  # type: ignore[assignment]

    class _IndexCapableScene(Scene):
        """Scene subclass implementing Claude's node_overrides(int | unique str) contract."""

        def node_overrides(self, joint_rot: Any) -> dict[int, np.ndarray]:
            nodes = self.gltf["nodes"]
            by_nm: dict[Any, list[int]] = {}
            for ii, nn in enumerate(nodes):
                by_nm.setdefault(nn.get("name"), []).append(ii)
            over: dict[int, np.ndarray] = {}
            for k, q in (joint_rot or {}).items():
                if isinstance(k, str):
                    hits = by_nm.get(k, [])
                    if not hits:
                        continue
                    if len(hits) > 1:
                        raise ValueError(f"ambiguous {k}")
                    idx = hits[0]
                else:
                    idx = int(k)
                over[idx] = np.asarray(q, dtype=np.float64)
            return over

        def world_matrices(self, joint_rot: Any = None) -> list[np.ndarray]:
            nodes = self.gltf["nodes"]
            over = self.node_overrides(joint_rot)
            cache: dict[int, np.ndarray] = {}

            def world(ii: int) -> np.ndarray:
                if ii not in cache:
                    loc = _local(nodes[ii], over.get(ii))
                    cache[ii] = world(self.parents[ii]) @ loc if ii in self.parents else loc
                return cache[ii]

            return [world(ii) for ii in range(len(nodes))]

    for prop_name, prop_before in [("head", False), ("head", True), ("neck_01", False), ("eye_l", False)]:
        if prop_before:
            nodes = [
                {"name": "root", "rotation": q_r0},
                {"name": prop_name, "rotation": q_r1},
                {"name": "neck_01", "rotation": q_r0},
                {"name": "head", "rotation": q_r1},
                {"name": "eye_l", "rotation": q_r0},
                {"name": "eye_r", "rotation": q_r1},
            ]
            parents = {1: 0, 2: 0, 3: 2, 4: 3, 5: 3}
            skins = [{"joints": [2, 3, 4, 5]}]
            prop_idx, h_idx, el_idx, er_idx = 1, 3, 4, 5
        else:
            nodes = [
                {"name": "root", "rotation": q_r0},
                {"name": "neck_01", "rotation": q_r0},
                {"name": "head", "rotation": q_r1},
                {"name": "eye_l", "rotation": q_r0},
                {"name": "eye_r", "rotation": q_r1},
                {"name": prop_name, "rotation": q_r1},
            ]
            parents = {1: 0, 2: 1, 3: 2, 4: 2, 5: 0}
            skins = [{"joints": [1, 2, 3, 4]}]
            prop_idx, h_idx, el_idx, er_idx = 5, 2, 3, 4

        sc_leg = _LegacyScene(path=Path("leg.glb"), gltf={"nodes": nodes, "skins": skins}, prims=[], parents=parents)
        with pytest.raises(ValueError, match="Ambiguous glTF node name"):
            compute_glb_joint_rotations(sc_leg, comp)

        sc_idx = _IndexCapableScene(path=Path("idx.glb"), gltf={"nodes": nodes, "skins": skins}, prims=[], parents=parents)
        w0_i = sc_idx.world_matrices({})
        j_i, _ = compute_glb_joint_rotations(sc_idx, comp)
        w1_i = sc_idx.world_matrices(j_i)
        assert _quat_ang_deg(_mat_to_quat(w1_i[prop_idx]), _mat_to_quat(w0_i[prop_idx])) < 1e-12
        assert _quat_ang_deg(_quat_norm(_quat_mul(_mat_to_quat(w1_i[h_idx]), _quat_conj(_mat_to_quat(w0_i[h_idx])))), q_ref3) < 1e-9
        assert _quat_ang_deg(_mat_to_quat(w1_i[el_idx]), _quat_norm(_quat_mul(q_el_d, _quat_mul(q_ref3, _mat_to_quat(w0_i[el_idx]))))) < 1e-9
        assert _quat_ang_deg(_mat_to_quat(w1_i[er_idx]), _quat_norm(_quat_mul(q_er_d, _quat_mul(q_ref3, _mat_to_quat(w0_i[er_idx]))))) < 1e-9

        # Neutral reset leaves all nodes at exact rest
        j_z, _ = compute_glb_joint_rotations(sc_idx, compose_rig_state(create_initial_control_state()))
        assert j_z == {}

    # 4. Intra-skin duplicate driven heads -> explicit ValueError rejection
    sc_conflict = _syn_scene(
        [
            {"name": "root", "rotation": q_r0},
            {"name": "neck_01", "rotation": q_r0},
            {"name": "head", "rotation": q_r1},
            {"name": "head.001", "rotation": q_r1},
        ],
        {1: 0, 2: 1, 3: 1},
        [{"joints": [1, 2, 3]}],
    )
    with pytest.raises(ValueError, match="Ambiguous driven head lineage"):
        compute_glb_joint_rotations(sc_conflict, comp)

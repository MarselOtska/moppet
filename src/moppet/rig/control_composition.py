"""Plan V4 A03 — Pure Deterministic Facial Control-State Reducer & Exported-GLB Rig Composer (CB-08).

Exact Python counterpart to `Workbench/plugins/moppet/web/control-reducer.js`, plus headless
validation of exported GLB rig controls (`hero_lod0.glb`) completely outside the Studio UI.

Composition policy: ``orthogonal_slices_max_combine_derived_gaze_follow_v1``
  1. Expression preset (or live speech frame when ``activeExpr == 'speech'``).
  2. Viseme slice (``visemeOverride``), max-combined in ``[0, 1]``.
  3. Blink slice (``blinkOverride``), max-combined in ``[0, 1]``.
  4. Derived gaze lid-follow channels (``eyeLook*``) computed purely from effective per-eye gaze angles.
  5. Explicit ``customMorphOverrides``, max-combined in ``[0, 1]``.
  6. Deterministic world-axis YXZ bone Euler deltas (``neck_01``, ``neck_02``, ``head``, ``eye_l``, ``eye_r``)
     and strain-coupled dynamic wrinkle weights.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from moppet.aaa2027.v4.glb_scene import Scene, load_scene

DEG2RAD = math.pi / 180.0
POLICY_NAME = "orthogonal_slices_max_combine_derived_gaze_follow_v1"

GAZE_LIMITS: dict[str, float] = {
    "minH": -25.0,
    "maxH": 25.0,
    "minV": -15.0,
    "maxV": 15.0,
    "defaultConvergenceDeg": 1.2,
}

VISEME_PRESETS: dict[str, dict[str, float]] = {
    "viseme_aa": {"jawOpen": 0.12, "viseme_aa": 0.88, "mouthLowerDownLeft": 0.18, "mouthLowerDownRight": 0.18},
    "viseme_O": {"jawOpen": 0.35, "mouthFunnel": 0.72, "mouthPucker": 0.45, "viseme_O": 0.95},
    "viseme_EE": {
        "jawOpen": 0.18,
        "mouthSmileLeft": 0.55,
        "mouthSmileRight": 0.55,
        "mouthStretchLeft": 0.45,
        "mouthStretchRight": 0.45,
        "viseme_E": 0.90,
    },
    "viseme_FF": {
        "jawOpen": 0.08,
        "mouthRollLower": 0.75,
        "mouthUpperUpLeft": 0.35,
        "mouthUpperUpRight": 0.35,
        "viseme_FF": 0.90,
    },
    "viseme_MM": {
        "jawOpen": 0.0,
        "mouthPressLeft": 0.65,
        "mouthPressRight": 0.65,
        "mouthRollUpper": 0.22,
        "mouthRollLower": 0.22,
    },
}

EXPRESSION_PRESETS: dict[str, dict[str, float]] = {
    "neutral": {},
    "blink": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
    "squint": {
        "eyeSquintLeft": 0.90,
        "eyeSquintRight": 0.90,
        "cheekSquintLeft": 0.65,
        "cheekSquintRight": 0.65,
        "browDownLeft": 0.25,
        "browDownRight": 0.25,
    },
    "smile": {
        "mouthSmileLeft": 0.90,
        "mouthSmileRight": 0.90,
        "cheekSquintLeft": 0.78,
        "cheekSquintRight": 0.78,
        "eyeSquintLeft": 0.55,
        "eyeSquintRight": 0.55,
        "mouthDimpleLeft": 0.30,
        "mouthDimpleRight": 0.30,
        "noseSneerLeft": 0.14,
        "noseSneerRight": 0.14,
    },
    "frown": {
        "browDownLeft": 0.92,
        "browDownRight": 0.92,
        "mouthFrownLeft": 0.72,
        "mouthFrownRight": 0.72,
        "noseSneerLeft": 0.22,
        "noseSneerRight": 0.22,
        "mouthPressLeft": 0.35,
        "mouthPressRight": 0.35,
    },
    "brow_raise": {
        "browInnerUp": 0.95,
        "browOuterUpLeft": 0.85,
        "browOuterUpRight": 0.85,
        "eyeWideLeft": 0.35,
        "eyeWideRight": 0.35,
    },
    "asymmetric": {
        "mouthSmileLeft": 0.82,
        "cheekSquintLeft": 0.55,
        "browOuterUpLeft": 0.82,
        "browDownRight": 0.45,
        "eyeSquintRight": 0.72,
    },
    "jaw_open": {
        "jawOpen": 0.78,
        "mouthFunnel": 0.14,
        "mouthUpperUpLeft": 0.28,
        "mouthUpperUpRight": 0.28,
        "mouthLowerDownLeft": 0.22,
        "mouthLowerDownRight": 0.22,
    },
    "pucker": {"mouthPucker": 0.90, "mouthFunnel": 0.25},
    "lip_press": {"mouthPressLeft": 0.88, "mouthPressRight": 0.88},
    **VISEME_PRESETS,
    "speech": {"jawOpen": 0.42, "mouthFunnel": 0.32, "viseme_aa": 0.35},
}


def _clamp(v: Any, lo: float, hi: float) -> float:
    try:
        n = float(v)
    except (TypeError, ValueError):
        return float(lo)
    if not math.isfinite(n):
        return float(lo)
    return max(float(lo), min(float(hi), n))


def _nz(x: float) -> float:
    return 0.0 if x == 0.0 else float(x)


SINGLE_DRIVE_SPEECH_ALLOWED_KEYS: tuple[str, ...] = (
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "tongueOut",
    "cheekPuff",
)
_SINGLE_DRIVE_SPEECH_KEY_SET: frozenset[str] = frozenset(SINGLE_DRIVE_SPEECH_ALLOWED_KEYS)


def sanitize_single_drive_speech_weights(
    raw: Mapping[str, Any] | None,
    *,
    clamp_mouth_close_to_jaw: bool = True,
) -> dict[str, float]:
    """Sanitize speech weights strictly to mouth/jaw/tongue ARKit-52 channels (AUDIT-03)."""
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for k in sorted(raw.keys()):
        ks = str(k)
        if ks not in _SINGLE_DRIVE_SPEECH_KEY_SET:
            continue
        v = _clamp(raw[k], 0.0, 1.0)
        if v > 1e-6:
            out[ks] = v
    if clamp_mouth_close_to_jaw and "mouthClose" in out:
        clamped_close = min(out["mouthClose"], out.get("jawOpen", 0.0))
        if clamped_close > 1e-6:
            out["mouthClose"] = clamped_close
        else:
            del out["mouthClose"]
    return out


def _normalize_weight_map(raw: Mapping[str, Any] | None) -> dict[str, float]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for k in sorted(raw.keys()):
        v = _clamp(raw[k], 0.0, 1.0)
        if v > 0.0:
            out[str(k)] = v
    return out


def create_initial_control_state() -> dict[str, Any]:
    """Canonical neutral control state matching JS `createInitialControlState()`."""
    return {
        "activeExpr": "neutral",
        "visemeOverride": None,
        "speechOverride": None,
        "singleDriveSpeech": False,
        "blinkOverride": None,
        "customMorphOverrides": {},
        "gazeH": 0.0,
        "gazeV": 0.0,
        "gazeLeftOverride": None,
        "gazeRightOverride": None,
        "neckYaw": 0.0,
        "neckPitch": 0.0,
        "neckTilt": 0.0,
        "convergenceOverrideDeg": None,
        "pupilScale": 0.36,
        "skinSubsurface": 0.36,
    }


def _clamp_eye_spec(spec: Mapping[str, Any] | None, fallback_h: float, fallback_v: float) -> dict[str, float] | None:
    if spec is None:
        return None
    return {
        "h": _clamp(spec.get("h", fallback_h) if spec.get("h") is not None else fallback_h, GAZE_LIMITS["minH"], GAZE_LIMITS["maxH"]),
        "v": _clamp(spec.get("v", fallback_v) if spec.get("v") is not None else fallback_v, GAZE_LIMITS["minV"], GAZE_LIMITS["maxV"]),
    }


def reduce_control_action(prev_state: Mapping[str, Any] | None, action: Mapping[str, Any] | None) -> dict[str, Any]:
    """Pure orthogonal state transition reducer matching `control-reducer.js`."""
    base = create_initial_control_state()
    if prev_state is not None:
        base.update(dict(prev_state))
    if not isinstance(action, Mapping):
        return base

    atype = action.get("type")
    if atype == "RESET_NEUTRAL_POSE":
        return create_initial_control_state()

    if atype == "SET_EXPRESSION":
        name = str(action.get("name") or "neutral")
        keep_speech = (action.get("clearSpeech") is not True) and (
            name == "speech" or base.get("singleDriveSpeech") is True
        )
        return {
            **base,
            "activeExpr": name,
            "speechOverride": base["speechOverride"] if keep_speech else None,
            "singleDriveSpeech": bool(base.get("singleDriveSpeech")) if keep_speech else False,
        }

    if atype == "SET_VISEME":
        v = action.get("viseme")
        if v is None or v == "" or v == "none":
            return {**base, "visemeOverride": None}
        if isinstance(v, str):
            return {**base, "visemeOverride": v}
        return {**base, "visemeOverride": _normalize_weight_map(v)}

    if atype == "SET_SPEECH_FRAME":
        single = action.get("singleDrive") is True
        w = action.get("weights")
        norm_w = (sanitize_single_drive_speech_weights(w) if single else _normalize_weight_map(w)) if w else None
        nxt = {
            **base,
            "speechOverride": norm_w,
            "singleDriveSpeech": bool(single and norm_w),
        }
        if single:
            nxt["visemeOverride"] = None
        return nxt

    if atype == "SET_BLINK":
        val = action.get("value")
        if val is None:
            return {**base, "blinkOverride": None}
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            w = _clamp(val, 0.0, 1.0)
            return {**base, "blinkOverride": {"left": w, "right": w}}
        if isinstance(val, Mapping):
            return {
                **base,
                "blinkOverride": {
                    "left": _clamp(val.get("left", 0.0), 0.0, 1.0),
                    "right": _clamp(val.get("right", 0.0), 0.0, 1.0),
                },
            }
        return {**base, "blinkOverride": None}

    if atype == "CLEAR_BLINK":
        return {**base, "blinkOverride": None}

    if atype == "SET_MORPH_WEIGHTS":
        return {**base, "customMorphOverrides": _normalize_weight_map(action.get("weights") or {})}

    if atype == "SET_GAZE":
        gh = action.get("gazeH")
        gv = action.get("gazeV")
        nxt = {
            **base,
            "gazeH": _clamp(base["gazeH"] if gh is None else gh, GAZE_LIMITS["minH"], GAZE_LIMITS["maxH"]),
            "gazeV": _clamp(base["gazeV"] if gv is None else gv, GAZE_LIMITS["minV"], GAZE_LIMITS["maxV"]),
        }
        if action.get("clearEyeOverrides") is True:
            nxt["gazeLeftOverride"] = None
            nxt["gazeRightOverride"] = None
        return nxt

    if atype == "SET_EYE_GAZE":
        eye = action.get("eye")
        if eye in ("left", "right"):
            key = "gazeLeftOverride" if eye == "left" else "gazeRightOverride"
            if action.get("clear") is True:
                return {**base, key: None}
            cur = base.get(key) or {}
            h_in = action.get("h")
            v_in = action.get("v")
            h_val = cur.get("h", base["gazeH"]) if h_in is None else h_in
            v_val = cur.get("v", base["gazeV"]) if v_in is None else v_in
            return {**base, key: _clamp_eye_spec({"h": h_val, "v": v_val}, base["gazeH"], base["gazeV"])}
        nxt = {**base}
        if "left" in action:
            nxt["gazeLeftOverride"] = _clamp_eye_spec(action.get("left"), base["gazeH"], base["gazeV"])
        if "right" in action:
            nxt["gazeRightOverride"] = _clamp_eye_spec(action.get("right"), base["gazeH"], base["gazeV"])
        return nxt

    if atype == "CLEAR_EYE_GAZE":
        eye = action.get("eye")
        return {
            **base,
            "gazeLeftOverride": None if (not eye or eye == "left") else base["gazeLeftOverride"],
            "gazeRightOverride": None if (not eye or eye == "right") else base["gazeRightOverride"],
        }

    if atype == "SET_NECK":
        ny = action.get("neckYaw")
        np_val = action.get("neckPitch")
        nt = action.get("neckTilt")
        return {
            **base,
            "neckYaw": _clamp(base["neckYaw"] if ny is None else ny, -60.0, 60.0),
            "neckPitch": _clamp(base["neckPitch"] if np_val is None else np_val, -30.0, 30.0),
            "neckTilt": _clamp(base["neckTilt"] if nt is None else nt, -35.0, 35.0),
        }

    if atype == "SET_CONVERGENCE":
        deg = action.get("deg")
        return {
            **base,
            "convergenceOverrideDeg": None if deg is None else _clamp(deg, -5.0, 10.0),
        }

    if atype == "SET_PUPIL":
        ps = action.get("pupilScale")
        return {**base, "pupilScale": _clamp(0.36 if ps is None else ps, 0.15, 0.85)}

    if atype == "SET_SSS":
        ss = action.get("skinSubsurface")
        return {**base, "skinSubsurface": _clamp(0.36 if ss is None else ss, 0.0, 1.0)}

    return base


def reduce_control_sequence(
    actions: Sequence[Mapping[str, Any]],
    initial: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fold an ordered list of actions through `reduce_control_action`."""
    st = create_initial_control_state() if initial is None else {**create_initial_control_state(), **dict(initial)}
    for act in actions:
        st = reduce_control_action(st, act)
    return st


def compute_bilateral_wrinkles_from_morphs(morph_map: Mapping[str, float] | None) -> dict[str, list[float]]:
    """Plan V4 A06: Bilateral strain-coupled dynamic wrinkle intensities `{left, right, mean}`."""
    m = morph_map or {}

    def _g(k: str) -> float:
        return max(0.0, float(m.get(k, 0.0) or 0.0))

    def _union(pairs: list[tuple[str, float]]) -> float:
        comp = 1.0
        for k, gain in pairs:
            comp *= 1.0 - min(1.0, _g(k) * gain)
        return min(1.15, 1.0 - comp)

    brow_l = _union([("browDownLeft", 0.92), ("eyeSquintLeft", 0.78), ("noseSneerLeft", 0.58)])
    brow_r = _union([("browDownRight", 0.92), ("eyeSquintRight", 0.78), ("noseSneerRight", 0.58)])
    fore_l = _union([("browOuterUpLeft", 0.92), ("browInnerUp", 0.90), ("eyeWideLeft", 0.35)])
    fore_r = _union([("browOuterUpRight", 0.92), ("browInnerUp", 0.90), ("eyeWideRight", 0.35)])
    smile_l = _union([
        ("mouthSmileLeft", 0.95),
        ("cheekSquintLeft", 0.82),
        ("mouthDimpleLeft", 0.45),
        ("mouthPressLeft", 0.40),
        ("mouthPucker", 0.22),
        ("mouthFunnel", 0.18),
    ])
    smile_r = _union([
        ("mouthSmileRight", 0.95),
        ("cheekSquintRight", 0.82),
        ("mouthDimpleRight", 0.45),
        ("mouthPressRight", 0.40),
        ("mouthPucker", 0.22),
        ("mouthFunnel", 0.18),
    ])
    return {
        "left": [brow_l, fore_l, smile_l],
        "right": [brow_r, fore_r, smile_r],
        "mean": [0.5 * (brow_l + brow_r), 0.5 * (fore_l + fore_r), 0.5 * (smile_l + smile_r)],
    }


def compute_wrinkles_from_morphs(morph_map: Mapping[str, float] | None) -> list[float]:
    """Drive dynamic wrinkle intensities strictly from composed FACS morph strain (mean of L/R)."""
    return compute_bilateral_wrinkles_from_morphs(morph_map)["mean"]


TIMED_SPEECH_PHONEME_TRACK: tuple[tuple[float, dict[str, float]], ...] = (
    (0.0, {}),
    (0.35, {**VISEME_PRESETS["viseme_MM"]}),
    (0.80, {**VISEME_PRESETS["viseme_aa"], "browInnerUp": 0.14}),
    (1.25, {**VISEME_PRESETS["viseme_FF"]}),
    (1.75, {**VISEME_PRESETS["viseme_EE"], "cheekSquintLeft": 0.24, "cheekSquintRight": 0.24}),
    (2.15, {**VISEME_PRESETS["viseme_MM"]}),
    (2.65, {**VISEME_PRESETS["viseme_O"], "browOuterUpLeft": 0.12, "browOuterUpRight": 0.12}),
    (3.15, {**VISEME_PRESETS["viseme_aa"]}),
    (3.55, {**VISEME_PRESETS["viseme_FF"]}),
    (4.0, {}),
)


def sample_timed_speech_at(time_sec: float) -> dict[str, float]:
    """Deterministic 4.0-second phoneme-keyframed speech sampler matching `control-reducer.js`."""
    track = TIMED_SPEECH_PHONEME_TRACK
    dur = track[-1][0]
    raw_t = float(time_sec)
    t = ((raw_t % dur) + dur) % dur if math.isfinite(raw_t) else 0.0
    k0, k1 = track[0], track[-1]
    for i in range(len(track) - 1):
        if track[i][0] <= t <= track[i + 1][0]:
            k0, k1 = track[i], track[i + 1]
            break
    span = max(k1[0] - k0[0], 1e-6)
    u = _clamp((t - k0[0]) / span, 0.0, 1.0)
    s = u * u * (3.0 - 2.0 * u)
    out: dict[str, float] = {}
    for k in sorted(set(k0[1]) | set(k1[1])):
        v = k0[1].get(k, 0.0) * (1.0 - s) + k1[1].get(k, 0.0) * s
        cv = _clamp(v, 0.0, 1.0)
        if cv > 1e-6:
            out[k] = cv
    return out


ARKIT_SINGLE_DRIVE_SPEECH_TRACK: tuple[tuple[float, dict[str, float]], ...] = (
    (0.0, {}),
    (0.35, {"mouthPressLeft": 0.72, "mouthPressRight": 0.72, "mouthRollUpper": 0.28, "mouthRollLower": 0.28}),
    (
        0.80,
        {
            "jawOpen": 0.68,
            "mouthLowerDownLeft": 0.24,
            "mouthLowerDownRight": 0.24,
            "mouthUpperUpLeft": 0.12,
            "mouthUpperUpRight": 0.12,
        },
    ),
    (1.25, {"jawOpen": 0.12, "mouthRollLower": 0.72, "mouthUpperUpLeft": 0.28, "mouthUpperUpRight": 0.28}),
    (
        1.75,
        {
            "jawOpen": 0.22,
            "mouthSmileLeft": 0.48,
            "mouthSmileRight": 0.48,
            "mouthStretchLeft": 0.42,
            "mouthStretchRight": 0.42,
        },
    ),
    (2.15, {"mouthPressLeft": 0.72, "mouthPressRight": 0.72, "mouthRollUpper": 0.28, "mouthRollLower": 0.28}),
    (2.65, {"jawOpen": 0.44, "mouthFunnel": 0.68, "mouthPucker": 0.45}),
    (3.15, {"jawOpen": 0.62, "mouthLowerDownLeft": 0.22, "mouthLowerDownRight": 0.22}),
    (3.55, {"jawOpen": 0.10, "mouthRollLower": 0.70, "mouthUpperUpLeft": 0.26, "mouthUpperUpRight": 0.26}),
    (4.0, {}),
)


def sample_single_drive_speech_at(time_sec: float) -> dict[str, float]:
    """Deterministic 4.0-second mouth-only ARKit single-drive speech sampler matching `control-reducer.js`."""
    track = ARKIT_SINGLE_DRIVE_SPEECH_TRACK
    dur = track[-1][0]
    raw_t = float(time_sec)
    t = ((raw_t % dur) + dur) % dur if math.isfinite(raw_t) else 0.0
    k0, k1 = track[0], track[-1]
    for i in range(len(track) - 1):
        if track[i][0] <= t <= track[i + 1][0]:
            k0, k1 = track[i], track[i + 1]
            break
    span = max(k1[0] - k0[0], 1e-6)
    u = _clamp((t - k0[0]) / span, 0.0, 1.0)
    s = u * u * (3.0 - 2.0 * u)
    out: dict[str, float] = {}
    for k in sorted(set(k0[1]) | set(k1[1])):
        v = k0[1].get(k, 0.0) * (1.0 - s) + k1[1].get(k, 0.0) * s
        cv = _clamp(v, 0.0, 1.0)
        if cv > 1e-6:
            out[k] = cv
    return sanitize_single_drive_speech_weights(out)


def compose_rig_state(control_state: Mapping[str, Any] | None) -> dict[str, Any]:
    """Pure semantic control state -> canonical rig outputs matching `control-reducer.js`."""
    st = create_initial_control_state()
    if control_state is not None:
        st.update(dict(control_state))

    merged: dict[str, float] = {}

    def _max_merge(src: Mapping[str, Any] | None) -> None:
        if not isinstance(src, Mapping):
            return
        for k, raw_v in src.items():
            v = _clamp(raw_v, 0.0, 1.0)
            if v > merged.get(k, 0.0):
                merged[k] = v

    # 1. Expression preset + speech slice (single-drive speech composes on top of ANY expression with
    #    articulation priority for bilabial seals and lip rounding; legacy speech replaces activeExpr=='speech')
    sp_ov = st.get("speechOverride")
    has_speech = isinstance(sp_ov, Mapping) and len(sp_ov) > 0
    if st["activeExpr"] == "speech" and has_speech:
        _max_merge(sp_ov)
    else:
        _max_merge(EXPRESSION_PRESETS.get(str(st["activeExpr"]), EXPRESSION_PRESETS["neutral"]))
        if has_speech and st.get("singleDriveSpeech") is True:
            press_mean = 0.5 * (float(sp_ov.get("mouthPressLeft", 0.0)) + float(sp_ov.get("mouthPressRight", 0.0)))
            s_seal = _clamp(max(float(sp_ov.get("mouthClose", 0.0)), press_mean) / 0.85, 0.0, 1.0)
            if s_seal > 0.0 and merged.get("jawOpen", 0.0) > 0.0:
                merged["jawOpen"] *= 1.0 - s_seal
            s_round = _clamp(max(float(sp_ov.get("mouthFunnel", 0.0)), float(sp_ov.get("mouthPucker", 0.0))), 0.0, 1.0)
            if s_round > 0.0:
                keep = 1.0 - 0.75 * s_round
                for k in ("mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight"):
                    if merged.get(k, 0.0) > 0.0:
                        merged[k] *= keep
            _max_merge(sp_ov)

    # 2. Viseme overlay
    vis = st["visemeOverride"]
    if isinstance(vis, str):
        _max_merge(VISEME_PRESETS.get(vis) or EXPRESSION_PRESETS.get(vis) or {})
    elif isinstance(vis, Mapping):
        _max_merge(vis)

    # 3. Explicit blink override
    blink = st["blinkOverride"]
    if isinstance(blink, Mapping):
        _max_merge({
            "eyeBlinkLeft": _clamp(blink.get("left", 0.0), 0.0, 1.0),
            "eyeBlinkRight": _clamp(blink.get("right", 0.0), 0.0, 1.0),
        })

    # 4. Derived per-eye gaze lid-follow channels & clamped horizontal vergence
    l_ov = st["gazeLeftOverride"]
    r_ov = st["gazeRightOverride"]
    left_raw_h = _clamp(l_ov["h"] if isinstance(l_ov, Mapping) else st["gazeH"], GAZE_LIMITS["minH"], GAZE_LIMITS["maxH"])
    left_raw_v = _clamp(l_ov["v"] if isinstance(l_ov, Mapping) else st["gazeV"], GAZE_LIMITS["minV"], GAZE_LIMITS["maxV"])
    right_raw_h = _clamp(r_ov["h"] if isinstance(r_ov, Mapping) else st["gazeH"], GAZE_LIMITS["minH"], GAZE_LIMITS["maxH"])
    right_raw_v = _clamp(r_ov["v"] if isinstance(r_ov, Mapping) else st["gazeV"], GAZE_LIMITS["minV"], GAZE_LIMITS["maxV"])
    any_gaze = (
        abs(left_raw_h) > 0.1
        or abs(left_raw_v) > 0.1
        or abs(right_raw_h) > 0.1
        or abs(right_raw_v) > 0.1
    )
    conv_deg = (
        _clamp(st["convergenceOverrideDeg"], -5.0, 10.0)
        if st["convergenceOverrideDeg"] is not None
        else (GAZE_LIMITS["defaultConvergenceDeg"] if any_gaze else 0.0)
    )
    eff_left_h = _clamp(left_raw_h - conv_deg, GAZE_LIMITS["minH"], GAZE_LIMITS["maxH"])
    eff_right_h = _clamp(right_raw_h + conv_deg, GAZE_LIMITS["minH"], GAZE_LIMITS["maxH"])

    _max_merge({
        "eyeLookDownLeft": _clamp(-left_raw_v / 22.0, 0.0, 1.0),
        "eyeLookUpLeft": _clamp(left_raw_v / 22.0, 0.0, 1.0),
        "eyeLookDownRight": _clamp(-right_raw_v / 22.0, 0.0, 1.0),
        "eyeLookUpRight": _clamp(right_raw_v / 22.0, 0.0, 1.0),
        "eyeLookOutLeft": _clamp(eff_left_h / 28.0, 0.0, 1.0) * 0.65,
        "eyeLookInLeft": _clamp(-eff_left_h / 28.0, 0.0, 1.0) * 0.65,
        "eyeLookInRight": _clamp(eff_right_h / 28.0, 0.0, 1.0) * 0.65,
        "eyeLookOutRight": _clamp(-eff_right_h / 28.0, 0.0, 1.0) * 0.65,
    })

    # 5. Explicit channel overrides
    if isinstance(st["customMorphOverrides"], Mapping):
        _max_merge(st["customMorphOverrides"])

    # Enforce ARKit mouthClose <= jawOpen contract unconditionally after all slices merge
    if "mouthClose" in merged:
        clamped_close = min(merged["mouthClose"], merged.get("jawOpen", 0.0))
        if clamped_close > 1e-6:
            merged["mouthClose"] = clamped_close
        else:
            del merged["mouthClose"]

    # Closed-blink orbicularis squint attenuation (matches control-reducer.js; zero effect when eyeBlink <= 0.60)
    for side in ("Left", "Right"):
        b = merged.get(f"eyeBlink{side}", 0.0)
        sq_key = f"eyeSquint{side}"
        if b > 0.60 and merged.get(sq_key, 0.0) > 0.0:
            att = 1.0 - 0.90 * _clamp((b - 0.60) / 0.40, 0.0, 1.0)
            merged[sq_key] *= att

    morph_weights = {k: _clamp(merged[k], 0.0, 1.0) for k in sorted(merged.keys()) if _clamp(merged[k], 0.0, 1.0) > 0.0}

    # 6. Deterministic 3-DOF neck/head/eye bone world-axis Euler deltas (YXZ)
    ny = _clamp(st["neckYaw"], -60.0, 60.0) * DEG2RAD
    np_rad = _clamp(st["neckPitch"], -30.0, 30.0) * DEG2RAD
    nt = _clamp(st["neckTilt"], -35.0, 35.0) * DEG2RAD

    bones = {
        "neck_01": {"eulerRad": [_nz(np_rad * 0.30), _nz(ny * 0.45), _nz(nt * 0.45)], "order": "YXZ"},
        "neck_02": {"eulerRad": [_nz(np_rad * 0.30), _nz(ny * 0.25), _nz(nt * 0.25)], "order": "YXZ"},
        "head": {"eulerRad": [_nz(np_rad * 0.40), _nz(ny * 0.30), _nz(nt * 0.30)], "order": "YXZ"},
        "eye_l": {"eulerRad": [_nz(-left_raw_v * DEG2RAD), _nz(eff_left_h * DEG2RAD), 0.0], "order": "YXZ"},
        "eye_r": {"eulerRad": [_nz(-right_raw_v * DEG2RAD), _nz(eff_right_h * DEG2RAD), 0.0], "order": "YXZ"},
    }

    w_lr = compute_bilateral_wrinkles_from_morphs(morph_weights)

    return {
        "policy": POLICY_NAME,
        "morphWeights": morph_weights,
        "bones": bones,
        "eyeAnglesDeg": {
            "leftH": _nz(eff_left_h),
            "leftV": _nz(left_raw_v),
            "rightH": _nz(eff_right_h),
            "rightV": _nz(right_raw_v),
        },
        "convergenceDeg": conv_deg,
        "wrinkleWeights": w_lr["mean"],
        "wrinkleWeightsLR": {"left": w_lr["left"], "right": w_lr["right"]},
        "pupilScale": _clamp(st["pupilScale"], 0.15, 0.85),
        "skinSubsurface": _clamp(st["skinSubsurface"], 0.0, 1.0),
    }


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply quaternions in [x, y, z, w] layout (Three.js / glTF convention)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-15:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def _euler_yxz_to_quat(ex: float, ey: float, ez: float) -> np.ndarray:
    """Three.js `Quaternion.setFromEuler(Euler(ex, ey, ez, 'YXZ'))` in [x, y, z, w]."""
    c1, s1 = math.cos(ex * 0.5), math.sin(ex * 0.5)
    c2, s2 = math.cos(ey * 0.5), math.sin(ey * 0.5)
    c3, s3 = math.cos(ez * 0.5), math.sin(ez * 0.5)
    return _quat_norm(np.array([
        s1 * c2 * c3 + c1 * s2 * s3,
        c1 * s2 * c3 - s1 * c2 * s3,
        c1 * c2 * s3 - s1 * s2 * c3,
        c1 * c2 * c3 + s1 * s2 * s3,
    ], dtype=np.float64))


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix (normalized columns) to [x, y, z, w]."""
    r = m[:3, :3].astype(np.float64).copy()
    for c in range(3):
        n = float(np.linalg.norm(r[:, c]))
        if n > 1e-12:
            r[:, c] /= n
    tr = float(r[0, 0] + r[1, 1] + r[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    return _quat_norm(np.array([x, y, z, w], dtype=np.float64))


_RIG_JOINT_SLOT_RE = re.compile(r"^(neck_01|neck_02|head|eye_l|eye_r)(?:\.\d+)?$")
_NECK_LINEAGE_SLOTS = ("neck_01", "neck_02", "head")
_FLANKED_NECK02_PARENT_SHARE = 0.45 / (0.45 + 0.30)  # 0.60 canonical lateral share


def _quat_pow(q: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc geodesic power q^t on SO(3) in [x, y, z, w] order."""
    qn = _quat_norm(q)
    if float(qn[3]) < 0.0:
        qn = -qn
    vn = float(np.linalg.norm(qn[:3]))
    if vn < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    new_half = math.atan2(vn, float(qn[3])) * float(t)
    scale = math.sin(new_half) / vn
    return np.array([qn[0] * scale, qn[1] * scale, qn[2] * scale, math.cos(new_half)], dtype=np.float64)


def _canonical_joint_slot(name: str) -> str | None:
    m = _RIG_JOINT_SLOT_RE.match(name.lower())
    return m.group(1) if m else None


def _root_node_index(idx: int, parents: Mapping[int, int]) -> int:
    cur = idx
    seen: set[int] = set()
    while cur in parents and cur not in seen:
        seen.add(cur)
        cur = parents[cur]
    return cur


def _resolve_head_neck_lineages(scene: Scene) -> list[dict[str, Any]]:
    """Resolve each independent driven-`head` ancestor lineage and descendant eyes across the scene.

    - Prefers skinned joints from `gltf.skins[*].joints` when skins exist, ignoring unskinned decorative nodes.
    - Resolves independent sibling skeletons (even under a shared root node) separately while uniting split skins
      that share a `head` joint (e.g. face skin + eye skin) via driven ancestor/descendant lineage walks.
    - Explicitly rejects ambiguous driven `head` conflicts (ancestor/descendant heads, shared neck ancestry, or
      multiple driven heads inside a single skin) and duplicate driven eyes under the same `head`.
    - Roots/skins missing a driven `head` (e.g. torso-only rigs) produce no lineage.
    """
    nodes = scene.gltf.get("nodes", [])
    skins = scene.gltf.get("skins", [])
    n_nodes = len(nodes)
    skin_joint_sets: list[set[int]] = [
        {int(j) for j in sk.get("joints", []) if 0 <= int(j) < n_nodes}
        for sk in skins
    ]
    driven_indices: set[int] = set().union(*skin_joint_sets) if skin_joint_sets else set()
    has_skins = bool(driven_indices)

    def _is_driven(i: int) -> bool:
        if has_skins:
            return i in driven_indices
        return _canonical_joint_slot(str(nodes[i].get("name") or "")) is not None

    all_heads: list[int] = [
        i
        for i, node in enumerate(nodes)
        if _is_driven(i) and _canonical_joint_slot(str(node.get("name") or "")) == "head"
    ]
    head_set = set(all_heads)

    head_info: dict[int, dict[str, Any]] = {}
    for h_idx in all_heads:
        found_n2: int | None = None
        found_n1: int | None = None
        ancestors: set[int] = set()
        hit_other_head = False
        cur = scene.parents.get(h_idx)
        seen: set[int] = {h_idx}
        while cur is not None and cur not in seen:
            seen.add(cur)
            ancestors.add(cur)
            if cur in head_set:
                hit_other_head = True
            if not hit_other_head and _is_driven(cur):
                slot = _canonical_joint_slot(str(nodes[cur].get("name") or ""))
                if slot == "neck_02" and found_n2 is None and found_n1 is None:
                    found_n2 = cur
                elif slot == "neck_01" and found_n1 is None:
                    found_n1 = cur
            cur = scene.parents.get(cur)
        head_info[h_idx] = {"n1": found_n1, "n2": found_n2, "ancestors": ancestors}

    for pos_a, h_a in enumerate(all_heads):
        necks_a = {x for x in (head_info[h_a]["n1"], head_info[h_a]["n2"]) if x is not None}
        for h_b in all_heads[pos_a + 1 :]:
            necks_b = {x for x in (head_info[h_b]["n1"], head_info[h_b]["n2"]) if x is not None}
            same_chain = (
                h_a in head_info[h_b]["ancestors"]
                or h_b in head_info[h_a]["ancestors"]
                or bool(necks_a & necks_b)
                or any(h_a in sk_set and h_b in sk_set for sk_set in skin_joint_sets)
            )
            if same_chain:
                raise ValueError(
                    f"Ambiguous driven head lineage: nodes {h_a} ({nodes[h_a].get('name')!r}) "
                    f"and {h_b} ({nodes[h_b].get('name')!r}) conflict on the same rig chain or skin"
                )

    lineages: list[dict[str, Any]] = []
    for h_idx in all_heads:
        info = head_info[h_idx]
        slots: dict[str, int] = {}
        if info["n1"] is not None:
            slots["neck_01"] = info["n1"]
        if info["n2"] is not None:
            slots["neck_02"] = info["n2"]
        slots["head"] = h_idx

        eyes: dict[str, int] = {}
        for i, node in enumerate(nodes):
            nm = str(node.get("name") or "")
            if not nm or not _is_driven(i):
                continue
            slot = _canonical_joint_slot(nm)
            if slot not in ("eye_l", "eye_r"):
                continue
            p = scene.parents.get(i)
            s_eye: set[int] = {i}
            nearest_head: int | None = None
            while p is not None and p not in s_eye:
                if p in head_set:
                    nearest_head = p
                    break
                s_eye.add(p)
                p = scene.parents.get(p)
            if nearest_head == h_idx:
                if slot in eyes:
                    raise ValueError(
                        f"Ambiguous driven {slot!r} descendants under head node {h_idx}: "
                        f"nodes {eyes[slot]} and {i}"
                    )
                eyes[slot] = i

        lineages.append({"root": _root_node_index(h_idx, scene.parents), "slots": slots, "eyes": eyes})
    return lineages


def _compose_lineage_neck_world_quats(
    bones_spec: Mapping[str, Any],
    active_slots: set[str],
) -> dict[str, np.ndarray]:
    """Compose canonical 3-bone neck/head world-axis deltas onto the active driven-`head` lineage.

    Preserves exact 3-bone reference world rotation `(q_3 * q_2 * q_1)` on all isolated and mixed 3-DOF poses:
    - Full 3-bone `{neck_01, neck_02, head}`: untouched `(q_1, q_2, q_3)`.
    - Interior-missing 2-bone `{neck_01, head}`: flanked geodesic split `Q_n1 = q_2^0.60 * q_1`, `Q_head = q_3 * q_2^0.40`.
    - Root-missing 2-bone `{neck_02, head}`: immediate-descendant compose `Q_n2 = q_2 * q_1`, `Q_head = q_3`.
    - 1-bone `{head}`: immediate-descendant compose `Q_head = q_3 * q_2 * q_1`.
    - Missing `head`: `{}` (zero motion).
    """
    if "head" not in active_slots:
        return {}
    ident = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

    def _slot_q(slot: str) -> np.ndarray:
        spec = bones_spec.get(slot)
        if not spec:
            return ident
        ex, ey, ez = spec["eulerRad"]
        return _euler_yxz_to_quat(float(ex), float(ey), float(ez))

    q1 = _slot_q("neck_01")
    q2 = _slot_q("neck_02")
    q3 = _slot_q("head")
    has1 = "neck_01" in active_slots
    has2 = "neck_02" in active_slots

    if has1 and has2:
        return {"neck_01": q1, "neck_02": q2, "head": q3}
    if has1 and not has2:
        t = _FLANKED_NECK02_PARENT_SHARE
        return {
            "neck_01": _quat_norm(_quat_mul(_quat_pow(q2, t), q1)),
            "head": _quat_norm(_quat_mul(q3, _quat_pow(q2, 1.0 - t))),
        }
    if has2 and not has1:
        return {
            "neck_02": _quat_norm(_quat_mul(q2, q1)),
            "head": q3,
        }
    return {"head": _quat_norm(_quat_mul(q3, _quat_mul(q2, q1)))}


def compute_glb_joint_rotations(
    scene: Scene,
    composed: Mapping[str, Any],
) -> tuple[dict[str | int, np.ndarray], dict[str, dict[str, list[float]]]]:
    """Apply world-axis YXZ Euler deltas in parent-before-child order along each driven-`head` lineage.

    Uses `str` keys whenever a target joint's glTF node name is unique across `scene.gltf["nodes"]`.
    When multiple nodes share a target joint's name (e.g. an unskinned duplicate prop), keys by `int`
    node index if `scene.node_overrides` is supported, and otherwise raises `ValueError` rather than
    silently posing the wrong node.
    """
    nodes = scene.gltf.get("nodes", [])
    by_name: dict[str, list[int]] = {}
    for i, node in enumerate(nodes):
        nm = str(node.get("name") or "")
        by_name.setdefault(nm, []).append(i)
    supports_index_keys = callable(getattr(scene, "node_overrides", None))

    joint_rot: dict[str | int, np.ndarray] = {}
    bone_telemetry: dict[str, dict[str, list[float]]] = {}
    bones_spec = composed.get("bones", {})
    lineages = _resolve_head_neck_lineages(scene)
    telemetry_indices: list[int] = []

    for lin in lineages:
        for idx in (*lin["slots"].values(), *lin["eyes"].values()):
            exact_name = str(nodes[idx].get("name") or "")
            hits = by_name.get(exact_name, [])
            if len(hits) > 1 and not supports_index_keys:
                raise ValueError(
                    f"Ambiguous glTF node name {exact_name!r} shared by nodes {hits}; "
                    "Scene.world_matrices lacks int-index node_overrides support"
                )

    def _rot_key(idx: int) -> str | int:
        exact_name = str(nodes[idx].get("name") or "")
        return int(idx) if len(by_name.get(exact_name, [])) > 1 else exact_name

    # Parent-before-child lineage order matches Studio `applyComposedControlState()`
    for lin in lineages:
        slots = lin["slots"]
        q_neck_map = _compose_lineage_neck_world_quats(bones_spec, set(slots.keys()))
        for slot in _NECK_LINEAGE_SLOTS:
            if slot not in slots:
                continue
            idx = slots[slot]
            telemetry_indices.append(idx)
            q_delta = q_neck_map.get(slot)
            if q_delta is None or float(np.linalg.norm(q_delta[:3])) < 1e-12:
                continue
            rest_q = _quat_norm(np.array(nodes[idx].get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64))
            w_cur = scene.world_matrices(joint_rot)
            if idx in scene.parents:
                q_parent = _mat_to_quat(w_cur[scene.parents[idx]])
            else:
                q_parent = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            q_local = _quat_norm(_quat_mul(_quat_mul(_quat_mul(_quat_conj(q_parent), q_delta), q_parent), rest_q))
            joint_rot[_rot_key(idx)] = q_local

        for eslot in ("eye_l", "eye_r"):
            if eslot not in lin["eyes"]:
                continue
            idx = lin["eyes"][eslot]
            telemetry_indices.append(idx)
            if eslot not in bones_spec:
                continue
            ex, ey, ez = bones_spec[eslot]["eulerRad"]
            if abs(ex) < 1e-12 and abs(ey) < 1e-12 and abs(ez) < 1e-12:
                continue
            rest_q = _quat_norm(np.array(nodes[idx].get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64))
            w_cur = scene.world_matrices(joint_rot)
            if idx in scene.parents:
                q_parent = _mat_to_quat(w_cur[scene.parents[idx]])
            else:
                q_parent = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            q_delta = _euler_yxz_to_quat(float(ex), float(ey), float(ez))
            q_local = _quat_norm(_quat_mul(_quat_mul(_quat_mul(_quat_conj(q_parent), q_delta), q_parent), rest_q))
            joint_rot[_rot_key(idx)] = q_local

    w_final = scene.world_matrices(joint_rot)
    for idx in telemetry_indices:
        exact_name = str(nodes[idx].get("name") or "")
        rest_q = _quat_norm(np.array(nodes[idx].get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64))
        q_loc = joint_rot.get(int(idx), joint_rot.get(exact_name, rest_q))
        q_w = _mat_to_quat(w_final[idx])
        t_key = exact_name if exact_name not in bone_telemetry else f"{exact_name}#{idx}"
        bone_telemetry[t_key] = {
            "localQuat": [float(x) for x in q_loc],
            "worldQuat": [float(x) for x in q_w],
        }
    return joint_rot, bone_telemetry


def evaluate_corrective_morphs(
    base_morph_weights: Mapping[str, float] | None,
    correctives_spec: Mapping[str, Any] | None,
) -> dict[str, float]:
    """Plan V4 A03.1 — Isolated experimental, additive, backward-compatible pose-space corrective evaluator.

    Zero effect when `extras.moppet_correctives` is absent; no public asset contract approval
    implied until independent QA and human review sign off. Exact Python counterpart to
    `control-reducer.js:evaluateCorrectiveMorphs`.
    Single-pass, non-recursive: drivers are read strictly from canonical `base_morph_weights`
    and never overwrite nonzero canonical keys in `base_morph_weights`.
    """
    if not isinstance(correctives_spec, Mapping):
        return {}
    base = base_morph_weights if isinstance(base_morph_weights, Mapping) else {}
    out: dict[str, float] = {}

    for corr_name in sorted(correctives_spec.keys()):
        if float(base.get(corr_name, 0.0) or 0.0) > 0.0:
            continue
        spec = correctives_spec[corr_name]
        if not isinstance(spec, Mapping):
            continue
        mode = str(spec.get("mode") or "product").lower()
        drivers = spec.get("drivers") if isinstance(spec.get("drivers"), Mapping) else {}
        driver_keys = list(drivers.keys())

        w = 0.0
        if mode == "product":
            if not driver_keys:
                continue
            prod = 1.0
            valid = True
            for dk in driver_keys:
                try:
                    def_w = float(drivers[dk])
                except (TypeError, ValueError):
                    valid = False
                    break
                if not math.isfinite(def_w) or def_w <= 1e-6:
                    valid = False
                    break
                cur_w = _clamp(base.get(dk, 0.0), 0.0, 1.0)
                prod *= _clamp(cur_w / def_w, 0.0, 1.0)
            w = _clamp(prod, 0.0, 1.0) if valid else 0.0
        elif mode == "inbetween":
            dk = driver_keys[0] if driver_keys else (spec.get("driver") if isinstance(spec.get("driver"), str) else None)
            raw_keys = spec.get("keys") if isinstance(spec.get("keys"), Sequence) else []
            if not dk or not raw_keys:
                continue
            pts: list[tuple[float, float]] = []
            for pt in raw_keys:
                if isinstance(pt, Sequence) and not isinstance(pt, (str, bytes)) and len(pt) >= 2:
                    try:
                        px, py = float(pt[0]), float(pt[1])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(px) and math.isfinite(py):
                        pts.append((px, py))
            if not pts:
                continue
            pts.sort(key=lambda item: item[0])
            x = _clamp(base.get(dk, 0.0), 0.0, 1.0)
            if x <= pts[0][0]:
                w = _clamp(pts[0][1], 0.0, 1.0)
            elif x >= pts[-1][0]:
                w = _clamp(pts[-1][1], 0.0, 1.0)
            else:
                for i in range(len(pts) - 1):
                    x0, y0 = pts[i]
                    x1, y1 = pts[i + 1]
                    if x0 <= x <= x1:
                        span = x1 - x0
                        t = (x - x0) / span if span > 1e-9 else 0.0
                        w = _clamp(y0 + t * (y1 - y0), 0.0, 1.0)
                        break

        if w > 1e-6:
            out[str(corr_name)] = w
    return out


def evaluate_exported_glb_controls(
    glb_path: str | Path,
    actions: Sequence[Mapping[str, Any]],
    *,
    scene: Scene | None = None,
    compute_posed_stats: bool = True,
) -> dict[str, Any]:
    """Validate exported GLB rig controls completely outside Studio UI."""
    sc = scene if scene is not None else load_scene(glb_path)
    state = reduce_control_sequence(actions)
    composed = compose_rig_state(state)
    joint_rot, bone_telemetry = compute_glb_joint_rotations(sc, composed)
    w_final = sc.world_matrices(joint_rot)

    morph_weights = composed["morphWeights"]
    mesh_influences: dict[str, dict[str, float]] = {}
    mesh_eff_weights: dict[int, dict[str, float]] = {}
    for p in sc.prims:
        if not p.targets:
            continue
        corr_spec = (p.extras or {}).get("moppet_correctives")
        corr_w = evaluate_corrective_morphs(morph_weights, corr_spec)
        eff_w = {**corr_w, **morph_weights} if corr_w else morph_weights
        mesh_eff_weights[id(p)] = eff_w
        mesh_influences[p.mesh_name] = {k: float(eff_w.get(k, 0.0)) for k in sorted(p.targets.keys())}

    posed_stats: dict[str, Any] = {}
    if compute_posed_stats:
        body = next((p for p in sc.prims if "body" in p.mesh_name.lower()), None)
        if body is not None:
            v_rest = sc.posed(body, {}, {}, zup=True)
            v_posed = sc.posed(body, mesh_eff_weights.get(id(body), morph_weights), joint_rot, _world=w_final, zup=True)
            head_mask = v_rest[:, 2] >= 1.44
            disp = np.linalg.norm(v_posed[head_mask] - v_rest[head_mask], axis=1) * 1000.0 if head_mask.any() else np.zeros(0)
            posed_stats["head_max_disp_mm"] = round(float(disp.max()), 6) if len(disp) else 0.0
            posed_stats["head_mean_disp_mm"] = round(float(disp.mean()), 6) if len(disp) else 0.0
            posed_stats["head_centroid_m"] = [round(float(x), 6) for x in v_posed[head_mask].mean(0)] if head_mask.any() else [0.0, 0.0, 0.0]

        for side, token in (("left", "iris_left"), ("right", "iris_right")):
            iris_p = next((p for p in sc.prims if token in p.mesh_name.lower()), None)
            if iris_p is not None:
                iv_rest = sc.posed(iris_p, {}, {}, zup=False)
                iv_posed = sc.posed(iris_p, mesh_eff_weights.get(id(iris_p), morph_weights), joint_rot, _world=w_final, zup=False)
                posed_stats[f"iris_{side}_disp_mm"] = round(float(np.linalg.norm(iv_posed - iv_rest, axis=1).max() * 1000.0), 6)

    return {
        "state": state,
        "composed": composed,
        "bones": bone_telemetry,
        "mesh_influences": mesh_influences,
        "posed_stats": posed_stats,
    }


def diff_evaluated_rig_states(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, float]:
    """Compare two `evaluate_exported_glb_controls` outputs across all morph channels, bone quaternions, and posed stats."""
    max_morph = 0.0
    all_meshes = set(a.get("mesh_influences", {}).keys()) | set(b.get("mesh_influences", {}).keys())
    for m in all_meshes:
        ia = a.get("mesh_influences", {}).get(m, {})
        ib = b.get("mesh_influences", {}).get(m, {})
        for k in set(ia.keys()) | set(ib.keys()):
            max_morph = max(max_morph, abs(float(ia.get(k, 0.0)) - float(ib.get(k, 0.0))))

    max_quat = 0.0
    for bn in set(a.get("bones", {}).keys()) & set(b.get("bones", {}).keys()):
        for space in ("localQuat", "worldQuat"):
            qa = np.asarray(a["bones"][bn][space], dtype=np.float64)
            qb = np.asarray(b["bones"][bn][space], dtype=np.float64)
            sign = -1.0 if float(np.dot(qa, qb)) < 0.0 else 1.0
            max_quat = max(max_quat, float(np.abs(qa - sign * qb).max()))

    max_disp_mm = 0.0
    sa = a.get("posed_stats", {})
    sb = b.get("posed_stats", {})
    for k in ("head_max_disp_mm", "head_mean_disp_mm", "iris_left_disp_mm", "iris_right_disp_mm"):
        if k in sa and k in sb:
            max_disp_mm = max(max_disp_mm, abs(float(sa[k]) - float(sb[k])))

    return {
        "max_abs_morph_delta": max_morph,
        "max_abs_quat_delta": max_quat,
        "max_abs_disp_mm_delta": max_disp_mm,
        "max_abs_combined_delta": max(max_morph, max_quat),
    }

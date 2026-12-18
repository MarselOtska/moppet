"""Apple LiveLink Face / MetaHuman Animator CSV loader & pure-Python BVH motion retargeter.

Clean-room Subsystem 9c implementation:
- `load_livelink_csv`: parses standard 52-channel LiveLink Face / MetaHuman Animator CSV
  facial animation captures into normalized `[0, 1]` camelCase ARKit-52 curves.
- `load_bvh_and_retarget`: parses arbitrary hierarchical BVH motion capture files (Mixamo,
  CMU, Rokoko, UE5/Mannequin) and retargets per-frame joint Euler & unit-quaternion
  rotations + root translation onto `moppet_game_53`.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ARKIT_52: tuple[str, ...] = (
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

_ARKIT_BY_NORM: dict[str, str] = {
    re.sub(r"[^a-z0-9]", "", name.lower()): name for name in ARKIT_52
}

MOPPET_GAME_53_BONES: tuple[str, ...] = (
    "root",
    "pelvis",
    "spine_01",
    "spine_02",
    "spine_03",
    "neck_01",
    "head",
    "clavicle_l",
    "upperarm_l",
    "lowerarm_l",
    "hand_l",
    "thumb_01_l",
    "thumb_02_l",
    "thumb_03_l",
    "index_01_l",
    "index_02_l",
    "index_03_l",
    "middle_01_l",
    "middle_02_l",
    "middle_03_l",
    "ring_01_l",
    "ring_02_l",
    "ring_03_l",
    "pinky_01_l",
    "pinky_02_l",
    "pinky_03_l",
    "clavicle_r",
    "upperarm_r",
    "lowerarm_r",
    "hand_r",
    "thumb_01_r",
    "thumb_02_r",
    "thumb_03_r",
    "index_01_r",
    "index_02_r",
    "index_03_r",
    "middle_01_r",
    "middle_02_r",
    "middle_03_r",
    "ring_01_r",
    "ring_02_r",
    "ring_03_r",
    "pinky_01_r",
    "pinky_02_r",
    "pinky_03_r",
    "thigh_l",
    "calf_l",
    "foot_l",
    "ball_l",
    "thigh_r",
    "calf_r",
    "foot_r",
    "ball_r",
)


def _norm_key(name: str) -> str:
    # Strip common rig namespaces like "mixamorig:", "Bip01_", "CC_Base_", "ValveBiped."
    s = re.sub(r"^[A-Za-z0-9_]+:", "", name.strip())
    s = re.sub(r"^(?:mixamorig\d*|bip01|cc_base|valvebiped|def|org)[_\-\.\s]*", "", s, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _build_game53_alias_table() -> dict[str, str]:
    """Comprehensive normalized alias map: Mixamo / CMU / Rokoko / UE5 / Mannequin -> moppet_game_53."""
    table: dict[str, str] = {}
    for b in MOPPET_GAME_53_BONES:
        table[_norm_key(b)] = b

    aliases: dict[str, str] = {
        # Root & Pelvis
        "root": "root",
        "hips": "pelvis",
        "hip": "pelvis",
        "pelvis": "pelvis",
        "waist": "pelvis",
        # Spine
        "spine": "spine_01",
        "spine01": "spine_01",
        "lowerback": "spine_01",
        "abdomen": "spine_01",
        "spine1": "spine_02",
        "spine02": "spine_02",
        "middleback": "spine_02",
        "chest": "spine_03",
        "spine2": "spine_03",
        "spine03": "spine_03",
        "upperback": "spine_03",
        "upperchest": "spine_03",
        # Neck & Head
        "neck": "neck_01",
        "neck1": "neck_01",
        "neck01": "neck_01",
        "lowerneck": "neck_01",
        "head": "head",
        # Left arm
        "leftshoulder": "clavicle_l",
        "lcollar": "clavicle_l",
        "leftclavicle": "clavicle_l",
        "claviclel": "clavicle_l",
        "leftarm": "upperarm_l",
        "leftupperarm": "upperarm_l",
        "lupperarm": "upperarm_l",
        "lshldr": "upperarm_l",
        "upperarml": "upperarm_l",
        "leftforearm": "lowerarm_l",
        "leftlowerarm": "lowerarm_l",
        "llowerarm": "lowerarm_l",
        "lforearm": "lowerarm_l",
        "lowerarml": "lowerarm_l",
        "lefthand": "hand_l",
        "lhand": "hand_l",
        "handl": "hand_l",
        # Right arm
        "rightshoulder": "clavicle_r",
        "rcollar": "clavicle_r",
        "rightclavicle": "clavicle_r",
        "clavicler": "clavicle_r",
        "rightarm": "upperarm_r",
        "rightupperarm": "upperarm_r",
        "rupperarm": "upperarm_r",
        "rshldr": "upperarm_r",
        "upperarmr": "upperarm_r",
        "rightforearm": "lowerarm_r",
        "rightlowerarm": "lowerarm_r",
        "rlowerarm": "lowerarm_r",
        "rforearm": "lowerarm_r",
        "lowerarmr": "lowerarm_r",
        "righthand": "hand_r",
        "rhand": "hand_r",
        "handr": "hand_r",
        # Left leg
        "leftupleg": "thigh_l",
        "leftthigh": "thigh_l",
        "lthigh": "thigh_l",
        "thighl": "thigh_l",
        "lefthip": "thigh_l",
        "leftleg": "calf_l",
        "leftshin": "calf_l",
        "leftcalf": "calf_l",
        "lshin": "calf_l",
        "calfl": "calf_l",
        "leftlowerleg": "calf_l",
        "leftfoot": "foot_l",
        "lfoot": "foot_l",
        "footl": "foot_l",
        "lefttoebase": "ball_l",
        "lefttoe": "ball_l",
        "leftball": "ball_l",
        "ltoe": "ball_l",
        "balll": "ball_l",
        # Right leg
        "rightupleg": "thigh_r",
        "rightthigh": "thigh_r",
        "rthigh": "thigh_r",
        "thighr": "thigh_r",
        "righthip": "thigh_r",
        "rightleg": "calf_r",
        "rightshin": "calf_r",
        "rightcalf": "calf_r",
        "rshin": "calf_r",
        "calfr": "calf_r",
        "rightlowerleg": "calf_r",
        "rightfoot": "foot_r",
        "rfoot": "foot_r",
        "footr": "foot_r",
        "righttoebase": "ball_r",
        "righttoe": "ball_r",
        "rightball": "ball_r",
        "rtoe": "ball_r",
        "ballr": "ball_r",
    }

    # Finger chains (Mixamo / Rokoko / UE5 / CMU)
    for side_full, side_short in (("left", "l"), ("right", "r")):
        for finger, src_aliases in (
            ("thumb", ("thumb",)),
            ("index", ("index",)),
            ("middle", ("middle",)),
            ("ring", ("ring",)),
            ("pinky", ("pinky", "little")),
        ):
            for seg in (1, 2, 3):
                target = f"{finger}_{seg:02d}_{side_short}"
                for sa in src_aliases:
                    aliases[f"{side_full}hand{sa}{seg}"] = target
                    aliases[f"{side_full}{sa}{seg}"] = target
                    aliases[f"{side_full}{sa}0{seg}"] = target
                    aliases[f"{side_short}{sa}{seg}"] = target
                    aliases[f"{sa}0{seg}{side_short}"] = target
                    aliases[f"{sa}{seg}{side_short}"] = target

    table.update(aliases)
    return table


_GAME53_ALIASES = _build_game53_alias_table()


def remap_bone_name(source_name: str, target_skeleton: str = "moppet_game_53") -> str | None:
    """Map an external skeleton bone name (Mixamo/CMU/Rokoko/UE5) to `target_skeleton`."""
    if target_skeleton != "moppet_game_53":
        return source_name
    key = _norm_key(source_name)
    return _GAME53_ALIASES.get(key)


@dataclass
class FacialAnimClip:
    """Normalized ARKit-52 facial animation clip loaded from LiveLink Face / MHA CSV."""

    fps: float
    n_frames: int
    timecodes: list[str]
    curves: dict[str, np.ndarray]  # arkit_name -> (T,) float32 in [0, 1]
    head_rotation_rad: np.ndarray | None = None  # optional (T, 3) [yaw, pitch, roll]
    source_path: str | None = None


@dataclass
class BodyAnimClip:
    """Retargeted skeletal animation clip with per-bone Euler & unit-quaternion curves."""

    target_skeleton: str
    fps: float
    n_frames: int
    bone_names: list[str]
    rotations_euler_deg: dict[str, np.ndarray]  # bone_name -> (T, 3) float32 [rx, ry, rz]
    rotations_quat_xyzw: dict[str, np.ndarray]  # bone_name -> (T, 4) float32 unit quaternions
    root_translation: np.ndarray  # (T, 3) float32 meters
    source_joint_mapping: dict[str, str] = field(default_factory=dict)
    unmapped_source_joints: list[str] = field(default_factory=list)
    source_path: str | None = None


def load_livelink_csv(
    csv_path: str | Path,
    *,
    fps: float = 60.0,
) -> FacialAnimClip:
    """Parse an Apple LiveLink Face or MetaHuman Animator 52-channel CSV file.

    Handles standard `Timecode`, `BlendShapeCount`, PascalCase (`EyeBlinkLeft`), camelCase
    (`eyeBlinkLeft`), and snake_case (`mouth_smile_left`) headers, clamping values to `[0, 1]`.
    """
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f"LiveLink CSV not found: {p}")

    timecodes: list[str] = []
    raw_cols: dict[str, list[float]] = {}
    head_cols: dict[str, list[float]] = {"HeadYaw": [], "HeadPitch": [], "HeadRoll": []}

    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty or malformed LiveLink CSV header: {p}")

        # Map CSV column headers -> canonical ARKit-52 names
        col_to_arkit: dict[str, str] = {}
        head_col_map: dict[str, str] = {}
        for col in reader.fieldnames:
            c_clean = col.strip()
            norm = re.sub(r"[^a-z0-9]", "", c_clean.lower())
            if norm in ("timecode", "blendshapecount", "frame", "timestamp"):
                continue
            if norm in _ARKIT_BY_NORM:
                arkit_name = _ARKIT_BY_NORM[norm]
                col_to_arkit[col] = arkit_name
                raw_cols.setdefault(arkit_name, [])
            elif norm == "headyaw":
                head_col_map[col] = "HeadYaw"
            elif norm == "headpitch":
                head_col_map[col] = "HeadPitch"
            elif norm == "headroll":
                head_col_map[col] = "HeadRoll"

        for row in reader:
            tc = str(row.get("Timecode") or row.get("timecode") or "").strip()
            timecodes.append(tc)
            for col, arkit_name in col_to_arkit.items():
                raw_s = (row.get(col) or "").strip()
                try:
                    val = float(raw_s) if raw_s else 0.0
                except ValueError:
                    val = 0.0
                if not math.isfinite(val):
                    val = 0.0
                raw_cols[arkit_name].append(min(max(val, 0.0), 1.0))

            for col, hkey in head_col_map.items():
                raw_s = (row.get(col) or "").strip()
                try:
                    val = float(raw_s) if raw_s else 0.0
                except ValueError:
                    val = 0.0
                head_cols[hkey].append(val if math.isfinite(val) else 0.0)

    n_frames = len(timecodes)
    curves: dict[str, np.ndarray] = {
        name: np.asarray(vals, dtype=np.float32) for name, vals in raw_cols.items()
    }
    head_rot: np.ndarray | None = None
    if head_cols["HeadYaw"] and len(head_cols["HeadYaw"]) == n_frames:
        head_rot = np.stack(
            [
                np.asarray(head_cols["HeadYaw"], dtype=np.float32),
                np.asarray(head_cols["HeadPitch"] or [0.0] * n_frames, dtype=np.float32),
                np.asarray(head_cols["HeadRoll"] or [0.0] * n_frames, dtype=np.float32),
            ],
            axis=-1,
        )

    return FacialAnimClip(
        fps=float(fps),
        n_frames=n_frames,
        timecodes=timecodes,
        curves=curves,
        head_rotation_rad=head_rot,
        source_path=str(p),
    )


# ---------------------------------------------------------------------------
# Pure-Python BVH parser & Euler->Quaternion conversion
# ---------------------------------------------------------------------------


@dataclass
class _BVHJointDef:
    name: str
    parent: str | None
    offset: tuple[float, float, float]
    channels: list[str]
    channel_start: int


def _axis_angle_quat_batch(axis_idx: int, angles_deg: np.ndarray) -> np.ndarray:
    """Batch axis-angle quaternions `(T, 4)` in `(x, y, z, w)` order."""
    half = np.deg2rad(angles_deg.astype(np.float64)) * 0.5
    s = np.sin(half)
    c = np.cos(half)
    q = np.zeros((len(angles_deg), 4), dtype=np.float64)
    q[:, axis_idx] = s
    q[:, 3] = c
    return q


def _quat_mul_batch(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for `(T, 4)` quaternions in `(x, y, z, w)` layout."""
    x1, y1, z1, w1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    x2, y2, z2, w2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def _channels_to_quat_and_euler(
    frame_data: np.ndarray,
    channels: list[str],
    ch_start: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose BVH rotation channels in their exact declared order into `(euler_xyz_deg, quat_xyzw)`."""
    n_t = len(frame_data)
    q_cur = np.zeros((n_t, 4), dtype=np.float64)
    q_cur[:, 3] = 1.0
    euler_xyz = np.zeros((n_t, 3), dtype=np.float64)

    axis_map = {
        "xrotation": 0,
        "yrotation": 1,
        "zrotation": 2,
    }
    for local_i, ch in enumerate(channels):
        ax = axis_map.get(ch.lower())
        if ax is None:
            continue
        ang = frame_data[:, ch_start + local_i]
        euler_xyz[:, ax] = ang
        q_step = _axis_angle_quat_batch(ax, ang)
        q_cur = _quat_mul_batch(q_cur, q_step)

    norms = np.linalg.norm(q_cur, axis=1, keepdims=True)
    q_cur /= np.maximum(norms, 1e-12)
    return euler_xyz.astype(np.float32), q_cur.astype(np.float32)


def _parse_bvh_text(text: str) -> tuple[list[_BVHJointDef], np.ndarray, float]:
    """Parse BVH `HIERARCHY` and `MOTION` sections cleanly in pure Python."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    idx = 0
    n_lines = len(lines)

    joints: list[_BVHJointDef] = []
    stack: list[str | None] = []
    in_end_site = False
    total_channels = 0

    while idx < n_lines:
        ln = lines[idx]
        upper = ln.upper()
        if upper == "MOTION":
            idx += 1
            break
        if upper.startswith("ROOT ") or upper.startswith("JOINT "):
            parts = ln.split(None, 1)
            jname = parts[1].strip() if len(parts) > 1 else f"joint_{len(joints)}"
            parent = next((s for s in reversed(stack) if s is not None), None)
            joints.append(
                _BVHJointDef(
                    name=jname,
                    parent=parent,
                    offset=(0.0, 0.0, 0.0),
                    channels=[],
                    channel_start=total_channels,
                )
            )
            stack.append(jname)
            in_end_site = False
        elif upper.startswith("END SITE"):
            stack.append(None)
            in_end_site = True
        elif ln == "}":
            if stack:
                popped = stack.pop()
                if popped is None:
                    in_end_site = False
        elif upper.startswith("OFFSET ") and not in_end_site and joints:
            nums = [float(x) for x in ln.split()[1:4]]
            if len(nums) == 3:
                joints[-1].offset = (nums[0], nums[1], nums[2])
        elif upper.startswith("CHANNELS ") and not in_end_site and joints:
            parts = ln.split()
            n_ch = int(parts[1])
            ch_names = parts[2 : 2 + n_ch]
            joints[-1].channels = ch_names
            joints[-1].channel_start = total_channels
            total_channels += n_ch
        idx += 1

    # Parse MOTION header
    expected_frames = 0
    frame_time = 1.0 / 30.0
    motion_rows: list[list[float]] = []

    while idx < n_lines:
        ln = lines[idx]
        low = ln.lower()
        if low.startswith("frames:"):
            expected_frames = int(ln.split(":", 1)[1].strip())
        elif low.startswith("frame time:"):
            frame_time = float(ln.split(":", 1)[1].strip())
        else:
            toks = ln.split()
            if len(toks) >= total_channels and total_channels > 0:
                motion_rows.append([float(x) for x in toks[:total_channels]])
        idx += 1

    if motion_rows:
        frames_arr = np.asarray(motion_rows, dtype=np.float64)
    elif expected_frames > 0 and total_channels > 0:
        frames_arr = np.zeros((expected_frames, total_channels), dtype=np.float64)
    else:
        frames_arr = np.zeros((0, total_channels), dtype=np.float64)

    fps = 1.0 / max(frame_time, 1e-6)
    return joints, frames_arr, float(fps)


def load_bvh_and_retarget(
    bvh_path: str | Path,
    target_skeleton: str = "moppet_game_53",
    *,
    position_scale: float = 0.01,
) -> BodyAnimClip:
    """Parse a BVH mocap file and retarget joint rotations + root translation onto `target_skeleton`.

    Supports Mixamo, CMU, Rokoko, and UE5/Mannequin joint naming conventions into `moppet_game_53`.
    Default `position_scale=0.01` converts standard BVH centimeters into meters.
    """
    p = Path(bvh_path)
    if not p.is_file():
        raise FileNotFoundError(f"BVH file not found: {p}")

    joints, frames_arr, fps = _parse_bvh_text(p.read_text(encoding="utf-8", errors="ignore"))
    n_frames = int(len(frames_arr))

    rot_euler: dict[str, np.ndarray] = {}
    rot_quat: dict[str, np.ndarray] = {}
    mapping: dict[str, str] = {}
    unmapped: list[str] = []
    root_trans = np.zeros((n_frames, 3), dtype=np.float32)

    pos_map = {"xposition": 0, "yposition": 1, "zposition": 2}
    root_found = False

    for jdef in joints:
        # Extract root translation from first joint carrying position channels
        if not root_found and n_frames > 0:
            has_pos = any(ch.lower() in pos_map for ch in jdef.channels)
            if has_pos:
                for local_i, ch in enumerate(jdef.channels):
                    ax = pos_map.get(ch.lower())
                    if ax is not None:
                        root_trans[:, ax] = (
                            frames_arr[:, jdef.channel_start + local_i] * float(position_scale)
                        ).astype(np.float32)
                root_found = True

        target_bone = remap_bone_name(jdef.name, target_skeleton=target_skeleton)
        if target_bone is None:
            unmapped.append(jdef.name)
            continue

        mapping[jdef.name] = target_bone
        if n_frames > 0:
            eul, quat = _channels_to_quat_and_euler(frames_arr, jdef.channels, jdef.channel_start)
        else:
            eul = np.zeros((0, 3), dtype=np.float32)
            quat = np.zeros((0, 4), dtype=np.float32)
        rot_euler[target_bone] = eul
        rot_quat[target_bone] = quat

    return BodyAnimClip(
        target_skeleton=target_skeleton,
        fps=fps,
        n_frames=n_frames,
        bone_names=list(rot_quat.keys()),
        rotations_euler_deg=rot_euler,
        rotations_quat_xyzw=rot_quat,
        root_translation=root_trans,
        source_joint_mapping=mapping,
        unmapped_source_joints=unmapped,
        source_path=str(p),
    )


# Automatic Eye-Look-to-Brow sympathetic coupling rules (looking up gently raises brows; looking down softens them)
EYE_LOOK_BROW_SYNC_RULES: dict[str, tuple[tuple[str, float], ...]] = {
    "eyeLookUpLeft": (("browInnerUp", 0.28), ("browOuterUpLeft", 0.24)),
    "eyeLookUpRight": (("browInnerUp", 0.28), ("browOuterUpRight", 0.24)),
    "eyeLookDownLeft": (("browDownLeft", 0.16),),
    "eyeLookDownRight": (("browDownRight", 0.16),),
}

# 4-track facial animation timeline separation (Muscle, EyeBlink, EyeLook, Head)
FACIAL_TIMELINE_TRACKS_4: dict[str, tuple[str, ...]] = {
    "muscle": tuple(
        n for n in ARKIT_52
        if not n.startswith("eyeBlink") and not n.startswith("eyeLook")
    ),
    "eye_blink": ("eyeBlinkLeft", "eyeBlinkRight"),
    "eye": (
        "eyeLookDownLeft", "eyeLookInLeft", "eyeLookOutLeft", "eyeLookUpLeft",
        "eyeLookDownRight", "eyeLookInRight", "eyeLookOutRight", "eyeLookUpRight",
    ),
    "head": ("headYaw", "headPitch", "headRoll"),
}

# Key combination corrective blendshape rules (`combo_name -> (driver_a, driver_b)`)
CORRECTIVE_COMBO_RULES: dict[str, tuple[str, str]] = {
    "C_BlinkL_CheekSquintL": ("eyeBlinkLeft", "cheekSquintLeft"),
    "C_BlinkR_CheekSquintR": ("eyeBlinkRight", "cheekSquintRight"),
    "C_BlinkL_LookDownL": ("eyeBlinkLeft", "eyeLookDownLeft"),
    "C_BlinkR_LookDownR": ("eyeBlinkRight", "eyeLookDownRight"),
    "C_JawOpen_SmileL": ("jawOpen", "mouthSmileLeft"),
    "C_JawOpen_SmileR": ("jawOpen", "mouthSmileRight"),
    "C_JawOpen_Pucker": ("jawOpen", "mouthPucker"),
    "C_JawOpen_Funnel": ("jawOpen", "mouthFunnel"),
    "C_BrowDownL_EyeSquintL": ("browDownLeft", "eyeSquintLeft"),
    "C_BrowDownR_EyeSquintR": ("browDownRight", "eyeSquintRight"),
}

# 5-track automated rig & lookdev QA calibration suite specification
CALIBRATION_5TRACK_QA_SPEC: dict[str, list[str]] = {
    "01_pose": ["a_pose", "t_pose", "stand_neutral", "open_a_ue5"],
    "02_body_rig": ["arm_sweep", "hand_curl_spread", "torso_twist", "full_body_squat"],
    "03_facial_rig": ["brows_and_eyes", "cheeks_and_nose", "jaw_and_lips", "corrective_combos"],
    "04_wrinkle_check": ["brow_furrow_set1", "forehead_raise_set2", "smile_nasolabial_set3"],
    "05_soft_physics": ["catwalk_stride", "spin_turn", "wind_gust"],
}


def apply_eye_look_brow_sync(arkit_weights: dict[str, float]) -> dict[str, float]:
    """Return a copy of `arkit_weights` with sympathetic Eye-Look-to-Brow coupling applied."""
    out = {k: float(np.clip(v, 0.0, 1.0)) for k, v in arkit_weights.items()}
    for eye_key, targets in EYE_LOOK_BROW_SYNC_RULES.items():
        val = out.get(eye_key, 0.0)
        if val <= 0.0:
            continue
        for brow_key, gain in targets:
            out[brow_key] = float(np.clip(max(out.get(brow_key, 0.0), val * gain), 0.0, 1.0))
    return out


def evaluate_corrective_combos(arkit_weights: dict[str, float]) -> dict[str, float]:
    """Evaluate multiplicative combination corrective blendshape weights (`a * b`) from ARKit-52."""
    out: dict[str, float] = {}
    for combo_name, (a, b) in CORRECTIVE_COMBO_RULES.items():
        wa = float(np.clip(arkit_weights.get(a, 0.0), 0.0, 1.0))
        wb = float(np.clip(arkit_weights.get(b, 0.0), 0.0, 1.0))
        out[combo_name] = float(wa * wb)
    return out

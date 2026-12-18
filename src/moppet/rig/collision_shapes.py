"""22-Bone Physics Collision Proxies, Soft-Body Cloth/Hair Presets, and Calibration/Checking Poses.

Clean-room equivalent of a production 22-bone character collision capsule profile, soft-physics
simulation presets, and standardized rest/bake/QA pose specifications. Fits tight anatomical
capsules directly from deformed skeleton joints + skin vertices for wardrobe layer collision
push-out and engine sidecar export (`character.moppet.json`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


# Canonical 22-bone character physics collision profile:
# 6 axial torso/head bones + 16 symmetric bilateral limb bones = 22 total.
COLLISION_BONES_22: tuple[str, ...] = (
    "hip",
    "waist",
    "spine_mid",
    "chest",
    "neck",
    "head",
    "clavicle_l",
    "clavicle_r",
    "upperarm_l",
    "upperarm_r",
    "forearm_l",
    "forearm_r",
    "hand_l",
    "hand_r",
    "thigh_l",
    "thigh_r",
    "calf_l",
    "calf_r",
    "foot_l",
    "foot_r",
    "toe_l",
    "toe_r",
)

# Common skeleton naming aliases (moppet_game_53, MPFB2, Mixamo, UE Mannequin)
_BONE_ALIASES: dict[str, tuple[str, ...]] = {
    "hip": ("hip", "hips", "pelvis", "root_pelvis"),
    "waist": ("waist", "spine_01", "spine1", "spine"),
    "spine_mid": ("spine_mid", "spine_02", "spine2", "ribs"),
    "chest": ("chest", "spine_03", "spine3", "upper_chest"),
    "neck": ("neck", "neck_01", "neck1"),
    "head": ("head", "head_01"),
    "clavicle_l": ("clavicle_l", "shoulder_l", "leftshoulder", "clavicle.l"),
    "clavicle_r": ("clavicle_r", "shoulder_r", "rightshoulder", "clavicle.r"),
    "upperarm_l": ("upperarm_l", "upper_arm_l", "leftarm", "upperarm.l"),
    "upperarm_r": ("upperarm_r", "upper_arm_r", "rightarm", "upperarm.r"),
    "forearm_l": ("forearm_l", "lowerarm_l", "lower_arm_l", "leftforearm", "forearm.l"),
    "forearm_r": ("forearm_r", "lowerarm_r", "lower_arm_r", "rightforearm", "forearm.r"),
    "hand_l": ("hand_l", "lefthand", "hand.l"),
    "hand_r": ("hand_r", "righthand", "hand.r"),
    "thigh_l": ("thigh_l", "upperleg_l", "leftupleg", "thigh.l"),
    "thigh_r": ("thigh_r", "upperleg_r", "rightupleg", "thigh.r"),
    "calf_l": ("calf_l", "shin_l", "lowerleg_l", "leftleg", "calf.l"),
    "calf_r": ("calf_r", "shin_r", "lowerleg_r", "rightleg", "calf.r"),
    "foot_l": ("foot_l", "leftfoot", "foot.l"),
    "foot_r": ("foot_r", "rightfoot", "foot.r"),
    "toe_l": ("toe_l", "ball_l", "toebase_l", "lefttoebase", "toe.l"),
    "toe_r": ("toe_r", "ball_r", "toebase_r", "righttoebase", "toe.r"),
}

# Anatomical max search/clamp radius (as fraction of character height) & default proportion fallback
# Format: bone -> (head_frac_xyz, tail_frac_xyz, default_radius_frac, max_radius_frac)
# where x is signed fraction of height from center, y is forward (-Y front), z is fraction of height [0..1]
_ANATOMICAL_FALLBACKS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float, float]] = {
    "hip": ((0.0, 0.0, 0.50), (0.0, 0.0, 0.57), 0.088, 0.145),
    "waist": ((0.0, 0.0, 0.57), (0.0, 0.0, 0.65), 0.078, 0.135),
    "spine_mid": ((0.0, 0.0, 0.65), (0.0, 0.0, 0.73), 0.085, 0.145),
    "chest": ((0.0, 0.0, 0.73), (0.0, 0.0, 0.81), 0.090, 0.155),
    "neck": ((0.0, 0.0, 0.82), (0.0, 0.0, 0.88), 0.036, 0.060),
    "head": ((0.0, 0.0, 0.88), (0.0, 0.0, 0.985), 0.058, 0.095),
    "clavicle_l": ((0.03, 0.0, 0.80), (0.11, 0.0, 0.80), 0.035, 0.065),
    "clavicle_r": ((-0.03, 0.0, 0.80), (-0.11, 0.0, 0.80), 0.035, 0.065),
    "upperarm_l": ((0.11, 0.0, 0.79), (0.17, 0.0, 0.64), 0.032, 0.060),
    "upperarm_r": ((-0.11, 0.0, 0.79), (-0.17, 0.0, 0.64), 0.032, 0.060),
    "forearm_l": ((0.17, 0.0, 0.64), (0.21, 0.0, 0.50), 0.025, 0.048),
    "forearm_r": ((-0.17, 0.0, 0.64), (-0.21, 0.0, 0.50), 0.025, 0.048),
    "hand_l": ((0.21, 0.0, 0.50), (0.23, 0.0, 0.43), 0.022, 0.042),
    "hand_r": ((-0.21, 0.0, 0.50), (-0.23, 0.0, 0.43), 0.022, 0.042),
    "thigh_l": ((0.055, 0.0, 0.50), (0.06, 0.0, 0.27), 0.048, 0.088),
    "thigh_r": ((-0.055, 0.0, 0.50), (-0.06, 0.0, 0.27), 0.048, 0.088),
    "calf_l": ((0.06, 0.0, 0.27), (0.06, 0.0, 0.06), 0.034, 0.062),
    "calf_r": ((-0.06, 0.0, 0.27), (-0.06, 0.0, 0.06), 0.034, 0.062),
    "foot_l": ((0.06, 0.01, 0.05), (0.06, -0.05, 0.025), 0.026, 0.050),
    "foot_r": ((-0.06, 0.01, 0.05), (-0.06, -0.05, 0.025), 0.026, 0.050),
    "toe_l": ((0.06, -0.05, 0.025), (0.06, -0.09, 0.015), 0.018, 0.038),
    "toe_r": ((-0.06, -0.05, 0.025), (-0.06, -0.09, 0.015), 0.018, 0.038),
}


@dataclass
class CapsuleCollider:
    """Single bone-attached anatomical physics capsule collider."""

    bone_name: str
    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    radius_m: float
    margin_m: float = 0.0

    def __post_init__(self) -> None:
        a = np.asarray(self.p0, dtype=np.float64).ravel()
        b = np.asarray(self.p1, dtype=np.float64).ravel()
        if a.size != 3 or b.size != 3:
            raise ValueError(f"Capsule '{self.bone_name}' endpoints must be 3-vectors")
        self.p0 = (float(a[0]), float(a[1]), float(a[2]))
        self.p1 = (float(b[0]), float(b[1]), float(b[2]))
        self.radius_m = float(self.radius_m)
        self.margin_m = float(self.margin_m)
        if not np.isfinite(self.radius_m) or self.radius_m <= 0.0:
            raise ValueError(f"Capsule '{self.bone_name}' radius_m must be > 0, got {self.radius_m}")

    @property
    def length_m(self) -> float:
        a = np.asarray(self.p0, dtype=np.float64)
        b = np.asarray(self.p1, dtype=np.float64)
        return float(np.linalg.norm(b - a))

    def to_dict(self) -> dict[str, Any]:
        return {
            "bone_name": self.bone_name,
            "p0": list(self.p0),
            "p1": list(self.p1),
            "radius_m": round(self.radius_m, 6),
            "length_m": round(self.length_m, 6),
            "margin_m": round(self.margin_m, 6),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CapsuleCollider:
        return cls(
            bone_name=str(data["bone_name"]),
            p0=tuple(float(x) for x in data["p0"]),  # type: ignore[arg-type]
            p1=tuple(float(x) for x in data["p1"]),  # type: ignore[arg-type]
            radius_m=float(data["radius_m"]),
            margin_m=float(data.get("margin_m", 0.0)),
        )


def _lookup_joint(
    joint_map: Mapping[str, Sequence[float] | np.ndarray],
    canonical_name: str,
) -> np.ndarray | None:
    if canonical_name in joint_map:
        return np.asarray(joint_map[canonical_name], dtype=np.float64).ravel()[:3]
    lower_index = {k.lower(): k for k in joint_map}
    for alias in _BONE_ALIASES.get(canonical_name, (canonical_name,)):
        if alias in lower_index:
            return np.asarray(joint_map[lower_index[alias]], dtype=np.float64).ravel()[:3]
    return None


def fit_collision_capsules_from_mesh(
    verts: np.ndarray,
    joint_heads: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    joint_tails: Mapping[str, Sequence[float] | np.ndarray] | None = None,
    *,
    radius_percentile: float = 65.0,
    shrink_factor: float = 0.92,
    min_radius_m: float = 0.010,
) -> list[CapsuleCollider]:
    """Fit all 22 anatomical physics collision capsules from deformed skeleton + mesh vertices.

    Any canonical bone absent from `joint_heads`/`joint_tails` falls back cleanly to an
    anatomical segment scaled to the mesh's bounding box so all 22 bones are always populated.
    """
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    if len(v) == 0:
        raise ValueError("verts must be non-empty")

    jh = joint_heads or {}
    jt = joint_tails or {}

    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    height = max(float(bmax[2] - bmin[2]), 0.25)
    cx = float(0.5 * (bmin[0] + bmax[0]))
    cy = float(0.5 * (bmin[1] + bmax[1]))
    z0 = float(bmin[2])

    capsules: list[CapsuleCollider] = []
    for bone in COLLISION_BONES_22:
        fb_h, fb_t, def_r_frac, max_r_frac = _ANATOMICAL_FALLBACKS[bone]
        head = _lookup_joint(jh, bone)
        tail = _lookup_joint(jt, bone)

        if head is None:
            head = np.array([cx + fb_h[0] * height, cy + fb_h[1] * height, z0 + fb_h[2] * height], dtype=np.float64)
        if tail is None:
            tail = np.array([cx + fb_t[0] * height, cy + fb_t[1] * height, z0 + fb_t[2] * height], dtype=np.float64)

        seg = tail - head
        seg_len = float(np.linalg.norm(seg))
        if seg_len < 0.01:
            # Guarantee non-degenerate positive capsule length along anatomical direction
            fb_dir = np.asarray(fb_t, dtype=np.float64) - np.asarray(fb_h, dtype=np.float64)
            dn = float(np.linalg.norm(fb_dir))
            fb_dir = fb_dir / dn if dn > 1e-8 else np.array([0.0, 0.0, 1.0])
            tail = head + fb_dir * max(0.025 * height, 0.015)
            seg = tail - head
            seg_len = float(np.linalg.norm(seg))

        # Trim 8% at each joint pivot so consecutive bone capsules articulate smoothly
        p0 = head + 0.08 * seg
        p1 = tail - 0.08 * seg
        ab = p1 - p0
        ab_len2 = float(np.dot(ab, ab))
        max_r = max_r_frac * height
        def_r = max(def_r_frac * height * shrink_factor, min_radius_m)

        # Project nearby mesh vertices onto capsule axis [p0, p1]
        t = np.clip(np.sum((v - p0[None, :]) * ab[None, :], axis=1) / max(ab_len2, 1e-12), 0.0, 1.0)
        closest = p0[None, :] + t[:, None] * ab[None, :]
        radial = np.linalg.norm(v - closest, axis=1)
        band = (t >= 0.02) & (t <= 0.98) & (radial <= max_r * 1.15)

        if int(np.sum(band)) >= 4:
            est_r = float(np.percentile(radial[band], radius_percentile)) * shrink_factor
            radius = float(np.clip(est_r, min_radius_m, max_r))
        else:
            radius = float(np.clip(def_r, min_radius_m, max_r))

        capsules.append(
            CapsuleCollider(
                bone_name=bone,
                p0=(float(p0[0]), float(p0[1]), float(p0[2])),
                p1=(float(p1[0]), float(p1[1]), float(p1[2])),
                radius_m=radius,
            )
        )

    return capsules


def capsules_to_arrays(
    capsules: Sequence[CapsuleCollider],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a sequence of `CapsuleCollider` into contiguous `(cap_a, cap_b, cap_r)` float32 arrays."""
    if not capsules:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    cap_a = np.ascontiguousarray([c.p0 for c in capsules], dtype=np.float32)
    cap_b = np.ascontiguousarray([c.p1 for c in capsules], dtype=np.float32)
    cap_r = np.ascontiguousarray([c.radius_m + c.margin_m for c in capsules], dtype=np.float32)
    return cap_a, cap_b, cap_r


# ---------------------------------------------------------------------------
# Soft-Body Cloth & Hair Physics Presets
# ---------------------------------------------------------------------------

PHYSICS_SOFT_PRESETS: dict[str, dict[str, Any]] = {
    "general": {
        "description": "Balanced woven cotton/wool suit or everyday garment simulation.",
        "mass_kg_m2": 0.28,
        "stretch_stiffness": 0.85,
        "bend_stiffness": 0.45,
        "shear_stiffness": 0.65,
        "damping": 0.18,
        "air_drag": 0.08,
        "friction": 0.42,
        "self_collision": True,
        "tether_limit": 1.05,
    },
    "cloth_leather": {
        "description": "Structured heavyweight leather, denim, or tailored blazer lapel.",
        "mass_kg_m2": 0.72,
        "stretch_stiffness": 0.96,
        "bend_stiffness": 0.82,
        "shear_stiffness": 0.88,
        "damping": 0.30,
        "air_drag": 0.04,
        "friction": 0.55,
        "self_collision": True,
        "tether_limit": 1.02,
    },
    "cloth_silk": {
        "description": "Lightweight fluid silk, chiffon, or draped evening dress.",
        "mass_kg_m2": 0.09,
        "stretch_stiffness": 0.78,
        "bend_stiffness": 0.14,
        "shear_stiffness": 0.35,
        "damping": 0.10,
        "air_drag": 0.16,
        "friction": 0.22,
        "self_collision": True,
        "tether_limit": 1.08,
    },
    "hair_ribbon": {
        "description": "Layered hair cards / strand clumps with spring-back root stiffness.",
        "mass_kg_m2": 0.14,
        "stretch_stiffness": 0.94,
        "bend_stiffness": 0.38,
        "shear_stiffness": 0.40,
        "damping": 0.24,
        "air_drag": 0.14,
        "friction": 0.30,
        "self_collision": False,
        "tether_limit": 1.03,
    },
}


# ---------------------------------------------------------------------------
# Calibration & Checking Poses (JSON-Serializable Bone Rotation Specs, Degrees XYZ)
# ---------------------------------------------------------------------------

CALIBRATION_POSES: dict[str, dict[str, Any]] = {
    "a_pose": {
        "description": "Canonical 45-degree A-pose for rigging, skinning, and wardrobe authoring.",
        "purpose": "rig_bind",
        "bone_rotations_deg": {
            "upperarm_l": [0.0, 42.0, 0.0],
            "upperarm_r": [0.0, -42.0, 0.0],
            "forearm_l": [0.0, 0.0, -6.0],
            "forearm_r": [0.0, 0.0, 6.0],
            "thigh_l": [0.0, 4.0, 0.0],
            "thigh_r": [0.0, -4.0, 0.0],
        },
        "morph_weights": {},
    },
    "open_a_ue": {
        "description": "Unreal Engine 5 / Quinn-compatible open A-pose with slight elbow & leg stance.",
        "purpose": "ue5_retarget",
        "bone_rotations_deg": {
            "clavicle_l": [0.0, 4.0, 0.0],
            "clavicle_r": [0.0, -4.0, 0.0],
            "upperarm_l": [0.0, 38.0, -4.0],
            "upperarm_r": [0.0, -38.0, 4.0],
            "forearm_l": [0.0, 0.0, -14.0],
            "forearm_r": [0.0, 0.0, 14.0],
            "thigh_l": [0.0, 5.0, 0.0],
            "thigh_r": [0.0, -5.0, 0.0],
        },
        "morph_weights": {},
    },
    "t_pose": {
        "description": "Horizontal T-pose for Unity Humanoid avatar & MotionBuilder retargeting.",
        "purpose": "unity_humanoid",
        "bone_rotations_deg": {
            "upperarm_l": [0.0, 0.0, 0.0],
            "upperarm_r": [0.0, 0.0, 0.0],
            "forearm_l": [0.0, 0.0, 0.0],
            "forearm_r": [0.0, 0.0, 0.0],
            "thigh_l": [0.0, 0.0, 0.0],
            "thigh_r": [0.0, 0.0, 0.0],
        },
        "morph_weights": {},
    },
    "stand_neutral": {
        "description": "Natural relaxed arms-down studio turnaround stance.",
        "purpose": "turntable_eval",
        "bone_rotations_deg": {
            "upperarm_l": [0.0, 68.0, 0.0],
            "upperarm_r": [0.0, -68.0, 0.0],
            "forearm_l": [0.0, 0.0, -12.0],
            "forearm_r": [0.0, 0.0, 12.0],
            "thigh_l": [0.0, 2.5, 0.0],
            "thigh_r": [0.0, -2.5, 0.0],
        },
        "morph_weights": {},
    },
    "bake_pose_mouth_open": {
        "description": "Mouth-open, eyes-closed, fingers-splayed pose for clean AO/curvature baking.",
        "purpose": "texture_baking",
        "bone_rotations_deg": {
            "jaw": [22.0, 0.0, 0.0],
            "upperarm_l": [0.0, 32.0, 0.0],
            "upperarm_r": [0.0, -32.0, 0.0],
            "thigh_l": [0.0, 8.0, 0.0],
            "thigh_r": [0.0, -8.0, 0.0],
        },
        "morph_weights": {
            "jawOpen": 0.65,
            "eyeBlinkLeft": 1.0,
            "eyeBlinkRight": 1.0,
        },
    },
}


CHECKING_POSES: dict[str, dict[str, Any]] = {
    "boxer": {
        "description": "High guard shoulder/clavicle compression check for armpit and blazer seams.",
        "qa_focus": ["clavicle", "deltoid", "armpit_cloth", "elbow_crease"],
        "bone_rotations_deg": {
            "spine_mid": [8.0, 0.0, 12.0],
            "clavicle_l": [0.0, -10.0, 14.0],
            "clavicle_r": [0.0, 10.0, -14.0],
            "upperarm_l": [-55.0, 28.0, 42.0],
            "upperarm_r": [-62.0, -24.0, -35.0],
            "forearm_l": [0.0, 0.0, -112.0],
            "forearm_r": [0.0, 0.0, 108.0],
        },
    },
    "run": {
        "description": "Dynamic mid-stride contralateral limb swing check for hip/trouser/jacket clearance.",
        "qa_focus": ["hip_flexion", "trouser_crotch", "knee_bend", "shoulder_swing"],
        "bone_rotations_deg": {
            "waist": [12.0, 0.0, -10.0],
            "chest": [6.0, 0.0, 14.0],
            "upperarm_l": [-38.0, 52.0, 12.0],
            "upperarm_r": [34.0, -56.0, -8.0],
            "forearm_l": [0.0, 0.0, -85.0],
            "forearm_r": [0.0, 0.0, 78.0],
            "thigh_l": [-54.0, 2.0, 0.0],
            "calf_l": [68.0, 0.0, 0.0],
            "thigh_r": [28.0, -2.0, 0.0],
            "calf_r": [36.0, 0.0, 0.0],
        },
    },
    "hands_fist": {
        "description": "Closed-fist finger curl & wrist twist ROM verification.",
        "qa_focus": ["wrist_twist", "knuckle_volume", "cuff_clearance"],
        "bone_rotations_deg": {
            "upperarm_l": [-25.0, 48.0, 15.0],
            "upperarm_r": [-25.0, -48.0, -15.0],
            "forearm_l": [0.0, -35.0, -72.0],
            "forearm_r": [0.0, 35.0, 72.0],
            "hand_l": [12.0, 0.0, 0.0],
            "hand_r": [12.0, 0.0, 0.0],
        },
    },
    "squat": {
        "description": "Deep hip/knee/ankle flexion check for glute & trouser stretch.",
        "qa_focus": ["glute_volume", "knee_collapse", "ankle_boot_seam"],
        "bone_rotations_deg": {
            "hip": [16.0, 0.0, 0.0],
            "waist": [14.0, 0.0, 0.0],
            "thigh_l": [-96.0, 10.0, 0.0],
            "thigh_r": [-96.0, -10.0, 0.0],
            "calf_l": [112.0, 0.0, 0.0],
            "calf_r": [112.0, 0.0, 0.0],
            "foot_l": [-26.0, 0.0, 0.0],
            "foot_r": [-26.0, 0.0, 0.0],
        },
    },
    "reach_overhead": {
        "description": "Extreme overhead arm elevation check for sleeve-to-torso poke-through.",
        "qa_focus": ["clavicle_elevation", "ribcage_cloth", "sleeve_hem"],
        "bone_rotations_deg": {
            "clavicle_l": [0.0, -22.0, 0.0],
            "clavicle_r": [0.0, 22.0, 0.0],
            "upperarm_l": [-12.0, -68.0, 0.0],
            "upperarm_r": [-12.0, 68.0, 0.0],
            "forearm_l": [0.0, 0.0, -12.0],
            "forearm_r": [0.0, 0.0, 12.0],
        },
    },
}

# Bake-pose neutral toggles (mouth open / eyes closed for clean AO & curvature baking)
BAKE_POSE_PRESETS: dict[str, dict[str, float]] = {
    "neutral_bake_open_mouth": {"jawOpen": 0.45, "eyeBlinkLeft": 0.0, "eyeBlinkRight": 0.0},
    "neutral_bake_closed_eyes": {"jawOpen": 0.0, "eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
    "neutral_bake_full": {"jawOpen": 0.45, "eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
}

# Spring-bone secondary physics chains (ponytails, braids, earrings, lapel tails)
SPRING_BONE_PRESETS: dict[str, dict[str, Any]] = {
    "hair_ponytail": {"mode": "rotate", "stiffness": 0.42, "damping": 0.25, "gravity": 1.0, "limit_deg": 48.0},
    "earring_drop": {"mode": "rotate", "stiffness": 0.18, "damping": 0.14, "gravity": 1.0, "limit_deg": 65.0},
    "soft_tissue": {"mode": "translate", "stiffness": 0.68, "damping": 0.45, "gravity": 0.4, "limit_m": 0.015},
}

# 4-way hand finger-puppet presets (Relaxed, Fist/Down, Spread/Up, Point)
HAND_FINGER_PUPPET_PRESETS: dict[str, dict[str, float]] = {
    "relaxed": {"curl": 0.22, "spread": 0.10, "thumb_oppose": 0.25},
    "fist_down": {"curl": 0.95, "spread": 0.0, "thumb_oppose": 0.85},
    "open_spread_up": {"curl": 0.0, "spread": 0.85, "thumb_oppose": 0.10},
    "point_left": {"curl": 0.85, "index_curl": 0.05, "spread": 0.08, "thumb_oppose": 0.55},
}

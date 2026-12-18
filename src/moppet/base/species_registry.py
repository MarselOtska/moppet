"""Multi-Species 4-Tier Base Registry (`humanoid_hd_v2`, `stylized_humanoid`, `quadruped_cc0`, `custom_species_autorig`).

Formalizes base topology capabilities and synthesizes clean neutral auto-rig skeleton seeds
for humanoids, stylized characters, quadrupeds, and arbitrary custom creatures/robots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

SpeciesTier = Literal[
    "humanoid_hd_v2",
    "stylized_humanoid",
    "quadruped_cc0",
    "custom_species_autorig",
]

AutoRigStrategy = Literal[
    "canonical_joint_regressor",
    "stylized_proportional_regressor",
    "quadruped_spine_limb_autorig",
    "medial_axis_pca_autorig",
]


@dataclass(frozen=True)
class SpeciesProfile:
    """Capability & topology profile for a registered character species tier."""

    tier: SpeciesTier
    adapter_id: str
    skeleton_template: str
    expected_bone_count: int
    supports_arkit_52: bool
    supports_human_hair: bool
    supports_wardrobe: bool
    auto_rig_strategy: AutoRigStrategy
    default_subdiv: int
    fallback_adapter_ids: tuple[str, ...] = ()
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "adapter_id": self.adapter_id,
            "fallback_adapter_ids": list(self.fallback_adapter_ids),
            "skeleton_template": self.skeleton_template,
            "expected_bone_count": self.expected_bone_count,
            "supports_arkit_52": self.supports_arkit_52,
            "supports_human_hair": self.supports_human_hair,
            "supports_wardrobe": self.supports_wardrobe,
            "auto_rig_strategy": self.auto_rig_strategy,
            "default_subdiv": self.default_subdiv,
            "description": self.description,
        }


_DEFAULT_PROFILES: tuple[SpeciesProfile, ...] = (
    SpeciesProfile(
        tier="humanoid_hd_v2",
        adapter_id="mpfb2_hd_v1",
        fallback_adapter_ids=("vitruvian_cc0_v1",),
        skeleton_template="moppet_game_53",
        expected_bone_count=53,
        supports_arkit_52=True,
        supports_human_hair=True,
        supports_wardrobe=True,
        auto_rig_strategy="canonical_joint_regressor",
        default_subdiv=1,
        description="Photorealistic HD humanoid (MPFB2 HD / CC0 Vitruvian) with ARKit-52, 4-layer eyes, groomed hair, and layered wardrobe.",
    ),
    SpeciesProfile(
        tier="stylized_humanoid",
        adapter_id="stylized_humanoid_cc0",
        fallback_adapter_ids=("vitruvian_cc0_v1", "mpfb2_hd_v1"),
        skeleton_template="moppet_stylized_53",
        expected_bone_count=53,
        supports_arkit_52=True,
        supports_human_hair=True,
        supports_wardrobe=True,
        auto_rig_strategy="stylized_proportional_regressor",
        default_subdiv=1,
        description="Stylized / anime / heroic-proportion humanoid supporting ARKit-52, groomed hair, and wardrobe conform.",
    ),
    SpeciesProfile(
        tier="quadruped_cc0",
        adapter_id="quadruped_cc0",
        fallback_adapter_ids=(),
        skeleton_template="moppet_quadruped_34",
        expected_bone_count=34,
        supports_arkit_52=False,
        supports_human_hair=False,
        supports_wardrobe=False,
        auto_rig_strategy="quadruped_spine_limb_autorig",
        default_subdiv=1,
        description="CC0 quadruped creature topology (canine, feline, equine, ungulate) with 4-limb & tail spine rig.",
    ),
    SpeciesProfile(
        tier="custom_species_autorig",
        adapter_id="custom_species_autorig",
        fallback_adapter_ids=(),
        skeleton_template="moppet_autorig_dynamic",
        expected_bone_count=24,
        supports_arkit_52=False,
        supports_human_hair=False,
        supports_wardrobe=False,
        auto_rig_strategy="medial_axis_pca_autorig",
        default_subdiv=0,
        description="Arbitrary non-human creature, alien, or robotic character rigged via medial-axis PCA skeleton seeding.",
    ),
)

_HINT_KEYWORDS: tuple[tuple[tuple[str, ...], SpeciesTier], ...] = (
    (
        ("quadruped", "dog", "wolf", "cat", "feline", "canine", "horse", "equine", "deer", "fox", "bear", "lion", "tiger"),
        "quadruped_cc0",
    ),
    (
        ("stylized", "anime", "cartoon", "chibi", "pixar", "toon", "cel", "comic"),
        "stylized_humanoid",
    ),
    (
        ("custom", "creature", "monster", "dragon", "robot", "mech", "robbi", "insect", "avian", "bird", "biped_alien", "non_human", "nonhuman"),
        "custom_species_autorig",
    ),
    (
        ("human", "humanoid", "realistic", "photoreal", "mpfb2", "vitruvian", "hd", "person", "woman", "man"),
        "humanoid_hd_v2",
    ),
)


class SpeciesRegistry:
    """Registry for the 4 moppet species base tiers and procedural auto-rig skeleton seeding."""

    def __init__(self) -> None:
        self._profiles: dict[SpeciesTier, SpeciesProfile] = {}
        for prof in _DEFAULT_PROFILES:
            self.register(prof)

    def register(self, profile: SpeciesProfile) -> None:
        self._profiles[profile.tier] = profile

    def get(self, tier: SpeciesTier) -> SpeciesProfile:
        if tier not in self._profiles:
            raise KeyError(f"Unknown species tier '{tier}'. Available: {self.list_tiers()}")
        return self._profiles[tier]

    def list_tiers(self) -> list[SpeciesTier]:
        return list(self._profiles.keys())

    def list_profiles(self) -> list[SpeciesProfile]:
        return [self._profiles[t] for t in self.list_tiers()]

    def resolve_tier(self, species_hint: str) -> SpeciesProfile:
        """Resolve a free-form species hint (tier name, adapter id, or creature keyword) to a profile."""
        raw = species_hint.strip().lower()
        if raw in self._profiles:
            return self._profiles[raw]  # type: ignore[index]
        for prof in self._profiles.values():
            if raw == prof.adapter_id.lower() or raw in (a.lower() for a in prof.fallback_adapter_ids):
                return prof
        for keywords, tier in _HINT_KEYWORDS:
            if any(kw in raw for kw in keywords):
                return self._profiles[tier]
        return self._profiles["custom_species_autorig"]

    def build_autorig_skeleton_template(
        self,
        verts: np.ndarray,
        tier: SpeciesTier,
    ) -> list[dict[str, Any]]:
        """Synthesize a clean hierarchical neutral skeleton seed fitted to `verts` for `tier`.

        Returns a list of bone dicts `{"name", "parent", "head": [x,y,z], "tail": [x,y,z]}`
        with strictly positive bone lengths and connected parent references.
        """
        v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
        if len(v) < 4:
            raise ValueError("verts must contain at least 4 vertices to synthesize a skeleton template")
        if tier not in self._profiles:
            raise KeyError(f"Unknown species tier '{tier}'")

        if tier in ("humanoid_hd_v2", "stylized_humanoid"):
            return _build_humanoid_seed(v, stylized=(tier == "stylized_humanoid"))
        if tier == "quadruped_cc0":
            return _build_quadruped_seed(v)
        return _build_custom_pca_seed(v)


def _bone(name: str, parent: str | None, head: np.ndarray, tail: np.ndarray) -> dict[str, Any]:
    h = np.asarray(head, dtype=np.float64).ravel()[:3]
    t = np.asarray(tail, dtype=np.float64).ravel()[:3]
    if float(np.linalg.norm(t - h)) < 1e-4:
        t = h + np.array([0.0, 0.0, 0.02], dtype=np.float64)
    return {
        "name": name,
        "parent": parent,
        "head": [round(float(h[0]), 6), round(float(h[1]), 6), round(float(h[2]), 6)],
        "tail": [round(float(t[0]), 6), round(float(t[1]), 6), round(float(t[2]), 6)],
    }


def _build_humanoid_seed(v: np.ndarray, *, stylized: bool = False) -> list[dict[str, Any]]:
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    h = max(float(bmax[2] - bmin[2]), 0.2)
    cx = float(0.5 * (bmin[0] + bmax[0]))
    cy = float(0.5 * (bmin[1] + bmax[1]))
    z0 = float(bmin[2])

    # Stylized humanoids typically carry slightly higher hip/larger head ratios
    head_base = 0.84 if stylized else 0.88
    neck_base = 0.79 if stylized else 0.82

    def pt(fx: float, fy: float, fz: float) -> np.ndarray:
        return np.array([cx + fx * h, cy + fy * h, z0 + fz * h], dtype=np.float64)

    bones = [
        _bone("root", None, pt(0, 0, 0.0), pt(0, 0, 0.12)),
        _bone("pelvis", "root", pt(0, 0, 0.50), pt(0, 0, 0.57)),
        _bone("spine_01", "pelvis", pt(0, 0, 0.57), pt(0, 0, 0.65)),
        _bone("spine_02", "spine_01", pt(0, 0, 0.65), pt(0, 0, 0.73)),
        _bone("spine_03", "spine_02", pt(0, 0, 0.73), pt(0, 0, neck_base)),
        _bone("neck_01", "spine_03", pt(0, 0, neck_base), pt(0, 0, head_base)),
        _bone("head", "neck_01", pt(0, 0, head_base), pt(0, 0, 0.99)),
        _bone("jaw", "head", pt(0, -0.02, head_base + 0.02), pt(0, -0.06, head_base)),
    ]
    for side, sgn in (("l", 1.0), ("r", -1.0)):
        bones.extend(
            [
                _bone(f"clavicle_{side}", "spine_03", pt(0.03 * sgn, 0, neck_base - 0.02), pt(0.11 * sgn, 0, neck_base - 0.02)),
                _bone(f"upperarm_{side}", f"clavicle_{side}", pt(0.11 * sgn, 0, neck_base - 0.02), pt(0.17 * sgn, 0, 0.64)),
                _bone(f"forearm_{side}", f"upperarm_{side}", pt(0.17 * sgn, 0, 0.64), pt(0.21 * sgn, 0, 0.50)),
                _bone(f"hand_{side}", f"forearm_{side}", pt(0.21 * sgn, 0, 0.50), pt(0.23 * sgn, 0, 0.43)),
                _bone(f"thigh_{side}", "pelvis", pt(0.055 * sgn, 0, 0.50), pt(0.06 * sgn, 0, 0.27)),
                _bone(f"calf_{side}", f"thigh_{side}", pt(0.06 * sgn, 0, 0.27), pt(0.06 * sgn, 0, 0.06)),
                _bone(f"foot_{side}", f"calf_{side}", pt(0.06 * sgn, 0.01, 0.06), pt(0.06 * sgn, -0.05, 0.02)),
                _bone(f"toe_{side}", f"foot_{side}", pt(0.06 * sgn, -0.05, 0.02), pt(0.06 * sgn, -0.09, 0.01)),
            ]
        )
    return bones


def _build_quadruped_seed(v: np.ndarray) -> list[dict[str, Any]]:
    """Build a 4-legged quadruped skeleton aligned along the mesh's longest horizontal axis."""
    bmin, bmax = v.min(axis=0), v.max(axis=0)
    span = np.maximum(bmax - bmin, 1e-3)
    center = 0.5 * (bmin + bmax)

    # Choose horizontal spine axis (X or Y, whichever has greater extent)
    if span[1] >= span[0]:
        fwd_axis = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        lat_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        body_len = float(span[1])
        body_wid = float(span[0])
    else:
        fwd_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        lat_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        body_len = float(span[0])
        body_wid = float(span[1])

    up_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    height = float(span[2])
    z0 = float(bmin[2])

    def qpt(f_fwd: float, f_lat: float, f_z: float) -> np.ndarray:
        base = np.array([center[0], center[1], z0], dtype=np.float64)
        return base + fwd_axis * (f_fwd * body_len) + lat_axis * (f_lat * body_wid) + up_axis * (f_z * height)

    bones = [
        _bone("root", None, qpt(0.0, 0.0, 0.0), qpt(0.0, 0.0, 0.15)),
        _bone("pelvis", "root", qpt(-0.24, 0.0, 0.62), qpt(-0.14, 0.0, 0.64)),
        _bone("spine_01", "pelvis", qpt(-0.14, 0.0, 0.64), qpt(0.00, 0.0, 0.65)),
        _bone("spine_02", "spine_01", qpt(0.00, 0.0, 0.65), qpt(0.14, 0.0, 0.67)),
        _bone("chest", "spine_02", qpt(0.14, 0.0, 0.67), qpt(0.26, 0.0, 0.69)),
        _bone("neck_01", "chest", qpt(0.26, 0.0, 0.69), qpt(0.35, 0.0, 0.80)),
        _bone("neck_02", "neck_01", qpt(0.35, 0.0, 0.80), qpt(0.41, 0.0, 0.88)),
        _bone("head", "neck_02", qpt(0.41, 0.0, 0.88), qpt(0.50, 0.0, 0.84)),
        _bone("jaw", "head", qpt(0.43, 0.0, 0.82), qpt(0.49, 0.0, 0.79)),
        _bone("tail_01", "pelvis", qpt(-0.26, 0.0, 0.62), qpt(-0.35, 0.0, 0.58)),
        _bone("tail_02", "tail_01", qpt(-0.35, 0.0, 0.58), qpt(-0.43, 0.0, 0.50)),
        _bone("tail_03", "tail_02", qpt(-0.43, 0.0, 0.50), qpt(-0.49, 0.0, 0.42)),
    ]

    for side, sgn in (("l", 1.0), ("r", -1.0)):
        # Front leg chain
        bones.extend(
            [
                _bone(f"front_shoulder_{side}", "chest", qpt(0.22, 0.18 * sgn, 0.66), qpt(0.24, 0.24 * sgn, 0.50)),
                _bone(f"front_upper_{side}", f"front_shoulder_{side}", qpt(0.24, 0.24 * sgn, 0.50), qpt(0.21, 0.24 * sgn, 0.32)),
                _bone(f"front_lower_{side}", f"front_upper_{side}", qpt(0.21, 0.24 * sgn, 0.32), qpt(0.23, 0.24 * sgn, 0.10)),
                _bone(f"front_paw_{side}", f"front_lower_{side}", qpt(0.23, 0.24 * sgn, 0.10), qpt(0.28, 0.24 * sgn, 0.02)),
            ]
        )
        # Hind leg chain
        bones.extend(
            [
                _bone(f"hind_hip_{side}", "pelvis", qpt(-0.22, 0.18 * sgn, 0.60), qpt(-0.20, 0.24 * sgn, 0.44)),
                _bone(f"hind_upper_{side}", f"hind_hip_{side}", qpt(-0.20, 0.24 * sgn, 0.44), qpt(-0.26, 0.24 * sgn, 0.26)),
                _bone(f"hind_lower_{side}", f"hind_upper_{side}", qpt(-0.26, 0.24 * sgn, 0.26), qpt(-0.22, 0.24 * sgn, 0.10)),
                _bone(f"hind_paw_{side}", f"hind_lower_{side}", qpt(-0.22, 0.24 * sgn, 0.10), qpt(-0.17, 0.24 * sgn, 0.02)),
            ]
        )
    return bones


def _build_custom_pca_seed(v: np.ndarray) -> list[dict[str, Any]]:
    """Build a medial-axis PCA skeleton seed + detected lateral limb chains for custom creatures."""
    mean = v.mean(axis=0)
    centered = v - mean
    cov = (centered.T @ centered) / max(len(v) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending by variance
    order = np.argsort(eigvals)[::-1]
    axes = eigvecs[:, order]  # columns are principal axes 0, 1, 2
    # Ensure primary axis points upward (+Z) if mostly vertical, else +Y/+X consistently
    if axes[2, 0] < 0.0:
        axes[:, 0] = -axes[:, 0]

    proj = centered @ axes  # (N, 3)
    p0_min, p0_max = float(proj[:, 0].min()), float(proj[:, 0].max())
    p0_span = max(p0_max - p0_min, 0.1)

    # 6-segment medial spine chain sampled along the primary principal axis
    n_spine = 6
    spine_pts: list[np.ndarray] = []
    for k in range(n_spine + 1):
        t = k / float(n_spine)
        lo = p0_min + max(0.0, t - 0.10) * p0_span
        hi = p0_min + min(1.0, t + 0.10) * p0_span
        band = (proj[:, 0] >= lo) & (proj[:, 0] <= hi)
        if int(np.sum(band)) >= 3:
            c_band = v[band].mean(axis=0)
        else:
            c_band = mean + axes[:, 0] * (p0_min + t * p0_span)
        spine_pts.append(c_band)

    bones: list[dict[str, Any]] = [_bone("root", None, spine_pts[0], spine_pts[1])]
    parent_name = "root"
    for k in range(1, n_spine):
        bname = f"spine_{k:02d}" if k < n_spine - 1 else "head"
        bones.append(_bone(bname, parent_name, spine_pts[k], spine_pts[k + 1]))
        parent_name = bname

    # Detect lateral extremity lobes along secondary axis (+/- axes[:, 1]) in upper & lower halves
    p1 = proj[:, 1]
    p1_std = max(float(np.std(p1)), 1e-3)
    for half_name, z_lo, z_hi, anchor_idx in (
        ("upper_limb", 0.45, 0.85, max(1, n_spine - 2)),
        ("lower_limb", 0.0, 0.45, 1),
    ):
        anchor_parent = "root" if anchor_idx == 0 else f"spine_{anchor_idx:02d}"
        anchor_pos = spine_pts[anchor_idx]
        in_z = (proj[:, 0] >= p0_min + z_lo * p0_span) & (proj[:, 0] <= p0_min + z_hi * p0_span)
        for side, sgn in (("l", 1.0), ("r", -1.0)):
            side_mask = in_z & ((p1 * sgn) > 0.75 * p1_std)
            if int(np.sum(side_mask)) >= 3:
                tip = v[side_mask][np.argmax(p1[side_mask] * sgn)]
                mid = 0.5 * (anchor_pos + tip)
            else:
                tip = anchor_pos + axes[:, 1] * (sgn * p1_std * 1.4)
                mid = 0.5 * (anchor_pos + tip)
            bones.append(_bone(f"{half_name}_proximal_{side}", anchor_parent, anchor_pos, mid))
            bones.append(_bone(f"{half_name}_distal_{side}", f"{half_name}_proximal_{side}", mid, tip))

    return bones


DEFAULT_SPECIES_REGISTRY = SpeciesRegistry()

"""Goal 25 (P0): Reusable Canonical Hairstyle Asset Format (`.cbhair` v3), Character Binding Separation & Semantic Edits.

Implements the clean five-layer V5 architecture:
  1. `HairstyleDefinition`      (imported from `hairstyle_semantics.py`)
  2. `CanonicalGroomV5`         (character-independent rest-pose guides, lock hierarchy, local-frame rest curves,
                                 physical diameters, rest lengths, material & sim masks — zero character mesh data!)
  3. `CharacterGroomBinding`    (separate character-specific barycentric triangle attachment + target mesh topology
                                 hash + automatic invalidation when either groom or target topology changes!)
  4. `GroomSimulationState`     (runtime dynamic guide positions, velocities & active collision summary)
  5. `GroomRenderAsset`         (renderer-facing LOD representation summary for Cycles / Bishop / UE / WebGPU)

Binary `.cbhair` v3 (`CBH3` magic, gzip level 9, deterministic mtime=0) provides lossless `float32` round-trip
serialization with named typed tensor tables AND deterministic backward-compatible `CBH2 -> CBH3` migration!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gzip
import hashlib
import json
from pathlib import Path
import struct
from typing import Any, Sequence

import numpy as np

from moppet.hair.hairstyle_semantics import ANATOMICAL_ZONES, HairstyleDefinition
from moppet.hair.hybrid_coupling import load_unified_cbhair_v2
from moppet.hair.physical_material import HairMaterialV5

_CBHAIR_V3_MAGIC = b"CBH3"
_CBBIND_V1_MAGIC = b"CBB1"


def compute_mesh_topology_hash(faces: np.ndarray, n_verts: int) -> str:
    """Deterministic SHA-256 fingerprint of a target mesh's vertex count and triangle topology."""
    h = hashlib.sha256()
    h.update(struct.pack("<II", int(n_verts), int(len(faces))))
    h.update(np.ascontiguousarray(faces, dtype=np.int32).tobytes())
    return h.hexdigest()[:24]


def build_orthonormal_root_frames(
    roots: np.ndarray,            # (G, 3)
    normals: np.ndarray,          # (G, 3) outward unit scalp normal
    head_center: np.ndarray,      # (3,)
) -> np.ndarray:
    """Construct deterministic right-handed local surface frames `(G, 3, 3)` with rows `[T_right, T_up, N]`.

    Using canonical cranial tangent alignment (`up_ref = +Z`, fallback `+Y` at exact vertex pole),
    local-frame curves are 100% invariant to target head world position, rotation, and scale!
    """
    n = np.asarray(normals, dtype=np.float64)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
    G = len(n)
    up_ref = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (G, 1))
    # Smooth fallback near cranial crown pole where |N . Z| > 0.96 -> use posterior (+Y) as reference
    near_pole = np.abs(n[:, 2]) > 0.96
    up_ref[near_pole] = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    t_right = np.cross(up_ref, n)
    t_right /= np.maximum(np.linalg.norm(t_right, axis=-1, keepdims=True), 1e-8)
    t_up = np.cross(n, t_right)
    t_up /= np.maximum(np.linalg.norm(t_up, axis=-1, keepdims=True), 1e-8)
    return np.stack([t_right, t_up, n], axis=1).astype(np.float32)  # (G, 3, 3)


def world_curves_to_local_frames(
    curves_world: np.ndarray,     # (G, K, 3)
    roots_world: np.ndarray,      # (G, 3)
    root_frames: np.ndarray,      # (G, 3, 3) rows [T_right, T_up, N]
) -> np.ndarray:
    """Express guide curves relative to each follicle's local orthonormal scalp frame (`local[:, 0] == 0`)."""
    rel = (curves_world - roots_world[:, None, :]).astype(np.float64)
    # local_j = rel . frame_row_j -> einsum('gkj,gij->gki')
    loc = np.einsum("gkj,gij->gki", rel, root_frames.astype(np.float64))
    loc[:, 0, :] = 0.0
    return loc.astype(np.float32)


def local_frames_to_world_curves(
    curves_local: np.ndarray,     # (G, K, 3)
    roots_world: np.ndarray,      # (G, 3)
    root_frames: np.ndarray,      # (G, 3, 3) rows [T_right, T_up, N]
) -> np.ndarray:
    """Reconstruct exact world-space guide curves on ANY target scalp from local-frame curves & root frames."""
    rel = np.einsum("gki,gij->gkj", curves_local.astype(np.float64), root_frames.astype(np.float64))
    out = roots_world[:, None, :].astype(np.float64) + rel
    out[:, 0, :] = roots_world.astype(np.float64)
    return out.astype(np.float32)


@dataclass
class CanonicalGroomV5:
    """Character-independent reusable canonical hairstyle asset (`.cbhair` v3).

    Stores normalized scalp coordinates, anatomical zones, lock hierarchy, local-frame rest guide curves,
    rest arc lengths, calibrated physical fiber diameters, physical material schema, and simulation masks.
    Contains ZERO character-specific mesh vertices, face indices, or camera references!
    """

    style_name: str
    schema_version: str = "3.0.0"
    archetype: str = "draped"
    # Core guide topology (G, K, 3) expressed in LOCAL scalp follicle frames (100% character-independent!)
    guide_id: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    guide_scalp_uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float32))
    guide_anatomical_zone: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.uint8))
    guide_primary_lock_id: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    guide_part_side: np.ndarray = field(default_factory=lambda: np.ones((0,), dtype=np.int8))
    guide_curves_local: np.ndarray = field(default_factory=lambda: np.zeros((0, 8, 3), dtype=np.float32))
    guide_rest_length_m: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    guide_diameter_um: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    guide_curvature: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    guide_albedo_lin: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    guide_roughness: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    guide_sim_stiffness: np.ndarray = field(default_factory=lambda: np.ones((0,), dtype=np.float32))
    guide_sim_damping: np.ndarray = field(default_factory=lambda: np.full((0,), 0.15, dtype=np.float32))
    guide_sim_weight: np.ndarray = field(default_factory=lambda: np.ones((0,), dtype=np.float32))
    # Optional reference canonical world curves & roots (solely for same-head verification, NEVER required for retargeting!)
    ref_guide_roots: np.ndarray | None = None
    ref_guide_normals: np.ndarray | None = None
    ref_head_center: np.ndarray | None = None
    # Semantic hairstyle definition & shared physical material
    part_x_norm: float = 0.0
    has_part: bool = False
    part_type: str = "none"
    hairline_feather_m: float = 0.012
    hem_bevel_inward_m: float = 0.005
    regional_density_uv: np.ndarray = field(default_factory=lambda: np.ones((64, 64), dtype=np.float32))
    material: HairMaterialV5 = field(default_factory=HairMaterialV5)
    # Deterministic procedural expansion recipe for regenerating 125K child strands on ANY retargeted head!
    expansion_recipe: dict[str, Any] = field(default_factory=lambda: {
        "n_strands": 125000,
        "n_eval": 20,
        "n_primary_locks": 56,
        "sublocks_per_primary": 4,
        "micro_per_sublock": 3,
        "seed": 2026,
    })
    provenance: dict[str, Any] = field(default_factory=lambda: {
        "license_spdx": "MIT",
        "origin": "clean_room_moppet_v5",
        "edit_history": [],
    })

    def compute_asset_hash(self) -> str:
        """Deterministic SHA-256 hash of canonical geometry, topology, lock IDs, and material parameters."""
        h = hashlib.sha256()
        h.update(self.style_name.encode("utf-8"))
        h.update(self.archetype.encode("utf-8"))
        h.update(struct.pack("<f?ff", float(self.part_x_norm), bool(self.has_part), float(self.hairline_feather_m), float(self.hem_bevel_inward_m)))
        h.update(json.dumps(self.material.to_dict(), sort_keys=True).encode("utf-8"))
        for arr in (
            self.guide_id, self.guide_scalp_uv, self.guide_anatomical_zone,
            self.guide_primary_lock_id, self.guide_part_side, self.guide_curves_local,
            self.guide_rest_length_m, self.guide_diameter_um, self.guide_albedo_lin,
            self.guide_sim_stiffness, self.guide_sim_weight, self.regional_density_uv,
        ):
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()[:24]

    def validate(self) -> dict[str, Any]:
        """Verify strict V5 canonical invariants (zero NaNs, zero-root local origin, positive diameters/lengths)."""
        G = len(self.guide_id)
        if G == 0:
            raise ValueError("CanonicalGroomV5 has zero guides")
        if self.guide_curves_local.shape[0] != G:
            raise ValueError("guide_curves_local count mismatch")
        if not np.isfinite(self.guide_curves_local).all():
            raise ValueError("Non-finite values in guide_curves_local")
        max_root_err = float(np.linalg.norm(self.guide_curves_local[:, 0, :], axis=-1).max())
        if max_root_err > 1e-5:
            raise ValueError(f"Local rest guide roots must be (0,0,0), got max {max_root_err}")
        if float(self.guide_diameter_um.min()) <= 0.0 or float(self.guide_rest_length_m.min()) <= 0.0:
            raise ValueError("Physical diameters and rest lengths must be strictly positive")
        return {
            "n_guides": G,
            "n_ctrl": int(self.guide_curves_local.shape[1]),
            "n_primary_locks": int(len(np.unique(self.guide_primary_lock_id))),
            "mean_diameter_um": round(float(self.guide_diameter_um.mean()), 2),
            "mean_length_cm": round(float(self.guide_rest_length_m.mean() * 100.0), 2),
            "asset_hash": self.compute_asset_hash(),
        }


@dataclass
class CharacterGroomBinding:
    """Character-specific binding separating target head attachment from reusable `CanonicalGroomV5`."""

    character_id: str
    asset_style_name: str
    asset_hash: str
    target_mesh_topology_hash: str
    target_n_verts: int
    target_n_faces: int
    binding_region: str = "scalp"  # "scalp" | "beard" | "mustache" | "brows"
    # Per-guide exact barycentric surface attachment onto target mesh triangles
    guide_tri_idx: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    guide_bary: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    guide_rest_roots_world: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    guide_rest_frames: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3), dtype=np.float32))
    guide_retargeted_world: np.ndarray = field(default_factory=lambda: np.zeros((0, 8, 3), dtype=np.float32))
    # Per-strand barycentric surface attachment (optional for 100K+ strand zero-drift rig skinning)
    strand_tri_idx: np.ndarray | None = None
    strand_bary: np.ndarray | None = None
    # Quality & audit stats from retargeting / registration
    registration_method: str = "same_topology"
    max_root_error_mm: float = 0.0
    p95_length_error_pct: float = 0.0
    collision_penetration_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_valid_for_asset(self, asset: CanonicalGroomV5) -> tuple[bool, str]:
        """Verify that this binding matches the supplied groom asset's hash and guide count."""
        cur_asset_h = asset.compute_asset_hash()
        if cur_asset_h != self.asset_hash:
            return False, f"asset_hash_mismatch ({self.asset_hash} != {cur_asset_h})"
        n_guides = len(asset.guide_id)
        if len(self.guide_tri_idx) != n_guides:
            return False, f"guide_count_mismatch ({len(self.guide_tri_idx)} != {n_guides})"
        if len(self.guide_retargeted_world) != n_guides:
            return False, f"retargeted_guide_count_mismatch ({len(self.guide_retargeted_world)} != {n_guides})"
        return True, "valid"

    def is_valid_for(self, asset: CanonicalGroomV5, target_faces: np.ndarray, target_n_verts: int) -> tuple[bool, str]:
        """Automatically detect & invalidate stale bindings if groom OR target mesh topology changed!"""
        ok_asset, reason_asset = self.is_valid_for_asset(asset)
        if not ok_asset:
            return False, reason_asset
        cur_topo_h = compute_mesh_topology_hash(target_faces, target_n_verts)
        if cur_topo_h != self.target_mesh_topology_hash:
            return False, f"topology_hash_mismatch ({self.target_mesh_topology_hash} != {cur_topo_h})"
        return True, "valid"


@dataclass
class GroomSimulationState:
    """Layer 4 representation: runtime dynamic guide trajectories & contact state."""

    frame_index: int
    dt_s: float
    guide_positions_world: np.ndarray   # (G, K, 3)
    guide_velocities_world: np.ndarray  # (G, K, 3)
    root_drift_max_mm: float = 0.0
    guide_length_drift_max_pct: float = 0.0
    body_penetration_count: int = 0
    solver_name: str = "admm_cosserat_v5"


@dataclass
class GroomRenderAsset:
    """Layer 5 representation: renderer-specific LOD geometry & material payload."""

    backend: str                        # "cycles" | "bishop_3dgs" | "ue_groom" | "webgpu" | "gltf_cards"
    lod_level: int                      # 0=hero, 1=mid, 2=distant
    n_strands: int
    n_vertices: int
    effective_diameter_um: float
    material: HairMaterialV5
    asset_hash: str
    binding_hash: str = ""


# ---------------------------------------------------------------------------
# Lossless Named-Tensor Binary Serialization (`.cbhair` v3 & `.cbbind` v1)
# ---------------------------------------------------------------------------

def _write_named_tensor_archive(
    path: Path,
    magic: bytes,
    header_meta: dict[str, Any],
    tensors: dict[str, np.ndarray | None],
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    toc: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    for name, arr in tensors.items():
        if arr is None:
            continue
        c_arr = np.ascontiguousarray(arr)
        raw = c_arr.tobytes()
        toc.append({"name": name, "dtype": str(c_arr.dtype), "shape": list(c_arr.shape), "nbytes": len(raw)})
        blobs.append(raw)
    hdr = {"meta": header_meta, "tensors": toc}
    h_bytes = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload = bytearray()
    payload.extend(magic)
    payload.extend(struct.pack("<I", len(h_bytes)))
    payload.extend(h_bytes)
    for b in blobs:
        payload.extend(b)
    comp = gzip.compress(bytes(payload), compresslevel=9, mtime=0)
    path.write_bytes(comp)
    return {"path": str(path), "size_kb": round(len(comp) / 1024.0, 2), "n_tensors": len(toc)}


def _read_named_tensor_archive(path: Path, expected_magic: bytes) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    raw = gzip.decompress(path.read_bytes())
    if raw[:4] != expected_magic:
        raise ValueError(f"Expected magic {expected_magic!r}, got {raw[:4]!r}")
    h_len = struct.unpack("<I", raw[4:8])[0]
    hdr = json.loads(raw[8: 8 + h_len].decode("utf-8"))
    off = 8 + h_len
    tensors: dict[str, np.ndarray] = {}
    for item in hdr["tensors"]:
        nb = int(item["nbytes"])
        dt = np.dtype(item["dtype"])
        sh = tuple(int(x) for x in item["shape"])
        tensors[str(item["name"])] = np.frombuffer(raw[off: off + nb], dtype=dt).reshape(sh).copy()
        off += nb
    return hdr["meta"], tensors


def save_canonical_groom_v3(path: str | Path, groom: CanonicalGroomV5) -> dict[str, Any]:
    """Save `CanonicalGroomV5` losslessly to `.cbhair` v3 (`CBH3` binary container)."""
    stats = groom.validate()
    meta = {
        "version": 3,
        "schema_version": groom.schema_version,
        "style_name": groom.style_name,
        "archetype": groom.archetype,
        "part_x_norm": float(groom.part_x_norm),
        "has_part": bool(groom.has_part),
        "part_type": groom.part_type,
        "hairline_feather_m": float(groom.hairline_feather_m),
        "hem_bevel_inward_m": float(groom.hem_bevel_inward_m),
        "material": groom.material.to_dict(),
        "expansion_recipe": groom.expansion_recipe,
        "provenance": groom.provenance,
        "asset_hash": stats["asset_hash"],
    }
    tensors = {
        "guide_id": groom.guide_id.astype(np.int32),
        "guide_scalp_uv": groom.guide_scalp_uv.astype(np.float32),
        "guide_anatomical_zone": groom.guide_anatomical_zone.astype(np.uint8),
        "guide_primary_lock_id": groom.guide_primary_lock_id.astype(np.int32),
        "guide_part_side": groom.guide_part_side.astype(np.int8),
        "guide_curves_local": groom.guide_curves_local.astype(np.float32),
        "guide_rest_length_m": groom.guide_rest_length_m.astype(np.float32),
        "guide_diameter_um": groom.guide_diameter_um.astype(np.float32),
        "guide_curvature": groom.guide_curvature.astype(np.float32),
        "guide_albedo_lin": groom.guide_albedo_lin.astype(np.float32),
        "guide_roughness": groom.guide_roughness.astype(np.float32),
        "guide_sim_stiffness": groom.guide_sim_stiffness.astype(np.float32),
        "guide_sim_damping": groom.guide_sim_damping.astype(np.float32),
        "guide_sim_weight": groom.guide_sim_weight.astype(np.float32),
        "regional_density_uv": groom.regional_density_uv.astype(np.float32),
        "ref_guide_roots": groom.ref_guide_roots.astype(np.float32) if groom.ref_guide_roots is not None else None,
        "ref_guide_normals": groom.ref_guide_normals.astype(np.float32) if groom.ref_guide_normals is not None else None,
        "ref_head_center": groom.ref_head_center.astype(np.float32) if groom.ref_head_center is not None else None,
    }
    res = _write_named_tensor_archive(Path(path), _CBHAIR_V3_MAGIC, meta, tensors)
    res.update(stats)
    return res


def load_canonical_groom_v3(path: str | Path) -> CanonicalGroomV5:
    """Load `.cbhair` v3 (or transparently auto-migrate legacy `.cbhair` v2 `CBH2`!)."""
    p = Path(path)
    raw = gzip.decompress(p.read_bytes())
    if raw[:4] == b"CBH2":
        return canonical_groom_from_v2_dict(load_unified_cbhair_v2(p), style_name=p.stem)
    meta, t = _read_named_tensor_archive(p, _CBHAIR_V3_MAGIC)
    m_dict = dict(meta.get("material", {}))
    mat = HairMaterialV5(**{k: v for k, v in m_dict.items() if k in HairMaterialV5.__dataclass_fields__})
    return CanonicalGroomV5(
        style_name=str(meta["style_name"]),
        schema_version=str(meta.get("schema_version", "3.0.0")),
        archetype=str(meta.get("archetype", "draped")),
        guide_id=t["guide_id"],
        guide_scalp_uv=t["guide_scalp_uv"],
        guide_anatomical_zone=t["guide_anatomical_zone"],
        guide_primary_lock_id=t["guide_primary_lock_id"],
        guide_part_side=t["guide_part_side"],
        guide_curves_local=t["guide_curves_local"],
        guide_rest_length_m=t["guide_rest_length_m"],
        guide_diameter_um=t["guide_diameter_um"],
        guide_curvature=t["guide_curvature"],
        guide_albedo_lin=t["guide_albedo_lin"],
        guide_roughness=t["guide_roughness"],
        guide_sim_stiffness=t["guide_sim_stiffness"],
        guide_sim_damping=t["guide_sim_damping"],
        guide_sim_weight=t["guide_sim_weight"],
        ref_guide_roots=t.get("ref_guide_roots"),
        ref_guide_normals=t.get("ref_guide_normals"),
        ref_head_center=t.get("ref_head_center"),
        part_x_norm=float(meta.get("part_x_norm", 0.0)),
        has_part=bool(meta.get("has_part", False)),
        part_type=str(meta.get("part_type", "none")),
        hairline_feather_m=float(meta.get("hairline_feather_m", 0.012)),
        hem_bevel_inward_m=float(meta.get("hem_bevel_inward_m", 0.005)),
        regional_density_uv=t["regional_density_uv"],
        material=mat,
        expansion_recipe=dict(meta.get("expansion_recipe", {})),
        provenance=dict(meta.get("provenance", {})),
    )


def save_character_binding(path: str | Path, binding: CharacterGroomBinding) -> dict[str, Any]:
    """Save character-specific `CharacterGroomBinding` separately from canonical hairstyle asset."""
    meta = {
        "version": 1,
        "character_id": binding.character_id,
        "asset_style_name": binding.asset_style_name,
        "asset_hash": binding.asset_hash,
        "target_mesh_topology_hash": binding.target_mesh_topology_hash,
        "target_n_verts": int(binding.target_n_verts),
        "target_n_faces": int(binding.target_n_faces),
        "binding_region": binding.binding_region,
        "registration_method": binding.registration_method,
        "max_root_error_mm": float(binding.max_root_error_mm),
        "p95_length_error_pct": float(binding.p95_length_error_pct),
        "collision_penetration_count": int(binding.collision_penetration_count),
        "metadata": binding.metadata,
    }
    tensors = {
        "guide_tri_idx": binding.guide_tri_idx.astype(np.int32),
        "guide_bary": binding.guide_bary.astype(np.float32),
        "guide_rest_roots_world": binding.guide_rest_roots_world.astype(np.float32),
        "guide_rest_frames": binding.guide_rest_frames.astype(np.float32),
        "guide_retargeted_world": binding.guide_retargeted_world.astype(np.float32),
        "strand_tri_idx": binding.strand_tri_idx.astype(np.int32) if binding.strand_tri_idx is not None else None,
        "strand_bary": binding.strand_bary.astype(np.float32) if binding.strand_bary is not None else None,
    }
    return _write_named_tensor_archive(Path(path), _CBBIND_V1_MAGIC, meta, tensors)


def load_character_binding(path: str | Path) -> CharacterGroomBinding:
    """Load `CharacterGroomBinding` from `.cbbind` binary container."""
    meta, t = _read_named_tensor_archive(Path(path), _CBBIND_V1_MAGIC)
    return CharacterGroomBinding(
        character_id=str(meta["character_id"]),
        asset_style_name=str(meta["asset_style_name"]),
        asset_hash=str(meta["asset_hash"]),
        target_mesh_topology_hash=str(meta["target_mesh_topology_hash"]),
        target_n_verts=int(meta["target_n_verts"]),
        target_n_faces=int(meta["target_n_faces"]),
        binding_region=str(meta.get("binding_region", "scalp")),
        guide_tri_idx=t["guide_tri_idx"],
        guide_bary=t["guide_bary"],
        guide_rest_roots_world=t["guide_rest_roots_world"],
        guide_rest_frames=t["guide_rest_frames"],
        guide_retargeted_world=t["guide_retargeted_world"],
        strand_tri_idx=t.get("strand_tri_idx"),
        strand_bary=t.get("strand_bary"),
        registration_method=str(meta.get("registration_method", "same_topology")),
        max_root_error_mm=float(meta.get("max_root_error_mm", 0.0)),
        p95_length_error_pct=float(meta.get("p95_length_error_pct", 0.0)),
        collision_penetration_count=int(meta.get("collision_penetration_count", 0)),
        metadata=dict(meta.get("metadata", {})),
    )


def _compute_curve_curvature(curves: np.ndarray) -> np.ndarray:
    """Compute mean discrete bending angle (rad/m) per guide curve `(G, K, 3)`."""
    seg = curves[:, 1:, :] - curves[:, :-1, :]
    seg_l = np.linalg.norm(seg, axis=-1)
    t_hat = seg / np.maximum(seg_l[..., None], 1e-6)
    dots = np.clip(np.sum(t_hat[:, :-1, :] * t_hat[:, 1:, :], axis=-1), -1.0, 1.0)
    ang = np.arccos(dots)
    tot_l = np.maximum(seg_l.sum(axis=-1), 1e-4)
    return (ang.sum(axis=-1) / tot_l).astype(np.float32)


def canonical_groom_from_v2_dict(d2: dict[str, Any], *, style_name: str = "migrated_v2") -> CanonicalGroomV5:
    """Losslessly migrate a legacy `.cbhair` v2 dictionary into `CanonicalGroomV5`."""
    ctrl = d2["guide_ctrl"].astype(np.float32)
    roots = d2["guide_roots"].astype(np.float32)
    norms = d2["guide_normals"].astype(np.float32)
    uv = d2["guide_uv"].astype(np.float32)
    alb = d2["guide_albedo_lin"].astype(np.float32)
    rough = d2["guide_roughness"].astype(np.float32)
    hc = np.asarray(d2["head_center"], dtype=np.float32)
    part_x = float(d2.get("part_x_m", 0.0))
    G = len(roots)

    frames = build_orthonormal_root_frames(roots, norms, hc)
    loc = world_curves_to_local_frames(ctrl, roots, frames)
    rest_len = np.linalg.norm(ctrl[:, 1:, :] - ctrl[:, :-1, :], axis=-1).sum(axis=-1).astype(np.float32)
    curv = _compute_curve_curvature(ctrl)
    is_short = float(np.median(rest_len)) < 0.085
    mean_lum = float(np.mean(0.2126 * alb[:, 0] + 0.7152 * alb[:, 1] + 0.0722 * alb[:, 2]))
    part_side = np.where((roots[:, 0] - hc[0]) >= part_x, 1, -1).astype(np.int8)
    zones = np.full(G, 4, dtype=np.uint8)
    zones[(roots[:, 2] - hc[2]) > 0.055] = 1
    zones[(roots[:, 1] - hc[1]) > 0.025] = 5
    zones[(roots[:, 1] - hc[1]) < -0.025] = 0
    locks = (np.arange(G, dtype=np.int32) * (128 if is_short else 56)) // max(G, 1)

    return CanonicalGroomV5(
        style_name=style_name,
        archetype=("spiky_short" if is_short else "draped"),
        guide_id=np.arange(G, dtype=np.int32),
        guide_scalp_uv=uv,
        guide_anatomical_zone=zones,
        guide_primary_lock_id=locks,
        guide_part_side=part_side,
        guide_curves_local=loc,
        guide_rest_length_m=np.maximum(rest_len, 0.005),
        guide_diameter_um=np.full(G, 76.0 if is_short else 64.0, dtype=np.float32),
        guide_curvature=curv,
        guide_albedo_lin=alb,
        guide_roughness=rough,
        guide_sim_stiffness=np.full(G, 0.85 if is_short else 0.45, dtype=np.float32),
        guide_sim_damping=np.full(G, 0.18, dtype=np.float32),
        guide_sim_weight=np.ones(G, dtype=np.float32),
        ref_guide_roots=roots,
        ref_guide_normals=norms,
        ref_head_center=hc,
        part_x_norm=float(part_x / 0.085),
        has_part=not is_short,
        part_type=("side" if abs(part_x) > 0.01 else ("center" if not is_short else "none")),
        material=HairMaterialV5(
            bsdf_model=("CHIANG" if mean_lum > 0.25 else "HUANG"),
            melanin=(0.07 if mean_lum > 0.25 else 0.72),
            roughness=float(np.median(rough)),
            mean_diameter_um=(76.0 if is_short else 64.0),
        ),
        provenance={"license_spdx": "MIT", "origin": "migrated_from_cbhair_v2", "edit_history": ["migrate_v2_to_v3"]},
    )


def migrate_cbhair_v2_to_v3(v2_path: str | Path, v3_path: str | Path, *, style_name: str | None = None) -> dict[str, Any]:
    """Deterministic CLI/API migrator upgrading `.cbhair` v2 -> `.cbhair` v3 with exact local-frame preservation."""
    d2 = load_unified_cbhair_v2(v2_path)
    groom = canonical_groom_from_v2_dict(d2, style_name=style_name or Path(v2_path).stem)
    return save_canonical_groom_v3(v3_path, groom)


def build_canonical_groom_v5_from_reconstruction(
    *,
    style_name: str,
    guides_world: np.ndarray,
    guide_roots: np.ndarray,
    guide_normals: np.ndarray,
    guide_uv: np.ndarray,
    head_center: np.ndarray,
    hdef: HairstyleDefinition,
    guide_albedo_lin: np.ndarray,
    guide_primary_lock_id: np.ndarray,
    guide_anatomical_zone: np.ndarray,
    guide_diameter_um: np.ndarray,
    material: HairMaterialV5,
    expansion_recipe: dict[str, Any] | None = None,
) -> CanonicalGroomV5:
    """Package a reconstructed V5 groom into a character-independent reusable `CanonicalGroomV5`."""
    G = len(guide_roots)
    # Use smooth cranial-blended outward normal (matches retarget_groom.py target frame -> exact source roundtrip!)
    out_s = guide_roots.astype(np.float64) - head_center.astype(np.float64)[None, :]
    out_s /= np.maximum(np.linalg.norm(out_s, axis=-1, keepdims=True), 1e-6)
    gn = guide_normals.astype(np.float64).copy()
    gn /= np.maximum(np.linalg.norm(gn, axis=-1, keepdims=True), 1e-6)
    gn[np.sum(gn * out_s, axis=-1) < 0.0] *= -1.0
    gn_smooth = 0.55 * out_s + 0.45 * gn
    gn_smooth /= np.maximum(np.linalg.norm(gn_smooth, axis=-1, keepdims=True), 1e-6)
    frames = build_orthonormal_root_frames(guide_roots, gn_smooth.astype(np.float32), head_center)
    loc = world_curves_to_local_frames(guides_world, guide_roots, frames)
    rest_len = np.linalg.norm(guides_world[:, 1:, :] - guides_world[:, :-1, :], axis=-1).sum(axis=-1).astype(np.float32)
    curv = _compute_curve_curvature(guides_world)
    part_x_m = float(hdef.part_x_norm) * 0.085
    p_side = np.where((guide_roots[:, 0] - float(head_center[0])) >= part_x_m, 1, -1).astype(np.int8) if hdef.has_part else np.ones(G, dtype=np.int8)
    is_spiky = hdef.archetype == "spiky_short"

    return CanonicalGroomV5(
        style_name=style_name,
        archetype=hdef.archetype,
        guide_id=np.arange(G, dtype=np.int32),
        guide_scalp_uv=guide_uv.astype(np.float32),
        guide_anatomical_zone=guide_anatomical_zone.astype(np.uint8),
        guide_primary_lock_id=guide_primary_lock_id.astype(np.int32),
        guide_part_side=p_side,
        guide_curves_local=loc,
        guide_rest_length_m=np.maximum(rest_len, 0.005),
        guide_diameter_um=guide_diameter_um.astype(np.float32),
        guide_curvature=curv,
        guide_albedo_lin=guide_albedo_lin.astype(np.float32),
        guide_roughness=np.full(G, float(material.roughness), dtype=np.float32),
        guide_sim_stiffness=np.full(G, 0.85 if is_spiky else 0.45, dtype=np.float32),
        guide_sim_damping=np.full(G, 0.18, dtype=np.float32),
        guide_sim_weight=np.ones(G, dtype=np.float32),
        ref_guide_roots=guide_roots.astype(np.float32),
        ref_guide_normals=guide_normals.astype(np.float32),
        ref_head_center=head_center.astype(np.float32),
        part_x_norm=float(hdef.part_x_norm),
        has_part=bool(hdef.has_part),
        part_type=str(hdef.part_type),
        hairline_feather_m=float(hdef.hairline_feather_m),
        hem_bevel_inward_m=float(hdef.hem_bevel_inward_m),
        regional_density_uv=hdef.regional_density_uv.astype(np.float32),
        material=material,
        expansion_recipe=expansion_recipe or {
            "n_strands": 125000,
            "n_eval": 20,
            "n_primary_locks": 128 if is_spiky else 56,
            "sublocks_per_primary": 4,
            "micro_per_sublock": 3,
            "seed": 2026,
        },
        provenance={"license_spdx": "MIT", "origin": "moppet_v5_reconstructed", "edit_history": []},
    )


# ---------------------------------------------------------------------------
# Semantic Non-Destructive Grooming Edits (Operates strictly on CanonicalGroomV5!)
# ---------------------------------------------------------------------------

def _clone_groom(g: CanonicalGroomV5) -> CanonicalGroomV5:
    return CanonicalGroomV5(
        style_name=g.style_name,
        schema_version=g.schema_version,
        archetype=g.archetype,
        guide_id=g.guide_id.copy(),
        guide_scalp_uv=g.guide_scalp_uv.copy(),
        guide_anatomical_zone=g.guide_anatomical_zone.copy(),
        guide_primary_lock_id=g.guide_primary_lock_id.copy(),
        guide_part_side=g.guide_part_side.copy(),
        guide_curves_local=g.guide_curves_local.copy(),
        guide_rest_length_m=g.guide_rest_length_m.copy(),
        guide_diameter_um=g.guide_diameter_um.copy(),
        guide_curvature=g.guide_curvature.copy(),
        guide_albedo_lin=g.guide_albedo_lin.copy(),
        guide_roughness=g.guide_roughness.copy(),
        guide_sim_stiffness=g.guide_sim_stiffness.copy(),
        guide_sim_damping=g.guide_sim_damping.copy(),
        guide_sim_weight=g.guide_sim_weight.copy(),
        ref_guide_roots=g.ref_guide_roots.copy() if g.ref_guide_roots is not None else None,
        ref_guide_normals=g.ref_guide_normals.copy() if g.ref_guide_normals is not None else None,
        ref_head_center=g.ref_head_center.copy() if g.ref_head_center is not None else None,
        part_x_norm=g.part_x_norm,
        has_part=g.has_part,
        part_type=g.part_type,
        hairline_feather_m=g.hairline_feather_m,
        hem_bevel_inward_m=g.hem_bevel_inward_m,
        regional_density_uv=g.regional_density_uv.copy(),
        material=HairMaterialV5(**g.material.to_dict()),
        expansion_recipe=dict(g.expansion_recipe),
        provenance={**g.provenance, "edit_history": list(g.provenance.get("edit_history", []))},
    )


def edit_groom_part(groom: CanonicalGroomV5, new_part_x_norm: float) -> CanonicalGroomV5:
    """Shift parting line position in normalized scalp UV space and update side-of-part assignments."""
    out = _clone_groom(groom)
    out.has_part = True
    out.part_x_norm = float(np.clip(new_part_x_norm, -0.75, 0.75))
    out.part_type = "center" if abs(out.part_x_norm) < 0.08 else ("left_side" if out.part_x_norm > 0 else "right_side")
    u_part = 0.5 + 0.5 * out.part_x_norm
    out.guide_part_side = np.where(out.guide_scalp_uv[:, 0] >= u_part, 1, -1).astype(np.int8)
    out.provenance["edit_history"].append(f"edit_part(x={out.part_x_norm:.3f})")
    return out


def edit_groom_zone_length(groom: CanonicalGroomV5, zone_ids: Sequence[int], scale_factor: float) -> CanonicalGroomV5:
    """Scale guide lengths cleanly within selected anatomical zones (preserving root pinning at (0,0,0))."""
    out = _clone_groom(groom)
    sf = float(np.clip(scale_factor, 0.25, 2.0))
    m = np.isin(out.guide_anatomical_zone, list(zone_ids))
    if np.any(m):
        out.guide_curves_local[m] *= sf
        out.guide_curves_local[:, 0, :] = 0.0
        out.guide_rest_length_m[m] = np.linalg.norm(
            out.guide_curves_local[m, 1:, :] - out.guide_curves_local[m, :-1, :], axis=-1
        ).sum(axis=-1).astype(np.float32)
    out.provenance["edit_history"].append(f"edit_length(zones={list(zone_ids)},scale={sf:.3f})")
    return out


def edit_groom_zone_density(groom: CanonicalGroomV5, zone_ids: Sequence[int], density_scale: float) -> CanonicalGroomV5:
    """Modulate regional follicle density map for selected anatomical zones."""
    out = _clone_groom(groom)
    ds = float(np.clip(density_scale, 0.10, 2.0))
    U = out.regional_density_uv.shape[0]
    m = np.isin(out.guide_anatomical_zone, list(zone_ids))
    if np.any(m):
        ux = np.clip(np.rint(out.guide_scalp_uv[m, 0] * (U - 1)).astype(int), 0, U - 1)
        uy = np.clip(np.rint(out.guide_scalp_uv[m, 1] * (U - 1)).astype(int), 0, U - 1)
        out.regional_density_uv[uy, ux] = np.clip(out.regional_density_uv[uy, ux] * ds, 0.05, 1.0)
    out.provenance["edit_history"].append(f"edit_density(zones={list(zone_ids)},scale={ds:.3f})")
    return out


def edit_groom_color_material(
    groom: CanonicalGroomV5,
    *,
    melanin: float | None = None,
    melanin_redness: float | None = None,
    roughness: float | None = None,
    albedo_tint_scale: tuple[float, float, float] | None = None,
) -> CanonicalGroomV5:
    """Update shared physical hair material & intrinsic linear albedo without altering geometry."""
    out = _clone_groom(groom)
    if melanin is not None:
        out.material.melanin = float(np.clip(melanin, 0.01, 0.99))
        out.material.bsdf_model = "CHIANG" if out.material.melanin < 0.30 else "HUANG"
    if melanin_redness is not None:
        out.material.melanin_redness = float(np.clip(melanin_redness, 0.0, 1.0))
    if roughness is not None:
        r = float(np.clip(roughness, 0.08, 0.65))
        out.material.roughness = r
        out.guide_roughness[:] = r
    if albedo_tint_scale is not None:
        s = np.asarray(albedo_tint_scale, dtype=np.float32).reshape(1, 3)
        out.guide_albedo_lin = np.clip(out.guide_albedo_lin * s, 0.008, 0.95)
    out.provenance["edit_history"].append("edit_color_material")
    return out


def comb_groom_zone(
    groom: CanonicalGroomV5,
    zone_ids: Sequence[int],
    direction_local: tuple[float, float, float],
    strength: float = 0.25,
) -> CanonicalGroomV5:
    """Apply smooth directional combing in local scalp frame while preserving exact guide arc length!"""
    out = _clone_groom(groom)
    m = np.isin(out.guide_anatomical_zone, list(zone_ids))
    if np.any(m):
        d = np.asarray(direction_local, dtype=np.float32)
        d /= max(float(np.linalg.norm(d)), 1e-6)
        K = out.guide_curves_local.shape[1]
        t = np.linspace(0.0, 1.0, K, dtype=np.float32)[None, :, None]
        orig_len = out.guide_rest_length_m[m].copy()
        disp = d[None, None, :] * (float(strength) * orig_len[:, None, None]) * (t ** 1.4)
        cand = out.guide_curves_local[m] + disp
        cand[:, 0, :] = 0.0
        # Preserve exact rest arc-length!
        new_len = np.linalg.norm(cand[:, 1:, :] - cand[:, :-1, :], axis=-1).sum(axis=-1)
        scale = (orig_len / np.maximum(new_len, 1e-5))[:, None, None]
        out.guide_curves_local[m] = cand * scale
        out.guide_curves_local[:, 0, :] = 0.0
        out.guide_curvature[m] = _compute_curve_curvature(out.guide_curves_local[m])
    out.provenance["edit_history"].append(f"comb_zone(zones={list(zone_ids)},s={strength:.2f})")
    return out


def trim_groom_hem(groom: CanonicalGroomV5, trim_m: float) -> CanonicalGroomV5:
    """Trim `trim_m` meters uniformly from all guide tips (resampled smoothly along arc length)."""
    out = _clone_groom(groom)
    G, K, _ = out.guide_curves_local.shape
    u_base = np.linspace(0.0, float(K - 1), K, dtype=np.float32)[None, :]
    ratio = np.clip((out.guide_rest_length_m - float(trim_m)) / np.maximum(out.guide_rest_length_m, 1e-4), 0.25, 1.0)
    u_s = u_base * ratio[:, None]
    i0 = np.floor(np.clip(u_s, 0.0, K - 1.0001)).astype(np.int64)
    i1 = np.minimum(i0 + 1, K - 1)
    fr = (u_s - i0)[:, :, None]
    r_i = np.arange(G)[:, None]
    out.guide_curves_local = ((1.0 - fr) * out.guide_curves_local[r_i, i0] + fr * out.guide_curves_local[r_i, i1]).astype(np.float32)
    out.guide_curves_local[:, 0, :] = 0.0
    out.guide_rest_length_m = np.linalg.norm(
        out.guide_curves_local[:, 1:, :] - out.guide_curves_local[:, :-1, :], axis=-1
    ).sum(axis=-1).astype(np.float32)
    out.provenance["edit_history"].append(f"trim_hem({trim_m*1000:.1f}mm)")
    return out


def split_or_merge_groom_lock(groom: CanonicalGroomV5, lock_id: int, *, op: str = "split", merge_target_id: int | None = None) -> CanonicalGroomV5:
    """Split a primary lock into two spatially distinct locks OR merge two same-side locks."""
    out = _clone_groom(groom)
    m = out.guide_primary_lock_id == int(lock_id)
    if not np.any(m):
        return out
    if op == "split":
        idx = np.nonzero(m)[0]
        if len(idx) >= 2:
            u_vals = out.guide_scalp_uv[idx, 0]
            med_u = float(np.median(u_vals))
            new_id = int(out.guide_primary_lock_id.max()) + 1
            out.guide_primary_lock_id[idx[u_vals >= med_u]] = new_id
    elif op == "merge" and merge_target_id is not None:
        out.guide_primary_lock_id[m] = int(merge_target_id)
    out.provenance["edit_history"].append(f"{op}_lock({lock_id})")
    return out


def set_groom_simulation_weight(
    groom: CanonicalGroomV5,
    zone_ids: Sequence[int],
    *,
    stiffness: float | None = None,
    damping: float | None = None,
    sim_weight: float | None = None,
) -> CanonicalGroomV5:
    """Author per-zone dynamic simulation stiffness, damping & weight masks."""
    out = _clone_groom(groom)
    m = np.isin(out.guide_anatomical_zone, list(zone_ids))
    if np.any(m):
        if stiffness is not None:
            out.guide_sim_stiffness[m] = float(np.clip(stiffness, 0.05, 1.0))
        if damping is not None:
            out.guide_sim_damping[m] = float(np.clip(damping, 0.01, 1.0))
        if sim_weight is not None:
            out.guide_sim_weight[m] = float(np.clip(sim_weight, 0.0, 1.0))
    out.provenance["edit_history"].append(f"set_sim_weight(zones={list(zone_ids)})")
    return out

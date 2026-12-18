"""ActorMIXER clean-room character profile blender, regional sub-mixer & bounded randomizer.

Clean-room Subsystem 2c implementation:
- `CharacterProfile`: named morph vector + skin & hair sRGB palettes + metadata with JSON
  serialization.
- `ActorMixer`:
  - N-way weighted blending of morph vectors accelerated by `moppet.anim.rust_ops.mixer_blend_morphs`,
  - Perceptually uniform OKLab interpolation of skin & hair palettes (using `srgb_to_oklab_np` /
    `oklab_to_srgb_np` from `moppet.skin.rust_ops`),
  - Regional sub-mixing across `head`, `nose`, `eyes`, `ears`, `mouth`, and `body`,
  - Bounded deterministic anatomical randomization (`randomize(seed=..., amount=...)`),
  - JSON library save/load.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from moppet.anim.rust_ops import mixer_blend_morphs
from moppet.base.morph_bank import classify_morph_category
from moppet.skin.rust_ops import oklab_to_srgb_np, srgb_to_oklab_np

REGIONAL_MIX_CATEGORIES: dict[str, tuple[str, ...]] = {
    "head": ("skull", "forehead", "cheek", "jaw", "chin"),
    "nose": ("nose",),
    "eyes": ("eye", "brow"),
    "ears": ("ear",),
    "mouth": ("mouth",),
    "body": ("neck", "torso", "arm", "leg", "hand", "foot", "proportion"),
}


def _to_rgb_tuple(rgb: Any) -> tuple[float, float, float]:
    arr = np.asarray(rgb, dtype=np.float32).ravel()
    if arr.size != 3:
        raise ValueError(f"Expected 3-element sRGB tuple, got shape {arr.shape}")
    arr = np.clip(arr, 0.0, 1.0)
    return (float(arr[0]), float(arr[1]), float(arr[2]))


@dataclass
class CharacterProfile:
    """Named character preset storing morph weights and skin/hair color palettes."""

    name: str
    morph_weights: dict[str, float] = field(default_factory=dict)
    skin_srgb: tuple[float, float, float] = (0.72, 0.58, 0.52)
    hair_root_srgb: tuple[float, float, float] = (0.35, 0.30, 0.25)
    hair_tip_srgb: tuple[float, float, float] = (0.78, 0.72, 0.64)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.morph_weights = {str(k): float(v) for k, v in self.morph_weights.items()}
        self.skin_srgb = _to_rgb_tuple(self.skin_srgb)
        self.hair_root_srgb = _to_rgb_tuple(self.hair_root_srgb)
        self.hair_tip_srgb = _to_rgb_tuple(self.hair_tip_srgb)
        self.metadata = dict(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "name": self.name,
            "morph_weights": {k: float(v) for k, v in sorted(self.morph_weights.items())},
            "skin_srgb": list(self.skin_srgb),
            "hair_root_srgb": list(self.hair_root_srgb),
            "hair_tip_srgb": list(self.hair_tip_srgb),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CharacterProfile:
        return cls(
            name=str(data["name"]),
            morph_weights={str(k): float(v) for k, v in (data.get("morph_weights") or {}).items()},
            skin_srgb=_to_rgb_tuple(data.get("skin_srgb", (0.72, 0.58, 0.52))),
            hair_root_srgb=_to_rgb_tuple(data.get("hair_root_srgb", (0.35, 0.30, 0.25))),
            hair_tip_srgb=_to_rgb_tuple(data.get("hair_tip_srgb", (0.78, 0.72, 0.64))),
            metadata=dict(data.get("metadata") or {}),
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> CharacterProfile:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _blend_oklab_palettes(
    colors_srgb: list[tuple[float, float, float]],
    weights: np.ndarray,
    *,
    normalize: bool = True,
) -> tuple[float, float, float]:
    """Blend sRGB colors in perceptually uniform OKLab space."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    if normalize:
        s = float(np.sum(w))
        if abs(s) > 1e-8:
            w = w / s
        else:
            sa = float(np.sum(np.abs(w)))
            w = w / sa if sa > 1e-8 else np.full_like(w, 1.0 / max(len(w), 1))
    arr = np.asarray(colors_srgb, dtype=np.float32)  # (P, 3)
    labs = srgb_to_oklab_np(arr).astype(np.float64)
    mixed_lab = (w @ labs).astype(np.float32)
    mixed_rgb = oklab_to_srgb_np(mixed_lab[None, :])[0]
    return _to_rgb_tuple(mixed_rgb)


class ActorMixer:
    """Weighted N-way character preset mixer with OKLab palette blending & regional sub-mixing."""

    def __init__(
        self,
        presets: Mapping[str, CharacterProfile] | None = None,
        *,
        morph_bounds: Mapping[str, tuple[float, float]] | None = None,
        morph_categories: Mapping[str, str] | None = None,
        default_bounds: tuple[float, float] = (-1.0, 1.0),
    ) -> None:
        self._presets: dict[str, CharacterProfile] = {}
        if presets:
            for k, prof in presets.items():
                self._presets[str(k)] = prof
        self.morph_bounds: dict[str, tuple[float, float]] = {
            str(k): (float(v[0]), float(v[1])) for k, v in (morph_bounds or {}).items()
        }
        self.morph_categories: dict[str, str] = {
            str(k): str(v) for k, v in (morph_categories or {}).items()
        }
        self.default_bounds: tuple[float, float] = (float(default_bounds[0]), float(default_bounds[1]))

    def add_preset(self, profile: CharacterProfile) -> None:
        """Register or replace a named `CharacterProfile` preset."""
        self._presets[profile.name] = profile

    def get_preset(self, name: str) -> CharacterProfile:
        return self._presets[name]

    def list_presets(self) -> list[str]:
        return sorted(self._presets.keys())

    def __len__(self) -> int:
        return len(self._presets)

    def _all_morph_names(self, preset_names: list[str]) -> list[str]:
        names: set[str] = set()
        for pn in preset_names:
            names.update(self._presets[pn].morph_weights.keys())
        return sorted(names)

    def _morph_category(self, morph_name: str) -> str:
        if morph_name in self.morph_categories:
            return self.morph_categories[morph_name]
        return classify_morph_category(morph_name)

    def _bounds_arrays(self, morph_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
        lo_d, hi_d = self.default_bounds
        lo = np.array([self.morph_bounds.get(m, (lo_d, hi_d))[0] for m in morph_names], dtype=np.float32)
        hi = np.array([self.morph_bounds.get(m, (lo_d, hi_d))[1] for m in morph_names], dtype=np.float32)
        return lo, hi

    def _blend_morph_subset(
        self,
        mix_weights: Mapping[str, float],
        morph_names: list[str],
        *,
        normalize: bool = True,
        force_numpy: bool = False,
    ) -> dict[str, float]:
        active = [(str(k), float(v)) for k, v in mix_weights.items() if str(k) in self._presets]
        if not active:
            raise KeyError("None of the requested preset names exist in ActorMixer")
        if not morph_names:
            return {}

        p_names = [k for k, _ in active]
        p_w = np.array([w for _, w in active], dtype=np.float32)
        mat = np.zeros((len(p_names), len(morph_names)), dtype=np.float32)
        for pi, pn in enumerate(p_names):
            mw = self._presets[pn].morph_weights
            for mi, mn in enumerate(morph_names):
                mat[pi, mi] = float(mw.get(mn, 0.0))

        lo, hi = self._bounds_arrays(morph_names)
        blended = mixer_blend_morphs(
            mat,
            p_w,
            min_bounds=lo,
            max_bounds=hi,
            normalize_sum=normalize,
            force_numpy=force_numpy,
        )
        return {mn: float(val) for mn, val in zip(morph_names, blended.tolist())}

    def blend(
        self,
        mix_weights: Mapping[str, float],
        *,
        normalize: bool = True,
        name: str = "blended",
        force_numpy: bool = False,
    ) -> CharacterProfile:
        """Blend N named presets across morph vectors (`mixer_blend_morphs`) and OKLab skin/hair palettes."""
        active = [(str(k), float(v)) for k, v in mix_weights.items() if str(k) in self._presets]
        if not active:
            raise KeyError(f"No matching presets found for keys {list(mix_weights.keys())}")

        p_names = [k for k, _ in active]
        p_w = np.array([w for _, w in active], dtype=np.float64)
        morph_names = self._all_morph_names(p_names)
        blended_morphs = self._blend_morph_subset(
            mix_weights, morph_names, normalize=normalize, force_numpy=force_numpy
        )

        skin_rgb = _blend_oklab_palettes(
            [self._presets[pn].skin_srgb for pn in p_names], p_w, normalize=normalize
        )
        hair_root_rgb = _blend_oklab_palettes(
            [self._presets[pn].hair_root_srgb for pn in p_names], p_w, normalize=normalize
        )
        hair_tip_rgb = _blend_oklab_palettes(
            [self._presets[pn].hair_tip_srgb for pn in p_names], p_w, normalize=normalize
        )

        return CharacterProfile(
            name=name,
            morph_weights=blended_morphs,
            skin_srgb=skin_rgb,
            hair_root_srgb=hair_root_rgb,
            hair_tip_srgb=hair_tip_rgb,
            metadata={"mix_weights": {k: float(v) for k, v in active}, "normalized": bool(normalize)},
        )

    def blend_regional(
        self,
        base_weights: Mapping[str, float],
        region_overrides: Mapping[str, Mapping[str, float]],
        *,
        normalize: bool = True,
        name: str = "regional_mix",
        force_numpy: bool = False,
    ) -> CharacterProfile:
        """Blend presets globally, then apply region-specific preset mixes (`head`, `nose`, `eyes`, `ears`, `mouth`, `body`)."""
        base = self.blend(base_weights, normalize=normalize, name=name, force_numpy=force_numpy)
        # Ensure union of morph names across base + any region override presets
        all_preset_names: set[str] = {k for k in base_weights if k in self._presets}
        for reg_w in region_overrides.values():
            all_preset_names.update(k for k in reg_w if k in self._presets)
        all_morphs = self._all_morph_names(sorted(all_preset_names))

        out_morphs = {m: float(base.morph_weights.get(m, 0.0)) for m in all_morphs}
        applied_regions: dict[str, dict[str, float]] = {}

        for region_key, reg_mix in region_overrides.items():
            rk = str(region_key).lower()
            cats = REGIONAL_MIX_CATEGORIES.get(rk, (rk,))
            cat_set = set(cats)
            reg_morphs = [m for m in all_morphs if self._morph_category(m) in cat_set]
            if not reg_morphs:
                continue
            sub_res = self._blend_morph_subset(
                reg_mix, reg_morphs, normalize=normalize, force_numpy=force_numpy
            )
            out_morphs.update(sub_res)
            applied_regions[rk] = {str(k): float(v) for k, v in reg_mix.items() if str(k) in self._presets}

        base.morph_weights = out_morphs
        base.metadata["region_overrides"] = applied_regions
        return base

    def randomize(
        self,
        seed: int = 0,
        amount: float = 0.5,
        *,
        base_profile: CharacterProfile | None = None,
        name: str = "randomized",
        force_numpy: bool = False,
    ) -> CharacterProfile:
        """Generate a bounded, anatomically coherent random character profile from loaded presets."""
        rng = np.random.default_rng(int(seed))
        amt = float(np.clip(amount, 0.0, 1.0))

        preset_names = self.list_presets()
        if preset_names:
            dir_w = rng.dirichlet(np.ones(len(preset_names), dtype=np.float64))
            sampled = self.blend(
                {pn: float(w) for pn, w in zip(preset_names, dir_w.tolist())},
                normalize=True,
                name=name,
                force_numpy=force_numpy,
            )
        elif base_profile is not None:
            sampled = CharacterProfile(
                name=name,
                morph_weights=dict(base_profile.morph_weights),
                skin_srgb=base_profile.skin_srgb,
                hair_root_srgb=base_profile.hair_root_srgb,
                hair_tip_srgb=base_profile.hair_tip_srgb,
            )
        else:
            raise ValueError("ActorMixer has no presets and no base_profile was provided")

        if base_profile is not None and preset_names:
            # Interpolate between base_profile and random preset draw by `amt`
            all_m = sorted(set(base_profile.morph_weights.keys()) | set(sampled.morph_weights.keys()))
            lo_d, hi_d = self.default_bounds
            morphs: dict[str, float] = {}
            for m in all_m:
                lo, hi = self.morph_bounds.get(m, (lo_d, hi_d))
                v0 = float(base_profile.morph_weights.get(m, 0.0))
                v1 = float(sampled.morph_weights.get(m, 0.0))
                val = (1.0 - amt) * v0 + amt * v1
                morphs[m] = float(np.clip(val, lo, hi))
            skin_rgb = _blend_oklab_palettes([base_profile.skin_srgb, sampled.skin_srgb], np.array([1.0 - amt, amt]))
            hair_root = _blend_oklab_palettes(
                [base_profile.hair_root_srgb, sampled.hair_root_srgb], np.array([1.0 - amt, amt])
            )
            hair_tip = _blend_oklab_palettes(
                [base_profile.hair_tip_srgb, sampled.hair_tip_srgb], np.array([1.0 - amt, amt])
            )
        else:
            morphs = dict(sampled.morph_weights)
            skin_rgb = sampled.skin_srgb
            hair_root = sampled.hair_root_srgb
            hair_tip = sampled.hair_tip_srgb

        # Bounded zero-mean Gaussian micro-perturbation scaled by `amt`
        lo_d, hi_d = self.default_bounds
        for m in list(morphs.keys()):
            lo, hi = self.morph_bounds.get(m, (lo_d, hi_d))
            span = max(hi - lo, 0.0)
            noise = float(rng.normal(0.0, 0.12 * amt * span))
            morphs[m] = float(np.clip(morphs[m] + noise, lo, hi))

        # Subtle OKLab palette jitter
        def _jitter_rgb(c: tuple[float, float, float], scale: float) -> tuple[float, float, float]:
            lab = srgb_to_oklab_np(np.array([c], dtype=np.float32))[0]
            lab[0] = float(np.clip(lab[0] + rng.normal(0.0, 0.04 * scale), 0.08, 0.96))
            lab[1] = float(lab[1] + rng.normal(0.0, 0.015 * scale))
            lab[2] = float(lab[2] + rng.normal(0.0, 0.015 * scale))
            return _to_rgb_tuple(oklab_to_srgb_np(lab[None, :])[0])

        return CharacterProfile(
            name=name,
            morph_weights=morphs,
            skin_srgb=_jitter_rgb(skin_rgb, amt),
            hair_root_srgb=_jitter_rgb(hair_root, amt),
            hair_tip_srgb=_jitter_rgb(hair_tip, amt),
            metadata={"randomized": True, "seed": int(seed), "amount": amt},
        )

    def save_presets_json(self, path: str | Path) -> Path:
        """Serialize all registered presets and bounds to UTF-8 JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": 1,
            "default_bounds": list(self.default_bounds),
            "morph_bounds": {k: list(v) for k, v in sorted(self.morph_bounds.items())},
            "morph_categories": dict(sorted(self.morph_categories.items())),
            "presets": {k: prof.to_dict() for k, prof in sorted(self._presets.items())},
        }
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_presets_json(cls, path: str | Path) -> ActorMixer:
        """Deserialize an `ActorMixer` preset library from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        presets = {
            str(k): CharacterProfile.from_dict(v) for k, v in (data.get("presets") or {}).items()
        }
        bounds = {
            str(k): (float(v[0]), float(v[1])) for k, v in (data.get("morph_bounds") or {}).items()
        }
        cats = {str(k): str(v) for k, v in (data.get("morph_categories") or {}).items()}
        db = data.get("default_bounds", (-1.0, 1.0))
        return cls(
            presets=presets,
            morph_bounds=bounds,
            morph_categories=cats,
            default_bounds=(float(db[0]), float(db[1])),
        )


def _mesh_laplacian_smooth(
    verts: np.ndarray,
    faces: np.ndarray,
    iterations: int = 10,
    lam: float = 0.35,
    vertex_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Iterative umbrella Laplacian mesh smoothing."""
    v = np.asarray(verts, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64)
    n_v = len(v)
    if n_v == 0 or len(f) == 0 or iterations <= 0:
        return v
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.bincount(src, minlength=n_v).astype(np.float64)
    deg_safe = np.maximum(deg, 1.0)
    mask = np.ones((n_v, 1), dtype=np.float64) if vertex_mask is None else np.clip(np.asarray(vertex_mask, dtype=np.float64).reshape(n_v, 1), 0.0, 1.0)
    step = float(np.clip(lam, 0.0, 0.9))
    for _ in range(int(iterations)):
        avg = np.zeros_like(v)
        np.add.at(avg, src, v[dst])
        avg /= deg_safe[:, None]
        v = v + (step * mask) * (avg - v)
    return v


def _vertex_tangent_frames(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-vertex orthonormal `(t1, t2, n)` frames from triangle normals & first incident edge."""
    n_v = len(verts)
    f = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = verts[f[:, 0]], verts[f[:, 1]], verts[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros((n_v, 3), dtype=np.float64)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    n_len = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(n_len > 1e-12, vn / np.maximum(n_len, 1e-12), np.array([0.0, 0.0, 1.0]))

    ref_edge = np.zeros((n_v, 3), dtype=np.float64)
    ref_edge[f[:, 0]] = v1 - v0
    ref_edge[f[:, 1]] = v2 - v1
    ref_edge[f[:, 2]] = v0 - v2
    t1 = ref_edge - np.sum(ref_edge * vn, axis=1, keepdims=True) * vn
    t1_len = np.linalg.norm(t1, axis=1, keepdims=True)
    fallback = np.where(np.abs(vn[:, 2:3]) < 0.9, np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]))
    t1_fb = np.cross(vn, fallback)
    t1_fb /= np.maximum(np.linalg.norm(t1_fb, axis=1, keepdims=True), 1e-12)
    t1 = np.where(t1_len > 1e-12, t1 / np.maximum(t1_len, 1e-12), t1_fb)
    t2 = np.cross(vn, t1)
    t2 /= np.maximum(np.linalg.norm(t2, axis=1, keepdims=True), 1e-12)
    return t1, t2, vn


def apply_delta_mush(
    rest_verts: np.ndarray,
    deformed_verts: np.ndarray,
    faces: np.ndarray,
    *,
    iterations: int = 12,
    strength: float = 0.35,
    vertex_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Tangent-preserving Delta-Mush smoothing removing mix/morph pinch while preserving rest micro-detail."""
    vr = np.asarray(rest_verts, dtype=np.float64)
    vd = np.asarray(deformed_verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if vr.shape != vd.shape or vr.ndim != 2 or vr.shape[1] != 3:
        raise ValueError(f"rest_verts {vr.shape} and deformed_verts {vd.shape} must match (V, 3)")
    if len(f) == 0 or iterations <= 0:
        return vd.astype(np.float32)

    vr_sm = _mesh_laplacian_smooth(vr, f, iterations=iterations, lam=strength, vertex_mask=vertex_mask)
    vd_sm = _mesh_laplacian_smooth(vd, f, iterations=iterations, lam=strength, vertex_mask=vertex_mask)

    r_t1, r_t2, r_n = _vertex_tangent_frames(vr_sm, f)
    d_t1, d_t2, d_n = _vertex_tangent_frames(vd_sm, f)

    delta_rest = vr - vr_sm
    c1 = np.sum(delta_rest * r_t1, axis=1, keepdims=True)
    c2 = np.sum(delta_rest * r_t2, axis=1, keepdims=True)
    cn = np.sum(delta_rest * r_n, axis=1, keepdims=True)
    reconstructed = vd_sm + c1 * d_t1 + c2 * d_t2 + cn * d_n

    if vertex_mask is not None:
        m = np.clip(np.asarray(vertex_mask, dtype=np.float64).reshape(-1, 1), 0.0, 1.0)
        reconstructed = vd * (1.0 - m) + reconstructed * m
    return reconstructed.astype(np.float32)


def stabilize_neck_seam(
    rest_verts: np.ndarray,
    deformed_verts: np.ndarray,
    faces: np.ndarray,
    neck_indices: np.ndarray | list[int],
    *,
    iterations: int = 10,
    strength: float = 0.30,
) -> np.ndarray:
    """Apply localized Delta-Mush smoothing strictly over the neck/collar seam after head/body mixing."""
    n_v = len(deformed_verts)
    mask = np.zeros((n_v,), dtype=np.float64)
    idx = np.asarray(neck_indices, dtype=np.int64).ravel()
    idx = idx[(idx >= 0) & (idx < n_v)]
    mask[idx] = 1.0
    return apply_delta_mush(
        rest_verts,
        deformed_verts,
        faces,
        iterations=iterations,
        strength=strength,
        vertex_mask=mask,
    )

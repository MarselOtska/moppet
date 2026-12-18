"""Canonical CC0 parametric morph bank indexing Vitruvian CC0 L2/L3 morphs and optional MPFB2 targets.

Pure Python/NumPy — operates directly on cached `.npz`/`.npy`/`.target` files on disk with
zero Blender dependency, lazy sparse-delta loading, category classification, min/max clamping,
fast batched delta application, and JSON preset serialization.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

CANONICAL_CATEGORIES: tuple[str, ...] = (
    "skull",
    "forehead",
    "brow",
    "eye",
    "nose",
    "cheek",
    "mouth",
    "chin",
    "jaw",
    "ear",
    "neck",
    "torso",
    "arm",
    "leg",
    "hand",
    "foot",
    "proportion",
    "expression",
    "other",
)


@dataclass
class MorphEntry:
    """Metadata descriptor for a single parametric morph target."""

    name: str
    category: str
    source: str
    path: Path | None
    min_val: float
    max_val: float
    vertex_count: int
    is_delta_loaded: bool = False


def classify_morph_category(name: str, *, level: str = "") -> str:
    """Classify a morph target name into one of `CANONICAL_CATEGORIES`."""
    low = name.lower().replace("-", "_")
    lvl = level.upper()

    # Vitruvian L3 is the dedicated FACS / expression / viseme layer
    if lvl == "L3":
        return "expression"

    # Explicit fantasy / non-anatomical morphs
    if low.startswith("fantasy_"):
        return "other"

    # Specific multi-token anatomy overrides before broad prefix checks
    if any(k in low for k in ("frontalbone_browridge", "browridge", "eyebrow", "brow_")):
        return "brow"
    if any(k in low for k in ("frontalbone", "forehead", "glabella", "frontal_eminence")):
        return "forehead"
    if any(k in low for k in ("scalp", "parietal", "sphenoid", "temporal", "cranium", "skull")):
        return "skull"
    if any(k in low for k in ("feet", "foot", "toenail", "toe_", "ankle")):
        return "foot"
    if any(k in low for k in ("hand", "finger", "palm", "wrist", "nail")):
        return "hand"
    if any(k in low for k in ("eyelid", "eyebag", "eyesocket", "eye_", "eyes_", "iris", "pupil", "lacrimal", "cat_eye")):
        return "eye"
    if any(k in low for k in ("nose", "nasal", "nostril", "septum")):
        return "nose"
    if any(k in low for k in ("cheek", "zygomatic", "maxilla", "buccal", "face_puffy")):
        return "cheek"
    if any(k in low for k in ("mouth", "lip", "philtrum", "teeth", "tongue", "viseme_")):
        return "mouth"
    if "chin" in low and not low.startswith("neck_"):
        return "chin"
    if any(k in low for k in ("jaw", "mandible", "ramus", "gonial")):
        return "jaw"
    if any(k in low for k in ("ear_", "ears_", "tragus", "lobe")):
        return "ear"
    if any(k in low for k in ("neck", "adamsapple", "sternomastoid")):
        return "neck"
    if any(
        k in low
        for k in (
            "chest",
            "breast",
            "areola",
            "nipple",
            "shoulder",
            "stomach",
            "belly",
            "torso",
            "rib",
            "waist",
            "hip",
            "glute",
            "pelvis",
            "trapezius",
        )
    ):
        return "torso"
    if any(k in low for k in ("arm", "bicep", "tricep", "forearm", "elbow", "armpit")):
        return "arm"
    if any(k in low for k in ("leg", "thigh", "calf", "calves", "quad", "hamstring", "knee", "shin")):
        return "leg"
    if any(
        k in low
        for k in (
            "bodytype",
            "age_",
            "gender_",
            "race_",
            "proportion",
            "height",
            "weight",
            "muscle",
            "generic_",
            "asymmetry",
            "assymetry",
        )
    ):
        return "proportion"
    if any(
        k in low
        for k in (
            "smile",
            "frown",
            "blink",
            "squint",
            "angry",
            "happy",
            "sad",
            "scared",
            "disgust",
            "kiss",
            "chew",
            "expr",
        )
    ):
        return "expression"
    if low.startswith("head_"):
        return "skull"
    return "other"


def _default_vitruvian_dir() -> Path:
    env = os.environ.get("MOPPET_VITRUVIAN_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[3] / ".cache" / "vitruvian_cc0"


def _load_morph_file_delta(path: Path) -> tuple[np.ndarray | None, np.ndarray]:
    """Load a morph file as `(idx_or_None, delta_float32)`.

    Returns:
        `(None, dense_delta [V, 3])` for dense `.npy`/`.npz`, or
        `(idx [K] int64, sparse_delta [K, 3])` for sparse `.npz` / MPFB2 `.target`.
    """
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path) as z:
            if "idx" in z.files and "delta" in z.files:
                idx = np.asarray(z["idx"], dtype=np.int64).ravel()
                delta = np.asarray(z["delta"], dtype=np.float32).reshape(-1, 3)
                return idx, delta
            if "delta" in z.files:
                return None, np.asarray(z["delta"], dtype=np.float32).reshape(-1, 3)
            # Single-array npz fallback
            arr = np.asarray(z[z.files[0]], dtype=np.float32).reshape(-1, 3)
            return None, arr

    if suffix == ".npy":
        arr = np.asarray(np.load(path), dtype=np.float32).reshape(-1, 3)
        return None, arr

    if suffix == ".target":
        # MPFB2 / MakeHuman sparse text format: `<vertex_idx> <dx> <dy> <dz>`
        idxs: list[int] = []
        deltas: list[tuple[float, float, float]] = []
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                idxs.append(int(parts[0]))
                deltas.append((float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                continue
        if not idxs:
            return np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float32)
        return np.asarray(idxs, dtype=np.int64), np.asarray(deltas, dtype=np.float32)

    raise ValueError(f"Unsupported morph file format: {path}")


class MorphBank:
    """Indexed collection of CC0 parametric morph targets with lazy sparse/dense delta evaluation."""

    def __init__(
        self,
        entries: Mapping[str, MorphEntry] | None = None,
        *,
        vertex_count: int = 0,
        source_dir: Path | None = None,
    ) -> None:
        self._entries: dict[str, MorphEntry] = dict(entries or {})
        self._deltas: dict[str, tuple[np.ndarray | None, np.ndarray]] = {}
        self.vertex_count: int = int(vertex_count)
        self.source_dir: Path | None = source_dir

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._entries

    def __getitem__(self, name: str) -> MorphEntry:
        return self._entries[name]

    @property
    def entries(self) -> dict[str, MorphEntry]:
        return self._entries

    def names(self) -> list[str]:
        return sorted(self._entries.keys())

    def categories(self) -> list[str]:
        """Return sorted distinct categories present in this morph bank."""
        return sorted({e.category for e in self._entries.values()})

    def category_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for e in self._entries.values():
            counts[e.category] = counts.get(e.category, 0) + 1
        return dict(sorted(counts.items()))

    def register_array(
        self,
        name: str,
        delta: np.ndarray,
        *,
        category: str | None = None,
        source: str = "memory",
        min_val: float = -1.0,
        max_val: float = 1.0,
        indices: np.ndarray | None = None,
        vertex_count: int | None = None,
    ) -> MorphEntry:
        """Register an in-memory dense or sparse morph delta array."""
        d_arr = np.asarray(delta, dtype=np.float32)
        if d_arr.ndim != 2 or d_arr.shape[1] != 3:
            raise ValueError(f"Morph '{name}' delta must have shape (N, 3), got {d_arr.shape}")
        idx_arr: np.ndarray | None = None
        if indices is not None:
            idx_arr = np.asarray(indices, dtype=np.int64).ravel()
            if idx_arr.size != len(d_arr):
                raise ValueError(f"Morph '{name}' indices length ({idx_arr.size}) != delta rows ({len(d_arr)})")
            vc = int(vertex_count) if vertex_count is not None else self.vertex_count
        else:
            vc = int(len(d_arr))
            if self.vertex_count == 0:
                self.vertex_count = vc

        cat = category if category is not None else classify_morph_category(name)
        entry = MorphEntry(
            name=name,
            category=cat,
            source=source,
            path=None,
            min_val=float(min_val),
            max_val=float(max_val),
            vertex_count=vc,
            is_delta_loaded=True,
        )
        self._entries[name] = entry
        self._deltas[name] = (idx_arr, d_arr)
        return entry

    @classmethod
    def from_arrays(
        cls,
        morph_dict: Mapping[str, np.ndarray],
        *,
        categories: Mapping[str, str] | None = None,
        bounds: Mapping[str, tuple[float, float]] | None = None,
        source: str = "memory",
        default_bounds: tuple[float, float] = (-1.0, 1.0),
    ) -> MorphBank:
        """Construct a `MorphBank` directly from a dict of `{name: (V, 3) delta}` arrays."""
        bank = cls()
        cats = categories or {}
        bnds = bounds or {}
        for name, arr in morph_dict.items():
            lo, hi = bnds.get(name, default_bounds)
            bank.register_array(
                name,
                arr,
                category=cats.get(name),
                source=source,
                min_val=lo,
                max_val=hi,
            )
        return bank

    @classmethod
    def discover_vitruvian_morphs(
        cls,
        vitruvian_dir: str | Path | None = None,
        *,
        include_l3: bool = True,
    ) -> MorphBank:
        """Index all CC0 Vitruvian morphs (`morphs/L2`, `morphs/L3`, plus `morphs.json` bounds).

        Reads real `.npz`/`.npy` files and `morphs.json` ranges without requiring Blender.
        Deltas remain lazily loaded on disk until `apply_morphs` or `get_delta` accesses them.
        """
        root = Path(vitruvian_dir).resolve() if vitruvian_dir is not None else _default_vitruvian_dir().resolve()
        morphs_dir = root / "morphs"
        if not morphs_dir.is_dir():
            raise FileNotFoundError(f"Vitruvian morphs directory not found: {morphs_dir}")

        # Infer canonical vertex count from L1/Default.npy when present (fast header read via mmap)
        vertex_count = 0
        default_npy = morphs_dir / "L1" / "Default.npy"
        if default_npy.is_file():
            try:
                arr = np.load(default_npy, mmap_mode="r")
                if arr.ndim == 2 and arr.shape[1] == 3:
                    vertex_count = int(arr.shape[0])
            except Exception:
                vertex_count = 0

        entries: dict[str, MorphEntry] = {}
        levels = ("L2", "L3") if include_l3 else ("L2",)
        for level in levels:
            lvl_dir = morphs_dir / level
            if not lvl_dir.is_dir():
                continue

            # Parse optional morphs.json for exact per-morph [min, max] bounds
            bounds_map: dict[str, tuple[float, float]] = {}
            meta_json = lvl_dir / "morphs.json"
            if meta_json.is_file():
                try:
                    meta_items = json.loads(meta_json.read_text(encoding="utf-8"))
                    if isinstance(meta_items, list):
                        for item in meta_items:
                            if isinstance(item, dict) and "morph" in item:
                                mname = str(item["morph"])
                                lo = float(item.get("min", 0.0))
                                hi = float(item.get("max", 1.0))
                                bounds_map[mname] = (lo, hi)
                except Exception:
                    pass

            for mf in sorted(lvl_dir.iterdir()):
                if not mf.is_file() or mf.suffix.lower() not in (".npz", ".npy"):
                    continue
                stem = mf.stem
                # Disambiguate rare L2/L3 stem collision if one ever occurred
                key = stem if stem not in entries else f"{level}_{stem}"
                lo, hi = bounds_map.get(stem, (0.0, 1.0))
                entries[key] = MorphEntry(
                    name=key,
                    category=classify_morph_category(stem, level=level),
                    source=f"vitruvian_cc0:{level}",
                    path=mf,
                    min_val=lo,
                    max_val=hi,
                    vertex_count=vertex_count,
                    is_delta_loaded=False,
                )

        return cls(entries=entries, vertex_count=vertex_count, source_dir=root)

    def add_mpfb2_targets(
        self,
        targets_dir: str | Path,
        *,
        vertex_count: int | None = None,
    ) -> int:
        """Optionally index MPFB2 `.target` / `.npz` / `.npy` morph targets from `targets_dir`."""
        root = Path(targets_dir).resolve()
        if not root.is_dir():
            return 0
        vc = int(vertex_count) if vertex_count is not None else self.vertex_count
        added = 0
        for tf in sorted(root.rglob("*")):
            if not tf.is_file() or tf.suffix.lower() not in (".target", ".npz", ".npy"):
                continue
            stem = tf.stem
            if stem in self._entries:
                continue
            self._entries[stem] = MorphEntry(
                name=stem,
                category=classify_morph_category(stem),
                source="mpfb2_targets",
                path=tf,
                min_val=-1.0,
                max_val=1.0,
                vertex_count=vc,
                is_delta_loaded=False,
            )
            added += 1
        return added

    def search(
        self,
        query: str | None = None,
        category: str | None = None,
    ) -> list[MorphEntry]:
        """Filter morph entries by optional case-insensitive substring `query` and/or `category`."""
        q = query.strip().lower() if query else None
        cat = category.strip().lower() if category else None
        results: list[MorphEntry] = []
        for name in sorted(self._entries.keys()):
            entry = self._entries[name]
            if cat is not None and entry.category.lower() != cat:
                continue
            if q is not None and q not in entry.name.lower() and q not in entry.category.lower():
                continue
            results.append(entry)
        return results

    def clamp_weights(
        self,
        weights: Mapping[str, float],
        *,
        strict: bool = False,
    ) -> dict[str, float]:
        """Clamp morph weights to each entry's `[min_val, max_val]` bounds."""
        out: dict[str, float] = {}
        for name, raw_val in weights.items():
            entry = self._entries.get(name)
            if entry is None:
                if strict:
                    raise KeyError(f"Unknown morph '{name}'")
                continue
            v = float(raw_val)
            if not np.isfinite(v):
                v = 0.0
            out[name] = float(np.clip(v, entry.min_val, entry.max_val))
        return out

    def _ensure_loaded(self, name: str) -> tuple[np.ndarray | None, np.ndarray]:
        if name in self._deltas:
            return self._deltas[name]
        entry = self._entries.get(name)
        if entry is None:
            raise KeyError(f"Unknown morph '{name}'")
        if entry.path is None or not entry.path.is_file():
            raise FileNotFoundError(f"Morph '{name}' has no readable file path: {entry.path}")
        idx, delta = _load_morph_file_delta(entry.path)
        if idx is None and entry.vertex_count == 0:
            entry.vertex_count = int(len(delta))
        entry.is_delta_loaded = True
        self._deltas[name] = (idx, delta)
        return idx, delta

    def get_dense_delta(self, name: str, vertex_count: int | None = None) -> np.ndarray:
        """Return a dense `(V, 3)` float32 delta array for morph `name`."""
        idx, delta = self._ensure_loaded(name)
        if idx is None:
            if vertex_count is not None and len(delta) != vertex_count:
                raise ValueError(f"Morph '{name}' has {len(delta)} verts, expected {vertex_count}")
            return delta.copy()
        vc = int(vertex_count or self._entries[name].vertex_count or self.vertex_count)
        if vc <= 0:
            vc = int(idx.max()) + 1 if len(idx) else 0
        dense = np.zeros((vc, 3), dtype=np.float32)
        if len(idx) > 0:
            if int(idx.max()) >= vc:
                raise ValueError(f"Morph '{name}' max index {int(idx.max())} >= vertex_count {vc}")
            dense[idx] = delta
        return dense

    def apply_morphs(
        self,
        base_verts: np.ndarray,
        weights: Mapping[str, float],
        *,
        clamp: bool = True,
    ) -> np.ndarray:
        """Apply weighted morph deltas to `base_verts` `(V, 3)`, returning a new float32 array."""
        base = np.asarray(base_verts, dtype=np.float64)
        if base.ndim != 2 or base.shape[1] != 3:
            raise ValueError(f"base_verts must have shape (V, 3), got {base.shape}")
        n_v = len(base)
        out = base.copy()

        eff_weights = self.clamp_weights(weights) if clamp else {
            k: float(v) for k, v in weights.items() if k in self._entries
        }
        for name, w in eff_weights.items():
            if abs(w) < 1e-8:
                continue
            idx, delta = self._ensure_loaded(name)
            if idx is None:
                if len(delta) != n_v:
                    raise ValueError(
                        f"Dense morph '{name}' vertex count {len(delta)} != base_verts {n_v}"
                    )
                out += w * delta.astype(np.float64, copy=False)
            else:
                if len(idx) == 0:
                    continue
                if int(idx.max()) >= n_v:
                    raise ValueError(
                        f"Sparse morph '{name}' max index {int(idx.max())} >= base_verts {n_v}"
                    )
                out[idx] += w * delta.astype(np.float64, copy=False)

        return out.astype(np.float32)

    def apply_morphs_with_masks(
        self,
        base_verts: np.ndarray,
        weights: Mapping[str, float],
        *,
        nail_vertex_indices: np.ndarray | list[int] | None = None,
        exclude_nails: bool = True,
        clamp: bool = True,
    ) -> tuple[np.ndarray, dict[str, list[str]]]:
        """Apply weighted morphs with regional exclusion & co-deformation tracking.

        - When `exclude_nails=True` and `nail_vertex_indices` are supplied, limb/hand/foot
          morphs (`arm`, `hand`, `leg`, `foot`) leave fingernail/toenail vertices undistorted
          unless the morph itself explicitly targets nails.
        - Returns `(deformed_verts, co_deformation_hooks)` flagging whether `"eyes"` or
          `"teeth"` submeshes require paired alignment (`fix_eye_elements` / `eye_attach_align`).
        """
        base = np.asarray(base_verts, dtype=np.float64)
        n_v = len(base)
        out = base.copy()
        nail_idx = (
            np.asarray(nail_vertex_indices, dtype=np.int64).ravel()
            if (exclude_nails and nail_vertex_indices is not None and len(nail_vertex_indices) > 0)
            else None
        )
        if nail_idx is not None:
            nail_idx = nail_idx[(nail_idx >= 0) & (nail_idx < n_v)]

        eff_weights = self.clamp_weights(weights) if clamp else {
            k: float(v) for k, v in weights.items() if k in self._entries
        }
        co_hooks: dict[str, list[str]] = {"eyes": [], "teeth": []}
        limb_cats = {"arm", "hand", "leg", "foot"}

        for name, w in eff_weights.items():
            if abs(w) < 1e-8:
                continue
            entry = self._entries[name]
            cat = entry.category.lower()
            if cat in ("eye", "brow"):
                co_hooks["eyes"].append(name)
            elif cat in ("mouth", "jaw", "chin"):
                co_hooks["teeth"].append(name)

            idx, delta = self._ensure_loaded(name)
            if idx is None:
                step = w * delta.astype(np.float64, copy=False)
                if nail_idx is not None and cat in limb_cats and "nail" not in name.lower():
                    step = step.copy()
                    step[nail_idx] = 0.0
                out += step
            else:
                if len(idx) == 0:
                    continue
                step_d = w * delta.astype(np.float64, copy=False)
                if nail_idx is not None and cat in limb_cats and "nail" not in name.lower():
                    keep = ~np.isin(idx, nail_idx)
                    out[idx[keep]] += step_d[keep]
                else:
                    out[idx] += step_d

        return out.astype(np.float32), co_hooks

    def save_preset_json(
        self,
        weights: Mapping[str, float],
        path: str | Path,
        *,
        clamp: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Save clamped morph weights to a UTF-8 JSON preset file."""
        eff = self.clamp_weights(weights) if clamp else {str(k): float(v) for k, v in weights.items()}
        return save_preset_json(eff, path, metadata=metadata)

    @staticmethod
    def load_preset_json(path: str | Path) -> dict[str, float]:
        """Load morph weights from a JSON preset file."""
        return load_preset_json(path)


def discover_vitruvian_morphs(
    vitruvian_dir: str | Path | None = None,
    *,
    include_l3: bool = True,
) -> MorphBank:
    """Module-level convenience wrapper around `MorphBank.discover_vitruvian_morphs`."""
    return MorphBank.discover_vitruvian_morphs(vitruvian_dir, include_l3=include_l3)


def save_preset_json(
    weights: Mapping[str, float],
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Serialize a morph weight preset dictionary to UTF-8 JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "version": 1,
        "weights": {str(k): float(v) for k, v in sorted(weights.items())},
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def load_preset_json(path: str | Path) -> dict[str, float]:
    """Deserialize morph weights from a JSON preset file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "weights" in raw and isinstance(raw["weights"], dict):
        return {str(k): float(v) for k, v in raw["weights"].items()}
    if isinstance(raw, dict):
        return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    raise ValueError(f"Unrecognized morph preset JSON structure in {path}")

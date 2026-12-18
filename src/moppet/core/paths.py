"""Path discovery for moppet assets, Blender, shared local models, and sibling engines."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def package_root() -> Path:
    """Return the moppet repository root (parent of src/)."""
    return Path(__file__).resolve().parents[3]


def workspace_root() -> Path:
    """Return the parent model-workflow folder containing sibling tools."""
    return package_root().parent


def blender_scripts_dir() -> Path:
    return package_root() / "blender"


def assets_dir() -> Path:
    return package_root() / "assets"


def find_blender() -> Path | None:
    """Locate Blender executable (env MOPPET_BLENDER -> PATH -> standard Windows/macOS/Linux dirs)."""
    env = os.environ.get("MOPPET_BLENDER") or os.environ.get("BLENDER_BIN")
    if env and Path(env).exists():
        return Path(env)

    on_path = shutil.which("blender")
    if on_path:
        return Path(on_path)

    win_base = Path(r"C:\Program Files\Blender Foundation")
    if win_base.exists():
        candidates = sorted(win_base.glob("Blender */blender.exe"), reverse=True)
        if candidates:
            return candidates[0]

    for p in (
        Path("/Applications/Blender.app/Contents/MacOS/Blender"),
        Path("/usr/bin/blender"),
        Path("/usr/local/bin/blender"),
    ):
        if p.exists():
            return p
    return None


def find_angelo() -> Path | None:
    """Locate Angelo (agentic Blender 5.3 build) executable if installed."""
    env = os.environ.get("MOPPET_ANGELO") or os.environ.get("ANGELO_BIN")
    if env and Path(env).exists():
        return Path(env)

    on_path = shutil.which("Angelo") or shutil.which("angelo")
    if on_path:
        return Path(on_path)

    win_local = Path.home() / "AppData" / "Local" / "Programs" / "Angelo" / "Angelo.exe"
    if win_local.exists():
        return win_local
    return None


def find_shared_models_dir() -> Path | None:
    """Locate local ComfyUI shared models directory if present (read-only)."""
    env = os.environ.get("MOPPET_MODELS_DIR")
    if env and Path(env).exists():
        return Path(env)

    home = Path.home()
    candidates = [
        home / "AppData/Local/Comfy-Desktop/ComfyUI-Shared/models",
        home / ".cache/huggingface/hub",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def find_marigold_model(name: str) -> str:
    """Return local cached path for marigold-normals-v1-1 / marigold-iid-appearance-v1-1 if present, else HF id."""
    shared = find_shared_models_dir()
    if shared is not None:
        local = shared / "diffusers" / name
        if local.exists():
            return str(local)
    return f"prs-eth/{name}"


def find_jolteon_gpu() -> Path | None:
    p = workspace_root() / "jolteon/target-gpu/release/jolteon.exe"
    if p.exists():
        return p
    p_cpu = workspace_root() / "jolteon/target/release/jolteon.exe"
    return p_cpu if p_cpu.exists() else None


def find_mediapipe_face_model() -> Path | None:
    """Locate MediaPipe FaceLandmarker .task asset in moppet/assets/ or MOPPET_MP_MODEL."""
    env = os.environ.get("MOPPET_MP_MODEL")
    if env and Path(env).exists():
        return Path(env)
    p = assets_dir() / "face_landmarker.task"
    return p if p.exists() else None


def find_direct3d_v3_models() -> dict[str, Path]:
    """Discover local Comfy-Org/Direct3D-v3 weights (DINOv3 ViT-H + 512/1024/1536 stages) in shared models."""
    shared = find_shared_models_dir()
    if shared is None:
        return {}
    found: dict[str, Path] = {}
    clip_vision = shared / "clip_vision" / "dino_v3_vit_h_bf16.safetensors"
    if clip_vision.exists():
        found["clip_vision"] = clip_vision
    diff_dir = shared / "diffusion_models"
    if diff_dir.exists():
        for res in ("512", "1024", "1536"):
            for fname in (
                f"direct3d_v3_1.1_{res}_int8_convrot.safetensors",
                f"direct3d_v3_1.1_{res}_bf16.safetensors",
                f"direct3d_v3_{res}_int8_convrot.safetensors",
                f"direct3d_v3_{res}_fp16.safetensors",
            ):
                cand = diff_dir / fname
                if cand.exists():
                    found[f"stage_{res}"] = cand
                    break
    return found


def find_workbench_dir() -> Path | None:
    p = workspace_root() / "Workbench"
    return p if p.exists() else None


_VITRUVIAN_CC0_TRACKED_PNGS: tuple[str, ...] = (
    "Sclera_Color.1005.png",
    "Iris_Color.1007.png",
    "Light_Skin_Color.1001.png",
    "Light_Skin_Color.1002.png",
    "Light_Skin_Color.1003.png",
    "Light_Skin_Color.1004.png",
    "Dark_Skin_Color.1001.png",
    "Dark_Skin_Color.1002.png",
    "Dark_Skin_Color.1003.png",
    "Dark_Skin_Color.1004.png",
    "Skin_Height.1001.png",
    "Skin_Height.1002.png",
    "Skin_Height.1003.png",
    "Skin_Height.1004.png",
    "Skin_Age_Height.1001.png",
    "Skin_Age_Height.1002.png",
    "Skin_Age_Height.1003.png",
    "Skin_Age_Height.1004.png",
    "Skin_Roughness.1001.png",
    "Skin_Roughness.1002.png",
    "Skin_Roughness.1003.png",
    "Skin_Roughness.1004.png",
)
_VITRUVIAN_CC0_CORE_MARKERS: tuple[str, ...] = ("Sclera_Color.1005.png", "Light_Skin_Color.1001.png")
_VITRUVIAN_DISABLE_VALUES: frozenset[str] = frozenset({"0", "none", "off", "disable", "disabled"})
_FILE_SHA256_CACHE: dict[tuple[str, int, int], str] = {}


def _sha256_file_cached(path: Path) -> str:
    st = path.stat()
    key = (str(path), int(st.st_mtime_ns), int(st.st_size))
    hit = _FILE_SHA256_CACHE.get(key)
    if hit is not None:
        return hit
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _FILE_SHA256_CACHE[key] = digest
    return digest


def _validate_vitruvian_cc0_dir(cand: Path) -> Path | None:
    """Validate that `cand` (or its parent if pointing to `textures/4K_png`) contains non-empty CC0 PNG maps."""
    if not cand.exists() or not cand.is_dir():
        return None
    if (cand / "textures" / "4K_png").is_dir():
        base = cand
    elif cand.name == "4K_png" and cand.parent.name == "textures":
        base = cand.parents[1]
    else:
        return None
    png_dir = base / "textures" / "4K_png"
    for marker in _VITRUVIAN_CC0_CORE_MARKERS:
        mp = png_dir / marker
        if mp.is_file() and mp.stat().st_size > 0:
            return base
    return None


def resolve_vitruvian_cc0_provenance(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Hermetically locate and hash `.cache/vitruvian_cc0` without unbounded filesystem walks.

    Bounded search order:
      1. `MOPPET_VITRUVIAN_DIR` environment variable (validated; raises `FileNotFoundError` if invalid,
         or returns explicit `source="disabled"` when set to `disable`/`none`/`off`/`0`).
      2. `<package_root>/.cache/vitruvian_cc0`.
      3. Linked git worktree `commondir` parent `/.cache/vitruvian_cc0`.

    Never walks arbitrary ancestor or sibling directories.
    """
    src_env = os.environ if env is None else env
    raw_env = str(src_env.get("MOPPET_VITRUVIAN_DIR", "")).strip()
    resolved: Path | None = None
    source = "missing"

    if raw_env:
        if raw_env.lower() in _VITRUVIAN_DISABLE_VALUES:
            return {
                "found": False,
                "source": "disabled",
                "resolved_dir": None,
                "png_dir": None,
                "files": {},
                "bundle_sha256": "disabled",
            }
        p_env = Path(raw_env).expanduser()
        hit = _validate_vitruvian_cc0_dir(p_env)
        if hit is None:
            raise FileNotFoundError(
                "MOPPET_VITRUVIAN_DIR does not point to a valid Vitruvian CC0 asset root "
                f"(expected textures/4K_png with Sclera_Color.1005.png or Light_Skin_Color.1001.png): {raw_env}"
            )
        resolved = hit.resolve()
        source = "env"
    else:
        root = package_root()
        local_cand = root / ".cache" / "vitruvian_cc0"
        hit_local = _validate_vitruvian_cc0_dir(local_cand)
        if hit_local is not None:
            resolved = hit_local.resolve()
            source = "package_root"
        else:
            # Resolve linked git worktree `.git` pointer file strictly via its own `commondir`.
            dot_git = root / ".git"
            if dot_git.is_file():
                try:
                    first_line = dot_git.read_text(encoding="utf-8", errors="ignore").splitlines()[0].strip()
                    if first_line.lower().startswith("gitdir:"):
                        raw_gd = first_line.split(":", 1)[1].strip()
                        gd = Path(raw_gd)
                        if not gd.is_absolute():
                            gd = (root / gd).resolve()
                        commondir_f = gd / "commondir"
                        if commondir_f.is_file():
                            cd_raw = commondir_f.read_text(encoding="utf-8", errors="ignore").strip()
                            common_git = (gd / cd_raw).resolve() if not Path(cd_raw).is_absolute() else Path(cd_raw)
                            hit_wt = _validate_vitruvian_cc0_dir(common_git.parent / ".cache" / "vitruvian_cc0")
                            if hit_wt is not None:
                                resolved = hit_wt.resolve()
                                source = "git_commondir"
                except (OSError, IndexError):
                    pass

    if resolved is None:
        return {
            "found": False,
            "source": "missing",
            "resolved_dir": None,
            "png_dir": None,
            "files": {},
            "bundle_sha256": "missing",
        }

    png_dir = resolved / "textures" / "4K_png"
    files: dict[str, str] = {}
    for fname in _VITRUVIAN_CC0_TRACKED_PNGS:
        fp = png_dir / fname
        if fp.is_file() and fp.stat().st_size > 0:
            files[fname] = _sha256_file_cached(fp)

    bundle_payload = json.dumps({"source": source, "files": files}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    bundle_sha = hashlib.sha256(bundle_payload).hexdigest()
    return {
        "found": True,
        "source": source,
        "resolved_dir": str(resolved),
        "png_dir": str(png_dir),
        "files": files,
        "bundle_sha256": bundle_sha,
    }


def find_vitruvian_cc0_dir(env: Mapping[str, str] | None = None) -> Path | None:
    """Return the validated Vitruvian CC0 asset root if found, or `None` when absent/disabled."""
    prov = resolve_vitruvian_cc0_provenance(env=env)
    return Path(prov["resolved_dir"]) if prov["found"] and prov["resolved_dir"] else None

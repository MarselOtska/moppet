"""Record the hardware, software and commit a benchmark ran on."""

from __future__ import annotations

import hashlib
import importlib
import os
import platform
import subprocess
import sys
from pathlib import Path

from moppet.core.paths import find_blender, package_root

_PACKAGES = ("numpy", "scipy", "cv2", "torch", "PIL", "pydantic")


def _run(cmd: list[str], cwd: Path | None = None, timeout: float = 60.0, strip: bool = True) -> str:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout).stdout
        return out.strip() if strip else out
    except (OSError, subprocess.SubprocessError):
        return ""


def _gpu() -> dict:
    out = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    info: dict = {"nvidia_smi": out or None}
    try:
        import torch

        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        info["torch_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["device_name"] = torch.cuda.get_device_name(0)
            info["total_memory_mb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**20)
            info["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
            info["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
    except ImportError:
        info["torch_cuda_available"] = None
    return info


def _blender() -> dict:
    exe = find_blender()
    if exe is None:
        return {"path": None, "version": None}
    first = (_run([str(exe), "--version"]).splitlines() or [""])[0]
    return {"path": str(exe), "version": first}


SOURCE_DIRS = ("src", "blender")
_CODE_SUFFIXES = {".py", ".cu", ".cuh", ".c", ".cpp", ".h", ".rs", ".js", ".wgsl", ".glsl"}


def code_state(root: Path | str, *, source_dirs: tuple[str, ...] = SOURCE_DIRS) -> dict:
    """Which code a run used: the commit, source files that differ from it, and a hash of every source file.

    ``modified_tracked`` lists tracked files under ``source_dirs`` with uncommitted changes and
    ``untracked`` lists new files there; outputs and notes elsewhere in the checkout are ignored.
    """
    root = Path(root)
    lines = _run(["git", "status", "--porcelain", "--untracked-files=all", "--", *source_dirs], cwd=root, strip=False).splitlines()
    modified, untracked = [], []
    for line in lines:
        if len(line) < 4:
            continue
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        (untracked if line.startswith("??") else modified).append(path)
    files: dict[str, str] = {}
    for d in source_dirs:
        base = root / d
        if not base.is_dir():
            continue
        for f in sorted(base.rglob("*")):
            if f.is_file() and f.suffix in _CODE_SUFFIXES and "__pycache__" not in f.parts:
                files[f.relative_to(root).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    digest = hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(files.items())).encode("utf-8")).hexdigest()
    return {
        "root": str(root),
        "commit": _run(["git", "rev-parse", "HEAD"], cwd=root) or None,
        "modified_tracked": sorted(modified),
        "untracked": sorted(untracked),
        "files_sha256": files,
        "digest": digest,
    }


def changed_files(before: dict, after: dict) -> list[str]:
    """Source files whose content differs between two ``code_state`` records (edited, added or removed)."""
    a, b = before["files_sha256"], after["files_sha256"]
    return sorted(f for f in set(a) | set(b) if a.get(f) != b.get(f))


def require_clean_code(state: dict, *, allow_dirty: bool = False) -> None:
    """Refuse to run on source that the commit does not describe: modified tracked files or new uncommitted ones."""
    changed = list(state["modified_tracked"]) + list(state["untracked"])
    if changed and not allow_dirty:
        raise RuntimeError("source files have uncommitted changes, so the commit does not describe the code: " + ", ".join(changed))


def _git(root: Path) -> dict:
    code = code_state(root)
    return {
        "commit": _run(["git", "rev-parse", "HEAD"], cwd=root),
        "branch": _run(["git", "branch", "--show-current"], cwd=root),
        "dirty": bool(_run(["git", "status", "--porcelain"], cwd=root)),
        "source_modified": code["modified_tracked"],
        "source_untracked": code["untracked"],
        "source_digest": code["digest"],
    }


def collect_environment() -> dict:
    packages: dict[str, str | None] = {}
    for name in _PACKAGES:
        try:
            packages[name] = getattr(importlib.import_module(name), "__version__", "unknown")
        except ImportError:
            packages[name] = None
    root = package_root()
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "packages": packages,
        "gpu": _gpu(),
        "blender": _blender(),
        "git": _git(root),
        "package_root": str(root),
    }

"""Loader for the optional pure-Rust `moppet_core` cdylib (loaded via ctypes).

Zero PyO3/C-extension ABI coupling: the same compiled shared library works across
moppet's venv (Python 3.12+), system Python, and Blender's embedded Python.
All callers must gracefully fall back to pure NumPy when the library is absent.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

from moppet.core.paths import package_root

EXPECTED_ABI_VERSION = 1

_CACHED_LOADED = False
_CACHED_LIB: ctypes.CDLL | None = None
_CACHED_PATH: Path | None = None


def _platform_lib_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("moppet_core.dll",)
    if sys.platform == "darwin":
        return ("libmoppet_core.dylib",)
    return ("libmoppet_core.so",)


def candidate_lib_paths() -> list[Path]:
    """Return ordered candidate locations for the compiled `moppet_core` shared library."""
    paths: list[Path] = []
    env_override = os.environ.get("MOPPET_RUST_LIB")
    if env_override:
        paths.append(Path(env_override))

    crate_target = package_root() / "rust" / "moppet_core" / "target"
    for profile in ("release", "debug"):
        for name in _platform_lib_names():
            paths.append(crate_target / profile / name)
    return paths


def rust_lib_path() -> Path | None:
    """Return the first existing `moppet_core` shared library path, or None."""
    if _CACHED_LOADED and _CACHED_PATH is not None:
        return _CACHED_PATH
    for p in candidate_lib_paths():
        if p.is_file():
            return p
    return None


def load_rust_lib() -> ctypes.CDLL | None:
    """Load and ABI-verify `moppet_core`, returning None if unavailable or incompatible."""
    global _CACHED_LOADED, _CACHED_LIB, _CACHED_PATH
    if _CACHED_LOADED:
        return _CACHED_LIB

    _CACHED_LOADED = True
    if os.environ.get("MOPPET_DISABLE_RUST", "").strip().lower() in ("1", "true", "yes"):
        _CACHED_LIB = None
        _CACHED_PATH = None
        return None

    for path in candidate_lib_paths():
        if not path.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            abi_fn = lib.moppet_core_abi_version
            abi_fn.argtypes = []
            abi_fn.restype = ctypes.c_uint32
            if int(abi_fn()) != EXPECTED_ABI_VERSION:
                continue
            _CACHED_LIB = lib
            _CACHED_PATH = path
            return lib
        except OSError:
            continue

    _CACHED_LIB = None
    _CACHED_PATH = None
    return None


def is_rust_available() -> bool:
    """Return True if the compiled Rust `moppet_core` shared library loaded cleanly."""
    return load_rust_lib() is not None


def rust_status() -> dict[str, object]:
    """Return a JSON-serializable summary of `moppet_core` shared-library status."""
    lib = load_rust_lib()
    return {
        "loaded": lib is not None,
        "abi_version": EXPECTED_ABI_VERSION if lib is not None else None,
        "lib_path": str(_CACHED_PATH) if _CACHED_PATH is not None else None,
    }


def reset_cache() -> None:
    """Clear the cached CDLL handle (useful for testing fallback vs native paths)."""
    global _CACHED_LOADED, _CACHED_LIB, _CACHED_PATH
    _CACHED_LOADED = False
    _CACHED_LIB = None
    _CACHED_PATH = None

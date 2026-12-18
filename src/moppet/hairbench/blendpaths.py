"""External files a .blend refers to. A mirrored .blend is copied byte for byte, so a texture or library it
names by absolute path is still read from the original location; this lists such references."""

from __future__ import annotations

import json
import ntpath
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

from moppet.core.paths import find_blender, package_root

SCRIPT = Path("benchmarks") / "hair" / "fixtures" / "blender_list_file_references.py"


def blend_file_references(blend: Path | str, *, timeout_s: int = 600) -> list[dict]:
    """Every file path stored in ``blend`` (images, libraries, caches, ...), with its absolute form and whether the data is packed."""
    blender = find_blender()
    if blender is None:
        raise RuntimeError("Blender not found")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "refs.json"
        proc = subprocess.run(
            [str(blender), "-b", "--factory-startup", str(blend), "--python-exit-code", "1", "--python", str(package_root() / SCRIPT), "--", str(out)],
            capture_output=True, text=True, timeout=timeout_s,
        )
        if proc.returncode != 0 or not out.is_file():
            raise RuntimeError(f"could not list the file references of {blend}:\n" + proc.stdout[-1500:] + proc.stderr[-1500:])
        refs = json.loads(out.read_text(encoding="utf-8"))
    for r in refs:
        r["abspath"] = os.path.normpath(r["abspath"])            # Blender keeps "dir/../.." as written
    return refs


def references_outside(refs: Sequence[dict], allowed_roots: Sequence[Path | str]) -> list[dict]:
    """The references whose data is not packed into the .blend and whose file lies outside ``allowed_roots``."""
    roots = [os.path.normcase(ntpath.normpath(str(r).replace("/", "\\"))).rstrip("\\") for r in allowed_roots]
    out = []
    for r in refs:
        if r.get("packed"):
            continue
        norm = os.path.normcase(ntpath.normpath(str(r["abspath"]).replace("/", "\\"))).rstrip("\\")
        if not any(norm == root or norm.startswith(root + "\\") for root in roots):
            out.append(r)
    return out

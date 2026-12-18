"""Freeze the legacy hair baselines into this checkout.

The baselines were produced by per-run scripts stored under the live project's ``out/`` folder, with
absolute paths to that folder, to a ComfyUI input folder and to another tool's private folder. Freezing
mirrors each script, every input it reads and the stored outputs of the original run, so that

* a replay reads only frozen, hashed inputs and writes only inside this checkout;
* the stored outputs of the original run survive later reruns in the live folder.

Layout inside the checkout (all git-ignored; the manifest with the hashes is what gets committed)::

    out/...                                      mirror of the live ``out/`` inputs and driver scripts
    out/_external/<name>/...                     mirror of inputs that live outside the project
    benchmarks/hair/data/stored_baseline/<run>/  the original run's stored outputs
"""

from __future__ import annotations

import ntpath
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from moppet.hairbench.mirror import (
    DEFAULT_MAX_DIR_BYTES,
    TEXT_SUFFIXES,
    PrefixMap,
    dynamic_path_constructs,
    mirror_closure,
    unmapped_absolute_paths,
    verify_mirror,
)

STORED_BASELINE_REL = Path("benchmarks") / "hair" / "data" / "stored_baseline"
EXTERNAL_REL = Path("out") / "_external"


@dataclass
class FreezePlan:
    prefix_map: PrefixMap
    seeds: list[Path]
    runs: dict[str, dict] = field(default_factory=dict)


def build_freeze_plan(spec: dict, worktree_root: Path | str) -> FreezePlan:
    wt = Path(worktree_root)
    live = Path(spec["live_root"])
    pairs: list[tuple[Path, Path]] = [(live, wt)]
    for name, root in spec.get("external_roots", {}).items():
        pairs.append((Path(root), wt / EXTERNAL_REL / name))
    seeds: list[Path] = []
    runs: dict[str, dict] = {}
    for run_name, run in spec["runs"].items():
        stored_src = live / run["output_dir"]
        stored_dst = wt / STORED_BASELINE_REL / run_name
        pairs.append((stored_src, stored_dst))
        seeds.append(live / run["driver"])
        seeds.extend(live / rel for rel in run.get("inputs", []))
        seeds.extend(Path(p) for p in run.get("external_inputs", []))
        seeds.append(stored_src)
        runs[run_name] = {
            "driver": str(wt / run["driver"]),
            "argv": list(run.get("argv", [])),
            "output_dir": str(wt / run["output_dir"]),
            "stored_baseline_dir": str(stored_dst),
        }
    unique = list(dict.fromkeys(seeds))
    return FreezePlan(prefix_map=PrefixMap(pairs), seeds=unique, runs=runs)


def scan_mirrored_text(mirror: dict, worktree_root: Path | str, allowed_outside_paths: Sequence[str] = ()) -> dict:
    """Look in every mirrored script and config for paths that lead outside ``worktree_root``.

    ``allowed_outside_paths`` are outside locations the benchmark specification accepts by name (an
    installed tool, for example); they are reported separately and do not fail the freeze.
    """
    wt = Path(worktree_root)
    allowed = [os.path.normcase(ntpath.normpath(str(a).replace("/", "\\"))).rstrip("\\") for a in allowed_outside_paths]
    leaks: dict[str, list[str]] = {}
    allowed_found: dict[str, str] = {}
    dynamic: dict[str, list[list]] = {}
    for e in mirror["files"]:
        dst = Path(e["dst"])
        if dst.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            text = dst.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        outside = []
        for shown in unmapped_absolute_paths(text, [wt]):
            norm = os.path.normcase(ntpath.normpath(shown.replace("/", "\\"))).rstrip("\\")
            if any(norm == a or norm.startswith(a + "\\") for a in allowed):
                allowed_found.setdefault(norm, shown)
            else:
                outside.append(shown)
        if outside:
            leaks[str(dst)] = outside
        if dst.suffix.lower() == ".py":
            lines = dynamic_path_constructs(text)
            if lines:
                dynamic[str(dst)] = [[n, line] for n, line in lines]
    return {"unmapped_absolute_paths": leaks, "allowed_outside_paths_found": sorted(allowed_found.values()), "dynamic_path_constructs": dynamic}


def freeze_failures(manifest: dict) -> list[str]:
    """Everything that makes a freeze unusable: hash problems and paths that lead outside the mirror."""
    out = [f"{p['kind']}: {p['path']}" for p in manifest["problems"]]
    out += [f"{Path(f).name} names a path outside the mirror: {p}" for f, paths in manifest["unmapped_absolute_paths"].items() for p in paths]
    return out


def run_freeze(spec: dict, worktree_root: Path | str, *, max_dir_bytes: int = DEFAULT_MAX_DIR_BYTES) -> dict:
    wt = Path(worktree_root)
    plan = build_freeze_plan(spec, wt)
    mirror = mirror_closure(plan.seeds, plan.prefix_map, max_dir_bytes=max_dir_bytes)
    return {
        "spec": spec,
        "worktree_root": str(wt),
        "runs": plan.runs,
        "mirror": mirror,
        **scan_mirrored_text(mirror, wt, spec.get("allowed_outside_paths", ())),
        "problems": verify_mirror(mirror),
    }

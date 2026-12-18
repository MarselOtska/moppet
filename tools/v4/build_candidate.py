"""Plan V4: build a candidate from a golden family's ingest/base outputs into a v4 working directory.

The production builders (tools/build_rex_*.py) delete and rewrite their golden directory; Plan V4
forbids running them. This tool copies the stages before `--from-stage` out of a golden family
(read-only), rewrites absolute paths in the copied JSON manifests to the new directory, then runs the
remaining stages and the runtime LOD chain there.

    python tools/v4/build_candidate.py --family rex_thorbo_ni_v2 --out quality/aaa2027/v4/A02/candidates/c01 \
        [--from-stage fit_face] [--set face.some_key=value ...]

Refuses any output directory inside quality/aaa2027/golden-assets/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

GOLDEN = (ROOT / "quality/aaa2027/golden-assets").resolve()
STAGES = ["ingest", "base", "fit_face", "skin"]
STAGE_DIRS = {"ingest": "00_ingest", "base": "01_base", "fit_face": "02_face", "skin": "03_skin"}


def _parse_value(s: str):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return s


def main() -> int:
    ap = argparse.ArgumentParser()
    srcg = ap.add_mutually_exclusive_group(required=True)
    srcg.add_argument("--family", help="golden family under quality/aaa2027/golden-assets")
    srcg.add_argument("--source", type=Path, help="any other moppet project directory (read-only)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--from-stage", default="fit_face", choices=[*STAGES[1:], "lod"],
                    help="first stage to rebuild; 'lod' copies every stage and re-exports only the runtime LOD chain")
    ap.add_argument("--set", action="append", default=[], help="recipe override section.key=json_value")
    ap.add_argument("--no-lod", action="store_true")
    ap.add_argument("--pipe", choices=("standard", "deterministic"), default="deterministic",
                    help="face-fit pipe (README, Pipes); candidates default to deterministic so they can be compared")
    a = ap.parse_args()

    if a.family:
        src = (GOLDEN / a.family).resolve()
    else:
        src = (a.source if a.source.is_absolute() else ROOT / a.source).resolve()
    out = (a.out if a.out.is_absolute() else ROOT / a.out).resolve()
    if out == GOLDEN or GOLDEN in out.parents:
        raise SystemExit(f"refusing to build inside golden-assets: {out}")
    if out == src or src in out.parents:
        raise SystemExit(f"refusing to build inside the source project: {out}")
    if not (src / "recipe.json").is_file():
        raise SystemExit(f"no recipe.json in {src}")
    if out.exists():
        raise SystemExit(f"output exists, choose a new candidate directory: {out}")
    out.mkdir(parents=True)

    first = len(STAGES) if a.from_stage == "lod" else STAGES.index(a.from_stage)
    if a.from_stage == "lod" and a.no_lod:
        raise SystemExit("--from-stage lod with --no-lod builds nothing")
    keep = STAGES[:first]
    for st in keep:
        shutil.copytree(src / STAGE_DIRS[st], out / STAGE_DIRS[st])
    shutil.copy2(src / "recipe.json", out / "recipe.json")
    # JSON text holds Windows paths escaped (C:\\Users), raw, or with forward slashes.
    pairs = [(str(src).replace("\\", "\\\\"), str(out).replace("\\", "\\\\")), (str(src), str(out)),
             (str(src).replace("\\", "/"), str(out).replace("\\", "/"))]
    variants = {v for v, _ in pairs}
    rewritten = 0
    for p in {out / "recipe.json", *out.rglob("*.json")}:
        t = p.read_text(encoding="utf-8")
        t2 = t
        for v, w in pairs:
            t2 = t2.replace(v, w)
        if t2 != t:
            p.write_text(t2, encoding="utf-8")
            rewritten += 1
    leftover = [str(p) for p in out.rglob("*.json") if any(v in p.read_text(encoding="utf-8") for v in variants)]
    if leftover:
        raise SystemExit(f"source paths remain in {leftover[:3]}")

    recipe = json.loads((out / "recipe.json").read_text(encoding="utf-8"))
    recipe["name"] = out.name
    for kv in a.set:
        key, val = kv.split("=", 1)
        sec, k = key.split(".", 1)
        recipe.setdefault(sec, {})[k] = _parse_value(val)
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")

    from moppet.pipeline import MoppetProject, set_fit_pipe

    set_fit_pipe(a.pipe)

    proj = MoppetProject(out)
    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    for st in STAGES[first:]:
        ts = time.perf_counter()
        print(f"=== stage {st} ===", flush=True)
        proj.run_stage(st)
        timings[st] = round(time.perf_counter() - ts, 2)
    if not a.no_lod:
        from moppet.export.aaa2027_packager import export_runtime_lod_chain

        ts = time.perf_counter()
        export_runtime_lod_chain(out / "03_skin" / "skin_baked.blend", out / "runtime", prefix="hero",
                                 material_extras_json=out / "03_skin" / "material_extras.json")
        timings["lod_chain"] = round(time.perf_counter() - ts, 2)
    timings["total_s"] = round(time.perf_counter() - t0, 2)
    summary = {"family": a.family, "source": str(src), "from_stage": a.from_stage, "copied_stages": keep, "json_rewritten": rewritten,
               "overrides": a.set, "pipe": a.pipe, "timings_s": timings}
    (out / "candidate_build.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

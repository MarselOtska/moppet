"""Goal 03 evidence script (analysis only, not library code, no unit tests): where the roots of runs sit (on the
scalp, on a vertex the base topology labels ear) and how much hair covers the visible ear per view. Writes
benchmarks/hair/runs/clean-g5ear-r1/root_report.json.

Run from the checkout root with PYTHONPATH=src:
    python benchmarks/hair/scripts/root_and_ear_report.py clean-g0-r1 clean-g5ear-r1"""
import json, sys
from pathlib import Path
import numpy as np
from moppet.hair.groom import load_groom, root_report
from moppet.hair.pipeline_v3 import GroomReconstructionConfig, load_base_topology_ear_label, prepare_fit_inputs
from moppet.hairbench.cases import load_case

root = Path(".").resolve()
out = {}
for case_name in ("vela_4v", "rex_4v"):
    case = load_case(f"benchmarks/hair/manifests/cases/{case_name}.json")
    fit = [v for v, d in case["views"].items() if d["split"] == "fit"]
    inp, verts, faces, scalp, _, _ = prepare_fit_inputs(case, fit, GroomReconstructionConfig(), root=root, log=lambda s: None)
    label = load_base_topology_ear_label(len(verts), root=root)
    for run in sys.argv[1:]:
        stem = Path(f"benchmarks/hair/runs/{run}/{case_name}/groom")
        if not stem.with_suffix(".npz").exists():
            continue
        g = load_groom(stem)
        for what, roots in (("strand roots", g.strands[:, 0]), ("guide roots", g.guide_roots)):
            rep = root_report(roots, scalp.scalp_verts_world, scalp.scalp_faces, head_verts=verts, forbidden_vertex_mask=label)
            out[f"{case_name} {run} {what}"] = rep
            print(f"{case_name:8s} {run:18s} {what:12s} n={rep['n_roots']:6d} detached={rep['detached_roots']} max {rep['distance_mm']['max']:.4f} mm  on ear label: {rep['roots_on_forbidden_region']}")
        m = json.load(open(f"benchmarks/hair/runs/{run}/{case_name}/metrics.json"))
        ear = {v: (r["masks"]["ear_false_hair"]["num"], r["masks"]["ear_false_hair"]["den"]) for v, r in m["per_view"].items() if r["masks"].get("ear_false_hair", {}).get("den")}
        print("            hair on the visible ear, px / visible ear px:", {v[:12]: f"{int(a)}/{int(b)}" for v, (a, b) in ear.items()})
        out[f"{case_name} {run} hair on visible ear"] = {v: {"hair_px": a, "ear_px": b} for v, (a, b) in ear.items()}
        if "ear_label" in (g.meta or {}):
            print("            ear label info:", g.meta["ear_label"])
Path("benchmarks/hair/runs/clean-g5ear-r1/root_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

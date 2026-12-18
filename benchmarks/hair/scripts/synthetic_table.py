"""Goal 03 evidence script (analysis only, not library code, no unit tests): a synthetic case's depth, silhouette,
IoU and radial-extent summaries for baseline repeats against candidate runs.

Run from the checkout root with PYTHONPATH=src:
    python benchmarks/hair/scripts/synthetic_table.py synth_rex_g0 clean-g0-r1 clean-g0-r2 clean-g0-r3 -- clean-g4air8-r1
"(above)"/"(below)" only says a single run lies outside the range of the repeats; a fourth identical run does
that about half the time (HAIR_GOAL_LEDGER.md, /goal 03 identical_input_repeat)."""
import json, sys
import numpy as np
case = sys.argv[1]
rest = sys.argv[2:]
base_ids, cand_ids = rest[:rest.index("--")], rest[rest.index("--") + 1:]
load = lambda r: json.load(open(f"benchmarks/hair/runs/{r}/{case}/metrics.json"))
def rows(m):
    out = {}
    for split in ("fit", "dev_validation"):
        views = m["summary"][split]["views"]
        pv = m["per_view"]
        iou = [pv[v]["masks"]["hair_iou"]["value"] for v in views]
        dmed = [pv[v]["depth"]["median_abs_mm"] for v in views if "depth" in pv[v]]
        dp95 = [pv[v]["depth"]["p95_abs_mm"] for v in views if "depth" in pv[v]]
        dsgn = [pv[v]["depth"]["mean_signed_mm"] for v in views if "depth" in pv[v]]
        sil = [pv[v]["silhouette"]["p95_abs_mm"] for v in views]
        out[split] = {"n": len(views), "iou_mean": np.mean(iou), "iou_worst": np.min(iou), "worst_view": views[int(np.argmin(iou))],
                      "depth_median_mm": np.mean(dmed), "depth_median_worst_mm": np.max(dmed), "depth_p95_mm": np.mean(dp95), "depth_signed_mm": np.mean(dsgn), "sil_p95_worst_mm": np.max(sil)}
    out["extent"] = {z: (r["mean_signed_mm"], r["mean_abs_mm"], r["n_bins"]) for z, r in m["extent"]["zones"].items()}
    out["extent_all"] = (m["extent"]["all"]["mean_signed_mm"], m["extent"]["all"]["mean_abs_mm"])
    return out
base = [rows(load(r)) for r in base_ids]
cands = {r: rows(load(r)) for r in cand_ids}
keys = ("iou_mean", "iou_worst", "depth_median_mm", "depth_median_worst_mm", "depth_p95_mm", "depth_signed_mm", "sil_p95_worst_mm")
for split in ("fit", "dev_validation"):
    print(f"== {case} {split} (n={base[0][split]['n']} views)")
    for k in keys:
        b = [x[split][k] for x in base]
        line = f"   {k:24s} baseline {min(b):8.3f} .. {max(b):8.3f}"
        for r, c in cands.items():
            x = c[split][k]
            flag = "" if min(b) <= x <= max(b) else (" (below)" if x < min(b) else " (above)")
            line += f" | {r.replace('clean-', '')} {x:8.3f}{flag}"
        print(line)
    print("   worst views:", [x[split]["worst_view"] for x in base], {r.replace('clean-', ''): c[split]["worst_view"] for r, c in cands.items()})
print(f"== {case} radial extent against the true hair, by zone: mean signed mm (+ = too far out), mean |.| mm")
for z in base[0]["extent"]:
    b = [x["extent"][z] for x in base]
    if not b[0][2]:
        continue
    line = f"   {z:16s} baseline signed {min(v[0] for v in b):+6.1f} .. {max(v[0] for v in b):+6.1f}  abs {min(v[1] for v in b):5.1f} .. {max(v[1] for v in b):5.1f}"
    for r, c in cands.items():
        line += f" | {r.replace('clean-', '')} {c['extent'][z][0]:+6.1f} / {c['extent'][z][1]:5.1f}"
    print(line)
b = [x["extent_all"] for x in base]
print(f"   all              baseline signed {min(v[0] for v in b):+6.1f} .. {max(v[0] for v in b):+6.1f}  abs {min(v[1] for v in b):5.1f} .. {max(v[1] for v in b):5.1f}" + "".join(f" | {r.replace('clean-', '')} {c['extent_all'][0]:+6.1f} / {c['extent_all'][1]:5.1f}" for r, c in cands.items()))

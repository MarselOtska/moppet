"""Plan V4 A00: skin-seam / neck-band (CB-03) and eye-assembly (CB-06) checks on a golden runtime asset.

Kept apart from a00_replay.py so that adding checks does not invalidate the replay's evidence
(records hash their evaluator). Usage:

    python tools/v4/a00_controls.py <asset> [--lod 0]

Writes quality/aaa2027/v4/A00/controls/<asset>/report.json and evidence records next to it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from moppet.aaa2027.v4 import geom_metrics as gm
from moppet.aaa2027.v4.evidence import make_record, provenance
from moppet.aaa2027.v4.glb_scene import load_scene

FORWARD = np.array([0.0, -1.0, 0.0])  # project frame: front is -Y
DEPS = [ROOT / "src/moppet/aaa2027/v4" / m for m in ("geom_metrics.py", "glb_scene.py")] + [ROOT / "src/moppet/core/mesh_io.py"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("asset")
    ap.add_argument("--lod", type=int, default=0)
    a = ap.parse_args()
    src = ROOT / "quality/aaa2027/golden-assets" / a.asset / "runtime" / f"hero_lod{a.lod}.glb"
    out = ROOT / "quality/aaa2027/v4/A00/controls-r3" / a.asset  # r1, r2 kept as-is (codex a00-r1, a00-r2)
    (out / "evidence").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sc = load_scene(src)
    W = sc.world_matrices()
    report: dict = {"asset": a.asset, "subject": str(src.relative_to(ROOT)).replace("\\", "/")}

    eyes: dict = {}
    for side in ("left", "right"):
        shell = next((p for p in sc.prims if p.mesh_name.endswith(f"eye_cornea_{side}")), None)
        iris = next((p for p in sc.prims if p.mesh_name.endswith(f"eye_iris_{side}")), None)
        tex = sc.base_color_image(iris) if iris is not None else None
        if shell is None or iris is None or tex is None or iris.uv0 is None:
            eyes[side] = None
            continue
        eyes[side] = gm.eye_assembly(sc.posed(shell, {}, _world=W), shell.faces, sc.posed(iris, {}, _world=W),
                                     iris.faces, iris.uv0, tex, FORWARD)
    verdict = gm.eye_pair_well_formed(eyes.get("left"), eyes.get("right"))
    report["eyes"] = {"left": eyes.get("left"), "right": eyes.get("right"), **verdict}
    print(f"[{time.time() - t0:6.1f}s] eyes well_formed={verdict['well_formed']} {verdict['failures']}", flush=True)

    body = sc.skin_prim("body")
    albedo = sc.base_color_image(body)
    v = sc.posed(body, {}, _world=W)
    joints = sc.dominant_joint_names(body) or []
    neck = np.array(["neck" in j.lower() for j in joints], bool)
    head_neck = sc.joint_subtree_mask(body, "neck_01")
    if head_neck is None:
        raise SystemExit("no neck_01 joint: cannot scope the head-and-neck region")
    whole = gm.albedo_continuity(v, body.uv0, albedo, head_neck, stride=4)
    neck_r = gm.albedo_continuity(v, body.uv0, albedo, neck, stride=1)
    report["skin"] = {"albedo_shape": list(albedo.shape), "neck_vertices": int(neck.sum()),
                      "head_neck_vertices": int(head_neck.sum()),
                      "head_neck": whole, "neck_region": neck_r}
    print(f"[{time.time() - t0:6.1f}s] seam P99 {whole['seam_de']['p99']} max {whole['seam_de']['max']} | "
          f"neck band max {neck_r['band_de']['max']} at {neck_r['band_worst_position']}", flush=True)

    specs = [
        ("A04.eye.assembly_well_formed", bool(verdict["well_formed"]), 2,
         "; ".join(verdict["failures"]) or "all conditions met"),
        ("A08.skin.uv_seam_de_p99", whole["seam_de"]["p99"], whole["seam_de"]["n"],
         f"max {whole['seam_de']['max']}; head and neck = dominant joint in the neck_01 subtree"),
        ("A08.skin.neck_band_de_max", neck_r["band_de"]["max"], neck_r["band_de"]["n"],
         f"neck = dominant joint name contains 'neck'; worst at {neck_r['band_worst_position']}"),
    ]
    # the values go through the same JSON round trip as the report, so the trace compares like with like
    specs = [(cid, json.loads(json.dumps(v, default=float)), int(n), notes) for cid, v, n, notes in specs]
    me = Path(__file__).resolve()
    report["provenance"] = provenance(subject_path=src, subject_asset=a.asset, evaluator_path=me,
                                      evaluator_version="3", evaluator_deps=DEPS)
    report["criteria"] = {cid: {"criterion": cid, "value": v, "n": n, "coverage": "full"} for cid, v, n, _ in specs}
    rp = out / "report.json"
    rp.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    recs = [make_record(cid, role="implementation", subject_path=src, subject_asset=a.asset, evaluator_path=me,
                        evaluator_version="3", evaluator_deps=DEPS, value=v, n=n, artifacts=[rp], notes=notes,
                        extra={"coverage": "full"}, source={"artifact": str(rp), "pointer": f"/criteria/{cid}"})
            for cid, v, n, notes in specs]
    for r in recs:
        (out / "evidence" / f"{r['criterion_id']}.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(json.dumps({"asset": a.asset, "elapsed_s": round(time.time() - t0, 1), "eyes_well_formed": verdict["well_formed"],
                      "seam_p99": whole["seam_de"]["p99"], "neck_band_max": neck_r["band_de"]["max"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""A00 static replay of the audit's P0 geometry findings on a preserved runtime asset.

Reads `<asset_dir>/runtime/hero_lod{0..4}.glb` (never writes there), measures the corrected
predicates and writes evidence records + a report under `quality/aaa2027/v4/A00/replay/<asset>/`.

    python tools/v4/a00_replay.py rex_thorbo_ni_v2 [--poses quick|full]

Measured (implementation role; Codex re-runs it for QA):
- strict skin crossings at rest and per pose, set difference vs rest, piercing depth (CB-02/07)
- full-margin lid closure gap at blink 0..1, alone and combined (CB-07)
- socket-cap exposure: rest-hidden skin inside the globe that ends up outside it (CB-07/08)
- oral assembly part labels and per-component non-rigid motion (CB-11)
- LOD0..4 control / facial-fiber / oral continuity (CB-15)
- three.js r187 morph DataArrayTexture bytes at LOD0 (CB-16)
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

EVALUATOR = Path(__file__).resolve()
DEPS = [ROOT / "src/moppet/aaa2027/v4" / m for m in ("geom_metrics.py", "glb_scene.py")] + [ROOT / "src/moppet/core/mesh_io.py"]
VERSION = "8"  # 2: closure gap on visible lid edges; 3: no canthal trim on front edges; 4: body = all body parts (split meshes); 5: exact AABB-grid crossing broadphase; 6: values traced to report.json#/criteria, sample counts on every record; 7: report carries provenance (subject, evaluator, profile)
# v8 adds matched jaw opening and lip closure with explicit per-row weights.
SEAL_SAMPLES = (0.25, 0.45, 0.7, 1.0)
HEAD_CUT_Z = 1.44  # same head-level cut as the audit (48,354 LOD0 skin triangles on NI v2)


def poses(mode: str) -> dict[str, dict[str, float]]:
    P: dict[str, dict[str, float]] = {"rest": {}}
    for w in ([0.25, 0.5, 0.75, 1.0] if mode == "full" else [0.5, 1.0]):
        P[f"blink_{w}"] = {"eyeBlinkLeft": w, "eyeBlinkRight": w}
    P["squint"] = {"eyeSquintLeft": 1, "eyeSquintRight": 1}
    P["lookDown"] = {"eyeLookDownLeft": 1, "eyeLookDownRight": 1}
    P["lookUp"] = {"eyeLookUpLeft": 1, "eyeLookUpRight": 1}
    P["smile"] = {"mouthSmileLeft": 1, "mouthSmileRight": 1}
    P["jawOpen"] = {"jawOpen": 1}
    P["viseme_aa"] = {"viseme_aa": 1}
    P["viseme_O"] = {"viseme_O": 1}
    P["blink_smile_jaw"] = {"eyeBlinkLeft": 1, "eyeBlinkRight": 1, "mouthSmileLeft": 1, "mouthSmileRight": 1, "jawOpen": 0.5}
    P["squint_smile"] = {"eyeSquintLeft": 1, "eyeSquintRight": 1, "cheekSquintLeft": 1, "cheekSquintRight": 1,
                         "mouthSmileLeft": 1, "mouthSmileRight": 1}
    for w in SEAL_SAMPLES:
        P[f"jaw_seal_{w}"] = {"jawOpen": w, "mouthClose": w}
    return P


def region_labeler(eye_centers: np.ndarray, mouth_center: np.ndarray | None):
    """Coarse proximity labels for reporting only (A02 owns real anatomical regions)."""
    def lab(p: np.ndarray) -> str:
        for side, c in zip(("eye_L", "eye_R"), eye_centers):
            if np.linalg.norm(p - c) < 0.022:
                return side
        if mouth_center is not None and np.linalg.norm(p - mouth_center) < 0.035:
            return "mouth"
        if abs(p[0]) > 0.062:
            return "ear_L" if p[0] > 0 else "ear_R"
        if eye_centers.size and p[2] < eye_centers[:, 2].mean() - 0.11:
            return "neck"
        return "face_other"
    return lab


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("asset")
    ap.add_argument("--poses", default="full", choices=["quick", "full"])
    ap.add_argument("--golden", default=str(ROOT / "quality/aaa2027/golden-assets"))
    ap.add_argument("--out", default=str(ROOT / "quality/aaa2027/v4/A00/replay-r8"))  # r1, r2 kept as-is (codex a00-r1, a00-r2)
    a = ap.parse_args()
    adir = Path(a.golden).resolve() / a.asset / "runtime"
    out = Path(a.out) / a.asset
    (out / "evidence").mkdir(parents=True, exist_ok=True)
    lod0 = adir / "hero_lod0.glb"
    t0 = time.time()
    sc = load_scene(lod0)
    W = sc.world_matrices()
    body = sc.skin_prim("body")
    for key in ("jawOpen", "mouthClose"):
        if key not in body.targets:
            raise ValueError(f"Cannot replay paired lip closure without body target {key}")
    v_rest = sc.posed(body, {}, _world=W)
    fmask = v_rest[body.faces].mean(1)[:, 2] >= HEAD_CUT_Z
    globes = [(p, sc.posed(p, {}, _world=W)) for p in sc.prims if "cornea" in p.mesh_name]
    eye_c = np.array([g.mean(0) for _, g in globes])
    _, wf = gm.weld(v_rest, body.faces)
    loops = gm.boundary_loops(wf)
    mouth_c = None
    if loops:  # the mouth slit is the largest open loop on the face
        wid, _ = gm.weld(v_rest, body.faces)
        rep = np.zeros(wid.max() + 1, dtype=np.int64)
        rep[wid] = np.arange(len(wid))
        cand = [v_rest[rep[lp]].mean(0) for lp in loops if v_rest[rep[lp]].mean(0)[2] > HEAD_CUT_Z]
        mouth_c = cand[0] if cand else None
    lab = region_labeler(eye_c, mouth_c)
    report: dict = {"asset": a.asset, "lod0": str(lod0.relative_to(ROOT)).replace("\\", "/"),
                    "head_cut_z_m": HEAD_CUT_Z, "head_tris": int(fmask.sum()), "evaluator_version": VERSION}

    # --- margins and socket cap ---
    margins = []
    for (gp, gv), side in zip(globes, ("Left", "Right") if eye_c[0, 0] > 0 else ("Right", "Left")):
        m = gm.eye_aperture_margin(v_rest, body.faces, gv, gp.faces)
        m["side"], m["globe"] = side, (gp, gv)
        m["front"] = gm.lid_front_edges(v_rest, body.faces, gv, gp.faces)
        margins.append(m)
    report["socket_interior_rest_verts"] = {m["side"]: len(m["inside_rest"]) for m in margins}

    # --- crossings and lid metrics per pose ---
    rest_set: set = set()
    rows = {}
    worst_new, worst_gap, worst_cap = 0, 0.0, 0
    for name, w in poses(a.poses).items():
        v = sc.posed(body, w, _world=W)
        res = gm.strict_crossings(v, body.faces, fmask)
        s = gm.summarize_crossings(res, v, body.faces, region_of=lab, top=5)
        ps = gm.pair_set(res["pairs"])
        if name == "rest":
            rest_set = ps
        new = ps - rest_set
        row = {**s, "new_vs_rest": len(new), "gone_vs_rest": len(rest_set - ps)}
        if new:
            cen = v[body.faces[np.array([p[0] for p in new])]].mean(1)
            regs: dict = {}
            for c in cen:
                regs[lab(c)] = regs.get(lab(c), 0) + 1
            row["new_by_region"] = dict(sorted(regs.items(), key=lambda kv: -kv[1]))
        lid = {}
        for m in margins:
            if not m.get("found"):
                continue
            gp, gv = m["globe"]
            ring_g = gm.lid_closure_gap(v, m)
            g = gm.lid_closure_gap(v, m["front"]) if m["front"].get("found") else {"max_mm": float("inf"), "median_mm": float("inf")}
            cap = m["inside_rest"]
            sd = gm.closed_mesh_signed_distance(v[cap], gv, gp.faces) if len(cap) else np.zeros(0)
            exposed = int((sd > 0).sum())
            lid[m["side"]] = {"closure_gap_max_mm": round(g["max_mm"], 3), "closure_gap_median_mm": round(g["median_mm"], 3),
                              "ring_gap_max_mm_DIAGNOSTIC": round(ring_g["max_mm"], 3),
                              "socket_cap_exposed_verts": exposed,
                              "socket_cap_exposed_max_mm": round(float(sd.max() * 1000) if exposed else 0.0, 3)}
            worst_cap = max(worst_cap, exposed)
            if name.startswith("blink_1") or name == "blink_smile_jaw":
                worst_gap = max(worst_gap, g["max_mm"])
        row["lids"] = lid
        row["weights"] = w
        rows[name] = row
        worst_new = max(worst_new, len(new))
        print(f"[{time.time() - t0:6.1f}s] {name:16s} pairs={s['pairs']:5d} new={len(new):5d} lids={lid}", flush=True)
    report["poses"] = rows

    # --- oral ---
    oral = [p for p in sc.prims if any(k in p.mesh_name for k in gm.ORAL_KEYS)]
    labelled = any(any(k in p.mesh_name for k in ("teeth", "tongue", "gum")) or p.extras.get("moppet_oral_part")
                   for p in oral)
    rig = {p.mesh_name: gm.oral_rigidity(p.positions, p.faces, p.targets) for p in oral}
    worst_oral = max((c["worst_nonrigid_rms_mm"] for r in rig.values() for c in r["components"]), default=0.0)
    report["oral"] = {"primitives": [p.mesh_name for p in oral], "parts_labelled": bool(labelled), "rigidity": rig}

    # --- LOD continuity ---
    lods = []
    for k in range(5):
        f = adir / f"hero_lod{k}.glb"
        if not f.exists():
            continue
        s2 = sc if k == 0 else load_scene(f)
        meshes = {}
        for p in s2.prims:
            meshes.setdefault(p.mesh_name, {"targets": [], "extras": p.extras})
            meshes[p.mesh_name]["targets"] = sorted(set(meshes[p.mesh_name]["targets"]) | set(p.targets))
        lods.append({"lod": k, "meshes": meshes})
    lc = gm.lod_continuity(lods)
    report["lod"] = lc

    # --- morph texture bytes (LOD0) ---
    mb = {}
    for p in sc.prims:
        attrs = set().union(*map(set, p.target_attrs)) if p.target_attrs else set()
        n = len(p.target_attrs)
        mb[p.mesh_name + ("" if p.mesh_name not in mb else "#2")] = gm.morph_texture_bytes(
            len(p.positions), n, "POSITION" in attrs, "NORMAL" in attrs, "COLOR_0" in attrs)
    total = sum(mb.values())
    report["morph_texture_bytes"] = {"per_mesh": mb, "total_bytes": total, "total_MiB": round(total / 2**20, 3),
                                     "total_MB_decimal": round(total / 1e6, 3)}
    report["elapsed_s"] = round(time.time() - t0, 1)

    # --- criterion values: written into the report first, so every record traces to it ---
    specs: list[tuple[str, object, int, str, str]] = []

    def rec(cid: str, value, n: int, coverage="full", notes=""):
        specs.append((cid, value, int(n), coverage, notes))

    n_poses = len(rows)
    rec("G02.skin.self_crossing_pairs_rest", int(rows["rest"]["pairs"]), n=int(fmask.sum()))
    rec("G09.skin.new_crossing_pairs_vs_rest", int(worst_new), n=n_poses, coverage="partial",
        notes="morph-only states; eye-bone gaze rotations are not in this static sample (runtime fixture covers them)")
    if all(m.get("found") for m in margins):
        rec("A04.lid.max_closure_gap_mm", round(worst_gap, 3), n=n_poses,
            notes="margin = visible lid edges (geom_metrics.lid_front_edges: per lateral column, the opening gap "
                  "among skin outside the globe); the posterior ring gap is reported as a diagnostic only")
    rec("A04.lid.socket_cap_exposed_verts", int(worst_cap), n=n_poses, coverage="partial")
    rec("A05.oral.parts_labelled", bool(labelled), n=len(oral))
    rec("A05.oral.dental_nonrigid_mm", float(worst_oral), n=sum(len(r["components"]) for r in rig.values()),
        coverage="partial",
        notes="parts unlabelled: measured per connected component, which includes tongue/gums; not proof that a tooth bends")
    rec("A07.lod.facial_controls_retained", bool(lc["facial_controls_retained"]), n=len(lods))
    rec("A07.lod.facial_fiber_continuity", bool(lc["facial_fiber_continuity"]), n=len(lods))
    rec("A07.lod.oral_present", bool(lc["oral_present"]), n=len(lods))
    rec("A07.mem.morph_texture_mib", round(total / 2**20, 3), n=len(mb))
    report["provenance"] = provenance(subject_path=lod0, subject_asset=a.asset, evaluator_path=EVALUATOR,
                                      evaluator_version=VERSION, evaluator_deps=DEPS)
    report["criteria"] = {cid: {"criterion": cid, "value": v, "n": n, "coverage": cov} for cid, v, n, cov, _ in specs}
    rp = out / "report.json"
    rp.write_text(json.dumps(report, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")

    # --- evidence records (each traced to report.json#/criteria/<id>) ---
    for cid, v, n, cov, notes in specs:
        r = make_record(cid, role="implementation", subject_path=lod0, subject_asset=a.asset,
                        evaluator_path=EVALUATOR, evaluator_version=VERSION, evaluator_deps=DEPS, value=v, n=n,
                        artifacts=[rp], notes=notes, extra={"coverage": cov},
                        source={"artifact": str(rp), "pointer": f"/criteria/{cid}"})
        (out / "evidence" / f"{cid}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({"asset": a.asset, "elapsed_s": report["elapsed_s"], "rest_pairs": rows["rest"]["pairs"],
                      "worst_new": worst_new, "worst_gap_mm": round(worst_gap, 3), "worst_cap": worst_cap,
                      "oral_labelled": labelled, "lod": {k: lc[k] for k in ("facial_controls_retained", "facial_fiber_continuity", "oral_present")},
                      "morph_MiB": report["morph_texture_bytes"]["total_MiB"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

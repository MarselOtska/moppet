"""M1/M2 CC0 MPFB2 HD head population builder (4-way parallel persistent Blender workers).

Generates N diverse CC0 MPFB2 HD heads on the exact fixed 53,514-vertex topology
(Level-1 Catmull-Clark subdivided, identical vertex/face order to `base_hd_head.npz`),
sampling plausible macro phenotypes + 8-14 random facial/cranial/asymmetry targets
per head with a deterministic seed.

Saves to `out/population/heads.npz`:
  - `verts`: (N, 53514, 3) float32 world-space vertices (feet snapped to z=0)
  - `neutral_verts`: (53514, 3) float32 default neutral MPFB2 HD mesh
  - `faces`: (107024, 3) int32 triangle faces (copied from reference base_hd_head.npz)
  - `head_weight`: (53514,) float32 (copied from reference base_hd_head.npz)
  - `phenotypes_json`: JSON string list of length N
  - `targets_json`: JSON string list of length N (applied target weights)
  - `seed`: int32 scalar

Usage:
    python -m moppet.priors.mpfb2_population --n 200 --workers 4 --seed 42 --out out/population/heads.npz
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
BLENDER_DEFAULT = pathlib.Path(r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe")

# Head/face target categories inside MPFB2 CC0 data/targets
HEAD_TARGET_CATS = (
    "asym",
    "cheek",
    "chin",
    "ears",
    "eyebrows",
    "eyes",
    "forehead",
    "head",
    "mouth",
    "neck",
    "nose",
)

_BLENDER_WORKER_CODE = r'''
import importlib
import json
import pathlib
import sys
import time

import addon_utils
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1 :]
cfg = json.loads(pathlib.Path(argv[0]).read_text(encoding="utf-8"))
out_npy = pathlib.Path(cfg["out_npy"])
out_meta = pathlib.Path(cfg["out_meta"])
indices = cfg["indices"]
seed = int(cfg["seed"])
head_cats = set(cfg["head_cats"])
include_neutral = bool(cfg.get("include_neutral", False))

mod = next(m for m in addon_utils.modules() if m.__name__.endswith(".mpfb"))
if not bpy.context.preferences.addons.get(mod.__name__):
    addon_utils.enable(mod.__name__, default_set=True)
pkg = mod.__name__
HS = importlib.import_module(pkg + ".services.humanservice").HumanService
TS = importlib.import_module(pkg + ".services.targetservice").TargetService
LS = importlib.import_module(pkg + ".services.locationservice").LocationService

tdir = pathlib.Path(LS.get_mpfb_data("targets"))
all_head_files = sorted(
    [p for p in tdir.rglob("*.target*") if p.relative_to(tdir).parts[0] in head_cats]
)
rel_map = {str(p.relative_to(tdir)).replace("\\", "/"): str(p) for p in all_head_files}
asym_keys = [k for k in rel_map if k.startswith("asym/")]
non_asym_keys = [k for k in rel_map if not k.startswith("asym/")]

# Group l-/r- symmetric target pairs so we can apply them coherently with mild natural asymmetry
pair_map = {}
for k in non_asym_keys:
    cat, fname = k.split("/", 1)
    if fname.startswith("l-"):
        rk = f"{cat}/r-{fname[2:]}"
        if rk in rel_map:
            pair_map[k] = rk
            continue
    if fname.startswith("r-"):
        lk = f"{cat}/l-{fname[2:]}"
        if lk in rel_map:
            continue
    pair_map[k] = None
base_keys = sorted(pair_map.keys())


def build_one(phenotype: dict, target_weights: list[tuple[str, float]]) -> np.ndarray:
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for m in list(bpy.data.meshes):
        if m.users == 0:
            bpy.data.meshes.remove(m)

    hi = HS._create_default_human_info_dict()
    hi["name"] = "pop"
    hi["rig"] = None
    hi["eyes"] = None
    hi["teeth"] = None
    hi["tongue"] = None
    hi["phenotype"] = phenotype

    st = HS.get_default_deserialization_settings()
    st["subdiv_levels"] = 0
    st["detailed_helpers"] = True
    bm = HS.deserialize_from_dict(hi, st)
    bpy.context.view_layer.objects.active = bm

    for rel_k, wt in target_weights:
        fpath = rel_map.get(rel_k)
        if fpath and abs(wt) > 1e-4:
            tname = pathlib.Path(fpath).name.replace(".target.gz", "").replace(".target", "")
            try:
                TS.load_target(bm, fpath, weight=float(wt), name=tname)
            except Exception:
                pass
    TS.bake_targets(bm)

    keep = None
    for m in list(bm.modifiers):
        if m.type == "MASK":
            vg = bm.vertex_groups.get(m.vertex_group)
            if vg is not None:
                idx = vg.index
                inside = np.array(
                    [any(g.group == idx and g.weight > 0.5 for g in v.groups) for v in bm.data.vertices],
                    dtype=bool,
                )
                kk = ~inside if m.invert_vertex_group else inside
                keep = kk if keep is None else (keep & kk)
            bm.modifiers.remove(m)
        elif m.type == "SUBSURF":
            bm.modifiers.remove(m)

    if keep is not None:
        bpy.ops.object.select_all(action="DESELECT")
        bm.select_set(True)
        bpy.context.view_layer.objects.active = bm
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="DESELECT")
        bpy.ops.object.mode_set(mode="OBJECT")
        for v in bm.data.vertices:
            v.select = not keep[v.index]
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.delete(type="VERT")
        bpy.ops.object.mode_set(mode="OBJECT")

    sub = bm.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    sub.uv_smooth = "PRESERVE_BOUNDARIES"
    sub.boundary_smooth = "PRESERVE_CORNERS"

    dg = bpy.context.evaluated_depsgraph_get()
    ev = bm.evaluated_get(dg)
    em = ev.to_mesh()
    n_v = len(em.vertices)
    arr = np.empty(n_v * 3, dtype=np.float32)
    em.vertices.foreach_get("co", arr)
    verts = arr.reshape(n_v, 3)
    mw = np.array(bm.matrix_world, dtype=np.float32)
    verts = verts @ mw[:3, :3].T + mw[:3, 3]
    ev.to_mesh_clear()

    # Snap feet cleanly to z = 0 matching moppet convention
    verts[:, 2] -= float(verts[:, 2].min())
    return verts


def sample_spec(idx: int):
    rng = np.random.default_rng(seed + idx * 9973)
    race_w = rng.dirichlet([1.0, 1.0, 1.0])
    pheno = {
        "gender": float(rng.uniform(0.0, 1.0)),
        "age": float(rng.uniform(0.18, 0.85)),
        "muscle": float(rng.uniform(0.15, 0.85)),
        "weight": float(rng.uniform(0.15, 0.85)),
        "proportions": float(rng.uniform(0.20, 0.90)),
        "height": float(rng.uniform(0.25, 0.75)),
        "cupsize": 0.5,
        "firmness": 0.5,
        "race": {
            "asian": float(race_w[0]),
            "caucasian": float(race_w[1]),
            "african": float(race_w[2]),
        },
    }
    n_sym = int(rng.integers(6, 11))
    chosen = rng.choice(len(base_keys), size=min(n_sym, len(base_keys)), replace=False)
    used_stems = set()
    tweights = []
    for ci in chosen:
        k = base_keys[int(ci)]
        stem = k.replace("-incr", "").replace("-decr", "").replace("-in", "").replace("-out", "").replace("-up", "").replace("-down", "")
        if stem in used_stems:
            continue
        used_stems.add(stem)
        # Milder weight for forehead/head scale targets so heads stay anatomically realistic
        hi_w = 0.45 if ("forehead" in k or "head-scale" in k) else 0.75
        w = float(rng.uniform(0.12, hi_w))
        rk = pair_map[k]
        if rk is not None:
            # 70% symmetric, 30% mild natural left/right asymmetry
            w_r = w if rng.random() < 0.70 else float(np.clip(w + rng.normal(0.0, 0.14), 0.05, hi_w))
            tweights.append((k, round(w, 4)))
            tweights.append((rk, round(w_r, 4)))
        else:
            tweights.append((k, round(w, 4)))

    # Add 1-3 explicit CC0 MPFB2 facial asymmetry targets on 65% of heads
    if asym_keys and rng.random() < 0.65:
        n_a = int(rng.integers(1, 4))
        for ai in rng.choice(len(asym_keys), size=min(n_a, len(asym_keys)), replace=False):
            tweights.append((asym_keys[int(ai)], round(float(rng.uniform(0.15, 0.70)), 4)))

    return pheno, tweights


t0 = time.time()
verts_list = []
meta_list = []
neutral_v = None
if include_neutral:
    default_pheno = HS._create_default_human_info_dict()["phenotype"]
    neutral_v = build_one(default_pheno, [])

for j, idx in enumerate(indices):
    pheno, tw = sample_spec(idx)
    v = build_one(pheno, tw)
    verts_list.append(v)
    meta_list.append({"index": int(idx), "phenotype": pheno, "targets": tw})
    if (j + 1) % 10 == 0 or (j + 1) == len(indices):
        print(f"[mpfb2_pop worker] {j+1}/{len(indices)} done ({(time.time()-t0)/(j+1):.2f}s/head)", flush=True)

arr_out = np.stack(verts_list, axis=0)
if include_neutral and neutral_v is not None:
    np.savez(out_npy, verts=arr_out, neutral_verts=neutral_v)
else:
    np.savez(out_npy, verts=arr_out)
out_meta.write_text(json.dumps(meta_list), encoding="utf-8")
'''


def _run_worker(
    worker_id: int,
    indices: list[int],
    seed: int,
    work_dir: pathlib.Path,
    blender_exe: str,
) -> tuple[int, pathlib.Path, pathlib.Path, float]:
    t0 = time.time()
    script_p = work_dir / f"_worker_{worker_id}.py"
    cfg_p = work_dir / f"_worker_{worker_id}.json"
    out_npz = work_dir / f"_worker_{worker_id}.npz"
    out_meta = work_dir / f"_worker_{worker_id}_meta.json"
    script_p.write_text(_BLENDER_WORKER_CODE, encoding="utf-8")
    cfg_p.write_text(
        json.dumps(
            {
                "indices": indices,
                "seed": seed,
                "head_cats": list(HEAD_TARGET_CATS),
                "out_npy": str(out_npz.resolve()),
                "out_meta": str(out_meta.resolve()),
                "include_neutral": worker_id == 0,
            }
        ),
        encoding="utf-8",
    )
    # Note: do NOT pass --factory-startup because MPFB2 lives in Blender user extensions!
    cmd = [blender_exe, "-b", "--python-exit-code", "1", "--python", str(script_p.resolve()), "--", str(cfg_p.resolve())]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_npz.exists():
        raise RuntimeError(f"Worker {worker_id} failed (exit {proc.returncode}):\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    return worker_id, out_npz, out_meta, time.time() - t0


def build_population(
    n_heads: int = 120,
    workers: int = 4,
    seed: int = 42,
    out_path: pathlib.Path = ROOT / "out/population/heads.npz",
    ref_base_npz: pathlib.Path | None = None,
    blender_exe: str | None = None,
) -> pathlib.Path:
    t0 = time.time()
    exe = blender_exe or os.environ.get("MOPPET_BLENDER", str(BLENDER_DEFAULT))
    out_path = pathlib.Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Locate reference base_hd_head.npz for faces & head_weight metadata
    if ref_base_npz is None:
        for cand in (
            ROOT / "runs/vela_marr/01_base/base_hd_head.npz",
            ROOT / "out/CLI_full_2001/01_base/base_hd_head.npz",
            ROOT / "out/full2/subj_1001/01_base/base_hd_head.npz",
        ):
            if cand.exists():
                ref_base_npz = cand
                break
    if ref_base_npz is None or not ref_base_npz.exists():
        raise FileNotFoundError("Could not find reference base_hd_head.npz for faces/head_weight")
    ref = np.load(ref_base_npz)
    faces = ref["faces"].astype(np.int32)
    head_weight = ref["head_weight"].astype(np.float32)

    # Split 0..n_heads-1 across workers
    n_w = max(1, min(workers, n_heads))
    chunks = [list(range(w, n_heads, n_w)) for w in range(n_w)]

    with tempfile.TemporaryDirectory(prefix="mpfb2_pop_", dir=str(out_path.parent), ignore_cleanup_errors=True) as tmp:
        work_dir = pathlib.Path(tmp)
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_w) as ex:
            futs = [ex.submit(_run_worker, w, chunks[w], seed, work_dir, exe) for w in range(n_w)]
            for fut in concurrent.futures.as_completed(futs):
                results.append(fut.result())

        all_verts = np.empty((n_heads, len(head_weight), 3), dtype=np.float32)
        all_pheno = [None] * n_heads
        all_targets = [None] * n_heads
        neutral_verts = None

        for wid, npz_p, meta_p, dt in sorted(results):
            with np.load(npz_p) as z:
                v_chunk = z["verts"].copy()
                if "neutral_verts" in z:
                    neutral_verts = z["neutral_verts"].astype(np.float32).copy()
            metas = json.loads(meta_p.read_text(encoding="utf-8"))
            if v_chunk.shape[1] != len(head_weight):
                raise RuntimeError(f"Vertex count mismatch in worker {wid}: {v_chunk.shape[1]} vs {len(head_weight)}")
            for j, m in enumerate(metas):
                idx = int(m["index"])
                all_verts[idx] = v_chunk[j]
                all_pheno[idx] = m["phenotype"]
                all_targets[idx] = m["targets"]
            print(f"[mpfb2_population] worker {wid} finished {len(metas)} heads in {dt:.1f}s ({dt/max(len(metas),1):.2f}s/head)", flush=True)

    np.savez_compressed(
        out_path,
        verts=all_verts,
        neutral_verts=neutral_verts if neutral_verts is not None else all_verts[0],
        faces=faces,
        head_weight=head_weight,
        phenotypes_json=json.dumps(all_pheno),
        targets_json=json.dumps(all_targets),
        seed=np.int32(seed),
    )
    elapsed = time.time() - t0
    mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[mpfb2_population] SAVED {n_heads} heads ({all_verts.shape}) -> {out_path} ({mb:.1f} MB) in {elapsed:.1f}s ({elapsed/n_heads:.2f}s/head wall)",
        flush=True,
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate N random CC0 MPFB2 HD heads on fixed 53,514-vert topology.")
    ap.add_argument("--n", type=int, default=120, help="Number of heads to generate")
    ap.add_argument("--workers", type=int, default=4, help="Parallel persistent Blender workers")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    ap.add_argument("--out", default=str(ROOT / "out/population/heads.npz"), help="Output .npz path")
    args = ap.parse_args()
    build_population(n_heads=args.n, workers=args.workers, seed=args.seed, out_path=pathlib.Path(args.out))


if __name__ == "__main__":
    main()

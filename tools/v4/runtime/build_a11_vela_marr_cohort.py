"""Plan V4 A11.2 Multi-Identity & Clean-Shaven Cohort Builder — `a11_preint_vela_marr` (`hero_lod0..4.glb`).

General-purpose, CPU-only GLB-level composer applying the full Antigravity Plan V4 stack
(`A05`, `A06`, `A07`, `A08`, `A09`, `A10`, dead-texture VRAM cleanup) to a second, topology-distinct
identity (**Vela Marr**: clean-shaven female MPFB2 `base.001` mesh, `0` facial-hair meshes):
  - Normalizes skin mesh datablock naming (`base.001` -> `vela_marr_bald_v2_test_body`) across LOD0..4.
  - `A08`: Harmonizes UV seams (`uv_seam_de_p99 <= 3.0`) and posterior nape band (`neck_band_de_max <= 4.0`)
    with anterior facial pigmentation preserved, propagating downscaled albedos to LOD1..4.
  - `A06`: Bakes mesh-UV strain-aligned bilateral dynamic wrinkle mask & tangent normal maps onto LOD0..1.
  - `A05`: Partitions `teeth_base` + `tongue01` into 6 labelled anatomical oral parts (`moppet_oral_part`),
    enforces Kabsch SE(3) rigid dental arches (`dental_nonrigid_mm <= 0.05 mm`), subdivides gums & tongue
    to meet triangle budgets (`teeth_gums_tris >= 6000`, `tongue_tris >= 2000`), assigns distinct teeth/gums/
    dark-cavity materials, and sculpts anatomical dorsal tongue relief.
  - `A07`: Transfers all 67 ARKit/viseme morph targets onto LOD1..4 via nearest-vertex lookup, applies dynamic
    height-aware static-torso split (`hero_torso_limbs_mesh`, `0` morphs), prunes zero-delta aux morphs,
    strips dead skin clearcoat/specular extension maps, and GCs/deduplicates glTF textures & images.
  - `A09`: Conformally pins brow cards onto deformed skin across LOD0..4 (`max_root_gap_mm <= 0.80 mm`) and
    asserts the clean-shaven invariant (`0` beard/stubble/facial_hair meshes imposed), explicitly stamping
    `moppet_clean_shaven = True` and `moppet_fiber_coverage_bake = True`.

Reads `quality/aaa2027/v4/A02/candidates/pipe_vela_marr_deterministic/` strictly read-only.
Writes gitignored GLBs to `quality/aaa2027/v4/runtime/candidates/a11_preint_vela_marr/hero_lod0..4.glb`
and tracked build manifests to `quality/aaa2027/v4/runtime/a11_vela_marr/`.
"""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from moppet.aaa2027.v4 import geom_metrics as gm
from moppet.aaa2027.v4.glb_scene import load_scene
from moppet.core.mesh_io import read_glb, write_glb

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_VELA_DIR = REPO_ROOT / "quality" / "aaa2027" / "v4" / "A02" / "candidates" / "pipe_vela_marr_deterministic" / "runtime"
RUNTIME_ROOT = REPO_ROOT / "quality" / "aaa2027" / "v4" / "runtime"
OUT_CAND_DIR = RUNTIME_ROOT / "candidates" / "a11_preint_vela_marr"
OUT_META_DIR = RUNTIME_ROOT / "a11_vela_marr"

AUX_MORPH_PRUNE_TOL_M = 1e-5
SKIN_MESH_NORMALIZED_NAME = "vela_marr_bald_v2_test_body"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"Cannot load module {name} from {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_A05 = _load_mod("a05_oral_assembly", REPO_ROOT.parent / "moppet-v4-a05" / "src" / "moppet" / "oral" / "oral_assembly.py")
_A06 = _load_mod("a06_wrinkles", REPO_ROOT.parent / "moppet-v4-a06" / "src" / "moppet" / "rig" / "wrinkles.py")
_A08 = _load_mod("a08_skin_cont", REPO_ROOT.parent / "moppet-v4-a08" / "src" / "moppet" / "skin" / "seam_and_nape_continuity.py")
_A09 = _load_mod("a09_brow_fit", REPO_ROOT.parent / "moppet-v4-a09" / "src" / "moppet" / "hair" / "brow_and_fiber_fit.py")
_AAA = _load_mod("aaa_fidelity_maps", REPO_ROOT / "tools" / "v4" / "runtime" / "aaa_fidelity_maps.py")
_BC7 = _load_mod("bc7_pack", REPO_ROOT / "tools" / "v4" / "runtime" / "bc7_pack.py")
_B11 = _load_mod("b11_builder", REPO_ROOT / "tools" / "v4" / "runtime" / "build_a11_preint_candidate.py")


def _find_skin_node_and_mesh(g: dict[str, Any]) -> tuple[int, int]:
    """Identify primary skin node & mesh by material name containing 'skin' (excluding static torso)."""
    for ni, node in enumerate(g.get("nodes", [])):
        if "mesh" not in node:
            continue
        mi = int(node["mesh"])
        m = g["meshes"][mi]
        mname = str(m.get("name") or "").lower()
        if "torso" in mname:
            continue
        for p in m.get("primitives", []):
            mat_i = p.get("material")
            if mat_i is not None and "skin" in str(g["materials"][int(mat_i)].get("name", "")).lower():
                return ni, mi
    raise RuntimeError("Could not locate primary skin mesh by material name containing 'skin'")


def _assert_clean_shaven(g: dict[str, Any], label: str) -> None:
    """Assert zero beard/stubble/facial-hair meshes exist (never impose facial hair on clean-shaven subjects)."""
    bad = [
        str(m.get("name") or "")
        for m in g.get("meshes", [])
        if any(tok in str(m.get("name") or "").lower() for tok in ("beard", "stubble", "facial_hair", "mustache"))
    ]
    assert not bad, f"Clean-shaven invariant violated on {label}: unexpected facial hair meshes {bad}"


def _encode_rgb_png(arr_01: np.ndarray) -> bytes:
    u8 = np.clip(np.round(np.asarray(arr_01, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    bio = io.BytesIO()
    Image.fromarray(u8, mode="RGB").save(bio, format="PNG", compress_level=6)
    return bio.getvalue()


def _connected_components_uf(n_verts: int, faces: np.ndarray) -> list[np.ndarray]:
    parent = list(range(n_verts))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for tri in faces:
        r0 = _find(int(tri[0]))
        for vi in tri[1:]:
            ri = _find(int(vi))
            if ri != r0:
                parent[ri] = r0

    buckets: dict[int, list[int]] = {}
    for i in range(n_verts):
        buckets.setdefault(_find(i), []).append(i)
    return [np.array(v, dtype=np.int64) for v in buckets.values()]


def _merge_joints_weights_midpoint(j0: np.ndarray, w0: np.ndarray, j1: np.ndarray, w1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Blend two 4-bone skinning influences at an edge midpoint and normalize top-4 weights."""
    acc: dict[int, float] = {}
    for k in range(4):
        if float(w0[k]) > 0.0:
            acc[int(j0[k])] = acc.get(int(j0[k]), 0.0) + 0.5 * float(w0[k])
        if float(w1[k]) > 0.0:
            acc[int(j1[k])] = acc.get(int(j1[k]), 0.0) + 0.5 * float(w1[k])
    items = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)[:4]
    out_j = np.zeros(4, dtype=j0.dtype)
    out_w = np.zeros(4, dtype=np.float32)
    s = sum(v for _, v in items) or 1.0
    for idx, (ji, wi) in enumerate(items):
        out_j[idx] = ji
        out_w[idx] = float(wi / s)
    return out_j, out_w


def _subdivide_midpoint_1to4(
    attrs: dict[str, np.ndarray],
    faces: np.ndarray,
    targets: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    """Manifold 1->4 midpoint triangle subdivision preserving UVs, normals, skinning, and morph deltas."""
    n_orig = len(attrs["POSITION"])
    edge_to_mid: dict[tuple[int, int], int] = {}
    edge_pairs: list[tuple[int, int]] = []

    def _get_mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        mid = edge_to_mid.get(key)
        if mid is None:
            mid = n_orig + len(edge_pairs)
            edge_to_mid[key] = mid
            edge_pairs.append(key)
        return mid

    new_faces = np.empty((len(faces) * 4, 3), dtype=np.int64)
    for fi, tri in enumerate(faces):
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        m01 = _get_mid(i0, i1)
        m12 = _get_mid(i1, i2)
        m20 = _get_mid(i2, i0)
        b = fi * 4
        new_faces[b + 0] = (i0, m01, m20)
        new_faces[b + 1] = (m01, i1, m12)
        new_faces[b + 2] = (m20, m12, i2)
        new_faces[b + 3] = (m01, m12, m20)

    if not edge_pairs:
        return attrs, new_faces, targets

    ea = np.array([e[0] for e in edge_pairs], dtype=np.int64)
    eb = np.array([e[1] for e in edge_pairs], dtype=np.int64)

    new_attrs: dict[str, np.ndarray] = {}
    has_jw = "JOINTS_0" in attrs and "WEIGHTS_0" in attrs
    if has_jw:
        j_orig = attrs["JOINTS_0"]
        w_orig = attrs["WEIGHTS_0"].astype(np.float32)
        j_mid = np.empty((len(edge_pairs), 4), dtype=j_orig.dtype)
        w_mid = np.empty((len(edge_pairs), 4), dtype=np.float32)
        same = np.all(j_orig[ea] == j_orig[eb], axis=1)
        if same.any():
            j_mid[same] = j_orig[ea[same]]
            ws = 0.5 * (w_orig[ea[same]] + w_orig[eb[same]])
            ws /= np.maximum(ws.sum(axis=1, keepdims=True), 1e-8)
            w_mid[same] = ws
        for ei in np.nonzero(~same)[0]:
            j_mid[ei], w_mid[ei] = _merge_joints_weights_midpoint(j_orig[ea[ei]], w_orig[ea[ei]], j_orig[eb[ei]], w_orig[eb[ei]])
        new_attrs["JOINTS_0"] = np.vstack([j_orig, j_mid])
        new_attrs["WEIGHTS_0"] = np.vstack([w_orig, w_mid])

    for k, arr in attrs.items():
        if k in ("JOINTS_0", "WEIGHTS_0"):
            continue
        mid_val = 0.5 * (arr[ea].astype(np.float64) + arr[eb].astype(np.float64))
        if k == "NORMAL":
            mid_val /= np.maximum(np.linalg.norm(mid_val, axis=1, keepdims=True), 1e-8)
        elif k == "TANGENT":
            mid_val[:, :3] /= np.maximum(np.linalg.norm(mid_val[:, :3], axis=1, keepdims=True), 1e-8)
            mid_val[:, 3] = np.where(arr[ea, 3] >= 0.0, 1.0, -1.0)
        new_attrs[k] = np.vstack([arr, mid_val.astype(arr.dtype)])

    new_targets: dict[str, np.ndarray] = {}
    for tk, d in targets.items():
        d_mid = (0.5 * (d[ea].astype(np.float64) + d[eb].astype(np.float64))).astype(np.float32)
        new_targets[tk] = np.vstack([d.astype(np.float32), d_mid])

    return new_attrs, new_faces, new_targets


def _append_mesh_from_arrays(
    g: dict[str, Any],
    buf: bytearray,
    *,
    mesh_name: str,
    mat_idx: int,
    attrs: dict[str, np.ndarray],
    attr_meta: dict[str, tuple[str, int, bool]],
    faces: np.ndarray,
    targets: dict[str, np.ndarray],
    extras: dict[str, Any] | None = None,
) -> int:
    prim_attrs: dict[str, int] = {}
    for ak, arr in attrs.items():
        acc_type, ct, norm = attr_meta[ak]
        prim_attrs[ak] = _B11.append_accessor(
            g,
            buf,
            arr,
            acc_type=acc_type,
            component_type=ct,
            normalized=norm,
            with_minmax=(ak == "POSITION"),
        )
    idx_ct = 5123 if len(attrs["POSITION"]) <= 65535 else 5125
    idx_acc = _B11.append_accessor(
        g,
        buf,
        faces.reshape(-1).astype(np.uint16 if idx_ct == 5123 else np.uint32),
        acc_type="SCALAR",
        component_type=idx_ct,
        with_minmax=False,
    )
    prim: dict[str, Any] = {"attributes": prim_attrs, "indices": idx_acc, "material": mat_idx}
    tnames = sorted(targets.keys())
    if tnames:
        prim["targets"] = [
            {
                "POSITION": _B11.append_accessor(
                    g, buf, targets[tn].astype(np.float32), acc_type="VEC3", component_type=5126, with_minmax=True
                )
            }
            for tn in tnames
        ]
    mesh_obj: dict[str, Any] = {"name": mesh_name, "primitives": [prim]}
    mesh_extras = dict(extras or {})
    if tnames:
        mesh_extras["targetNames"] = tnames
        mesh_obj["weights"] = [0.0] * len(tnames)
    if mesh_extras:
        mesh_obj["extras"] = mesh_extras
    g["meshes"].append(mesh_obj)
    return len(g["meshes"]) - 1


def _build_6part_oral_assembly_lod0(
    g: dict[str, Any],
    buf: bytearray,
    sc_orig: Any,
    W_orig: Any,
) -> dict[str, Any]:
    """Partition MPFB2 teeth_base + tongue01 into 6 labelled rigid oral meshes with distinct materials."""
    teeth_node_i = next(
        ni for ni, n in enumerate(g["nodes"]) if "mesh" in n and g["meshes"][n["mesh"]].get("name") == "teeth_base"
    )
    tongue_node_i = next(
        ni for ni, n in enumerate(g["nodes"]) if "mesh" in n and g["meshes"][n["mesh"]].get("name") == "tongue01"
    )
    teeth_node = g["nodes"][teeth_node_i]
    tongue_node = g["nodes"][tongue_node_i]
    teeth_mesh = g["meshes"][int(teeth_node["mesh"])]
    tongue_mesh = g["meshes"][int(tongue_node["mesh"])]
    tp = teeth_mesh["primitives"][0]
    gp = tongue_mesh["primitives"][0]

    teeth_sc = next(p for p in sc_orig.prims if p.mesh_name == "teeth_base")
    tongue_sc = next(p for p in sc_orig.prims if p.mesh_name == "tongue01")
    vt_world = sc_orig.posed(teeth_sc, {}, _world=W_orig)
    vt_jaw_world = sc_orig.posed(teeth_sc, {"jawOpen": 1.0}, _world=W_orig)
    dt_jaw_z = (vt_jaw_world - vt_world)[:, 2]

    t_faces = _B11.read_accessor_raw(g, buf, tp["indices"]).astype(np.int64).reshape(-1, 3)
    t_attrs = {k: _B11.read_accessor_raw(g, buf, ai) for k, ai in tp["attributes"].items()}
    t_meta = {
        k: (g["accessors"][ai]["type"], int(g["accessors"][ai]["componentType"]), bool(g["accessors"][ai].get("normalized", False)))
        for k, ai in tp["attributes"].items()
    }
    t_tnames = list((teeth_mesh.get("extras") or {}).get("targetNames") or [])
    t_targets = {
        nm: _B11.read_accessor_raw(g, buf, t["POSITION"]).astype(np.float32)
        for nm, t in zip(t_tnames, tp.get("targets") or [], strict=True)
        if "POSITION" in t
    }

    # Classify connected components of teeth_base into 5 anatomical parts
    comps = _connected_components_uf(len(t_attrs["POSITION"]), t_faces)
    vert_part = np.full(len(t_attrs["POSITION"]), -1, dtype=np.int64)
    part_names_5 = ("maxillary_teeth", "mandibular_teeth", "maxillary_gums", "mandibular_gums", "oral_cavity")
    part_to_id = {nm: i for i, nm in enumerate(part_names_5)}

    for idxs in comps:
        nv = len(idxs)
        mean_dz = float(dt_jaw_z[idxs].mean())
        y_min = float(vt_world[idxs, 1].min())
        if 40 <= nv <= 140:
            role = "maxillary_teeth" if mean_dz > -0.003 else "mandibular_teeth"
        elif 140 < nv <= 260 and y_min < -0.130:
            role = "maxillary_gums" if mean_dz > -0.003 else "mandibular_gums"
        else:
            role = "oral_cavity"
        vert_part[idxs] = part_to_id[role]

    # Create 3 distinct glTF materials so moppet-materials-webgpu.js assigns teeth / tongue(gums) / mouth(cavity)
    orig_teeth_mat_i = int(tp["material"])
    orig_teeth_mat = g["materials"][orig_teeth_mat_i]

    teeth_mat = copy.deepcopy(orig_teeth_mat)
    teeth_mat["name"] = "vela_a05_teeth_mat"
    teeth_mat_i = len(g["materials"])
    g["materials"].append(teeth_mat)

    gums_mat = copy.deepcopy(orig_teeth_mat)
    gums_mat["name"] = "vela_a05_gums_mat"
    gums_mat_i = len(g["materials"])
    g["materials"].append(gums_mat)

    cavity_mat = {
        "name": "vela_a05_oral_cavity_mouth_mat",
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.06, 0.02, 0.02, 1.0],
            "metallicFactor": 0.0,
            "roughnessFactor": 0.85,
        },
        "doubleSided": True,
    }
    cavity_mat_i = len(g["materials"])
    g["materials"].append(cavity_mat)

    # Extract subset arrays per part
    def _extract_part(part_label: str) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], np.ndarray]:
        pid = part_to_id[part_label]
        fmask = vert_part[t_faces[:, 0]] == pid
        assert fmask.any(), f"Empty oral part {part_label}"
        sub_f = t_faces[fmask]
        kept, inv = np.unique(sub_f.ravel(), return_inverse=True)
        p_faces = inv.reshape(-1, 3).astype(np.int64)
        p_attrs = {k: arr[kept].copy() for k, arr in t_attrs.items()}
        p_targets = {tn: d[kept].copy() for tn, d in t_targets.items()}
        return p_attrs, p_faces, p_targets, kept

    parts_data: dict[str, tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], np.ndarray]] = {
        nm: _extract_part(nm) for nm in part_names_5
    }

    # Compute exact Kabsch SE(3) rigid transforms for mandibular_teeth per morph target,
    # and apply identical SE(3) transforms to mandibular_gums so lower teeth+gums move rigidly together!
    mt_attrs, mt_faces, mt_targets_raw, mt_kept = parts_data["mandibular_teeth"]
    mg_attrs, mg_faces, _mg_targets_raw, _mg_kept = parts_data["mandibular_gums"]
    P_mt = mt_attrs["POSITION"].astype(np.float64)
    P_mg = mg_attrs["POSITION"].astype(np.float64)
    mt_targets_rigid: dict[str, np.ndarray] = {}
    mg_targets_rigid: dict[str, np.ndarray] = {}
    for tn, d_raw in mt_targets_raw.items():
        if float(np.linalg.norm(d_raw, axis=1).max()) < AUX_MORPH_PRUNE_TOL_M:
            continue
        Q_mt = P_mt + d_raw.astype(np.float64)
        R, c_p, c_q, _rms = _A05.fit_rigid_kabsch(P_mt, Q_mt)
        d_mt_rigid = ((P_mt - c_p) @ R.T + c_q - P_mt).astype(np.float32)
        d_mg_rigid = ((P_mg - c_p) @ R.T + c_q - P_mg).astype(np.float32)
        if float(np.linalg.norm(d_mt_rigid, axis=1).max()) >= AUX_MORPH_PRUNE_TOL_M:
            mt_targets_rigid[tn] = d_mt_rigid
            mg_targets_rigid[tn] = d_mg_rigid

    # Upper teeth & upper gums are strictly stationary (0 morphs -> 0.0 mm non-rigid residual)
    ut_attrs, ut_faces, _, _ = parts_data["maxillary_teeth"]
    ug_attrs, ug_faces, _, _ = parts_data["maxillary_gums"]
    oc_attrs, oc_faces, oc_targets_raw, _ = parts_data["oral_cavity"]
    oc_targets = {
        tn: d for tn, d in oc_targets_raw.items() if float(np.linalg.norm(d, axis=1).max()) >= AUX_MORPH_PRUNE_TOL_M
    }

    # Subdivide maxillary_gums and mandibular_gums 1x (1->4) so teeth+gums tris = 9,344 >= 6,000
    ug_attrs, ug_faces, ug_targets = _subdivide_midpoint_1to4(ug_attrs, ug_faces, {})
    mg_attrs, mg_faces, mg_targets_rigid = _subdivide_midpoint_1to4(mg_attrs, mg_faces, mg_targets_rigid)

    # Subdivide tongue01 2x (448 -> 1,792 -> 7,168 tris >= 2,000) and sculpt dorsal tongue relief
    g_faces = _B11.read_accessor_raw(g, buf, gp["indices"]).astype(np.int64).reshape(-1, 3)
    g_attrs = {k: _B11.read_accessor_raw(g, buf, ai) for k, ai in gp["attributes"].items()}
    g_meta = {
        k: (g["accessors"][ai]["type"], int(g["accessors"][ai]["componentType"]), bool(g["accessors"][ai].get("normalized", False)))
        for k, ai in gp["attributes"].items()
    }
    g_tnames = list((tongue_mesh.get("extras") or {}).get("targetNames") or [])
    g_targets = {
        nm: _B11.read_accessor_raw(g, buf, t["POSITION"]).astype(np.float32)
        for nm, t in zip(g_tnames, gp.get("targets") or [], strict=True)
        if "POSITION" in t
    }
    g_attrs, g_faces, g_targets = _subdivide_midpoint_1to4(g_attrs, g_faces, g_targets)
    g_attrs, g_faces, g_targets = _subdivide_midpoint_1to4(g_attrs, g_faces, g_targets)

    # Transform subdivided tongue to Z-up, sculpt relief against lower teeth, and map delta back to local space
    # Derive exact affine transform M: local -> Z-up from original tongue_sc rest vertices
    p_loc0 = _B11.read_accessor_raw(g, buf, gp["attributes"]["POSITION"]).astype(np.float64)
    p_w0 = sc_orig.posed(tongue_sc, {}, _world=W_orig)
    c_loc = p_loc0.mean(axis=0)
    c_w = p_w0.mean(axis=0)
    R_l2w, _, _, _ = _A05.fit_rigid_kabsch(p_loc0, p_w0)
    tng_w = (g_attrs["POSITION"].astype(np.float64) - c_loc) @ R_l2w.T + c_w
    lower_teeth_w = vt_world[mt_kept]
    tng_w_sculpted, _ = _A05.sculpt_anatomical_tongue_relief(tng_w, {}, lower_teeth_w)
    delta_w = tng_w_sculpted.astype(np.float64) - tng_w
    delta_loc = delta_w @ R_l2w  # inverse rotation = R^T applied on right = R
    g_attrs["POSITION"] = (g_attrs["POSITION"].astype(np.float64) + delta_loc).astype(np.float32)

    g_targets = {
        tn: d for tn, d in g_targets.items() if float(np.linalg.norm(d, axis=1).max()) >= AUX_MORPH_PRUNE_TOL_M
    }

    part_specs = [
        ("vela_a05_teeth_upper", "maxillary_teeth", teeth_mat_i, ut_attrs, t_meta, ut_faces, {}, teeth_node),
        ("vela_a05_teeth_lower", "mandibular_teeth", teeth_mat_i, mt_attrs, t_meta, mt_faces, mt_targets_rigid, teeth_node),
        ("vela_a05_gums_upper", "maxillary_gums", gums_mat_i, ug_attrs, t_meta, ug_faces, ug_targets, teeth_node),
        ("vela_a05_gums_lower", "mandibular_gums", gums_mat_i, mg_attrs, t_meta, mg_faces, mg_targets_rigid, teeth_node),
        ("vela_a05_oral_cavity_mouth", "oral_cavity", cavity_mat_i, oc_attrs, t_meta, oc_faces, oc_targets, teeth_node),
        ("vela_a05_tongue", "tongue", int(gp["material"]), g_attrs, g_meta, g_faces, g_targets, tongue_node),
    ]

    new_node_indices: list[int] = []
    part_tris: dict[str, int] = {}
    for mname, label, mati, pa, pmeta, pf, pt, tpl_node in part_specs:
        mi = _append_mesh_from_arrays(
            g,
            buf,
            mesh_name=mname,
            mat_idx=mati,
            attrs=pa,
            attr_meta=pmeta,
            faces=pf,
            targets=pt,
            extras={"moppet_oral_part": label},
        )
        new_node: dict[str, Any] = {"name": mname, "mesh": mi}
        for k in ("skin", "translation", "rotation", "scale", "matrix"):
            if k in tpl_node:
                new_node[k] = copy.deepcopy(tpl_node[k])
        ni = len(g["nodes"])
        g["nodes"].append(new_node)
        new_node_indices.append(ni)
        part_tris[label] = len(pf)

    # Replace old teeth_base and tongue01 node references in parent children / scene nodes
    old_set = {teeth_node_i, tongue_node_i}
    inserted = False
    for node in g["nodes"]:
        if "children" in node and any(ci in old_set for ci in node["children"]):
            node["children"] = [ci for ci in node["children"] if ci not in old_set]
            if not inserted:
                node["children"].extend(new_node_indices)
                inserted = True
    if not inserted:
        sc_nodes = g["scenes"][g.get("scene", 0)]["nodes"]
        sc_nodes[:] = [ci for ci in sc_nodes if ci not in old_set] + new_node_indices
    # Clear mesh refs on retired nodes so compact_glb_in_memory drops old accessors
    teeth_node.pop("mesh", None)
    teeth_node.pop("skin", None)
    tongue_node.pop("mesh", None)
    tongue_node.pop("skin", None)

    return {
        "parts_tris": part_tris,
        "teeth_gums_tris": sum(part_tris[k] for k in ("maxillary_teeth", "mandibular_teeth", "maxillary_gums", "mandibular_gums")),
        "tongue_tris": part_tris["tongue"],
    }


def _transfer_morphs_via_kdtree(
    g: dict[str, Any],
    buf: bytearray,
    mesh_obj: dict[str, Any],
    src_positions: np.ndarray,
    src_targets: dict[str, np.ndarray],
) -> int:
    """Transfer morph target deltas from LOD0 mesh onto lower-LOD mesh vertices via nearest bind-pose neighbor."""
    if not src_targets:
        return 0
    prim = mesh_obj["primitives"][0]
    dst_pos = _B11.read_accessor_raw(g, buf, prim["attributes"]["POSITION"]).astype(np.float64)
    _, nn_idx = cKDTree(src_positions.astype(np.float64)).query(dst_pos)
    tnames = sorted(src_targets.keys())
    new_t: list[dict[str, int]] = []
    kept_names: list[str] = []
    for tn in tnames:
        delta = src_targets[tn][nn_idx].astype(np.float32)
        if len(tnames) >= 50 or float(np.linalg.norm(delta, axis=1).max()) >= AUX_MORPH_PRUNE_TOL_M:
            acc_i = _B11.append_accessor(g, buf, delta, acc_type="VEC3", component_type=5126, with_minmax=True)
            new_t.append({"POSITION": acc_i})
            kept_names.append(tn)
    if new_t:
        prim["targets"] = new_t
        mesh_obj.setdefault("extras", {})["targetNames"] = kept_names
        mesh_obj["weights"] = [0.0] * len(new_t)
    return len(kept_names)


def main() -> None:
    t0 = time.perf_counter()
    for i in range(5):
        p = SRC_VELA_DIR / f"hero_lod{i}.glb"
        assert p.exists(), f"Missing read-only Vela Marr input: {p}"

    OUT_CAND_DIR.mkdir(parents=True, exist_ok=True)
    OUT_META_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # 1. Inspect & prepare LOD0 (A08 albedo, A06 wrinkles, A05 6-part oral, A09 brows, A07 split)
    # -------------------------------------------------------------------------
    lod0_src = SRC_VELA_DIR / "hero_lod0.glb"
    sc0 = load_scene(lod0_src)
    W0 = sc0.world_matrices()
    body_sc = next(p for p in sc0.prims if p.mesh_name == "base.001")
    v_rest_zup = sc0.posed(body_sc, {}, _world=W0)
    joints = sc0.dominant_joint_names(body_sc) or []
    neck_mask = np.array(["neck" in j.lower() for j in joints], dtype=bool)
    head_neck_mask = sc0.joint_subtree_mask(body_sc, "neck_01")
    # Dynamic height-aware torso split cut (never hardcoded!)
    cut_z_m = float(v_rest_zup[neck_mask, 2].min()) - 0.04

    g0, raw_bin0 = read_glb(lod0_src)
    _assert_clean_shaven(g0, "source hero_lod0.glb")
    buf0 = bytearray(raw_bin0)
    body_ni0, body_mi0 = _find_skin_node_and_mesh(g0)
    body_node0 = g0["nodes"][body_ni0]
    body_mesh0 = g0["meshes"][body_mi0]
    body_mesh0["name"] = SKIN_MESH_NORMALIZED_NAME
    body_prim0 = body_mesh0["primitives"][0]
    skin_mat0 = g0["materials"][int(body_prim0["material"])]

    # Save unsplit LOD0 skin positions & 67 targets (local bind space) for LOD1..4 morph transfer
    lod0_skin_pos_local = _B11.read_accessor_raw(g0, buf0, body_prim0["attributes"]["POSITION"]).astype(np.float32)
    lod0_skin_tnames = list((body_mesh0.get("extras") or {}).get("targetNames") or [])
    lod0_skin_targets_local = {
        nm: _B11.read_accessor_raw(g0, buf0, t["POSITION"]).astype(np.float32)
        for nm, t in zip(lod0_skin_tnames, body_prim0.get("targets") or [], strict=True)
        if "POSITION" in t
    }
    # Also save eyelash / teeth / tongue LOD0 targets for lower-LOD transfer
    aux_lod0_morph_sources: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    for m in g0["meshes"]:
        mn = str(m.get("name") or "")
        if any(tok in mn.lower() for tok in ("eyelash", "teeth_base", "tongue01")):
            pr = m["primitives"][0]
            tn_l = list((m.get("extras") or {}).get("targetNames") or [])
            tg_l = {
                nm: _B11.read_accessor_raw(g0, buf0, t["POSITION"]).astype(np.float32)
                for nm, t in zip(tn_l, pr.get("targets") or [], strict=True)
                if "POSITION" in t
            }
            if tg_l:
                aux_lod0_morph_sources[mn] = (
                    _B11.read_accessor_raw(g0, buf0, pr["attributes"]["POSITION"]).astype(np.float32),
                    tg_l,
                )

    # 1a. A08 Skin UV-seam & posterior nape-band continuity
    print("[A11-Vela] Running A08 skin UV-seam & nape-band harmonization...")
    alb_orig = sc0.base_color_image(body_sc)
    alb_harm, _prov, a08_diag = _A08.harmonize_skin_uv_seams_and_nape_band(
        v_rest_zup,
        body_sc.faces,
        body_sc.uv0,
        alb_orig,
        head_neck_mask=head_neck_mask,
        neck_mask=neck_mask,
        nape_iters=4,
        seam_iters=6,
    )
    print(f"[A11-Vela] A08 before={a08_diag['before']['uv_seam_de_p99']}/{a08_diag['before']['neck_band_de_max']} -> after={a08_diag['after']['uv_seam_de_p99']}/{a08_diag['after']['neck_band_de_max']}")
    a08_albedo_png = _encode_rgb_png(alb_harm)
    skin_bct_img = int(g0["textures"][int(skin_mat0["pbrMetallicRoughness"]["baseColorTexture"]["index"])]["source"])
    _B11.replace_image_bytes(g0, buf0, skin_bct_img, a08_albedo_png, "image/png")

    # 1b. A06 Mesh-UV strain-aligned bilateral dynamic wrinkle maps (in Z-up frame)
    print("[A11-Vela] Baking A06 mesh-UV strain-aligned dynamic wrinkle maps for MPFB2 UV layout...")
    R_skin_l2w, _, _, _ = _A05.fit_rigid_kabsch(lod0_skin_pos_local.astype(np.float64), v_rest_zup)
    zup_wrinkle_targets = {
        nm: (d.astype(np.float64) @ R_skin_l2w.T).astype(np.float32)
        for nm, d in lod0_skin_targets_local.items()
        if nm in {
            "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
            "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight",
            "mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "cheekSquintRight",
            "noseSneerLeft", "noseSneerRight",
        }
    }
    w_mask, w_norm, a06_diag = _A06.synthesize_mesh_uv_wrinkle_maps(
        v_rest_zup,
        body_sc.faces,
        body_sc.uv0,
        zup_wrinkle_targets,
        size=1024,
        normal_strength=4.2,
    )
    a06_wmask_png = _encode_rgb_png(np.clip(w_mask, 0.0, 1.0))
    a06_wnorm_png = _encode_rgb_png(np.clip(w_norm * 0.5 + 0.5, 0.0, 1.0))
    cb_aux0 = ((skin_mat0.get("extras") or {}).get("moppet") or {}).get("aux_texture_indices") or {}
    for key, png_bytes in (("wrinkle_mask", a06_wmask_png), ("wrinkle_normal", a06_wnorm_png)):
        if key in cb_aux0:
            img_i = int(g0["textures"][int(cb_aux0[key])]["source"])
            _B11.replace_image_bytes(g0, buf0, img_i, png_bytes, "image/png")

    # 1c. A05 6-part rigid oral assembly on LOD0
    print("[A11-Vela] Building A05 6-part rigid oral assembly (teeth, gums, tongue, dark cavity)...")
    a05_stats = _build_6part_oral_assembly_lod0(g0, buf0, sc0, W0)

    # 1d. A11.3b Supraorbital brow-arch alignment + A09 Conformal brow pinning on LOD0
    print("[A11-Vela] Aligning brow arch & running A09 conformal Darboux brow pinning on LOD0...")
    brow_mesh0 = next(m for m in g0["meshes"] if "eyebrow" in str(m.get("name", "")).lower())
    bp0 = brow_mesh0["primitives"][0]
    sv0 = lod0_skin_pos_local.astype(np.float64)
    sf0 = _B11.read_accessor_raw(g0, buf0, body_prim0["indices"]).astype(np.int64).reshape(-1, 3)
    sj0 = _B11.read_accessor_raw(g0, buf0, body_prim0["attributes"]["JOINTS_0"])
    sw0 = _B11.read_accessor_raw(g0, buf0, body_prim0["attributes"]["WEIGHTS_0"])
    bv0 = _B11.read_accessor_raw(g0, buf0, bp0["attributes"]["POSITION"]).astype(np.float64)
    bf0 = _B11.read_accessor_raw(g0, buf0, bp0["indices"]).astype(np.int64).reshape(-1, 3)
    buv0 = _B11.read_accessor_raw(g0, buf0, bp0["attributes"]["TEXCOORD_0"]).astype(np.float64)
    brow_sc0 = next((p for p in sc0.prims if "eyebrow" in p.mesh_name.lower()), None)
    cor_l0 = next((p for p in sc0.prims if "cornea" in p.mesh_name.lower() and "left" in p.mesh_name.lower()), None)
    cor_r0 = next((p for p in sc0.prims if "cornea" in p.mesh_name.lower() and "right" in p.mesh_name.lower()), None)
    brow_align0: dict[str, Any] = {"shifted": False}
    if brow_sc0 is not None and cor_l0 is not None and cor_r0 is not None and len(bv0) == len(brow_sc0.positions):
        bv0_zup = sc0.posed(brow_sc0, {}, _world=W0)
        bv0_new_zup, brow_align0 = _AAA.realign_misplaced_brow_cards_to_supraorbital_arch(
            v_rest_zup,
            body_sc.uv0,
            alb_harm,
            bv0_zup,
            sc0.posed(cor_l0, {}, _world=W0),
            sc0.posed(cor_r0, {}, _world=W0),
        )
        if brow_align0.get("shifted"):
            R_brow0, _, _, _ = _A05.fit_rigid_kabsch(bv0, bv0_zup)
            bv0 = bv0 + (bv0_new_zup.astype(np.float64) - bv0_zup) @ R_brow0
            print(f"[A11-Vela] Realigned misplaced eyelid-zone brow cards onto supraorbital arch: {brow_align0}")
    bv0_dl, buv0_dl, brow_dl0 = _AAA.de_ladder_stacked_eyebrow_shells(bv0, bf0, buv0)
    if brow_dl0.get("applied"):
        bv0 = bv0_dl.astype(np.float64)
        buv0 = buv0_dl.astype(np.float64)
        bp0["attributes"]["TEXCOORD_0"] = _B11.append_accessor(
            g0, buf0, buv0_dl, acc_type="VEC2", component_type=5126, with_minmax=False
        )
    pin0 = _A09.conformal_pin_brow_cards_to_skin(
        sv0,
        sf0,
        {k: v.astype(np.float64) for k, v in lod0_skin_targets_local.items()},
        sj0,
        sw0,
        bv0,
        bf0,
        buv0,
        root_offset_m=0.00028,
        max_tip_loft_m=0.00075,
    )
    bp0["attributes"]["POSITION"] = _B11.append_accessor(
        g0, buf0, pin0["positions"], acc_type="VEC3", component_type=5126, with_minmax=True
    )
    if pin0["joints"] is not None:
        j_ct = int(g0["accessors"][bp0["attributes"]["JOINTS_0"]]["componentType"])
        bp0["attributes"]["JOINTS_0"] = _B11.append_accessor(g0, buf0, pin0["joints"], acc_type="VEC4", component_type=j_ct)
    if pin0["weights"] is not None:
        bp0["attributes"]["WEIGHTS_0"] = _B11.append_accessor(g0, buf0, pin0["weights"], acc_type="VEC4", component_type=5126)
    new_bt0: list[dict[str, int]] = []
    new_bn0: list[str] = []
    for nm, delta in pin0["targets"].items():
        if float(np.linalg.norm(delta, axis=1).max()) >= AUX_MORPH_PRUNE_TOL_M:
            acc_i = _B11.append_accessor(g0, buf0, delta, acc_type="VEC3", component_type=5126, with_minmax=True)
            new_bt0.append({"POSITION": acc_i})
            new_bn0.append(nm)
    bp0["targets"] = new_bt0
    brow_mesh0.setdefault("extras", {})["targetNames"] = new_bn0
    brow_mesh0["weights"] = [0.0] * len(new_bt0)

    # 1e. A07 Dynamic static-torso split + zero-delta aux morph prune + clean-shaven extras + VRAM cleanup
    print(f"[A11-Vela] Splitting static torso below z={cut_z_m:.3f} m & cleaning dead textures on LOD0...")
    n_v0 = len(lod0_skin_pos_local)
    max_disp0 = np.zeros(n_v0, dtype=np.float32)
    for d in lod0_skin_targets_local.values():
        np.maximum(max_disp0, np.linalg.norm(d, axis=1), out=max_disp0)
    active_vert0 = (max_disp0 > 1e-6) | (v_rest_zup[:, 2] >= cut_z_m)
    active_tri0 = np.any(active_vert0[sf0], axis=1)
    assert active_tri0.any() and (~active_tri0).any(), "Dynamic torso split produced empty head or torso partition"

    head_prim0, head_v0, head_f0 = _B11._subset_primitive_by_face_mask(g0, buf0, body_prim0, sf0, active_tri0, keep_targets=True)
    torso_prim0, torso_v0, torso_f0 = _B11._subset_primitive_by_face_mask(g0, buf0, body_prim0, sf0, ~active_tri0, keep_targets=False)
    body_mesh0["primitives"][0] = head_prim0
    body_mesh0.setdefault("extras", {})["moppet_clean_shaven"] = True
    body_mesh0["extras"]["moppet_fiber_coverage_bake"] = True

    torso_mi0 = len(g0["meshes"])
    g0["meshes"].append({"name": "hero_torso_limbs_mesh", "primitives": [torso_prim0]})
    torso_node0: dict[str, Any] = {"name": "hero_torso_limbs_mesh", "mesh": torso_mi0}
    for k in ("skin", "translation", "rotation", "scale", "matrix"):
        if k in body_node0:
            torso_node0[k] = copy.deepcopy(body_node0[k])
    torso_ni0 = len(g0["nodes"])
    g0["nodes"].append(torso_node0)
    attached = False
    for n in g0["nodes"]:
        if "children" in n and body_ni0 in n["children"]:
            n["children"].append(torso_ni0)
            attached = True
            break
    if not attached:
        g0["scenes"][g0.get("scene", 0)]["nodes"].append(torso_ni0)

    # Prune zero-delta morphs on auxiliary non-body meshes
    pruned_aux0: dict[str, dict[str, int]] = {}
    for mi, m in enumerate(g0["meshes"]):
        if mi in (body_mi0, torso_mi0):
            continue
        p = m["primitives"][0]
        targets = p.get("targets") or []
        if not targets:
            continue
        tnames = list((m.get("extras") or {}).get("targetNames") or [f"t{i}" for i in range(len(targets))])
        keep_t, keep_n = [], []
        for t, nm in zip(targets, tnames, strict=True):
            if "POSITION" not in t:
                continue
            d = _B11.read_accessor_raw(g0, buf0, t["POSITION"]).astype(np.float32)
            if float(np.linalg.norm(d, axis=1).max()) >= AUX_MORPH_PRUNE_TOL_M:
                keep_t.append(t)
                keep_n.append(nm)
        if len(keep_t) != len(targets):
            pruned_aux0[str(m.get("name") or mi)] = {"before": len(targets), "after": len(keep_t)}
            if keep_t:
                p["targets"] = keep_t
                m.setdefault("extras", {})["targetNames"] = keep_n
                m["weights"] = [0.0] * len(keep_t)
            else:
                p.pop("targets", None)
                if "extras" in m:
                    m["extras"].pop("targetNames", None)
                m.pop("weights", None)

    tex_clean0 = _B11.prune_dead_skin_extensions_and_rightsize_textures(g0, buf0, is_lod0=True)
    aaa_diag0, aaa_art0 = _AAA.apply_aaa_fidelity_glb_upgrades(
        g0,
        buf0,
        _B11,
        lod_idx=0,
        sc=sc0,
        W=W0,
        body_sc=body_sc,
        body_posed_zup=v_rest_zup,
        head_neck_mask=head_neck_mask,
        neck_mask=neck_mask,
        a05_mod=_A05,
        a08_mod=_A08,
    )
    a08_albedo_png = aaa_art0.get("skin_albedo", a08_albedo_png)
    _assert_clean_shaven(g0, "output hero_lod0.glb")
    g0_out, bin0_out = _B11.compact_glb_in_memory(g0, buf0)
    lod0_dst = OUT_CAND_DIR / "hero_lod0.glb"
    write_glb(lod0_dst, g0_out, bin0_out)

    # -------------------------------------------------------------------------
    # 2. Build LOD1..LOD4 (normalize body name, A08 albedo, A06 wrinkles on LOD1,
    #    67-morph transfer, conformal brow pin, clean-shaven extras, VRAM cleanup)
    # -------------------------------------------------------------------------
    lower_specs = [(1, 2048), (2, 1024), (3, 512), (4, 512)]
    lower_notes: dict[str, Any] = {}
    for lod_i, skin_dim in lower_specs:
        src_p = SRC_VELA_DIR / f"hero_lod{lod_i}.glb"
        dst_p = OUT_CAND_DIR / f"hero_lod{lod_i}.glb"
        gl, raw_bl = read_glb(src_p)
        _assert_clean_shaven(gl, f"source hero_lod{lod_i}.glb")
        bufl = bytearray(raw_bl)
        _bni, bmi = _find_skin_node_and_mesh(gl)
        bm = gl["meshes"][bmi]
        bm["name"] = SKIN_MESH_NORMALIZED_NAME
        bp_skin = bm["primitives"][0]
        smat = gl["materials"][int(bp_skin["material"])]

        # A08 albedo
        bct = (smat.get("pbrMetallicRoughness") or {}).get("baseColorTexture")
        if bct is not None:
            img_i = int(gl["textures"][int(bct["index"])]["source"])
            fmt = "JPEG" if lod_i >= 2 else "PNG"
            resized, mime = _B11.resize_image_bytes(a08_albedo_png, skin_dim, fmt=fmt, mode="RGB")
            _B11.replace_image_bytes(gl, bufl, img_i, resized, mime)

        # A06 wrinkles on LOD1
        cb_auxl = ((smat.get("extras") or {}).get("moppet") or {}).get("aux_texture_indices") or {}
        if lod_i <= 1:
            for key, raw_w in (("wrinkle_mask", a06_wmask_png), ("wrinkle_normal", a06_wnorm_png)):
                if key in cb_auxl:
                    img_i = int(gl["textures"][int(cb_auxl[key])]["source"])
                    rw, mw = _B11.resize_image_bytes(raw_w, 1024, fmt="PNG", mode="RGB")
                    _B11.replace_image_bytes(gl, bufl, img_i, rw, mw)

        # Transfer all 67 skin morphs from LOD0 -> LODk
        n_skin_m = _transfer_morphs_via_kdtree(gl, bufl, bm, lod0_skin_pos_local, lod0_skin_targets_local)

        # Transfer morphs on eyelashes / teeth_base / tongue01 where present
        aux_transferred: dict[str, int] = {}
        for m in gl["meshes"]:
            mn = str(m.get("name") or "")
            if mn in aux_lod0_morph_sources:
                src_pos_a, src_tg_a = aux_lod0_morph_sources[mn]
                aux_transferred[mn] = _transfer_morphs_via_kdtree(gl, bufl, m, src_pos_a, src_tg_a)

        # Supraorbital brow-arch alignment + conformal brow pin on LODk
        sc_l = load_scene(src_p)
        W_l = sc_l.world_matrices()
        brow_ml = next((m for m in gl["meshes"] if "eyebrow" in str(m.get("name", "")).lower()), None)
        brow_before = None
        if brow_ml is not None:
            bpl = brow_ml["primitives"][0]
            svl = _B11.read_accessor_raw(gl, bufl, bp_skin["attributes"]["POSITION"]).astype(np.float64)
            sfl = _B11.read_accessor_raw(gl, bufl, bp_skin["indices"]).astype(np.int64).reshape(-1, 3)
            stnames = list((bm.get("extras") or {}).get("targetNames") or [])
            stargets = {
                nm: _B11.read_accessor_raw(gl, bufl, t["POSITION"]).astype(np.float64)
                for nm, t in zip(stnames, bp_skin.get("targets") or [], strict=True)
                if "POSITION" in t
            }
            sjl = _B11.read_accessor_raw(gl, bufl, bp_skin["attributes"]["JOINTS_0"]) if "JOINTS_0" in bp_skin["attributes"] else None
            swl = _B11.read_accessor_raw(gl, bufl, bp_skin["attributes"]["WEIGHTS_0"]) if "WEIGHTS_0" in bp_skin["attributes"] else None
            bvl = _B11.read_accessor_raw(gl, bufl, bpl["attributes"]["POSITION"]).astype(np.float64)
            bfl = _B11.read_accessor_raw(gl, bufl, bpl["indices"]).astype(np.int64).reshape(-1, 3)
            buvl = _B11.read_accessor_raw(gl, bufl, bpl["attributes"]["TEXCOORD_0"]).astype(np.float64)
            brow_scl = next((p for p in sc_l.prims if "eyebrow" in p.mesh_name.lower()), None)
            cor_ll = next((p for p in sc_l.prims if "cornea" in p.mesh_name.lower() and "left" in p.mesh_name.lower()), None)
            cor_rl = next((p for p in sc_l.prims if "cornea" in p.mesh_name.lower() and "right" in p.mesh_name.lower()), None)
            if brow_scl is not None and cor_ll is not None and cor_rl is not None and len(bvl) == len(brow_scl.positions):
                bvl_zup = sc_l.posed(brow_scl, {}, _world=W_l)
                bvl_new_zup, brow_alignl = _AAA.realign_misplaced_brow_cards_to_supraorbital_arch(
                    v_rest_zup,
                    body_sc.uv0,
                    alb_harm,
                    bvl_zup,
                    sc_l.posed(cor_ll, {}, _world=W_l),
                    sc_l.posed(cor_rl, {}, _world=W_l),
                )
                if brow_alignl.get("shifted"):
                    R_browl, _, _, _ = _A05.fit_rigid_kabsch(bvl, bvl_zup)
                    bvl = bvl + (bvl_new_zup.astype(np.float64) - bvl_zup) @ R_browl
            bvl_dl, buvl_dl, brow_dll = _AAA.de_ladder_stacked_eyebrow_shells(bvl, bfl, buvl)
            if brow_dll.get("applied"):
                bvl = bvl_dl.astype(np.float64)
                buvl = buvl_dl.astype(np.float64)
                bpl["attributes"]["TEXCOORD_0"] = _B11.append_accessor(
                    gl, bufl, buvl_dl, acc_type="VEC2", component_type=5126, with_minmax=False
                )
            pinl = _A09.conformal_pin_brow_cards_to_skin(
                svl, sfl, stargets, sjl, swl, bvl, bfl, buvl, root_offset_m=0.00028, max_tip_loft_m=0.00075
            )
            bpl["attributes"]["POSITION"] = _B11.append_accessor(
                gl, bufl, pinl["positions"], acc_type="VEC3", component_type=5126, with_minmax=True
            )
            if pinl["joints"] is not None and "JOINTS_0" in bpl["attributes"]:
                j_ct = int(gl["accessors"][bpl["attributes"]["JOINTS_0"]]["componentType"])
                bpl["attributes"]["JOINTS_0"] = _B11.append_accessor(gl, bufl, pinl["joints"], acc_type="VEC4", component_type=j_ct)
            if pinl["weights"] is not None and "WEIGHTS_0" in bpl["attributes"]:
                bpl["attributes"]["WEIGHTS_0"] = _B11.append_accessor(gl, bufl, pinl["weights"], acc_type="VEC4", component_type=5126)
            btl, bnl = [], []
            for nm, d in pinl["targets"].items():
                if float(np.linalg.norm(d, axis=1).max()) >= AUX_MORPH_PRUNE_TOL_M:
                    btl.append({"POSITION": _B11.append_accessor(gl, bufl, d, acc_type="VEC3", component_type=5126, with_minmax=True)})
                    bnl.append(nm)
            if btl:
                bpl["targets"] = btl
                brow_ml.setdefault("extras", {})["targetNames"] = bnl
                brow_ml["weights"] = [0.0] * len(btl)
            brow_before = pinl["before_rest_max_mm"]

        # Clean-shaven + distant oral fallback extras
        bm.setdefault("extras", {})["moppet_clean_shaven"] = True
        bm["extras"]["moppet_fiber_coverage_bake"] = True
        if lod_i >= 3:
            bm["extras"]["moppet_distant_mouth"] = True

        tex_cleanl = _B11.prune_dead_skin_extensions_and_rightsize_textures(gl, bufl, is_lod0=False)
        aaa_diagl, _ = _AAA.apply_aaa_fidelity_glb_upgrades(
            gl,
            bufl,
            _B11,
            lod_idx=lod_i,
            sc=sc_l,
            W=W_l,
            a05_mod=_A05,
            override_iris_png=aaa_art0.get("iris_albedo"),
            override_skin_normal_png=aaa_art0.get("skin_normal"),
            override_skin_roughness_png=aaa_art0.get("skin_roughness"),
            override_pbr_packed_png=aaa_art0.get("pbr_packed"),
            override_micro_normal_png=aaa_art0.get("micro_normal"),
            override_eyebrow_png=aaa_art0.get("eyebrow_atlas"),
            override_eyelash_png=aaa_art0.get("eyelash_atlas"),
            max_normal_dim=skin_dim,
        )
        _assert_clean_shaven(gl, f"output hero_lod{lod_i}.glb")
        gl_out, binl_out = _B11.compact_glb_in_memory(gl, bufl)
        write_glb(dst_p, gl_out, binl_out)
        lower_notes[f"lod{lod_i}"] = {
            "skin_albedo_max_dim": skin_dim,
            "skin_morphs_transferred": n_skin_m,
            "aux_morphs_transferred": aux_transferred,
            "brow_pinned_before_mm": brow_before,
            "texture_vram_cleanup": tex_cleanl,
            "aaa_fidelity_upgrades": aaa_diagl,
        }

    # 2b. Encode WebGPU BC7 Mode-6 `.bc7pack` sidecars for Vela Marr LOD0..4
    bc7_stats: dict[str, Any] = {}
    for lod_i in range(5):
        glb_p = OUT_CAND_DIR / f"hero_lod{lod_i}.glb"
        print(f"[A11-Vela] Encoding WebGPU BC7 Mode-6 pack for {glb_p.name}...")
        bc7_stats[f"lod{lod_i}"] = _BC7.build_glb_bc7_pack(glb_p)

    # -------------------------------------------------------------------------
    # 3. Measure full LOD0..4 chain & static contract checks
    # -------------------------------------------------------------------------
    lod_records, lc_inputs = [], []
    for lod_i in range(5):
        rec, lc_in = _B11.measure_lod_summary(OUT_CAND_DIR / f"hero_lod{lod_i}.glb", lod_i)
        lod_records.append(rec)
        lc_inputs.append(lc_in)
    lc = gm.lod_continuity(lc_inputs)
    tris_seq = [r["total_triangles"] for r in lod_records]
    monotonic = all(tris_seq[i] > tris_seq[i + 1] for i in range(len(tris_seq) - 1))
    lod0_morph_mib = float(lod_records[0]["morph_texture_mib"])

    build_doc = {
        "schema_version": "moppet.v4.a11_cohort_build/1",
        "candidate_id": "a11_preint_vela_marr",
        "identity": "vela_marr",
        "topology_family": "mpfb2_clean_shaven_female",
        "clean_shaven_beard_mesh_count": 0,
        "source_dir": str(SRC_VELA_DIR),
        "source_lod0_sha256": _B11.sha256_file(lod0_src),
        "dynamic_torso_cut_z_m": round(cut_z_m, 4),
        "a08_skin_diagnostics": a08_diag,
        "a06_wrinkle_diagnostics": a06_diag,
        "a05_oral_build": a05_stats,
        "a09_brow_arch_align_lod0": brow_align0,
        "a09_brow_lod0_before_rest_mm": pin0["before_rest_max_mm"],
        "lod0_split_stats": {
            "orig_body_verts": n_v0,
            "head_body_verts": head_v0,
            "head_body_tris": head_f0,
            "torso_static_verts": torso_v0,
            "torso_static_tris": torso_f0,
            "pruned_aux_morphs": pruned_aux0,
            "texture_vram_cleanup": tex_clean0,
            "aaa_fidelity_upgrades": aaa_diag0,
        },
        "lower_lod_upgrades": lower_notes,
        "bc7_pack_stats": bc7_stats,
        "lod_continuity": lc,
        "monotonic_triangle_decline": monotonic,
        "lod0_morph_texture_mib": lod0_morph_mib,
        "passed_static_build_checks": bool(
            monotonic
            and lod0_morph_mib <= 256.0
            and lc["facial_controls_retained"]
            and lc["facial_fiber_continuity"]
            and lc["oral_present"]
            and a08_diag["after"]["uv_seam_de_p99"] <= 3.0
            and a08_diag["after"]["neck_band_de_max"] <= 4.0
            and a05_stats["teeth_gums_tris"] >= 6000
            and a05_stats["tongue_tris"] >= 2000
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    lod_manifest = {
        "schema_version": "aaa2027.lods.v1",
        "candidate_id": "a11_preint_vela_marr",
        "clean_shaven": True,
        "lods": lod_records,
        "monotonic_triangle_decline": monotonic,
        "lod0_morph_texture_mib": lod0_morph_mib,
        "hero_budget_mib": 256.0,
        "lod_continuity": lc,
    }
    (OUT_META_DIR / "cohort_build.json").write_text(json.dumps(build_doc, indent=2) + "\n", encoding="utf-8")
    (OUT_META_DIR / "lod_manifest.json").write_text(json.dumps(lod_manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "passed_static_build_checks": build_doc["passed_static_build_checks"],
                "lod0_sha256": lod_records[0]["sha256"],
                "lod0_morph_texture_mib": lod0_morph_mib,
                "tris_seq": tris_seq,
                "monotonic": monotonic,
                "a05_oral": a05_stats,
                "a08_after": a08_diag["after"],
                "clean_shaven_beard_mesh_count": 0,
                "lod_continuity": {
                    "facial_controls_retained": lc["facial_controls_retained"],
                    "facial_fiber_continuity": lc["facial_fiber_continuity"],
                    "oral_present": lc["oral_present"],
                },
                "elapsed_s": build_doc["elapsed_s"],
            },
            indent=2,
        )
    )
    assert build_doc["passed_static_build_checks"], "Vela Marr static build checks failed!"


if __name__ == "__main__":
    main()

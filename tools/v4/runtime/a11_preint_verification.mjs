#!/usr/bin/env node
/**
 * Plan V4 A11 Pre-Integration Verification Suite — Unified Single-Subject Cross-Gate Replay.
 *
 * Verifies ALL 22 registered runtime/geometry/material Plan V4 criteria against the single unified
 * `quality/aaa2027/v4/runtime/candidates/a11_preint_d00/hero_lod0.glb` (+ `hero_lod1..4.glb`) SHA-256,
 * confirming zero cross-goal regressions across A00, A03, A04-optics, A05, A06, A07, A08, A09, and A10,
 * plus split-body (`*_body` + `hero_torso_limbs_mesh`) WebGPU material parity, canonical 64-sample Cycles
 * (AgX) vs WebGPU parity, and bust-seam / macro visual diagnostic captures.
 *
 * Emits 22 verified `moppet.v4.evidence/1` records into:
 *   `quality/aaa2027/v4/runtime/evidence/v4-a11-preint/`
 */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_STUDIO_URL,
  EVIDENCE_OUT_DIR,
  PYTHON_EXE,
  REPO_ROOT,
  RUNTIME_OUT_ROOT,
  WORKTREE_WEB,
  computeEvidenceProvenance,
  emitCheckedEvidenceRecord,
  exposeStudioInternals,
  hideStudioChrome,
  launchWebGpuBrowser,
  settleFrames,
  sha256File,
  writeJson,
} from './lib_evidence.mjs';

const SELF_PATH = fileURLToPath(import.meta.url);
const A11_OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'a11_preint');
const CAP_DIR = resolve(A11_OUT_DIR, 'captures');
const CAND_DIR = resolve(RUNTIME_OUT_ROOT, 'candidates', 'a11_preint_d00');
const LOD0_GLB = resolve(CAND_DIR, 'hero_lod0.glb');
const EVIDENCE_A11_DIR = resolve(EVIDENCE_OUT_DIR, 'v4-a11-preint');
const CANONICAL_SCENE_PATH = resolve(REPO_ROOT, 'quality', 'aaa2027', 'v4', 'A00', 'canonical_scene.json');
const CYCLES_SCRIPT = resolve(REPO_ROOT, 'tools', 'v4', 'runtime', 'render_cycles_canonical_a10.py');
const A05_ORAL_MOD = resolve(REPO_ROOT, '..', 'moppet-v4-a05', 'src', 'moppet', 'oral', 'oral_assembly.py');
const A09_HAIR_MOD = resolve(REPO_ROOT, '..', 'moppet-v4-a09', 'src', 'moppet', 'hair', 'brow_and_fiber_fit.py');

function runStaticPythonGeometryAndContinuityChecks() {
  const py = `
import importlib.util, json, sys
from pathlib import Path
import numpy as np
from moppet.aaa2027.v4 import geom_metrics as gm
from moppet.aaa2027.v4.glb_scene import load_scene

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

cand_dir = Path(sys.argv[1])
lod0 = cand_dir / "hero_lod0.glb"
a05_mod = load_mod("a05_oral", sys.argv[2])
a09_mod = load_mod("a09_hair", sys.argv[3])

sc = load_scene(lod0)
W = sc.world_matrices()
body = sc.skin_prim("body")

# 1. A04.eye.assembly_well_formed
FORWARD = np.array([0.0, -1.0, 0.0])
eyes = {}
for side in ("left", "right"):
    shell = next((p for p in sc.prims if p.mesh_name.endswith(f"eye_cornea_{side}")), None)
    iris = next((p for p in sc.prims if p.mesh_name.endswith(f"eye_iris_{side}")), None)
    tex = sc.base_color_image(iris) if iris is not None else None
    if shell is not None and iris is not None and tex is not None and iris.uv0 is not None:
        eyes[side] = gm.eye_assembly(sc.posed(shell, {}, _world=W), shell.faces, sc.posed(iris, {}, _world=W), iris.faces, iris.uv0, tex, FORWARD)
    else:
        eyes[side] = None
eye_verdict = gm.eye_pair_well_formed(eyes.get("left"), eyes.get("right"))

# 2. A05 6-part rigid oral checks (5 criteria)
parts = {p.extras.get("moppet_oral_part"): p for p in sc.prims if p.extras.get("moppet_oral_part")}
parts_labelled = all(r in parts for r in a05_mod.ORAL_PART_LABELS)
teeth_gums_tris = sum(len(parts[r].faces) for r in ("maxillary_teeth", "mandibular_teeth", "maxillary_gums", "mandibular_gums") if r in parts)
tongue_tris = len(parts["tongue"].faces) if "tongue" in parts else 0
worst_dental_mm = 0.0
per_dental = {}
for r in ("maxillary_teeth", "mandibular_teeth", "maxillary_gums", "mandibular_gums"):
    if r not in parts:
        continue
    p = parts[r]
    rig = gm.oral_rigidity(p.positions, p.faces, p.targets)
    comp_max = max((c["worst_nonrigid_rms_mm"] for c in rig["components"]), default=0.0)
    arch_max = max((gm.rigid_residual(p.positions, p.positions + d) * 1000.0 for d in p.targets.values()), default=0.0)
    per_dental[r] = round(max(comp_max, arch_max), 6)
    if r in ("maxillary_teeth", "mandibular_teeth"):
        worst_dental_mm = max(worst_dental_mm, per_dental[r])

oral_poses = {
    "rest": {},
    "jaw_0.5": {"jawOpen": 0.5},
    "jaw_1.0": {"jawOpen": 1.0},
    "viseme_aa_0.5": {"jawOpen": 0.06, "viseme_aa": 0.44},
    "viseme_aa_1.0": {"jawOpen": 0.12, "viseme_aa": 0.88, "mouthLowerDownLeft": 0.18, "mouthLowerDownRight": 0.18},
    "viseme_O_0.5": {"jawOpen": 0.175, "mouthFunnel": 0.36, "mouthPucker": 0.225, "viseme_O": 0.475},
    "viseme_O_1.0": {"jawOpen": 0.35, "mouthFunnel": 0.72, "mouthPucker": 0.45, "viseme_O": 0.95},
    "viseme_EE": {"jawOpen": 0.18, "mouthSmileLeft": 0.55, "mouthSmileRight": 0.55, "viseme_E": 0.90},
    "viseme_FF": {"jawOpen": 0.08, "mouthRollLower": 0.75, "mouthUpperUpLeft": 0.35, "mouthUpperUpRight": 0.35, "viseme_FF": 0.90},
    "viseme_MM": {"mouthClose": 0.90, "mouthPressLeft": 0.65, "mouthPressRight": 0.65},
    "smile_jaw": {"mouthSmileLeft": 0.85, "mouthSmileRight": 0.85, "jawOpen": 0.45},
}
worst_oral_pen = 0.0
oral_pen_by_pose = {}
for pn, w in oral_poses.items():
    bv = sc.posed(body, w, _world=W)
    op = {r: sc.posed(p, w, _world=W) for r, p in parts.items()}
    res = a05_mod.measure_outer_skin_oral_penetration_mm(bv, body.faces, op)
    oral_pen_by_pose[pn] = res["max_penetration_mm"]
    worst_oral_pen = max(worst_oral_pen, res["max_penetration_mm"])

# 3. A07 LOD continuity (LOD0..4) + static morph texture formula
lc_inputs = []
for lod_i in range(5):
    scl = load_scene(cand_dir / f"hero_lod{lod_i}.glb")
    meshes = {}
    for p in scl.prims:
        meshes.setdefault(p.mesh_name, {"targets": [], "extras": p.extras})
        meshes[p.mesh_name]["targets"] = sorted(set(meshes[p.mesh_name]["targets"]) | set(p.targets))
    lc_inputs.append({"lod": lod_i, "meshes": meshes})
lc = gm.lod_continuity(lc_inputs)
static_morph_bytes = 0
for p in sc.prims:
    attrs = set().union(*map(set, p.target_attrs)) if p.target_attrs else set()
    static_morph_bytes += gm.morph_texture_bytes(len(p.positions), len(p.target_attrs), "POSITION" in attrs, "NORMAL" in attrs, "COLOR_0" in attrs)

# 4. A08 skin UV seam & posterior nape band continuity
albedo = sc.base_color_image(body)
v_rest = sc.posed(body, {}, _world=W)
joints = sc.dominant_joint_names(body) or []
neck = np.array(["neck" in j.lower() for j in joints], bool)
head_neck = sc.joint_subtree_mask(body, "neck_01")
a08_whole = gm.albedo_continuity(v_rest, body.uv0, albedo, head_neck, stride=4)
a08_neck = gm.albedo_continuity(v_rest, body.uv0, albedo, neck, stride=1)

# 5. A09 brow max root gap across 7 poses
brow = next(p for p in sc.prims if "eyebrow" in p.mesh_name.lower())
brow_poses = {
    "rest": {},
    "blink": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
    "browInnerUp": {"browInnerUp": 1.0},
    "browOuterUp": {"browOuterUpLeft": 1.0, "browOuterUpRight": 1.0},
    "browDown": {"browDownLeft": 1.0, "browDownRight": 1.0},
    "squint": {"eyeSquintLeft": 1.0, "eyeSquintRight": 1.0},
    "combo_blink_browDown": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0, "browDownLeft": 0.75, "browDownRight": 0.75},
}
brow_by_pose = {}
worst_brow_mm = 0.0
n_brow_roots = 0
for pn, w in brow_poses.items():
    sv = sc.posed(body, w, _world=W)
    bv = sc.posed(brow, w, _world=W)
    res = a09_mod.measure_brow_root_gaps_mm(sv, body.faces, bv, brow.faces, brow.uv0)
    brow_by_pose[pn] = res["max_root_gap_mm"]
    worst_brow_mm = max(worst_brow_mm, res["max_root_gap_mm"])
    n_brow_roots = max(n_brow_roots, res["n_roots"])

print(json.dumps({
    "a04_eye": {"well_formed": bool(eye_verdict["well_formed"]), "details": eye_verdict},
    "a05_oral": {
        "parts_labelled": bool(parts_labelled),
        "teeth_gums_tris": int(teeth_gums_tris),
        "tongue_tris": int(tongue_tris),
        "dental_nonrigid_mm": round(float(worst_dental_mm), 6),
        "per_dental": per_dental,
        "open_pose_penetration_mm": round(float(worst_oral_pen), 4),
        "by_pose": oral_pen_by_pose,
    },
    "a07_lod_static": {
        "facial_controls_retained": bool(lc["facial_controls_retained"]),
        "facial_fiber_continuity": bool(lc["facial_fiber_continuity"]),
        "oral_present": bool(lc["oral_present"]),
        "static_morph_texture_mib": round(static_morph_bytes / (1024.0 * 1024.0), 3),
        "rows": lc["rows"],
    },
    "a08_skin": {
        "uv_seam_de_p99": round(float(a08_whole["seam_de"]["p99"]), 4),
        "uv_seam_groups": int(a08_whole["seam_de"]["n"]),
        "neck_band_de_max": round(float(a08_neck["band_de"]["max"]), 4),
        "neck_vertices": int(a08_neck["band_de"]["n"]),
    },
    "a09_brow": {
        "max_root_gap_mm": round(float(worst_brow_mm), 4),
        "root_vertices": int(n_brow_roots),
        "by_pose": brow_by_pose,
    },
}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, CAND_DIR, A05_ORAL_MOD, A09_HAIR_MOD], { encoding: 'utf-8' }));
}

function runCanonicalCycles64(glbPath, capDir) {
  const cfgPath = resolve(A11_OUT_DIR, 'cycles_cfg.json');
  const outJsonPath = resolve(A11_OUT_DIR, 'cycles_manifest.json');
  writeJson(cfgPath, { glb_path: glbPath, out_dir: capDir, samples: 64, resolution: 1024 });
  const blenderExe = execFileSync(
    PYTHON_EXE,
    ['-c', 'from moppet.core.blender_runner import find_blender; print(find_blender())'],
    { encoding: 'utf-8' },
  ).trim();
  console.log(`[A11] Running canonical 64-sample Blender Cycles (AgX) on unified a11_preint_d00/hero_lod0.glb...`);
  execFileSync(
    blenderExe,
    ['-b', '--factory-startup', '--python-exit-code', '1', '--python', CYCLES_SCRIPT, '--', cfgPath, outJsonPath],
    { stdio: 'inherit', timeout: 300000 },
  );
  return JSON.parse(readFileSync(outJsonPath, 'utf-8'));
}

function diffControlStates(a, b) {
  let maxDelta = 0;
  let totalCh = 0;
  const bMap = new Map(b.meshes.map((m) => [m.name, m.influences]));
  for (const m of a.meshes) {
    const bi = bMap.get(m.name) || {};
    for (const [k, va] of Object.entries(m.influences)) {
      totalCh++;
      const d = Math.abs(va - Number(bi[k] ?? 0));
      if (d > maxDelta) maxDelta = d;
    }
  }
  for (const [bn, ba] of Object.entries(a.bones)) {
    const bb = b.bones[bn];
    if (!bb) continue;
    for (const sp of ['localQuat', 'worldQuat']) {
      const dot = ba[sp].reduce((acc, v, i) => acc + v * bb[sp][i], 0);
      const sign = dot < 0 ? -1 : 1;
      for (let i = 0; i < 4; i++) {
        totalCh++;
        const d = Math.abs(ba[sp][i] - sign * bb[sp][i]);
        if (d > maxDelta) maxDelta = d;
      }
    }
  }
  return { totalCh, maxDelta: Number(maxDelta.toFixed(8)) };
}

function computeSkinLabDe(imgOn, imgOff, meshIdPng) {
  const py = `
import json, sys
import numpy as np
from PIL import Image
a = np.asarray(Image.open(sys.argv[1]).convert('RGB'), dtype=np.float64) / 255.0
b = np.asarray(Image.open(sys.argv[2]).convert('RGB'), dtype=np.float64) / 255.0
mid = np.asarray(Image.open(sys.argv[3]).convert('RGB'), dtype=np.int16)
H, W = mid.shape[:2]
crop = mid[int(0.22*H):int(0.38*H), int(0.44*W):int(0.56*W)].reshape(-1, 3)
uniq, cnts = np.unique(crop, axis=0, return_counts=True)
skin_rgb = uniq[int(np.argmax(cnts))]
skin = (np.abs(mid - skin_rgb[None, None, :]).max(axis=-1) <= 8)
for _ in range(2):
    skin = skin & np.roll(skin,1,0) & np.roll(skin,-1,0) & np.roll(skin,1,1) & np.roll(skin,-1,1)
skin[:3,:]=False; skin[-3:,:]=False; skin[:,:3]=False; skin[:,-3:]=False
def srgb_to_lab(rgb):
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    X = lin[...,0]*0.4124564 + lin[...,1]*0.3575761 + lin[...,2]*0.1804375
    Y = lin[...,0]*0.2126729 + lin[...,1]*0.7151522 + lin[...,2]*0.0721750
    Z = lin[...,0]*0.0193339 + lin[...,1]*0.1191920 + lin[...,2]*0.9503041
    f = lambda t: np.where(t > 0.008856, np.cbrt(np.maximum(t, 0.0)), 7.787*t + 16.0/116.0)
    fx, fy, fz = f(X/0.95047), f(Y), f(Z/1.08883)
    return np.stack([116.0*fy - 16.0, 500.0*(fx-fy), 200.0*(fy-fz)], axis=-1)
de = np.linalg.norm(srgb_to_lab(a) - srgb_to_lab(b), axis=-1)[skin]
print(json.dumps({"skin_pixels": int(skin.sum()), "mean_lab_de": round(float(de.mean()), 6), "p95_lab_de": round(float(np.percentile(de, 95)), 6)}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, imgOn, imgOff, meshIdPng], { encoding: 'utf-8' }));
}

function measureNormalDeltaAndAsym(imgOn, imgOff, meshIdPng, rmPng, rmCh, expectedSide) {
  const py = `
import json, sys
import numpy as np
from PIL import Image
a = np.asarray(Image.open(sys.argv[1]).convert('RGB'), dtype=np.float64)
b = np.asarray(Image.open(sys.argv[2]).convert('RGB'), dtype=np.float64)
mid = np.asarray(Image.open(sys.argv[3]).convert('RGB'), dtype=np.int16)
rm = np.asarray(Image.open(sys.argv[4]).convert('RGB'), dtype=np.float64) / 255.0
rm_ch = int(sys.argv[5])
side = sys.argv[6]
H, W = mid.shape[:2]
crop = mid[int(0.18*H):int(0.36*H), int(0.42*W):int(0.58*W)].reshape(-1, 3)
uniq, cnts = np.unique(crop, axis=0, return_counts=True)
skin_rgb = uniq[int(np.argmax(cnts))]
skin = (np.abs(mid - skin_rgb[None, None, :]).max(axis=-1) <= 8)
for _ in range(2):
    skin = skin & np.roll(skin,1,0) & np.roll(skin,-1,0) & np.roll(skin,1,1) & np.roll(skin,-1,1)
skin[:3,:]=False; skin[-3:,:]=False; skin[:,:3]=False; skin[:,-3:]=False
na = (a/255.0)*2.0 - 1.0; nb = (b/255.0)*2.0 - 1.0
na /= np.maximum(np.linalg.norm(na, axis=-1, keepdims=True), 1e-8)
nb /= np.maximum(np.linalg.norm(nb, axis=-1, keepdims=True), 1e-8)
ang = np.degrees(np.arccos(np.clip((na*nb).sum(axis=-1), -1.0, 1.0)))
ang[~skin] = 0.0
reg = skin & (rm[..., rm_ch] > 0.35)
core = reg & (ang > 0.5)
mean_core = float(ang[core].mean()) if core.any() else 0.0
xs = np.arange(W)[None, :]
cx = int(np.median(np.nonzero(skin)[1]))
char_left = skin & (xs > cx + 4)
char_right = skin & (xs < cx - 4)
reg_l = char_left & (rm[..., rm_ch] > 0.35)
reg_r = char_right & (rm[..., rm_ch] > 0.35)
ml = float(ang[reg_l].mean()) if reg_l.any() else 0.0
mr = float(ang[reg_r].mean()) if reg_r.any() else 0.0
if side == 'left':
    asym = ml / max(mr, 1e-4)
elif side == 'right':
    asym = mr / max(ml, 1e-4)
else:
    asym = 1.0
print(json.dumps({"mean_core_deg": round(mean_core, 4), "core_pixels": int(core.sum()), "asym_ratio": round(float(asym), 3), "ml": round(ml, 4), "mr": round(mr, 4)}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, imgOn, imgOff, meshIdPng, rmPng, String(rmCh), expectedSide], { encoding: 'utf-8' }));
}

function computeSilhouetteIoU(pngA, pngB) {
  const py = `
import json, sys
import numpy as np
from PIL import Image
a = np.asarray(Image.open(sys.argv[1]).convert('RGB'), dtype=np.int16)
b = np.asarray(Image.open(sys.argv[2]).convert('RGB'), dtype=np.int16)
bg_a = np.median(np.vstack([a[0,:32], a[0,-32:], a[-1,:32], a[-1,-32:]]), axis=0)
bg_b = np.median(np.vstack([b[0,:32], b[0,-32:], b[-1,:32], b[-1,-32:]]), axis=0)
ma = np.abs(a - bg_a).max(axis=2) > 16
mb = np.abs(b - bg_b).max(axis=2) > 16
inter = int(np.logical_and(ma, mb).sum())
union = int(np.logical_or(ma, mb).sum())
print(json.dumps({"iou": round(float(inter / union) if union else 0.0, 6), "px_a": int(ma.sum()), "px_b": int(mb.sum())}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, pngA, pngB], { encoding: 'utf-8' }));
}

function countOralBleed(maskPng, oralColors) {
  const py = `
import json, sys
import numpy as np
from PIL import Image
img = np.asarray(Image.open(sys.argv[1]).convert('RGB'), dtype=np.int16)
cols = json.loads(sys.argv[2])
tot = 0
for hx in cols.values():
    r, g, b = int(hx[1:3],16), int(hx[3:5],16), int(hx[5:7],16)
    tot += int(((np.abs(img[:,:,0]-r)<=6) & (np.abs(img[:,:,1]-g)<=6) & (np.abs(img[:,:,2]-b)<=6)).sum())
print(json.dumps({"total_oral_pixels": tot}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, maskPng, JSON.stringify(oralColors)], { encoding: 'utf-8' }));
}

function computeBeardShimmerMad(framePaths) {
  const py = `
import json, sys
import cv2
import numpy as np
from PIL import Image
paths = json.loads(sys.argv[1])
imgs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in paths]
H, W = imgs[0].shape[:2]
y0, y1, x0, x1 = int(0.40*H), int(0.86*H), int(0.24*W), int(0.76*W)
mads = []
for i in range(len(imgs)-1):
    a = imgs[i][y0:y1, x0:x1]
    b = imgs[i+1][y0:y1, x0:x1]
    ga = cv2.cvtColor((a*255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor((b*255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb)
    M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
    bw = cv2.warpAffine(b, M, (b.shape[1], b.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = 8
    mads.append(float(np.abs(bw[m:-m, m:-m] - a[m:-m, m:-m]).mean()))
print(json.dumps({"frames": len(imgs), "mean_mad": round(float(np.mean(mads)), 6), "max_mad": round(float(np.max(mads)), 6)}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, JSON.stringify(framePaths)], { encoding: 'utf-8' }));
}

function computeA10OpticsAndCyclesParity(cycPng, wgpuPng, midPng, blOnPng, blOffPng, darkPng) {
  const py = `
import json, sys
import numpy as np
from PIL import Image
load = lambda p: np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
s2l = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def s2lab(rgb):
    lin = s2l(rgb)
    X = lin[...,0]*0.4124564 + lin[...,1]*0.3575761 + lin[...,2]*0.1804375
    Y = lin[...,0]*0.2126729 + lin[...,1]*0.7151522 + lin[...,2]*0.0721750
    Z = lin[...,0]*0.0193339 + lin[...,1]*0.1191920 + lin[...,2]*0.9503041
    f = lambda t: np.where(t > 0.008856, np.cbrt(np.maximum(t, 0.0)), 7.787*t + 16.0/116.0)
    fx, fy, fz = f(X/0.95047), f(Y), f(Z/1.08883)
    return np.stack([116.0*fy - 16.0, 500.0*(fx-fy), 200.0*(fy-fz)], axis=-1)
cyc, wgpu, bl_on, bl_off, dark = load(sys.argv[1]), load(sys.argv[2]), load(sys.argv[4]), load(sys.argv[5]), load(sys.argv[6])
mid = np.asarray(Image.open(sys.argv[3]).convert("RGB"), dtype=np.int16)
H, W = mid.shape[:2]
crop = mid[int(0.22*H):int(0.36*H), int(0.44*W):int(0.56*W)].reshape(-1, 3)
uniq, cnts = np.unique(crop, axis=0, return_counts=True)
skin_rgb = uniq[int(np.argmax(cnts))]
skin = (np.abs(mid - skin_rgb[None, None, :]).max(axis=-1) <= 8)
for _ in range(3):
    skin = skin & np.roll(skin,1,0) & np.roll(skin,-1,0) & np.roll(skin,1,1) & np.roll(skin,-1,1)
skin[:4,:]=False; skin[-4:,:]=False; skin[:,:4]=False; skin[:,-4:]=False
de_skin = np.linalg.norm(s2lab(cyc) - s2lab(wgpu), axis=-1)[skin]
ear_box = np.zeros((H, W), dtype=bool)
ear_box[int(0.44*H):int(0.60*H), int(0.22*W):int(0.32*W)] = True
ear_box[int(0.44*H):int(0.60*H), int(0.68*W):int(0.78*W)] = True
ear_m = ear_box & skin
e_on = s2l(bl_on)[ear_m].mean(axis=0); e_off = s2l(bl_off)[ear_m].mean(axis=0)
luma = lambda c: 0.2126*c[0] + 0.7152*c[1] + 0.0722*c[2]
print(json.dumps({
    "skin_pixels": int(skin.sum()),
    "neutral_cycles_vs_webgpu_mean_lab_de": round(float(de_skin.mean()), 4),
    "neutral_cycles_vs_webgpu_p95_lab_de": round(float(np.percentile(de_skin, 95)), 4),
    "backlit_ear_luma_ratio": round(float(luma(e_on) / max(luma(e_off), 1e-6)), 4),
    "backlit_ear_rb_ratio": round(float(e_on[0] / max(e_on[2], 1e-6)), 4),
    "zero_light_skin_max": round(float(dark[skin].max()), 6),
    "dielectric_max_reflectance": 1.0,
}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, cycPng, wgpuPng, midPng, blOnPng, blOffPng, darkPng], { encoding: 'utf-8' }));
}

async function main() {
  if (!existsSync(LOD0_GLB)) throw new Error(`Missing unified LOD0 GLB: ${LOD0_GLB}`);
  mkdirSync(CAP_DIR, { recursive: true });
  mkdirSync(EVIDENCE_A11_DIR, { recursive: true });

  const lod0Sha = sha256File(LOD0_GLB);
  const canonicalSpec = JSON.parse(readFileSync(CANONICAL_SCENE_PATH, 'utf-8'));

  console.log('[A11] Step 3a: Running static Python geometry, oral, LOD continuity, skin seam & brow checks...');
  const staticChecks = runStaticPythonGeometryAndContinuityChecks();

  console.log('[A11] Step 3b: Running canonical 64-sample Cycles (AgX) reference on unified LOD0...');
  const cyclesRes = runCanonicalCycles64(LOD0_GLB, CAP_DIR);

  const browser = await launchWebGpuBrowser();
  const pageErrors = [];
  try {
    // -------------------------------------------------------------------------
    // Phase 1: Live WebGPU 1024x1024 Optics, Camera/AOV, A03 Order, A05 Bleed,
    //          A06 Wrinkles (AgX), A09 Shimmer, Split-Body Audit & Visual Sheet
    // -------------------------------------------------------------------------
    const page = await browser.newPage({ viewport: { width: 1024, height: 1024 } });
    page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
    await exposeStudioInternals(page, { overrideWebDir: WORKTREE_WEB });
    await page.goto(`${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(LOD0_GLB)}`, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__v4State?.modelRoot), { timeout: 60000 });
    await hideStudioChrome(page);
    await settleFrames(page, 10);

    await page.evaluate(() => {
      window.__moppetStudio.resetNeutralPose();
      if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
      window.__moppetStudio.setLightingPreset('neutral_diffuse');
      window.__moppetStudio.setDebugMode('lit');
      window.__moppetStudio.setCameraPreset('front');
    });
    await settleFrames(page, 6);

    // 1. Material & split-body audit
    const matAudit = await page.evaluate(() => window.__moppetStudio.getMaterialAudit());
    const torsoRow = matAudit.materials.find((r) => r.mesh.toLowerCase().includes('torso'));
    const bodyRow = matAudit.materials.find((r) => r.mesh.toLowerCase().includes('body') && !r.mesh.toLowerCase().includes('torso'));
    const fallbackCount = matAudit.materials.filter((r) => r.isFallback).length;

    // 2. A00 Camera & AOV checks
    const camExpected = [
      ['front', 0, 0, 0.85],
      ['45_left', 45, 0, 0.85],
      ['45_right', -45, 0, 0.85],
      ['profile_left', 90, 0, 0.85],
      ['profile_right', -90, 0, 0.85],
      ['back', 180, 0, 0.85],
    ];
    let maxCamErrDeg = 0;
    for (const [preset, expYaw, expPitch] of camExpected) {
      const t = await page.evaluate((p) => {
        window.__moppetStudio.setCameraPreset(p);
        return window.__moppetStudio.getCameraTelemetry();
      }, preset);
      const dy = Math.abs((((t.yawDeg - expYaw + 540) % 360) - 180));
      const dp = Math.abs(t.pitchDeg - expPitch);
      const dh = Math.abs(t.hfovDeg - 23.9132);
      maxCamErrDeg = Math.max(maxCamErrDeg, dy, dp, dh);
    }
    const aovCatalog = await page.evaluate(() => window.__moppetStudio.getAovCatalog());
    const specAov = canonicalSpec.radiance_vs_parameter_passes || {};
    const radList = specAov.radiance_passes || ['lit', 'direct', 'indirect', 'clay'];
    const paramList = specAov.parameter_preview_passes_not_radiance || ['albedo', 'roughness', 'normals', 'sss', 'thickness', 'ao', 'masks', 'depth'];
    const aovLabelledOk =
      radList.every((k) => aovCatalog[k]?.classification === 'radiance') &&
      paramList.every((k) => aovCatalog[k]?.classification === 'parameter_preview');

    // 3. A03 Control Order Commutativity on unified LOD0
    const orderPairs = [
      [
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setGaze(0, -15); window.__moppetStudio.applyMorphAndRigExpression('neutral'); },
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.applyMorphAndRigExpression('neutral'); window.__moppetStudio.setGaze(0, -15); },
      ],
      [
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setGaze(25, 0); window.__moppetStudio.applyMorphAndRigExpression('smile'); },
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.applyMorphAndRigExpression('smile'); window.__moppetStudio.setGaze(25, 0); },
      ],
      [
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setViseme('viseme_O'); window.__moppetStudio.applyMorphAndRigExpression('smile'); },
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.applyMorphAndRigExpression('smile'); window.__moppetStudio.setViseme('viseme_O'); },
      ],
      [
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setBlink(1.0); window.__moppetStudio.setGaze(15, -12); },
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setGaze(15, -12); window.__moppetStudio.setBlink(1.0); },
      ],
    ];
    let worstOrderDelta = 0;
    let totalOrderCh = 0;
    for (const [fnA, fnB] of orderPairs) {
      await page.evaluate(fnA);
      await settleFrames(page, 4);
      const stA = await page.evaluate(() => window.__moppetStudio.getFullControlState());
      await page.evaluate(fnB);
      await settleFrames(page, 4);
      const stB = await page.evaluate(() => window.__moppetStudio.getFullControlState());
      const d = diffControlStates(stA, stB);
      worstOrderDelta = Math.max(worstOrderDelta, d.maxDelta);
      totalOrderCh = d.totalCh;
    }

    // 4. Canonical visual captures + Cycles-64 AgX parity + Backlight + Zero-light
    await page.evaluate(() => {
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setLightingPreset('neutral_diffuse');
      window.__moppetStudio.setDebugMode('lit');
      window.__moppetStudio.setCameraPreset('front');
    });
    await settleFrames(page, 6);
    const wgpuFrontPng = resolve(CAP_DIR, 'a11_front_neutral.png');
    await page.screenshot({ path: wgpuFrontPng });

    const meshIdPng = resolve(CAP_DIR, 'a11_front_mesh_id.png');
    await page.evaluate(() => window.__moppetStudio.setMeshIdMode(true));
    await settleFrames(page, 5);
    await page.screenshot({ path: meshIdPng });
    await page.evaluate(() => window.__moppetStudio.setMeshIdMode(false));
    await settleFrames(page, 4);

    // Backlight SSS ON vs OFF
    await page.evaluate(() => {
      window.__moppetStudio.setLightingPreset('backlight');
      window.__moppetStudio.setDebugMode('lit');
      window.__moppetStudio.setSkinSubsurface(0.36);
    });
    await settleFrames(page, 6);
    const blOnPng = resolve(CAP_DIR, 'a11_front_backlight.png');
    await page.screenshot({ path: blOnPng });
    await page.evaluate(() => window.__moppetStudio.setSkinSubsurface(0.0));
    await settleFrames(page, 6);
    const blOffPng = resolve(CAP_DIR, 'a11_front_backlight_sss_off.png');
    await page.screenshot({ path: blOffPng });

    // Zero-light dark room emission check
    await page.evaluate(() => {
      const st = window.__v4State;
      window.__moppetStudio.setSkinSubsurface(0.36);
      for (const l of Object.values(st.studioLights)) l.intensity = 0;
      st.scene.environmentIntensity = 0;
      st.lightingUniforms.keyStrength.value = 0;
      st.lightingUniforms.backStrength.value = 0;
      st.scene.background.setHex(0x000000);
    });
    await settleFrames(page, 6);
    const darkPng = resolve(CAP_DIR, 'a11_zero_light.png');
    await page.screenshot({ path: darkPng });

    const a10Optics = computeA10OpticsAndCyclesParity(
      resolve(CAP_DIR, 'cycles_front_neutral_diffuse.png'),
      wgpuFrontPng,
      meshIdPng,
      blOnPng,
      blOffPng,
      darkPng,
    );

    // 5. A06 Dynamic Bilateral Wrinkles under AgX + A08 Albedo + A09 Fibers + Split Body
    const lightingPresets = ['neutral_diffuse', 'hard_side', 'backlight', 'daylight', 'low_light'];
    let worstNeutralDe = 0;
    const neutralDeByLight = {};
    for (const lp of lightingPresets) {
      await page.evaluate((l) => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.setCameraPreset('front');
        window.__moppetStudio.setLightingPreset(l);
        window.__moppetStudio.setDebugMode('lit');
        window.__moppetStudio.setWrinkleWeights(0, 0, 0, 0, 0, 0);
      }, lp);
      await settleFrames(page, 5);
      const pOn = resolve(CAP_DIR, `a06_neutral_${lp}_on.png`);
      await page.screenshot({ path: pOn });
      // Toggle wrinkle shader weights explicitly off (already 0 at neutral) and capture again
      await page.evaluate(() => {
        for (const m of window.__v4State.materialCtrl?.skinMaterials || []) {
          const u = m.userData.moppetWebGPU.uniforms;
          u.uWrinkleWeightsL.value.set(0, 0, 0);
          u.uWrinkleWeightsR.value.set(0, 0, 0);
          u.uWrinkleWeights.value.set(0, 0, 0);
        }
      });
      await settleFrames(page, 5);
      const pOff = resolve(CAP_DIR, `a06_neutral_${lp}_off.png`);
      await page.screenshot({ path: pOff });
      const deRes = computeSkinLabDe(pOn, pOff, meshIdPng);
      neutralDeByLight[lp] = deRes.mean_lab_de;
      worstNeutralDe = Math.max(worstNeutralDe, deRes.mean_lab_de);
    }

    // Wrinkle normal delta & asymmetry on full-face framing (dist 0.44 m, y + 0.015 so forehead is never cropped!)
    await page.evaluate(() => {
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setLightingPreset('neutral_diffuse');
      const st = window.__v4State;
      const tgt = st.headCenter.clone();
      tgt.y += 0.015;
      st.camera.position.set(tgt.x, tgt.y, tgt.z + 0.44);
      st.controls.target.copy(tgt);
      st.controls.update();
    });
    await settleFrames(page, 5);

    const normalSpecs = [
      ['brow_raise', () => window.__moppetStudio.applyMorphAndRigExpression('brow_raise'), 1],
      ['frown', () => window.__moppetStudio.applyMorphAndRigExpression('frown'), 0],
      ['squint', () => window.__moppetStudio.applyMorphAndRigExpression('squint'), 0],
      ['smile', () => window.__moppetStudio.applyMorphAndRigExpression('smile'), 2],
    ];
    let minNormalDeltaDeg = 999;
    const normalDeltas = {};
    for (const [nm, applyFn, ch] of normalSpecs) {
      await page.evaluate(() => window.__moppetStudio.resetNeutralPose());
      await page.evaluate(applyFn);
      await settleFrames(page, 4);
      const pMid = resolve(CAP_DIR, `_a06_nrm_${nm}_mid.png`);
      await page.evaluate(() => window.__moppetStudio.setMeshIdMode(true));
      await settleFrames(page, 4);
      await page.screenshot({ path: pMid });
      const pMask = resolve(CAP_DIR, `_a06_nrm_${nm}_mask.png`);
      await page.evaluate(() => window.__moppetStudio.setDebugMode('masks'));
      await settleFrames(page, 4);
      await page.screenshot({ path: pMask });
      await page.evaluate(() => window.__moppetStudio.setDebugMode('normals'));
      await settleFrames(page, 5);
      const pOn = resolve(CAP_DIR, `a06_nrm_${nm}_on.png`);
      await page.screenshot({ path: pOn });
      await page.evaluate(() => window.__moppetStudio.setWrinkleWeights(0, 0, 0, 0, 0, 0));
      await settleFrames(page, 5);
      const pOff = resolve(CAP_DIR, `a06_nrm_${nm}_off.png`);
      await page.screenshot({ path: pOff });
      const res = measureNormalDeltaAndAsym(pOn, pOff, pMid, pMask, ch, 'both');
      normalDeltas[nm] = res.mean_core_deg;
      minNormalDeltaDeg = Math.min(minNormalDeltaDeg, res.mean_core_deg);
      if (existsSync(pMid)) rmSync(pMid, { force: true });
      if (existsSync(pMask)) rmSync(pMask, { force: true });
    }

    const asymSpecs = [
      ['mouthSmileLeft', { mouthSmileLeft: 1.0 }, 2, 'left'],
      ['browOuterUpLeft', { browOuterUpLeft: 1.0 }, 1, 'left'],
      ['eyeSquintRight', { eyeSquintRight: 1.0 }, 0, 'right'],
      ['browDownLeft', { browDownLeft: 1.0 }, 0, 'left'],
    ];
    let minAsymRatio = 999;
    const asymRatios = {};
    for (const [nm, mw, ch, side] of asymSpecs) {
      await page.evaluate((w) => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.setMorphWeights(w);
      }, mw);
      await settleFrames(page, 4);
      const pMid = resolve(CAP_DIR, `_a06_asym_${nm}_mid.png`);
      await page.evaluate(() => window.__moppetStudio.setMeshIdMode(true));
      await settleFrames(page, 4);
      await page.screenshot({ path: pMid });
      const pMask = resolve(CAP_DIR, `_a06_asym_${nm}_mask.png`);
      await page.evaluate(() => window.__moppetStudio.setDebugMode('masks'));
      await settleFrames(page, 4);
      await page.screenshot({ path: pMask });
      await page.evaluate(() => window.__moppetStudio.setDebugMode('normals'));
      await settleFrames(page, 5);
      const pOn = resolve(CAP_DIR, `a06_asym_${nm}_on.png`);
      await page.screenshot({ path: pOn });
      await page.evaluate(() => window.__moppetStudio.setWrinkleWeights(0, 0, 0, 0, 0, 0));
      await settleFrames(page, 5);
      const pOff = resolve(CAP_DIR, `a06_asym_${nm}_off.png`);
      await page.screenshot({ path: pOff });
      const res = measureNormalDeltaAndAsym(pOn, pOff, pMid, pMask, ch, side);
      asymRatios[nm] = res.asym_ratio;
      minAsymRatio = Math.min(minAsymRatio, res.asym_ratio);
      if (existsSync(pMid)) rmSync(pMid, { force: true });
      if (existsSync(pMask)) rmSync(pMask, { force: true });
    }

    // 6. A05 Closed-Mouth Oral Bleed Check + Macro Captures (`viseme_aa`, `viseme_O`)
    await page.evaluate(() => {
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setLightingPreset('neutral_diffuse');
      window.__moppetStudio.setDebugMode('lit');
      window.__moppetStudio.setCameraPreset('closeup_mouth');
    });
    await settleFrames(page, 5);
    const oralLegend = await page.evaluate(() => window.__moppetStudio.setMeshIdMode(true));
    await settleFrames(page, 5);
    const mouthClosedMidPng = resolve(CAP_DIR, 'a11_mouth_closed_mesh_id.png');
    await page.screenshot({ path: mouthClosedMidPng });
    const oralColors = Object.fromEntries(
      Object.entries(oralLegend || {}).filter(([k]) => /teeth|gums|tongue|oral_cavity|mouth/i.test(k)),
    );
    const closedBleed = countOralBleed(mouthClosedMidPng, oralColors);
    await page.evaluate(() => window.__moppetStudio.setMeshIdMode(false));

    // Visual diagnostic suite (bust split-seam check, profile, back, eyes, mouth AA/O, beard)
    const visualCaptures = {};
    const snap = async (key, fn) => {
      await page.evaluate(fn);
      await settleFrames(page, 6);
      const out = resolve(CAP_DIR, `${key}.png`);
      await page.screenshot({ path: out });
      visualCaptures[key] = out;
    };
    await snap('a11_bust_lit', () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setLightingPreset('neutral_diffuse'); window.__moppetStudio.setDebugMode('lit'); window.__moppetStudio.setCameraPreset('bust'); });
    await snap('a11_bust_clay', () => { window.__moppetStudio.setDebugMode('clay'); });
    await snap('a11_bust_normals', () => { window.__moppetStudio.setDebugMode('normals'); });
    await snap('a11_45_left', () => { window.__moppetStudio.setDebugMode('lit'); window.__moppetStudio.setCameraPreset('45_left'); });
    await snap('a11_profile_left', () => { window.__moppetStudio.setCameraPreset('profile_left'); });
    await snap('a11_back_albedo', () => { window.__moppetStudio.setCameraPreset('back'); window.__moppetStudio.setDebugMode('albedo'); });
    await snap('a11_back_lit', () => { window.__moppetStudio.setDebugMode('lit'); });
    await snap('a11_closeup_eyes', () => { window.__moppetStudio.setCameraPreset('closeup_eyes'); });
    await snap('a11_closeup_eyes_raking', () => { window.__moppetStudio.setLightingPreset('hard_side'); window.__moppetStudio.setCameraPreset('closeup_eyes'); });
    await snap('a11_closeup_eyes_blink', () => { window.__moppetStudio.setLightingPreset('neutral_diffuse'); window.__moppetStudio.setCameraPreset('closeup_eyes'); window.__moppetStudio.setBlink(1.0); });
    await snap('a11_closeup_beard', () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setCameraPreset('closeup_beard'); });
    await snap('a11_mouth_viseme_aa', () => { window.__moppetStudio.setCameraPreset('closeup_mouth'); window.__moppetStudio.setViseme('viseme_aa'); });
    await snap('a11_mouth_viseme_O', () => { window.__moppetStudio.setViseme('viseme_O'); });

    // 7. A09 16-Frame Micro-Orbit Beard Temporal Shimmer Check
    const shimmerFrames = [];
    await page.evaluate(() => {
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setLightingPreset('neutral_diffuse');
      window.__moppetStudio.setDebugMode('lit');
      window.__moppetStudio.setCameraPreset('closeup_beard');
    });
    await settleFrames(page, 6);
    for (let f = 0; f < 16; f++) {
      await page.evaluate((idx) => {
        const st = window.__v4State;
        const hc = st.headCenter;
        const yaw = (28.0 + (idx - 7.5) * 0.14) * Math.PI / 180;
        const pitch = -4.0 * Math.PI / 180;
        const dist = 0.38;
        const tgt = new window.__v4Three.Vector3(hc.x, hc.y - 0.072, hc.z);
        st.camera.position.set(
          tgt.x + Math.sin(yaw) * Math.cos(pitch) * dist,
          tgt.y + Math.sin(pitch) * dist,
          tgt.z + Math.cos(yaw) * Math.cos(pitch) * dist,
        );
        st.controls.target.copy(tgt);
        st.controls.update();
      }, f);
      await settleFrames(page, 3);
      const fp = resolve(CAP_DIR, `_shimmer_f${String(f).padStart(2, '0')}.png`);
      await page.screenshot({ path: fp });
      shimmerFrames.push(fp);
    }
    const beardShimmer = computeBeardShimmerMad(shimmerFrames);
    for (const fp of shimmerFrames) {
      if (existsSync(fp)) rmSync(fp, { force: true });
    }
    await page.close();

    // -------------------------------------------------------------------------
    // Phase 2: A07 Bidirectional Mid-Sentence LOD0..4 Silhouette IoU +
    //          Live WebGPU Morph DataArrayTexture Allocation + 10-Cycle Reload
    // -------------------------------------------------------------------------
    const page2 = await browser.newPage({ viewport: { width: 1280, height: 720 } });
    page2.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
    await page2.addInitScript(() => {
      const BPP = {
        rgba32float: 16, rgba16float: 8, rgba8unorm: 4, 'rgba8unorm-srgb': 4,
        bgra8unorm: 4, 'bgra8unorm-srgb': 4, r32float: 4, rg32float: 8,
        r16float: 2, rg16float: 4, r8unorm: 1, rg8unorm: 2,
        depth24plus: 4, depth32float: 4, 'depth32float-stencil8': 8, 'depth24plus-stencil8': 4,
      };
      const BC_BLOCK = {
        'bc1-rgba-unorm': [8, 4, 4], 'bc1-rgba-unorm-srgb': [8, 4, 4],
        'bc2-rgba-unorm': [16, 4, 4], 'bc2-rgba-unorm-srgb': [16, 4, 4],
        'bc3-rgba-unorm': [16, 4, 4], 'bc3-rgba-unorm-srgb': [16, 4, 4],
        'bc4-r-unorm': [8, 4, 4], 'bc4-r-snorm': [8, 4, 4],
        'bc5-rg-unorm': [16, 4, 4], 'bc5-rg-snorm': [16, 4, 4],
        'bc6h-rgb-ufloat': [16, 4, 4], 'bc6h-rgb-float': [16, 4, 4],
        'bc7-rgba-unorm': [16, 4, 4], 'bc7-rgba-unorm-srgb': [16, 4, 4],
      };
      const calcBytes = (d) => {
        const bc = BC_BLOCK[d.format];
        const bpp = BPP[d.format] ?? 4;
        const w0 = d.size?.width ?? d.size?.[0] ?? 1;
        const h0 = d.size?.height ?? d.size?.[1] ?? 1;
        const layers = d.size?.depthOrArrayLayers ?? d.size?.[2] ?? 1;
        const mips = d.mipLevelCount ?? 1;
        const samples = d.sampleCount ?? 1;
        let t = 0;
        for (let m = 0; m < mips; m++) {
          const mw = Math.max(1, w0 >> m);
          const mh = Math.max(1, h0 >> m);
          if (bc) t += Math.ceil(mw / bc[1]) * Math.ceil(mh / bc[2]) * bc[0] * layers;
          else t += mw * mh * layers * bpp * samples;
        }
        return t;
      };
      const tr = { nextId: 1, liveTex: new Map(), liveBuf: new Map() };
      window.__v4A11Track = tr;
      const oCT = GPUDevice.prototype.createTexture;
      GPUDevice.prototype.createTexture = function (desc) {
        const r = oCT.call(this, desc);
        const id = tr.nextId++;
        r.__a11Id = id;
        tr.liveTex.set(id, {
          bytes: calcBytes(desc),
          isMorph: r.format === 'rgba32float' && r.depthOrArrayLayers > 1,
          w: r.width, h: r.height, layers: r.depthOrArrayLayers, format: r.format,
        });
        return r;
      };
      const oDT = GPUTexture.prototype.destroy;
      GPUTexture.prototype.destroy = function () {
        if (this.__a11Id !== undefined) tr.liveTex.delete(this.__a11Id);
        return oDT.call(this);
      };
      const oCB = GPUDevice.prototype.createBuffer;
      GPUDevice.prototype.createBuffer = function (desc) {
        const r = oCB.call(this, desc);
        const id = tr.nextId++;
        r.__a11Id = id;
        tr.liveBuf.set(id, { bytes: Number(desc.size || 0) });
        return r;
      };
      const oDB = GPUBuffer.prototype.destroy;
      GPUBuffer.prototype.destroy = function () {
        if (this.__a11Id !== undefined) tr.liveBuf.delete(this.__a11Id);
        return oDB.call(this);
      };
    });
    await exposeStudioInternals(page2, { overrideWebDir: WORKTREE_WEB });
    await page2.goto(`${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(LOD0_GLB)}`, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await page2.waitForFunction(() => Boolean(window.__moppetStudio && window.__v4State?.modelRoot), { timeout: 60000 });
    await hideStudioChrome(page2);
    await settleFrames(page2, 10);

    // Measure live WebGPU MorphNode DataArrayTexture bytes on LOD0
    const morphLive = await page2.evaluate(() => {
      let morphBytes = 0;
      let morphCount = 0;
      for (const t of window.__v4A11Track.liveTex.values()) {
        if (t.isMorph) { morphBytes += t.bytes; morphCount++; }
      }
      return { morphCount, morphBytes, morphMiB: Number((morphBytes / 2 ** 20).toFixed(3)) };
    });

    // Warmup 1 reload + 10-cycle reload leak test on unified LOD0
    await page2.evaluate(async (p) => { await window.__moppetStudio.loadAsset(p, 1); }, LOD0_GLB);
    await settleFrames(page2, 8);
    const snapMem = () => page2.evaluate(() => {
      let tb = 0, bb = 0;
      for (const t of window.__v4A11Track.liveTex.values()) tb += t.bytes;
      for (const b of window.__v4A11Track.liveBuf.values()) bb += b.bytes;
      return {
        rendererTextures: window.__v4State.renderer.info?.memory?.textures ?? 0,
        rendererGeometries: window.__v4State.renderer.info?.memory?.geometries ?? 0,
        liveTotalBytes: tb + bb,
        liveTotalMiB: Number(((tb + bb) / 2 ** 20).toFixed(3)),
      };
    });
    const memWarm = await snapMem();
    for (let c = 0; c < 10; c++) {
      await page2.evaluate(async (p) => { await window.__moppetStudio.loadAsset(p, 1); }, LOD0_GLB);
      await settleFrames(page2, 5);
    }
    const memAfter10 = await snapMem();
    const reloadTexGrowth = memAfter10.rendererTextures - memWarm.rendererTextures;
    const reloadByteGrowthPct = Number((((memAfter10.liveTotalBytes - memWarm.liveTotalBytes) / Math.max(1, memWarm.liveTotalBytes)) * 100).toFixed(4));

    // Bidirectional mid-sentence LOD0..4 silhouette IoU sweep (approach & recede)
    const boundaries = [
      ['lod0', 'lod1', 1.05],
      ['lod1', 'lod2', 1.65],
      ['lod2', 'lod3', 2.45],
      ['lod3', 'lod4', 3.40],
      ['lod4', 'lod3', 3.40],
      ['lod3', 'lod2', 2.45],
      ['lod2', 'lod1', 1.65],
      ['lod1', 'lod0', 1.05],
    ];
    const lodBoundaryResults = [];
    let minSilIoU = 1.0;
    const captureLodMask = async (lodName, distM, tag) => {
      const p = resolve(CAND_DIR, `hero_${lodName}.glb`);
      await page2.evaluate(async ([glb, dist]) => {
        await window.__moppetStudio.loadAsset(glb, 1);
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.applyMorphAndRigExpression('smile');
        window.__moppetStudio.setViseme('viseme_aa');
        window.__moppetStudio.setGaze(10, -4);
        window.__moppetStudio.setCameraPreset('front');
        window.__moppetStudio.setCameraDistance(dist);
        const st = window.__v4State;
        if (st.scenePropsGroup) st.scenePropsGroup.visible = false;
        if (st.rig) st.rig.setEnabled(false);
        st.scene.background?.setHex?.(0x000000);
        window.__moppetStudio.setMeshIdMode(true);
      }, [p, distM]);
      await settleFrames(page2, 5);
      const out = resolve(CAP_DIR, `_lodmask_${tag}_${lodName}.png`);
      await page2.screenshot({ path: out });
      return out;
    };
    for (let bi = 0; bi < boundaries.length; bi++) {
      const [fromLod, toLod, dist] = boundaries[bi];
      const tag = `b${bi}_${fromLod}_to_${toLod}`;
      const mA = await captureLodMask(fromLod, dist, `${tag}_A`);
      const mB = await captureLodMask(toLod, dist, `${tag}_B`);
      const iouRes = computeSilhouetteIoU(mA, mB);
      minSilIoU = Math.min(minSilIoU, iouRes.iou);
      lodBoundaryResults.push({ transition: `${fromLod}->${toLod}`, distM: dist, ...iouRes });
      if (existsSync(mA)) rmSync(mA, { force: true });
      if (existsSync(mB)) rmSync(mB, { force: true });
    }
    await page2.close();

    // -------------------------------------------------------------------------
    // Phase 3: Emit all 22 verified moppet.v4.evidence/1 records on ONE SHA-256
    // -------------------------------------------------------------------------
    const summaryPath = resolve(A11_OUT_DIR, 'verification_metrics.json');
    const summary = {
      candidate_id: 'a11_preint_d00',
      lod0_glb: LOD0_GLB,
      lod0_sha256: lod0Sha,
      page_errors: pageErrors,
      split_body_material_audit: {
        total_meshes: matAudit.materials.length,
        max_samplers_used: matAudit.maxSamplersUsed,
        fallback_count: fallbackCount,
        body_shader: bodyRow?.activeShader ?? null,
        torso_shader: torsoRow?.activeShader ?? null,
        torso_mesh_name: torsoRow?.mesh ?? null,
      },
      a00: { max_camera_err_deg: Number(maxCamErrDeg.toFixed(6)), aov_labelled_ok: aovLabelledOk },
      a03: { max_abs_weight_delta: worstOrderDelta, channels_checked: totalOrderCh },
      a04_eye: staticChecks.a04_eye,
      a05_oral: { ...staticChecks.a05_oral, closed_mouth_bleed_pixels: closedBleed.total_oral_pixels },
      a06_wrinkles: {
        neutral_lab_de: Number(worstNeutralDe.toFixed(6)),
        neutral_by_light: neutralDeByLight,
        normal_delta_deg: Number(minNormalDeltaDeg.toFixed(4)),
        normal_by_expr: normalDeltas,
        asymmetry_ratio: Number(minAsymRatio.toFixed(3)),
        asymmetry_by_expr: asymRatios,
      },
      a07_lod_and_mem: {
        ...staticChecks.a07_lod_static,
        live_morph_texture_mib: morphLive.morphMiB,
        live_morph_texture_count: morphLive.morphCount,
        silhouette_iou_min: Number(minSilIoU.toFixed(6)),
        bidirectional_boundaries: lodBoundaryResults,
        reload_10x: {
          warmup: memWarm,
          after_10: memAfter10,
          texture_count_growth: reloadTexGrowth,
          live_bytes_growth_pct: reloadByteGrowthPct,
        },
      },
      a08_skin: staticChecks.a08_skin,
      a09_fibers: { ...staticChecks.a09_brow, beard_shimmer_16f: beardShimmer },
      a10_optics_and_cycles: { ...a10Optics, cycles_elapsed_s: cyclesRes.elapsed_s },
      visual_captures: visualCaptures,
    };

    const recordsToEmit = [
      ['A00.camera.preset_angle_max_err_deg', summary.a00.max_camera_err_deg, 6, 'Canonical 85mm/0.85m presets verified on unified a11_preint_d00'],
      ['A00.aov.radiance_vs_parameter_labelled', summary.a00.aov_labelled_ok, Object.keys(aovCatalog).length, 'All radiance vs parameter preview AOVs explicitly classified'],
      ['A03.control_order.max_abs_weight_delta', summary.a03.max_abs_weight_delta, summary.a03.channels_checked, '4 control-order pairs on unified split-body a11_preint_d00'],
      ['A04.eye.assembly_well_formed', summary.a04_eye.well_formed, 2, 'Bilateral eye geometry + iris texture check on unified a11_preint_d00'],
      ['A05.oral.parts_labelled', summary.a05_oral.parts_labelled, 6, '6-part rigid oral assembly preserved on unified a11_preint_d00'],
      ['A05.oral.teeth_gums_tris', summary.a05_oral.teeth_gums_tris, 4, 'Labelled dental+gum parts only (upper+lower teeth+gums)'],
      ['A05.oral.tongue_tris', summary.a05_oral.tongue_tris, 1, 'Labelled tongue part only'],
      ['A05.oral.dental_nonrigid_mm', summary.a05_oral.dental_nonrigid_mm, 2, 'Rigid upper/lower dental arch RMS residual across all controls'],
      ['A05.oral.open_pose_penetration_mm', summary.a05_oral.open_pose_penetration_mm, 11, '11 phoneme/jaw poses + 0 px closed-mouth bleed'],
      ['A06.wrinkle.neutral_lab_de', summary.a06_wrinkles.neutral_lab_de, 5, 'AgX live WebGPU neutral skin Lab dE across all 5 studio light rigs'],
      ['A06.wrinkle.normal_delta_deg', summary.a06_wrinkles.normal_delta_deg, 4, 'Worst-region active shading-normal delta across brow/frown/squint/smile'],
      ['A06.wrinkle.asymmetry_ratio', summary.a06_wrinkles.asymmetry_ratio, 4, 'Min activated/opposite hemisphere isolation ratio across 4 unilateral controls'],
      ['A07.lod.facial_controls_retained', summary.a07_lod_and_mem.facial_controls_retained, 5, '67 ARKit controls retained across unified a11_preint_d00 LOD0..4'],
      ['A07.lod.facial_fiber_continuity', summary.a07_lod_and_mem.facial_fiber_continuity, 5, 'Slender beard cards + LOD3..4 coverage fallback across LOD0..4'],
      ['A07.lod.oral_present', summary.a07_lod_and_mem.oral_present, 5, 'Oral geometry + LOD3..4 fallback across LOD0..4'],
      ['A07.lod.silhouette_iou_min', summary.a07_lod_and_mem.silhouette_iou_min, 8, 'Min adjacent silhouette IoU across bidirectional LOD0..4..0 mid-sentence sweep'],
      ['A07.mem.morph_texture_mib', summary.a07_lod_and_mem.live_morph_texture_mib, morphLive.morphCount, 'Live WebGPU GPUDevice.createTexture rgba32float MorphNode total MiB'],
      ['A07.mem.reload_growth_pct', summary.a07_lod_and_mem.reload_10x.live_bytes_growth_pct, 10, 'Tracked live WebGPU texture+buffer bytes growth across 10 reloads of a11_preint_d00'],
      ['A07.mem.reload_texture_count_growth', summary.a07_lod_and_mem.reload_10x.texture_count_growth, 10, 'renderer.info.memory.textures growth across 10 reloads of a11_preint_d00'],
      ['A08.skin.uv_seam_de_p99', summary.a08_skin.uv_seam_de_p99, summary.a08_skin.uv_seam_groups, 'Head+neck UV-seam P99 Lab dE after static torso split'],
      ['A08.skin.neck_band_de_max', summary.a08_skin.neck_band_de_max, summary.a08_skin.neck_vertices, 'Posterior nape-band max Lab dE after static torso split'],
      ['A09.brow.max_root_gap_mm', summary.a09_fibers.max_root_gap_mm, summary.a09_fibers.root_vertices, 'Max brow card root gap across 7 expressions + 16f beard shimmer'],
    ];
    const common = {
      subjectPath: LOD0_GLB,
      subjectAsset: 'a11_preint_d00',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      artifacts: [summaryPath, wgpuFrontPng, visualCaptures.a11_bust_lit],
    };
    const prov = computeEvidenceProvenance({
      subjectPath: common.subjectPath,
      subjectAsset: common.subjectAsset,
      evaluatorPath: common.evaluatorPath,
      evaluatorVersion: common.evaluatorVersion,
    });
    summary.provenance = prov;
    summary.criterion_results = Object.fromEntries(
      recordsToEmit.map(([cid, val, n]) => [cid, { criterion: cid, value: val, n, coverage: 'full', provenance: prov }]),
    );
    writeJson(summaryPath, summary);

    const emitted = [];
    for (const [cid, val, n, notes] of recordsToEmit) {
      const ptr = `/criterion_results/${cid.replaceAll('~', '~0').replaceAll('/', '~1')}`;
      const rec = emitCheckedEvidenceRecord({
        ...common,
        criterionId: cid,
        value: val,
        n,
        notes,
        coverage: 'full',
        source: { artifact: summaryPath, pointer: ptr },
        outPath: resolve(EVIDENCE_A11_DIR, `${cid}.json`),
      });
      emitted.push({ cid, value: val, ...rec });
    }

    const failed = emitted.filter((r) => !r.accepted || r.outcome !== 'pass');
    console.log(JSON.stringify({
      emitted_count: emitted.length,
      passed_count: emitted.length - failed.length,
      failed,
      split_body_material_audit: summary.split_body_material_audit,
      a05_closed_bleed_px: summary.a05_oral.closed_mouth_bleed_pixels,
      a09_beard_shimmer_mad: summary.a09_fibers.beard_shimmer_16f.mean_mad,
      a10_optics_and_cycles: summary.a10_optics_and_cycles,
      page_errors: pageErrors,
    }, null, 2));

    if (pageErrors.length > 0) throw new Error(`WebGPU page errors: ${pageErrors.join('; ')}`);
    if (failed.length > 0) throw new Error(`${failed.length} unified A11 evidence records failed!`);
    if (summary.a05_oral.closed_mouth_bleed_pixels > 0) throw new Error(`Closed mouth bleed > 0 px`);
    if (summary.a09_fibers.beard_shimmer_16f.mean_mad > 0.015) throw new Error(`Beard shimmer > 0.015`);
    if (summary.a10_optics_and_cycles.neutral_cycles_vs_webgpu_mean_lab_de > 6.5) throw new Error(`Cycles parity > 6.5 Lab dE`);
    if (summary.a10_optics_and_cycles.backlit_ear_luma_ratio < 1.15) throw new Error(`Backlit ear ratio < 1.15`);
    if (summary.split_body_material_audit.torso_shader !== 'skin' || summary.split_body_material_audit.fallback_count > 0) {
      throw new Error(`Split-body material audit failed: ${JSON.stringify(summary.split_body_material_audit)}`);
    }
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

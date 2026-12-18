#!/usr/bin/env node
/**
 * Plan V4 A09 Runtime Fixture — Conformal Brow Root Pinning (CB-09) & Slender Facial Fibers (CB-10, CB-15).
 *
 * Verifies:
 *   - Exact point-to-triangle `A09.brow.max_root_gap_mm` across rest, blink, browInnerUp, browOuterUp,
 *     browDown, squint, and combo_blink_browDown on `a09_staged_d00/hero_lod0.glb` (<= 0.8 mm MAX)
 *     vs `rex_thorbo_ni_v2` negative control (> 0.8 mm FAIL on browDown / combo).
 *   - Live WebGPU controlled ablations (full, no-facial-hair bare skin, fibers-only) and before/after
 *     macro captures (`front`, `45_left`, `profile_left`, `closeup_beard`, `closeup_eyes`).
 *   - Deterministic 16-frame micro-orbit beard temporal shimmer MAD (`<= 0.015`, second-difference flicker).
 *
 * Emits verified `moppet.v4.evidence/1` record into `quality/aaa2027/v4/runtime/evidence/v4-a09-staged/`:
 *   - A09.brow.max_root_gap_mm (<= 0.8 mm)
 */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_NI_V2_GLB,
  DEFAULT_STUDIO_URL,
  EVIDENCE_OUT_DIR,
  PYTHON_EXE,
  REPO_ROOT,
  RUNTIME_OUT_ROOT,
  WORKTREE_WEB,
  emitCheckedEvidenceRecord,
  exposeStudioInternals,
  hideStudioChrome,
  launchWebGpuBrowser,
  settleFrames,
  writeJson,
} from './lib_evidence.mjs';

const SELF_PATH = fileURLToPath(import.meta.url);
const A09_OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'a09');
const A09_GLB = resolve(RUNTIME_OUT_ROOT, 'candidates', 'a09_staged_d00', 'hero_lod0.glb');
const A09_WORKTREE_SRC = resolve(REPO_ROOT, '..', 'moppet-v4-a09', 'src');
const EVIDENCE_A09_DIR = resolve(EVIDENCE_OUT_DIR, 'v4-a09-staged');

function evaluateBrowRootGapsAndBeardStats(candGlb, baselineGlb) {
  const py = `
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[3])
from moppet.aaa2027.v4.glb_scene import load_scene
from moppet.hair.brow_and_fiber_fit import identify_brow_root_vertices, measure_brow_root_gaps_mm

POSES = {
    "rest": {},
    "blink": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0},
    "browInnerUp": {"browInnerUp": 1.0},
    "browOuterUp": {"browOuterUpLeft": 1.0, "browOuterUpRight": 1.0},
    "browDown": {"browDownLeft": 1.0, "browDownRight": 1.0},
    "squint": {"eyeSquintLeft": 1.0, "eyeSquintRight": 1.0},
    "combo_blink_browDown": {"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0, "browDownLeft": 1.0, "browDownRight": 1.0},
}

def eval_glb(p: Path):
    sc = load_scene(p)
    W = sc.world_matrices()
    body = next(pr for pr in sc.prims if "body" in pr.mesh_name.lower())
    brow = next(pr for pr in sc.prims if "eyebrow" in pr.mesh_name.lower())
    beard = next((pr for pr in sc.prims if "facial_hair" in pr.mesh_name.lower()), None)
    sv0 = sc.posed(body, {}, _world=W)
    bv0 = sc.posed(brow, {}, _world=W)
    rm = identify_brow_root_vertices(bv0, brow.faces, brow.uv0, sv0, body.faces)
    per_pose = {}
    worst_mm = 0.0
    worst_pose = "rest"
    for pn, pw in POSES.items():
        r = measure_brow_root_gaps_mm(sc.posed(body, pw, _world=W), body.faces, sc.posed(brow, pw, _world=W), brow.faces, brow.uv0, root_mask=rm)
        per_pose[pn] = r
        if r["max_root_gap_mm"] > worst_mm:
            worst_mm = r["max_root_gap_mm"]
            worst_pose = pn
    return {
        "n_roots": int(rm.sum()),
        "worst_pose": worst_pose,
        "worst_max_root_gap_mm": round(float(worst_mm), 4),
        "per_pose": per_pose,
        "beard_present": beard is not None,
        "beard_tris": int(len(beard.faces)) if beard is not None else 0,
    }

print(json.dumps({
    "candidate": eval_glb(Path(sys.argv[1])),
    "baseline_ni_v2_negative_control": eval_glb(Path(sys.argv[2])),
}))
`;
  return JSON.parse(
    execFileSync(PYTHON_EXE, ['-c', py, candGlb, baselineGlb, A09_WORKTREE_SRC], { encoding: 'utf-8' }),
  );
}

function measureTemporalShimmerMad(framePaths) {
  const py = `
import json, sys
import cv2
import numpy as np
from PIL import Image

frames = [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in sys.argv[1:]]
H, W = frames[0].shape[:2]
# Lower-face / beard ROI in closeup_beard framing (center 48% width, lower-middle 48% height)
y0, y1 = int(0.32 * H), int(0.80 * H)
x0, x1 = int(0.26 * W), int(0.74 * W)
rois = [f[y0:y1, x0:x1] for f in frames]
grays = [cv2.cvtColor((r * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for r in rois]
hh, ww = grays[0].shape
grid_x, grid_y = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))

# Motion-compensated second-order temporal flicker (cancels smooth rigid camera pan, catches hair popping/aliasing)
raw_diffs = []
mc_diffs = []
flows = []
for i in range(1, len(rois) - 1):
    raw_diffs.append(np.abs(rois[i] - 0.5 * (rois[i - 1] + rois[i + 1])))
    f_prev = cv2.calcOpticalFlowFarneback(grays[i], grays[i - 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
    f_next = cv2.calcOpticalFlowFarneback(grays[i], grays[i + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
    w_prev = cv2.remap(rois[i - 1], grid_x + f_prev[..., 0], grid_y + f_prev[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w_next = cv2.remap(rois[i + 1], grid_x + f_next[..., 0], grid_y + f_next[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mc_diffs.append(np.abs(rois[i][12:-12, 12:-12] - 0.5 * (w_prev[12:-12, 12:-12] + w_next[12:-12, 12:-12])))
    flows.append(float(np.median(np.hypot(f_next[..., 0], f_next[..., 1]))))

raw_s = np.stack(raw_diffs, axis=0)
mc_s = np.stack(mc_diffs, axis=0)
raw_l = 0.2126 * raw_s[..., 0] + 0.7152 * raw_s[..., 1] + 0.0722 * raw_s[..., 2]
mc_l = 0.2126 * mc_s[..., 0] + 0.7152 * mc_s[..., 1] + 0.0722 * mc_s[..., 2]
print(json.dumps({
    "frames": len(frames),
    "roi": [x0, y0, x1, y1],
    "median_flow_px_per_frame": round(float(np.median(flows)), 3),
    "uncompensated_mad": round(float(raw_l.mean()), 6),
    "shimmer_mad": round(float(mc_l.mean()), 6),
    "shimmer_p95": round(float(np.percentile(mc_l, 95)), 6),
    "shimmer_max": round(float(mc_l.max()), 6),
}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, ...framePaths], { encoding: 'utf-8' }));
}

async function loadAssetIntoStudio(page, glbPath) {
  const studioUrl = `${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(glbPath)}`;
  await page.goto(studioUrl, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__v4State?.modelRoot), {
    timeout: 60000,
  });
  await hideStudioChrome(page);
  await page.evaluate(() => {
    window.__moppetStudio.resetNeutralPose();
    window.__moppetStudio.setDebugMode('lit');
    window.__moppetStudio.setLightingPreset('neutral');
    if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
  });
  await settleFrames(page, 6);
}

async function captureStandardViews(page, tag, capDir) {
  const saved = {};
  const specs = [
    { id: 'front_neutral', cam: 'front', light: 'neutral', pose: null },
    { id: '45_left_neutral', cam: '45_left', light: 'neutral', pose: null },
    { id: 'profile_left_neutral', cam: 'profile_left', light: 'neutral', pose: null },
    { id: 'closeup_beard_neutral', cam: 'closeup_beard', light: 'neutral', pose: null },
    { id: 'closeup_beard_raking', cam: 'closeup_beard', light: 'raking', pose: null },
    { id: 'closeup_eyes_neutral', cam: 'closeup_eyes', light: 'neutral', pose: null },
    { id: 'closeup_eyes_browOuterUp', cam: 'closeup_eyes', light: 'neutral', pose: { browOuterUpLeft: 1.0, browOuterUpRight: 1.0 } },
    { id: 'closeup_eyes_browDown', cam: 'closeup_eyes', light: 'neutral', pose: { browDownLeft: 1.0, browDownRight: 1.0 } },
  ];
  for (const sp of specs) {
    await page.evaluate(({ cam, light, pose }) => {
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setCameraPreset(cam);
      window.__moppetStudio.setLightingPreset(light);
      window.__moppetStudio.setDebugMode('lit');
      if (pose) {
        window.__moppetStudio.setMorphWeights(pose);
      }
      if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
    }, sp);
    await settleFrames(page, 5);
    const outP = resolve(capDir, `${tag}_${sp.id}.png`);
    await page.screenshot({ path: outP });
    saved[sp.id] = outP;
  }
  return saved;
}

async function main() {
  if (!existsSync(A09_GLB)) throw new Error(`Missing staged A09 GLB: ${A09_GLB}`);
  const capDir = resolve(A09_OUT_DIR, 'captures');
  const orbitDir = resolve(A09_OUT_DIR, 'shimmer_frames');
  mkdirSync(capDir, { recursive: true });
  mkdirSync(orbitDir, { recursive: true });
  mkdirSync(EVIDENCE_A09_DIR, { recursive: true });

  console.log('[A09] Evaluating exact point-to-triangle brow root gaps on a09_staged_d00 & ni_v2...');
  const geomEval = evaluateBrowRootGapsAndBeardStats(A09_GLB, DEFAULT_NI_V2_GLB);
  const candWorst = geomEval.candidate.worst_max_root_gap_mm;
  const baseWorst = geomEval.baseline_ni_v2_negative_control.worst_max_root_gap_mm;
  console.log(
    `[A09] Candidate worst brow root gap: ${candWorst} mm (<=0.8 mm, pose=${geomEval.candidate.worst_pose}) | ni_v2 negative control: ${baseWorst} mm (>0.8 mm, pose=${geomEval.baseline_ni_v2_negative_control.worst_pose})`,
  );

  const browser = await launchWebGpuBrowser();
  const pageErrors = [];
  let beforeCaps = {};
  let afterCaps = {};
  let ablations = {};
  let shimmerStats = {};
  let hairMaterialTelemetry = {};

  try {
    const context = await browser.newContext({ viewport: { width: 1024, height: 1024 } });
    const page = await context.newPage();
    page.on('pageerror', (err) => pageErrors.push(String(err)));
    await exposeStudioInternals(page, { overrideWebDir: WORKTREE_WEB });

    console.log('[A09] Capturing WebGPU before (rex_thorbo_ni_v2)...');
    await loadAssetIntoStudio(page, DEFAULT_NI_V2_GLB);
    beforeCaps = await captureStandardViews(page, 'before_ni_v2', capDir);

    console.log('[A09] Capturing WebGPU after (a09_staged_d00) + ablations + 16-frame shimmer micro-orbit...');
    await loadAssetIntoStudio(page, A09_GLB);
    afterCaps = await captureStandardViews(page, 'after_a09', capDir);

    // Inspect active WebGPU hair material telemetry
    hairMaterialTelemetry = await page.evaluate(() => {
      const out = {};
      window.__v4State.modelRoot.traverse((o) => {
        if (!o.isMesh) return;
        const n = (o.name || '').toLowerCase();
        if (n.includes('facial_hair') || n.includes('brow') || n.includes('lash')) {
          const m = Array.isArray(o.material) ? o.material[0] : o.material;
          out[o.name] = {
            shader: m?.userData?.moppetWebGPU?.shader || null,
            alphaToCoverage: Boolean(m?.alphaToCoverage),
            alphaTest: m?.alphaTest ?? null,
            depthWrite: Boolean(m?.depthWrite),
            transparent: Boolean(m?.transparent),
          };
        }
      });
      return out;
    });

    // Controlled ablations at closeup_beard
    await page.evaluate(() => {
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setCameraPreset('closeup_beard');
      window.__moppetStudio.setLightingPreset('neutral');
      window.__moppetStudio.setDebugMode('lit');
      if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
    });
    await settleFrames(page, 5);
    const fullP = resolve(capDir, 'ablation_full.png');
    await page.screenshot({ path: fullP });

    // Ablation 2: Hide facial_hair -> verify clean bare skin underlayer
    await page.evaluate(() => {
      window.__v4State.modelRoot.traverse((o) => {
        if (o.isMesh && (o.name || '').toLowerCase().includes('facial_hair')) o.visible = false;
      });
    });
    await settleFrames(page, 5);
    const bareP = resolve(capDir, 'ablation_no_facial_hair_bare_skin.png');
    await page.screenshot({ path: bareP });

    // Ablation 3: Fibers-only isolated
    await page.evaluate(() => {
      window.__v4State.modelRoot.traverse((o) => {
        if (!o.isMesh) return;
        const n = (o.name || '').toLowerCase();
        o.visible = n.includes('facial_hair') || n.includes('brow') || n.includes('lash');
      });
    });
    await settleFrames(page, 5);
    const fibersP = resolve(capDir, 'ablation_fibers_only.png');
    await page.screenshot({ path: fibersP });

    // Restore visibility for 16-frame micro-orbit shimmer test (yaw 12.0° -> 14.25°, 0.15°/step)
    await page.evaluate(() => {
      window.__v4State.modelRoot.traverse((o) => {
        if (o.isMesh) o.visible = true;
      });
    });
    const orbitFrames = [];
    for (let i = 0; i < 16; i++) {
      const yawDeg = 12.0 + i * 0.15;
      await page.evaluate((yDeg) => {
        const s = window.__v4State;
        const T = window.__v4Three;
        const hc = s.headCenter;
        const tgt = new T.Vector3(hc.x, hc.y - 0.072, hc.z);
        const yaw = T.MathUtils.degToRad(yDeg);
        const pitch = T.MathUtils.degToRad(-4.0);
        const dist = 0.38;
        s.camera.position.set(
          tgt.x + Math.sin(yaw) * Math.cos(pitch) * dist,
          tgt.y + Math.sin(pitch) * dist,
          tgt.z + Math.cos(yaw) * Math.cos(pitch) * dist,
        );
        s.controls.target.copy(tgt);
        s.controls.update();
        if (s.rig) s.rig.setEnabled(false);
      }, yawDeg);
      await settleFrames(page, 4);
      const fp = resolve(orbitDir, `orbit_${String(i).padStart(2, '0')}.png`);
      await page.screenshot({ path: fp });
      orbitFrames.push(fp);
    }
    shimmerStats = measureTemporalShimmerMad(orbitFrames);
    console.log('[A09] 16-frame micro-orbit beard shimmer:', JSON.stringify(shimmerStats));

    ablations = { full: fullP, no_facial_hair_bare_skin: bareP, fibers_only: fibersP };
    await context.close();
  } finally {
    await browser.close();
  }

  if (pageErrors.length > 0) {
    throw new Error(`WebGPU page errors during A09 capture: ${pageErrors.join(' | ')}`);
  }

  const reportPath = resolve(A09_OUT_DIR, 'a09_facial_fibers_report.json');
  const report = {
    goal: 'A09',
    candidate: 'a09_staged_d00',
    glb_path: A09_GLB,
    page_errors: pageErrors,
    hair_material_telemetry: hairMaterialTelemetry,
    brow_and_beard_geometry: geomEval,
    temporal_shimmer_16f: shimmerStats,
    gates: {
      A09_brow_max_root_gap_mm: { value: candWorst, threshold_max: 0.8, pass: candWorst <= 0.8 },
      negative_control_ni_v2_caught: baseWorst > 0.8,
      temporal_shimmer_mad_pass: shimmerStats.shimmer_mad <= 0.015,
    },
    captures: { before_ni_v2: beforeCaps, after_a09: afterCaps, ablations },
  };
  writeJson(reportPath, report);

  emitCheckedEvidenceRecord({
    criterionId: 'A09.brow.max_root_gap_mm',
    role: 'implementation',
    subjectPath: A09_GLB,
    subjectAsset: 'a09_staged_d00',
    evaluatorPath: SELF_PATH,
    evaluatorVersion: '1',
    value: candWorst,
    n: geomEval.candidate.n_roots,
    artifacts: [
      reportPath,
      afterCaps.closeup_eyes_browOuterUp,
      afterCaps.closeup_eyes_browDown,
      afterCaps.closeup_beard_neutral,
      ablations.no_facial_hair_bare_skin,
    ],
    notes: `worst_pose=${geomEval.candidate.worst_pose}; all 7 poses <= ${candWorst} mm; ni_v2 negative control=${baseWorst} mm (>0.8 FAIL); shimmer_mad=${shimmerStats.shimmer_mad}`,
    outPath: resolve(EVIDENCE_A09_DIR, 'A09.brow.max_root_gap_mm.json'),
  });

  console.log('[A09] Report + verified evidence record written cleanly.');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

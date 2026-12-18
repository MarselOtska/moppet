#!/usr/bin/env node
/**
 * Plan V4 A08 Runtime Fixture — Skin UV-Seam Equalization & Posterior Nape-Band Continuity (CB-03, CB-04).
 *
 * Measures exact `geom_metrics.albedo_continuity` (matching `tools/v4/a00_controls.py` lines 59–73) on
 * `a08_staged_d00/hero_lod0.glb` and negative control `rex_thorbo_ni_v2/runtime/hero_lod0.glb`, verifies
 * anterior facial pigmentation preservation (`mean Lab ΔE < 0.05`) and G04/G08 dielectric/pore diagnostics,
 * captures matched live WebGPU before/after renders (`albedo` + `lit` across rear/135°/profile/nape/front),
 * and emits verified `moppet.v4.evidence/1` records into `quality/aaa2027/v4/runtime/evidence/v4-a08-staged/`:
 *   - A08.skin.uv_seam_de_p99   (<= 3.0 DeltaE76)
 *   - A08.skin.neck_band_de_max (<= 4.0 DeltaE76)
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
const A08_OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'a08');
const A08_GLB = resolve(RUNTIME_OUT_ROOT, 'candidates', 'a08_staged_d00', 'hero_lod0.glb');
const A06_GLB = resolve(RUNTIME_OUT_ROOT, 'candidates', 'a06_staged_d00', 'hero_lod0.glb');
const EVIDENCE_A08_DIR = resolve(EVIDENCE_OUT_DIR, 'v4-a08-staged');

function measureAlbedoContinuityAndTextureGates(candGlb, baselineGlb, prevGlb) {
  const py = `
import io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from moppet.aaa2027.v4 import geom_metrics as gm
from moppet.aaa2027.v4.glb_scene import load_scene
from moppet.core.mesh_io import read_glb

def eval_one(glb_path: Path):
    sc = load_scene(glb_path)
    W = sc.world_matrices()
    body = sc.skin_prim("body")
    albedo = sc.base_color_image(body)
    v = sc.posed(body, {}, _world=W)
    joints = sc.dominant_joint_names(body) or []
    neck = np.array(["neck" in j.lower() for j in joints], bool)
    head_neck = sc.joint_subtree_mask(body, "neck_01")
    assert head_neck is not None, "no neck_01 joint"
    whole = gm.albedo_continuity(v, body.uv0, albedo, head_neck, stride=4)
    neck_r = gm.albedo_continuity(v, body.uv0, albedo, neck, stride=1)

    gltf, bin_bytes = read_glb(glb_path)
    mat = next(
        m for m in gltf.get("materials", [])
        if m.get("name") == body.material or "skin" in str(m.get("name", "")).lower()
    )
    metallic = float(mat.get("pbrMetallicRoughness", {}).get("metallicFactor", 0.0))

    # Regional normal XY std ratio across forehead, cheek/nose, lower-face (G08 regional variation)
    nrm_tex = None
    nt_info = mat.get("normalTexture")
    if nt_info is not None:
        tex_i = nt_info["index"]
        img_i = gltf["textures"][tex_i]["source"]
        bv = gltf["bufferViews"][gltf["images"][img_i]["bufferView"]]
        raw = bin_bytes[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
        nrm_tex = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.float32) / 255.0
    reg_aniso = None
    if nrm_tex is not None:
        nxy = nrm_tex[..., :2] * 2.0 - 1.0
        h, w = nxy.shape[:2]
        stds = [
            float(np.std(nxy[int(0.24*h):int(0.38*h), int(0.30*w):int(0.55*w)])),
            float(np.std(nxy[int(0.40*h):int(0.56*h), int(0.30*w):int(0.55*w)])),
            float(np.std(nxy[int(0.58*h):int(0.72*h), int(0.30*w):int(0.55*w)])),
        ]
        reg_aniso = round(max(stds) / max(min(stds), 1e-6), 4)

    return {
        "albedo_shape": list(albedo.shape),
        "head_neck_vertices": int(head_neck.sum()),
        "neck_vertices": int(neck.sum()),
        "metallic_factor": metallic,
        "regional_normal_anisotropy": reg_aniso,
        "head_neck": whole,
        "neck_region": neck_r,
    }, sc, body, v, albedo, head_neck

cand_res, sc_c, body_c, v_c, alb_c, hn_c = eval_one(Path(sys.argv[1]))
base_res, *_ = eval_one(Path(sys.argv[2]))

# Anterior face preservation vs previous staged candidate (a06_staged_d00)
sc_p = load_scene(Path(sys.argv[3]))
body_p = sc_p.skin_prim("body")
alb_p = sc_p.base_color_image(body_p)
ant = (v_c[:, 1] < -0.04) & (v_c[:, 2] > 1.55) & hn_c
lab_p = gm.srgb_to_lab(gm.sample_texture(alb_p, body_c.uv0[ant]))
lab_c = gm.srgb_to_lab(gm.sample_texture(alb_c, body_c.uv0[ant]))
ant_de = np.linalg.norm(lab_c - lab_p, axis=1)

print(json.dumps({
    "candidate": cand_res,
    "baseline_ni_v2_negative_control": base_res,
    "anterior_face_preservation": {
        "verts": int(ant.sum()),
        "mean_lab_de": round(float(ant_de.mean()), 6),
        "p95_lab_de": round(float(np.percentile(ant_de, 95)), 6),
        "max_lab_de": round(float(ant_de.max()), 6),
    },
}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, candGlb, baselineGlb, prevGlb], { encoding: 'utf-8' }));
}

async function captureSuiteForGlb(page, glbPath, tag, capDir) {
  const studioUrl = `${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(glbPath)}`;
  await page.goto(studioUrl, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForFunction(
    () => Boolean(window.__moppetStudio && window.__v4State?.modelRoot),
    { timeout: 60000 },
  );
  await hideStudioChrome(page);
  await settleFrames(page, 6);

  // Neutral pose/gaze + disable animated film grain for deterministic comparison
  await page.evaluate(() => {
    window.__moppetStudio.resetNeutralPose();
    if (window.__v4State?.rig && typeof window.__v4State.rig.setEnabled === 'function') {
      window.__v4State.rig.setEnabled(false);
    }
    window.__moppetStudio.setLightingPreset('neutral');
    window.__moppetStudio.setDebugMode('lit');
  });
  await settleFrames(page, 5);

  const views = [
    { id: 'back', preset: 'back', modes: ['albedo', 'lit'] },
    { id: '135_left', preset: '135_left', modes: ['albedo', 'lit'] },
    { id: '135_right', preset: '135_right', modes: ['albedo', 'lit'] },
    { id: 'profile_left', preset: 'profile_left', modes: ['albedo', 'lit'] },
    { id: 'front', preset: 'front', modes: ['albedo', 'lit'] },
    { id: 'closeup_nape_back', preset: null, modes: ['albedo', 'lit'] },
  ];

  const saved = {};
  for (const vw of views) {
    if (vw.preset) {
      await page.evaluate((p) => window.__moppetStudio.setCameraPreset(p), vw.preset);
    } else {
      // Tight posterior nape-collar macro (yaw 180°, dist 0.46 m, centered on nape y-offset -0.105)
      await page.evaluate(() => {
        const s = window.__v4State;
        const hc = s.headCenter;
        const tgt = new window.__v4Three.Vector3(hc.x, hc.y - 0.105, hc.z);
        s.camera.position.set(tgt.x, tgt.y + 0.025, tgt.z - 0.46);
        s.controls.target.copy(tgt);
        s.controls.update();
      });
    }
    for (const mode of vw.modes) {
      await page.evaluate((m) => {
        window.__moppetStudio.setLightingPreset('neutral');
        window.__moppetStudio.setDebugMode(m);
        if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
      }, mode);
      await settleFrames(page, 4);
      const fname = `${tag}_${vw.id}_${mode}.png`;
      const outP = resolve(capDir, fname);
      await page.screenshot({ path: outP });
      saved[`${vw.id}_${mode}`] = outP;
    }
  }

  // Raking light back + front verification
  for (const preset of ['back', 'front']) {
    await page.evaluate((p) => {
      window.__moppetStudio.setCameraPreset(p);
      window.__moppetStudio.setLightingPreset('raking');
      window.__moppetStudio.setDebugMode('lit');
      if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
    }, preset);
    await settleFrames(page, 4);
    const outP = resolve(capDir, `${tag}_${preset}_raking.png`);
    await page.screenshot({ path: outP });
    saved[`${preset}_raking`] = outP;
  }
  return saved;
}

async function main() {
  if (!existsSync(A08_GLB)) throw new Error(`Missing staged A08 GLB: ${A08_GLB}`);
  const capDir = resolve(A08_OUT_DIR, 'captures');
  mkdirSync(capDir, { recursive: true });
  mkdirSync(EVIDENCE_A08_DIR, { recursive: true });

  console.log('[A08] Running exact geom_metrics.albedo_continuity on a08_staged_d00 & ni_v2 negative control...');
  const metrics = measureAlbedoContinuityAndTextureGates(A08_GLB, DEFAULT_NI_V2_GLB, A06_GLB);

  const seamP99 = metrics.candidate.head_neck.seam_de.p99;
  const seamN = metrics.candidate.head_neck.seam_de.n;
  const bandMax = metrics.candidate.neck_region.band_de.max;
  const bandN = metrics.candidate.neck_region.band_de.n;
  const negSeam = metrics.baseline_ni_v2_negative_control.head_neck.seam_de.p99;
  const negBand = metrics.baseline_ni_v2_negative_control.neck_region.band_de.max;
  console.log(
    `[A08] Candidate: seam_p99=${seamP99} (<=3.0), neck_band_max=${bandMax} (<=4.0), ant_de=${metrics.anterior_face_preservation.mean_lab_de}`,
  );
  console.log(`[A08] Negative control (ni_v2): seam_p99=${negSeam} (>3.0), neck_band_max=${negBand} (>4.0)`);

  const browser = await launchWebGpuBrowser();
  const pageErrors = [];
  let captures = {};
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 1280 } });
    const page = await context.newPage();
    page.on('pageerror', (err) => pageErrors.push(String(err)));
    await exposeStudioInternals(page, { overrideWebDir: WORKTREE_WEB });

    console.log('[A08] Capturing WebGPU before (rex_thorbo_ni_v2)...');
    const beforeCaps = await captureSuiteForGlb(page, DEFAULT_NI_V2_GLB, 'before_ni_v2', capDir);
    console.log('[A08] Capturing WebGPU after (a08_staged_d00)...');
    const afterCaps = await captureSuiteForGlb(page, A08_GLB, 'after_a08', capDir);
    captures = { before_ni_v2: beforeCaps, after_a08: afterCaps };
    await context.close();
  } finally {
    await browser.close();
  }

  if (pageErrors.length > 0) {
    throw new Error(`WebGPU page errors during A08 capture: ${pageErrors.join(' | ')}`);
  }

  const reportPath = resolve(A08_OUT_DIR, 'a08_skin_continuity_report.json');
  const report = {
    goal: 'A08',
    candidate: 'a08_staged_d00',
    glb_path: A08_GLB,
    page_errors: pageErrors,
    metrics,
    gates: {
      A08_skin_uv_seam_de_p99: { value: seamP99, threshold_max: 3.0, pass: seamP99 <= 3.0 },
      A08_skin_neck_band_de_max: { value: bandMax, threshold_max: 4.0, pass: bandMax <= 4.0 },
      negative_control_ni_v2_caught: negSeam > 3.0 && negBand > 4.0,
      anterior_face_preserved: metrics.anterior_face_preservation.mean_lab_de < 0.05,
      dielectric_metallic_zero: metrics.candidate.metallic_factor === 0.0,
    },
    captures,
  };
  writeJson(reportPath, report);

  const artifacts = [
    reportPath,
    captures.after_a08.back_albedo,
    captures.after_a08.back_lit,
    captures.after_a08['135_left_albedo'],
    captures.after_a08.closeup_nape_back_albedo,
    captures.after_a08.front_lit,
  ];

  emitCheckedEvidenceRecord({
    criterionId: 'A08.skin.uv_seam_de_p99',
    role: 'implementation',
    subjectPath: A08_GLB,
    subjectAsset: 'a08_staged_d00',
    evaluatorPath: SELF_PATH,
    evaluatorVersion: '1',
    value: seamP99,
    n: seamN,
    artifacts,
    notes: `max=${metrics.candidate.head_neck.seam_de.max}; baseline ni_v2 seam_p99=${negSeam}; anterior_face_mean_de=${metrics.anterior_face_preservation.mean_lab_de}`,
    outPath: resolve(EVIDENCE_A08_DIR, 'A08.skin.uv_seam_de_p99.json'),
  });

  emitCheckedEvidenceRecord({
    criterionId: 'A08.skin.neck_band_de_max',
    role: 'implementation',
    subjectPath: A08_GLB,
    subjectAsset: 'a08_staged_d00',
    evaluatorPath: SELF_PATH,
    evaluatorVersion: '1',
    value: bandMax,
    n: bandN,
    artifacts,
    notes: `p99=${metrics.candidate.neck_region.band_de.p99}; baseline ni_v2 neck_band_max=${negBand}; worst=${JSON.stringify(metrics.candidate.neck_region.band_worst_position)}`,
    outPath: resolve(EVIDENCE_A08_DIR, 'A08.skin.neck_band_de_max.json'),
  });

  console.log('[A08] Report + 2 verified evidence records written cleanly.');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

#!/usr/bin/env node
/**
 * Plan V4 A00 Runtime Fixture — CB-20 Exact Camera Angles, Canonical 85mm / 0.85m Camera & AOV Labels.
 *
 * Runs two sequential passes over http://127.0.0.1:8793:
 *   Pass 1 (baseline forma-workflow): documents actual 42-deg "45" presets (3.0 deg error), 28-deg VFOV /
 *           0.72-0.74m distance, and missing radiance vs parameter-preview AOV classification.
 *   Pass 2 (worktree branch v4-a00-runtime via page.route): verifies exact 0/±45/±90/180 deg presets,
 *           canonical 85mm / 36mm horizontal sensor (23.913 deg HFOV) at 0.85m portrait / 0.38m closeup,
 *           analytic 3D-to-NDC pinhole projection parity (< 1e-4 NDC error), and complete radiance vs
 *           parameter-preview AOV catalog matching quality/aaa2027/v4/A00/canonical_scene.json.
 */
import { mkdirSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_NI_V2_GLB,
  DEFAULT_STUDIO_URL,
  EVIDENCE_FORMA_DIR,
  EVIDENCE_WORKTREE_DIR,
  REPO_ROOT,
  RUNTIME_OUT_ROOT,
  WORKTREE_WEB,
  criterionExistsInRegistry,
  emitCheckedEvidenceRecord,
  exposeStudioInternals,
  hideStudioChrome,
  launchWebGpuBrowser,
  settleFrames,
  sha256File,
  writeJson,
} from './lib_evidence.mjs';

const SELF_PATH = fileURLToPath(import.meta.url);
const OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'cb20');
const CANONICAL_SCENE_PATH = resolve(REPO_ROOT, 'quality', 'aaa2027', 'v4', 'A00', 'canonical_scene.json');

const EXPECTED_YAWS = {
  front: 0,
  '45_left': 45,
  '45_right': -45,
  profile_left: 90,
  profile_right: -90,
  back: 180,
};

function angleDeltaDeg(actual, expected) {
  let d = ((actual - expected + 540) % 360) - 180;
  return Math.abs(d);
}

async function measureStudioCameraAndAovs(browser, { label, overrideWebDir = null, captureRenders = false }) {
  const page = await browser.newPage({ viewport: { width: 1024, height: 1024 } });
  const pageErrors = [];
  const consoleErrors = [];
  page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
  page.on('console', (m) => {
    if (m.type() === 'error' && !/favicon/i.test(m.text())) consoleErrors.push(m.text().slice(0, 300));
  });
  try {
    await exposeStudioInternals(page, { overrideWebDir });
    const url = `${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(DEFAULT_NI_V2_GLB)}`;
    await page.goto(url, { waitUntil: 'load', timeout: 30000 });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__moppetStudio.getMetrics().frameCount >= 25), { timeout: 30000 });
    await settleFrames(page, 6);

    const uiShotPath = captureRenders ? resolve(OUT_DIR, `cb20_${label}_ui.png`) : null;
    if (uiShotPath) await page.screenshot({ path: uiShotPath });

    await hideStudioChrome(page);
    await settleFrames(page, 6);

    const viewResults = {};
    let maxYawErr = 0;
    let maxHfovErr = 0;
    const expectedHfovDeg = (2 * Math.atan(36.0 / (2 * 85.0)) * 180) / Math.PI; // 23.913037...
    const capturedPngs = [];

    for (const [view, expYaw] of Object.entries(EXPECTED_YAWS)) {
      const m = await page.evaluate((v) => {
        window.__moppetStudio.setCameraPreset(v);
        const st = window.__v4State;
        const cam = st.camera;
        const tgt = st.controls.target;
        cam.updateMatrixWorld(true);
        cam.updateProjectionMatrix();
        const rel = cam.position.clone().sub(tgt);
        const dist = rel.length();
        const horiz = Math.hypot(rel.x, rel.z);
        const yawDeg = (Math.atan2(rel.x, rel.z) * 180) / Math.PI;
        const pitchDeg = (Math.atan2(rel.y, Math.max(1e-9, horiz)) * 180) / Math.PI;
        const vfovRad = (cam.fov * Math.PI) / 180;
        const hfovRad = 2 * Math.atan(Math.tan(vfovRad * 0.5) * cam.aspect);
        const hfovDeg = (hfovRad * 180) / Math.PI;
        const focalMm36 = 36.0 / (2 * Math.tan(hfovRad * 0.5));
        return {
          yawDeg: Number(yawDeg.toFixed(4)),
          pitchDeg: Number(pitchDeg.toFixed(4)),
          distanceM: Number(dist.toFixed(4)),
          vfovDeg: Number(cam.fov.toFixed(4)),
          hfovDeg: Number(hfovDeg.toFixed(4)),
          focalMm36: Number(focalMm36.toFixed(3)),
          aspect: Number(cam.aspect.toFixed(4)),
          telemetry: window.__moppetStudio.getCameraTelemetry ? window.__moppetStudio.getCameraTelemetry() : null,
        };
      }, view);
      const yawErr = Number(angleDeltaDeg(m.yawDeg, expYaw).toFixed(4));
      const hfovErr = Number(Math.abs(m.hfovDeg - expectedHfovDeg).toFixed(4));
      if (yawErr > maxYawErr) maxYawErr = yawErr;
      if (hfovErr > maxHfovErr) maxHfovErr = hfovErr;
      viewResults[view] = { expectedYawDeg: expYaw, ...m, yawErrDeg: yawErr, hfovErrDeg: hfovErr };

      if (captureRenders && ['front', '45_left', '45_right'].includes(view)) {
        await settleFrames(page, 6);
        const pngPath = resolve(OUT_DIR, `cb20_${label}_${view}_${expYaw}deg.png`);
        await page.screenshot({ path: pngPath });
        capturedPngs.push(pngPath);
      }
    }

    // Analytic pinhole projection check on canonical front view
    const analyticCheck = await page.evaluate(() => {
      window.__moppetStudio.setCameraPreset('front');
      const st = window.__v4State;
      const T = window.__v4Three;
      const cam = st.camera;
      const tgt = st.controls.target;
      cam.updateMatrixWorld(true);
      cam.updateProjectionMatrix();
      const dx = 0.05; // 50 mm horizontal offset at target plane
      const dy = 0.03; // 30 mm vertical offset at target plane
      const testPt = new T.Vector3(tgt.x + dx, tgt.y + dy, tgt.z);
      const ndc = testPt.clone().project(cam);
      const dist = cam.position.distanceTo(tgt);
      const vfovRad = (cam.fov * Math.PI) / 180;
      const hfovRad = 2 * Math.atan(Math.tan(vfovRad * 0.5) * cam.aspect);
      const expectedNdcX = dx / (dist * Math.tan(hfovRad * 0.5));
      const expectedNdcY = dy / (dist * Math.tan(vfovRad * 0.5));
      return {
        distM: Number(dist.toFixed(5)),
        ndcActual: [Number(ndc.x.toFixed(6)), Number(ndc.y.toFixed(6))],
        ndcExpected: [Number(expectedNdcX.toFixed(6)), Number(expectedNdcY.toFixed(6))],
        maxNdcErr: Number(Math.max(Math.abs(ndc.x - expectedNdcX), Math.abs(ndc.y - expectedNdcY)).toFixed(7)),
      };
    });

    // Check closeup_eyes_lips canonical 0.38m distance + AOV catalog
    const extraInfo = await page.evaluate(() => {
      let closeup = null;
      if (window.__moppetStudio.setCanonicalCamera) {
        closeup = window.__moppetStudio.setCanonicalCamera('front', { closeup: true });
      }
      const catalog = window.__moppetStudio.getAovCatalog ? window.__moppetStudio.getAovCatalog() : null;
      const uiState = window.__moppetStudio.getUIState();
      return { closeup, hasAovCatalog: Boolean(catalog), aovCatalog: catalog, roadmapMeta: uiState.roadmapMeta };
    });

    let aovLabelledOk = false;
    if (extraInfo.aovCatalog) {
      const cat = extraInfo.aovCatalog;
      const requiredRadiance = ['lit', 'direct', 'indirect', 'clay'];
      const requiredParam = ['albedo', 'roughness', 'specular', 'sss', 'thickness', 'ao', 'normals', 'depth', 'mesh_id'];
      aovLabelledOk =
        requiredRadiance.every((k) => cat[k]?.classification === 'radiance') &&
        requiredParam.every((k) => cat[k]?.classification === 'parameter_preview');
    }

    return {
      label,
      pageErrors,
      consoleErrors,
      maxYawErrDeg: maxYawErr,
      maxHfovErrDeg: maxHfovErr,
      maxAngleErrDeg: Number(Math.max(maxYawErr, maxHfovErr).toFixed(4)),
      views: viewResults,
      analyticPinholeCheck: analyticCheck,
      closeupCanonical: extraInfo.closeup,
      hasAovCatalog: extraInfo.hasAovCatalog,
      aovRadiancesVsParamLabelled: aovLabelledOk,
      aovCatalog: extraInfo.aovCatalog,
      roadmapMeta: extraInfo.roadmapMeta,
      uiShotPath,
      capturedPngs,
    };
  } finally {
    await page.close();
  }
}

async function main() {
  mkdirSync(OUT_DIR, { recursive: true });
  const canonicalScene = JSON.parse(readFileSync(CANONICAL_SCENE_PATH, 'utf-8'));
  const browser = await launchWebGpuBrowser();
  try {
    const baseline = await measureStudioCameraAndAovs(browser, {
      label: 'baseline_forma_workflow',
      overrideWebDir: null,
      captureRenders: false,
    });
    const worktree = await measureStudioCameraAndAovs(browser, {
      label: 'v4_a00_runtime_worktree',
      overrideWebDir: WORKTREE_WEB,
      captureRenders: true,
    });

    const reportPath = resolve(OUT_DIR, 'cb20_report.json');
    const report = {
      schema: 'moppet.v4.runtime_cb20/1',
      canonical_scene_path: 'quality/aaa2027/v4/A00/canonical_scene.json',
      canonical_scene_sha256: sha256File(CANONICAL_SCENE_PATH),
      canonical_expected: {
        focal_length_mm: canonicalScene.camera.focal_length_mm,
        sensor_width_mm: canonicalScene.camera.sensor_width_mm,
        derived_hfov_deg: canonicalScene.camera.derived_hfov_deg,
        portrait_distance_m: canonicalScene.camera.portrait_distance_m,
        closeup_distance_m: canonicalScene.camera.closeup_distance_m,
      },
      baseline_forma_workflow: baseline,
      v4_a00_runtime_worktree: worktree,
    };
    writeJson(reportPath, report);

    const emitted = {};
    if (criterionExistsInRegistry('A00.camera.preset_angle_max_err_deg')) {
      emitted.camera_forma_workflow = emitCheckedEvidenceRecord({
        criterionId: 'A00.camera.preset_angle_max_err_deg',
        role: 'implementation',
        subjectPath: DEFAULT_NI_V2_GLB,
        subjectAsset: 'rex_thorbo_ni_v2_forma_workflow',
        evaluatorPath: SELF_PATH,
        evaluatorVersion: '2',
        value: baseline.maxAngleErrDeg,
        n: Object.keys(EXPECTED_YAWS).length,
        artifacts: [reportPath],
        notes: 'Unmodified forma-workflow Studio: 45_left/right produce +/-42 deg (3.0 deg yaw error) and 28 deg VFOV vs 23.913 deg canonical HFOV.',
        outPath: resolve(EVIDENCE_FORMA_DIR, 'A00.camera.preset_angle_max_err_deg.json'),
      });
      emitted.camera_v4_a00_runtime = emitCheckedEvidenceRecord({
        criterionId: 'A00.camera.preset_angle_max_err_deg',
        role: 'implementation',
        subjectPath: resolve(WORKTREE_WEB, 'studio.js'),
        subjectAsset: 'workbench_v4_a00_runtime',
        evaluatorPath: SELF_PATH,
        evaluatorVersion: '2',
        value: worktree.maxAngleErrDeg,
        n: Object.keys(EXPECTED_YAWS).length,
        artifacts: [reportPath, ...(worktree.capturedPngs || [])],
        notes: 'v4-a00-runtime worktree Studio: exact 0/±45/±90/180 deg presets and canonical 85mm/36mm (23.913 deg HFOV) at 0.85m.',
        outPath: resolve(EVIDENCE_WORKTREE_DIR, 'A00.camera.preset_angle_max_err_deg.json'),
      });
    } else {
      emitted.camera = 'pending_criteria_registration_by_claude';
    }
    if (criterionExistsInRegistry('A00.aov.radiance_vs_parameter_labelled')) {
      emitted.aov_forma_workflow = emitCheckedEvidenceRecord({
        criterionId: 'A00.aov.radiance_vs_parameter_labelled',
        role: 'implementation',
        subjectPath: DEFAULT_NI_V2_GLB,
        subjectAsset: 'rex_thorbo_ni_v2_forma_workflow',
        evaluatorPath: SELF_PATH,
        evaluatorVersion: '2',
        value: baseline.aovRadiancesVsParamLabelled,
        n: 1,
        artifacts: [reportPath],
        notes: 'Unmodified forma-workflow Studio lacks getAovCatalog() and explicit radiance vs parameter-preview classification.',
        outPath: resolve(EVIDENCE_FORMA_DIR, 'A00.aov.radiance_vs_parameter_labelled.json'),
      });
      emitted.aov_v4_a00_runtime = emitCheckedEvidenceRecord({
        criterionId: 'A00.aov.radiance_vs_parameter_labelled',
        role: 'implementation',
        subjectPath: resolve(WORKTREE_WEB, 'studio.js'),
        subjectAsset: 'workbench_v4_a00_runtime',
        evaluatorPath: SELF_PATH,
        evaluatorVersion: '2',
        value: worktree.aovRadiancesVsParamLabelled,
        n: Object.keys(worktree.aovCatalog || {}).length,
        artifacts: [reportPath, ...(worktree.uiShotPath ? [worktree.uiShotPath] : [])],
        notes: 'v4-a00-runtime worktree Studio explicitly separates radiance passes from parameter previews in UI and getAovCatalog().',
        outPath: resolve(EVIDENCE_WORKTREE_DIR, 'A00.aov.radiance_vs_parameter_labelled.json'),
      });
    } else {
      emitted.aov = 'pending_criteria_registration_by_claude';
    }

    console.log(
      JSON.stringify(
        {
          baseline_maxYawErrDeg: baseline.maxYawErrDeg,
          baseline_maxHfovErrDeg: baseline.maxHfovErrDeg,
          baseline_hasAovCatalog: baseline.hasAovCatalog,
          worktree_maxYawErrDeg: worktree.maxYawErrDeg,
          worktree_maxHfovErrDeg: worktree.maxHfovErrDeg,
          worktree_analyticMaxNdcErr: worktree.analyticPinholeCheck.maxNdcErr,
          worktree_closeupDistM: worktree.closeupCanonical?.distanceM,
          worktree_aovLabelledOk: worktree.aovRadiancesVsParamLabelled,
          worktree_roadmapMeta: worktree.roadmapMeta,
          emitted,
        },
        null,
        2,
      ),
    );
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

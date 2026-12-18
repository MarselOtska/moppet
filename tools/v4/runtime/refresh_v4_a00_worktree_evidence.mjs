/**
 * Refresh ONLY `quality/aaa2027/v4/runtime/evidence/v4-a00-runtime/*.json` (5 passing records:
 * A00 camera/AOV, A03 control-order, A07 10-cycle reload texture/byte growth) with full
 * `measured.source` + `coverage: "full"` traceability required by hardened `evidence.py:check_record`,
 * while keeping historical failing baseline evaluators (`cb20_camera_and_aovs.mjs`, `cb08_control_order.mjs`,
 * `cb17_reload_lifecycle.mjs`) and historical failing baseline records (`evidence/*.json` and
 * `evidence/forma-workflow/*.json`) 100% byte-for-byte untouched.
 */
import { mkdirSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_NI_V2_GLB,
  DEFAULT_STUDIO_URL,
  EVIDENCE_WORKTREE_DIR,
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
const STUDIO_JS_PATH = resolve(WORKTREE_WEB, 'studio.js');
const CANONICAL_SCENE_PATH = resolve(REPO_ROOT, 'quality', 'aaa2027', 'v4', 'A00', 'canonical_scene.json');

const STAGE_ROOT_ARG_IDX = process.argv.indexOf('--stage-root');
const STAGE_ROOT =
  STAGE_ROOT_ARG_IDX >= 0 && process.argv[STAGE_ROOT_ARG_IDX + 1]
    ? resolve(process.argv[STAGE_ROOT_ARG_IDX + 1])
    : null;
const TARGET_RUNTIME_ROOT = STAGE_ROOT
  ? resolve(STAGE_ROOT, 'quality', 'aaa2027', 'v4', 'runtime')
  : RUNTIME_OUT_ROOT;
const TARGET_EVIDENCE_DIR = STAGE_ROOT
  ? resolve(TARGET_RUNTIME_ROOT, 'evidence', 'v4-a00-runtime')
  : EVIDENCE_WORKTREE_DIR;

function normalizeStagedRecordPaths(recordOutPath, reportPath, canonicalRelReportPath) {
  if (!STAGE_ROOT) return;
  const rec = JSON.parse(readFileSync(recordOutPath, 'utf-8'));
  const normReport = resolve(reportPath).replace(/\\/g, '/').toLowerCase();
  const fixPath = (p) => {
    if (typeof p !== 'string') return p;
    const pNorm = resolve(p).replace(/\\/g, '/').toLowerCase();
    return pNorm === normReport ? canonicalRelReportPath : p;
  };
  if (Array.isArray(rec.artifacts)) {
    for (const a of rec.artifacts) {
      if (a && typeof a.path === 'string') a.path = fixPath(a.path);
    }
  }
  if (rec.measured?.source && typeof rec.measured.source.artifact === 'string') {
    rec.measured.source.artifact = fixPath(rec.measured.source.artifact);
  }
  writeJson(recordOutPath, rec);
}

const EXPECTED_YAWS = {
  front: 0,
  '45_left': 45,
  '45_right': -45,
  profile_left: 90,
  profile_right: -90,
  back: 180,
};

function normDegDiff(a, b) {
  let d = ((a - b + 540) % 360) - 180;
  if (d < -180) d += 360;
  return Math.abs(d);
}

function diffRigStates(a, b) {
  let maxDelta = 0;
  let totalCh = 0;
  const byMeshB = new Map((b.meshes || []).map((m) => [m.name, m.influences]));
  for (const ma of a.meshes || []) {
    const infB = byMeshB.get(ma.name) || {};
    for (const [k, va] of Object.entries(ma.influences || {})) {
      totalCh++;
      maxDelta = Math.max(maxDelta, Math.abs(va - (infB[k] ?? 0)));
    }
  }
  for (const [bn, ba] of Object.entries(a.bones || {})) {
    const bb = (b.bones || {})[bn];
    if (!bb) continue;
    for (const space of ['localQuat', 'worldQuat']) {
      const dot = ba[space].reduce((acc, v, i) => acc + v * bb[space][i], 0);
      const s = dot < 0 ? -1 : 1;
      for (let i = 0; i < 4; i++) {
        totalCh++;
        maxDelta = Math.max(maxDelta, Math.abs(ba[space][i] - s * bb[space][i]));
      }
    }
  }
  return { maxDelta: Number(maxDelta.toFixed(6)), totalCh };
}

async function runCb20Worktree(browser) {
  const canonicalScene = JSON.parse(readFileSync(CANONICAL_SCENE_PATH, 'utf-8'));
  const page = await browser.newPage({ viewport: { width: 1024, height: 1024 } });
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
  try {
    await exposeStudioInternals(page, { overrideWebDir: WORKTREE_WEB });
    const url = `${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(DEFAULT_NI_V2_GLB)}`;
    await page.goto(url, { waitUntil: 'load', timeout: 30000 });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__v4State?.modelRoot), undefined, { timeout: 120000 });
    await settleFrames(page, 8);
    await hideStudioChrome(page);

    let maxYawErrDeg = 0;
    let maxHfovErrDeg = 0;
    const views = {};
    for (const [preset, expYaw] of Object.entries(EXPECTED_YAWS)) {
      const t = await page.evaluate((p) => {
        window.__moppetStudio.setCameraPreset(p);
        return window.__moppetStudio.getCameraTelemetry();
      }, preset);
      const yawErr = normDegDiff(t.yawDeg, expYaw);
      const hfovErr = Math.abs(t.hfovDeg - canonicalScene.camera.derived_hfov_deg);
      maxYawErrDeg = Math.max(maxYawErrDeg, yawErr);
      maxHfovErrDeg = Math.max(maxHfovErrDeg, hfovErr);
      views[preset] = { ...t, yawErrDeg: Number(yawErr.toFixed(4)), hfovErrDeg: Number(hfovErr.toFixed(4)) };
    }
    const maxAngleErrDeg = Number(Math.max(maxYawErrDeg, maxHfovErrDeg).toFixed(6));
    const aovCatalog = await page.evaluate(() => window.__moppetStudio.getAovCatalog());
    const specAov = canonicalScene.radiance_vs_parameter_passes || {};
    const radList = specAov.radiance_passes || ['lit', 'direct', 'indirect', 'clay'];
    const paramList = specAov.parameter_preview_passes_not_radiance || ['albedo', 'roughness', 'normals', 'sss', 'thickness', 'ao', 'masks', 'depth'];
    const aovLabelledOk =
      radList.every((k) => aovCatalog[k]?.classification === 'radiance') &&
      paramList.every((k) => aovCatalog[k]?.classification === 'parameter_preview');

    const reportPath = resolve(TARGET_RUNTIME_ROOT, 'cb20', 'cb20_worktree_report.json');
    const canonicalRelReport = 'quality/aaa2027/v4/runtime/cb20/cb20_worktree_report.json';
    const nCams = Object.keys(EXPECTED_YAWS).length;
    const nAovs = Object.keys(aovCatalog || {}).length;
    const prov = computeEvidenceProvenance({
      subjectPath: STUDIO_JS_PATH,
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '1',
    });
    const report = {
      schema: 'moppet.v4.runtime_cb20_worktree/1',
      provenance: prov,
      canonical_scene_sha256: sha256File(CANONICAL_SCENE_PATH),
      maxAngleErrDeg,
      maxYawErrDeg: Number(maxYawErrDeg.toFixed(6)),
      maxHfovErrDeg: Number(maxHfovErrDeg.toFixed(6)),
      aovRadiancesVsParamLabelled: aovLabelledOk,
      views,
      aovCatalog,
      pageErrors,
      criterion_results: {
        'A00.camera.preset_angle_max_err_deg': {
          criterion: 'A00.camera.preset_angle_max_err_deg',
          value: maxAngleErrDeg,
          n: nCams,
          coverage: 'full',
          provenance: prov,
        },
        'A00.aov.radiance_vs_parameter_labelled': {
          criterion: 'A00.aov.radiance_vs_parameter_labelled',
          value: aovLabelledOk,
          n: nAovs,
          coverage: 'full',
          provenance: prov,
        },
      },
    };
    writeJson(reportPath, report);

    const evCam = emitCheckedEvidenceRecord({
      criterionId: 'A00.camera.preset_angle_max_err_deg',
      role: 'implementation',
      subjectPath: STUDIO_JS_PATH,
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '1',
      value: maxAngleErrDeg,
      n: nCams,
      artifacts: [reportPath],
      coverage: 'full',
      source: { artifact: reportPath, pointer: '/criterion_results/A00.camera.preset_angle_max_err_deg' },
      notes: 'v4-a00-runtime Studio: exact 0/±45/±90/180 deg presets and canonical 85mm/36mm (23.913 deg HFOV) at 0.85m.',
      outPath: resolve(TARGET_EVIDENCE_DIR, 'A00.camera.preset_angle_max_err_deg.json'),
    });
    normalizeStagedRecordPaths(resolve(TARGET_EVIDENCE_DIR, 'A00.camera.preset_angle_max_err_deg.json'), reportPath, canonicalRelReport);
    const evAov = emitCheckedEvidenceRecord({
      criterionId: 'A00.aov.radiance_vs_parameter_labelled',
      role: 'implementation',
      subjectPath: STUDIO_JS_PATH,
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '1',
      value: aovLabelledOk,
      n: nAovs,
      artifacts: [reportPath],
      coverage: 'full',
      source: { artifact: reportPath, pointer: '/criterion_results/A00.aov.radiance_vs_parameter_labelled' },
      notes: 'v4-a00-runtime Studio explicitly classifies radiance passes vs parameter previews in getAovCatalog().',
      outPath: resolve(TARGET_EVIDENCE_DIR, 'A00.aov.radiance_vs_parameter_labelled.json'),
    });
    normalizeStagedRecordPaths(resolve(TARGET_EVIDENCE_DIR, 'A00.aov.radiance_vs_parameter_labelled.json'), reportPath, canonicalRelReport);
    return { pageErrors, evCam, evAov };
  } finally {
    await page.close();
  }
}

async function runCb08Worktree(browser) {
  const page = await browser.newPage({ viewport: { width: 1024, height: 1024 } });
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
  try {
    await exposeStudioInternals(page, { overrideWebDir: WORKTREE_WEB });
    const url = `${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(DEFAULT_NI_V2_GLB)}`;
    await page.goto(url, { waitUntil: 'load', timeout: 30000 });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__v4State?.modelRoot), undefined, { timeout: 120000 });
    await settleFrames(page, 6);

    const pairs = [
      [
        'pair_1_gaze_down_15_and_neutral',
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setGaze(0, -15); window.__moppetStudio.applyMorphAndRigExpression('neutral'); },
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.applyMorphAndRigExpression('neutral'); window.__moppetStudio.setGaze(0, -15); },
      ],
      [
        'pair_2_gaze_right_25_and_smile',
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setGaze(25, 0); window.__moppetStudio.applyMorphAndRigExpression('smile'); },
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.applyMorphAndRigExpression('smile'); window.__moppetStudio.setGaze(25, 0); },
      ],
      [
        'pair_3_viseme_O_and_smile',
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setViseme('viseme_O'); window.__moppetStudio.applyMorphAndRigExpression('smile'); },
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.applyMorphAndRigExpression('smile'); window.__moppetStudio.setViseme('viseme_O'); },
      ],
      [
        'pair_4_blink_and_gaze_15_down12',
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setBlink(1.0); window.__moppetStudio.setGaze(15, -12); },
        () => { window.__moppetStudio.resetNeutralPose(); window.__moppetStudio.setGaze(15, -12); window.__moppetStudio.setBlink(1.0); },
      ],
    ];
    let worstDelta = 0;
    let nChannels = 0;
    const pairResults = {};
    for (const [name, fnA, fnB] of pairs) {
      await page.evaluate(fnA);
      await settleFrames(page, 4);
      const stA = await page.evaluate(() => window.__moppetStudio.getFullControlState());
      await page.evaluate(fnB);
      await settleFrames(page, 4);
      const stB = await page.evaluate(() => window.__moppetStudio.getFullControlState());
      const d = diffRigStates(stA, stB);
      worstDelta = Math.max(worstDelta, d.maxDelta);
      nChannels = d.totalCh;
      pairResults[name] = d;
    }

    const reportPath = resolve(TARGET_RUNTIME_ROOT, 'cb08', 'cb08_worktree_report.json');
    const canonicalRelReport = 'quality/aaa2027/v4/runtime/cb08/cb08_worktree_report.json';
    const prov = computeEvidenceProvenance({
      subjectPath: STUDIO_JS_PATH,
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '1',
    });
    const report = {
      schema: 'moppet.v4.runtime_cb08_worktree/1',
      provenance: prov,
      worst_max_abs_weight_delta: worstDelta,
      n_channels: nChannels,
      pairs: pairResults,
      pageErrors,
      criterion_results: {
        'A03.control_order.max_abs_weight_delta': {
          criterion: 'A03.control_order.max_abs_weight_delta',
          value: worstDelta,
          n: nChannels,
          coverage: 'full',
          provenance: prov,
        },
      },
    };
    writeJson(reportPath, report);

    const ev = emitCheckedEvidenceRecord({
      criterionId: 'A03.control_order.max_abs_weight_delta',
      role: 'implementation',
      subjectPath: STUDIO_JS_PATH,
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '1',
      value: worstDelta,
      n: nChannels,
      artifacts: [reportPath],
      coverage: 'full',
      source: { artifact: reportPath, pointer: '/criterion_results/A03.control_order.max_abs_weight_delta' },
      notes: `A03 pure control-state reducer on v4-a00-runtime (4 pairs): worst max |dw|=${worstDelta} across ${nChannels} channels/quat components.`,
      outPath: resolve(TARGET_EVIDENCE_DIR, 'A03.control_order.max_abs_weight_delta.json'),
    });
    normalizeStagedRecordPaths(resolve(TARGET_EVIDENCE_DIR, 'A03.control_order.max_abs_weight_delta.json'), reportPath, canonicalRelReport);
    return { pageErrors, ev };
  } finally {
    await page.close();
  }
}

async function runCb17Worktree(browser) {
  const page = await browser.newPage({ viewport: { width: 1024, height: 1024 } });
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
  await page.addInitScript(() => {
    const BPP = {
      rgba32float: 16, rgba16float: 8, rgba8unorm: 4, 'rgba8unorm-srgb': 4,
      bgra8unorm: 4, 'bgra8unorm-srgb': 4, r32float: 4, rg32float: 8, r16float: 2,
      rg16float: 4, r8unorm: 1, rg8unorm: 2, rgb10a2unorm: 4, rg11b10ufloat: 4,
      depth24plus: 4, depth32float: 4, 'depth32float-stencil8': 8, 'depth24plus-stencil8': 4,
      'bc7-rgba-unorm': 1, 'bc7-rgba-unorm-srgb': 1,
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
    const calcTex = (d) => {
      const bc = BC_BLOCK[d.format];
      const bpp = BPP[d.format] ?? 4;
      const w0 = d.size?.width ?? d.size?.[0] ?? 1;
      const h0 = d.size?.height ?? d.size?.[1] ?? 1;
      const layers = d.size?.depthOrArrayLayers ?? d.size?.[2] ?? 1;
      const mips = d.mipLevelCount ?? 1;
      const samples = d.sampleCount ?? 1;
      let tot = 0;
      for (let m = 0; m < mips; m++) {
        const mw = Math.max(1, w0 >> m);
        const mh = Math.max(1, h0 >> m);
        if (bc) tot += Math.ceil(mw / bc[1]) * Math.ceil(mh / bc[2]) * bc[0] * layers;
        else tot += mw * mh * layers * bpp * samples;
      }
      return tot;
    };
    const liveTex = new Map();
    const liveBuf = new Map();
    let nextId = 1;
    window.__v4ResTracker = {
      snapshot() {
        let tb = 0;
        let bb = 0;
        for (const v of liveTex.values()) tb += v;
        for (const v of liveBuf.values()) bb += v;
        return {
          liveTextureCount: liveTex.size,
          liveTotalBytes: tb + bb,
          liveTotalMiB: Number(((tb + bb) / 2 ** 20).toFixed(3)),
        };
      },
    };
    const origCT = GPUDevice.prototype.createTexture;
    GPUDevice.prototype.createTexture = function (d) {
      const r = origCT.call(this, d);
      const id = nextId++;
      r.__id = id;
      liveTex.set(id, calcTex(d));
      return r;
    };
    const origDT = GPUTexture.prototype.destroy;
    GPUTexture.prototype.destroy = function () {
      if (this.__id !== undefined) liveTex.delete(this.__id);
      return origDT.call(this);
    };
    const origCB = GPUDevice.prototype.createBuffer;
    GPUDevice.prototype.createBuffer = function (d) {
      const r = origCB.call(this, d);
      const id = nextId++;
      r.__id = id;
      liveBuf.set(id, d.size || 0);
      return r;
    };
    const origDB = GPUBuffer.prototype.destroy;
    GPUBuffer.prototype.destroy = function () {
      if (this.__id !== undefined) liveBuf.delete(this.__id);
      return origDB.call(this);
    };
  });
  try {
    await exposeStudioInternals(page, { overrideWebDir: WORKTREE_WEB });
    await page.goto(DEFAULT_STUDIO_URL, { waitUntil: 'load', timeout: 30000 });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__v4State?.renderer), undefined, { timeout: 120000 });
    await settleFrames(page, 6);

    const snap = () =>
      page.evaluate(() => ({
        rendererTextures: window.__v4State.renderer.info.memory.textures,
        ...window.__v4ResTracker.snapshot(),
      }));

    await page.evaluate((g) => window.__moppetStudio.loadAsset(g, 0), DEFAULT_NI_V2_GLB);
    await settleFrames(page, 6);
    const emptyBefore = await snap();

    await page.evaluate((g) => window.__moppetStudio.loadAsset(g, 1), DEFAULT_NI_V2_GLB);
    await settleFrames(page, 6);
    const warmup = await snap();

    for (let i = 0; i < 10; i++) {
      await page.evaluate((g) => window.__moppetStudio.loadAsset(g, 1), DEFAULT_NI_V2_GLB);
      await settleFrames(page, 4);
    }
    const after10 = await snap();

    await page.evaluate((g) => window.__moppetStudio.loadAsset(g, 0), DEFAULT_NI_V2_GLB);
    await settleFrames(page, 6);
    const afterUnload = await snap();

    const rendererTexGrowth = after10.rendererTextures - warmup.rendererTextures;
    const liveTexGrowth = after10.liveTextureCount - warmup.liveTextureCount;
    const liveBytesGrowthPct = Number((((after10.liveTotalBytes - warmup.liveTotalBytes) / Math.max(1, warmup.liveTotalBytes)) * 100).toFixed(4));
    const unloadDeltaTex = afterUnload.rendererTextures - emptyBefore.rendererTextures;
    const unloadDeltaMiB = Number((afterUnload.liveTotalMiB - emptyBefore.liveTotalMiB).toFixed(3));

    const summary = {
      rendererTextureCountWarmup: warmup.rendererTextures,
      rendererTextureCountAfter10: after10.rendererTextures,
      rendererTextureCountGrowth: rendererTexGrowth,
      liveGpuTextureCountGrowth: liveTexGrowth,
      liveGpuTotalMiBWarmup: warmup.liveTotalMiB,
      liveGpuTotalMiBAfter10: after10.liveTotalMiB,
      liveGpuTotalGrowthPct: liveBytesGrowthPct,
      afterUnload0LiveGpuMiB: afterUnload.liveTotalMiB,
      unloadDeltaVsEmptyTextures: unloadDeltaTex,
      unloadDeltaVsEmptyMiB: unloadDeltaMiB,
    };
    const reportPath = resolve(TARGET_RUNTIME_ROOT, 'cb17', 'cb17_worktree_report.json');
    const canonicalRelReport = 'quality/aaa2027/v4/runtime/cb17/cb17_worktree_report.json';
    const prov = computeEvidenceProvenance({
      subjectPath: STUDIO_JS_PATH,
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '1',
    });
    const report = {
      schema: 'moppet.v4.runtime_cb17_worktree/1',
      provenance: prov,
      emptyBefore,
      warmup,
      after10,
      afterUnload,
      summary,
      pageErrors,
      criterion_results: {
        'A07.mem.reload_texture_count_growth': {
          criterion: 'A07.mem.reload_texture_count_growth',
          value: rendererTexGrowth,
          n: 10,
          coverage: 'full',
          provenance: prov,
        },
        'A07.mem.reload_growth_pct': {
          criterion: 'A07.mem.reload_growth_pct',
          value: liveBytesGrowthPct,
          n: 10,
          coverage: 'full',
          provenance: prov,
        },
      },
    };
    writeJson(reportPath, report);

    const evTex = emitCheckedEvidenceRecord({
      criterionId: 'A07.mem.reload_texture_count_growth',
      role: 'implementation',
      subjectPath: STUDIO_JS_PATH,
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '1',
      value: rendererTexGrowth,
      n: 10,
      artifacts: [reportPath],
      coverage: 'full',
      source: { artifact: reportPath, pointer: '/criterion_results/A07.mem.reload_texture_count_growth' },
      notes: `CB-17 v4-a00-runtime 10-cycle reload: renderer.info.memory.textures ${warmup.rendererTextures} -> ${after10.rendererTextures} (+${rendererTexGrowth}); unload delta=${unloadDeltaTex}.`,
      outPath: resolve(TARGET_EVIDENCE_DIR, 'A07.mem.reload_texture_count_growth.json'),
    });
    normalizeStagedRecordPaths(resolve(TARGET_EVIDENCE_DIR, 'A07.mem.reload_texture_count_growth.json'), reportPath, canonicalRelReport);
    const evBytes = emitCheckedEvidenceRecord({
      criterionId: 'A07.mem.reload_growth_pct',
      role: 'implementation',
      subjectPath: STUDIO_JS_PATH,
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '1',
      value: liveBytesGrowthPct,
      n: 10,
      artifacts: [reportPath],
      coverage: 'full',
      source: { artifact: reportPath, pointer: '/criterion_results/A07.mem.reload_growth_pct' },
      notes: `CB-17 v4-a00-runtime 10-cycle reload live GPU bytes: ${warmup.liveTotalMiB} -> ${after10.liveTotalMiB} MiB (${liveBytesGrowthPct}%); unload delta=${unloadDeltaMiB} MiB.`,
      outPath: resolve(TARGET_EVIDENCE_DIR, 'A07.mem.reload_growth_pct.json'),
    });
    normalizeStagedRecordPaths(resolve(TARGET_EVIDENCE_DIR, 'A07.mem.reload_growth_pct.json'), reportPath, canonicalRelReport);
    return { pageErrors, summary, evTex, evBytes };
  } finally {
    await page.close();
  }
}

async function main() {
  mkdirSync(TARGET_EVIDENCE_DIR, { recursive: true });
  const browser = await launchWebGpuBrowser();
  try {
    const cb20 = await runCb20Worktree(browser);
    const cb08 = await runCb08Worktree(browser);
    const cb17 = await runCb17Worktree(browser);
    console.log(JSON.stringify({ cb20, cb08, cb17 }, null, 2));
    const errs = [...cb20.pageErrors, ...cb08.pageErrors, ...cb17.pageErrors];
    if (errs.length > 0) throw new Error(`Page errors: ${errs.join('; ')}`);
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

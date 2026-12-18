#!/usr/bin/env node
/**
 * Plan V4 A00 / A03 Runtime Fixture — CB-08 Control-Order Dependency & Commutativity Verification.
 *
 * Runs two sequential passes over http://127.0.0.1:8793:
 *   Pass 1 (unmodified forma-workflow): reproduces the audited order-dependent FAIL across:
 *     - Pair 1: gaze(0, -15) + neutral
 *     - Pair 2: gaze(+25, 0) + smile
 *     - Pair 3: viseme_O + smile
 *     - Pair 4: blink + gaze(+15, -12)
 *   Pass 2 (v4-a00-runtime worktree with pure control-state reducer): verifies <= 1e-6 weight &
 *     quaternion delta and zero rendered pixel diff across all 4 pairs (+ explicit setBlink pair).
 *
 * Emits moppet.v4.evidence/1 records into:
 *   - quality/aaa2027/v4/runtime/evidence/A03.control_order.max_abs_weight_delta.json (baseline FAIL)
 *   - quality/aaa2027/v4/runtime/evidence/forma-workflow/A03.control_order.max_abs_weight_delta.json (baseline FAIL)
 *   - quality/aaa2027/v4/runtime/evidence/v4-a00-runtime/A03.control_order.max_abs_weight_delta.json (worktree PASS)
 */
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_NI_V2_GLB,
  DEFAULT_STUDIO_URL,
  EVIDENCE_FORMA_DIR,
  EVIDENCE_OUT_DIR,
  EVIDENCE_WORKTREE_DIR,
  RUNTIME_OUT_ROOT,
  WORKTREE_WEB,
  computeImageDiffPng,
  emitCheckedEvidenceRecord,
  exposeStudioInternals,
  hideStudioChrome,
  launchWebGpuBrowser,
  settleFrames,
  writeJson,
} from './lib_evidence.mjs';

const SELF_PATH = fileURLToPath(import.meta.url);
const OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'cb08');

function diffControlStates(a, b) {
  const morphDiffs = [];
  let maxMorphDelta = 0;
  let totalMorphChannels = 0;
  const bMap = new Map(b.meshes.map((m) => [m.name, m.influences]));
  for (const m of a.meshes) {
    const bi = bMap.get(m.name) || {};
    for (const [k, va] of Object.entries(m.influences)) {
      totalMorphChannels++;
      const vb = Number(bi[k] ?? 0);
      const d = Math.abs(va - vb);
      if (d > maxMorphDelta) maxMorphDelta = d;
      if (d > 1e-6) {
        morphDiffs.push({ mesh: m.name, channel: k, orderA: Number(va.toFixed(6)), orderB: Number(vb.toFixed(6)), absDelta: Number(d.toFixed(6)) });
      }
    }
  }
  const boneDiffs = [];
  let maxQuatDelta = 0;
  let totalQuatComponents = 0;
  for (const [bn, ba] of Object.entries(a.bones)) {
    const bb = b.bones[bn];
    if (!bb) continue;
    for (const space of ['localQuat', 'worldQuat']) {
      const dot = ba[space].reduce((acc, v, idx) => acc + v * bb[space][idx], 0);
      const sign = dot < 0 ? -1 : 1;
      for (let i = 0; i < 4; i++) {
        totalQuatComponents++;
        const d = Math.abs(ba[space][i] - sign * bb[space][i]);
        if (d > maxQuatDelta) maxQuatDelta = d;
        if (d > 1e-5) {
          boneDiffs.push({ bone: bn, space, component: i, orderA: ba[space][i], orderB: sign * bb[space][i], absDelta: Number(d.toFixed(6)) });
        }
      }
    }
  }
  morphDiffs.sort((x, y) => y.absDelta - x.absDelta);
  return {
    totalMorphChannels,
    totalQuatComponents,
    maxAbsMorphDelta: Number(maxMorphDelta.toFixed(6)),
    maxAbsQuatDelta: Number(maxQuatDelta.toFixed(6)),
    maxAbsCombinedDelta: Number(Math.max(maxMorphDelta, maxQuatDelta).toFixed(6)),
    differingMorphCount: morphDiffs.length,
    topMorphDiffs: morphDiffs.slice(0, 20),
    boneDiffs,
  };
}

async function captureRigState(page) {
  return page.evaluate(() => {
    const st = window.__v4State;
    const T = window.__v4Three;
    const meshes = [];
    const bones = {};
    if (st?.modelRoot) {
      st.modelRoot.updateMatrixWorld(true);
      st.modelRoot.traverse((o) => {
        if (o.isMesh && o.morphTargetDictionary && o.morphTargetInfluences) {
          const influences = {};
          for (const [k, idx] of Object.entries(o.morphTargetDictionary)) {
            influences[k] = Number(o.morphTargetInfluences[idx] || 0);
          }
          meshes.push({ name: o.name, influences });
        } else if (o.isBone) {
          const nl = (o.name || '').toLowerCase();
          if (['eye_l', 'eye_r', 'jaw', 'head', 'neck_01', 'neck_02'].includes(nl)) {
            const wq = new T.Quaternion();
            o.getWorldQuaternion(wq);
            bones[o.name] = {
              localQuat: [o.quaternion.x, o.quaternion.y, o.quaternion.z, o.quaternion.w],
              worldQuat: [wq.x, wq.y, wq.z, wq.w],
            };
          }
        }
      });
    }
    return {
      ui: window.__moppetStudio.getUIState(),
      meshes,
      bones,
    };
  });
}

async function runPair(page, { prefix, descA, descB, runOrderA, runOrderB, capturePngs = false, pngNames = null }) {
  await page.evaluate(runOrderA);
  await settleFrames(page, 8);
  const stateA = await captureRigState(page);
  let imgA = null;
  if (capturePngs) {
    imgA = resolve(OUT_DIR, pngNames ? pngNames[0] : `${prefix}_orderA.png`);
    await page.screenshot({ path: imgA });
  }

  await page.evaluate(runOrderB);
  await settleFrames(page, 8);
  const stateB = await captureRigState(page);
  let imgB = null;
  let diffImg = null;
  let imgDiff = null;
  if (capturePngs) {
    imgB = resolve(OUT_DIR, pngNames ? pngNames[1] : `${prefix}_orderB.png`);
    diffImg = resolve(OUT_DIR, pngNames ? pngNames[2] : `${prefix}_diff.png`);
    await page.screenshot({ path: imgB });
    imgDiff = computeImageDiffPng(imgA, imgB, diffImg);
  }

  const diff = diffControlStates(stateA, stateB);
  return {
    orderA_desc: descA,
    orderB_desc: descB,
    orderA_ui: stateA.ui,
    orderB_ui: stateB.ui,
    orderA_eye_bones: { eye_l: stateA.bones.eye_l, eye_r: stateA.bones.eye_r },
    orderB_eye_bones: { eye_l: stateB.bones.eye_l, eye_r: stateB.bones.eye_r },
    channel_and_quat_diff: diff,
    image_diff: imgDiff,
    pngs: [imgA, imgB, diffImg].filter(Boolean),
  };
}

async function runCb08Pass(browser, { label, overrideWebDir = null, isWorktree = false }) {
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
    await hideStudioChrome(page);
    await page.evaluate(() => {
      window.__moppetStudio.setLightingPreset('neutral_diffuse');
      window.__moppetStudio.setCameraPreset('closeup_eyes');
    });
    await settleFrames(page, 6);

    const p1 = await runPair(page, {
      prefix: isWorktree ? 'wt_pair1_gaze_neutral' : 'base_pair1',
      descA: 'setGaze(0, -15) -> applyMorphAndRigExpression("neutral")',
      descB: 'applyMorphAndRigExpression("neutral") -> setGaze(0, -15)',
      capturePngs: true,
      pngNames: isWorktree
        ? ['wt_orderA_gaze_then_neutral.png', 'wt_orderB_neutral_then_gaze.png', 'wt_diff_orderA_vs_orderB.png']
        : ['orderA_gaze_then_neutral.png', 'orderB_neutral_then_gaze.png', 'diff_orderA_vs_orderB.png'],
      runOrderA: () => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.setGaze(0, -15);
        window.__moppetStudio.applyMorphAndRigExpression('neutral');
      },
      runOrderB: () => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.applyMorphAndRigExpression('neutral');
        window.__moppetStudio.setGaze(0, -15);
      },
    });

    const p2 = await runPair(page, {
      prefix: isWorktree ? 'wt_pair2_gaze_smile' : 'base_pair2',
      descA: 'setGaze(25, 0) -> applyMorphAndRigExpression("smile")',
      descB: 'applyMorphAndRigExpression("smile") -> setGaze(25, 0)',
      capturePngs: true,
      pngNames: isWorktree
        ? ['wt_orderC_gaze25_then_smile.png', 'wt_orderD_smile_then_gaze25.png', 'wt_diff_orderC_vs_orderD.png']
        : ['orderC_gaze25_then_smile.png', 'orderD_smile_then_gaze25.png', 'diff_orderC_vs_orderD.png'],
      runOrderA: () => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.setGaze(25, 0);
        window.__moppetStudio.applyMorphAndRigExpression('smile');
      },
      runOrderB: () => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.applyMorphAndRigExpression('smile');
        window.__moppetStudio.setGaze(25, 0);
      },
    });

    const p3 = await runPair(page, {
      prefix: isWorktree ? 'wt_pair3_viseme_smile' : 'base_pair3',
      descA: isWorktree
        ? 'setViseme("viseme_O") -> applyMorphAndRigExpression("smile")'
        : 'applyMorphAndRigExpression("viseme_O") -> applyMorphAndRigExpression("smile")',
      descB: isWorktree
        ? 'applyMorphAndRigExpression("smile") -> setViseme("viseme_O")'
        : 'applyMorphAndRigExpression("smile") -> applyMorphAndRigExpression("viseme_O")',
      capturePngs: isWorktree,
      runOrderA: () => {
        window.__moppetStudio.resetNeutralPose();
        if (window.__moppetStudio.setViseme) window.__moppetStudio.setViseme('viseme_O');
        else window.__moppetStudio.applyMorphAndRigExpression('viseme_O');
        window.__moppetStudio.applyMorphAndRigExpression('smile');
      },
      runOrderB: () => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.applyMorphAndRigExpression('smile');
        if (window.__moppetStudio.setViseme) window.__moppetStudio.setViseme('viseme_O');
        else window.__moppetStudio.applyMorphAndRigExpression('viseme_O');
      },
    });

    const p4 = await runPair(page, {
      prefix: isWorktree ? 'wt_pair4_blink_gaze' : 'base_pair4',
      descA: 'applyMorphAndRigExpression("blink") -> setGaze(15, -12)',
      descB: 'setGaze(15, -12) -> applyMorphAndRigExpression("blink")',
      capturePngs: isWorktree,
      runOrderA: () => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.applyMorphAndRigExpression('blink');
        window.__moppetStudio.setGaze(15, -12);
      },
      runOrderB: () => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.setGaze(15, -12);
        window.__moppetStudio.applyMorphAndRigExpression('blink');
      },
    });

    const allPairs = [p1, p2, p3, p4];
    const worstDelta = Number(
      Math.max(...allPairs.map((p) => p.channel_and_quat_diff.maxAbsCombinedDelta)).toFixed(6),
    );
    const worstImgDiff = Number(
      Math.max(0, ...allPairs.map((p) => p.image_diff?.max_abs_diff ?? 0)).toFixed(6),
    );

    return {
      schema: 'moppet.v4.runtime_cb08/2',
      label,
      url,
      asset: DEFAULT_NI_V2_GLB,
      pageErrors,
      consoleErrors,
      worst_max_abs_weight_delta: worstDelta,
      worst_image_max_abs_diff: worstImgDiff,
      pair_1_gaze_down_15_and_neutral: p1,
      pair_2_gaze_right_25_and_smile: p2,
      pair_3_viseme_O_and_smile: p3,
      pair_4_blink_and_gaze_15_down12: p4,
      n_channels: p1.channel_and_quat_diff.totalMorphChannels + p1.channel_and_quat_diff.totalQuatComponents,
    };
  } finally {
    await page.close();
  }
}

async function main() {
  mkdirSync(OUT_DIR, { recursive: true });
  const browser = await launchWebGpuBrowser();
  try {
    // Pass 1: unmodified forma-workflow baseline (must FAIL)
    const baseRep = await runCb08Pass(browser, { label: 'forma_workflow', overrideWebDir: null, isWorktree: false });
    const baseReportPath = resolve(OUT_DIR, 'cb08_report.json');
    writeJson(baseReportPath, baseRep);

    const baseArtifacts = [baseReportPath, ...baseRep.pair_1_gaze_down_15_and_neutral.pngs];
    const baseNotes = `CB-08 unmodified forma-workflow replay on NI v2 (4 pairs): worst max |dw|=${baseRep.worst_max_abs_weight_delta} (gaze(0,-15)+neutral=${baseRep.pair_1_gaze_down_15_and_neutral.channel_and_quat_diff.maxAbsCombinedDelta}, gaze(25,0)+smile=${baseRep.pair_2_gaze_right_25_and_smile.channel_and_quat_diff.maxAbsCombinedDelta}, viseme_O+smile=${baseRep.pair_3_viseme_O_and_smile.channel_and_quat_diff.maxAbsCombinedDelta}, blink+gaze=${baseRep.pair_4_blink_and_gaze_15_down12.channel_and_quat_diff.maxAbsCombinedDelta}).`;
    const evBaseTop = emitCheckedEvidenceRecord({
      criterionId: 'A03.control_order.max_abs_weight_delta',
      role: 'implementation',
      subjectPath: DEFAULT_NI_V2_GLB,
      subjectAsset: 'rex_thorbo_ni_v2',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: baseRep.worst_max_abs_weight_delta,
      n: baseRep.n_channels,
      artifacts: baseArtifacts,
      notes: baseNotes,
      outPath: resolve(EVIDENCE_OUT_DIR, 'A03.control_order.max_abs_weight_delta.json'),
    });
    const evBaseSub = emitCheckedEvidenceRecord({
      criterionId: 'A03.control_order.max_abs_weight_delta',
      role: 'implementation',
      subjectPath: DEFAULT_NI_V2_GLB,
      subjectAsset: 'rex_thorbo_ni_v2_forma_workflow',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: baseRep.worst_max_abs_weight_delta,
      n: baseRep.n_channels,
      artifacts: baseArtifacts,
      notes: baseNotes,
      outPath: resolve(EVIDENCE_FORMA_DIR, 'A03.control_order.max_abs_weight_delta.json'),
    });

    // Pass 2: v4-a00-runtime worktree with pure A03 control-state reducer (must PASS <= 1e-6)
    const wtRep = await runCb08Pass(browser, { label: 'v4_a00_runtime', overrideWebDir: WORKTREE_WEB, isWorktree: true });
    const wtReportPath = resolve(OUT_DIR, 'cb08_worktree_report.json');
    writeJson(wtReportPath, wtRep);

    const wtArtifacts = [
      wtReportPath,
      ...wtRep.pair_1_gaze_down_15_and_neutral.pngs,
      ...wtRep.pair_2_gaze_right_25_and_smile.pngs,
    ];
    const evWt = emitCheckedEvidenceRecord({
      criterionId: 'A03.control_order.max_abs_weight_delta',
      role: 'implementation',
      subjectPath: resolve(WORKTREE_WEB, 'studio.js'),
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: wtRep.worst_max_abs_weight_delta,
      n: wtRep.n_channels,
      artifacts: wtArtifacts,
      notes: `A03 pure control-state reducer on v4-a00-runtime (4 pairs: gaze+neutral, gaze+smile, viseme_O+smile, blink+gaze): worst max |dw|=${wtRep.worst_max_abs_weight_delta} across ${wtRep.n_channels} channels/quat components; worst rendered pixel diff=${wtRep.worst_image_max_abs_diff}. Note: A03 proves order determinism; socket-cap cutout belongs to A02/A04.`,
      outPath: resolve(EVIDENCE_WORKTREE_DIR, 'A03.control_order.max_abs_weight_delta.json'),
    });

    console.log(
      JSON.stringify(
        {
          baseline_worst_delta: baseRep.worst_max_abs_weight_delta,
          worktree_worst_delta: wtRep.worst_max_abs_weight_delta,
          worktree_worst_img_diff: wtRep.worst_image_max_abs_diff,
          worktree_pageErrors: wtRep.pageErrors,
          evBaseTop,
          evBaseSub,
          evWt,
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

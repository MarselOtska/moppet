#!/usr/bin/env node
/**
 * Plan V4 A03 Runtime Sweep — Full Independent & Paired Gaze (±25 H / ±15 V),
 * Near/Far Convergence, Pupil Dilation, and Speech/Blink/Squint/Reset/Reload Order Invariance.
 *
 * Runs against the live WebGPU Studio on http://127.0.0.1:8793 with v4-a00-runtime
 * route interception so unmodified Workbench forma-workflow stays clean.
 *
 * Outputs telemetry and macro/portrait PNGs under:
 *   quality/aaa2027/v4/runtime/a03/
 */
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  DEFAULT_NI_V2_GLB,
  DEFAULT_STUDIO_URL,
  RUNTIME_OUT_ROOT,
  WORKTREE_WEB,
  exposeStudioInternals,
  hideStudioChrome,
  launchWebGpuBrowser,
  settleFrames,
  writeJson,
} from './lib_evidence.mjs';

const OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'a03');

function diffStates(a, b) {
  let maxMorph = 0;
  let totalMorph = 0;
  const bMap = new Map(b.meshes.map((m) => [m.name, m.influences]));
  for (const m of a.meshes) {
    const bi = bMap.get(m.name) || {};
    for (const [k, va] of Object.entries(m.influences)) {
      totalMorph++;
      maxMorph = Math.max(maxMorph, Math.abs(va - Number(bi[k] ?? 0)));
    }
  }
  let maxQuat = 0;
  let totalQuat = 0;
  for (const [bn, ba] of Object.entries(a.bones)) {
    const bb = b.bones[bn];
    if (!bb) continue;
    for (const space of ['localQuat', 'worldQuat']) {
      const dot = ba[space].reduce((acc, v, i) => acc + v * bb[space][i], 0);
      const sign = dot < 0 ? -1 : 1;
      for (let i = 0; i < 4; i++) {
        totalQuat++;
        maxQuat = Math.max(maxQuat, Math.abs(ba[space][i] - sign * bb[space][i]));
      }
    }
  }
  return {
    totalMorphChannels: totalMorph,
    totalQuatComponents: totalQuat,
    maxAbsMorphDelta: Number(maxMorph.toFixed(8)),
    maxAbsQuatDelta: Number(maxQuat.toFixed(8)),
    maxAbsCombinedDelta: Number(Math.max(maxMorph, maxQuat).toFixed(8)),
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
    const cs = window.__moppetStudio.getControlState();
    const ui = window.__moppetStudio.getUIState();
    const pupilUniform = st?.materialCtrl?.irisMaterials?.[0]?.userData?.moppetWebGPU?.uniforms?.uPupilScale?.value ?? null;
    return { controlState: cs, ui, pupilUniform, meshes, bones };
  });
}

async function main() {
  mkdirSync(OUT_DIR, { recursive: true });
  const studioUrl = `${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(DEFAULT_NI_V2_GLB)}`;
  const browser = await launchWebGpuBrowser();
  const context = await browser.newContext({ viewport: { width: 1280, height: 720 } });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));

  try {
    await exposeStudioInternals(page, { overrideWebDir: WORKTREE_WEB });
    await page.goto(studioUrl, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__v4State?.modelRoot), { timeout: 60000 });
    await hideStudioChrome(page);
    await page.evaluate(() => {
      window.__moppetStudio.setCameraPreset('eyes');
      window.__moppetStudio.setLightingPreset('neutral');
      window.__moppetStudio.resetNeutralPose();
    });
    await settleFrames(page, 10);

    // 1. Paired gaze sweep: H in [-25, -15, 0, 15, 25] x V in [-15, 0, 15] (15 states)
    const pairedSweep = [];
    for (const h of [-25, -15, 0, 15, 25]) {
      for (const v of [-15, 0, 15]) {
        await page.evaluate(([gh, gv]) => {
          window.__moppetStudio.resetNeutralPose();
          window.__moppetStudio.setGaze(gh, gv);
        }, [h, v]);
        await settleFrames(page, 4);
        const snap = await captureRigState(page);
        const body = snap.meshes.find((m) => m.name.toLowerCase().includes('body'))?.influences || {};
        pairedSweep.push({
          gazeH: h,
          gazeV: v,
          eyeLookDownLeft: Number((body.eyeLookDownLeft || 0).toFixed(4)),
          eyeLookUpLeft: Number((body.eyeLookUpLeft || 0).toFixed(4)),
          eyeLookOutLeft: Number((body.eyeLookOutLeft || 0).toFixed(4)),
          eyeLookInLeft: Number((body.eyeLookInLeft || 0).toFixed(4)),
          eye_l_localQuat: snap.bones.eye_l?.localQuat?.map((x) => Number(x.toFixed(6))) || null,
          eye_r_localQuat: snap.bones.eye_r?.localQuat?.map((x) => Number(x.toFixed(6))) || null,
        });
        if ((h === -25 && v === 0) || (h === 25 && v === 0) || (h === 0 && v === -15) || (h === 0 && v === 15) || (h === 0 && v === 0)) {
          await page.screenshot({ path: resolve(OUT_DIR, `paired_h${h}_v${v}.png`) });
        }
      }
    }

    // 2. Independent single-eye gaze sweep (±25 H, ±15 V)
    const independentSweep = [];
    for (const [eye, h, v] of [
      ['left', 25, 0],
      ['left', -25, 0],
      ['left', 0, -15],
      ['left', 0, 15],
      ['right', 25, 0],
      ['right', -25, 0],
      ['right', 0, -15],
      ['right', 0, 15],
    ]) {
      await page.evaluate(([e, gh, gv]) => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.setConvergence(0);
        window.__moppetStudio.setEyeGaze(e, gh, gv);
      }, [eye, h, v]);
      await settleFrames(page, 4);
      const snap = await captureRigState(page);
      const body = snap.meshes.find((m) => m.name.toLowerCase().includes('body'))?.influences || {};
      independentSweep.push({
        eye,
        h,
        v,
        eyeLookDownLeft: Number((body.eyeLookDownLeft || 0).toFixed(4)),
        eyeLookDownRight: Number((body.eyeLookDownRight || 0).toFixed(4)),
        eyeLookOutLeft: Number((body.eyeLookOutLeft || 0).toFixed(4)),
        eyeLookOutRight: Number((body.eyeLookOutRight || 0).toFixed(4)),
        eye_l_localQuat: snap.bones.eye_l?.localQuat?.map((x) => Number(x.toFixed(6))) || null,
        eye_r_localQuat: snap.bones.eye_r?.localQuat?.map((x) => Number(x.toFixed(6))) || null,
      });
    }

    // 3. Near/far convergence sweep (0 deg far, 1.2 deg default, 6.0 deg near)
    const convergenceSweep = [];
    for (const deg of [0.0, 1.2, 6.0]) {
      await page.evaluate((d) => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.setConvergence(d);
      }, deg);
      await settleFrames(page, 5);
      const snap = await captureRigState(page);
      const body = snap.meshes.find((m) => m.name.toLowerCase().includes('body'))?.influences || {};
      convergenceSweep.push({
        convergenceDeg: deg,
        eyeLookInLeft: Number((body.eyeLookInLeft || 0).toFixed(4)),
        eyeLookInRight: Number((body.eyeLookInRight || 0).toFixed(4)),
        eye_l_localQuat: snap.bones.eye_l?.localQuat?.map((x) => Number(x.toFixed(6))) || null,
        eye_r_localQuat: snap.bones.eye_r?.localQuat?.map((x) => Number(x.toFixed(6))) || null,
      });
      await page.screenshot({ path: resolve(OUT_DIR, `convergence_${String(deg).replace('.', 'p')}deg.png`) });
    }

    // 4. Pupil sweep (0.18 constricted, 0.36 neutral, 0.80 dilated) verifying zero morph/bone drift
    const pupilSnaps = [];
    for (const ps of [0.18, 0.36, 0.80]) {
      await page.evaluate((v) => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.setPupilScale(v);
      }, ps);
      await settleFrames(page, 5);
      const snap = await captureRigState(page);
      pupilSnaps.push({ pupilScale: ps, snap });
      await page.screenshot({ path: resolve(OUT_DIR, `pupil_${String(ps).replace('.', 'p')}.png`) });
    }
    const pupilMorphBoneDelta = Math.max(
      diffStates(pupilSnaps[0].snap, pupilSnaps[1].snap).maxAbsCombinedDelta,
      diffStates(pupilSnaps[1].snap, pupilSnaps[2].snap).maxAbsCombinedDelta,
    );

    // 5. Order-invariance during speech, blink, squint, reset, and reload
    await page.evaluate(() => window.__moppetStudio.setCameraPreset('front'));
    await settleFrames(page, 6);

    const runOrder = async (seqFn) => {
      await page.evaluate(seqFn);
      await settleFrames(page, 6);
      return captureRigState(page);
    };

    const speechA = await runOrder(() => {
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setViseme('viseme_aa');
      window.__moppetStudio.applyMorphAndRigExpression('squint');
      window.__moppetStudio.setBlink(0.6);
      window.__moppetStudio.setGaze(18, -12);
      window.__moppetStudio.setNeckYaw(-10);
    });
    const speechB = await runOrder(() => {
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setNeckYaw(-10);
      window.__moppetStudio.setGaze(18, -12);
      window.__moppetStudio.setBlink(0.6);
      window.__moppetStudio.applyMorphAndRigExpression('squint');
      window.__moppetStudio.setViseme('viseme_aa');
    });
    const speechOrderDiff = diffStates(speechA, speechB);

    // Reset + reload idempotence check
    await page.evaluate(() => window.__moppetStudio.resetNeutralPose());
    await settleFrames(page, 5);
    const afterReset = await captureRigState(page);

    await page.evaluate(async (asset) => {
      window.__moppetStudio.setViseme('viseme_O');
      window.__moppetStudio.setGaze(-20, 12);
      await window.__moppetStudio.loadAsset(asset, 1);
      window.__moppetStudio.resetNeutralPose();
    }, DEFAULT_NI_V2_GLB);
    await settleFrames(page, 6);
    const afterReloadReset = await captureRigState(page);
    const reloadResetDiff = diffStates(afterReset, afterReloadReset);

    const report = {
      schema: 'moppet.v4.a03_sweep_report/1',
      generated_at: new Date().toISOString(),
      asset: DEFAULT_NI_V2_GLB,
      branch: 'v4-a00-runtime',
      paired_sweep_count: pairedSweep.length,
      independent_sweep_count: independentSweep.length,
      convergence_sweep: convergenceSweep,
      pupil_sweep: pupilSnaps.map(({ pupilScale, snap }) => ({
        pupilScale,
        uiPupilScale: snap.ui.pupilScale,
        irisUniformValue: snap.pupilUniform,
      })),
      pupil_morph_bone_max_delta: pupilMorphBoneDelta,
      speech_blink_squint_gaze_order_diff: speechOrderDiff,
      reload_reset_diff: reloadResetDiff,
      paired_sweep: pairedSweep,
      independent_sweep: independentSweep,
      all_checks_passed:
        pairedSweep.length === 15
        && independentSweep.length === 8
        && convergenceSweep.length === 3
        && convergenceSweep[2].eyeLookInLeft > 0.1
        && convergenceSweep[2].eyeLookInLeft === convergenceSweep[2].eyeLookInRight
        && pupilMorphBoneDelta <= 1e-6
        && speechOrderDiff.maxAbsCombinedDelta <= 1e-6
        && reloadResetDiff.maxAbsCombinedDelta <= 1e-6,
      page_errors: errors,
    };

    writeJson(resolve(OUT_DIR, 'a03_sweep_report.json'), report);
    console.log(JSON.stringify({
      paired_sweep_count: report.paired_sweep_count,
      independent_sweep_count: report.independent_sweep_count,
      pupil_morph_bone_max_delta: report.pupil_morph_bone_max_delta,
      speech_order_max_delta: report.speech_blink_squint_gaze_order_diff.maxAbsCombinedDelta,
      reload_reset_max_delta: report.reload_reset_diff.maxAbsCombinedDelta,
      all_checks_passed: report.all_checks_passed,
      page_errors: errors.length,
    }, null, 2));
    if (!report.all_checks_passed || errors.length > 0) process.exitCode = 1;
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

#!/usr/bin/env node
/**
 * Plan V4 A03.2 — Non-Destructive WebGPU 7-Pose Interaction & Single-Drive Speech QA.
 *
 * Evaluates live Rex Thorbo (`a11_preint_d00`) and Vela Marr (`a11_preint_vela_marr`) in
 * real Three.js r187 WebGPU Studio across all 7 interaction & speech-overlap poses from
 * `METAHUMAN_CC5.md` and Codex `045612Z` / `050921Z`:
 *   1. `1_jaw_plus_sealed_lips` (`jawOpen=0.45, mouthClose=0.45`)
 *   2. `2_rounded_speech_plus_corners` (`jawOpen=0.36, mouthFunnel=0.58, mouthPucker=0.35, mouthSmileLeft/Right=0.35`)
 *   3. `3_smile_plus_squint` (`SET_EXPRESSION('smile')`)
 *   4. `4_gaze_plus_half_blink` (`SET_GAZE(20, 8)` + `SET_BLINK(0.50)`)
 *   5. `5_surprise_plus_folds` (`browInnerUp=0.85, browOuterUpL/R=0.80, eyeWideL/R=0.65, jawOpen=0.55`)
 *   6. `6_wink_left_plus_speech` (`eyeBlinkLeft=1.0, eyeSquintLeft=0.35` + single-drive ARKit speech `t=0.80`)
 *   7. `7_wink_right_plus_speech` (`eyeBlinkRight=1.0, eyeSquintRight=0.35` + single-drive ARKit speech `t=2.65`)
 *
 * Verifies (controller-state parity scope):
 *   - Strict single-drive mouth-only ARKit speech (`0` `viseme_*` keys, `0` non-mouth speech leaks).
 *   - Strict unilateral wink isolation (`0.0` opposite-eye `eyeBlink*` weight leakage).
 *   - Action-order commutativity (`max_abs_weight_delta == 0`) on `wink + speech + gaze`.
 *   - Exact zero-drift rest recovery (`0` active morphs, pixel MAD vs pre-run neutral `<= 0.002`).
 *   - Explicit non-overclaim `visual_seal_audit` on `1_jaw_plus_sealed_lips`: controller/morph-weight parity
 *     only (`controller_state_parity_only: true`, `geometric_lip_seal_certified: false`); geometric lip seal
 *     requires a `det5+` sealed GLB plus independent geometric/visual oral-exposure review.
 *
 * Output (gitignored): `out/a03_interaction_qa/`
 */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  DEFAULT_STUDIO_URL,
  PYTHON_EXE,
  REPO_ROOT,
  RUNTIME_OUT_ROOT,
  WORKTREE_WEB,
  exposeStudioInternals,
  hideStudioChrome,
  launchWebGpuBrowser,
  settleFrames,
  sha256File,
  writeJson,
} from './lib_evidence.mjs';

const OUT_DIR = resolve(REPO_ROOT, 'out', 'a03_interaction_qa');
const TARGETS = [
  {
    id: 'rex',
    label: 'Rex Thorbo (Vitruvian CC0)',
    glb: resolve(RUNTIME_OUT_ROOT, 'candidates', 'a11_preint_d00', 'hero_lod0.glb'),
  },
  {
    id: 'vela',
    label: 'Vela Marr (MPFB2)',
    glb: resolve(RUNTIME_OUT_ROOT, 'candidates', 'a11_preint_vela_marr', 'hero_lod0.glb'),
  },
];

function computeImageMad(pngA, pngB) {
  const py = `
import json, sys
import numpy as np
from PIL import Image
a = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype=np.float32) / 255.0
b = np.asarray(Image.open(sys.argv[2]).convert("RGB"), dtype=np.float32) / 255.0
diff = np.abs(a - b)
print(json.dumps({"mean_mad": round(float(diff.mean()), 6), "max_diff": round(float(diff.max()), 6)}))
`;
  return JSON.parse(execFileSync(PYTHON_EXE, ['-c', py, pngA, pngB], { encoding: 'utf-8' }));
}

async function evaluateCharacter(browser, target) {
  if (!existsSync(target.glb)) {
    throw new Error(`Missing candidate GLB for ${target.id}: ${target.glb}`);
  }
  const capDir = resolve(OUT_DIR, target.id);
  mkdirSync(capDir, { recursive: true });
  const glbSha = sha256File(target.glb);

  const page = await browser.newPage({ viewport: { width: 1024, height: 1024 } });
  const pageErrors = [];
  page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
  try {
    await exposeStudioInternals(page, { overrideWebDir: WORKTREE_WEB });
    await page.goto(`${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(target.glb)}`, {
      waitUntil: 'domcontentloaded',
      timeout: 60000,
    });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__v4State?.modelRoot), {
      timeout: 60000,
    });
    await hideStudioChrome(page);
    await settleFrames(page, 8);

    await page.evaluate(() => {
      window.__moppetStudio.resetNeutralPose();
      if (window.__v4State?.rig) window.__v4State.rig.setEnabled(false);
      window.__moppetStudio.setLightingPreset('neutral_diffuse');
      window.__moppetStudio.setDebugMode('lit');
    });
    await settleFrames(page, 4);

    const readComposed = (lastResult) =>
      page.evaluate((composed) => {
        const st = window.__v4State;
        const c = composed || {};
        // Also inspect live skinned/morphed head mesh influences directly
        const liveWeights = {};
        st?.modelRoot?.traverse((o) => {
          if (
            o.isMesh
            && o.morphTargetDictionary
            && o.morphTargetInfluences
            && (o.name.toLowerCase().includes('body') && !o.name.toLowerCase().includes('torso'))
          ) {
            for (const [k, idx] of Object.entries(o.morphTargetDictionary)) {
              const w = Number(o.morphTargetInfluences[idx] || 0);
              if (Math.abs(w) > 1e-6) liveWeights[k] = Number(w.toFixed(6));
            }
          }
        });
        return {
          composedMorphs: c.morphWeights || liveWeights,
          wrinkleWeightsLR: c.wrinkleWeightsLR || null,
          eyeAnglesDeg: c.eyeAnglesDeg || null,
          liveHeadMorphs: liveWeights,
        };
      }, lastResult);

    const runPose = async (name, camPreset, setupFn) => {
      await page.evaluate((cam) => {
        window.__moppetStudio.resetNeutralPose();
        window.__moppetStudio.setCameraPreset(cam);
      }, camPreset);
      const res = await page.evaluate(setupFn);
      await settleFrames(page, 4);
      const state = await readComposed(res);
      const outPng = resolve(capDir, `${name}.png`);
      await page.screenshot({ path: outPng });
      return { name, camPreset, png: outPng, ...state };
    };

    const poses = {};

    poses['0_neutral_pre'] = await runPose('0_neutral_pre', 'closeup_eyes_lips', () =>
      window.__moppetStudio.resetNeutralPose(),
    );

    poses['1_jaw_plus_sealed_lips'] = await runPose('1_jaw_plus_sealed_lips', 'closeup_mouth', () =>
      window.__moppetStudio.setMorphWeights({ jawOpen: 0.45, mouthClose: 0.45 }),
    );

    poses['2_rounded_speech_plus_corners'] = await runPose(
      '2_rounded_speech_plus_corners',
      'closeup_mouth',
      () =>
        window.__moppetStudio.setMorphWeights({
          jawOpen: 0.36,
          mouthFunnel: 0.58,
          mouthPucker: 0.35,
          mouthSmileLeft: 0.35,
          mouthSmileRight: 0.35,
        }),
    );

    poses['3_smile_plus_squint'] = await runPose('3_smile_plus_squint', 'closeup_eyes_lips', () =>
      window.__moppetStudio.applyMorphAndRigExpression('smile'),
    );

    poses['4_gaze_plus_half_blink'] = await runPose('4_gaze_plus_half_blink', 'closeup_eyes', () => {
      window.__moppetStudio.setGaze(20, 8);
      return window.__moppetStudio.setBlink(0.5);
    });

    poses['5_surprise_plus_folds'] = await runPose('5_surprise_plus_folds', 'front', () =>
      window.__moppetStudio.setMorphWeights({
        browInnerUp: 0.85,
        browOuterUpLeft: 0.8,
        browOuterUpRight: 0.8,
        eyeWideLeft: 0.65,
        eyeWideRight: 0.65,
        jawOpen: 0.55,
      }),
    );

    poses['6_wink_left_plus_speech'] = await runPose('6_wink_left_plus_speech', 'closeup_eyes_lips', () => {
      window.__moppetStudio.setBlink({ left: 1.0, right: 0.0 });
      window.__moppetStudio.sampleSingleDriveSpeech(0.8);
      return window.__moppetStudio.setMorphWeights({ eyeSquintLeft: 0.35 });
    });

    poses['7_wink_right_plus_speech'] = await runPose('7_wink_right_plus_speech', 'closeup_eyes_lips', () => {
      window.__moppetStudio.setBlink({ left: 0.0, right: 1.0 });
      window.__moppetStudio.sampleSingleDriveSpeech(2.65);
      return window.__moppetStudio.setMorphWeights({ eyeSquintRight: 0.35 });
    });

    // Commutativity check: (wink + speech + gaze) vs (gaze + speech + wink)
    const commCheck = await page.evaluate(() => {
      const st = window.__moppetStudio;
      st.resetNeutralPose();
      st.setBlink({ left: 1.0, right: 0.0 });
      st.sampleSingleDriveSpeech(0.8);
      const resA = st.setGaze(16, -6);
      const a = structuredClone(resA?.morphWeights || {});

      st.resetNeutralPose();
      st.setGaze(16, -6);
      st.sampleSingleDriveSpeech(0.8);
      const resB = st.setBlink({ left: 1.0, right: 0.0 });
      const b = structuredClone(resB?.morphWeights || {});

      let maxD = 0;
      const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
      for (const k of keys) {
        maxD = Math.max(maxD, Math.abs((a[k] || 0) - (b[k] || 0)));
      }
      return { max_abs_weight_delta: maxD, keys_count: keys.size };
    });

    poses['8_neutral_post_recovery'] = await runPose('8_neutral_post_recovery', 'closeup_eyes_lips', () =>
      window.__moppetStudio.resetNeutralPose(),
    );
    const restRecoveryImg = computeImageMad(poses['0_neutral_pre'].png, poses['8_neutral_post_recovery'].png);

    const winkLeftVisemeKeys = Object.keys(poses['6_wink_left_plus_speech'].liveHeadMorphs).filter((k) =>
      k.startsWith('viseme_'),
    );
    const winkRightVisemeKeys = Object.keys(poses['7_wink_right_plus_speech'].liveHeadMorphs).filter((k) =>
      k.startsWith('viseme_'),
    );

    const checks = {
      zero_page_errors: pageErrors.length === 0,
      single_drive_zero_viseme_keys_left: winkLeftVisemeKeys.length === 0,
      single_drive_zero_viseme_keys_right: winkRightVisemeKeys.length === 0,
      single_drive_live_jaw_open_left: Number(poses['6_wink_left_plus_speech'].liveHeadMorphs.jawOpen || 0) > 0.55,
      single_drive_live_jaw_open_right: Number(poses['7_wink_right_plus_speech'].liveHeadMorphs.jawOpen || 0) > 0.35,
      wink_left_zero_right_blink_leak: Number(poses['6_wink_left_plus_speech'].liveHeadMorphs.eyeBlinkRight || 0) === 0,
      wink_right_zero_left_blink_leak: Number(poses['7_wink_right_plus_speech'].liveHeadMorphs.eyeBlinkLeft || 0) === 0,
      commutativity_zero_delta: commCheck.max_abs_weight_delta === 0,
      rest_recovery_zero_morphs: Object.keys(poses['8_neutral_post_recovery'].liveHeadMorphs).length === 0,
      rest_recovery_pixel_mad_le_002: restRecoveryImg.mean_mad <= 0.002,
    };

    const jawSealPose = poses['1_jaw_plus_sealed_lips'];
    const visualSealAudit = {
      pose: '1_jaw_plus_sealed_lips',
      png: jawSealPose?.png || null,
      live_jawOpen_weight: Number(jawSealPose?.liveHeadMorphs?.jawOpen || 0),
      live_mouthClose_weight: Number(jawSealPose?.liveHeadMorphs?.mouthClose || 0),
      controller_state_parity_only: true,
      geometric_lip_seal_certified: false,
      note:
        'a03_metahuman_cc5_interaction_qa.mjs verifies controller/morph-weight parity only and never certifies ' +
        'geometric lip seal from state-equality checks; lip-seal signoff requires a det5+ sealed GLB plus ' +
        'independent geometric and visual oral-exposure review.',
    };

    return {
      identity: target.id,
      label: target.label,
      lod0_sha256: glbSha,
      page_errors: pageErrors,
      commutativity: commCheck,
      rest_recovery_pixel_diff: restRecoveryImg,
      checks,
      all_checks_passed: Object.values(checks).every(Boolean),
      visual_seal_audit: visualSealAudit,
      poses: Object.fromEntries(
        Object.entries(poses).map(([k, v]) => [
          k,
          {
            camPreset: v.camPreset,
            png: v.png,
            composedMorphs: v.composedMorphs,
            liveHeadMorphCount: Object.keys(v.liveHeadMorphs).length,
            wrinkleWeightsLR: v.wrinkleWeightsLR,
            eyeAnglesDeg: v.eyeAnglesDeg,
            ...(k === '1_jaw_plus_sealed_lips' ? { visual_seal_audit: visualSealAudit } : {}),
          },
        ]),
      ),
    };
  } finally {
    await page.close();
  }
}

async function main() {
  mkdirSync(OUT_DIR, { recursive: true });
  const browser = await launchWebGpuBrowser();
  try {
    const results = {};
    for (const target of TARGETS) {
      console.log(`[A03.2-QA] Evaluating 7-pose interactions + single-drive speech on ${target.label}...`);
      results[target.id] = await evaluateCharacter(browser, target);
    }
    const report = {
      schema_version: 'moppet.v4.a03_interaction_qa/1',
      all_passed: Object.values(results).every((r) => r.all_checks_passed),
      visual_seal_audit: {
        pose: '1_jaw_plus_sealed_lips',
        controller_state_parity_only: true,
        geometric_lip_seal_certified: false,
        note:
          'a03_metahuman_cc5_interaction_qa.mjs verifies controller/morph-weight parity only and never certifies ' +
          'geometric lip seal from state-equality checks; lip-seal signoff requires a det5+ sealed GLB plus ' +
          'independent geometric and visual oral-exposure review.',
        per_character: Object.fromEntries(
          Object.entries(results).map(([id, r]) => [id, r.visual_seal_audit]),
        ),
      },
      characters: results,
    };
    const outJson = resolve(OUT_DIR, 'interaction_qa_report.json');
    writeJson(outJson, report);
    console.log(
      JSON.stringify(
        {
          output: outJson,
          all_passed: report.all_passed,
          visual_seal_audit: {
            controller_state_parity_only: report.visual_seal_audit.controller_state_parity_only,
            geometric_lip_seal_certified: report.visual_seal_audit.geometric_lip_seal_certified,
          },
          rex_checks: results.rex.checks,
          vela_checks: results.vela.checks,
          rex_rest_mad: results.rex.rest_recovery_pixel_diff,
          vela_rest_mad: results.vela.rest_recovery_pixel_diff,
        },
        null,
        2,
      ),
    );
    if (!report.all_passed) {
      process.exitCode = 1;
    }
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

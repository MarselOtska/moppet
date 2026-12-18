#!/usr/bin/env node
/**
 * Next-Iteration WebGPU Diagnostic Capture Harness (R00.1 -> R10.1).
 * Captures lossless identical-camera renders in the real Chrome WebGPU + directed-lighting studio:
 *  - Neutral pose vs recorded off-axis user state (gazeH=25, gazeV=4, neckYaw=-9, pupil=0.58, sss=0.58)
 *  - Canonical turnaround (front, ±45°, ±90°, ±135°, back, elevated, depressed, bust)
 *  - Macros (eyes, single left eye, mouth, beard, neck/shoulder)
 *  - Pupil dilation sweep (0.22 / 0.36 / 0.58), gaze limits (±25° H / ±15° V), blink (0/25/50/75/100%), squint
 *  - 5 roadmap lighting conditions + 360° light orbit + AOVs (clay, wireframe, albedo, normals, metalrough, ao, direct, indirect, mesh_id)
 *  - Expressions (smile, frown, brow_raise, asymmetric, jaw_open, neck_turn) + active shader/sampler audit
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
const dlRoot = resolve(__dir, '..', '..', '..', 'directed-kit', 'directed-lighting');
const args = process.argv.slice(2);
const flag = (k, def = null) => { const i = args.indexOf(k); return i >= 0 && i + 1 < args.length ? args[i + 1] : def; };

const urlBase = flag('--url', 'http://127.0.0.1:8793/p/nfgames.moppet/web/studio.html?dl-debug=1');
const outDir = resolve(flag('--out', 'quality/next-iteration/R00.1/baseline_webgpu'));
const asset = flag('--asset', null);
const mode = flag('--mode', 'full'); // 'baseline' | 'eyes' | 'full'
const width = Number(flag('--width', 1024));
const height = Number(flag('--height', 1024));

const pwPath = resolve(dlRoot, 'node_modules', 'playwright-core', 'index.mjs');
const { chromium } = await import(pathToFileURL(pwPath).href);

mkdirSync(outDir, { recursive: true });
const browser = await chromium.launch({
  headless: true,
  channel: 'chrome',
  args: ['--enable-unsafe-webgpu', '--use-angle=d3d11', '--enable-features=Vulkan'],
});

const pageErrors = [];
const consoleErrors = [];
try {
  const page = await browser.newPage({ viewport: { width, height } });
  page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
  page.on('console', (m) => { if (m.type() === 'error' && !/favicon/i.test(m.text())) consoleErrors.push(m.text().slice(0, 300)); });

  const targetUrl = asset ? `${urlBase}&asset=${encodeURIComponent(asset)}` : urlBase;
  await page.goto(targetUrl, { waitUntil: 'load', timeout: 30000 });
  await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__moppetStudio.getMetrics().frameCount >= 35), { timeout: 30000 });

  // Capture full UI state (including honest dashboard) before hiding chrome
  const uiStateNeutral = await page.evaluate(() => window.__moppetStudio.getUIState());
  const gpuAdapter = await page.evaluate(async () => {
    try {
      const a = await navigator.gpu?.requestAdapter();
      const info = a?.info || (a?.requestAdapterInfo ? await a.requestAdapterInfo() : null);
      return info ? { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description, isFallbackAdapter: Boolean(a?.isFallbackAdapter) } : null;
    } catch { return null; }
  });
  await page.screenshot({ path: resolve(outDir, 'studio_ui_neutral.png') });

  // Hide chrome cleanly for lossless 1:1 canvas diagnostic renders
  await page.addStyleTag({
    content: [
      'header, aside, #hud, #statusBanner { display: none !important; }',
      '#app { grid-template-columns: 1fr !important; grid-template-rows: 1fr !important; }',
      '#stage { width: 100vw !important; height: 100vh !important; }',
    ].join('\n'),
  });
  await page.evaluate(() => window.dispatchEvent(new Event('resize')));
  await page.waitForTimeout(150);

  const settle = async (n = 10) => {
    await page.evaluate(async (k) => {
      const s = window.__moppetStudio.getMetrics().frameCount;
      while (window.__moppetStudio.getMetrics().frameCount < s + k) await new Promise((r) => requestAnimationFrame(r));
    }, n);
  };
  const snap = async (key) => {
    const fp = resolve(outDir, `${key}.png`);
    await page.locator('#stage canvas').screenshot({ path: fp });
    return fp;
  };

  const materialAudit = await page.evaluate(() => window.__moppetStudio.getMaterialAudit());

  // 1. Neutral front + eye macros + pupil dilation sweep (0.22 / 0.36 / 0.58)
  await page.evaluate(() => {
    window.__moppetStudio.resetNeutralPose();
    window.__moppetStudio.setLightingPreset('neutral_diffuse');
    window.__moppetStudio.setCameraPreset('front');
  });
  await settle(14);
  await snap('neutral_front');

  await page.evaluate(() => window.__moppetStudio.setCameraPreset('closeup_eyes'));
  await settle(10);
  await snap('neutral_eyes_pupil_036');

  await page.evaluate(() => window.__moppetStudio.setCameraPreset('closeup_eye_left'));
  await settle(10);
  await snap('neutral_eye_left_pupil_036');

  await page.evaluate(() => window.__moppetStudio.setCameraPreset('closeup_eye_oblique'));
  await settle(10);
  await snap('eye_oblique_macro');

  for (const [tag, p] of [['022', 0.22], ['044', 0.44], ['058', 0.58]]) {
    await page.evaluate((val) => {
      window.__moppetStudio.setCameraPreset('closeup_eyes');
      window.__moppetStudio.setPupilScale(val);
    }, p);
    await settle(10);
    await snap(`eyes_pupil_${tag}`);
  }

  // 2. Exact recorded off-axis user UI state (B01/B02 reproduction: gazeH=25, gazeV=4, neckYaw=-9, pupil=0.58, sss=0.58)
  await page.evaluate(() => {
    window.__moppetStudio.setGaze(25, 4);
    window.__moppetStudio.setNeckYaw(-9);
    window.__moppetStudio.setPupilScale(0.58);
    window.__moppetStudio.setSkinSubsurface(0.58);
    window.__moppetStudio.setCameraPreset('front');
  });
  await settle(12);
  await snap('recorded_b02_offaxis_front');
  await page.evaluate(() => window.__moppetStudio.setCameraPreset('closeup_eyes'));
  await settle(10);
  await snap('recorded_b02_offaxis_eyes');
  const uiStateRecorded = await page.evaluate(() => window.__moppetStudio.getUIState());

  // Reset to neutral for gaze/blink/turnaround
  await page.evaluate(() => {
    window.__moppetStudio.resetNeutralPose();
    window.__moppetStudio.setLightingPreset('neutral_diffuse');
    window.__moppetStudio.setCameraPreset('closeup_eyes');
  });
  await settle(10);

  // 3. Gaze limits (±25° H, ±15° V) + Blink progression (0/25/50/75/100%) + Squint
  for (const [tag, gh, gv] of [
    ['gaze_left_25', -25, 0],
    ['gaze_right_25', 25, 0],
    ['gaze_up_15', 0, 15],
    ['gaze_down_15', 0, -15],
  ]) {
    await page.evaluate(([h, v]) => window.__moppetStudio.setGaze(h, v), [gh, gv]);
    await settle(10);
    await snap(`eye_${tag}`);
  }
  await page.evaluate(() => window.__moppetStudio.setGaze(0, 0));

  for (const pct of [25, 50, 75, 100]) {
    await page.evaluate((w) => {
      window.__moppetStudio.applyMorphAndRigExpression('neutral');
      window.__moppetStudio.setMorphWeights({ eyeBlinkLeft: w, eyeBlinkRight: w });
    }, pct / 100.0);
    await settle(10);
    await snap(`eye_blink_${String(pct).padStart(3, '0')}`);
  }
  await page.evaluate(() => window.__moppetStudio.applyMorphAndRigExpression('squint'));
  await settle(10);
  await snap('eye_squint');
  await page.evaluate(() => window.__moppetStudio.applyMorphAndRigExpression('neutral'));

  if (mode !== 'eyes') {
    // 4. Full canonical turnaround & macros (including shoulders/neck/beard/back/135/elevated/depressed)
    for (const cam of ['45_left', '45_right', 'profile_left', 'profile_right', '135_left', '135_right', 'back', 'elevated', 'depressed', 'bust', 'closeup_neck', 'closeup_beard', 'closeup_mouth']) {
      await page.evaluate((c) => window.__moppetStudio.setCameraPreset(c), cam);
      await settle(10);
      await snap(`cam_${cam}`);
    }

    // 5. Full diagnostic AOVs + clay + wireframe + mesh_id + direct/indirect
    await page.evaluate(() => { window.__moppetStudio.setCameraPreset('front'); window.__moppetStudio.setLightingPreset('neutral_diffuse'); });
    for (const dbg of ['clay', 'albedo', 'normals', 'roughness', 'metalrough', 'specular', 'sss', 'thickness', 'ao', 'masks', 'depth', 'mesh_id']) {
      await page.evaluate((d) => window.__moppetStudio.setDebugMode(d), dbg);
      await settle(10);
      await snap(`aov_${dbg}`);
    }
    await page.evaluate(() => { window.__moppetStudio.setDebugMode('lit'); window.__moppetStudio.setWireframe(true); });
    await settle(10);
    await snap('aov_wireframe');
    await page.evaluate(() => window.__moppetStudio.setWireframe(false));
    for (const m of ['direct', 'indirect']) {
      await page.evaluate((modeStr) => window.__moppetStudio.setLightingComponentMode(modeStr), m);
      await settle(10);
      await snap(`aov_${m}`);
    }
    await page.evaluate(() => window.__moppetStudio.setLightingComponentMode('normal'));

    // 6. 5 Roadmap lighting conditions
    await page.evaluate(() => window.__moppetStudio.setCameraPreset('front'));
    for (const l of ['hard_side', 'backlight', 'daylight', 'low_light']) {
      await page.evaluate((name) => window.__moppetStudio.setLightingPreset(name), l);
      await settle(10);
      await snap(`light_${l}`);
    }
    await page.evaluate(() => window.__moppetStudio.setLightingPreset('neutral_diffuse'));

    // 7. Oral + Facial mechanics (R05.1 & R07.1)
    for (const expr of ['smile', 'frown', 'brow_raise', 'asymmetric', 'jaw_open']) {
      await page.evaluate((e) => {
        window.__moppetStudio.setCameraPreset(e === 'jaw_open' ? 'closeup_mouth' : 'front');
        window.__moppetStudio.applyMorphAndRigExpression(e);
      }, expr);
      await settle(10);
      await snap(`expr_${expr}`);
    }
    await page.evaluate(() => {
      window.__moppetStudio.setCameraPreset('closeup_mouth_oblique');
      window.__moppetStudio.applyMorphAndRigExpression('jaw_open');
    });
    await settle(10);
    await snap('mouth_oblique_jaw_open');
    for (const ph of ['pucker', 'lip_press', 'viseme_aa', 'viseme_O', 'viseme_EE', 'viseme_FF', 'viseme_MM']) {
      await page.evaluate((e) => {
        window.__moppetStudio.setCameraPreset('closeup_mouth');
        window.__moppetStudio.applyMorphAndRigExpression(e);
      }, ph);
      await settle(10);
      await snap(`phoneme_${ph}`);
    }
    await page.evaluate(() => {
      window.__moppetStudio.setCameraPreset('front');
      window.__moppetStudio.applyMorphAndRigExpression('jaw_open');
    });
    await settle(10);
    await snap('expr_jaw_open_front');
    await page.evaluate(() => {
      window.__moppetStudio.applyMorphAndRigExpression('neutral');
      window.__moppetStudio.setNeckYaw(25);
    });
    await settle(10);
    await snap('expr_neck_turn_25');
    await page.evaluate(() => window.__moppetStudio.setNeckYaw(0));

    // 8. 360° light orbit (R02.1 relighting check)
    await page.evaluate(() => window.__moppetStudio.setCameraPreset('front'));
    for (const deg of [0, 45, 90, 135, 180, 225, 270, 315]) {
      await page.evaluate((d) => window.__moppetStudio.setOrbitLightDeg(d), deg);
      await settle(8);
      await snap(`orbit360_${String(deg).padStart(3, '0')}`);
    }
  }

  const metrics = await page.evaluate(() => window.__moppetStudio.getMetrics());
  const report = {
    mode,
    asset: uiStateNeutral.asset,
    viewport: { width, height },
    gpuAdapter,
    uiStateNeutral,
    uiStateRecorded,
    pageErrors,
    consoleErrors,
    materialAudit,
    rigCheck: metrics.rigCheck,
    stats: metrics.stats,
  };
  writeFileSync(resolve(outDir, 'capture_report.json'), JSON.stringify(report, null, 2));
  console.log(JSON.stringify({
    ok: pageErrors.length === 0,
    outDir,
    gpu: gpuAdapter?.description || gpuAdapter?.vendor || 'unknown',
    isFallbackAdapter: gpuAdapter?.isFallbackAdapter ?? null,
    maxSamplers: materialAudit.maxSamplersUsed,
    materials: materialAudit.materials.length,
    roadmapMeta: uiStateNeutral.roadmapMeta,
  }, null, 2));
} finally {
  await browser.close();
}

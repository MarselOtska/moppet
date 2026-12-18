#!/usr/bin/env node
/**
 * R07.1 / R04.1 / R02.1 Deterministic 24fps WebGPU Motion Clip & Strain Telemetry Capture Harness.
 * Captures 4 deterministic sequences at 640x640 in real Chrome WebGPU:
 *   1. blink_cycle (24 frames, closeup_eyes, held 100% closure)
 *   2. gaze_pursuit (24 frames, closeup_eyes, ±25° H + ±15° V with coupled lid tracking)
 *   3. speech_expression_arc (36 frames, front, smile/frown/brow_raise/jaw_open/phonemes + wrinkle strain)
 *   4. light_orbit_360 (24 frames, front, 0°..345° relighting orbit)
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
const dlRoot = resolve(__dir, '..', '..', '..', 'directed-kit', 'directed-lighting');
const args = process.argv.slice(2);
const flag = (k, def = null) => { const i = args.indexOf(k); return i >= 0 && i + 1 < args.length ? args[i + 1] : def; };

const urlBase = flag('--url', 'http://127.0.0.1:8793/p/nfgames.moppet/web/studio.html?dl-debug=1');
const outDir = resolve(flag('--out', 'quality/next-iteration/R07.1/motion_clips_ni_v2'));
const asset = flag('--asset', null);
const width = Number(flag('--width', 640));
const height = Number(flag('--height', 640));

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
const telemetry = { asset, fps: 24, viewport: { width, height }, sequences: {}, pageErrors, consoleErrors };

try {
  const page = await browser.newPage({ viewport: { width, height } });
  page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
  page.on('console', (m) => { if (m.type() === 'error' && !/favicon/i.test(m.text())) consoleErrors.push(m.text().slice(0, 300)); });

  const targetUrl = asset ? `${urlBase}&asset=${encodeURIComponent(asset)}` : urlBase;
  await page.goto(targetUrl, { waitUntil: 'load', timeout: 30000 });
  await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__moppetStudio.getMetrics().frameCount >= 35), { timeout: 30000 });

  await page.addStyleTag({
    content: [
      'header, aside, #hud, #statusBanner { display: none !important; }',
      '#app { grid-template-columns: 1fr !important; grid-template-rows: 1fr !important; }',
      '#stage { width: 100vw !important; height: 100vh !important; }',
    ].join('\n'),
  });
  await page.evaluate(() => window.dispatchEvent(new Event('resize')));
  await page.waitForTimeout(120);

  const settle = async (n = 4) => {
    await page.evaluate(async (k) => {
      const s = window.__moppetStudio.getMetrics().frameCount;
      while (window.__moppetStudio.getMetrics().frameCount < s + k) await new Promise((r) => requestAnimationFrame(r));
    }, n);
  };

  const captureSeq = async (seqName, steps) => {
    const seqDir = resolve(outDir, seqName);
    mkdirSync(seqDir, { recursive: true });
    const rows = [];
    for (let i = 0; i < steps.length; i++) {
      await steps[i]();
      await settle(4);
      const fp = resolve(seqDir, `f_${String(i).padStart(3, '0')}.png`);
      await page.locator('#stage canvas').screenshot({ path: fp });
      const tel = await page.evaluate(() => window.__moppetStudio.getDeformationTelemetry());
      rows.push({ frame: i, file: fp, ...tel });
    }
    telemetry.sequences[seqName] = { frameCount: rows.length, frames: rows };
  };

  // 1. Blink cycle (24 frames, held 100% endpoint)
  const blinkWeights = [
    0.0, 0.0, 0.15, 0.35, 0.60, 0.85,
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    0.85, 0.60, 0.35, 0.15, 0.0, 0.0,
    0.0, 0.45, 0.90, 0.90, 0.45, 0.0,
  ];
  await page.evaluate(() => {
    window.__moppetStudio.resetNeutralPose();
    window.__moppetStudio.setLightingPreset('neutral_diffuse');
    window.__moppetStudio.setCameraPreset('closeup_eyes');
  });
  await captureSeq('blink_cycle', blinkWeights.map((w) => async () => {
    await page.evaluate((bw) => window.__moppetStudio.setMorphWeights({ eyeBlinkLeft: bw, eyeBlinkRight: bw }), w);
  }));

  // 2. Gaze pursuit (24 frames: ±25° H, ±15° V, diagonal, neutral)
  const gazeKeyframes = [
    [0, 0], [-12, 0], [-25, 0], [-25, 0], [-12, 0], [0, 0],
    [12, 0], [25, 0], [25, 0], [12, 0], [0, 0], [0, 8],
    [0, 15], [0, 15], [0, 6], [0, -8], [0, -15], [0, -15],
    [-18, -10], [18, 10], [18, -10], [-18, 10], [0, 0], [0, 0],
  ];
  await page.evaluate(() => {
    window.__moppetStudio.resetNeutralPose();
    window.__moppetStudio.setCameraPreset('closeup_eyes');
  });
  await captureSeq('gaze_pursuit', gazeKeyframes.map(([h, v]) => async () => {
    await page.evaluate(([gh, gv]) => window.__moppetStudio.setGaze(gh, gv), [h, v]);
  }));

  // 3. Speech & expression arc (36 frames with strain-coupled wrinkles!)
  const lerpMorph = (a, b, t) => {
    const out = {};
    const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
    for (const k of keys) {
      const v = (a[k] || 0) * (1 - t) + (b[k] || 0) * t;
      if (Math.abs(v) > 1e-4) out[k] = Number(v.toFixed(4));
    }
    return out;
  };
  const keyPoses = [
    {},
    { mouthSmileLeft: 0.90, mouthSmileRight: 0.90, cheekSquintLeft: 0.78, cheekSquintRight: 0.78, eyeSquintLeft: 0.55, eyeSquintRight: 0.55 },
    {},
    { browDownLeft: 0.92, browDownRight: 0.92, mouthFrownLeft: 0.70, mouthFrownRight: 0.70, noseSneerLeft: 0.22, noseSneerRight: 0.22 },
    { browInnerUp: 0.95, browOuterUpLeft: 0.85, browOuterUpRight: 0.85, eyeWideLeft: 0.35, eyeWideRight: 0.35 },
    { jawOpen: 0.72, viseme_aa: 0.90, mouthLowerDownLeft: 0.22, mouthLowerDownRight: 0.22 },
    { jawOpen: 0.35, mouthFunnel: 0.72, mouthPucker: 0.45, viseme_O: 0.95 },
    { jawOpen: 0.16, mouthSmileLeft: 0.55, mouthSmileRight: 0.55, mouthStretchLeft: 0.45, mouthStretchRight: 0.45, viseme_E: 0.90 },
    { jawOpen: 0.08, mouthRollLower: 0.75, mouthUpperUpLeft: 0.35, mouthUpperUpRight: 0.35, viseme_FF: 0.90 },
    { jawOpen: 0.0, mouthClose: 0.90, mouthPressLeft: 0.65, mouthPressRight: 0.65 },
    {},
  ];
  const speechSteps = [];
  for (let s = 0; s < keyPoses.length - 1; s++) {
    for (const t of [0.0, 0.5, 1.0]) {
      const m = lerpMorph(keyPoses[s], keyPoses[s + 1], t);
      speechSteps.push(m);
    }
  }
  while (speechSteps.length < 36) speechSteps.push({});
  await page.evaluate(() => {
    window.__moppetStudio.resetNeutralPose();
    window.__moppetStudio.setCameraPreset('front');
  });
  await captureSeq('speech_expression_arc', speechSteps.slice(0, 36).map((m) => async () => {
    await page.evaluate((map) => window.__moppetStudio.setMorphWeights(map), m);
  }));

  // 4. 360° light orbit (24 frames, 15° steps)
  await page.evaluate(() => {
    window.__moppetStudio.resetNeutralPose();
    window.__moppetStudio.setCameraPreset('front');
  });
  const orbitDegs = Array.from({ length: 24 }, (_, i) => i * 15);
  await captureSeq('light_orbit_360', orbitDegs.map((deg) => async () => {
    await page.evaluate((d) => window.__moppetStudio.setOrbitLightDeg(d), deg);
  }));

  writeFileSync(resolve(outDir, 'motion_telemetry.json'), JSON.stringify(telemetry, null, 2));
  console.log(JSON.stringify({
    ok: pageErrors.length === 0 && consoleErrors.length === 0,
    outDir,
    sequences: Object.fromEntries(Object.entries(telemetry.sequences).map(([k, v]) => [k, v.frameCount])),
    pageErrors,
    consoleErrors,
  }, null, 2));
} finally {
  await browser.close();
}

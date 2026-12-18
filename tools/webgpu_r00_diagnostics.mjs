#!/usr/bin/env node
/**
 * R00/R03 Headless Chrome WebGPU Diagnostic Capture (identical camera, per-mesh audit, AOVs, eye/mouth isolation, 360 light).
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
const dlRoot = resolve(__dir, '..', '..', '..', 'directed-kit', 'directed-lighting');
const args = process.argv.slice(2);
const flag = (k, def = null) => { const i = args.indexOf(k); return i >= 0 && i + 1 < args.length ? args[i + 1] : def; };

const urlBase = flag('--url', 'http://127.0.0.1:8793/p/nfgames.moppet/web/studio.html?dl-debug=1');
const outDir = resolve(flag('--out', 'quality/aaa2027/renders/R00_baseline_webgpu'));
const asset = flag('--asset', null);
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

  // Hide chrome & HUD overlays cleanly during diagnostic captures so canvas renders full uncropped resolution
  await page.addStyleTag({
    content: [
      'header, aside, #hud, #statusBanner { display: none !important; }',
      '#app { grid-template-columns: 1fr !important; grid-template-rows: 1fr !important; }',
      '#stage { width: 100vw !important; height: 100vh !important; }',
    ].join('\n'),
  });
  await page.evaluate(() => window.dispatchEvent(new Event('resize')));
  await page.waitForTimeout(150);

  const settle = async (n = 12) => {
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

  // 1. Canonical front neutral + lighting components + debug AOVs
  await page.evaluate(() => { window.__moppetStudio.setCameraPreset('front'); window.__moppetStudio.setLightingPreset('neutral_diffuse'); });
  await settle(16);
  await snap('aov_lit_neutral');

  for (const mode of ['direct', 'indirect']) {
    await page.evaluate((m) => window.__moppetStudio.setLightingComponentMode(m), mode);
    await settle(10);
    await snap(`aov_${mode}_lighting`);
  }
  await page.evaluate(() => window.__moppetStudio.setLightingComponentMode('normal'));

  for (const dbg of ['albedo', 'normals', 'metalrough', 'ao', 'clay', 'sampler-heatmap', 'pbr-validator']) {
    await page.evaluate((d) => window.__moppetStudio.setDebugMode(d), dbg);
    await settle(10);
    await snap(`aov_${dbg}`);
  }
  await page.evaluate(() => { window.__moppetStudio.setDebugMode('lit'); window.__moppetStudio.setWireframe(true); });
  await settle(10);
  await snap('aov_wireframe');
  await page.evaluate(() => window.__moppetStudio.setWireframe(false));

  const meshLegend = await page.evaluate(() => window.__moppetStudio.setMeshIdMode(true));
  await settle(8);
  await snap('aov_mesh_id');
  await page.evaluate(() => window.__moppetStudio.setMeshIdMode(false));

  // 2. Eye macro per-mesh isolation (R04 outer-corner black bar diagnosis!)
  await page.evaluate(() => { window.__moppetStudio.setCameraPreset('closeup_eyes'); window.__moppetStudio.setLightingPreset('neutral_diffuse'); });
  await settle(14);
  for (const [tag, hideList] of [
    ['eye_all', []],
    ['eye_no_occlusion', ['occlusion']],
    ['eye_no_tearline', ['tearline']],
    ['eye_no_lashes', ['lash']],
    ['eye_only_iris_skin', ['occlusion', 'tearline', 'lash', 'cornea']],
  ]) {
    await page.evaluate((hides) => {
      window.__moppetStudio.setMeshVisibility('', true);
      for (const h of hides) window.__moppetStudio.setMeshVisibility(h, false);
    }, hideList);
    await settle(10);
    await snap(`iso_${tag}`);
  }
  await page.evaluate(() => { window.__moppetStudio.setMeshVisibility('', true); window.__moppetStudio.setMeshIdMode(true); });
  await settle(8);
  await snap('iso_eye_mesh_id');
  await page.evaluate(() => window.__moppetStudio.setMeshIdMode(false));

  // 3. Jaw-open mouth macro & partial/full blink + gaze limits (R04 & R05 verification!)
  await page.evaluate(() => {
    window.__moppetStudio.applyMorphAndRigExpression('jaw_open');
    window.__moppetStudio.setCameraPreset('closeup_mouth');
    window.__moppetStudio.setLightingPreset('neutral_diffuse');
  });
  await settle(14);
  await snap('iso_mouth_jaw_open_lit');
  await page.evaluate(() => window.__moppetStudio.setMeshIdMode(true));
  await settle(8);
  await snap('iso_mouth_jaw_open_mesh_id');
  await page.evaluate(() => { window.__moppetStudio.setMeshIdMode(false); window.__moppetStudio.applyMorphAndRigExpression('blink'); window.__moppetStudio.setCameraPreset('closeup_eyes'); });
  await settle(14);
  await snap('iso_eye_blink_closeup');
  await page.evaluate(() => {
    window.__moppetStudio.applyMorphAndRigExpression('neutral');
    window.__moppetStudio.setMorphWeights({ eyeBlinkLeft: 0.5, eyeBlinkRight: 0.5 });
  });
  await settle(10);
  await snap('iso_eye_partial_blink_closeup');
  await page.evaluate(() => window.__moppetStudio.applyMorphAndRigExpression('squint'));
  await settle(10);
  await snap('iso_eye_squint_closeup');

  // Gaze limits (±25° H, ±15° V) in eye macro
  await page.evaluate(() => window.__moppetStudio.applyMorphAndRigExpression('neutral'));
  for (const [tag, gh, gv] of [
    ['gaze_left_25', -25, 0],
    ['gaze_right_25', 25, 0],
    ['gaze_up_15', 0, 15],
    ['gaze_down_15', 0, -15],
  ]) {
    await page.evaluate(([h, v]) => window.__moppetStudio.setGaze(h, v), [gh, gv]);
    await settle(10);
    await snap(`iso_eye_${tag}`);
  }
  await page.evaluate(() => window.__moppetStudio.setGaze(0, 0));

  // 4. Multi-angle turnaround, 5 roadmap lighting conditions, & R07 expressions
  for (const cam of ['45_left', '45_right', 'profile_left', 'profile_right', 'back']) {
    await page.evaluate((c) => window.__moppetStudio.setCameraPreset(c), cam);
    await settle(10);
    await snap(`angle_${cam}`);
  }
  await page.evaluate(() => window.__moppetStudio.setCameraPreset('front'));
  for (const l of ['hard_side', 'backlight', 'daylight', 'low_light']) {
    await page.evaluate((name) => window.__moppetStudio.setLightingPreset(name), l);
    await settle(12);
    await snap(`light_${l}`);
  }
  await page.evaluate(() => window.__moppetStudio.setLightingPreset('neutral_diffuse'));
  for (const expr of ['smile', 'frown', 'brow_raise', 'asymmetric', 'jaw_open']) {
    await page.evaluate((e) => window.__moppetStudio.applyMorphAndRigExpression(e), expr);
    await settle(12);
    await snap(`expr_${expr}`);
  }
  await page.evaluate(() => { window.__moppetStudio.applyMorphAndRigExpression('neutral'); window.__moppetStudio.setNeckYaw(25); });
  await settle(10);
  await snap('expr_neck_turn');
  await page.evaluate(() => window.__moppetStudio.setNeckYaw(0));

  // 5. 360-deg light rotation under fixed front camera (R02 baked lighting audit!)
  await page.evaluate(() => { window.__moppetStudio.applyMorphAndRigExpression('neutral'); window.__moppetStudio.setCameraPreset('front'); });
  for (const deg of [0, 45, 90, 135, 180, 225, 270, 315]) {
    await page.evaluate((d) => window.__moppetStudio.setOrbitLightDeg(d), deg);
    await settle(10);
    await snap(`light360_${String(deg).padStart(3, '0')}`);
  }

  const metrics = await page.evaluate(() => window.__moppetStudio.getMetrics());
  const out = {
    asset,
    viewport: { width, height },
    pageErrors,
    consoleErrors,
    materialAudit,
    meshLegend,
    rigCheck: metrics.rigCheck,
    stats: metrics.stats,
  };
  writeFileSync(resolve(outDir, 'webgpu_r00_report.json'), JSON.stringify(out, null, 2));
  console.log(JSON.stringify({ ok: pageErrors.length === 0, outDir, maxSamplers: materialAudit.maxSamplersUsed, materials: materialAudit.materials.length }, null, 2));
} finally {
  await browser.close();
}

#!/usr/bin/env node
/**
 * Headless Chrome WebGPU verification & benchmarking runner for moppet AAA 2027 Studio
 * (Directed Workbench + directed-lighting + Three.js r187 WebGPU).
 *
 * Usage:
 *   node tools/webgpu_studio_check.mjs --url <studio-url> --out <dir> [--asset <abs-glb-path>] [--suite basic|full] [--benchmark]
 */
import { createRequire } from 'node:module';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
const dlRoot = resolve(__dir, '..', '..', '..', 'directed-kit', 'directed-lighting');
const args = process.argv.slice(2);
const flag = (k, def = null) => {
  const i = args.indexOf(k);
  return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
};
const hasFlag = (k) => args.includes(k);

const urlBase = flag('--url', 'http://127.0.0.1:8793/p/nfgames.moppet/web/studio.html?dl-debug=1');
const outDir = resolve(flag('--out', 'quality/aaa2027/renders/webgpu_check'));
const asset = flag('--asset', null);
const suite = flag('--suite', 'basic');
const doBench = hasFlag('--benchmark');
const width = Number(flag('--width', 1280));
const height = Number(flag('--height', 720));
const count = flag('--count', null);
const reloadStress = Number(flag('--reload-stress', 0));
const lodDir = flag('--lod-dir', null);
const uncapped = hasFlag('--uncapped');
const doAnimate = hasFlag('--animate');
const benchFrames = Number(flag('--bench-frames', 240));
const fullscreenStage = hasFlag('--fullscreen') || doBench;

const pwPath = resolve(dlRoot, 'node_modules', 'playwright-core', 'index.mjs');
const { chromium } = await import(pathToFileURL(pwPath).href);

const LIGHTING_ERR_RE = /\b(webgpu|wgpu|wgsl|validation error|shader module|renderpipeline|maxsamplerspershaderstage|device lost|webgpurenderer|nodematerial|tsl|directed-lighting)\b/i;

mkdirSync(outDir, { recursive: true });
const chromeArgs = ['--enable-unsafe-webgpu', '--use-angle=d3d11', '--enable-features=Vulkan'];
if (uncapped) chromeArgs.push('--disable-gpu-vsync', '--disable-frame-rate-limit');
const browser = await chromium.launch({
  headless: true,
  channel: 'chrome',
  args: chromeArgs,
});

const pageErrors = [];
const lightingErrors = [];
const otherConsoleErrors = [];

try {
  const page = await browser.newPage({ viewport: { width, height } });
  const failedRequests = [];
  const allConsole = [];
  page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
  page.on('requestfailed', (req) => failedRequests.push(`${req.url()} :: ${req.failure()?.errorText}`));
  page.on('response', (res) => { if (res.status() >= 400) failedRequests.push(`${res.status()} ${res.url()}`); });
  page.on('console', (m) => {
    const txt = m.text().replace(/\s+/g, ' ').slice(0, 400);
    allConsole.push(`[${m.type()}] ${txt}`);
    if (m.type() !== 'error') return;
    if (/favicon\.ico/i.test(txt)) return;
    if (LIGHTING_ERR_RE.test(txt)) lightingErrors.push(txt);
    else otherConsoleErrors.push(txt);
  });

  let targetUrl = asset ? `${urlBase}${urlBase.includes('?') ? '&' : '?'}asset=${encodeURIComponent(asset)}` : urlBase;
  if (count !== null) targetUrl += `${targetUrl.includes('?') ? '&' : '?'}count=${encodeURIComponent(count)}`;
  await page.goto(targetUrl, { waitUntil: 'load', timeout: 30000 });
  try {
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__moppetStudio.getMetrics().frameCount >= 45), { timeout: 30000 });
  } catch (err) {
    const banner = await page.locator('#statusBanner').textContent().catch(() => '');
    console.error(JSON.stringify({ waitError: err.message, banner, pageErrors, lightingErrors, otherConsoleErrors, failedRequests, allConsole: allConsole.slice(-30) }, null, 2));
    throw err;
  }

  if (fullscreenStage) {
    await page.addStyleTag({
      content: [
        'header, aside, #hud, #statusBanner { display: none !important; }',
        '#app { grid-template-columns: 1fr !important; grid-template-rows: 1fr !important; }',
        '#stage { width: 100vw !important; height: 100vh !important; }',
      ].join('\n'),
    });
    await page.evaluate(() => window.dispatchEvent(new Event('resize')));
    await page.waitForTimeout(150);
  }

  const settle = async (frames = 20) => {
    await page.evaluate(async (n) => {
      const start = window.__moppetStudio.getMetrics().frameCount;
      while (window.__moppetStudio.getMetrics().frameCount < start + n) {
        await new Promise((r) => requestAnimationFrame(r));
      }
    }, frames);
  };

  const captures = {};
  const snap = async (key) => {
    const fp = resolve(outDir, `${key}.png`);
    const canvas = page.locator('#stage canvas');
    await canvas.screenshot({ path: fp });
    captures[key] = fp;
  };

  // Capture 5 lighting presets
  const lights = suite === 'full'
    ? ['neutral_diffuse', 'hard_side', 'backlight', 'daylight', 'low_light']
    : ['neutral_diffuse', 'hard_side', 'backlight'];
  for (const l of lights) {
    await page.evaluate((name) => window.__moppetStudio.setLightingPreset(name), l);
    await settle(18);
    await snap(`webgpu_light_${l}`);
  }

  // Restore neutral & capture diagnostic passes + angles + expressions
  await page.evaluate(() => window.__moppetStudio.setLightingPreset('neutral_diffuse'));
  if (suite === 'full') {
    for (const cam of ['45_left', 'profile_left', 'back', 'closeup_eyes', 'closeup_mouth']) {
      await page.evaluate((c) => window.__moppetStudio.setCameraPreset(c), cam);
      await settle(12);
      await snap(`webgpu_angle_${cam}`);
    }
    await page.evaluate(() => window.__moppetStudio.setCameraPreset('front'));
    for (const dbg of ['clay', 'normals', 'albedo', 'pbr-validator']) {
      await page.evaluate((d) => window.__moppetStudio.setDebugMode(d), dbg);
      await settle(12);
      await snap(`webgpu_debug_${dbg}`);
    }
    await page.evaluate(() => window.__moppetStudio.setDebugMode('lit'));
    for (const expr of ['blink', 'smile', 'frown', 'brow_raise', 'jaw_open']) {
      await page.evaluate((e) => window.__moppetStudio.applyMorphAndRigExpression(e), expr);
      await settle(12);
      await snap(`webgpu_expr_${expr}`);
    }
    await page.evaluate(() => window.__moppetStudio.applyMorphAndRigExpression('neutral'));
  }

  if (doBench) {
    await page.evaluate((anim) => {
      if ((window.__moppetStudio.getMetrics().stats?.characterCount ?? 1) < 3) {
        window.__moppetStudio.setCameraPreset('front');
      }
      window.__moppetStudio.setLightingPreset('neutral_diffuse');
      window.__moppetStudio.setDebugMode('lit');
      if (anim) {
        window.__moppetStudio.applyMorphAndRigExpression('speech');
        document.getElementById('orbitLightBtn')?.click();
      }
    }, doAnimate);
    await settle(40);
    await page.evaluate(() => window.__moppetStudio.resetMetrics?.());
    await settle(benchFrames);
    if (doAnimate) {
      await snap('webgpu_animated_gameplay');
      await page.evaluate(() => {
        window.__moppetStudio.applyMorphAndRigExpression('neutral');
        document.getElementById('orbitLightBtn')?.click();
      });
    }
  }

  let lodSweep = null;
  if (lodDir) {
    lodSweep = [];
    const specs = [
      ['lod0', 0.68],
      ['lod1', 1.15],
      ['lod2', 1.85],
      ['lod3', 2.85],
      ['lod4', 4.10],
    ];
    for (const [k, dist] of specs) {
      const p = resolve(lodDir, `hero_${k}.glb`);
      await page.evaluate(async ([pathStr, d]) => {
        await window.__moppetStudio.loadAsset(pathStr, 1);
        window.__moppetStudio.setCameraDistance(d);
      }, [p, dist]);
      await settle(25);
      await snap(`webgpu_lod_${k}`);
      const m = await page.evaluate(() => window.__moppetStudio.getMetrics());
      lodSweep.push({ lod: k, distanceM: dist, tris: m.stats?.tris, p50Ms: m.p50Ms, p95Ms: m.p95Ms, drawCalls: m.drawCalls, glb: p });
    }
  }

  let stressResult = null;
  if (reloadStress > 0) {
    stressResult = await page.evaluate(async (n) => window.__moppetStudio.runReloadStressTest(n), reloadStress);
    await settle(20);
  }

  const metrics = await page.evaluate(() => window.__moppetStudio.getMetrics());
  const hwInfo = await page.evaluate(async () => {
    const cv = document.querySelector('#stage canvas');
    let adapterInfo = null;
    try {
      const ad = await navigator.gpu?.requestAdapter();
      const info = ad?.info || (ad?.requestAdapterInfo ? await ad.requestAdapterInfo() : null);
      if (info) adapterInfo = { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description };
    } catch {}
    return {
      canvasBackingPixels: cv ? { width: cv.width, height: cv.height, cssWidth: cv.clientWidth, cssHeight: cv.clientHeight, dpr: window.devicePixelRatio } : null,
      adapterInfo,
      userAgent: navigator.userAgent,
    };
  });
  const report = {
    url: targetUrl,
    viewport: { width, height },
    fullscreenStage,
    animatedBenchmark: doAnimate,
    benchFrames: doBench ? benchFrames : 0,
    hardware: hwInfo,
    suite,
    passed: pageErrors.length === 0 && lightingErrors.length === 0 && (metrics.stats?.maxSamplers ?? 0) <= 16 && (stressResult ? Boolean(stressResult.ok) : true),
    pageErrors,
    lightingErrors,
    otherConsoleErrors,
    metrics,
    lodSweep,
    stressResult,
    captures,
  };
  writeFileSync(resolve(outDir, 'webgpu_report.json'), JSON.stringify(report, null, 2) + '\n', 'utf-8');
  console.log(JSON.stringify(report, null, 2));
  process.exit(report.passed ? 0 : 1);
} finally {
  await browser.close();
}

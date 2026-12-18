#!/usr/bin/env node
/**
 * R08 — Shipping WebGPU Real-Time Performance & LOD/Leak Benchmark Suite (2560x1440, full-viewport, uncapped).
 * Runs sequentially on a single GPU to eliminate contention:
 *   1. 0x Empty Studio Baseline
 *   2. 1x Hero LOD0 Close-Up
 *   3. 3x Representative Scene (static)
 *   4. 3x Animated Representative Gameplay (live speech morphs + dynamic wrinkles + orbiting light)
 *   5. LOD0..LOD4 Camera-Distance Sweep + 10-Cycle Reload Leak Stress Test
 */
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dir, '..');
const cliArgs = process.argv.slice(2);
const cliFlag = (k, def) => { const i = cliArgs.indexOf(k); return i >= 0 && i + 1 < cliArgs.length ? cliArgs[i + 1] : def; };
const checkScript = resolve(__dir, 'webgpu_studio_check.mjs');
const assetDir = resolve(cliFlag('--asset-dir', resolve(repoRoot, 'quality', 'aaa2027', 'golden-assets', 'rex_thorbo_r2027', 'runtime')));
const heroGlb = resolve(assetDir, 'hero_lod0.glb');
const outRoot = resolve(cliFlag('--out-root', resolve(repoRoot, 'quality', 'aaa2027', 'renders', 'R08_benchmarks')));
const metricsOut = resolve(cliFlag('--metrics-out', resolve(repoRoot, 'quality', 'aaa2027', 'metrics', 'r08_shipping_benchmark.json')));

mkdirSync(outRoot, { recursive: true });
mkdirSync(dirname(metricsOut), { recursive: true });

function runCase(name, extraArgs) {
  const dir = resolve(outRoot, name);
  mkdirSync(dir, { recursive: true });
  const t0 = Date.now();
  const args = [
    checkScript,
    '--asset', heroGlb,
    '--out', dir,
    '--width', '2560',
    '--height', '1440',
    '--suite', 'basic',
    '--uncapped',
    ...extraArgs,
  ];
  console.log(`\n=== Running R08 case: ${name} ===`);
  execFileSync(process.execPath, args, { stdio: 'inherit', timeout: 180000 });
  const rep = JSON.parse(readFileSync(resolve(dir, 'webgpu_report.json'), 'utf-8'));
  return { name, wallMs: Date.now() - t0, report: rep };
}

const rEmpty = runCase('0x_empty_1440p', ['--count', '0', '--benchmark', '--bench-frames', '240']);
const rHero1 = runCase('1x_hero_lod0_1440p', ['--count', '1', '--benchmark', '--bench-frames', '240']);
const rScene3 = runCase('3x_gameplay_1440p', ['--count', '3', '--benchmark', '--bench-frames', '240']);
const rAnim3 = runCase('3x_animated_gameplay_1440p', ['--count', '3', '--benchmark', '--animate', '--bench-frames', '240']);
const rLodLeak = runCase('lod0_4_and_10x_reload', ['--count', '1', '--lod-dir', assetDir, '--reload-stress', '10', '--fullscreen']);

const lodMan = JSON.parse(readFileSync(resolve(assetDir, 'lod_manifest.json'), 'utf-8'));
const m0 = rEmpty.report.metrics;
const m1 = rHero1.report.metrics;
const m3 = rScene3.report.metrics;
const m3a = rAnim3.report.metrics;

const incHeroP95 = Number((m1.p95Ms - m0.p95Ms).toFixed(3));
const incHeroP50 = Number((m1.p50Ms - m0.p50Ms).toFixed(3));
const incAnimPerCharP95 = Number(((m3a.p95Ms - m0.p95Ms) / 3.0).toFixed(3));

const budgetChecks = {
  whole_scene_1x_p95_le_16_67ms: m1.p95Ms <= 16.67,
  whole_scene_3x_p95_le_16_67ms: m3.p95Ms <= 16.67,
  whole_scene_3x_anim_p95_le_16_67ms: m3a.p95Ms <= 16.67,
  incremental_hero_1x_p95_le_2_0ms: incHeroP95 <= 2.0,
  incremental_anim_per_char_p95_le_2_0ms: incAnimPerCharP95 <= 2.0,
  hero_resident_gpu_mib_le_256: lodMan.lod0_resident_gpu_mib <= 256.0,
  max_samplers_le_12: (m1.stats?.maxSamplers ?? 99) <= 12,
  rig_check_ok: Boolean(m1.rigCheck?.ok && m3a.rigCheck?.ok),
  zero_errors_all_cases: [rEmpty, rHero1, rScene3, rAnim3, rLodLeak].every(
    (r) => r.report.passed && r.report.pageErrors.length === 0 && r.report.lightingErrors.length === 0
  ),
  reload_10x_no_leak: Boolean(rLodLeak.report.stressResult?.ok),
  lod_monotonic_decline: Boolean(lodMan.monotonic_triangle_decline),
};

const summary = {
  generated_at: new Date().toISOString(),
  profile: 'desktop-1440p60-uncapped-fullviewport',
  asset: heroGlb,
  hardware: rHero1.report.hardware,
  passed: Object.values(budgetChecks).every(Boolean),
  budget_checks: budgetChecks,
  cases: {
    '0x_empty': { p50Ms: m0.p50Ms, p95Ms: m0.p95Ms, p99Ms: m0.p99Ms, drawCalls: m0.drawCalls, tris: m0.stats?.tris },
    '1x_hero_lod0': { p50Ms: m1.p50Ms, p95Ms: m1.p95Ms, p99Ms: m1.p99Ms, drawCalls: m1.drawCalls, tris: m1.stats?.tris, maxSamplers: m1.stats?.maxSamplers },
    '3x_gameplay': { p50Ms: m3.p50Ms, p95Ms: m3.p95Ms, p99Ms: m3.p99Ms, drawCalls: m3.drawCalls, tris: m3.stats?.tris },
    '3x_animated_gameplay': { p50Ms: m3a.p50Ms, p95Ms: m3a.p95Ms, p99Ms: m3a.p99Ms, drawCalls: m3a.drawCalls, tris: m3a.stats?.tris },
  },
  incremental_cost_ms: {
    hero_1x_minus_empty_p50: incHeroP50,
    hero_1x_minus_empty_p95: incHeroP95,
    animated_gameplay_per_char_p95: incAnimPerCharP95,
  },
  resident_gpu_memory_mib: {
    lod0_bc7: lodMan.lod0_resident_gpu_mib,
    budget: 256.0,
    lods: lodMan.lods.map((l) => ({ name: l.name, tris: l.total_triangles, head_tris: l.head_neck_triangles, gpu_mib: l.estimated_resident_gpu_mib_bc7 })),
  },
  lod_sweep: rLodLeak.report.lodSweep,
  reload_stress_10x: rLodLeak.report.stressResult,
};

writeFileSync(metricsOut, JSON.stringify(summary, null, 2) + '\n', 'utf-8');
console.log('\n=== R08 BENCHMARK SUMMARY ===');
console.log(JSON.stringify(summary, null, 2));
if (!summary.passed) process.exit(1);

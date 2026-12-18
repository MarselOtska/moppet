#!/usr/bin/env node
/**
 * Plan V4 A11 Runtime Performance & Concurrency Benchmark at 2560x1440 (G12 / CB-16 / CB-17).
 *
 * Measures live Three.js r187 WebGPU + directed-lighting Studio at exact 2560x1440 (`pixelRatio = 1`,
 * uncapped RAF `--disable-gpu-vsync --disable-frame-rate-limit`) on unified `a11_preint_d00/hero_lod0..4.glb`:
 *   1. `0x_empty_scene` (backdrop + lighting + post rig baseline)
 *   2. `1x_hero_lod0_static` (neutral pose, canonical 0.85 m portrait, neutral_diffuse)
 *   3. `1x_hero_lod0_talking_orbit` (timed phoneme speech + bilateral wrinkles + gaze + orbiting key light)
 *   4. `3x_heroes_lod0_talking_gameplay` (3 concurrent talking heroes + wrinkles + orbiting key light)
 *   5. `bidirectional_lod_sweep_talking` (LOD0 -> LOD1 -> LOD2 -> LOD3 -> LOD4 -> LOD3 -> LOD2 -> LOD1 -> LOD0)
 *
 * Records hardware adapter identity, driver version, pre/post nvidia-smi desktop baseline, warmup/steady
 * frame counts, both RAF frame-to-frame interval (ms) and synchronous JS/render work (ms), WebGPU
 * `timestamp-query` support semantics, draw calls, triangles, samplers, and logical live WebGPU allocations.
 *
 * Output: `quality/aaa2027/v4/runtime/a11_preint/perf_1440p_metrics.json`
 */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  DEFAULT_STUDIO_URL,
  RUNTIME_OUT_ROOT,
  WORKTREE_WEB,
  exposeStudioInternals,
  hideStudioChrome,
  launchWebGpuBrowser,
  settleFrames,
  sha256File,
  writeJson,
} from './lib_evidence.mjs';

function parseArg(flag, fallback) {
  const idx = process.argv.indexOf(flag);
  return idx >= 0 && process.argv[idx + 1] ? resolve(process.argv[idx + 1]) : fallback;
}

const A11_OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'a11_preint');
const CAND_DIR = resolve(RUNTIME_OUT_ROOT, 'candidates', 'a11_preint_d00');
const LOD0_GLB = resolve(CAND_DIR, 'hero_lod0.glb');
const OUT_JSON = parseArg('--out', process.env.MOPPET_PERF_OUT_JSON ? resolve(process.env.MOPPET_PERF_OUT_JSON) : resolve(A11_OUT_DIR, 'perf_1440p_metrics.json'));
const THREE_HEROES_PNG = parseArg('--png-out', resolve(A11_OUT_DIR, 'three_heroes_1440p_visible.png'));

const WIDTH = 2560;
const HEIGHT = 1440;
const WARMUP_FRAMES = 60;
const MEASURE_FRAMES = 240;
const TIMESTAMP_PROBE_SAMPLES = 10;

function queryNvidiaSmi() {
  try {
    const out = execFileSync(
      'nvidia-smi',
      ['--query-gpu=name,driver_version,utilization.gpu,memory.used,memory.total', '--format=csv,noheader'],
      { encoding: 'utf-8' },
    ).trim();
    const parts = out.split(',').map((s) => s.trim());
    return {
      gpu_name: parts[0] || null,
      driver_version: parts[1] || null,
      utilization_gpu: parts[2] || null,
      memory_used: parts[3] || null,
      memory_total: parts[4] || null,
    };
  } catch (err) {
    return { error: String(err.message || err) };
  }
}

function summarizeMs(samples) {
  if (!samples.length) return { n: 0, mean: 0, p50: 0, p95: 0, p99: 0, min: 0, max: 0 };
  const s = [...samples].sort((a, b) => a - b);
  const q = (p) => s[Math.min(s.length - 1, Math.floor(s.length * p))];
  const mean = s.reduce((acc, v) => acc + v, 0) / s.length;
  return {
    n: s.length,
    mean: Number(mean.toFixed(3)),
    p50: Number(q(0.50).toFixed(3)),
    p95: Number(q(0.95).toFixed(3)),
    p99: Number(q(0.99).toFixed(3)),
    min: Number(s[0].toFixed(3)),
    max: Number(s[s.length - 1].toFixed(3)),
  };
}

async function measureWorkload(
  page,
  label,
  { warmup = WARMUP_FRAMES, measure = MEASURE_FRAMES, timestampSamples = TIMESTAMP_PROBE_SAMPLES } = {},
) {
  const res = await page.evaluate(
    async ({ warmupN, measureN, tsSamplesN }) => {
      const st = window.__v4State;
      const renderer = st.renderer;
      const dtTrack = window.__v4DrawTrack || null;
      const waitFrames = (n, collect) =>
        new Promise((resDone) => {
          const rafMs = [];
          const workMs = [];
          const frameIds = [];
          let droppedSamples = 0;
          const threeCallsList = [];
          const gpuPassesList = [];
          const gpuDrawsList = [];
          const gpuIndirectDrawsList = [];
          const gpuBundlesList = [];
          let last = performance.now();
          let rem = n;
          function tick() {
            const now = performance.now();
            const dt = now - last;
            last = now;
            if (collect) {
              if (Number.isFinite(dt) && dt > 0) {
                rafMs.push(dt);
              } else {
                droppedSamples++;
              }
              const rec = st.lastFrameRecord;
              if (rec && Number.isFinite(rec.workMs)) {
                workMs.push(rec.workMs);
                frameIds.push(rec.frameId);
              } else if (st.workTimes?.length) {
                workMs.push(st.workTimes[st.workTimes.length - 1]);
                frameIds.push(st.totalFramesPresented ?? frameIds.length + 1);
              }
              const threeCalls = typeof st._frameRenderPasses === 'number'
                ? st._frameRenderPasses
                : st._frameCalls;
              if (typeof threeCalls === 'number') threeCallsList.push(threeCalls);
              if (dtTrack) {
                gpuPassesList.push(dtTrack.lastFramePasses);
                gpuDrawsList.push(dtTrack.lastFrameDraws);
                gpuIndirectDrawsList.push(dtTrack.lastFrameIndirectDraws);
                gpuBundlesList.push(dtTrack.lastFrameBundles);
              }
            }
            if (--rem <= 0) {
              resDone({
                rafMs,
                workMs,
                frameIds,
                droppedSamples,
                threeCallsList,
                gpuPassesList,
                gpuDrawsList,
                gpuIndirectDrawsList,
                gpuBundlesList,
              });
            } else {
              requestAnimationFrame(tick);
            }
          }
          requestAnimationFrame(tick);
        });

      // Warmup
      await waitFrames(warmupN, false);
      // Steady-state collection (zero timestamp readback interference during uncapped RAF capture)
      const data = await waitFrames(measureN, true);

      // Amortized GPU queue submission-wait probe: 6 pre-drained bursts of 10 frames retired via onSubmittedWorkDone()
      // (distinct from per-frame GPU pass execution timestamps below).
      const gpuQueueWaitMs = [];
      const gpuDev = renderer?.backend?.device;
      if (gpuDev?.queue?.onSubmittedWorkDone) {
        await gpuDev.queue.onSubmittedWorkDone();
        for (let b = 0; b < 6; b++) {
          const kFrames = 10;
          const t0 = performance.now();
          await waitFrames(kFrames, false);
          await gpuDev.queue.onSubmittedWorkDone();
          const perFrameMs = (performance.now() - t0) / kFrames;
          if (Number.isFinite(perFrameMs) && perFrameMs > 0) gpuQueueWaitMs.push(perFrameMs);
        }
      }

      // Per-frame WebGPU GPUQuerySet render-pass timestamp probe (when timestamp-query is active on live GPUDevice)
      const tsActive = Boolean(gpuDev?.features?.has?.('timestamp-query') && dtTrack?.timestampQueryActive);
      const tsSupported = Boolean(dtTrack?.timestampQuerySupported || tsActive);
      const gpuPassSumMs = [];
      const gpuFirstToLastSpanMs = [];
      const tsPassCounts = [];
      if (tsActive && dtTrack && tsSamplesN > 0 && gpuDev?.queue?.onSubmittedWorkDone) {
        const cleanupEntries = (entries) => {
          for (const e of entries) {
            try { e.readBuf?.destroy?.(); } catch {}
            try { e.resolveBuf?.destroy?.(); } catch {}
            try { e.querySet?.destroy?.(); } catch {}
          }
        };
        const maxAttempts = tsSamplesN * 2;
        for (let attempt = 0; attempt < maxAttempts && gpuPassSumMs.length < tsSamplesN; attempt++) {
          if (dtTrack._tsPending.length) cleanupEntries(dtTrack._tsPending.splice(0));
          dtTrack.captureTimestamps = true;
          await new Promise((r) => requestAnimationFrame(r));
          if (!dtTrack._tsPending.length) {
            await new Promise((r) => requestAnimationFrame(r));
          }
          dtTrack.captureTimestamps = false;
          const entries = dtTrack._tsPending.splice(0);
          if (!entries.length) continue;
          try {
            await gpuDev.queue.onSubmittedWorkDone();
            await Promise.all(
              entries.map((entry) => entry.readBuf.mapAsync(GPUMapMode.READ).catch(() => null)),
            );
            const byFrame = new Map();
            for (const entry of entries) {
              const fk = entry.rafTs ?? 0;
              if (!byFrame.has(fk)) byFrame.set(fk, []);
              byFrame.get(fk).push(entry);
            }
            for (const frameEntries of byFrame.values()) {
              let passSumNs = 0n;
              let minStartNs = null;
              let maxEndNs = null;
              let framePassCount = 0;
              for (const entry of frameEntries) {
                try {
                  if (entry.readBuf.mapState === 'mapped') {
                    const raw = new BigUint64Array(entry.readBuf.getMappedRange().slice(0));
                    entry.readBuf.unmap();
                    for (let p = 0; p < entry.passCount; p++) {
                      const t0 = raw[p * 2];
                      const t1 = raw[p * 2 + 1];
                      if (t1 >= t0 && (t0 > 0n || t1 > 0n)) {
                        passSumNs += (t1 - t0);
                        if (minStartNs === null || t0 < minStartNs) minStartNs = t0;
                        if (maxEndNs === null || t1 > maxEndNs) maxEndNs = t1;
                        framePassCount++;
                      }
                    }
                  }
                } finally {
                  try { entry.readBuf?.destroy?.(); } catch {}
                  try { entry.resolveBuf?.destroy?.(); } catch {}
                  try { entry.querySet?.destroy?.(); } catch {}
                }
              }
              if (
                gpuPassSumMs.length < tsSamplesN
                && framePassCount > 0
                && minStartNs !== null
                && maxEndNs !== null
                && maxEndNs >= minStartNs
              ) {
                const sumMs = Number(passSumNs) / 1e6;
                const spanMs = Number(maxEndNs - minStartNs) / 1e6;
                if (Number.isFinite(sumMs) && sumMs >= 0) {
                  gpuPassSumMs.push(sumMs);
                  gpuFirstToLastSpanMs.push(spanMs);
                  tsPassCounts.push(framePassCount);
                }
              }
            }
          } catch {
            cleanupEntries(entries);
          }
        }
        dtTrack.captureTimestamps = false;
        if (dtTrack._tsPending.length) cleanupEntries(dtTrack._tsPending.splice(0));
      }

      // Snapshot tracked live GPUDevice allocations (exact bytes + MiB)
      let texBytes = 0;
      let morphBytes = 0;
      let bufBytes = 0;
      const tr = window.__v4PerfTrack;
      if (tr) {
        for (const t of tr.liveTex.values()) {
          texBytes += t.bytes;
          if (t.isMorph) morphBytes += t.bytes;
        }
        for (const b of tr.liveBuf.values()) bufBytes += b.bytes;
      }

      const avgOf = (arr) => (arr.length ? Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(1)) : 0);
      const avgThreeInfoCalls = avgOf(data.threeCallsList);
      const avgRenderPasses = data.gpuPassesList.length ? avgOf(data.gpuPassesList) : avgThreeInfoCalls;
      const avgGpuDrawCalls = data.gpuDrawsList.length ? avgOf(data.gpuDrawsList) : null;
      const avgIndirectDraws = data.gpuIndirectDrawsList.length ? avgOf(data.gpuIndirectDrawsList) : 0;
      const avgRenderBundles = data.gpuBundlesList.length ? avgOf(data.gpuBundlesList) : 0;
      const avgTsPasses = tsPassCounts.length ? avgOf(tsPassCounts) : 0;

      const matAudit = window.__moppetStudio.getMaterialAudit();
      const visibility = window.__moppetStudio.getCharacterVisibilityAudit
        ? window.__moppetStudio.getCharacterVisibilityAudit()
        : null;
      return {
        rafMs: data.rafMs,
        workMs: data.workMs,
        frameIds: data.frameIds,
        droppedSamples: data.droppedSamples,
        gpuQueueWaitMs,
        timestampQuerySupported: tsSupported,
        timestampQueryActive: tsActive,
        gpuPassSumMs,
        gpuFirstToLastSpanMs,
        avgTsPasses,
        avgThreeInfoCalls,
        avgRenderPasses,
        avgGpuDrawCalls,
        avgIndirectDraws,
        avgRenderBundles,
        visibility,
        canvasSize: [renderer.domElement.width, renderer.domElement.height],
        pixelRatio: renderer.getPixelRatio(),
        stats: st.stats,
        maxSamplersUsed: st.stats?.maxSamplers ?? Math.max(0, ...(matAudit.materials || []).map((m) => m.estimatedSamplers || 0)),
        fallbackMaterials: matAudit.materials.filter((m) => m.isFallback).length,
        rawLiveBytes: {
          textures_total: texBytes,
          morph_arrays: morphBytes,
          buffers_total: bufBytes,
          combined_total: texBytes + bufBytes,
        },
        liveGpuLogicalMiB: {
          textures_total: Number((texBytes / 2 ** 20).toFixed(3)),
          morph_arrays: Number((morphBytes / 2 ** 20).toFixed(3)),
          buffers_total: Number((bufBytes / 2 ** 20).toFixed(3)),
          combined_total: Number(((texBytes + bufBytes) / 2 ** 20).toFixed(3)),
        },
        rendererMemoryCounts: {
          geometries: renderer.info?.memory?.geometries ?? 0,
          textures: renderer.info?.memory?.textures ?? 0,
        },
      };
    },
    { warmupN: warmup, measureN: measure, tsSamplesN: timestampSamples },
  );

  const rafSummary = summarizeMs(res.rafMs);
  const workSummary = summarizeMs(res.workMs);
  const gpuQueueWaitSummary = summarizeMs(res.gpuQueueWaitMs || []);
  const gpuPassSumSummary = res.gpuPassSumMs?.length ? summarizeMs(res.gpuPassSumMs) : null;
  const gpuPassSpanSummary = res.gpuFirstToLastSpanMs?.length ? summarizeMs(res.gpuFirstToLastSpanMs) : null;
  return {
    workload: label,
    warmup_frames: warmup,
    measured_frames: measure,
    dropped_samples: res.droppedSamples ?? 0,
    frame_id_range: res.frameIds?.length ? [res.frameIds[0], res.frameIds[res.frameIds.length - 1]] : null,
    population_separation: {
      steady_raf_frames: res.rafMs.length,
      gpu_queue_wait_bursts: res.gpuQueueWaitMs?.length || 0,
      post_steady_timestamp_probe_frames: res.gpuPassSumMs?.length || 0,
      populations_strictly_disjoint: true,
    },
    canvas_resolution: res.canvasSize,
    pixel_ratio: res.pixelRatio,
    raf_frame_ms: rafSummary,
    cpu_render_work_ms: workSummary,
    gpu_queue_drained_frame_ms: gpuQueueWaitSummary,
    gpu_queue_submission_wait_ms: gpuQueueWaitSummary,
    timestamp_query_supported: Boolean(res.timestampQuerySupported),
    timestamp_query_active: Boolean(res.timestampQueryActive),
    gpu_pass_timestamp_sum_ms: gpuPassSumSummary,
    gpu_first_to_last_pass_span_ms: gpuPassSpanSummary,
    gpu_pass_timings: {
      timestamp_query_supported: Boolean(res.timestampQuerySupported),
      timestamp_query_active: Boolean(res.timestampQueryActive),
      samples: res.gpuPassSumMs?.length || 0,
      avg_timestamped_passes_per_frame: res.avgTsPasses || 0,
      pass_sum_ms: gpuPassSumSummary,
      first_to_last_pass_span_ms: gpuPassSpanSummary,
    },
    effective_fps_p50: rafSummary.p50 > 0 ? Number((1000 / rafSummary.p50).toFixed(1)) : 0,
    effective_fps_p95: rafSummary.p95 > 0 ? Number((1000 / rafSummary.p95).toFixed(1)) : 0,
    avg_render_passes_per_frame: res.avgRenderPasses,
    avg_three_info_calls_per_frame: res.avgThreeInfoCalls,
    avg_gpu_draw_calls_per_frame: res.avgGpuDrawCalls,
    avg_indirect_draws_per_frame: res.avgIndirectDraws,
    avg_render_bundles_per_frame: res.avgRenderBundles,
    avg_draw_calls_per_frame: res.avgGpuDrawCalls !== null ? res.avgGpuDrawCalls : res.avgThreeInfoCalls,
    visibility: res.visibility,
    triangles: res.stats.tris,
    meshes: res.stats.meshes,
    morphs: res.stats.morphs,
    bones: res.stats.bones,
    max_samplers_used: res.maxSamplersUsed,
    fallback_materials: res.fallbackMaterials,
    raw_live_bytes: res.rawLiveBytes,
    live_gpu_logical_mib: res.liveGpuLogicalMiB,
    renderer_memory_counts: res.rendererMemoryCounts,
  };
}

async function main() {
  if (!existsSync(LOD0_GLB)) throw new Error(`Missing unified LOD0 GLB: ${LOD0_GLB}`);
  mkdirSync(resolve(OUT_JSON, '..'), { recursive: true });
  mkdirSync(resolve(THREE_HEROES_PNG, '..'), { recursive: true });

  const preSmi = queryNvidiaSmi();
  console.log('[A11-Perf] Pre-run nvidia-smi:', JSON.stringify(preSmi));

  const browser = await launchWebGpuBrowser(['--disable-gpu-vsync', '--disable-frame-rate-limit']);
  const pageErrors = [];
  const consoleErrors = [];
  try {
    const context = await browser.newContext({
      viewport: { width: WIDTH, height: HEIGHT },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();
    page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
    page.on('console', (m) => {
      if (m.type() === 'error' && !/favicon/i.test(m.text())) consoleErrors.push(m.text().slice(0, 300));
    });

    await page.addInitScript(() => {
      const BPP = {
        rgba32float: 16, rgba16float: 8, rgba8unorm: 4, 'rgba8unorm-srgb': 4,
        bgra8unorm: 4, 'bgra8unorm-srgb': 4, r32float: 4, rg32float: 8,
        r16float: 2, rg16float: 4, r8unorm: 1, rg8unorm: 2,
        depth24plus: 4, depth32float: 4, 'depth32float-stencil8': 8, 'depth24plus-stencil8': 4,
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
      const calcBytes = (d) => {
        const bc = BC_BLOCK[d.format];
        const bpp = BPP[d.format] ?? 4;
        const w0 = d.size?.width ?? d.size?.[0] ?? 1;
        const h0 = d.size?.height ?? d.size?.[1] ?? 1;
        const layers = d.size?.depthOrArrayLayers ?? d.size?.[2] ?? 1;
        const mips = d.mipLevelCount ?? 1;
        const samples = d.sampleCount ?? 1;
        let t = 0;
        for (let m = 0; m < mips; m++) {
          const mw = Math.max(1, w0 >> m);
          const mh = Math.max(1, h0 >> m);
          if (bc) t += Math.ceil(mw / bc[1]) * Math.ceil(mh / bc[2]) * bc[0] * layers;
          else t += mw * mh * layers * bpp * samples;
        }
        return t;
      };
      const tr = { nextId: 1, liveTex: new Map(), liveBuf: new Map() };
      window.__v4PerfTrack = tr;
      const oCT = GPUDevice.prototype.createTexture;
      GPUDevice.prototype.createTexture = function (desc) {
        const r = oCT.call(this, desc);
        const id = tr.nextId++;
        r.__pId = id;
        tr.liveTex.set(id, {
          bytes: calcBytes(desc),
          isMorph: r.format === 'rgba32float' && r.depthOrArrayLayers > 1,
        });
        return r;
      };
      const oDT = GPUTexture.prototype.destroy;
      GPUTexture.prototype.destroy = function () {
        if (this.__pId !== undefined) tr.liveTex.delete(this.__pId);
        return oDT.call(this);
      };
      const oCB = GPUDevice.prototype.createBuffer;
      GPUDevice.prototype.createBuffer = function (desc) {
        const r = oCB.call(this, desc);
        const id = tr.nextId++;
        r.__pId = id;
        tr.liveBuf.set(id, { bytes: Number(desc.size || 0) });
        return r;
      };
      const oDB = GPUBuffer.prototype.destroy;
      GPUBuffer.prototype.destroy = function () {
        if (this.__pId !== undefined) tr.liveBuf.delete(this.__pId);
        return oDB.call(this);
      };

      // Per-RAF-frame WebGPU pass/draw/bundle counters + optional timestamp-query instrumentation
      const MAX_TS_PASSES = 64;
      const drawTrack = {
        _curPasses: 0,
        _curDraws: 0,
        _curIndirectDraws: 0,
        _curBundles: 0,
        _curSubmits: 0,
        _dirty: false,
        lastFramePasses: 0,
        lastFrameDraws: 0,
        lastFrameIndirectDraws: 0,
        lastFrameBundles: 0,
        lastFrameSubmits: 0,
        frameSeq: 0,
        adapterTimestampQuerySupported: false,
        timestampQuerySupported: false,
        timestampQueryActive: false,
        captureTimestamps: false,
        _tsPending: [],
      };
      window.__v4DrawTrack = drawTrack;

      // Latch & reset frame accumulators strictly once per RAF timestamp boundary so multi-submit frames never truncate
      let currentRafTs = -1;
      const origRaf = window.requestAnimationFrame.bind(window);
      window.requestAnimationFrame = function (cb) {
        return origRaf((ts) => {
          if (ts !== currentRafTs) {
            if (drawTrack._dirty) {
              drawTrack.lastFramePasses = drawTrack._curPasses;
              drawTrack.lastFrameDraws = drawTrack._curDraws;
              drawTrack.lastFrameIndirectDraws = drawTrack._curIndirectDraws;
              drawTrack.lastFrameBundles = drawTrack._curBundles;
              drawTrack.lastFrameSubmits = drawTrack._curSubmits;
              drawTrack.frameSeq++;
              drawTrack._curPasses = 0;
              drawTrack._curDraws = 0;
              drawTrack._curIndirectDraws = 0;
              drawTrack._curBundles = 0;
              drawTrack._curSubmits = 0;
              drawTrack._dirty = false;
            }
            currentRafTs = ts;
          }
          return cb(ts);
        });
      };

      // Safely request 'timestamp-query' on GPUDevice if adapter supports it, falling back cleanly if rejected
      if (typeof GPUAdapter !== 'undefined' && GPUAdapter.prototype?.requestDevice) {
        const origRequestDevice = GPUAdapter.prototype.requestDevice;
        GPUAdapter.prototype.requestDevice = async function (desc) {
          const adapterHasTs = Boolean(this?.features?.has?.('timestamp-query'));
          drawTrack.adapterTimestampQuerySupported = adapterHasTs;
          let dev;
          if (adapterHasTs) {
            const existing = desc?.requiredFeatures ? [...desc.requiredFeatures] : [];
            const nextDesc = existing.includes('timestamp-query')
              ? desc
              : { ...(desc || {}), requiredFeatures: [...existing, 'timestamp-query'] };
            try {
              dev = await origRequestDevice.call(this, nextDesc);
            } catch {
              dev = await origRequestDevice.call(this, desc);
            }
          } else {
            dev = await origRequestDevice.call(this, desc);
          }
          const active = Boolean(dev?.features?.has?.('timestamp-query'));
          drawTrack.timestampQuerySupported = adapterHasTs || active;
          drawTrack.timestampQueryActive = active;
          if (dev) dev.__v4TsActive = active;
          return dev;
        };
      }

      if (typeof GPUDevice !== 'undefined' && GPUDevice.prototype?.createCommandEncoder) {
        const origCreateEnc = GPUDevice.prototype.createCommandEncoder;
        GPUDevice.prototype.createCommandEncoder = function (desc) {
          const enc = origCreateEnc.call(this, desc);
          enc.__v4Device = this;
          enc.__v4TsActive = Boolean(this.__v4TsActive);
          enc.__v4TsPassCount = 0;
          enc.__v4TsQuerySet = null;
          return enc;
        };
      }

      if (typeof GPUCommandEncoder !== 'undefined' && GPUCommandEncoder.prototype?.beginRenderPass) {
        const origBeginRP = GPUCommandEncoder.prototype.beginRenderPass;
        GPUCommandEncoder.prototype.beginRenderPass = function (desc) {
          drawTrack._curPasses++;
          drawTrack._dirty = true;
          let nextDesc = desc;
          if (
            drawTrack.captureTimestamps
            && this.__v4TsActive
            && this.__v4Device
            && (!desc || !desc.timestampWrites)
            && this.__v4TsPassCount < MAX_TS_PASSES
          ) {
            try {
              if (!this.__v4TsQuerySet) {
                this.__v4TsQuerySet = this.__v4Device.createQuerySet({
                  type: 'timestamp',
                  count: MAX_TS_PASSES * 2,
                });
              }
              const idx = this.__v4TsPassCount++;
              nextDesc = {
                ...(desc || {}),
                timestampWrites: {
                  querySet: this.__v4TsQuerySet,
                  beginningOfPassWriteIndex: idx * 2,
                  endOfPassWriteIndex: idx * 2 + 1,
                },
              };
            } catch {
              nextDesc = desc;
            }
          }
          return origBeginRP.call(this, nextDesc);
        };
      }

      if (typeof GPUCommandEncoder !== 'undefined' && GPUCommandEncoder.prototype?.finish) {
        const origFinish = GPUCommandEncoder.prototype.finish;
        GPUCommandEncoder.prototype.finish = function (desc) {
          let tsEntry = null;
          if (this.__v4TsPassCount > 0 && this.__v4TsQuerySet && this.__v4Device) {
            try {
              const qCount = this.__v4TsPassCount * 2;
              const byteSize = qCount * 8;
              // Use unpatched oCB so internal probe buffers never pollute tracked logical GPU VRAM
              const resolveBuf = oCB.call(this.__v4Device, {
                size: byteSize,
                usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
              });
              const readBuf = oCB.call(this.__v4Device, {
                size: byteSize,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
              });
              this.resolveQuerySet(this.__v4TsQuerySet, 0, qCount, resolveBuf, 0);
              this.copyBufferToBuffer(resolveBuf, 0, readBuf, 0, byteSize);
              tsEntry = {
                querySet: this.__v4TsQuerySet,
                resolveBuf,
                readBuf,
                passCount: this.__v4TsPassCount,
              };
            } catch {
              try { this.__v4TsQuerySet?.destroy?.(); } catch {}
              tsEntry = null;
            }
            this.__v4TsQuerySet = null;
            this.__v4TsPassCount = 0;
          }
          const cmdBuf = origFinish.call(this, desc);
          if (cmdBuf && tsEntry) cmdBuf.__v4TsEntry = tsEntry;
          return cmdBuf;
        };
      }

      if (typeof GPURenderPassEncoder !== 'undefined' && GPURenderPassEncoder.prototype) {
        const rpp = GPURenderPassEncoder.prototype;
        if (rpp.draw) {
          const origDraw = rpp.draw;
          rpp.draw = function (...args) {
            drawTrack._curDraws++;
            drawTrack._dirty = true;
            return origDraw.apply(this, args);
          };
        }
        if (rpp.drawIndexed) {
          const origDrawIndexed = rpp.drawIndexed;
          rpp.drawIndexed = function (...args) {
            drawTrack._curDraws++;
            drawTrack._dirty = true;
            return origDrawIndexed.apply(this, args);
          };
        }
        if (rpp.drawIndirect) {
          const origDrawIndirect = rpp.drawIndirect;
          rpp.drawIndirect = function (...args) {
            drawTrack._curDraws++;
            drawTrack._curIndirectDraws++;
            drawTrack._dirty = true;
            return origDrawIndirect.apply(this, args);
          };
        }
        if (rpp.drawIndexedIndirect) {
          const origDrawIndexedIndirect = rpp.drawIndexedIndirect;
          rpp.drawIndexedIndirect = function (...args) {
            drawTrack._curDraws++;
            drawTrack._curIndirectDraws++;
            drawTrack._dirty = true;
            return origDrawIndexedIndirect.apply(this, args);
          };
        }
        if (rpp.executeBundles) {
          const origExecBundles = rpp.executeBundles;
          rpp.executeBundles = function (bundles) {
            const n = Array.isArray(bundles) ? bundles.length : (bundles ? Array.from(bundles).length : 0);
            drawTrack._curBundles += n;
            drawTrack._dirty = true;
            return origExecBundles.call(this, bundles);
          };
        }
      }

      if (typeof GPUQueue !== 'undefined' && GPUQueue.prototype?.submit) {
        const origSubmit = GPUQueue.prototype.submit;
        GPUQueue.prototype.submit = function (commandBuffers) {
          drawTrack._curSubmits++;
          drawTrack._dirty = true;
          drawTrack.lastFramePasses = drawTrack._curPasses;
          drawTrack.lastFrameDraws = drawTrack._curDraws;
          drawTrack.lastFrameIndirectDraws = drawTrack._curIndirectDraws;
          drawTrack.lastFrameBundles = drawTrack._curBundles;
          drawTrack.lastFrameSubmits = drawTrack._curSubmits;
          const res = origSubmit.call(this, commandBuffers);
          if (commandBuffers) {
            for (const cb of commandBuffers) {
              if (cb?.__v4TsEntry) {
                cb.__v4TsEntry.rafTs = currentRafTs;
                drawTrack._tsPending.push(cb.__v4TsEntry);
                cb.__v4TsEntry = null;
              }
            }
          }
          return res;
        };
      }
    });

    await exposeStudioInternals(page, { overrideWebDir: WORKTREE_WEB });
    await page.goto(`${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(LOD0_GLB)}&count=0`, {
      waitUntil: 'domcontentloaded',
      timeout: 60000,
    });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__v4State?.renderer), undefined, { timeout: 120000 });
    await hideStudioChrome(page);
    await page.evaluate(({ w, h }) => {
      const r = window.__v4State.renderer;
      r.setPixelRatio(1);
      r.setSize(w, h, false);
      window.__v4State.camera.aspect = w / h;
      window.__v4State.camera.updateProjectionMatrix();
      window.__moppetStudio.setLightingPreset('neutral_diffuse');
      window.__moppetStudio.setCameraPreset('front');
    }, { w: WIDTH, h: HEIGHT });
    await settleFrames(page, 15);

    // Query real WebGPU hardware adapter info & timestamp-query capability
    const adapterInfo = await page.evaluate(async () => {
      const adapter = navigator.gpu ? await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }) : null;
      const info = adapter?.info ? {
        vendor: adapter.info.vendor || '',
        architecture: adapter.info.architecture || '',
        device: adapter.info.device || '',
        description: adapter.info.description || '',
      } : null;
      return {
        webgpu_available: Boolean(adapter),
        is_fallback_adapter: Boolean(adapter?.isFallbackAdapter),
        timestamp_query_supported: Boolean(adapter?.features?.has('timestamp-query')),
        timestamp_query_active: Boolean(
          window.__v4State?.renderer?.backend?.device?.features?.has?.('timestamp-query')
          && window.__v4DrawTrack?.timestampQueryActive,
        ),
        adapter_info: info,
        backend_type: window.__v4State.renderer?.backend?.isWebGPUBackend ? 'WebGPUBackend' : 'Other',
      };
    });
    if (!adapterInfo.webgpu_available || adapterInfo.is_fallback_adapter) {
      throw new Error(`Hardware WebGPU adapter unavailable or software fallback: ${JSON.stringify(adapterInfo)}`);
    }

    // Workload 1: 0x empty baseline
    console.log('[A11-Perf] 1/5 Measuring 0x_empty_scene at 2560x1440...');
    const w0 = await measureWorkload(page, '0x_empty_scene');

    // Workload 2: 1x static hero LOD0
    console.log('[A11-Perf] 2/5 Measuring 1x_hero_lod0_static at 2560x1440...');
    const w1LoadReadiness = await page.evaluate(async (glb) => {
      const readiness = await window.__moppetStudio.loadAsset(glb, 1);
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setLightingPreset('neutral_diffuse');
      window.__moppetStudio.setCameraPreset('front');
      window.__v4State.orbitLight = false;
      return readiness;
    }, LOD0_GLB);
    await settleFrames(page, 10);
    const w1Static = await measureWorkload(page, '1x_hero_lod0_static');

    // Workload 3: 1x talking + bilateral wrinkles + gaze + orbiting key light
    console.log('[A11-Perf] 3/5 Measuring 1x_hero_lod0_talking_orbit at 2560x1440...');
    await page.evaluate(() => {
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setGaze(12, -4);
      window.__moppetStudio.applyMorphAndRigExpression('speech');
      window.__v4State.orbitLight = true;
    });
    await settleFrames(page, 10);
    const w1Talk = await measureWorkload(page, '1x_hero_lod0_talking_orbit');

    // Workload 4: 3x concurrent talking heroes + wrinkles + orbiting key light
    console.log('[A11-Perf] 4/5 Measuring 3x_heroes_lod0_talking_gameplay at 2560x1440...');
    const w3LoadReadiness = await page.evaluate(async (glb) => {
      const readiness = await window.__moppetStudio.loadAsset(glb, 3);
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.setGaze(8, -2);
      window.__moppetStudio.applyMorphAndRigExpression('speech');
      window.__v4State.orbitLight = true;
      return readiness;
    }, LOD0_GLB);
    await settleFrames(page, 12);
    await page.screenshot({ path: THREE_HEROES_PNG });
    const w3Talk = await measureWorkload(page, '3x_heroes_lod0_talking_gameplay');

    // Workload 5: Zero-hitch pre-warmed resident bidirectional LOD0..4..0 talking sweep + hysteresis check
    console.log('[A11-Perf] 5/5 Measuring pre-warmed resident bidirectional_lod_sweep_talking at 2560x1440...');
    const preloadInfo = await page.evaluate(async (lod0Path) => {
      const info = await window.__moppetStudio.preloadLodChain(lod0Path);
      window.__moppetStudio.resetNeutralPose();
      window.__moppetStudio.applyMorphAndRigExpression('speech');
      window.__moppetStudio.setCameraPreset('front');
      window.__v4State.orbitLight = true;
      return info;
    }, LOD0_GLB);
    await settleFrames(page, 20);

    const sweepSteps = [
      ['lod0', 0.85], ['lod1', 1.15], ['lod2', 1.75], ['lod3', 2.55], ['lod4', 3.60],
      ['lod3', 2.55], ['lod2', 1.75], ['lod1', 1.15], ['lod0', 0.85],
    ];
    const sweepRows = [];
    for (const [lod, dist] of sweepSteps) {
      const switchMs = await page.evaluate(async ([targetLod, d]) => {
        const t0 = performance.now();
        await window.__moppetStudio.selectLodLevel(targetLod);
        window.__moppetStudio.setCameraDistance(d);
        return Number((performance.now() - t0).toFixed(3));
      }, [lod, dist]);
      const m = await measureWorkload(page, `sweep_${lod}_d${dist}`, {
        warmup: 15,
        measure: 90,
        timestampSamples: 0,
      });
      sweepRows.push({
        lod,
        dist_m: dist,
        resident_switch_ms: switchMs,
        raf_p95_ms: m.raf_frame_ms.p95,
        work_p95_ms: m.cpu_render_work_ms.p95,
        triangles: m.triangles,
        morphs: m.morphs,
        render_passes: m.avg_render_passes_per_frame,
        gpu_draw_calls: m.avg_gpu_draw_calls_per_frame,
        draw_calls: m.avg_draw_calls_per_frame,
      });
    }

    // Verify automatic distance-driven screen-height hysteresis (0.04 margin)
    const autoLodTrace = await page.evaluate(async () => {
      window.__moppetStudio.setAutoLodEnabled(true, 0.04);
      const wait2 = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const distances = [0.65, 2.80, 6.20, 16.0, 38.0, 6.20, 0.65];
      const trace = [];
      for (const d of distances) {
        window.__moppetStudio.setCameraDistance(d);
        await wait2();
        const tel = window.__moppetStudio.getAutoLodTelemetry();
        trace.push({ dist_m: d, active_lod: tel.activeLod, screen_height_frac: tel.screenHeightFrac });
      }
      window.__moppetStudio.setAutoLodEnabled(false);
      return trace;
    });

    const postSmi = queryNvidiaSmi();
    const incrStaticRafP95 = Number(Math.max(0, w1Static.raf_frame_ms.p95 - w0.raf_frame_ms.p95).toFixed(3));
    const incrTalkRafP95 = Number(Math.max(0, w1Talk.raf_frame_ms.p95 - w0.raf_frame_ms.p95).toFixed(3));
    const incrTalkWorkP95 = Number(Math.max(0, w1Talk.cpu_render_work_ms.p95 - w0.cpu_render_work_ms.p95).toFixed(3));
    const incrHeroLiveBytes = Math.max(0, w1Static.raw_live_bytes.combined_total - w0.raw_live_bytes.combined_total);
    const incrHeroLiveMiB = Number((incrHeroLiveBytes / 2 ** 20).toFixed(3));
    const incrHeroLiveMiBFromRounded = Number(
      Math.max(0, w1Static.live_gpu_logical_mib.combined_total - w0.live_gpu_logical_mib.combined_total).toFixed(3),
    );
    const maxSweepRafP95 = Math.max(...sweepRows.map((r) => r.raf_p95_ms));
    const maxResidentSwitchMs = Math.max(...sweepRows.map((r) => r.resident_switch_ms));
    const autoLodVisited = [...new Set(autoLodTrace.map((t) => t.active_lod))];
    const autoLodHysteresisVerified =
      autoLodTrace.length === 7
      && autoLodTrace[0].active_lod === 'lod0'
      && autoLodTrace[autoLodTrace.length - 1].active_lod === 'lod0'
      && autoLodVisited.includes('lod4')
      && autoLodVisited.length >= 4;

    const budgetVerdict = {
      resolution_exact_2560x1440: w1Talk.canvas_resolution[0] === 2560 && w1Talk.canvas_resolution[1] === 1440,
      hardware_webgpu_verified: adapterInfo.webgpu_available && !adapterInfo.is_fallback_adapter,
      whole_scene_1x_talking_p95_le_16_67ms: w1Talk.raf_frame_ms.p95 <= 16.67,
      whole_scene_3x_talking_p95_le_16_67ms: w3Talk.raf_frame_ms.p95 <= 16.67,
      all_three_heroes_visible: Boolean(w3Talk.visibility?.allHeadsVisible),
      bidirectional_lod_sweep_p95_le_16_67ms: maxSweepRafP95 <= 16.67,
      max_resident_lod_switch_ms: maxResidentSwitchMs,
      auto_lod_hysteresis_verified: autoLodHysteresisVerified,
      incremental_hero_1x_static_raf_p95_ms: incrStaticRafP95,
      incremental_hero_1x_talking_raf_p95_ms: incrTalkRafP95,
      incremental_hero_1x_talking_work_p95_ms: incrTalkWorkP95,
      incremental_hero_p95_le_2_0ms: incrTalkRafP95 <= 2.0,
      hero_morph_array_mib: w1Static.live_gpu_logical_mib.morph_arrays,
      hero_morph_array_le_256_mib: w1Static.live_gpu_logical_mib.morph_arrays <= 256.0,
      incremental_hero_logical_bytes: incrHeroLiveBytes,
      incremental_hero_logical_total_mib: incrHeroLiveMiB,
      incremental_hero_logical_total_mib_from_rounded_totals: incrHeroLiveMiBFromRounded,
      incremental_hero_logical_total_le_256_mib: incrHeroLiveMiB <= 256.0,
      max_samplers_le_16: Math.max(w1Static.max_samplers_used, w3Talk.max_samplers_used) <= 16,
      zero_fallback_materials: w1Static.fallback_materials === 0 && w3Talk.fallback_materials === 0,
      zero_page_errors: pageErrors.length === 0,
    };

    const report = {
      schema_version: 'moppet.v4.a11_perf_1440p/1',
      candidate_id: 'a11_preint_d00',
      lod0_glb: LOD0_GLB,
      lod0_sha256: sha256File(LOD0_GLB),
      three_heroes_visibility_png: THREE_HEROES_PNG,
      viewport: { width: WIDTH, height: HEIGHT, pixel_ratio: 1 },
      timing_semantics: {
        raf_frame_ms: 'Uncapped Chromium requestAnimationFrame wall-clock interval (--disable-gpu-vsync --disable-frame-rate-limit); includes GPU swapchain pacing and CPU work.',
        cpu_render_work_ms: 'Synchronous JS controls.update() + rig.update() + rig.render() command-encoding duration via performance.now().',
        gpu_queue_submission_wait_ms: 'Amortized GPU queue-wait / retirement time across 6 pre-drained bursts of 10 frames via GPUQueue.onSubmittedWorkDone() fences (distinct from per-frame GPU pass execution timestamps).',
        gpu_queue_drained_frame_ms: 'Backward-compatible alias for gpu_queue_submission_wait_ms.',
        gpu_pass_timestamp_sum_ms: 'Per-frame sum of WebGPU render-pass GPU execution durations from GPUQuerySet timestampWrites (beginningOfPassWriteIndex -> endOfPassWriteIndex) when timestamp-query is active on GPUDevice; null if unavailable.',
        gpu_first_to_last_pass_span_ms: 'Per-frame GPU timeline span from earliest render-pass begin timestamp to latest render-pass end timestamp when timestamp-query is active on GPUDevice; null if unavailable.',
        draw_call_semantics: 'avg_render_passes_per_frame counts WebGPU GPUCommandEncoder.beginRenderPass calls per RAF frame (avg_three_info_calls_per_frame reports Three.js renderer.info.render.calls delta); avg_gpu_draw_calls_per_frame counts GPURenderPassEncoder.{draw, drawIndexed, drawIndirect, drawIndexedIndirect} calls per RAF frame, with avg_indirect_draws_per_frame and avg_render_bundles_per_frame broken out separately.',
        memory_accounting_semantics: 'live_gpu_logical_mib tracks exact logical WebGPU createTexture/createBuffer byte allocations minus destroy(); incremental_hero_logical_total_mib is computed from exact unrounded raw_live_bytes delta before rounding. Internal timestamp probe buffers bypass allocation tracking. Device-resident OS/driver VRAM overhead (D3D12/Vulkan heaps, swapchains, shader pipelines) is reported separately via nvidia-smi and is not exposed per-resource by WebGPU.',
        gpu_timestamp_query_limitation: adapterInfo.timestamp_query_active
          ? 'WebGPU timestamp-query is active on GPUDevice and per-pass render-pass timestamps (pass sum + first-to-last pass span) are captured separately after the uncapped RAF measurement window so readback never perturbs steady-state RAF pacing.'
          : 'WebGPU timestamp-query was not active on GPUDevice; gpu_pass_timestamp_sum_ms and gpu_first_to_last_pass_span_ms are null, and GPU completion is bounded by uncapped RAF interval and gpu_queue_submission_wait_ms fences.',
      },
      hardware: {
        pre_run_nvidia_smi: preSmi,
        post_run_nvidia_smi: postSmi,
        webgpu_adapter: adapterInfo,
      },
      workloads: {
        empty_0x: w0,
        hero_1x_static: w1Static,
        hero_1x_talking_orbit: w1Talk,
        heroes_3x_talking_gameplay: w3Talk,
        bidirectional_lod_sweep: sweepRows,
        lod_chain_preload: preloadInfo,
        user_wait_to_first_stable_frame_ms: {
          hero_1x_load: w1LoadReadiness,
          heroes_3x_load: w3LoadReadiness,
          lod_chain_preload: preloadInfo,
          max_resident_switch_ms: maxResidentSwitchMs,
        },
        auto_lod_hysteresis_trace: autoLodTrace,
      },
      budget_verdict: budgetVerdict,
      page_errors: pageErrors,
      console_errors: consoleErrors,
    };

    writeJson(OUT_JSON, report);
    console.log(JSON.stringify({
      output: OUT_JSON,
      hardware: {
        gpu: preSmi.gpu_name,
        driver: preSmi.driver_version,
        backend: adapterInfo.backend_type,
        timestamp_query_supported: adapterInfo.timestamp_query_supported,
        timestamp_query_active: adapterInfo.timestamp_query_active,
      },
      draw_stats: {
        hero_1x_talking_passes: w1Talk.avg_render_passes_per_frame,
        hero_1x_talking_gpu_draws: w1Talk.avg_gpu_draw_calls_per_frame,
        heroes_3x_talking_passes: w3Talk.avg_render_passes_per_frame,
        heroes_3x_talking_gpu_draws: w3Talk.avg_gpu_draw_calls_per_frame,
      },
      three_heroes_visibility: w3Talk.visibility,
      summary_ms: {
        empty_0x_raf_p95: w0.raf_frame_ms.p95,
        hero_1x_static_raf_p95: w1Static.raf_frame_ms.p95,
        hero_1x_talking_raf_p95: w1Talk.raf_frame_ms.p95,
        heroes_3x_talking_raf_p95: w3Talk.raf_frame_ms.p95,
        max_lod_sweep_raf_p95: maxSweepRafP95,
        incr_1x_static_raf_p95: incrStaticRafP95,
        incr_1x_talking_raf_p95: incrTalkRafP95,
        incr_1x_talking_work_p95: incrTalkWorkP95,
      },
      memory_mib: {
        empty_0x_logical_total: w0.live_gpu_logical_mib.combined_total,
        hero_1x_morph_arrays: w1Static.live_gpu_logical_mib.morph_arrays,
        hero_1x_logical_total: w1Static.live_gpu_logical_mib.combined_total,
        incremental_hero_logical_total: incrHeroLiveMiB,
      },
      budget_verdict: budgetVerdict,
    }, null, 2));

    if (pageErrors.length > 0) throw new Error(`Page errors: ${pageErrors.join('; ')}`);
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

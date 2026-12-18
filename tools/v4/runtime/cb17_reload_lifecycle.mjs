#!/usr/bin/env node
/**
 * Plan V4 A00 / A07-prep Runtime Fixture — CB-17 10-Cycle Reload Resource Tracking (Texture Count + Live Bytes by Owner).
 *
 * Runs two sequential passes over http://127.0.0.1:8793:
 *   Pass 1 (unmodified forma-workflow): reproduces the audited +80 texture / +145.7% growth leak.
 *   Pass 2 (v4-a00-runtime worktree with debugMaps + override material + skeleton disposal):
 *     verifies +0 texture count growth and <= 5.0% live GPU byte growth over 10 reload cycles,
 *     plus clean return to empty-scene baseline at 0 characters.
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
  emitCheckedEvidenceRecord,
  exposeStudioInternals,
  launchWebGpuBrowser,
  settleFrames,
  writeJson,
} from './lib_evidence.mjs';

const SELF_PATH = fileURLToPath(import.meta.url);
const OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'cb17');

async function runCb17Pass(browser, { label, overrideWebDir = null }) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  const pageErrors = [];
  const consoleErrors = [];
  page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
  page.on('console', (m) => {
    if (m.type() === 'error' && !/favicon/i.test(m.text())) consoleErrors.push(m.text().slice(0, 300));
  });

  try {
    await page.addInitScript(() => {
      const FMT_BPP = {
        rgba32float: 16,
        rgba16float: 8,
        rgba8unorm: 4,
        'rgba8unorm-srgb': 4,
        bgra8unorm: 4,
        'bgra8unorm-srgb': 4,
        r32float: 4,
        rg32float: 8,
        r16float: 2,
        rg16float: 4,
        r8unorm: 1,
        rg8unorm: 2,
        rgb10a2unorm: 4,
        rg11b10ufloat: 4,
        depth24plus: 4,
        depth32float: 4,
        'depth32float-stencil8': 8,
        'depth24plus-stencil8': 4,
        'bc7-rgba-unorm': 1,
        'bc7-rgba-unorm-srgb': 1,
      };
      const calcTexBytes = (d) => {
        const bpp = FMT_BPP[d.format] ?? 4;
        const w0 = d.size?.width ?? d.size?.[0] ?? 1;
        const h0 = d.size?.height ?? d.size?.[1] ?? 1;
        const layers = d.size?.depthOrArrayLayers ?? d.size?.[2] ?? 1;
        const mips = d.mipLevelCount ?? 1;
        const samples = d.sampleCount ?? 1;
        let total = 0;
        for (let m = 0; m < mips; m++) {
          total += Math.max(1, w0 >> m) * Math.max(1, h0 >> m) * layers * bpp * samples;
        }
        return total;
      };
      const classifyTexOwner = (d, stack) => {
        const layers = d.size?.depthOrArrayLayers ?? d.size?.[2] ?? 1;
        if (d.format === 'rgba32float' && layers > 1) return 'morph_data_array';
        const s = String(stack || '').toLowerCase();
        if (s.includes('morphnode') || s.includes('morphtarget')) return 'morph_data_array';
        if (s.includes('moppet-materials') || s.includes('loadaux') || s.includes('wrinkle')) return 'moppet_custom_node_aux';
        if (s.includes('directed-lighting') || s.includes('pmrem') || s.includes('postprocessing') || s.includes('shadow')) return 'lighting_env_post';
        if (s.includes('render') && (d.usage & 0x10)) return 'render_attachment';
        if ((d.size?.width ?? d.size?.[0] ?? 1) >= 256 && (d.format === 'rgba8unorm' || d.format === 'rgba8unorm-srgb')) {
          return 'material_image_texture';
        }
        return 'other_texture';
      };

      const tracker = {
        nextId: 1,
        liveTextures: new Map(),
        liveBuffers: new Map(),
        createdTexCount: 0,
        destroyedTexCount: 0,
        createdBufCount: 0,
        destroyedBufCount: 0,
        cycleTag: 'init',
        snapshot() {
          const byOwner = {};
          let liveTexBytes = 0;
          let liveBufBytes = 0;
          for (const t of this.liveTextures.values()) {
            liveTexBytes += t.bytes;
            const o = (byOwner[t.owner] ||= { count: 0, bytes: 0, sampleSpecs: [] });
            o.count++;
            o.bytes += t.bytes;
            if (o.sampleSpecs.length < 4) o.sampleSpecs.push(`${t.width}x${t.height}x${t.layers}:${t.format}@${t.cycle}`);
          }
          for (const b of this.liveBuffers.values()) {
            liveBufBytes += b.bytes;
            const o = (byOwner[b.owner] ||= { count: 0, bytes: 0, sampleSpecs: [] });
            o.count++;
            o.bytes += b.bytes;
          }
          for (const o of Object.values(byOwner)) {
            o.MiB = Number((o.bytes / 2 ** 20).toFixed(3));
          }
          return {
            liveTextureCount: this.liveTextures.size,
            liveTextureBytes: liveTexBytes,
            liveTextureMiB: Number((liveTexBytes / 2 ** 20).toFixed(3)),
            liveBufferCount: this.liveBuffers.size,
            liveBufferBytes: liveBufBytes,
            liveBufferMiB: Number((liveBufBytes / 2 ** 20).toFixed(3)),
            liveTotalBytes: liveTexBytes + liveBufBytes,
            liveTotalMiB: Number(((liveTexBytes + liveBufBytes) / 2 ** 20).toFixed(3)),
            createdTexCount: this.createdTexCount,
            destroyedTexCount: this.destroyedTexCount,
            createdBufCount: this.createdBufCount,
            destroyedBufCount: this.destroyedBufCount,
            byOwner,
          };
        },
      };
      window.__v4ResTracker = tracker;

      const origCreateTex = GPUDevice.prototype.createTexture;
      GPUDevice.prototype.createTexture = function (desc) {
        const ret = origCreateTex.call(this, desc);
        const id = tracker.nextId++;
        const stack = String(new Error().stack || '');
        const entry = {
          id,
          owner: classifyTexOwner(desc, stack),
          width: ret.width,
          height: ret.height,
          layers: ret.depthOrArrayLayers,
          format: ret.format,
          mips: ret.mipLevelCount,
          bytes: calcTexBytes(desc),
          label: desc.label || '',
          cycle: tracker.cycleTag,
        };
        ret.__v4Id = id;
        tracker.liveTextures.set(id, entry);
        tracker.createdTexCount++;
        return ret;
      };
      const origDestroyTex = GPUTexture.prototype.destroy;
      GPUTexture.prototype.destroy = function () {
        if (this.__v4Id !== undefined && tracker.liveTextures.delete(this.__v4Id)) {
          tracker.destroyedTexCount++;
        }
        return origDestroyTex.call(this);
      };

      const origCreateBuf = GPUDevice.prototype.createBuffer;
      GPUDevice.prototype.createBuffer = function (desc) {
        const ret = origCreateBuf.call(this, desc);
        const id = tracker.nextId++;
        ret.__v4Id = id;
        tracker.liveBuffers.set(id, {
          id,
          owner: (desc.size || 0) >= 65536 ? 'geometry_buffer_large' : 'small_uniform_or_staging_buffer',
          bytes: Number(desc.size || 0),
          label: desc.label || '',
          cycle: tracker.cycleTag,
        });
        tracker.createdBufCount++;
        return ret;
      };
      const origDestroyBuf = GPUBuffer.prototype.destroy;
      GPUBuffer.prototype.destroy = function () {
        if (this.__v4Id !== undefined && tracker.liveBuffers.delete(this.__v4Id)) {
          tracker.destroyedBufCount++;
        }
        return origDestroyBuf.call(this);
      };
    });

    await exposeStudioInternals(page, { overrideWebDir });
    const url = `${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(DEFAULT_NI_V2_GLB)}`;
    await page.goto(url, { waitUntil: 'load', timeout: 30000 });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__moppetStudio.getMetrics().frameCount >= 25), { timeout: 30000 });

    const waitGpuDrain = async () => {
      await settleFrames(page, 4);
      await page.evaluate(async () => {
        const dev = window.__v4State?.renderer?.backend?.device;
        if (dev?.queue?.onSubmittedWorkDone) await dev.queue.onSubmittedWorkDone();
      });
      await settleFrames(page, 2);
    };

    const readSnap = async (lbl) =>
      page.evaluate((tag) => {
        const st = window.__v4State;
        const mem = st.renderer.info?.memory || {};
        const matTexUuids = new Set();
        const auxTexUuids = new Set();
        st.modelRoot?.traverse((o) => {
          if (!o.isMesh) return;
          for (const m of [].concat(o.material || [])) {
            if (!m) continue;
            for (const k of ['map', 'normalMap', 'roughnessMap', 'metalnessMap', 'aoMap', 'emissiveMap']) {
              if (m[k]?.uuid) matTexUuids.add(m[k].uuid);
            }
            const dm = m.userData?.moppetWebGPU?.debugMaps || {};
            for (const t of Object.values(dm)) {
              if (t?.uuid) auxTexUuids.add(t.uuid);
            }
          }
        });
        return {
          label: tag,
          rendererGeometries: mem.geometries ?? 0,
          rendererTextures: mem.textures ?? 0,
          activeStandardSlotTextures: matTexUuids.size,
          activeCustomNodeDebugMapTextures: auxTexUuids.size,
          usedJSHeapMiB: performance.memory ? Number((performance.memory.usedJSHeapSize / 2 ** 20).toFixed(3)) : null,
          gpu: window.__v4ResTracker.snapshot(),
        };
      }, lbl);

    // Measure 0-character baseline first
    await page.evaluate(async (p) => {
      window.__v4ResTracker.cycleTag = 'empty_0_before';
      await window.__moppetStudio.loadAsset(p, 0);
    }, DEFAULT_NI_V2_GLB);
    await waitGpuDrain();
    const emptyBefore = await readSnap('empty_0_before');

    // Warmup cycle
    await page.evaluate(async (p) => {
      window.__v4ResTracker.cycleTag = 'warmup';
      await window.__moppetStudio.loadAsset(p, 1);
    }, DEFAULT_NI_V2_GLB);
    await waitGpuDrain();
    const afterWarmup = await readSnap('after_warmup');

    // 10 reload cycles
    const cycles = [];
    for (let i = 1; i <= 10; i++) {
      await page.evaluate(
        async ({ p, idx }) => {
          window.__v4ResTracker.cycleTag = `cycle_${idx}`;
          await window.__moppetStudio.loadAsset(p, 1);
        },
        { p: DEFAULT_NI_V2_GLB, idx: i },
      );
      await waitGpuDrain();
      cycles.push(await readSnap(`cycle_${i}`));
    }
    const after10 = cycles[cycles.length - 1];

    // Unload back to 0 characters to confirm clean return to baseline
    await page.evaluate(async (p) => {
      window.__v4ResTracker.cycleTag = 'unload_0';
      await window.__moppetStudio.loadAsset(p, 0);
    }, DEFAULT_NI_V2_GLB);
    await waitGpuDrain();
    const afterUnload0 = await readSnap('after_unload_0');

    const ownerDeltas = {};
    const allOwners = new Set([...Object.keys(afterWarmup.gpu.byOwner), ...Object.keys(after10.gpu.byOwner)]);
    for (const o of allOwners) {
      const w = afterWarmup.gpu.byOwner[o] || { count: 0, bytes: 0 };
      const e = after10.gpu.byOwner[o] || { count: 0, bytes: 0 };
      ownerDeltas[o] = {
        warmupCount: w.count,
        after10Count: e.count,
        deltaCount: e.count - w.count,
        warmupMiB: Number((w.bytes / 2 ** 20).toFixed(3)),
        after10MiB: Number((e.bytes / 2 ** 20).toFixed(3)),
        deltaMiB: Number(((e.bytes - w.bytes) / 2 ** 20).toFixed(3)),
      };
    }

    const texCountGrowth = after10.rendererTextures - afterWarmup.rendererTextures;
    const liveBytesGrowthPct = Number(
      (((after10.gpu.liveTotalBytes - afterWarmup.gpu.liveTotalBytes) / Math.max(1, afterWarmup.gpu.liveTotalBytes)) * 100.0).toFixed(3),
    );
    const liveTexCountGrowth = after10.gpu.liveTextureCount - afterWarmup.gpu.liveTextureCount;

    return {
      schema: 'moppet.v4.runtime_cb17/2',
      label,
      url,
      asset: DEFAULT_NI_V2_GLB,
      pageErrors,
      consoleErrors,
      summary: {
        cycles: 10,
        emptyBeforeRendererTextures: emptyBefore.rendererTextures,
        emptyBeforeLiveGpuMiB: emptyBefore.gpu.liveTotalMiB,
        rendererTextureCountWarmup: afterWarmup.rendererTextures,
        rendererTextureCountAfter10: after10.rendererTextures,
        rendererTextureCountGrowth: texCountGrowth,
        rendererTextureGrowthPerCycle: Number((texCountGrowth / 10).toFixed(2)),
        liveGpuTextureCountWarmup: afterWarmup.gpu.liveTextureCount,
        liveGpuTextureCountAfter10: after10.gpu.liveTextureCount,
        liveGpuTextureCountGrowth: liveTexCountGrowth,
        liveGpuTotalMiBWarmup: afterWarmup.gpu.liveTotalMiB,
        liveGpuTotalMiBAfter10: after10.gpu.liveTotalMiB,
        liveGpuTotalGrowthPct: liveBytesGrowthPct,
        afterUnload0LiveGpuMiB: afterUnload0.gpu.liveTotalMiB,
        afterUnload0RendererTextures: afterUnload0.rendererTextures,
        unloadDeltaVsEmptyTextures: afterUnload0.rendererTextures - emptyBefore.rendererTextures,
        unloadDeltaVsEmptyMiB: Number((afterUnload0.gpu.liveTotalMiB - emptyBefore.gpu.liveTotalMiB).toFixed(3)),
        ownerDeltas,
      },
      emptyBefore,
      afterWarmup,
      cycles,
      afterUnload0,
    };
  } finally {
    await page.close();
  }
}

async function main() {
  mkdirSync(OUT_DIR, { recursive: true });
  const browser = await launchWebGpuBrowser();
  try {
    // Pass 1: unmodified forma-workflow (must FAIL)
    const baseRep = await runCb17Pass(browser, { label: 'forma_workflow', overrideWebDir: null });
    const baseReportPath = resolve(OUT_DIR, 'cb17_report.json');
    writeJson(baseReportPath, baseRep);

    const bs = baseRep.summary;
    const baseTexNotes = `CB-17 unmodified forma-workflow 10-cycle reload on NI v2: renderer.info.memory.textures grew ${bs.rendererTextureCountWarmup} -> ${bs.rendererTextureCountAfter10} (+${bs.rendererTextureCountGrowth} total, +${bs.rendererTextureGrowthPerCycle}/cycle; live GPU textures +${bs.liveGpuTextureCountGrowth}).`;
    const baseByteNotes = `CB-17 unmodified forma-workflow 10-cycle reload tracked live GPU bytes: ${bs.liveGpuTotalMiBWarmup} MiB -> ${bs.liveGpuTotalMiBAfter10} MiB (+${bs.liveGpuTotalGrowthPct}% vs <=5.0% limit); after unload to 0 chars: ${bs.afterUnload0LiveGpuMiB} MiB still retained.`;

    const evBaseTexTop = emitCheckedEvidenceRecord({
      criterionId: 'A07.mem.reload_texture_count_growth',
      role: 'implementation',
      subjectPath: DEFAULT_NI_V2_GLB,
      subjectAsset: 'rex_thorbo_ni_v2',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: bs.rendererTextureCountGrowth,
      n: 10,
      artifacts: [baseReportPath],
      notes: baseTexNotes,
      outPath: resolve(EVIDENCE_OUT_DIR, 'A07.mem.reload_texture_count_growth.json'),
    });
    const evBaseTexSub = emitCheckedEvidenceRecord({
      criterionId: 'A07.mem.reload_texture_count_growth',
      role: 'implementation',
      subjectPath: DEFAULT_NI_V2_GLB,
      subjectAsset: 'rex_thorbo_ni_v2_forma_workflow',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: bs.rendererTextureCountGrowth,
      n: 10,
      artifacts: [baseReportPath],
      notes: baseTexNotes,
      outPath: resolve(EVIDENCE_FORMA_DIR, 'A07.mem.reload_texture_count_growth.json'),
    });
    const evBaseBytesTop = emitCheckedEvidenceRecord({
      criterionId: 'A07.mem.reload_growth_pct',
      role: 'implementation',
      subjectPath: DEFAULT_NI_V2_GLB,
      subjectAsset: 'rex_thorbo_ni_v2',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: bs.liveGpuTotalGrowthPct,
      n: 10,
      artifacts: [baseReportPath],
      notes: baseByteNotes,
      outPath: resolve(EVIDENCE_OUT_DIR, 'A07.mem.reload_growth_pct.json'),
    });
    const evBaseBytesSub = emitCheckedEvidenceRecord({
      criterionId: 'A07.mem.reload_growth_pct',
      role: 'implementation',
      subjectPath: DEFAULT_NI_V2_GLB,
      subjectAsset: 'rex_thorbo_ni_v2_forma_workflow',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: bs.liveGpuTotalGrowthPct,
      n: 10,
      artifacts: [baseReportPath],
      notes: baseByteNotes,
      outPath: resolve(EVIDENCE_FORMA_DIR, 'A07.mem.reload_growth_pct.json'),
    });

    // Pass 2: v4-a00-runtime worktree with debugMaps + override material + skeleton disposal (must PASS)
    const wtRep = await runCb17Pass(browser, { label: 'v4_a00_runtime', overrideWebDir: WORKTREE_WEB });
    const wtReportPath = resolve(OUT_DIR, 'cb17_worktree_report.json');
    writeJson(wtReportPath, wtRep);

    const ws = wtRep.summary;
    const evWtTex = emitCheckedEvidenceRecord({
      criterionId: 'A07.mem.reload_texture_count_growth',
      role: 'implementation',
      subjectPath: resolve(WORKTREE_WEB, 'studio.js'),
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: ws.rendererTextureCountGrowth,
      n: 10,
      artifacts: [wtReportPath],
      notes: `CB-17 v4-a00-runtime 10-cycle reload: renderer.info.memory.textures ${ws.rendererTextureCountWarmup} -> ${ws.rendererTextureCountAfter10} (+${ws.rendererTextureCountGrowth}; live GPU textures +${ws.liveGpuTextureCountGrowth}); unload to 0 chars delta vs empty=${ws.unloadDeltaVsEmptyTextures} textures.`,
      outPath: resolve(EVIDENCE_WORKTREE_DIR, 'A07.mem.reload_texture_count_growth.json'),
    });
    const evWtBytes = emitCheckedEvidenceRecord({
      criterionId: 'A07.mem.reload_growth_pct',
      role: 'implementation',
      subjectPath: resolve(WORKTREE_WEB, 'studio.js'),
      subjectAsset: 'workbench_v4_a00_runtime',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '2',
      value: ws.liveGpuTotalGrowthPct,
      n: 10,
      artifacts: [wtReportPath],
      notes: `CB-17 v4-a00-runtime 10-cycle reload tracked live GPU bytes: ${ws.liveGpuTotalMiBWarmup} MiB -> ${ws.liveGpuTotalMiBAfter10} MiB (${ws.liveGpuTotalGrowthPct}% vs <=5.0% limit); unload to 0 chars=${ws.afterUnload0LiveGpuMiB} MiB (delta vs empty before=${ws.unloadDeltaVsEmptyMiB} MiB).`,
      outPath: resolve(EVIDENCE_WORKTREE_DIR, 'A07.mem.reload_growth_pct.json'),
    });

    console.log(
      JSON.stringify(
        {
          baseline_summary: bs,
          worktree_summary: ws,
          worktree_pageErrors: wtRep.pageErrors,
          evBaseTexTop,
          evBaseTexSub,
          evBaseBytesTop,
          evBaseBytesSub,
          evWtTex,
          evWtBytes,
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

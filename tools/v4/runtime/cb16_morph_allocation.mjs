#!/usr/bin/env node
/**
 * Plan V4 A00 Runtime Fixture — CB-16 Runtime Morph DataArrayTexture Allocation Bytes (by mesh).
 *
 * Intercepts WebGPU `GPUDevice.prototype.createTexture` before loading NI v2 hero_lod0.glb on live
 * Studio (port 8793), measures actual requested logical bytes for every rgba32float morph
 * DataArrayTexture, reconciles each allocation against Three.js r187 MorphNode geometry dimensions
 * per mesh, and emits `A07.mem.morph_texture_mib`.
 */
import { mkdirSync } from 'node:fs';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  DEFAULT_NI_V2_GLB,
  DEFAULT_STUDIO_URL,
  EVIDENCE_OUT_DIR,
  RUNTIME_OUT_ROOT,
  emitCheckedEvidenceRecord,
  exposeStudioInternals,
  launchWebGpuBrowser,
  settleFrames,
  writeJson,
} from './lib_evidence.mjs';

const SELF_PATH = fileURLToPath(import.meta.url);
const OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'cb16');

async function main() {
  mkdirSync(OUT_DIR, { recursive: true });
  const browser = await launchWebGpuBrowser();
  const pageErrors = [];
  const consoleErrors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
    page.on('pageerror', (e) => pageErrors.push(String(e.message || e)));
    page.on('console', (m) => {
      if (m.type() === 'error' && !/favicon/i.test(m.text())) consoleErrors.push(m.text().slice(0, 300));
    });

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
        depth24plus: 4,
        depth32float: 4,
        'depth32float-stencil8': 8,
        'depth24plus-stencil8': 4,
      };
      const calcBytes = (d) => {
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
      window.__v4Alloc = { textures: [], buffers: [] };
      const origTex = GPUDevice.prototype.createTexture;
      GPUDevice.prototype.createTexture = function (desc) {
        const ret = origTex.call(this, desc);
        const stack = String(new Error().stack || '');
        window.__v4Alloc.textures.push({
          width: ret.width,
          height: ret.height,
          layers: ret.depthOrArrayLayers,
          format: ret.format,
          mips: ret.mipLevelCount,
          samples: ret.sampleCount,
          label: desc.label || '',
          logicalBytes: calcBytes(desc),
          isMorphCandidate: ret.format === 'rgba32float' && ret.depthOrArrayLayers > 1,
          stackHint: stack.split('\n').slice(1, 7).join(' | '),
        });
        return ret;
      };
      const origBuf = GPUDevice.prototype.createBuffer;
      GPUDevice.prototype.createBuffer = function (desc) {
        const ret = origBuf.call(this, desc);
        if ((desc.size || 0) >= 65536) {
          window.__v4Alloc.buffers.push({ size: desc.size, label: desc.label || '' });
        }
        return ret;
      };
    });

    await exposeStudioInternals(page);
    const url = `${DEFAULT_STUDIO_URL}&asset=${encodeURIComponent(DEFAULT_NI_V2_GLB)}`;
    await page.goto(url, { waitUntil: 'load', timeout: 30000 });
    await page.waitForFunction(() => Boolean(window.__moppetStudio && window.__moppetStudio.getMetrics().frameCount >= 30), { timeout: 30000 });
    await settleFrames(page, 10);

    const data = await page.evaluate(() => {
      const st = window.__v4State;
      const perMeshFormula = [];
      const maxTexSize = 4096;
      st.modelRoot.traverse((o) => {
        if (!o.isMesh) return;
        const g = o.geometry;
        const vCount = g.attributes.position?.count || 0;
        const ma = g.morphAttributes || {};
        const posN = ma.position?.length || 0;
        const normN = ma.normal?.length || 0;
        const colN = ma.color?.length || 0;
        const morphCount = Math.max(posN, normN, colN);
        const attrStride = (posN > 0 ? 1 : 0) + (normN > 0 ? 1 : 0) + (colN > 0 ? 1 : 0);
        if (morphCount === 0 || attrStride === 0) {
          perMeshFormula.push({
            mesh: o.name,
            vertices: vCount,
            morphCount: 0,
            attrStride: 0,
            width: 0,
            height: 0,
            layers: 0,
            logicalBytes: 0,
            logicalMiB: 0,
          });
          return;
        }
        // Three.js r187 MorphNode DataArrayTexture sizing (4 floats * 4 bytes = 16 B/texel)
        let width = vCount * attrStride;
        let height = 1;
        if (width > maxTexSize) {
          height = Math.ceil(width / maxTexSize);
          width = maxTexSize;
        }
        const logicalBytes = width * height * morphCount * 16;
        perMeshFormula.push({
          mesh: o.name,
          vertices: vCount,
          morphCount,
          attrStride,
          hasPosition: posN > 0,
          hasNormal: normN > 0,
          hasColor: colN > 0,
          width,
          height,
          layers: morphCount,
          logicalBytes,
          logicalMiB: Number((logicalBytes / 2 ** 20).toFixed(4)),
        });
      });

      const intercepted = window.__v4Alloc.textures.filter((t) => t.isMorphCandidate);
      const totalInterceptedBytes = intercepted.reduce((acc, t) => acc + t.logicalBytes, 0);
      const totalAllTexBytes = window.__v4Alloc.textures.reduce((acc, t) => acc + t.logicalBytes, 0);
      const totalFormulaBytes = perMeshFormula.reduce((acc, m) => acc + m.logicalBytes, 0);

      // Pair intercepted WebGPU rgba32float array textures with meshes by exact (width, height, layers)
      const unmatched = [...intercepted];
      const matchedPerMesh = perMeshFormula.map((m) => {
        if (m.logicalBytes === 0) return { ...m, interceptedMatch: null };
        const idx = unmatched.findIndex((t) => t.width === m.width && t.height === m.height && t.layers === m.layers);
        const hit = idx >= 0 ? unmatched.splice(idx, 1)[0] : null;
        return { ...m, interceptedMatch: hit ? { width: hit.width, height: hit.height, layers: hit.layers, format: hit.format, logicalBytes: hit.logicalBytes } : null };
      });

      return {
        matchedPerMesh,
        unmatchedInterceptedMorphTextures: unmatched,
        interceptedMorphCount: intercepted.length,
        totalInterceptedMorphBytes: totalInterceptedBytes,
        totalInterceptedMorphMiB: Number((totalInterceptedBytes / 2 ** 20).toFixed(3)),
        totalFormulaMorphBytes: totalFormulaBytes,
        totalFormulaMorphMiB: Number((totalFormulaBytes / 2 ** 20).toFixed(3)),
        totalAllCreatedTextureBytes: totalAllTexBytes,
        totalAllCreatedTextureMiB: Number((totalAllTexBytes / 2 ** 20).toFixed(3)),
        rendererMemoryInfo: st.renderer.info?.memory || null,
      };
    });

    const measuredMiB = data.interceptedMorphCount > 0 ? data.totalInterceptedMorphMiB : data.totalFormulaMorphMiB;
    const reportPath = resolve(OUT_DIR, 'cb16_report.json');
    const report = {
      schema: 'moppet.v4.runtime_cb16/1',
      url,
      asset: DEFAULT_NI_V2_GLB,
      note: 'Logical allocation bytes intercepted at GPUDevice.createTexture for rgba32float morph DataArrayTextures (allocation request, not driver residency).',
      pageErrors,
      consoleErrors,
      ...data,
    };
    writeJson(reportPath, report);

    const evCheck = emitCheckedEvidenceRecord({
      criterionId: 'A07.mem.morph_texture_mib',
      role: 'implementation',
      subjectPath: DEFAULT_NI_V2_GLB,
      subjectAsset: 'rex_thorbo_ni_v2',
      evaluatorPath: SELF_PATH,
      evaluatorVersion: '1',
      value: measuredMiB,
      n: data.interceptedMorphCount,
      artifacts: [reportPath],
      notes: `CB-16 live WebGPU GPUDevice.createTexture interception on NI v2 hero_lod0.glb: ${data.interceptedMorphCount} rgba32float morph DataArrayTextures requesting ${data.totalInterceptedMorphMiB} MiB (formula reconciliation: ${data.totalFormulaMorphMiB} MiB) vs 256 MiB hero budget.`,
      outPath: resolve(EVIDENCE_OUT_DIR, 'A07.mem.morph_texture_mib.json'),
    });
    console.log(JSON.stringify({ interceptedMorphMiB: data.totalInterceptedMorphMiB, formulaMorphMiB: data.totalFormulaMorphMiB, interceptedCount: data.interceptedMorphCount, evCheck }, null, 2));
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

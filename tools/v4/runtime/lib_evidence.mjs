/**
 * Shared Playwright WebGPU + Plan V4 evidence helpers for A00 runtime fixtures.
 * Emits moppet.v4.evidence/1 records via moppet.aaa2027.v4.evidence.make_record and verifies them.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dir = dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = resolve(__dir, '..', '..', '..');
export const DL_ROOT = resolve(REPO_ROOT, '..', '..', 'directed-kit', 'directed-lighting');
export const WORKTREE_WEB = resolve(REPO_ROOT, '..', 'Workbench-antigravity', 'plugins', 'moppet', 'web');
export const PYTHON_EXE = resolve(REPO_ROOT, '.venv', 'Scripts', 'python.exe');
export const DEFAULT_STUDIO_URL =
  process.env.MOPPET_STUDIO_URL || 'http://127.0.0.1:8793/p/nfgames.moppet/web/studio.html?dl-debug=1';
export const DEFAULT_NI_V2_GLB = resolve(
  REPO_ROOT,
  'quality',
  'aaa2027',
  'golden-assets',
  'rex_thorbo_ni_v2',
  'runtime',
  'hero_lod0.glb',
);
export const RUNTIME_OUT_ROOT = resolve(REPO_ROOT, 'quality', 'aaa2027', 'v4', 'runtime');
export const EVIDENCE_OUT_DIR = resolve(RUNTIME_OUT_ROOT, 'evidence');
export const EVIDENCE_FORMA_DIR = resolve(EVIDENCE_OUT_DIR, 'forma-workflow');
export const EVIDENCE_WORKTREE_DIR = resolve(EVIDENCE_OUT_DIR, 'v4-a00-runtime');

export function sha256File(p) {
  return createHash('sha256').update(readFileSync(p)).digest('hex');
}

export async function loadPlaywright() {
  const pwPath = resolve(DL_ROOT, 'node_modules', 'playwright-core', 'index.mjs');
  return import(pathToFileURL(pwPath).href);
}

export async function launchWebGpuBrowser(extraArgs = []) {
  const { chromium } = await loadPlaywright();
  return chromium.launch({
    headless: true,
    channel: 'chrome',
    args: ['--enable-unsafe-webgpu', '--use-angle=d3d11', '--enable-features=Vulkan', ...extraArgs],
  });
}

export async function settleFrames(page, n = 6) {
  await page.evaluate(
    (count) =>
      new Promise((res) => {
        let left = count;
        function tick() {
          if (--left <= 0) res();
          else requestAnimationFrame(tick);
        }
        tick();
      }),
    n,
  );
}

export async function hideStudioChrome(page) {
  await page.addStyleTag({
    content:
      'header, aside, #hud, #statusBanner { display: none !important; } ' +
      '#app { grid-template-columns: 1fr !important; grid-template-rows: 1fr !important; } ' +
      '#stage { width: 100vw !important; height: 100vh !important; }',
  });
  await page.evaluate(() => window.dispatchEvent(new Event('resize')));
  await settleFrames(page, 5);
}

export async function exposeStudioInternals(page, { overrideWebDir = null } = {}) {
  if (overrideWebDir) {
    const htmlPath = resolve(overrideWebDir, 'studio.html');
    await page.route(/\/p\/nfgames\.moppet\/web\/studio\.html(\?.*)?$/, async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'text/html; charset=utf-8',
        body: readFileSync(htmlPath, 'utf-8'),
      });
    });
    await page.route(/\/p\/nfgames\.moppet\/web\/([^/?#]+\.js)(\?.*)?$/, async (route) => {
      const url = new URL(route.request().url());
      const filename = url.pathname.split('/').pop();
      const targetPath = resolve(overrideWebDir, filename);
      let body = readFileSync(targetPath, 'utf-8');
      if (filename === 'studio.js') {
        body += '\n;window.__v4State = state; window.__v4Three = THREE;\n';
      }
      await route.fulfill({
        status: 200,
        contentType: 'application/javascript; charset=utf-8',
        body,
      });
    });
    const shellMatPath = resolve(overrideWebDir, '..', '..', '..', 'src', 'shell', 'moppet-materials-webgpu.js');
    if (existsSync(shellMatPath)) {
      await page.route(/\/shell\/moppet-materials-webgpu\.js(\?.*)?$/, async (route) => {
        await route.fulfill({
          status: 200,
          contentType: 'application/javascript; charset=utf-8',
          body: readFileSync(shellMatPath, 'utf-8'),
        });
      });
    }
  } else {
    await page.route(/\/p\/nfgames\.moppet\/web\/studio\.js(\?.*)?$/, async (route) => {
      const response = await route.fetch();
      const body = (await response.text()) + '\n;window.__v4State = state; window.__v4Three = THREE;\n';
      await route.fulfill({ response, body });
    });
  }
}

export function writeJson(path, obj) {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, JSON.stringify(obj, null, 2) + '\n', 'utf-8');
}

export function computeEvidenceProvenance({
  subjectPath,
  subjectAsset,
  evaluatorPath,
  evaluatorVersion = '1',
  evaluatorDeps = [],
}) {
  const payload = {
    subject_path: resolve(subjectPath),
    subject_asset: subjectAsset,
    evaluator_path: resolve(evaluatorPath),
    evaluator_version: String(evaluatorVersion),
    evaluator_deps: (evaluatorDeps || []).map((d) => resolve(d)),
  };
  const py = [
    'import json, sys',
    'p = json.loads(sys.argv[1])',
    'from moppet.aaa2027.v4 import evidence as ev_mod',
    'fn = getattr(ev_mod, "provenance", None)',
    'prov = fn(',
    '  subject_path=p["subject_path"], subject_asset=p["subject_asset"],',
    '  evaluator_path=p["evaluator_path"], evaluator_version=p["evaluator_version"],',
    '  evaluator_deps=p["evaluator_deps"] or None,',
    ') if callable(fn) else None',
    'print(json.dumps(prov))',
  ].join('\n');
  const stdout = execFileSync(PYTHON_EXE, ['-c', py, JSON.stringify(payload)], {
    cwd: REPO_ROOT,
    encoding: 'utf-8',
  });
  return JSON.parse(stdout.trim());
}

export function emitCheckedEvidenceRecord({
  criterionId,
  role = 'implementation',
  subjectPath,
  subjectAsset,
  evaluatorPath,
  evaluatorVersion = '1',
  evaluatorDeps = [],
  value,
  n = null,
  artifacts = [],
  notes = '',
  extra = null,
  coverage = null,
  source = null,
  outPath,
}) {
  mkdirSync(dirname(outPath), { recursive: true });
  const mergedExtra = coverage ? { ...(extra || {}), coverage } : extra;
  const resolvedSource =
    source && source.artifact && source.pointer
      ? { artifact: resolve(source.artifact), pointer: String(source.pointer) }
      : null;
  const payload = {
    criterion_id: criterionId,
    role,
    subject_path: resolve(subjectPath),
    subject_asset: subjectAsset,
    evaluator_path: resolve(evaluatorPath),
    evaluator_version: String(evaluatorVersion),
    evaluator_deps: (evaluatorDeps || []).map((d) => resolve(d)),
    value,
    n,
    artifacts: artifacts.map((a) => resolve(a)),
    notes,
    extra: mergedExtra,
    source: resolvedSource,
    out_path: resolve(outPath),
  };
  const py = [
    'import inspect, json, sys',
    'from pathlib import Path',
    'p = json.loads(sys.argv[1])',
    'from moppet.aaa2027.v4.evidence import make_record, check_record',
    'sig = inspect.signature(make_record).parameters',
    'kw = dict(',
    '  role=p["role"], subject_path=p["subject_path"], subject_asset=p["subject_asset"],',
    '  evaluator_path=p["evaluator_path"], evaluator_version=p["evaluator_version"], value=p["value"],',
    '  n=p["n"], artifacts=p["artifacts"], notes=p["notes"], extra=p["extra"],',
    ')',
    'if "evaluator_deps" in sig and p["evaluator_deps"]: kw["evaluator_deps"] = p["evaluator_deps"]',
    'if "source" in sig and p["source"]: kw["source"] = p["source"]',
    'rec = make_record(p["criterion_id"], **kw)',
    'out = Path(p["out_path"])',
    'out.parent.mkdir(parents=True, exist_ok=True)',
    'out.write_text(json.dumps(rec, indent=1) + "\\n", encoding="utf-8")',
    'chk = check_record(rec)',
    'print(json.dumps({"accepted": chk.accepted, "outcome": chk.outcome, "reasons": chk.reasons, "path": str(out)}))',
    'sys.exit(0 if chk.accepted else 1)',
  ].join('\n');
  const stdout = execFileSync(PYTHON_EXE, ['-c', py, JSON.stringify(payload)], {
    cwd: REPO_ROOT,
    encoding: 'utf-8',
  });
  return JSON.parse(stdout.trim());
}

export function criterionExistsInRegistry(criterionId) {
  const py = `import sys; from moppet.aaa2027.v4.criteria import CRITERIA; print("1" if sys.argv[1] in CRITERIA else "0")`;
  const out = execFileSync(PYTHON_EXE, ['-c', py, criterionId], {
    cwd: REPO_ROOT,
    encoding: 'utf-8',
  });
  return out.trim() === '1';
}

export function computeImageDiffPng(imgAPath, imgBPath, diffOutPath) {
  const py = [
    'import json, sys',
    'import numpy as np',
    'from PIL import Image',
    'a = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype=np.float32) / 255.0',
    'b = np.asarray(Image.open(sys.argv[2]).convert("RGB"), dtype=np.float32) / 255.0',
    'd = np.abs(a - b)',
    'vis = np.clip(d * 4.0, 0.0, 1.0)',
    'Image.fromarray((vis * 255.0).astype(np.uint8)).save(sys.argv[3])',
    'print(json.dumps({"max_abs_diff": round(float(d.max()), 6), "mean_abs_diff": round(float(d.mean()), 6), "changed_px_frac_gt_002": round(float((d.max(axis=-1) > 0.02).mean()), 6)}))',
  ].join('\n');
  const out = execFileSync(PYTHON_EXE, ['-c', py, resolve(imgAPath), resolve(imgBPath), resolve(diffOutPath)], {
    cwd: REPO_ROOT,
    encoding: 'utf-8',
  });
  return JSON.parse(out.trim());
}

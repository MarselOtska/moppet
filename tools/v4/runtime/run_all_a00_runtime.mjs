#!/usr/bin/env node
/**
 * Plan V4 A00 Runtime Suite Orchestrator.
 * Runs CB-08, CB-16, CB-17, and CB-20 sequentially (single GPU) and verifies all emitted
 * moppet.v4.evidence/1 records via `python -m moppet.aaa2027.v4.evidence check`.
 */
import { execFileSync } from 'node:child_process';
import { readdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { EVIDENCE_OUT_DIR, PYTHON_EXE, REPO_ROOT } from './lib_evidence.mjs';

const __dir = dirname(fileURLToPath(import.meta.url));
const scripts = [
  'cb08_control_order.mjs',
  'cb16_morph_allocation.mjs',
  'cb17_reload_lifecycle.mjs',
  'cb20_camera_and_aovs.mjs',
];

for (const s of scripts) {
  console.log(`\n=== Running A00 runtime fixture: ${s} ===`);
  execFileSync(process.execPath, [resolve(__dir, s)], { cwd: REPO_ROOT, stdio: 'inherit' });
}

const evFiles = readdirSync(EVIDENCE_OUT_DIR)
  .filter((f) => f.endsWith('.json'))
  .sort()
  .map((f) => resolve(EVIDENCE_OUT_DIR, f));

console.log(`\n=== Checking ${evFiles.length} emitted runtime evidence record(s) ===`);
execFileSync(PYTHON_EXE, ['-m', 'moppet.aaa2027.v4.evidence', 'check', ...evFiles], {
  cwd: REPO_ROOT,
  stdio: 'inherit',
});
console.log('\n=== Summarizing dispositions ===');
execFileSync(PYTHON_EXE, ['-m', 'moppet.aaa2027.v4.evidence', 'summarize', EVIDENCE_OUT_DIR], {
  cwd: REPO_ROOT,
  stdio: 'inherit',
});

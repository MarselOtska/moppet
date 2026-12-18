# Plan V4 — Goal A01 Report: Cache Integrity and Reproducible Headless Builds

- **Goal:** `A01` (Audit issue: `CB-18`, original gate: `G13`)
- **Owner:** `antigravity`
- **Status:** `SELF_CHECKED` / `READY_FOR_INDEPENDENT_QA` (awaiting independent QA replay by `codex`; no `INDEPENDENT_*` status claimed here)
- **Implementation & Evaluator:** `src/moppet/aaa2027/dag_service.py` (`evaluator_version = "3"`)
- **Frozen Profile:** `quality/aaa2027/evaluation-profile.yaml` (`sha256: 040c701afb88f951ed8a0a1e0c5c0c8b0ffbbe5ab99e924fbc6dcaceaeafc916` — unchanged)
- **Evidence & Artifacts:**
  - `quality/aaa2027/v4/A01/evidence/A01.cache.tampered_reuse.json` (`SELF_CHECKED_PASS`, `value = 0`, `n = 16`)
  - `quality/aaa2027/v4/A01/fault_matrix_report.json` (`16/16` fault & reproducibility scenarios passed)
  - `quality/aaa2027/v4/A01/reproducibility_audit.json` (read-only GLB tolerance audit over `c00`/`c01` unseeded vs `d00`/`d01` deterministic NI v2 candidate builds)

---

## 1. What Changed in `src/moppet/aaa2027/dag_service.py`

1. **Complete content-addressed stage cache identity (`compute_stage_dependency_hash`):**
   - Cache key SHA-256 hashes `{stage, fit_pipe, code_fingerprint, dependency_versions, runtime_env, model_versions, config, inputs, upstream_content_hashes}`.
   - `resolve_fit_pipe()` resolves and validates the active face-fit pipe (`FIT_PIPES = ("standard", "deterministic")`, matching `moppet.pipeline.PIPES`) from explicit `pipe`, `config["pipe"]`, `MOPPET_FIT_PIPE`, or `MOPPET_DETERMINISTIC` (`set_fit_pipe` integration). Both top-level `fit_pipe` and `runtime_env["MOPPET_FIT_PIPE"]` are hashed into the cache key and recorded in `stages/<stage>.manifest.json`, guaranteeing distinct cache entries for `standard` vs `deterministic` even if other env vars match.
   - `default_dependency_versions()` tracks Python version, `numpy`, `scipy`, `trimesh`, `Pillow`, `PyYAML`, **`torch`**, and **`torch_cuda`** (`torch.version.cuda`).
   - `default_runtime_env()` dynamically snapshots (never `lru_cache`d): `MOPPET_DETERMINISTIC`, `MOPPET_FIT_DEVICE`, `MOPPET_FIT_PIPE`, `CUBLAS_WORKSPACE_CONFIG`, and `PYTHONHASHSEED`.
   - Downstream stages hash `upstream_content_hashes[u] = stage_content_hash` (actual produced artifact bytes of upstream stages, not merely upstream inputs).
2. **Atomic stage manifests and pre-reuse on-disk content validation:**
   - Every stage publishes an atomic `stages/<stage>.manifest.json` (`aaa2027.stage_manifest.v1`) recording `dependency_hash`, `fit_pipe`, `deterministic`, `outputs_json_sha256`, `schema_types`, exact per-file and per-directory `size_bytes` + `sha256`, and `stage_content_hash`.
   - Before executing `fn()`, the stage is marked `IN_PROGRESS` and any stale manifest is unlinked so an interrupted write can never pass on resume.
   - Before reusing any cached stage, `_validate_cached_stage` re-verifies checkpoint status, manifest schema/hashes/fit_pipe, expected output schema types, and every tracked file/directory SHA-256 and byte length on disk.
   - Supports both `on_corrupt_cache="rebuild"` (default: invalidate, audit-log, and rebuild cleanly) and `on_corrupt_cache="fail"` (raises typed `StageExecutionError(..., "ERR_CACHE_INTEGRITY_FAILED", "permanent")`).
3. **Nondeterministic stage reuse guard (`STOCHASTIC_GPU_STAGES` + `fit_pipe` + `deterministic` flag):**
   - `is_stage_deterministic_in_env()` identifies stochastic GPU optimization stages (`fit_face`, `anatomy_fit`, `reconstruct`) as deterministic only when `fit_pipe == "deterministic"` and `MOPPET_DETERMINISTIC` is truthy (unless explicitly overridden in `config["deterministic"]`). Running on `pipe="standard"` always marks stochastic stages nondeterministic.
   - Unless `allow_nondeterministic_cache=True` is explicitly set, `_validate_cached_stage` refuses silent cache reuse of any nondeterministic stage (logging `nondeterministic_cache_bypass` in `dag_audit.jsonl`), rebuilding cleanly in `on_nondeterministic_cache="rebuild"` mode or raising typed `StageExecutionError(..., "ERR_NONDETERMINISTIC_CACHE_REUSE_FORBIDDEN", "permanent")` in `on_nondeterministic_cache="fail"` mode.
4. **Immutable golden-asset write guard (`assert_not_golden_assets_root`):**
   - `HeadlessPipelineDAG.__init__` refuses to initialize any mutable job root inside `quality/aaa2027/golden-assets/**` with typed `ERR_GOLDEN_ASSET_WRITE_FORBIDDEN`.
5. **Tolerance-aware GLB reproducibility comparator (`compare_glb_reproducibility`):**
   - Compares binary GLB v2 chunks directly (mesh/primitive/target structure, `POSITION` and morph target drift in mm vs `0.05 mm` original tolerance, `NORMAL` angle in deg, `TEXCOORD_*`, `JOINTS_*`, `WEIGHTS_*`, embedded image byte identity, and `TANGENT` angular delta + `w` handedness flips) rather than relying solely on raw GLB file bytes (which can legitimately differ on 1–3 MikkTSpace boundary tangents even when all vertex positions, morphs, UVs, weights, and textures are byte-identical).

---

## 2. Fault-Injection & Unit Test Results (`16/16` PASS, `0` Tampered Reuse)

| # | Scenario (`--verify-a01`) | Result | Tampered / Stale Reused |
|---:|---|---|---:|
| 1 | `codex_cache_probe_tamper_rebuild` (`"right"` → `"wrong"`) | PASS | 0 |
| 2 | `codex_cache_probe_tamper_fail_mode` (`ERR_CACHE_INTEGRITY_FAILED`) | PASS | 0 |
| 3 | `corrupt_same_size` (1-byte flip, identical file size) | PASS | 0 |
| 4 | `truncate_zero` | PASS | 0 |
| 5 | `truncate_partial` | PASS | 0 |
| 6 | `delete_artifact` | PASS | 0 |
| 7 | `replace_artifact` (substituted foreign valid file) | PASS | 0 |
| 8 | `delete_manifest` | PASS | 0 |
| 9 | `version_changes_invalidate` (code, deps, models, config) | PASS | 0 |
| 10 | `interrupt_and_resume` (crash mid-write leaves `IN_PROGRESS`, no manifest) | PASS | 0 |
| 11 | `diamond_dag_branch_isolation` (`face` tamper rebuilds `face`+`detail`, reuses `ingest`+`groom`) | PASS | 0 |
| 12 | `fresh_root_cache_off_and_golden_guard` (`cache_enabled=False` + golden guard) | PASS | 0 |
| 13 | `runtime_determinism_env_invalidation` (`MOPPET_DETERMINISTIC`, `MOPPET_FIT_DEVICE`, `torch_cuda`) | PASS | 0 |
| 14 | `nondeterministic_stage_no_silent_reuse` (`fit_face` bypass & `ERR_NONDETERMINISTIC_CACHE_REUSE_FORBIDDEN`) | PASS | 0 |
| 15 | `glb_reproducibility_tolerance_comparator` (passes `0.8°` 3-vert tangent jitter; rejects `2.56 mm` drift & handedness flip) | PASS | 0 |
| 16 | `fit_pipe_name_invalidation` (`standard` vs `deterministic` cache keys, `set_fit_pipe` integration, manifest `fit_pipe`, `standard` reuse refusal) | PASS | 0 |

- `python -m pytest tests/unit/test_v4_a01_cache_integrity.py tests/unit/test_g13_dag_and_faults.py -q`: **13 passed, 0 failed** (includes directory-tamper checks, `fit_pipe` integration, and `LicenseEnforcedModelRouter` OpenRAIL++ quarantine check).
- `python -m ruff check src/moppet/aaa2027/dag_service.py tests/unit/test_v4_a01_cache_integrity.py tests/unit/test_g13_dag_and_faults.py`: **All checks passed!**
- `python -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/A01`: **`SELF_CHECKED_PASS` (`accepted: 1, rejected: [], value: 0`)**.

---

## 3. Fixture Cache Integrity vs. Production Build Reproducibility

Distinguishing fixture-level cache validation from production `fit_face → skin` reproducibility (`quality/aaa2027/v4/A01/reproducibility_audit.json`, read-only audit of claude's `c00`/`c01` and `d00`/`d01` builds):

| Build Pair | Mode | `max_pos_drift_mm` | `max_morph_drift_mm` | `tan_diff_verts` | `max_tan_deg` | `tan_flips` | `images_byte_eq` | `raw_bytes_eq` | `passed` (`<=0.05 mm`) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `c00` vs `c01` (`02_face/face_fitted.glb`) | Unseeded default | `16.773042` | `7.049521` | `2,587` | `174.746°` | `2` | `True` | `False` | **FAIL** |
| `c00` vs `c01` (`03_skin/skin_baked.glb`) | Unseeded default | `158.719334` | `7.049521` | `126,587` | `179.627°` | `2` | `False` | `False` | **FAIL** |
| `d00` vs `d01` (`02_face/face_fitted.glb`) | `MOPPET_DETERMINISTIC=1` | **`0.000000`** | **`0.000000`** | `3` | `0.007°` | `0` | **`True`** | `False` | **PASS** |
| `d00` vs `d01` (`03_skin/skin_baked.glb`) | `MOPPET_DETERMINISTIC=1` | **`0.000000`** | **`0.000000`** | `0` | `0.000002°` | `0` | **`True`** | `False` | **PASS** |

- **Key conclusion:** With `MOPPET_DETERMINISTIC=1` (now the default in `tools/v4/build_candidate.py`), two independent GPU rebuilds (`d00` and `d01`) are **exact (`0.000 mm` position & morph drift, `0` normal/UV/weight drift, `0` tangent handedness flips, byte-identical baked textures)** across both `02_face/face_fitted.glb` and `03_skin/skin_baked.glb`. Without `MOPPET_DETERMINISTIC=1`, `fit_face` and downstream beard/skin outputs drift dramatically (`16.77 mm` in face_fitted, `158.72 mm` in skin_baked) and are refused silent cache reuse by `dag_service.py`.
- **Full cold build scope note:** Full end-to-end regeneration from raw development images through runtime LODs (`ingest → base → face → skin → lod_package`) remains a separate A11 integration requirement; A01 verifies cache integrity (`CB-18`), license routing, golden-asset isolation, and `fit_face → skin` deterministic reproducibility.

---

## 4. Owner Decision — Two Face-Fit Pipes (`standard` | `deterministic`)

- Per the human's decision (`003863b` / README "Pipes"), both face-fit pipes are kept side by side with no global default chosen yet (final choice awaits Workbench render review of Vela Marr and Rex Thorbo from each):
  - `moppet build --pipe standard|deterministic` (`moppet.pipeline.set_fit_pipe`, CLI default `standard` matching historical golden builds).
  - `tools/v4/build_candidate.py --pipe standard|deterministic` (candidate default `deterministic` for comparable V4 rebuilds).
- `dag_service.py` keys every stage cache entry on **both** the resolved `fit_pipe` name and the runtime determinism env vars (`MOPPET_DETERMINISTIC`, `MOPPET_FIT_DEVICE`, `MOPPET_FIT_PIPE`, `CUBLAS_WORKSPACE_CONFIG`, `PYTHONHASHSEED`) plus `torch`/`torch_cuda` versions, and refuses silent cache reuse for stochastic stages running on the `standard` pipe.

---

## 5. Independent QA Reproduction Commands (for `codex`)

```powershell
# 1. Re-run A01 16-case cache integrity & determinism fault matrix + emit v4 evidence
.venv\Scripts\python.exe -m moppet.aaa2027.dag_service --verify-a01

# 2. Verify emitted A01 evidence record (hashes, profile SHA-256, schema, disposition)
.venv\Scripts\python.exe -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/A01

# 3. Run unit tests + Ruff on A01 & G13 modules
.venv\Scripts\python.exe -m pytest tests/unit/test_v4_a01_cache_integrity.py tests/unit/test_g13_dag_and_faults.py -v
.venv\Scripts\python.exe -m ruff check src/moppet/aaa2027/dag_service.py tests/unit/test_v4_a01_cache_integrity.py tests/unit/test_g13_dag_and_faults.py

# 4. Re-verify read-only GLB tolerance audit on c00/c01 vs d00/d01
.venv\Scripts\python.exe -c "from moppet.aaa2027.dag_service import compare_glb_reproducibility; import json; print(json.dumps(compare_glb_reproducibility('quality/aaa2027/v4/A02/candidates/d00_ni_v2_deterministic/03_skin/skin_baked.glb', 'quality/aaa2027/v4/A02/candidates/d01_ni_v2_deterministic/03_skin/skin_baked.glb'), indent=2))"
```

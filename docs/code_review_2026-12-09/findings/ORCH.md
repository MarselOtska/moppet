# Findings: ORCH

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `ORCH` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/ORCH.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
`cli.py` (Typer) and `mcp_server.py` (stdio MCP) both drive `MoppetProject` in `pipeline.py`. `build(from, to)` calls `run_stage` for each stage in `STAGES` in order. Nothing is skipped and nothing is fingerprinted: every call recomputes the stage, so the "deterministic cached stages" in the docstring do not exist. The only cache is an existence check on the Marigold `.npy` files inside ingest. Stage outputs go into fixed folders (`00_ingest` … `05_eval`). Later stages read files from earlier folders by fixed path, and `eval` takes the deepest GLB that exists on disk. The `base` stage asks the adapter registry for `mpfb2_hd_v1`, which launches Blender twice (`build_base_hd.py`, then `pose_arms.py`), patches the GLB extras and reuses a canonical landmark map. Then `eval` runs `eval/run_hygiene.py --in-place` as a subprocess (more Blender launches), then `solve_run_cameras`, then `run_evaluation`. The MCP tools edit `recipe.json` plus some sidecar JSON files and keep JSON-only undo/redo snapshots in `recipe_history/`. Builds run synchronously inside the MCP server process. `export/` holds the sidecar, LOD and engine-script generators. `mix/` and most of `species_registry` and `morph_bank` are used only by tests.

## Findings

### ORCH-1. `eval` scores whichever stage GLB exists on disk, even when it is stale from an earlier build
- category: bug
- severity: P0
- confidence: high (traced the code path; did not run it)
- location: `src/moppet/pipeline.py:135-161` (`run_stage`, eval branch); `pipeline.py:172-187` (`build`)
- anchor:
  ```
  blend = self.hair_dir / "character_final.blend"
  glb = self.hair_dir / "character_final.glb"
  if not glb.exists():
      blend = self.skin_dir / "skin_baked.blend"
  ```
- problem: `build` never invalidates the outputs of stages after `to_stage`. `SKILL.md` Checkpoint 1 tells the agent to call `moppet_build(from_stage="base", to_stage="fit_face")` and then `moppet_score`. On any project that has been built once, eval then renders and scores the old `04_hair/character_final.glb` from the previous face, and reports those metrics as the new fit. Hygiene also runs, because `04_hair/character_final.blend` exists. It cleans the new `02_face/face_fitted.npz` and promotes it next to the old hair blend, so the face npz and the hair blend no longer match. The same happens after `moppet_refine(..., rebuild_to="fit_face")` and after `moppet_undo`: undo restores only the recipe JSON and leaves the outputs. If a stage raises partway through, it leaves partial files, and a later `--from <next>` build reads them without any check.
- evidence: Read `pipeline.py` (no stamps, hashes or deletes anywhere). Read `mcp_server.py:826-900` (undo/redo only call `_restore_tracked_files`). `SKILL.md:17` gives the base→fit_face then score sequence.
- fix: At the end of every successful `run_stage`, write `<stage_dir>/_stamp.json` containing {stage, sha256 of the recipe section, sha256 of the upstream stamp files, code version}. Delete the stamp at the start of `run_stage`. In `build`, after the loop, delete the stamps of every stage after `to_stage`. In eval, walk hair → skin → face and take the deepest stage whose stamp exists and whose upstream hashes match the current stamps. Return `"stale_outputs"` from `moppet_undo`/`moppet_redo` when the restored recipe hash differs from the stamps. The same stamps let `build` skip a stage whose inputs are unchanged, which delivers the caching the docstring promises.
- impact: Removes silently wrong metrics and the face/hair mismatch from every checkpoint iteration. Skipping unchanged stages saves full stage runs on repeated builds.
- verify: Unit test with `run_stage` patched to touch the output files: build ingest→eval, then build base→fit_face, then run eval. Assert that `result["glb_path"]` ends with `face_fitted.glb`.
- risk: Older run folders have no stamps. Treat a missing stamp as "unknown, rebuild" rather than as an error.

### ORCH-2. Eval-time mesh hygiene rewrites stage outputs in place on every eval and ignores its own exit code
- category: bug
- severity: P1
- confidence: high
- location: `src/moppet/pipeline.py:144-148`; `eval/run_hygiene.py:506-599, 601-638`
- anchor:
  ```
  r = subprocess.run([_sys.executable, str(hyg), "--run-dir", str(self.root), "--in-place"], capture_output=True, text=True)
  print(f"[eval] mesh hygiene exit {r.returncode}"); ...write_text(r.stdout[-6000:] + r.stderr[-3000:]
  ```
- problem: The problem has five parts:
  1. The return code is only printed. A crash, or the verification failure exit `sys.exit(2)` at run_hygiene.py:637-638, still leads to `run_evaluation`, and `metrics.passed_gates` can be true for a mesh that fails the manifold, ROM or export checks.
  2. The subprocess has no `timeout`. It finds Blender through the hard-coded `BLENDER_EXE_DEFAULT` (run_hygiene.py:31), not `core.paths.find_blender`.
  3. Every eval, including each repeated `moppet_score`, re-cleans files that are already clean. That costs the `mesh_hygiene.py` Blender run plus the full verification: `EC.check_exports` (about 3 Blender launches plus node) and `BC.check_blendshapes(run_rom=True)` (a ROM Blender run with a 900 s timeout). Only a 9 KB log tail is kept, and `eval/make_deliverables.py:47` and `eval/run_all.py:110-124` run the same checks again.
  4. Disk: `04_hair/_hygiene_tmp/` keeps a second full copy of `character_final.blend`/`.glb`, the npz and the FBX/USD `export_check` outputs. The `.bak` files are written only `if dst.exists() and not bak.exists()`, so after any rebuild they hold the first build's data: stale backups that also take space.
  5. It overwrites `02_face/face_fitted.npz` after skin and hair were built from the uncleaned version. Later `refine skin` or `refine hair` runs then read the cleaned npz together with the uncleaned `face_fitted.blend` and `skin_baked.blend`, so output depends on whether eval has run before.
- evidence: Read `pipeline.py:144-148` and `run_hygiene.py:491-642`. Grep found `check_exports`/`check_blendshapes`/`check_mesh` in `make_deliverables.py` and `run_all.py`.
- fix:
  - Turn a non-zero return code into `gate_failures.append("mesh_hygiene_exit=<code>")` and set `passed_gates=False`. Pass these to `run_evaluation`, or patch `metrics.json` after it returns.
  - Add `timeout=` to the subprocess call and use `find_blender()` (export `MOPPET_BLENDER` into the child environment).
  - Call hygiene with `--no-verify`, or have `run_hygiene` write `verify.json` and fold it into the metrics instead of re-running the checks.
  - Skip hygiene when `04_hair/_hygiene_stamp.json` matches the sha256 of the input `character_final.blend` and `face_fitted.npz`.
  - Delete `_hygiene_tmp` after promotion. Refresh the `.bak` whenever the input hash changes, or drop backups entirely.
  - Best: run hygiene as the last step of the hair stage and write the cleaned npz to `04_hair/`, so `02_face` is never rewritten after its consumers have run.
- impact: Repeated evals save about 5 Blender launches (the ROM run alone has a 900 s budget). Each run saves one full extra copy of the final blend/GLB plus the export-check FBX/USD. Gate results become trustworthy.
- verify: Call `moppet_score` twice and check that the second call skips hygiene (time both). Inject a failing hygiene (stub script exiting 2) and assert `passed_gates == False`.
- risk: Gates that pass today may fail once hygiene failures are reported. That is intended. Do not touch `eval/thresholds.yaml`.

### ORCH-3. Morph and phenotype refinements are silent no-ops
- category: bug
- severity: P1
- confidence: high
- location: `src/moppet/mcp_server.py:399-432` (`moppet_refine_morphs`); `blender/build_base_hd.py:461-495`; `src/moppet/base/vitruvian_cc0_adapter.py:48-73`
- anchor:
  ```
  recipe.base = recipe.base.model_copy(update={"targets": merged_targets})
  ...
  if rebuild:
      out["build"] = proj.build(from_stage="fit_face", to_stage="eval")
  ```
- problem: The problem has four parts:
  1. `base.targets` is read only inside `build_base_hd.py` (line 495), during the base stage. `moppet_refine_morphs(rebuild=True)` rebuilds from `fit_face`, so the new weights never reach the mesh, yet the tool returns `"ok": true`.
  2. In `build_base_hd.py`, `params["phenotype"]` and `params["targets"]` are used only in the `else` branch. When `source_blend_path` is set, which the README Quick Start does with `--source-blend`, both are ignored, so `refine base` with phenotype or targets has no effect either.
  3. The `morph_preset.json` it writes, `{"morph_weights": {...}}`, is read by nothing. `morph_bank.load_preset_json` would return `{}` for it anyway, because it expects a `weights` key or a flat dict.
  4. The `moppet morphs` CLI lists Vitruvian L2/L3 names, but the default adapter applies MPFB target names, so the agent is given a namespace that the default build does not understand.

  Related: the Vitruvian adapter ignores `arms_down`, `arm_deg`, `fore_deg` and `stance_m` (grep found 0 hits in `build_vitruvian_cc0.py`, and `pose_arms.py` runs only in the MPFB adapter). Its rest pose therefore stays at the template pose, against the rule that rest pose = reference pose.
- evidence: Grep for `targets` (only `build_base_hd.py:495`, `build_vitruvian_cc0.py:714`, `mcp_server.py`). Grep for `morph_preset_path` (written only in `mcp_server.py`). Read `build_base_hd.py:452-517`.
- fix: In `moppet_refine_morphs`, rebuild from `"base"`. In `build_base_hd.py`'s source-blend branch, apply `params["targets"]`/phenotype through MPFB `TargetService` on the loaded basemesh, or raise when they are non-default together with a source blend. Remove `morph_preset_path` and the preset write, or make the writer use the `{"weights": ...}` format. Validate the requested names against the adapter's target list and return the unknown ones. Run `pose_arms.py` from the Vitruvian adapter too, or reject `arms_down=True` for it.
- impact: An agent's body-shape refinements actually change the character.
- verify: Run `refine base --set targets='{"<mpfb target>":0.8}'` with and without `source_blend_path` and compare the sha256 of `base_hd_head.npz` (it must change).
- risk: A base rebuild costs two Blender launches (see ORCH-5).

### ORCH-4. When ComfyUI has any job queued, ingest silently uses fallback normals/albedo and caches them for good
- category: quality-limit
- severity: P1
- confidence: high
- location: `src/moppet/core/gpu_guard.py:108-128` (`GpuGuard.acquire`); `src/moppet/pipeline.py:94-103`, `cli.py:74`, `mcp_server.py:351-360` (default `gpu_policy="fail_fast"`); consumer `src/moppet/stages/ingest.py:280, 311-316, 530-541`
- anchor:
  ```
  if self.policy == "fail_fast" or (time.monotonic() - t0) >= self.max_wait_s:
      raise GpuBusyError(f"GPU unavailable: {reason}")
  ...
  if np_f.exists() and ia_f.exists() and ir_f.exists():
      normal_path, iid_alb_path, iid_rgh_path = str(np_f), str(ia_f), str(ir_f)
  ```
- problem: On this shared 4090, any ComfyUI job that is running or pending, or less than 6 GB of free VRAM, makes `GpuGuard` raise. `_extract_marigold_or_fallback` catches every exception and returns the Sobel/Retinex CPU fallback, and ingest saves it as `normal.npy`/`iid_albedo.npy`. Later ingests see that the files exist and reuse the fallback forever. They do not emit the "used cpu fallback" warning (it is added only when recomputing), and the backend is not stored anywhere. Face fitting (Marigold normals term), skin de-lighting (albedo) and `normal_cosine_front` then run on low-quality signals with no indication. The MCP build tools do not expose `gpu_policy` at all.
- evidence: Read `gpu_guard.py`, `ingest.py:264-338` and `ingest.py:524-541`. The default `"fail_fast"` is set in pipeline, CLI and MCP.
- fix:
  - Make the default `gpu_policy="wait"` (with `max_wait_s` of about 600) in `pipeline.build`/`run_stage`, the CLI and the MCP tools, and add a `gpu_policy` parameter to `moppet_build`, `moppet_ingest` and `moppet_refine`.
  - Write the backend next to the arrays (`v_dir/"marigold_backend.txt"`). Reuse cached arrays only when that file says `marigold_v1_1_cuda`, or when `use_gpu_marigold=False`.
  - Record the backend on `ReferenceView` (new optional field) so eval can flag runs that used the fallback.
  - When `use_gpu_marigold=True` and the policy is not `force`, raise instead of falling back, unless the caller allows fallback explicitly.
- impact: Real Marigold normals/albedo whenever a GPU is available. Better fit and skin, and a trustworthy normal-cosine metric.
- verify: Patch `query_comfy_queue` to return (1,0), run ingest, then clear the patch and re-run. Assert that the backend file says `marigold_v1_1_cuda` the second time. Compare `normal_cosine_front` and `landmark_error_mm` before and after on one subject.
- risk: `wait` can block a build while ComfyUI is busy. Log the wait.

### ORCH-5. The base stage rebuilds an identical 100 MB base for every run, with two Blender launches, an uncompressed npz and a `.blend1` backup
- category: waste-disk
- severity: P1
- confidence: high (`.blend1` and the uncompressed npz confirmed from code; did not measure the per-file split)
- location: `src/moppet/base/mpfb2_hd_adapter.py:44-77` (`MPFB2HDAdapter.build`); `blender/pose_arms.py:101-127`; `blender/build_base_hd.py:668-692`
- anchor:
  ```
  run_blender_script("pose_arms.py", {"in_blend": str(blend_p), "out_blend": str(blend_p), "out_glb": str(glb_p), "npz_path": ...
  ...
  z["verts"] = (z["verts"] + dv).astype(z["verts"].dtype); np.savez(NPZ, **z)
  ```
- problem: Every new run directory re-runs `build_base_hd.py` (360 s timeout) and then `pose_arms.py` (300 s timeout) for the same `BaseParams`. Measured on disk: 60 runs have byte-identical `base_hd_head.npz`, at about 100 MB per `01_base` × 157 runs, roughly 15 GB. Inside one build:
  1. `build_base_hd` writes the npz with `savez_compressed` (dense `morph_deltas` of shape (K, 53514, 3), mostly zeros), and `pose_arms` rewrites it with uncompressed `np.savez`.
  2. `pose_arms` saves the blend in place, so Blender's save-versions setting leaves `base_hd.blend1`.
  3. The GLB is exported twice (`build_base_hd.py:677`, then `pose_arms.py:126`), and then rewritten a third time in Python by `patch_glb_moppet_materials`.
  4. `pose_arms.bake` loops per vertex in Python over every shape key: `for kb in sk.key_blocks: for i, p in enumerate(kb.data): p.co = p.co + d[i]`.
- evidence: Read the adapter, `pose_arms.py:91-131` and `build_base_hd.py:414-449, 668-692`. Grep for `save_as_mainfile` in `blender/`.
- fix:
  - In `pose_arms.py`, use `np.savez_compressed`. Set `bpy.context.preferences.filepaths.save_version = 0` before saving, or have the adapter unlink `base_hd.blend1` afterwards. Replace the per-vertex loops with `foreach_get`/`foreach_set` on `co`.
  - Pass `skip_glb=True` to `build_base_hd.py` when `arms_down` is set, so only `pose_arms` exports. Better: run `pose_arms` inside `build_base_hd.py` so there is one Blender launch and one save.
  - Add a base cache. Key it on sha256(`json.dumps(params.model_dump(), sort_keys=True)` + bytes of `build_base_hd.py`, `pose_arms.py` + the source blend's size/mtime + the Blender version). Store it under `<repo>/out/_cache/base/<key>/` and hard-link (`os.link`, same NTFS volume) the files into `01_base`. Rewrite the manifest paths to the run's `01_base`. Other code reads `01_base/base_hd_head.npz` by fixed relative path (`run_hygiene.py:515`, `cam_solve.py:58`), so links are required rather than redirected paths.
- impact: The npz shrinks back to its compressed size, the duplicate `.blend1` disappears, and one Blender launch plus one GLB export go away per base build. Cache hits skip the base stage entirely (two Blender runs). Disk drops by roughly 100 MB per new run with the same base params.
- verify: Compare the sha256 of `base_hd_head.npz` arrays (not the file bytes) and the `glb_stats` output before and after. Check that `01_base` holds no `.blend1`. Time the base stage.
- risk: Hard-linked files must never be written in place. Only `pose_arms` writes them, and it runs before caching. Results do not change numerically if the cache key is complete.

### ORCH-6. Ingest is recomputed per run directory, with no content-keyed reuse across runs of the same references
- category: waste-time
- severity: P2
- confidence: medium (on-disk duplication measured by the caller; per-view costs not timed; file sizes estimated from the full-resolution float32 arrays)
- location: `src/moppet/pipeline.py:96-104`; `src/moppet/stages/ingest.py:460-541`
- anchor:
  ```
  audit = run_ingest(
      recipe.refs_dir,
      self.ingest_dir,
  ```
- problem: Each run directory re-detects landmarks, segments, refines the matte (DINOv2 + GrabCut), computes Gabor fields and runs Marigold for every view, even when `refs_dir` is the same folder another run already processed. The per-view `normal.npy` and `iid_albedo.npy` are full-resolution H×W×3 float32 arrays (`iid_roughness.npy` is H×W) stored uncompressed (`np.save`).
- evidence: Read `pipeline.py` and `ingest.py:455-541`. The only reuse is the `np_f.exists()` check inside the same `v_dir`.
- fix: Key a shared cache on sha256(image bytes) + ingest code version + `use_gpu_marigold`/backend. Store it under `<repo>/out/_cache/ingest/<sha>/` and hard-link the per-view folder into `00_ingest/<view>`. Store normal and albedo as float16 (or 16-bit PNG) to halve or quarter their size. Combine with the backend key from ORCH-4.
- impact: Removes repeated GPU Marigold runs and DINOv2 loads per run. Normals/albedo take 2-4x less disk.
- verify: Run ingest twice into two run dirs on the same refs and assert the second call does no Marigold work (time it). Compare `audit.json` for equality.
- risk: float16 storage changes values slightly. Compare `normal_cosine_front` and `landmark_error_mm` before and after.

### ORCH-7. The MCP server's stdio stream gets corrupted by `print()` calls, and long builds run inside the server process
- category: bug
- severity: P1
- confidence: high on stdout contamination (MCP stdio rule: stdout carries only JSON-RPC); medium on client timeouts (depends on the client)
- location: `src/moppet/mcp_server.py:350-391, 903-904`; prints at `pipeline.py:148,153`, `stages/hair_fit.py:217,259`, `fit3d/cam_solve.py:1115…` (44 `print(` sites in 14 files)
- anchor:
  ```
  def main() -> None:
      mcp.run()
  ```
- problem: `mcp.run()` defaults to the stdio transport. Every `print()` on the build path writes plain text into the JSON-RPC stream (for example `[eval] mesh hygiene exit …`, `[hair] auto archetype=…`, `[cam_solve] seed pair …`), and clients may fail to parse it or drop the connection. Builds also run synchronously in the server process for minutes (several Blender launches with 120-900 s timeouts). The server keeps the CUDA context and the PyTorch caching allocator across tools, so it holds VRAM on the GPU shared with ComfyUI for its whole lifetime.
- evidence: Read `mcp_server.py` in full and grepped `print(` counts in `src/moppet`.
- fix: Minimal: wrap every tool body in `with contextlib.redirect_stdout(sys.stderr):` (a decorator applied to all `@mcp.tool()` functions). Better: run `moppet_ingest`, `moppet_build`, `moppet_refine` and `moppet_score` as a subprocess (`python -m moppet.cli build …`) with stdout/stderr going to `<project>/logs/<ts>.log`, and add `moppet_job_status(project_dir)` so builds run as jobs the agent polls. This also frees VRAM when each job exits.
- impact: The MCP session no longer breaks mid-build. No VRAM stays resident between jobs.
- verify: Start `moppet-mcp` under an MCP client, run `moppet_score` on a finished project, and confirm no protocol errors. Check `nvidia-smi` after the job finishes.
- risk: Subprocess jobs change the tool's return timing. Update `SKILL.md` to poll.

### ORCH-8. `moppet export-lod` always crashes, and the generated auto-setup scripts look for files where they are not written
- category: bug
- severity: P2
- confidence: high
- location: `src/moppet/cli.py:238-244`; `src/moppet/mcp_server.py:806-809`; `src/moppet/export/engine_autosetup.py:176-185, 722-742`
- anchor:
  ```
  species_tier=recipe.base.species_tier,
  ...
  scripts = generate_all_autosetup_scripts(sidecar, out_dir / "autosetup") if autosetup else {}
  ```
- problem: `BaseParams` (schema.py:131-159) has no `species_tier` field, so pydantic raises `AttributeError` and the CLI command never works. Even with that fixed, the scripts would still fail:
  - No caller passes `glb_path`, so every script looks for `<recipe.name>.glb` next to itself. In the CLI case they live in `06_deliver/autosetup/`, but `deliver` writes `06_deliver/character.glb`. In the MCP case, `07_export/<role>/` contains only an npz and the sidecar.
  - The Blender script reads `base_dir / "character.moppet.json"`, but the CLI writes the sidecar one folder up, so `setup_moppet_character()` raises `FileNotFoundError`.
  - The UE5 script skips the import silently (`if g_path.exists()`).
- evidence: Read `schema.py` `BaseParams`, `cli.py:224-250`, `engine_autosetup.py` and `make_deliverables.py:44-45` (`character.glb`).
- fix: Use `species_tier=getattr(recipe.base, "species_tier", "humanoid_hd_v2")`, or add `species_tier: Literal[...] = "humanoid_hd_v2"` to `BaseParams`. In the CLI, write the scripts into `out_dir` (next to the sidecar) and pass `glb_path="character.glb"`. In MCP `moppet_export_lod`, pass `glb_path=str(proj.hair_dir / "character_final.glb")` (absolute).
- impact: The export command works, and the engine scripts import the actual character.
- verify: Run `moppet export-lod <run>` on a finished run, then run `blender -b --python 06_deliver/autosetup_blender.py` and check that the mesh imports.
- risk: None beyond the output file location.

### ORCH-9. Several MCP tools write state or compute results that nothing in the pipeline uses
- category: dead-code
- severity: P2
- confidence: high (grep across src, blender, eval, web)
- location: `src/moppet/mcp_server.py:435-493, 548-611, 614-681, 684-715`; `schema.py:195-198, 256`
- anchor:
  ```
  cfg_path = proj.face_dir / "sculpt_cycles_config.json"
  ...
  recipe.face = recipe.face.model_copy(update={"enable_sculpt_cycles": True})
  ```
- problem: These tools report `"ok": true`, but no stage reads what they write:
  - `moppet_sculpt_cycles` writes `sculpt_cycles_config.json` and `enable_sculpt_cycles`, which nothing reads. `run_sculpt_cycles` exists twice, in `fit3d/sculpt_cycles.py` and `stages/sculpt_cycles.py`, and is called only from tests.
  - `moppet_refine_bezier_pins` writes `bezier_pins_path` and `moppet_set_expression` writes `expression_state.json`; nothing reads either.
  - `moppet_set_hair_style_and_dye`: the `root_color`/`tip_color` in `hair_dye_override.json` are never read, and the `dye_*` recipe fields are read only by the export sidecar and engine scripts (engine_autosetup.py:114-121, 369-372), never by the hair atlas or GLB.
  - `moppet_fit_wardrobe` runs the full conform and body cull, then throws away the garment meshes and the culled face list. It keeps only counts in `wardrobe_spec.json`, which nothing reads.
  - `HairParams.export_groom_curves` and `FaceFitParams.enable_auto_rerig` have no reader.
- evidence: Grep for `morph_preset|bezier_pins|sculpt_cycles|expression_state|hair_dye_override|auto_rerig|wardrobe_spec|export_groom_curves|run_sculpt_cycles`. The only hits are in `mcp_server.py`, `schema.py`, the two sculpt modules and tests.
- fix: Either wire each tool into its stage (for example, `refine_face` reads `bezier_pins_path`, hair_fit applies the dye to the atlas, and fit_wardrobe saves `06_wardrobe/<garment>.npz` and a GLB), or remove the tools, their `_TRACKED_STATE_FILES` entries and the schema fields. Old `recipe.json` files still load, because pydantic ignores extra keys by default. Until a tool is wired, return `"applied_to_build": false`. Delete one of the two `sculpt_cycles` modules.
- impact: Agents stop iterating on parameters that do nothing. Wardrobe CPU work is either saved or made useful.
- verify: Grep again after the change. MCP unit tests in `tests/unit/test_phase4_wardrobe_lod_passes_and_mcp.py` must be updated alongside.
- risk: Tests call these tools by name (`test_phase4…:480-600`).

### ORCH-10. MCP export, wardrobe and render tools run on a bare npz or on a synthetic proxy, and still report `ok`
- category: quality-limit
- severity: P2
- confidence: high
- location: `src/moppet/mcp_server.py:157-179` (`_load_project_mesh`), `755-778` (`moppet_export_lod`)
- anchor:
  ```
  verts, faces = _make_procedural_preview_humanoid()
  return verts, faces, "synthetic_preview_humanoid"
  ...
  lods = bake_role_lods(verts, faces, roles=(role_key,))
  ```
- problem: The loader prefers `02_face/face_fitted.npz` / `01_base/base_hd_head.npz`, which hold the body only: no eyes, lashes, hair or wardrobe. `bake_role_lods` is called without `uvs`, `joint_indices`, `joint_weights` or `protect_weights`, so the LOD npz has no UVs or skin weights and cannot be used as a game asset. The "hero" target is `min(n_f, 115000)` = all 107,024 faces, so the QEM call does nothing. On a project with no mesh yet, every tool (export, wardrobe, render_pass) silently runs on a 24×24 procedural humanoid and returns `"ok": true`. The only trace is `mesh_source`.
- evidence: Read `mcp_server.py:157-238, 755-822` and `lod_baker.py:152-231`.
- fix: Raise when no fitted mesh exists. Load `04_hair/character_final.glb`, using `mesh_io.read_glb` or trimesh with the scene graph applied, and pass its UVs and joints/weights to `bake_role_lods`. Pass `protect_weights` from `manifest.region_masks` (eyes/lips/ears). Skip QEM when `target >= n_f`.
- impact: LOD exports become usable assets instead of untextured body shells.
- verify: Run export_lod with role="crowd" on a finished run and assert the npz contains `uvs` and `joint_weights`, and that `triangle_count` is inside the budget.
- risk: GLB parsing adds a dependency (trimesh is already in the `gpu` extra).

### ORCH-11. Large modules and functions that only tests use
- category: dead-code
- severity: P3
- confidence: high (grep across src, blender, eval, web, tests)
- location: `src/moppet/mix/mixer.py:1-512` (whole module); `src/moppet/base/species_registry.py:158-369` (`resolve_tier`, `build_autorig_skeleton_template`, `_build_*_seed`); `src/moppet/export/lod_baker.py:234-264, 400-499, 502-558, 601-722`; `src/moppet/base/morph_bank.py:296-320, 393-422, 494-610`
- anchor: `def reduce_skeleton_lod(` / `def export_hair_groom_abc(` / `class ActorMixer:`
- problem: The production code never imports the following:
  - `moppet.mix`: grep for `ActorMixer|apply_delta_mush|stabilize_neck_seam|CharacterProfile|moppet\.mix` finds only `mix/` itself and tests.
  - The species skeleton seeds (only tests and listing). Three of the four species tiers name adapters (`stylized_humanoid_cc0`, `quadruped_cc0`, `custom_species_autorig`) that are not registered in `DEFAULT_REGISTRY`.
  - `bake_lod_chain`, `export_hair_groom_usda`, `reduce_skeleton_lod`, `pack_single_uv_atlas`, `apply_subd_volume_compensation`: tests only.
  - `export_hair_groom_abc`: no caller at all.
  - `MorphBank.apply_morphs`/`get_dense_delta`/presets: used only by `fit3d/bezier_pin_fit.py` and `fit3d/body_regressor.py`, which grep shows nothing imports.
- evidence: The greps listed above. The `export/__init__.py` re-exports are the only other hits.
- fix: Delete these, or move them to an `experimental/` package together with their tests. Keep `classify_morph_category` and `discover_vitruvian_morphs` (used by the CLI `morphs` command).
- impact: Roughly 1,000 fewer lines to maintain. No runtime change.
- verify: `pytest tests/unit` after removing the matching tests, then grep again.
- risk: Workbench or external scripts might import these. The `web` grep found no hits.

### ORCH-12. Dependencies and docs do not match the code
- category: quality-limit
- severity: P3
- confidence: high
- location: `pyproject.toml:12-31`; `src/moppet/pipeline.py:23-26` → `stages/refine_face.py:13`; `src/moppet/base/vitruvian_cc0_adapter.py:5`; `README.md:26`
- anchor: `from moppet.stages.refine_face import run_fit_face` (pipeline import time) / `import torch` (refine_face.py:13)
- problem: `torch` is an optional `gpu` extra, but `cli.py` and `mcp_server.py` import `pipeline`, which imports `refine_face` and `matte`, which import torch at module level. Even `moppet doctor` therefore fails on a base install. `mediapipe` sits in the extra but is core to ingest. `onnxruntime` and `sam2` are imported lazily and are not declared anywhere. The Vitruvian docstring promises a `--base-adapter vitruvian_cc0_v1` flag that the CLI does not have (the adapter is chosen only through `refine base --set adapter=…`). The README Quick Start example passes `--source-blend`, which per ORCH-3 makes phenotype and targets refinements ineffective.
- evidence: Read `pyproject.toml`, the `cli.py` imports and the import grep across `src/moppet`.
- fix: Move `torch`, `diffusers`, `transformers` and `mediapipe` into `dependencies` (they are required in practice), or import `pipeline` lazily inside the CLI commands. Add an `extras` entry for `onnxruntime`. Add `--adapter` to `moppet init`, or fix the docstring. Note the source-blend limitation in the README.
- impact: A clean install works, and agents are not sent to flags that do not exist.
- verify: `pip install -e .` in a fresh venv, then `python -m moppet.cli doctor`.
- risk: None.

## Checked and found sound
- Undo/redo snapshots copy only seven small JSON sidecars into `recipe_history/`. No large folders are copied. The redo branch is truncated correctly on a new edit.
- `blender_runner.run_blender_script` uses `--python-exit-code 1`, checks the return code and lets `TimeoutExpired` propagate, so script exceptions are not swallowed.
- `build_base_landmark_map` reuses the canonical map when vertex and face counts match, which avoids a Blender render plus MediaPipe for the default topology.
- `mesh_io.write_glb` pads chunks to 4 bytes and computes the total length correctly. `embed_image_in_glb` updates `buffers[0].byteLength`.
- `cli render-passes` converts glTF Y-up to Z-up as (x, −z, y), the correct inverse of Blender's export.
- `rust_accel.load_rust_lib` caches the handle once, prefers release over debug, and checks the ABI version.
- `MorphBank.discover_vitruvian_morphs` reads the vertex count through an mmap header and loads deltas lazily.
- `GpuGuard.release` runs `gc.collect()`, `empty_cache` and `ipc_collect` after every guarded block.

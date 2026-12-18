# Verdicts: ORCH

> **Validator verdicts (2026-12-09)** on `../findings/ORCH.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

ORCH-1 — PARTLY — severity P1 (reviewer said P0)
evidence: pipeline.py:136-138 `glb = self.hair_dir / "character_final.glb"` / `if not glb.exists():`. blender/mesh_hygiene.py:1690-1695 writes the clean npz verts into the old blend: `body.data.vertices.foreach_set("co", V_clean...)`.
correction: Eval scores a stale GLB, but the reviewer gets the mismatch wrong. Hygiene rewrites the old hair blend's body with the new cleaned fit, so the body and the npz do match. What eval scores is a hybrid: new body geometry with the old hair cards, eyes, lashes and textures. body_cam.solve_run_cameras (line 92) picks its GLB with the same deepest-first logic. This only happens on projects that already have 04_hair outputs; the first Checkpoint 1 is correct. The fix must also gate hygiene on the hair stamp, not just on the blend existing.

ORCH-2 — PARTLY — severity P1 (reviewer said P1)
evidence: run_hygiene.py:551 `blender_exe = os.environ.get("MOPPET_BLENDER", str(BLENDER_EXE_DEFAULT))`; score.py:305-311 checks only bones, morphs and hair triangles.
correction: Blender is found through MOPPET_BLENDER first and the hard-coded path only as a fallback. Every other part checks out: the exit code is only printed, there is no timeout, the checks are re-run on every eval, `.bak` is written once, and 02_face is rewritten after its consumers ran. Using `--no-verify` means the gates would never contain manifold, export or ROM results at all, so fold `bs_report`/verify into the metrics rather than drop it.

ORCH-3 — PARTLY — severity P2 (reviewer said P1)
evidence: mcp_server.py:403 `rebuild: bool = False`; :353 `from_stage: str = "base"` (moppet_build).
correction: The weights stay in recipe.base.targets, and the next default `moppet_build` (which starts at base) applies them. Only the rebuild=True path, which starts at fit_face, drops them. Parts 2-4 are confirmed: source_blend ignores targets and phenotype, `{"morph_weights":…}` loads as `{}`, and the CLI lists Vitruvian names. The Vitruvian adapter ignores arms_down/arm_deg/fore_deg/stance_m (0 hits). The fix itself is sound.

ORCH-4 — PARTLY — severity P2 (reviewer said P1)
evidence: ingest.py:540-541 `if m_backend != "marigold_v1_1_cuda": warnings.append(...)`; gpu_guard.py:67-68 returns (0,0) when ComfyUI is unreachable.
correction: The first ingest does record the fallback in audit.warnings, so "no indication" holds only for later re-ingests. The trigger needs ComfyUI to be running with a job, or less than 6 GB of free VRAM. The `--cpu-only` flag also leaves fallback arrays cached. The proposed "raise instead of falling back" must exempt machines without CUDA. With `wait`, the guard still raises after max_wait, so it still falls back.

ORCH-5 — PARTLY — severity P2 (reviewer said P1)
evidence: pose_arms.py:105 `np.savez(NPZ, **z)`; :110 `for i, p in enumerate(kb.data): p.co = p.co + d[i]`; build_base_hd.py:440 `np.savez_compressed`.
correction: The code claims are confirmed: two launches, three GLB writes, the in-place save on user prefs, and the per-vertex loops. The disk figures (60/157 runs, 15 GB, 53514 verts) were not verifiable by reading (NEEDS-RUN: hash the npz files in runs/). `skip_glb` does not exist in build_base_hd.py, so it would have to be added. patch_glb_moppet_materials also writes base_hd.glb, so it must also run before caching. The cache key must include the MPFB extension and asset version.

ORCH-6 — PARTLY — severity P3 (reviewer said P2)
evidence: ingest.py:472 `np.save(lm_path, lm_pts)`; :537-539 uncompressed `np.save`.
correction: The claims are true, but ingest normally runs once per project: MCP builds start at base. The fix "hard-link the per-view folder" cannot work, because NTFS cannot hard-link directories. Link per file or use a junction instead.

ORCH-7 — PARTLY — severity P1 (reviewer said P1)
evidence: hair_fit.py:256 `log=print)` → hair_sil_fit.py:70/115; matte.py:26 `_MODEL = AutoModel.from_pretrained(...).eval().to(dev)`.
correction: `cam_solve` is never called from src, so "[cam_solve] seed pair" is not on the build path. The VRAM held between calls is mainly DINOv2-large, which stays resident in the global `_MODEL`; GpuGuard empties the caching allocator. The redirect_stdout fix is sound.

ORCH-8 — CONFIRMED — severity P2 (reviewer said P2)
evidence: cli.py:242 `species_tier=recipe.base.species_tier,`; schema.py:131-159 BaseParams has no such field (only the manifest, line 59).
correction: The Blender script also skips the GLB import silently (`if g_path.exists()`, line 184). In the MCP case the sidecar sits beside the scripts, so only the GLB is missing there.

ORCH-9 — PARTLY — severity P2 (reviewer said P2)
evidence: stages/sculpt_cycles.py:547 `def run_sculpt_cycle_arrays(`; fit3d/sculpt_cycles.py:278 `def run_sculpt_cycles(`.
correction: These are two different functions, not one `run_sculpt_cycles` duplicated; both are reached only from tests. All the other "no reader" claims hold, and Workbench/src has no readers either. hair_fit.py:339-348 emits no dye extras, so the viewer's dye uniforms stay at 0.

ORCH-10 — CONFIRMED — severity P2 (reviewer said P2)
evidence: lod_baker.py:200-201 `midpoint = (b_lo + b_hi) // 2` / `target = min(n_f, midpoint)`; mcp_server.py:770 `bake_role_lods(verts, faces, roles=(role_key,))`.
correction: The figure of 107,024 faces is NEEDS-RUN (read `faces.shape` of face_fitted.npz). The proposed "raise when no mesh" breaks the MCP tests that rely on the synthetic proxy. `head_fitted.npz` and `body_mesh.npz` are never written by anything.

ORCH-11 — CONFIRMED — severity P3 (reviewer said P3)
evidence: species_registry.py:77 `adapter_id="stylized_humanoid_cc0",`; grep finds bezier_pin_fit and body_regressor imported by nothing.
correction: none

ORCH-12 — PARTLY — severity P3 (reviewer said P3)
evidence: ingest.py:499 `from moppet.stages.matte import refine_foreground` (lazy, inside try); refine_face.py:13 `import torch`.
correction: matte is not imported when pipeline is imported. refine_face's top-level torch import alone is enough to break `moppet doctor` and the MCP import on a base install. The rest is confirmed.

Additional
(a) `moppet_score` calls `proj.run_stage("eval")`, which runs eval only: the hygiene subprocess (if 04_hair/character_final.blend exists), then solve_run_cameras, then run_evaluation on the deepest existing GLB. `build(to_stage="eval")` runs every stage from from_stage through eval and finishes with the same eval branch. SKILL.md:17: "1. Call `moppet_build(project_dir, from_stage="base", to_stage="fit_face")` then `moppet_score(project_dir)`." Yes: on a project built earlier, eval picks 04_hair/character_final.glb, which is left over and, after hygiene, a hybrid.
(b) Yes, `BaseParams` has no `species_tier` field (schema.py:131-159). Pydantic v2 raises AttributeError, and nothing in export_lod_cmd or Typer catches it.
(c) mcp_server.py:904 `mcp.run()` takes the SDK's default transport, which is stdio (I could not confirm this in the SDK source, because .venv was off limits). Three print sites that run in a default base→eval build: pipeline.py:148 `print(f"[eval] mesh hygiene exit ...")`; hair_fit.py:256 `log=print` → hair_sil_fit.py:70/115; body_cam.py:66 `log(f"body camera {kind}: ...")` (log=print, called from eval).
(d) Nothing fingerprints its inputs. What I found: Marigold's `np_f.exists()` (ingest.py:530); landmark_map.py:234-239 reuses the canonical map when the topology matches (a fixed asset, not an inputs check); the in-process DINOv2 model caches in matte.py:16-27 and cam_solve.py:37-48; run_hygiene's `--reuse-npz` (the pipeline never passes it). The `blend_p.exists()` and `out_glb.exists()` checks only gate post-processing; they skip nothing.

Further defects:
1. eval/run_hygiene.py:593-597 then 637-638: `shutil.copy2(src, dst)` … `sys.exit(2)`. With --in-place, cleaned files are promoted before verification, so a failing result has already overwritten the originals. Fix: verify inside _hygiene_tmp and promote only when the checks pass.
2. eval/make_deliverables.py:25: `cams = json.load(open(run / "05_eval/cameras_all.json"))`, which has no fallback. The pipeline swallows a failure of solve_run_cameras (pipeline.py:152-153), so `moppet deliver` then crashes. Fix: fall back to 02_face/cameras.json, as run_all.py:60 does.
3. matte.py:26: `_MODEL = AutoModel.from_pretrained(_MODEL_ID, ...).eval().to(dev)`. DINOv2-large stays on the shared GPU for the life of the MCP process, outside GpuGuard. Fix: load it inside a GpuGuard block and delete it, or move it to CPU after refine_foreground.

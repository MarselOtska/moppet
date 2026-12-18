# moppet code review: run lean, produce better outputs

| | |
|---|---|
| Date | 2026-12-09 |
| Scope | The whole `model-workflow/moppet` folder: `src/moppet`, `blender/`, `eval/`, `rust/moppet_core/src`, `web/`, `tests/`, `skills/` and the docs (169 source files, about 60,000 lines), plus the generated output in `out/` and `runs/` as evidence |
| Request | Find optimisations so the pipeline runs lean, and find what makes its output worse than it should be. Change no code. Write a report another agent can execute. |
| Reader | A coding agent that will carry out the work items in section 3 |
| Method | 13 read-only reviewers, one per subsystem. Then 12 independent validators, each told to try to refute one reviewer's findings. Then measurements on the files on disk. What did not survive is in section 5. |
| Not done | The review did not run the pipeline, the tests, Blender or cargo, because other agents were using the GPU and editing the tree at the time. Nothing here was timed by the review; times come from file timestamps and logs. |

**Contents:** 0 Read this first · 1 Summary · 2 Where the time, the disk and the quality go · 3 Work items (3.1 index; 3.2 to 3.7, phases 0 to 5) · 4 Decisions for the owner · 5 Findings rejected or corrected · 6 Evidence appendix (A measurements, B method, C probe source) · 7 Coverage

## 0. Read this first

### 0.1 State of the tree

- **There is no version control.** Nothing can be diffed or rolled back. Do W-001 before any other change, with W-005 just before its first commit.
- **The tree was being edited by other agents during the review.** Line numbers are as of 2026-12-09 and will drift. Every work item quotes an *anchor*, a verbatim snippet of the code it concerns. Find the code by the anchor. If the anchor is gone, re-check the finding against the current code before you change anything.
- **Supporting notes** are in `docs/code_review_2026-12-09/`:
  - `findings/<AREA>.md` holds each reviewer's full notes (anchors, proposed fixes, verify steps). These are **not validated**.
  - `verdicts/<AREA>.md` holds the validator's verdict and corrections for each finding in that area.
  - Order of authority: this file, then the verdict, then the finding. Section 5 lists reviewer fixes that must **not** be applied as written.
- Areas: `ORCH` (pipeline, CLI, MCP), `INGEST` (ingest and pipeline scoring), `CAM` (camera and body fits), `FIT` (dense fits), `FACE` (face fit), `SKIN`, `HAIR`, `RIG` (rig, animation, wardrobe), `RUST`, `BLENDER` (Blender scripts and mesh hygiene), `EVAL` (acceptance harness), `XCUT` (cross-cutting: dead code, duplication, web shader), `CONV` (workspace conventions). There is no `verdicts/CONV.md`; those five findings were checked directly (see W-432).

### 0.2 Rules no fix may break

From `moppet_brief.md`, `GOAL.md` and the workspace `CLAUDE.md`:

1. `eval/thresholds.yaml` is never edited or relaxed. It must equal the brief (`python eval/check_thresholds.py`). Several items below make a check stricter or a metric more honest. If a number then misses its threshold, report it with evidence. Do not touch the threshold.
2. Topology never changes, and UVs stay within the shared layout.
3. One mesh must pass every view: no image cards, no view-dependent geometry, no per-view deformation.
4. Only commercially usable models, data and dependencies, logged in `LICENSES.md`. Ask the owner before adding a dependency.
5. Synthesized views are weak supervision only. Real pixels always win.
6. The ground-truth test meshes are never used for tuning.
7. The mesh must be manifold with no self-intersections. Every blendshape and the range-of-motion pose set must run without lips, eyelids or joints interpenetrating.
8. Workspace conventions: Z up, metres, front −Y, left +X, standing on z = 0, one part per moving thing with `COMPONENT__MATERIAL` names, rest pose = reference pose = bind pose.
9. Before reporting a model as done, look at it close up in the Workbench viewer and with `forma-directed/workflow/lit_review.py`.
10. `web/moppet-materials.js` and `Workbench/src/shell/moppet-materials.js` must stay byte-identical (a unit test asserts it). Work on the Workbench follows `Workbench/CLAUDE.md`.
11. Do not delete anything under `out/` or `runs/` without the owner's go-ahead (decision D8).

### 0.3 How to execute

1. Do Phase 0 (W-001 to W-005) first. Without it you cannot prove that a "same output" change really left the output the same.
2. Then work in phase order. Inside a phase, take items in the order of the index in section 3.1, and honour each item's **Depends on**.
3. One work item per commit. Start the commit message with the item id.
4. Before each item, find the anchor again and read the surrounding code. The findings were validated by reading, on a moving tree.
5. After each item, run its **Accept** check and the standard checks in 0.5.
6. Where an item waits for a decision (D1 to D11; section 4 says what each one blocks), stop and ask the owner. Carry on with the items that do not depend on the answer.
7. When an item is graded **R**, do its measurement first. If the measurement shows no effect, record that and skip the change.

### 0.4 How to read a work item

`### W-nnn · Px · [tag] · title`

- **Priority.** P0: do first, everything else depends on it. P1: wrong or missing output, an untrustworthy number, or a large waste, on the default path. P2: real but smaller, or off the default path. P3: cleanup.
- **Tag.**
  - `[same-output]`: the change must leave every artifact identical. Prove it with a hash or `np.allclose`.
  - `[changes-output]`: the change is meant to alter the asset or a metric. Record before and after, and look at the result (rule 9).
  - `[stricter-check]`: the change makes a check more honest. A PASS may become a FAIL. Report it (rule 1).
- **Grade** of the evidence.
  - **M**: measured by the review on files on disk.
  - **V**: read in the code by a reviewer and confirmed by an independent validator.
  - **R**: the mechanism is confirmed, but its size needs a run.
- **Source** names the reviewer findings merged into the item, for example `SKIN-3`. Look them up in `findings/SKIN.md` and `verdicts/SKIN.md`.
- Some items are tables of smaller changes. Each row is then one change with its own anchor; in W-442 each row also has its own tag.

### 0.5 Commands

All from the `moppet` folder, with the project's own interpreter `.venv\Scripts\python.exe`.

| Purpose | Command |
|---|---|
| Environment report | `moppet doctor` |
| New project | `moppet init <project_dir> <refs_dir> --name <name>` |
| Build | `moppet build <project_dir> --from <stage> --to <stage>` with stages `ingest`, `base`, `fit_face`, `skin`, `hair`, `eval`. `--gpu-policy` defaults to `fail_fast`. |
| Deliverables | `moppet deliver <project_dir> [--out <dir>] [--frames 24]` |
| Mesh hygiene alone | `python eval/run_hygiene.py --run-dir <project_dir> [--out <dir>] [--in-place] [--reuse-npz] [--skip-rom] [--no-verify]` |
| Acceptance table | `python eval/run_all.py [--prefix N1_full_] [--asset <glb>] [--skip-rom]` |
| Threshold file check | `python eval/check_thresholds.py` |
| Unit tests | `python -m pytest tests/unit -q` (`pyproject.toml` sets `testpaths = ["tests"]` and one marker, `gpu`) |

A reference set to build from: `eval/synthetic/subj_1001/refs` (33 views; 32 existing run folders already point at it).

Standard checks after every item: the unit tests; `eval/glb_probe.py` (W-004) on the baseline project, compared with the stored baseline; for `[changes-output]` items also `05_eval/metrics.json` before and after and a look at the asset.

The shared RTX 4090 also serves ComfyUI. A build that starts while ComfyUI is busy silently produces worse inputs today (W-110). Until that item is done, check `moppet doctor` (`comfy_busy`, `vram_free_mb`) before every baseline or comparison build.

## 1. Summary

The review produced 166 findings, 161 independent verdicts on them, and 82 work items: 3 at P0, 22 at P1, 37 at P2, 20 at P3. Section 4 lists eleven decisions for the owner; the index in section 3.1 shows which work items each one touches.

### 1.1 The three things that matter most

**1. The character that ships is not the one the stages built.** The `eval` stage runs "mesh hygiene" on the finished asset and overwrites it. Measured on the files in `out/`:

- No asset that went through it carries the custom material data (27 of 27; 26 had it before), so none of the skin, eye or hair shaders runs on a delivered character (W-101).
- 39 to 89 % of the hair-card triangles are deleted, after the hair was fitted to the photos (W-103).
- Every eyelash shape key is removed, so lashes do not follow a blink (W-104).
- It runs again on its own output at every score, and scales the teeth by 0.90 each time (W-105).
- Its checks run after the overwrite, and a failure is ignored: the newest run logs `passed=False` for the hair cards while `metrics.json` says `"passed_gates": true` (W-102).
- The range-of-motion verdict is measured on a rig with corrective keys that the GLB does not contain (W-107).

**2. The acceptance numbers do not yet describe the product.**

- The reference rows of the acceptance table are scored on meshes with no skin, no bones and no morph targets, whose feet are up to 59 mm off the floor. One row is a mesh that a script outside the pipeline made (W-117). The rig, blendshape and export checks of the same table run on a different asset (W-115).
- The reprojection test skips images without saying so (W-115). A shipped default was chosen on a test subject (W-116).
- The pipeline's own metrics can compare a render with a different photo, and the "identity" score in the newest run is a fallback descriptor (W-114).
- `eval` scores whatever GLB is on disk, even one from an older build (W-106). Camera labels are wrong, so guessed cameras are used as calibrated ones (W-108). Fallback normal and albedo maps are cached as if they were real (W-110).

**3. Most of the time and disk goes to work that is repeated or never read.**

- `eval` is the slowest stage: about 10 minutes on a quiet machine, 21.5 in the newest run. Nearly all of it is hygiene and its own verification.
- The skin bake allocates 12 GiB to tile a 512-pixel texture. The fix is one line (W-301).
- `out/` holds 80.8 GB. Half is ingest data; 32 run folders ingested the same 33 images again. A third is exact duplicates.
- 8,326 of the 36,786 lines in `src/moppet` are reached only by unit tests (W-501).
- There is no version control (W-001), and 123 hand-written scripts live in the output folder (W-005).

### 1.2 What the lean items save

None of these was measured by a run. "Measured" means read from timestamps, logs or file sizes of existing runs.

| Change | Saving | Basis |
|---|---|---|
| Skip hygiene when its inputs are unchanged (W-105) | 7.7 min per repeated score, at the median | measured |
| Corrective keys out of the acceptance path, if D2 allows (W-203) | 4.5 min per `eval` | measured |
| Store check results by GLB hash (W-201) | 2.7 min per repeated verification | measured |
| Solve body cameras on demand (W-205) | 2.4 min per `eval` in the newest run | measured |
| Base stage cached (W-207) | two Blender launches, 43 s, per project; 3.2 GB of copies | measured |
| Pore tile (W-301) | about 12 GiB of peak memory in the skin stage | arithmetic, confirmed |
| Ingest: native-resolution maps and a shared cache (W-303) | 3.5 min per repeated ingest; 41 GB today | measured |
| One-off cleanup of `out/` (W-307, D8) | 27 to 36 GB | measured |

### 1.3 What improves the output

After Phase 1 has made the shipped asset and its numbers trustworthy, Phase 4 holds the quality items. The largest:

- The web shader's custom code is compiled out, and the eye-occlusion blend is invalid (W-109). The cornea draws nothing (W-402).
- A subject without hair gets a light-blonde bob (W-421). Hair length and parting are mostly constants (W-422).
- The skin normal map contains nothing from the photos (W-403). The masks that steer the 4K bake are 512-pixel stamps (W-406).
- The deformation-transfer step for the 67 face morphs changes almost nothing: its result is close to simply adding the unfitted deltas (W-411). The fitted face is forced to be 94 % symmetric (W-412).
- Many constants are absolute metres measured on one head (W-417).

Most stored runs use one reference set. Build a second, different subject before judging any Phase 4 change.

### 1.4 Order of work

1. **Phase 0** (W-001 to W-005): version control, a copy of the scripts in `out/`, a baseline, timings, the GLB probe.
2. **Phase 1** (W-101 to W-119): what ships and what is measured. Start with the hygiene group, W-101 to W-107, and read them together.
3. **Phase 2** (W-201 to W-212): time. **Phase 3** (W-301 to W-309): disk and memory. W-301 is one line and can be done at once.
4. **Phase 4** (W-401 to W-442): better outputs.
5. **Phase 5** (W-501 to W-507): cleanup that needs decisions.

### 1.5 Limits of this review

- No code was changed. Nothing was run except a read-only threshold check, the linter and a GLB probe. No build, no tests, no Blender.
- The tree was being edited while it was read. Find code by the quoted anchors, not by line numbers.
- Items graded R have a confirmed mechanism and an unknown size. Each starts with a measurement.
- Several P1 items make a check more honest. Expect `passed_gates` and the acceptance table to turn from pass to fail on today's assets. That is the true state; the thresholds must not be touched.

## 2. Where the time, the disk and the quality go

Measured on the files on disk on 2026-12-09. Times come from file timestamps and from the `timing_s` block of `bs_report.json`, not from a profiler. Nothing in the pipeline records timings today (W-003).

### 2.1 Time

The `eval` stage is the slowest part of a build, and almost all of it is mesh hygiene with its own verification. Phase by phase:

| Phase of `eval` | Newest run (`out/vela_marr_cc5port`) | Median of the other runs | Code |
|---|---|---|---|
| Rest-mesh and morph clean, in Python | 7.6 min | 0.9 min (30 runs, 0.6 to 2.8) | `eval/run_hygiene.py`: `clean_rest_mesh`, `clean_morph_deltas` |
| Mesh check of the cleaned npz | 4.3 min | 4 s (42 runs) | `MC.check_mesh(str(out_npz), …)`. The result is printed and then lost. |
| Blender: body, parts, hair cards, weights, GLB export | 10 s | 19 s | `blender/mesh_hygiene.py` |
| Blender: corrective shape keys (`psd_*`), then `.blend` save | 3.6 min | 4.5 min (1.7 to 5.7) | same script. The GLB does not contain these keys (W-107). |
| Verification, total | 3.3 min | 2.7 min (1.6 to 4.6) | end of `run_hygiene.py` |
| of which range of motion | 2.4 min | 2.1 min (29 reports, 1.1 to 3.2) | `timing_s.rom` in `bs_report.json` |
| of which blendshape checks | 0.5 min | 0.3 min | `timing_s.morphs` |
| Camera solve for the views without a face camera | 2.4 min | not derivable | `body_cam.solve_run_cameras` |
| Render and scoring | 15 s | | |
| **Total** | **21.5 min** | hygiene with verification alone: 7.7 min (22 runs, 6.1 to 18.9) | |

- The newest run was built while other agents were using the machine. Its two CPU- and GPU-bound phases were 8 and 60 times slower than usual. On a quiet machine `eval` is about 10 minutes.
- Hygiene runs again on every `eval` and every MCP `moppet_score` call, also when its input has not changed (W-105).
- The corrective shape keys are the largest phase, and they exist only in the `.blend`.

Other stages of the newest run: `ingest` 3.5 min for 33 views; `base` 44 s (two Blender launches, 25.9 s and 16.9 s); the other Blender launches 3.7 to 6.3 s each. The face fit and the skin bake could not be timed from the files, because the stages were re-run one at a time.

### 2.2 Disk

`out/` holds 80.8 GB in 22,009 files.

| What | Size | Note |
|---|---|---|
| `00_ingest` folders | 41.4 GB | 32 run folders ingest the same 33 images again |
| `normal.npy`, `iid_albedo.npy` | 14.7 GB each | 687 files of about 22 MB, float32, uncompressed |
| `iid_roughness.npy` | 4.9 GB | same |
| `gabor_hair.npz` | 6.9 GB | 1,556 files; one key of three is read, in one view per run (W-303) |
| `.blend` | 9.6 GB | every stage packs its textures into its own `.blend` |
| `.glb` | 9.5 GB | |
| `base_hd_head.npz` | 3.2 GB | 158 copies of what is mostly the same base mesh |
| `.blend1` | 3.0 GB | 146 Blender backup files nobody reads |
| `export_check.usdc` and `.fbx` | 4.1 GB | 53 of each. Most are leftovers of the export check (about 96 MB a run with their texture copies); those in `06_deliver/export` are deliverables. |
| `.bak` | 2.2 GB | 112 files written by hygiene, never cleaned |
| Exact duplicates | 26.7 GB | 2,382 redundant files in 432 groups (by content hash) |

### 2.3 What is shipped

All 56 final characters under `out/` (`04_hair/character_final.glb`) were described with the probe of Appendix C. 43 were written by Blender, 40 of them human characters; 13 were written by trimesh (W-117).

- The 40 are 12 to 66 MB each, 32 MB at the median; the newest code gives 12 to 27 MB. Embedded images are 43 to 85 % of the file, all PNG. 76,000 to 150,000 triangles: about 126,000 on the MPFB2 base with the current hair (body 107,024), 75,800 on the Vitruvian base. 67 morph targets (99 in a few runs), 53 to 56 bones, no animations.
- **No material has `extras.moppet` and no auxiliary texture is embedded** in any GLB that went through hygiene. The hair stage's output had them on 8 of 11 materials. Mesh hygiene removes them (W-101).
- **Hair cards lose 39 to 89 % of their triangles in hygiene.** Newest run: the hair stage wrote 13,544 card triangles, the shipped GLB has 3,162 (W-103).
- The same run's hygiene log ends with `[mesh_checks] passed=False failed=['moppet_hair_cards']`, and its `05_eval/metrics.json` says `"passed_gates": true, "gate_failures": []` (W-102).
- `metrics.json` reports `"identity_backend": "local_hog_descriptor"`: the "identity" number is a fallback descriptor, not a face-recognition score (W-114). `blink_closure_gap_mm` and `nostril_dark_ratio` are `null`.
- Every material of all 40 is exported `doubleSided: true` (W-309).
- In all 40 the lowest point is 0.8 mm above z = 0 (2.2 mm on the Vitruvian base), heights are 1.69 to 1.81 m, and no mesh node carries a transform.
- **The 13 trimesh-written files have no skin, no bones and no morph targets**, and their feet are between 33 mm below and 59 mm above the floor. They are the outputs of the silhouette-fit tool, and `eval/run_all.py` prefers exactly those folders for the reference rows of the acceptance table (W-117).

## 3. Work items

### 3.1 Index

82 work items: 3 at P0, 22 at P1, 37 at P2, 20 at P3. Inside a phase, work in the order of the table unless **Depends on** says otherwise. **Decision** names the owner decisions an item refers to; section 4 says which items each decision blocks.

**Phase 0: safety net (section 3.2)**

| Item | Priority | Tag | Title | Depends on | Decision |
|---|---|---|---|---|---|
| W-001 | P0 | same-output | Put the tree under version control |  |  |
| W-002 | P0 | same-output | Record a baseline before changing anything |  |  |
| W-003 | P1 | same-output | Record time and memory for every stage |  |  |
| W-004 | P1 | same-output | Add a probe that describes a GLB |  |  |
| W-005 | P0 | same-output | Copy the hand-written scripts out of `out/` before it is ignored or cleaned |  | D4, D11 |

**Phase 1: what ships and what is measured (3.3)**

| Item | Priority | Tag | Title | Depends on | Decision |
|---|---|---|---|---|---|
| W-101 | P1 | changes-output | The final GLB loses all custom material data in mesh hygiene | W-109, W-102 | D3 |
| W-102 | P1 | stricter-check | Hygiene replaces the asset before checking it, and a failed check is ignored | W-004 |  |
| W-103 | P1 | changes-output | Hygiene deletes 39 to 89 % of the hair cards and nothing notices |  | D1 |
| W-104 | P1 | changes-output | Hygiene removes every eyelash shape key |  |  |
| W-105 | P1 | same-output | Hygiene runs on every score, on its own output, and changes the asset each time | W-102, W-106 | D1 |
| W-106 | P1 | stricter-check | `eval` scores whatever GLB is on disk, even one from an older build |  |  |
| W-107 | P1 | stricter-check | The range-of-motion verdict is measured on a rig the GLB does not have |  | D2 |
| W-108 | P1 | changes-output | Camera `method` labels are wrong, so calibrated and guessed cameras are confused |  |  |
| W-109 | P1 | changes-output | The web shader's custom code is compiled out, and the eye-occlusion blend is invalid | W-101 | D9, D3 |
| W-110 | P1 | changes-output | Fallback normals and albedo are cached under the real names and reused for good |  |  |
| W-111 | P1 | same-output | Stage code prints to stdout inside the MCP server |  |  |
| W-112 | P1 | changes-output | Tools and commands that report success and do nothing |  | D4 |
| W-113 | P1 | changes-output | Recipe settings that are ignored, misnamed or accepted without validation |  |  |
| W-114 | P1 | stricter-check | The pipeline's own metrics compare the wrong things |  |  |
| W-115 | P1 | stricter-check | The acceptance table can print "all thresholds met" without checking the subjects in it |  | D5 |
| W-116 | P1 | stricter-check | A shipped default was tuned on a test subject |  | D6 |
| W-117 | P1 | changes-output | The reference rows of the acceptance table are scored on meshes that have no rig | W-005, W-115 | D11 |
| W-118 | P2 | stricter-check | `moppet deliver` can crash, or report success after a failed export check |  |  |
| W-119 | P2 | stricter-check | Checks read an npz that hygiene's Blender step may have left behind | W-102 |  |

**Phase 2: wall-clock time (3.4)**

| Item | Priority | Tag | Title | Depends on | Decision |
|---|---|---|---|---|---|
| W-201 | P2 | same-output | The same asset checks run up to three times; store results by GLB hash | W-102, W-115 |  |
| W-202 | P2 | same-output | The range-of-motion analysis repeats work for each of its 84 poses |  |  |
| W-203 | P2 | same-output | Inside mesh hygiene: the corrective keys are the largest phase |  | D2 |
| W-204 | P2 | same-output | Five Python per-triangle rasterisers; make one fast one |  |  |
| W-205 | P2 | changes-output | The body-camera solve runs on every eval, on a sparse random subset of the mesh |  |  |
| W-206 | P2 | same-output | Both Marigold pipelines are loaded from disk again for every view | W-110 |  |
| W-207 | P2 | same-output | The base stage rebuilds the same base mesh for every project |  |  |
| W-208 | P3 | same-output | Skin bake: an invisible brow mesh is built with every shape key |  |  |
| W-209 | P3 | same-output | Ingest and scoring: smaller repeats |  |  |
| W-210 | P3 | same-output | Fits: repeated solves, and the known-camera path |  |  |
| W-211 | P3 | same-output | Acceptance scorer: work that no reported number needs |  |  |
| W-212 | P3 | same-output | The `cam_solve` harness |  |  |

**Phase 3: disk and memory (3.5)**

| Item | Priority | Tag | Title | Depends on | Decision |
|---|---|---|---|---|---|
| W-301 | P1 | same-output | The skin bake allocates 12 GiB to tile a 512-pixel pore texture |  |  |
| W-302 | P2 | changes-output | The skin projection works in float64 over the whole atlas |  |  |
| W-303 | P1 | changes-output | Ingest stores 41 GB, mostly copies and upsampled maps | W-110, W-436 |  |
| W-304 | P2 | same-output | Backup files, temporary copies and packed textures |  |  |
| W-305 | P2 | same-output | The export check leaves its FBX and USD files in every run |  |  |
| W-306 | P2 | same-output | Add `moppet clean` | W-106 |  |
| W-307 | P2 | same-output | One-off cleanup of the existing `out/` folder |  | D8 |
| W-308 | P2 | same-output | The matting model stays on the GPU for the whole build |  |  |
| W-309 | P3 | changes-output | The delivered GLB: all materials two-sided, all textures PNG |  | D10 |

**Phase 4: better outputs (3.6)**

| Item | Priority | Tag | Title | Depends on | Decision |
|---|---|---|---|---|---|
| W-401 | P2 | changes-output | Body albedo near the head island fades from black |  |  |
| W-402 | P2 | changes-output | Eyes: the cornea draws nothing, and the lid shadow is painted on the iris |  | D9 |
| W-403 | P2 | changes-output | The skin normal map contains nothing from the photos |  |  |
| W-404 | P2 | changes-output | Which views are baked is decided by file names and fixed pixel sizes | W-433 |  |
| W-405 | P2 | changes-output | Iris extraction: fixed glare threshold, mirrored top, 343 pixels |  |  |
| W-406 | P2 | changes-output | The masks that steer the 4K bake are 512-pixel stamps | W-204 |  |
| W-407 | P2 | changes-output | The fill resolution depends on whether a DLL loaded |  |  |
| W-408 | P3 | changes-output | A display grade is baked into the albedo |  | D7 |
| W-411 | P2 | changes-output | Deformation transfer of the 67 morphs has almost no effect |  |  |
| W-412 | P2 | changes-output | The fitted face is forced to be 94 % mirror-symmetric |  |  |
| W-413 | P2 | changes-output | The automatic eyelid correction may count the eye opening twice |  |  |
| W-414 | P2 | changes-output | The optional N-RICP wrap flattens the template's own shape |  |  |
| W-415 | P2 | changes-output | The hair silhouette fit: a false edge, skin contours and a wasted last step |  |  |
| W-416 | P2 | changes-output | The known-camera path (used for the acceptance table) |  |  |
| W-417 | P2 | changes-output | Constants in absolute metres tied to one head |  |  |
| W-418 | P3 | changes-output | The eye-socket centres in the base manifest are measured before the body is posed | W-207 |  |
| W-421 | P1 | changes-output | A subject without hair gets a light-blonde bob |  |  |
| W-422 | P2 | changes-output | Hair length and parting are mostly constants |  |  |
| W-423 | P2 | changes-output | Every light hair colour is warmed, grey and white included |  | D7 |
| W-424 | P2 | changes-output | The hair hull is carved by masks that only show visible hair |  |  |
| W-431 | P3 | changes-output | Morph targets are exported without normals |  |  |
| W-432 | P2 | stricter-check | Workspace conventions are neither checked nor documented |  |  |
| W-433 | P2 | changes-output | "Which views count" is decided in twelve places with different rules |  |  |
| W-434 | P3 | changes-output | Rasterisers and samplers disagree by half a pixel | W-204 |  |
| W-435 | P3 | same-output | Four of five GLB readers ignore node transforms |  |  |
| W-436 | P2 | changes-output | Two reference files can share one ingest folder |  |  |
| W-437 | P3 | stricter-check | Folds inside a vertex fan are not tested on the rest mesh |  |  |
| W-438 | P3 | changes-output | Hygiene's UV repairs move texture coordinates elsewhere on the atlas |  |  |
| W-441 | P2 | changes-output | Body culling removes visible skin next to garment openings | W-112 |  |
| W-442 | P3 | per row | Wardrobe, LOD and lip-sync: smaller items |  |  |

**Phase 5: owner decisions and cleanup (3.7)**

| Item | Priority | Tag | Title | Depends on | Decision |
|---|---|---|---|---|---|
| W-501 | P2 | same-output | A quarter of `src/moppet` is reached only by tests |  | D4 |
| W-502 | P3 | same-output | The Rust library: unused kernels and unchecked boundaries |  | D4 |
| W-503 | P3 | same-output | One-off scripts in `eval/` |  |  |
| W-504 | P3 | same-output | The same helper written several times |  |  |
| W-505 | P3 | stricter-check | Tests that cannot fail, and tests that hold a defect in place |  |  |
| W-506 | P3 | same-output | Lint findings |  |  |
| W-507 | P3 | same-output | Documents and dependencies that do not match the code |  |  |

P1 items outside Phase 1: W-003, W-004, W-301, W-303, W-421.

### 3.2 Phase 0: safety net

### W-001 · P0 · [same-output] · Put the tree under version control

- **Where:** the `moppet` folder; `.gitignore`.
- **Problem:** there is no repository. `.gitignore` covers `__pycache__/`, `.venv/`, `.cache/`, `.smoke_*/`, `.e2e_*/` and a few build folders, but not `out/` (80.8 GB), `runs/`, the Rust `target/` folders, `*.blend1`, `*.bak` or the three `rigid-stack-*/` folders.
- **Grade:** M.
- **Change:**
  1. Ask the owner whether `moppet` should be its own repository or a folder of an existing one (the workspace `CLAUDE.md` gives rules for the other engines but does not mention moppet).
  2. Add to `.gitignore`: `out/`, `runs/`, `rust/**/target/`, `*.blend1`, `*.bak`, `_hygiene_tmp/`, `rigid-stack-*/`, `out_*.log`. Check with the owner before ignoring `assets/` or `cbarbaby_brief_files/`.
  3. Do W-005, so that the hand-written scripts under `out/` are part of the first commit.
  4. `git init`, then one first commit of the tree as it is, before any fix.
- **Accept:** `git status` is clean and lists no file under `out/` or `runs/`; `git count-objects -vH` shows a repository of megabytes, not gigabytes.
- **Risk:** other agents are editing the tree. Agree with the owner who commits what.

### W-002 · P0 · [same-output] · Record a baseline before changing anything

- **Problem:** without a frozen run there is no way to prove a `[same-output]` change or to size a `[changes-output]` one.
- **Change:**
  1. Check `moppet doctor`: `comfy_busy` false and at least 6 GB of free VRAM, or the baseline will contain fallback normals (W-110).
  2. `moppet init out/_baseline eval/synthetic/subj_1001/refs --name baseline`, then `moppet build out/_baseline`. Do not use a run folder that has been through `eval` before (W-105).
  3. Copy `04_hair/character_final.glb` and `.blend` aside **before** the `eval` stage rewrites them (build `--to hair` first, copy, then `--from eval --to eval`). This gives the pre-hygiene and post-hygiene pair.
  4. Store, under `out/_baseline/_baseline_record/`: the wall-clock time of each stage; peak RAM and VRAM of the build; `05_eval/metrics.json`; `05_eval/hygiene.log`; the `glb_probe` JSON (W-004) of both GLBs; SHA-256 of the six `03_skin/*.png` maps, of `02_face/face_fitted.npz` arrays and of the hair atlas PNGs; the size of each stage folder.
  5. Run `python -m pytest tests/unit -q` once and store the result. Some tests depend on the machine (W-505); record which fail before any change.
- **Accept:** the record exists and a second build of the same recipe reproduces the hashes. If it does not, list which artifacts are not deterministic; they need a tolerance instead of a hash.
- **Risk:** a full build is long, and `eval` alone takes 10 to 20 minutes today.

### W-003 · P1 · [same-output] · Record time and memory for every stage

- **Where:** `src/moppet/pipeline.py`, `MoppetProject.build`, anchor `results[st] = self.run_stage(st, use_gpu_marigold=use_gpu_marigold, gpu_policy=gpu_policy)`; the Blender launcher `run_blender_script`; `eval/run_hygiene.py`.
- **Problem:** nothing records how long a stage, a Blender launch or a hygiene phase takes, or how much memory it needs. Every time in this report had to be derived from file timestamps.
- **Grade:** M.
- **Change:** wrap each stage in a timer and write `<project>/timings.json` with, per stage: wall seconds, peak RSS (for example with `psutil`, BSD-3-Clause; log it in `LICENSES.md` if it is a new dependency), peak `torch.cuda.max_memory_allocated`, and a list of Blender launches with script name and seconds. In `run_hygiene.py` record the phases: body clean, parts, hair cards, export, PSD keys, each check.
- **Accept:** `timings.json` exists after a build and its stage times add up to the wall-clock time within 5 %; artifacts are unchanged (hashes from W-002).

### W-004 · P1 · [same-output] · Add a probe that describes a GLB

- **Where:** new file `eval/glb_probe.py` (source in Appendix C).
- **Problem:** the two largest defects found (W-101, W-103) were invisible because nothing compares the asset before and after a step. The existing gate checks only bone count, morph count and an *upper* limit on hair triangles.
- **Change:** add the probe. It prints, as JSON: triangles per mesh, morph-target count per mesh, bone count, materials with `extras.moppet`, `alphaMode` and `doubleSided` per material, embedded images with size and pixel dimensions, bounding box and lowest point, node transforms.
- **Accept:** on the baseline pair from W-002 it reports the loss of material extras and of hair-card triangles across hygiene. Exit codes: 0 for one file or a pair, 1 for a pair with `--fail-on-loss` when something was lost, 2 for a wrong argument count. The review ran the Appendix C source this way on `out/vela_v2/subj_1001/04_hair` (output in Appendix A.3).

### W-005 · P0 · [same-output] · Copy the hand-written scripts out of `out/` before it is ignored or cleaned

- **Where:** every `.py` file under `out/` except the generated `_blender_probe.py`.
- **Problem:** `out/` is the output folder, and it also holds code written by hand: 123 scripts, 702 KB. 52 are in `out/exp_*`, `out/ft_*`, `out/tierb_exp` and `out/triage`; 18 lie directly in `out/`; 53 are inside run folders. The largest is `out/exp_n1/run_n1.py` with 59,853 bytes. Two reference rows of the acceptance table can only be rebuilt with them (`out/exp_robbi/`, `out/exp_zyra_masks/`; W-117). W-001 ignores `out/` and W-307 cleans it, so these files would never be committed and could be deleted.
- **Grade:** M.
- **Change:** before the first commit of W-001, copy each of these scripts to `experiments/from_out/<same relative path>`. Copy, do not move: other sessions may be running them. The copies are a record, not runnable from there, because the scripts find the project root by folder depth (anchor `ROOT = pathlib.Path(__file__).resolve().parents[2]`). Add `experiments/README.md` that names the scripts behind `out/full5*` and `out/full6*`. Whether any of them becomes a supported tool is part of decisions D4 and D11.
- **Accept:** `experiments/from_out/` holds one copy of each script with the same SHA-256 as its source (123 on 2026-12-09; count again, the tree is live). Nothing under `out/` changed.

### 3.3 Phase 1: what ships and what is measured must be right

Seven of these items (W-101 to W-107) concern one step, mesh hygiene, which the `eval` stage runs on the finished character. Read them together before changing any of them.

### W-101 · P1 · [changes-output] · The final GLB loses all custom material data in mesh hygiene

- **Where:**
  - `src/moppet/stages/hair_fit.py`, anchor `patch_glb_moppet_materials(out_glb, out_glb, mat_extras, aux_images=aux_images)`
  - `blender/mesh_hygiene.py`, the `bpy.ops.export_scene.gltf(` call (anchor `export_morph_normal=False,`)
  - `eval/run_hygiene.py`, anchor `(run_dir / "04_hair" / "character_final.glb", glb_out),`
  - `eval/make_deliverables.py`, anchor `shutil.copy(glb, out / "character.glb")`
- **Problem:** the hair stage adds a shader descriptor (`extras.moppet`) to eight materials and embeds three auxiliary textures (`sss_thickness` and `micro_normal` for skin, `flow_id_rt` for hair cards). It does this by patching the GLB file. Hygiene then exports a new GLB from the `.blend`, which never held that data, and copies it over the patched file. `moppet deliver` ships the result. In the viewer, `upgradeMoppetMaterials` only touches materials with `userData.moppet`, so every delivered character renders with plain glTF materials: none of the skin, cornea, iris, eye-occlusion, hair-card or eyelash shaders runs.
- **Grade:** M and V. Before hygiene (`character_final.glb.bak`): extras on 8 of 11 materials, 12 to 14 images. After: 0 of 11, 9 to 11 images. Of the 43 final GLBs under `out/` that Blender wrote, 27 have a `.bak` beside them, which means in-place hygiene ran. All 27 have no extras. In 26 of them the `.bak` has extras on 8 materials; the 27th is the Vitruvian run (step 5). The 11 final GLBs that still carry extras have no `.bak`. No call to `patch_glb_moppet_materials` and no `export_extras` exists in `eval/` or `blender/`.
- **Change:**
  1. Move the code in `hair_fit.py` that builds `mat_extras` and `aux_images` into one function, and have the hair stage also write its result to `04_hair/material_extras.json` (extras per material, auxiliary image paths relative to the project).
  2. In `run_hygiene.py`, after the Blender export and before promotion, load that file and call `patch_glb_moppet_materials` on the exported GLB.
  3. Do not copy the extras from the previous GLB. With `--in-place` the previous file is already stripped from the second run on, and the `.bak` is stale.
  4. Add to the verification and to the gate in `src/moppet/eval/score.py`: the materials with `extras.moppet` and the embedded auxiliary images in the final GLB equal what `material_extras.json` lists.
  5. Check the Vitruvian base separately: on `out/vela_vitruvian` the file from before hygiene had no extras either (0 of 12 materials). `patch_glb_moppet_materials` matches materials by exact name or substring; confirm it finds that adapter's material names.
- **Accept:** `glb_probe` reports the same materials with extras and the same auxiliary images before and after `eval`. In the Workbench viewer `upgradeMoppetMaterials` returns more than 0.
- **Risk:** the look of every delivered character changes in the viewer, because the custom shaders run on final assets for the first time, and they have defects (W-109). Do W-109 first or in the same change. Look at eyes, skin and hair close up (rule 9). Decision D3.
- **Depends on:** W-109, W-102.
- **Source:** BLENDER-1; `verdicts/SKIN.md` (b).

### W-102 · P1 · [stricter-check] · Hygiene replaces the asset before checking it, and a failed check is ignored

- **Where:** `eval/run_hygiene.py`, anchor

  ```python
  for dst, src in targets:
      bak = dst.with_name(dst.name + ".bak")
      if dst.exists() and not bak.exists():
          shutil.copy2(dst, bak)
      shutil.copy2(src, dst)
  ```

  `src/moppet/pipeline.py`, anchor `print(f"[eval] mesh hygiene exit {r.returncode}")`; `src/moppet/eval/score.py`, anchor `failures.append(f"hair_triangles={hair_tris} > {max_hair_tris}")`.
- **Problem:** the pipeline always calls hygiene with `--in-place`. The cleaned files overwrite `02_face/face_fitted.npz` and `04_hair/character_final.blend` and `.glb` first. The mesh, export and blendshape checks run afterwards. When a check fails the script exits with 2, but the originals are already replaced, and the pipeline only prints the exit code. The pipeline's own gate, `passed_gates`, looks at three things: at least 20 bones, at least 50 morphs, and a *maximum* hair-triangle count. Neither `subprocess.run` call has a timeout, unlike every other Blender launch. The saved log is a tail (6,000 plus 3,000 characters), which cuts off the lines that say how many hair cards were kept.
- **Grade:** M and V. Newest run: `05_eval/hygiene.log` ends with `moppet_hair_cards F=3162 … SI=1 … FAIL` and `[mesh_checks] passed=False failed=['moppet_hair_cards']`; `05_eval/metrics.json` of the same run says `"passed_gates": true, "gate_failures": []`.
- **Change:**
  1. Run the checks on the candidates in the temporary folder. Promote only when all pass. On failure leave the stage outputs untouched and keep the candidates for inspection.
  2. Have `run_hygiene.py` write `hygiene_report.json`: verdict of each check, triangle, card and morph counts per mesh before and after, SHA-256 of inputs and outputs, seconds per phase. Include the verdict of the mesh check on the cleaned npz (anchor `mc_npz = MC.check_mesh(str(out_npz), uv_layout_ref=`). It is the only place where the UVs are compared with the base layout (rule 2), and today its result is printed and never looked at.
  3. In `pipeline.py`, read that report and add its failures to `gate_failures`. Write the whole stdout and stderr to `hygiene.log`.
  4. Add `timeout=` to both `subprocess.run` calls and treat a timeout as a failure.
- **Accept:** on the baseline, `metrics.json` lists the failing mesh check. With a forced failure, `04_hair/character_final.glb` is byte-identical before and after.
- **Risk:** `passed_gates` becomes false on today's assets, because the hair cards fail the self-intersection check. That is the true state. Report it (rule 1).
- **Depends on:** W-004.
- **Source:** ORCH-2, BLENDER-4, FACE-10; `verdicts/ORCH.md` further defect 1; `verdicts/EVAL.md` further defect 2; `verdicts/BLENDER.md` further defect 1.

### W-103 · P1 · [changes-output] · Hygiene deletes 39 to 89 % of the hair cards and nothing notices

- **Where:** `blender/mesh_hygiene.py`, `_clean_hair_cards`, anchor `drop_faces.extend(comp)`; `_clean_small_part` (the hair cap); `src/moppet/pipeline.py`, anchor `max_hair_tris=recipe.hair.max_triangles + 10000,`.
- **Problem:** `_clean_hair_cards` places the cards one at a time, inner to outer. A card that still intersects the cards already placed, after 17 radial offsets (−3.2 to +13.2 mm) and up to 10 lifts (15 mm at most), is deleted whole. For the cap, the smaller face of every overlapping pair is deleted. This happens in `eval`, after the hair stage has fitted the cards to the reference silhouettes. Nothing re-fits or re-checks the hair afterwards. `04_hair/hair_report.json` keeps the count from before. Blender prints `kept K/N cards`, but that line falls outside the saved tail of the log. The only hair gate is an upper limit, so deleting cards helps it pass. `HairParams.max_triangles` is not read by the hair stage at all.
- **Grade:** M and V.

  | Run | Card triangles from the hair stage | In the final GLB | Lost |
  |---|---|---|---|
  | `out/vela_marr_cc5port` (newest code) | 13,544 | 3,162 | 77 % |
  | `out/vela_v2/subj_1001` | 6,144 | 3,772 | 39 % |
  | `out/vela_vitruvian/subj_1001` | 6,144 | 3,624 | 41 % |
  | `out/full9_hero/subj_1001` | 6,144 | 2,468 | 60 % |
  | `out/full7e_hero/subj_1001` | 6,144 | 2,260 | 63 % |
  | `out/full7c/subj_1003` | 6,144 | 2,592 | 58 % |
  | `out/hairsil_1001` (older card builder) | 27,340 | 3,548 | 87 % |
  | `out/full3/subj_1003` (older card builder) | 27,340 | 2,928 | 89 % |

  "From the hair stage" is the face count of `04_hair/hair_cards.npz`, which equals `hair_triangles` in `hair_report.json`. The `vela_v2` files were rewritten by another session at 15:45 on the day of the review; the first reading that day was 2,368. After the deletion the newest run still fails the self-intersection check on the cards.

  The same step also removes triangles from other parts: 484 of 7,120 on the teeth in every MPFB2 pair measured, and on `vela_v2` 12 of 80 on the brows and 12 of 636 on the lashes. The cap kept its triangles in the five newest pairs; older runs show 420 where the hair stage wrote 504. Whether the removed teeth faces are visible was not checked; the report of step 2 below should list them.
- **Change:**
  1. Resolve card-against-card intersections where the cards are built (`src/moppet/stages/hair_gabor_conformed.py` and the archetype builder), before `refine_hair`, so that the silhouette fit sees the final cards and hygiene has nothing left to delete.
  2. Until then, record cards and triangles before and after in `hygiene_report.json` (W-102) and fail the step when fewer than an agreed share survive. Decision D1 sets the share; 90 % is a starting point.
  3. Give the gate in `score.py` a lower bound too (hair triangles after hygiene against the count in `hair_report.json`). Make the hair stage honour `max_triangles`, or remove the field.
- **Accept:** `glb_probe` hair-card triangles after `eval` are at least the agreed share of the hair stage's count; the mesh check passes for `moppet_hair_cards`; a lit render of the hair before and after hygiene looks the same.
- **Risk:** hair changes in every asset, which is the point. Keeping intersecting cards is not an option (rule 7), which is why the fix belongs in the hair stage.
- **Source:** `verdicts/HAIR.md` (d) and further defect 1; `verdicts/BLENDER.md` (a) and further defect 2.

### W-104 · P1 · [changes-output] · Hygiene removes every eyelash shape key

- **Where:** `blender/mesh_hygiene.py`, `_clean_small_part`, anchor `obj.shape_key_clear()`; the caller, anchor `elif "eyelash" in nm or "tearline" in nm:`.
- **Problem:** cleaning the eyelash mesh starts by clearing its shape keys. The lashes are weighted to the head bone only, so in the shipped asset a blink closes the lids and the lashes stay where they were. The brow cards lose theirs too, but they are invisible anyway (W-208).
- **Grade:** M and V. In all five pairs measured (`vela_marr_cc5port`, `vela_v2`, `full9_hero`, `full7e_hero`, `vela_vitruvian`) the eyelash mesh has 31 to 56 morph targets before hygiene and 0 after. On `vela_v2` the eyebrows go from 21 to 0.
- **Change:** after the clean-up, bind the face shape keys onto the lashes again with the existing `_bind_shape_keys_by_nearest` (`blender/build_lashes_brows.py`; `blender/apply_face_fit.py` already does this after the fit). Do not try to carry the shape layers through the clean-up: its push loop edits `v.co` without touching them.
- **Accept:** `glb_probe` shows the same morph-target count on the eyelash mesh before and after `eval`. With `eyeBlinkLeft` at 1 the lashes move with the lid in the viewer.
- **Source:** BLENDER-2; `verdicts/SKIN.md` missed defect 1.

### W-105 · P1 · [same-output] · Hygiene runs on every score, on its own output, and changes the asset each time

- **Where:** `src/moppet/pipeline.py`, anchor `if hyg.exists() and (self.hair_dir / "character_final.blend").exists():`; `blender/mesh_hygiene.py`, `_clean_teeth`, anchor `v.co = cen + (v.co - cen) * 0.90`.
- **Problem:** hygiene reads `04_hair/character_final.blend` and, with `--in-place`, writes its result back to that path. The next `eval` cleans the cleaned file again. That happens on `moppet build --from eval` and on the MCP tool `moppet_score`, which `skills/moppet-director/SKILL.md` tells the agent to call after every checkpoint. Each extra run scales every tooth by 0.90 again, applies three more weight-smoothing passes, rebuilds the corrective keys, and takes 6 to 19 minutes (median 7.7 over 22 runs). Only a build that includes `hair` starts from a fresh file.
- **Grade:** V for the mechanism; M for the time (section 2.1).
- **Change:**
  1. Make hygiene a stage of its own, `hygiene`, between `hair` and `eval`. It reads the hair stage's outputs and writes to `05_hygiene/`. It never writes into `04_hair/` or `02_face/`. `eval`, `deliver` and the checks read `05_hygiene/` when it is current. About ten readers of `02_face/face_fitted.npz` need the cleaned path instead; `verdicts/BLENDER.md` (BLENDER-4) names them.
  2. Skip the stage when a marker file holds the SHA-256 of its inputs (the hair-stage `.blend`, the face npz, `mesh_hygiene.py`, `run_hygiene.py`) and they are unchanged. `run_hygiene.py` already has a `--reuse-npz` flag that the pipeline never passes.
  3. `moppet_score` scores what is there. It does not run hygiene.
- **Accept:** two `eval` runs in a row give byte-identical GLBs; the second launches no hygiene and its log says so; the teeth bounding box is the same after both.
- **Risk:** this is the largest structural change in the report. Do it after W-102, and ask the owner first (D1).
- **Depends on:** W-102, W-106.
- **Source:** BLENDER-3, ORCH-2; `verdicts/EVAL.md` further defect 3.

### W-106 · P1 · [stricter-check] · `eval` scores whatever GLB is on disk, even one from an older build

- **Where:** `src/moppet/pipeline.py`, anchor

  ```python
  glb = self.hair_dir / "character_final.glb"
  if not glb.exists():
      blend = self.skin_dir / "skin_baked.blend"
  ```

  and `skills/moppet-director/SKILL.md` line 17: "Call `moppet_build(project_dir, from_stage="base", to_stage="fit_face")` then `moppet_score(project_dir)`."
- **Problem:** `eval` takes the deepest GLB that exists, not the one the last build produced. In the skill's checkpoint flow, on a project that was built further before, the score is computed on the old `04_hair` GLB. Hygiene first writes the new fitted body into the old hair `.blend`, so the asset that is scored is a mix: new body, old hair cards, eyes, lashes and textures. No stage records what it was built from. `undo` restores the recipe JSON only.
- **Grade:** V.
- **Change:**
  1. Each stage writes `stamp.json` into its folder: a hash of its recipe section, of the upstream stamps, and of the code version (the git commit, after W-001).
  2. `eval` uses only stage outputs whose stamps are current. After a build that stops at `fit_face` it scores `02_face/face_fitted.glb` and records `scored_stage` in `metrics.json`.
  3. A stage whose stamp matches its inputs can be skipped. W-207 and W-303 need the same mechanism.
- **Accept:** build to `eval`; change a face parameter; build `--to fit_face`; score. `metrics.json` reports `scored_stage: "fit_face"` and the old hair GLB is untouched.
- **Source:** ORCH-1; `verdicts/ORCH.md` (a), (d).

### W-107 · P1 · [stricter-check] · The range-of-motion verdict is measured on a rig the GLB does not have

- **Where:** `blender/mesh_hygiene.py`: the GLB export comes before the corrective keys are built; `eval/run_hygiene.py`, anchor `blend_path=str(final_blend.resolve()),`; `eval/blendshape_checks.py` (tries `blend_path` first); `eval/run_all.py` (also prefers the `.blend`).
- **Problem:** hygiene exports the GLB and only then builds pose-space corrective shape keys (`psd_*`, driven by bone rotations) and saves the `.blend`. The range-of-motion check runs on the `.blend`, with those correctives. The shipped GLB has the 67 face morphs and plain skinning. "0 of 84 poses fail" describes the `.blend`.
- **Grade:** V; M for the order (GLB written at 14:58, `.blend` at 15:01, log lines `[hygiene:psd] …` in between) and for the morph count (67 before and after).
- **Change:** decision D2. Either (a) export after the correctives are built and ship them as morph targets, with the driver mapping in `extras`, so that a runtime can drive them; or (b) keep them out of the acceptance path and run the check on the GLB that ships. For (b), first confirm that the glTF importer keeps the bone axes: `blender/rom_pose_eval.py` derives hinge axes from `tail_local - head_local`.
- **Accept:** `hygiene_report.json` names the file the range-of-motion verdict was computed on, and it is the file that ships.
- **Risk:** the check may fail on the GLB. Report it (rule 1).
- **Source:** BLENDER-5.

### W-108 · P1 · [changes-output] · Camera `method` labels are wrong, so calibrated and guessed cameras are confused

- **Where:**
  - `src/moppet/stages/refine_face.py`, final camera re-solve, anchor `solved_cameras[rv.name]["method"] = "profile_calibrated"` (it appears in the PnP branch as well as the profile branch)
  - `src/moppet/stages/bake_skin_pbr.py`, anchor `c.get("method") in ("pnp_landmarks", "known_camera", "silhouette_orbit+landmarks")`
  - `blender/render_eval_views.py`, anchor `if prev is None or c.get("method") == "pnp_landmarks" or prev.get("method") != "pnp_landmarks":`
  - `src/moppet/fit3d/body_cam.py`, anchor `cams[name].get("method") in ("pnp_landmarks", "profile_calibrated", "known_camera", "canonical_portrait")`
  - `src/moppet/fit3d/hair_sil_fit.py`, the same test
- **Problem:**
  - The final re-solve relabels front and three-quarter PnP cameras `"profile_calibrated"`. After it, no camera is labelled `"pnp_landmarks"` on a normal run. The skin bake then computes `has_calibrated_head = False` and no longer drops the uncalibrated `canonical_portrait` guesses from the texture projection. The eval renderer loses its preference and takes the last camera of each kind.
  - Nothing ever writes `"known_camera"`, although four readers test for it. Supplied cameras outside the PnP loop have no label and are skipped or re-solved.
  - `body_cam` and `hair_sil_fit` count `canonical_portrait` as trusted. It is a guess (focal 2·max(W, H), distance 2.6 head spans). Back-of-head views and unsolved views keep that guess, and the hair is fitted to it.
- **Grade:** V. `.e2e_vela/02_face/cameras.json` holds four `canonical_portrait` cameras.
- **Change:** define the labels in one module with a `CALIBRATED` set (`pnp_landmarks`, `profile_calibrated`, `known_camera`, `silhouette_orbit+landmarks`) that leaves out `canonical_portrait`. Keep `"pnp_landmarks"` for PnP re-solves. Write `"known_camera"` where supplied cameras are applied. Use the set in every reader. Start `solve_body_camera` from the `canonical_portrait` guess instead of trusting it.
- **Accept:** the baseline's `cameras.json` has `pnp_landmarks` for the front and three-quarter views; the skin bake's list of projected views contains no `canonical_portrait` view of a kind that has a calibrated one.
- **Risk:** changes which views texture the head and which cameras the hair fit uses. Compare `uv_coverage_pct` and the albedo, and look at the result.
- **Source:** FACE-2; `verdicts/FIT.md` missed defect 1; `verdicts/CAM.md` further defect 2.

### W-109 · P1 · [changes-output] · The web shader's custom code is compiled out, and the eye-occlusion blend is invalid

- **Where:** `web/moppet-materials.js` and its copy `Workbench/src/shell/moppet-materials.js`. Checked against the vendored three.js r187 (`Workbench/vendor/three-0.187.0/build/three.module.js`).
- **Problem:**
  1. Nine `#ifdef USE_UV` blocks hold almost all the custom skin, iris, eye-occlusion, tearline and hair code (first anchor: `texture2D(uZoneMask, vUv);`). Since r151, three.js defines `USE_UV` only when the material's `defines` asks for it. The file never sets `defines`. The blocks compile out without an error. Lost: zone roughness, cavity AO, micro normal, the SSS thickness map, wrinkles, iris parallax, tint and limbus, the occlusion gradient, hair flow, root-to-tip colour, dye, and the UV tangent (hair highlights fall back to a screen-locked tangent).
  2. `buildEyeOcclusionMaterial` uses `blending: T.MultiplyBlending` without `premultipliedAlpha: true`. r187 then logs `MultiplyBlending requires material.premultipliedAlpha = true` and sets no blend function, so the shell is drawn with whatever blend state the previous draw left, typically as an opaque pale cap over the eye.
  3. Cornea: `transparent: true, opacity: 0.03` with normal blending multiplies the specular highlight by 0.03 as well.
  4. Micro normal: a tangent-space `mn.xy` is added to the view-space `normal`, so the pores are locked to the screen.
  5. SSS: the term is averaged over the directional lights, including lights of zero intensity. The Workbench viewer has three, two at zero, so the term is cut to a third. Point and spot lights are ignored.
  6. Zone roughness and pores are baked into the textures and applied again by the shader when it gets the zone mask and micro normal.
  7. The tearline's soft edge can never act: `blender/build_eyes_hd.py` gives every tearline vertex the UV (0.5, 0.5) (anchor `uv_layer.data[li].uv = (0.5, 0.5)`).
- **Grade:** 1 and 2 M (read in the three.js source) and V; 3 to 7 V. Today none of this is visible on a final asset, because W-101 keeps the shaders from running at all.
- **Change:**
  1. In every builder that samples with `vUv`: `mat.defines = { ...(mat.defines || {}), USE_UV: '' };`. Use the spread form; `MeshBasicMaterial` has no `defines` object to assign into.
  2. Add `premultipliedAlpha: true` to the occlusion material.
  3. Cornea: decision D9 (a transmission lens, or alpha plus a separate highlight). Check Jolteon and a plain glTF viewer as well; see W-402.
  4. Apply `mn` through the TBN. r187 has `tbn` under `USE_NORMALMAP_TANGENTSPACE`.
  5. Sum the SSS term over lights and skip lights of zero intensity.
  6. Apply zone roughness and pores in one place, the bake or the shader.
  7. Give the tearline strip real UVs, u along and v across.
  8. Mirror every change to the Workbench copy (rule 10). In `tests/unit/test_phase1_lookdev_and_hair.py`, replace the assertions that only look for tokens (one of them asserts `MultiplyBlending`) with a check that the compiled fragment source contains `#define USE_UV`.
- **Accept:** in the Workbench viewer the compiled fragment shader of the skin material contains `#define USE_UV`; the console shows no blending error; an eye close-up with the occlusion mesh shown and hidden differs only by a soft darkening.
- **Risk:** a large visible change, because code that never ran starts to run. Review the strength of each feature. Decision D3 settles who reviews the new look and which features are on by default.
- **Depends on:** do together with W-101.
- **Source:** XCUT-1, XCUT-2, XCUT-13, SKIN-4; `verdicts/XCUT.md` (c), missed defect 1.

### W-110 · P1 · [changes-output] · Fallback normals and albedo are cached under the real names and reused for good

- **Where:** `src/moppet/stages/ingest.py`, anchor `if np_f.exists() and ia_f.exists() and ir_f.exists():`, and the `except Exception as e:` around the Marigold call; `src/moppet/stages/matte.py`, anchor `_MODEL = AutoModel.from_pretrained(`; `src/moppet/mcp_server.py` (`moppet_ingest` and `moppet_build` have no `gpu_policy` parameter).
- **Problem:** when Marigold cannot run, ingest writes CPU-fallback normals, albedo and roughness under the same file names as real Marigold output. The next ingest finds the files and reuses them with no check, warning or marker. The fallback is taken when ComfyUI has a running or queued job; when free VRAM is under 6,144 MiB, and the DINOv2-large matting model the same process loaded a moment earlier counts against that; with `--cpu-only`; and on a missing model, an import error or an out-of-memory error. `gpu_policy` is `fail_fast` on every entry point, and the MCP tools cannot change it. Only the first run's `audit.json` mentions the fallback, and the next ingest rewrites that file. These maps drive the face fit (normals) and the skin albedo and roughness.
- **Grade:** V.
- **Change:**
  1. Write a sidecar next to the three files with the backend, model id and revision, resolution and date. Treat files without a sidecar, or with a fallback backend, as missing when the GPU path is wanted.
  2. When CUDA exists and the user did not ask for CPU, do not fall back silently: wait, or stop with a clear error. Keep the fallback for machines without CUDA and for `--cpu-only`.
  3. Move the DINOv2 model off the GPU before the Marigold guard measures free VRAM (W-308).
  4. Add `gpu_policy` to the MCP tools. Write the backend used for each view into `audit.json` and `metrics.json`.
- **Accept:** with ComfyUI busy, a build waits or fails; it never finishes with fallback maps unless `--cpu-only` was given. `metrics.json` names the backend.
- **Risk:** existing run folders may hold fallback maps that cannot be told from real ones. Re-ingest anything used as a baseline.
- **Source:** INGEST-1, ORCH-4, INGEST-10; `verdicts/INGEST.md` (a).

### W-111 · P1 · [same-output] · Stage code prints to stdout inside the MCP server

- **Where:** `src/moppet/mcp_server.py`, anchor `mcp.run()`; `src/moppet/pipeline.py`, anchor `print(f"[eval] mesh hygiene exit {r.returncode}")`; `src/moppet/stages/hair_fit.py`, anchor `log=print)`; `src/moppet/fit3d/body_cam.py` (`log(f"body camera {kind}: …")`).
- **Problem:** `mcp.run()` uses the SDK's default transport, stdio (confirm in the installed SDK; the validator could not read `.venv`). Stage code prints to stdout during a build, which puts non-JSON lines into the JSON-RPC stream. Builds also run inside the server process, so one build blocks the server for its whole length, and models loaded during it stay on the GPU afterwards.
- **Grade:** V for the prints; the transport is to be confirmed.
- **Change:** run each build in a child process (`sys.executable -m moppet.cli build …`) and return its log path. This also releases VRAM when the build ends. At the least, wrap tool bodies in `contextlib.redirect_stdout(sys.stderr)`.
- **Accept:** capture the server's stdout during a build through the MCP tool: every line parses as a JSON-RPC frame. `nvidia-smi` shows no memory held by the server after the call.
- **Source:** ORCH-7; `verdicts/ORCH.md` (c).

### W-112 · P1 · [changes-output] · Tools and commands that report success and do nothing

- **Where:** `src/moppet/mcp_server.py`, `src/moppet/cli.py`.
- **Grade:** V for every row.

| Entry point | What happens today | Change |
|---|---|---|
| `moppet_refine_morphs(rebuild=True)` | Rebuilds from `fit_face`. `base.targets` is read only by the base stage, so the edit has no effect until someone rebuilds from `base`. | Rebuild from `base`. |
| `moppet_refine_bezier_pins` | Writes `bezier_pins.json` and `face.bezier_pins_path`. Nothing reads either. Returns `ok: True`. | Return `ok: false` with "not implemented", or wire `fit3d/bezier_pin_fit` in (D4). |
| `moppet_sculpt_cycles` | Described as "Configure or execute". Writes a config file and sets `enable_sculpt_cycles`, which is already true by default. Nothing reads either. | As above. |
| `moppet_export_lod`, `moppet_fit_wardrobe`, `moppet_render_pass` | `_load_project_mesh` falls back to a synthetic humanoid when the project has no mesh. The tool still returns `ok: True`. | Return `ok: false` unless a preview flag was passed. |
| `moppet_fit_wardrobe` | Fits garments, then writes only statistics to `06_wardrobe/wardrobe_spec.json`. No geometry is saved, and nothing reads the folder. | Save the garment arrays. Do not add binary files to the snapshot list: `_capture_tracked_files` reads tracked files as text. |
| `moppet_set_expression` | Drops the wrinkle weights: `compute_wrinkle_region_weights` returns a tuple and the code tests `isinstance(res, dict)`. Writes `expression_state.json`, which nothing reads. | Store the three weights in order (R, G, B). Decide who reads the file. |
| `moppet_set_hair_style_and_dye` | `root_color` and `tip_color` are written to `hair_dye_override.json` and never read. The hair stage emits no dye extras. | Wire in, or say it is not implemented. |
| CLI `moppet export-lod` | Always raises `AttributeError`: it reads `recipe.base.species_tier`, and `BaseParams` has no such field. | Read the tier from the base manifest, which has it. |
| CLI `moppet lipsync --audio x.wav` | `--transcript` defaults to "Hello from Vela Marr reporting live." With only `--audio`, that sentence is animated over the audio's length. A missing audio file is ignored. | Default to none. Fail when there is neither a transcript nor a readable audio file. |

- **Accept:** a unit test per row. The existing test that asserts `ok` for the no-op tools (`tests/unit/test_phase4_wardrobe_lod_passes_and_mcp.py`) changes with them.
- **Source:** FACE-3, ORCH-3, ORCH-8, ORCH-9, ORCH-10, XCUT-3, FIT-3, RIG-2, RIG-4, RIG-5; `verdicts/RIG.md` further defect 3.

### W-113 · P1 · [changes-output] · Recipe settings that are ignored, misnamed or accepted without validation

- **Where:** `src/moppet/pipeline.py`, anchor `setattr(recipe, section, sub.model_copy(update=updates))`; `src/moppet/schema.py`; `src/moppet/stages/bake_skin_pbr.py`, anchor `strength=float(getattr(params, "body_harmonize_strength", 0.96)),`.
- **Problem:**
  - `patch_recipe` and `init_recipe` use `model_copy(update=…)`, which skips validation. A misspelt key vanishes on save. An out-of-range value is written to `recipe.json`, and then every `load_recipe` raises.
  - The skin bake reads five names with `getattr` that are not fields of `SkinParams`: `body_harmonize_strength`, `body_harmonize_grain`, `body_albedo_path`, `uv_dilate_iterations`, `eye_occlusion_opacity`. The code's defaults always apply. Body harmonisation cannot be turned off, and no body texture can be supplied.
  - Eight `SkinParams` fields are read by no stage: `brow_skin_suppression`, `blink_lid_blend`, `freckle_contrast`, `eyeshadow_strength`, `harmonize_body_oklab`, `harmonize_strength`, `sss_falloff_rgb`, `wrinkle_strength`. `SKILL.md` line 27 tells the agent to tune `brow_skin_suppression`.
  - `HairParams.max_triangles` is not read by the hair stage. `HairParams.mode` is only ever compared with `"gaussian_splats"`.
  - `FaceFitParams`: `bezier_pins_path`, `morph_preset_path`, `enable_auto_rerig` and `enable_sculpt_cycles` are read nowhere.
  - `BaseParams`: `targets` and the phenotype are ignored when `source_blend_path` is set. The Vitruvian adapter ignores `arms_down`, `arm_deg`, `fore_deg` and `stance_m`.
- **Grade:** V.
- **Change:** validate on patch (`type(sub).model_validate({**sub.model_dump(), **updates})`) and reject unknown keys there. For every field above, wire it in or delete it, and correct `SKILL.md` and the README to match. Have `refine` say which stage must be rebuilt for the field that changed.
- **Accept:** unit tests: patching an unknown key raises; `harmonize_body_oklab=False` leaves body texels unchanged; an out-of-range `texture_size` is refused before it is saved.
- **Risk:** wiring `harmonize_strength` in changes the default from 0.96 to 0.92. Compare the bake report's `body_harmonize_delta_e_after`.
- **Source:** SKIN-7, ORCH-3, HAIR-6, XCUT-3; `verdicts/SKIN.md` (d), missed defects 2 and 3.

### W-114 · P1 · [stricter-check] · The pipeline's own metrics compare the wrong things

- **Where:** `src/moppet/eval/score.py`, `blender/render_eval_views.py`.
- **Problem:**
  1. **Different photos.** The renderer picks a camera for each view kind by one rule (anchor `if prev is None or c.get("method") == "pnp_landmarks" …`). The scorer picks the reference photo by another (anchor `ref_by_kind[v.kind] = v`: the last view of the kind). Example: `03-01-front.png` and `03-07-front-smiling.png`. The fit drops the second by the token "smil"; the scorer does not. The render from the first photo's camera is scored against the smiling photo. The scorer also ignores the `calibrated` flags the renderer returns, so it can score a fallback orbit render.
  2. **Silhouette IoU.** `_silhouette_iou` crops each mask to its own bounding box and resizes each to 256² (anchor `a = crop_norm(ref_b)`), which removes errors of scale, position and aspect. The newest run still scores only 0.74 to 0.78.
  3. **Identity.** The newest run reports `"identity_backend": "local_hog_descriptor"`: the learned model was not available and a HOG descriptor replaced it silently. The comparison is the whole photo against a render on a transparent background. The model is loaded again on every call, on the CPU.
  4. **Normal cosine.** The normal pass hides only the hair. Lashes, brows and eye meshes are rendered with their beauty materials inside the skin mask.
  5. `blink_closure_gap_mm` and `nostril_dark_ratio` are `null`.
  6. None of these numbers gates anything (W-102).
- **Grade:** V; M for the backend and the null values.
- **Change:**
  1. One function chooses the view for each kind from the set of solved cameras. Pass its choice to Blender in the config and use it in the scorer. Skip or flag a kind whose render was not calibrated.
  2. Report a pixel-aligned IoU, with both masks scaled together as `eval/tier_a.py` does, under a different key from the crop-normalised one.
  3. When the identity model is unavailable, write `null` with a reason. Crop both images to the face box. Load the model once.
  4. Hide every mesh except the body in the normal pass.
  5. Compute the two null metrics or remove the keys.
- **Accept:** `metrics.json` names the view used for each kind and the backend of every learned metric. The renderer's log names the same views.
- **Risk:** the numbers move. None of them feeds `eval/thresholds.yaml`; the acceptance numbers come from `eval/tier_a.py`.
- **Source:** INGEST-6, INGEST-7, INGEST-8, INGEST-9, XCUT-5; `verdicts/INGEST.md` (c), (d); `verdicts/XCUT.md` missed defect 2.

### W-115 · P1 · [stricter-check] · The acceptance table can print "all thresholds met" without checking the subjects in it

- **Where:** `eval/run_all.py`, `eval/tier_a.py`, `eval/export_checks.py`.
- **Problem:**
  1. **Tier A coverage.** Tier A loops over the cameras that exist (anchor `for name, c in cams.items():`), not over the input images. The brief says "Tier A, reprojection, every input image of every subject". Never scored: expression (`04-`) and viseme (`05-`) images, `06-` images (hands, eyes, teeth), eye close-ups, unknown kinds, copies, views with a missing or tiny mask, and any view whose camera solve raised. `n_images` is stored and compared with nothing. When `cameras_all.json` is missing, Tier A falls back to `02_face/cameras.json` and every body view drops out.
  2. **Asset checks.** The mesh, export and blendshape checks run once, on `--asset`, whose default is `runs/vela_marr/04_hair/character_final.glb` (anchor `ap.add_argument("--asset", default=str(root/"runs/vela_marr/04_hair/character_final.glb"))`). No subject in the table has its own GLB checked. With another `--asset`, the blendshape check falls back silently to vela_marr's npz and the canonical landmark map.
  3. **three.js.** `check_three` returns `ok: None` when Node or the vendored three.js is missing, and the failure list only collects `ok is False` (anchor `if v.get("ok") is False`). A skipped load prints PASS.
  4. **Landmark files.** `tier_a.py` builds the path from the raw view name (anchor ``lp = c.get("landmarks_path") or str(run/f"00_ingest/{name}/landmarks.npy")``). Ingest sanitises folder names, so views with spaces or special characters lose their landmark error without a message.
  5. For `silhouette_orbit` views, the camera's five parameters are fitted to the same mask the view is then scored against. The brief asks for a solved camera per image, so this is by design, but the row does not say what the camera was fitted to.
- **Grade:** V.
- **Change:**
  1. Build the Tier A rows from `00_ingest/audit.json`. Give every input without a camera a row with `status: "no_camera"`. Print scored and total counts. Fail the subject unless each unscored view is on an explicit exclusion list (decision D5).
  2. Run the three asset checks for each reference subject on its own GLB, npz and `.blend`. Remove the vela_marr fallbacks: a missing input is an error and a FAIL. Reuse hygiene's stored results when the GLB hash matches (W-201).
  3. Make a skipped three.js load a failure by default.
  4. Use `Path(c["masks_dir"]).parent / "landmarks.npy"`.
  5. Add to each row what the camera was fitted to and with how many free parameters.
- **Accept:** every reference row prints its own mesh, export and blendshape verdicts and its scored and total counts. With `node` hidden from PATH, export-load fails.
- **Risk:** OVERALL may turn to NOT MET. Report it with evidence (rule 1).
- **Source:** EVAL-3, EVAL-4, EVAL-8, CAM-2; `verdicts/EVAL.md` (a) to (c); `verdicts/INGEST.md` further defect 2.

### W-116 · P1 · [stricter-check] · A shipped default was tuned on a test subject

- **Where:** `EXPERIMENTS.md` line 10; `src/moppet/stages/refine_face.py`, anchor `basis="rbf", lam_ridge=0.1,`; `eval/sweep_oracle.py` (anchor `s = 2001`); `eval/diag_sweep.py`, `diag_sweep2.py`, `diag_cover.py`, `diag_match.py`, `diag_signal.py`.
- **Problem:** rule 6. `eval/synthetic/make_synth.py` line 1 also says "seeds >= 1000 are never used for tuning". `EXPERIMENTS.md` records a ridge sweep on subject 2001's Tier B error: "1e-3 2.32, 1e-2 1.78, 0.1 1.74, 0.4 1.95, 1.5 2.23". The minimum, 0.1, is the shipped default. `sweep_oracle.py` searches fit weights against `gt_2001`, and the `diag_*` scripts calibrate thresholds on 2001 and 2002. Subjects 2001 to 2005 are rows of the acceptance table.
- **Grade:** V.
- **Change:** generate a tuning set with new seeds (`python eval/synthetic/make_synth.py 3001 3002 3003`). Point every sweep and diagnostic default at it. Choose `lam_ridge` again on the new set, and any other value that was chosen on 2001 to 2005. Record in `EXPERIMENTS.md` what was re-selected. Until then, have `run_all.py` label rows 2001 to 2005 as not held out. Decision D6.
- **Source:** EVAL-10.

### W-117 · P1 · [changes-output] · The reference rows of the acceptance table are scored on meshes that have no rig

- **Where:** `src/moppet/fit3d/full_sil_fit.py`, anchors `sc.export(str(out_glb))` and `if cams[vn].get("method") == "pnp_landmarks":`; `eval/run_all.py`, `ref_row`, anchor `for r in ("full6", "full5", "full4", "full3", "full2", "full")`; the scripts in `out/exp_robbi/` and `out/exp_zyra_masks/`.
- **Problem:**
  1. `full_sil_fit` is a standalone tool. It fits body and hair to the silhouettes, then writes the result over `04_hair/character_final.glb` with `trimesh`, which writes no skin weights, bones or morph targets. The `.blend` and `face_fitted.npz` keep the unfitted shape. If hygiene runs afterwards, it rebuilds the GLB from that `.blend` and the fit is lost; the polished cameras then no longer match the geometry. The tool also re-solves `profile_calibrated` cameras as level orbit cameras.
  2. `eval/run_all.py` takes each reference subject from the first of `full6`, `full5`, `full4`, `full3`, `full2`, `full` that has a `05_eval/cameras_all.json`. The newest of these folders are the ones this tool wrote. The code comment calls the row "the shipped character".
  3. The rig, blendshape and export checks of the same table run on a different file (W-115). So the verdict joins the silhouette scores of meshes without a rig with the rig checks of another asset. No one file is shown to pass both.
- **Grade:** V for the code, M for its effect:
  - Of the 56 final GLBs under `out/`, 13 were written by trimesh. All 13 are in `full5*` and `full6*` folders, and all have 0 skins, 0 bones and 0 morph targets.
  - Rows 1001, 1003 and 1005 resolve to `out/full6/subj_<s>`. All three files are trimesh-written. Row 1005 was built by `out/exp_zyra_masks/build_full5_zyra.py` and `run_full6_zyra.py`, which replace the ingest masks and then call the tool.
  - Row 1004 resolves to `out/full6/subj_1004`: one mesh named `robbi_body`, 55,996 triangles, 0.54 m tall, no skin. `out/exp_robbi/hygiene_robbi.py` made it by voxel-remeshing a mesh that Pixal3D generated; the moppet pipeline did not build it. `report.md` describes this route. `LICENSES.md` lists Pixal3D as "TEST ONLY - commercial decision deferred to owner" (rule 4). Row 1002 is marked not applicable in the code, by an owner ruling.
  - The body fit moves the feet. In the ten human files among the 13, the lowest body vertex lies between 33 mm below and 59 mm above z = 0. In every GLB the pipeline built itself it is 0.8 mm above (2.2 mm on the Vitruvian base).
- **Change:** decision D11. If the fit is part of the product, make it a pipeline step that applies the per-vertex displacement in Blender to the basis, every shape key and the joints, and writes `.blend`, npz and GLB together. Transfer displacements per vertex; evaluating the RBF again does not reproduce the clamped result. If it is not, write its output to a preview file and stop scoring it as the shipped asset. Keep `profile_calibrated` cameras out of the polish; keep polishing `canonical_portrait` guesses. Either way, constrain the body fit so that the lowest vertex stays on z = 0 (rule 8), and have `run_all.py` state in each reference row which file it scored and whether that file has a skin and morph targets.
- **Accept:** every reference row of `run_all.py` names a GLB with one skin, at least 20 bones and at least 50 morph targets, whose lowest vertex is within 2 mm of z = 0; or the row is labelled as a preview and left out of the verdict.
- **Depends on:** W-005, W-115.
- **Source:** CAM-4, CAM-5; `verdicts/CAM.md` (d); the measurements are in Appendix A.3.

### W-118 · P2 · [stricter-check] · `moppet deliver` can crash, or report success after a failed export check

- **Where:** `eval/make_deliverables.py`, anchors `cams = json.load(open(run / "05_eval/cameras_all.json"))` and `except Exception as e: print("export check failed:", e)`.
- **Problem:** there is no fallback when `cameras_all.json` is missing, and the pipeline swallows a failed camera solve, so `deliver` then crashes. An export check that returns `passed: False` is written to JSON while `deliver` prints "deliverables written" and exits 0. `06_deliver/metrics.json` is a copy of the pipeline's own metrics, not the Tier A numbers. The IoU printed on the heatmaps comes from `body_cam._sil`, which is not the Tier A rasteriser.
- **Grade:** V.
- **Change:** fall back to `02_face/cameras.json`; exit non-zero when the export check fails; write `{"pipeline": …, "tier_a": …, "export_check": …}`; use `metrics.silhouette` and `metrics.iou` for the heatmaps.
- **Accept:** the IoU on each heatmap equals `tier_a(run)[view]["iou"]`.
- **Source:** EVAL-11; `verdicts/ORCH.md` further defect 2.

### W-119 · P2 · [stricter-check] · Checks read an npz that hygiene's Blender step may have left behind

- **Where:** `blender/mesh_hygiene.py`, anchor `V_clean = _clean_body_blender_tri_si(body, V_clean, V_base)`; `eval/run_hygiene.py`, the promotion of `face_fitted_clean.npz` (anchor in W-102).
- **Problem:** `run_hygiene.py` writes the cleaned npz before Blender starts. In Blender, a second pass looks for overlaps that the Python pass missed. When it finds any, it moves body vertices again: head vertices step back toward the unfitted base shape (a quarter of the way per iteration, up to 28 iterations), and other vertices are smoothed and pushed inward by 0.7 to 1.1 mm per iteration. Only the GLB and the `.blend` receive those positions. The npz that is promoted to `02_face/face_fitted.npz` keeps the earlier ones, and about ten readers use it: the landmark error of Tier A, the blendshape checks, the camera solves, the pin-map tools. So the numbers can describe a mesh that differs from the one shipped. Neither step records how far it moved the fitted face.
- **Grade:** R. The Blender pass returns early when it finds no overlaps, so on many runs the two meshes are equal. How often and how far they differ needs a measurement.
- **Change:**
  1. Measure first. After hygiene, compare the body vertex positions in `character_final.blend` with `verts` in the promoted npz, and record the maximum and the 99th percentile in `hygiene_report.json` (W-102). Do not compare with the GLB's positions directly: the GLB is Y up and its vertices are split at UV seams.
  2. If they differ: have Blender write the final body positions to a file, and build the promoted npz from them.
  3. Record in the same report how far hygiene moved the fitted face from the fit (maximum and 99th percentile over the face region), from the `rest_stats` and `morph_stats` that `clean_rest_mesh` and `clean_morph_deltas` already return and that `main()` drops.
  4. Never write Blender's body UVs into the npz. Hygiene collapses some of them (W-438), and the npz is the reference for the fixed UV layout (rule 2).
- **Accept:** the report shows a maximum difference below 1e-5 m between the `.blend` body and the npz, on the baseline and on one run where the Blender pass moved vertices.
- **Depends on:** W-102.
- **Source:** BLENDER-6.

### 3.4 Phase 2: wall-clock time

Section 2.1 gives the measured baseline. Do W-003 first, so that every item here can be timed before and after.

### W-201 · P2 · [same-output] · The same asset checks run up to three times; store results by GLB hash

- **Where:** `eval/run_hygiene.py`, anchor `ec = EC.check_exports(str(final_glb.resolve()), str((out_dir / "export_check").resolve()))`; `eval/run_all.py`, the three calls on `a.asset`; `eval/make_deliverables.py`, anchor `r = EC.check_exports(`; `eval/export_checks.py`, `check_blender`.
- **Problem:** hygiene verifies the cleaned asset with the mesh check, the export check (Node, then three Blender launches) and the blendshape and range-of-motion check (one more Blender launch). `run_all.py` runs the same three checks again when it is pointed at that GLB, and `moppet deliver` runs the export check a third time. Hygiene keeps only `bs_report.json`; the mesh and export verdicts are printed and lost.
- **Grade:** V; M for the time: verification is 2.7 min a run (median), of which the range-of-motion check is 2.1 min.
- **Change:**
  1. Have each check write its result next to the GLB with the GLB's SHA-256 and a checker version string: `mesh_check.json`, `export_check.json`, `bs_report.json`. W-102's `hygiene_report.json` can hold all three.
  2. In `run_all.py` and `make_deliverables.py`, reuse a stored result when the hash and the version match. Recompute otherwise.
  3. In `check_blender`, do the FBX and USD re-imports in the one Blender process that wrote them, after `read_factory_settings(use_empty=True)`. Three launches become one.
- **Accept:** a second `run_all.py` on unchanged GLBs starts no `blender.exe`; the verdicts are identical to the first run.
- **Risk:** a stale result after a checker changes. The version string covers it.
- **Depends on:** W-102, W-115.
- **Source:** EVAL-4; `verdicts/EVAL.md` (f).

### W-202 · P2 · [same-output] · The range-of-motion analysis repeats work for each of its 84 poses

- **Where:** `eval/blendshape_checks.py`, `analyse_rom` (anchors `Vp = d["poses"][i].astype(np.float64)[rep]` and `pairs = self_intersecting_pairs(Vp, Fg)`); `region_penetration` (anchor `vn = vertex_normals(V, F)`); `blender/rom_pose_eval.py`, anchor `np.savez_compressed(cfg["out_npz"], rest=rest, faces=faces, pose_names=np.array(names), poses=np.array(results))`.
- **Problem:**
  1. `d` is an `NpzFile`. `d["poses"]` reads and inflates the whole (84, V, 3) float64 array on every access, and the loop accesses it once for each pose: 84 full decompressions of a file that Blender compressed a moment earlier and that is deleted right after.
  2. For each pose the whole welded body goes through the self-intersection test, although only pairs that involve a moved triangle can be new.
  3. `region_penetration` recomputes the vertex normals of the same mesh for each of three regions: 405 calls where 135 are enough.
- **Grade:** V for the code; M for the baseline (2.1 min median for the range-of-motion step, 0.3 min for the morph checks, from `timing_s`). The saving is not measured.
- **Change:**
  1. `poses = d["poses"]` once, before the loop. Write the file with `np.savez` in `rom_pose_eval.py`.
  2. Per pose, restrict the test to pairs with at least one moved triangle. **Do not use the reviewer's version of this fix** (it finds neighbours from rest positions and misses a fingertip that reaches the palm, or a forearm that reaches the upper arm, which are the failures the check exists for). Build the neighbour search on the posed positions, or run the existing broad phase and keep the pairs where either triangle moved.
  3. Compute the normals once for each evaluated mesh and pass them to `region_penetration`.
- **Accept:** `rom["poses"]` and `morphs` in the result are identical before and after on the baseline asset; `timing_s.rom` is lower.
- **Source:** EVAL-2, EVAL-5, EVAL-6.

### W-203 · P2 · [same-output] · Inside mesh hygiene: the corrective keys are the largest phase

- **Where:** `blender/mesh_hygiene.py`: `_build_rom_psd_correctives`, `_compute_skin_rot_inv`, `_raw_ov_set`, `_find_issues`; `eval/run_hygiene.py`: `clean_rest_mesh`, `clean_morph_deltas`, anchor `raw_deltas = deltas.copy()`.
- **Problem and evidence (M):**

  | Phase | Median | Range |
  |---|---|---|
  | Corrective shape keys (`psd_*`) | 4.5 min | 1.7 to 5.7 |
  | Python clean of rest mesh and morphs | 0.9 min | 0.6 to 2.8, and 7.6 in the newest run |
  | Mesh check of the cleaned npz | 4 s | 256 s in the newest run, 474 s and 2,068 s in two others |
  | Everything else in Blender up to the export | 19 s | 6 to 71 |

  - The corrective-key solver works in Python over vertices: `_raw_ov_set` builds a list of about 53,000 `Vector` objects and a BVH twice per iteration, and `_compute_skin_rot_inv` loops over every vertex with quaternions for every key that is not clean yet (V).
  - The keys are rebuilt from nothing on every run, and the shipped GLB does not contain them (W-107).
  - `clean_rest_mesh` and `clean_morph_deltas` measure their own time (`seconds=`) and what they changed. `main` drops both results.
  - `raw_deltas = deltas.copy()` copies the whole morph array (about 85 MB) and is never read.
  - The npz mesh check normally takes 4 s. The three slow cases look like contention: the check picks `cuda` whenever a GPU exists, and other jobs were running. Its result records `seconds_broad`, `seconds_narrow` and `device`, and nothing stores them.
- **Change:**
  1. Decide D2 first. If the correctives leave the acceptance path, skip the phase (the config already has `skip_psd`) and save 4.5 minutes a run.
  2. If they stay: build `V_eval.tolist()` once per iteration and use it for both BVH builds. Vectorise `_compute_skin_rot_inv` with a (vertices, 4) bone-index and weight array, keeping the sign alignment of the quaternions exactly as it is. Reuse the keys when the body mesh and the weights are unchanged (hash, W-105).
  3. Write the two `*_stats` results and the mesh check's timing fields into `hygiene_report.json` (W-102). Delete `raw_deltas`.
  4. With timings from W-003, profile `clean_morph_deltas` before changing it. Nobody has looked at where its time goes.
- **Accept:** the body positions in the GLB and every corrective key are equal before and after within 1e-6; the per-key log lines (`[hygiene:psd] … CLEAN (0 SI, 0 fold)`) are the same; the phase time is lower.
- **Do not bother with:** `_exact_small_overlaps` (a quadratic loop that only the small brow and tearline meshes reach) and the BVH rebuild in `_clean_hair_cards`. The whole Blender part before the export takes 19 s.
- **Source:** BLENDER-11, BLENDER-14; `verdicts/BLENDER.md` further defects.

### W-204 · P2 · [same-output] · Five Python per-triangle rasterisers; make one fast one

- **Where:**
  - `src/moppet/stages/diff_raster.py`, `rasterize_zbuffer_np`, anchor `for fi in valid_f:`. Called by the face fit every 15 steps for each view (anchor `if step % 15 == 0:` in `refine_face.py`, 8 calls a view at the default 120 steps) and by the skin bake once per view.
  - `src/moppet/stages/bake_skin_pbr.py`, `rasterize_uv_geometry`, anchor `for fi in active_tris:`
  - `src/moppet/fit3d/body_cam.py`, `_sil`, anchor `cv2.fillConvexPoly(img, q, 255, lineType=cv2.LINE_8, shift=4)`
  - `eval/metrics.py`, `silhouette`, anchor `for p in np.round(tri[ok] * 16).astype(np.int32):   # shift=4 sub-pixel`
  - `src/moppet/fit3d/sfs_fit.py`, `id_buffer`: on the GPU, but with a fixed window per face; it drops every triangle wider than `smax` pixels without a message.
- **Problem:** each of these loops over triangles in Python. `rasterize_zbuffer_np` has no backface culling and fills face and barycentric buffers that the skin bake throws away. The face fit rasterises the whole frame at 256 or 320 pixels, where a head is 100 to 130 pixels wide, so its normal and silhouette losses work at 2 to 3 mm per pixel. A faster rasteriser would make a larger size affordable; whether cost was the reason for the small size is not known.
- **Grade:** V for the code. R for the size: nothing was timed.
- **Change:**
  1. Time `rasterize_zbuffer_np` on the subdivided head at the raster size of a default face fit, and the skin bake's two loops. Stop here if they are not significant.
  2. Write one rasteriser (face id, perspective-correct barycentrics, depth; depth-only mode) and call it from the fit and the bake. Bucket faces by screen size, so that no face is dropped.
  3. Cache the UV raster of the skin bake, `(face id, barycentrics)` per texel, by topology and texture size. The UV layout is fixed (rule 2), so it never changes between runs. W-302 and W-406 use the same cache.
  4. In the bake's z-buffer pass, give it only head and neck faces plus possible occluders.
- **Keep:** `eval/metrics.silhouette` is the Tier A scorer. It must go on drawing every face with supersampling. If it is made faster, the masks must be pixel-identical. Do not route it through a decimated or subset rasteriser.
- **Accept:** face and depth buffers agree with the old ones on more than 99.9 % of pixels on a test mesh; `uv_pos`, `uv_norm` and `uv_hw` in the bake pass `np.allclose`; the face-fit losses in the log are unchanged at the same raster size.
- **Risk:** raising the raster size afterwards is a separate `[changes-output]` step. Compare landmark error and normal cosine if you do.
- **Source:** FIT-10, FACE-9, SKIN-12, CAM-14, XCUT-7.

### W-205 · P2 · [changes-output] · The body-camera solve runs on every eval, on a sparse random subset of the mesh

- **Where:** `src/moppet/pipeline.py`, the call `solve_run_cameras(self.root)` in the eval stage; `src/moppet/fit3d/body_cam.py`, `solve_body_camera`, anchors `Fs = F[np.random.default_rng(0).permutation(len(F))[:max_tri]] if len(F) > max_tri else F` and `for dy in (0.0, -18.0, 18.0):`.
- **Problem:**
  1. Every eval solves a camera for each view that has no trusted face camera, and writes `05_eval/cameras_all.json`. The pipeline's own metrics never read that file. Its readers are `eval/tier_a.py`, `eval/run_all.py` and `eval/make_deliverables.py`.
  2. The cost function draws 6,000 randomly chosen triangles of about 126,000 (4.8 %), across all meshes. That is a speckle, not a closed silhouette, and the optimum of a speckle's IoU is not the optimum of the real one. Only the final IoU uses all faces.
  3. A head view gets 18 Nelder-Mead runs (2 heights, 3 focal lengths, 3 yaw starts) of up to 260 iterations. A body view gets 9. The yaw prior costs 0.13 at the ±18° starts, more than a silhouette can plausibly win back, so two thirds of the runs probably never win.
  4. SciPy's default simplex gives a coordinate that starts at exactly 0 a step of 0.00025, which is below one pixel on a piecewise-constant cost. That hits the front-view yaw and the log-focal start.
  5. A failed solve is logged and skipped. The view then disappears from Tier A (W-115), and `deliver` crashes when the whole file is missing (W-118).
- **Grade:** V; M for the time: 2.4 min in the newest run. The size of the bias and the share of useless restarts are R.
- **Change:**
  1. Solve on demand: skip when `cameras_all.json` is newer than the GLB, `02_face/cameras.json` and the masks (stamps, W-106), or move the solve to the first reader.
  2. Draw every face in the cost, with the rasteriser from W-204, or a closed decimated proxy. Decimation needs `fast_simplification`, a new dependency (rule 4). `sfs_fit.id_buffer` is not a substitute as it stands: it leaves holes too.
  3. Pass `initial_simplex` explicitly, as `cam_solve.py` already does.
  4. Measure how often a ±18° start wins on the baseline, then drop the starts that never do. A flat-bottomed yaw prior and a pitch parameter are a design change: check them on the synthetic set against `cameras_gt.json`, not on IoU.
- **Accept:** on the synthetic subjects, camera-centre and focal error against `cameras_gt.json` are no worse than before; the solve time drops; a second eval with unchanged inputs does not solve again.
- **Risk:** Tier A numbers for body, back and profile views change, because their cameras change.
- **Source:** CAM-1, CAM-7; `verdicts/CAM.md` (a), further defect 1.

### W-206 · P2 · [same-output] · Both Marigold pipelines are loaded from disk again for every view

- **Where:** `src/moppet/stages/ingest.py`, `_extract_marigold_or_fallback`, anchor `pipe_n = diffusers.MarigoldNormalsPipeline.from_pretrained(`.
- **Problem:** for each head view the function loads the normals pipeline, moves it to the GPU, deletes it, and does the same for the appearance pipeline. With N head views that is 2N loads of a model of Stable Diffusion 2 size.
- **Grade:** V. M for the baseline: ingest took 3.5 min for 33 views. The share of loading is not measured.
- **Change:** split ingest in two passes. Pass 1 does the per-view work and collects the views that need Marigold. Pass 2 takes the GPU guard once, loads one pipeline, runs it once per image, frees it, then does the same with the other pipeline. Do not pass a list of images in one call: the reference images differ in size and the preprocessor refuses that.
- **Accept:** the log shows two pipeline loads per ingest; `normal.npy`, `iid_albedo.npy` and `iid_roughness.npy` pass `np.allclose` against the baseline.
- **Risk:** with one guard for the whole ingest, either all views get Marigold or none does. That is what W-110 wants, so do the two together.
- **Depends on:** W-110.
- **Source:** INGEST-2.

### W-207 · P2 · [same-output] · The base stage rebuilds the same base mesh for every project

- **Where:** `src/moppet/base/mpfb2_hd_adapter.py`, `MPFB2HDAdapter.build`, anchor `run_blender_script("pose_arms.py", {"in_blend": str(blend_p), "out_blend": str(blend_p), "out_glb": str(glb_p),`; `blender/pose_arms.py`, anchors `np.savez(NPZ, **z)` and `for i, p in enumerate(kb.data): p.co = p.co + d[i]`; `blender/build_base_hd.py`.
- **Problem:** the output of the base stage depends only on the base parameters and the scripts, yet every project builds it again: two Blender launches (25.9 s and 16.9 s measured), the GLB exported twice and patched a third time, the npz written compressed and then rewritten uncompressed, and a `.blend1` left behind because `pose_arms` saves over its input. `pose_arms.bake` moves every vertex of every shape key in a Python loop. On disk there are 158 copies of `base_hd_head.npz` (3.2 GB), most of them holding the same arrays.
- **Grade:** V; M for the times and sizes.
- **Change:**
  1. Run the pose step inside `build_base_hd.py`: one launch, one GLB export, one `np.savez_compressed`. Keep the command-line mode of `pose_arms.py`. Do the bake with `foreach_get` and `foreach_set`.
  2. Cache the stage. Key: the base parameters, the SHA-256 of the Blender scripts involved, the Blender version, the MPFB add-on and asset version, and the hash of the source `.blend` if one is set. Store under one shared folder and hard-link each file into `01_base` (`os.link`, file by file; NTFS cannot hard-link a folder). Rewrite the paths in the manifest.
  3. Never write a linked file in place. Today the only writer after the build is hygiene's promotion, and it touches `02_face` and `04_hair`.
- **Accept:** a second project with the same base parameters finishes `base` in under 2 s; the arrays in `base_hd_head.npz` and the `glb_probe` output of `base_hd.glb` equal the baseline (compare arrays, not file bytes; a zip carries timestamps).
- **Risk:** an incomplete cache key gives a stale base. Include everything listed.
- **Related:** W-418 (the eye-socket centres in the manifest are measured before the pose step). Fixing that changes the manifest, so do it as a separate commit.
- **Source:** ORCH-5, BLENDER-8.

### W-208 · P3 · [same-output] · Skin bake: an invisible brow mesh is built with every shape key

- **Where:** `src/moppet/schema.py` (`include_3d_brows` defaults to true); `blender/build_lashes_brows.py`, `_bind_shape_keys_by_nearest`, anchor `kb_co = np.array([v.co[:] for v in kb.data], dtype=np.float64)`; `blender/apply_skin_pbr.py`, anchor `if "brow" in mlow or "tearline" in mlow:`.
- **Problem:** the base stage builds 3D brow cards and binds all 67 shape keys to them, reading the whole base mesh in a Python list comprehension once per key. The skin stage then sets the brow material to alpha 0 without condition, and the viewer hides brows unless `use_3d_brows` is set, which nothing sets. The mesh is exported and never seen. The lash texture is also built when lashes are switched off.
- **Grade:** V.
- **Change:** default `include_3d_brows` to false, or make the skin stage and the viewer honour it. In `_bind_shape_keys_by_nearest`, read coordinates with `foreach_get` and write with `foreach_set`. Build the lash texture only when lashes are on. Check that hygiene's `"eyebrow"` branch tolerates a missing mesh.
- **Accept:** `glb_probe` lists no eyebrow mesh, or a visible one; the lash shape keys in `01_base` pass `np.allclose` against the baseline; the base stage is faster.
- **Source:** SKIN-8.

### W-209 · P3 · [same-output] · Ingest and scoring: smaller repeats

- **Grade:** V for each row.

| What | Where (anchor) | Change |
|---|---|---|
| Duplicate images are processed in full, then filtered out by name in about ten places. A duplicate with another name is counted twice in the face fit. | `ingest.py`, `if p.name.lower() not in ignored_names and "palette" not in p.stem.lower()` | Hash the decoded pixels. Skip a duplicate, warn, and record `duplicate_of`. Check `eval/tier_a.py` (it lists the ingest folders) and `full_sil_fit.py` (it copies cameras onto "- Copy" views). |
| Three near-copies of the MediaPipe call. Each builds a new detector per image and never closes it. Scoring detects again on images whose landmarks are on disk. | `ingest.py` `_detect_landmarks_view`; `base/landmark_map.py` `detect_mediapipe_landmarks_2d`; `ingest/face_landmarks_v2.py` `_run_mediapipe_rgb`; `eval/score.py` | One helper with one cached detector. In `score.py`, load `landmarks.npy` for the reference and detect each render once. Check equality on RGBA files. |
| Ingest writes `landmark_visibility.npy`, `eyelid_landmarks.npy`, `profile_landmarks.json` and a yaw estimate for every view. Nothing reads them. | `ingest.py`, `lm_vis_path = str(v_dir / "landmark_visibility.npy")` | Remove the block, or wire the profile landmarks into the face fit. Keep the schema fields optional. |
| The eval render includes `eval_body_front.png`, which the scorer never reads. | `blender/render_eval_views.py`, the `("body_front", …)` entry | Drop the entry. |
| `hair_atlas_depth_ao.png` is written on every hair build and has no reader in `src`, `blender`, `web` or the Workbench. The card normals, tangents, `root_tip` and `strand_id` are built and then dropped. | `src/moppet/stages/hair_atlas.py`; `src/moppet/stages/hair_fit.py` | Write the atlas only on a debug flag. `tests/unit/test_skin_and_hair.py` asserts the `depth_ao` key and `tests/unit/test_phase1_lookdev_and_hair.py` asserts the normals and `root_tip`; change them in the same commit. |
| `04_hair/isolated_hair/*.png` (five files of about 2.5 MB) are written on every hair build. | `src/moppet/stages/hair_fit.py` | Find the reader first. If there is none, write them only on a debug flag. |

- **Accept:** the stage outputs that have a reader are byte-identical on the baseline, and the Tier A rows are the same.
- **Source:** INGEST-5, INGEST-12, INGEST-13, INGEST-14, HAIR-12.

### W-210 · P3 · [same-output] · Fits: repeated solves, and the known-camera path

- **Grade:** V for each row. Nothing here was timed, so measure before changing (rule for grade R applies).
- The known-camera path (`face.known_cameras`) is off by default. Only `eval/run_synth_cli.sh` sets it, to build the synthetic subjects of the acceptance table.

| Path | What | Where (anchor) | Change |
|---|---|---|---|
| Default | Deformation transfer recomputes constant edge vectors for each of 67 morphs and issues 201 single solves. | `stages/deformation_transfer.py`, `out[i] = self.transfer_morph_delta(morph_deltas[i])` | Precompute once, solve all right-hand sides in one call. The gain is modest; the factorisation is already shared. See W-411 first. |
| Default | `face_fitted.glb` is exported with 67 morphs and patched on every fit. Only a fallback reads it. | `blender/apply_face_fit.py`, the `export_scene.gltf` call | Skip it behind an explicit recipe flag. Keep it when `fit_face` is the last stage of the build: then it is the only viewable output. |
| Coarse target set | The same target GLB is rendered in Blender and run through MediaPipe in the face stage and again in the hair stage. | `stages/nricp_wrap.py`, `align_target_head_by_landmarks` | Cache the alignment by the SHA-256 of the GLB and the render size. |
| Coarse target set | N-RICP factorises the same matrix three times per iteration. | `stages/nricp_wrap.py`, `solved[:, c] = spsolve(A, rhs[:, c])` | `splu` once, solve the three columns together. |
| Known cameras | Each round rasterises every view once per reference view: n² full-resolution id buffers where n are distinct. | `fit3d/sweep_fit.py`, `dm = _depth_map(X, Ft, ob, dev)` | Rasterise each view once per round and pass the result in. |
| Known cameras | `id_buffer` evaluates a fixed 40×40 window per face (120 KB of VRAM per face) and drops faces wider than 40 px without a message. The holes then pass the occlusion test. | `fit3d/sfs_fit.py`, `ok = ((hi - lo) <= smax).all(1)` | Bucket faces by size (W-204). Log dropped faces. This part changes results where holes are filled. |
| Known cameras | The plane sweep loops in Python over each depth hypothesis and recomputes terms that do not depend on it. | `fit3d/sweep_fit.py`, `for j in range(nd):` | Process 8 to 16 depths per iteration. |
| Known cameras | RootSIFT matching is brute force on the CPU, up to 45,000 by 45,000 descriptors per view pair. | `fit3d/sweep_fit.py`, `bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)` | Mutual nearest neighbours on the GPU. |
| Known cameras | Each view keeps a second full-resolution float32 copy of its features on the CPU (20 bytes a pixel). | `fit3d/sweep_fit.py`, `feat=feat,` | Keep only the one channel that is read. |
| Manual `full_sil_fit` | `fit_body` builds a dense RBF basis and dense normal equations, four times per iteration: gigabytes of temporaries for the body. | `fit3d/body_fit.py`, `d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1)` | Sparse basis. Truncate at 4.3 σ for a relative error of 1e-4; 3 σ leaves 1.1 %. |

- **Source:** FIT-5, FIT-6, FIT-7, FIT-11, FIT-13, FIT-14, FACE-11, FACE-13, HAIR-10, BLENDER-12, CAM-12.

### W-211 · P3 · [same-output] · Acceptance scorer: work that no reported number needs

- **Where:** `eval/tier_b.py`, anchor `def visible_mask_points(gt_verts, gt_faces, S, cams, n=10_000_000, W=2048, H=2048, cos_min=0.1, eps=0.0008, device="cuda"):`; `eval/run_all.py`, the synthetic loop.
- **Problem:** whenever cameras are passed, `tier_b` samples ten million points on the ground-truth mesh and scatters a 2048² z-buffer per camera, for a `mean_vis_mm` value that `run_all.py` never reads. It also assumes every camera is 2048 by 2048. In the synthetic loop, `run_all.py` renders the unchanging ground-truth silhouette of every view on every run (and the 45° view twice), decodes a reference image it never uses, and indexes `NpzFile` objects inside the loop, which reads the arrays from disk each time.
- **Grade:** V.
- **Change:** add `with_visible=False` to `tier_b` and pass `True` from `score_gt.py`, `sweep_oracle.py` and `moge_single.py`. Keep `cams=` in the first `run_all.py` call, which needs it for the observable variant; drop it from the single-view call. Use each camera's own width and height. Cache the ground-truth silhouettes by the modification time of `gt_head.npz` and `cameras_gt.json`. Load the npz arrays into plain dicts once.
- **Accept:** `out/run_all.json` is identical before and after; the synthetic loop is faster.
- **Source:** EVAL-7, EVAL-12.

### W-212 · P3 · [same-output] · The `cam_solve` harness

`fit3d/cam_solve.py` is reached only from `eval/run_cam_solve.py`. The pipeline never calls it.

| What | Where (anchor) | Change |
|---|---|---|
| The MediaPipe lookup imports a name that does not exist; the error is swallowed, and `MOPPET_MP_MODEL` is ignored. The fallback finds `assets/face_landmarker.task` quickly, so this costs correctness of configuration, not time. | `from moppet.core.paths import find_mediapipe_model` | Import `find_mediapipe_face_model`. |
| A new `FaceLandmarker` is built for every image and never closed, and the seed images are detected up to four times. | `_detect_mediapipe_2d` | One detector per `solve`, closed at the end. Memoise detections by view. |
| Bundle adjustment rebuilds identical normal equations after every rejected step, and its stop test almost never fires. | `_schur_ba`, `if rel < 1e-10:` | Rebuild only after an accepted step. Stop at `rel < 1e-6`, at maximum damping, or after five rejections. This changes results slightly. |
| `[stricter-check]` When the template or MediaPipe is missing, `solve` returns cameras in the bundle-adjustment gauge, not in the world frame, with no flag. The back view is then placed in another frame. | `s_tot, R_tot, t_tot = 1.0, np.eye(3), np.zeros(3)` | Return a `registered` flag. Raise, or mark every camera, when it is false. |
| `[changes-output]` World registration and iris scale use the first two views that have landmarks, which can include a profile. | `use_idx = [vi for vi, _ in lm_views[:2]]` | Rank views by frontalness. Add the visibility test as a second pass after a first registration. |
| `[changes-output]` The back-view focal length is clamped to 3,000 to 4,500 px whatever the image size. | `ref_focal=min(max(med_f * 0.85, 3000.0), 4500.0)` | Clamp relative to the image: [0.7, 5.0] × max(W, H), as the multistart guard does. |

- **Accept:** `python eval/run_cam_solve.py 2001 2002 2003` reports medians no worse than before for the rows marked as changing, and identical ones for the others.
- **Source:** CAM-8, CAM-9, CAM-10, CAM-11, CAM-13.

### 3.5 Phase 3: disk and memory

Section 2.2 gives the measured baseline: 80.8 GB in `out/`, half of it ingest data, a third of it exact duplicates.

### W-301 · P1 · [same-output] · The skin bake allocates 12 GiB to tile a 512-pixel pore texture

- **Where:** `src/moppet/stages/bake_skin_pbr.py`, `run_bake_skin_pbr`, anchor

  ```python
  reps = max(1, tex_size // 512) * 8
  tiled_pore = np.tile(pore_tile, (reps, reps, 1))[:tex_size, :tex_size]
  ```

- **Problem:** at the default `texture_size=4096`, `reps` is 64 and `np.tile` builds a float32 array of 32,768 × 32,768 × 3, which is 12.0 GiB. The slice keeps the first 4,096 texels and is a view, so the whole buffer stays alive until the function returns, through the Blender launch. At 8192 it is 48 GiB, so an 8K bake cannot run, although the schema allows it. The `* 8` changes nothing in the output.
- **Grade:** V (the arithmetic was re-derived by the validator). The peak was not measured; W-003 will show it.
- **Change:** `reps = -(-tex_size // 512)` (ceiling division). Keep the `rnm_blend` call as it is, so the output stays bit-identical. `del tiled_pore` after its last use.
- **Accept:** the SHA-256 of `skin_normal.png` is unchanged; the peak memory of the skin stage drops by about 12 GiB.
- **Source:** SKIN-1.

### W-302 · P2 · [changes-output] · The skin projection works in float64 over the whole atlas

- **Where:** `src/moppet/stages/bake_skin_pbr.py`, `project_multiview_skin_uv`, anchor `pts_cam = (uv_pos.astype(np.float64) @ R.T) + t[None, None, :]`.
- **Problem:** at 4K every (H, W, 3) float64 array is 403 MB, and each view creates about six of them plus several (H, W) ones: 2 to 2.5 GB of transient memory per view. Only head and neck texels are valid; the rest of the work is thrown away.
- **Grade:** V. The share of valid texels was not measured (`uv_valid.mean()`); measure it first, because the saving depends on it.
- **Change:** work in float32. Before the view loop, gather the valid texels once (`np.flatnonzero(uv_valid)`) and compute per view only for those. For `cv2.remap`, pack them into maps of shape (ceil(M / 4096), 4096): a (1, M) map fails, because OpenCV limits map dimensions to 32,767. Scatter back to the full atlas only for the steps that blur in 2D. The UV raster cache of W-204 gives the packed indices.
- **Accept:** mean absolute difference of `skin_albedo.png` and `skin_roughness.png` under 0.5/255; `uv_coverage_pct` unchanged; lower peak memory and time for the step.
- **Source:** SKIN-2.

### W-303 · P1 · [changes-output] · Ingest stores 41 GB, mostly copies and upsampled maps

- **Where:** `src/moppet/stages/ingest.py`, anchors `n_full = cv2.resize(n_small, (w, h), interpolation=cv2.INTER_LINEAR)`, `np.save(normal_path, n_map)` and `np.savez_compressed(gabor_file, tangent=tangent, coherence=coh, part_score=part_score)`; `src/moppet/pipeline.py`, the call `run_ingest(`; readers in `src/moppet/stages/bake_skin_pbr.py`, `refine_face.py`, `hair_gabor_conformed.py` and `src/moppet/eval/score.py`.
- **Problem:**
  1. **No reuse across projects.** 32 run folders ingested the same 33 images. Each ingest is about 0.6 GB and 3.5 minutes.
  2. **Upsampled maps.** Marigold runs at 768 px or less. The result is upsampled to the photo's resolution and saved as uncompressed float32: about 22 MB each for the normals and the albedo of a view. The upsampling adds no information.
  3. **Maps nobody reads.** Maps are made for back views, which no stage reads, and for head-kind views that the fit and the bake later drop by name.
  4. **Gabor fields.** A full-resolution orientation field is computed and stored for every view with hair (36 orientations, two filter passes each). One key, `part_score`, is read, for one front view, and only when the hair builder takes its Gabor branch. `tangent` and `coherence` have no reader in the pipeline.
- **Grade:** M for the sizes (687 files each of `normal.npy` and `iid_albedo.npy`, 14.7 GB each; `iid_roughness.npy` 4.9 GB; 1,556 `gabor_hair.npz`, 6.9 GB). V for the readers.
- **Change:**
  1. Store the Marigold maps at their native resolution as float16. **Resize on load** to the photo's size with `INTER_LINEAR` in the skin bake, for both the albedo and the roughness. This step is mandatory: the bake uses the albedo element by element against the full-resolution photo (anchor `raw_shading = np.clip(p_lum / np.maximum(a_lum, 0.04), 0.25, 3.0)`) and samples the roughness with full-resolution coordinates. Without the resize the first raises and the second is misaligned. With it the result equals today's, apart from float16 rounding, because the stored maps are bilinear upsamples already. The readers of the normals resize on load today.
  2. Make no maps for back views. Decide per view from the same rule the fit and the bake use (W-433).
  3. Compute the Gabor field only for the front views the hair stage can choose. Store `part_score` alone, as float16, at full resolution (its reader indexes it against the full-resolution hair mask); cropping to the top 42 % of the image is safe.
  4. Add a shared cache keyed on the SHA-256 of the image bytes, the ingest code version, and the Marigold backend and model revision (W-110). Hard-link each file into `00_ingest/<view>/` (`os.link`), so that readers keep their fixed paths.
- **Accept:** a second project on the same images does no Marigold, matting or Gabor work; a new `00_ingest` is under 100 MB; `skin_albedo.png` against the baseline has a PSNR above 45 dB; `landmark_error_mm` and `normal_cosine_front` are within noise of the baseline; `detect_gabor_part_and_sweep` returns the same part position and sweep sign.
- **Risk:** a shared cache does not shrink when a run folder is deleted; W-306 must know about it. Linked files must never be written in place. Existing caches have no sidecar and are recomputed once.
- **Depends on:** W-110, W-436.
- **Source:** INGEST-3, INGEST-4, ORCH-6, HAIR-5; `verdicts/INGEST.md` (b).

### W-304 · P2 · [same-output] · Backup files, temporary copies and packed textures

- **Where:** every `bpy.ops.wm.save_as_mainfile(` in `blender/`; `bpy.ops.file.pack_all()` in `build_base_hd.py`, `apply_face_fit.py`, `apply_skin_pbr.py`, `apply_hair.py` and `mesh_hygiene.py`; `eval/run_hygiene.py`, the promotion loop (anchor in W-102).
- **Problem:**
  - Blender keeps the previous version of a file it saves over as `.blend1`. `pose_arms` and hygiene save over their inputs. 146 files, 3.0 GB; nothing reads them.
  - Hygiene writes a `.bak` of each file it replaces, once, and never again. After the first rebuild the `.bak` is older than the stages before it. 112 files, 2.2 GB; nothing reads them.
  - `04_hair/_hygiene_tmp/` keeps full copies of the GLB, the `.blend` and the npz that were promoted, plus the export-check files: about 180 MB a run.
  - Each stage packs every texture into its own `.blend`, next to the PNG files and the GLB that hold the same pixels.
- **Grade:** M for the counts and sizes; V for the code.
- **Change:**
  1. After each save, delete `<file>.blend1`. Do not change `save_version` in the preferences: two of the scripts run without `--factory-startup`.
  2. The `.bak` files go away with W-105 (hygiene writes to its own folder). Until then, delete them once the checks pass.
  3. Move the promoted files instead of copying them, or delete `_hygiene_tmp` when the checks pass. Keep the reports.
  4. Replace `pack_all()` with relative texture paths inside the run folder, and check that the next stage still opens the `.blend` with its textures. Keep packing only for a `.blend` that is delivered.
- **Accept:** after a full build the run folder holds no `*.blend1`, no `*.bak` and no `_hygiene_tmp`; every stage still finds its textures; `glb_probe` output is unchanged.
- **Source:** BLENDER-7, BLENDER-4; `verdicts/EVAL.md` further defect 1.

### W-305 · P2 · [same-output] · The export check leaves its FBX and USD files in every run

- **Where:** `eval/export_checks.py`, `check_blender`, anchor `fbx, usd = out_dir / "export_check.fbx", out_dir / "export_check.usdc"`.
- **Problem:** the check exports an FBX with embedded textures and a USD with a texture folder, only to import them again. Nothing deletes them. Measured in the newest run: 26.6 MB, 52.9 MB and 17 MB of textures, with the helper scripts.
- **Grade:** M and V.
- **Change:** add `keep_exports: bool = False` to `check_exports`. When false, delete the FBX, the USD, its `textures/` folder and the generated helper scripts after the re-imports; keep the small JSON results. Pass `True` only from `make_deliverables.py`, where these files are the deliverables. Update `tests/unit/test_export_checks.py`, which asserts that the FBX exists.
- **Accept:** after `eval`, the export-check folder holds only JSON; `moppet deliver` still writes the FBX and USD.
- **Source:** EVAL-1.

### W-306 · P2 · [same-output] · Add `moppet clean`

- **Problem:** nothing removes intermediates. A project keeps every stage's `.blend`, GLB, PNG set and arrays for good.
- **Change:** a command `moppet clean <project_dir> [--apply]` that lists, with sizes, and removes on `--apply`: `*.blend1`, `*.bak`, `_hygiene_tmp/`, export-check leftovers, debug images, and the Blender `_*_in.json` and `_*_out.json` files older than the last build. With `--deep`, also the intermediates of stages whose outputs are superseded (for example `02_face/face_fitted.glb` once `04_hair` exists), using the stamps of W-106. Never touch `06_deliver/`, `recipe.json`, `recipe_history/` or a shared cache entry that another project links to.
- **Accept:** a dry run prints what it would remove and removes nothing; after `--apply`, `moppet build --from eval` still works.
- **Depends on:** W-106.

### W-307 · P2 · [same-output] · One-off cleanup of the existing `out/` folder (decision D8)

- **Problem (M):** on 2026-12-09 `out/` held 80.8 GB. Removable without losing any result:

  | What | Size |
  |---|---|
  | `*.blend1` (146 files) | 3.0 GB |
  | `*.bak` (112 files) | 2.2 GB |
  | Export-check FBX and USD outside `06_deliver/` | up to 4.1 GB |
  | Exact duplicates (2,382 files in 432 groups) | 26.7 GB |

- **Change:** write a script that lists these groups with paths and sizes, and give the list to the owner. Delete only after the go-ahead (rule 11). For the duplicates, either replace copies with hard links or remove whole run folders the owner no longer needs. Leave alone:
  - `06_deliver/` folders, and the runs that `eval/run_all.py` reads (`out/full*` and `out/N1_*`);
  - every hand-written `.py` file (W-005), and the experiment folders `out/exp_*`, which hold inputs those scripts read;
  - the `character_final.glb.bak` of `out/vela_v2`, `out/vela_marr_cc5port`, `out/full9_hero`, `out/full7e_hero` and `out/vela_vitruvian`, until W-101, W-103 and W-104 are accepted. They are the only copies of those assets from before hygiene, with the material data and the lash shape keys.
- **Accept:** `eval/run_all.py` prints the same table before and after.

### W-308 · P2 · [same-output] · The matting model stays on the GPU for the whole build

- **Where:** `src/moppet/stages/matte.py`, anchor `_MODEL = AutoModel.from_pretrained(_MODEL_ID, local_files_only=True).eval().to(dev)`; `src/moppet/stages/ingest.py`, the `except Exception as _e: pass` around the matte refinement.
- **Problem:** DINOv2-large is loaded in fp32 (about 1.2 GB) into a module global and never released. A build runs all stages in one process, so the model stays resident during Marigold, the face fit and the skin bake, on a card shared with ComfyUI. It also lowers the free VRAM that the Marigold guard sees (W-110). A failed load or inference falls back to the heuristic mask without a warning in `audit.json`.
- **Grade:** V.
- **Change:** add `release_dinov2()` (clear the globals, `torch.cuda.empty_cache()`) and call it when the ingest loop ends. Replace the silent `pass` with a warning in the audit. Running each build in a child process (W-111) releases everything else when the build ends.
- **Do not** load the model in fp16 without also casting the inputs to half precision: the dtype mismatch raises, and the silent fallback then replaces every mask. Do not wrap the load in a `fail_fast` GPU guard: the masks would then depend on what ComfyUI is doing.
- **Accept:** `torch.cuda.memory_allocated()` after ingest is about 1.2 GB lower; `head_silhouette.png` files are byte-identical.
- **Source:** INGEST-10.

### W-309 · P3 · [changes-output] · The delivered GLB: all materials two-sided, all textures PNG

- **Where:** the material setup in `blender/apply_skin_pbr.py`, `blender/apply_hair.py` and `blender/build_eyes_hd.py`; the final export in `blender/mesh_hygiene.py`.
- **Problem (M):**
  - No script sets `use_backface_culling`, so Blender exports every material with `doubleSided: true`. A renderer then shades the back faces of the skin, the teeth, the tongue, the eyes and the hair cap. On the cornea, two-sided transparency also causes sorting artifacts. Only hair cards and eyelashes are single sheets that need both sides.
  - A final GLB is 12 to 66 MB (median 32 MB over the 40 Blender-written human assets under `out/`; 12 to 27 MB with the newest code). Embedded images are 43 to 85 % of it and all are PNG: skin maps at 4096² or 2048², hair atlases at 2048². `skin_normal.png` is several megabytes of a tiled 512-pixel noise pattern (W-403).
  - Geometry and morph targets are uncompressed.
- **Change:**
  1. Set `use_backface_culling = True` on the materials of skin, teeth, tongue, iris and sclera, cornea, eye occlusion and hair cap. Leave hair cards and lashes two-sided. Look at the result: a mesh with flipped normals becomes invisible from outside.
  2. Decision D10 for the rest: JPEG or WebP for the colour maps, KTX2 textures, meshopt or Draco geometry. Each needs the loader in the Workbench viewer and in Jolteon, and the export check must be able to load the result.
- **Accept:** `glb_probe` reports `doubleSided: false` for the listed materials; the lit review shows no missing surfaces.
- **Source:** `verdicts/BLENDER.md` (c).

### 3.6 Phase 4: better outputs

These items change the asset. Each needs a before-and-after look (rule 9) and the metrics of the baseline project. Take the P1 and P2 items first; inside each group the order below is the suggested order.

Many of them have the same cause: constants and file-name rules that were tuned on one subject (Vela) and one base mesh. A second, different subject is the only real test. Build one before starting this phase: a subject with dark, short or no hair and a different head size is the most useful (`eval/synthetic/` has subjects other than 1001; do not use 2001 to 2005 for tuning, rule 6).

#### Skin and eyes

### W-401 · P2 · [changes-output] · Body albedo near the head island fades from black

- **Where:** `src/moppet/stages/bake_skin_pbr.py`, `project_multiview_skin_uv`, anchor `fill_small = diff_small * fade_s[..., None] + skin_med[None, None, :] * (1.0 - fade_s[..., None])`; `src/moppet/skin/uv_inpaint.py`, anchor `blend_w = np.where(vm > 0.5, blend_w, 0.0)`; `rust/moppet_core/src/skin_hair.rs`, anchor `if lvl.known[i] != 0 || lvl.valid[i] == 0 {`.
- **Problem:** two mechanisms put black into the skin texture.
  1. The bake only rasterises triangles with `head_weight > 0.005`. Every other texel, including all body islands, is 0 before the fill. The inpainter fills only inside the valid mask. The fade toward the median skin colour then starts from that black: next to the covered area the texel is near black, and 133 texels away (at the 2,048 working size) it is still 37 % dark. The body gets its colour only from this fill, because no body texture is ever loaded (`body_albedo_path` is not a recipe field). The OKLab harmonisation that follows is a mean and spread transfer with a clipped gain, so the gradient survives.
  2. Inside the inpainter, below the coarsest level, invalid pixels are locked to 0. The bilinear upsample that seeds each finer level mixes that 0 into hole pixels beside the island edge (about 50 % black at the first pixel). The relaxation spreads the error; only known pixels pull it back. The final dilation copies the darkened border into the gutter.
- **Grade:** R. Both mechanisms are confirmed in the code, in the Rust and the NumPy path alike. Whether a band is visible depends on where the body islands lie relative to the head island; nobody looked.
- **Change:**
  1. Measure first: on a baseline `skin_albedo.png`, recompute `uv_valid` and plot the mean luminance against the distance outside it (0 to 600 texels). Look at the neck and shoulders in a lit render.
  2. If the band exists: before the fade, set `diff_small = np.where(small_val[..., None], diff_small, skin_med[None, None, :])`.
  3. In the inpainter's upsample, weight each tap by the coarse valid mask and renormalise. Change the Rust kernel and the NumPy fallback together, and keep their parity test.
- **Accept:** the luminance profile is flat at the body tone; no dark seam at the neck in the lit review; `body_harmonize_delta_e_after` in `skin_bake_report.json` does not rise.
- **Source:** SKIN-3, RUST-2.

### W-402 · P2 · [changes-output] · Eyes: the cornea draws nothing, and the lid shadow is painted on the iris

- **Where:** `blender/apply_skin_pbr.py`, anchor `bsdf_c.inputs["Alpha"].default_value = 0.0`; `blender/build_eyes_hd.py` (cornea alpha 0.015); `src/moppet/stages/bake_skin_pbr.py`, `extract_deglared_iris`, anchor `lid_shadow = np.clip((-v - 0.05) / 0.36, 0.0, 1.0) ** 1.25`.
- **Problem:**
  - The cornea and the eye-occlusion mesh are exported with alpha 0 (or 0.015 when there is no eye close-up) and alpha mode `MASK`. A standard glTF renderer discards every fragment below the cutoff of 0.5, so both meshes draw nothing, highlight included. The final GLB has no shader extras (W-101), so the viewer does not substitute its own cornea shader either. The only eye highlight comes from the iris and sclera mesh: a faint, broad one.
  - To make up for the missing occlusion, a 62 % upper-lid shadow and a 20 % lower-lid shadow are multiplied into `iris_albedo.png`. The eyeball is skinned to the eye bones, so when the eyes turn the painted shadow turns with them.
- **Grade:** V. The material values of the shipped GLB were measured (all `doubleSided`, alpha modes as stated).
- **Change (decision D9):**
  1. Decide how the cornea should be exported: `KHR_materials_transmission` with an index of refraction of 1.376, or alpha blending with a low base alpha and strong specular. Check first what Jolteon, the Workbench viewer and the lit review support. A transmission cornea with a white base renders as an opaque white dome in a renderer without the extension.
  2. Export the eye-occlusion mesh as `BLEND` with an alpha near 0.3. An alpha of 0.3 under `MASK` is still discarded.
  3. Remove the `lid_shadow` and `bot_shadow` multiplications from `extract_deglared_iris` once the occlusion mesh shows.
  4. Coordinate with W-109 (the viewer's cornea shader) and W-309 (single-sided materials).
- **Accept:** a lit close-up of the eyes shows a catchlight; with an eye bone turned 20° down the shadow stays under the lid; the iris shows through the cornea in every renderer in use.
- **Source:** SKIN-5; `verdicts/SKIN.md` (c).

### W-403 · P2 · [changes-output] · The skin normal map contains nothing from the photos

- **Where:** `src/moppet/stages/bake_skin_pbr.py`, anchor `skin_normal = rnm_blend(flat_n, tiled_pore, pore_weight)`.
- **Problem:** the base of the blend is a flat normal, so the result is the 512-pixel procedural pore tile, repeated 8 times across a 4K map and weighted by smooth zone masks. There are no wrinkles, no creases and no subject-specific detail, although the README describes a macro layer. The Marigold normals of every head view are on disk and this stage never loads them. The file is several megabytes of noise that PNG cannot compress.
- **Grade:** V.
- **Change:** this is a design proposal; measure before adopting it. In `project_multiview_skin_uv`, also sample each view's Marigold normal with the albedo's weights. Rotate it to world space with the camera rotation, express it in the texel's tangent frame, subtract a blurred copy so that only the detail remains (the geometry already carries the shape), and use the result as the base of the blend. Marigold runs at 768 px, so only medium-scale detail is real: do not sharpen it. Feather between views as for the albedo.
- **Accept:** `normal_cosine_front` in `metrics.json` does not fall; a raking-light close-up shows creases where the photo has them and no seams between views.
- **Source:** SKIN-9.

### W-404 · P2 · [changes-output] · Which views are baked is decided by file names and fixed pixel sizes

- **Where:** `src/moppet/stages/bake_skin_pbr.py`, anchor `def _is_non_head(name: str) -> bool:` and the priority rule `if lo.startswith("03-"):`.
- **Problem:**
  - A view is dropped when its file name starts with `02-`, `04-`, `05-` or `06-`, or contains `eye`, `iris`, `hand`, `palm`, `nail`, `teeth`, `body`, `standing`, `leaving` or ` - copy`. A front photo called `front_eyes_open.png` is not baked. Without a front view the front of the face is inpainted and colour matching between views is skipped.
  - Ties between views of one kind are broken by the prefix `03-`.
  - The mask margins are fixed pixel counts whatever the size of the face in the photo (7-pixel foreground erosion, 9 and 13 pixels around hair, 15 around clothing, a 28-pixel de-lighting blur). A 4K portrait and a 1K portrait get margins that differ by a factor of 4 on the face. `ipd_px` is computed and never used.
- **Grade:** V.
- **Change:** select by view kind (W-433 gives the one shared rule). Break ties by camera method, then by the size of the face in pixels. Scale every pixel constant by `ipd_px / 300` with a floor of 1.
- **Accept:** with the numeric prefixes stripped from the baseline's file names, the same views are baked and `skin_albedo.png` is identical to the baseline's.
- **Risk:** a view that only its name excluded can now be picked up. Keep the kind-based exclusion of expression shots.
- **Depends on:** W-433.
- **Source:** SKIN-6.

### W-405 · P2 · [changes-output] · Iris extraction: fixed glare threshold, mirrored top, 343 pixels

- **Where:** `src/moppet/stages/bake_skin_pbr.py`, `extract_deglared_iris`, anchor `glare = (g_crop > 175).astype(np.uint8) * 255`.
- **Problem:** every pixel brighter than 175 is treated as glare, grown by 5 pixels and painted over. Pale blue or grey irises may exceed 175 in their fibres; this needs a pale-iris photo to confirm. The pupil test is an absolute `< 28`. The top quarter of the iris is replaced by a vertical mirror image of the bottom, with a blend that reaches down to 43 % of its height (anchor `flipped = iris_crop[::-1, :, :]`), so any iris pattern there is invented. The crop goes to 512 px and then to a 343-pixel iris in a 1,024 map, although the README promises 2K and close-ups hold more pixels.
- **Grade:** V for the code; R for the effect on pale irises.
- **Change:** detect glare relative to the iris ring (for example above the median plus three median absolute deviations, and low in saturation), with a cap on its area. Resize the crop straight to the final iris diameter and call with `size=2048`. Mirror only where the lid really covers the iris.
- **Accept:** a unit test with a synthetic grey iris (values near 190 with a fibre pattern) keeps its fibre contrast; a lit close-up of the eyes.
- **Source:** SKIN-11.

### W-406 · P2 · [changes-output] · The masks that steer the 4K bake are 512-pixel stamps

- **Where:** `blender/build_base_hd.py`, anchor `mask_res = 512` (with `r_px = 3`); `src/moppet/stages/bake_skin_pbr.py`, `_load_uv_mask`, anchor `return cv2.resize(m, (tex_size, tex_size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0`.
- **Problem:** the base stage paints the front-lock, cavity, T-zone, lip and eyelid masks by stamping a 7-by-7 square per polygon at 512 px. At 4K each stamp is 56 texels wide. These masks decide where the eyelids and lips are protected, where projected colour is suppressed (nostril rims, inner lips) and where the front view is exclusive. The eyelid-rim defect noted in the project log lives exactly here.
- **Grade:** V.
- **Change:** have the base stage save per-vertex class weights in `base_hd_head.npz`, and rasterise them in the bake at the texture size with the same triangle and barycentric raster as `head_weight` (the cache of W-204 provides it). Drop the 512-pixel PNG path. This needs a base re-run but no topology or UV change (rule 2).
- **Accept:** overlays of the old and new masks on `skin_albedo.png` around the eyes, nostrils and mouth; `uv_coverage_pct` does not fall; a lit close-up of lids and lips.
- **Risk:** the thresholds 0.12 and 0.35 were tuned on the blurred masks and may need re-tuning.
- **Depends on:** W-204.
- **Source:** SKIN-14.

### W-407 · P2 · [changes-output] · The fill resolution depends on whether a DLL loaded

- **Where:** `src/moppet/stages/bake_skin_pbr.py`, anchor `max_inpaint_dim = 2048 if has_rust_skin_hair_ops() else 1024`; `src/moppet/core/rust_accel.py`, anchor `_CACHED_LOADED = True`.
- **Problem:** the inpainting works at 2,048 px when the optional Rust library is present and at 1,024 when it is not. So two machines, or one machine before and after a failed build, produce different textures from the same inputs, and no report records which path ran. The choice also ignores the recipe's `inpaint_backend`. The loader accepts a stale or debug build without a word, and a release-profile panic aborts the whole process.
- **Grade:** V. The size of the visible difference needs a run.
- **Change:** take the working size from a recipe field (`inpaint_max_dim`, default 2048) for both backends. Write the backend that ran, and the library's ABI version, into `skin_bake_report.json`. In the loader, log when a debug build or an ABI mismatch is found.
- **Accept:** with the library renamed away, `skin_albedo.png` differs from the Rust result only within the parity tolerance of the unit tests, and the report names the backend.
- **Risk:** the NumPy path at 2,048 is slower. Time it (W-003).
- **Source:** RUST-1, RUST-3.

### W-408 · P3 · [changes-output] · A display grade is baked into the albedo (decision D7)

- **Where:** `src/moppet/stages/bake_skin_pbr.py`, anchor `alb_lin = np.clip((lum_lin + (alb_lin - lum_lin) * 1.24) * 0.84, 0.0, 1.0)`; the iris equivalent (`* 1.45) * 0.56`); `src/moppet/stages/hair_atlas.py`, anchor `if float(np.mean(c_mid)) > 0.50:` (W-423).
- **Problem:** every albedo texel gets 24 % more chroma and is darkened to 84 %; the iris gets 45 % more chroma and 56 % of the brightness. The comments tie this to the AgX view transform of the Blender renders. The asset is a GLB for other renderers, which do not use AgX, so there it is darker and more saturated than the de-lit reference. The constants are the same for every subject.
- **Grade:** V. This is deliberate tuning, which is why it is a decision and not a defect.
- **Change:** move the four numbers into `SkinParams` with today's values as defaults. If the owner agrees (D7), set them to 1.0 and apply the look in the render and viewer transform instead.
- **Accept:** with defaults the output is identical. With 1.0, the cheek median of `skin_albedo.png` is closer to `audit.palette.skin_median_srgb` than before.
- **Source:** SKIN-10.

#### Face and fits

### W-411 · P2 · [changes-output] · Deformation transfer of the 67 morphs has almost no effect

- **Where:** `src/moppet/stages/refine_face.py`, anchor `anchor_weight=1e-3,`; `src/moppet/stages/deformation_transfer.py`, anchor `anchor_w = np.where(anchor_mask > 0.5, 1.0, anchor_weight)`.
- **Problem:** the solver balances a gradient term, weighted by triangle area, against an anchor term that pulls each vertex to the naive result (fitted neutral plus original delta). At this mesh's scale the gradient term's largest eigenvalue is about 3e-5 to 1e-4, against an anchor weight of 1e-3. The anchor therefore holds 90 to 97 % of the weight at the highest spatial frequency and nearly all of it at low frequencies. The output is close to the naive additive transfer, so the stage pays for a factorisation and 201 solves and the morphs do not adapt to the fitted face (for example a blink on a subject whose eye opening differs from the template's).
- **Grade:** V (the bound was re-derived by the validator for edge lengths of 2 to 4 mm).
- **Change:** scale the anchor by the mean diagonal of the gradient term, so that the balance no longer depends on mesh scale: `anchor = k * mean(diag(GtG))`, with `k` between 0.01 and 0.1. Select `k` on subjects that are not held out (rule 6) using the blendshape checks and `blink_closure_gap_mm` (W-114 makes that metric available). Apply the same change to the second caller, `src/moppet/priors/wrap_mpfb2.py`.
- **Accept:** the blendshape checks pass; the eyelid gap at full blink is smaller than before or equal; no new morph interpenetration.
- **Risk:** hygiene shrinks morph deltas afterwards to remove interpenetration, and could undo part of the gain. Record its scale factors (W-102).
- **Source:** FIT-2.

### W-412 · P2 · [changes-output] · The fitted face is forced to be 94 % mirror-symmetric

- **Where:** `src/moppet/stages/refine_face.py`, anchor `final_disp = 0.94 * (0.5 * (final_disp + final_disp_mir)) + 0.06 * final_disp`.
- **Problem:** after the optimisation, the displacement is replaced by 94 % of its mirror average. The recipe's `w_symmetry` acts on the loss but not on this blend, so even at 0 the result is 94 % symmetric. Real asymmetry (a jaw, a nose, ear height) cannot be represented, and the landmark error of an asymmetric subject has a floor it cannot go below.
- **Grade:** V.
- **Change:** make the blend factor `min(1.0, params.w_symmetry / 0.4) * 0.94`, which keeps today's value at the default of 0.4. The result at the default is equal to within floating-point rounding, not bit-identical; test with a tolerance.
- **Accept:** at the default, `face_fitted.npz` matches the baseline within 1e-6 m. On an asymmetric synthetic subject that is not held out, the vertex error falls when `w_symmetry` is lowered.
- **Source:** FACE-8.

### W-413 · P2 · [changes-output] · The automatic eyelid correction may count the eye opening twice

- **Where:** `src/moppet/stages/refine_face.py`, anchor `eff_hood = float(np.clip((0.24 - ear) * 0.60, -0.14, 0.05))`.
- **Problem:** the photo's eye aspect ratio is compared with the constant 0.24, not with the fitted mesh. The same eyelid landmarks carry a high weight in the landmark loss, so the optimiser has already moved the lids toward the photo. The blink or wide-eye morph is then added on top. The constant also assumes the rest opening of one base mesh.
- **Grade:** R. Whether it double-counts depends on how far the lids moved under the eyelid stiffness floors and the symmetry blend.
- **Change:** measure first: before the correction, project the fitted 3D eyelid landmarks through the solved front camera and compute the mesh's aspect ratio. Compare it with the photo's and with 0.24 on the baseline. If the mesh is already at the photo's value, replace the rule by `k * (mesh_ratio - photo_ratio)` with the same clamps.
- **Accept:** the front-view eyelid landmark error does not rise; a lit close-up of the eyes.
- **Source:** FACE-7.

### W-414 · P2 · [changes-output] · The optional N-RICP wrap flattens the template's own shape

- **Where:** `src/moppet/stages/nricp_wrap.py`, anchor `A = W_data + W_anch + float(lap_weights[it]) * LtL`.
- **Problem:** the smoothness term acts on absolute positions, and the right-hand side has no matching term for the template. The solve therefore penalises the template's own curvature and flattens fine features, within the 14 mm clamp that follows. The result is also made fully mirror-symmetric. This stage runs only when a coarse target mesh is supplied (`--coarse-target`); the default build skips it.
- **Grade:** V.
- **Change:** solve for displacements instead of positions (smooth the displacement field), or add `λ · LtL · x0` to the right-hand side. Feed the symmetry from `w_symmetry` (W-412). Do not swap in `wrap_mpfb2_head` as the reviewer suggested: its interface and defaults differ, and its symmetry formula returns the mirror image at full strength.
- **Accept:** a unit test: wrapping the template onto itself returns it unchanged within 1e-6 m.
- **Source:** FIT-1, FIT-13.

### W-415 · P2 · [changes-output] · The hair silhouette fit: a false edge, skin contours and a wasted last step

- **Where:** `src/moppet/fit3d/hair_sil_fit.py`, anchor `keep_b = hw_arr > 0.04`; `src/moppet/fit3d/body_fit.py`, anchors `kq = q[:, 1] < ym`, `pairs += [(cand[iq[j]], j) for j in range(0, len(q), max(1, len(q) // max_pts)) if dq[j] < max_match_px]` and `Wc = Wc + cur_step * dW`.
- **Problem:** this fit runs in the default hair stage (`silhouette_fit=True`).
  1. The body is cut at `head_weight > 0.04` before rendering, so the rendered silhouette ends in an artificial edge at the neck. The reference silhouette is the full foreground, shoulders included. The height filter is applied to the reference contour only, never to the rendered one, so the false edge takes part in the matching.
  2. Hair vertices are matched to the nearest reference contour point within 90 px, whatever that contour belongs to. Along the cheek, the neck and the shoulders the contour is skin, and hair is pulled toward it.
  3. `fit_body` scores the state before each solve and returns the best scored state. With three iterations the result of the last solve is never scored and can never be returned. After a rejected step, the next solve uses the residuals and the Jacobian of the rejected state.
- **Grade:** V for the mechanisms; R for their size (the acceptance gate of 0.005 IoU damps them).
- **Change:**
  1. Apply the same height cut to the rendered contour, or cut the reference at the neck with the same rule.
  2. Keep only reference contour points near the hair mask: dilate each view's `hair.png` (resized with `INTER_AREA` at the same scale of 0.5, with the dilation scaled accordingly) and drop contour points outside it.
  3. Score the last solve before returning. After a rollback, recompute residuals and Jacobian from the restored state.
  4. Log the IoU per iteration and per view.
- **Accept:** the logged IoU of the hair fit is no worse than the baseline's in every view; no hair is pulled onto the shoulders in the lit review.
- **Source:** FIT-9, CAM-6, CAM-3.

### W-416 · P2 · [changes-output] · The known-camera path (used for the acceptance table)

The acceptance table's synthetic rows are built with `face.known_cameras` (`eval/run_synth_cli.sh`). Defects here distort the numbers that prove the pipeline, even though a normal build never takes this path.

| What | Where (anchor) | Change |
|---|---|---|
| The canonical MPFB2 landmark map is loaded whatever the base mesh. On another topology its face indices point at unrelated triangles and the fit is pulled to 478 wrong anchors, without an error. | `refine_face.py`, `lm_src = json.loads(can_lm_p.read_text(encoding="utf-8")) if can_lm_p.exists() else landmark_map` | Use the run's own `landmark_map`. On a matching topology the result is bit-identical. |
| Nothing ever writes `method="known_camera"`. Supplied cameras end up labelled `profile_calibrated` or `canonical_portrait`, or with no label, and later stages re-solve them from silhouettes or skip them. The final re-solve also runs every PnP for cameras it then overwrites. | `refine_face.py`, the two `solved_cameras[rv.name]["method"] = "profile_calibrated"` lines and the `setdefault` that creates known-camera entries | Set `method="known_camera"` where the supplied camera is stored, and skip the re-solve for those names. See W-108. |
| The fit works on `head_w > 0.5` and blends back below a fixed height. The step at the boundary is roughly halved by the blend but remains below z = 1.44 m. | `fit3d/sweep_fit.py`, `act = np.flatnonzero(head_w > 0.5)` | Measure the edge stretch at the boundary ring first (grade R). Widen the blend band if it shows. |
| Anchors and pins use absolute heights (1.48 m, 1.44 m). They misfire when the recipe changes the subject's height. | `fit3d/sweep_fit.py`, `anc = (n_skin >= 1) & (head_w > 0.5) & (V0[:, 2] > 1.48)` | Derive both from the head weights or from the chin landmark. Test by translating the subject 10 cm in z: the result must translate with it. |

- **Grade:** V.
- **Accept:** `python eval/run_all.py` rows for the synthetic subjects, before and after. Report any change (rule 1); these are held-out subjects, so do not tune on them (rule 6).
- **Source:** FACE-4, XCUT-4, FACE-2, FIT-4, FIT-8; `verdicts/FIT.md` missed defect 1.

### W-417 · P2 · [changes-output] · Constants in absolute metres tied to one head

- **Where:**
  - `src/moppet/stages/refine_face.py`: the eyelid split (anchor `inner_lid_idxs = [i for i in eyelid_idxs if abs(float(neutral_verts[i, 0])) < 0.024]`); the tear-duct and chin-crease bands; the box under the chin; the lip-seam bands; the ear block (anchor `& (neutral_verts[:, 2] > 1.518)`); the stiffness cap (anchor `submental = (neutral_verts[:, 2] >= z_chin - 0.045) & (head_weight > 0.25)`).
  - `blender/apply_face_fit.py`: the fallback eye centre (anchor `[sign_l * 0.029, -0.122, 1.582]`), the eyeball scale (anchor `scale_e = 0.94`), the teeth window and shrink, the lash lengths of 9.2 and 6.4 mm.
  - `blender/mesh_hygiene.py`, anchor `head_bad = [vi for vi in bad_v if V[vi, 2] > 1.38]`; `eval/run_hygiene.py`, anchor `jaw_head_t = np.flatnonzero(V[F].mean(1)[:, 2] > 1.44) if is_jaw else None`.
- **Problem:** these values encode one subject's head size, height and face depth. On another head the masks select other vertices and the sculpting lands in the wrong place.
  - On the default path: the eyelid split, the tear-duct and chin bands, the box under the chin, the lip seam, and the eye, teeth and lash constants in `apply_face_fit.py`.
  - Only with bare-head silhouettes supplied: the ear block, and the stiffness cap. The cap has no upper bound, so it lowers the stiffness of the whole head to 0.18, which frees the inside of the mouth and the neck seam.
  - Only when the recipe changes the height: the 1.38 m and 1.44 m splits in hygiene. A shorter subject's lips and chin then get the body treatment (smoothing and an inward push).
- **Grade:** V. No second subject was run.
- **Change:** express each threshold through anchors that the run already has: the distance between the eye sockets, the 3D landmarks (chin, inner eye corners, lips, nose tip), percentiles of the ear region, and `head_weight`. `apply_semantic_sculpt_nudges` in the same file already does this and is the pattern to follow. Remove the world-coordinate fallbacks and return early instead. In hygiene, replace the height tests with `head_weight > 0.05`. Bound the stiffness cap from above (chin height plus 10 mm, and behind the chin).
- **Accept:** on the baseline, `face_fitted.npz` stays within 0.1 mm of the stored one. A subject scaled to 90 % and to 110 % gives the same result after scaling back.
- **Source:** FACE-5, FACE-1, FACE-6, BLENDER-10.

### W-418 · P3 · [changes-output] · The eye-socket centres in the base manifest are measured before the body is posed

- **Where:** `blender/build_base_hd.py`, `_measure_eye_sockets`; `blender/pose_arms.py`, `pose_legs` (the root lift).
- **Problem:** `pose_legs` lifts the whole body so that the soles reach z = 0. The eye-socket centres in `base_manifest.json` were measured before that and are never updated. The face stage compares them with the posed vertices.
- **Grade:** R. The lift is printed in the base log (`pose_legs: ... lifted by`); read it to get the size of the error.
- **Change:** merging `pose_arms` into `build_base_hd` (W-207) fixes this if the eye sockets are measured after posing. Until then, add the lift to the stored centres.
- **Accept:** the centres in the manifest equal the centroids of the posed eye-socket vertices within 0.1 mm.
- **Depends on:** W-207.
- **Source:** BLENDER-8.

#### Hair

### W-421 · P1 · [changes-output] · A subject without hair gets a light-blonde bob

- **Where:** `src/moppet/stages/hair_fit.py`, anchor `if hm is not None and (hm > 127).sum() > 200 and len(lm2) >= 264:` and `if chosen_arch in ("auto", "side_part_bob", "gabor_pixal3d_bob"):`; `src/moppet/schema.py`, anchor `hair_mid_srgb: tuple[float, float, float] = (0.78, 0.72, 0.64)`.
- **Problem:** the archetype stays `"auto"` whenever the front hair mask has 200 pixels or fewer (bald, shaved, a hat), there is no front camera, the landmarks are missing, or fewer than 264 were found. `"auto"` then goes to the bob builder, which always returns 316 cards (13,544 triangles) and a cap, with a forced side part at +36 mm. There is no "no hair" outcome anywhere. With no measured hair colour the palette keeps its schema default, a light blonde, and the blonde lift (W-423) fires on top. `hair_report.json` writes the same archetype name for a measured result and for the fallback.
- **Grade:** V.
- **Change:**
  1. When the hair-mask area is below a small share of the head-silhouette area in the front view, choose `"none"`. Make the threshold relative, not a pixel count.
  2. On `"none"`, have `blender/apply_hair.py` skip the cards and the cap and still write `character_final.blend` and `.glb`, which the later steps need.
  3. Accept `"none"` as an explicit `HairParams.archetype`.
  4. When detection failed for lack of inputs, not for lack of hair, warn and write `"archetype_source": "fallback"` in the report. Mark the palette as unmeasured in the audit.
- **Accept:** a unit test of the selection with an all-zero hair mask returns `"none"`. A build of a bald subject has no hair meshes and still passes `eval`.
- **Risk:** very fine or very light hair may fall under the threshold. Log the ratio.
- **Source:** HAIR-1; `verdicts/HAIR.md` further defect 3.

### W-422 · P2 · [changes-output] · Hair length and parting are mostly constants

- **Where:** `src/moppet/stages/hair_fit.py`, anchor `elif len_ratio > 1.38:`; `src/moppet/stages/hair_gabor_conformed.py`, anchors `col_score = cv2.GaussianBlur(col_score.reshape(1, -1).astype(np.float32), (1, 31), 7.0).ravel()`, `if abs(part_x) < 0.018:` and `mid_u = int(round(K[0, 2]))`; `src/moppet/stages/hair_archetypes.py` (the per-archetype `part_x` and `drop_z`).
- **Problem:**
  - Automatic selection knows three outcomes: short crop, long straight and the bob. The lengths of the first two are fixed (0.115 m and 0.42 m), not measured. `medium_layered_wave` cannot be selected automatically.
  - The blur that should smooth the parting score has its kernel size transposed: OpenCV reads `(1, 31)` as width 1, so nothing is smoothed along the row and the peak is taken from a noisy profile.
  - A parting closer than 18 mm to the centre is overwritten with +36 mm, and a mass test that fires on a 3 % asymmetry can flip the side. A centre parting cannot come out.
  - The parting search and the left-right mass test are centred on the image's principal point, not on the projected head centre. An off-centre head biases the side.
  - The bob builder is one haircut: 316 cards with fixed counts and angles, and ear heights taken from fixed offsets.
- **Grade:** V.
- **Change:**
  1. Fix the blur: `cv2.GaussianBlur(col_score[None, :], (0, 0), sigmaX=7.0)`.
  2. Centre the search and the mass test on the projected skull centre (`R @ center + t`), as `measure_reference_hair_envelope` already does.
  3. Report a centre parting when the smoothed peak is not clearly above the median, and log every override.
  4. Return the measured hair drop in metres from `measure_reference_hair_envelope`, unclamped. Choose short, bob, medium or long from it, and pass `length_scale = measured / nominal` and the measured parting into `generate_hair_archetype`. Keep the ratio rule for runs without a camera.
- **Accept:** a unit test with a synthetic parting score (one smooth ridge plus noise) finds the ridge. On two subjects whose hair is not a chin-length bob, the head silhouette IoU in `metrics.json` does not fall and the lit review shows the right length.
- **Risk:** the bob builder assumes a side parting; check the centre-parting case by eye.
- **Source:** HAIR-2, HAIR-3, HAIR-14; `verdicts/HAIR.md` further defect 2.

### W-423 · P2 · [changes-output] · Every light hair colour is warmed, grey and white included

- **Where:** `src/moppet/stages/hair_atlas.py`, anchor `if float(np.mean(c_mid)) > 0.50:` (`blonde_lift = np.array([1.10, 1.07, 1.01], dtype=np.float32)`).
- **Problem:** when the mid hair colour averages above 0.5, red is raised by 10 % and green by 7 %. The test does not look at hue, so grey, white and ash hair turn yellowish. The lifted colours are baked into both hair atlases, which are the base colour of the cards and the cap in the GLB. The mid colour is sampled at the 68th percentile, which biases the trigger bright. Like W-408, the comment ties this to the AgX view transform.
- **Grade:** V.
- **Change:** remove the lift, or apply it only when the measured hair colour is warm (CIELAB b* above a set value) and log it. Decision D7 covers the principle.
- **Accept:** a bake with a neutral grey mid colour gives a neutral atlas mean.
- **Source:** HAIR-11.

### W-424 · P2 · [changes-output] · The hair hull is carved by masks that only show visible hair

- **Where:** `src/moppet/stages/hair_volume.py`, `carve_multiview_hair_volume_points`, anchor `inside_mask[in_b] = hm[v[in_b], u[in_b]] > 100`.
- **Problem:** a voxel survives only if it projects onto a hair pixel in every view. Hair behind the face projects onto skin in the front view and is carved away. A voxel that projects outside an image is carved too. The surviving hull is a shell around the visible outline. The consumers ignore a hull with fewer than 250 or 300 points, so the hull often does nothing, and the cards follow constants.
- **Grade:** V for the mechanism. M for the hull size: `volume_points` in nine `hair_report.json` files is 0 (three runs), 39, 1,089 to 1,222 (four runs) and 8,263. So in four of nine runs the hull was ignored. R for the effect on the cards.
- **Change:** carve with `head_silhouette.png` (hair, skin and face). Treat a projection outside the image as unknown, not as empty. Remove voxels inside or within 3 mm of the fitted head. Require at least one view in which the voxel projects onto `hair.png`. Keep the lower height bound.
- **Accept:** the hull of the baseline contains points behind the head at eye height; the profile and back silhouette IoU do not fall.
- **Source:** HAIR-4.

#### Export, conventions and shared rules

### W-431 · P3 · [changes-output] · Morph targets are exported without normals

- **Where:** `blender/mesh_hygiene.py`, the final `bpy.ops.export_scene.gltf(` call, anchor `export_morph_normal=False,` (the same flag is set in six other exports, which are intermediates).
- **Problem:** without normal targets a renderer lights a closed eyelid, an open jaw or a raised cheek with the normals of the neutral face. Blender's exporter writes them by default; this code turns them off.
- **Grade:** V.
- **Change:** set `export_morph_normal=True` in the final export only, with sparse accessors left on. Measure the size of the GLB before and after: 67 targets on a body of 107,024 triangles is not free. If the growth is too large, weigh it against W-309.
- **Accept:** a lit close-up at full blink and at full jaw opening, before and after; the size change is recorded.
- **Source:** BLENDER-13.

### W-432 · P2 · [stricter-check] · Workspace conventions are neither checked nor documented

- **Where:** `eval/export_checks.py` (anchor `"bbox_min": [round(float(x), 4) for x in mins] if verts else None,`); the object and material names set in `blender/build_base_hd.py`, `blender/build_lashes_brows.py`, `blender/apply_hair.py` and `blender/build_eyes_hd.py`; `skills/moppet-director/SKILL.md`; `README.md`.
- **Problem and grade:**

  | Rule (workspace `CLAUDE.md`) | State | Grade |
  |---|---|---|
  | Standing on z = 0 | Holds for what the pipeline builds: in all 40 Blender-written human GLBs under `out/` the lowest vertex is 0.8 mm above z = 0 (2.2 mm on the Vitruvian base), and no mesh node carries a transform. It does not hold for the silhouette-fit outputs: 33 mm below to 59 mm above (W-117). Nothing checks it. Only `pose_legs` puts the soles on the floor, and it runs only when `stance_m` is set; the schema allows `None`. | M |
  | Z up, metres, front −Y, left +X | The GLB exports pass `export_yup=True` and every reader converts consistently. The FBX and USD exports pass no axis or scale options, so the delivered FBX and USD follow Blender's defaults. Their axes and units were not checked. | V, R for FBX and USD |
  | `COMPONENT__MATERIAL` names | Not followed. Parts are named `<name>_body`, `<prefix>_eyelashes`, `moppet_hair_cards` and so on, with single underscores, and no export renames them. Whether this rule is meant for a single skinned character is the owner's call. | M |
  | Rest pose = reference pose = bind pose | Holds: the arms-down pose is baked into the mesh and every shape key and applied as the rest pose. | V |
  | Look at the model in the Workbench viewer and with `lit_review.py` before reporting it done | The skill names the Workbench viewer. Neither the skill nor the README names `lit_review.py`. | V |
  | The workspace documents | The workspace `README.md` and `CLAUDE.md` do not list moppet. moppet has no `CLAUDE.md` or `AGENTS.md` of its own, and its README does not state the frame convention. | V |

- **Change:**
  1. Add to the export check: lowest vertex within 2 mm of z = 0, height between 1.4 and 2.1 m, front along −Y (the nose landmark is in front of the ear landmarks), for the GLB, the FBX and the USD. Fail the check otherwise.
  2. Pass explicit axis and scale options to the FBX and USD exports once the convention for those two formats is chosen.
  3. Ask the owner whether the naming rule applies to moppet. If yes, add one renaming pass before the final export and assert unique identifiers. If no, write the exemption into the README.
  4. Add the `lit_review.py` step to `SKILL.md` and to the README's deliverables section.
  5. Add a `CLAUDE.md` to moppet that states the conventions and links `forma-directed/workflow/README.md`. The two workspace files are outside this folder: propose the moppet row to the owner instead of editing them.
- **Accept:** the export check fails on an asset moved 5 cm up, and passes on the baseline; a re-import of the FBX and USD has the expected height and facing.
- **Source:** CONV-1 to CONV-5 (checked by the review; there is no validator verdict for this area).

### W-433 · P2 · [changes-output] · "Which views count" is decided in twelve places with different rules

- **Where:** `src/moppet/stages/ingest.py` (`classify_view_kind`, the only place that classifies by kind); the file-name filters in `src/moppet/eval/score.py`, `blender/render_eval_views.py`, `src/moppet/stages/bake_skin_pbr.py` (anchor `def _is_non_head(name: str) -> bool:`), `src/moppet/stages/hair_fit.py`, `src/moppet/stages/hair_gabor_conformed.py` (three copies), `src/moppet/stages/refine_face.py` (three copies), `src/moppet/fit3d/body_cam.py` and `src/moppet/fit3d/hair_sil_fit.py`.
- **Problem:** each site has its own token list (`02-`, `04-`, `05-`, `06-`, `body`, `standing`, `leaving`, `eye`, `teeth`, `copy` against ` - copy`, and more) and its own tie-break: the hair stage takes the first front view whose name starts with `03-`, the scorer the last view of the kind, the renderer the last PnP camera. So the hair length can be measured on one front photo and the parting on another; the renderer and the scorer can use different photos for one kind (W-114); and all of it depends on one reference set's naming scheme. Views that the face fit never solves a camera for still get full ingest processing.
- **Grade:** V.
- **Change:** one function, in one module, that returns for a purpose (`fit`, `bake`, `hair`, `eval`) the ordered list of views. Base it on the kind that ingest assigned and on the role recorded in the audit, never on name prefixes. Break ties by camera method (W-108), then by face size in pixels. Replace all twelve sites. Log the chosen views once per stage.
- **Accept:** on the baseline, every stage logs the same views as before the change. With the numeric prefixes stripped from the file names, the choices do not change.
- **Risk:** on reference sets where the old rules disagreed, results change. That is the purpose. If file names are normalised anywhere, normalise the classifier's tokens the same way: its tokens contain `-` (`03-01`, `45-degree`, `eye-close`), so replacing `-` by `_` in the names alone changes the kinds of the baseline set.
- **Source:** XCUT-11, XCUT-5, HAIR-13, SKIN-6, INGEST-11.

### W-434 · P3 · [changes-output] · Rasterisers and samplers disagree by half a pixel

- **Where:** pixel centre at +0.5: `src/moppet/stages/diff_raster.py`, `src/moppet/eval/render_passes.py`, `src/moppet/fit3d/sfs_fit.py` (anchor `p = lo[:, None, :] + off + 0.5`). Pixel centre at the integer: `src/moppet/fit3d/body_cam.py` (`_sil`), `src/moppet/fit3d/mv_fit.py`, `src/moppet/fit3d/sweep_fit.py` (anchor `g = torch.stack([uv[..., 0] / (W - 1) * 2 - 1, uv[..., 1] / (H - 1) * 2 - 1], -1)`), and contour points taken from mask indices.
- **Problem:** a systematic half-pixel bias between rendered and reference geometry in the silhouette and sweep fits. At 2 to 4 px per millimetre on a head view this is 0.1 to 0.25 mm, small against the 2 mm landmark threshold, which is why this is P3.
- **Grade:** V for the conventions; the effect was estimated, not measured.
- **Change:** adopt +0.5 everywhere (it is what Blender's camera mapping uses). The shared rasteriser of W-204 settles most sites. In `sweep_fit._sample`, the patch rays must move to `xs + 0.5` in the same change.
- **Accept:** a unit test renders a known square with each rasteriser and compares the edges; the baseline's camera IoU does not fall.
- **Depends on:** W-204.
- **Source:** XCUT-6.

### W-435 · P3 · [same-output] · Four of five GLB readers ignore node transforms

- **Where:** `src/moppet/stages/nricp_wrap.py` (`load_glb_positions_and_faces`, anchor `for mesh in gltf.get("meshes", []):`), `src/moppet/fit3d/body_cam.py`, `src/moppet/cli.py`, `src/moppet/fit3d/full_sil_fit.py`, `eval/tier_a.py` (`load_glb_zup`). `eval/mesh_checks.py` (`_load_parts`) applies them.
- **Problem:** a GLB whose nodes carry a rotation, translation or scale is read wrongly, without an error. Today's outputs are safe: none of the 56 final GLBs under `out/` has a transform on a mesh node (Appendix A.3). The risk is in third-party meshes (a coarse target from another generator) and in any future export with bone-parented parts. Two scorers can also see different geometry for the same file.
- **Grade:** M for today's assets; V for the readers.
- **Change:** one loader, placed in `src/moppet/core/mesh_io.py`, that walks the scene graph with transforms and converts to Z up. Use it everywhere. When replacing the raw accessor reader, load with `process=False`: trimesh's default merges vertices and changes their count and order. Before relying on a third-party GLB, print its node transforms once.
- **Accept:** on the baseline every caller receives arrays identical to today's; a unit test with a translated node passes.
- **Source:** XCUT-12, EVAL-13.

### W-436 · P2 · [changes-output] · Two reference files can share one ingest folder

- **Where:** `src/moppet/stages/ingest.py`, anchor `v_dir = out_path / re.sub(r"[^a-zA-Z0-9_-]+", "_", img_file.stem)`.
- **Problem:** the folder name is the sanitised file stem. `front.png` and `front.jpg`, or two names that differ only in characters the pattern replaces, get the same folder. The second view then reuses the first view's cached Marigold maps and overwrites its masks and landmarks. Other code builds the folder path from the unsanitised name and misses it (W-115, point 4).
- **Grade:** V.
- **Change:** make the folder name unique (append a short hash of the file name on collision) and record the mapping from view name to folder in `audit.json`. Have every reader take the folder from the audit or from `masks_dir`, never rebuild it from the name.
- **Accept:** a unit test with `front.png` and `front.jpg` yields two folders and two distinct landmark files.
- **Source:** `verdicts/INGEST.md` further defects 1 and 2.

### W-437 · P3 · [stricter-check] · Folds inside a vertex fan are not tested on the rest mesh

- **Where:** `eval/mesh_checks.py`, `_broad_phase`, anchor `share = (A[:, :, None] == B[:, None, :]).any(axis=(1, 2))`; the same exclusion in `eval/blendshape_checks.py` (`self_intersecting_pairs`).
- **Problem:** both self-intersection tests skip every pair of triangles that shares a vertex. A triangle that passes through another triangle of its own fan, the typical result of a collapse at a nostril, lip corner or eyelid margin, is never tested. For morphs, the flipped-normal test covers the lip and lid regions. For the rest mesh nothing does.
- **Grade:** V. Whether real assets contain such folds is unknown.
- **Change:** for pairs that share exactly one vertex, test the edge opposite the shared vertex of each triangle against the other triangle, excluding contact at the shared vertex. For pairs that share an edge, flag a zero-dihedral fold. Add both as a second narrow-phase batch.
- **Accept:** a unit test with a six-triangle fan, one vertex pushed through the opposite triangle, is reported. Then run on the baseline and report any new pairs (rule 1).
- **Source:** EVAL-9, XCUT-14.

### W-438 · P3 · [changes-output] · Hygiene's UV repairs move texture coordinates elsewhere on the atlas

- **Where:** `blender/mesh_hygiene.py`, `_fix_flipped_uvs`, anchor `l[uv_lay].uv = (float(min(max(1.0 - u, 0.0), 1.0)), float(min(max(v, 0.0), 1.0)))`; the body pass that collapses flagged faces to a radius of 4e-4.
- **Problem:** a face with flipped UV winding is mirrored to `1 − u`, the mirror position across the whole atlas. On a hair card it then samples another strand; on the iris it samples the opposite side. On the body, each flagged polygon's UVs are collapsed to a point, which changes the fixed body layout (rule 2) on the same faces in every run.
- **Grade:** R. The counts are printed (`[hygiene:uv] fixed N`, `[hygiene:body] fixed N`) and fall outside the saved log tail; read them first (W-102 saves the whole log).
- **Change:** if the counts are not zero: mirror around the centre of the face's own UV bounding box, so that the face stays in place. Remove the body pass from hygiene; if base faces really are folded in UV, fix them once in the base build and record it in the manifest.
- **Accept:** zero changed UVs on the body; a lit close-up of iris and hair.
- **Source:** BLENDER-9.

#### Wardrobe, levels of detail and animation

None of this is on the build path. These tools are reached from the MCP server or the CLI only, and W-112 already covers the ones that do nothing at all.

### W-441 · P2 · [changes-output] · Body culling removes visible skin next to garment openings

- **Where:** `src/moppet/wardrobe/rust_ops.py`, `cull_hidden_body_faces`, anchor `occluded[hit] = (sd <= -float(margin_m)) & (align > 0.15)`; the same test in `rust/moppet_core/src/wardrobe_lod.rs`; `src/moppet/wardrobe/cull_body.py` (`build_protected_body_mask`, and `AUTO_HIDE_IGNORE_GROUPS`, which nothing uses).
- **Problem:** a body vertex counts as hidden when its nearest garment vertex, within 4.5 cm, lies in front of it along the normal. The test never asks whether the body point is actually under the garment. On a straight limb, skin up to about 4.4 cm past a sleeve or trouser hem is culled. On a sloping collar it is millimetres to a centimetre. The protected mask covers only the head and the hands. Today the only visible effect is a wrong `savings_pct`, because the tool saves no geometry (W-112).
- **Grade:** V (the geometry was re-derived by the validator).
- **Change:** find each garment's boundary vertices (edges with one face) and widen the set by two rings. Keep a body vertex whose nearest garment vertex lies in that band. Removing the band from the occluder set does not work: the next interior vertex gives the same answer. A ray cast along the body normal against garment triangles is the exact alternative. Change the NumPy and the Rust kernel together. OR the ignore groups into the protected mask.
- **Accept:** a unit test with a cylinder (radius 5 cm) and a sleeve on its upper half at 6 mm offset keeps every face below the hem. The current code fails it.
- **Depends on:** W-112 (save the geometry first, or this has no consumer).
- **Source:** RIG-3; `verdicts/RIG.md` further defect 1.

### W-442 · P3 · Wardrobe, LOD and lip-sync: smaller items

| Tag | What | Where (anchor) | Change |
|---|---|---|---|
| `[changes-output]` | `moppet_export_lod` decimates the bare body from `face_fitted.npz`: no UVs, no skin weights, no eyes, no hair. The result is an untextured shell. | `mcp_server.py`, `lods = bake_role_lods(verts, faces, roles=(role_key,))` | Load the final GLB with its UVs and weights; protect eyes, lips and ears; skip decimation when the target is not below the input. |
| `[changes-output]` | Collision capsules are placed from fractions of the bounding box and sized from the 65th percentile of the radial distance, with the hanging upper arms inside the chest band. Their size against the body was not measured. | `rig/collision_shapes.py`, `est_r = float(np.percentile(radial[band], radius_percentile)) * shrink_factor` | Count body vertices inside each capsule first (grade R). If it is not near zero, size from a low percentile of the vertices nearest to that axis, and take joints from the fitted rig. |
| `[changes-output]` | Garment skin weights come from the six nearest body vertices by distance, although the conform step already has the closest triangle and its barycentric coordinates. Used by tests only. | `wardrobe/rust_ops.py`, `inv_d = 1.0 / (dists + 1e-6)` | Interpolate the body weights at the bound point; smooth with a sparse matrix. |
| `[changes-output]` | Garment masks, the protected mask and the hide groups define "hand" in four ways, from fixed fractions of height and width. | `wardrobe/starter_wardrobe.py`, `mask = (z >= 0.08) & (z <= 0.82) & (ax <= 0.205)` | Classify body faces by dominant bone once, and use that everywhere. |
| `[same-output]` | Binding a garment runs about 30 NumPy calls per vertex in a Python loop, and the only caller passes the same array as rest and deformed body, so the bind and warp round trip changes nothing. | `wardrobe/conform.py`, `for i in range(n_g):` | Batch the closest-point query; skip the round trip when the two bodies are the same array. |
| `[changes-output]` | Lip-sync frame times are spread evenly over the duration, so the spacing is not 1/fps although `fps` is written as the clip rate: up to one frame of drift at the end. | `anim/lipsync.py`, `times_s = np.linspace(0.0, final_dur, n_frames, dtype=np.float32)` | `np.arange(n_frames) / fps`. |
| `[changes-output]` | Bilabial visemes drive `mouthClose` to 0.72 with no `jawOpen`. Whether the lips then pass through each other on this morph set is not known. | `anim/lipsync.py`, `"PP": {"mouthClose": 0.72,` | Apply the mix to `face_fitted.npz` and run the lip-penetration check first (grade R). |

- **Grade:** V unless a row says R.
- **Source:** ORCH-10, RIG-6, RIG-7, RIG-8, RIG-9, RIG-10, RIG-12.

### 3.7 Phase 5: owner decisions and cleanup

Nothing in this phase changes an asset. Most of it needs a decision before any code moves.

### W-501 · P2 · [same-output] · A quarter of `src/moppet` is reached only by tests (decision D4)

- **Where and what:** line counts by how the code is reached, out of 36,786 lines in `src/moppet`:

  | Reached from | Lines |
  |---|---|
  | A build, the CLI or the MCP server | 24,423 |
  | Scripts in `eval/` only | 2,021 |
  | Unit tests only | 8,326 |
  | Nothing (of which 1,623 are documented manual tools) | 2,016 |

  Tests-only modules: `fit3d/bezier_pin_fit`, `fit3d/body_regressor`, `fit3d/sculpt_cycles`, `stages/sculpt_cycles`, `stages/hair_3dgstrands`, all of `priors/` (`wrap_mpfb2`, `mv_align`, `body_wrap`, `morph_regressor`), `rig/joint_from_vert`, `rig/eye_attach_align`, `rig/calibrate_expressions`, `skin/pbr_synth`, `anim/retarget`, `mix/mixer`, `wardrobe/transfer_weights`. Also functions inside live modules: most of `rig/wrinkles.py`, the species skeleton seeds in `base/species_registry.py`, half of `export/lod_baker.py`, the modular hair elements and `_build_recessed_scalp_cap` in `stages/hair_archetypes.py`, `score_archetype_multiview_iou` in `stages/hair_fit.py`.

  Reached only behind a flag, and broken for any subject but the first: `stages/hair_gaussian_splats.py` (`mode="gaussian_splats"`; anchor `fc = cams["03-01-front-head"]`), whose output nothing reads; the TRELLIS branch of `stages/hair_volume.py`, which returns vertices in the model's own space as if they were world coordinates and swallows every exception.

  Orphaned (no importer, no launcher): `fit3d/phenotype_fit.py`, `priors/shape_model.py`, `src/moppet/eval/ear_pinmap.py`, `blender/apply_hair_3dgstrands.py`.
- **Problem:** `docs/cc5_port_plan.md` lists the features these modules implement as "Completed & Verified": automatic re-rigging, the parametric body solver, Bezier pins, the morph regressor, the mixer with Delta Mush, expression calibration, motion retargeting, eye attachment alignment, both sculpt-cycle loops, PBR synthesis, body wrap and garment weight transfer. They exist as tested library code that no build calls. Three of the test-only modules are still loaded at run time, because package `__init__` files import them (anchors `from moppet.rig.joint_from_vert import (` in `rig/__init__.py`, and the re-exports in `anim/__init__.py` and `wardrobe/__init__.py`). Some of the unused code has known defects that would surface if it were wired in (`findings/RIG.md` RIG-11, `findings/HAIR.md` HAIR-7 and HAIR-8, `findings/FACE.md` FACE-14, `findings/INGEST.md` INGEST-14).
- **Grade:** V (each module's deciding importer is listed in `verdicts/XCUT.md` (a)).
- **Change:** the owner decides per feature (D4): wire it into a stage, park it in `moppet/experimental/` with its tests, or delete it. In every case:
  1. Stop the eager imports in the three `__init__` files.
  2. Correct the status in `docs/cc5_port_plan.md`.
  3. Remove recipe fields and MCP tools that only configure unused code (W-112, W-113). Old `recipe.json` files still load: the schema ignores unknown keys.
  4. Delete the four orphaned files unless the owner objects.
- **Accept:** the unit tests pass; `python -X importtime -m moppet.cli doctor` no longer loads the parked modules; a build gives byte-identical stage outputs.
- **Source:** XCUT-8, XCUT-9, RIG-1, ORCH-9, ORCH-11, FACE-12, FACE-14, SKIN-13, HAIR-6, HAIR-7, HAIR-8, HAIR-9, FIT-3, FIT-12, INGEST-14.

### W-502 · P3 · [same-output] · The Rust library: unused kernels and unchecked boundaries

- **Where:** `rust/moppet_core/src/` (`geom_rig.rs`, `sculpt_anim.rs`, `wardrobe_lod.rs`, `skin_hair.rs`); the wrappers in `src/moppet/rig/rust_ops.py`, `anim/rust_ops.py`, `wardrobe/rust_ops.py`, `skin/rust_ops.py`; `src/moppet/core/rust_accel.py`.
- **Problem:**
  - Of 18 exported kernels, 5 are on the build path (OKLab harmonise, UV dilate, UV inpaint, RNM blend, hair card strips). One is reached from `render-passes`, four from MCP tools, and eight from tests only.
  - The hair-card kernel computes normals, tangents and per-vertex attributes that every caller discards. It is called once per card.
  - `layer_collision_pushout` passes a face count to Rust without checking the array's shape. A flat array would make the kernel read past the buffer. No current caller passes one.
  - The skin wrappers treat any Rust error as "use NumPy", without a log line. The loader catches only `OSError`.
  - `uv_dilate` is called twice in a row with the same mask (albedo, then roughness). One call on a 4-channel stack is bit-identical.
- **Grade:** V.
- **Change:** follow D4 for the eight test-only kernels. When removing a kernel, also edit the symbol tuples that gate the `has_*` probes (anchor `_PHASE4_SYMBOLS = (` in `wardrobe/rust_ops.py`, and the equivalents in `rig/rust_ops.py` and `anim/rust_ops.py`), or the probes report the whole library as missing. Keep `cb_project_points_pinhole_f32`. Add the shape check. Log every fallback from Rust to NumPy. Add `cargo:rerun-if-changed` for the sources to `build.rs`. Do W-407 before anything that can cause a silent fallback.
- **Accept:** `cargo test` and the unit parity tests pass; `skin_albedo.png` is byte-identical.
- **Source:** RUST-3 to RUST-9, XCUT-10.

### W-503 · P3 · [same-output] · One-off scripts in `eval/`

- **Where:** `eval/`.
- **Problem:** about fifteen experiment and diagnostic scripts sit beside the acceptance harness. Some have no reference anywhere (`run_approach_d.py`, `run_approach_e.py`, `run_approach_h.py`, `diag_match.py`, `moge_single.py` with a hard-coded user path, `hull_ceiling.py`, `solve_arkit_pose.py`). Some are named only in `report.md` or `EXPERIMENTS.md` (`diag_sweep.py`, `diag_sweep2.py`, `diag_signal.py`, `diag_cover.py`, `heatmap.py`, `body_pose.py`). `run_approach_b.py` is used by `run_batch_b.sh` and `sweep_oracle.py`. Five shell scripts need Git Bash. `run_synth_cli.sh` patches the recipe with a bare `python` and has no `set -e`: if that step fails, the "known cameras" build runs without known cameras, under the "known" tag. Its usage line offers a `solved` mode that no branch handles.
- **Grade:** V.
- **Change:** move the experiments to `eval/experiments/` and keep the references in `report.md` and `EXPERIMENTS.md` working. Replace the five shell scripts with one Python entry point that calls the CLI through `sys.executable` and stops on any error. Delete `synthetic/add_vis.py` only after checking that every `gt_head.npz` contains `vis`. The scripts that tune on held-out subjects are covered by W-116.
- **Accept:** `python eval/run_all.py` prints the same table; a failing recipe patch stops the synthetic build.
- **Source:** EVAL-14.

### W-504 · P3 · [same-output] · The same helper written several times

| Helper | Copies | Note |
|---|---|---|
| Rasteriser and silhouette renderer | 7 or more | W-204. |
| View filter by file name | 12 | W-433. |
| GLB reader to Z up | 5 | W-435. |
| Self-intersection test | 3, with different definitions | `eval/mesh_checks.py` (tolerance, detects coplanar), `eval/blendshape_checks.py` (segment against triangle, no coplanar), `blender/mesh_hygiene.py` (BVH overlap). A mesh can pass one and fail another. Make `mesh_checks` the definition. If the blendshape check adopts it, that check becomes stricter (rule 1). |
| Uniform mesh Laplacian | 7, with three normalisations | Keep each call site's normalisation, so results stay identical. |
| Pinhole projection with rounding | 8 | In the hair modules. |
| Closest point on a triangle | 2 | `wardrobe/conform.py` and `rig/eye_attach_align.py`. |
| Similarity alignment (Umeyama) | 4 | The copies agree. |
| Area-weighted vertex normals | 6 | The copies agree. |
| `ARKIT_52` name list | 2 | `eval/solve_arkit_pose.py` and `eval/blendshape_checks.py`. |
| Final camera solve in the face fit | 2 | About 80 lines repeated inside `run_fit_face`; W-108 extracts one function. |

- **Change:** one implementation each, in `src/moppet/core/`, with a test that the replaced copies returned the same values. Do these only together with the work item that touches the code anyway.
- **Source:** XCUT-7, XCUT-11, XCUT-12, XCUT-14, XCUT-15, HAIR-13, RIG-8, FACE-2, FACE-11.

### W-505 · P3 · [stricter-check] · Tests that cannot fail, and tests that hold a defect in place

- **Where:** `tests/unit/`.
- **Problem:**
  - `test_phase1_lookdev_and_hair.py` checks that certain words appear in the shader source. It passed while every custom shader block was compiled out (W-109), and it asserts the `MultiplyBlending` token, which is the invalid blend mode. It fails outright when the Workbench repository is not checked out beside moppet.
  - `test_phase4_wardrobe_lod_passes_and_mcp.py` asserts `ok` for the tools that do nothing (W-112), asserts the key names of the wrong wrinkle fallback, and expects `savings_pct >= 10` from the culling that removes visible skin (W-441).
  - `test_export_checks.py` asserts that the leftover FBX exists (W-305).
  - `test_mesh_checks.py::test_torus_clean_and_gpu_cpu_agree` does not compare GPU with CPU (the next test does).
  - A DINOv2 embedding test loads the model when it is cached, with no marker. `pyproject.toml` defines only the `gpu` marker.
- **Grade:** V.
- **Change:** replace the word checks with a compile check: build each material with the vendored three.js in Node and assert that the compiled fragment shader contains the custom uniforms. Update the assertions together with the work items that change the behaviour. Skip, do not fail, when the Workbench is absent. Add a `slow` marker.
- **Accept:** reverting the fix of W-109 makes the shader test fail.
- **Source:** XCUT-16, XCUT-2, RIG-5, EVAL-1.

### W-506 · P3 · [same-output] · Lint findings

- **Problem (M):** `ruff check` on the tree reports 61 × B023 (a closure that captures a loop variable), 49 × F841 (assigned and never used), 37 × F401 (unused import), 1 × F811 and 1 × F541. The one F821 is a false positive. A static scan finds 27 definitions (1,246 lines) with no reference at all and 40 (2,188 lines) referenced only from tests.
- **Change:** read the 61 B023 sites; each is either harmless (the closure is called inside the same iteration) or a real late-binding bug. Fix the real ones with a default argument. Remove the unused assignments and imports. Unused assignments named in the findings include `raw_deltas = deltas.copy()` in `eval/run_hygiene.py` (a full copy of the 67 morph arrays), `ipd_px` in the skin bake, and the returned `rest_stats` and `morph_stats`.
- **Accept:** `ruff check --select B023,F841,F401,F811,F541` is clean; the unit tests pass.

### W-507 · P3 · [same-output] · Documents and dependencies that do not match the code

| What | Where | Change |
|---|---|---|
| `torch` is an optional extra, but `pipeline.py` imports the face stage, which imports it at module level. On a base install, `moppet doctor` and the MCP server fail at import. `mediapipe` is in the extra although ingest needs it. `onnxruntime` and `sam2` are imported lazily and declared nowhere. | `src/moppet/stages/refine_face.py`, `import torch`; `pyproject.toml` | Make the dependencies that every build needs required, or import the stages lazily inside the commands. Declare the optional ones as extras, with their licences in `LICENSES.md` (rule 4). |
| The README promises a 2K iris, a macro normal layer, brow suppression and eyelid strip synthesis. None exists (W-403, W-405, W-113). | `README.md`, module docstring of `bake_skin_pbr.py` | Correct the text, or do the work. |
| The port plan marks unused features "Completed & Verified". It also claims "non-human creature support (`subj_1004` Robbi)"; the pipeline did not build that mesh (W-117). | `docs/cc5_port_plan.md` | W-501, W-117. |
| The skill tells the agent to tune `brow_skin_suppression`, which nothing reads, and sends it to `moppet_score` after a partial build, which scores a mix of new and old stages (W-106). | `skills/moppet-director/SKILL.md` | Correct both. |
| Three of the four species tiers name adapters that are not registered. | `src/moppet/base/species_registry.py`, `adapter_id="stylized_humanoid_cc0",` | Remove the tiers or mark them as planned. |
| The Vitruvian adapter's docstring promises a `--base-adapter vitruvian_cc0_v1` flag that the CLI does not have. The README's quick start passes `--source-blend`, with which phenotype and morph-target edits have no effect. | `src/moppet/base/vitruvian_cc0_adapter.py`, `README.md`, `src/moppet/cli.py` | Add the option or fix the text. State the `--source-blend` limitation. |
| The TRELLIS branch loads `TRELLIS-image-large`, which is version 1, behind a flag named `use_trellis2`. If the branch is kept, check its licence entry in `LICENSES.md` (rule 4). | `src/moppet/stages/hair_volume.py` | W-501 decides whether the branch stays. |

- **Source:** ORCH-11, ORCH-12, SKIN-7, SKIN-9, HAIR-9; `verdicts/SKIN.md` missed defect 3; `verdicts/ORCH.md` (a).

## 4. Decisions for the owner

Each decision blocks the work items named under **Blocks**. The executing agent stops at these and asks, and carries on with the items that do not depend on the answer. Every decision has a recommendation, so that a short "yes" is enough.

### D1 · What may mesh hygiene change, and how much hair may it delete?

- **Found:** hygiene runs after the hair has been fitted to the photos. It deletes 39 to 89 % of the hair-card triangles (W-103), scales the teeth by 0.90 on every run (W-105), and its Blender step may move body vertices that the checked npz does not contain (W-119).
- **Options:**
  1. Hygiene becomes a stage of its own that only repairs. It fails when it would remove more than an agreed share of any part. Intersections are resolved where the parts are built.
  2. Hygiene stays as it is and only reports what it removed.
- **Recommendation:** option 1, with a floor of 90 % of the hair-card triangles and 100 % of the triangles of every other part. Until the hair stage builds cards that do not intersect, the step will fail on today's assets. That is the true state.
- **Blocks:** W-103, W-105. Related: W-119 (its measurement does not wait for this decision).

### D2 · Do the pose-space corrective shape keys ship?

- **Found:** the range-of-motion verdict is computed on the `.blend`, which has corrective keys. The GLB that ships does not have them (W-107). Building them is the largest phase of `eval`: 4.5 minutes at the median (W-203).
- **Options:**
  1. Ship them in the GLB as morph targets, with the bone-to-key mapping in `extras`. Each runtime must then drive them.
  2. Leave them out, and measure the range of motion on the GLB.
- **Recommendation:** run the check once on the GLB without correctives (the config has `skip_psd`). If it passes, take option 2 and save the 4.5 minutes. If it fails, the correctives are needed and option 1 is the only honest one.
- **Blocks:** W-107, W-203.

### D3 · The look of every delivered character will change

- **Found:** no delivered GLB carries the shader data (W-101), and the shader's custom code is compiled out anyway (W-109). Fixing both makes the skin, eye and hair shaders run on final assets for the first time.
- **Decide:** who reviews the new look, and which shader features are on by default.
- **Recommendation:** make both changes together on the baseline project. Review in the Workbench viewer and with `lit_review.py`, one feature at a time: subsurface term, micro normal, zone roughness, iris parallax, eye occlusion, hair flow.
- **Blocks:** W-101, W-109.

### D4 · Code that the build never reaches: wire in, park or delete?

- **Found:** 8,326 of 36,786 lines in `src/moppet` are reached only by unit tests. Another 2,016 are reached by nothing; 1,623 of those are documented manual tools (W-501). Eight of the eighteen Rust kernels are called only by tests (W-502). Several MCP tools report success and do nothing (W-112). 123 hand-written scripts live in `out/` (W-005).
- **Options, for each module:** wire it into the build; move it to an `experimental/` package outside the build; delete it.
- **Recommendation:** delete what has a working replacement on the build path. Park the rest outside the package. Make every tool without an effect return "not implemented". Wire something in only when a work item of Phase 4 needs it.
- **Blocks:** W-501, W-502, the rows of W-112 that say "wire in". Related: W-005 (the copy itself does not wait for this decision).

### D5 · Which input images may the reprojection test skip?

- **Found:** the brief asks for "every input image of every subject". The test loops over the cameras that exist. Expression, viseme and detail images, close-ups and views whose camera solve failed are never scored, and nothing reports it (W-115). Subject 1002 is skipped by a ruling written into `eval/run_all.py`.
- **Decide:** the list of view kinds that may be skipped, and whether a subject fails when a view outside the list has no score.
- **Recommendation:** an explicit list in its own file, for example `eval/tier_a_exclusions.yaml`, printed with the table. Not in `eval/thresholds.yaml` (rule 1). A view outside the list without a score fails the subject.
- **Blocks:** W-115.

### D6 · A tuning set that is not the test set

- **Found:** the shipped `lam_ridge=0.1` is the minimum of a sweep on subject 2001's own error. The sweep and diagnostic scripts default to subjects 2001 and 2002 (W-116).
- **Recommendation:** generate subjects 3001 to 3003 for tuning, select the value again, and record it. Until then label rows 2001 to 2005 as not held out.
- **Blocks:** W-116.

### D7 · Is the albedo a measurement or a look?

- **Found:** a display grade is baked into the skin albedo (W-408). Every light hair colour is warmed towards blonde, grey and white included (W-423).
- **Options:** a neutral albedo with the grade applied by the viewer; or an art-directed albedo, as today.
- **Recommendation:** neutral albedo. Keep the grade as a recipe parameter that is off by default. Warm the hair only when the measured hue is in the blonde range.
- **Blocks:** W-408, W-423.

### D8 · Go-ahead to clean `out/`

- **Found:** 80.8 GB. Without losing a result: 3.0 GB of `.blend1`, 2.2 GB of `.bak`, up to 4.1 GB of export-check leftovers and 26.7 GB of exact duplicates. The groups overlap, so the total is between 27 and 36 GB (W-307).
- **Decide:** which run folders are still needed.
- **Recommendation:** approve the `.blend1` files and the export-check leftovers at once: they hold no information. Replace duplicates by hard links. Keep the items W-307 lists as "leave alone".
- **Blocks:** W-307.

### D9 · How should the eyes be built?

- **Found:** the cornea is drawn at 3 % opacity, which also removes its highlight. The lid shadow is painted into the iris texture, so it turns with the eye (W-402, W-109).
- **Options:**
  1. A transmission cornea (`KHR_materials_transmission`). Needs support in the Workbench viewer and in Jolteon.
  2. An alpha-blended cornea with a separate additive highlight.
- **Recommendation:** check what Jolteon supports first. Take option 1 if both renderers support it, otherwise option 2. In both cases move the lid shadow from the iris texture to the occlusion mesh.
- **Blocks:** W-402; step 3 of W-109.

### D10 · Delivery format and new dependencies

- **Found:** every texture is PNG and is 43 to 85 % of the file. Geometry and morph targets are uncompressed. Morph targets carry no normals (W-309, W-431).
- **Decide:** JPEG or WebP for colour maps, KTX2, meshopt or Draco, morph normals. Each needs a loader in the Workbench viewer and in Jolteon, the export check must load the result, and a new dependency needs a licence entry (rule 4).
- **Recommendation:** turn on backface culling now; it needs nothing new. Decide the texture format after measuring size against quality on the baseline. Export morph normals for the face meshes only.
- **Blocks:** step 2 of W-309. Related: W-431.

### D11 · What are the reference rows of the acceptance table?

- **Found:** rows 1001, 1003 and 1005 are scored on files written by the standalone silhouette-fit tool. They have no skin, no bones and no morph targets, and their feet are up to 59 mm off the floor. Row 1004 is a mesh generated by Pixal3D and remeshed by a script in `out/exp_robbi/`. `LICENSES.md` lists Pixal3D as test only (W-117).
- **Options:**
  1. The silhouette fit is part of the product. It becomes a pipeline step that keeps rig, shape keys and floor contact.
  2. It is an evaluation aid. Its output is written as a preview and is not scored as the shipped asset.
- **Decide also:** whether row 1004 counts, or is "not applicable" like 1002; and the commercial status of Pixal3D.
- **Recommendation:** until decided, label these rows "preview, no rig" and do not let the table print that all thresholds are met.
- **Blocks:** W-117. Related: W-005, W-115.

### Smaller questions, asked inside the items

| Question | Item |
|---|---|
| Is `moppet` its own repository, or a folder of an existing one? Who commits while several agents edit the tree? | W-001 |
| Does the workspace naming rule `COMPONENT__MATERIAL` apply to moppet's meshes? Which axis convention do the FBX and USD files follow? May the workspace `README.md` and `CLAUDE.md` mention moppet? | W-432 |
| May `psutil` be added to record peak memory? | W-003 |
| May `fast_simplification` be added for a decimated silhouette proxy? | W-205 |

## 5. Findings rejected or corrected

The validators gave 161 verdicts: 75 confirmed, 81 partly confirmed, 5 that need a run, none refuted. They lowered the severity of 94 findings, raised one, and corrected many details. This section lists what must **not** be taken from the reviewers' notes as written. The full reasoning is in `verdicts/<AREA>.md`. Where a work item exists, it already contains the corrected version.

### 5.1 Fixes that would break something if applied as written

| Finding | The fix as written | Why not, and what to do instead |
|---|---|---|
| BLENDER-1 | Copy `extras.moppet` from the previous GLB onto the new one. | Works once. From the second in-place run on, the previous file is already stripped and the `.bak` is stale. Rebuild the extras from a file the hair stage writes (W-101). |
| BLENDER-6 | Write Blender's `tri_uvs` into the cleaned npz. | That bakes the UV collapse into the reference for the fixed layout (W-119). |
| BLENDER-7 | Turn off Blender's `save_version` preference to stop `.blend1` files. | Two scripts run without `--factory-startup`, so this changes the user's preferences. Delete the `.blend1` after each save (W-304). |
| BLENDER-8 | Accept the base cache when the npz is byte-identical. | A zip carries timestamps. Compare arrays. The cache key must include the MPFB add-on version (W-207). |
| BLENDER-9 | Mirror a flagged UV face around its mean centroid. | That does not keep the face inside its bounding box. Use the bounding-box centre (W-438). |
| CAM-2 | Write the polished cameras to a different file. | The geometry would then be scored against cameras it was not fitted under (W-117). |
| CAM-4 | A list of trusted camera methods that includes `canonical_portrait`. | It would freeze guesses. Only `profile_calibrated` needs protecting from the polish (W-108, W-117). |
| CAM-5 | Re-evaluate the RBF basis in Blender to apply the silhouette fit to the rig. | The fit clamps per vertex and moves its centres each round. Transfer the per-vertex displacement (W-117). |
| CAM-12 | Truncate the dense RBF at 3 σ, "a change below 1e-4". | At 3 σ the kernel is still 1.1 % of its peak. 1e-4 needs about 4.3 σ (W-210). |
| CAM-14 | Route `eval/metrics.silhouette` through a shared fast rasteriser. | It is the Tier A scorer. It must keep every face and its supersampling (W-204). |
| EVAL-6 | Limit the range-of-motion self-intersection test to triangles near a moved one, with neighbours taken from the rest pose. | That misses a fingertip reaching the palm and a forearm reaching the upper arm. Use posed positions (W-202). |
| FACE-13 | Skip the face-stage GLB export when `to_stage` is `fit_face`. | The stage function never receives `to_stage`. When the stage runs alone, that GLB is the only viewable output. Use an explicit flag or the stamps of W-106 (W-210). |
| FIT-1 | Replace the N-RICP wrap by `wrap_mpfb2_head`. | Not a drop-in: it returns a tuple, needs other inputs, and allows 45 mm of displacement against 14 mm (W-414). |
| HAIR-8 | Replace `_rasterize_head_depth_exact` by `rasterize_zbuffer_np`. | Not a duplicate: flat depth per triangle against interpolated depth. The swap changes occlusion results (W-501). |
| HAIR-12 | Drop the unread `depth_ao` atlas and stop computing card normals. | Two unit tests assert both. Change them in the same commit (W-209). |
| INGEST-2 | Pass all images to Marigold in one list. | The images differ in size and the preprocessor refuses the batch. Load each pipeline once and call it per image (W-206). |
| INGEST-3 | Store the Marigold maps small, "because every reader resizes on load". | The skin bake uses the albedo and the roughness at full resolution. The resize on load is mandatory, for both maps (W-303). |
| INGEST-10 | Load the matting model in fp16. | The inputs stay float32, the mismatch raises, and the silent fallback replaces every mask. Cast the inputs too (W-308). |
| INGEST-11 | Replace `-` by `_` in file names before classifying. | The classifier's own tokens contain `-`. Normalise the tokens the same way (W-433). |
| ORCH-4 | Raise instead of falling back to CPU maps. | Must exempt machines without CUDA and `--cpu-only` (W-110). |
| ORCH-5 | Pass `skip_glb` to the first base export. | The option does not exist. Merge the two Blender launches (W-207). |
| ORCH-6 | Hard-link the ingest folder from a cache. | NTFS cannot hard-link a folder. Link file by file (W-303). |
| ORCH-10 | Raise when a tool finds no project mesh. | The MCP tests rely on the synthetic fallback. Return `ok: false` unless a preview flag is passed, and change the tests with it (W-112). |
| RIG-2 | Add the garment arrays to the files that undo and redo snapshot. | The snapshot reads tracked files as text. A binary file raises (W-112). |
| RIG-3 | Remove boundary vertices from the occluder set. | It still culls: the nearest interior vertex gives the same signed distance. Keep a body vertex whose nearest garment vertex lies in the boundary band (W-441). |
| RIG-4 | Verify the lip-sync fix by reading `backend` from the CLI's output. | The CLI does not print it. Read `"backend"` from the output JSON (W-112). |
| RIG-6 | Save the bone heads into the base npz. | The mesh loader prefers the fitted npz, so bone heads from before the fit would not match. Take the joints from the fitted rig (W-442). |
| SKIN-1 | The alternative that indexes the tile directly. | It skips the Rust RNM kernel and may not be bit-identical. Use the ceiling division and keep the `rnm_blend` call (W-301). |
| SKIN-2 | Pack the valid texels into a (1, M) map for `cv2.remap`. | OpenCV limits a map dimension to 32,767. Use (ceil(M / 4096), 4096) (W-302). |
| SKIN-5 | Give the eye-occlusion mesh an alpha of 0.3; give the cornea a transmission material. | Under `alphaMode: MASK` with cutoff 0.5 the first is still discarded; it must export as BLEND. The second renders as an opaque white dome in a renderer without `KHR_materials_transmission` (D9, W-402). |
| SKIN-7 | Add `extra="forbid"` to the recipe models. | `model_copy(update=…)` skips validation, so a misspelt key still vanishes. Validate on patch (W-113). |
| XCUT-12 | Replace the raw GLB readers by a trimesh-based one. | trimesh's default `process=True` merges vertices and changes their count and order. Pass `process=False` (W-435). |

### 5.2 Claims that were wrong or too strong

| Finding | Claim | What is true |
|---|---|---|
| BLENDER-6 | The checked npz always differs from the body in the `.blend`. | Only when the Blender pass finds overlaps that the Python pass missed. Measure first (W-119). |
| BLENDER-10 | Body height is fitted per subject. | Not on the default path. It changes only when someone edits `base.phenotype` (W-417). |
| BLENDER-11 | The quadratic overlap loop in hygiene is a hotspot. | Only the brow and tearline meshes reach it. The cost is in the corrective-key loops (W-203). |
| CAM-1 | The sparse-triangle cost makes the camera "too close". | The direction is not established. The size of the bias needs a run (W-205). |
| CAM-8 | P1; the model lookup walks the whole repository. | P3. The file is one level down and found in milliseconds. The wrong import name is real (W-212). |
| EVAL-9 | Nothing tests the morphs for folded triangles. | The flipped-normal test covers the lip and lid regions. The gaps are the rest mesh and folds outside those regions (W-437). |
| FACE-1 | The stiffness loss under the chin happens on every run; 0.21 becomes 0.25. | Only when bare silhouettes are supplied, which is off by default. The arithmetic is 0.09 to 0.25 (W-417). |
| FACE-3 | Each morph edit triggers a full rebuild, and the weights are dead. | A rebuild happens only with `rebuild=True`. The weights take effect on the next build from `base`. The tool rebuilds from the wrong stage (W-112). |
| FACE-9 | P1: the rasteriser dominates the face fit. | Not measured. P2; measure first (W-204). |
| FACE-11 | The target alignment runs on every fit. | Only with a coarse target mesh. `align_prior_to_base` is off the pipeline (W-210). |
| FACE-12 | The `priors` package loads `torch` and OpenCV on the hair path. | False. The package is not used by the pipeline at all (W-501). |
| FIT-1 | P0. | The N-RICP wrap is opt-in. P2 (W-414). |
| FIT-2 | The bound "6π² · area". | Wrong; the bound is about 16 · area. The conclusion holds: the result equals the plain additive transfer (W-411). |
| FIT-10 | The rasteriser's cost is why the fit works at 256 pixels. | Speculation. The timing needs a run (W-204). |
| HAIR-2 | The headline about the length clamp. | It contradicts the note's own analysis. The real defects are fixed lengths, an unreachable archetype and constant parting values (W-422). |
| HAIR-4 | An over-carved hull pulls the cards inward. | A hull under 250 to 300 points is ignored, so it often does nothing at all (W-424). |
| HAIR-5 | Step 2 of the Gabor fix, masking `part_score`. | Redundant: it is built from the coherence, which is already masked (W-303). |
| HAIR-14 | An "80 to 150 thousand card hero budget". | Unsupported. The default is about 14 thousand triangles (W-422). |
| ORCH-1 | P0: `eval` scores a mismatched asset. | P1. Hygiene writes the new body into the old hair file, so the scored asset is a hybrid of new body and old parts (W-106). |
| ORCH-3 | Edited morph weights are lost. | They apply on the next build from `base`. Only the `rebuild=True` path drops them (W-112). |
| ORCH-4 | The fallback is never reported. | The first ingest records it in `audit.json`. The next ingest overwrites that (W-110). |
| ORCH-7 | `cam_solve` prints into the MCP stream. | It is not on the build path. Other stage code is (W-111). |
| ORCH-9 | One function is defined twice. | They are two different functions. Both are reached only from tests (W-501). |
| RIG-5 | The wrinkle weights give wrong wrinkle maps in the asset. | No wrinkle maps are shipped, and nothing reads the weights (W-112). |
| RIG-6 | The rest pose is an A-pose. | It is arms down at 20°, which makes the capsule overlap worse. Its size needs a run (W-442). |
| RIG-7 | The viseme mix makes the lips intersect. | Unproven. Hygiene already clears `mouthClose` on its own. Needs a run (W-442). |
| RIG-9 | `transfer_skin_weights` raises on a bad row sum. | Only its wrapper does. The bone count must come from the body rig, not a fixed 53 (W-442). |
| RUST-1 | Feather and fade widths depend on the backend. | They do not. The fill resolution does (W-407). |
| RUST-2 | The coarsest pyramid level is black; every seam gets a dark band. | The coarsest level holds the mean colour. Black enters one level down. A visible band is not shown; look at a bake (W-401). |
| RUST-3 | A missing symbol raises `AttributeError` from every wrapper. | Only on the first load. Later calls return `None` silently (W-502). |
| RUST-5 | Four of six output buffers are discarded. | Three of six (W-502). |
| RUST-9 | The kernel reads 9 F values past the buffer. | No caller can pass a flat array today. If one did, 6 F values would lie past the end (W-502). |
| SKIN-4 | Roughness is applied twice on the final asset, and the pore texture aliases. | Twice only on intermediate GLBs, because no shader runs on a final asset. The aliasing claim has no basis (W-109). |
| SKIN-8 | The brows in the final GLB carry 67 morph targets. | Hygiene clears them. The cost is base-stage time and an invisible mesh (W-104, W-208). |
| SKIN-10 | `skin_med` inherits the grade. | It is computed before the grade. The filled texels and the harmonisation statistics do inherit it (W-408). |
| SKIN-11 | The glare mask grows by 11 pixels. | By 5: the kernel is 11 × 11. The reviewer missed that the top of the iris is replaced by a mirror image (W-405). |
| XCUT-2 | The blend function quoted for the eye occlusion; P0. | The quoted function was wrong; the fix (`premultipliedAlpha: true`) is right. P1: only the viewer is affected (W-109). |
| XCUT-3 | Removing unused recipe fields breaks old recipes. | The schema ignores unknown keys (W-113). |
| XCUT-8 | Parking modules risks the Workbench's imports. | The Workbench imports no Python (W-501). |
| XCUT-11 | Example: expression images are picked up by the hair fit and the scorer. | They get the kind `expression` and are not picked. The real differences are the token lists and the tie-breaks (W-433). |
| XCUT-13 | The subsurface term uses its fallback for a scene without lights. | Unreachable in the Workbench viewer, which has three directional lights. The defect is the average over lights of zero intensity (W-109). |
| XCUT-14 | The fold-over tests disagree with each other. | The copies agree. Only the self-intersection definitions differ (W-437). |
| XCUT-15 | Two Laplacian normalisations make the weights incomparable. | There are three, and the practical effect is small (W-504). |
| XCUT-16 | No test compares the GPU and CPU paths. | The next test in the same file does; one test is misnamed (W-505). |

### 5.3 Corrections to the review's own earlier numbers

| Earlier statement | Correction |
|---|---|
| Hygiene takes 13 to 24 minutes. | 6.1 to 18.9 minutes with verification; 7.7 at the median over 22 runs. |
| The BVH rebuild in `_clean_hair_cards` is a quadratic hotspot. | The whole Blender part before the export takes 19 s. |
| Hair cards lose 41 to 77 %; `out/vela_v2` goes from 6,144 to 2,368. | Measured again over eight runs: 39 to 89 %. `out/vela_v2` was rewritten during the review and now has 3,772. |
| The four `out/full*` GLBs opened were written by Blender and have a rig. | True for those four. Of all 56, 13 were written by trimesh and have no rig. They are the ones the acceptance table prefers (W-117). |
| The lowest point of final GLBs is 0.8 to 2.2 mm above the floor. | True for the 40 human GLBs the pipeline built. The ten human silhouette-fit outputs lie between 33 mm below and 59 mm above. |

### 5.4 Checked and found sound

No work item changes these:

- `eval/thresholds.yaml` equals the brief. The review ran `python eval/check_thresholds.py` on 2026-12-09; it reads two files and printed `THRESHOLDS MATCH BRIEF` for all eleven values. It compares the values the brief names; a key that exists only in the YAML is not compared.
- The GLB readers and writers convert between Y-up and Z-up consistently (read in the code, confirmed by the validator).
- The arms-down pose is baked into the mesh, every shape key and the rest pose, so rest = reference = bind (read in the code).
- The Tier A scorer draws every face with supersampling (read in the code, confirmed by the validator).
- `web/moppet-materials.js` and the Workbench copy are byte-identical (same SHA-256 on 2026-12-09), and a unit test asserts it.

## 6. Evidence appendix

### Appendix A. Measurements

Everything here was measured on 2026-12-09 on the files then on disk. The tree and `out/` were being written by other sessions, so the numbers will have moved. Each can be reproduced with the commands named.

#### A.1 Method

- **Disk.** Sizes and counts come from a walk of `out/` (22,009 files, 80.8 GB). Duplicates were found by grouping files of equal size and then comparing SHA-256.
- **Time.** No profiler was run. Phase times come from the modification times of the files each phase writes (`face_fitted_clean.npz`, the candidate GLB, the `.blend`, `bs_report.json`, `cameras_all.json`, `metrics.json`) and from the `timing_s` block of `bs_report.json`. A phase time is therefore the gap between two files and includes anything else the machine did in that gap.
- **GLB contents.** Read with the probe of Appendix C, which parses the JSON chunk and the image headers and decodes no geometry.
- **Code counts.** Line counts by reachability come from an import graph over `src`, `eval` and `tests` (`findings/XCUT.md`, checked in `verdicts/XCUT.md` (a)). Lint counts come from `ruff check` on the tree, without fixing anything.

#### A.2 Time

Section 2.1 holds the table. Its sources:

| Number | Source |
|---|---|
| Newest run, per phase | file times in `out/vela_marr_cc5port/04_hair/_hygiene_tmp/`, `04_hair/` and `05_eval/` |
| Medians over other runs | the same files in every run folder that has a complete set: 42 sets for the npz check and the Blender phases, 30 for the Python clean, 22 for hygiene with verification |
| Range of motion and blendshape checks | `timing_s.rom` and `timing_s.morphs` in 29 `bs_report.json` files |

#### A.3 Final GLBs

56 files named `04_hair/character_final.glb` exist under `out/`.

| Group | Files | Skin | Morph targets | Materials with `extras.moppet` | Lowest vertex |
|---|---|---|---|---|---|
| Written by Blender, `.bak` beside it (in-place hygiene ran) | 27 | 1 | 67 or 99 | 0 in all 27 (the `.bak` has 8 in 26 of them, 0 in the Vitruvian run) | 0.8 mm (2.2 mm Vitruvian) |
| Written by Blender, no `.bak`, with extras | 11 | 1 | 67 or 99 | 8 | 0.8 mm |
| Written by Blender, no `.bak`, no extras: two older runs | 2 | 1 | 67 or 99 | 0 | 0.8 mm |
| Written by Blender: `robbi_body` (W-117) | 3 | 0 | 0 | 0 | 26 mm below |
| Written by trimesh (silhouette-fit output, W-117) | 13 | 0 | 0 | 0 | human files: 33 mm below to 59 mm above |

The 13 trimesh-written files: `full5/subj_1001`, `1003`, `1004`, `1005`; `full5_loo45/subj_1001`, `1004`; `full6/subj_1001`, `1003`, `1005`; `full6_loo45/subj_1001`, `1003`, `1004`; `full6_v2/subj_1003`.

None of the 56 files has a rotation, translation or scale on a node that holds a mesh. The 40 human files that Blender wrote: 12.4 to 66.1 MB (median 31.8), 75,843 to 149,636 triangles, 53 to 56 bones, every material `doubleSided`, height 1.69 to 1.81 m.

Before and after hygiene, for the five runs that have a matching pair (`character_final.glb.bak` against `character_final.glb`):

| Run | Hair-card triangles | Eyelash morph targets | Teeth triangles | Materials with extras | Embedded images | Size (MiB) |
|---|---|---|---|---|---|---|
| `vela_v2/subj_1001` | 6,144 → 3,772 | 56 → 0 | 7,120 → 6,636 | 8 → 0 | 12 → 9 | 19.5 → 18.8 |
| `full9_hero/subj_1001` | 6,144 → 2,468 | 31 → 0 | 7,120 → 6,636 | 8 → 0 | 12 → 9 | 19.9 → 19.2 |
| `full7e_hero/subj_1001` | 6,144 → 2,260 | 33 → 0 | 7,120 → 6,636 | 8 → 0 | 13 → 10 | 19.3 → 18.6 |
| `vela_vitruvian/subj_1001` | 6,144 → 3,624 | 39 → 0 | no teeth mesh | 0 → 0 | 9 → 9 | 12.2 → 11.8 |
| `vela_marr_cc5port` | 13,544 → 3,162 | 34 → 0 | 7,120 → 6,636 | 8 → 0 | 14 → 11 | 25.8 → 25.9 |

In `vela_marr_cc5port` the `.bak` is stale: it dates from 13:25 and holds 5,888 card triangles, while the hair stage ran again at 14:46 and wrote 13,544 (`hair_cards.npz`). Hygiene makes the `.bak` only when none exists, so after a second build it no longer matches the stage output. The card count in that row comes from the npz; its other "before" values come from the stale `.bak`.

The `compare` block the probe printed for `out/vela_v2/subj_1001/04_hair` (before: `.glb.bak`, after: `.glb`):

```json
{
  "meshes_changed": [
    {"name": "moppet_hair_cards", "triangles": [6144, 3772], "morph_targets": [0, 0]},
    {"name": "subj1001_eyebrows",   "triangles": [80, 68],     "morph_targets": [21, 0]},
    {"name": "subj1001_eyelashes",  "triangles": [636, 624],   "morph_targets": [56, 0]},
    {"name": "teeth_base",          "triangles": [7120, 6636], "morph_targets": [12, 12]}
  ],
  "materials_changed": [],
  "extras_lost": ["moppet_hair_cards", "subj1001_cornea", "subj1001_eye_occlusion", "subj1001_eyebrow",
                  "subj1001_eyelash", "subj1001_iris", "subj1001_skin", "subj1001_tearline"],
  "extras_gained": [],
  "images_lost": ["moppet_hair_cards_flow_id_rt", "subj1001_skin_micro_normal", "subj1001_skin_sss_thickness"],
  "images_gained": [],
  "lowest_z_m": [0.00083, 0.00083],
  "lost": [
    "triangles: 130320 -> 127440",
    "materials_with_moppet_extras: 8 -> 0",
    "images: 12 -> 9",
    "triangles of moppet_hair_cards: 6144 -> 3772",
    "morph targets of subj1001_eyebrows: 21 -> 0",
    "triangles of subj1001_eyebrows: 80 -> 68",
    "morph targets of subj1001_eyelashes: 56 -> 0",
    "triangles of subj1001_eyelashes: 636 -> 624",
    "triangles of teeth_base: 7120 -> 6636"
  ]
}
```

Both files: generator `Khronos glTF Blender I/O v5.3.43`, 15 meshes, 11 materials (all `doubleSided`), 1 skin, 53 bones, 67 morph targets on the body, no mesh node with a transform. Height 1.7225 m before, 1.7308 m after.

The silhouette fit and the floor, on `out/full6/subj_1001` (before: the Blender-written `.bak`; after: the trimesh-written GLB):

| Mesh | Height range before (m) | After (m) |
|---|---|---|
| `base.001` (body) | 0.00083 to 1.69879 | −0.01793 to 1.69879 |
| `moppet_hair_cards` | 1.45205 to 1.70955 | 1.36505 to 1.71850 |

#### A.4 Hair hull

`volume_points` in `04_hair/hair_report.json`, with the hair stage's card count:

| Run | `volume_points` | `hair_triangles` |
|---|---|---|
| `full7c/subj_1003`, `hairsil_1001`, `full3/subj_1003` | 0 | 6,144; 27,340; 27,340 |
| `n1real_1001` | 39 | 27,340 |
| `full9_hero/subj_1001` | 1,089 | 6,144 |
| `full7e_hero/subj_1001`, `full7b_nb/subj_1001` | 1,172 | 6,144 |
| `vela_marr_cc5port` | 1,222 | 13,544 |
| `vela_v2/subj_1001` | 8,263 | 6,144 |

The consumers ignore a hull under 250 to 300 points (W-424).

#### A.5 Code

| Count | Value |
|---|---|
| Lines in `src/moppet` | 36,786 |
| Reached from a build, the CLI or the MCP server | 24,423 |
| Reached from scripts in `eval/` only | 2,021 |
| Reached from unit tests only | 8,326 |
| Reached from nothing | 2,016, of which 1,623 are documented manual tools |
| Functions and classes referenced nowhere | 27 definitions, 1,246 lines |
| Functions and classes referenced only by tests | 40 definitions, 2,188 lines |
| `ruff`: B023 (loop variable captured by a closure) | 61 |
| `ruff`: F841 (assigned and never used) | 49 |
| `ruff`: F401 (unused import) | 37 |
| `ruff`: F811, F541 | 1 each |
| Hand-written scripts under `out/` | 123 files, 702 KB |
| Reviewer findings | 166 in 13 areas |
| Validator verdicts | 161: 75 confirmed, 81 partly, 5 need a run, 0 refuted |

### Appendix B. How the review was done

1. **Thirteen reviewers**, one per area (section 7), read the code without changing it. Each returned 5 to 16 findings with a verbatim anchor, the mechanism, a proposed fix and a way to verify it, plus a list of what it had checked and found sound. Two lenses: what wastes time, memory or disk, and what makes the produced character worse or its numbers untrustworthy.
2. **Twelve validators**, one per area except `CONV`, each got one reviewer's findings with the instruction to try to refute them by reading the code again, and to look for defects the reviewer had missed. Their corrections override the reviewers' notes.
3. **Measurements** on `out/` by the review itself: disk, timestamps, logs, and the contents of every final GLB.
4. **Merge.** 166 findings became 82 work items. Duplicates across areas were merged; each item names its sources. Every finding is cited by at least one item.

What a grade of **V** does and does not mean: two independent readers agree on what the code does. Neither ran it. Items graded **R** say so, and start with a measurement.

### Appendix C. Source of `eval/glb_probe.py`

W-004 adds this file. It uses the standard library only. The review ran exactly this source with the project's interpreter; its exit codes were 0 for one file, 0 for a pair, 1 for a pair with `--fail-on-loss` when something was lost, 0 for the same file twice with `--fail-on-loss`, and 2 for no arguments.

```python
"""Describe a GLB as JSON, and compare two GLBs.

    python eval/glb_probe.py <a.glb>                 describe one file
    python eval/glb_probe.py <before.glb> <after.glb>  describe both and list what changed
    python eval/glb_probe.py <before.glb> <after.glb> --fail-on-loss
                                                     exit 1 when the second file lost triangles,
                                                     morph targets, bones, material extras or images

Standard library only. It reads the JSON chunk and the image headers; it does not decode geometry.
The bounding box comes from the POSITION accessors' min and max, in mesh-local coordinates. glTF is
Y up, so the lowest point of a Z-up asset is the minimum of glTF Y. Mesh nodes that carry their own
transform are listed, because the bounding box ignores them.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

_JSON, _BIN = 0x4E4F534A, 0x004E4942


def _read(path: Path) -> tuple[dict, bytes, bytes]:
    raw = path.read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError(f"{path} is not a binary glTF file")
    off, doc, blob = 12, None, b""
    while off + 8 <= len(raw):
        length, kind = struct.unpack_from("<II", raw, off)
        off += 8
        chunk = raw[off:off + length]
        off += length
        if kind == _JSON:
            doc = json.loads(chunk.decode("utf-8"))
        elif kind == _BIN:
            blob = chunk
    if doc is None:
        raise ValueError(f"{path} has no JSON chunk")
    return doc, blob, raw


def _image_info(data: bytes) -> tuple[str, int, int]:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack_from(">II", data, 16)
        return "png", width, height
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                height, width = struct.unpack_from(">HH", data, i + 5)
                return "jpeg", width, height
            i += 2 + struct.unpack_from(">H", data, i + 2)[0]
        return "jpeg", 0, 0
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp", 0, 0
    if data[:12] == b"\xabKTX 20\xbb\r\n\x1a\n":
        width, height = struct.unpack_from("<II", data, 20)
        return "ktx2", width, height
    return "unknown", 0, 0


def probe(path: str | Path) -> dict:
    path = Path(path)
    doc, blob, raw = _read(path)
    accessors = doc.get("accessors", [])
    views = doc.get("bufferViews", [])

    meshes, lo, hi = [], [float("inf")] * 3, [float("-inf")] * 3
    for mesh in doc.get("meshes", []):
        triangles = vertices = targets = 0
        z_lo, z_hi = float("inf"), float("-inf")
        for prim in mesh.get("primitives", []):
            pos = prim.get("attributes", {}).get("POSITION")
            if pos is not None:
                acc = accessors[pos]
                vertices += acc["count"]
                if "min" in acc and "max" in acc:
                    lo = [min(a, b) for a, b in zip(lo, acc["min"])]
                    hi = [max(a, b) for a, b in zip(hi, acc["max"])]
                    z_lo, z_hi = min(z_lo, acc["min"][1]), max(z_hi, acc["max"][1])
            if prim.get("mode", 4) == 4:
                count = accessors[prim["indices"]]["count"] if "indices" in prim else (accessors[pos]["count"] if pos is not None else 0)
                triangles += count // 3
            targets = max(targets, len(prim.get("targets", [])))
        meshes.append({"name": mesh.get("name", ""), "triangles": triangles, "vertices": vertices, "morph_targets": targets,
                       "z_range_m": [round(z_lo, 5), round(z_hi, 5)] if z_lo != float("inf") else None})

    materials = []
    for mat in doc.get("materials", []):
        extras = mat.get("extras") or {}
        pbr = mat.get("pbrMetallicRoughness") or {}
        materials.append({
            "name": mat.get("name", ""),
            "alphaMode": mat.get("alphaMode", "OPAQUE"),
            "alphaCutoff": mat.get("alphaCutoff", 0.5) if mat.get("alphaMode") == "MASK" else None,
            "doubleSided": bool(mat.get("doubleSided", False)),
            "baseColorAlpha": (pbr.get("baseColorFactor") or [1, 1, 1, 1])[3],
            "moppet_extras": "moppet" in extras,
            "extensions": sorted((mat.get("extensions") or {}).keys()),
        })

    images, image_bytes = [], 0
    for img in doc.get("images", []):
        if "bufferView" not in img:
            images.append({"name": img.get("name", ""), "format": "external", "uri": img.get("uri", ""), "bytes": 0})
            continue
        view = views[img["bufferView"]]
        start = view.get("byteOffset", 0)
        data = blob[start:start + view["byteLength"]]
        kind, width, height = _image_info(data)
        image_bytes += len(data)
        images.append({"name": img.get("name", ""), "format": kind, "width": width, "height": height,
                       "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()[:16]})

    skins = doc.get("skins", [])
    moved = [n.get("name", "") for n in doc.get("nodes", [])
             if "mesh" in n and any(k in n for k in ("translation", "rotation", "scale", "matrix"))]
    has_box = lo[0] != float("inf")
    return {
        "file": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "generator": doc.get("asset", {}).get("generator", ""),
        "extensionsUsed": doc.get("extensionsUsed", []),
        "totals": {
            "triangles": sum(m["triangles"] for m in meshes),
            "vertices": sum(m["vertices"] for m in meshes),
            "meshes": len(meshes),
            "materials": len(materials),
            "materials_with_moppet_extras": sum(m["moppet_extras"] for m in materials),
            "materials_double_sided": sum(m["doubleSided"] for m in materials),
            "images": len(images),
            "image_bytes": image_bytes,
            "skins": len(skins),
            "bones": max((len(s.get("joints", [])) for s in skins), default=0),
            "max_morph_targets": max((m["morph_targets"] for m in meshes), default=0),
            "animations": len(doc.get("animations", [])),
        },
        # glTF axes are (x, y up, z); the asset's Z-up frame is (x, -z, y).
        "bbox_zup": {
            "min": [round(lo[0], 5), round(-hi[2], 5), round(lo[1], 5)],
            "max": [round(hi[0], 5), round(-lo[2], 5), round(hi[1], 5)],
            "lowest_z_m": round(lo[1], 5),
            "height_m": round(hi[1] - lo[1], 5),
        } if has_box else None,
        "mesh_nodes_with_transform": moved,
        "meshes": meshes,
        "materials": materials,
        "images": images,
    }


def compare(before: dict, after: dict) -> dict:
    """List what the second file lost or gained against the first."""
    b_mesh = {m["name"]: m for m in before["meshes"]}
    a_mesh = {m["name"]: m for m in after["meshes"]}
    mesh_changes = []
    for name in sorted(set(b_mesh) | set(a_mesh)):
        b, a = b_mesh.get(name), a_mesh.get(name)
        if b is None or a is None:
            mesh_changes.append({"name": name, "change": "added" if b is None else "removed"})
        elif (b["triangles"], b["morph_targets"]) != (a["triangles"], a["morph_targets"]):
            mesh_changes.append({"name": name, "triangles": [b["triangles"], a["triangles"]],
                                 "morph_targets": [b["morph_targets"], a["morph_targets"]]})
    b_ext = {m["name"] for m in before["materials"] if m["moppet_extras"]}
    a_ext = {m["name"] for m in after["materials"] if m["moppet_extras"]}
    b_img = {i["name"] for i in before["images"]}
    a_img = {i["name"] for i in after["images"]}
    material_changes = []
    b_mat = {m["name"]: m for m in before["materials"]}
    for mat in after["materials"]:
        old = b_mat.get(mat["name"])
        if old and (old["alphaMode"], old["doubleSided"]) != (mat["alphaMode"], mat["doubleSided"]):
            material_changes.append({"name": mat["name"], "alphaMode": [old["alphaMode"], mat["alphaMode"]],
                                     "doubleSided": [old["doubleSided"], mat["doubleSided"]]})
    bt, at = before["totals"], after["totals"]
    lost = []
    for key in ("triangles", "bones", "max_morph_targets", "materials_with_moppet_extras", "images"):
        if at[key] < bt[key]:
            lost.append(f"{key}: {bt[key]} -> {at[key]}")
    for change in mesh_changes:
        if "morph_targets" in change and change["morph_targets"][1] < change["morph_targets"][0]:
            lost.append(f"morph targets of {change['name']}: {change['morph_targets'][0]} -> {change['morph_targets'][1]}")
        if "triangles" in change and change["triangles"][1] < change["triangles"][0]:
            lost.append(f"triangles of {change['name']}: {change['triangles'][0]} -> {change['triangles'][1]}")
    return {
        "meshes_changed": mesh_changes,
        "materials_changed": material_changes,
        "extras_lost": sorted(b_ext - a_ext),
        "extras_gained": sorted(a_ext - b_ext),
        "images_lost": sorted(b_img - a_img),
        "images_gained": sorted(a_img - b_img),
        "lowest_z_m": [(before["bbox_zup"] or {}).get("lowest_z_m"), (after["bbox_zup"] or {}).get("lowest_z_m")],
        "lost": lost,
    }


def main(argv: list[str]) -> int:
    fail_on_loss = "--fail-on-loss" in argv
    paths = [a for a in argv if not a.startswith("--")]
    if len(paths) not in (1, 2):
        print(__doc__)
        return 2
    reports = [probe(p) for p in paths]
    out: dict = {"files": reports}
    if len(reports) == 2:
        out["compare"] = compare(reports[0], reports[1])
    print(json.dumps(out, indent=2))
    if fail_on_loss and len(reports) == 2 and out["compare"]["lost"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
```

## 7. Coverage

### 7.1 What was reviewed

| Area | Code | Findings | Validated |
|---|---|---|---|
| `ORCH` | `pipeline.py`, `mcp_server.py`, `cli.py`, `schema.py`, `core/gpu_guard.py`, the two base adapters, `pyproject.toml`, `README.md` | 12 | yes |
| `INGEST` | `stages/ingest.py`, `stages/matte.py`, `ingest/face_landmarks_v2.py`, `src/moppet/eval/score.py`, `render_passes.py`, `feature_pinmap.py`, `ear_pinmap.py`, `blender/render_eval_views.py` | 14 | yes |
| `CAM` | `fit3d/cam_solve.py`, `body_cam.py`, `body_fit.py`, `full_sil_fit.py`, `hair_sil_fit.py` | 14 | yes |
| `FIT` | `fit3d/sweep_fit.py`, `sfs_fit.py`, `dense_fit.py`, `bezier_pin_fit.py`, `phenotype_fit.py`, `stages/nricp_wrap.py`, `stages/deformation_transfer.py` | 14 | yes |
| `FACE` | `stages/refine_face.py`, `stages/diff_raster.py`, `priors/` | 14 | yes |
| `SKIN` | `stages/bake_skin_pbr.py`, `skin/skingen.py`, `skin/pbr_synth.py`, `blender/apply_skin_pbr.py`, `build_eyes_hd.py`, `build_lashes_brows.py` | 14 | yes |
| `HAIR` | `stages/hair_fit.py`, `hair_archetypes.py`, `hair_gabor_conformed.py`, `hair_atlas.py`, `hair_volume.py`, `hair_3dgstrands.py`, `hair_gaussian_splats.py`, `blender/apply_hair_3dgstrands.py` | 14 | yes |
| `RIG` | `rig/`, `anim/`, `wardrobe/`, and the CLI and MCP entry points that reach them | 12 | yes |
| `RUST` | `rust/moppet_core/src/`, `skin/rust_ops.py`, `wardrobe/rust_ops.py`, `core/rust_accel.py` | 9 | yes |
| `BLENDER` | `blender/mesh_hygiene.py`, `build_base_hd.py`, `build_vitruvian_cc0.py`, `pose_arms.py`, `eval/run_hygiene.py` | 14 | yes |
| `EVAL` | `eval/run_all.py`, `tier_a.py`, `tier_b.py`, `metrics.py`, `mesh_checks.py`, `export_checks.py`, `blendshape_checks.py`, `make_deliverables.py`, `blender/rom_pose_eval.py`, the `diag_*` and sweep scripts | 14 | yes |
| `XCUT` | Across the tree: reachability of every module, duplicated helpers, `web/moppet-materials.js` against three.js r187, the unit tests, docs against code | 16 | yes |
| `CONV` | The workspace conventions against `eval/export_checks.py`, the object names set in the Blender scripts, `README.md` and `SKILL.md` | 5 | no; checked directly by the review (W-432) |

The lists name the files the findings of each area point at; they are not complete. Paths without a folder prefix are under `src/moppet/`. The reachability table in `findings/XCUT.md` names every module of `src/moppet` with its line count and its importer.

### 7.2 What was not reviewed

- **Nothing was run** except the read-only `eval/check_thresholds.py`, `ruff check`, and the probe of Appendix C. No build, no unit tests, no Blender, no `cargo`. Every time in this report comes from file timestamps and logs.
- **The 123 hand-written scripts under `out/`** (W-005) were counted, and four were opened to trace the reference rows (W-117). They were not reviewed.
- **The Workbench**, beyond its copy of the shader, the vendored three.js it is compiled against, and the lights of its viewer.
- **Jolteon.** Whether it supports transmission, alpha blending of the eye meshes or the texture formats of D10 was not checked (D9, D10).
- **The delivered FBX and USD files.** Their axes and units were not opened (W-432).
- **`.venv` and third-party code.** One consequence: the transport that the MCP SDK uses by default was not confirmed (W-111).
- **`rigid-stack-*/`, `spikes/`, `cbarbaby_brief_files/`, `assets/` contents and `.cache/`.**
- **Visual quality.** No render was looked at. Every `[changes-output]` item therefore asks the executing agent to look at the result (rule 9). Items graded R name what to measure first.
- **A second subject.** Most stored runs use one reference set (`subj_1001`, 33 views). Findings about constants tied to one head (W-417) and about hair (W-421 to W-424) predict what happens on other subjects; they were not tested on one.

### 7.3 Files this review added

| File | Content |
|---|---|
| `docs/CODE_REVIEW_2026-12-09.md` | this report |
| `docs/code_review_2026-12-09/findings/<AREA>.md` | 13 files: the reviewers' notes, not validated |
| `docs/code_review_2026-12-09/verdicts/<AREA>.md` | 12 files: the validators' verdicts |

No existing file was changed.

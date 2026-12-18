# Findings: EVAL

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `EVAL` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/EVAL.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
`eval/run_all.py` is the scorer. It runs `check_thresholds.py` in a subprocess, which diffs `thresholds.yaml` against regexes over the brief. For synthetic subjects gt_2001..2005 it reads `out/N1_{full,sv,loo45}_<s>/02_face/face_fitted.npz` and scores Tier A against silhouettes of the ground-truth mesh, Tier B with `tier_b.tier_b` (trimmed rigid ICP, then exact point-to-triangle distance from `metrics.point_triangle_dist`), and Tier C on the held-out 45° view. For reference subjects 1001..1005 it scores the shipped `04_hair/character_final.glb` with `tier_a.tier_a` at the cameras in `05_eval/cameras_all.json`, comparing against the ingest `head_silhouette.png` (the full-person foreground) after resizing to a 2048 px long edge; landmark error uses the `02_face` npz. It then runs `mesh_checks`, `export_checks` (3 Blender launches and 1 Node launch) and `blendshape_checks` (1 Blender launch for the range-of-motion poses) on a single asset, and writes `out/run_all.json`. `run_hygiene.py`, called at the end of every pipeline eval stage, runs the same three checks again. `make_deliverables.py` (behind `moppet deliver`) re-runs the export checks and renders a turntable and silhouette heatmaps. The remaining files are one-off experiment, diagnostic and shell scripts, plus the generator for the synthetic ground truth (`synthetic/make_synth.py` and `blender_synth.py`).

## Findings

### EVAL-1. export_checks leaves its ~78 MB FBX and USD round-trip files (plus the USD texture copies) in every run folder
- category: waste-disk
- severity: P1
- confidence: high. I did not open the folders to see which texture directory the USD exporter creates (`export_textures_mode="NEW"` writes the textures next to the .usdc).
- location: `eval/export_checks.py:1066-1111` (check_blender), `:1118-1145` (check_exports). Callers: `eval/run_hygiene.py:617`, `eval/run_all.py:113`, `eval/make_deliverables.py:47`.
- anchor: `fbx, usd = out_dir / "export_check.fbx", out_dir / "export_check.usdc"`
- problem: The FBX (with `embed_textures=True`) and the USD (textures written as separate files) exist only so they can be re-imported and compared. Nothing deletes them, and nothing reads them except the deliverable path. `run_hygiene` runs on every build's eval stage and writes into `<out_dir>/export_check`, so every build leaves about 47 MB of .usdc, 31 MB of .fbx, the USD texture copies, `_blender_probe.py`, `_three_load.mjs` and `_blender_*.json`.
- evidence: `_BLENDER_PY` writes both files (lines 990-1003). Grep for `export_check.fbx|export_check.usdc|unlink|rmtree` in export_checks.py finds no cleanup. You measured 4.1 GB across 53 run folders.
- fix: Add `keep_exports: bool = False` to `check_exports` and pass it through to `check_blender`. Once each re-import has finished, and only if `keep_exports` is False, unlink the FBX and .usdc, remove the texture directory the USD export created, and remove `_blender_probe.py` and `_three_load.mjs`. Keep the small JSON results. Pass `keep_exports=True` only from `make_deliverables.main`, where the FBX and USD are the deliverables. Update `tests/unit/test_export_checks.py:94` (`assert (Path(r["out_dir"]) / "export_check.fbx").exists()`): either call with `keep_exports=True` at line 77 or assert that the file was removed. Separately, run a one-off delete of the existing `export_check.fbx` and `export_check.usdc` files under the run folders.
- impact: About 78 MB or more saved per build; 4.1 GB reclaimed now. No metric changes.
- verify: Run `pytest tests/unit/test_export_checks.py`. After one `moppet build ... --to eval`, `<run>/.../export_check/` should hold only JSON.
- risk: Someone who opens the FBX by hand from the hygiene folder will no longer find it. The deliverables still have it.

### EVAL-2. analyse_rom decompresses the whole all-poses array once for every pose (84 times)
- category: waste-time
- severity: P1
- confidence: high. I did not time it.
- location: `eval/blendshape_checks.py:830-843` (analyse_rom). The producer is `blender/rom_pose_eval.py:155`.
- anchor: `for i, n in enumerate(names):` / `Vp = d["poses"][i].astype(np.float64)[rep]`
- problem: `d = np.load(info["npz"])` returns an NpzFile, and `d["poses"]` re-reads and re-inflates the whole `(P, V, 3)` float64 array (P=84) on every access. The file is written with `np.savez_compressed`. The loop therefore performs 84 full decompressions and 84 temporary allocations of P·V·24 bytes, which is about 200 MB each for a 100K-vertex body. `semantic_checks` likewise re-reads `npz["morph_deltas"]` (all 67 deltas) even though `check_morphs` already loaded them.
- evidence: `rom_pose_eval.py:155`: `np.savez_compressed(cfg["out_npz"], rest=rest, faces=faces, pose_names=np.array(names), poses=np.array(results))`. `_eval_verts` returns float64 (`out @ np.array(...)`). `rom_pose_table()` gives 84 poses (neck 7, jaw 5, 33 per side, spine 6).
- fix: Add `poses = d["poses"]` before the loop and index `poses[i]`. In `rom_pose_eval.py:155`, write with `np.savez` instead of `savez_compressed`: the file lives in a `TemporaryDirectory` and is deleted right away. In `semantic_checks`, take the already-loaded `deltas` and `names` as arguments instead of indexing `npz[...]` again.
- impact: Decompressions drop from 84 to 1 (roughly 17 GB of inflate for a 100K-vertex body). Blender also stops compressing about 200 MB. Results are unchanged.
- verify: Compare `res["timing_s"]["rom"]` before and after on the same asset; `rom["poses"]` must be identical.
- risk: None.

### EVAL-3. Tier A silently drops every input image without a solved camera, so "every input image" is never enforced
- category: quality-limit
- severity: P1
- confidence: high. I did not count how many reference images per subject are affected.
- location: `eval/tier_a.py:16-47` (tier_a); `eval/run_all.py:54-68` (ref_row). Upstream: `src/moppet/fit3d/body_cam.py:105-121`.
- anchor: `for name, c in cams.items():` (tier_a.py:30) and, in body_cam, `if low_n.startswith(("04-", "05-", "06-")): continue` / `except Exception as e: log(f"body camera failed for {name}: {e}"); continue`
- problem: Tier A iterates only the views present in `cameras_all.json`. The following never get a camera and so never appear in `iou_min`, `chamfer_max` or `lm_px`:
  - expression (04-), viseme (05-) and 06- images;
  - eye close-ups and views of unknown kind;
  - masks under 500 px;
  - any view whose orbit solve raised an exception.
  The brief says "Tier A, reprojection, every input image of every subject". A subject can show `ok` while some of its images were never scored, and a camera-solve crash makes the minimum better. `n_images=len(rr)` is stored, but it is never compared with the number of inputs or printed.
- evidence: `tier_a.py:30`; `body_cam.py:105,108,113,121`; `run_all.py:67-68` takes min and max only over `rr`. `triage_subject` (tier_a.py:137) already lists the ingest views that have no camera (`not_in_cameras`), but run_all does not use it.
- fix: In `tier_a`, build the list of inputs from `00_ingest/audit.json` views (skip names containing "copy", as body_cam does), and return a row `{"status": "no_camera", "vclass": classify_view(name)}` for each input without a camera. In `ref_row`, return `n_inputs` and `n_scored`, plus the list of unscored names. Set `c[0]=c[1]=False` and print `UNSCORED k/N` unless every unscored view is on an explicit, commented exclusion constant in run_all. That constant needs the project owner's decision, for example hands, teeth and eye close-ups. Optionally, score 04- and 05- images with the rig-posed mesh from `solve_arkit_pose.run_subject`, which already computes `head_only_iou` and `landmark_posed_px` per expression image.
- impact: The table stops claiming coverage it does not have. Reference rows can go from ok to FAIL; numbers for views already scored do not change.
- verify: Run `python eval/run_all.py` and check that each reference row prints n_scored/n_inputs. Compare with `python eval/tier_a.py --triage out/triage <run>`, where the count of `not_in_cameras` rows should equal the unscored count.
- risk: OVERALL may flip to NOT MET until the owner decides on exclusions.

### EVAL-4. run_all's asset checks run on one default asset (vela_marr) rather than the subjects in the table; they fall back silently to vela_marr's npz and rerun 4 Blender launches that hygiene already did
- category: quality-limit
- severity: P1
- confidence: high
- location: `eval/run_all.py:8,107-126`
- anchor: `ap.add_argument("--asset", default=str(root/"runs/vela_marr/04_hair/character_final.glb"))` and `cand_npz = [ap_.parent / "face_fitted_clean.npz", ap_.parent.parent / "02_face/face_fitted.npz", root/"runs/vela_marr/02_face/face_fitted.npz"]`
- problem:
  - GOAL.md requires mesh validity, blendshapes and export load to pass for the subjects. run_all instead checks one GLB: by default vela_marr, which is also the source asset for the synthetic ground truth (`synthetic/make_synth.py:5`). None of the scored subject characters (`out/full*/subj_100x/04_hair/character_final.glb`) is checked, so `OVERALL: ALL THRESHOLDS MET` can be printed without any of them having been validated.
  - With `--asset` pointing outside a run folder, the blendshape checks quietly use vela_marr's morphs and the canonical landmark map.
  - Each run_all launches 3 Blender processes for the export checks, 1 for the range-of-motion poses, 1 Node process and 1 Python subprocess. These repeat work `run_hygiene.py:606-626` already did for the same GLB at build time. Hygiene persists only `bs_report.json`, not the mesh or export results.
- evidence: Lines 110, 113 and 124 each call the check once on `a.asset`. The `rows` loop never passes per-subject GLBs. `run_hygiene.py:606,617,620` run the same three checks.
- fix: Run the three checks for each reference row that has `full/04_hair/character_final.glb`, using that run's `02_face/face_fitted.npz`, `01_base/landmark_map.json` and `04_hair/character_final.blend`, and AND the results into that row. Remove the vela_marr and canonical fallbacks: a missing input should become an `ERROR` and therefore FAIL. Have `run_hygiene` write `mesh_check.json` and `export_check.json` next to `bs_report.json`, each storing the GLB's sha256. run_all then reuses the stored results when the hash matches and recomputes otherwise. In `check_blender`, do the FBX and USD re-imports in the same Blender process after `read_factory_settings(use_empty=True)` instead of two new launches (3 launches become 1).
- impact: The asset checks then cover the assets the table reports. With unchanged GLBs, the 4 Blender launches and 1 Node launch per run_all become 0, and each `check_exports` call saves 2 Blender start-ups. The verdict can flip to NOT MET.
- verify: Run run_all twice. On the second run, no `blender.exe` should be spawned (check the timings), and each reference row should show its own mesh, export and blendshape verdicts.
- risk: Results cached by hash could go stale if a check's code changes. Store a checker version string alongside the hash.

### EVAL-5. Blendshape checks recompute full-mesh vertex normals 3 times per morph and weight (~405 times)
- category: waste-time
- severity: P2
- confidence: high. Not timed.
- location: `eval/blendshape_checks.py:493-518` (region_penetration), called at `:555` (evaluate_morph, once per region) and `:578` (check_morphs base).
- anchor: `def region_penetration(V, F, reg, A1):` / `    vn = vertex_normals(V, F)`
- problem: `vertex_normals` does three `np.add.at` passes and arccos work over the whole head mesh. It runs once for each of the 3 regions, for each of 2 weights, for each of 67 morphs, plus 3 base calls: 405 calls, all on identical `V1`, three at a time.
- evidence: Lines 546-555: the `for name in ("lips", "eyelid_left", "eyelid_right")` loop calls `region_penetration(V1, F, reg, A2)`, and each call recomputes `vn`.
- fix: Add a `vn=None` parameter to `region_penetration` (compute it only if None). In `evaluate_morph`, compute `vn = vertex_normals(V1, F)` once before the region loop and pass it in. In `check_morphs`, compute `vn0` once for the base loop.
- impact: 405 full-mesh normal computations become 135; results are bit-identical.
- verify: Run the `check_blendshapes` JSON before and after: `morphs` must be identical and `timing_s.morphs` lower. Then run `pytest tests/unit/test_blendshape_checks.py`.
- risk: None.

### EVAL-6. The range-of-motion check runs whole-body self-intersection on every pose, though only pairs that involve a moved triangle can be "new"
- category: waste-time
- severity: P2
- confidence: high on the mechanism. I did not measure the share of moved triangles per pose.
- location: `eval/blendshape_checks.py:826-843` (analyse_rom); `:355-383` (self_intersecting_pairs).
- anchor: `pairs = self_intersecting_pairs(Vp, Fg)` / `r["self_intersections_new"] = len(keys - rest_keys)`
- problem: For each of the 84 poses, the full body runs through a CPU cKDTree broad phase and a numpy narrow phase. A triangle pair whose vertices all kept their rest positions has exactly its rest result, so it can never be "new". Finger, wrist, ankle, jaw and clavicle poses (more than 40 of the 84) move a small fraction of the mesh.
- evidence: Pass/fail uses only `self_intersections_new` and `folded_tris` (lines 844-849). `self_intersecting_pairs` already accepts `tri_ids`.
- fix: For each pose:
  1. Compute `moved = (np.linalg.norm(Vp - Vr, axis=1) > 1e-7)[Fg].any(1)`.
  2. Set `near` = the moved triangles plus every triangle whose centroid lies within `rad.max()*2` of a moved centroid (one cKDTree query on rest centroids).
  3. Compute `pairs = self_intersecting_pairs(Vp, Fg, tri_ids=near)` and keep only pairs where `moved[i] | moved[j]`.
  4. Then `new = keys - rest_keys` and `total = |{rest pairs with both triangles unmoved}| + |keys|`.

  Skip poses with no moved triangle.
- impact: The range-of-motion analysis time drops roughly in proportion to the moved fraction. The new, total and folded counts are identical.
- verify: Record `rom["poses"]` on one asset before and after; the dicts must be equal and `timing_s.rom` lower.
- risk: The 1e-7 m threshold must stay below float32 noise in `_eval_verts`. Use the same value for rest and pose.

### EVAL-7. tier_b samples 10M ground-truth points for a "visible surface" metric that run_all never reads, assumes every camera is 2048×2048, and has dead lines
- category: waste-time
- severity: P2
- confidence: high
- location: `eval/tier_b.py:15-31` (visible_mask_points), `:92-98`; callers `eval/run_all.py:27,39`.
- anchor: `def visible_mask_points(gt_verts, gt_faces, S, cams, n=10_000_000, W=2048, H=2048, cos_min=0.1, eps=0.0008, device="cuda"):`
- problem: Whenever `cams` is passed, `tier_b` calls `trimesh.sample.sample_surface(gt, 10_000_000)` (about 240 MB of float64 on the CPU, plus a GPU copy) and a 2048² z-buffer scatter per camera. That happens twice per synthetic subject in run_all (the full run, and the single-view run on line 39), i.e. 10 times per run_all. Yet run_all reads only `mean_mm`, `p95_mm` and `mean_obs_mm`; `mean_vis_mm` is read only by `score_gt.py`, `sweep_oracle.py` and `moge_single.py`. `W` and `H` ignore `c["width"]` and `c["height"]`: `make_synth` sets the short edge below 2048, and points beyond it are counted as visible. Dead code: line 21 (`Nq = ... if False else 0.0`), line 94 (the first `dv = ...`, overwritten at 97), and `rigid_register` (grep: no caller).
- evidence: Grep for `mean_vis_mm|visible_mask_points|rigid_register` finds the only readers in score_gt, sweep_oracle and moge_single, plus the definitions.
- fix: Add `with_visible=False` to `tier_b`, and compute `vis` only when it is True. Pass `with_visible=True` from `score_gt.py:24`, `sweep_oracle.py:12` and `moge_single.py:45`. In `run_all.py:39`, drop `cams=` (only `mean_mm` is used there). Inside `visible_mask_points`, use each camera's `width` and `height`. Delete lines 21 and 94 and `rigid_register`.
- impact: Removes 10 samplings of 10M points per run_all, along with their RAM and VRAM peaks. run_all numbers are unchanged. `mean_vis_mm` changes in the diagnostic scripts only (fewer points out of frame).
- verify: `out/run_all.json` must be identical; time the synthetic loop before and after.
- risk: None for run_all.

### EVAL-8. The export-load check passes when the three.js loader was skipped, and texture images are never decoded in Node
- category: quality-limit
- severity: P2
- confidence: high
- location: `eval/export_checks.py:876-881` (check_three), `:1143`, `:812-815` (the `createImageBitmap` stub in `_THREE_JS`); `eval/run_all.py:113`.
- anchor: `failures = [f"{k}: {e}" for k, v in checks.items() if v.get("ok") is False for e in (v.get("errors") or ["failed"])]`
- problem: When Node or the vendored three.js is not found, `three.ok` is None, which is not `False`. The check is then not counted as a failure, and run_all prints `export load (gltf/three/blender/fbx/usd) PASS` without the Three.js target ever having loaded the GLB. Even when it does run, `createImageBitmap` is replaced by a 1×1 stub, so a corrupt or unsupported embedded texture can never fail the three.js check. The PIL decode in the validator covers only png, jpeg and webp; ktx2 is not decoded.
- evidence: Lines 880 and 1143; the docstring says "skipped, not a failure".
- fix: Give `check_exports` a parameter `require_three: bool = True` and, when set, append `"three: not run (...)"` to `failures`. run_all and run_hygiene use the default; only the unit tests pass False. Optionally, decode each image blob in the Node script with a real decoder when one is available. Otherwise record `textures_decoded: false` and have run_all print it next to PASS.
- impact: The check can no longer pass without its target. It is stricter, so a PASS can become a FAIL on machines without Node.
- verify: Hide `node` from PATH and run `check_exports`; `passed` must be False.
- risk: CI machines without Node will fail; this is intended.

### EVAL-9. Both self-intersection tests skip every triangle pair that shares a vertex, so folds within a one-ring are never detected
- category: quality-limit
- severity: P2
- confidence: medium. The code certainly skips these pairs. I did not check whether real outputs contain such folds.
- location: `eval/mesh_checks.py:206-209` (_broad_phase); `eval/blendshape_checks.py:370-372` (self_intersecting_pairs, used for morphs and for range-of-motion poses).
- anchor: `    # skip pairs sharing a welded vertex` / `    share = (A[:, :, None] == B[:, None, :]).any(axis=(1, 2))` / `    return P[~share]`
- problem: The brief requires no self-intersections, and lips, eyelids and joints must not interpenetrate. A triangle can pass through another triangle of the same vertex fan; this is the typical result of fitting or skinning collapse at nostrils, lip corners and eyelid margins. Such a pair shares one vertex and is never tested. `fold_overs` catches only triangles with two or more flipped edge neighbours, and only in range-of-motion poses.
- evidence: Both broad phases drop any pair with a common welded vertex before the narrow phase. The blendshape docstring documents the exclusion. No other test covers these pairs.
- fix:
  - For pairs sharing exactly one welded vertex: run the existing segment-triangle test on the edge of A opposite the shared vertex against B, and on the edge of B opposite the shared vertex against A. Exclude contact at the shared vertex itself. For two non-coplanar triangles that share a vertex, any intersection beyond that vertex must leave one triangle through its opposite edge, so this test is exact.
  - For pairs sharing an edge: flag them when they are coplanar and their opposite vertices lie on the same side of the shared edge (a zero-dihedral fold).
  - Add both cases to `_broad_phase` and `self_intersecting_pairs` as a second narrow-phase batch.
- impact: Hidden folds are detected. Intersection counts can only rise (the check gets stricter).
- verify: Add a unit test to `tests/unit/test_mesh_checks.py` and `test_blendshape_checks.py` with a 6-triangle fan in which one vertex is pushed through the opposite triangle; it must be reported. Then rerun on a real asset and inspect the new pairs.
- risk: Previously passing assets may now FAIL. Set the tolerance so that triangles touching only at the shared vertex are not flagged.

### EVAL-10. sweep_oracle and the diag_* scripts tune and calibrate on Tier B test subjects 2001 and 2002, which the brief says must never be used for tuning
- category: quality-limit
- severity: P2
- confidence: medium. The scripts certainly score against gt_2001 and gt_2002. I did not check which chosen values went into the defaults of `mv_fit` or `sweep_fit`.
- location: `eval/sweep_oracle.py:5-15`; `eval/diag_sweep.py:55-56`, `diag_sweep2.py:6`, `diag_cover.py:7`, `diag_match.py:26`, `diag_signal.py:3`.
- anchor: `s = 2001` / `for spec, cont, lm, out, lap in itertools.product((50, 500, 5000), (0.3, 1.0), (0.0, 0.1), (0.05,), (0.0, 2e3)):` / `b = B.tier_b(pr["verts"], pr["faces"], gt["verts"], gt["faces"], cams=cams)`
- problem: The brief says the at least 5 ground-truth meshes are "never used for tuning". sweep_oracle grid-searches fitting weights directly on Tier B against gt_2001. The diag scripts calibrate sweep thresholds (peak NCC and sharpness) against gt_2001 and gt_2002. All of these are reported rows in run_all (`range(2001, 2006)`), so their Tier B numbers are not held out and can be optimistic.
- evidence: The code lines above; `run_all.py:22` uses the same subjects.
- fix: Generate a separate tuning set with new seeds (`python eval/synthetic/make_synth.py 3001 3002 3003`) and point every sweep and diag default (`s=2001`, `(2001, 2002)`) at 3001+. Note in EXPERIMENTS.md any parameters picked on 2001 or 2002. Alternatively, delete the scripts (see EVAL-14).
- impact: Tier B on 2001 and 2002 becomes a genuine held-out number. It may get worse if the current defaults were tuned there.
- verify: Grep `eval/` for `2001`, `2002` and `gt_200` outside `run_all.py`, `score_gt.py` and `run_cam_solve.py`; nothing should remain.
- risk: Adds a few GB of synthetic renders.

### EVAL-11. Deliverables: metrics.json is not the Tier A/C result, the heatmaps use a different rasteriser, and export failures are swallowed
- category: quality-limit
- severity: P2
- confidence: high
- location: `eval/make_deliverables.py:21-40` (error_heatmaps), `:43-52` (main).
- anchor: `s = _sil(V, F, np.array(c["K"]), np.array(c["R"]), np.array(c["t"]), h, w)` ; `except Exception as e: print("export check failed:", e)` ; `m = run / "05_eval/metrics.json"`
- problem:
  - `06_deliver/metrics.json` is a copy of the pipeline's own `src/moppet/eval/score.py` output (`score.py:330`), not the independent Tier A/C numbers that the brief's per-subject "metrics JSON" refers to.
  - The heatmap IoU printed on each image comes from `body_cam._sil`, which has no supersampling, a `z > 0.05` cut and a different fill threshold. So the IoU on the image differs from the Tier A IoU in `run_all`.
  - The GLB loading is duplicated from `tier_a.load_glb_zup`.
  - If `check_exports` raises, `deliver` prints a line, writes no `export_check.json`, still prints "deliverables written", and leaves no FBX or USD.
- evidence: Lines 24, 33, 47-51; `body_cam.py:25-29` and `metrics.py:14-22` differ.
- fix: In `main`, write `out/"metrics.json"` as `{"pipeline": <05_eval/metrics.json>, "tier_a": tier_a.tier_a(run), "export_check": r}`. In `error_heatmaps`, use `tier_a.load_glb_zup` and `metrics.silhouette`, and `metrics.iou` on the 2048-normalised masks, the same way as `tier_a.py:33-38`. Re-raise the export-check exception, or write `{"passed": false, "error": ...}` and exit non-zero from `moppet deliver`.
- impact: The deliverable numbers match the table; a failed export becomes visible.
- verify: The heatmap IoU on each image equals `tier_a(run)[view]["iou"]` to 1e-6.
- risk: `deliver` now exits non-zero when the export fails.

### EVAL-12. The Tier A silhouette rasteriser loops over every triangle in Python, and the fixed ground-truth silhouettes are re-rendered on every run
- category: waste-time
- severity: P3
- confidence: medium. Not timed; triangle counts are estimated.
- location: `eval/metrics.py:14-22` (silhouette); `eval/run_all.py:30-44`.
- anchor: `for p in np.round(tri[ok] * 16).astype(np.int32):   # shift=4 sub-pixel` / `    cv2.fillConvexPoly(img, p, 255, lineType=cv2.LINE_8, shift=4)`
- problem: Each silhouette is one Python-level `fillConvexPoly` call per triangle on a 2× canvas: about 140K calls for the head and body, and more with hair cards. In the synthetic loop, run_all renders the ground-truth silhouette `hd` for every view of every subject on every run, even though ground truth never changes, and renders the 45° ground-truth view a second time for Tier C (line 44). It also decodes each 2048² RGBA reference (`im`, `ref`, line 31) and then never uses it. Re-indexing the NpzFile `pr` and `gt` inside the per-view loop re-reads the arrays from disk each time.
- evidence: Line 31 `ref` is unused; line 44 recomputes `hd` for the same camera; lines 32-33 and 36 index `pr[...]` and `gt[...]` inside the loop.
- fix: Cache the ground-truth silhouettes as `eval/synthetic_gt/gt_<s>/sil_<view>.png` (create them if missing, keyed by `cameras_gt.json` and `gt_head.npz` mtime), or at least reuse the dict within one run for Tier C. Delete the unused `im`/`ref` read. Load `pr` and `gt` into plain dicts once (`dict(np.load(...))`). Optionally, skip triangles whose 2D bounding box lies entirely outside the image before the loop.
- impact: About half of the synthetic-loop rasterisation (the ground-truth renders) disappears, along with 5×N PNG decodes. Numbers are unchanged.
- verify: `out/run_all.json` must be identical; time the synthetic loop.
- risk: A stale cache if the ground truth is regenerated. Key the cache by mtime.

### EVAL-13. Tier A landmark error is measured on the 02_face npz, not on the GLB it scores, and the three GLB loaders ignore node transforms
- category: quality-limit
- severity: P3
- confidence: low-medium. I did not check whether any stage after 02_face (hygiene `--in-place`, full_sil_fit) moves head vertices, or whether the exported GLB has non-identity node transforms or instanced meshes.
- location: `eval/tier_a.py:6-14` (load_glb_zup), `:22-28`; `eval/make_deliverables.py:25-28`; `src/moppet/fit3d/body_cam.py:94-97`. Compare `eval/mesh_checks.py:58-61`, which applies `scene.graph[node]`.
- anchor: `for n, g in sc.geometry.items():` / `dz = np.load(dz_p); V_head = dz["verts"]; Fh = dz["faces"]`
- problem: The silhouette comes from the shipped GLB, but the landmarks come from `02_face/face_fitted.npz`. If the two disagree, the landmark column describes a different mesh than the IoU column. `load_glb_zup` reads `scene.geometry` in mesh-local coordinates, without node transforms, and an instanced geometry is drawn once. `mesh_checks._load_parts` does apply transforms, so the two scorers can see different geometry. `load_glb_zup` returns the `head` slice, but every caller discards it (`_h` in run_all.py:64).
- evidence: The code lines above; `full_sil_fit.py:5` says the head is "untouched", but only above z ≥ 1.48 m.
- fix: Put one loader in `metrics.py` that iterates `scene.graph.nodes_geometry` with transforms (as mesh_checks does) and use it in tier_a, make_deliverables and run_all. In `tier_a`, assert that the npz landmark points lie within 0.1 mm of the GLB head surface (`metrics.point_triangle_dist(P3, V[head], ...)`). Fail the row loudly if they don't.
- impact: The Tier A columns and the mesh checks describe the same geometry. If a mismatch exists, numbers change in either direction.
- verify: Add the assertion and run run_all on the current outputs; any assertion failure shows the drift.
- risk: Low.

### EVAL-14. Unreferenced one-off scripts, dead helpers, and Git-Bash-only shell scripts that duplicate one another
- category: dead-code
- severity: P3
- confidence: high. I searched `src`, `eval`, `tests`, `blender`, `web` and the root `*.md` for each name.
- location: `eval/`
- anchor: `cand = [pathlib.Path(p) for p in (f"C:/Users/user/AppData/Local/Comfy-Desktop/ComfyUI-Installs/Battlestation/output/{info.get('subfolder','')}/{info['filename']}",)]` (moge_single.py:30)
- problem:
  - **No references anywhere** (grep over src, eval, tests, blender, web and the root md files): `run_approach_b.py`, `run_approach_d.py`, `run_approach_e.py`, `run_approach_h.py`, `sweep_oracle.py`, `diag_match.py`, `diag_sweep2.py`, `moge_single.py` (hard-coded user path, needs the ComfyUI server), `hull_ceiling.py` and `solve_arkit_pose.py` (output `arkit_expressions.json` is not read by anything). `run_approach_b` is imported only by `sweep_oracle`.
  - **Mentioned only in report.md or EXPERIMENTS.md prose**: `diag_sweep.py`, `diag_signal.py`, `diag_cover.py`, `heatmap.py`, `body_pose.py` (`body_pose.json` is not consumed by src, despite the "soft targets for body_cam / body_fit" comment).
  - **Dead helpers and lines**:
    - `cam_error._umeyama` (no caller).
    - `tier_b.rigid_register` and tier_b lines 21 and 94.
    - run_approach_b lines 18-21: the oracle branch imports and loads ground truth, then sets `sc = 1.0`.
    - heatmap.py line 26 `order`, unused, and the duplicate `cKDTree` import.
    - diag_sweep line 40 `if False`.
    - run_all.py: line 21 `lm_map = None` is unused, and line 63 re-imports tier_a.
    - `solve_arkit_pose.ARKIT_52` duplicates `blendshape_checks.ARKIT_52`, which is already imported there.
    - `make_synth.make(scale=...)` is unused.
    - blendshape_checks lines 590-591 (`wts`, `centroid_x_m`) are written but never read.
  - **Superseded script**: `synthetic/add_vis.py` reruns the whole Blender generator, renders included, just to extract visibility, but `blender_synth.py:76` already stores `vis` and `cam_names` in `gt_head.npz`. Meanwhile run_all, score_gt and heatmap read only `gt_vis.npz`.
  - **Shell scripts**: all five require Git Bash plus the Windows venv layout (`.venv/Scripts/python.exe`). `run_synth_cli.sh:11` patches `recipe.json` with a bare `python`, and nothing stops the script when that step fails (no `set -e`). If `python` is the Windows Store stub, the patch fails and the "known" build silently runs the image-only path under the "known" tag. Its usage line advertises a `solved` mode that no branch handles; it behaves like `none`. `run_variant_a.sh` is identical to `run_synth_cli.sh ... none`, and `run_approach_a.sh` is the same loop over all views.
- evidence: The searches described in the problem field. Root md hits: `report.md` (diag_signal, heatmap.py, blender_synth, diag_sweep, diag_cover, body_pose.py) and `EXPERIMENTS.md` (body_pose.py).
- fix:
  - Move the unreferenced experiment and diag scripts to an `eval/experiments/` folder, or delete them. Keep `heatmap.py` and `body_pose.py` only if report.md still needs them.
  - Delete the dead helpers and lines listed above.
  - In run_all and tier_b, read `gt["vis"]` and `gt["cam_names"]` from `gt_head.npz` when `gt_vis.npz` is absent, then delete `add_vis.py`.
  - Replace the five `.sh` files with one `eval/run_synth.py --views a,b --known-cameras --tag T --subjects ...` that calls `moppet.cli` through `sys.executable` and fails on any step error. Update report.md and EXPERIMENTS.md references.
- impact: Less code to maintain; removes a silent wrong-experiment path. No metric changes.
- verify: `pytest tests/unit` passes; `python eval/run_all.py` output is unchanged; grep for the deleted names returns nothing outside `experiments/`.
- risk: Someone re-running an old experiment from report.md needs the new path.

## Checked and found sound
- `check_thresholds`: "THRESHOLDS DO NOT MATCH BRIEF" also contains "MATCH", but run_all additionally requires `returncode == 0`, so a mismatch cannot pass.
- `metrics.iou` returns 1.0 on an empty union, but `chamfer_px` returns inf whenever either contour is empty, so an empty view always fails Tier A.
- Rows marked NOT RUN, `lm_px is None`, a missing Tier C, `--skip-rom` (verdict adds "ROM not run") and missing landmark maps all count as FAIL in run_all.
- Tier B: trimmed rigid ICP with no scale before the distance, then symmetric exact point-to-triangle distance. The k=32 nearest-centroid candidate set can only over-estimate distance, never under-estimate it.
- Tier A normalisation: the 2048 long-edge scale `s` is applied consistently to both masks and to landmark pixels; IoU is scale-invariant.
- `cam_error._align_rig`: the rig rotation is the SO(3) projection of Σ R_gt^T R_est, applied correctly to rotations and to camera centres.
- `blender_synth.py` shifts the shape-key blocks along with the vertices, so the renders and `gt_head.npz` agree; the ground truth is the evaluated mesh.
- In tier_a, landmark error is skipped only for `method == "silhouette_orbit"` cameras. Cameras refined by landmarks (`silhouette_orbit+landmarks`) are still scored.

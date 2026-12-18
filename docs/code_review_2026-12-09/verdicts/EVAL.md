# Verdicts: EVAL

> **Validator verdicts (2026-12-09)** on `../findings/EVAL.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

EVAL-1 — CONFIRMED — severity P2 (reviewer said P1)
evidence: eval/export_checks.py:1072 `fbx, usd = out_dir / "export_check.fbx", out_dir / "export_check.usdc"`. Nothing in the file deletes them. The only reader is tests/unit/test_export_checks.py:94.
correction: The one-off delete must skip `06_deliver/export/`, because make_deliverables.py:47 writes the shipped FBX and USD there. So the "4.1 GB reclaimed" figure counts deliverable copies too. run_all always writes to the same `out/export_check`, so it does not pile up files; the per-run copies come from hygiene (`04_hair/_hygiene_tmp/export_check`). The same folder also keeps full duplicate copies of the GLB, .blend and npz (see Additional 1). Disk waste alone is P2.

EVAL-2 — CONFIRMED — severity P2 (reviewer said P1)
evidence: eval/blendshape_checks.py:812 `d = np.load(info["npz"])` and :832 `Vp = d["poses"][i].astype(np.float64)[rep]`. blender/rom_pose_eval.py:155 writes with `np.savez_compressed`.
correction: rom_pose_table gives 84 poses (7+5+2×33+6). `_eval_verts` returns float64. The `semantic_checks` re-read is a single access (:663), not one per morph, so it costs almost nothing. The fix is correct. The inflate total (~17 GB at 100K vertices) is an estimate and was not timed, so P2.

EVAL-3 — PARTLY — severity P1 (reviewer said P1)
evidence: tier_a.py:30 `for name, c in cams.items():`. body_cam.py:105-108 `if kind not in YAW_PRIOR or kind == "eye_closeup": continue` … `if low_n.startswith(("04-", "05-", "06-")): continue`
correction: Two more omissions: a missing head_silhouette.png (:111), and tier_a's fallback to 02_face/cameras.json when cameras_all.json is absent, which drops every body view. The verify step is wrong: `triage_subject` reads `02_face/cameras.json` (tier_a.py:131), not cameras_all, so its `not_in_cameras` count includes views that cameras_all does score and will not equal the unscored count. The fix's input list should come from audit.json, compared against the same cameras file tier_a uses.

EVAL-4 — PARTLY — severity P1 (reviewer said P1)
evidence: run_all.py:8 `default=str(root/"runs/vela_marr/04_hair/character_final.glb")`; :113 `EC.check_exports(a.asset, str(root/"out/export_check"))`; :118 vela_marr npz fallback.
correction: GOAL.md:6 says only "mesh-validity, blendshape and export-load checks passing". It does not say "per subject", although the brief's rules apply to every output mesh. "Repeats work hygiene already did for the same GLB" holds only when `--asset` is a pipeline run's GLB. vela_marr goes through hygiene only by a manual `run_hygiene --in-place`. Hygiene also persists `_blender_*.json` and `05_eval/hygiene.log`, not only bs_report.json. The fix is sound.

EVAL-5 — CONFIRMED — severity P3 (reviewer said P2)
evidence: blendshape_checks.py:497 `vn = vertex_normals(V, F)` inside region_penetration. It is called at :555 for 3 regions × 2 weights per morph (weights default `(1.0, 0.5)`), plus :578 for the base.
correction: The counts are right for 67 morphs: 405 calls before, 135 after. The result is bit-identical because vn depends only on V and F. Nothing was timed, and the self-intersection test is regional, so the time saved is unknown: P3.

EVAL-6 — PARTLY — severity P2 (reviewer said P2)
evidence: blendshape_checks.py:837 `pairs = self_intersecting_pairs(Vp, Fg)`: the whole body, for each of 84 poses.
correction: "More than 40 of 84 move a small fraction" is overstated. Fingers (4), wrists (8), ankles (8) and the pure jaw poses (4) make 24. Clavicle poses move the whole arm. The fix as written is wrong. Step 2 finds neighbours using rest centroids, so it misses unmoved triangles that a moved part only comes near in the pose: fist fingertips against the palm, the forearm against the biceps at elbow_flex_145. Those are exactly the ROM failures, so "new" would be undercounted. Build the tree on posed centroids instead, or filter the broad-phase pairs by moved status.

EVAL-7 — CONFIRMED — severity P3 (reviewer said P2)
evidence: tier_b.py:93 `vis = visible_mask_points(gt_verts, gt_faces, S_face, cams)`; :15 `n=10_000_000, W=2048, H=2048`; run_all.py:45 reads only mean_mm, p95_mm and mean_obs_mm.
correction: none. Note that run_all.py:27 must keep `cams=`, because the observable variant (:99) needs both `cams` and `gt_vis`. The fix keeps it. `tier_b_sim` passes `**kw` through, so `with_visible` reaches tier_b from score_gt's SIM path too. "10 per run_all" assumes the N1_sv_* outputs exist.

EVAL-8 — PARTLY — severity P3 (reviewer said P2)
evidence: export_checks.py:880 `return {"ok": None, "skipped": True,` and :1143 `if v.get("ok") is False`.
correction: The skipped-means-PASS part is right. The texture part is overstated: the gltf_spec validator decodes png, jpeg and webp with PIL (:411-419), so a corrupt embedded PNG or JPEG fails export-load. Only ktx2 is not decoded. On this tree the vendored three exists (Workbench/vendor/three-0.187.0), so a skip happens only when `node` is missing from PATH. The fix is fine; test :91 already allows None.

EVAL-9 — PARTLY — severity P3 (reviewer said P2)
evidence: mesh_checks.py:208-209 `share = (A[:, :, None] == B[:, None, :]).any(axis=(1, 2))` / `return P[~share]`; blendshape_checks.py:371-372 is the same.
correction: "No other test covers these pairs" is false for morphs. `flipped_vs_neutral` (inverted_tris_new, :549) flags any lip or lid region triangle whose normal turns over under a morph, which a fan fold-through produces. The real gaps are the static rest mesh, which has no fold test, and morph folds outside the three regions. The shared-vertex argument in the fix is geometrically sound.

EVAL-10 — CONFIRMED — severity P1 (reviewer said P2)
evidence: EXPERIMENTS.md:10 "ridge sweep on 2001: 1e-3 2.32, 1e-2 1.78, 0.1 1.74, 0.4 1.95, 1.5 2.23". The minimum is 0.1, and that value ships in refine_face.py:1332 `basis="rbf", lam_ridge=0.1,`.
correction: The evidence is stronger than reported: a pipeline default was chosen on a test subject's Tier B. Rows 3-6 also pick approaches from Tier B on all five subjects. It also breaks make_synth.py:1 "seeds >= 1000 are never used for tuning". Choices must be re-made on the new seeds before 2001-2005 count as held out; until then, report them as not held out.

EVAL-11 — PARTLY — severity P3 (reviewer said P2)
evidence: make_deliverables.py:47-48 `try: r = EC.check_exports(...); json.dump(r, ...)` / `except Exception as e: print("export check failed:", e)`
correction: The common failure is not an exception but `passed: False`. That is written to JSON, and `deliver` still prints "deliverables written" and exits 0. An exception can happen (TimeoutExpired from _run_blender), but FBX and USD may already exist by then, so "leaves no FBX or USD" is not certain. The brief (line 108) asks only for a "metrics JSON", not specifically Tier A/C. The rasteriser differences are as stated.

EVAL-12 — CONFIRMED — severity P3 (reviewer said P3)
evidence: run_all.py:31 `im = cv2.imread(...); ref = im[..., 3] > 127` (ref is never used). :33 and :44 render the same GT camera twice. :32/:36 index `pr[...]` and `gt[...]` (NpzFile) inside the loop.
correction: The triangle counts are estimates.

EVAL-13 — PARTLY — severity P3 (reviewer said P3)
evidence: tier_a.py:10 `for n, g in sc.geometry.items():`; :25 `dz = np.load(dz_p); V_head = dz["verts"]`
correction: The final GLBs measured on disk have identity node transforms, so the loader difference has no effect today. Hygiene `--in-place` writes the npz and the GLB from the same cleaned npz. full_sil_fit is a standalone script that writes to a separate run, not a pipeline stage. Landmark drift is NEEDS-RUN: apply the proposed 0.1 mm assertion to the current outputs.

EVAL-14 — PARTLY — severity P3 (reviewer said P3)
evidence: eval/run_batch_b.sh:3 `.venv/Scripts/python.exe eval/run_approach_b.py $tag 2001 ...`; report.md:96 "(0.05-0.15 mm median with GT as template, eval/diag_sweep2.py)"
correction: run_approach_b is not unreferenced: run_batch_b.sh calls it. diag_sweep2 is cited in report.md. Deleting add_vis.py is safe only if every existing gt_head.npz already contains `vis` (blender_synth.py:76 writes it now; older sets were patched with add_vis). The shell-script claims (bare `python`, no `set -e`, unhandled `solved` mode, duplicated loops) are correct.

Additional
(a) Tier A scores exactly the keys of 05_eval/cameras_all.json, or of 02_face/cameras.json if that is absent. That set is:
- the landmark-solved neutral head views; refine_face.py:1027-1029 excludes body, expression, eye_closeup and unknown kinds, 02-/04-/05-/06- names and copies;
- plus silhouette-orbit cameras for audit views whose kind is in YAW_PRIOR, whose name is not a copy and not 04-/05-/06-, whose mask exists and has at least 500 px, and whose solve did not raise.
Left out silently:
- every expression (04-) and viseme (05-) image;
- hands, eyes and teeth (06-);
- eye_closeup and unknown kinds;
- copies;
- missing or tiny masks;
- failed solves;
- subj_1002 (N/A by owner decision).
Silhouette-orbit views also get no landmark error. Brief, moppet_brief.md:51: "Tier A, reprojection, every input image of every subject:". GOAL.md:4-5: "prints a summary table for every subject in the reference folder … with Tier A, B, C thresholds".
(b) The checks run on runs/vela_marr/04_hair/character_final.glb. The npz is that folder's face_fitted_clean.npz if present, else runs/vela_marr/02_face/face_fitted.npz; the .blend is character_final.blend; the landmark map is runs/vela_marr/01_base/landmark_map.json, else the canonical map. Yes: a reference row prints ok without its own GLB being checked, and OVERALL reflects only the vela_marr checks.
(c) Confirmed: `ok: None` is excluded by `is False`, so `passed` stays True and run_all prints PASS. The vendored three is looked for in <model-workflow>/Workbench/node_modules/three, then Workbench/vendor/three* (newest first), then moppet/web/node_modules/three. Each needs build/three.module.js and examples/jsm/loaders/GLTFLoader.js. Workbench/vendor/three-0.187.0 is present.
(d) Confirmed for both routines. Other coverage: morph `inverted_tris_new` (lip and lid regions only) and ROM `fold_overs` (at least 2 edge neighbours flipped). mesh_checks has only zero-area and duplicate-face tests. Rest-mesh one-ring folds are not covered.
(e) Confirmed: `d` is an NpzFile and `d["poses"][i]` is inside the loop. `self_intersecting_pairs(Vp, Fg)` runs on the whole welded body per pose, plus once at rest. There are 84 poses.
(f) After promotion, run_hygiene.py runs these checks:
- `check_mesh(final_glb)`: in-process, no timeout;
- `check_exports(final_glb, _hygiene_tmp/export_check)`: Node 180 s, then 3 Blender launches at 900 s each;
- `check_blendshapes(final_npz, final_glb, blend, run_rom=True)`: morph checks in-process, ROM Blender 900 s.
The mesh_hygiene Blender call and the pipeline's call to run_hygiene have no timeout. run_all reruns all three checks, but on `--asset`, so they hit the same file only when `--asset` is the run's GLB; it then resolves the same 02_face npz and .blend. make_deliverables reruns `check_exports` on the same GLB, plus a turntable render (1800 s timeout).

Further defects:
1. eval/run_hygiene.py:597 `shutil.copy2(src, dst)`: after promotion, `04_hair/_hygiene_tmp` keeps full duplicates of the GLB, the .blend and the clean npz. The save at blender/mesh_hygiene.py:1800 also leaves a .blend1. Fix: move the files instead of copying, or delete the tmp folder once the checks pass.
2. src/moppet/pipeline.py:147 `r = subprocess.run([...], capture_output=True, text=True)`: no timeout, and hygiene's failing exit code (2 when a check fails) is only printed, so the eval stage reports success anyway. Fix: add a timeout and record or raise on a non-zero exit.
3. src/moppet/pipeline.py:145 `if hyg.exists() and (self.hair_dir / "character_final.blend").exists():`: hygiene reruns `--in-place` on every eval-stage call, including on already-cleaned output, at 13–24 minutes each time. Fix: store the input sha256 in a marker file and skip when it is unchanged.

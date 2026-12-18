# Findings: BLENDER

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `BLENDER` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/BLENDER.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
`build_base_hd.py` runs in Blender without `--factory-startup`, because it needs the MPFB2 add-on. It builds the subdivided MPFB2 body with 67 morphs, eyes, lashes and brows, then writes `base_hd.blend` (images packed), `base_hd.glb`, `base_hd_head.npz`, the 512 px masks and the manifest. `pose_arms.py` then runs in a second Blender launch. It reopens that blend, bakes the arms-down and feet-together rest pose, and rewrites the blend, the GLB and the npz in place. `build_vitruvian_cc0.py` is the alternative, non-default adapter. `render_neutral_head.py` and `render_target_glb_front.py` render a front view for MediaPipe; `render_turntable.py` makes the deliverable turntables. `rom_pose_eval.py` dumps 84 ROM poses for `blendshape_checks`.
At the eval stage, `pipeline.py:144-148` runs `eval/run_hygiene.py --in-place` every time:
1. In Python: rest-mesh untangling, then morph-delta projection, written to `04_hair/_hygiene_tmp/face_fitted_clean.npz`.
2. In Blender, `mesh_hygiene.py`: a second body untangle, UV fixes, secondary-part cleanup, skin-weight smoothing and top-4 limit, GLB export, then PSD corrective keys built into the .blend only.
3. Promotion: the outputs are copied over `02_face/face_fitted.npz` and `04_hair/character_final.{blend,glb}`, keeping a one-time `.bak`.
4. Verification: mesh, export and blendshape checks with ROM.

## Findings

### BLENDER-1. Hygiene re-exports character_final.glb from the .blend, so the shipped GLB loses every `extras.moppet` material descriptor and embedded aux texture
- category: bug
- severity: P0
- confidence: high. I did not open a promoted GLB to look at it.
- location: `blender/mesh_hygiene.py:1784-1794` (main, `export_scene.gltf`); `eval/run_hygiene.py:586-597` (promotion)
- anchor: `bpy.ops.export_scene.gltf(filepath=cfg["glb_out"], export_format="GLB", use_selection=True, export_apply=False, ...)`
- problem: The hair stage writes `character_final.glb` and then edits the GLB file itself (`src/moppet/stages/hair_fit.py:360-361`, `patch_glb_moppet_materials(out_glb, out_glb, mat_extras, aux_images=aux_images)`). That edit adds the skin, eye, lash, brow and hair-card shader descriptors, plus the embedded `sss_thickness`, `micro_normal` and `flow_id_rt` images. None of this is in the .blend. Hygiene exports a fresh GLB from the .blend with `export_extras` left at its default (False) and never re-applies the patch. The promoted file replaces the patched one, so the Workbench and Three.js moppet shaders get plain materials on every built character.
- evidence: Grep for `patch_glb_moppet_materials` finds it only in the two base adapters, `bake_skin_pbr.py`, `hair_fit.py` and `refine_face.py`, never in `eval/` or `mesh_hygiene.py`. Grep for `export_extras` finds nothing.
- fix: After Blender returns in `run_hygiene.main`, before promotion, copy the materials' `extras` and aux images from the old `04_hair/character_final.glb` into `glb_out`. Simplest way: read the material extras of the old GLB with `moppet.core.mesh_io.read_glb`, then call `patch_glb_moppet_materials(glb_out, glb_out, extras_by_material_name, aux_images=...)`. Better: move the `mat_extras`/`aux_images` construction in `hair_fit.py` into a helper that both the hair stage and hygiene call.
- impact: Restores SSS, micro-normal, sheen and Kajiya-Kay hair shading in every final asset.
- verify: Add a test that runs the promotion step on a GLB with `extras.moppet` and checks that every material keeps `extras.moppet` and `aux_texture_indices`. Also diff `glb_stats` material counts and image counts before and after hygiene.
- risk: The aux images are embedded twice if the patch is applied to a GLB that already has them. Patch the fresh export only.

### BLENDER-2. Hygiene deletes the eyelash, eyebrow and tearline shape keys, so in the shipped GLB the lashes stay put when the lids blink
- category: bug
- severity: P1
- confidence: high. I did not render a blink.
- location: `blender/mesh_hygiene.py:333-339` (`_clean_small_part`), called at `:1740-1745` for `eyebrow`, `eyelash`, `tearline` and `hair_cap`
- anchor: `if me.shape_keys is not None:\n        obj.shape_key_clear()`
- problem: `build_lashes_brows.py:211-226` (`_bind_shape_keys_by_nearest`) gives the lash and brow cards copies of the body morphs (eyeBlink, brow*, and so on) so they move with the lids and brows. `_clean_small_part` clears all shape keys whether or not the topology changes; the comment says "if topology will change", but the code does not check. In the exported GLB, eyeBlink closes the lid on the body while the lashes stay open and poke through it, and brow morphs leave the brow cards behind.
- evidence: There is no condition around `shape_key_clear`. `blendshape_checks.glb_morph_motion` (lines 885-899) takes the maximum over all meshes, so the body's own eyeBlink hides the loss and no check catches it.
- fix: Keep the shape keys. Only do the cleanup when `_clean_manifold_bmesh` or overlap deletion actually changes the vertex count, and then rebind afterwards. Either import `_bind_shape_keys_by_nearest` from `build_lashes_brows` and call it against `body` after the cleanup, or do the cleanup in bmesh with shape layers kept (bmesh keeps shape-key layers when faces are deleted). Pass `body` into `_clean_small_part`.
- impact: Lashes and brows follow all 67 facial morphs again.
- verify: Add an assertion in `run_hygiene` verification that `glb_morph_motion` on the eyelash and eyebrow meshes is above 0 for `eyeBlinkLeft` and `browInnerUp`. Then render eyeBlink=1 in the Workbench viewer.
- risk: Moved cards can bring back small lash-lid intersections. Check the eyelash `mesh_checks` SI count afterwards.

### BLENDER-3. Hygiene runs on every eval and is not idempotent: each run shrinks the teeth by another 10%, smooths skin weights 3 more times and rebuilds all PSD keys
- category: bug
- severity: P1
- confidence: high
- location: `blender/mesh_hygiene.py:403-409` (`_clean_teeth`), `:1762` (`_clean_skin_weights(... smooth_iters=3 if obj is body ...)`), `:1797-1798` (PSD); `src/moppet/pipeline.py:144-147`
- anchor: `if 10 <= len(vs) <= 400:\n            cen = sum((v.co for v in vs), Vector()) / len(vs)\n            for v in vs:\n                v.co = cen + (v.co - cen) * 0.90`
- problem: With `--in-place`, `blend_in` is `04_hair/character_final.blend`, which is the previous hygiene output. Every `build --from eval` or `--to eval` run that does not rebuild the hair stage feeds the cleaned asset back in. On each pass:
  - every tooth component is scaled by 0.90 around its centroid, unconditionally (0.9^n);
  - the body skin weights get 3 more Laplacian smoothing passes, so joints get softer each run;
  - all PSD keys are deleted and solved again from scratch, which is the most expensive part of hygiene.
  `has_sk` (line 397) is computed and never used.
- evidence: The pipeline calls the script with `--in-place` and no guard. `_clean_teeth` has no "already done" check. The PSD keys are removed and rebuilt at `:851-857`.
- fix: Store a stamp `bpy.data.scenes[0]["moppet_hygiene"] = {"version": N, "input_sha": ...}` in the saved .blend. In `mesh_hygiene.main`, skip the teeth shrink and the weight smoothing when the stamp is present. In `run_hygiene.main`, skip the whole run when the stamp and the SHA-256 of `face_fitted.npz` and `character_final.blend` match a `hygiene_done.json` in `04_hair`. The pipeline should then call hygiene only when the hair stage is newer than the stamp. Separately, make the teeth shrink conditional on `_non_adjacent_overlaps` finding contacts, and shrink only the components involved.
- impact: Running eval again costs nothing in hygiene, and the teeth and joint weights stop degrading. This changes teeth geometry and weights compared with the current repeated runs; compare `mesh_checks` SI on the teeth and the ROM fold count.
- verify: Run eval twice and assert the teeth bounding box and the body weight arrays are identical between runs. Time the second run.
- risk: The stamp must be invalidated when the hair stage rewrites `character_final.blend`. Compare mtimes or hashes.

### BLENDER-4. In-place promotion happens before verification, the pipeline ignores the exit code, and `.bak` files and `_hygiene_tmp` are never restored or deleted
- category: bug
- severity: P1
- confidence: high
- location: `eval/run_hygiene.py:506-507`, `:586-599`, `:637-638`; `src/moppet/pipeline.py:147-148`
- anchor: `if dst.exists() and not bak.exists():\n                shutil.copy2(dst, bak)\n            shutil.copy2(src, dst)`
- problem:
  - Failed checks still ship. The cleaned npz, blend and GLB overwrite the stage outputs first, and the checks run afterwards. A failing result (`sys.exit(2)`) leaves the failing asset in place, and `pipeline.py` only logs `r.returncode`, so eval and deliver carry on with it.
  - A partial copy leaves mismatched files. A `copy2` that fails partway (for example a locked GLB on Windows) leaves the npz updated but the blend or GLB not.
  - `.bak` is written only the first time (`not bak.exists()`). After the face or hair stage is rebuilt, the `.bak` still holds the very first pre-hygiene files, so restoring it would roll back the newer stages.
  - Nothing reads or deletes `.bak`. That accounts for the measured 112 files and 2.2 GB.
  - `_hygiene_tmp` keeps a second copy of the npz, blend and GLB, plus `export_check/` (FBX, USDC and textures) and `bs_report.json`, for every run.
  - Overwriting `02_face/face_fitted.npz` changes an earlier stage's output, so a later `--from skin` run consumes the hygiene-edited fit instead of the real one.
- evidence: Grep for `\.bak|_hygiene_tmp` in src, eval, blender and tests finds only the writer lines.
- fix:
  - Run the checks on the `_hygiene_tmp` outputs, and promote only if the gate passes (or the asset is no worse than before).
  - Promote with `os.replace` from temporary files in the same directory, so each file is replaced atomically.
  - Write the cleaned npz to `04_hair/face_hygiene.npz` instead of overwriting `02_face/face_fitted.npz`, and point the eval and blendshape consumers at it.
  - Drop the `.bak` copies, or make them per-run and delete them after the checks pass.
  - Delete `_hygiene_tmp` after promotion, but keep `bs_report.json` by moving it to `05_eval/hygiene_report.json`.
  - In `pipeline.py`, record `hygiene_exit` and the report in the eval metrics instead of ignoring them.
- impact: No silent shipping of assets that fail the checks. Saves about 2.2 GB of `.bak` now, plus about one full blend+GLB+npz copy per run.
- verify: Add a test that runs promotion with a forced check failure and asserts the stage files are unchanged. List the run directory after eval and expect no `*.bak` and no `_hygiene_tmp`.
- risk: Downstream code that reads `02_face/face_fitted.npz` and expects the cleaned version must switch to the new path (grep `face_fitted.npz`).

### BLENDER-5. The ROM "clean" result is measured on the .blend with dual-quaternion skinning and driven PSD keys; the shipped GLB has neither
- category: bug (the metric cannot be trusted)
- severity: P1
- confidence: high
- location: `blender/mesh_hygiene.py:1763-1765` (`m.use_deform_preserve_volume = True`), `:1784-1798` (GLB exported before `_build_rom_psd_correctives`); `eval/run_hygiene.py:620-626` (`blend_path=final_blend`); `eval/blendshape_checks.py:937-946` (prefers the .blend)
- anchor: `# 5. Build driven Pose-Space Deformation (PSD) corrective shape keys on authoring .blend for 84/84 clean ROM!`
- problem: glTF supports only linear-blend skinning and has no drivers. The GLB is exported before the PSD keys exist, and it cannot carry dual-quaternion (DQS) volume preservation anyway. `rom_pose_eval.py` opens the .blend, which has DQS plus about 70 driven `psd_*` keys, so "84/84 ROM clean" describes the authoring file, not the asset that Three.js loads. The PSD rotation inverse (`_compute_skin_rot_inv`) is also built for DQS.
- evidence: `check_blendshapes` takes the first existing path in `[blend_path, blend_def, glb]`.
- fix: In `run_hygiene` and `run_all`, run `run_rom_blender` on `final_glb` as the gating ROM result. `rom_pose_eval._load` already imports GLBs, and the importer creates a linear-blend armature modifier. Report the .blend ROM under a separate key such as `rom_authoring_blend`. If the GLB is to be ROM-clean, solve the PSD keys with `use_deform_preserve_volume=False`, or bake the corrective fixes into the skin weights.
- impact: The ROM numbers will describe the delivered asset. Expect more failing poses than currently reported.
- verify: Run `check_blendshapes` with `blend_path=None` on the promoted GLB and compare `rom.failing_poses` with the .blend result.
- risk: The ROM gate may start to fail. Record the before and after values; do not edit `thresholds.yaml`.

### BLENDER-6. Blender-side body edits are not written back to the npz or measured, so npz-based checks score a different mesh from the one shipped
- category: bug
- severity: P1
- confidence: high that the two meshes diverge; medium on how much, since I did not measure the vertex shift.
- location: `blender/mesh_hygiene.py:687-786` (`_clean_body_blender_tri_si`), `:1686-1696`, `:1697-1732` (body bow-tie UV fix); `eval/run_hygiene.py:519-533`
- anchor: `V_clean = _clean_body_blender_tri_si(body, V_clean, V_base)`
- problem:
  - The vertices diverge. `run_hygiene` saves `face_fitted_clean.npz` before Blender runs. Blender then moves head vertices up to all the way back to the generic template (`alpha += 0.25` per iteration, for up to 28 iterations). It also Laplacian-smooths and pushes non-head vertices inward by 0.7-1.1 mm per iteration. Only the GLB and blend get these positions; the npz that is promoted to `02_face/face_fitted.npz` does not.
  - The body UVs diverge too. The bow-tie fix rewrites the GLB's body UVs, but the npz `tri_uvs` keep the original values.
  - As a result, three checks measure the npz instead of the shipped mesh: `mesh_checks(..., uv_layout_ref=base_hd_head.npz)` on the npz, the blendshape morph checks, and the identity and landmark numbers derived from the npz.
  - Neither the Python step nor the Blender step records how far it moved the fitted face. `rest_stats` and `morph_stats` are only printed, and the pipeline truncates stdout to 6000 characters.
- evidence: The cfg passes no output npz path to Blender; `main()` writes only the GLB and the blend.
- fix: Add `cfg["clean_npz_out"]`. At the end of `mesh_hygiene.main`, before the PSD step, write the final `V_clean`, the morph deltas (key minus basis) and `tri_uvs` from `foreach_get` to it, and promote that file. Write `hygiene_report.json` with per-region displacement from the fitted input: p99 and max in mm over `region_masks` face_core, lips and eyelids from the manifest, plus moved-vertex counts, cards kept/dropped, teeth faces deleted and UV faces changed. Put the face_core p99 into the eval metrics.
- impact: The checks score the shipped mesh, and the amount by which hygiene undoes the fit becomes visible.
- verify: Assert `max|npz.verts - glb body POSITION| < 1e-5` after promotion. Compare the landmark error with the report's p99 before and after.
- risk: None to the asset; the npz just becomes consistent with it.

### BLENDER-7. Disk waste from in-place .blend saves (`.blend1`), uncompressed saves, packed textures and an uncompressed npz rewrite
- category: waste-disk
- severity: P1
- confidence: high
- location: `blender/pose_arms.py:101-105` and `:121`; `blender/mesh_hygiene.py:1800`; `blender/build_base_hd.py:688-692`; `blender/build_vitruvian_cc0.py:906-910`
- anchor: `z["verts"] = (z["verts"] + dv).astype(z["verts"].dtype); np.savez(NPZ, **z)` and `bpy.ops.wm.save_as_mainfile(filepath=out_blend)`
- problem:
  - `pose_arms` re-saves `base_hd.blend` over itself (`in_blend == out_blend`, see `mpfb2_hd_adapter.py:69`). Save Versions defaults to 1, so every base build leaves a `base_hd.blend1` holding a full copy with packed images.
  - `mesh_hygiene` overwrites `_hygiene_tmp/character_final.blend` on every rerun, leaving another `.blend1`. Together these explain much of the measured 146 `.blend1` files (3.0 GB).
  - No `save_as_mainfile` call passes `compress=True`.
  - `build_base_hd` runs `pack_all()`, copying the MPFB textures into every run's blend.
  - `pose_arms` rewrites `base_hd_head.npz` with `np.savez`, undoing the `savez_compressed` used at `build_base_hd.py:440`. `morph_deltas` alone is about 67 morphs × 53k verts × 3 × 4 B ≈ 43 MB, mostly zeros.
- evidence: Grep for `save_version|compress=` in `blender/` finds nothing.
- fix:
  - Write a helper `_save(path)` that sets `bpy.context.preferences.filepaths.save_version = 0`, then calls `bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)`. Use it in all the scripts listed, and in the `apply_*.py` scripts outside this scope.
  - In `pose_arms.py`, use `np.savez_compressed`.
  - In `build_base_hd`, drop `pack_all()`, or replace it with relative image paths into a shared texture folder.
  - Delete the existing `.blend1` files once.
- impact: About 3 GB removed now. Each run then saves one blend-sized copy per overwrite and about 40 MB on the npz. Compressed blends are typically 2-4 times smaller for mesh-heavy files.
- verify: After a base build plus eval, check the run directory has no `*.blend1` and that `base_hd_head.npz` is under 10 MB. Load the npz and compare its arrays with the old file (they must be bit-identical).
- risk: Compressed .blend files load slightly slower. Unpacked images need stable paths.

### BLENDER-8. The base stage repeats identical work every run, with 2 Blender launches, a GLB exported twice and per-vertex Python loops
- category: waste-time
- severity: P1
- confidence: high on the repetition (byte-identical npz across 60 runs); medium on the timings.
- location: `src/moppet/base/mpfb2_hd_adapter.py:53-70`; `blender/pose_arms.py:91-111` (`bake`); `blender/build_base_hd.py:414-449` (`_export_head_npz`), `:342-365` (mask splatting loop), `:259-267` (head weight loop), `:66-71` and `:599-601` (per-key `[v.co[:] for v in kb.data]`)
- anchor: `for kb in sk.key_blocks:\n                for i, p in enumerate(kb.data): p.co = p.co + d[i]`
- problem:
  - `pipeline.run_stage("base")` always calls `adapter.build`, even though the outputs depend only on the base params and the scripts.
  - Each build launches Blender with user add-ons for `build_base_hd`. It exports `base_hd.glb`, which `pose_arms` then overwrites. It packs and saves the blend.
  - It then launches Blender again for `pose_arms`, also without factory-startup although `pose_arms` needs no add-on. That launch reloads the packed blend, bakes the pose and saves and exports again.
  - The hot loops are Python per element: 68 shape keys × ~53k vertices in `pose_arms.bake`; per-triangle UV copies in `_export_head_npz`; a per-polygon loop with NumPy calls in the mask splatter; `[v.co[:] ...]` per key.
  - Side effect: `pose_legs` lifts the whole body by `dz`, but the `eye_sockets` centres in `base_manifest.json` are computed before posing and never updated. `refine_face.py:1452-1457` then compares them with the posed `neutral_verts` (an error of a few mm).
- evidence: The adapter makes 2 `run_blender_script` calls; `build_base_hd.py:677` exports a GLB that `pose_arms.py:126` overwrites; the user's measurement shows identical npz files across runs.
- fix:
  - Fold the `pose_arms` logic into `build_base_hd.main`. Call `pose_arms(arm)`, `pose_legs(...)` and `bake(...)` after `_subdivide_preserving_shape_keys` and the lash and brow build, and before `_measure_eye_sockets`, so the manifest and npz come out posed.
  - Then export the GLB and save the blend once, and remove the second `run_blender_script` call.
  - Make `bake` use `foreach_get`/`foreach_set` with NumPy: read the evaluated coordinates with `foreach_get("co")` and apply `kb.data.foreach_set("co", (kco + d).ravel())`.
  - Use `me.loop_triangles.foreach_get("loops")` together with `uv_layer.data.foreach_get("uv")` for `tri_uvs`.
  - Vectorise the mask splatter with `np.maximum.at` on the centroid pixels, then a 7×7 max filter.
  - Add a cache: hash `params.model_dump()` plus the SHA of `build_base_hd.py`, `pose_arms.py`, `build_eyes_hd.py` and `build_lashes_brows.py`. If `base_manifest.json` holds the same `build_key` and all its files exist, return the manifest without launching Blender. A shared cache directory with hard-linked files is better still.
- impact: Removes 1 of the 2 Blender launches, one blend load and save, one GLB export and one npz rewrite. On a cache hit the base stage drops to near zero (the timeout is 360 s, so it is probably tens of seconds or more). Results stay identical; compare `base_hd_head.npz` arrays and `base_manifest.json`.
- verify: Run the base stage twice and expect the second run to finish in under 1 s with identical files. Diff the npz after the merge.
- risk: `pose_arms.py` must keep its CLI mode for direct use. The adapter call order changes.

### BLENDER-9. The UV "repairs" move texture coordinates to other parts of the atlas, and the body pass edits the supposedly fixed body UV layout
- category: quality-limit
- severity: P2
- confidence: medium. I did not count affected faces on a real run.
- location: `blender/mesh_hygiene.py:76-82` (`_fix_flipped_uvs`), `:1697-1732` (body bow-tie fix in `main`); `blender/build_vitruvian_cc0.py:359-374`
- anchor: `l[uv_lay].uv = (float(min(max(1.0 - u, 0.0), 1.0)), float(min(max(v, 0.0), 1.0)))`
- problem:
  - A face with flipped winding is mirrored to `u -> 1-u`, which is the mirror position across the whole atlas. On hair cards it then samples another strand cell; on the iris polar map it samples the opposite side of a non-symmetric, photo-extracted iris.
  - The body bow-tie fix collapses every flagged polygon's UVs into a circle of radius 4e-4 around its centroid, so the face shows one texel smeared across it. This changes the fixed body UV layout.
  - Because the body UVs are identical for every subject, the same faces are rewritten on every run.
  - The body check walks every polygon's loops in Python twice (about 53k polygons).
- evidence: The code above; `mesh_checks` on the npz uses `tri_uvs`, which this fix does not change.
- fix:
  - Mirror around the face's own UV centroid instead: `u' = 2*cu - u`, clamped into the face's original UV bounding box. This keeps the face in place on the atlas.
  - Remove the body bow-tie pass from `mesh_hygiene`. If base faces really are bow-tied, fix them once in `build_base_hd` and record the change in the manifest. Otherwise compute the signed areas with `foreach_get("uv")` and NumPy, and only report them.
- impact: No relocated or smeared texels on hair, iris or body; the body UV layout stays fixed.
- verify: Count changed loops on a real run before and after; expect 0 on the body. Render the iris and hair close up with `lit_review.py`.
- risk: The `mesh_checks` `uvFlip` result may change. Compare the per-part `uv_flipped_faces` counts.

### BLENDER-10. Absolute height thresholds (z > 1.38 m and 1.44 m) choose the head and jaw regions in hygiene, but subject height varies
- category: quality-limit
- severity: P2
- confidence: medium. I did not trace the fitted height range per subject.
- location: `eval/run_hygiene.py:68`, `:232`; `blender/mesh_hygiene.py:715`, `:752-760`
- anchor: `head_bad = [vi for vi in bad_v if V[vi, 2] > 1.38]\n        body_bad = [vi for vi in bad_v if V[vi, 2] <= 1.38]`
- problem: The phenotype `height` is fitted per subject (`fit3d/phenotype_fit.py` KEYS, and the population prior samples 0.25-0.75). For a short subject, the lips and chin fall below 1.38 m. They then get the "body" treatment: Laplacian smoothing plus a 0.7-1.1 mm inward push per iteration, instead of homotopy toward the base. The both-diagonals SI guard (line 715) also skips them. For a tall subject the shoulders get the head treatment. The jawOpen check region (`> 1.44`) moves the same way.
- evidence: `base_hd_head.npz` already contains `head_weight`, and the manifest has `region_masks["head"]`.
- fix: Replace the z tests with `head_w > 0.05` from `base_npz["head_weight"]`. Pass it into `clean_rest_mesh` and `clean_morph_deltas` from `run_hygiene.main`, and into `mesh_hygiene` through `cfg["base_npz"]`. For the jaw, use `region_masks["jaw"]` together with lips, or `head_w > 0.5`.
- impact: Hygiene behaves the same at any subject height. The results change for subjects whose height differs from the template, so compare the face_core p99 displacement and `mesh_checks` SI.
- verify: Run on two subjects with different fitted heights and check that no lip or chin vertex is in the `body_bad` branch.
- risk: The head mask covers the neck, so neck vertices switch to homotopy toward the base.

### BLENDER-11. Hygiene hot loops in Python: O(n²) pair tests on small parts, per-vertex loops in the PSD solver, and two BVH builds from Vector lists per iteration
- category: waste-time
- severity: P2
- confidence: high on the complexity; medium on the absolute seconds, which I did not time.
- location: `blender/mesh_hygiene.py:280-330` (`_exact_small_overlaps`), `:922-955` (`_compute_skin_rot_inv`), `:960-979` (`_raw_ov_set`/`_find_issues`), `:1027-1047` (`allowed_v`), `:1108-1114`, `:618-684` (`_clean_skin_weights`), `:738` (`_clean_body_blender_tri_si`)
- anchor: `for i in range(nf):\n        for j in range(i + 1, nf):\n            if (F[i, 0] in F[j]) or (F[i, 1] in F[j]) or (F[i, 2] in F[j]):`
- problem:
  - `_exact_small_overlaps` makes nf²/2 Python iterations with NumPy calls per pair, for parts up to 1000 faces (lashes, brows, tearline). That is up to 500k pairs per call, inside a loop of up to 28 iterations.
  - Each PSD iteration calls `_raw_ov_set` twice, and each call builds about 53k `Vector` objects and a full BVH.
  - `_compute_skin_rot_inv` loops over every vertex with mathutils quaternions, once for every PSD key that is not already clean (about 70 keys).
  - `allowed_v`, the 4-ring dilation, the halo smoothing and `special_shift` are Python loops over vertices and sets.
  - `_clean_skin_weights` makes around 200k `vg.add([vi], ...)` calls.
- fix:
  - Prefilter `_exact_small_overlaps` with vectorised AABB tests: `ov = (lo[:,None]<=hi[None]).all(-1) & (hi[:,None]>=lo[None]).all(-1)` on the upper triangle, minus pairs that share a vertex (via `(F[:,None,:,None]==F[None,:,None,:]).any((2,3))`). Run the exact test only on the remaining pairs.
  - In `_find_issues`, build `vl = V_eval.tolist()` once and reuse it for both epsilons.
  - Vectorise `_compute_skin_rot_inv` with a (nv, 4) top-4 bone index and weight array built once from `v_weights`. Align each quaternion's sign to the first bone's with `np.sign(dot)`, take the weighted sum, normalise, and convert all rows with the closed-form quaternion-to-matrix formula.
  - Replace ring dilation and Laplacian means with NumPy edge arrays from `me.edges.foreach_get("vertices")`, using `np.add.at`.
- impact: Likely tens of seconds to minutes per hygiene run (this needs timing). Results should be identical up to floating-point rounding; compare the per-key `[hygiene:psd]` SI and fold logs and the `mesh_checks` SI per part.
- verify: Time `mesh_hygiene.py` before and after on the same blend, then diff the GLB body POSITION arrays and the PSD key arrays (tolerance 1e-6).
- risk: The quaternion averaging must keep the antipodal sign handling exactly as it is now.

### BLENDER-12. `render_target_glb_front.py` is launched up to 6 times per build on the same target head
- category: waste-time
- severity: P2
- confidence: medium. I did not confirm that all three call sites run in the default recipe.
- location: `blender/render_target_glb_front.py:19-86`; callers `src/moppet/priors/wrap_mpfb2.py:197-221`, `src/moppet/stages/nricp_wrap.py:146-152` (used from `refine_face.py:1003` and `hair_fit.py:168`)
- anchor: `for yaw_deg in (0.0, 180.0, 90.0, 270.0):` ... `res = run_blender_script("render_target_glb_front.py", ...)`
- problem:
  - `align_prior_to_base` writes a rotated GLB with trimesh for each yaw, then launches Blender once per yaw, up to 4 times.
  - `align_target_head_by_landmarks` renders the same Pixal3D GLB in both the face stage and the hair stage.
  - Each render and MediaPipe detection depends only on the GLB file, but it is repeated.
- fix:
  - Let the script take `"yaws": [0, 180, 90, 270]`: rotate the imported objects in Blender, render each yaw, and return a list of K, R and t.
  - In the callers, cache `(render_png, cam, lm_2d)` keyed by the GLB's SHA-256 in the run's work directory, and reuse it across stages.
- impact: Saves up to 5 Blender launches, each a few seconds, plus up to 3 trimesh GLB writes. Results stay the same.
- verify: Count Blender processes in a full build before and after, and diff the aligned target vertices.
- risk: The cache key must include the render resolution.

### BLENDER-13. Every GLB export sets `export_morph_normal=False`, so morph targets carry no normals and shading stays neutral on blink, jawOpen and smile
- category: quality-limit
- severity: P2
- confidence: medium. I did not render it in Three.js.
- location: `blender/mesh_hygiene.py:1784-1794` (the shipped asset), `build_base_hd.py:677-687`, `pose_arms.py:126-127`, `build_vitruvian_cc0.py:895-905`
- anchor: `export_morph=True,\n        export_morph_normal=False,`
- problem: Without NORMAL targets, Three.js lights a closed eyelid, an open jaw or a puffed cheek with the neutral-pose normals. That gives wrong shading at exactly the regions the face rig shows off.
- fix: In the final `mesh_hygiene` export only, set `export_morph_normal=True` and keep `export_try_sparse_sk=True` (the default), since the face morphs touch only head vertices.
- impact: Correct shading for morphs, at the cost of a larger GLB (sparse; measure it).
- verify: Compare the GLB size before and after. Render eyeBlink=1 and jawOpen=1 in the Workbench viewer and with `lit_review.py`.
- risk: A larger file, and some morphs may produce noisy normals.

### BLENDER-14. Dead code and duplicated logic in the scope
- category: dead-code / duplication
- severity: P3
- confidence: high. Grep was used for each item.
- location:
  - `blender/build_vitruvian_cc0.py:204-237` (`_fix_uv_winding`): its definition is the only match for `_fix_uv_winding`.
  - `:240-281`: `_untangle_rest_contacts` ignores `max_iters` and always returns 0, which is then reported as `rest_si_remaining` (`:956`), a meaningless number.
  - `eval/run_hygiene.py:221`: `raw_deltas = deltas.copy()` is never used, and copies a 67×N×3 float64 array.
  - `blender/mesh_hygiene.py:397`: `has_sk` is never used.
  - Duplicates: `_compute_regions_and_masks` and `_export_head_npz` appear nearly verbatim in `build_base_hd.py:253-449` and `build_vitruvian_cc0.py:506-678`. There are four separate UV-winding repairs (`mesh_hygiene._fix_flipped_uvs`, the body pass in `mesh_hygiene.main`, `build_vitruvian_cc0._fix_uv_winding`, `build_vitruvian_cc0._extract_submesh` 346-374). `_eval_body_world` (mesh_hygiene 793-802) duplicates `rom_pose_eval._eval_verts`. The bone-axis rotation in `_bone_local_rot` (mesh_hygiene 893-906) duplicates `rom_pose_eval.py:113-145`.
- anchor: `raw_deltas = deltas.copy()`
- problem: Dead copies cost memory: `raw_deltas` is about 67×53k×3×8 B ≈ 85 MB. The PSD keys are solved with `_bone_local_rot` but scored with `rom_pose_eval`'s copy of the same logic, so the two can drift apart silently.
- fix:
  - Delete `_fix_uv_winding`, `raw_deltas` and `has_sk`.
  - Make `_untangle_rest_contacts` return the actual remaining degenerate-face count.
  - Move the region masks, npz export, UV-area helpers and pose-axis helper into one `blender/_common.py` imported by all of these scripts (they already use `sys.path.insert(0, HERE)`).
- impact: Saves about 85 MB of RAM in `clean_morph_deltas`, and the PSD solve and ROM scoring will stay consistent.
- verify: Run the unit tests, then diff a base build and a hygiene run: the outputs should be byte-identical.
- risk: Low.

## Checked and found sound
- `clean_morph_deltas` blink pre-check: it skips blink capping when the morph has no defects, so re-runs do not cap it twice.
- PSD `full_safe` is always assigned before the clean-branch use at `it > 0`: iteration 0 always reaches the assignment.
- `_clean_body_blender_tri_si` removes old `psd_*` keys before resetting the basis, so the other shape keys are not offset by stale PSD data.
- `pose_arms.bake` adds the same rest displacement to every shape key, so the morph deltas and `base_hd_head.npz` `morph_deltas` stay consistent.
- `render_neutral_head.py` usually does not run: `landmark_map.py:234-241` reuses the canonical map when the vertex and face counts match.
- The OpenCV camera conversion in `render_neutral_head.py` and `render_target_glb_front.py` (flip diag(1,-1,-1), `R_w2c = (R_c2w·flip)ᵀ`) is correct.
- `mesh_hygiene` limits every skinned mesh to at most 4 influences that sum to 1, which matches the glTF exporter's default of 4 influences.
- `_subdivide_preserving_shape_keys` evaluates each key through the same subdivision modifier and checks the vertex count matches before re-attaching the keys.

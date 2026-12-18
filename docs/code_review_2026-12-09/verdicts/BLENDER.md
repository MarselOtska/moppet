# Verdicts: BLENDER

> **Validator verdicts (2026-12-09)** on `../findings/BLENDER.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

BLENDER-1 — CONFIRMED — severity P1 (reviewer said P0)
evidence: src/moppet/stages/hair_fit.py:361 `patch_glb_moppet_materials(out_glb, out_glb, mat_extras, aux_images=aux_images)`. Grep finds no `patch_glb_moppet_materials`, `export_extras` or material custom props anywhere in eval/ or blender/. eval/run_hygiene.py:591 `(run_dir / "04_hair" / "character_final.glb", glb_out),` copies the bare export over the patched file. Workbench/src/shell/moppet-materials.js:698-699 does nothing when `userData.moppet` is missing.
correction: Rate P1. The asset is still valid and the viewer falls back to plain glTF PBR, so P0 is too high. The proposed fix of copying extras from the old `04_hair` GLB only works on the first hygiene run: from the second run on, that GLB is already stripped and the `.bak` is stale. Instead, have the hair stage persist `mat_extras` and the aux image paths (for example `04_hair/material_extras.json`), and have run_hygiene re-apply them to `glb_out` before promotion.

BLENDER-2 — PARTLY — severity P1 (reviewer said P1)
evidence: mesh_hygiene.py:337-338 `if me.shape_keys is not None:` / `obj.shape_key_clear()`. apply_face_fit.py:449 `_bind_shape_keys_by_nearest(o, body)` rebinds the lashes after the fit. apply_skin_pbr.py:199-204 sets `"brow"`/`"tearline"` materials to `Alpha = 0.0`, CLIP.
correction: Only the eyelashes show the problem. The skin stage makes brows and tearline fully transparent, and the viewer hides eyebrows unless `use_3d_brows`, so "brow cards left behind" cannot be seen. For the fix, prefer rebinding after cleanup. Keeping the bmesh shape layers is unsafe because the SI push loop (lines 352-373) edits `v.co` without touching the shape layers.

BLENDER-3 — PARTLY — severity P2 (reviewer said P1)
evidence: mcp_server.py:390 `res = proj.run_stage("eval")`. run_hygiene.py:548 `blend_in = run_dir / "04_hair" / "character_final.blend"`. mesh_hygiene.py:406-409 shrinks every tooth by 0.90 with no condition.
correction: The effects compound only on eval-only reruns: `build --from eval`, MCP `moppet_score`, or a manual `--in-place`. Any build that includes hair regenerates `character_final.blend` from `skin_baked.blend`, so the "--to eval" wording is wrong. The per-run mechanics (tooth shrink 0.9^n, 3 more smoothing passes, PSD rebuilt from scratch, `has_sk` unused) are all correct.

BLENDER-4 — CONFIRMED — severity P1 (reviewer said P1)
evidence: run_hygiene.py:595-597 `if dst.exists() and not bak.exists():` / `shutil.copy2(dst, bak)` / `shutil.copy2(src, dst)` runs before the checks at :605-638. pipeline.py:148 only prints `r.returncode`.
correction: The 112 files / 2.2 GB figure is unverified. The `--from skin` risk is real: bake_skin_pbr.py:653 and hair_fit.py:151 read the overwritten npz, while `face_fitted.blend` stays uncleaned. Moving the npz to a new path means updating about 10 readers (tier_a, feature_pinmap, ear_pinmap, body_cam, solve_arkit_pose, hair_gaussian_splats, run_all, and others).

BLENDER-5 — CONFIRMED — severity P1 (reviewer said P1)
evidence: mesh_hygiene.py:1784 exports the GLB, then :1797-1798 builds the PSD keys. run_hygiene.py:624 `blend_path=str(final_blend.resolve()),`. blendshape_checks.py:938 tries `blend_path` first.
correction: Add a caveat to the fix. rom_pose_eval.py:113-116 derives the hinge and long axes from bone `tail_local - head_local`, and the glTF importer can re-orient bones, so a GLB ROM result is only comparable after confirming the bone axes match. run_all.py:120 also prefers the .blend.

BLENDER-6 — PARTLY — severity P2 (reviewer said P1)
evidence: mesh_hygiene.py:749-751 `if not bad_v:` … `return V.astype(...)`. Blender only moves vertices when its both-diagonal BVH pass finds overlaps. run_hygiene.py:589 promotes the npz written before Blender ran.
correction: Divergence happens only when that Blender pass finds overlaps the Python pass missed. NEEDS-RUN to get the size: max |.blend body co − npz verts| per run. Do not write Blender's `tri_uvs` into the npz, because that would bake the UV collapse into the fixed-layout reference. The verify step cannot compare GLB POSITION directly (Y-up, split at seams); compare with the .blend body or weld first.

BLENDER-7 — CONFIRMED — severity P2 (reviewer said P1)
evidence: mpfb2_hd_adapter.py:69 `{"in_blend": str(blend_p), "out_blend": str(blend_p), ...`. pose_arms.py:105 `np.savez(NPZ, **z)`. Grep finds no `save_version`/`compress=` in blender/.
correction: The 146-file / 3.0 GB numbers are unverified. Setting `save_version` inside non-factory sessions (build_base_hd, pose_arms) changes the user's preferences in memory; deleting `<file>.blend1` after saving is safer. Compression gains will be modest because the packed PNGs are already compressed. apply_face_fit, apply_skin_pbr and apply_hair also call `pack_all`.

BLENDER-8 — PARTLY — severity P2 (reviewer said P1)
evidence: build_base_hd.py:677 exports `base_hd.glb`. pose_arms.py:126 overwrites it. pose_arms.py:80-81 lifts the root by `dz`; the manifest is never rewritten.
correction: "Byte-identical npz" cannot hold for `np.savez` (zip entries carry timestamps); it is probably array-identical. "Results stay identical" contradicts the fix itself: measuring eye sockets and region masks after posing changes the manifest. The cache key must include the MPFB add-on version. The eye-socket error size is NEEDS-RUN: read `pose_legs: ... lifted by` from the log.

BLENDER-9 — CONFIRMED — severity P3 (reviewer said P2)
evidence: mesh_hygiene.py:81 `l[uv_lay].uv = (float(min(max(1.0 - u, 0.0), 1.0)), ...` and :1726-1729 collapse each flagged face to radius 4e-4.
correction: How often this happens is NEEDS-RUN (`[hygiene:uv] fixed N`, `[hygiene:body] fixed N`). The body faces it flags already have an inverted sub-triangle, so they were already mis-textured. For the mirror fix, use the bounding-box centre; mirroring around the mean centroid does not guarantee the face stays inside its bounding box.

BLENDER-10 — PARTLY — severity P3 (reviewer said P2)
evidence: schema.py:147 `"height": 0.55,`. `fit_phenotype` (phenotype_fit.py:41) has no caller anywhere.
correction: Height is not fitted per subject on the default path. It changes only if an agent or user edits `base.phenotype` (height, gender, age, proportions) through `moppet_refine`. The fix itself is sound.

BLENDER-11 — PARTLY — severity P3 (reviewer said P2)
evidence: mesh_hygiene.py:348 `_exact_small_overlaps(...) if len(bm.faces) <= 1000 else _non_adjacent_overlaps(...)`.
correction: The O(n²) path is not hot on the default path. The lashes rebuilt after the face fit come to about 1,550 triangles (2×(21×6)+2×(17×4) quads per side) and the hair cap has 2,208, so both take the BVH path. Only brows (about 80) and tearline go through the exact test. The real cost is in the PSD loops. Timing is NEEDS-RUN.

BLENDER-12 — PARTLY — severity P3 (reviewer said P2)
evidence: refine_face.py:1001 `if params.enable_nricp and params.coarse_target_mesh and Path(params.coarse_target_mesh).exists():`. `align_prior_to_base` is called only from the wrap_mpfb2 CLI and hair_3dgstrands, and the pipeline imports neither.
correction: The default recipe makes 0 calls. A pipeline build makes at most 2 (face and hair), and only when a Pixal3D/target GLB is set. The 4-yaw loop is not on the pipeline path.

BLENDER-13 — CONFIRMED — severity P3 (reviewer said P2)
evidence: mesh_hygiene.py:1790-1791 `export_morph=True,` / `export_morph_normal=False,`
correction: None. Blender's exporter default is True; this code turns it off.

BLENDER-14 — CONFIRMED — severity P3 (reviewer said P3)
evidence: build_vitruvian_cc0.py:281 `return 0`. run_hygiene.py:221 `raw_deltas = deltas.copy()` is never read. mesh_hygiene.py:397 `has_sk` is never read.
correction: Vitruvian is the non-default adapter. The 85 MB figure assumes about 53k vertices.

Additional

(a) Hair-card and hair-cap deletion in blender/mesh_hygiene.py:
- `_clean_hair_cards` (lines 446-611):
  - It first runs `_clean_manifold_bmesh`, which drops degenerate or duplicate faces, faces beyond 2 on an edge, and smaller pinch-vertex fans.
  - It then places each connected card in order from inner to outer. A card that intersects itself after 3 smoothing passes is dropped whole.
  - It tries 17 radial offsets (−3.2 to +13.2 mm), then up to 10 lift passes (at most 15 mm), against a BVH of the cards already placed (epsilon 2e-5). If none clears, the whole card is deleted.
- `moppet_hair_cap` goes through `_clean_small_part` (weld 1e-4). For iterations 0-7 it pushes overlapping faces apart by 0.4 mm. For iterations 8-27 it deletes the smaller face of every overlapping pair (BVH, epsilon 5e-4 while above 1,000 faces), and then runs the manifold cleanup again, which can remove further fans.
- What gets recorded: only the Blender stdout lines `[hygiene:hair_cards] kept K/N cards` and `[hygiene:part]`. run_hygiene.py:581 keeps the last 3,000 characters, and the PSD logs come after these lines, so they are lost. pipeline.py:148 keeps 6,000 characters.
- The before counts survive in `04_hair/hair_report.json` (`hair_triangles`, `cap_triangles`). The after count is only the combined cards+cap `hair_triangles` in `05_eval/metrics.json`. Nothing compares the two.
- Re-checks: run_evaluation renders the promoted blend and computes head silhouette IoU, but IoU is not a gate. The only hair gate is an upper triangle budget, and deleting triangles helps it pass. Nothing else checks the hair look automatically.

(b) The warning is a false positive; no path reaches the use unassigned.
- At it=0, the `continue` at 1207-1212 requires `it > 0`, and the use at 1218 requires `it > 0`. So iteration 0 either returns at 1227 without using `full_safe`, or reaches the assignment at 1238.
- Every later `continue` (1212, 1252, 1307) happens after `full_safe` has already been set in an earlier iteration.
- Reusing the previous value looks intended: the clean state checked at iteration k was produced by the step taken at k−1. The only difference shows at it=18, which uses 0.22 instead of 0.35. Hoist or rename the variable to make this explicit.

(c) Confirmed: grep for `backface`/`use_backface_culling`/`doubleSided` in blender/, src/ and eval/ finds nothing. Blender's default (culling off) therefore exports `doubleSided: true` everywhere.
- Genuinely two-sided: hair cards and eyelashes, which are single-sheet strips.
- Brows and tearline are also single sheets, but they are alpha 0 anyway.
- Should be single-sided: skin, teeth, tongue, iris/sclera, cornea (double-sided causes transparency sorting artifacts), eye occlusion and hair cap.
- The viewer already forces DoubleSide for cards and lashes (moppet-materials.js:475 and :670), but only when extras survive (see BLENDER-1).

Further defects:
1. pipeline.py:147 `subprocess.run([...], capture_output=True, text=True)` and run_hygiene.py:580 `proc = subprocess.run(cmd, capture_output=True, text=True)` have no timeout. A stalled solve of the 84 PSD keys blocks eval forever, whereas every other Blender call goes through `run_blender_script(timeout_s=...)`. Fix: add `timeout=` and treat `TimeoutExpired` as a hygiene failure.
2. mesh_hygiene.py:595 `bvh_placed = BVHTree.FromPolygons(placed_verts, placed_polys, ...)` rebuilds the BVH of all placed cards after every kept card, which is quadratic in the number of cards. Fix: test each new card against a per-card BVH list, or rebuild in batches.

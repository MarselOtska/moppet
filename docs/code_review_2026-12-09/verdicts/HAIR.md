# Verdicts: HAIR

> **Validator verdicts (2026-12-09)** on `../findings/HAIR.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

HAIR-1: CONFIRMED. Severity P1 (reviewer said P1).
evidence: hair_fit.py:198 `if hm is not None and (hm > 127).sum() > 200 and len(lm2) >= 264:`, then :219 `if chosen_arch in ("auto", "side_part_bob", "gabor_pixal3d_bob"):`. detect_gabor_part_and_sweep returns `0.036, -1.0` on every early exit (hair_gabor_conformed.py:127-141).
correction: Add the colour the reviewer left unchecked. With no view over 400 hair px, ingest keeps the schema defaults (schema.py:112 `hair_mid_srgb ... = (0.78, 0.72, 0.64)`), so a bald subject gets a light-blonde bob, and the blonde lift (HAIR-11) also fires. Triangle count is 13,544 cards + 800 cap. The report writes `"gabor_pixal3d_bob"` for both a measured result and the fallback, so the two cannot be told apart. The fix works as written.

HAIR-2: PARTLY. Severity P2 (reviewer said P1).
evidence: hair_fit.py:213 `elif len_ratio > 1.38: chosen_arch = "long_straight"`, and hair_gabor_conformed.py:234 `np.clip(..., 0.175, 0.285)`.
correction: The headline is internally inconsistent. Hair ending more than about 4-5 cm below the chin never reaches the bob builder. The 0.285 m clamp (chin about z_top−0.228 + 5.7 cm) roughly matches the 1.38 boundary, so the clamp is not what bites. The real defects:
- `long_straight` and `short_textured_crop` lengths are fixed and never measured (0.42/0.115 m × length_scale).
- `medium_layered_wave` is unreachable from `auto`.
- Archetype `part_x` values are constants.
The fix stands. Keep the ratio rule as the no-camera fallback.

HAIR-3: CONFIRMED. Severity P2 (reviewer said P2).
evidence: hair_gabor_conformed.py:153 `cv2.GaussianBlur(col_score.reshape(1, -1)..., (1, 31), 7.0)`, :164-165 `if part_x * expected_part_sign < 0.020: part_x = expected_part_sign * max(abs(part_x), 0.036)`, :412-413 `if abs(part_x) < 0.018: part_x = 0.036`.
correction: Small overstatement: col_score is a column sum over the top 42% of rows, not a single pixel column, so it is less noisy than described. The mass check also fires on a tiny 3% asymmetry and can flip the sign of a strong Gabor peak. Both proposed blur fixes work.

HAIR-4: CONFIRMED (mechanism). Severity P2 (reviewer said P1).
evidence: hair_volume.py:82-85 `in_b = (z > 0.05) & (u >= 0) & ...` / `inside_mask[in_b] = hm[v[in_b], u[in_b]] > 100` / `occ &= inside_mask`.
correction: Add that the consumers ignore a small hull: the builder needs more than 300 points (hair_gabor_conformed.py:425) and TPS needs at least 250 (hair_fit.py:244). An over-carved hull therefore often has no effect at all rather than pulling cards inward; .e2e_vela/04_hair/hair_report.json shows `"volume_points": 38`. Pulls are bounded (weight ≤0.32 within 4.2 cm; TPS ≤4.5 cm). The visible impact is NEEDS-RUN: log `len(vol_pts)` per subject and the card displacement from conform/TPS. The fix steps are sound.

HAIR-5: PARTLY. Severity P2 (reviewer said P1).
evidence: ingest.py:518-521 `if (masks["hair"] > 127).sum() > 250 and kind not in ("eye_closeup",):` … `np.savez_compressed(gabor_file, tangent=tangent, coherence=coh, part_score=part_score)`.
correction: The code claims hold: there are 72 filter2D passes, and tangent is unmasked and full-image. Fix step 2 is redundant: `part_score = |dtx_dx| * coherence` (ingest.py:92) and coherence is already masked (:80). The "1,556 copies / 6.9 GB / 4.4 MB" figures cannot be checked from code; measure them with a disk scan of runs.

HAIR-6: CONFIRMED. Severity P3 (reviewer said P2).
evidence: hair_fit.py:364 `if params.mode == "gaussian_splats" and ...` is the only read of `mode`; `export_hair_groom_abc` (lod_baker.py:502) and `score_archetype_multiview_iou` have no callers in src, blender, eval, tests, web, skills, the root files or Workbench/src.
correction: This is dead code with no runtime effect, so P3. The "924K points" figure is unverifiable because there is no caller. Deleting `scalp_root_blend` leaves stale keys in existing recipe.json files, e.g. .e2e_vela/recipe.json:87. Check that the pydantic config ignores extra keys, or the load fails.

HAIR-7: CONFIRMED. Severity P3 (reviewer said P2).
evidence: hair_3dgstrands.py:798 `sh1 = np.clip(sh1_num / ...)`, :804 `save_3dgs_ply(ply_path, mids..., seg_rgb, opac_logit, log_scales, quats)` (no sh1); :335 `gd["confidence"] ... if "confidence" in gd`; :674 `c_front = cameras["03-01-front-head"]`.
correction: The gate drops pixels where blue > red + 0.015, not simply blue > red (:762 `obs[:, 0] >= (obs[:, 2] - 0.015)`). The module is unreachable, so P3.

HAIR-8: PARTLY. Severity P3 (reviewer said P2).
evidence: hair_gaussian_splats.py:521 `fc = cams["03-01-front-head"]`, :30 `import torch`, :36 `rasterize_zbuffer_np` (imported, unused).
correction: `_rasterize_head_depth_exact` is not a duplicate. It is a painter's algorithm with flat per-triangle mean depth and a 1e9 background, while rasterize_zbuffer_np interpolates depth per pixel with an inf background. Swapping in `rasterize_zbuffer_np(...)[2]` changes occlusion results and speed. It is flag-only, so P3.

HAIR-9: CONFIRMED. Severity P3 (reviewer said P2).
evidence: hair_fit.py:162-163 `p3d_path = params.target_volume_mesh or ...` / `if p3d_path and Path(p3d_path).exists():` makes hair_volume.py:114 `supplied_mesh` unreachable; :112 `iso_paths = export_isolated_hair_views(...)` runs on the default path.
correction: The TRELLIS problems sit behind `use_trellis2=False`. The only default cost is the PNG writes, so P3.

HAIR-10: CONFIRMED. Severity P3 (reviewer said P2).
evidence: nricp_wrap.py:146-164 run_blender_script("render_target_glb_front.py") → detect_mediapipe_landmarks_2d → project_2d_landmarks_to_barycentrics, all depending only on the GLB.
correction: This only applies with a non-default `coarse_target_mesh` and stage-02 `enable_nricp=True` (the default). If `target_volume_mesh` is set, the hair stage uses a different GLB and stage 02's work does not carry over, so key the cache on the path.

HAIR-11: CONFIRMED. Severity P2 (reviewer said P2).
evidence: hair_atlas.py:71-74 `if float(np.mean(c_mid)) > 0.50:` / `blonde_lift = np.array([1.10, 1.07, 1.01] ...)`.
correction: The lift also reaches c_root (:76 adds a c_mid term), the background bleed and the opaque shell atlas. ingest samples mid at the 68th percentile (ingest.py:402), so the trigger is biased bright. Hairless subjects get the blonde default palette, which also triggers it.

HAIR-12: PARTLY. Severity P3 (reviewer said P3).
evidence: tests/unit/test_skin_and_hair.py:137 `for key in ("rgba", "normal", "flow_id_rt", "depth_ao"):` and test_phase1_lookdev_and_hair.py:193-194 assert `hm.normals`/`root_tip` are not None.
correction: Dropping depth_ao or "stop computing normals" breaks these tests, so the fix must update them; the finding's risk/verify omits that. The unread-PNG claim holds (no reader in src, blender, web or Workbench/src).

HAIR-13: CONFIRMED. Severity P3 (reviewer said P3).
evidence: hair_fit.py:189 `not (n.lower().startswith("02-") or "body" in n.lower() or " - copy" in n.lower())` vs hair_gabor_conformed.py:121 `startswith(("02-", "04-", "05-", "06-")) or "copy" in n.lower()`.
correction: `_estimate_skull_ellipsoid` runs twice on the default path (hair_gabor_conformed.py:116 and :405), and three times only with a target mesh.

HAIR-14: PARTLY. Severity P2 (reviewer said P2).
evidence: hair_gabor_conformed.py:653 `ear_band = math.exp(-((z_cur - (center[2] - 0.016)) / 0.036) ** 2)`; card loops 48+20+48+152+24+24=316.
correction: "Only five scalars" understates the input: part_x and sweep sign also come from the front Gabor field and mass, and spines are soft-conformed to the hull. The "80-150K hero budget" claim is unsupported and irrelevant, since the default is about 14K. This overlaps HAIR-2/3; merge them.

Additional

(a) `chosen_arch` starts at `params.archetype` (default "auto"). Its exits:
- No front camera → "auto".
- hair.png or landmarks.npy missing → "auto".
- Mask unreadable, ≤200 px, or fewer than 264 landmarks → "auto".
- "auto" → build_gabor_conformed_hair_cards, renamed "gabor_pixal3d_bob".
- ratio<0.42 → "short_textured_crop", and ratio>1.38 → "long_straight": both go to generate_hair_archetype, plus TPS when vol_pts≥250.
- Otherwise → "gabor_pixal3d_bob" → Gabor builder.

An explicit "side_part_bob" also goes to the Gabor builder. Unknown strings fall back to the archetype library's "side_part_bob" (hair_archetypes.py:406-407). No path yields "no hair"; both builders always return cards plus cap.

(b) The array is (1, W) float32 and ksize is (1, 31), i.e. width 1 and height 31. OpenCV reads ksize as (width, height), so the kernel along the W (column-index) axis has size 1 and there is no smoothing across columns. The 31-tall pass over a single row is the identity. The two overrides:
- detect_gabor_part_and_sweep:164-165 `part_x = expected_part_sign * max(abs(part_x), 0.036)`, plus the `0.036` early returns at :127-141.
- build_gabor_conformed_hair_cards:412-413 `if abs(part_x) < 0.018: part_x = 0.036`.

(c) Yes on both. Voxels behind the face project onto non-hair pixels in the front view and are cleared. Voxels outside the frame, or with z≤0.05, get `inside_mask=False` (hair_volume.py:82-85). This is the default path: `coarse_target_mesh` and `target_volume_mesh` both default to None, and `use_trellis2=False`.

(d) The hair stage has no triangle budget. `HairParams.max_triangles` (25000) is never read by the hair stage. It is used only in eval as `max_hair_tris=recipe.hair.max_triangles + 10000` (pipeline.py:160, score.py:310). Neither apply_hair.py nor any hair module decimates: apply_hair builds `moppet_hair_cards` from the npz faces unchanged.

The drop comes from mesh_hygiene.py `_clean_hair_cards`, which deletes whole cards it cannot place without intersections (:534-536, :597-598 `drop_faces.extend(comp)`). It runs in the eval stage and overwrites 04_hair/character_final.{blend,glb} in place (run_hygiene.py:587-597). refine_hair runs earlier, on the pre-hygiene cards. Nothing feeds back, and a rerun of the hair stage starts again from skin_baked.blend plus a regenerated npz. hair_report.json keeps the pre-hygiene count.

Discrepancy: the current Gabor builder always emits 13,544 card triangles (316 fixed cards, 4·sn−6 each). The archetypes emit about 9.9-12.2K. None matches 6,144 or 5,888, so those runs probably came from a different code version. Check their hair_report.json `hair_triangles` and `archetype`.

(e) The condition is `mean(clip(mid_srgb + warm, 0.03, 0.98)) > 0.50`, where warm=0 by default (hair_atlas.py:68-71). The lifted c_mid/c_tip, and c_root through its c_mid term, are baked into hair_atlas_rgba.png and hair_atlas_opaque.png. apply_hair.py:100/155 wires these as Base Color for the cards and cap, so they ship in the GLB. The web shader uses the unlifted extras colours only with weight (1−base_color_map_strength)=0 by default. One more check is needed: confirm the GLB material has a baseColorTexture behind the Mix-Multiply node (expected yes).

Further defects:
1. blender/mesh_hygiene.py:597-598 `else: drop_faces.extend(comp)`. Hygiene silently deletes about 54-60% of the cards (measured) after the hair silhouette fit, and nothing re-fits or reports it. Fix: resolve card intersections inside the hair stage before `refine_hair`, then report post-hygiene counts and fail or warn below a kept-card fraction.
2. src/moppet/stages/hair_gabor_conformed.py:159 `mid_u = int(round(K[0, 2]))`, also the :154 window `int(w * 0.28), int(w * 0.72)`. The part search and left/right mass test are centred on the image principal point, not the projected skull centre, so an off-centre head biases the part side. measure_reference_hair_envelope:213 does project the centre. Fix: compute `u_mid` from `R @ center + t` and centre the search window on it.
3. src/moppet/schema.py:112 `hair_mid_srgb: tuple[float, float, float] = (0.78, 0.72, 0.64)`, used whenever no view has more than 400 hair px (ingest.py:382, 413). Subjects with little or no visible hair get a light-blonde, blonde-lifted bob rather than a measured colour. Fix: flag the palette as unmeasured in the audit and route such subjects to the "none" hair outcome proposed in HAIR-1.

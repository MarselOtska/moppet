# Findings: HAIR

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `HAIR` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/HAIR.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
`pipeline.run_stage("hair")` calls `run_hair_stage` (`hair_fit.py`). It gets a hair target point cloud in one of two ways. If `coarse_target_mesh` or `target_volume_mesh` is set, it aligns that head GLB by landmarks, which launches Blender, and keeps the hair-voted vertices (`extract_pixal3d_hair_surface`). Otherwise it carves a 44³ visual hull from the `hair.png` masks (`hair_volume.py`). It then picks an archetype from a length ratio measured on the front mask and landmarks.
Default `HairParams` (`mode="archetype_cage"`, `archetype="auto"`):
- Short or long hair goes to `generate_hair_archetype` (short_textured_crop or long_straight) plus `tps_cage_wrap_hair`.
- Everything else, including a failed detection, goes to `build_gabor_conformed_hair_cards`: a fixed 316-card side-part chin bob.
- Then: `refine_hair` silhouette fit → `bake_hair_strand_atlas` (6 PNGs) → one Blender launch of `apply_hair.py` (cards + cap, skinned to head/neck_01, GLB + blend) → `patch_glb_moppet_materials`.

Reachable only with a flag: `mode="gaussian_splats"` + `orbital_frames_dir` runs `run_dense_180_hair_3dgs` after the cards, and its output is not consumed. `use_trellis2` runs the TRELLIS branch. `medium_layered_wave` runs only when named explicitly.
Reachable from nothing in pipeline/cli/mcp: `hair_3dgstrands.py`, `blender/apply_hair_3dgstrands.py`, `blender/export_groom_abc.py` (through `lod_baker.export_hair_groom_abc`, which has no caller), `score_archetype_multiview_iou`, `generate_modular_hair_element`/`compose_modular_hair` (tests only), and `_build_recessed_scalp_cap`. The scalp-rooted strand engine, which the project log calls the successor, is not wired into the pipeline at all.

## Findings

### HAIR-1. A bald subject, or any run where front-view detection fails, gets a chin-length side-part bob
- category: bug
- severity: P1
- confidence: high. I did not check what `audit.palette.hair_*_srgb` holds for a hairless subject.
- location: `src/moppet/stages/hair_fit.py:181-231` (run_hair_stage)
- anchor:
  ```
  if hm is not None and (hm > 127).sum() > 200 and len(lm2) >= 264:
  ...
  if chosen_arch in ("auto", "side_part_bob", "gabor_pixal3d_bob"):
      hair_mesh = build_gabor_conformed_hair_cards(
  ```
- problem: `chosen_arch` stays `"auto"` in each of these cases: the hair mask has ≤200 px (bald, shaved, or a hat), there is no front camera, `landmarks.npy` is missing, or fewer than 264 landmarks were found. `"auto"` then falls into the Gabor bob builder. That builder places a forced side part at +36 mm (`detect_gabor_part_and_sweep` returns its default 0.036) and about 14K card triangles. There is no "no hair" outcome, and the report does not say whether the archetype was measured or fell back.
- evidence: I read hair_fit.py lines 181-231 in full. `build_gabor_conformed_hair_cards` never returns an empty mesh. `ARCHETYPE_NAMES` has no `none`.
- fix:
  1. When the scalp hair-mask area is below a small fraction of the `head_silhouette.png` area, set `chosen_arch="none"`.
  2. On `"none"`, call `apply_hair.py` with a new cfg key `"no_hair": true`. It should skip creating `moppet_hair_cards`/`moppet_hair_cap` but still export `character_final.glb`/`.blend`. Keep the export: `pipeline.py:145` runs hygiene only when `character_final.blend` exists.
  3. If detection failed for missing inputs rather than a small mask, log a warning and write `"archetype_source": "fallback"` into `hair_report.json`.
  4. Accept `"none"` as an explicit `HairParams.archetype`.
- impact: no phantom bob on bald or short-shaved characters, and about 14K fewer triangles for them.
- verify: add a unit test that calls `run_hair_stage`'s selection logic with an all-zero `hair.png` and expects `"none"`. On a bald subject, compare the front/profile `head_silhouette` IoU in `05_eval` before and after.
- risk: very sparse or very light hair masks could fall under the threshold. Make the threshold relative to silhouette area, not an absolute pixel count.

### HAIR-2. Auto archetype selection never picks medium hair; mid-length hair gets a bob clamped at 28.5 cm; archetypes ignore the detected part
- category: quality-limit
- severity: P1
- confidence: high
- location: `src/moppet/stages/hair_fit.py:211-216`; `hair_gabor_conformed.py:233-235` (measure_reference_hair_envelope), `:424-427` (build_gabor_conformed_hair_cards); `hair_archetypes.py:414,442,456` (generate_hair_archetype cfg)
- anchor:
  ```
  if len_ratio < 0.42:
      chosen_arch = "short_textured_crop"
  elif len_ratio > 1.38:
      chosen_arch = "long_straight"
  else:
      chosen_arch = "gabor_pixal3d_bob"
  ```
  ```
  bob_drop = float(np.clip((v_bob_bot - v_skull_top) * m_per_px, 0.175, 0.285))
  ```
- problem:
  - `medium_layered_wave` (`drop_z` 0.31) is unreachable from `auto`.
  - A ratio above 1.38 (hair ending about 4-5 cm below the chin) goes straight to `long_straight` with a 0.42 m drop, so shoulder-length hair becomes past-shoulder hair.
  - Anything in between becomes the Vela bob. Its length is clamped twice: `bob_drop` to [0.175, 0.285] m, and `z_vol_bot` to `[z_top-0.28, z_top-0.17]` at line 427.
  - `generate_hair_archetype` uses hard-coded `part_x` values (+28/+8/+18/+22 mm) plus the offset, and never calls `detect_gabor_part_and_sweep`.
- evidence: I read all three functions. A grep for `medium_layered_wave` finds it only in the cfg dict and `ARCHETYPE_NAMES`.
- fix:
  1. Use the hair drop in metres that `measure_reference_hair_envelope` already computes (`v_bob_bot - v_skull_top` × `m_per_px`). Return it unclamped as `env["drop_m"]`.
  2. In `run_hair_stage`, choose short / bob / medium / long from that drop.
  3. Pass `length_scale = measured_drop / cfg["drop_z"]` (clipped to the `HairParams` bounds) into `generate_hair_archetype`.
  4. Pass `part_x` from `detect_gabor_part_and_sweep` into `generate_hair_archetype` in place of the cfg constant.
  5. Widen the bob clamps to cover the bob range only, and route anything longer away from the bob builder.
- impact: correct hair length and part position for every subject who is not a chin-length bob.
- verify: run on at least two subjects with non-bob hair. Compare front/three-quarter/profile `head_silhouette` IoU in `05_eval/metrics.json` and the `hair_report.json` archetype. This changes geometry by design.
- risk: thresholds in metres depend on a correct `m_per_px`, which depends on the camera solve. Keep the old ratio rule as a fallback when no camera is available.

### HAIR-3. Part-line smoothing is a no-op because the GaussianBlur kernel size is transposed; a centre part is also forced to a +36 mm side part
- category: bug
- severity: P2
- confidence: high. OpenCV's `ksize` is (width, height).
- location: `src/moppet/stages/hair_gabor_conformed.py:152-156` (detect_gabor_part_and_sweep); `:410-414` (build_gabor_conformed_hair_cards)
- anchor:
  ```
  col_score = cv2.GaussianBlur(col_score.reshape(1, -1).astype(np.float32), (1, 31), 7.0).ravel()
  ...
  part_u = float(x0 + int(np.argmax(col_score[x0:x1])))
  ```
  ```
  if abs(part_x) < 0.018:
      part_x = 0.036
  ```
- problem: `col_score` is a 1×W row. A (1, 31) kernel has width 1, so there is no horizontal smoothing, and blurring 31 rows of a 1-row image is the identity. `argmax` therefore picks one noisy column of `|d tx/dx|·coherence`, so the part position jumps with strand texture. After that, any `|part_x| < 18 mm` is overwritten to +36 mm, and line 164 forces at least ±36 mm whenever the mass check disagrees. A real centre part cannot come out.
- evidence: I read the function. The only producer of `part_score` is `ingest.py:91-92` (a Sobel of `tx` times coherence), which is high-frequency.
- fix:
  1. Change the kernel to `(31, 1)`, or use `cv2.GaussianBlur(col_score[None, :], (0, 0), sigmaX=7.0)`.
  2. Replace the forced 0.036 with a confidence rule: if the smoothed peak is not clearly above the median column score, report a centre part (`part_x≈0`) and let the builder use symmetric bangs.
  3. At minimum, log when the override fires.
- impact: stable, subject-driven part position, which drives every Group 1/2 card root and the sweep direction.
- verify: add a unit test with a synthetic `part_score` that has one smooth ridge plus noise and assert `part_u` lands on the ridge. On real runs, compare `[smart_hair] part_x=` logs and front silhouette IoU. Geometry changes.
- risk: the bob builder assumes a side part (`sweep_sign`). With `part_x≈0` the bangs still sweep to one side, so check that case visually.

### HAIR-4. The default visual hull is carved with occluded semantic hair masks and out-of-frame pixels count as empty, so back-of-head and lower hair are carved away
- category: quality-limit
- severity: P1
- confidence: medium-high. I did not check which views `cameras.json` holds for a typical run; front and three-quarter views are enough to cause it.
- location: `src/moppet/stages/hair_volume.py:62-100` (carve_multiview_hair_volume_points)
- anchor:
  ```
  in_b = (z > 0.05) & (u >= 0) & (u < iw) & (v >= 0) & (v < ih)
  inside_mask = np.zeros(len(pts), dtype=bool)
  inside_mask[in_b] = hm[v[in_b], u[in_b]] > 100
  occ &= inside_mask
  ```
- problem:
  - `hair.png` labels only visible hair pixels. In the front view, every voxel behind the face (the occiput column at face height) projects onto skin pixels and is removed.
  - Voxels that project outside any image (long hair below a head crop) are also removed.
  - The surviving hull is C-shaped, and its inner boundary sits against the face-shadow cylinder. Those points feed `conform_to_volume_soft` (pull weight up to 0.32), the `z_vol_bot` 4th percentile, and the archetype TPS targets (`tps_cage_wrap_hair` snaps controls up to 6 cm to the nearest hull point).
  - This is the default path whenever no `coarse_target_mesh` is set.
- evidence: I read the function. The splat code in the same package works around the same problem: `hair_gaussian_splats.py:667-668` counts head-occluded voxels as votes (`good_v = ii[hm_val | occl]`).
- fix:
  1. Carve with `head_silhouette.png`, which covers hair, skin and face.
  2. Treat `~in_b` as unknown: set `inside_mask[~in_b] = True`.
  3. Drop voxels inside or within about 3 mm of the fitted head (cKDTree on `head_verts` plus the radial test, as at `hair_gaussian_splats.py:640-643`).
  4. Require at least one view where the voxel projects onto `hair.png`.
  5. Return only outer-surface voxels.
- impact: a hull that actually contains back and lower hair, so cards stop being pulled inward behind the head.
- verify: dump `vol_pts` before and after for one subject, and check the occiput is present (max Y of points near eye height). Compare profile/back silhouette IoU. Results change.
- risk: a head silhouette that includes the neck or shoulders adds non-hair volume low down. Keep the hair-vote requirement and the `z` lower bound.

### HAIR-5. Ingest writes a full-resolution Gabor tangent field and coherence map for every hair view, but only one front view's `part_score` is ever read (`gabor_hair.npz`: 1,556 copies, 6.9 GB)
- category: waste-disk
- severity: P1
- confidence: high
- location: producer `src/moppet/stages/ingest.py:516-522`; only reachable consumer `src/moppet/stages/hair_gabor_conformed.py:149-151`
- anchor:
  ```
  if (masks["hair"] > 127).sum() > 250 and kind not in ("eye_closeup",):
      tangent, coh, part_score = compute_gabor_orientation_field(img_rgb, masks["hair"] / 255.0)
      ...
      np.savez_compressed(gabor_file, tangent=tangent, coherence=coh, part_score=part_score)
  ```
- problem: Every view with hair runs 72 full-resolution `filter2D` passes (36 orientations × 2 scales) and stores `tangent` (H×W×2 float32). `tangent` is not masked, so it is dense noise that compresses badly. The npz also stores `coherence` and `part_score`. Reachable code reads only `part_score` of the single front camera chosen by `detect_gabor_part_and_sweep`. `tangent` is read only by the unreachable `hair_3dgstrands.py:334`, and that function never uses it. `coherence` is read by nothing; strands asks for the key `"confidence"`. `IngestAudit.gabor_path` (`schema.py:104`) is read by nothing.
- evidence: Grep for `gabor_hair|part_score|"tangent"|gabor_path` across src/blender/eval/web: only these sites.
- fix:
  1. In ingest, compute the Gabor field only for `kind == "front"` views.
  2. Save only `part_score`, multiplied by the hair mask so it compresses well.
  3. Drop `tangent` and `coherence` (or keep them behind a flag that the strands path would set if it is wired).
  4. Leave `detect_gabor_part_and_sweep` unchanged.
- impact: about 90% less ingest Gabor time (front only, typically 1-2 of 8+ views). The npz shrinks from about 4.4 MB to a few hundred KB, which on the measured corpus saves most of the 6.9 GB.
- verify: run ingest + hair on one subject and confirm `[smart_hair] part_x=` is identical before and after. Results do not change.
- risk: none for reachable code. If `hair_3dgstrands` is later wired and made to use tangents, it needs the flag.

### HAIR-6. The scalp-rooted strand engine and its Blender/Alembic exporters have no caller, and several other hair functions and params are dead
- category: dead-code
- severity: P2
- confidence: high. I did not search folders outside src/blender/eval/tests/web, so an ad-hoc script in another folder may call them.
- location: `src/moppet/stages/hair_3dgstrands.py` (whole module); `blender/apply_hair_3dgstrands.py`; `blender/export_groom_abc.py` + `src/moppet/export/lod_baker.py:502-558` (export_hair_groom_abc); `hair_fit.py:32-76` (score_archetype_multiview_iou) and `:182,377` (`iou_scores` always `{}`); `hair_archetypes.py:359-383` (_build_recessed_scalp_cap), `:880-1080` (modular elements, tests only); `schema.py:230,245,256` (`mode` values other than `gaussian_splats`, `scalp_root_blend`, `export_groom_curves`)
- anchor:
  ```
  "archetype_iou_scores": iou_scores,
  ```
  ```
  export_groom_curves: bool = False
  ```
- problem: The project log says strands superseded splats, yet the pipeline wires only the splat mode. `HairParams.export_groom_curves` and `export_hair_groom_abc` exist but are never connected. `hair_report.json` always reports an empty `archetype_iou_scores`. `mode="ovoxel_fallback"`, `"auto"` and `"archetype_cage"` behave identically. `export_groom_abc.py:38-51` sets about 924K points one at a time in Python (should be `foreach_set`).
- evidence: Grep for `hair_3dgstrands|grow_scalp_rooted_bob_strands|strands_to_locked_gaussians|apply_hair_3dgstrands|export_groom_abc|export_hair_groom_abc|score_archetype_multiview_iou|compose_modular_hair|generate_modular_hair_element|_build_recessed_scalp_cap|scalp_root_blend|export_groom_curves` across src/blender/eval/tests/web. Hits are only definitions, `tests/unit/test_hair_3dgstrands.py` (which tests `_rotmat_to_quat_wxyz` only), and `test_audit_addenda_and_integration.py`.
- fix: The owner should decide between two options.
  - (a) Wire it: add `mode="strands"` in `run_hair_stage` that calls `extract_full_hair_shell` → `grow_scalp_rooted_bob_strands` → `strands_to_locked_gaussians_and_bake_sh`, plus a Blender step. When `export_groom_curves` is set, call `export_hair_groom_abc`. Fix HAIR-7 first.
  - (b) Move these modules to an `experimental/` package outside `src/moppet`.

  In both cases:
  - delete `score_archetype_multiview_iou` and the `archetype_iou_scores` key, or actually call it;
  - delete `_build_recessed_scalp_cap` and `scalp_root_blend`;
  - collapse `HairParams.mode` to the values that do something.
- impact: about 2,000 fewer lines to maintain, and the recipe no longer exposes knobs that do nothing.
- verify: the full `pytest tests/unit/` passes after updating or removing `test_hair_3dgstrands.py` and the modular-element test.
- risk: external scripts that import these modules break. Grep the repo root's scripts before deleting.

### HAIR-7. Inside the strand engine: SH-1 is computed then discarded, Gabor fields are loaded and never used, the confidence key is wrong, and everything is hard-coded to Vela
- category: bug
- severity: P2 (the path is unreachable today; P1 if wired)
- confidence: high
- location: `src/moppet/stages/hair_3dgstrands.py:322-336`, `:724`, `:775`, `:798`, `:804`, `:668-678`, `:760-762`, `:793-794`; `blender/apply_hair_3dgstrands.py:176-187`, `:219`, `:281`
- anchor:
  ```
  sh1_num = np.zeros((M, 3, 3), dtype=np.float64)  # (M, 3_dir, 3_rgb)
  ...
  sh1 = np.clip(sh1_num / (rgb_den[:, None, None] + 12.0), -0.18, 0.18).astype(np.float32)
  ...
  save_3dgs_ply(ply_path, mids.astype(np.float32), seg_rgb, opac_logit, log_scales, quats)
  ```
- problem:
  - `sh1` is never written: `save_3dgs_ply` has no `f_rest` properties. The 66 MB float64 `sh1_num` and its per-view accumulation over 76 views are wasted, and the PLY lacks the view-dependent term the docstring promises.
  - `gabor_views`, with full-resolution `tangent` arrays, is built and never referenced, so growth is not steered by Gabor flow.
  - The npz key is `coherence`, but the code asks for `"confidence"`.
  - View files and names are hard-coded (`03-01-front-head.png` etc.; `cameras["03-01-front-head"]` raises KeyError on other subjects).
  - The colour gate drops any pixel with luminance ≤ 0.44 or blue > red (`warm = ... & (lum > 0.44)`), so dark-haired subjects get prior colour only. A fixed `[1.06, 1.00, 0.92]` "champagne blonde" multiplier is applied to every subject.
  - In the Blender script, a failed Alembic export is swallowed ("Alembic note"). The script assumes the head is above `z > 1.44` m and writes `vela_v2_hero_closeup.jpg`.
- evidence: Grep for `gabor_views|sh1\b` in the file. `ingest.py:521` writes `coherence`.
- fix:
  1. Either write SH-1 as `f_rest_0..8` in `save_3dgs_ply` (3DGS ordering: 3 coefficients per channel), or delete `sh1_num` and its loop.
  2. Delete the `gabor_views` block, or use `tangent` in the growth `target_dir`.
  3. Use the `coherence` key.
  4. Choose views by `cam["kind"]` from `cameras.json`/audit, not by filename.
  5. Replace the warm/luminance gate with the ingest `hair.png` mask only, and drop the fixed multiplier.
  6. Make the Alembic failure raise, or record it in the output JSON.
  7. Derive the head region from the head-weighted vertices, not `z > 1.44`.
- impact: if wired, correct colours for any hair colour, and about 66 MB less peak RAM.
- verify: unit-test `save_3dgs_ply` round trip with `f_rest`. Run on a dark-haired subject and check `hair_strands.npz` colours against the reference.
- risk: adding `f_rest` raises the PLY size by 36 bytes per Gaussian (about +33 MB at 924K).

### HAIR-8. `mode="gaussian_splats"` is Vela-only, crashes on any other subject after the card build, and its output is consumed by nothing
- category: bug
- severity: P2 (flag only)
- confidence: high
- location: `src/moppet/stages/hair_fit.py:363-372`; `hair_gaussian_splats.py:63-66`, `:521`, `:690`, `:745`, `:115-118`, `:764`, `:929`
- anchor:
  ```
  fc = cams["03-01-front-head"]
  ```
  ```
  arc1 = sorted(wdir.glob("vela_h3_arc1_0_90_*.png"))
  ```
- problem:
  - It runs after `apply_hair.py` has already written the GLB.
  - `cams["03-01-front-head"]` raises KeyError for any other view naming. With non-`vela_h3_*` frames, `orb_frames` is empty and `rng.choice(orb_idxs, size=2)` raises ValueError. An empty carve makes `rng.choice(0, ...)` raise.
  - The exception escapes `run_hair_stage` before `hair_report.json` is written, so the stage fails after doing all the card work.
  - The hair mask and losses assume warm blonde hair and lavender skin (`(b > 0.6) & (L > 90)`, `l_warm`), and `__main__` hard-codes a user path.
  - The outputs (`04_hair_3dgs/hair_splats.ply`, rig json) are read by nothing in src/eval/web.
  - It also imports `rasterize_zbuffer_np` (line 36) without using it, and carries its own per-triangle Python `fillConvexPoly` painter's z-buffer (`_rasterize_head_depth_exact`, lines 455-482), a duplicate of `diff_raster.rasterize_zbuffer_np`.
- evidence: I read the module. Grep for `hair_splats|04_hair_3dgs` finds only this file.
- fix: Remove `"gaussian_splats"` from `HairParams.mode` and the call at hair_fit.py:363-372, since the approach is superseded. If `hair_3dgstrands` is kept, move the five helpers it imports (`_rasterize_head_depth_exact`, `align_orbital_camera`, `collect_dense_orbital_frames`, `extract_fg_and_hair_mask`, `save_3dgs_ply`) into a torch-free module. Importing `hair_3dgstrands` currently pulls in torch through this module. Replace `_rasterize_head_depth_exact` with `rasterize_zbuffer_np(...)[2]`.
- impact: no crash path left in the stage. Removes about 900 lines and a duplicate rasteriser.
- verify: `python -m moppet.cli build <run> --from hair --to hair` with the default recipe produces identical outputs. Grep shows no remaining import of `hair_gaussian_splats`.
- risk: anyone using the splat mode on Vela loses it. Archive the module if needed.

### HAIR-9. The TRELLIS branch returns unaligned vertices in TRELLIS's own space and hides failures; the "supplied_mesh" branch can never run; isolated-hair PNGs are written every run
- category: bug
- severity: P2
- confidence: high
- location: `src/moppet/stages/hair_volume.py:112-134` (extract_target_hair_volume); caller `hair_fit.py:162-178`
- anchor:
  ```
  iso_paths = export_isolated_hair_views(list(cameras.values()), out_dir)

  if target_volume_mesh and Path(target_volume_mesh).exists():
  ...
          verts_t = mesh_out.vertices.detach().cpu().numpy().astype(np.float32)
          return verts_t, "trellis2_ovoxel"
  except Exception:
      pass
  ```
- problem:
  - TRELLIS outputs a mesh in its normalised canonical cube and frame. These vertices are returned as world-space hair points with no landmark or similarity alignment, so the conform/TPS steps pull cards toward meaningless points.
  - Every exception (including the `GpuGuard` `fail_fast` when ComfyUI holds VRAM) is silently swallowed. The pipeline is not cleared from VRAM.
  - The model loaded, `TRELLIS-image-large`, is TRELLIS v1.
  - `run_hair_stage` routes any existing `params.target_volume_mesh` to the Pixal3D branch (`p3d_path = params.target_volume_mesh or ...`), so the `supplied_mesh` branch is dead.
  - `export_isolated_hair_views` always writes a full-resolution RGBA PNG per camera to `04_hair/isolated_hair/`, but only TRELLIS (off by default) uses them.
- evidence: I read both functions. Grep for `isolated_hair` finds only hair_volume.py.
- fix:
  1. Call `export_isolated_hair_views` only inside `if use_trellis2:`.
  2. Delete the `supplied_mesh` branch.
  3. In the TRELLIS branch, either align the output (Umeyama to the head hull, or `align_target_head_by_landmarks`) or remove the branch.
  4. Log the exception and set `vol_source="trellis2_failed"`.
  5. After use, `del pipe; torch.cuda.empty_cache()`.
- impact: removes several full-resolution PNG writes per run (about 5-10 MB per view) and a silent wrong-geometry path.
- verify: run the default hair stage and confirm `04_hair/isolated_hair/` is gone and the outputs are unchanged.
- risk: none for default runs.

### HAIR-10. With a coarse target mesh, the hair stage launches Blender and MediaPipe again to find the same target's landmarks that stage 02 already found
- category: waste-time
- severity: P2
- confidence: high. I did not measure the Blender launch time.
- location: `src/moppet/stages/hair_fit.py:162-170`; `src/moppet/stages/nricp_wrap.py:145-164` (align_target_head_by_landmarks); first call `refine_face.py:1003`
- anchor:
  ```
  t_v, t_f = load_glb_positions_and_faces(p3d_path)
  t_v_aligned, _ = align_target_head_by_landmarks(p3d_path, t_v, t_f, verts, faces, lm_map, out_path)
  ```
- problem: `render_target_glb_front.py` (a Blender launch, 768 px render), `detect_mediapipe_landmarks_2d` and `project_2d_landmarks_to_barycentrics` depend only on the target GLB. Stage 02 already ran all three on the same `coarse_target_mesh`. Only the Umeyama step depends on the base vertices, which are now the fitted ones.
- evidence: nricp_wrap.py lines 145-178. hair_fit passes `pixal3d_head_glb=recipe.face.coarse_target_mesh` (`pipeline.py:132`).
- fix:
  1. In `align_target_head_by_landmarks`, cache `t_bary` (face_idx, bary, ray_hit) in `work_dir/_pixal3d_target_lm.npz`, keyed by the GLB path and mtime.
  2. Let hair_fit pass a `cache_dir=fit_dir` so it reuses the 02_face cache and recomputes only Umeyama with the fitted vertices.
  3. Note that stage 02 sanitises `landmark_map` but hair_fit loads the raw one. Use the same map in both.
- impact: one fewer Blender launch plus one MediaPipe pass per hair run when a target mesh is set.
- verify: the aligned `t_v_aligned` is bit-identical with and without the cache (assert in a test). Time the hair stage before and after.
- risk: a stale cache if the GLB changes. Key the cache on mtime and size.

### HAIR-11. The light-hair "blonde lift" in the atlas warms every light hair colour, including grey and white
- category: quality-limit
- severity: P2
- confidence: medium. I did not check how ingest derives `hair_mid_srgb`.
- location: `src/moppet/stages/hair_atlas.py:70-74` (bake_hair_strand_atlas)
- anchor:
  ```
  if float(np.mean(c_mid)) > 0.50:
      blonde_lift = np.array([1.10, 1.07, 1.01], dtype=np.float32)
      c_mid = np.clip(c_mid * blonde_lift, 0.04, 0.98)
      c_tip = np.clip(c_tip * blonde_lift, 0.05, 0.99)
  ```
- problem: Any subject whose mid colour averages above 0.5 (grey, white, ash or platinum, not just warm blonde) gets a red/yellow shift of up to 9 points in the shipped atlas. The comment ties it to AgX tone mapping, which is a renderer setting, not a property of the asset. The baked texture goes into the GLB, so every engine sees the shift.
- evidence: I read the atlas function. The palette values pass straight through from `audit.palette`.
- fix: Delete the block. If the AgX look needs compensating, do it in the render scripts or the viewer, not in the albedo. At most, gate it on the reference's measured warmth (Lab b* of the hair pixels) and log it.
- impact: hair albedo matches the measured reference colour for grey or ash subjects.
- verify: bake for `mid_srgb=(0.7,0.7,0.7)` and assert the atlas mean stays neutral. Compare front identity cosine and hair-region ΔE against the reference before and after. Colour changes for light-haired subjects.
- risk: warm blonde subjects may look slightly greyer under AgX in the Workbench renders.

### HAIR-12. Hair files that nothing reads: `hair_atlas_depth_ao.png`, and the card normals/tangents/root_tip/strand_id that are built and then dropped
- category: waste-disk
- severity: P3
- confidence: high for the PNG; medium for the normals (I did not check the Rust kernel's normal quality)
- location: `src/moppet/stages/hair_atlas.py:64,227,279,286,293`; `hair_archetypes.py:640-648,872-876`; `hair_gabor_conformed.py` → `_append_curved_card` (`hair_archetypes.py:151-155`); `hair_fit.py:272-284`
- anchor:
  ```
  depth_u8 = np.clip(depth_ao * 255.0, 0, 255).astype(np.uint8)
  ...
  Image.fromarray(depth_u8).save(p_dep)
  ```
- problem:
  - `depth_ao` is a full-size float32 buffer plus a 2-4K PNG. It is listed in the return dict, but neither `apply_hair.py` nor `patch_glb_moppet_materials` (which only gets `flow_id_rt`) reads it.
  - `generate_hair_archetype` concatenates `normals`, `tangents`, `root_tip` and `strand_id` from `build_hair_card_strips_fast`, but `run_hair_stage` saves only verts/faces/uvs/cap/AO. `_append_curved_card` discards `strip["normals"]` outright.
  - Blender then smooth-shades the cards with their own twisted geometric normals and ignores the outward normals the kernel computed for volume-like shading.
- evidence: Grep for `depth_ao|hair_atlas_depth` finds only hair_atlas.py. I read `apply_hair.py` in full: no custom normals.
- fix:
  1. Stop allocating and writing `depth_ao`, or wire it into `aux_images["hair_cards"]` if the web shader is meant to use it.
  2. Either save `normals` into `hair_cards.npz` and apply them in `apply_hair.py` (`me.normals_split_custom_set_from_vertices`), which also requires keeping `strip["normals"]` in `_append_curved_card`, or stop computing them.
- impact: one fewer PNG and about 16-64 MB less peak RAM in the atlas bake. Custom normals would improve how cards are lit.
- verify: hair stage outputs unchanged except the missing PNG. For custom normals, compare Workbench renders before and after; the shading change is visible.
- risk: custom normals change the hair look and need a visual check.

### HAIR-13. Front-view selection and projection code are duplicated with inconsistent rules, so length and part can be measured on different photos and masks are re-read
- category: duplication
- severity: P3
- confidence: high
- location: `hair_fit.py:185-190`; `hair_gabor_conformed.py:117-122`, `:192-197`, `:248-252`; projection blocks at `hair_fit.py:54-65`, `hair_gabor_conformed.py:71-79`, `hair_volume.py:73-81`, `hair_gaussian_splats.py:659-662,824-827`, `hair_3dgstrands.py:732-735`
- anchor:
  ```
  and not (n.lower().startswith("02-") or "body" in n.lower() or " - copy" in n.lower())
  ```
  vs
  ```
  and not (n.lower().startswith(("02-", "04-", "05-", "06-")) or "copy" in n.lower())
  ```
- problem: Three front-camera pickers use different exclusion lists. All of them prefer names starting with `03-`, which is one subject's file naming. The length ratio (hair_fit) can therefore come from a different front photo than the part and envelope (gabor_conformed). The same front `hair.png` is decoded at least three times per run. `_estimate_skull_ellipsoid` runs three times. K/R/t projection with `np.rint` is copy-pasted about 8 times.
- evidence: I read all the listed sites.
- fix:
  1. Add `pick_front_camera(cameras)` and `project_points(K, R, t, pts) -> (u, v, z)` in one shared module, with a single exclusion rule driven by `kind` and the audit's view role (not filename prefixes).
  2. Select once in `run_hair_stage` and pass the chosen camera and its decoded mask into `detect_gabor_part_and_sweep` and `measure_reference_hair_envelope`.
- impact: consistent measurements and fewer image decodes. Small time gain.
- verify: on the Vela run, the selected view name is logged once and the measurements are identical to the current ones (same view chosen).
- risk: on subjects where the old pickers disagreed, results change by design. Compare silhouette IoU.

### HAIR-14. The Gabor bob builder hard-codes one haircut's geometry (Vela)
- category: quality-limit
- severity: P2
- confidence: high
- location: `src/moppet/stages/hair_gabor_conformed.py:181-189` (env defaults), `:233-235`, `:427`, `:503-806` (card counts and angles); `hair_archetypes.py:412-469`
- anchor:
  ```
  "bob_end_z": z_top - 0.228,  # chin-length bob bottom height
  ...
  target_az = part_side * (1.36 + 0.68 * u_p + rng.uniform(-0.07, 0.07))
  ```
- problem:
  - Every default mid-length subject gets the same 316 cards: 68 sweeping bang ribbons to one side, 48 ear-tuck ribbons, 152 back cards and a turned-under hem.
  - Only five scalars come from the reference (hairline elevation, crown loft, two widths, back loft) plus a clamped length.
  - Ear-tuck heights are fixed offsets from the ellipsoid centre (`center[2] - 0.016`, 0.036 band), not ear landmarks.
  - Card counts do not scale with head size or with the character's role, against the hero budget of 80-150K for the whole character.
- evidence: I read the whole builder.
- fix: Treat it as one archetype (`side_swept_bob`) chosen only when the measured drop and part asymmetry match (see HAIR-2/3), not as the catch-all. Take ear heights from landmark-derived 3D points: the `landmark_map` barycentrics are already used in `hair_3dgstrands.py:286-288`. Expose a `card_density` scale tied to the role or LOD.
- impact: fewer wrong haircuts on subjects who do not have a side-swept bob.
- verify: run at least three subjects with different haircuts and compare silhouette IoU and the `lit_review` renders.
- risk: geometry changes for the current subject. Keep Vela as a regression case.

## Checked and found sound
- Triangle gate: Gabor cards come to about 13.5K triangles (f = 4·sn−6 per card) plus an 800-triangle cap; archetypes about 12K plus a 2.2K shell. `score.py:301` counts every GLB mesh with "hair" in its name. Hair curves never enter the GLB. Default paths cannot exceed the 35K gate.
- `_append_curved_card` AO indexing: `np.repeat(t,3)[:n_v]` with 3·sn−2 vertices per card maps the single tip vertex to `t[-1]` correctly.
- Scalp patch and shell UVs (v 0.90 at the crown, 0.03 at the hairline) line up with the opaque atlas (`rt_grad` = row/h, root at top): opaque crown, faded hairline.
- `measure_reference_hair_envelope` profile back-loft sign matches the OpenCV camera convention (in profile_right, image +u points to world −Y, the front).
- `_rotmat_to_quat_wxyz`: the basis [d, n, b=d×n] is right-handed, and the branch formulas are standard.
- sRGB handling is consistent: atlas PNGs are loaded as sRGB, normal maps as Non-Color, and strand colours are converted to linear before the FLOAT_COLOR attribute.
- The splat recycle and evaluation passes run under `torch.no_grad()`, so no autograd graph is held at inference.
- `apply_hair.py` parents without `matrix_parent_inverse`, the same pattern as `build_eyes_hd.py`/`build_lashes_brows.py`. This is correct as long as the armature object has an identity transform. I did not check whether `apply_hair.py`'s Mix-multiply nodes (factor 0.85 and 0.28) are recognised by the glTF exporter for base-colour texture export.

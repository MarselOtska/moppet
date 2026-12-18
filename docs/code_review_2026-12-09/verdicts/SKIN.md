# Verdicts: SKIN

> **Validator verdicts (2026-12-09)** on `../findings/SKIN.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

SKIN-1 — CONFIRMED — severity P1 (reviewer said P0)
evidence: src/moppet/stages/bake_skin_pbr.py:893-894 `reps = max(1, tex_size // 512) * 8` / `tiled_pore = np.tile(pore_tile, (reps, reps, 1))[:tex_size, :tex_size]`
correction: The arithmetic and the fix are both right: the `*8` is redundant and ceil-division gives identical output. Severity is overstated. Your measured runs finished 4096² bakes, so the default path works; it just allocates about 12 GiB. Only 8K is blocked. At 1024 the waste is 0.75 GiB, not 0.8. The alternative fancy-index path skips the Rust RNM, so it may not be bit-identical; keep the `rnm_blend` call with the small tile if the SHA check matters. `rnm_blend_fast` also makes an extra 201 MB contiguous copy of the view.

SKIN-2 — PARTLY — severity P2 (reviewer said P1)
evidence: bake_skin_pbr.py:292,301,303 `pts_cam = (uv_pos.astype(np.float64) @ R.T) + t[None, None, :]` … `ndotv = np.sum(uv_norm.astype(np.float64) * view_dir, axis=-1)`
correction: 403 MB per (4096²,3) float64 array is correct. The memory is transient per view and not cumulative, so this is P2. The fix as written fails: cv2.remap asserts that map and dst dimensions are below SHRT_MAX (32767), so a (1, M) map with millions of texels throws. Pack the texels into a (ceil(M/4096), 4096) map instead. The "about 3x" saving depends on the uv_valid fraction, which nobody measured (`uv_valid.mean()`).

SKIN-3 — PARTLY — severity P2 (reviewer said P1)
evidence: bake_skin_pbr.py:493 `fill_small = diff_small * fade_s[..., None] + skin_med[None, None, :] * (1.0 - fade_s[..., None])`; uv_inpaint.py:385 `blend_w = np.where(vm > 0.5, blend_w, 0.0)`
correction: The mechanism is right and does not depend on the backend: blend_w=0 outside vm, so even the Rust path returns black there. The visible body impact depends on where the MPFB2 body islands sit relative to the head island. That needs a run: plot luminance against UV distance on a real atlas. The dilation inside the inpaint is 8 px at work_s (about 16 texels at 4K). The fix works.

SKIN-4 — PARTLY — severity P3 (reviewer said P2)
evidence: hair_fit.py:353-358 embeds only `aux_images["skin"]["sss_thickness"]`/`["micro_normal"]`; moppet-materials.js:89 `uHasZoneMask = { value: zoneMaskMap ? 1.0 : 0.0 }`
correction: The double roughness multiply can only happen when someone views 03_skin/skin_baked.glb with extras present. The 04_hair GLB has no zone mask, and the final GLB has no extras, so no shader upgrade runs. The bake applies the multiplier only through its 25 % `zoned_rough` share. The aliasing claim is unfounded: micro_normal is a separate mipmapped RepeatWrapping texture with a distance fade. The doubled pores are real on the 04_hair GLB in the viewer.

SKIN-5 — PARTLY — severity P2 (reviewer said P2)
evidence: apply_skin_pbr.py:147,175 `if cfg.get("iris_albedo"):` … `bsdf_c.inputs["Alpha"].default_value = 0.0`
correction: The Blender alpha-0 overrides run only when an eye close-up exists. Otherwise the cornea keeps alpha 0.015 BLEND from build_eyes_hd.py:250, which is still invisible under the measured MASK. The shadow only rotates if the armature has eye_l/eye_r; otherwise _skin_rigid_to_bone falls back to "head". The "shadow twice" in the web shader applies only to intermediate GLBs. Fix problems: an occlusion alpha of 0.3 is still discarded under MASK (cutoff 0.5), so it must also export as BLEND. A transmission cornea with white base and alpha 1 renders as an opaque white dome in any renderer without KHR_materials_transmission (check Jolteon).

SKIN-6 — PARTLY — severity P2 (reviewer said P2)
evidence: bake_skin_pbr.py:687-688 `return lo.startswith(("02-", "04-", "05-", "06-")) or any(` `t in lo for t in (... "eye", ...))`; :975 `if v.kind == "eye_closeup"`
correction: The front-view exclusion by name, the dropped colour matching and the unused `ipd_px`/`r_up_idx`/`l_up_idx` are all confirmed. Camera keys are view stems: refine_face.py:1148 `solved_cameras[rv.name]`. One correction: the eye close-up is chosen by `kind == "eye_closeup"` first; the "06-04"/"06-05" names are only an OR fallback.

SKIN-7 — PARTLY — severity P2 (reviewer said P2)
evidence: schema.py:226 `wrinkle_strength: float = Field(default=0.65, ge=0.0, le=1.5)`; pipeline.py:84 `setattr(recipe, section, sub.model_copy(update=updates))`
correction: The finding misses `wrinkle_strength`, which the bake never reads; only mcp_server.py:791 reports it. The `extra="forbid"` fix will not make a misspelt key fail. patch_recipe and init_recipe use model_copy, which skips validation, so the key just disappears on save and reload. Validation has to happen there instead. `eye_occlusion_opacity` already exists on MoppetMaterialExtras with default 0.34, and hygiene strips all extras, so it has no effect on the final GLB.

SKIN-8 — PARTLY — severity P3 (reviewer said P2)
evidence: blender/mesh_hygiene.py:337-338 `if me.shape_keys is not None:` `obj.shape_key_clear()` (called for eyebrow at :1744-1745)
correction: Eval hygiene clears the brow morphs and the lash morphs, so the final GLB does not carry "67 morphs" on the brows. The cost is base-stage time only, plus an invisible brow mesh (eyebrow MASK, alpha 0). The verify step "lash shape keys stay identical" can only be checked on 01_base or 03_skin outputs. The other claims are confirmed: the include_3d_brows default, the unconditional brow Alpha 0, `use_3d_brows` never set, the lash texture built when lashes are off, and the per-key Python loops.

SKIN-9 — PARTLY — severity P2 (reviewer said P2)
evidence: rust_ops.py:647-653 with base (0,0,1): `t[...,2]+=1`; `blended = t * (dot / t_z) - u` → equals detail; README.md:13 "RNM macro + CC0 micro-pore"
correction: The tile repeats 8× per axis at 4K and 4× at 2K. cavity_ao is not built from the noise alone: it also uses the zone cavity weight and an albedo luminance dip (skingen.py:516-519). The fix (high-passed Marigold normals) is a design proposal and needs a measurement.

SKIN-10 — PARTLY — severity P3 (reviewer said P2)
evidence: bake_skin_pbr.py:852 `alb_lin = np.clip((lum_lin + (alb_lin - lum_lin) * 1.24) * 0.84, 0.0, 1.0)`; :611 `* 1.45) * 0.56`
correction: `skin_med` is computed inside project_multiview_skin_uv, before the grade, so it does not inherit it. The filled texels and the harmonisation statistics do. The grade is a deliberate tuning against AgX renders, which makes this P3.

SKIN-11 — PARTLY — severity P2 (reviewer said P2)
evidence: bake_skin_pbr.py:586-589 `glare = (g_crop > 175)…` `cv2.dilate(glare, np.ones((11, 11), np.uint8))` `cv2.inpaint(…, 13, …)`
correction: An 11×11 kernel grows glare by 5 px, not 11 px (in the 512 crop). The resolution path is 512 → 343 px, as stated. Whether pale irises exceed 175 needs a pale-iris photo test. Step 5 (lines 592-595) also mirrors the top 32 % of the iris, a further loss the reviewer did not mention.

SKIN-12 — CONFIRMED — severity P2 (reviewer said P2)
evidence: bake_skin_pbr.py:162 `for fi in active_tris:`; diff_raster.py:96,104 `in_front = (f_z[:, 0] > 1e-3) & …` `for fi in valid_f:`
correction: Each triangle gets one meshgrid call (returning two arrays), not two meshgrids. The z-buffer has no back-face culling, so it loops over every triangle in front of the camera, not only front-facing ones; the loop is larger than the finding says.

SKIN-13 — CONFIRMED — severity P3 (reviewer said P3)
evidence: the only references are definitions, two test files and docs/cc5_port_plan.md, e.g. tests/unit/test_phase3_priors_sculpt_and_anim.py:75 `from moppet.skin.pbr_synth import synthesize_micro_pbr_from_albedo, upscale_skin_4x`
correction: none (docs/cc5_port_plan.md also names pbr_synth.py as Phase 3; update it if you delete the file).

SKIN-14 — CONFIRMED — severity P2 (reviewer said P2)
evidence: blender/build_base_hd.py:328,358 `mask_res = 512` … `r_px = 3`; bake_skin_pbr.py:677 `cv2.resize(m, (tex_size, tex_size), interpolation=cv2.INTER_LINEAR)`
correction: Each 7×7 stamp at 512 becomes 56×56 at 4K, reaching up to 28 texels from the polygon centroid; how far that is beyond the polygon edge depends on polygon size. Doing the fix needs a base re-run (no topology or UV change).

Additional
(a) SKIN-1 arithmetic: at 4096, reps=64. np.tile first builds an intermediate of (64, 786432) float32 = 201 MB, then the final array of shape (32768, 32768, 3) = 3.22e9 float32 = 12.88 GB (12.0 GiB). At 8192, reps=128: an intermediate of 805 MB, then (65536, 65536, 3) = 51.5 GB (48.0 GiB). The `[:tex,:tex]` slice is a view, so `tiled_pore` keeps the full buffer alive until run_bake_skin_pbr returns, through the Blender launch and the GLB patch; there is no `del`. `repeat` writes every page, so peak commit really is about 12.2 GiB at 4K. Since your 4096 runs finished, NumPy did not fail at 4K on this machine. At 8K, NumPy raises `_ArrayMemoryError` ("Unable to allocate 48.0 GiB") unless the commit limit is above about 49 GiB plus the rest of the bake.

(b) SKIN-4 call sites and what each embeds:
- bake_skin_pbr.py:1040 (03_skin/skin_baked.glb): sss_thickness, micro_normal, skin_zone_mask, cavity_ao.
- hair_fit.py:361 (04_hair GLB): skin gets sss_thickness and micro_normal only; hair_cards gets flow_id_rt.
- mpfb2/vitruvian adapters and refine_face.py:1701: extras only, no aux images.
- Eval hygiene strips all extras.
When the zone mask and cavity AO are absent, the shader sets `uHasZoneMask=0`, so `cbZoneRoughMult` stays 1.0 and roughness is untouched, and `uHasCavityAo=0`, so `cbCavityAo` is 1.0. The final GLB has no `userData.moppet`, so `upgradeMoppetMaterials` changes nothing. The double multiplication can therefore only happen when the 03_skin intermediate is opened in the web or Workbench viewer. Nothing in Workbench/src refers to 03_skin.

(c) SKIN-5: under MASK with the default cutoff of 0.5 and alpha 0 (or 0.015 without a close-up), a standard glTF viewer discards every cornea and eye_occlusion fragment, so both meshes draw nothing, specular included. The final GLB has no extras, so the Workbench does not substitute its cornea shader either. Any highlight comes only from the iris/sclera mesh's own specular. When a close-up exists that is roughness 0.14 with Specular IOR Level 0.02 (apply_skin_pbr.py:155-157), i.e. a faint, broad reflection; otherwise the build defaults apply (roughness 0.22). The upper-lid shadow comes only from the baked iris albedo.

(d) SKIN-7 fields:
- Read by the bake: texture_size, grazing_cutoff, visibility_eps_m, delight_strength, delight_blur_sigma_px, specular_suppress, front_lock_boost, pore_normal_strength, sss_strength, sss_tint_srgb, lip_roughness, tzone_roughness, cheek_roughness, eyeshadow_roughness, inpaint_backend (getattr), inpaint_detail_preserve (getattr), layers (getattr).
- Not read by the bake: brow_skin_suppression, blink_lid_blend, freckle_contrast, eyeshadow_strength, harmonize_body_oklab, harmonize_strength, sss_falloff_rgb (mcp_server reports it), wrinkle_strength (mcp_server reports it).
- Read with getattr but not fields: uv_dilate_iterations (:844, :936), body_albedo_path (:864), body_harmonize_strength (:876), body_harmonize_grain (:877), eye_occlusion_opacity (:1028).

(e) SKIN-3: before the fade, texels outside uv_valid hold 0 (black), except an 8-texel ring at work_s filled by uv_dilate inside inpaint_uv_regions. After the fade they hold `skin_med*(1-exp(-d/133))` at a work size of 2048, where d is the distance to the nearest cov_core texel: near-black next to the coverage, 63 % of skin_med at 133 px. Body-island texels are among them, because rasterize_uv_geometry only rasterises triangles with head_weight above 0.005 (:159-160). Body islands get their colour only from this fill, then the grade (:852), then the OKLab harmonize with blend_w=1 (uv_hw=0, so `(uv_hw < 0.08)` is 1). No body texture is ever loaded, because body_albedo_path is not a field.

Missed defects:
1. blender/mesh_hygiene.py:1746-1747 `elif "eyelash" in nm or "tearline" in nm:` `_clean_small_part(obj, weld_dist=1e-5)`. Problem: `_clean_small_part` clears all eyelash shape keys (:337-338), and the lashes are weighted only to "head" (build_lashes_brows.py:235-236), so in the final asset a blink closes the lids while the lashes stay put. Fix: re-bind the facial shape keys after cleaning, or skip the clear when the topology is unchanged.
2. src/moppet/pipeline.py:84 `setattr(recipe, section, sub.model_copy(update=updates))`. Problem: model_copy skips validation, so unknown keys vanish silently, and out-of-range values (e.g. texture_size 16384) are written to recipe.json, after which every load_recipe raises. Fix: `type(sub).model_validate({**sub.model_dump(), **updates})`.
3. skills/moppet-director/SKILL.md:27 "`brow_skin_suppression`, `sss_strength`". Problem: the skill tells the agent to tune `brow_skin_suppression`, which nothing reads, so refine cycles spent on it do nothing. Fix: remove it from the skill, or implement it in the bake.

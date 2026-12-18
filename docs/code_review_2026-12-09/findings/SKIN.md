# Findings: SKIN

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `SKIN` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/SKIN.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
`run_bake_skin_pbr` (src/moppet/stages/bake_skin_pbr.py) loads `02_face/face_fitted.npz` and `cameras.json`. It rasterises world position, normal and head weight into UV with a Python loop over head and neck triangles. For each selected head view it de-lights the photo (ratio against the Marigold IID albedo), builds a 512-px z-buffer, masks out the eye opening, then projects the view into UV with bilinear `cv2.remap` and blends views by weight (grazing angle, front-lock, z-test, masks). The holes are filled with the Rust or NumPy multiscale inpainter, the result gets an "AgX" chroma/exposure grade, and the body is harmonised in OKLab. It then builds the PBR maps and writes 6 PNGs in 8-bit, extracts an iris from an eye close-up, and makes one Blender launch (`apply_skin_pbr.py`: material wiring, `pack_all`, GLB export, .blend save) before `patch_glb_moppet_materials` embeds the extra maps.
Colour handling: photos are read as 8-bit sRGB into float32. De-lighting and the grade run in linear light. Projection, bilinear sampling and the multi-view blend run in sRGB (gamma-space averaging). Secondary views are colour-matched through 8-bit OpenCV Lab, a uint8 round trip (`_color_match_view_lab`); `skingen._srgb_to_cie_lab_f32` already does the same thing in float. Outputs are 8-bit sRGB PNG. Blender loads albedo and iris as sRGB and normal and roughness as Non-Color, which is what glTF expects.
Which maps come from the images: albedo, and 40 % of roughness (Marigold IID roughness). The normal, SSS-thickness, cavity and zone maps are procedural (zone ellipses plus a noise tile). There is no specular map; specular is a constant (Blender `Specular IOR Level` 0.36, web `specularIntensity` 0.48). An 8K bake is not feasible today (SKIN-1, SKIN-2).
Blender: one launch in this stage. `pack_all` copies every texture into `skin_baked.blend` on top of the PNGs and the GLB (P3 disk use; the hair stage opens that .blend from the same folder, so absolute paths would work). There is no mip or footprint filtering, which is acceptable because the photo's texel density on the head is at or below the atlas density.

## Findings

### SKIN-1. The pore-normal tiling allocates a 12 GiB array at 4K (48 GiB at 8K) to keep 4096x4096 texels
- category: waste-memory
- severity: P0 (an 8K bake, which the brief asks for and the schema allows with `le=8192`, cannot run; a 4K bake holds about 12 GiB of RAM)
- confidence: high. I did not measure peak resident memory.
- location: `src/moppet/stages/bake_skin_pbr.py:892-903` (run_bake_skin_pbr)
- anchor:
  ```
  reps = max(1, tex_size // 512) * 8
  tiled_pore = np.tile(pore_tile, (reps, reps, 1))[:tex_size, :tex_size]
  ```
- problem: with the default `texture_size=4096`, `reps = 8*8 = 64`, so `np.tile` builds a float32 array of shape (32768, 32768, 3), which is 12.0 GiB. The slice is only a view, so the whole buffer stays referenced by `tiled_pore` until the function returns, through the Blender launch. At 8192, `reps = 128` gives 48 GiB, so the bake fails with a MemoryError. At 1024 it still wastes 0.8 GiB. The extra `*8` changes nothing in the output: the crop keeps the first `tex_size` texels, which is the tile repeated `tex_size/512` times.
- evidence: `SkinParams.texture_size` defaults to 4096 (`schema.py:202`). `pore_tile` is 512x512x3 float32 (`generate_cc0_micro_pore_normal_tile(512)`).
- fix: `reps = -(-tex_size // 512)` (ceiling division). Better still, skip the tile and RNM call: with a flat base, `rnm_blend_fast` reduces to `normalize(lerp(flat, detail, w))`, so compute the normal directly from `pore_tile[np.arange(tex)%512][:, np.arange(tex)%512]`. Then `del tiled_pore`.
- impact: about 12 GiB less peak RAM at 4K and a few seconds less memory writing; makes 8K possible. The output is bit-identical.
- verify: the SHA of `skin_normal.png` is unchanged before and after; peak memory from `tracemalloc` or `psutil` around this step falls from about 12 GiB to under 0.5 GiB. Add a unit test at `tex_size=1024` comparing the old and new composition.
- risk: none.

### SKIN-2. The per-view projection computes float64 arrays over the whole atlas, though only head and neck texels are valid
- category: waste-memory
- severity: P1
- confidence: high. Exact peak not measured.
- location: `src/moppet/stages/bake_skin_pbr.py:291-312, 360-414` (project_multiview_skin_uv)
- anchor:
  ```
  pts_cam = (uv_pos.astype(np.float64) @ R.T) + t[None, None, :]
  ...
  view_dir = cam_pos[None, None, :] - uv_pos.astype(np.float64)
  ndotv = np.sum(uv_norm.astype(np.float64) * view_dir, axis=-1)
  ```
- problem: at 4K each (H,W,3) float64 array is 403 MB. Every view creates about six of them (two `uv_pos` casts, `pts_cam`, `proj`, `view_dir`, the `uv_norm` cast and its product), plus float64 `z`, `z_safe`, `ndotv` and `eff_cutoff`. That is roughly 2-2.5 GB of transient memory and about 16.7 M texels of arithmetic and remaps per view. `uv_valid` covers only the head and neck triangles (the comment at line 158 says about 30 % of triangles), so most of this work is on texels that are thrown away. At 8K it is four times as much.
- evidence: lines 292-312 compute over the full `(tex_h, tex_w)`; `weight` is zeroed outside `in_bounds = uv_valid & ...` only afterwards.
- fix: work in float32 throughout. Precompute once, before the view loop, `vidx = np.flatnonzero(uv_valid)` and the packed `P = uv_pos.reshape(-1,3)[vidx]` and `N`. Per view, compute `u, v, z, ndotv` only for those texels. `cv2.remap` accepts (1, M) maps, so the remaps can run on packed coordinates. Scatter into a full-size `weight` array only for the steps that need 2-D blurs (`front_lock_soft`, `z_vis_soft`, `w_blur`).
- impact: about 2 GB less peak memory per view at 4K and about 3x less arithmetic per view.
- verify: mean absolute difference of `skin_albedo.png` and `skin_roughness.png` before and after (expect under 0.5/255; float32 moves u and v by less than 1e-4 px); `uv_coverage_pct` unchanged; time the step.
- risk: the result changes by a float32 rounding amount; the blur steps still need 2-D layout.

### SKIN-3. The fill outside `uv_valid` blends skin colour toward black, and body harmonisation keeps the dark band
- category: bug
- severity: P1
- confidence: medium. The mechanism is certain from the code. I did not look at a rendered result or check where the MPFB2 body islands lie relative to the head island.
- location: `src/moppet/stages/bake_skin_pbr.py:472-499` (project_multiview_skin_uv) and `:859-884` (run_bake_skin_pbr)
- anchor:
  ```
  fill_small = diff_small * fade_s[..., None] + skin_med[None, None, :] * (1.0 - fade_s[..., None])
  ```
- problem: `covered` needs `uv_valid`, and `uv_valid` only covers triangles with `head_weight > 0.005`. Every other texel (body islands, the torso below the neck, gutters) is 0 in `baked_rgb`. `inpaint_uv_regions(..., valid_mask=small_val)` fills only inside the valid mask and returns `src` (black) elsewhere, apart from 8 px of `uv_dilate`. `fade_s = exp(-dist/(0.065*work_s))` is near 1 close to the coverage. So outside texels within about 130-400 px (at 2K working size) of the head coverage get `skin_med * (1 - fade)`: near-black next to the island, still 37 % dark at 133 px. In `run_bake_skin_pbr`, those texels fall in `body_only` with `blend_w = 1` (`uv_hw` is 0 there). `oklab_harmonize` is an affine mean/std transfer with gain clipped to 0.55-1.65, so the dark gradient survives into the final body albedo, and the gutter beyond the last 8-px `uv_dilate` stays dark for mip levels 3 and up.
- evidence: `rust_ops.uv_inpaint_multiscale` (NumPy path) locks `~valid` to the source (`lock = l_k | (~l_v)`), and `inpaint_uv_regions` blends with `blend_w = 0` outside `vm`. `oklab_harmonize` lines 298-303.
- fix: before the fade, `diff_small = np.where(small_val[..., None], diff_small, skin_med[None, None, :])`, so texels outside the valid mask fade to flat skin colour instead of black. Alternatively, apply `fade_s` only inside `small_val`.
- impact: removes a dark band on the body or torso texels nearest the head island and dark gutters at lower mips.
- verify: recompute `uv_valid` with `rasterize_uv_geometry`, then plot mean luminance of `skin_albedo.png` against distance (0-600 texels) outside `uv_valid`. Before the fix it should rise from dark; after, it should be flat at the body tone. Check the neck and shoulders close up with `lit_review.py`. Compare `body_harmonize_delta_e_after` in `skin_bake_report.json`.
- risk: body texels change colour. That is intended, but check the neck-to-torso transition.

### SKIN-4. The web skin shader applies the 10-zone roughness multiplier a second time on top of the baked map
- category: bug
- severity: P2
- confidence: high for roughness. For pores (second part) medium, because it may be an intended detail layer.
- location: `web/moppet-materials.js:134-139` (buildSkinMaterial) and `src/moppet/stages/bake_skin_pbr.py:912-923`
- anchor:
  ```
  cbZoneRoughMult = clamp(zSample.r * 2.0, 0.50, 1.55);
  roughnessFactor = clamp(roughnessFactor * cbZoneRoughMult, 0.14, 0.96);
  ```
- problem: `skin_roughness.png` already contains `0.25 * zoned_rough`, where `zoned_rough = base * skin_zone_rgba.R*2` (`synthesize_cavity_and_zone_roughness`), plus `0.35 * zone_target`. The shader multiplies by the same `R*2` again. Lips (mult 0.70) come out about 30 % glossier in the Workbench and web view than the baked map that Blender, FBX and USD use; the nose gets x0.76 and the cheeks x1.08. The GLB has no `roughnessFactor`, so it is 1.0 and the texel value is multiplied straight. Pores are similar: `skin_normal.png` already holds the 512-tile pores, and the shader adds `micro_normal` at 26 tiles per UV unit, about 157 texels per tile at 4K. That puts features at about 1.4 texels, which aliases.
- evidence: bake lines 912-923; shader lines 134-139 and 152-157; `micro_normal_scale = pore_normal_strength*0.5` at bake line 1014.
- fix: delete the `roughnessFactor *=` line, keeping `cbZoneRoughMult` for the oil clearcoat term. Make the same change in the Workbench copy (`Workbench/src/shell/moppet-materials.js`, named in README). Either drop the baked pores (`pore_weight = 0`) or drop the `micro_normal` aux. Do not keep both.
- impact: the web look matches Blender and the exported assets; less aliasing.
- verify: in the Workbench, sample the roughness on the lips and nose with and without the line and compare against the `skin_roughness.png` texel values.
- risk: the web look changes. Re-check with lit renders.

### SKIN-5. The cornea and eye-occlusion are made fully transparent in Blender and the GLB, and the lid shadow is baked into the iris texture, which rotates with the eye bones
- category: bug
- severity: P2
- confidence: high for the mechanism. I did not check how Jolteon handles glTF alpha.
- location: `blender/apply_skin_pbr.py:170-188`; `src/moppet/stages/bake_skin_pbr.py:632-637` (extract_deglared_iris); `blender/build_eyes_hd.py:279-283`
- anchor:
  ```
  bsdf_c.inputs["Roughness"].default_value = 0.005
  bsdf_c.inputs["Alpha"].default_value = 0.0
  ...
  lid_shadow = np.clip((-v - 0.05) / 0.36, 0.0, 1.0) ** 1.25
  out *= (1.0 - 0.62 * lid_shadow[..., None])
  ```
- problem: in a Principled BSDF, Alpha 0 makes the whole BSDF transparent, specular included. The comment promises a "pinpoint catchlight only", but the cornea renders nothing in Blender, in the exported GLB (`baseColorFactor` alpha 0) and so in `lit_review`, FBX and USD, so the eyes have no corneal highlight. The eye-occlusion mesh is likewise set to Alpha 0. Instead, the upper-lid shadow (62 %) and lower-lid shadow (20 %) are multiplied into `iris_albedo.png`. The iris mesh is skinned to `eye_l`/`eye_r` (build_eyes_hd 279-283; the bones exist per `build_base_hd.py:733`), so when the eyes look down or up the baked shadow rotates with them over the iris and sclera. In the web shader, eye occlusion is drawn at opacity 0.34, so the shadow is applied twice.
- evidence: the lines above; `web/moppet-materials.js:365-373` (occlusion opacity 0.34).
- fix: for the cornea, set Alpha 1, `Transmission Weight` 1, roughness about 0.01 and IOR 1.376 (exported as KHR_materials_transmission/ior). For the occlusion, keep Alpha about 0.3 so the shadow follows the head. Remove the `lid_shadow` and `bot_shadow` multiplies from `extract_deglared_iris`.
- impact: catchlights in every non-web render; a lid shadow that stays right under gaze animation.
- verify: `lit_review.py` close-up of the eyes before and after (catchlight visible); pose `eye_l` at -20 degrees pitch and check where the shadow sits.
- risk: transmission support differs between EEVEE, Jolteon and viewers, so check that the iris shows through the cornea in Jolteon.

### SKIN-6. Which views get baked depends on file names and pixel constants from one reference set, not on view kind and face size
- category: quality-limit
- severity: P2 (a subject whose front file name contains "eye" or starts with "02-"/"04-"/"05-"/"06-" gets no front view, so the eyes, lips and nose are entirely inpainted)
- confidence: high for the mechanism. I did not check `classify_view_kind` in full.
- location: `src/moppet/stages/bake_skin_pbr.py:685-714, 971-978` (run_bake_skin_pbr); `:329, 348-349, 356, 366` (project_multiview_skin_uv); `:786`
- anchor:
  ```
  return lo.startswith(("02-", "04-", "05-", "06-")) or any(
      t in lo for t in ("body", "standing", "leaving", " - copy", "eye", "iris", "hand", "palm", "nail", "teeth")
  ...
  if lo.startswith("03-"):
      prio += 10
  ```
- problem: camera names are the file stems (`ingest.py:578`). A front image named `front_eyes_open.png` or `04-front.jpg` is dropped. With no `front` view, front-lock texels get weight x(1 - front_lock_soft) from every other view (line 396) and are inpainted, and colour matching is skipped. Ties are broken by the "03-" prefix, and the eye close-up is found by "06-04"/"06-05". The image-space margins are fixed pixel counts whatever the face size: 7x7 foreground erosion, 9/13 hair dilation, 15 shirt dilation, 5x5 skin erosion, a 12-px specular background blur, and `delight_blur_sigma_px` 28. A 4K portrait and a 1K portrait therefore get a 4x different hair margin. `ipd_px` (line 786) is computed and never used, and `r_up_idx`/`l_up_idx` are unused too.
- evidence: Grep shows `ipd_px` used only at line 786; `_sample_palette` in ingest uses the same name prefixes.
- fix: select on `cam["kind"]` (already restricted to the 5 head kinds at 701-703) and on the audit view kind (`eye_closeup`, `body_*`, `expression`). Break duplicate-kind ties by method and by face size (the larger landmark IPD wins). Scale every pixel constant by `s = ipd_px / 300` (or the face-box width) with a floor of 1, computing `ipd_px` per view before building `img_valid`.
- impact: correct bakes for reference sets that use other names; consistent mask margins across photo resolutions.
- verify: copy a finished run's refs, strip the numeric prefixes, re-run `skin`, and check the same `(kind, image)` pairs in `proj_views`. `skin_albedo.png` should be identical when the scale factor is 1.
- risk: a view previously excluded only by name (for example an expression shot that ingest labels `front`) could be picked up. Keep a kind-based exclusion.

### SKIN-7. Recipe skin parameters are ignored or read under the wrong name
- category: bug
- severity: P2
- confidence: high
- location: `src/moppet/stages/bake_skin_pbr.py:863-878, 1005-1008`; `src/moppet/schema.py:209-224`
- anchor:
  ```
  strength=float(getattr(params, "body_harmonize_strength", 0.96)),
  preserve_grain=float(getattr(params, "body_harmonize_grain", 0.35)),
  ```
- problem: `SkinParams` defines `harmonize_strength` (0.92) and `harmonize_body_oklab`, but the bake reads `body_harmonize_strength`, which does not exist. That is always 0.96, and harmonisation cannot be turned off. `body_albedo_path`, `body_harmonize_grain`, `uv_dilate_iterations` and `eye_occlusion_opacity` are not fields either. The model has no `model_config`, so pydantic v2 drops unknown keys and every `getattr` returns its default. `brow_skin_suppression`, `blink_lid_blend`, `freckle_contrast` and `eyeshadow_strength` are read nowhere. The module docstring claims brow suppression and "blink-lid UV strip synthesis", but neither is implemented. `sss_falloff_rgb` is ignored by the bake (it uses `sss_tint_srgb`), while `mcp_server.py:787` reports `recipe.skin.sss_falloff_rgb`.
- evidence: Grep for each name across src, blender, eval and web: only `schema.py` defines them and nothing reads them; there is no `model_config` in schema.py.
- fix: read `params.harmonize_strength` and skip the harmonise block when `not params.harmonize_body_oklab`. Add the missing fields (`body_albedo_path`, `body_harmonize_grain`, `uv_dilate_iterations`) or remove the `getattr` calls. Make `params.sss_falloff_rgb` override `compute_chromatic_sss_falloff`. Delete or implement the four unused fields. Add `model_config = ConfigDict(extra="forbid")` to `SkinParams` so a misspelt key fails.
- impact: recipe and refine edits take effect.
- verify: a unit test that `harmonize_body_oklab=False` leaves body texels unchanged. With the default wired in, `body_harmonize_delta_e_after` changes (0.96 becomes 0.92), so compare it.
- risk: `extra="forbid"` can reject old recipes that contain unknown keys; grep the stored recipes first.

### SKIN-8. 3D brow cards are built with every face shape key bound by per-vertex Python loops, then always hidden
- category: waste-time
- severity: P2
- confidence: high
- location: `blender/build_lashes_brows.py:183-226` (_bind_shape_keys_by_nearest), `:250, 312-346`; `blender/apply_skin_pbr.py:199-211`; `web/moppet-materials.js:739-751`
- anchor:
  ```
  for kb in blocks:
      kb_co = np.array([v.co[:] for v in kb.data], dtype=np.float64)
  ...
  if "brow" in mlow or "tearline" in mlow:
  ```
- problem: `include_3d_brows` defaults to True (`schema.py:157`), so `01_base` builds brow cards and binds all 67 shape keys. `apply_skin_pbr.py` then unconditionally sets brow Alpha 0 with no texture, and the web shader hides brows unless `cfg.use_3d_brows === true`, which nothing ever sets. The brows are therefore invisible yet exported with their morphs in GLB, FBX and USD. `_bind_shape_keys_by_nearest` reads the whole base mesh with a Python list comprehension once per shape key (67 x the HD vertex count, for lashes and for brows), writes per vertex with `Vector(...)`, and builds a dense `(Ncard, Nsub, 3)` float64 distance tensor. `_create_lash_alpha_texture` also runs when `include_lashes` is False (line 250).
- evidence: Grep for `use_3d_brows` finds only the web read; Grep for `include_3d_brows` finds the schema and the two base builders.
- fix: default `include_3d_brows=False`, or make `apply_skin_pbr` and the web shader honour it (pass it through in the material extras). In `_bind_shape_keys_by_nearest`, use `kb.data.foreach_get("co", buf)` once per key (or only for the `nn_global` indices via a single foreach_get on the basis), `new_kb.data.foreach_set("co", ...)`, and `mathutils.kdtree` for the 4-NN. Move the lash texture inside `if include_lashes`.
- impact: removes an invisible mesh with 67 morphs from every export; cuts the per-key full-mesh Python loops in the base build to vectorised calls.
- verify: compare base-stage timing; check the GLB mesh list (no eyebrows mesh, or a visible one if enabled); lash shape keys stay identical (`allclose` on the key coordinates).
- risk: anything that indexes meshes by count; mesh hygiene has an "eyebrow" branch (`mesh_hygiene.py:1744`) that must tolerate the absence.

### SKIN-9. The skin normal map has no content from the images: it is a tiled procedural noise lerp, with no macro "RNM" layer
- category: quality-limit
- severity: P2
- confidence: high
- location: `src/moppet/stages/bake_skin_pbr.py:886-903`
- anchor:
  ```
  flat_n = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
  flat_n[..., 2] = 1.0
  skin_normal = rnm_blend(flat_n, tiled_pore, pore_weight)
  ```
- problem: the RNM base is a flat normal, so the blend reduces to `normalize(lerp(z, pore, w))`. `skin_normal.png` (about 8.3 MB of incompressible noise) is just the 512 tile repeated 8 times, weighted by smooth zone masks. There are no wrinkles, nasolabial or eyelid creases, and no subject-specific pores, although the brief asks for pore-level detail and README describes an "RNM macro" layer. Marigold normals for every head view are on disk (`cameras.json` carries `normal_path`) but this stage never loads them. `cavity_ao` is derived from this same noise.
- evidence: lines 886-903; `rust_ops.rnm_blend_fast` with base (0,0,1) gives `blended = detail`.
- fix: in `project_multiview_skin_uv`, also sample each view's Marigold normal with the same weights. Rotate it to world space with the camera R, express it in the per-texel tangent frame (build T and B from `tri_uvs` and `verts` in `rasterize_uv_geometry`), high-pass it against the interpolated mesh normal (subtract a blurred version so it does not fight the geometry), and use the result as the RNM base before adding the pores. This respects the constraints: one mesh, fixed UV.
- impact: subject-specific meso detail in the normal map.
- verify: eval Normal-Map Cosine before and after; `lit_review.py` close-ups under raking light.
- risk: Marigold runs at 768 px, so only meso-scale detail is real. Seams between views need the same feathering as the albedo.

### SKIN-10. A display-transform grade is baked into the de-lit albedo and the iris
- category: quality-limit
- severity: P2
- confidence: medium. It is deliberate tuning, but it contradicts "albedo with lighting removed".
- location: `src/moppet/stages/bake_skin_pbr.py:847-853` (run_bake_skin_pbr), `:608-612` (extract_deglared_iris)
- anchor:
  ```
  alb_lin = np.clip((lum_lin + (alb_lin - lum_lin) * 1.24) * 0.84, 0.0, 1.0)
  ```
- problem: every albedo texel gets +24 % chroma and is darkened to x0.84 in linear light; the iris gets x1.45 chroma and x0.56. The comment ties this to AgX/ACES, but glTF, Three.js, FBX and USD consumers do not use AgX. The asset is therefore darker and more saturated than the de-lit reference, and the `skin_med` and harmonisation statistics inherit the grade. The constants are fixed for every subject.
- evidence: the lines above; no parameter controls them.
- fix: move both into `SkinParams` (`albedo_chroma_gain=1.0`, `albedo_exposure=1.0`, plus iris equivalents) and apply any look in the viewer or render transform instead.
- impact: a physically meaningful albedo for every consumer.
- verify: compare the skin median of `skin_albedo.png` in the front cheek zone against `audit.palette.skin_median_srgb` (ΔE), and eval identity cosine, before and after.
- risk: Blender/AgX renders look paler until the view transform is adjusted. The owner has tuned against those renders.

### SKIN-11. Iris extraction wipes out light irises (fixed glare threshold 175) and drops resolution (512 intermediate, 343-px iris in a 1024 map)
- category: quality-limit
- severity: P2
- confidence: medium. I did not test with a pale-iris photo.
- location: `src/moppet/stages/bake_skin_pbr.py:582-589, 614-616` (extract_deglared_iris); `:981`
- anchor:
  ```
  glare = (g_crop > 175).astype(np.uint8) * 255
  if glare.any():
      glare = cv2.dilate(glare, np.ones((11, 11), np.uint8))
  ```
- problem: pale blue or grey iris fibres often have a grey value above 175. Every such pixel is grown by 11 px and Telea-inpainted with radius 13, smearing large parts of the iris. The pupil test `roi < 28` is also absolute. The crop is resampled to 512 and then to `round(1024*0.335) = 343` px, although README promises a 2K iris and close-up photos usually hold more pixels than that.
- evidence: lines above; the call uses `size=1024` (line 981).
- fix: detect glare relative to the iris annulus (for example `g > max(median + 3*MAD, p99)` and low saturation in HSV), and cap the glare area. Resize the crop straight to `iris_diam_px`, and call with `size=2048`.
- impact: correct light irises; about 2x linear iris resolution.
- verify: a unit test with a synthetic grey iris (values about 190 with a fibre pattern) whose fibre variance must survive; a close-up `lit_review` of the eyes.
- risk: a strong real catchlight may survive. Keep the pupil fill.

### SKIN-12. The UV geometry raster and every per-view z-buffer are Python per-triangle loops, re-run every bake on a fixed topology
- category: waste-time
- severity: P2
- confidence: high. Triangle count and seconds not measured.
- location: `src/moppet/stages/bake_skin_pbr.py:162-206` (rasterize_uv_geometry), `:806-808`; `src/moppet/stages/diff_raster.py:104` (rasterize_zbuffer_np)
- anchor:
  ```
  for fi in active_tris:
      x0, x1 = int(min_x[fi]), int(max_x[fi])
  ```
- problem: each head or neck triangle costs one Python iteration with two meshgrids and four fancy-index writes at 4K. The UV layout and topology are fixed, so the texel-to-(face, barycentric) map never changes between runs or refine cycles; only `verts` change. The z-buffer loops over every front-facing triangle of the full-body mesh for each view and also fills face and barycentric buffers that the bake discards.
- evidence: lines above; `rasterize_zbuffer_np` returns `(face_buf, bary_buf, depth_buf)`, and the bake keeps only `depth_buf`.
- fix: compute `face_id[H,W]` and `bary[H,W,3]` once per `(topology, tex_size)`, cache them (for example `01_base/uv_raster_<tex>.npz`, or in memory), and get `uv_pos`, `uv_norm` and `uv_hw` by vectorised gather-and-weight (this also serves SKIN-2's packed indices and SKIN-14). For the z-buffer, pass only faces above the shoulder line (head and neck plus potential occluders) and add a depth-only mode.
- impact: removes a per-run loop over tens of thousands of triangles plus about five full-mesh loops per bake.
- verify: `np.allclose` of `uv_pos`, `uv_norm` and `uv_hw` between the old and new paths; time the step.
- risk: the cache must be keyed on topology and tex_size.

### SKIN-13. `pbr_synth.py` and two skingen helpers are dead code that only tests use
- category: dead-code
- severity: P3
- confidence: high
- location: `src/moppet/skin/pbr_synth.py:1-237`; `src/moppet/skin/skingen.py:532-593` (sample_clean_skin_uv, apply_melanin_redness_curve)
- anchor:
  ```
  def synthesize_micro_pbr_from_albedo(
  ```
- problem: `upscale_skin_4x`, `synthesize_micro_pbr_from_albedo`, `save_displacement_16bit_png`, `sample_clean_skin_uv` and `apply_melanin_redness_curve` are never called by the pipeline. The bake comment (line 887) explicitly forbids albedo-derived normals, which is exactly what `synthesize_micro_pbr_from_albedo` makes.
- evidence: Grep for each name over src, blender, eval, tests and web: the only hits are definitions and `tests/unit/test_audit_addenda_and_integration.py` / `test_phase3_priors_sculpt_and_anim.py`.
- fix: delete them and their tests, or wire them in deliberately.
- impact: about 300 fewer lines to maintain.
- verify: `pytest tests/unit/` passes after removing the matching tests.
- risk: none at runtime.

### SKIN-14. The UV masks that drive the 4K bake (front-lock, cavity, eyelid and lip zones) are 512-px block splats upsampled 8x
- category: quality-limit
- severity: P2
- confidence: medium. The size of the visible effect is not measured. I also did not check the hard-coded 10-zone UV ellipses in `uv_inpaint.SKIN_ZONES` against the real MPFB2 head-island position; note the contradictory comments: "head island is ~25% of atlas" at bake line 892, while the ellipses span u 0.22-0.78.
- location: `src/moppet/stages/bake_skin_pbr.py:670-682` (_load_uv_mask); producer `blender/build_base_hd.py:328-365`
- anchor:
  ```
  return cv2.resize(m, (tex_size, tex_size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
  ```
- problem: base builds each mask at `mask_res = 512` by stamping a 7x7 square (`r_px = 3`) at each polygon centroid, with fractional values for polygons that only touch a class. At 4K each stamp is 56x56 texels, so the regions reach about 24 texels beyond their polygons. These masks set the eyelid and lip protection threshold (`> 0.12`, lines 451 and 506), the grazing-cutoff override (line 306), front-lock exclusivity, and the cavity suppression `weight *= (1 - cavity)`, which removes projected colour on nostril rims and inner lips beyond the true cavity. The eyelid-rim defect in the project log lives exactly in this area.
- evidence: the lines above.
- fix: have base save per-vertex class weights (front_lock, cavity, tzone, lips, eyelids) in `base_hd_head.npz`. Rasterise them in the bake at `tex_size` with the same (face, barycentric) raster as `head_weight` (free with SKIN-12's cache), and drop the 512 PNG path. Optionally derive the 10-zone RGBA from per-vertex zones in the same way instead of from fixed ellipses.
- impact: mask edges accurate to a texel at 4K and 8K; more photo texels kept at the nostrils, lips and lid margins.
- verify: overlay the new and old masks on `skin_albedo.png` around the eyes, nostrils and mouth; compare `uv_coverage_pct`; close-up `lit_review` of the lids and lips.
- risk: thresholds tuned on the blurry masks (0.12, 0.35) may need re-tuning. Compare the eyelid margin carefully.

## Checked and found sound
- Blender colour spaces: albedo and iris are loaded as sRGB, normal and roughness as Non-Color, which matches what the glTF exporter expects.
- Normal encoding uses OpenGL +Y throughout (tile generator, Blender Normal Map node, glTF), and the normal is renormalised after the RNM lerp.
- Marigold IID albedo and roughness are resized to the photo resolution at ingest (`ingest.py:306-309`), so photo-space `u, v` index them correctly.
- The roughness accumulator divides by the summed weight of all views. That is safe because ingest always writes `iid_roughness.npy` for every head-kind view.
- The past eyelid-rim erosion defect is guarded: `cov_core` keeps non-eroded coverage in eye and lip zones, and `alpha_cov` is forced to 1 there.
- The 512-px z-buffer K scaling matches the `u_d = u*dw/iw` lookup. Any half-pixel centre offset is far below the 4.5 mm visibility epsilon.
- The stage launches Blender once and loads each photo and mask once per view; there are no model reloads.
- `uv_dilate` is applied to albedo and roughness at the end, so mipmaps do not pull black from gutters within 8 texels (beyond that, see SKIN-3).

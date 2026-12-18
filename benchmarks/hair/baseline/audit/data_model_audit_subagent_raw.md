<!-- Unedited report of a read-only audit subagent, 2026-12-11, against commit f8b84fc. Claims are checked before use; see ../audit_findings.md. -->
# Moppet hair data model audit (read-only)

Root: `C:\Users\Public\Documents\Github\model-workflow\claude-moppet` (commit `f8b84fc`). Nothing was created, edited or run on GPU/Blender.

File keys used in citations (all under the root):
- **V3** `src\moppet\hair\hair_engine_v3.py`
- **CS** `src\moppet\hair\canonical_scalp.py`
- **BS** `src\moppet\hair\bspline_backbone.py`
- **HC** `src\moppet\hair\hybrid_coupling.py`
- **GH** `src\moppet\hair\gaussian_hair.py`
- **SRF** `src\moppet\hair\scalp_rectified_flow.py`
- **FH** `src\moppet\hair\facial_hair.py`
- **HM** `src\moppet\hair\hair_mesh.py`
- **RSH** `blender\render_studio_hair_cycles.py`
- **EGA** `blender\export_groom_abc.py`
- **RSB** `blender\render_studio_bald.py`
- **T3** `tests\unit\test_hair_v3_engine.py`
- **TCS** `tests\unit\test_canonical_scalp_and_admm_rod.py`
- **HANDOFF** `HAIR_ENGINE_V3_HANDOFF.md`
- **SPEC** `docs\hair_4track_research_and_spec.md`

**Biggest finding first:** the code that produced the delivered results is not in this worktree.
- Nothing here writes or reads `*_track1_125k.npz` or `*_track2_state.npz`; a grep for `track1`, `track2`, `_state.npz`, `125k`, `opac_lo` finds only docs.
- HANDOFF:96-97 places the drivers at `out/hair_v3_engine/thorbo/00_prepare_thorbo_step0.py` and `01_run_thorbo_v3_tracks123.py`, outside the tree.
- `trace_guides_from_strand_field_v3`, `build_3d_orientation_field_v3` and `sculpt_guides_differentiable_v3` have no caller and no test anywhere in the tree.
- `src\moppet\pipeline.py:24,131-132` runs the legacy card-hair stage (`stages.hair_fit.run_hair_stage`), not V3.

During the audit, untracked `src\moppet\hairbench\` and `tests\unit\test_hairbench_mirror.py` appeared in the worktree (not mine, not audited).

## 1. Guides
- **Count:** 2,048 by default (`n_guides: int = 2048`, V3:787). The older backbone defaults to 768 (BS:324).
- **Root sampling:** `sample_canonical_follicles(..., stratified_guides=True)` (V3:793).
  - 14% of guides sit exactly on scalp-mesh boundary vertices (CS:805-821).
  - The rest are farthest-point picks from 6× candidates (CS:772, 823-837).
- **Spline type:** clamped uniform cubic B-spline (`p = 3`, BS:64).
  - Knot vector is 4 zeros, uniform interior knots, 4 ones (BS:69-73).
  - Row 0 of the matrix is forced to `[1,0,…]` and the last row to `[…,0,1]` (BS:98-101).
- **Control points:** 8 in V3 (`n_ctrl: int = 8`, V3:788, 990), giving interior knots 0.2/0.4/0.6/0.8. BS defaults to 7 (BS:51).
- **In-memory storage:**
  - `ctrl (N_g, n_ctrl, 3) float32` (BS:135), with `ctrl[:,0] == root`.
  - `roots (N_g,3)`, `normals (N_g,3)`, `root_uv (N_g,2)`, all float32 (CS:842; V3:979).
- **On-disk storage:** only `.cbhair` v2, as float16 (HC:316-317). There is no in-tree `.npz` writer for guides.
- **Evaluation:** `torch.einsum("pk,...kc->...pc", M, ctrl)` (BS:108). `M` is sampled at `linspace(0,1,n_eval)`, uniform in parameter and not arc length (BS:75).
- **Points per strand:**
  - 24 during tracing and sculpting (V3:789, 991).
  - Expansion re-evaluates guides at its own `n_eval`, default 20 (V3:1352, 1388-1389).
  - Before that it neighbour-smooths the controls (`w_sm = 0.12 if is_spiky else 0.28`, V3:1376-1386). The smoothed guides are not returned, so exported guides differ from the curves the children were built from.
- **Delivered files use 16 points.** `docs\hair_gpt26_aligned_workflow_audit.md:37` says 2,048 guides = 32,768 points and 125,000 strands = 2,000,000 points. Not in code: UNVERIFIED.

## 2. Explicit strands
- **The `.npz` schema can only be inferred from consumers.** RSH reads:
  - `strands` (N,P,3), cast to float32 (RSH:206).
  - Optional `strand_rgb_lin` (N,P,3) (RSH:207).
  - Optional `strand_radius_scale` (N,P) (RSH:208).
  - Whether layer id, guide indices, weights or root UV are saved is UNVERIFIED.
- **What the generator returns** (V3:1634):
  - `strands (n, n_eval, 3) float32`, `c_idx (n,3) int32`, `c_w (n,3) float32`, `strand_layer (n,) uint8`, `meta`.
  - Child root UVs and normals are computed (`c_roots, c_norms, c_uv`, V3:1395) but `c_uv` is never used or returned.
  - The `guide_normals` and `guide_uv` parameters are unused (V3:1342-1343).
  - Meso-clump id and the baby/flyaway masks are not returned.
- **125K is not in code.** The default is `n_strands: int = 100_000`, `n_eval: int = 20` (V3:1351-1352). The 125K and 64K figures appear only in docs (HANDOFF:37, 63-68).
- **Layers are inline thresholds on one uniform random draw** (V3:1452-1456): `<0.25` undercoat, `<0.70` body, `<0.94` canopy, else halo.
  - They are not parameters, and realised counts are random (reported in `meta["layer_counts"]`, V3:1625-1630).
  - Layer is independent of root position. It only changes:
    - length cap for undercoat (V3:1490);
    - clump strength (V3:1503-1507);
    - halo becoming flyaway or baby hair (V3:1460-1461);
    - albedo gain 0.78/0.96/1.08/1.04 (V3:1765-1768).
  - There is no radial offset per layer.
- **Guide binding:** nearest 3 same-side guides by 3D root distance (`k=min(3, len(gi))`, V3:1409), Gaussian weights with σ = 9.5 mm (V3:1423), HAAR lock clipped to [0.05, 0.98] (V3:1420-1421).
  - Strands cannot be rebuilt from `(c_idx, c_w)` alone. Expansion also applies clump pull, random jitter, waves, SDF push-out and skin trimming (V3:1493-1611).
- **Colour:** `bake_multiview_strand_albedo_v3` returns one array, `albedo_cycles (N,P,3) float32` (V3:1782, 1791). It is pre-distorted for Cycles (luminance raised to 0.78, V3:1648, 1779-1782).
- **Three incompatible strand `.npz` schemas exist in-tree:**
  - `strands` / `strand_rgb_lin` / `strand_radius_scale` (RSH:206-208).
  - `strands` / `colors` (sRGB) / `head_center` (`src\moppet\stages\hair_3dgstrands.py:853-858`, read by `blender\apply_hair_3dgstrands.py:117-118`).
  - `points` / `counts` (EGA:24-25).
- **Beard:** 50,000 × 6 points by default (FH:30-31), returned as `strands` and `strand_rgb_lin` (FH:296-298).

## 3. Units and axes
- **World frame:** metres, Z up, face toward −Y, +X is the character's left, right-handed. Stated at CS:506-509 and relied on by gravity `(0,0,-1)` (V3:862) and the "posterior +Y" ear push (V3:908).
- **Head height:** the shipped templates put the scalp at z = 1.517–1.693 m with head centre (0, −0.058, 1.577). I read this from `assets\scalp\canonical_scalp_female_v2.npz`.
- **Cameras:** OpenCV world-to-camera, `p_cam = pts @ R.T + t` (CS:492).
- **`bare_depth`:** camera Z in metres, documented as ">9.0 = background" (CS:46). Code tests `> 8.5` (V3:232, 632, 1595, 1736) or `> 9.0` (CS:1107). A zero-filled background would break visibility.
- **Voxel grids:** indexed `[ix,iy,iz]`. The V3 box is fixed offsets around the scalp bbox midpoint: `[-0.190,-0.205,-0.260]` to `[+0.190,+0.205,+0.165]` m (V3:181-182).
- **Conversions:**

| Where | What |
|---|---|
| RSB:73-79 | OpenCV camera to Blender camera, `R_cv_c2w @ diag(1,-1,-1)`; 36 mm sensor, shift from principal point (RSB:81-85) |
| RSH:46 | None. Strand positions are written straight into the Curves `position` attribute |
| SRF:904 | Blender to Unreal: `(-y, -x, z) * 100`, a handedness flip, metres to cm |
| SRF:911 | Widths `* 100` to cm |
| EGA:30, 70 | `global_scale=100` through Blender's Alembic exporter. Axis and width handling inside Blender: UNVERIFIED |
| GH:891, 961 | None. `.ply` positions stay in world metres, Z up |
| HM:214, 239 | `.cbhair` v1 stores head-local metres, int16-quantised (HM:284-286) |
| CS:513-527 | World to Lambert scalp UV |
| `blender\apply_hair.py:246` | Legacy card path exports glTF with `export_yup=True` |

- **Colour transfer functions are mixed.** Pure gamma 2.2 at V3:1122, 1672, 1698 and FH:19-20. Piecewise sRGB at `src\moppet\hair\shade_micro_model.py:65-72`, used by the Gaussian shader (GH:495).
- Millimetres and centimetres appear only in reported metadata (V3:975, 1624).

## 4. Radius, diameter, width

| Consumer | Stored quantity | Defaults | Evidence |
|---|---|---|---|
| Cycles curves | `radius` point attribute, a true radius in metres | root 0.105 mm, tip 0.042 mm, taper `t^1.55`, times `clip(strand_radius_scale, 0.08, 2.5)` | RSH:28-29, 49, 53, 58-60 |
| Cylindrical Gaussians | `s_rad`, a Gaussian standard deviation, though the argument is named `root_radius_m` | 0.55 mm to 0.18 mm, taper `t^1.35`, clamp [0.06, 3.0] mm. V3 sculpt uses 1.45/0.85 mm × 1.45/1.15/0.95 | GH:181, 189-194, 220-223; V3:995-996, 1158-1162 |
| Screen-space dilation | `eps_2d = 0.22` px² added to the 2D covariance | no opacity compensation | GH:251, 293-295 |
| Gaussian `.ply` | `log([s_len, s_rad, s_rad])` | standard deviations | GH:943 |
| Bishop ribbons | `s_r1 = r·√aspect·(1+0.25·strain)`, `s_r2 = r/√aspect`, standard deviations | r from 0.48 mm to 0.18 mm, aspect 1.32 | HC:100-103, 145, 155-157 |
| Alembic (pure Python) | `groom_width`, a width (diameter) in cm | 0.09 mm to 0.03 mm, linear | SRF:953-954, 962, 911, 921 |
| Alembic (via Blender) | `sp.points[i].radius` | 0.09 mm to 0.02 mm, linear | EGA:28-29, 49-51 |

Flags:
- **The same number, 0.00009, is a width in SRF:953 and a radius in EGA:28** (also `src\moppet\export\lod_baker.py:507`). The two Alembic paths therefore disagree by 2×.
- **Default Alembic root diameter is 0.09 mm; the Cycles root diameter is 0.21 mm (2 × 0.105).** There is no shared source for thickness.
- `export_ue_groom_alembic` has no per-strand width input, so `strand_radius_scale` cannot reach Unreal (SRF:944-954).
- `strand_radius_scale` is silently ignored when its shape is not `(N,P)` (RSH:52-55). The Gaussian equivalent, `radius_mult`, is per segment (GH:221-222).
- Whether Blender's exporter writes width as radius or 2 × radius, and whether `global_scale` scales widths: UNVERIFIED.
- The older `blender\apply_hair_3dgstrands.py:133` uses a 0.21 mm radius, twice the V3 Cycles radius.
- I found no in-tree call that passes a radius into a width parameter. The driver is absent, so what it passes is UNVERIFIED.

## 5. Root binding
- **A root is a world position only.** `sample_canonical_follicles` picks a triangle and barycentric weights (CS:775-781) but returns only position, normal and Lambert UV (CS:794, 842). The triangle index and weights are discarded.
- **Pinning is by construction:**
  - The sculptor optimises only `ctrl[:,1:]` (V3:1036-1037, 1154) and rewrites `final_ctrl[:, 0, :] = roots` (V3:1331).
  - Expansion ends with `pts_c[:, 0, :] = r_c` (V3:1613).
- **"0.0 mm root drift" is a hard-coded literal, not a measurement:** `"root_drift_mm": 0.0` (V3:1624; same in BS:1171). The test asserts that literal (T3:223).
  - `point_to_scalp_surface_distance` exists (CS:1527) but is never called on V3 strands.
- **The binding does not survive deformation or animation:**
  - In Blender the hair is an unparented world-space Curves object with no surface attachment (RSH:44-46, 70-71).
  - Animation overwrites positions per frame from `animated_strands_npy` (RSH:498-511).
  - `apply_view_pose` rotates neck and head bones and counter-rotates the armature to keep the head fixed (RSH:464-480).
  - The scalp includes vertices with head weight as low as 0.015 on the upper neck (CS:286, 578). Nape skin can therefore move under a non-zero `torso_yaw_deg` while the roots stay put. Magnitude: UNVERIFIED.
  - `expand_cbhair_guides_to_strands_torch` pins roots to the rest world position (HC:378). Its `q_rest` argument is unused, although the docstring claims Bishop-frame transport (HC:364-371).
  - A re-fitted head mesh (HANDOFF:93-96) invalidates the roots; nothing re-projects them.
- The Alembic `groom_root_uv` is the Lambert UV, not the skin mesh UV (SRF:926). It is zeros when no UV is passed (SRF:960, 971).
- Only the old 3DGStrands path parents hair to the head bone (`blender\apply_hair_3dgstrands.py:154-159`).

## 6. Scalp
- **UV resolution:** 256 by default (`uv_resolution: int = 256`, CS:63, 537).
  - The grid is rasterised and blurred (CS:723-729).
  - **Nothing ever samples it.** A grep of `src` finds `uv_occupancy_grid` only in build, save and load.
- **Root density** comes from triangle area × `clip(prob, 0.25, 1)` (CS:719). `hairline_feather` is also unused outside CS.
- **UV formula:** Lambert azimuthal about +Z from the head-vertex bbox centre.
  - Fixed ellipsoid `[0.082, 0.098, 0.096]` m, scale 0.54, clipped to [0,1] (CS:515, 524-526).
  - The shipped female template reaches v = 0.985, so lower napes can clip.
  - UV always uses `c_cran`, even when a different `head_center` is passed in and stored (CS:712 vs 737).
- **Zones:** six, with female and male parameter sets (CS:75-109): frontal arch, temporal peak, pre-auricular sideburn, supra-auricular, retro-auricular mastoid, occipital nape.
  - They only shape one continuous hairline floor (CS:293-333). No per-vertex zone label is produced.
  - Scalp is `prob >= 0.35` (CS:539, 686); the crown is forced to ≥ 0.99 (CS:336).
- **Ear exclusion, root placement:** ear vertices are removed from the scalp (CS:686). A triangle is scalp only if all three vertices are (CS:687-691).
- **Ear exclusion, strand points (partial):**
  - Tracing pushes points within 4.5 mm of front-facing ear vertices backward, only when not spiky (V3:903-912).
  - The sculpt penalises points closer than 3.8 mm, on about 160 subsampled ear points, only when not spiky (V3:1044-1047, 1245-1247).
  - Expansion pushes points closer than 3.8 mm, only when not spiky (V3:1568-1577).
  - **`spiky_short` hair gets no explicit ear clearance.** It has only the 2 mm body-SDF push (V3:1564-1567).
  - "Front-facing" means ear vertices with `normal_y < 0.25` (V3:292). Back-of-ear vertices are deliberately left out so hair can tuck (V3:293-294, 303-305).
- **Silent failure:** if ear detection finds fewer than 8 candidates per side, the ear mask stays empty and default landmarks are used (CS:152, 175, 236-247). Ear exclusion is then off without warning.
- Ear detection uses `np.abs(v[:, 0])`, assuming the sagittal plane is at world x = 0 (CS:156, 161). FH does the same (FH:90, 239).

## 7. Caps
- **`build_under_scalp_root_cap_mesh`** (CS:1296-1334) copies the scalp mesh.
  - Despite the name it is offset outward by 0.09–0.35 mm: `sv + sn_u * (offset_m * (0.25 + 0.75 * alpha))` (CS:1333).
  - Alpha is 0 within 6 mm of the scalp boundary and ramps to 1 over 16 mm (CS:1300-1301, 1325-1326).
  - It is not in `__all__` or `hair\__init__.py`. Its only in-tree caller is `tests\unit\test_superellipse_ear_and_beard.py:96`.
- **Rendering:** RSH loads it only when the config has `root_cap_npz` and the file exists (RSH:271), so it is off by default.
  - Keys are `verts`, `faces`, `alpha` (RSH:273-275).
  - The material is a matte Principled shader mixed with transparency by `cap_alpha × 0.92` (RSH:286-308), tinted with the root hair colour (RSH:292-298).
- **The cap is counted as hair in the Track 1 mask.** It gets `pass_index = 5`, the same as the hair (RSH:312, 235). The mask pass uses a material override that ignores cap alpha (RSH:563-575, 591). The whole scalp region therefore reads as hair wherever strands do not cover it.
  - `docs\hair_clumping_and_rex_parity_notes.md:157` says the delivered Thorbo v5 Track 1 used a "Matte Root Cap". The effect on reported IoU is UNVERIFIED.
- The Gaussian tracks have no cap. They composite over a bare-head image (V3:1186-1189).
- **Legacy card pipeline:** always builds and exports a `moppet_hair_cap` mesh (`src\moppet\stages\hair_fit.py:321-322`; `blender\apply_hair.py:111-117, 171-219`). This is on by default in `moppet.pipeline`.
- `_build_recessed_scalp_cap` is dead code (`src\moppet\stages\hair_archetypes.py:359`).

## 8. Serialization

| Format | Layout | Round trip |
|---|---|---|
| `.cbhair` v1 (HM:275-342) | `b"CBHR"`, `<HI` (version 1, header length), JSON header, then zlib payload: delta-encoded int16 head-local guides, per-guide side/clump/curl/melanin bytes, int16 scalp vertices, faces, uint16 weights. Header holds `head_center`, `part_x_local`, radii, `default_n_strands`, `seed` (HM:304-320) | `save_compact_hair_mesh` / `load_compact_hair_mesh`. `tests\unit\test_neural_hair_100k.py:94-99` checks counts and guide error < 0.08 mm only |
| `.cbhair` v2 (HC:284-320) | Whole file gzip: `b"CBH2"`, `<I` header length, JSON (`version: 2`, counts, `head_center`, `part_x_m`), then float16 arrays `guide_ctrl`, `guide_roots`, `guide_normals`, `guide_uv`, `guide_albedo_lin`, `guide_roughness`. Guides only; no strands, binding, layers or radii | `save_unified_cbhair_v2` / `load_unified_cbhair_v2`. `tests\unit\test_hair_v2_backbone_hybrid_motion.py:112-115` checks shape and `< 2e-3` (2 mm) |
| Gaussian `.ply` (GH:946-966) | 17 float32 per Gaussian: `x y z`, `nx ny nz` (holds the tangent, GH:962), `f_dc_0..2 = (sRGB − 0.5)/0.2821`, `opacity` (logit), `scale_0..2` (log), `rot_0..3` (wxyz). No higher SH | Writer only. No reader in `src`, `blender`, `web` or `tools`. `tests\unit\test_gaussian_hair.py:196-201` checks header bytes only |
| `*_track2_state.npz` | Not defined anywhere in the tree | None. Keys UNVERIFIED |
| Alembic (SRF:892-989) | Ogawa; nodes `Guides` and `RenderStrands`; linear curves (`curveBasisAndType = 01 00 00 00`, SRF:937). Attributes: `groom_guide`, `groom_group_id` (all 0), `groom_id` (restarts at 0 per node), `groom_root_uv`, `groom_width`, `groom_color`; version 1.5 (SRF:923-928, 977-978). Guide indices, weights and layer are not exported | Writer only. T3:438-441 checks byte signatures only |
| Scalp template `.npz` (CS:407-466) | 16 arrays saved | Loader returns 7 of them. TCS:302-305 checks gender and ear count. Loader has no in-tree caller |

Notes:
- **v2 float16 at head height costs up to 0.49 mm.** I measured 0.488 mm maximum and 0.24 mm mean on the shipped scalp vertices. `animated_strands_npy` is also allowed to be float16 (RSH:499).
- Both `.cbhair` formats share the extension with different magic and compression. The v2 loader does not check the version field (HC:326-332).
- File-size arithmetic matches 16 points per strand: 125,000 × 15 × 68 bytes = 127.5 MB (HANDOFF:64), and the 59.97 MB Alembic matches 2,000,000 + 32,768 points.
- Unreal import is unverified by the authors themselves (HANDOFF:124-126). Whether Unreal accepts `groom_guide` as int32: UNVERIFIED.

## 9. Hard-coding
V3 itself has no character-name branch. It has style-class branches (`is_spiky`) and view-name lookups.

**Character names that change behaviour:**
- `src\moppet\stages\hair_gaussian_splats.py:63-65`: globs `vela_h3_arc*` files and returns `[]` otherwise.
- Same file, :547: lavender-skin test `(lab b − 128) > −1.2`; :90, :117: blonde-versus-lavender segmentation.
- FH:281-283: fixed brown and silver beard palette. FH:278: silver probability floor of 0.12 for every character. FH:182: brown fallback.
- `src\moppet\aaa2027\dataset.py:149-150, 179, 216` and `orchestrator.py:67-82`: named reference packs and baseline paths.
- `src\moppet\eval\feature_pinmap.py:520`: a hard-coded `vela_nb_albedo…jpg` path.
- `src\moppet\fit3d\cam_solve.py:54` and `src\moppet\priors\mpfb2_population.py:312`: default `runs/vela_marr/01_base` paths.
- `src\moppet\wardrobe\starter_wardrobe.py:24, 32, 387, 396, 398, 474` and `wardrobe\__init__.py:27, 42`: the default palette is Vela's.
- `blender\apply_hair_3dgstrands.py:52, 127, 146, 148, 289`: object, material and output names.

**Character names in comments or docstrings only:**
- `src\moppet\hair\admm_cosserat_rod.py:925, 927`
- BS:998
- CS:1348
- FH:277
- GH:338 (comment on the default light rig, which is therefore tuned to one studio)
- V3:399, 400, 1655, 1681
- `src\moppet\hair\length_matrix_comb.py:4`
- `src\moppet\hair\spectral_pca_prior.py:327`
- `src\moppet\fit3d\skin_mask.py:5`
- `src\moppet\skin\skingen.py:456`
- `src\moppet\stages\hair_3dgstrands.py:295, 302, 416`
- `src\moppet\stages\hair_gabor_conformed.py:551, 642`
- `blender\mesh_hygiene.py:447`
- RSB:1
- `src\moppet\stages\ingest.py:734, 737` is a false positive (a variable named `marr`).

**Hard-coded view names that change behaviour:**
- V3:411 and BS:356: `"front" in vw.name.lower()`, silently falling back to `views[0]`.
- `src\moppet\stages\hair_gaussian_splats.py:521, 528, 549`.
- `src\moppet\stages\hair_3dgstrands.py:711-716, 727`.
- `src\moppet\eval\ear_pinmap.py:141-156, 230-269`.
- `src\moppet\eval\feature_pinmap.py:219, 479-481, 515-522`.
- `src\moppet\hair\reference_sculpt.py:49, 56, 66, 206, 212, 376, 526, 531, 873-928`. These are right-side-only kinds with asymmetric rules, for example `pts_f[:, 0] < -0.055` at :880 and "On her RIGHT side" at :814-816.
- Prefix filters `"02-"`, `"03-"` and similar:
  - `src\moppet\stages\hair_gabor_conformed.py:118-121, 211-214, 269`
  - `src\moppet\stages\hair_fit.py:187`
  - `src\moppet\stages\ingest.py:578, 928`
  - `src\moppet\stages\refine_face.py:1069, 1269, 1798`
  - `src\moppet\stages\bake_skin_pbr.py:894, 916`
  - `src\moppet\skin\albedo_finish.py:176, 185`
  - `src\moppet\skin\mask_refine.py:69, 265`
  - `src\moppet\eval\studio_bald.py:34, 56`
  - `src\moppet\fit3d\full_sil_fit.py:188`
  - `src\moppet\fit3d\hair_sil_fit.py:51`
- `kind ==` branches: 124 occurrences in 20 files under `src`. I counted them but did not list each one.
- Blender:
  - `apply_hair_3dgstrands.py:269`
  - `render_eval_views.py:127-129, 166-169`
  - `render_aaa2027_suite.py:222-227, 412`
  - `generate_cc0_cohort.py:664-667`

**Fixed image regions and camera rules:**
- V3:208-212: top 3.8% and 8-pixel border crop tests.
- V3:477-478: top half of the front image only.
- CS:1894: lower-jaw band at `H*0.56`. CS:1863: `L > 56` "dark shirt" rule.
- `src\moppet\stages\hair_gaussian_splats.py:48`: fixed crop `[15:125, 25:135]`.
- `src\moppet\stages\hair_gabor_conformed.py:139`: top 42%.
- RSH:445 and RSB:329: light rig mirrors when the camera x is above 0.15 m.
- RSH:369-378, 414-423: fixed light tables.

**Magic constants that look character-derived:**
- Part at +3.6 cm, sweep −1, as default or fallback:
  - HM:68, 200, 418
  - `src\moppet\hair\length_matrix_comb.py:115, 369`
  - `src\moppet\stages\hair_3dgstrands.py:298`
  - `src\moppet\stages\hair_gabor_conformed.py:127-155, 431`
- `src\moppet\stages\hair_3dgstrands.py:836`: warm tint `[1.06, 1.00, 0.92]`; :420-423: asymmetric ear thresholds −0.042 / +0.048.
- CS:1367-1382: forehead band constants in `clean_bare_head_forehead_seam`.
- BS:715: blonde fallback colour.
- `src\moppet\stages\hair_atlas.py:72`: blonde lift.

**View-configuration branches in V3** (not character-specific, but they change results):
- V3:249: `max_miss = 2 if len(views) >= 6 else 1`.
- V3:260-273: mirror-pruning of the rear quadrant when all side cameras are on one side.
- V3:429: `has_part = archetype != "spiky_short"`.

## 10. Bugs, mismatches, contradicted claims

**Likely bugs**
- **The voxel grid is anisotropic but treated as isotropic.**
  - Spacing is 2.99 / 3.23 / 3.35 mm at 128³, yet one mean size is used (V3:188).
  - `pts_h = bmin + occ_idx * vox_m` (V3:384) compresses z by 4.7%.
  - By my arithmetic the hair top reads about 1.6–1.8 cm too low at the crown. That shrinks `crown_loft` against the 0.020 threshold (V3:403) and the trace span (V3:806, 809).
  - The same scalar feeds the distance transforms (V3:308-309, 324-325).
- **The sculpt can silently return unsculpted guides.** `best_ctrl` starts as `ctrl_init` and is replaced only when `mean_bleed < 2.2` (V3:1146, 1320-1322). Otherwise the result is the input with `best_mean_iou` 0.0 (V3:1332).
- **The fixed volume box clips long hair.** It ends 26 cm below the scalp midpoint (V3:181), despite the "45cm long" comment (V3:804).
- **The mask pass needs Blender 5.x.** RSH:563-565 uses `m_hair_mask.node_tree` without `use_nodes = True`. On older Blender this would crash after all beauty renders: UNVERIFIED.
- **Silent render-backend fallback.** `enable_cycles_gpu` falls back OptiX, then CUDA, then CPU, with denoising on (RSB:38-65).
- **The sculpt is not bit-reproducible on GPU.** The CUDA backward pass uses float `atomicAdd` (`src\moppet\hair\gaussian_hair_cuda.cu:354-380`). V3 sets no torch seed.

**Parity hazards**
- Cycles adds ±6% per-curve random value (RSH:107-111, 130-131) on top of the baked per-strand gain (V3:1772-1775).
- A 0.5× root shade is baked into colour (V3:1760).
- The single colour array is Cycles-compensated (V3:1779-1782), though the docstring says it serves both tracks (V3:29-31).
- Lighting differs: three fixed directional lights for Gaussians (GH:336-355) against 7 or 15 area lights that mirror per view in Cycles (RSH:370-378, 414-462).

**Dead or unused code**
- `compute_ssim_loss` is imported and never used (V3:62).
- `sweep_sign`, `color_var_lab` and `mean_shell_thickness_m` are set and never read in V3.
- `HairEngineV3SculptConfig.seed` is unused (V3:1002).
- `lum_c` is unused (V3:458).
- `macro_id` is unused, so the "3-level" hierarchy in BS is effectively two levels (BS:990-996).

**HANDOFF claims the code contradicts**
- "`125K`, `0.0 mm` root drift" (HANDOFF:37): the default is 100,000 and the drift is a literal.
- "176 passed" (HANDOFF:6): `.scratch\unit_baseline.log` in this worktree shows `168 passed, 8 skipped`. I did not run the tests myself.
- "zero character-specific branches" (HANDOFF:16-17): true for V3, false for `src` as a whole (section 9).
- "6 unit tests covering Hair Engine v3" (HANDOFF:55): the six exist, but none exercises tracing, the orientation field or the sculpt.

**V3 docstring claims the code contradicts**
- "soft-Dice + BCE … photometric RGB/SSIM loss" (V3:21-22): the loss has neither BCE nor SSIM (V3:1291-1306).
- "`k=4` same-side guides" (V3:1359, 1397): the code uses 3 (V3:1409).
- "top 3.5%" (V3:168) is 3.8% in code (V3:208). "loft >= 2.2 cm" (V3:399) is 0.020 in code (V3:403).

**SPEC claims that are stale**
- 1,024 guides × 20 knots (SPEC:100-101), against 2,048 × 8 controls.
- Tip radius 0.030 mm (SPEC:103), against 0.042 mm (RSH:29).
- Gaussian scale 0.42 to 0.16 mm with 0.52 × segment length (SPEC:104), against 0.55 / 0.18 / 0.58 (GH:189-191).
- K = 4 clump guides (SPEC:110), against 3.
- 1.5 mm head clearance (SPEC:111), against 2.0 mm (V3:997, 1565).
- Bishop swing frames in expansion (SPEC:137): V3 uses a `cross(seg_t, rad_o)` frame (V3:1513-1520).
- `.cbhair` about 55 KB usable in both renderers (SPEC:144): v2 holds guides only.

**Other doc mismatches**
- BS:15 advertises a "`.cbhair` / `.npz` … strand archive"; BS contains no save or load.
- HC:18 says the bundle holds "Cosserat + scattering"; it holds guides, albedo and roughness only.

## Most likely to bite a baseline reproduction
1. **The drivers and both `.npz` schemas live outside the tree.** The 125K count, 16 points per strand, 64K Bishop count and the opacity/keep filters must be captured from `out/hair_v3_engine/` scripts and actual file keys.
2. **Regenerating will not reproduce.** GPU sculpt is non-deterministic, best-guide selection is gated, and Cycles silently changes backend and denoiser. Freeze the guide and strand arrays instead.
3. **The root cap is counted as hair in the Track 1 mask and has no Gaussian equivalent.** Compare with it off, or account for it.
4. **Thickness has three unrelated definitions:** Cycles radius, Gaussian standard deviation plus 0.22 px² dilation, and Alembic width. `strand_radius_scale` reaches only Cycles and is dropped silently on shape mismatch.
5. **Colour is not shared cleanly.** `strand_rgb_lin` is Cycles-compensated, linearisation is gamma 2.2 in some places and piecewise sRGB in others, and Cycles adds its own per-curve randomness.
6. **"0.0 mm root drift" is asserted, not measured.** `.cbhair` v2 and float16 animation frames lose up to 0.49 mm at head height.
7. **There is no root binding.** Hair is static world-space geometry, so a changed head mesh, or neck deformation from `view_pose`, moves skin without moving roots.
8. **Geometry depends on hidden inputs.** These are the anisotropic-voxel z bias in archetype classification, the fixed box that clips long hair, the front view chosen by name substring, and the one-sided-camera mirror pruning.

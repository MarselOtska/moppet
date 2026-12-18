# Findings: XCUT

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `XCUT` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/XCUT.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Module reachability table
I built the import graph by searching `src`, `eval` and `tests` for `from moppet...` and `import moppet...` at any indent, including imports inside functions. I also searched for `importlib`, `__import__` and `-m moppet` strings, and for each module's stem. Imports that exist only as re-exports in package `__init__.py` files were not counted as use. Line counts come from a per-file line count.

`src/moppet/fit3d/cam_solve.py` | 1922 | eval-only | imported only at eval/run_cam_solve.py:22 (`from moppet.fit3d import cam_solve`)
`src/moppet/fit3d/dense_fit.py` | 99 | eval-only | imported only at eval/run_approach_d.py:4
`src/moppet/fit3d/bezier_pin_fit.py` | 665 | tests-only | tests/unit/test_phase2_landmarks_rig_and_fit.py:23; no src importer
`src/moppet/fit3d/body_regressor.py` | 521 | tests-only | test_phase2…:30; no src importer
`src/moppet/fit3d/sculpt_cycles.py` | 421 | tests-only | test_phase3_priors_sculpt_and_anim.py:38; no src importer
`src/moppet/stages/sculpt_cycles.py` | 722 | tests-only | tests/unit/test_sculpt_cycles.py:8; no src importer
`src/moppet/stages/hair_3dgstrands.py` | 858 | tests-only | tests/unit/test_hair_3dgstrands.py:5; hair_fit.py never imports it
`src/moppet/priors/wrap_mpfb2.py` | 677 | tests-only (transitive) | its only importer is stages/hair_3dgstrands.py:30 (tests-only); it has a `__main__` but nothing launches it
`src/moppet/priors/mv_align.py` | 512 | tests-only | tests/unit/test_mv_align.py:8
`src/moppet/priors/body_wrap.py` | 258 | tests-only | test_phase3…:45, plus the priors/__init__ re-export
`src/moppet/priors/morph_regressor.py` | 389 | tests-only | test_phase3…:46, plus the priors/__init__ re-export
`src/moppet/priors/__init__.py` | 29 | tests-only | re-exports only
`src/moppet/rig/joint_from_vert.py` | 804 | tests-only | tests, and fit3d/sculpt_cycles + body_regressor (both tests-only); rig/__init__ re-export loads it at runtime but nothing uses it
`src/moppet/rig/eye_attach_align.py` | 573 | tests-only | test_phase3…:59, test_audit…:30, fit3d/sculpt_cycles.py:26
`src/moppet/rig/calibrate_expressions.py` | 329 | tests-only | test_phase3…:55
`src/moppet/skin/pbr_synth.py` | 237 | tests-only | test_phase3…:75, test_audit…:43
`src/moppet/anim/retarget.py` | 690 | tests-only | test_phase3…:24, test_audit…:22; anim/__init__ re-export only
`src/moppet/mix/mixer.py` | 512 | tests-only | test_phase3…:44, test_audit…:29
`src/moppet/mix/__init__.py` | 13 | tests-only | re-export only
`src/moppet/wardrobe/transfer_weights.py` | 116 | tests-only | test_phase4…:67; wardrobe/__init__ re-export only
`src/moppet/fit3d/full_sil_fit.py` | 376 | unused | has `__main__`; no importer or launcher in src, eval, tests or blender
`src/moppet/fit3d/phenotype_fit.py` | 71 | unused | no importer; grep for `PhenotypeModel` and `phenotype_fit` finds only itself
`src/moppet/priors/shape_model.py` | 27 | unused | grep for `ShapeModel` and `shape_model` finds only itself
`src/moppet/priors/run_pixal3d.py` | 335 | unused | runs only as `python -m` (docstring); no launcher
`src/moppet/priors/mpfb2_population.py` | 387 | unused | runs only as `python -m`; no launcher
`src/moppet/eval/feature_pinmap.py` | 525 | unused | has `__main__`; grep for `pinmap` finds only itself and ear_pinmap
`src/moppet/eval/ear_pinmap.py` | 295 | unused | no importer
Totals: reachable 24,423 lines; eval-only 2,021; tests-only 8,326; unused 2,016 (of 36,786 in total).

## Findings
### XCUT-1. In web/moppet-materials.js almost all custom shader code sits inside `#ifdef USE_UV`, and nothing defines USE_UV
- category: bug
- severity: P1
- confidence: medium. I did not check this against the three.js 0.187 source (Workbench/node_modules/three was not at the path I tried). My knowledge is that since r151, `vUv` and `USE_UV` exist only when `material.defines.USE_UV` is set; per-map UVs became `vMapUv` and similar.
- location: web/moppet-materials.js:133-144 (skin zone mask and cavity AO), 151-158 (micro normal), 177-181 (SSS thickness), 203-213 (wrinkle), 303-357 (iris parallax, tint and limbus), 396-402 (eye occlusion gradient), 447-450 (tearline edge), 542-570 (hair flow, root-tip and dye), 590-611 (hair UV tangent)
- anchor:
```
      #ifdef USE_UV
        if (uHasZoneMask > 0.5) {
          vec4 zSample = texture2D(uZoneMask, vUv);
```
- problem: a search for `defines|USE_UV` finds only the nine `#ifdef USE_UV` lines and no `defines` assignment. If USE_UV is not defined, these blocks compile out silently. The shaders then build without error, but skin loses zone roughness, cavity AO, micro pores, the SSS map and wrinkles. The iris falls back to the plain `#include <map_fragment>` branch. Hair loses its root-tip gradient and dye, and its tangent falls back to `cross(N, vec3(1,0,0))` in view space, which gives screen-locked highlights. Eye occlusion becomes a uniform grey.
- evidence: the grep above. tests/unit/test_phase1_lookdev_and_hair.py:226-263 only checks that tokens appear in the source, so it cannot catch this.
- fix: in every builder that uses `vUv` (skin, iris, eye occlusion, tearline, hair), add `mat.defines = { ...(mat.defines || {}), USE_UV: '' };` after construction. For lookups in the base-map space, consider sampling with `vMapUv` so KHR_texture_transform is respected. Make the same change in Workbench/src/shell/moppet-materials.js, which the test requires to be byte-identical.
- impact: turns on every advertised skin, iris and hair feature in the browser.
- verify: in the Workbench viewer, read the compiled fragment source (`renderer.getContext().getShaderSource`) and confirm `#define USE_UV` is present. Then compare renders with `uHasZoneMask`, `uHasFlow` and similar toggled on and off.
- risk: code that was never active starts affecting the image, including the maths errors in XCUT-13. Review those together.

### XCUT-2. The eye-occlusion material uses MultiplyBlending without `premultipliedAlpha: true`
- category: bug
- severity: P0
- confidence: medium. Not checked against the vendored three source. My knowledge is that `WebGLState.setBlending`, in the non-premultiplied branch, only logs "MultiplyBlending requires material.premultipliedAlpha = true" and sets no blend function.
- location: web/moppet-materials.js:365-413 (buildEyeOcclusionMaterial)
- anchor:
```
  const mat = new T.MeshBasicMaterial({
    ...
    transparent: true,
    opacity: occOpacity,
    blending: T.MultiplyBlending,
```
- problem: GL keeps whatever blend state the previous draw left. The shader forces `diffuseColor.a = 1.0` (line 405), so under the usual leftover NormalBlending the occlusion shell draws as an opaque light-grey/white cap over each eye instead of a soft darkening.
- evidence: the material has no `premultipliedAlpha` option, and the file has no other blending setup.
- fix: add `premultipliedAlpha: true` to the material options. Three then uses `blendFuncSeparate(ZERO, SRC_COLOR, ZERO, SRC_ALPHA)`, and the shader's output of `mix(1, occColor, w)` with alpha 1 multiplies correctly. Mirror the change to the Workbench copy.
- impact: the eye corners and upper lids render correctly.
- verify: check the console for the three.js blending error. Render an eye close-up with the occlusion mesh shown and hidden; it should only darken.
- risk: none known.

### XCUT-3. Three MCP edit tools save recipe fields the build never reads, so a rebuild silently ignores the edit
- category: bug
- severity: P1
- confidence: high. I checked every reader of `targets`, `bezier_pins_path`, `enable_sculpt_cycles`, `morph_preset_path` and `enable_auto_rerig`.
- location: src/moppet/mcp_server.py:399-432 (moppet_refine_morphs), 435-462 (moppet_refine_bezier_pins), 465-493 (moppet_sculpt_cycles); src/moppet/schema.py:195-198; src/moppet/pipeline.py:106-119
- anchor:
```
    recipe.base = recipe.base.model_copy(update={"targets": merged_targets})
    recipe.face = recipe.face.model_copy(update={"morph_preset_path": str(preset_path)})
    ...
    if rebuild:
        out["build"] = proj.build(from_stage="fit_face", to_stage="eval")
```
- problem:
  - `base.targets` is read only in the `base` stage (blender/build_base_hd.py:495, build_vitruvian_cc0.py:714). Rebuilding from `fit_face` reuses the old 01_base mesh, so the new morph weights never appear.
  - `bezier_pins_path`, `enable_sculpt_cycles`, `morph_preset_path` and `enable_auto_rerig` are never read anywhere in src. The engines these tools stand for (fit3d/bezier_pin_fit, fit3d/sculpt_cycles, stages/sculpt_cycles) are tests-only.
  - The tools report `"ok": True` even though nothing changes.
- evidence: grep for `\.targets\b|"targets"` in src finds only mcp_server.py:410/418 and mesh_io. Grep for `enable_sculpt_cycles|bezier_pins_path` finds only mcp_server and schema. test_phase4…:592-601 asserts only `ok`.
- fix: in moppet_refine_morphs, rebuild from `"base"`. Delete moppet_refine_bezier_pins and moppet_sculpt_cycles, the four unused FaceFitParams fields, the `_DEFAULT_SCULPT_CYCLES` and `02_face/bezier_pins.json` / `sculpt_cycles_config.json` entries at mcp_server.py:50-51, and the matching test steps. The alternative is to wire the engines in, which is a larger decision.
- impact: agent morph edits take effect, and two tools that silently do nothing are removed.
- verify: call refine_morphs with rebuild=True and check that the vertices in 01_base/base_hd_head.npz change.
- risk: old recipe.json files that contain the deleted fields will fail to load unless the model ignores extra keys. Check the pydantic config.

### XCUT-4. refine_face reloads the canonical MPFB2 landmark map without the topology check that landmark_map.py applies
- category: duplication
- severity: P1
- confidence: high for the mechanism. I did not check whether anyone runs vitruvian_cc0_v1 together with known_cameras.
- location: src/moppet/stages/refine_face.py:1304-1306 (known-camera N1 path); src/moppet/base/landmark_map.py:234-241 (build_base_landmark_map)
- anchor:
```
                can_lm_p = Path(__file__).resolve().parents[3] / "assets" / "landmark_map_mpfb2_hd_canonical.json"
                lm_src = json.loads(can_lm_p.read_text(encoding="utf-8")) if can_lm_p.exists() else landmark_map
```
- problem: landmark_map.py reuses the canonical file only if the vertex and face counts match the head. refine_face loads it unconditionally. With a vitruvian_cc0_v1 or custom base, MPFB2 face indices and barycentrics get applied to a different topology. The result is wrong landmark constraints in fit_n1, or an IndexError. When the topology does match, `landmark_map` (from the manifest at refine_face.py:993-994) already holds the canonical map, so the reload adds nothing.
- evidence: both snippets above. `manifest.landmark_map_path` points to the file that build_base_landmark_map writes.
- fix: delete refine_face.py:1305-1306 and use `lm_src = landmark_map`.
- impact: removes a source of wrong fits for any base other than MPFB2.
- verify: run `build --from fit_face` on an MPFB2 run with known cameras; the output should be bit-identical.
- risk: none for MPFB2.

### XCUT-5. The eval renderer and the scorer choose the per-kind view by different rules, despite a comment saying they match
- category: duplication
- severity: P1
- confidence: medium. The rules clearly differ; I did not check how often a run has two non-body views of the same kind with different camera methods.
- location: blender/render_eval_views.py:124-131 (camera per kind); src/moppet/eval/score.py:260-267 (reference image per kind)
- anchor:
```
            # Overwrite so the canonical head turnaround (e.g. 03-01/03-02/03-03) matches score.py's ref_by_kind!
            prev = cameras_by_kind.get(c["kind"])
            if prev is None or c.get("method") == "pnp_landmarks" or prev.get("method") != "pnp_landmarks":
                cameras_by_kind[c["kind"]] = c
```
- problem: the renderer prefers a `pnp_landmarks` camera, in cameras.json order. score.py takes the last view of each kind in audit order and ignores the camera method. Suppose 01-master-front has a pnp camera and 03-01-front has a `canonical_portrait` camera. The front render then uses the 01 camera, while the landmark error, identity cosine and silhouette IoU are computed against the 03-01 photo. The reported metrics compare different shots.
- evidence: the two snippets.
- fix: write one `select_eval_views(cameras, audit)` function, for example in `moppet/eval/score.py`. Have it return the {kind: view name} choice, pass that choice in the Blender cfg, and use it in score.py.
- impact: the eval metrics become trustworthy.
- verify: render_eval_views should write the chosen view name per kind, and an assertion should check that it equals score.py's choice.
- risk: some metrics will shift.

### XCUT-6. Rasterisers and samplers disagree on where a pixel centre is
- category: duplication
- severity: P2
- confidence: medium. The conventions are read from the code; the size of the effect is estimated, not measured.
- location:
  - Pixel centre at +0.5: src/moppet/stages/diff_raster.py:107-108 (rasterize_zbuffer_np), src/moppet/eval/render_passes.py:280-281 (_rasterize_buffers), src/moppet/fit3d/sfs_fit.py:24 (id_buffer).
  - Pixel centre at the integer: src/moppet/fit3d/body_cam.py:25-29 (_sil, cv2.fillConvexPoly), src/moppet/fit3d/mv_fit.py:246-251 (_quick_sil), src/moppet/fit3d/sweep_fit.py:11-13 (_sample, `align_corners=True`, `uv/(W-1)`), src/moppet/stages/hair_gaussian_splats.py:478 (`np.rint`), and mask-contour points (mv_fit._ref_contour_pts).
  - Blender maps K with cx = W/2 as the image centre, which is the +0.5 convention (blender/render_eval_views.py:70-71).
- anchor (sweep_fit.py:12-13):
```
    g = torch.stack([uv[..., 0] / (W - 1) * 2 - 1, uv[..., 1] / (H - 1) * 2 - 1], -1)
    out = torch.nn.functional.grid_sample(img, g.reshape(1, -1, 1, 2), align_corners=True, padding_mode="border")
```
- problem:
  - Inside sweep_fit, the patch rays come from `Kinv @ [xs, ys, 1]` and the image is sampled at integer `xs`. id_buffer puts that pixel at xs+0.5. Contour targets are integer mask indices compared against +0.5-convention projections. The result is a systematic half-pixel bias in sweep and contour fits.
  - body_cam solves at `scale=0.25` with integer-centre filling, then rescales K with cx = W/2. That leaves about a 2 px full-resolution offset for body views. The offset propagates into cameras_all.json and the eval overlays.
- evidence: the snippets.
- fix: standardise on +0.5. In `_sample`, use `align_corners=False` with `(uv/W)*2-1`. For cv2 fills, subtract 0.5 before applying the ×16 shift. For contour points, add 0.5. In body_cam, either use a +0.5 rasteriser or rescale with cx = (cx_q+0.5)·s−0.5. Write the convention in one place, for example diff_raster.py.
- impact: removes a sub-millimetre to 2 px registration bias in the stereo and silhouette fits.
- verify: a synthetic sphere rendered with known K should round-trip with zero mean reprojection offset through each path.
- risk: the tuned thresholds (CMAXPX, ncc_min) may need small re-tuning.

### XCUT-7. There are six triangle rasterisers; the two used most are slow per-triangle Python loops
- category: waste-time
- severity: P2
- confidence: medium. Timings are not measured.
- location:
  - src/moppet/stages/diff_raster.py:62-145 (rasterize_zbuffer_np: perspective-correct, Python loop over faces)
  - src/moppet/eval/render_passes.py:225-352 (_rasterize_buffers: Python loop, depth and barycentrics interpolated affinely at line 320 `z_sub = w0 * za + w1 * zb + w2 * zc`)
  - src/moppet/fit3d/sfs_fit.py:14-39 (id_buffer: vectorised torch, but it drops any triangle whose bbox exceeds `smax` px)
  - src/moppet/fit3d/dense_fit.py:25 (_zbuffer_visible)
  - src/moppet/stages/hair_gaussian_splats.py:455-482 (painter's algorithm with mean depth)
  - src/moppet/fit3d/body_cam.py:25 and mv_fit.py:246 (cv2 silhouette fills)
  - src/moppet/fit3d/sweep_fit.py:670-675 (point-splat z-buffer)
- anchor (diff_raster.py:104-107):
```
    valid_f = np.nonzero(in_front & (min_x <= max_x) & (min_y <= max_y))[0]
    for fi in valid_f:
        x0, x1 = int(min_x[fi]), int(max_x[fi])
        y0, y1 = int(min_y[fi]), int(max_y[fi])
```
- problem:
  - refine_face rasterises again every 15 of `refine_steps` (default 120) steps, for each view (refine_face.py:571-573). bake_skin_pbr rasterises once per view (806).
  - A per-face loop over a subdivided HD head likely costs seconds per call.
  - render_passes depth is not perspective-correct, which disagrees with diff_raster.
  - id_buffer's `smax` cut (40 in sweep_fit) drops large torso triangles from the occlusion depth map in `_depth_map`.
- evidence: the code cited above.
- fix: keep one vectorised torch rasteriser, based on id_buffer. Tile large triangles instead of dropping them (loop over bbox tiles of size smax), and use perspective-correct depth and barycentrics. Have rasterize_zbuffer_np, _rasterize_buffers and dense_fit._zbuffer_visible call it, and delete their loops.
- impact: probably a minute or more saved per fit_face, about 150 lines removed, and one depth convention.
- verify: diff face_idx and depth against the old rasteriser on a test mesh (should be identical apart from ties), then time fit_face.
- risk: tie-breaking and edge inclusion (`>= -1e-4` vs `>= 0`) change a few boundary pixels.

### XCUT-8. About 8.3K lines of src are reached only from tests, plus the tests themselves
- category: dead-code
- severity: P1
- confidence: high. I did not search outside src, eval, tests and web (Workbench may call the MCP tools but does not import these modules).
- location: all "tests-only" modules in the table. Tests that exercise only them: tests/unit/test_hair_3dgstrands.py (28), test_mv_align.py (42), test_sculpt_cycles.py (61); most of test_phase3_priors_sculpt_and_anim.py (eye_attach 128, blink 192, sculpt 247, calibrate 402, retarget 531, morph_regressor 648, body_wrap 698, mixer 754, pbr_synth 808); test_phase2…:290, 645 and 760; test_audit_addenda_and_integration.py:144-215.
- anchor (src/moppet/anim/__init__.py:12):
```
from moppet.anim.retarget import (
```
- problem: two different "sculpt_cycles" engines, a body regressor, Bézier pins, a mixer, retargeting, a morph regressor and others are never called by the build. They are kept passing by tests, and the package `__init__` re-exports load several of them at runtime (rig/__init__ → joint_from_vert, anim/__init__ → retarget, wardrobe/__init__ → transfer_weights).
- evidence: the import grep above. There are no lazy imports of these modules in pipeline, cli or mcp_server.
- fix: move the modules to an `experimental/` folder outside the package, or delete them. Delete the listed tests, and remove the re-exports from anim, rig, wardrobe, priors and mix `__init__.py`.
- impact: about 8.3K src lines and about 2K test lines removed; faster imports and test runs.
- verify: `pytest tests/unit` stays green after the trim, and `python -m moppet.cli build` on a small run produces the same output.
- risk: Workbench or users may import the `moppet.rig`/`moppet.anim` re-exports directly. Grep Workbench before deleting.

### XCUT-9. Nothing launches about 2K lines of unused modules and one Blender script, and the experiment harness keeps 2K eval-only lines alive
- category: dead-code
- severity: P2
- confidence: high
- location: fit3d/full_sil_fit.py, fit3d/phenotype_fit.py, priors/shape_model.py, priors/run_pixal3d.py, priors/mpfb2_population.py, eval/feature_pinmap.py, eval/ear_pinmap.py; blender/apply_hair_3dgstrands.py (300 lines); eval-only fit3d/cam_solve.py (1922) and fit3d/dense_fit.py (99), used by eval/run_cam_solve.py and run_approach_d.py
- anchor (blender/apply_hair_3dgstrands.py:157-159):
```
        hair_obj.parent = arm
        hair_obj.parent_type = "BONE"
        hair_obj.parent_bone = head_bone
```
- problem: these files grow the codebase and its search surface but no build uses them. apply_hair_3dgstrands.py has no launcher (grep for its stem finds only itself).
- evidence: grep for each stem in src, eval, tests and blender.
- fix: delete them. Keep run_pixal3d.py and mpfb2_population.py only if the owner still produces Pixal3D GLBs or the population npz by hand, and move them to a `tools/` folder. Move cam_solve and dense_fit next to their eval scripts, or delete them together with run_approach_d.py and run_cam_solve.py.
- impact: about 2.3K lines removed, or about 4.3K including the eval-only pair.
- verify: grep for the stems returns nothing, and the tests pass.
- risk: manual workflows that use them.

### XCUT-10. Rust wrapper functions (and their kernels) whose only Python callers are tests-only modules
- category: dead-code
- severity: P2
- confidence: high for the Python side. Not checked under rust/moppet_core, which was outside my search scope.
- location: src/moppet/anim/rust_ops.py:114-250 (eval_bary_attach), 344-423 (mixer_blend_morphs), 424-552 (pointmap_sculpt_step); src/moppet/rig/rust_ops.py:109-200 (eval_sparse_joint_regressor), 201-331 (rbf_bezier_displace), 392-489 (mesh_edge_quality); src/moppet/wardrobe/rust_ops.py:462-574 (transfer_skin_weights)
- anchor (anim/rust_ops.py:344):
```
def mixer_blend_morphs(
```
- problem: the callers are eye_attach_align, mixer, fit3d/sculpt_cycles, calibrate_expressions, joint_from_vert, body_regressor, bezier_pin_fit, body_wrap and transfer_weights, all of which are tests-only. Their parity tests (test_phase3…:854, test_phase2…:900, test_phase4…:727) keep the kernels built.
- evidence: grep for the seven names; every importer is tests-only (see the table).
- fix: when XCUT-8 removes the callers, also delete these wrappers, their `cb_*` symbol entries, the matching parity-test cases and the Rust kernels.
- impact: about 780 Python lines plus the Rust code.
- verify: the tests pass, and `moppet doctor` still reports Rust as loaded.
- risk: none once the callers are gone.

### XCUT-11. The "is this a usable head view" filename filter is written about 12 times with different token lists
- category: duplication
- severity: P2
- confidence: high
- location:
  - eval/score.py:263 and blender/render_eval_views.py:126: `02-`, body, standing, leaving, " - copy"
  - stages/bake_skin_pbr.py:685-689: `02-/04-/05-/06-` plus eye, iris, hand…
  - stages/hair_fit.py:189 and refine_face.py:350, 1493: `02-`, body, " - copy"
  - hair_gabor_conformed.py:121, 196, 251: `02-..06-`, "copy"
  - refine_face.py:1027-1047: kind and long token list
  - fit3d/body_cam.py:106-118, fit3d/hair_sil_fit.py:49-59, stages/ingest.py:380
  - stages/ingest.py:21-46 (classify_view_kind) is the only place that classifies by kind
- anchor (bake_skin_pbr.py:685-689):
```
    def _is_non_head(name: str) -> bool:
        lo = name.lower()
        return lo.startswith(("02-", "04-", "05-", "06-")) or any(
            t in lo for t in ("body", "standing", "leaving", " - copy", "eye", "iris", "hand", "palm", "nail", "teeth")
        )
```
- problem: the same photo can count as a head reference in one stage and be excluded in another. Examples: a 04- expression view is kept by hair_fit and score but dropped by bake. "copy" and " - copy" differ. Only some sites drop `leaving`. This produces inconsistent camera, texture and metric choices.
- evidence: grep for `startswith\(\(?"0[1-6]-|"copy" in|" - copy"`.
- fix: have `stages/ingest.py` compute flags once per view (for example `is_neutral_head: bool`, `is_body: bool`, `is_duplicate: bool`), store them in `ReferenceView` and in the cameras.json entries, and replace every inline filter with those flags. The canonical-view preference (03- over 01-) should become one helper.
- impact: one rule instead of about 12, and consistent view sets across stages.
- verify: a unit test checks the flags for the known 01-06 filename patterns, and every stage logs the same chosen views.
- risk: some stages will see slightly different view sets.

### XCUT-12. Five GLB-to-Z-up readers; only one applies scene-graph node transforms
- category: duplication
- severity: P2
- confidence: medium. Today's Blender exports parent meshes to the armature with object parenting (apply_hair.py:49, build_eyes_hd.py:223), so node transforms are probably identity. A bone-parented export (apply_hair_3dgstrands.py:157-159) or a non-identity root would break the readers that skip them.
- location:
  - src/moppet/priors/wrap_mpfb2.py:39-75 (load_target_mesh: applies `graph[node]` transforms)
  - src/moppet/stages/nricp_wrap.py:16-71 (load_glb_positions_and_faces: iterates `meshes`, ignores nodes; used by hair_fit.py:167, hair_volume.py:115, refine_face.py:1002 on Pixal3D GLBs)
  - src/moppet/fit3d/body_cam.py:94-96 and src/moppet/cli.py:206-215 (`scene.geometry` without transforms)
  - src/moppet/fit3d/full_sil_fit.py:32-49
- anchor (body_cam.py:96):
```
        v = np.asarray(g.vertices, np.float64); Vs.append(np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)); Fs.append(np.asarray(g.faces) + off); off += len(v)
```
- problem: the axis mapping is the same everywhere, but any GLB whose nodes carry rotation, translation or scale (common for TRELLIS and Pixal3D outputs) is read incorrectly by four of the five copies. The mistake is silent: the meshes come out misplaced but the code runs.
- evidence: the code cited above.
- fix: move `load_target_mesh` into `core/mesh_io.py` as `load_glb_zup(path, apply_node_transforms=True)`. Make nricp_wrap.load_glb_positions_and_faces, body_cam, cli render-passes and full_sil_fit call it. Delete the hand-written accessor reader in nricp_wrap (mesh_io.read_glb can stay for extras).
- impact: about 70 lines removed and one GLB-reading behaviour.
- verify: compare vertex bounds of character_final.glb and of a Pixal3D GLB loaded both ways; they should be equal when transforms are identity.
- risk: if a current GLB has a non-identity root, the results change, which corrects them.

### XCUT-13. Further shader maths errors in moppet-materials.js: cornea specular scaled by opacity, micro-normal in the wrong space, SSS light with no lights
- category: bug
- severity: P2
- confidence: high for the cornea and micro normal, medium for the SSS fallback
- location: web/moppet-materials.js:236-251 (buildCorneaMaterial), 152-157 (micro normal), 184-196 (SSS)
- anchor (152-156):
```
        if (uHasMicroNrm > 0.5) {
          ...
          vec3 mn = texture2D(uMicroNrm, vUv * uMicroTile).xyz * 2.0 - 1.0;
          normal = normalize(normal + vec3(mn.xy * uMicroScale * distFade, 0.0));
```
- problem:
  - Cornea: with `transparent: true, opacity: 0.03` and normal blending, the specular output is also multiplied by 0.03. The "crisp catchlights" are effectively gone.
  - Micro normal: `mn.xy` is tangent-space but is added to the view-space `normal`. The perturbation is therefore screen-aligned and gets large at grazing angles.
  - SSS: with no directional lights (only point, spot or environment lighting), `wrapAccum == 0` makes the code use `vec3(1.0)` as the light, so skin glows in a dark scene. With several lights the result is averaged rather than summed.
- evidence: the code lines cited.
- fix:
  - Cornea: use `transmission: 1.0, opacity: 1.0, thickness: 0.0005, ior: 1.376` (a physical transmission lens) instead of low opacity.
  - Micro normal: apply `mn` through the TBN (`tbn` when USE_NORMALMAP_TANGENTSPACE, otherwise build one from the derivatives as the hair code does), then normalise.
  - SSS: use `vec3(0.0)` when there are no directional lights, add the point-light terms, and sum instead of averaging.
- impact: correct eye highlights and pores, and skin that does not glow without lights.
- verify: close-up eye and skin renders under the Portrait Studio preset and in a scene lit only by point lights.
- risk: the overall look changes, so re-tune the strengths. This only shows up after XCUT-1 is fixed, at least for the micro normal.

### XCUT-14. Self-intersection and fold counters exist three times with different definitions
- category: duplication
- severity: P2
- confidence: medium
- location: eval/blendshape_checks.py:355-411 (self_intersecting_pairs: segment-triangle test, coplanar overlaps not detected, shared-vertex pairs excluded; fold_overs); eval/mesh_checks.py:264-330 (tri_tri_intersect_torch / self_intersections: detects coplanar overlaps, tolerance-based); blender/mesh_hygiene.py:805-825 (_edge_neighbours_np / _fold_overs_np, a copy of blendshape_checks.fold_overs) and its BVHTree.overlap counts at 171-172, 739-741 and 962-964; src/moppet/eval/feature_pinmap.py:95-110 (a fourth flip counter)
- anchor (blendshape_checks.py:356-358):
```
    """Exact-ish self-intersection among triangles ``tri_ids`` (default all). Pairs that share a vertex index
    are excluded.  Returns an (m,2) int array of global triangle id pairs (i<j).  Coplanar overlaps are not
    detected (documented limitation)."""
```
- problem: hygiene reports "0 self-intersections" using BVH overlap with an epsilon, while the blendshape and ROM checks and the export checks use different exact tests. The counts disagree, so a mesh can pass one gate and fail another.
- evidence: the docstrings and code cited above.
- fix: keep eval/mesh_checks.tri_tri_intersect_torch plus a shared broad phase as the single definition. Make blendshape_checks.self_intersecting_pairs call it. Have mesh_hygiene import fold_overs and edge_neighbours from one numpy module placed beside it (Blender's Python can import it the way it imports build_lashes_brows).
- impact: one definition of "intersecting" and about 80 lines removed.
- verify: run run_hygiene and blendshape_checks on one character; they should report identical pair counts.
- risk: blendshape tests with hard-coded counts may need updating.

### XCUT-15. Mesh-Laplacian builders copied about 7 times with two different normalisations
- category: duplication
- severity: P3
- confidence: high
- location:
  - Random-walk form `I − D⁻¹A`: src/moppet/stages/nricp_wrap.py:92-105 (build_uniform_laplacian), fit3d/sweep_fit.py:698-703, fit3d/hair_sil_fit.py:86-89, stages/refine_face.py:1347-1353
  - Combinatorial form `D − A`: fit3d/mv_fit.py:298-300 (_spectral_basis), fit3d/sweep_fit.py:231-232 and 935-939
  - Plus priors/body_wrap.py:58 (_build_harmonic_laplacian)
- anchor (mv_fit.py:299-300):
```
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); A = (A + A.T).tocsr()
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
```
- problem: the two forms differ in scale by the vertex degree (about 6×), so weights such as `w_laplacian`, `gamma` and `lam` are not comparable between fitters. The edge-extraction code is copied each time.
- evidence: grep for `coo_matrix\(`.
- fix: add `mesh_adjacency(faces, n)` and `uniform_laplacian(faces, n, kind="rw"|"comb")` to core/mesh_io.py and replace the inline copies. Keep each call site's current `kind` so results stay identical.
- impact: about 40 lines removed and an explicit normalisation at each call.
- verify: assert numerical equality of L at each site before and after on the HD head.
- risk: none.

### XCUT-16. Unit tests that pass whatever the behaviour, or are environment-dependent and slow without a marker
- category: quality-limit
- severity: P3
- confidence: high
- location:
  - tests/unit/test_phase1_lookdev_and_hair.py:226-263: only checks that tokens appear in the shader source, and fails outright if the sibling Workbench repo is missing (`assert js_workbench.is_file()`).
  - tests/unit/test_phase4_wardrobe_lod_passes_and_mcp.py:592-601: asserts that the no-op tools from XCUT-3 return `ok`.
  - tests/unit/test_mesh_checks.py:140-144: `test_torus_clean_and_gpu_cpu_agree` never compares GPU with CPU, and runs on CUDA whenever it is available.
  - tests/unit/test_phase3_priors_sculpt_and_anim.py:692: `extract_dinov2_embeddings(...local_files_only=True)` loads DINOv2 if it is cached, with no slow or GPU marker.
- anchor (test_phase1…:233-235):
```
    assert js_workbench.is_file(), f"Missing Workbench mirror at {js_workbench}"
    src_w = js_workbench.read_text(encoding="utf-8")
    assert src_c == src_w, "web/moppet-materials.js and Workbench/src/shell/moppet-materials.js diverged!"
```
- problem: these tests give false confidence (they missed XCUT-1, XCUT-2 and XCUT-3) or fail and run slowly depending on the machine.
- evidence: the code cited above.
- fix: skip with `pytest.skip` when Workbench is absent. Replace the token checks with a headless compile check (node plus three's ShaderChunk resolution) that asserts `#define USE_UV` is present, or delete them. Delete the no-op tool assertions together with XCUT-3. Either compare GPU and CPU in the torus test or rename it. Add `@pytest.mark.slow` to the DINOv2 path or force `allow_fallback` only.
- impact: the tests catch real regressions and run in a predictable time.
- verify: `pytest -m "not slow"` passes on a machine without Workbench or a GPU.
- risk: none.

## Checked and found sound
- The Umeyama/Kabsch copies (nricp_wrap.py:74, cam_solve.py:759, sweep_fit.py:684-694, eye_attach_align.py:499) agree: dst = s·R·src + t, with the reflection fix applied. They are duplicates but not inconsistent.
- The glTF Y-up to Z-up mapping `(x, -z, y)` is the same at all six sites (nricp_wrap, wrap_mpfb2, body_cam, cli, full_sil_fit, cam_solve).
- The area-weighted vertex-normal copies (mesh_io.py:179, diff_raster.py:38, bezier_pin_fit.py:476, body_wrap.py:45, mixer.py:431, mesh_hygiene.py:828) compute the same thing.
- The OpenCV-K to Blender camera mapping is identical and has the correct signs in render_eval_views.py:67-71 and render_passes.py:89-93. The K rescaling in render_passes._scale_camera_to_res and bake_skin_pbr.py:804-805 matches the +0.5 pixel-centre convention.
- All 17 Blender scripts have a launcher (run_blender_script, eval subprocess calls, or imports from other Blender scripts) except blender/apply_hair_3dgstrands.py.
- moppet-materials.js has no per-frame code. All shader work happens in onBeforeCompile, uniform objects are per material, and `customProgramCacheKey` reuse is correct.
- Auxiliary data textures (SSS, micro normal, zone mask, cavity, wrinkle, flow, dye) are loaded with `NoColorSpace` (line 714 passes `false`), which is correct for data maps.
- The TPS/RBF hair warp exists only once (hair_fit.py:79-124, scipy RBFInterpolator), with no copies.

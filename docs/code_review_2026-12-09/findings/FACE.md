# Findings: FACE

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `FACE` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/FACE.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
`run_fit_face` (src/moppet/stages/refine_face.py) loads `base_hd_head.npz` and the landmark map. Optionally it wraps the mesh onto a Pixal3D GLB (Stage 2A, `stages/nricp_wrap.py`, one Blender render plus MediaPipe), then solves one camera per view: PnP for front and 3/4 views, a landmark-scaled canonical camera for profiles. It builds view targets from landmarks, Marigold normals, skin masks and silhouette contours.
In monocular mode it then runs these steps in order:
- a rigid ear sculpt when bare silhouettes exist;
- a stiffness field (region caps and floors plus graph diffusion);
- the PyTorch optimisation `refine_face_differentiable`, followed by a 94 % mirror blend and one Laplacian pass;
- Taubin smoothing of the displacement field, semantic nudges, the lip-seam seal and an automatic eyelid hood.
After that it re-solves all cameras, transfers the 67 morphs (Sumner-Popovic), and writes `face_fitted.npz` and `cameras.json`. One Blender launch (`blender/apply_face_fit.py`) then writes the basis and shape keys, re-seats eyes and teeth, rebuilds lashes, and exports `face_fitted.blend` and `.glb`.
With `known_cameras` set, `fit3d.sweep_fit` replaces the optimisation. The `priors/` package is almost entirely off the pipeline path: only `wrap_mpfb2.align_prior_to_base` and `load_target_mesh` are used, and only by the hair stage.

## Findings

### FACE-1. The "submental" stiffness mask has no upper bound, so it caps stiffness at 0.18 on the whole head in every bare-silhouette run
- category: bug
- severity: P1
- confidence: high. I did not measure how much the tuned Vela result depends on this behaviour.
- location: `src/moppet/stages/refine_face.py:1384-1386` (run_fit_face, stiffness field)
- anchor:
```
z_chin = float(neutral_verts[rmasks["jaw"], 2].min()) if rmasks.get("jaw") else 1.48
submental = (neutral_verts[:, 2] >= z_chin - 0.045) & (head_weight > 0.25)
eff_stiff[submental] = np.minimum(eff_stiff[submental], 0.18)
```
- problem: `z_chin` is the lowest jaw vertex. The mask keeps every vertex from 45 mm below that point upward, which is the entire head and upper neck, not the region under the chin.
  - The base stiffness from `blender/build_base_hd.py:317-322` is overridden: inner_mouth 0.92, ears 0.65 (just raised to 0.88 on line 1383), scalp 0.55, and the `1-head_w` neck taper all drop to at most 0.18.
  - The floors applied afterwards only restore eyelids, lips and ears. The oral cavity, nose and neck seam stay almost free.
  - Example: a neck-seam vertex at hw = 0.3 goes from free_w = 0.21 to about 0.25 (head-weighted).
  - Result: the mouth bag and seam can drift under the Laplacian coupling.
- evidence: I read lines 1370-1407. The base stiffness values are at `build_base_hd.py:306-322`.
- fix: bound the band, for example `(z >= z_chin - 0.045) & (z <= z_chin + 0.010) & (y > chin_y)`, using landmark 152 for the chin. Remove the absolute `1.48` fallback: skip the block when there is no `jaw` region.
- impact: restores the intended protection of the inner mouth and neck seam on every bare-silhouette run.
- verify: unit test that only vertices below the chin and behind landmark 152 get the 0.18 cap. On Vela, compare `05_eval` landmark error, silhouette IoU and the hygiene self-intersection counts before and after. Results will change.
- risk: Vela's current tuning may rely on the freed jaw or neck. Re-check the jawline silhouette metric.

### FACE-2. The final camera re-solve relabels every PnP camera as "profile_calibrated", which breaks downstream camera selection
- category: bug
- severity: P1
- confidence: high
- location: `src/moppet/stages/refine_face.py:1529-1609` (run_fit_face, final re-solve), mainly line 1563; also lines 1237-1242 and 1606-1608
- anchor:
```
R_f, t_f, K_f = solve_camera_pnp(lm_3d[use_idx], lm_px[use_idx], rv.width, rv.height)
...
solved_cameras[rv.name]["method"] = "profile_calibrated"
```
- problem: after the re-solve, no front or 3/4 camera is tagged `pnp_landmarks`.
  - `bake_skin_pbr.py:693-705` computes `has_calibrated_head` from `pnp_landmarks`, `known_camera` or `silhouette_orbit+landmarks`. It is therefore False in monocular runs, and the guessed `canonical_portrait` profile cameras are no longer excluded from the 4K skin projection.
  - `blender/render_eval_views.py:130` loses its `pnp_landmarks` preference.
  - In known-camera mode nothing ever writes `method="known_camera"`. Views created by `setdefault` (line 1237) have no method at all, so `fit3d/body_cam.py:109` re-solves those authoritative cameras by silhouette orbit.
  - The re-solve also wastes work in known-camera mode: lines 1529-1605 run all the PnP and profile solves, then line 1606 overwrites them.
  - Lines 1529-1605 duplicate lines 1066-1146 almost line for line.
- evidence: I grepped `get("method")` in src, blender and eval: bake_skin_pbr.py:694, 704 and 711; render_eval_views.py:130; body_cam.py:109; full_sil_fit.py:260 and 347; hair_sil_fit.py:61. I grepped `"known_camera"` and found no writer anywhere.
- fix: extract one `_solve_view_camera(rv, verts, head_v, landmark_map, params) -> (R, t, K, method)` and call it at both sites, so the method keeps the label of the path that ran. In known-camera mode, set `method="known_camera"` at line 1241 and at line 1608, and skip the re-solve loop for names in `known_cams`.
- impact: the skin bake again drops uncalibrated profile cameras when a PnP head camera exists, eval renders prefer PnP cameras, known cameras are never overwritten, and about 80 duplicated lines go away.
- verify: after fit_face, assert that `cameras.json` front and 3/4 entries have `method == "pnp_landmarks"`. Compare the `03_skin` bake (seam and ghosting on profile cheeks) and Tier A landmark error before and after.
- risk: the skin bake view set changes, so texture results change.

### FACE-3. The agent's morph-preset and Bezier-pin edits are silently ignored, and each one still triggers a full fit_face→eval rebuild
- category: bug
- severity: P1
- confidence: high
- location: `src/moppet/mcp_server.py:414-431` and `446-461`; `src/moppet/schema.py:195-198`; `src/moppet/stages/refine_face.py` (run_fit_face reads neither field)
- anchor:
```
recipe.face = recipe.face.model_copy(update={"bezier_pins_path": str(pins_path)})
...
out["build"] = proj.build(from_stage="fit_face", to_stage="eval")
```
- problem:
  - `moppet_refine_bezier_pins` writes `bezier_pins_path`, but nothing reads it.
  - `moppet_refine_morphs` stores the weights in `recipe.base.targets`, which only the base stage uses, and sets `morph_preset_path`, which nothing reads. It then rebuilds from `fit_face`, so the base is never rebuilt.
  - Both tools return `ok: True` and run several minutes of fit, skin, hair and eval for an identical result.
  - `enable_auto_rerig` and `enable_sculpt_cycles` are also never read.
- evidence: I grepped `bezier_pins_path|morph_preset_path|enable_auto_rerig|enable_sculpt_cycles` over src, blender, eval and tests. The only hits are mcp_server.py and schema.py.
- fix: either implement them (apply `morph_preset.json` weights as `morph_deltas` before Stage 2A; add Bezier pins as a 2D landmark-like loss term) or rebuild morph edits `from_stage="base"`. Until then, make the Bezier tool return `ok: False, reason: "not implemented"` and drop its rebuild. Remove the two unused booleans from `FaceFitParams`.
- impact: removes silent no-ops and saves one full rebuild per agent edit.
- verify: test that changing `morph_preset_path` changes `face_fitted.npz` verts, or that the tool reports not-implemented.
- risk: none for the honest-failure option.

### FACE-4. Known-camera mode always uses the MPFB2 canonical landmark map, whatever the base mesh
- category: bug
- severity: P1
- confidence: high on the code path. I did not run known-camera mode on Vitruvian.
- location: `src/moppet/stages/refine_face.py:1304-1313` (run_fit_face, known-camera branch)
- anchor:
```
can_lm_p = Path(__file__).resolve().parents[3] / "assets" / "landmark_map_mpfb2_hd_canonical.json"
lm_src = json.loads(can_lm_p.read_text(encoding="utf-8")) if can_lm_p.exists() else landmark_map
```
- problem: the asset holds face indices and barycentrics for the MPFB2 HD topology. On any other base (for example Vitruvian, `blender/build_vitruvian_cc0.py`), the face indices point at unrelated triangles, or raise IndexError if out of range. `sweep_fit.fit_n1` then pulls the face toward 478 wrong 3D anchors without any error.
- evidence: `BaseTopologyManifest` has `adapter_id`, `vertex_count` and `face_count` (schema.py:42-46). None of them is checked here.
- fix: use the canonical map only when `manifest.adapter_id` starts with `mpfb2_hd` and `max(face_idx) < manifest.face_count`. Otherwise use the run's `landmark_map`. Better: let the manifest carry the path of its canonical landmark map.
- impact: correct landmark correspondences on every non-MPFB2 base in known-camera mode.
- verify: unit test with a manifest whose adapter_id is not MPFB2: `lm_src` must be the run map. Compare the landmark metric on a Vitruvian known-camera run.
- risk: MPFB2 runs are unchanged.

### FACE-5. Absolute-coordinate and absolute-millimetre constants tied to the Vela/MPFB2 head (size, height, face plane)
- category: quality-limit
- severity: P1
- confidence: high that these are absolute. Medium on how badly each one misfires; I checked them only against the reported 78 mm Vitruvian skull.
- location and anchors (each line must change):
  - `refine_face.py:730-736` (_align_ears_to_bare_refs): the fallback ear box is in world height: `(neutral_verts[:, 2] > 1.518) & (neutral_verts[:, 2] < 1.662)` and `np.abs(x) > 0.056`, `-0.105 < y < 0.025`. It only works for a head at this stature.
  - `refine_face.py:743, 880, 926, 936, 949-950, 914`: outer pinna `|x| > 0.066`; `w_outer = clip((x*s - 0.062)/0.014)`; helix dome centred at 0.074 (sigma 0.009); corner tuck `clip((x*s - 0.075)/0.008)` with a fixed 4.2 mm; `face_lock = y < -0.102 | |x| < 0.036`. On a skull 6-8 mm wider, the whole outer ear sits above 0.075, so the 4.2 mm inward tuck hits the entire upper pinna and the dome Gaussian misses it.
  - `refine_face.py:1384`: chin fallback `1.48` m (see FACE-1).
  - `refine_face.py:1393-1394`: inner/outer eyelid split at `abs(x) < 0.024`.
  - `refine_face.py:1455-1469`: tear-duct and mentolabial bands `abs(x) - 0.0145`, `y < -0.105`, `y < -0.100`, sigmas 7.5, 12, 28 and 11 mm. The y thresholds assume the face plane sits at y ≈ -0.10 to -0.12.
  - `refine_face.py:526-531`: the submental box is relative to the chin but uses absolute sizes (44, 62, 32 mm). Line 538: max displacement 24 or 12 mm.
  - `refine_face.py:378-384`: lip-seam band of 13 mm, 3.8 mm and 1.2 mm. Lines 319 and 327: seam guards of 2.5 and 5 mm.
  - `blender/apply_face_fit.py:375`: fallback eye centre `[sign_l * 0.029, -0.122, 1.582]` in world coordinates. Line 187: eyeball always scaled by `scale_e = 0.94`. Lines 238-251: teeth window of 36, 12 and 15 mm; teeth and tongue always shrunk 0.92/0.90 and pushed back at least 2.5 mm, even when `needed < 0`. Lines 394-396: lash lengths 9.2 and 6.4 mm, commented "matching Vela's eye shape".
- problem: these encode one subject and one base mesh. On another head size, stature (z), face depth (y) or base mesh, the masks select the wrong vertices and the sculpts land in the wrong place. The ear block is the clearest case.
- evidence: I read every block above. `apply_semantic_sculpt_nudges` (lines 230-330) already shows the right pattern, with every offset expressed in units of `ipd` from `manifest.eye_sockets`.
- fix:
  - Express every threshold through head-relative anchors: `ipd` and `eye_mid` from `manifest.eye_sockets`; the 3D landmark positions `lm3` (chin 152, inner canthi 133/362, lips 13/14, nose 4) from `landmark_map`; ear percentiles of `|x|` over `region_masks["ears"]`, with root = p10 and tip = p95, and 0.062, 0.066, 0.074 and 0.075 replaced by fractions between them.
  - Remove the world-coordinate fallbacks (ear box, 1.48, the eye centre) and return early instead.
  - In apply_face_fit, only push teeth back when `needed > 0`, and derive lash length from the eye-socket radius.
- impact: the stage works on other heads and bases without retuning.
- verify: run fit_face on Vela, where results must stay nearly the same (compare `feature_pinmap` and `ear_pinmap` errors and silhouette IoU), and on one Vitruvian or other synthetic GT subject (`eval/score_gt.py`).
- risk: small numerical changes on Vela. Compare the metrics named above.

### FACE-6. Human-only assumptions crash fit_face on manifests without eye sockets, even when every nudge is zero
- category: bug
- severity: P2
- confidence: high
- location: `refine_face.py:231-232` (apply_semantic_sculpt_nudges, called unconditionally at line 1482); `refine_face.py:1452-1453` (Taubin block)
- anchor:
```
eye_l = np.asarray(manifest.eye_sockets["left"].center, dtype=np.float64)
eye_r = np.asarray(manifest.eye_sockets["right"].center, dtype=np.float64)
```
- problem: `eye_sockets` defaults to `{}` (schema.py:61), and `species_tier` allows `quadruped_cc0` and `custom_species_autorig`. In monocular mode both sites raise KeyError before any nudge amount is checked. Lines 1428-1431 and 1452 also assume two human eye sockets.
- evidence: schema.py:59-61. Line 1482 calls the function with no guard.
- fix: in `apply_semantic_sculpt_nudges`, return the input when all nudge parameters are 0 or when `"left"`/`"right"` are missing. In the Taubin block, skip `tear_w` when there are no eye sockets, and use `region_masks.get(...)` throughout.
- impact: fit_face runs on non-human or custom manifests.
- verify: unit test calling `run_fit_face` (or both helpers) with `eye_sockets={}`.
- risk: none.

### FACE-7. The automatic eyelid hood is computed from the photo alone, so it double-counts the aperture the landmark loss already fitted
- category: quality-limit
- severity: P2
- confidence: medium. I did not measure the fitted mesh's aperture on Vela.
- location: `refine_face.py:1489-1524` (run_fit_face)
- anchor:
```
ear = 0.5 * (ear_r + ear_l)
eff_hood = float(np.clip((0.24 - ear) * 0.60, -0.14, 0.05))
```
- problem: the photo's eye aspect ratio (landmarks 159/145 over 133/33) is compared with a fixed 0.24, not with the fitted mesh. Those same lid landmarks carry weight 7.2 in the landmark loss (`stages/features.py:56-58`), so the optimiser has already moved the lids toward the photo. The blink or eyeWide morph is then added on top. The 0.24 also implicitly assumes the base mesh's rest aperture, which will differ on another base.
- evidence: I read features.py:35-66 and refine_face.py:1489-1524.
- fix: compute the mesh aspect ratio from `lm3` (the 3D landmarks on `verts_cur`) projected through the front camera already in `solved_cameras`, and set `eff_hood = k * (mesh_ear - photo_ear)` with the same clamps.
- impact: lids match the photo instead of over-closing or over-opening.
- verify: compare front-view eyelid landmark error (`feature_pinmap` eye group) before and after. Results change.
- risk: Vela's lid look shifts slightly.

### FACE-8. The final fit is forced 94 % symmetric whatever `w_symmetry` is, on top of a 100 % symmetric N-RICP
- category: quality-limit
- severity: P2
- confidence: high
- location: `refine_face.py:695-699` (refine_face_differentiable); also `stages/nricp_wrap.py:256-264`, called from refine_face.py:1006
- anchor:
```
final_disp = 0.94 * (0.5 * (final_disp + final_disp_mir)) + 0.06 * final_disp
```
- problem: setting `w_symmetry` to 0 still yields a face that is 94 % mirrored, and Stage 2A's wrap is fully mirrored. Real asymmetries (jaw, nose deviation, ear height) can never be represented, and the landmark residual on asymmetric subjects stays high. The 0.94 constant is not a parameter.
- evidence: lines 695-699 do not read `params.w_symmetry`. nricp_wrap.py:264 averages 50/50 unconditionally.
- fix: make the blend `s = min(1.0, params.w_symmetry / 0.4) * 0.94`, which keeps today's value at the default 0.4. Give `non_rigid_icp_wrap` a `symmetry` argument fed from the same parameter.
- impact: asymmetric subjects become fittable, and the agent's `w_symmetry` control has an effect.
- verify: at the default the output must be bit-identical. At `w_symmetry=0` on an asymmetric synthetic GT subject, compare `eval/score_gt.py` vertex error.
- risk: none at the defaults.

### FACE-9. The optimisation loop calls a per-triangle Python rasteriser, and computes normal renders for silhouette-only views
- category: waste-time
- severity: P1
- confidence: medium. I did not time it. The code path is certain.
- location: `refine_face.py:567-582` (refine_face_differentiable) calling `stages/diff_raster.py:62-145` (rasterize_zbuffer_np) through `render_differentiable_marigold_normals`
- anchor:
```
if step % 15 == 0:
    pv["cached_rast"] = None
pred_n, valid, pv["cached_rast"] = render_differentiable_marigold_normals(
```
- problem:
  - Every 15 steps and for every view, `rasterize_zbuffer_np` copies the vertices to CPU and runs a Python `for fi in valid_f:` loop over every head triangle, with no backface culling and roughly 30k+ triangles per call. At the default 120 steps that is 8 refreshes × 3-5 views = 24-40 CPU rasters inside the GPU loop.
  - When a view has a contour but `w_normal == 0` or no normal map, the full normal interpolation (H×W×3×3 gather plus normalisation, with autograd) still runs every step only to obtain `cached_rast`.
- evidence: I read diff_raster.py:62-189 and refine_face.py:554-614.
- fix:
  - Replace the rasteriser with a vectorised torch version on the GPU. A tile-binned scatter of per-face depth with `torch.Tensor.scatter_reduce_(..., "amin")` on packed depth and face id is enough, because only face id and barycentrics are needed. The Rust cdylib is an alternative. Do not use nvdiffrast (NVIDIA non-commercial licence).
  - Cull back faces by area sign.
  - When `need_norm` is False, call only the raster (face buffer) and skip `render_differentiable_marigold_normals`.
- impact: likely tens of seconds per fit_face run, or more at raster_size 320.
- verify: time `refine_face_differentiable` before and after. Assert identical `face_buf` on a fixed mesh, or above 99.9 % pixel agreement if the tie-breaking differs. Compare `loss_norm`, `loss_sil` and the final landmark error.
- risk: small numerical differences at pixel ties. Compare silhouette IoU.

### FACE-10. No fold or self-intersection check before `face_fitted.npz` is saved; cleanup happens later in eval, after skin and hair used the uncleaned mesh
- category: bug
- severity: P2
- confidence: high on the flow. Medium on how often folds occur.
- location: `refine_face.py:1651-1662` (save) and the unguarded geometry edits before it: `_align_ears_to_bare_refs` (corner tuck, lobe drop), Taubin, `apply_semantic_sculpt_nudges` (up to ±8-10 mm with lip sigmas near 0.09·ipd), `_seal_center_lip_seam`, the hood bake. Consumer: `src/moppet/pipeline.py:144-148` → `eval/run_hygiene.py:588-597`.
- anchor:
```
fitted_npz = out_path / "face_fitted.npz"
np.savez_compressed(
    fitted_npz,
    verts=verts_cur.astype(np.float32),
```
- problem: the anti-fold barrier (`loss_fold`) only acts inside the optimiser; everything after it is unchecked.
  - Stage 3 (skin bake and camera projection) and Stage 4 (hair fit) consume this possibly folded mesh.
  - The eval stage then runs `run_hygiene.py --in-place`, which overwrites `02_face/face_fitted.npz` with a cleaned version. The copy that stages 3 and 4 used no longer exists.
  - The `.bak` is written only `if dst.exists() and not bak.exists()`, so after a re-run it holds the first run ever, not the latest pre-clean mesh.
- evidence: I read run_hygiene.py:505-599 and pipeline.py:135-148. The only fold barrier is at refine_face.py:644-650.
- fix: at the end of run_fit_face, before saving, run `clean_rest_mesh(verts_cur, neutral_verts, faces)` and `clean_morph_deltas`. Move both from `eval/run_hygiene.py` into `src/moppet` (wrap_mpfb2.py:566-574 already imports them through a sys.path hack). Record the flipped-face count versus neutral (`flipped_vs_neutral`) and the cleanup statistics in `face_fit_report.json`. Then the eval in-place step no longer needs to replace the face npz: limit it to the 04_hair files, or skip it when the file is unchanged.
- impact: stages 3 and 4 work on the same mesh that eval scores, and the stale `.bak` goes away.
- verify: the report's flip count is 0 after fit. The hygiene log shows no change on face_fitted.npz. Compare Tier A metrics.
- risk: cleanup adds time to fit_face (measure it). Small vertex changes before the skin bake.

### FACE-11. Pixal3D alignment is re-rendered in Blender on every fit, with no cache, and is implemented twice
- category: duplication
- severity: P2
- confidence: high on the code. Medium on whether the hair stage gets the same GLB.
- location: `refine_face.py:1001-1015` → `stages/nricp_wrap.py:123-187` (align_target_head_by_landmarks); `priors/wrap_mpfb2.py:151-275` (align_prior_to_base, used by `stages/hair_3dgstrands.py:91-102`); `priors/wrap_mpfb2.py:369-595` (wrap_mpfb2_head) duplicates `nricp_wrap.non_rigid_icp_wrap`
- anchor:
```
for yaw_deg in (0.0, 180.0, 90.0, 270.0):
    ...
    trimesh.Trimesh(vertices=v_gltf, faces=target_faces, process=False).export(str(glb_use))
    res = run_blender_script("render_target_glb_front.py", ...
```
- problem:
  - Every fit_face with `coarse_target_mesh` launches Blender (`render_target_glb_front.py`) and MediaPipe on an unchanged GLB, including each agent refine iteration.
  - `align_prior_to_base` does the same job with up to 4 sequential Blender launches. Each one exports a rotated GLB (`_rot_*.glb`) and leaves it and `_prior_front_*.png` in work_dir.
  - Its `except Exception` silently falls back to Sim(3) ICP, with only a print.
  - `hair_fit.py:162` passes `pixal3d_head_glb = recipe.face.coarse_target_mesh` when there is no `target_volume_mesh`, so the same GLB can be aligned twice per build.
  - `wrap_mpfb2_head` (the "improved" wrapper) is used only by its own CLI `main`. Its symmetry formula `delta = (1-sw)*delta + sw*delta_mir` (line 559) returns the mirror image, not a symmetric field, at `sw = 1`.
- evidence: I grepped `wrap_mpfb2|align_prior_to_base|align_target_head_by_landmarks`. The only pipeline callers are hair_3dgstrands.py:30/92 and refine_face.py:1003.
- fix: keep one aligner (the yaw-trying, trimmed-Umeyama `align_prior_to_base`). Render all 4 yaws in one Blender call by orbiting the camera instead of re-exporting rotated GLBs. Cache the result (similarity transform, landmark indices and 3D points) in `<run>/02_face/prior_align.json`, keyed by the SHA-1 of the GLB bytes plus the base npz mtime, and let the hair stage reuse it. Delete the `_rot_*.glb` temp files. Either switch Stage 2A to `wrap_mpfb2_head` or delete it, and fix the symmetry formula to `0.5*(delta + delta_mir)*sw + (1-sw)*delta`.
- impact: removes 1-5 Blender launches per fit_face or hair run (several seconds each) and one duplicate module.
- verify: a second fit_face run logs a cache hit and launches no Blender for alignment. The aligned vertices match to 1e-9.
- risk: the cache must be invalidated when the base mesh changes.

### FACE-12. Most of `moppet.priors` is dead in the pipeline, and its `__init__` eagerly imports the dead parts
- category: dead-code
- severity: P3
- confidence: high
- location: `src/moppet/priors/__init__.py:3-16`; `priors/shape_model.py` (whole file); `priors/mv_align.py`; `priors/morph_regressor.py`; `priors/body_wrap.py`; `priors/run_pixal3d.py`; `priors/mpfb2_population.py`
- anchor:
```
from moppet.priors.body_wrap import (
...
from moppet.priors.morph_regressor import (
```
- problem: I grepped `wrap_mpfb2|mv_align|morph_regressor|mpfb2_population|run_pixal3d|body_wrap|shape_model|ShapeModel|align_multiview_vh|predict_morph_weights|body_wrap_mesh` over src, blender, eval, tests and web.
  - `ShapeModel`: no reference at all.
  - `mv_align`: tests only (test_mv_align.py).
  - `morph_regressor` and `body_wrap`: `__init__` re-export and tests only.
  - `run_pixal3d` and `mpfb2_population`: CLI `__main__` only. `phenotype_fit.py:2` mentions the population only in its docstring.
  - Because hair_3dgstrands imports `moppet.priors.wrap_mpfb2`, the package `__init__` runs and imports morph_regressor (torch.nn, cv2) and body_wrap (`moppet.rig.rust_ops`) on the hair path.
- fix: empty `priors/__init__.py` and update the tests to import the submodules directly. Delete `shape_model.py`. Move `mv_align`, `morph_regressor`, `body_wrap`, `run_pixal3d` and `mpfb2_population` into a `tools/` or `experimental/` package, or delete them if the owner agrees.
- impact: less code, and faster imports in the hair stage.
- verify: `pytest tests/unit/` passes after the test imports are updated. Grep finds no remaining imports.
- risk: out-of-tree scripts in `spikes/` that I did not search may import these modules.

### FACE-13. `face_fitted.glb` (with 67 morphs) is exported and re-patched on every run, but it is only a fallback artefact
- category: waste-disk
- severity: P3
- confidence: medium. Web or Workbench previews outside the searched folders may read it.
- location: `blender/apply_face_fit.py:464-486`; `refine_face.py:1684-1701`
- anchor:
```
bpy.ops.export_scene.gltf(
    filepath=cfg["out_glb"],
    ...
    export_morph=True,
```
- problem: the only consumers are the eval fallback when neither `03_skin` nor `04_hair` exists (pipeline.py:141-143) and the `body_cam.py:92` fallback. On a full build the GLB plus `patch_glb_moppet_materials` cost seconds and tens of MB (53k verts × 67 morphs).
- fix: add a `FaceFitParams.export_glb` flag, default False when the build's `to_stage` goes past `fit_face`, and keep the `.blend` (needed by skin and hair). Patch materials only when the GLB is exported.
- impact: one GLB export and one rewrite fewer per run, and less disk per run.
- verify: a full build still passes eval. Check which files appear in `02_face`.
- risk: the Workbench may preview the face GLB. Check that before gating.

### FACE-14. The population builder recomputes a per-vertex Python mask for every head and silently drops failed targets
- category: waste-time
- severity: P3
- confidence: high
- location: `src/moppet/priors/mpfb2_population.py:137-149` and `131-134` (Blender worker code)
- anchor:
```
inside = np.array(
    [any(g.group == idx and g.weight > 0.5 for g in v.groups) for v in bm.data.vertices],
```
- problem: the MASK vertex-group membership is identical for every head (fixed topology) but is rebuilt with a Python loop over all base vertices for every head and every MASK modifier. Also, `TS.load_target` failures are swallowed by `except Exception: pass`, while `targets_json` still records those targets as applied, so the population metadata is wrong.
- fix: compute `keep` once per worker (on the first head) and reuse it. Count and record failed targets in `meta_list`, removing them from `tw`.
- impact: faster population builds and truthful metadata.
- verify: same `verts` output for a fixed seed. Metadata lists any failures.
- risk: none.

## Checked and found sound
- Taubin passes (refine_face.py:1440-1444): with `L_sm = I - A`, `lam_neg = -1.035*lam_pos` gives a correct shrink-then-inflate pair.
- `estimate_canonical_view_camera` axes: the front camera's +x maps to subject +X (image right), and y points down (OpenCV).
- Landmarks are stored in pixels (`ingest.py:357-358` multiplies by w and h). The `<= 1.5` normalised branches are dead but there is no unit mismatch.
- The eyelid hood is baked once: when baked into the npz, Blender receives `eyelid_hood_amount = 0.0` (line 1690), and the morph deltas are rescaled to match.
- `run_blender_script` raises on a non-zero exit, so an `apply_face_fit.py` failure is not silent.
- `align_prior_to_base` composes rotations as `R @ R_yaw` correctly for the yaw-rotated render.
- The `DeformationTransferSolver` is factored once per run for all 67 morphs. No repeated factorisation.
- In `_align_ears_to_bare_refs`, the front-view side selection (subject right ear = image min-x) and the profile_left mirroring of the ear centre are consistent.

# Findings: CAM

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `CAM` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/CAM.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
- `cam_solve.solve` is a shape-free SfM camera solver: RootSIFT/MAGSAC seed pair → Kruppa focal → DINOv2 + EPnP registration → ZNCC tracks → Schur LM bundle adjustment → Sim(3) to the MPFB2 template (MediaPipe + iris scale). The pipeline never calls it. Its only caller is `eval/run_cam_solve.py`, the synthetic-GT harness. `refine_with_mesh` has no caller at all.
- The face cameras the pipeline uses (`02_face/cameras.json`) come from per-view PnP in `stages/refine_face.py`, which is outside my scope. So the focal spread in the logs comes from refine_face or from the cam_solve harness. No later stage solves the face cameras again.
- `body_cam.solve_run_cameras` runs in the eval stage (`pipeline.py:150`). It fits "silhouette_orbit" cameras by Nelder-Mead on mask IoU and writes `05_eval/cameras_all.json`. That file is read by `eval/tier_a.py`, `phenotype_fit.py` and `make_deliverables.py`.
- `body_fit.fit_body` is an RBF displacement field fitted to silhouette contours. The pipeline uses it in the hair stage (`hair_sil_fit.refine_hair`, iters=3). `full_sil_fit.py` also uses it: a standalone CLI that writes the `out/full*/` runs scored by `eval/run_all.py`.
- `mv_fit` is the "approach B" eval experiment. Two of its helpers (`_ref_contour_pts`, `_spectral_basis`) are used by refine_face/sfs/sweep/dense. `body_regressor` is used only by tests.
- Where the time goes:
  - Pipeline: a Python loop that draws one triangle at a time (`cv2.fillConvexPoly`) inside Nelder-Mead and fit loops.
  - Harness: a filesystem walk of the whole repo on every MediaPipe lookup, a new MediaPipe detector per call, and bundle-adjustment iterations that redo the same work.
- Intrinsics are never shared across views:
  - cam_solve: one focal per view, principal point free with σ=250 px, focal clamped to 500–25000 px.
  - mv_fit: solves one shared focal, then lets every view learn its own `logf` (`learn_focal=True`).
  - body_cam: one focal per view, with a fixed prior of 1.4·H.

## Findings

### CAM-1. Silhouette camera solves maximise IoU of a random 2–20 % triangle subset (a holey render), drawn by a slow per-triangle Python loop
- category: quality-limit
- severity: P1
- confidence: high for the mechanism. I did not measure the actual triangle count or the fill ratio of a run's GLB.
- location: `src/moppet/fit3d/body_cam.py:25-29` (`_sil`), `:32-67` (`solve_body_camera`); `src/moppet/fit3d/full_sil_fit.py:65-106` (`_polish_orbit_camera_local`); caller `src/moppet/fit3d/hair_sil_fit.py:67`
- anchor: `Fs = F[np.random.default_rng(0).permutation(len(F))[:max_tri]] if len(F) > max_tri else F` and `for q in np.round(tri[ok] * 16).astype(np.int32): cv2.fillConvexPoly(img, q, 255, lineType=cv2.LINE_8, shift=4)`
- problem:
  - The cost function draws only `max_tri` randomly chosen triangles of the whole character: 6000 in `solve_run_cameras`, 4500 in the polish, 2500 in hair_sil_fit.
  - F is every triangle in `character_final.glb`: HD head and body, eyes, lashes, and 10k–24k hair-card triangles per the README. So the drawn silhouette is a sparse speckle, not a closed shape.
  - In a speckle render, coverage per triangle grows as the camera moves closer. Nelder-Mead therefore optimises a biased objective that favours too-close cameras or too-large focals. Only the final IoU is computed with all faces.
  - Each cost call also projects every vertex (`V @ R.T`), not only the vertices the subset uses.
  - Cost: 18 Nelder-Mead runs × up to 260 iterations per head view and 9 runs per body view, each iteration a Python loop of several thousand `fillConvexPoly` calls. This runs on every eval-stage build.
- evidence: Read `_sil`, `solve_body_camera`, `_polish_orbit_camera_local` and `hair_sil_fit.refine_hair`. `pipeline.py:149-151` calls `solve_run_cameras` on every eval.
- fix:
  - Build one closed render proxy per call and render all of its faces:
    - Preferred: a decimated mesh (about 6–10k faces) via `trimesh.Trimesh(V,F).simplify_quadric_decimation(...)`, if that dependency is available.
    - Otherwise: GPU coverage via `sfs_fit.id_buffer`, run over chunks of faces and OR-ed together (silhouette = `idb >= 0`).
  - Project only the vertices the proxy references.
  - Apply the same change to the `max_tri` paths in `solve_body_camera`, `_polish_orbit_camera_local` and `hair_sil_fit.py:67`.
  - Optionally make `BC._sil` the single rasteriser and have the others call it (see CAM-14).
- impact: Removes a systematic distance/focal bias from every silhouette_orbit camera. Expect eval-stage camera-solve time to drop several-fold; with the CAM-7 restart cut, roughly 3×.
- verify:
  - Run a synthetic GT subject through `solve_run_cameras`.
  - Compare camera-centre error and focal error against `cameras_gt.json`, plus full-resolution IoU, before and after.
  - Time `solve_run_cameras`. Numerical results will change.
- risk: Decimation changes thin features such as hair tips slightly. GPU memory use (shared with ComfyUI) needs chunking.

### CAM-2. Tier A IoU, chamfer and landmark error for many views are fit residuals: the camera was optimised against the very mask (and landmarks) being scored
- category: quality-limit (metric is untrustworthy)
- severity: P1
- confidence: high
- location: `eval/tier_a.py:19-46` (`tier_a`); `src/moppet/fit3d/body_cam.py:50-52,122-132`; `src/moppet/fit3d/full_sil_fit.py:104-105,266-269,349-352`; `eval/run_all.py:51-54`
- anchor: `ca = run/"05_eval/cameras_all.json"      # landmark-solved cameras + silhouette-orbit cameras` and `if P3 is not None and pathlib.Path(lp).exists() and c.get("method") != "silhouette_orbit":`
- problem:
  - `solve_body_camera` fits 5 degrees of freedom (focal, yaw, distance, horizontal shift, look-at height) to maximise IoU against `head_silhouette.png`.
  - `tier_a` then scores IoU and chamfer for those same views against the same file.
  - For `silhouette_orbit+landmarks` views, the 6-DoF pose was also fitted to the same `landmarks.npy` that tier_a scores, because only the plain `silhouette_orbit` method is excluded from the landmark error.
  - `full_sil_fit` alternates geometry fitting with camera polishing against these masks and then overwrites `cameras_all.json`. `run_all.py` reads exactly those `out/full*/` runs for its "faithful row".
  - Result: `iou_min`, `chamfer_max` and `lm_px` for body, profile and back views are optimistic. They cannot reveal camera or shape errors.
- evidence: Read `tier_a.py:16-47`, `run_all.py:48-68`, the `body_cam` cost and the `full_sil_fit` polish/write at `:365`.
- fix (no threshold changes):
  - In `tier_a`, add `camera_fitted_to_ref = c.get("method","").startswith("silhouette_orbit") or "iou" in c` to each row.
  - In `run_all`, report "views with independent cameras" next to the existing all-view numbers.
  - Exclude `silhouette_orbit+landmarks` from `landmark_px`, or flag it.
  - In `full_sil_fit`, write polished cameras to `05_eval/cameras_polished.json`, not to the `cameras_all.json` that Tier A reads.
- impact: Tier A numbers become interpretable. Reported IoU on these views may drop, which is the honest value.
- verify: Rerun `python eval/run_all.py` and compare per-view IoU with and without the flag. Views with independent cameras should keep their current values.
- risk: Headline numbers may fall below current thresholds. That is a measurement correction, not a relaxation of the thresholds.

### CAM-3. `fit_body` throws away its last solve, and after a rollback it steps from residuals of the discarded state
- category: bug
- severity: P1 (in the pipeline hair stage)
- confidence: high
- location: `src/moppet/fit3d/body_fit.py:162-213` (`fit_body`)
- anchor: `elif cur_err > prev_err * 1.04:` / `Wc = best_Wc.copy()` / `X = best_X.copy()` … `Wc = Wc + cur_step * dW` … `return best_Wc if best_err < float("inf") else Wc, best_X if best_err < float("inf") else X`
- problem:
  - Each iteration scores the current X, then solves for and applies an update. The X produced by the final iteration's solve is never scored or returned; the function returns `best_X` from earlier states.
  - `hair_sil_fit.refine_hair` calls it with `iters=3`, so one third of the IRLS solves (4 dense normal-equation solves each) are wasted, and the last improvement is lost. `full_sil_fit` uses `iters=12`.
  - On rollback, `Wc` is reset to `best_Wc`, but `vi`, `g` and `r0` were built at the rejected X. The next step is therefore computed from the wrong residuals and Jacobian.
- evidence: Traced the loop at lines 70-212. Callers: `hair_sil_fit.py:78` (`iters=iters`, default 3) and `full_sil_fit.py:240,322` (`iters=12`).
- fix:
  - After a rollback, `continue` so the next pass re-linearises at `best_X`.
  - Skip the solve on the last pass: loop `for it in range(iters + 1)` and `break` before the solve when `it == iters`. The final state is then scored and can become `best_X`.
  - No call-site changes.
- impact: Hair stage gets the full 3 steps for the same number of solves, or saves one solve per call. Rollbacks become correct descent steps.
- verify:
  - Add a unit test: a synthetic two-view square-to-rectangle silhouette where every step improves. Assert the returned X equals the state after the last update.
  - Compare the `hair silhouette fit: mean head-view IoU` log line before and after. Results change.
- risk: The hair may move slightly further, within the existing `max_disp`, skull-guard and IoU acceptance gate.

### CAM-4. `full_sil_fit` re-solves landmark-calibrated cameras (`profile_calibrated`, `canonical_portrait`) as level orbit cameras
- category: bug
- severity: P1
- confidence: high
- location: `src/moppet/fit3d/full_sil_fit.py:259-269` and `:345-352`, `_polish_orbit_camera_local` `:73-84`
- anchor: `if cams[vn].get("method") == "pnp_landmarks":` and `if cams[vn].get("method") in ("pnp_landmarks", "silhouette_orbit+landmarks"):`
- problem:
  - `refine_face.py:1095-1146` writes the methods `pnp_landmarks`, `profile_calibrated` and `canonical_portrait`. `body_cam.py:109` treats all of them (plus `known_camera`) as trusted.
  - `full_sil_fit` skips only `pnp_landmarks` (and, for head views, `silhouette_orbit+landmarks`).
  - A nose-tip/scale-calibrated profile camera is therefore converted to orbit parameters by `p_init`. That conversion drops pitch, roll, `cy` and any look-at offset off the vertical axis. The camera is replaced whenever full-resolution IoU rises by 0.001.
  - The next outer hair/body fit then deforms geometry toward this landmark-inconsistent camera, and the result is written to `cameras_all.json`.
- evidence: Grepped the `method` values written in `src` (refine_face 1095/1144/1146, body_cam 122/132). Compared with the skip lists.
- fix: Define one `TRUSTED_METHODS = ("pnp_landmarks","profile_calibrated","known_camera","canonical_portrait","silhouette_orbit+landmarks")` in `body_cam.py`. Use it at `body_cam.py:109`, `full_sil_fit.py:260` and `:347`, and `hair_sil_fit.py:61`.
- impact: Calibrated profile cameras survive. Hair and body are no longer fitted to a degraded camera.
- verify: Run `full_sil_fit` on an `out/full*` subject. Diff `cameras_all.json` K/R/t for `profile_calibrated` views (should be unchanged). Compare head-view IoU and the profile landmark error.
- risk: Fewer "IoU improved" polishes, so the reported IoU on those views may be lower (honest).

### CAM-5. `full_sil_fit` overwrites `character_final.glb` with a trimesh re-export that drops skin, morph targets and rig, and leaves the .blend stale
- category: bug
- severity: P1 (data loss in the output run)
- confidence: medium-high. I did not run a round-trip, but trimesh's glTF loader has no skin or morph-target support.
- location: `src/moppet/fit3d/full_sil_fit.py:32-51` (`_load_scene_parts_zup`, `_save_scene_parts_zup`), `:364`
- anchor: `p["geom"].vertices = v_yup` / `out_glb.parent.mkdir(parents=True, exist_ok=True)` / `sc.export(str(out_glb))`
- problem:
  - The pipeline's GLB comes from Blender with an armature, skin weights and 67 morphs. `trimesh.load` keeps only raw geometry and basic materials, and `sc.export` writes it back.
  - The `out_run/04_hair/character_final.glb` that `make_deliverables.py:45` copies to `character.glb`, and that `run_all.py:52-54` scores as "the shipped character", is therefore unrigged and has no morphs.
  - The copied `character_final.blend` keeps the old body. Hygiene and eval use the .blend, so the two files diverge.
  - The body field is never applied to morph deltas or joints, although the `body_fit` docstring says it is designed for that.
- evidence: Read the save path and the callers of `character_final.glb` (grep: `make_deliverables.py:45`, `run_all.py:52`, `tier_a.py:18`).
- fix:
  - Apply the fitted displacement in Blender instead, as one headless launch that writes both .blend and .glb:
    - add `B(x)·Wc` to the base vertices and to every shape key's basis;
    - move armature joints by the field evaluated at the joint heads.
  - Or at minimum, write the trimesh result to `character_fitted_preview.glb` and never overwrite `character_final.glb`.
- impact: Deliverables and scores refer to a rigged asset that matches its .blend.
- verify: Load the output GLB in Blender or pygltflib and check `skins`, `targets` and the joint count. Run `eval/blendshape_checks.py` on the out_run.
- risk: The Blender route is more work. Joint displacement must use the same height gate.

### CAM-6. The hair silhouette fit pulls hair toward face, jaw and ear skin contours
- category: quality-limit
- severity: P2
- confidence: medium. I did not measure how much Huber (4 px) and the IoU acceptance gate damp it.
- location: `src/moppet/fit3d/body_fit.py:132-138` (`fit_body`); callers `hair_sil_fit.py:75-78` and `full_sil_fit.py:309-327`
- anchor: `pairs += [(cand[iq[j]], j) for j in range(0, len(q), max(1, len(q) // max_pts)) if dq[j] < max_match_px]`
- problem:
  - In hair mode, `cand` holds only hair vertices, but `q` is the whole `head_silhouette` contour above chin−6 cm. That includes the cheek, jaw, ear and (on profiles) the forehead/nose/lips contour.
  - The second matching direction makes every reference contour point pull its nearest hair-boundary vertex within 90 px (240 px in `full_sil_fit`). Fringes and side hair are dragged toward skin edges.
  - `mv_fit._ref_contour_pts` already does the mirror-image filtering (skin-only contours) for the face fit. The hair fit has no equivalent.
- evidence: Read `fit_body` and both hair callers. `00_ingest/<view>/masks/hair.png` exists (`mv_fit.load_views:17`).
- fix:
  - In `refine_hair` and in `full_sil_fit`'s hair stage, load `hair.png` per view into `vw["hair"]`.
  - In `fit_body`, when `vw.get("hair") is not None`, keep only `q` points inside a 15 px dilation of the hair mask, resized by `s`, before building `tq_`.
- impact: Better hairline and fringe placement on front and profile views. Fewer rejected fits.
- verify: Compare head-view IoU logged by `refine_hair` and a close-up `lit_review.py` look at the fringe and temples on a short-hair subject. Results change.
- risk: Subjects with tiny hair masks (bald or very short hair) will have fewer contour points. Fall back to the full contour when fewer than 30 remain.

### CAM-7. The `body_cam` yaw prior pins yaw to the audit's view label, so the ±18° restarts are wasted; the camera has no pitch
- category: quality-limit
- severity: P2
- confidence: medium. The IoU-versus-yaw slope is estimated, not measured.
- location: `src/moppet/fit3d/body_cam.py:17-22` (`camera_from_params`), `:50-62` (`solve_body_camera`)
- anchor: `+ 0.002 * (p[0] - np.log(1.4)) ** 2 + 4e-4 * (p[1] - yaw0) ** 2` and `for dy in (0.0, -18.0, 18.0):`
- problem:
  - The penalty is 0.04 at 10° and 0.13 at 18°, while silhouette IoU changes by only a few thousandths per degree. The solved yaw is therefore the `kind` prior ±~3°, so mislabelled or in-between views (for example 30° labelled 45°) get wrong cameras.
  - The ±18° restarts start where the penalty alone exceeds plausible IoU gains. They cost 2/3 of all Nelder-Mead runs and almost never win.
  - `camera_from_params` puts the camera at the look-at height with `cy=H/2`, so it cannot represent a pitched shot (a body photographed from chest or eye height). Perspective is then wrong.
- evidence: Read the cost, the restarts and `look_at`. The logs call these cameras guesses.
- fix:
  - Use a flat-bottom yaw prior, `4e-4*max(0,abs(p[1]-yaw0)-20)**2`.
  - Add a pitch parameter `p[5]` (camera height = look-at z + d·tan(pitch)) with a weak prior.
  - Update `camera_from_params` and `_polish_orbit_camera_local`'s `p_init`, which must recover pitch from `R0[2]`.
  - With a flat prior, keep 2 yaw restarts instead of 3.
- impact: Better yaw and height on silhouette_orbit cameras, and about 1/3 fewer Nelder-Mead runs.
- verify: On a synthetic GT run (cameras jittered ±9° yaw, ±6° pitch in `make_synth.py`), compare yaw, pitch and centre error against `cameras_gt.json`. Do not use IoU for this check (see CAM-2).
- risk: Hair-occluded head views have real yaw ambiguity, so a looser prior can pick a wrong optimum. Keep the ±20° bound.

### CAM-8. cam_solve's MediaPipe lookup imports a function that does not exist, so every call walks the whole repo; the detector is rebuilt per image and the seed images are detected up to 4 times
- category: waste-time
- severity: P1 (in cam_solve runs)
- confidence: high
- location: `src/moppet/fit3d/cam_solve.py:72-107` (`_find_mediapipe_model`, `_detect_mediapipe_2d`); call sites `:718-720`, `:812`, `:877-884`, `:1326-1328`, `:1524`
- anchor: `from moppet.core.paths import find_mediapipe_model` … `for p in ROOT.rglob("face_landmarker*.task"):`
- problem:
  - `core/paths.py:89` defines `find_mediapipe_face_model`, not `find_mediapipe_model`. The ImportError is swallowed.
  - Every call then runs `rglob` over the repo root, including `.venv`, `out`, `runs` and `.cache` (tens of GB), at least 3–5 times per solve. It can also pick an arbitrary `.task` file.
  - `_detect_mediapipe_2d` creates a new `FaceLandmarker` per image and never closes it.
  - The seed pair is detected in `_kruppa_init_pair`, again in the wide-baseline branch, again as the hub, and again in `_register_to_template_world`.
  - Ingest already stores `00_ingest/<view>/landmarks.npy`.
- evidence: Grep shows no `def find_mediapipe_model` anywhere in `src`. Read `core/paths.py:89-95`.
- fix:
  - Import `find_mediapipe_face_model`; drop the rglob, or limit it to `ROOT/"assets"`.
  - Cache one detector per `solve` call and close it at the end.
  - Memoise detections by view index in a dict built once at the top of `solve` and passed to `_kruppa_init_pair` and `_register_to_template_world`.
  - Add an optional `landmarks: dict[name, ndarray]` argument so `run_cam_solve.py` can pass ingest landmarks.
- impact: Removes several full-tree walks (seconds to minutes on Windows) and 4–8 detector constructions per solve. Results are identical if the same model file is found.
- verify: Time `python eval/run_cam_solve.py 2001` before and after. The `cam_error` report should be unchanged.
- risk: If ingest landmarks come from a different backend, results shift. Compare cam_error focal, rotation and centre medians.

### CAM-9. cam_solve silently returns cameras that are not registered (bundle-adjustment units, camera 0 at the origin) when the template prior or MediaPipe is missing
- category: bug
- severity: P1 (in cam_solve runs)
- confidence: high
- location: `src/moppet/fit3d/cam_solve.py:51-69` (`_default_prior`), `:887-951` (`_register_to_template_world`), `:1715-1732`
- anchor: `ROOT / "runs" / "vela_marr" / "01_base",` / `ROOT / "out" / "A_gt_2001" / "01_base",` … `s_tot, R_tot, t_tot = 1.0, np.eye(3), np.zeros(3)`
- problem:
  - The "generic template" is loaded from two specific subject run folders. If neither exists, `prior={}`.
  - Registration also falls back to identity when no or only one view has landmarks, which happens whenever `_detect_mediapipe_2d` swallows an exception (see CAM-8), or when fewer than 30 landmarks pass.
  - `solve` then emits cameras in the BA gauge (‖t₁‖=1, camera 0 = identity) while documenting "Z up, metres, front −Y". There is no flag or warning.
  - `_solve_back_view_silhouette` then places back views in a different frame (template metres), so the output rig is mixed.
- evidence: Read both functions and the output loop. `run_cam_solve.py:45` calls `solve` without `prior`.
- fix:
  - Load the template from the base-mesh adapter's assets, or require the `prior` argument: `run_cam_solve.py` passes its run's `01_base` npz and landmark map.
  - Make `_register_to_template_world` return a `registered: bool`. When it is False, `solve` should raise or set `"world_registered": false` on every camera and skip the back-view silhouette solve.
- impact: No more silently wrong-frame cameras.
- verify: A unit test that calls `solve` with `prior={}` and asserts it raises or sets the flag. Rerun `run_cam_solve.py`; existing results are unchanged.
- risk: Harness runs that currently "succeed" without a prior will fail loudly.

### CAM-10. `_schur_ba` rebuilds identical normal equations after every rejected LM step and almost never stops early
- category: waste-time
- severity: P2
- confidence: high for the mechanism. Per-iteration cost is estimated at ~0.05–0.1 s.
- location: `src/moppet/fit3d/cam_solve.py:435-550` (`_schur_ba`)
- anchor: `if rel < 1e-10:` / `break` / `else:` / `lam = min(lam * 5.0, 1e6)`
- problem:
  - A rejected step leaves `r` and `Pc` unchanged, yet the next iteration rebuilds `Hcc`, `Hpp` and `Hcp` (including 9×M `np.add.at` calls) exactly as before.
  - The stopping test `rel < 1e-10` almost never fires, so every call runs to its `iters` (60–80).
  - One `solve` makes about 1,300 BA iterations: 2-view 60, multistart 4×(70+60), later views 60, dense passes 3×(70+80+80). Most come after convergence.
- evidence: Read the loop. No `continue` or caching on rejection.
- fix:
  - Cache the linearisation and rebuild it only after an accepted step (`need_lin` flag). On rejection, re-damp and re-solve the Schur system only.
  - Stop when `rel < 1e-6`, or `lam >= 1e6`, or after 5 consecutive rejections.
  - Optionally replace `np.add.at` with `np.bincount` per component.
- impact: Likely 3–10× fewer Hessian builds per solve.
- verify: `eval/run_cam_solve.py 2001 2002 2003`. Compare `median_focal_err_pct`, `median_rot_sim3_deg`, `median_center_sim3_mm` and wall time. Results change slightly.
- risk: An early stop at 1e-6 can leave sub-0.01 px improvements on the table.

### CAM-11. World registration and iris scale use the first two views with MediaPipe detections in registration order, which can include a profile with invented far-side landmarks
- category: quality-limit
- severity: P2
- confidence: medium. Which views come first depends on the seed pair.
- location: `src/moppet/fit3d/cam_solve.py:899-909` (`_register_to_template_world`), `:824-847` (`scale_from_iris`)
- anchor: `use_idx = [vi for vi, _ in lm_views[:2]]` / `use_uvs = [p[:n_lm] for _, p in lm_views[:2]]`
- problem:
  - `lm_views` follows `reg_orig` order, with the seed pair (most SIFT inliers) first. If the seed is 3/4 + profile, all 478 landmarks are triangulated from a profile where MediaPipe invents the far side, as the logs note.
  - The 25 px gate cannot reject a wrong landmark that is consistent with the epipolar geometry. The Sim(3) pose and template scale inherit the bias.
  - `scale_from_iris` measures both irises in the "most frontal of these two" views, including a foreshortened far eye. It contributes 75 % of the fused scale.
- evidence: Read both functions. The log reports 80–146 px landmark error on profiles.
- fix:
  - Rank `lm_views` by frontalness: outer-eye span ÷ face-hull width, or yaw from `Rs`.
  - Triangulate each landmark with `_triangulate_multi` over all views where the template normal at that landmark faces the camera (`n·(C−X) > 0`).
  - Use only views with |yaw| < 30° for the iris measurement.
- impact: Fewer gross pose and scale errors in registration (logs: centres off by up to 31 cm).
- verify: `run_cam_solve.py`: compare `scale_err_pct` and `median_center_raw_mm`. Results change.
- risk: Sets with only one near-frontal view lose iris scale and fall back to the template scale.

### CAM-12. `fit_body` builds a dense RBF basis and dense 3Kc-column normal equations, 4× per iteration
- category: waste-memory
- severity: P2 (in `full_sil_fit`; small in the hair stage)
- confidence: medium. Sizes are estimated from the grid spacing, not measured.
- location: `src/moppet/fit3d/body_fit.py:22-27` (`basis`), `:177-191` (`fit_body`); caller `full_sil_fit.py:237-245`
- anchor: `d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1); cols.append(np.exp(-0.5 * d2 / s ** 2))` and `A = np.concatenate([Bv * g[:, a:a + 1] for a in range(3)], 1)`
- problem:
  - For the body (n ≈ 60k vertices, spacing 0.06 m → ~1.5k centres), the `(n, Kc, 3)` float64 temporary is about 2 GB, and `Bfull` is about 0.9 GB.
  - `A` is (≤25k rows × ~5.7k columns) ≈ 1.1 GB, and `Aw` is another 1.1 GB. `Aw.T @ A` (~8e11 flops) runs 4× per iteration, ×12 iterations, ×2 outer loops.
  - The Gaussians are essentially zero beyond 3σ, so almost all of this is multiplication by zero.
- evidence: Read `make_centres`, `basis`, the IRLS loop and the `full_sil_fit` spacing `(0.18, 0.10, 0.06)`.
- fix:
  - Build `Bfull` as a `scipy.sparse.csr_matrix`, using a cKDTree `query_ball_point` with radius 3σ per scale.
  - Form the normal-equation blocks as `G_ab = Bv.T @ diag(w*g_a*g_b) @ Bv` for a,b ∈ {x,y,z}, and `Aᵀr` similarly. Never materialise `A`.
- impact: GBs less RAM and minutes less CPU per `full_sil_fit` run. The truncation changes results by less than 1e-4 relative.
- verify: Compare max displacement and mean |res| logs, plus peak RSS and wall time, before and after.
- risk: The 3σ cutoff slightly changes the field near the support boundary.

### CAM-13. The back-view silhouette camera uses a focal clamped to 3000–4500 px regardless of image resolution
- category: quality-limit
- severity: P3 (cam_solve harness)
- confidence: high
- location: `src/moppet/fit3d/cam_solve.py:1740-1741`, `:1012` (`_solve_back_view_silhouette`)
- anchor: `out[n] = _solve_back_view_silhouette(mk_r, prior_dict, ref_focal=min(max(med_f * 0.85, 3000.0), 4500.0))`
- problem:
  - The clamp is in absolute pixels, tuned to 2048-px images. At 4096 px the true focal is about 2× the ceiling, yet distance is bounded to `tz ≤ 1.25 m`, so the fit compensates by moving the camera close.
  - The result is strong false perspective, and the camera may sit at the bound.
  - The 0.85 factor is also an unexplained subject-specific constant.
- evidence: Read the call and the `_loss` bounds.
- fix: Use `ref_focal = med_f`, clamped to `[1.0, 5.0] * max(W, H)` (the same ratio guard as the multistart at `:1493`).
- impact: Correct scale and perspective for non-2048 inputs.
- verify: Resize a synthetic GT set to 4096 px and compare the back-view `center_raw_mm`.
- risk: None at 2048 px, where it behaves as now.

### CAM-14. Dead code and duplicate silhouette rasterisers
- category: dead-code
- severity: P3
- confidence: high. Grep covered `src`, `eval` and `tests`.
- location:
  - `cam_solve.py:1747-1922` (`refine_with_mesh`, no callers); `:1101-1106` (`pair_sift`, written, never read); `:27` (`import tempfile`, unused); `_register_to_template_world` parameter `names`, unused.
  - `mv_fit.py:246-281` (`_quick_sil`, `_contour_score`, `_iou`, `_inside`, no callers).
  - `body_cam.py:86` (`kinds_only_unsolved`) and `:32` (`zc`), unused parameters; `full_sil_fit._polish_orbit_camera_local` parameter `kind`, unused.
  - `body_regressor.py`, used only by tests.
- anchor: `def refine_with_mesh(` and `pair_sift[(i, j)] = (pa, pb, Fij)`
- problem:
  - About 230 dead lines.
  - Four copies of the same per-triangle `fillConvexPoly` silhouette: `body_cam._sil`, `body_regressor.rasterize_silhouette_mask`, `eval/metrics.silhouette` and `mv_fit._quick_sil`. Fixing CAM-1 in one copy leaves the others slow.
- evidence: Grep for each name returned only its definition (body_regressor: only `tests/unit/test_phase2_landmarks_rig_and_fit.py`).
- fix:
  - Delete the dead functions, the variable and the parameters (callers pass none of these parameters).
  - Keep one rasteriser (`BC._sil` after the CAM-1 fix) and have the others call it.
  - Leave `body_regressor` in place, but mark it test-only in its docstring.
- impact: Less code to maintain, and the CAM-1 speed-up applies everywhere.
- verify: `pytest tests/unit/`; `python -c "import moppet.fit3d.cam_solve, moppet.fit3d.mv_fit"`.
- risk: Out-of-tree scripts in `out/` or `runs/` that import `refine_with_mesh` (not searched, per instructions).

## Checked and found sound
- Orbit conventions agree: `body_cam` yaw 90° puts the camera at −X; `mv_fit` `Rf@rot_z(90)` is equivalent; `look_at` gives image-right = +X for a front view (Z up, front −Y).
- `full_sil_fit`'s Y-up↔Z-up conversions `(x,−z,y)` and `(x,z,−y)` are exact inverses and match `tier_a.load_glb_zup` and `body_cam`.
- `_schur_ba` Jacobians are correct: log-focal column `f·x/z`, left-multiplied rotation update `−[Pc]ₓ`, gauge on ‖t₁‖. The principal-point prior gradient matches `cost_of`.
- `_umeyama_sim3` reflection handling and the `refine_with_mesh` Sim(3) re-alignment maths are correct (the latter is dead).
- `cv2.resize(bool→uint8 0/1, INTER_AREA) > 0` acts as a 50 % coverage threshold (uint8 rounding), so the reference masks are not dilated.
- `grid_sample(align_corners=True)` with `uv/(W−1)` matches the OpenCV integer pixel-centre convention used by every projection in cam_solve and mv_fit.
- DINOv2 inference runs under `no_grad` with bf16 autocast. Non-square clipped crops use separate x/y scale factors, so the matched points map back correctly.
- No stage solves the face cameras a second time: `body_cam` only adds cameras for untrusted views into `05_eval/cameras_all.json`, and the hair and skin stages read `02_face/cameras.json`.

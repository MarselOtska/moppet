# Verdicts: CAM

> **Validator verdicts (2026-12-09)** on `../findings/CAM.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

CAM-1: PARTLY. Severity P2 (reviewer said P1).
evidence: body_cam.py:40 `Fs = F[np.random.default_rng(0).permutation(len(F))[:max_tri]] if len(F) > max_tri else F`; full_sil_fit.py:71 (same line, max_tri=4500); pipeline.py:159 `cameras_json=self.face_dir / "cameras.json"`.
correction:
- Scope is (i) for the time cost only, because the default metrics never read cameras_all.json. The camera bias matters only in (ii) and in manual tier_a/deliver runs.
- The hair-stage call (hair_sil_fit.py:63-67) is skipped whenever 4 or more cameras exist. Hair cards are 2.4–6.1k triangles, not 10–24k.
- The bias is not simply "too close". Spill outside the mask costs about ρ² against ρ for a miss, which pushes toward oversizing. Body triangles of about 1 px at scale 0.25 make shrinking cost-free. Magnitude NEEDS-RUN.
- Fix: `id_buffer` drops triangles wider than smax=14 px (sfs_fit.py:20) and samples only pixel centres, so it also leaves holes. Decimation needs `fast_simplification`.

CAM-2: PARTLY. Severity P2 (reviewer said P1).
evidence: body_cam.py:122 `method="silhouette_orbit", masks_dir=v["masks_dir"]`; tier_a.py:34 `ref = cv2.imread(str(pathlib.Path(c["masks_dir"])/"head_silhouette.png"), 0) > 127`
correction:
- It is the same mask file, confirmed. Scope is (ii) and manual tier_a/run_all. The default `metrics.json` uses 02_face/cameras.json.
- Overstated: `pnp_landmarks` cameras are also fitted to the very landmarks Tier A scores (refine_face.py:1094). No real-subject camera is independent, and the synthetic rows already use cameras_gt.json.
- Writing polished cameras elsewhere would score geometry against cameras it was not fitted under. That is a mismatch, not honesty. A DoF/fitted flag is fine.

CAM-3: CONFIRMED. Severity P2 (reviewer said P1).
evidence: body_fit.py:194/211/213 `Wc = Wc + cur_step * dW` … `X = V + disp` … `return best_Wc if best_err < float("inf") else Wc, best_X …`
correction:
- Scope is (i) (hair stage, `silhouette_fit=True` by default) and (ii).
- With iters=3 only X0 (=V), X1 and X2 are scored, so X3 is lost. The rollback at :167-171 resets Wc/X but solves with vi/g/r0 from the rejected X. Both fixes work as written.
- Effect size NEEDS-RUN (IoU log). The 0.005 acceptance gate damps it.

CAM-4: PARTLY. Severity P2 (reviewer said P1).
evidence: refine_face.py:107,119 `cam_pos = center + np.array([np.sin(ang) * dist, -np.cos(ang) * dist, 0.0]` … `K = np.array([[focal, 0.0, img_w * 0.5], [0.0, focal, img_h * 0.5]…`
correction:
- Both methods are level, have no roll and use cy=H/2. `p_init` therefore loses no pitch, roll or cy. Only the lateral `target_cx` translation is turned into yaw/aim with sx0=0.
- `canonical_portrait` is the landmark-free guess. Polishing it is desirable, so only `profile_calibrated` needs protection. A TRUSTED_METHODS list that includes canonical_portrait would freeze guesses.
- Scope is (ii) only.

CAM-5: CONFIRMED. Severity P1 within (ii) (reviewer said P1).
evidence: full_sil_fit.py:364 `_save_scene_parts_zup(sc, parts, glb_path)` → :51 `sc.export(str(out_glb))`; the .blend and face_fitted.npz are never written.
correction:
- Scope is (ii) only.
- The measured Blender-written GLBs (one skin, 67 morphs) cannot be full_sil_fit outputs. Either another Blender export overwrote the fit, or those were different runs. NEEDS-RUN: read `asset.generator` in out/full6/*/04_hair/character_final.glb.
- Fix: re-evaluating B(x)·Wc in Blender does not reproduce X_new, because of the per-vertex clamp (body_fit.py:210) and per-round centres. Transfer the per-vertex displacements by position instead.
- With the "preview.glb" option, tier_a must read the preview.

CAM-6: CONFIRMED (mechanism). Severity P2 (reviewer said P2).
evidence: body_fit.py:138 `pairs += [(cand[iq[j]], j) for j in range(0, len(q), max(1, len(q) // max_pts)) if dq[j] < max_match_px]`
correction:
- Scope is (i) (hair_sil_fit with max_match_px=90) and (ii).
- `hair.png` exists per view (mv_fit.py:17). The filter also correctly limits direction (a), since `tq_` is built from the filtered q.
- Resize the hair mask with the same INTER_AREA path at s=0.5 and scale the 15 px dilation.
- Magnitude NEEDS-RUN.

CAM-7: PARTLY / NEEDS-RUN. Severity P3 (reviewer said P2).
evidence: body_cam.py:20,52 `c = np.array([-np.sin(yaw) * d, -np.cos(yaw) * d, z]); R, t = look_at(c, (0, 0, z))` … `+ 4e-4 * (p[1] - yaw0) ** 2`
correction:
- Confirmed: the penalty is 0.04 at 10° and 0.13 at 18°, the camera is level at the look-at height, and the restarts are 2/3 of the runs.
- Not measured: "pinned ±3°", the IoU change per degree, and "restarts almost never win".
- Scope: the eval-stage cameras_all.json and (ii), not the default metrics.

CAM-8: PARTLY. Severity P3 (reviewer said P1).
evidence: cam_solve.py:74,81 `from moppet.core.paths import find_mediapipe_model` … `for p in ROOT.rglob("face_landmarker*.task"):` + assets/face_landmarker.task exists.
correction:
- The wrong name is confirmed (paths.py:89 defines `find_mediapipe_face_model`), and `MOPPET_MP_MODEL` is ignored.
- Refuted: "walks the whole repo". The rglob generator returns the first hit, and assets/ is depth 1. Python 3.12 (Path.walk top-down) and 3.13 (scandir stack) both scan only the root and the top-level directories before descending, so this costs milliseconds.
- The per-image FaceLandmarker without close() (:98) and the repeated detections are real.
- Scope is (iii) only.

CAM-9: CONFIRMED. Severity P2 within (iii) (reviewer said P1).
evidence: cam_solve.py:887 `s_tot, R_tot, t_tot = 1.0, np.eye(3), np.zeros(3)`; :969-974 `if V_tmpl is None …: # Fallback canonical back camera`.
correction:
- With prior={} the back view still gets a template-metre fallback camera, while the face views stay in BA gauge, so the rig is mixed.
- The `raw` metrics of run_cam_solve would expose it; the Sim(3) medians would hide it.
- Scope is (iii) only.

CAM-10: CONFIRMED (mechanism). Severity P3 (reviewer said P2).
evidence: cam_solve.py:547-550 `if rel < 1e-10: break` / `else: lam = min(lam * 5.0, 1e6)`; no reuse of Hcc/Hpp/Hcp after a rejected step.
correction:
- Scope is (iii) only.
- The figure of about 1,300 iterations is unverified.
- The caching fix is valid: w, the Jacobians and the priors depend only on the unchanged r/Pc/params.

CAM-11: CONFIRMED (mechanism). Severity P3 (reviewer said P2).
evidence: cam_solve.py:900 `use_idx = [vi for vi, _ in lm_views[:2]]`; reg_orig starts `[i0, i1]` (:1127); :945 0.75 iris weight.
correction:
- Scope is (iii) only. Magnitude NEEDS-RUN.
- The visibility test `n·(C−X)` needs the registration it is meant to improve. Do it as a second pass after an initial Sim(3).

CAM-12: CONFIRMED with corrections. Severity P2 (reviewer said P2).
evidence: body_fit.py:25,182-184 `d2 = ((X[:, None, :] - C[None]) ** 2).sum(-1)` … `for _ in range(4): Aw = A * wt[:, None]; G0 = Aw.T @ A`
correction:
- The (n,K,3) temporary is built per scale. The 0.06 m scale dominates at about 1.4–2 GB; sizes NEEDS-RUN.
- The claim "3σ truncation changes <1e-4" is wrong: exp(−4.5) is 1.1 % of the peak. About 4.3σ is needed for 1e-4.
- Scope is (ii).

CAM-13: CONFIRMED. Severity P3 (reviewer said P3).
evidence: cam_solve.py:1741,1012 `ref_focal=min(max(med_f * 0.85, 3000.0), 4500.0)` … `tz < 0.35 or tz > 1.25`
correction:
- The guard at :1493 is [0.7, 5.0]·max(W,H), not [1.0, 5.0].
- Scope is (iii).

CAM-14: PARTLY. Severity P3 (reviewer said P3).
evidence: metrics.py:14 `def silhouette(verts, faces, K, R, t, h, w, ss=2):` (the Tier A scorer).
correction:
- The dead-code facts are confirmed: refine_with_mesh, pair_sift, tempfile, `names`, `zc`, `kinds_only_unsolved`, `kind`, and _quick_sil/_contour_score/_iou/_inside.
- Do not route `eval/metrics.silhouette` through a post-CAM-1 decimated or id_buffer `_sil`. That would make Tier A less faithful; the scorer must keep all faces and supersampling.

Additional

(a) max_tri at each optimiser call site:
- `solve_run_cameras` → `solve_body_camera`: 6000 (4.8 % of about 126k).
- `_polish_orbit_camera_local`: 4500 (3.6 %).
- hair_sil_fit:67: 2500. Here F is the head_w>0.04 subset of face_fitted plus the hair cards, not the GLB, so the fraction NEEDS-RUN (a face count).
- `fit_body` renders and all accept gates use all faces.

The subset is one fixed-seed permutation over the concatenation of all meshes, including eyes, teeth and lashes. The final IoU uses all faces at full resolution (body_cam.py:64, full_sil_fit.py:86/102).

Nelder-Mead runs per view:
- Head view: 2 look-at heights × 3 focals × 3 yaws = 18 runs.
- Body view: 9 runs.
- maxiter is 260 and maxfev is unbounded.
- Polish: 3 runs × 220 per view per outer round, with 2 body and 2 hair rounds.

(b) A silhouette_orbit view is fitted against `v["masks_dir"]/head_silhouette.png`. The dict stores that masks_dir, and tier_a reads the same path. full_sil_fit loads the same absolute path.

For `silhouette_orbit+landmarks`, the refine uses `v["landmarks_path"]` (00_ingest/<name>/landmarks.npy) and P3 from 02_face/face_fitted.npz. tier_a falls back to run/00_ingest/<name>/landmarks.npy (out_run holds a byte copy) with the same P3 and ray_hit. They are the same data.

(c) iters=3:
- it0 scores V (becomes best) and solves → X1.
- it1 scores X1 and solves → X2.
- it2 scores X2 and solves → X3, which is never scored.
- It returns best_X from {V, X1, X2}.

The `else X` fallback happens only if no rows were produced on it0, which breaks out before any solve. So the last solve can never be returned. On rollback the solve uses residuals and the Jacobian from the rejected X.

(d) full_sil_fit:
- It copies 01_base/02_face/04_hair/05_eval (including the .blend and any .bak) and the ingest audit/landmarks into out_run.
- It writes a trimesh GLB over out_run/04_hair/character_final.glb and writes cameras_all.json.
- The .blend and face_fitted.npz are untouched.

Order full_sil_fit → `run_hygiene --in-place`: hygiene rebuilds from the stale .blend/npz and overwrites the GLB through Blender, so the body and hair fit are silently lost. The GLB.bak already exists (copied from src), so the fitted GLB is not backed up, and the polished cameras then mismatch the geometry. `moppet build --from eval` on out_run would fail, because recipe.json is not copied.

Order hygiene (the default src eval) → full_sil_fit: the shipped GLB loses skin and morphs (trimesh), and the .blend stays unfitted.

(e) Confirmed: there is no `find_mediapipe_model` anywhere. The fallback is a recursive rglob over the moppet root, but it stops at the first hit. It scans the root and the immediate entries of top-level directories (.cache, .pytest_cache, .venv … up to assets/) and finds assets/face_landmarker.task. Only if that file were missing would it traverse everything: .venv, .cache, out, runs, rust/target and so on.

Further defects:

1. body_cam.py:60-61 `p0 = np.array([np.log(fr), yaw0 + dy, …]); r = minimize(cost, p0, method="Nelder-Mead", …)`
- Problem: scipy's default simplex gives zero coordinates a step of 0.00025. That covers front-view yaw (yaw0=0, dy=0), log f at fr=1.0, and the polish's sx0=0. These are sub-pixel steps on a piecewise-constant raster cost.
- Fix: pass `initial_simplex` explicitly, as cam_solve.py:1043-1046 already does.

2. body_cam.py:109 `cams[name].get("method") in ("pnp_landmarks", "profile_calibrated", "known_camera", "canonical_portrait")`
- Problem: back-head views and front/3-4 views without PnP keep refine_face's guess camera (focal 2·max(W,H), distance 2.6·head span), despite the docstring. hair_sil_fit.py:61 then fits hair to these cameras as trusted.
- Fix: drop `canonical_portrait` from both trusted lists and seed `solve_body_camera` from it.

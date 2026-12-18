# Findings: FIT

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `FIT` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/FIT.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
Stage 2 (`refine_face.py`) calls the code in scope. With `face.coarse_target_mesh` set, Stage 2A runs `stages/nricp_wrap.non_rigid_icp_wrap`. With `face.known_cameras` set, `fit3d/sweep_fit.fit_n1` runs in this order: RootSIFT cloud, warm-start RBF, 4 RBF rounds of 6-channel plane-sweep NCC with landmark, SIFT and contour rows, 3 per-vertex CG rounds, then `_n7` harmonic polish. The legacy `fit` runs only when `MOPPET_DISABLE_N1=1` or from `eval/` scripts. Stage 2B is the PyTorch optimiser. It uses `stages/diff_raster` (a CPU z-buffer with gradients through the normals only). Stage 2C is `stages/deformation_transfer` on the 67 morphs. `fit3d/hair_sil_fit.refine_hair` is called from `stages/hair_fit.py`. `sfs_fit.id_buffer`, a GPU rasteriser with a fixed per-face window, is the only production code in `sfs_fit`; `sweep_fit` and `cam_solve` use it.

How the two `sculpt_cycles.py` relate:
- `fit3d/sculpt_cycles.py` is a generic loop. The caller supplies point-map correspondences; it steps with the Rust `pointmap_sculpt_step`, checks edge quality and re-rigs.
- `stages/sculpt_cycles.py` builds its own pins (MediaPipe, silhouette, ear) and runs biharmonic solves.
- They are two implementations of the same 5 "cycles". Neither is reachable from `pipeline.py`, `cli.py` or `mcp_server.py`; only tests import them.

Reachability:
- `phenotype_fit.py` is imported by nothing.
- `dense_fit.py` is used only by `eval/run_approach_d.py`.
- `sfs_fit.fit` is used only by `eval/run_approach_e.py`.
- `bezier_pin_fit.py` is imported only by tests.

## Findings

### FIT-1. NRICP penalises the Laplacian of absolute positions, so it flattens the nose, lips, brows and ears instead of preserving them
- category: bug
- severity: P0
- confidence: high on the mechanism. Not checked: the size of the effect on a real head (it depends on edge length).
- location: `src/moppet/stages/nricp_wrap.py:231-253` (non_rigid_icp_wrap)
- anchor: `A = W_data + W_anch + float(lap_weights[it]) * LtL` / `rhs = (w_data[:, None] * t_v_use[nn_idx]) + (anchor_base[:, None] * verts[active_idx])`
- problem: The system minimises λ‖L x‖² with λ = 60 down to 14, where L is the random-walk Laplacian. The right-hand side has no `λ·LtL·x0` term. The template's own curvature is therefore penalised, and every feature a few edges wide is pulled flat. The data and anchor weights are only 0.45 to 1.45 against λ·μ ≫ 1 for short wavelengths. Regions without data (w = 0) are flattened even more. The anchor pulls toward `x0` with weight ≥ 0.45 and data weight ≤ 1, so smooth modes also close at most about 69% of the gap to the target. `priors/wrap_mpfb2.py:449-541` already contains the corrected displacement-space version ("Solving in displacement space ... preserves ALL fine base MPFB2 details"). It is not wired in: Grep found `wrap_mpfb2_head` used only inside its own module, while `refine_face.py:1006` calls the legacy function.
- evidence: I read the whole of `nricp_wrap.py`, the call site in `refine_face.py:1001-1015` and the fixed solver in `wrap_mpfb2.py:449-544`.
- fix: Solve for the displacement d = x − x0: `A d = w_data*(t − x0)`, keeping the same A, and set `sub_v = x0 + d`. That is equivalent to adding `lap*LtL@x0` to the rhs. Better, make `refine_face.py:1006` call `priors.wrap_mpfb2.wrap_mpfb2_head` and delete `non_rigid_icp_wrap`. `wrap_mpfb2.py:36` still imports `build_uniform_laplacian` and `umeyama_similarity`, so keep those two.
- impact: Removes several mm of systematic feature loss on the nose, lips and ears in every run that has a coarse target mesh.
- verify: Add a unit test that calls `non_rigid_icp_wrap(base, F, target=base, ...)`. The output must equal the input within 1e-6 m; today it does not. Compare the Stage 2 landmark error and the normal-map cosine before and after on a run with `coarse_target_mesh`.
- risk: The output changes. Later stages tuned against the flattened wrap may need retuning.

### FIT-2. Deformation transfer anchor weight is about 20-100x the edge term at metre scale, so the transferred morphs are just the copied deltas
- category: bug
- severity: P1
- confidence: high. Not checked: the exact triangle areas of the HD head.
- location: `src/moppet/stages/deformation_transfer.py:54-62, 107-115, 143-144`; caller `src/moppet/stages/refine_face.py:1623-1629`
- anchor: `w = np.sqrt(np.maximum(areas, 1e-10))` / `anchor_w = np.where(anchor_mask > 0.5, 1.0, anchor_weight)` / `anchor_weight=1e-3,`
- problem: Edge rows are weighted by √area, so the normal equations carry `area`, about 1e-6 to 1e-5 m² per HD triangle. Each vertex's G^T G diagonal is therefore about 8·area ≈ 3e-5 to 8e-5. The anchor is 1e-3 on every interior vertex and pulls toward `fitted + delta`. Even the highest-frequency eigenvalue of G^T G (about 6π²·area) is below 1e-3, so the solution is ≥ 90% "fitted + delta" at every frequency. The Sumner-Popović step (rotated Jacobians for reshaped lids and lips) contributes almost nothing, yet costs a factorisation plus 201 solves. The unit test `tests/unit/test_face_math.py:122-162` passes only because it uses 1 m triangles and `anchor_weight=1e-6`.
- evidence: I read the whole solver, the caller and the unit test.
- fix: Make the anchor scale-free: `d = (G.T@G).diagonal().mean()`, then `anchor_w = d * np.where(mask>0.5, 1e3, anchor_weight_rel)` with `anchor_weight_rel` around 1e-3. Alternatively normalise `w` by `sqrt(mean(area))`. Update the caller at `refine_face.py:1627` and keep the test meaningful by scaling its mesh by 0.003.
- impact: DT starts doing what README Stage 2C claims, so blink and lip morphs follow the fitted lids and lips.
- verify: Scale the unit-test mesh by 0.003, use production weights, and assert the stretch rotates (this fails today). On a real run, measure the upper-to-lower lid gap at `eyeBlinkLeft=1` on the fitted mesh before and after.
- risk: A genuinely weak anchor can let the head drift. The seam anchors (head_weight < 0.15) must stay strong.

### FIT-3. The MCP tools `moppet_sculpt_cycles` and `moppet_refine_bezier_pins` report success but change nothing; both sculpt modules and `bezier_pin_fit` are unreachable
- category: bug
- severity: P1
- confidence: high
- location: `src/moppet/mcp_server.py:435-493`; `src/moppet/schema.py:195-198`; `src/moppet/fit3d/sculpt_cycles.py` (421 lines); `src/moppet/stages/sculpt_cycles.py` (722 lines); `src/moppet/fit3d/bezier_pin_fit.py` (665 lines)
- anchor: `recipe.face = recipe.face.model_copy(update={"enable_sculpt_cycles": True})` and `recipe.face = recipe.face.model_copy(update={"bezier_pins_path": str(pins_path)})`
- problem: The tools write `02_face/sculpt_cycles_config.json` and `bezier_pins.json` and set recipe flags. Nothing reads them: Grep for `enable_sculpt_cycles|bezier_pins_path|sculpt_cycles_config|bezier_pins.json` matches only `mcp_server.py` and `schema.py`. `enable_sculpt_cycles` is already `True` by default. Grep for `run_sculpt_cycles|run_sculpt_cycle_arrays|solve_bezier_pin_deformation|fast_reproject_uv_patch` matches only tests and the modules themselves. An agent that "refines pins" gets `ok: true` and an unchanged face.
- evidence: Grep across src, eval, tests, blender and web.
- fix: Choose one of two routes.
  - Wire it in: call `solve_bezier_pin_deformation` and one sculpt-cycles implementation in `refine_face` after Stage 2B, gated by the flags.
  - Remove it: delete both tools, the two schema fields, the three modules, their tests, and `rig.rust_ops.rbf_bezier_displace` / `cb_rbf_bezier_displace_f32` (used only by `bezier_pin_fit`). Keep `pointmap_sculpt_step`, which `rig/calibrate_expressions.py` uses.
  
  If you wire it in, keep only one of the two sculpt_cycles modules.
- impact: Either a real feature or about 1,800 fewer lines; agents stop being misled.
- verify: An MCP test calls `moppet_refine_bezier_pins(rebuild=True)` and asserts that `02_face/face_fitted.npz` verts change, or that the tool no longer exists.
- risk: Removal breaks the 3 test files that import these modules; update them.

### FIT-4. `fit_n1` and `fit` move only head_weight > 0.5 vertices with untapered displacement, leaving a step at the head_w = 0.5 ring
- category: bug
- severity: P1
- confidence: medium. Not checked: where head_w = 0.5 lies on the MPFB2 neck, or the displacement measured there.
- location: `src/moppet/fit3d/sweep_fit.py:744-748, 835-836, 1013-1014` (fit_n1); `:147, 259` (fit)
- anchor: `act = np.flatnonzero(head_w > 0.5)` ... `Vout = V_ws.copy()` / `Vout[act] = (Vt + Phi_t @ C + D).detach().cpu().numpy()`
- problem: The warm-start RBF (scales 70 and 38 mm, "closes 15-25mm warp") and later rounds displace every active vertex, including those on the boundary ring. Neighbours with head_w ≤ 0.5 stay at V0, which gives a displacement jump across one edge ring. `_n7` blends only where `V0z > 1.44` (`fade`), and it is skipped entirely in `sparse_stereo` mode. In known-camera mode, `refine_face` skips the Taubin smoothing at 1423 (`if not known_cams`). Nothing else tapers the jump, so upper-neck triangles can stretch or flip.
- evidence: I read all of `fit_n1`, `_n7` and `refine_face.py:1317-1484`. `head_w` comes from the MPFB2 "head" vertex-group weight (`blender/build_base_hd.py:259-266`), which ramps through the neck.
- fix: Fit on head_w > 0.02 and multiply the final displacement by a smooth taper, e.g. `smoothstep(0.1, 0.6, head_w)`. Alternatively, harmonically extend the boundary displacement into the 0.02 < head_w ≤ 0.5 band, as `_n7` already does, and apply that in every branch including sparse_stereo.
- impact: Removes a possible cm-scale crease or flip at the neck on known-camera runs.
- verify: Use `rig.rust_ops.mesh_edge_quality(V0, Vout, F)` on faces that straddle head_w = 0.5: count flips and the max edge-stretch ratio before and after. Also compare `eval` landmark and normal metrics, which should be unchanged on the face.
- risk: Slight changes in neck silhouette metrics.

### FIT-5. Full-resolution id buffers are recomputed n² times per round instead of n times
- category: waste-time
- severity: P1
- confidence: high
- location: `src/moppet/fit3d/sweep_fit.py:23-29` (_depth_map), `:381` and `:435` (sweep_6ch), `:35` and `:62` (sweep), call loops at `:860-864` and `:955-959`
- anchor: `idb, bary = id_buffer(X, Ft, Kt, Rt, tt, W, H, smax=40)` and `dm = _depth_map(X, Ft, ob, dev)`
- problem: Each `sweep_6ch(ref)` call rasterises the ref view and, through `_depth_map`, every other view. X is identical for all refs within a round, so with n views a round does n·n full-resolution id_buffer passes where n are distinct. For 5 views over 7 rounds that is 175 rasterisations instead of 35. Per-view constants are also rebuilt on every call: the texture-gate std map (4 channels × 2 box blurs at full resolution, `:388-392`) and the mask upload `torch.tensor(ob["mask"])` (`:436`).
- evidence: I read `sweep`, `sweep_6ch`, `_depth_map`, `fit_n1` and `id_buffer`.
- fix: At the start of each round, compute `rast[v] = (idb, bary, depth)` once per view from the current X. Pass it into `sweep_6ch(..., rast=rast)`, and have `_depth_map` read `rast[ob]`. Cache the std map and the GPU mask on the view dict, keyed by `hmax`. Do the same for the legacy `sweep` or delete it (FIT-12).
- impact: About n× fewer rasterisations (5× with 5 views), which removes tens of GB of transient VRAM traffic per fit. Results are identical.
- verify: Assert `torch.equal` on the `sweep_6ch` outputs with and without the cache for a fixed seed, and time `fit_n1` before and after.
- risk: Low. The cache must be invalidated whenever X changes (once per round).

### FIT-6. `id_buffer` evaluates a fixed 40×40 window per face (about 100 KB of VRAM per face) and silently drops any triangle larger than 40 px
- category: waste-memory
- severity: P1
- confidence: medium. Not checked: the face count in view or the image resolution of known-camera runs.
- location: `src/moppet/fit3d/sfs_fit.py:14-39` (id_buffer); called with `smax=40` from `sweep_fit.py:25, 35, 381`
- anchor: `ok = ((hi - lo) <= smax).all(1) & (hi[:, 0] >= 0) & ...` / `p = lo[:, None, :] + off + 0.5  # (f, s*s, 2)`
- problem: Every face in view allocates s² = 1600 samples across about 12 tensors (p, v2, d20, d21, w0, w1, w2, zp, inside, and int64 px and py), roughly 60-65 B per sample. That is about 100 KB per face, so 10k-30k faces peak at about 1-3 GB on a GPU shared with ComfyUI, although most faces cover a few pixels. Faces whose bounding box exceeds 40 px are discarded without notice. At high resolution (≥ 6 px/mm), cranium and neck triangles leave holes. In those holes the depth map is `inf`, so the occlusion gate `pcb[:, 2] <= dm[py, px] + occl_tol` passes for occluded points. Ref pixels in the holes hit back faces or nothing and lose constraints.
- evidence: I read `id_buffer` and every caller in `sweep_fit`.
- fix: Bucket faces by bounding-box extent: per face, `ext = (hi-lo).max(1)`. Run the sampling per bucket with smax ∈ {4, 8, 16, 32, 64, 128} (or the next power of two of the bucket maximum). Concatenate `lin`, `zz`, `ids` and `bw` across buckets before the single `scatter_reduce_(amin)`. Log any faces that exceed the cap.
- impact: VRAM per call drops by about (mean bbox / 40)², typically 10-50×, and visibility holes disappear.
- verify: For one view, compare the old and new `idb`: they should match wherever the old one is ≥ 0, and the new one should cover more pixels. Record `torch.cuda.max_memory_allocated` around one call, then compare the `fit_n1` confident-row counts and the eval landmark and normal metrics. Numbers change where holes are filled.
- risk: Low. `cam_solve.py:1763` uses the same function, so re-run its tests.

### FIT-7. The plane-sweep inner loop runs once per depth hypothesis in Python and recomputes loop-invariant terms
- category: waste-time
- severity: P2
- confidence: medium. Not checked: wall-clock timing.
- location: `src/moppet/fit3d/sweep_fit.py:454-470` (sweep_6ch); duplicate at `:73-83` (sweep)
- anchor: `for j in range(nd):` / `den = (rd * nrm[sl][:, None]).sum(-1)` / `lam = ((Pc - cam)[:, None] * nrm[sl][:, None]).sum(-1) / den`
- problem: Each sweep runs halves × ⌈N/1200⌉ × (n−1) × nd iterations. For round 0 that is 2 × 46 × 4 × 63 ≈ 23k Python iterations, each with about 12 kernels, plus a GPU sync from `float(wv.max())` per chunk and view. `den` does not depend on j or on the other view. `lam` reduces to `(d0+dl)*(ray·n)/den`, a scalar per point, so only the projection, the `grid_sample` and the NCC actually depend on j.
- evidence: I read the loop.
- fix: Per chunk, precompute `den` and `rn = (ray[sl]*nrm[sl]).sum(-1)`. Process J depths per iteration (J = 8 to 16): `lam = (d0+deltas[j0:j1])[None,:,None]*rn[:,None,None]/den[:,None,:]` gives Pp of shape (B, J, P, 3). Make one `grid_sample` with a (1, B·J·P, 1, 2) grid and write `best[sl, j0:j1]`. Replace `float(wv.max())` with a CPU boolean per (chunk, view) computed once.
- impact: Roughly J× fewer launches in the sweep. It is the dominant cost of `fit_n1`, so a 2-4× speed-up of Stage 2 known-camera mode is plausible.
- verify: `torch.allclose(best_old, best_new, atol=1e-5)` on a fixed input, plus timing.
- risk: Larger chunk memory, about 1200 × 16 × 225 × 6 floats ≈ 100 MB. Lower the chunk size if needed.

### FIT-8. `_n7` uses absolute world heights (1.48 m, 1.44 m) that only fit the default MPFB2 body height
- category: quality-limit
- severity: P1
- confidence: high on the mechanism. Not checked: how much heights vary across subjects.
- location: `src/moppet/fit3d/sweep_fit.py:680, 706, 711` (_n7_rigid_harmonic_polish)
- anchor: `anc = (n_skin >= 1) & (head_w > 0.5) & (V0[:, 2] > 1.48)` / `aw[(V0[:, 2] < 1.44) | (head_w <= 0.1)] = 500.0` / `fade = np.clip((V0[:, 2] - 1.44) / 0.04, 0.0, 1.0) * ...`
- problem: Body height is a fitted macro (the `height` phenotype). On a shorter subject the face sits below 1.48 m: the anchors lose the lower face and `fade` = 0 freezes it, so the rigid and harmonic polish applies only to the forehead. On a taller subject the anchors and the blend extend into the neck. Pixel-unit constants have the same one-subject tuning: patch half-sizes, `max_lm_px`, contour `max_px`, the 20 px landmark border. Those tie the fit to one image resolution.
- evidence: I read `_n7` and confirmed it runs whenever `not sparse_stereo` (`:1018-1019`).
- fix: Express the heights relative to the head: e.g. `z_chin = landmark 152` (or `percentile(V0[head_w>0.5,2], 2)`), with anchor `z > z_chin + 0.02` and blend start `z_chin − 0.02`. `refine_face.py:524-531` already measures relative to the chin. Scale pixel constants by `f / f_ref` or by the head size in pixels.
- impact: Correct polish behaviour for any body height.
- verify: Run `fit_n1` on the same views with the base mesh translated by +0.15 m in z (and cameras shifted to match). Today the output differs; after the fix it should equal the shifted original.
- risk: Changes known-camera results; compare eval landmark and normal metrics.

### FIT-9. Cutting the base mesh to head and neck in `refine_hair` creates a false silhouette edge that pulls long hair toward the chin-level contour
- category: bug
- severity: P2
- confidence: medium. Not checked: an actual long-hair run. The IoU gate may reject the result.
- location: `src/moppet/fit3d/hair_sil_fit.py:18-33` (refine_hair); consumer `fit3d/body_fit.py:102-138`
- anchor: `keep_b = hw_arr > 0.04` / `fb_keep = keep_b[bf_arr].all(axis=1)` / `V = np.concatenate([b_v_sub, hv]); F = np.concatenate([b_f_sub, ...])`
- problem: This edit landed minutes ago. Before it, the torso was rendered, so hair lying over shoulders and chest was inside the silhouette and was not a fit candidate. Now that hair sits on the rendered boundary (`dd < 2.5`, and `side_max=1.01` admits every vertex). `ref_ymax` removes reference contour points below chin − 6 cm, but it does not remove model candidates below that row. Those candidates are matched within 90 half-resolution px to contour points near that row and pulled sideways or up. `score()` also compares the torso-less render with references that include shoulders. The 0.005 IoU acceptance gate (`:116`) then either rejects a useful fit or measures against a biased baseline.
- evidence: I read `refine_hair` and `fit_body`.
- fix: Choose one.
  - Keep the torso for rendering only, using a cheap subset (e.g. torso faces decimated to 3k with `rng.choice`) inside `render` and `score`.
  - In `fit_body`, when `ref_ymax` is given, also drop `cand` with `uv[cand,1] >= ym`.
- impact: Stops spurious pulls on long hair and makes the acceptance test fair again.
- verify: On a long-hair subject, log per-view candidate counts below `ym` and the IoU before and after; check that hair tips do not move upward.
- risk: The second option also affects body fits that pass `ref_ymax`, but only hair passes it today.

### FIT-10. `rasterize_zbuffer_np` loops over every triangle in Python on the CPU, which limits Stage 2B to a 256-320 px full-frame raster
- category: waste-time
- severity: P2
- confidence: medium. Not checked: timing.
- location: `src/moppet/stages/diff_raster.py:103-143` (rasterize_zbuffer_np); callers `refine_face.py:573` (every 15 steps per view), `bake_skin_pbr.py:806`, `hair_gaussian_splats.py`, `eval/feature_pinmap.py:251`, `eval/ear_pinmap.py:151`
- anchor: `for fi in valid_f:` / `xs = np.arange(x0, x1 + 1, dtype=np.float32) + 0.5`
- problem: There is no backface culling, so every in-view face (about 30k on the head sub-mesh) costs one Python iteration of about 15 numpy calls, on the order of 1 s per call. Stage 2B refreshes it 8× per view. The cost is why `refine_face_differentiable` rasterises the whole frame at `raster_size=256/320` (`refine_face.py:471, 1417`). At that size a head filling 40% of the frame is about 100-130 px wide, so the Marigold normal and chamfer silhouette losses work at roughly 2-3 mm per pixel. The repo also has 5 other rasterisers:
  - `sfs_fit.id_buffer` (GPU)
  - `dense_fit._zbuffer_visible`
  - `stages/sculpt_cycles.rasterize_silhouette_and_depth`
  - the point-splat z-buffer in `_n7` (`sweep_fit.py:663-672`)
  - `body_cam._sil`
- evidence: I read `diff_raster.py`, the `refine_face` call sites and Grep results for the callers.
- fix: Build one GPU rasteriser from the bucketed `id_buffer` of FIT-6, returning face, perspective-correct bary and depth, in a shared module. Point `rasterize_zbuffer_np` and `_n7` at it. Then let `refine_face` rasterise a head-crop K at 512-1024 px.
- impact: Seconds to tens of seconds saved per Stage 2B and per skin bake; higher-resolution normal and silhouette supervision.
- verify: Check that `face_buf` and `depth_buf` match the CPU version on a test mesh (pixel agreement > 99.9%) and time `refine_face`. If the raster size is raised, compare the eval normal-map cosine and landmark error.
- risk: GPU memory use in `bake_skin_pbr`; tie-breaking differences at depth ties.

### FIT-11. RootSIFT matching brute-forces up to 45k × 45k descriptors per view pair on the CPU
- category: waste-time
- severity: P2
- confidence: medium. Not checked: actual keypoint counts or timing.
- location: `src/moppet/fit3d/sweep_fit.py:332-350` (extract_rootsift_cloud)
- anchor: `sift = cv2.SIFT_create(nfeatures=45000, contrastThreshold=0.0025)` / `bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)` / `ms = bf.match(ds_cache[va], ds_cache[vb])`
- problem: The contrast threshold is very low on high-resolution skin, so the 45k cap is plausible. A cross-checked brute-force match then costs about 2 × 45k² × 128 ≈ 5e11 multiply-adds per pair. Every pair of non-back views is matched: 10 pairs for 5 views.
- evidence: I read the function. `fit_n1` always calls it because `refine_face` never passes `S3d`.
- fix: Move the descriptors to CUDA and compute chunked `torch.cdist` or `-2·A@B.T`, then take mutual nearest neighbours. That is exactly `crossCheck`. Keep the triangulation filters unchanged.
- impact: Likely tens of seconds to minutes of CPU time become well under 1 s on the GPU.
- verify: Compare the returned `Q` (count, plus a Chamfer distance below 1e-6) and the timing.
- risk: Ties can resolve differently, which changes Q slightly.

### FIT-12. Experimental and legacy fitters are dead or duplicated
- category: dead-code
- severity: P3
- confidence: high
- location: `src/moppet/fit3d/phenotype_fit.py` (whole file); `fit3d/dense_fit.py`; `fit3d/sfs_fit.py:42-91` (fit); `fit3d/sweep_fit.py:32-93` (sweep), `:127-140` (make_view), `:143-260` (fit)
- anchor: `def fit_phenotype(run_dir, pop_npz, p_cur, log=print, rounds=2, views=None):` and `H = (A.T @ Wm @ A) + beta * 1e-4 * (A.T @ Wm @ A).diagonal().mean() * LtL + gamma * (A.T @ Wm @ A).diagonal().mean() * sp.eye(3 * nv)`
- problem: These are reachable only from experiments or not at all:
  - Grep for `fit_phenotype|PhenotypeModel|phenotype_fit` finds no importer.
  - `dense_fit` is used only by `eval/run_approach_d.py`.
  - `sfs_fit.fit` is used only by `eval/run_approach_e.py`.
  - Legacy `sweep`/`make_view`/`fit` run only with `MOPPET_DISABLE_N1=1` (`refine_face.py:1226, 1330`) or from `eval/run_approach_h.py` and `eval/diag_*.py`.

  `sweep` and `sweep_6ch` are about 95% the same code. The inline RBF builder in `fit` (`:169-186`) duplicates `_build_rbf_basis`. The per-vertex CG block is duplicated (`:229-258` vs `:933-1011`). Legacy `fit` also forms `A.T @ Wm @ A` three times per vertex round (`:254`).
- evidence: Grep results listed above.
- fix: Delete `phenotype_fit.py`. Move `dense_fit.fit`, `sfs_fit.fit` and legacy `sweep_fit.fit/sweep/make_view` into `eval/` (or delete them together with their scripts). Move `id_buffer` into the shared raster module (FIT-10) and update the imports in `sweep_fit.py:8` and `cam_solve.py:1763`. If legacy `fit` stays, compute `AtWA` once.
- impact: About 600 lines out of the production package and one sweep implementation to optimise instead of two.
- verify: `pytest tests/unit` and Grep for the removed names.
- risk: Breaks the `eval/run_approach_*` scripts unless they are moved together.

### FIT-13. Sparse factorisations are repeated: NRICP runs spsolve 3× per iteration and DT solves 3 RHS per morph
- category: waste-time
- severity: P3
- confidence: high
- location: `src/moppet/stages/nricp_wrap.py:250-252`; `src/moppet/stages/deformation_transfer.py:133-157`
- anchor: `for c in range(3):` / `solved[:, c] = spsolve(A, rhs[:, c])` and `for i in range(len(morph_deltas)):` / `out[i] = self.transfer_morph_delta(morph_deltas[i])`
- problem: `spsolve` refactorises A (a bi-Laplacian on about 20-40k vertices) for each coordinate: 18 factorisations where 6 are needed. DT recomputes `e1_fit`/`e2_fit` (constants) for each of the 67 morphs and issues 201 single-RHS solves.
- evidence: I read both files.
- fix: NRICP: `lu = splu(A.tocsc()); solved = lu.solve(rhs)` (2-D rhs). DT: precompute `e1_fit`/`e2_fit` in `__init__` and build `rhs` for all morphs as (V, 3M), then call `self._lu.solve(rhs)` once.
- impact: About 3× faster NRICP solves; DT in one batched solve. Results identical.
- verify: Use `np.allclose` on the outputs before and after, plus timing.
- risk: None.

### FIT-14. `make_view_6ch` keeps duplicate full-resolution float32 copies of each view in RAM
- category: waste-memory
- severity: P3
- confidence: high
- location: `src/moppet/fit3d/sweep_fit.py:269-295` (make_view_6ch); use at `:389`
- anchor: `feat = np.concatenate([rgb, gx[..., None], gy[..., None], hp[..., None]], axis=-1)` / `rgb=rgb,` / `feat=feat,`
- problem: Each view keeps `gray` (4 B/px), `rgb` (12 B/px) and `feat` (24 B/px) on the CPU, plus `feat` on the GPU. The CPU `feat` is read only for channel 5 (`A["feat"][..., 5]`) in the texture gate, and `feat[..., :3]` duplicates `rgb`. At 12 MP that is about 300 MB of redundant RAM per view.
- evidence: Grep for `"feat"` matches only line 389 and the constructor.
- fix: Store `hp` (H×W float32) instead of `feat` and change line 389 to `A["hp"]`. Keep `img` on the GPU.
- impact: About 24 B/px less RAM per view (around 1.5 GB at 5 × 12 MP).
- verify: Check that the `sweep_6ch` outputs are identical.
- risk: None.

## Checked and found sound
- `sweep`/`sweep_6ch`: the id buffer samples at pixel centre +0.5 while the patch is centred on (xs, ys). This is self-consistent: plane hypotheses, patch rays and the output point `Pn` all use the same ray through P3.
- `contour_constraints`: dividing the image-space residual by the norm of the projected Jacobian (delta/gn) gives a correct point-to-plane distance in metres.
- `_n7`: the Kabsch rotation and translation, including the reflection fix, map V0 to Vout correctly.
- `DeformationTransferSolver`: polar rotation with the det < 0 correction, and the e1/e2 edge formulation, are correct (the defect is only the weight scale, FIT-2).
- `sweep_fit` has no autograd graphs: no `requires_grad` tensors, and `id_buffer` and `rasterize_zbuffer_np` run under `no_grad`.
- `umeyama_similarity` guards against reflection. The GLB Y-up to Z-up mapping (x, −z, y) has det +1, so triangle winding and normals are preserved.
- `rasterize_zbuffer_np` computes perspective-correct depth and barycentrics correctly; the missing backface cull is harmless under the z-test.
- `fit3d/sculpt_cycles.compute_vh_pointmap_error`: the back-projection `K⁻¹[dx·z, dy·z, 0]` is correct for zero skew.

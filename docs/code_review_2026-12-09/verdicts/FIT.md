# Verdicts: FIT

> **Validator verdicts (2026-12-09)** on `../findings/FIT.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

FIT-1: PARTLY. I rate it P2; the reviewer said P0.
evidence: nricp_wrap.py:247-249 `A = W_data + W_anch + float(lap_weights[it]) * LtL` / `rhs = (w_data[:, None] * t_v_use[nn_idx]) + (anchor_base[:, None] * verts[active_idx])`. refine_face.py:1001 `if params.enable_nricp and params.coarse_target_mesh and Path(...).exists():`
correction: The mechanism is right. Three things need changing.
- It is opt-in: `coarse_target_mesh` defaults to None (schema.py:163), so it is not P0.
- The anchor runs from 0.45 to 6.45 (`0.45 + 6*stiff**2`), not 0.45 to 1.45.
- The finding leaves out the mitigation: the final delta is scaled by hw, mirrored, Laplacian-smoothed and clamped to 14 mm (`:255-269`).
The displacement-space fix and the verify test both work. Calling `wrap_mpfb2_head` is not a drop-in replacement: it returns a tuple, needs `align_info` from `align_prior_to_base`, uses max_disp 45 mm against 14 mm and anchor 0.003, and has no symmetrisation by default.

FIT-2: CONFIRMED. I rate it P2; the reviewer said P1.
evidence: deformation_transfer.py:55 `w = np.sqrt(np.maximum(areas, 1e-10))`; :111 `anchor_w = np.where(anchor_mask > 0.5, 1.0, anchor_weight)`; refine_face.py:1627 `anchor_weight=1e-3,`
correction:
- The conclusion holds (see (b)). The "6π²·area" bound is wrong; the Gershgorin bound is ≤2·diag ≈ 16·area. The finding also says diag ≈ 3e-5 to 8e-5 for areas of 1e-6 to 1e-5; that range should be 8e-6 to 8e-5.
- It missed a second caller, wrap_mpfb2.py:665, which uses the default 1e-3. That caller is CLI-only.
- The outcome equals the naive additive transfer, so this is a quality and wasted-compute loss, not a break. That is why I rate it P2.

FIT-3: CONFIRMED. I rate it P2; the reviewer said P1.
evidence: mcp_server.py:481 `recipe.face = recipe.face.model_copy(update={"enable_sculpt_cycles": True})`. Grep finds `enable_sculpt_cycles|bezier_pins_path` only in mcp_server.py and schema.py. Nothing in Workbench/src, skills or eval uses them.
correction: The deletion list is incomplete.
- `rbf_bezier_displace` is also exported from rig/__init__.py:20,36 and has parity tests (test_phase2…:882-913), plus Rust tests in geom_rig.rs.
- test_phase4…:600 tests `moppet_sculpt_cycles`, so 4 test files break, not 3.
- mcp_server.py:50-51 also tracks the two JSON files and would need cleaning up.

FIT-4: PARTLY. I rate it P2; the reviewer said P1.
evidence: sweep_fit.py:744 `act = np.flatnonzero(head_w > 0.5)`; :711-712 `fade = np.clip((V0[:, 2] - 1.44) / 0.04, 0.0, 1.0) * np.clip(head_w, 0.0, 1.0)` / `V_fin = Vout + fade[:, None] * ((V_rig + U_out) - Vout)`
correction:
- This runs on known-camera runs only (see (c)).
- "Nothing else tapers the jump" is overstated. Where V0z > 1.44, `_n7` harmonically extends U across the 0.1 < hw ≤ 0.5 band (aw = 0.05 there, pinned at hw ≤ 0.1) and blends by `fade ∝ head_w`. That roughly halves the step.
- The full step stays only below z = 1.44 or in sparse_stereo mode.
- NEEDS-RUN: the z of the hw = 0.5 ring, and the edge stretch there.

FIT-5: CONFIRMED. I rate it P2; the reviewer said P1.
evidence: sweep_fit.py:381 `idb, bary = id_buffer(X, Ft, Kt, Rt, tt, W, H, smax=40)` and :435 `dm = _depth_map(X, Ft, ob, dev)`, inside the `for rn in refs` loops at :860 and :955.
correction:
- Known-camera runs only. With 5 non-back views over 7 rounds that is 175 rasterisations against 35, as stated.
- The std map is built once per view per round, so it is redundant only across rounds. The finding implies more waste than that.
- "Tens of GB of VRAM traffic" is unmeasured.

FIT-6: PARTLY. I rate it P2; the reviewer said P1.
evidence: sfs_fit.py:20 `ok = ((hi - lo) <= smax).all(1) & ...`; :24 `p = lo[:, None, :] + off + 0.5  # (f, s*s, 2)`
correction:
- Known-camera runs and `cam_solve.refine_with_mesh` only.
- The memory per sample is understated. The named live tensors alone (p, v2, d20, d21, w0, w1, w2, zp, inside, px, py, plus the bw stack) come to about 77 B per sample, or ≥120 KB per face.
- The silent drop and the inf depth passing the occlusion gate are both true.
- NEEDS-RUN for whether any face exceeds 40 px at the actual known-camera resolution. That needs edge length × px/mm > 40.

FIT-7: CONFIRMED. I rate it P3; the reviewer said P2.
evidence: sweep_fit.py:461-463 `den = (rd * nrm[sl][:, None]).sum(-1)` / `lam = ((Pc - cam)[:, None] * nrm[sl][:, None]).sum(-1) / den`
correction:
- Known-camera runs only.
- `lam` is per (point, patch pixel), not "a scalar per point". Only the numerator `(d0+dl)·(ray·n)` is per point. The proposed fix shapes it correctly anyway.
- The iteration count of 23k holds only when N hits the 55k cap.
- The speed-up is NEEDS-RUN.

FIT-8: CONFIRMED. I rate it P2; the reviewer said P1.
evidence: sweep_fit.py:680 `anc = (n_skin >= 1) & (head_w > 0.5) & (V0[:, 2] > 1.48)`; :706 `aw[(V0[:, 2] < 1.44) | (head_w <= 0.1)] = 500.0`
correction:
- Known-camera runs only.
- The default phenotype height is fixed at 0.55 (schema.py:147) and nothing fits it per subject. The constants misfire only when the recipe or agent changes height.
- The translation test is a good verify step.

FIT-9: CONFIRMED. I rate it P2; the reviewer said P2.
evidence: hair_sil_fit.py:20 `keep_b = hw_arr > 0.04`; body_fit.py:128-129 `kq = q[:, 1] < ym` / `q, nq = q[kq], nq[kq]`, which filters only the reference contour, never `cand`.
correction:
- This runs on the default path (`silhouette_fit=True`).
- head_silhouette.png is the full foreground (ingest.py:242), so shoulders are in the reference.
- I cannot confirm "minutes old", because the tree is not a git repo.

FIT-10: PARTLY. I rate it P2; the reviewer said P2.
evidence: diff_raster.py:104 `for fi in valid_f:`; refine_face.py:571 `if step % 15 == 0:` (120 steps gives 8 refreshes); :1417 `raster_size=320 if has_bare_sil else 256,`
correction:
- The loop exists and has no backface culling, and the path runs by default.
- "This cost is why 256 px was chosen" is speculation.
- The timing is NEEDS-RUN.
- The path should be `src/moppet/eval/feature_pinmap.py`, not `eval/`.
- hair_gaussian_splats is not default (mode=archetype_cage).

FIT-11: CONFIRMED. I rate it P3; the reviewer said P2.
evidence: sweep_fit.py:332 `sift = cv2.SIFT_create(nfeatures=45000, contrastThreshold=0.0025)`; :344 `bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)`; refine_face.py:1317-1328 passes no S3d.
correction: Known-camera runs only, and once per fit. The keypoint counts and the timing are NEEDS-RUN.

FIT-12: CONFIRMED. I rate it P3; the reviewer said P3.
evidence: Grep finds no importer of `phenotype_fit`. `dense_fit` is used only by eval/run_approach_d.py and `sfs_fit.fit` only by run_approach_e.py. sweep_fit.py:254 forms `(A.T @ Wm @ A)` three times.
correction: The eval scripts diag_cover.py, diag_sweep2.py and run_approach_h.py also use `sweep` and `make_view`.

FIT-13: CONFIRMED. I rate it P3; the reviewer said P3.
evidence: nricp_wrap.py:251-252 `for c in range(3):` / `solved[:, c] = spsolve(A, rhs[:, c])`
correction: The NRICP part runs only with a coarse target. The DT gain is modest: it already reuses one LU, so the change only batches the triangular solves.

FIT-14: PARTLY. I rate it P3; the reviewer said P3.
evidence: sweep_fit.py:389 `A["feat"][..., 5]` is the only use of the CPU `feat`.
correction:
- Known-camera runs only.
- Keeping `hp` saves 20 B per pixel, not 24: about 250 MB per view at 12 MP, about 1.2 GB for 5 views.

Additional

(a) Each iteration solves `A = W_data + W_anch + λ_it·LtL`, where:
- `W_data = diag(w_data)`, with `w_data = valid ? (1-sub_stiff)*sub_hw : 0`
- `W_anch = diag(anchor_base)`, with `anchor_base = 0.45 + 6*sub_stiff**2`
- `λ_it = geomspace(60, 14, iterations)[it]`
- `LtL = LᵀL`, with `L = I - D⁻¹Adj`

The right-hand side is `rhs = w_data*t_v_use[nn_idx] + anchor_base*verts[active_idx]`. It is solved per column with spsolve, then `sub_v = 0.4*sub_v + 0.6*solved`.

The smoothness term acts on absolute positions and there is no `λ·LtL·x0` on the right-hand side, so the template's own curvature is penalised. Fine features are bounded by the 14 mm clamp.

When it runs:
- `coarse_target_mesh` is None by default.
- `enable_nricp` is True by default.
- The gate is refine_face.py:1001.
- It runs only with `--coarse-target` (cli.py:55-63), the MCP build argument, or a recipe. The .e2e_vela recipe has the target but `enable_nricp: false`.

Severity P2.

(b) I assume edge length h = 2–4 mm, so area ≈ 0.43h² = 1.7e-6 to 6.9e-6 m². GᵀG is a weighted graph Laplacian. Its diagonal is about 8·area = 1.4e-5 to 5.5e-5, and λ_max ≤ 2·diag = 2.8e-5 to 1.1e-4. The anchor share a/(a+μ) is therefore ≥ 0.90 to 0.97 at the highest frequency and →1 at low frequency. The claim holds for h ≤ 4 mm; at 6 mm the share is about 0.8. Production passes 1e-3 (refine_face.py:1627).

(c) `face.known_cameras` (schema.py:179) is None by default. `fit_n1` runs only when `known_cameras` is set and the file exists (refine_face.py:1221), `MOPPET_DISABLE_N1` is not "1", and there are ≥2 views. Only eval/run_synth_cli.sh sets it. FIT-4–8, 11 and 14 therefore affect known-camera runs only.

(d) The current code matches the description: it slices to hw > 0.04, uses `side_max=1.01` and `max_match_px=90`, and `ref_ymax` filters only q. The uncalibrated-view `solve_body_camera` now also uses the torso-less mesh, but only when there are fewer than 4 cameras.

Missed defects:
1. refine_face.py:1237-1242 / hair_sil_fit.py:61 `c.get("method") in (..., "known_camera", ...)`. No code ever writes `method="known_camera"`, so known-camera views outside the PnP loop (for example three_quarter_back_*) have no method. Downstream, hair_sil_fit, body_cam:109 and bake_skin_pbr:694/711 skip them or re-solve them from the silhouette. Fix: set `method="known_camera"` in the update at :1240 and :1608.
2. wrap_mpfb2.py:665 `DeformationTransferSolver(V0, V_wrap, F, anchor_mask=...)` inherits the FIT-2 anchor scale. It is CLI-only; apply the same fix there.

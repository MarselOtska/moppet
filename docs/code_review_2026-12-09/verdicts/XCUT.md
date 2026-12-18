# Verdicts: XCUT

> **Validator verdicts (2026-12-09)** on `../findings/XCUT.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

XCUT-1 — CONFIRMED — severity P1 (reviewer said P1)
evidence: web/moppet-materials.js:133 `#ifdef USE_UV` / :135 `texture2D(uZoneMask, vUv)`; three r187 uv_pars_vertex/uv_vertex/uv_pars_fragment (three.module.js:503-507) are all inside `#if defined( USE_UV ) || defined( USE_ANISOTROPY )`.
correction: The list of blocks is right: skin 133-144, 151-158, 177-181, 203-213; iris 303-357; occlusion 396-402; tearline 447-450; hair 542-570, 590-611. None of them would fail to compile once USE_UV is defined. MeshBasic (vertex$a) and MeshPhysical (vertex$5) both include uv_vertex. `vNormal`, `vViewPosition`, `roughnessFactor`, `normal`, `map` and `material.clearcoat` are all declared earlier in the chunk order. The fix line is correct for r187, and it must use the spread form so it keeps STANDARD/PHYSICAL; `mat.defines.USE_UV = ''` would throw on MeshBasic. One caveat: the tearline soft edge stays a no-op, because every tearline UV is (0.5,0.5) (blender/build_eyes_hd.py:213).

XCUT-2 — CONFIRMED — severity P1 (reviewer said P0)
evidence: three.module.js:10111-10112 (premultiplied branch) `case MultiplyBlending: gl.blendFuncSeparate( gl.DST_COLOR, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE );`
correction: The fix (`premultipliedAlpha: true`) is right, but the blend function the reviewer quotes is wrong. r187 uses (DST_COLOR, ONE_MINUS_SRC_ALPHA, ZERO, ONE). Because the shader forces alpha to 1, that gives dst·src as intended. I rate it P1, not P0: it is viewer-only and the GLB data is fine. Note that Blender already sets the occlusion alpha to 0 (apply_skin_pbr.py:186), but the viewer swaps the material out anyway. The test asserts the `MultiplyBlending` token (test_phase1…:245), so it actually locks the bug in.

XCUT-3 — CONFIRMED — severity P2 (reviewer said P1)
evidence: mcp_server.py:431 `out["build"] = proj.build(from_stage="fit_face", to_stage="eval")`. `targets` is read only in blender/build_base_hd.py:495 and build_vitruvian_cc0.py:714. The other four fields are read nowhere.
correction: The stated risk does not exist. schema.py uses plain pydantic `BaseModel` (default extra="ignore"), so old recipe.json files still load after the fields are deleted. I rate it P2 because no in-tree client (Workbench, SKILL.md) calls these MCP tools. Note that `enable_sculpt_cycles` already defaults to True (schema.py:198), so the tool's recipe edit changes nothing even in principle. The fix should also remove the tool names from the expected-tool list at test_phase4…:480-481.

XCUT-4 — CONFIRMED — severity P2 (reviewer said P1)
evidence: refine_face.py:1305-1306 loads the canonical map unconditionally; landmark_map.py:238 checks `len(_hd["verts"]) == _c["vertex_count"]` (canonical: 53514/107024).
correction: The path runs only when face.known_cameras is set (default None, refine_face.py:1221). It is also not limited to vitruvian: any head npz whose counts differ from 53514/107024 would hit it, for example MPFB2 with a different subdiv_level, if that changes the counts. In known-camera mode the manifest map is not sanitized (line 996), so `lm_src = landmark_map` gives bit-identical results when the topology matches. The fix is correct.

XCUT-5 — CONFIRMED — severity P2 (reviewer said P1)
evidence: render_eval_views.py:130 `if prev is None or c.get("method") == "pnp_landmarks" or prev.get("method") != "pnp_landmarks":` versus score.py:265 `ref_by_kind[v.kind] = v`
correction: There is a second divergence the reviewer missed. refine_face.py:1027-1057 never solves cameras for views whose names contain tokens such as "eyes-closed", "teeth", "smil" or "hand". score.py:263 does not exclude those names, so such a view can become `front_ref` while the render uses a different view's camera. score.py also never reads the `calibrated` flags that render_eval_views returns (line 233), so it scores against the fallback orbit render. Every view does get a camera (canonical_portrait fallback at refine_face.py:1146), so the pnp-preference divergence needs a PnP failure on the last view of a kind. The fix should use the solved-camera set as the source of truth.

XCUT-6 — PARTLY — severity P3 (reviewer said P2)
evidence: sweep_fit.py:71 `rd = ... ptA[...]` (integer xs) vs sfs_fit.py:24 `p = lo[:, None, :] + off + 0.5`; body_cam.py:28 integer-centre cv2 fill.
correction: The mechanisms are real, but the sweep and contour paths run only with known_cameras. Body_cam cameras go to 05_eval/cameras_all.json, which the pipeline's own eval never reads (it reads 02_face/cameras.json). The consumers are eval/tier_a, make_deliverables (`moppet deliver`), hull_ceiling, solve_arkit_pose and run_all, not the pipeline's eval overlays. The roughly 2 px figure holds: (0.5/s−0.5) is 1.5 px, plus 0.5 against a +0.5 consumer. The reviewer missed one default-path case: hair_sil_fit.py:73 rasterises with body_cam._sil against PnP K, which gives a half-pixel bias. In the `_sample` fix, ptA must also become xs+0.5.

XCUT-7 — PARTLY — severity P3 (reviewer said P2)
evidence: refine_face.py:571 `if step % 15 == 0:` → diff_raster.py:104 `for fi in valid_f:` per-face loop.
correction: The refine loop does call the Python rasteriser 8 times per view at the default 120 steps. render_passes._rasterize_buffers, however, is reached only from the CLI `render-passes` command and the MCP render_pass tool, never from the build. dense_fit and hair_gaussian_splats are eval-only or behind a mode flag, and the smax drop happens only on the known_cameras path. The time saved is unmeasured. NEEDS-RUN: time rasterize_zbuffer_np on the subdivided head at the rw×rh of a default fit_face run.

XCUT-8 — CONFIRMED — severity P2 (reviewer said P1)
evidence: rig/__init__.py:3 `from moppet.rig.joint_from_vert import (` is executed by mcp_server.py:36 (`moppet.rig.collision_shapes`) and render_passes.py:26.
correction: The Workbench risk does not exist: Workbench has no Python importers, and its only moppet reference is the JS shader plus viewer.html:879. The reviewer's search missed relative imports (`from .x`), but all of their targets (sfs_fit, mv_fit, body_fit, body_cam) are reachable, so the classification holds. Dead code is not P1. The removal also contradicts docs/cc5_port_plan.md, which lists these as "Completed & Verified", so that document must change along with the code.

XCUT-9 — PARTLY — severity P3 (reviewer said P2)
evidence: report.md:164 names `full_sil_fit.py` as the tool that produced the full-view runs; eval/run_all.py:51 reads `out/{full..full6}/…/05_eval/cameras_all.json`.
correction: full_sil_fit is a manual CLI tool (its `__main__` is at :369) whose outputs live eval scripts still read, so it is not dead in practice. feature_pinmap and ear_pinmap are documented as the mandatory pre-render gate (docs/CYCLE_LEARNINGS.md:65). ear_pinmap has no `__main__` and no importer, so it can only run interactively. The truly orphaned code is phenotype_fit, shape_model, ear_pinmap and blender/apply_hair_3dgstrands.py. Everything else needs an owner decision.

XCUT-10 — CONFIRMED — severity P3 (reviewer said P2)
evidence: wardrobe/rust_ops.py:26-32 `_PHASE4_SYMBOLS = (... "cb_transfer_skin_weights_f32", ...)` gates has_wardrobe_lod_rust_ops(), which mcp_server.py:318 reports.
correction: The fix has to edit the symbol tuples that gate the has_* checks: wardrobe/rust_ops.py:29, rig/rust_ops.py:100-104 and anim/rust_ops.py:100-104. Otherwise has_* returns False once a kernel is gone. The Rust kernels are sculpt_anim.rs:111, :387 and :501 (inline Rust tests at 703-906), wardrobe_lod.rs:754 (test at :1760), and geom_rig.rs. Keep cb_project_points_pinhole_f32, which render_passes uses.

XCUT-11 — PARTLY — severity P3 (reviewer said P2)
evidence: ingest.py:32 `... or s.startswith(("04-", "05-")): return "expression"`, and hair_fit.py:188 selects `c.get("kind") == "front"`.
correction: The example is wrong. 04- and 05- files get kind "expression", so hair_fit and score never pick them. The real divergences are elsewhere. refine_face (1027-1057) and hair_sil_fit (51-52) use long token lists that score and render (02-, body, standing, leaving, " - copy") do not. "copy" and " - copy" differ. The selection rules differ too: hair_fit takes the first 03- front, score the last view of the kind, and render the last pnp camera. The fix is sound.

XCUT-12 — PARTLY — severity P3 (reviewer said P2)
evidence: nricp_wrap.py:53 `for mesh in gltf.get("meshes", []):` ignores the nodes; wrap_mpfb2.py:57-63 applies `loaded.graph[node_name]`.
correction: On the default path (face.coarse_target_mesh=None) nricp_wrap is never used. body_cam and cli read Blender-exported GLBs. The one correct reader is in a tests-only module. "Common for TRELLIS/Pixal3D outputs" is unverified. NEEDS-RUN: dump the node TRS of a real Pixal3D GLB. Risk the reviewer missed: trimesh's default `process=True` merges vertices, so swapping the raw accessor reader changes vertex counts and order.

XCUT-13 — PARTLY — severity P2 (reviewer said P2)
evidence: Workbench/src/viewer.html:265-267 creates three DirectionalLights (fill and rim at intensity 0).
correction: The cornea and micro-normal claims hold (see (c)). The SSS claim is wrong for the Workbench: there NUM_DIR_LIGHTS=3, so the vec3(1) fallback never runs. The real effect is that averaging over the two zero-intensity lights cuts the SSS direct term to a third. "Large at grazing angles" overstates the micro-normal problem.

XCUT-14 — PARTLY — severity P3 (reviewer said P2)
evidence: mesh_hygiene.py:817-825 `_fold_overs_np` matches blendshape_checks.py:401-411 line for line.
correction: The fold-over copies agree, so only the self-intersection definitions differ: segment-triangle without coplanar (blendshape_checks), tolerance with coplanar (mesh_checks), and BVH overlap with eps (hygiene). feature_pinmap is unused, so its flip counter does not matter. The fix is fine, but if blendshape_checks switches to coplanar detection, its gate becomes stricter. That is allowed because thresholds.yaml stays untouched.

XCUT-15 — PARTLY — severity P3 (reviewer said P3)
evidence: body_wrap.py:73 `return ((sparse.diags(deg) - adj) / mean_deg).tocsc()`
correction: There are three normalisations, not two (D−A divided by mean degree is the third). mv_fit's D−A is only used for an eigenbasis, whose eigenvalues are normalised (mv_fit.py:304). sweep_fit:254 and :1007 scale LtL by the mean of the data-term diagonal. So "weights not comparable" has little practical effect.

XCUT-16 — PARTLY — severity P3 (reviewer said P3)
evidence: tests/unit/test_mesh_checks.py:169-170 recount the pairs on `device="cpu"` and assert `n == r["intersecting_pairs"]`.
correction: The GPU/CPU comparison does exist, just in the next test; test_torus is only misnamed. The DINOv2 call already passes `allow_fallback=True`, so it is slow only when the model is cached. The other points hold.

Additional

(a) Reachability (module | reviewer | mine | deciding importer/launcher)
fit3d/cam_solve | eval-only | eval-only | eval/run_cam_solve.py:22 (manual experiment)
fit3d/dense_fit | eval-only | eval-only | eval/run_approach_d.py:4
fit3d/bezier_pin_fit | tests-only | tests-only | test_phase2:23
fit3d/body_regressor | tests-only | tests-only | test_phase2:30
fit3d/sculpt_cycles | tests-only | tests-only | test_phase3:38
stages/sculpt_cycles | tests-only | tests-only | test_sculpt_cycles.py:8
stages/hair_3dgstrands | tests-only | tests-only | test_hair_3dgstrands.py:5 (hair_fit.py:365 imports hair_gaussian_splats, not this)
priors/wrap_mpfb2 | tests-only (transitive) | same | hair_3dgstrands.py:30; `__main__` :676 with no launcher
priors/mv_align | tests-only | tests-only | test_mv_align.py:8 (manual use per docs/PATH3_LORA_STRATEGY.md:49)
priors/body_wrap | tests-only | tests-only | test_phase3:45
priors/morph_regressor | tests-only | tests-only | test_phase3:46
priors/__init__ | tests-only | tests-only | loaded by any moppet.priors.* import (tests, hair_3dgstrands, the -m tools)
rig/joint_from_vert | tests-only | tests-only for calls, but loaded at runtime | rig/__init__:3, imported via mcp_server:36, lod_baker:24, render_passes:26
rig/eye_attach_align | tests-only | tests-only | test_phase3:59; fit3d/sculpt_cycles:26
rig/calibrate_expressions | tests-only | tests-only | test_phase3:55
skin/pbr_synth | tests-only | tests-only | test_phase3:75 (not in skin/__init__)
anim/retarget | tests-only | tests-only, loaded at runtime | anim/__init__:12 via cli.py:163 and rig/wrinkles:18
mix/mixer | tests-only | tests-only | test_phase3:44 (no `moppet mix` CLI command exists)
mix/__init__ | tests-only | tests-only | tests only
wardrobe/transfer_weights | tests-only | tests-only, loaded at runtime | wardrobe/__init__:35 via mcp_server:39-42
fit3d/full_sil_fit | unused | manual CLI with eval consumers | no launcher; report.md:164; outputs read by eval/run_all.py:51
fit3d/phenotype_fit | unused | unused | none
priors/shape_model | unused | unused | none
priors/run_pixal3d | unused | manual -m | docstring only
priors/mpfb2_population | unused | manual -m | docstring only
eval/feature_pinmap | unused | manual gate | `__main__` :510; CYCLE_LEARNINGS.md:65
eval/ear_pinmap | unused | unused | no `__main__`, no importer
Not in the table: fit3d/body_cam is reachable on the default path (pipeline.py:150 in the eval stage, and hair_sil_fit.py:8 in the hair stage with silhouette_fit=True). The reviewer's search missed relative imports such as hair_sil_fit→body_fit and sweep_fit→sfs_fit, but their targets are all reachable anyway.
Totals: the counts are unchanged and add up (24,423 / 2,021 / 8,326 / 2,016 = 36,786); I did not re-measure line counts. Of the 2,016 "unused" lines, 1,623 are documented manual tools and only 393 are truly orphaned (phenotype_fit 71, shape_model 27, ear_pinmap 295).

(b) Delivered features in cc5_port_plan.md "Completed & Verified" that are tests-only or unused:
- Phase 1 (#6): eye_occlusion, 10-zone skin and parametric iris are dead in the browser (XCUT-1 and XCUT-2).
- Phase 2: #4a joint_from_vert, the body solver (body_regressor), and #3 Bezier pins (bezier_pin_fit).
- Phase 3: #2b morph_regressor, ActorMIXER/Delta-Mush (mix/mixer), #9 calibrate_expressions and the LiveLink/BVH retarget, #13 eye_attach_align, #14 sculpt_cycles (both copies), 16-bit displacement and "Neural PBR" (pbr_synth), and BodyWrap (body_wrap, line 88).
- Phase 4 (#8): weight transfer (transfer_weights).

(c) XCUT-13 shader maths:
1. Cornea: confirmed. opaque_fragment emits vec4(outgoingLight, diffuseColor.a=0.03) under non-premultiplied NormalBlending, so specular is scaled by 0.03. The transmission fix works in r187, because transmissive objects go to their own render list ahead of `transparent`. It adds a transmission pass.
2. Micro-normal: confirmed. The xy offset is applied in view space, so it is screen-locked and has no z component. Magnitude does not grow at grazing angles. The r187 `tbn` exists under USE_NORMALMAP_TANGENTSPACE (three.module.js:439), so the fix is valid.
3. SSS: confirmed that point lights are ignored and that the result is averaged rather than summed. The no-light fallback is unreachable in the Workbench viewer, which has three directional lights.

(d) Missed defects
1. blender/build_eyes_hd.py:213 `uv_layer.data[li].uv = (0.5, 0.5)`. Every tearline UV is constant, so the shader's soft-edge fade (moppet-materials.js:448-449) can never act. Fix: assign u along the strip and v across it.
2. src/moppet/eval/score.py:256 `rendered = res.payload.get("renders", {})`. The `calibrated` flags from render_eval_views.py:233 are ignored, so metrics are computed against fallback orbit renders. Fix: skip a kind, or mark its metrics invalid, when calibrated[kind] is False.

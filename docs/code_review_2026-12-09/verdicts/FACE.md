# Verdicts: FACE

> **Validator verdicts (2026-12-09)** on `../findings/FACE.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

FACE-1 — PARTLY — severity P2 (reviewer said P1)
evidence: refine_face.py:1376 `if has_bare_sil:` guards the block. Inside it, refine_face.py:1385 reads `submental = (neutral_verts[:, 2] >= z_chin - 0.045) & (head_weight > 0.25)`.
correction: The missing upper bound is real. But the block only runs when `bare_silhouettes` is set (default None, schema.py:182) or someone places masks_dir/bare_head_silhouette.png by hand. Nothing in src, blender or eval writes that file, so "every run" means off-default runs only. The nose is not affected: its base stiffness is 1-hw≈0 (build_base_hd.py:308). Ears come back to 0.86 at :1406. The vertices that really lose stiffness are inner_mouth (0.92) and the neck taper (0.25<hw<0.82). The arithmetic is wrong: free_w=(1-s)·hw, so at hw=0.3 it goes 0.09→0.25, not 0.21→0.25. The fix's `y > chin_y` direction is correct (behind the chin).

FACE-2 — CONFIRMED — severity P1 (reviewer said P1)
evidence: refine_face.py:1563 `solved_cameras[rv.name]["method"] = "profile_calibrated"` is in the PnP branch. bake_skin_pbr.py:694 `c.get("method") in ("pnp_landmarks", "known_camera", "silhouette_orbit+landmarks")`.
correction: Minor points only.
- body_cam writes its re-solve only to 05_eval/cameras_all.json; 02_face/cameras.json is untouched.
- full_sil_fit (260/347) is used only by scripts under out/, so it is not on the pipeline.
- The skin-bake harm needs a view still labelled canonical_portrait, for example a profile with fewer than 160 landmarks. That is common: .e2e_vela/02_face/cameras.json has 4 of them.
- In known-camera mode the re-solved views get "profile_calibrated" while carrying the supplied K/R/t.
- Also list eval/tier_a.py:40 as a reader. It is harmless here.

FACE-3 — PARTLY — severity P2 (reviewer said P1)
evidence: mcp_server.py:403 `rebuild: bool = False,` and :430 `if rebuild:`.
correction: A rebuild happens only when the agent passes rebuild=True; the default does not rebuild, so "each one triggers a full rebuild" is wrong. The morph weights are not dead either. `recipe.base.targets` is read by build_base_hd.py:495 and build_vitruvian_cc0.py:714, so they take effect on the next build from `base`. The real bugs are three:
- the tool rebuilds from `fit_face` instead of from `base`;
- `bezier_pins_path`, `morph_preset_path`, `enable_auto_rerig` and `enable_sculpt_cycles` are never read;
- both tools return `ok: True`.
The fix stands.

FACE-4 — CONFIRMED — severity P2 (reviewer said P1)
evidence: refine_face.py:1305-1306 `can_lm_p = Path(__file__).resolve().parents[3] / "assets" / "landmark_map_mpfb2_hd_canonical.json"` / `lm_src = ... if can_lm_p.exists() else landmark_map`. The asset exists, and vitruvian_cc0_adapter.py:42 sets `adapter_id = "vitruvian_cc0_v1"`.
correction: This is reachable only with `face.known_cameras` set (default None; used by eval/run_synth_cli.sh), hence P2. A face_count check alone would also miss an MPFB2 base built at a different `subdiv_level`. Key the canonical map on adapter_id plus subdiv_level, or carry its path in the manifest.

FACE-5 — PARTLY — severity P2 (reviewer said P1)
evidence: refine_face.py:721-722 `if not bare_sils: return verts`. Line 1384's 1.48 applies only when there is no `jaw` region.
correction: The constants are quoted correctly. But the "clearest case", the whole ear block (730-950), runs only when bare_silhouettes is supplied, and its world-height box (730-736) is used only when the ear region has fewer than 80 vertices. On the default path the constants that matter are the eyelid split at 0.024, the tear/mentolabial bands (1455-1469), the submental box (526-538), the lip seam, and the apply_face_fit eye, teeth and lash constants. Re-rate to P2 and state which constants run by default.

FACE-6 — PARTLY — severity P3 (reviewer said P2)
evidence: build_base_hd.py:272 `eye_l = np.array(eye_sockets["left"]["center"])`. build_vitruvian_cc0.py:510 does the same. Only those two adapters are registered.
correction: No reachable manifest has empty eye_sockets. The base stage would already fail (it also needs them at landmark_map.py:270), so the crash is latent. Line 1482 runs in known-camera mode as well, not only monocular. Lines 1428-1431 loop over `.values()` and are safe with `{}`. The defensive fix is fine but low priority.

FACE-7 — NEEDS-RUN — severity P2 (reviewer said P2)
evidence: refine_face.py:1502 `eff_hood = float(np.clip((0.24 - ear) * 0.60, -0.14, 0.05))`. features.py:56-58 gives lid landmarks weight 7.2. The default `eyelid_hood_amount=0.0` means the auto path runs.
correction: Every code fact checks out. Whether this double-counts depends on how far the lids actually moved under the eyelid stiffness floors (0.42/0.24), the 94 % mirror blend and the Taubin pass. To settle it, measure the fitted mesh's eye aspect ratio from `lm3` projected through the solved front camera before the hood bake, and compare it with the photo's ratio and with 0.24 on Vela.

FACE-8 — PARTLY — severity P2 (reviewer said P2)
evidence: refine_face.py:673 `+ params.w_symmetry * loss_sym * 1.1e5`. refine_face.py:1001 `if params.enable_nricp and params.coarse_target_mesh and ...`.
correction: `w_symmetry` already acts through the loss, so "the control has no effect" is overstated. Only the post-blend ignores it. The 100 % symmetric N-RICP runs only when coarse_target_mesh is supplied (default None). The fix is near-identical at the default but not bit-identical (1-0.94 ≠ 0.06 in floating point), so verify with a tolerance.

FACE-9 — CONFIRMED — severity P2 (reviewer said P1)
evidence: diff_raster.py:104 `for fi in valid_f:`. Line 96 uses `np.abs(area) > 1e-6`, so there is no backface culling. refine_face.py:571-572 `if step % 15 == 0: pv["cached_rast"] = None`.
correction: The second bullet is off-default. Ingest makes Marigold normals for head views and w_normal=1.2, so need_norm is normally true. The triangle count is not established: the whole base mesh is 107,024 tris (.e2e_vela base_manifest), and the head share with hw>0.01 needs a count. The time saving is unmeasured, so this is P2 and not P1.

FACE-10 — CONFIRMED — severity P2 (reviewer said P2)
evidence: eval/run_hygiene.py:594-597 `bak = dst.with_name(dst.name + ".bak")` / `if dst.exists() and not bak.exists(): shutil.copy2(dst, bak)` / `shutil.copy2(src, dst)`. pipeline.py:145 runs it only when 04_hair/character_final.blend exists.
correction: none. Note that the cameras are not re-solved after cleaning either.

FACE-11 — PARTLY — severity P3 (reviewer said P2)
evidence: hair_fit.py:168 `t_v_aligned, _ = align_target_head_by_landmarks(p3d_path, t_v, t_f, verts, faces, lm_map, out_path)`. Nothing in the pipeline imports hair_3dgstrands; only a test does.
correction: This only happens when coarse_target_mesh is supplied (default None). The duplicate alignment per build is real, but it goes through the same `align_target_head_by_landmarks` (one Blender launch in 02_face and one in 04_hair), not through `align_prior_to_base`. `align_prior_to_base` and its 4-yaw launches are entirely off the pipeline. The cite "hair_fit.py:162" is right. The wrap_mpfb2_head symmetry-formula bug is confirmed (line 559; default sw=0).

FACE-12 — PARTLY — severity P3 (reviewer said P3)
evidence: Grep finds no pipeline import of `moppet.stages.hair_3dgstrands`; only tests/unit/test_hair_3dgstrands.py:5 imports it. The tests import submodules directly (test_phase3:45-46, test_mv_align:8).
correction: wrap_mpfb2 is off the pipeline too, so `priors` is wholly unused by the pipeline. The claim that `__init__` loads torch and cv2 "on the hair path" is false. Emptying `__init__` needs no test edits.

FACE-13 — PARTLY — severity P3 (reviewer said P3)
evidence: pipeline.py:141-143 is the fallback to `face_fitted.glb`. body_cam.py:92 is the last-resort fallback. Workbench/src, web, skills and docs have no reference to it.
correction: The consumers are as stated. The fix cannot key on the build's `to_stage`, because run_fit_face never receives it. Use an explicit recipe flag, or skip the export when the next stage will run. Remember that the `fit_face` stage can be run alone (MCP or CLI), and then the GLB is the only viewable output.

FACE-14 — CONFIRMED — severity P3 (reviewer said P3)
evidence: mpfb2_population.py:131-134 `try: TS.load_target(...)` / `except Exception: pass`. :249 `meta_list.append({... "targets": tw})`.
correction: This is a CLI-only tool, off the pipeline. Weights for targets missing from `rel_map` are also recorded without being applied. The mask loop is cheap compared with deserialising a human per head, so the speed gain is minor.

Additional
(a) Every statement that touches `submental` is at refine_face.py:1384-1386. 1384 sets z_chin to the lowest `jaw` vertex (or 1.48 m). 1385 keeps every vertex with z ≥ z_chin−0.045 and hw > 0.25. 1386 caps those at 0.18. No later statement bounds it from above or restricts it by y or x. What follows is 10 diffusion passes, then floors for eyelids (0.42/0.24), lips (0.20) and ears (0.86) only. The block runs when `params.enable_diff_refine and view_targets and not known_cams` (1365) and `has_bare_sil` (1376). has_bare_sil needs `bare_silhouettes` (default None) or a hand-placed bare_head_silhouette.png. So this is not the default path.

(b) Labels after the final re-solve (1529-1608):
- PnP (front or 3/4 with a full landmark set): "profile_calibrated" (1563).
- Profile with ≥160 landmarks: "profile_calibrated" (1605).
- Profile with fewer landmarks, back views, and front without a matching landmark count: unchanged, so "canonical_portrait" from 1146.
- Known camera: K/R/t are replaced (1608) but the label is unchanged. It stays "profile_calibrated" or "canonical_portrait", or is absent for entries created by setdefault at 1237.
Readers of `method`:
- bake_skin_pbr.py:694 sets has_calibrated_head; it is now always False on monocular runs.
- bake_skin_pbr.py:704 drops canonical_portrait cameras only when has_calibrated_head is True.
- bake_skin_pbr.py:711 adds +5 priority for pnp/known/profile_calibrated.
- render_eval_views.py:130 prefers pnp_landmarks; with none present, the last camera of each kind wins.
- body_cam.py:109 skips the four solved labels and re-solves the rest into cameras_all.json.
- hair_sil_fit.py:61 uses the camera as-is for the same four labels, otherwise skips or silhouette-solves.
- full_sil_fit.py:260 and :347 skip polishing for pnp (off the pipeline).
- eval/tier_a.py:40 computes landmark error unless the label is silhouette_orbit.
- phenotype_fit.py:48 uses only silhouette_orbit views.

(c) The CPU rasteriser runs only when `cached_rast=None`. refine_face.py:572 resets it at every step where step % 15 == 0, per view, when that view has need_norm (normal map and w_normal > 0) or need_sil (contour and w_silhouette > 0). At refine_steps=120 that is steps 0, 15, …, 105: 8 calls per view, times the number of neutral front, 3/4 and profile view_targets. Each call loops over every face of `faces_t` = sub_faces_np (refine_face.py:420-424): faces of the face_fitted/base npz with all three vertices at head_weight > 0.01. The npz is the whole triangulated body: 107,024 tris and 53,514 verts at subdiv 1 (.e2e_vela/01_base/base_manifest.json). The head subset is a fraction of that, plausibly 20-35k, but this needs a count.

(d) Yes. `coarse_target_mesh: str | None = None` (schema.py:163). Stage 2A (refine_face.py:1001) and the Pixal3D alignment (fit_face 1003, and hair_fit.py:162-168 through pipeline.py:132) run only when a GLB is supplied: CLI `init --coarse-target` (cli.py:63), the MCP argument (mcp_server.py:342-343), or a recipe edit (for example .e2e_vela/recipe.json:32). A default build skips both.

Further defects:
1. src/moppet/mcp_server.py:470 — docstring `"""Configure or execute the 5-cycle iterative render-to-reference pointmap sculpting pass."""`. Problem: it only writes 02_face/sculpt_cycles_config.json and sets `enable_sculpt_cycles`, which nothing reads, and `run_sculpt_cycles` has no caller outside tests, yet it returns `"ok": True`. Fix: return `ok: False, reason: "not implemented"`, or wire `fit3d.sculpt_cycles.run_sculpt_cycles` into fit_face behind that flag.

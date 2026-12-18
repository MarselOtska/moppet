# Verdicts: RIG

> **Validator verdicts (2026-12-09)** on `../findings/RIG.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

RIG-1 — PARTLY — severity P2 (reviewer said P2)
evidence: src/moppet/mcp_server.py:244 `from moppet.rig.wrinkles import compute_wrinkle_region_weights`, and rig/wrinkles.py:18 `from moppet.anim.rust_ops import blend_wrinkle_maps`
correction: The list of importers is right: no src module imports fit3d.sculpt_cycles or body_regressor, and the jaw branch is identical to the else branch. One claim is wrong: retarget is not loaded only by `lipsync`. `moppet_set_expression` also loads it, through wrinkles → anim/__init__. joint_from_vert is loaded whenever the MCP server starts (mcp_server.py:24,36) and by CLI `render-passes`/`export-lod`. pipeline.py also imports core.paths, schema and, lazily, fit3d.body_cam; none of them reach rig. docs/cc5_port_plan.md lists these modules as "Completed & Verified", so either fix must also update that doc.

RIG-2 — CONFIRMED — severity P2 (reviewer said P1)
evidence: mcp_server.py:669-670 `spec_path = wardrobe_dir / "wardrobe_spec.json"` / `spec_path.write_text(json.dumps(spec_payload...`. The only other match for 06_wardrobe is the snapshot list (mcp_server.py:54).
correction: Lower to P2. This is an MCP-only tool; it is not on the build or deliver path. The fix step "add the new files to the snapshot list" would break. `_capture_tracked_files` does `p.read_text(encoding="utf-8")` (mcp_server.py:81), so adding a binary .npz raises UnicodeDecodeError. Either snapshot only the JSON (with hashes) or add binary-safe snapshots. The fix should also save `uvs`, `metallic` and `physics_preset`.

RIG-3 — PARTLY — severity P2 (reviewer said P1)
evidence: wardrobe/rust_ops.py:637-639 `sd = np.sum((bv64[hit] - gv64[gj]) * gn64[gj], axis=1)` … `occluded[hit] = (sd <= -float(margin_m)) & (align > 0.15)`. wardrobe_lod.rs:989-991 is the same test.
correction: The mechanism is right, but "every s < 4.5 cm at every opening" holds only on cylindrical sections. With the hem normal tilted by α toward the uncovered side, sd = −o·cosα + s·sinα, so the culled band is about min(√(0.045²−o²), o·cotα). That gives about 4.4 cm on a straight forearm or shin, but only millimetres to about 1 cm at a collar on the sloping trapezius. The two sentences of the fix contradict each other. Removing boundary vertices from the occluder set still culls, because the nearest interior vertex gives the same sd. Only the "nearest vertex lies in the boundary band → keep" rule, or the ray cast, works.

RIG-4 — CONFIRMED — severity P2 (reviewer said P1)
evidence: cli.py:158 `transcript: str = typer.Option("Hello from Vela Marr reporting live.", "--transcript", "-t"),`; lipsync.py:608 `if eff_transcript and eff_transcript.strip():` comes before the `elif samples` audio-only branch.
correction: Lower to P2. Nothing in src, web, blender, eval or Workbench reads the lipsync JSON. The verify step is wrong as written: the CLI's stdout does not include `backend`. Read `"backend"` from out.json instead (it is written by to_json_dict, lipsync.py:204).

RIG-5 — CONFIRMED — severity P3 (reviewer said P2)
evidence: rig/wrinkles.py:169 `) -> tuple[float, float, float]:` against mcp_server.py:247 `if isinstance(res, dict):`
correction: The consequence is overstated. No wrinkle maps are shipped: `synthesize_procedural_wrinkle_maps` is used only by tests. Nothing reads expression_state.json, and the Workbench shader's `cfg.wrinkle_weights` (moppet-materials.js:72) is fed by nothing. Note that the right output is an ordered 3-vector (R, G, B), because that is what the viewer takes. The fix and the verify numbers are correct: browDownLeft=1 gives 0.9 / 0 / 0.

RIG-6 — PARTLY — severity P3 (reviewer said P2)
evidence: collision_shapes.py:223-226 `band = (t >= 0.02) & (t <= 0.98) & (radial <= max_r * 1.15)` … `np.percentile(radial[band], radius_percentile)) * shrink_factor`
correction: The rest pose is not "A-pose". It is arms-down at 20° (schema.py:135, `arm_deg` default 20.0), and that makes the problem worse: the hanging upper arms (x ≈ 0.11–0.17·h) fall inside the 0.307 m chest band. How far the capsules stick out is not shown by reading (NEEDS-RUN, using the reviewer's inside-capsule count). The fix's second part is flawed: `_load_project_mesh` prefers face_fitted.npz, so bone heads saved in the pre-fit base_hd_head.npz would not match. Take the joints from the fitted rig instead.

RIG-7 — NEEDS-RUN — severity P3 (reviewer said P2)
evidence: eval/run_hygiene.py:160-161 "eliminate inverted triangles, new self-intersections, and upper/lower penetrations at all evaluated weights". The scale floor has a special case for mouthClose (line 389). The eval stage runs hygiene `--in-place` by default (pipeline.py:145-147).
correction: On built characters the hygiene pass already makes mouthClose on its own, with jawOpen at 0, free of lip intersections. The ARKit convention assumed by the reviewer is not shown for the default mpfb2 morph. Settle it by applying the PP plateau mix (mouthClose 0.63 + press 0.57 + roll 0.31) to face_fitted.npz morph_deltas and running blendshape_checks `region_penetration` on "lips".

RIG-8 — CONFIRMED (structure; timings NEEDS-RUN) — severity P3 (reviewer said P2)
evidence: conform.py:221-223 `for i in range(n_g):` … `_closest_point_on_triangles_batch(gv[i], ...)`; mcp_server.py:636 passes `body_verts` as both rest and deformed.
correction: Lower to P3, because the only caller throws its output away (RIG-2). The seconds-per-garment figures are estimates and need timing.

RIG-9 — CONFIRMED — severity P3 (reviewer said P2)
evidence: wardrobe/rust_ops.py:543 `inv_d = 1.0 / (dists + 1e-6)`; transfer_weights.py:65 `for i in range(n_g):` with dicts; no src caller.
correction: The armpit and crotch smearing is plausible but not measured. One claim in the reviewer's "found sound" list is wrong: `transfer_skin_weights` does not raise on a bad row sum; only the wrapper does (transfer_weights.py:114). J must be the body rig's bone count, not a fixed 53.

RIG-10 — CONFIRMED — severity P3 (reviewer said P3)
evidence: starter_wardrobe.py:260 `mask = (z >= 0.08) & (z <= 0.82) & (ax <= 0.205)`; cull_body.py:46 `is_hand = (x_abs >= float(hand_x_abs_frac)) & ...`
correction: Add that the definitions also use different normalisations: height-relative x in starter_wardrobe, half-width-relative x in cull_body.

RIG-11 — CONFIRMED — severity P3 (reviewer said P3)
evidence: retarget.py:159-161 `"spine": "spine_01",` … `"lowerback": "spine_01",`; retarget.py:608 `rot_euler[target_bone] = eul`
correction: none.

RIG-12 — CONFIRMED — severity P3 (reviewer said P3)
evidence: lipsync.py:623-624 `n_frames = max(2, int(math.ceil(final_dur * fps_val)) + 1)` / `times_s = np.linspace(0.0, final_dur, n_frames, ...)`
correction: none. The arithmetic checks out: 61/30 − 2.01 = 23.3 ms.

Additional

(a) The headline is confirmed. `pipeline.py` and every module it reaches (stages.*, eval.score, fit3d.body_cam, and fit3d mv_fit/sweep_fit/skin_mask through refine_face) import nothing from rig, anim or wardrobe. No blender/ or eval/ script imports them either. Every import outside those packages and tests:
- cli.py:163 `anim.lipsync` → CLI `lipsync`.
- eval/render_passes.py:26 `rig.rust_ops` (loads rig/__init__ and joint_from_vert) → CLI `render-passes` (cli.py:197) and MCP `moppet_render_pass`; the MCP server also imports it at startup.
- export/lod_baker.py:24 `rig.collision_shapes` and :33 `wardrobe.rust_ops` → CLI `export-lod` (cli.py:232) and MCP `moppet_export_lod` (which also calls fit_collision_capsules_from_mesh, mcp_server.py:769).
- mcp_server.py:36-42 imports collision_shapes, conform, cull_body and starter_wardrobe → MCP `moppet_fit_wardrobe`.
- mcp_server.py:244 `rig.wrinkles` (pulls in all of anim, retarget included) → MCP `moppet_set_expression`.
- mix/mixer.py:24 `anim.rust_ops`, fit3d/bezier_pin_fit.py:19, fit3d/body_regressor.py:20,26, fit3d/sculpt_cycles.py:25-28 and priors/body_wrap.py:23 → no production entry point. Only tests reach them; priors is otherwise imported only by stages/hair_3dgstrands.py, which nothing imports.

(b) The plan marks these as delivered:
- Phase 2 #4a: `joint_from_vert` auto-re-rigging and the parametric body solver (`body_regressor.py`).
- Phase 3 #6c: `wrinkles` maps, displacement and blood-flow.
- Phase 3 #9: `calibrate_expressions`, plus Eye-Look-to-Brow sync and combos in `retarget.py` (item #27); Subsystem 9 also promises BVH retargeting.
- Phase 3 #13: `eye_attach_align`.
- Phase 3 #14: `fit3d/sculpt_cycles.py`, said to re-run eye_attach_align and joint_from_vert automatically.
- Phase 4 #8: soft-cloth pin weights (`generate_softcloth_pin_weights`), weight transfer (`transfer_weights`) and the 11-region cull (`classify_body_hide_groups`).

The owner should be told that deleting these contradicts the plan's stated status, and that "wire in" would be new pipeline work. The modules exist only as tested library code.

(c) The NumPy path (rust_ops.py:632-639, exact cKDTree nearest) and the Rust path (wardrobe_lod.rs:986-991, exact grid nearest) apply the same test. Take a body vertex s below a hem whose garment vertex sits o out (about 5.5–7 mm):
- b − g = −o·r̂ − s·ẑ.
- With a radial hem normal, sd = −o ≤ −0.0005 and align ≈ 1, so the vertex is occluded for every s ≤ √(0.045² − o²) ≈ 4.4 cm.
- If the hem normal tilts by α toward the uncovered side, sd = −o·cosα + s·sinα, so only s < o·cotα is culled.
- So yes for straight limb sections, but only millimetres to about 1 cm at sloped collars. Rust and NumPy behave the same.

(d) The CLI default is `"Hello from Vela Marr reporting live."` (cli.py:158). The branch order is: `audio_samples`, then `audio_path` if it `is_file()`, then (optional) ASR, then `if eff_transcript...` (text), then `elif samples` (audio-only), then silence.
- With only `--audio x.wav`: the default sentence is spread over the WAV's length and its strengths are scaled by the audio envelope; `backend="g2p_plus_audio_envelope"`. The audio-only branch is never reached.
- With a missing path: the sentence is timed at the natural speaking rate, `backend="deterministic_g2p"`, and there is no warning.

(e) It writes only `06_wardrobe/wardrobe_spec.json`: mesh_source, the cull flag, cull counts and savings_pct, capsule_count, and per garment the name, layer, vertex and face counts, material_color, roughness and max_penetration_m. It also writes recipe_history snapshots. No garment vertices, faces, UVs, normals, binding or culled-body arrays are saved, and nothing in moppet or Workbench reads 06_wardrobe.

Further defects the reviewer missed:
1. cull_body.py:165 `AUTO_HIDE_IGNORE_GROUPS: tuple[str, ...] = ("head", "neck", "hand_l", "hand_r")` is commented "never auto-culled to prevent collar/cuff holes", but nothing uses it. `build_protected_body_mask` protects only z ≥ 0.84, while the hide-group neck starts at 0.82. Fix: OR the ignore-group masks from `classify_body_hide_groups` into `protected_vert_mask` in `moppet_fit_wardrobe`.
2. schema.py:198 `enable_sculpt_cycles: bool = True` and `bezier_pins_path` are read by nothing. MCP `moppet_sculpt_cycles` ("Configure or execute") and `moppet_refine_bezier_pins` only write config files that no stage uses. Fix: wire them into `run_fit_face`, or change the docstrings and the default to say they are not implemented.
3. mcp_server.py:177-179 `_load_project_mesh` falls back silently to `_make_procedural_preview_humanoid()`. So `moppet_export_lod` writes `07_export/<role>/<name>_<role>.npz` and a sidecar for a synthetic proxy and still returns `"ok": True`. Fix: raise, or return ok=False, when `mesh_source == "synthetic_preview_humanoid"`, unless a preview flag is passed.

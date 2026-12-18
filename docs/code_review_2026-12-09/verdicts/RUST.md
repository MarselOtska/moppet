# Verdicts: RUST

> **Validator verdicts (2026-12-09)** on `../findings/RUST.md`. An independent validator read the code again for each finding and tried to refute it. Where the main report `../../CODE_REVIEW_2026-12-09.md` differs from this file, the report overrides it. Line numbers are as of 2026-12-09 and drift.

RUST-1 — PARTLY — severity P3 (reviewer said P2)
evidence: src/moppet/stages/bake_skin_pbr.py:461 `max_inpaint_dim = 2048 if has_rust_skin_hair_ops() else 1024`; :482 `feather_px=max(1.5, work_s / 256.0)`; :489 `fade_s = np.exp(-dist_s / max(work_s * 0.065, 4.0))`
correction: The feather and the distance fade both scale with work_s, so in UV units they do not change with the backend. The claim that they do is wrong. What does change is the fill resolution (one more pyramid level, with fixed Jacobi counts), the grain frequency in UV (2x) and the upsampling blur. has_rust_skin_hair_ops is not the only has_* probe: mcp doctor calls has_wardrobe_lod_rust_ops, but only to report it. The reviewer missed that inpaint_backend="numpy" with the DLL loaded runs NumPy at 2048. Gate on a constant, and give inpaint_max_dim a field in SkinParams. The fix is otherwise fine. The size of the difference needs a run.

RUST-2 — PARTLY (the mechanism is confirmed; the size needs a run) — severity P3, P2 if the run shows a visible band (reviewer said P2)
evidence: skin_hair.rs:972 `if lvl.known[i] != 0 || lvl.valid[i] == 0 {` with :664 (rgb stays 0 when no child is known); rust_ops.py:562/575 mirror it
correction: At the coarsest level, invalid pixels get fill_rgb (the mean), not black. Black is locked in only from the second-coarsest level down. Jacobi never samples invalid neighbours (:791 `if valid[nidx] != 0`). The black enters only through the bilinear initial guess, and Jacobi spreads it rather than removes it. "Every seam region gets a dark band" is not shown: far from covered pixels, fade_s replaces the fill with skin_med. The fix (taps weighted by the coarse valid mask, then renormalised) is sound and must be mirrored in NumPy. Settle it with the reviewer's 0.6-constant test and a band-luminance measurement on a real bake.

RUST-3 — PARTLY — severity P3 (reviewer said P2)
evidence: core/rust_accel.py:62 `_CACHED_LOADED = True` (set before the loop), :81 `except OSError:`, :99 `"abi_version": EXPECTED_ABI_VERSION if lib is not None`
correction: A missing abi symbol raises AttributeError only on the first load_rust_lib() call. Later calls quietly return None; it is not raised "out of every wrapper". rust_lib_path() has no caller anywhere, so its stale-path return does no harm. "A literal nobody bumps" cannot be checked. The other claims hold: release is tried before debug, a debug build is accepted silently, getattr binds each symbol separately, and panic="abort" kills the process. Real damage needs a stale build, so P3. build.rs must emit rerun-if-changed for src/*.rs. Note that any edit to a .rs file would then silently drop to NumPy, which is acceptable only once RUST-1 is fixed.

RUST-4 — CONFIRMED (counts), with corrections — severity P3 (reviewer said P2)
evidence: mcp_server.py:478-481 `cfg_path.write_text(...)` / `update={"enable_sculpt_cycles": True}`. Nothing reads either; grep finds them only in mcp_server.py and schema.py:198.
correction: 8 kernels are reached only from tests and 4 only from MCP; both counts are right. project_points_pinhole is not used by a pipeline stage. It runs only through CLI `render-passes` and MCP `moppet_render_pass`. mcp_server.moppet_sculpt_cycles does not drive stages/sculpt_cycles.py; it only writes a config. rig/wrinkles.compute_wrinkle_region_weights is reachable from MCP (`moppet_set_expression`, line 695), but it does not call the Rust kernel. Dead code is P3.

RUST-5 — CONFIRMED — severity P3 (reviewer said P3)
evidence: stages/hair_fit.py:273-279 npz_kwargs = verts/faces/uvs/cap_verts/cap_faces (plus cap_uvs, vertex_ao); hair_gabor_conformed.py:810-821 builds HairCardMesh without normals/tangents
correction: 3 of the 6 output buffers are wasted (normals, tangents, attrs), carrying 4 fields; the report says "4 of 6 buffers". The repeated strand IDs do no harm, because nothing reads them; the modular-element path also replaces strand_id with rng values (hair_archetypes.py:1013). With archetype="auto", hair_fit picks either path, so both are production paths. Fix option (a) would also need Blender import work. Option (b) or batching is the cheaper fix.

RUST-6 — CONFIRMED — severity P3 (reviewer said P3)
evidence: wardrobe_lod.rs:508 `let local_thresh = (min_clear * 8.0).max(0.08);` with :151 span=1 (a 3x3x3 block of cells), :594-625 a serial smoothing loop
correction: Each garment builds three cKDTrees on coll_verts, not two: two in the post-pass loop (conform.py:356) and one in measure_surface_penetration (:260). The fix bullet "pass smooth_iters=0 passes in one call" is garbled; it should say "expose a pass count so the grid is built once". The speed-up figures are estimates only. MCP-only.

RUST-7 — CONFIRMED — severity P3 (reviewer said P3)
evidence: bake_skin_pbr.py:939-940 `albedo_rgb = uv_dilate(albedo_rgb, vm_f, ...)` / `skin_rough = uv_dilate(skin_rough, vm_f, ...)`; skin_hair.rs:505-506 `cur_buf = src.to_vec()` / `next_buf = vec![0.0_f32; n_vals]`
correction: vm_f is converted once and then reused by both calls. Stacking into (H,W,4) is bit-identical, because the weights depend only on the mask and the early break is global. The default of 8 iterations comes from a getattr fallback; SkinParams has no such field. The jacobi relaxation plus upsampling open about 97 thread scopes per inpaint, roughly the reviewer's "about 100".

RUST-8 — CONFIRMED — severity P3 (reviewer said P3)
evidence: sculpt_anim.rs:675-677 `let inv_rad_ref = &inv_rad; let rad_sq_ref = &rad_sq; let _ = (inv_rad_ref, rad_sq_ref);`; wardrobe_lod.rs:296-330 is an inline copy of eval_chunk
correction: The RNM difference (sculpt_anim normalises its inputs and skips work when alpha ≤ 1e-6) is real. However, the only user of rnm_blend_step_f32 is cb_blend_wrinkle_maps_f32, which is reached only from tests (see RUST-4). So "pore-normal and wrinkle blending behave differently" has no production effect today. If the two are unified, keep cb_rnm_blend_f32's behaviour so that bake normals do not move.

RUST-9 — PARTLY — severity P3 (reviewer said P3)
evidence: wardrobe/conform.py:323 `warped_normals = compute_vertex_normals(warped, slot.faces)` runs before :325 layer_collision_pushout; mesh_io.py:181 `v0 = verts[faces[:, 0]]`
correction: A flat face array cannot reach the kernel today: the only caller raises IndexError first. With a flat (3F,) array, Rust reads 9F values, of which 6F lie past the end of the buffer (wardrobe_lod.rs:460), not "9F past". The NumPy fallback also fails loudly (`gf[:, [0, 1]]`). The silent skin fallback is confirmed. With a NaN src_mean the NumPy path returns near-black output through nan_to_num, not random garbage. With a NaN detail_preserve it just skips the grain. The AttributeError is raised only on the first call (see RUST-3). The shape-check fix is fine.

Additional
(a) Take a fine hole pixel at x=2c+1 whose neighbour 2c+2 is outside the island. Coarse pixel c is valid; coarse pixel c+1 is invalid, and at levels ≥1 below the coarsest it is locked to 0. Rust (skin_hair.rs:709-729) and NumPy (rust_ops.py:441-460) both map it to fx≈c+0.5, so the starting value is about 50% black. Pixels at x=2c get 0-25%, depending on the align-corners drift. On its first iteration, Jacobi replaces the pixel with the mean of its valid neighbours only. So the black is not sampled again, but the error already in neighbouring hole pixels is spread, not removed. Only known pixels pull it back toward the correct value. 6 iterations (12 at ≤256 px) diffuse about 2-3 px, and each coarser band is upsampled and so doubles in width. The later uv_dilate does not overwrite these pixels: both uv_inpaint.py:392 and bake_skin_pbr.py:514 fill only pixels with vm≤0.5, and hole pixels are valid. The dilation actually copies the darkened border into the gutter. Only fade_s (bake_skin_pbr.py:489) hides the error, and only far from covered skin.
(b) Confirmed. With a flat array, n_g_faces=3F, and wardrobe_lod.rs:460 makes a 9F-element slice over a 3F buffer. The validation loop at :491 already reads past the end; the result is a likely ERR_INVALID_INDEX, wrong adjacency, or a fault. Callers: conform.py:325 and :342 pass slot.faces; GarmentSlot documents it as (F,3), and starter_wardrobe.py:214 builds it with `.reshape(-1, 3)`. compute_vertex_normals indexes faces[:,0] before every call. The tests (test_phase4…:698, :746) pass (F,3) arrays. So no current caller passes flat faces.
(c) Production chains to the 18 kernels:
- cb_oklab_harmonize: pipeline skin → run_bake_skin_pbr → harmonize_head_to_body_oklab (skingen.py:414).
- cb_uv_dilate: pipeline skin → run_bake_skin_pbr (:939), and inpaint_uv_regions.
- cb_uv_inpaint_multiscale: run_bake_skin_pbr → project_multiview_skin_uv → inpaint_uv_regions.
- cb_rnm_blend: run_bake_skin_pbr (:101) and skingen/pbr_synth.
- cb_hair_card_strip_mesh: pipeline hair → run_hair_stage → generate_hair_archetype, or build_gabor_conformed_hair_cards → _append_curved_card.
- cb_project_points_pinhole: CLI render-passes and MCP moppet_render_pass → render_multipass_cpu. No pipeline stage uses it.
- cb_bary_cage_conform, cb_layer_collision_pushout: MCP moppet_fit_wardrobe → conform_wardrobe_stack.
- cb_cull_hidden_body_faces: MCP moppet_fit_wardrobe → cull_occluded_body_faces.
- cb_decimate_mesh_qem: MCP moppet_export_lod → bake_role_lods. CLI export-lod writes only the sidecar.
- Tests only: sparse_joint_regressor, rbf_bezier_displace, mesh_edge_quality, eval_bary_attach, blend_wrinkle_maps, mixer_blend_morphs, pointmap_sculpt_step, transfer_skin_weights.

Checking the scan's list:
- eye_attach_align: the 6 are confirmed. The 7th, apply_attachment_alignment, is reached only through fit3d.run_sculpt_cycles, which is itself tests-only.
- joint_from_vert: "2" undercounts. All 7 public functions lack a production chain; four are only re-exported in rig/__init__.
- wrinkles: the 3 are confirmed. compute_wrinkle_region_weights is MCP-reachable.
- calibrate_expression_sheet, the 4 mixer functions, fast_reproject_uv_patch and run_sculpt_cycle_arrays: confirmed.
- lod_baker: the count is 6, not 3. bake_lod_chain and export_hair_groom_usda are re-exported and tested only; export_hair_groom_abc is never referenced.
(d) Confirmed: 2048 when all 5 skin symbols load, 1024 otherwise, with the default texture_size of 4096 (schema.py:202). Nothing records the backend. bake_skin_pbr has no rust_status or backend output, and rust_status is used only by cli doctor (cli.py:40).

Further defects:
1. mcp_server.py:481 `recipe.face = recipe.face.model_copy(update={"enable_sculpt_cycles": True})`. Nothing reads enable_sculpt_cycles or sculpt_cycles_config.json, so the "configure or execute" tool does nothing. Either wire it to a stage or say in the tool's description that it is inert.
2. mcp_server.py:450 `update={"bezier_pins_path": str(pins_path)}`. Nothing reads bezier_pins_path, so pins are discarded even with rebuild=True. Wire solve_bezier_pin_deformation into fit_face, or report the pins as not applied.
3. bake_skin_pbr.py:461 chooses work_s from DLL presence, not from the inpaint_backend actually used, so `inpaint_backend="numpy"` runs NumPy at 2048, and "rust" does not force Rust (uv_inpaint.py:375). Choose the size from a fixed setting, independent of the backend.

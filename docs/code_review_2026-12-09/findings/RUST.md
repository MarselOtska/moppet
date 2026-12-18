# Findings: RUST

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `RUST` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/RUST.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
`rust/moppet_core` is a std-only cdylib with 18 `extern "C"` kernels plus `moppet_core_abi_version`. The kernels are grouped in four modules:
- `skin_hair.rs`: OKLab harmonize, UV dilate, multiscale UV inpaint, RNM, hair-card strips.
- `geom_rig.rs`: sparse joint regressor, RBF displace, pinhole projection, edge quality.
- `sculpt_anim.rs`: bary attach, wrinkle blend, morph mixer, pointmap sculpt.
- `wardrobe_lod.rs`: cage conform, collision push-out, kNN weight transfer, hidden-face cull, QEM decimation.

`core/rust_accel.py` searches for the DLL in this order: `MOPPET_RUST_LIB`, then `target/release`, then `target/debug`. It checks only a hard-coded ABI number. Four `*/rust_ops.py` modules set `argtypes` lazily for each symbol. Each wrapper checks shapes, casts to contiguous f32/u32 arrays, calls Rust, and otherwise runs a NumPy fallback written to mirror it. Production stages use only the 5 skin/hair kernels (bake_skin_pbr, hair_fit) and the pinhole projection (render_passes). The wardrobe kernels are reachable only from the MCP server, and 8 kernels are reachable only from tests.

## Findings

### RUST-1. The UV-inpaint working resolution depends on whether the DLL loaded (2048 with Rust, 1024 without), so the 4K skin albedo changes with the backend
- category: quality-limit
- severity: P2
- confidence: high. Not checked: how large the visual difference is on a real run.
- location: `src/moppet/stages/bake_skin_pbr.py:460-497` (bake function that calls `inpaint_uv_regions`)
- anchor:
  ```
  max_inpaint_dim = 2048 if has_rust_skin_hair_ops() else 1024
  work_s = min(tex_h, max_inpaint_dim)
  ```
- problem: With a 4K texture, the Rust path inpaints at 2048 and the NumPy path at 1024. Both results are then upsampled with `INTER_LINEAR` (line 495). The inpaint grain noise in `cb_uv_inpaint_multiscale_f32` / `_value_noise_2d_np` is defined in working-resolution pixels (`value_noise_2d(yf * 0.45, ...)`). So the fill blur, the grain frequency (2x apart), the `feather_px=work_s/256` and the distance-fade constant all change with the DLL.
  - `has_rust_skin_hair_ops()` needs all 5 symbols. A stale DLL that lacks only the hair symbol therefore also drops the inpaint to 1024.
  - Nothing is logged when this happens.
- evidence:
  - I read bake_skin_pbr.py:442-516.
  - `has_rust_skin_hair_ops` (skin/rust_ops.py:111-122) is the only production use of a `has_*` probe (grep `has_rust_skin_hair_ops`).
- fix:
  - Use a constant, e.g. `max_inpaint_dim = int(getattr(params, "inpaint_max_dim", 2048))`, whatever the backend. The NumPy fallback at 2048 takes a few seconds, which is acceptable for a bake.
  - Log `rust_status()` and which backend was used into the stage metrics. Remove the `has_rust_skin_hair_ops` import if it becomes unused.
- impact: The same inputs give the same asset with or without the DLL. Runs without the DLL get the higher-resolution fill.
- verify:
  1. Run `bake` twice on one run directory, once with `MOPPET_DISABLE_RUST=1`. Compare the albedo PNGs: max abs diff should be ≤ 2/255 after the fix, against large diffs inside holes before it.
  2. Compare the identity-cosine and normal metrics before and after the change.
- risk: The NumPy-only path becomes slower (an estimated 5-10 s more per bake).

### RUST-2. The multiscale inpaint mixes black gutter pixels into hole pixels at UV-island borders at every pyramid level (Rust and NumPy)
- category: quality-limit
- severity: P2
- confidence: medium-high, from reading the code. Not checked: a measurement on a real bake.
- location: `rust/moppet_core/src/skin_hair.rs:633-680` (`downsample_level`), `:682-737` (`upsample_bilinear_rgb`), `:963-982`; NumPy mirror at `src/moppet/skin/rust_ops.py:439-460, 562, 570-577`
- anchor:
  ```
  let mut up = upsample_bilinear_rgb(&cur_rgb, prev_lvl.h, prev_lvl.w, lvl.h, lvl.w);
  ...
  if lvl.known[i] != 0 || lvl.valid[i] == 0 {
      up[i * 3] = lvl.rgb[i * 3];
  ```
- problem: The chain has four steps:
  1. In coarse levels, pixels outside the UV islands (`valid == 0`) have `rgb = 0`, because no child pixel is known.
  2. They are locked to that value: `lvl.rgb` is black at levels ≥ 1 and is the raw gutter at level 0.
  3. Bilinear upsampling does not use the mask, so hole pixels next to an island border get up to about 50% of that black.
  4. Only 6 Jacobi iterations (12 at ≤ 256 px) follow, which cannot diffuse the error away, and every level adds more.

  bake_skin_pbr passes `valid_mask=small_val` (line 475), so every inpainted region that touches a UV seam gets a dark band. The band is wider at coarse levels. A secondary issue: the box downsample (pixel centres at 2c+0.5) is paired with an align-corners upsample `(sh-1)/(dh-1)`, which misregisters the coarse guess by up to 0.25 coarse px.
- evidence: I read the full inpaint path in both implementations; they match each other, so the defect is in both.
- fix:
  - In `upsample_bilinear_rgb`, add a `valid: &[u8]` argument for the coarse level. Multiply each of the 4 tap weights by `valid` and renormalise. If the weight sum is 0, use the plain bilinear value.
  - Pass `&levels[lvl_idx+1].valid` at line 967.
  - Use pixel-centre mapping: `fy = ((y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).clamp(0, sh-1)`.
  - Mirror both changes in `_upsample_bilinear_rgb_np` (pass `c_v`/`l_v` of the coarser level) to keep parity.
- impact: No dark halos where hole regions meet UV seams in the baked albedo, e.g. around the back of the head and the ears.
- verify:
  - New unit test: a 256² image with a constant 0.6 known region, a valid island whose edge runs through a hole, and a black gutter. Assert that the mean of filled pixels within 4 px of the island edge is within 0.01 of 0.6; it fails today.
  - Re-run `tests/unit/test_phase1_lookdev_and_hair.py` parity tests between `force_numpy` and Rust.
- risk: The fill changes slightly everywhere, so existing golden outputs and MAE thresholds in the tests may move.

### RUST-3. The ABI check cannot detect a stale or mismatched DLL, and a debug build is accepted silently
- category: bug
- severity: P2
- confidence: high
- location: `rust/moppet_core/src/lib.rs:12-15`; `src/moppet/core/rust_accel.py:32-86`; per-symbol binding in `skin/rust_ops.py:103-108` (same pattern in the other three wrappers)
- anchor:
  ```
  pub extern "C" fn moppet_core_abi_version() -> u32 {
      1
  }
  ...
  for profile in ("release", "debug"):
  ```
- problem:
  - The version is a literal that nobody bumps, so any DLL ever built passes.
  - Wrappers bind each symbol with `getattr(lib, sym, None)`. An old DLL that lacks a new kernel quietly runs NumPy for that kernel only, and with RUST-1 that changes the output.
  - An old DLL with the same symbol name but a changed parameter list is called with the wrong arguments. That reads or writes the wrong memory.
  - Release is tried before debug, so a stale release DLL wins over a freshly built debug one.
  - A debug DLL (opt-level 0, about 10-50x slower, overflow checks on) is accepted without notice, yet `has_rust_skin_hair_ops()` treats it as fast.
  - The build uses `panic = "abort"`, and since Rust 1.81 a panic can never unwind out of an `extern "C"` function. Any panic (for example an `i32` overflow in `cx + dx` in `SpatialGrid` on inf coordinates in debug, or a failed thread spawn) kills Python, or Blender, with no traceback.
  - `rust_status()` reports the expected version, not the DLL's, and says nothing about profile or missing symbols.
  - `rust_lib_path()` returns the first existing path even when that DLL was rejected.
  - Only `OSError` is caught; a DLL that lacks `moppet_core_abi_version` raises `AttributeError` out of every wrapper.
- evidence: I read `lib.rs`, `rust_accel.py` and all four `_configure_symbols`/`_bind_symbols`. There is no `build.rs` and no `.cargo/config` (Glob `rust/moppet_core/{.cargo/*,build.rs}`).
- fix:
  1. Add `build.rs` that hashes `src/*.rs`. Export `moppet_core_build_info() -> *const c_char` returning `"<src-hash>;<profile>;<n_symbols>"`.
  2. In `rust_accel.py`, compute the same hash over `rust/moppet_core/src/*.rs`. On a mismatch, or when the profile is `debug`, log a warning and return None. Allow debug only when `MOPPET_RUST_ALLOW_DEBUG=1`.
  3. Remove `"debug"` from the default candidates.
  4. Catch `AttributeError` alongside `OSError`.
  5. Have `rust_status()` report the actual build info and any missing symbols. Make `rust_lib_path()` return `_CACHED_PATH` only.
  6. Optionally bump the integer ABI whenever an exported signature changes, enforced by a unit test that hashes the `specs` dicts.
- impact: Stale or debug DLLs are never used silently, so mismatched signatures cannot corrupt memory and the asset no longer depends on build hygiene.
- verify:
  - Unit test: touch a `.rs` file without rebuilding; `load_rust_lib()` must return None and log a warning.
  - `moppet doctor` should show the profile and hash.
- risk: Developers must rebuild after editing Rust sources, otherwise the NumPy path runs. That is intended.

### RUST-4. 8 of the 18 Rust kernels, with their wrappers and fallbacks, are reachable only from tests; 4 more only from the MCP server
- category: dead-code
- severity: P2
- confidence: high for static callers. Not checked: dynamic dispatch via `importlib` or strings.
- location:
  - `geom_rig.rs`: `cb_eval_sparse_joint_regressor_f32`, `cb_rbf_bezier_displace_f32`, `cb_mesh_edge_quality_f32`.
  - All 4 kernels in `sculpt_anim.rs`.
  - `wardrobe_lod.rs`: `cb_transfer_skin_weights_f32`.
  - The matching wrappers in `rig/rust_ops.py`, `anim/rust_ops.py` and `wardrobe/rust_ops.py:462-567`.
- anchor: `def recompute_rig_from_mesh(` / `def run_sculpt_cycles(` / `def solve_bezier_pin_deformation(` / `def evaluate_dynamic_wrinkles(` (their only callers)
- problem: The only non-test callers are modules that nothing outside tests imports:
  - `fit3d/sculpt_cycles.run_sculpt_cycles`, `fit3d/bezier_pin_fit.solve_bezier_pin_deformation`, `fit3d/body_regressor.solve_parametric_body`.
  - `rig/calibrate_expressions.calibrate_expression_sheet`, `priors/body_wrap.body_wrap_mesh`.
  - `rig/eye_attach_align.apply_attachment_alignment` (called only from fit3d/sculpt_cycles).
  - `rig/joint_from_vert.recompute_rig_from_mesh` (called only from the two fit3d modules above).
  - `rig/wrinkles.evaluate_dynamic_wrinkles` (tests only).
  - `moppet.mix` (never imported outside its own package).
  - `wardrobe/transfer_weights.transfer_garment_skin_weights` (tests only).

  The wardrobe conform, collision, cull and QEM kernels are reached only via `mcp_server.py`. Production uses `oklab_harmonize`, `uv_dilate`, `uv_inpaint_multiscale`, `rnm_blend_fast`, `build_hair_card_strips_fast` and `project_points_pinhole`. That is roughly 1,300 Rust lines and 1,200 Python lines with no production caller.
- evidence: Searches in `src`, `eval` and `blender`:
  - `run_sculpt_cycles|solve_bezier_pin_deformation|solve_parametric_body|calibrate_|apply_attachment_alignment|recompute_rig_from_mesh`
  - `body_wrap_mesh|evaluate_dynamic_wrinkles|transfer_garment_skin_weights|from moppet\.mix`
  - `import .*(sculpt_cycles|bezier_pin_fit|body_regressor|calibrate_expressions)` and `from moppet\.(fit3d|priors...)`

  Every hit was a definition, an `__init__` re-export, or a test. `mcp_server.moppet_sculpt_cycles` drives `stages/sculpt_cycles.py`, a different module.
- fix: The owner decides per kernel whether to wire it into a stage or delete it. If deleting:
  - Remove the Rust functions and their tests.
  - Remove the wrapper functions and their `_configure_symbols` entries and `has_*` symbol lists.
  - Remove the `__init__` re-exports in `rig/`, `anim/` and `wardrobe/`, and the orphan Python modules listed above along with their tests.
- impact: About 2.5K fewer lines to maintain, faster Rust builds, and fewer symbols that RUST-3 has to version.
- verify: `pytest tests/unit/`, `cargo test` and `python -m moppet.cli doctor` still pass. Grep the names again to confirm nothing references them.
- risk: Planned features (sculpt cycles, expression calibration) lose their backends. Confirm with the owner before deleting.

### RUST-5. The hair-card kernel's normals, tangents, root_tip and strand_id outputs are computed and then thrown away; strand IDs also repeat per batch
- category: waste-time
- severity: P3
- confidence: high
- location: `rust/moppet_core/src/skin_hair.rs:1413-1530`; `src/moppet/stages/hair_archetypes.py:132-160` (`_append_curved_card`) and `:604-654`; `src/moppet/stages/hair_fit.py:272-284`
- anchor:
  ```
  verts_list.append(strip["verts"])
  faces_list.append(strip["faces"] + np.int32(base_v))
  uvs_list.append(strip["uvs"])
  ```
- problem:
  - The production path, `hair_fit` → `build_gabor_conformed_hair_cards` → `_append_curved_card`, calls the kernel once per card (`ns=1`). It keeps only verts, faces and uvs.
  - The other path (`emit_batch`, line 640-648) stores normals, tangents, root_tip and strand_id in `HairCardMesh`, but nothing reads those fields: `hair_cards.npz` saves only verts, faces, uvs, cap and vertex_ao. Grep found no `strand_id`/`root_tip` use in `web` or `blender`.
  - So 4 of the 6 output buffers, and the per-strand normal accumulation, are wasted.
  - `strand_hash_id(s_idx)` uses the index within the call, so every `emit_batch` call and every single-card call starts again at ID `hash(0)`.
  - Each card also runs the pure-Python `compute_rolls_from_out_normals` loop, which rebuilds the same Bishop frame the kernel computes, plus one FFI call that spawns a thread.
- evidence: I read hair_archetypes.py:105-160, 589-654 and 992-1029; hair_gabor_conformed.py:810-821; hair_fit.py:272-284. Grep `\.tangents|\.strand_id|\.root_tip` hits only `compose_modular_hair`.
- fix: Either:
  - (a) Export the outputs: add `normals`, `tangents`, `root_tip` and `strand_id` to `npz_kwargs` and import them in `blender/apply_hair.py` as attributes for the Kajiya-Kay shader. Add a `strand_id_offset: u32` parameter to `cb_hair_card_strip_mesh_f32` and its NumPy mirror so IDs are unique across batches. Or:
  - (b) Add an `emit_attrs` flag and skip the normal and attribute work when it is not needed.

  In both cases, batch all cards with equal station counts in `hair_gabor_conformed` into one call, and vectorise `compute_rolls_from_out_normals` across strands. Better still, pass the desired out-normals straight to Rust and project them there, which removes the rolls round trip.
- impact: Fewer Python loop iterations and FFI calls per hairstyle, which saves an estimated 0.1-0.5 s. Option (a) also gives better per-strand shading variation.
- verify: Time `generate_hair_archetype` and `build_gabor_conformed_hair_cards` before and after. Verts, faces and uvs must be byte-identical when only batching changes.
- risk: Batching changes face index offsets; keep `base_v` accounting exact.

### RUST-6. Collision push-out searches up to 27 cells of 8 cm in a SipHash map for every substep, and its smoothing passes run single-threaded
- category: waste-time
- severity: P3 (MCP-only path)
- confidence: medium. The cost is estimated from the code, not timed.
- location: `rust/moppet_core/src/wardrobe_lod.rs:110-181` (`SpatialGrid`), `:507-513`, `:574-628`; caller `src/moppet/wardrobe/conform.py:325-369`
- anchor:
  ```
  let local_thresh = (min_clear * 8.0).max(0.08);
  let grid = if n_c > 0 {
      Some(SpatialGrid::build(cv, n_c, local_thresh))
  ```
- problem:
  - The cell size is at least 8 cm, so each `nearest_within` call scans a 24 cm cube. On an HD body that holds thousands of collider vertices, and it is repeated 3 substeps per vertex per pass.
  - Cell lookups go through `HashMap<(i32,i32,i32)>` with SipHash.
  - The `smooth_iters` loop (`for i in 0..n_g`) is serial, unlike the initial pass.
  - `conform_wardrobe_stack` calls the kernel 3 times per garment, rebuilding the same collider grid each time, and also builds two Python cKDTrees on the same `coll_verts`.
  - Push-out is along the nearest vertex's normal rather than the nearest triangle, which limits quality on coarse colliders.
- evidence: I read the push-out kernel and the conform loop.
- fix:
  - Build the grid with `cell = max(min_clear*2, 0.01)` and search outward shell by shell with an early exit, as `exact_knn_grid` already does, up to `local_thresh`.
  - Replace the `HashMap` with a dense `Vec<Vec<u32>>` over the bounding box, or a sorted cell-key array.
  - Parallelise the smoothing loop with the same `chunks_mut` pattern as step 1.
  - In `conform.py`, pass `smooth_iters=0` passes in one call, or expose an iteration count so the grid is built once.
- impact: An estimated 10-50x less search work per garment; this matters only for MCP wardrobe calls.
- verify: In `test_phase4_wardrobe_lod_passes_and_mcp.py`, assert zero poke-through as before, compare outputs to the old kernel (max diff < 1e-5 m), and time `conform_wardrobe_stack` on a 50k-vertex body.
- risk: Tie-breaking can differ when two collider vertices are equidistant.

### RUST-7. Dilating 4K albedo and roughness takes two full passes over one mask, holds three float32 copies, and uses float32 boolean masks
- category: waste-time
- severity: P3
- confidence: high
- location: `src/moppet/stages/bake_skin_pbr.py:936-940`; `rust/moppet_core/src/skin_hair.rs:505-511, 527-617`; `src/moppet/skin/rust_ops.py:319-353`
- anchor:
  ```
  albedo_rgb = uv_dilate(albedo_rgb, vm_f, iterations=dilate_iters)
  skin_rough = uv_dilate(skin_rough, vm_f, iterations=dilate_iters)
  ```
- problem:
  - Both calls redo the same 8 full-image iterations of mask and neighbour work at 4096² (16.7M px).
  - Each Rust call holds the input, `cur_buf = src.to_vec()`, `next_buf` and the Python `out`. For RGB at 4K that is about 800 MB at peak.
  - The mask crosses the FFI boundary as float32 (`uv_valid.astype(np.float32)`, 67 MB), only to be converted to u8 immediately.
  - Each iteration spawns fresh OS threads through `thread::scope`; `harmonic_jacobi_relax` does the same, about 100 times per inpaint.
- evidence: I read both call sites and the kernel.
- fix:
  - Stack albedo and roughness into one `(H,W,4)` array, make one `uv_dilate` call (the kernel supports C=4), then split the result.
  - In Rust, copy `src` into `out` and ping-pong between `out` and one scratch buffer, which drops one full copy.
  - Optionally add a `u8` mask variant (`cb_uv_dilate_u8mask_f32`) so callers can pass `uv_valid.view(np.uint8)`.
- impact: Saves one 8-pass 4K dilation per bake (an estimated 0.2-0.5 s), about 200 MB of peak RAM per call, and about 50 MB per mask conversion.
- verify: Albedo and roughness must be bit-identical before and after; the operation is per-channel, so stacking does not change results. Measure the bake stage time and peak RSS.
- risk: Low.

### RUST-8. RNM blending is implemented 4 times; helpers and closure bodies are copy-pasted; one dead statement remains
- category: duplication
- severity: P3
- confidence: high
- location:
  - RNM in Rust: `skin_hair.rs:1117-1195` (`cb_rnm_blend_f32`) and `sculpt_anim.rs:70-99` (`rnm_blend_step_f32`).
  - RNM in NumPy: `skin/rust_ops.py:647-657` and `anim/rust_ops.py:233-248`.
  - Helpers copied in each module: `worker_count`/`num_workers` and the vec3 helpers.
  - `wardrobe_lod.rs:250-333`: the parallel branch of `cb_bary_cage_conform_f32` re-implements the `eval_chunk` closure body inline instead of calling it.
  - `sculpt_anim.rs:675-677`: dead statements.
- anchor:
  ```
  let inv_rad_ref = &inv_rad;
  let rad_sq_ref = &rad_sq;
  let _ = (inv_rad_ref, rad_sq_ref);
  ```
- problem:
  - The two Rust RNMs differ: the sculpt_anim version normalises base and detail and skips work when alpha ≤ 1e-6, while `cb_rnm_blend_f32` does not. Pore-normal and wrinkle blending therefore behave differently for non-unit inputs.
  - The duplicated cage-conform body will drift when one copy is edited.
- evidence: I read all four RNM implementations and the cage-conform function.
- fix:
  - Create `src/common.rs` with `worker_count` and the vec helpers, and one `#[inline] fn rnm(base, detail, w) -> [f32;3]` used by both kernels.
  - In `cb_bary_cage_conform_f32`, call `scope.spawn(move || eval_chunk(g_start, out_chunk))`, as `geom_rig` does.
  - Delete lines 675-677.
  - On the Python side, have `anim/_rnm_step_np` call the shared function.
- impact: Less code, and one RNM behaviour everywhere.
- verify: `cargo test` passes. Existing RNM tests pass; add a test with non-unit base normals comparing the two call sites.
- risk: If the normalisation choice is unified, outputs change slightly for non-unit inputs. Compare the `normal-map cosine` metric.

### RUST-9. Boundary gaps: the collision wrapper never checks the face array shape, skin wrappers quietly retry in NumPy on Rust errors, and the loader catches only OSError
- category: bug
- severity: P3
- confidence: high for the code paths. Not checked: whether any caller passes flat faces today (`conform.py` passes `slot.faces`, assumed `(F,3)`).
- location: `src/moppet/wardrobe/rust_ops.py:362-363`; `src/moppet/skin/rust_ops.py:260-261, 352-353, 530-531, 644-645, 784`; `src/moppet/core/rust_accel.py:81`
- anchor:
  ```
  gf = np.ascontiguousarray(g_faces, dtype=np.uint32) if g_faces is not None and len(g_faces) > 0 else None
  n_gf = int(gf.shape[0]) if gf is not None else 0
  ```
- problem:
  - `layer_collision_pushout` is the only wrapper that never checks `gf.ndim == 2 and gf.shape[1] == 3`. A flat `(3F,)` face array gives `n_gf = 3F`, and Rust then reads `9F` u32 values past the buffer: an out-of-bounds read, with either garbage adjacency or a crash. Every other wrapper validates every length it passes to Rust.
  - The skin wrappers treat any nonzero status as "use NumPy" (`if rc == 0: return out`), with no log. A rejected argument, such as a non-finite `strength` or `src_mean_lab`, which Rust refuses with -2, is then processed by NumPy, which accepts NaN statistics and returns garbage colours without error. The geom, anim and wardrobe wrappers raise instead.
- evidence: I read the shape checks in all 18 wrappers.
- fix:
  - Add `if gf is not None and (gf.ndim != 2 or gf.shape[1] != 3): raise ValueError(...)` in `layer_collision_pushout`.
  - In the skin wrappers, replace the silent fallback with `raise RuntimeError(f"... status {rc}")`, matching the other modules. Also add finite checks in `oklab_harmonize` before branching, so both paths reject NaN `src_mean_lab`/`src_std_lab`.
  - Catch `AttributeError` in `load_rust_lib` (see RUST-3).
- impact: No undefined memory reads, and bad inputs fail loudly in both backends.
- verify: Unit tests: a flat `g_faces` raises `ValueError`, and `oklab_harmonize(..., src_mean_lab=[nan,0,0])` raises with and without `MOPPET_DISABLE_RUST`.
- risk: Callers that relied on the silent fallback now see exceptions; none found in production.

## Checked and found sound
- All 18 exported signatures match the Python `argtypes`/`restype` exactly (`usize`↔`c_size_t`, `u32`/`i32`/`f32`, and `u16`/`u8`/`u32`/`i32`/`f32` pointers). Every wrapper, and the ABI function, sets both, and output buffers are freshly allocated, contiguous and of the right dtype.
- The Rust kernels check every required pointer for null and return an error code for zero dimensions. Every length computation uses `checked_mul`. Indices (faces, `tri_idx`, CSR `row_ptr`/`col_idx`) are validated before the parallel loops, so I found no reachable panic in a release build on wrapper-validated inputs. Optional arrays are passed as typed NULL (`_F32_P()` / `None`).
- Each NumPy fallback mirrors its Rust kernel: the same thresholds, kernel shapes, f64 accumulation, kNN tie-breaking (distance, then index) and top-4 sort (weight descending, then joint ascending). The QEM priority order also matches: Rust `BinaryHeap` with reversed `Ord` on (cost, u, v, ver) against Python `heapq` tuples. The one asset-level divergence found is RUST-1.
- Parallel chunking always writes disjoint `chunks_mut`/`split_at_mut` slices inside `thread::scope`. Partial reductions (edge quality, dilate `any_filled`) are merged correctly.
- Boundary copies are cheap: large image inputs are already contiguous float32, so `ascontiguousarray` is a no-op. Only small mesh arrays (f64 to f32) and masks are converted (masks are covered in RUST-7).
- Cargo release profile: `opt-level=3`, `codegen-units=1` and `panic="abort"` are appropriate. Thin LTO does nothing with zero dependencies but costs nothing either. The `rlib` crate type is only needed for tests.
- `body_regressor`'s finite-difference Jacobian already uses `h=2e-3`, which tolerates the f32-only projection API, so f32 quantisation does not zero the gradients.
- `strand_hash_id`, `hash_noise_2d` and the OKLab matrices are bit-for-bit the same in Rust and NumPy, including uint32 wrap-around.

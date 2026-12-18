# Findings: RIG

> **Reviewer notes, not validated (2026-12-09).** These are one reviewer's raw findings for the `RIG` area of the moppet code review. An independent validator checked them afterwards: read `../verdicts/RIG.md` before using anything here. Where the main report `../../CODE_REVIEW_2026-12-09.md` or the verdict differs from this file, they override it. Do not apply a fix from here as written. Line numbers are as of 2026-12-09 and drift; find code by the quoted anchors.

## Subsystem summary
`rig/`, `anim/` and `wardrobe/` are Python add-ons around the main build. **A normal `build` (`pipeline.py`) never calls any of the 14 files in scope.** Real rigging and skinning happen in the Blender scripts (`build_base_hd.py`, `pose_arms.py` and others).
The only ways in are these:
- **CLI `lipsync`** → `anim/lipsync.generate_lipsync_track`.
- **CLI `export-lod` and MCP `moppet_export_lod`** → `export/lod_baker.py`, which uses the constants and `CapsuleCollider` from `rig/collision_shapes`. MCP `moppet_export_lod` also calls `fit_collision_capsules_from_mesh`.
- **MCP `moppet_fit_wardrobe`** runs this chain: `starter_wardrobe.build_*` (body-surface shells pushed out along normals) → `conform.conform_wardrobe_stack` (bind to triangle + barycentric coordinates, warp, capsule and mesh push-out) → `cull_body.cull_occluded_body_faces`.
- **MCP `moppet_set_expression`** → `rig/wrinkles.compute_wrinkle_region_weights`. Its result is thrown away (RIG-5).

Everything else is used only by tests: `joint_from_vert`, `eye_attach_align`, `calibrate_expressions`, `anim/retarget`, `wardrobe/transfer_weights`, and most of `wrinkles`. Their only callers in `src` are `fit3d/sculpt_cycles.py` and `fit3d/body_regressor.py`, and nothing imports those two.

## Findings

### RIG-1. About 2,700 lines in scope are reached only by tests, and their only `src` callers are two fit3d modules that nothing imports
- category: dead-code
- severity: P2
- confidence: high. Searched `src` for `moppet\.(rig|anim|wardrobe)`, `run_sculpt_cycles|fit3d\.sculpt|fit3d\.body_regressor|from moppet\.fit3d`, and each public function name. Did not check Workbench JS or other repos.
- location: `src/moppet/rig/joint_from_vert.py:1-804`, `rig/eye_attach_align.py:1-573`, `rig/calibrate_expressions.py:1-329`, `anim/retarget.py:1-690`, `wardrobe/transfer_weights.py:1-116`, `rig/wrinkles.py:86-281` (everything except `compute_wrinkle_region_weights`), `wardrobe/conform.py:401-427` (`generate_softcloth_pin_weights`), `wardrobe/cull_body.py:150-205` (`AUTO_HIDE_*`, `classify_body_hide_groups`)
- anchor: `from moppet.rig.joint_from_vert import JointRegressor, JointSpec, UpdatedRig, recompute_rig_from_mesh` (in `fit3d/sculpt_cycles.py:27`, the only `src` importer apart from `fit3d/body_regressor.py:20`)
- problem:
  - `pipeline.py` imports only `base`, `eval.score` and `stages.*`. `fit3d/__init__.py` is empty.
  - No file in `src` imports `moppet.fit3d.sculpt_cycles` or `moppet.fit3d.body_regressor`. `stages/sculpt_cycles.py` is a different module and imports neither.
  - `retarget.py` is loaded only as a side effect: `anim/__init__.py:12` imports it whenever the CLI runs `lipsync`.
  - `joint_from_vert` is loaded whenever anything imports `moppet.rig.*`, through `rig/__init__.py:3`.
  - Inside the dead code there is also duplication. In `build_joint_regressor_from_mesh`, the jaw branch (`elif _is_jaw_joint(j.name):`) is identical to the `else` branch, so the "bilateral condyle-aware" handling does nothing. Ring centroid, radius and scaled offset are computed twice: `recompute_rig_from_mesh:523-541` and `fix_eye_elements:611-633`.
- evidence: the Grep results above. The test-only importers are `tests/unit/test_phase2_landmarks_rig_and_fit.py:30,45`, `test_phase3_priors_sculpt_and_anim.py:24,38,55,59,67,69`, `test_audit_addenda_and_integration.py:22,30,31,38,228,229` and `test_phase4_wardrobe_lod_passes_and_mcp.py:67`.
- fix: the owner decides whether to delete these or move them to `moppet/experimental/`. Then:
  - remove the re-exports in `rig/__init__.py` (joint_from_vert symbols), `anim/__init__.py` (retarget symbols) and `wardrobe/__init__.py:35` (`transfer_garment_skin_weights`);
  - delete the matching test cases;
  - coordinate with the fit3d reviewer to delete `fit3d/sculpt_cycles.py` and `fit3d/body_regressor.py`.
  - Keep `rig/rust_ops.py`: `eval/render_passes.py:26`, `fit3d/bezier_pin_fit.py` and `priors/body_wrap.py` import it.
- impact: about 2,700 fewer lines to maintain, and lighter imports for `rig` and `anim`. No change to what the build produces.
- verify: `pytest tests/unit` passes after the matching tests are removed. `python -m moppet.cli build` on a run gives byte-identical stage outputs.
- risk: external scripts or the Workbench might import these symbols. Grep the Workbench before deleting.

### RIG-2. `moppet_fit_wardrobe` conforms and culls garments, then throws away all the geometry and writes only statistics
- category: bug
- severity: P1
- confidence: high. Grep found `06_wardrobe` and `wardrobe_spec` only in `mcp_server.py`.
- location: `src/moppet/mcp_server.py:614-681` (`moppet_fit_wardrobe`)
- anchor: `conformed = conform_wardrobe_stack(body_verts, body_faces, body_verts, slots, capsules=capsules)` … `spec_path.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")`
- problem:
  - `ConformedGarment.verts/faces/uvs/normals` and `CullResult.kept_faces/keep_mask` are never written. Only counts, colours and `max_penetration_m` reach `wardrobe_spec.json`.
  - No exporter, deliver step, Blender script or web file reads `06_wardrobe`.
  - So every call pays for the shell extraction, binding, push-out and culling (seconds, see RIG-8) and produces no usable asset. The "wardrobe" feature has no output.
- evidence: read `mcp_server.py:614-681`. Searched `src`, `blender`, `web` and `eval` for `06_wardrobe|wardrobe_spec`.
- fix:
  - In `moppet_fit_wardrobe`, write one `.npz` (or GLB through trimesh) per garment into `06_wardrobe/`, holding `verts, faces, uvs, normals, material_color, roughness, metallic, layer, tri_idx, bary`.
  - Write the culled body as `body_culled.npz` (`kept_faces`, `keep_mask`), and list all of these paths in `wardrobe_spec.json`.
  - Add the new files to the snapshot list (`mcp_server.py:54`).
  - If the wardrobe is not wanted in deliverables, delete the tool and the `wardrobe` package instead.
- impact: either the tool produces a real asset, or all of its compute is removed.
- verify: extend `test_phase4_wardrobe_lod_passes_and_mcp.py:585-590` to assert the garment files exist and reload with matching vertex and face counts.
- risk: more disk use per call (compressed npz, a few MB).

### RIG-3. Body culling removes visible skin in a band up to 4.5 cm wide past every garment opening (cuffs, collar, hems)
- category: bug
- severity: P1 (wrong output as soon as culled faces are used; today only `savings_pct` is wrong because of RIG-2)
- confidence: high for the mechanism (worked through on a limb cylinder). I only read the Rust kernel to confirm it uses the same test; it belongs to the Rust reviewer.
- location: `src/moppet/wardrobe/rust_ops.py:626-642` (`cull_hidden_body_faces`, NumPy path); `rust/moppet_core/src/wardrobe_lod.rs:984-994` (same logic); `src/moppet/wardrobe/cull_body.py:26-47` (`build_protected_body_mask`)
- anchor: `nearest_idx, _ = _nearest_index_within(bv64, gv64, float(max_dist_m))` … `occluded[hit] = (sd <= -float(margin_m)) & (align > 0.15)`
- problem:
  - A body vertex counts as "occluded" when its nearest garment vertex (searched within 4.5 cm) lies in front of it along that vertex's normal. The test never checks that the body point projects inside the garment surface.
  - Take a forearm vertex `s` cm below a T-shirt sleeve hem. Its nearest garment vertex is the hem vertex at radius `r + offset`, with a radial normal. That gives `sd = -offset ≈ -7 mm` and `align ≈ 1`, so the vertex is culled for every `s < ~4.5 cm`.
  - The same happens above the collar, below trouser cuffs and below bodysuit ankle hems.
  - `build_protected_body_mask` protects only `z_norm >= 0.84` and the hands. Neck skin between the collar (`z<=0.82/0.825`) and 0.84 (about 2.6–3.4 cm on a 1.72 m body), the forearms and the ankles are not protected. The result is holes in skin that is visible.
- evidence: read both kernels. Starter-garment collar heights are in `starter_wardrobe.py:260,293,438`.
- fix:
  - Pass garment faces through: `_extract_opaque_surface` should also return `item.faces` for `ConformedGarment`, `GarmentSlot` and dicts.
  - Find each garment's boundary vertices (edges with exactly one incident face), dilate them by 2 rings, and leave those vertices out of the occluder set. Mark a body vertex occluded only if its nearest occluder vertex is outside the boundary band. A better test: cast a ray along the body normal and require a hit on a garment triangle within `max_dist_m`.
  - Change both the NumPy and the Rust kernel (add a boundary-mask argument to `cb_cull_hidden_body_faces_f32`).
- impact: no skin holes at garment openings. Slightly fewer faces culled near hems.
- verify: add a unit test with a body cylinder (r = 5 cm, 40 cm long) and a sleeve shell on its top half offset 6 mm. Assert that every face whose centroid is below the hem is kept. The current code fails this test.
- risk: lower `savings_pct`. The test at `test_phase4…py:590` (`>= 10.0`) may need its synthetic body checked.

### RIG-4. CLI `lipsync` with `--audio` and no `--transcript` animates a hard-coded sentence, and a missing audio file is silently ignored
- category: bug
- severity: P1 (wrong animation for the main audio use case)
- confidence: high
- location: `src/moppet/cli.py:155-165` (`lipsync_cmd`); `src/moppet/anim/lipsync.py:582-620` (`generate_lipsync_track`)
- anchor: `transcript: str = typer.Option("Hello from Vela Marr reporting live.", "--transcript", "-t"),` and `elif audio_path is not None and Path(audio_path).is_file():`
- problem:
  - The transcript always has a value, so `if eff_transcript and eff_transcript.strip()` always takes the text-to-viseme branch.
  - A user who passes only `--audio speech.wav` gets visemes for "Hello from Vela Marr reporting live." stretched over the audio's length. The audio-only `_audio_envelope_segments` path cannot be reached from the CLI.
  - If the audio path is wrong, `samples` stays `None` and the track silently falls back to transcript-only timing. The output does not show this except through `backend`.
- evidence: read both functions.
- fix:
  - Make the CLI default `None`. If neither `--audio` nor `--transcript` is given, raise `typer.BadParameter`.
  - In `generate_lipsync_track`, raise `FileNotFoundError` when `audio_path` is given but is not a file.
  - Optionally expose `--asr/--no-asr` mapped to `prefer_neural_asr`.
- impact: correct lip-sync from audio alone.
- verify: on a WAV file, `moppet lipsync out.json --audio x.wav` should report `backend == "audio_energy_zcr"`. A missing path should exit non-zero.
- risk: scripts that rely on the default sentence will need `--transcript`.

### RIG-5. `moppet_set_expression` throws away the `rig.wrinkles` result (it returns a tuple, the caller checks for a dict) and uses a second formula with different regions
- category: bug / duplication
- severity: P2
- confidence: high
- location: `src/moppet/mcp_server.py:241-286` (`_compute_wrinkle_regions_from_arkit`); `src/moppet/rig/wrinkles.py:166-197`
- anchor: `res = compute_wrinkle_region_weights(arkit_weights)` / `if isinstance(res, dict):` (the callee is declared `-> tuple[float, float, float]`)
- problem:
  - The `isinstance` check is always False, so the call is wasted and the inline fallback always runs.
  - The fallback produces `forehead_glabella / periorbital_crowfeet / nasolabial_cheek`. That mixes brow-raise and brow-furrow into one value. The wrinkle maps, however, are split as R = furrow and crow's feet, G = forehead raise, B = smile and nasolabial (`WRINKLE_SET_NAMES`, `ARKIT_TO_WRINKLE_RULES`).
  - So the weights written to `expression_state.json` cannot drive the shipped wrinkle maps. There are two implementations of the same mapping.
- evidence: read both functions. `tests/unit/test_phase4_wardrobe_lod_passes_and_mcp.py:582-583` asserts on the fallback's key names, so the dead path is locked in by a test.
- fix:
  - Replace the body with `w = compute_wrinkle_region_weights(arkit_weights); return {n: round(float(x), 4) for n, x in zip(WRINKLE_SET_NAMES, w)}`.
  - Delete the fallback and the bare `except`.
  - Update the test to assert `wrinkle_set2_forehead_raise > 0.2` and `wrinkle_set3_smile_nasolabial > 0.2`.
- impact: one formula whose output matches the wrinkle maps.
- verify: run the updated test. For `{"browDownLeft": 1}`, `wrinkle_set1_brow_furrow` should be about 0.9 and set 2 should be 0.
- risk: MCP clients that read the old keys break.

### RIG-6. Collision capsules are placed from bounding-box fractions and sized from the 65th percentile of radial distance, so torso and neck capsules stick out through the skin and garments balloon
- category: quality-limit
- severity: P2
- confidence: medium. The mechanism is certain. The size of the protrusion is estimated, not measured on a real mesh.
- location: `src/moppet/rig/collision_shapes.py:161-240` (`fit_collision_capsules_from_mesh`); callers `mcp_server.py:625,769`
- anchor: `est_r = float(np.percentile(radial[band], radius_percentile)) * shrink_factor` with `band = (t >= 0.02) & (t <= 0.98) & (radial <= max_r * 1.15)`
- problem:
  - Both MCP callers pass no `joint_heads`, so every capsule uses `_ANATOMICAL_FALLBACKS`. Those are fractions of height tuned to one A-pose; the arm angle is a recipe parameter (`arm_deg`).
  - The radius is 0.92 × the 65th percentile of the distance from the capsule axis to every vertex within up to 0.155·h·1.15 ≈ 0.31 m. That band includes upper-arm vertices for the chest capsule.
  - A torso cross-section is elliptical: about 0.10–0.12 m front to back against about 0.16 m side to side. So the radius exceeds the front and back depth, and the capsule pokes out of the chest, abdomen and back by centimetres.
  - `layer_collision_pushout` then pushes garment vertices to `radius + clearance` from the axis. `measure_surface_penetration` checks only against mesh vertices, so the bulge is never reported.
- evidence: read the function, `_push_points_numpy` (`wardrobe/rust_ops.py:296-317`) and the MCP call sites.
- fix:
  - Size each capsule as the inscribed radius: use the 2nd–5th percentile of `radial`, counting only vertices whose nearest capsule axis is this one, times `shrink_factor`.
  - Have the Blender base scripts (`pose_arms.py` / `build_base_hd.py`) write `bone_names, bone_heads, bone_tails` into `base_hd_head.npz`, and pass them as `joint_heads/joint_tails` from `mcp_server`.
- impact: garments follow the body shape instead of the capsule shape.
- verify: add a metric that counts body vertices inside any capsule (distance to segment < `radius_m`). It should be about 0 after the fix and is probably above 0 for `hip/waist/spine_mid/chest/neck` now. Also compare garment-to-body mean offset on the chest before and after.
- risk: smaller capsules catch less self-collision in posed garments. The mesh collider still applies.

### RIG-7. Lip-sync drives `mouthClose` with little or no `jawOpen` (PP: 0.72 vs 0; nn: 0.25 vs 0.20), which pushes the lips through each other on ARKit-style morphs
- category: quality-limit
- severity: P2
- confidence: medium. Did not inspect the MPFB2 `mouthClose` delta. The claim relies on the ARKit convention that `mouthClose` is authored relative to an open jaw.
- location: `src/moppet/anim/lipsync.py:47-53, 100-106, 653-662` (`VISEME_TO_ARKIT`, projection in `generate_lipsync_track`)
- anchor: `"PP": {"mouthClose": 0.72, "mouthPressLeft": 0.65, ...` (no `jawOpen`)
- problem:
  - ARKit `mouthClose` closes the lips against an open jaw. With `jawOpen ≈ 0` at the PP plateau (strength 0.88 × clip about 0.95), the upper lip moves past the lower lip.
  - Every bilabial (p, b, m, which are very common) shows lips cutting through each other.
- evidence: read the table and the linear projection. No later step limits `mouthClose`.
- fix: after building `arkit_curves`, set `arkit_curves["mouthClose"] = np.minimum(mouthClose, jawOpen)`. Rebalance PP to rely on `mouthPress*` and `mouthRollLower/Upper`, with a small matching `jawOpen` (for example 0.12) and `mouthClose` ≤ that value.
- impact: no lip interpenetration on bilabials.
- verify: at a PP plateau frame, apply the curves to `face_fitted.npz` `morph_deltas`. Compute the minimum vertical gap between upper and lower lip vertex sets (the same method as `calibrate_expressions._min_vertical_clearance_mm`). It should be ≥ 0, and is negative now. Also check in the Workbench viewer.
- risk: the mouth looks less closed on bilabials if press and roll are too weak. Tune visually.

### RIG-8. The wardrobe MCP path runs per-vertex Python loops, and does a bind/warp round trip that does nothing because rest equals deformed
- category: waste-time
- severity: P2
- confidence: high for the structure. Timings are estimates (about 60–150 µs per Python iteration).
- location:
  - `src/moppet/wardrobe/conform.py:221-241` (`bind_garment_cage` loop) and `:313-322` (bind and warp in `conform_wardrobe_stack`)
  - `wardrobe/starter_wardrobe.py:81-175` (`_ensure_manifold_submesh`)
  - `rig/eye_attach_align.py:289-319` (same per-vertex pattern), and the duplicated closest-point routine in `eye_attach_align.py:116-202` and `conform.py:75-160`
- anchor: `for i in range(n_g):` / `closest, bary_c, dist2 = _closest_point_on_triangles_batch(gv[i], v0[cands], v1[cands], v2[cands])`; and in `mcp_server.py:636` `conform_wardrobe_stack(body_verts, body_faces, body_verts, ...)`
- problem:
  - Each garment vertex runs about 30 small NumPy calls on 24 candidates. Shells cut from the 53k-vertex body have 15k–30k vertices, so this is an estimated 1.5–4 s per garment, or about 5–10 s for the 3-garment suit.
  - The only caller passes the same array as rest and deformed, so the bind and warp give back the same garment, apart from dropping the tangential residual.
  - `_ensure_manifold_submesh` does an O(deg²) Python BFS per vertex for up to 3 passes, an estimated 1–3 s per garment.
  - The Ericson closest-point-on-triangle routine is implemented twice.
- evidence: read the code. Grep for `d1 \* d4 - d3 \* d2` finds exactly these two copies.
- fix:
  - Generalise `_closest_point_on_triangles_batch` to broadcast `p` of shape (C,1,3) against triangles of shape (C,K,3). Run it on chunks of 4,096 garment vertices with `argmin` over axis 1. Put it in one shared helper (for example `core/mesh_query.py`) and use it from `conform.py` and `eye_attach_align.py`.
  - In `conform_wardrobe_stack`, skip bind and warp when `deformed_body_verts is rest_body_verts` or `np.array_equal(...)`. Use `warped = slot.verts`, but still return `tri_idx/bary` (RIG-9 needs them).
  - Vectorise the pinch-vertex pass with an edge table built by `np.unique`.
- impact: an estimated 20–100× faster binding, and several seconds saved per wardrobe call.
- verify: time `moppet_fit_wardrobe(..., ["tailored_suit_blazer_trousers"])` before and after. Vectorising alone should give byte-identical `tri_idx/bary`. Skipping the round trip changes vertices slightly, so compare `max_penetration_m` and `min_clearance_achieved_m` per garment.
- risk: chunk memory is C×K×3 float64, about 2.4 MB per 4k chunk, which is fine.

### RIG-9. Skin-weight transfer to garments uses nearest-vertex inverse-distance weighting, although conform already computed the closest triangle and barycentric coordinates; smoothing is a per-vertex Python loop
- category: quality-limit / duplication
- severity: P2 (used only by tests today)
- confidence: high
- location: `src/moppet/wardrobe/transfer_weights.py:47-102` (`transfer_garment_skin_weights`); `wardrobe/rust_ops.py:462-567` (`transfer_skin_weights`)
- anchor: `tree = cKDTree(sv64)` / `dists, nbrs = tree.query(dv64, k=k)` … `inv_d = 1.0 / (dists + 1e-6)`
- problem:
  - Weights are blended from the 6 nearest body vertices, not from the closest point on the surface. Near the armpit, crotch or neck, a garment vertex 7–13 mm off the skin picks up neighbours from both sides, such as arm and torso, so sleeves and trousers smear across bones.
  - `ConformedGarment.tri_idx/bary` (`conform.py:66-67`) already gives the exact closest point on the rest body, which is the correct transfer source, but nothing uses it.
  - The Laplacian pass works per vertex, per neighbour and per slot with Python dicts, an estimated several seconds for 20k vertices.
  - The 4-influence limit and renormalisation are correct.
- evidence: read both functions. Grep found no caller in `src`.
- fix:
  - Add `transfer_garment_skin_weights_bary(body_faces, body_joint_idx, body_weights, tri_idx, bary, garment_faces, …)`. Expand body weights to a dense (Nb, J) float32 array (J = 53). Compute `Wg = Σ_k bary[:,k,None] * Wb[body_faces[tri_idx,k]]`.
  - Smooth with a `scipy.sparse` row-normalised adjacency: `W ← (1-λ)W + λ·A·W`.
  - Take the top 4 with `np.argpartition`, then renormalise.
  - Remove the dict loop. Keep the kNN path only as a fallback when there is no binding.
- impact: weights correct along the surface, and about 100× faster smoothing.
- verify: with λ = 0, garment weights must equal the body weights interpolated at the bound point (to 1e-6). Add a test with a two-bone body seam that checks no garment vertex gets a bone missing from its bound triangle.
- risk: numerical results change by design. Compare deformation of a sleeve in a `CHECKING_POSES["reach_overhead"]` pose.

### RIG-10. Garment masks, the protected-skin mask and hide groups use fixed height fractions tuned to one body and one arm pose, with four different definitions of "hand"
- category: quality-limit
- severity: P3
- confidence: medium. Did not run them on bodies with other proportions or `arm_deg` values.
- location: `wardrobe/starter_wardrobe.py:260,293-294,328,437-438`; `wardrobe/cull_body.py:26-47,181-190`; `rig/collision_shapes.py:73-96`
- anchor: `mask = (z >= 0.08) & (z <= 0.82) & (ax <= 0.205)` (bodysuit; hands are excluded only by `ax > 0.205`)
- problem:
  - Hands are defined four ways:
    - `ax > 0.205·h` (bodysuit)
    - `ax <= 0.135` (trousers)
    - `|x| ≥ 0.78·half-width, 0.30 ≤ z ≤ 0.62` (protected mask)
    - `xn >= 0.72, 0.36 ≤ z < 0.64` (hide groups)
  - With a smaller `arm_deg`, or a wider or shorter body, hands and forearms fall inside the bodysuit or trouser masks (gloves fused into the garment). Or they fall outside the protected mask and get culled.
- evidence: read all the masks. `pose_arms.py` takes `arm_deg` as a parameter (`mpfb2_hd_adapter.py:69`).
- fix: derive the region masks from the rig. Export per-vertex dominant-bone labels or bone heads and tails from the Blender base step (`pose_arms.py` already has the armature). Classify body faces by bone (hand_*, forearm_*, neck, head, foot_*) in one shared helper used by `starter_wardrobe`, `cull_body` and `collision_shapes`.
- impact: garments and culling that stay correct across subjects and poses.
- verify: build `bodysuit_turnaround` with `arm_deg` 10 and 30. Assert that no bodysuit face is bound to a hand-labelled body face.
- risk: needs a new field in the base npz.

### RIG-11. `retarget.load_bvh_and_retarget` (never called) has latent errors: no Y-up to Z-up conversion, many-to-one bone aliases that overwrite each other, no rest-pose correction
- category: bug (latent) / dead-code
- severity: P3
- confidence: high for the code paths. It is not called anywhere (RIG-1).
- location: `src/moppet/anim/retarget.py:159-175, 584-609`
- anchor: `"lowerback": "spine_01",` … `"spine": "spine_01",` and `rot_euler[target_bone] = eul`
- problem:
  - In CMU files, `LowerBack` and `Spine` both map to `spine_01`, and `Neck` and `Neck1` both map to `neck_01`. The later joint replaces the earlier joint's rotation, so the parent's motion is lost.
  - `root_translation` is BVH Y-up ×0.01 copied as-is into a Z-up project, so vertical motion lands on Y (front/back).
  - Local rotations are applied with no correction between the source and target rest poses.
  - `euler_xyz[:, ax] = ang` discards the channel order.
- evidence: read the alias table and the loop.
- fix: delete with RIG-1. If kept: compose the rotations of joints that collapse onto one target, convert axes with (x, y, z)_zup = (x, -z, y), and add a rest-pose delta.
- impact: avoids badly wrong motion if the module is ever wired in.
- verify: retarget a CMU BVH and check that the root's vertical motion is on Z and that `spine_01` keeps the `LowerBack` rotation.
- risk: none if deleted.

### RIG-12. Lip-sync frame times are `linspace(0, dur, n)`, so frame spacing is not 1/fps although `fps` is written as the clip rate
- category: bug
- severity: P3
- confidence: high
- location: `src/moppet/anim/lipsync.py:622-624` (`generate_lipsync_track`)
- anchor: `n_frames = max(2, int(math.ceil(final_dur * fps_val)) + 1)` / `times_s = np.linspace(0.0, final_dur, n_frames, dtype=np.float32)`
- problem:
  - The spacing is `final_dur / ceil(final_dur·fps)`, which is at most 1/fps. A player that plays frame i at i/fps (the JSON stores `fps`) drifts by up to one frame by the end. For example, 2.01 s at 30 fps ends 23 ms late.
  - The glTF descriptor uses explicit times, so it is not affected.
- evidence: read the code. Nothing in `src`, `web` or `blender` consumes the JSON.
- fix: `times_s = (np.arange(n_frames) / fps_val).astype(np.float32)` and `final_dur = times_s[-1]`.
- impact: audio and video stay in sync in fixed-rate players.
- verify: assert `np.allclose(np.diff(track.times_s), 1/fps)`.
- risk: none.

## Checked and found sound
- `transfer_skin_weights` and `transfer_garment_skin_weights` keep at most 4 influences per vertex and renormalise them correctly, and raise if any row sum is off by 1e-4 or more.
- `calibrate_expressions` pinhole Jacobian `(KR[0] − u·KR[2])/pz` and the pixel-to-world back-projection `(K⁻¹[du·z, dv·z, 0])·R` are correct.
- `conform._closest_point_on_triangles_batch` checks regions in a different order from Ericson's (interior, then edges, then vertices override), but gives the same result because the Voronoi regions are disjoint. It then clamps and renormalises.
- `joint_from_vert._solve_anchor_weights`: the constrained least squares (4×4 normal equations, regularised) is correct. When rejected, it falls back to inverse-distance weights plus an exact rest offset.
- Lip-sync co-articulation: anticipation comes from the rule for (previous, current) and carryover from the rule for (current, next), consistently. Non-silence weights are limited to a sum of 1, and `sil` is the complement.
- `retarget._channels_to_quat_and_euler` composes BVH channels in declared order (`q = q1·q2·q3`), as BVH expects.
- In `collision_shapes`, `_l` bones sit at +X, which matches the project convention (left is +X).
- The 24-bit sign extension in `_read_wav_mono_f32` is correct.

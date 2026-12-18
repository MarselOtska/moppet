# Review of `claude-moppet` Worktree (`d2bc76f`) vs `agy-crybaby`

**Reviewed Branch:** `claude-moppet` @ `d2bc76f` (46 commits above `main` `f8b84fc`)  
**Comparison Branch:** `agy-crybaby` @ `e6403ea` + Goal 09 complete (Goals 00–09 PASS)  
**Audit Policy:** `claude-moppet/` and `moppet/` treated strictly **read-only** (`git status` verified clean). All scripts, renders, metrics, and notes live under `agy-crybaby/benchmarks/hair/diagnostics/claude_review/`.

---

## 1. Executive Summary

`claude-moppet` and `agy-crybaby` diverged sharply in strategy after `f8b84fc`:

| Dimension | `claude-moppet` (`d2bc76f`, 46 commits) | `agy-crybaby` (Goals 00–09 PASS) |
|---|---|---|
| **Roadmap progress** | **Goal 00–02 PASS, Goal 03 PARTIAL**; Goals 04–12 not started (stopped per contract when 3 hypotheses failed Gate 03). | **Goals 00–09 PASS** (volume v4, scalp/hairline/parting/whorl v4, nematic 3D orientation + curl guides + horn guard, 1,000-groom clean-room procedural corpus, 360° neural priors, hierarchical 4-layer salon expansion, intrinsic Chiang melanin + discrete silver pigment). |
| **Groom quality vs baseline** | **Unchanged from `f8b84fc` baseline.** All Goal 03 options (`voxel_spacing=per_axis`, `drop_unexplained_hair`, `far_air_dilate_px`, `ear_mask_source=base_topology`) stayed **OFF** by default. General pipeline G0 (`pipeline_v3.py`) renders flat coverage silhouettes only (no shading/appearance stage). | Substantially improved across volume, scalp, parting, guide curves, 4-layer salon hem/density, and physical relightable melanin pigment. |
| **Engineering & evaluation rigor** | **Outstanding.** 29-module `src/moppet/hairbench/` harness, 392 passing unit tests, Metric Spec v2 (hole-filled outlines), `--require-clean` source-digest guard, >=3-repeat range-separation comparison, deep parity clamp dissection (`parity-02b`), and a **crucial provenance/IP audit (P1–P8)** that caught real clean-room violations. | Strong feature velocity and domain physics, with clean unit tests per goal, but lacks `--require-clean`, repeat-spread statistical gating, hole-filled outline metrics, 3DGS clamp fixes, and currently carries an inaccurate "100% clean-room MIT" provenance claim on legacy files. |

**Bottom line:** **Keep `agy-crybaby` as the active groom & roadmap branch** (Claude produced no geometry, scalp, orientation, or shading improvements over the `f8b84fc` baseline), and **cherry-pick 6 high-value fixes/disciplines** from `claude-moppet`—starting with the **P1–P6 licensing/provenance remediation**, **3DGS clamp + opacity-compensation parity fixes (for Goal 12)**, **Metric Spec v2 hole-filled outlines**, **boundary-guide zero-weight & vertex-numbering safeguards**, and **`--require-clean` / repeat-spread guards**.

---

## 2. Full Wind Renders & Visual Inspection of Claude's Grooms

### 2.1 Assets Rendered & Simulation Protocol
Because Claude's Goal 03 options all stayed non-default and Claude's general-pipeline G0 runs (`clean-g0-r1/{vela_4v,rex_4v}/groom.npz`) have geometry only (flat white coverage renders, no color/shader stage), we loaded **Claude's actual full fitted grooms** from `claude-moppet/benchmarks/hair/runs/baseline-00-r1/`:
- **Vela Marr:** `baseline-00-r1/vela_iter5/output/02_track1_cycles/vela_iter5_track1_125k.npz` (exact `float32` 125K strands + baked `strand_rgb_lin`) + `03_track2_gaussianhair/vela_iter5_track2_state.npz` (`2,048` refined guides + Track 2/3 fitted appearance) + `_track1_cycles_in.json` studio config.
- **Rex Thorbo:** `baseline-00-r1/thorbo_iter2/output/02_track1_cycles/thorbo_iter2_track1_125k.npz` + `03_track2_gaussianhair/thorbo_iter2_track2_state.npz` + `_track1_cycles_in.json`.

Using `PYTHONPATH=C:\Users\Public\Documents\Github\model-workflow\claude-moppet\src`, we ran `claude-moppet`'s `admm_cosserat_rod.py` (`simulate_admm_cosserat_guides_torch` with `calibrate_cosserat_config_for_hairstyle`) under a 96-frame (60 fps) staged directional turbulent wind clip (stationary head: **Rest `0.0 m/s`** → **Moderate Side Wind `4.5 m/s`** → **Strong Turbulent Gust `8.5 m/s`** → **Swirl & Settle**), propagated to all **125,000 child strands** via `claude-moppet`'s `expand_cbhair_guides_to_strands_torch`, and rendered:
1. **Track 1 Cycles OptiX (Blender 5.3, 64 spp):** `768x768` across Front, 45°, Profile, and Rear 3/4 (`dev_validation`) for all 3 wind states, plus `1024x1024` hero wind gust frames (`45°`, `8.5 m/s`).
2. **Track 3 Bishop-Coupled 3DGS (`64K` strain-coupled ribbons):** `768x768` at peak `8.5 m/s` gust (row 5 of each sheet) + 24-frame `1024x512` animated GIFs (`Front + 45°` side-by-side).

### 2.2 Generated Visual Deliverables (All Inspected)
- **Vela Marr Wind Contact Sheet (5 rows × 4 views):** [claude_vela_wind_sheet.png](file:///C:/Users/Public/Documents/Github/model-workflow/agy-crybaby/benchmarks/hair/diagnostics/claude_review/claude_vela_wind_sheet.png)
- **Vela Marr 1024px Cycles OptiX Hero Gust (`8.5 m/s`, 45°):** [claude_vela_wind_gust_cycles.png](file:///C:/Users/Public/Documents/Github/model-workflow/agy-crybaby/benchmarks/hair/diagnostics/claude_review/claude_vela_wind_gust_cycles.png)
- **Vela Marr 24-Frame Wind Animation GIF (Track 3 Bishop 3DGS):** [claude_vela_wind_anim.gif](file:///C:/Users/Public/Documents/Github/model-workflow/agy-crybaby/benchmarks/hair/diagnostics/claude_review/claude_vela_wind_anim.gif)
- **Rex Thorbo Wind Contact Sheet (5 rows × 4 views):** [claude_thorbo_wind_sheet.png](file:///C:/Users/Public/Documents/Github/model-workflow/agy-crybaby/benchmarks/hair/diagnostics/claude_review/claude_thorbo_wind_sheet.png)
- **Rex Thorbo 1024px Cycles OptiX Hero Gust (`8.5 m/s`, 45°):** [claude_thorbo_wind_gust_cycles.png](file:///C:/Users/Public/Documents/Github/model-workflow/agy-crybaby/benchmarks/hair/diagnostics/claude_review/claude_thorbo_wind_gust_cycles.png)
- **Rex Thorbo 24-Frame Wind Animation GIF (Track 3 Bishop 3DGS):** [claude_thorbo_wind_anim.gif](file:///C:/Users/Public/Documents/Github/model-workflow/agy-crybaby/benchmarks/hair/diagnostics/claude_review/claude_thorbo_wind_anim.gif)
- **Quantitative Wind Metrics JSON:** [claude_wind_metrics.json](file:///C:/Users/Public/Documents/Github/model-workflow/agy-crybaby/benchmarks/hair/diagnostics/claude_review/claude_wind_metrics.json)
- **Reproduction Script:** [render_claude_wind_review.py](file:///C:/Users/Public/Documents/Github/model-workflow/agy-crybaby/benchmarks/hair/diagnostics/claude_review/render_claude_wind_review.py)

### 2.3 Quantitative ADMM Wind & Penetration Metrics

| Character (125K strands / 2,048 guides) | Rest Sag (mean / max) | Stretch Err (mean / max) | Root Drift (guides & 125K children) | LSI (Lock Sep.) | Gust 1 (`4.5 m/s`) Tip Sway (mean / P95 / max) | Gust 2 (`8.5 m/s`) Tip Sway (mean / P95 / max) | Head Mesh Penetration `>1 mm` (Rest / 4.5 / 8.5 m/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Vela Marr** (`draped`, `k_bt=5.8`, `drag=0.56`) | `0.014 / 0.344 mm` | `0.000% / 0.001%` | **`0.00000 mm`** | `0.879` | `22.4 / 65.2 / 112.8 mm` | `38.4 / 119.3 / 245.5 mm` | `0.67%` → `2.95%` → `2.26%` (deepest `-29.9 mm`) |
| **Rex Thorbo** (`spiky_short`, `k_bt=14.5`, `drag=0.46`) | `0.010 / 0.876 mm` | `0.000% / 0.002%` | **`0.00000 mm`** | `1.000` | `9.6 / 29.7 / 63.4 mm` | `14.7 / 45.9 / 99.9 mm` | `0.63%` → `2.06%` → `0.90%` (deepest `-29.7 mm`) |

### 2.4 Honest Visual Findings (Every Frame Inspected)

#### Vela Marr (`claude_vela_wind_sheet.png` & `claude_vela_wind_gust_cycles.png`)
- **Strengths:**
  - Zero blank/broken frames; exact `0.0000 mm` root pinning and sag-free rest equilibrium (`0.014 mm`).
  - Expressive, layered wind billow (`LSI = 0.879`) — at `4.5 m/s` and `8.5 m/s`, the downwind (character-left) bob sweeps cleanly out to `~12–24 cm` while the rear canopy peels into distinct flowing ribbons without moving as a rigid "hairspray block."
- **Defects (Legacy Baseline Groom + Coupling/Renderer Limits):**
  1. **Unfixed baseline geometry defects:** Prominent **crown horn/peak** sticking up on Front/45° even at rest; **bald blue scalp gap** along the upper-right part line (opens wider in wind); fluffy, ragged wig-like mass instead of a sleek chin-length bob; chunky blunt shelf over her right ear; massive Rear 3/4 diagonal overhang (`66%` visible skin bleed at rest); and pale pinkish-rose Cycles cast (`ΔE00 ≈ 7.2`). (Note: Claude's unrefined `clean-g0-r1/vela_4v` also shows a stray upper-left strand loop and 23.8% back-view overshoot.)
  2. **Stiff wire-like halo flyaways under `8.5 m/s` gust:** Clearly visible shooting upward/right off the upper crown in `claude_vela_wind_gust_cycles.png` and `cycles_gust2_03-01-front-head.png` — caused by `expand_cbhair_guides_to_strands_torch` rigidly translating `child_rest_offsets` (including noisy outer halo layer 3 offsets) without Bishop-frame offset rotation or aerodynamic flyaway damping.
  3. **Visible rectangular tile-clipping artifacts in Track 3 Bishop 3DGS (`row 5`):** Swept outer lock tips on Front & 45° visibly chop into square pixel blocks — directly caused by the `max_radius_px = 36` / `max_len_m = 12 mm` clamps that Claude diagnosed in Goal 02 (`parity/README.md`) but never removed from the engine tracks.
  4. **Windward cheek/jaw penetration (`0.67% → 2.95%`):** Because only the 2,048 guides collide against 3 coarse capsules (no exact head SDF pushout on 125K child strands), windward locks push up to `-29.9 mm` into the cheek/neck under crosswind.
  5. **Rear 3/4 stiff horizontal streaks:** Two flat horizontal lock bands sit across the upper-right occiput in Rear 3/4 (`cycles_gust2_03-04`).

#### Rex Thorbo (`claude_thorbo_wind_sheet.png` & `claude_thorbo_wind_gust_cycles.png`)
- **Strengths:**
  - Short-hair ADMM Cosserat wind dynamics are surprisingly readable and snappy (`LSI = 1.000`, `14.7 mm` mean / `45.9 mm` P95 tip sway at `8.5 m/s`): the upper-left fringe tufts flex and lean visibly in the wind direction while rear occiput strands feather cleanly back-left without detaching (`0.0000 mm` root drift).
- **Defects (Legacy Baseline Groom + Backend Parity Gap):**
  1. **Unfixed baseline geometry & material defects:** Reads as a **dark woolly/curly charcoal cap** rather than Rex's spiky salt-and-pepper brown crop; no discrete silver hairs; **razor-sharp pasted-on temple/forehead edge** with a hard rectangular notch above the right ear (`claude_thorbo_wind_gust_cycles.png`); bloated rear-3/4 occipital silhouette (`9.3%` skin bleed); beard remains flat painted skin texture (Claude confirmed the legacy `thorbo_v5` beard script reproduces near-white hair/beard).
  2. **Severe Cycles vs Track 3 Bishop 3DGS look mismatch (`row 4` vs `row 5`):** Cycles renders Rex dull charcoal-grey (`ΔE00 ≈ 7.3–8.2`), whereas Track 3 Bishop 3DGS renders him warm golden-chestnut brown (overfit to fit views) with overly thick, feathered ribbon spikes on Profile and Rear 3/4 due to the `60 µm` width floor (drawing Rex's `36 µm` tips ~3× too wide) and missing screen-space opacity compensation.
  3. **Wind penetration (`0.63% → 2.06%` at `4.5 m/s`):** Windward temple/ear locks clip into the right side of the skull under side gust.

---

## 3. Deep Code Audit Against `agy-crybaby`

### 3.1 Rex Scalp Vertex-Numbering Bug (`90632b2`, `scalp_vertex_mesh_indices`)
- **What Claude found:** Stored legacy scalp files use two different vertex numberings: Vela's `canonical_scalp.npz` has `len(scalp_verts_world) = 2040 == sum(full_vert_is_scalp) == len(unique(faces[full_face_is_scalp]))`, whereas Rex's legacy `canonical_scalp.npz` has `len(scalp_verts_world) = 1376 == sum(full_vert_is_scalp)` while `len(unique(faces[full_face_is_scalp])) = 1372` (4 flagged vertices unused by any scalp face). Claude's first ear-label patch assumed `unique(faces[full_face_is_scalp])` and crashed on Rex; commit `90632b2` added `scalp_vertex_mesh_indices(scalp, faces_full)` which validates both numberings against `mesh_scalp_faces` and rejects mismatched meshes.
- **Status in `agy-crybaby`:**
  - `agy-crybaby`'s active Goal 04–09 pipeline calls `build_canonical_scalp_map()` fresh (`agy-crybaby/src/moppet/hair/canonical_scalp.py:1109-1252`), which indexes via `used_v = np.unique(scalp_faces_orig.ravel())` and explicitly stores `scalp_to_full_vert_idx=used_v`. So **Goal 04–09 does not hit Claude's crash**.
  - **Two latent bugs STILL present in `agy-crybaby`:**
    1. When `n_cc_sc == 1` in `build_canonical_scalp_map` (`canonical_scalp.py:1063-1116`), `full_vert_is_scalp` is NOT trimmed back to `used_v`, so `full_vert_is_scalp.sum()` can still exceed `len(scalp_verts_world)` (and `benchmarks/hair/reproduce_baseline.py:1515` still indexes `np.nonzero(full_vert_is_scalp)[0]`).
    2. **Boundary ring guides on zero-weight faces:** Claude discovered (`HAIR_GOAL_LEDGER.md:285`) that `sample_canonical_follicles(stratified_guides=True)` extracts boundary vertices from ALL faces in `scalp.scalp_faces`, ignoring `scalp_tri_weights == 0` (leaving 64 ear guide roots on Vela even after zeroing ear face weights). **This exact code is still in `agy-crybaby/src/moppet/hair/canonical_scalp.py:1779-1786`!** Whenever `scalp_tri_weights` or `scalp_density` masks out a region without deleting triangles, 9–14% of guide roots still spawn there.

### 3.2 Metric Spec v2 (Hole-Filled Outlines)
- **What Claude built (`claude-moppet/src/moppet/hairbench/metrics.py:124-176`):** Fills enclosed interior pinholes via `scipy.ndimage.binary_fill_holes` before computing `signed_silhouette_distance` and `boundary_f_score` (keeping open gaps like partings intact, and separately logging `interior_hole_share`). On Rex (whose reference masks have up to 4.4% enclosed holes), v1 boundary F was distorted from `0.16` to `0.27` purely by interior pinholes.
- **Status in `agy-crybaby`:** **NOT YET FIXED.** `agy-crybaby/src/moppet/hair/eval_metrics.py:392-401` (`_extract_boundary`) erodes the raw binary mask without `binary_fill_holes`, so interior pinholes in strand renders still corrupt `boundary_f1_2px/4px`, `chamfer_px`, and `signed_sil_dist_*`.

### 3.3 Gaussian Renderer Clamps & Dilation Compensation (`parity-02b`)
- **What Claude proved (`claude-moppet/benchmarks/hair/parity/README.md`):** On identical frozen 125K strands, 3DGS silhouette parity vs Cycles jumps from `0.896 / 0.927` to **`0.968 / 0.971`** (worst view `0.949 / 0.952`, `0.0 px` offset) by fixing:
  1. Screen-space dilation opacity compensation: `opac *= sqrt(det(cov) / det(cov + eps_2d * I))` (`+0.02–0.04 IoU`).
  2. Removing the engine's 3 hard clamps (`min_radius_m = 60 µm` floor, `max_len_m = 12 mm` length cap, `max_radius_px = 36 px` tile radius) + subdividing long screen-space segments (`+0.015 IoU` on Rex, eliminates the square tile clipping seen in our Track 3 wind renders!).
  3. Physical Cycles-radius-to-Gaussian-sigma mapping + 2× supersampling + half-pixel center alignment.
- **Status in `agy-crybaby`:** **STILL UNFIXED in `agy-crybaby/src/moppet/hair/gaussian_hair.py:193-252`** (`min_radius_m=60 µm`, `max_len_m=12 mm`, `max_radius_px=36 px`, no `det`-ratio opacity compensation). Direct high-impact drop-in for **Goal 12 (Track 2/3 parity)**!

### 3.4 Clean-Tree Guard (`--require-clean`) & Repeatability Harness (`hairbench spread` / `compare`)
- **What Claude built:**
  - `envinfo.py:56-100` (`code_state`, `changed_files`, `require_clean_code`): hashes every code file under `src/` and `blender/` before & after a run, refusing `--require-clean` runs on dirty trees and flagging any mid-run source edits.
  - `compare.py:62-125` (`run_spread`, `compare_repeats`): requires `>=3` identical-commit repeats and only calls a view `better`/`worse` when **every candidate repeat beats every baseline repeat** (range separation), preventing single-run CUDA `atomicAdd` nondeterminism (up to `0.016 IoU` on Vela G0, `0.027 IoU` on legacy rear 3/4) from masquerading as an improvement.
- **Status in `agy-crybaby`:** Not implemented yet. Very compact (~220 LOC) and high-leverage for Goals 10–19.

### 3.5 Licensing & Provenance Audit P1–P8 (`docs/hair_license_provenance.md`) — CRITICAL
Claude independently cross-checked `src/moppet/hair/` against `research_refs/` and found **6 real issues (P1–P6) that invalidate `agy-crybaby/docs/hair_license_provenance.md`'s current "100% clean-room MIT" claim**:
- **P1 (High):** `src/moppet/hair/scalp_rectified_flow.py:47-91` (`_shift_2d`, `jump_flood_nearest_fill`, plus encoder/UNet/consistency loss) is a statement-for-statement adaptation of **SAFE-Hair** `safe_hair/models/conditioning.py` (with byte-identical slice lines, renamed variables).
- **P2 (High):** `scalp_rectified_flow.py:806-996` (`export_ue_groom_alembic` and Ogawa builder classes) mirrors **any-hair** (`Apache-2.0`, DSH Studio) `ue_groom_export.py` class-for-class and method-for-method, with `"AnyHair"` changed to `"Moppet"`.
- **P3 (Medium):** SAFE-Hair has no `LICENSE` file (only `license = { text = "Apache-2.0" }` in `pyproject.toml`, and its checkpoint is non-commercial).
- **P4 (High — legal judgement):** `src/moppet/hair/gaussian_hair_cuda.cu` was written after dissecting the research-only **Inria 3DGS** `forward.cu` (`docs/hair_4track_research_and_spec.md:39` explicitly says it was "dissected"; identical algorithm layout, identifiers `final_T`, `n_contrib`, constants `0.99`, `1/255`, `1e-4`).
- **P5 (Medium):** The opacity/blend curve `where(c <= 0.9, 1 - 1.63 * c^5, 0.4 - 0.4 * c)` in `hair_engine_v3.py`, `hair_mesh.py`, and `spectral_pca_prior.py` matches **GaussianHaircut / Im2Haircut** (both **CC BY-NC-SA**).
- **P6 (Medium):** `assets/scalp/canonical_scalp_{female,male}_v2.npz` and `*_10sample_prob.npz` were calibrated on private buzz-cut references augmented with a `TEST-ONLY` video model (`docs/hair_v2_orbital_scalp_and_motion_plan.md:28,56`).
- **P7 (Medium, distribution):** `cbarbaby_brief.md` + `cbarbaby_brief_files/` (75 files of a third-party saved webpage) exist in `main` `f8b84fc` (Claude removed them from branch tip; verify they are also excluded from `agy-crybaby` releases).
- **P8 (Low):** Missing root `LICENSE` file; `LICENSES.md` lists vendored `three.js` and `TRELLIS.2` inaccurately and omits `PyYAML` / `onnxruntime`.

---

## 4. Keep / Cherry-Pick / Let Go Decision Matrix

| Item from `claude-moppet` | Verdict | Rationale & Target in `agy-crybaby` |
|---|---|---|
| **P1–P8 License & Provenance Audit (`docs/hair_license_provenance.md`)** | **CHERRY-PICK (URGENT)** | Replace false "clean-room MIT" claims immediately; either add proper Apache-2.0 attribution/NOTICE (P2, P1 if upstream confirmed) or clean-room rewrite P1/P2/P4/P5, remove `cbarbaby_brief*` (P7), and document/rebuild P6 before Goal 19. |
| **3DGS Parity Fixes (`parity-02b`: opacity dilation compensation `sqrt(det/det_eps)`, drop 60 µm floor / 12 mm cap / 36 px tile cap, screen-space subdivision)** | **CHERRY-PICK (Goal 12)** | Directly lifts 3DGS-vs-Cycles silhouette parity to `0.968–0.972` and eliminates the square tile-clipping artifacts visibly caught in our Vela Track 3 wind renders. |
| **Metric Spec v2 Hole-Filled Outlines (`outline_mask = binary_fill_holes` + `interior_hole_share`)** | **CHERRY-PICK (Eval)** | Fixes pinhole bias in `agy-crybaby/src/moppet/hair/eval_metrics.py:392-401` (`_extract_boundary`). Keep raw mask IoU/bleed unchanged; version outline metrics as `v2`. |
| **Scalp Defensive Fixes (`scalp_vertex_mesh_indices` + filter zero-weight faces before boundary-ring guide sampling + trim `full_vert_is_scalp` to `used_v`)** | **CHERRY-PICK (Scalp)** | Prevents silent vertex-index mismatch on legacy/external scalp `.npz` files and prevents `sample_canonical_follicles` (`canonical_scalp.py:1779-1786`) from spawning 9–14% of ring guides on zero-weight faces. |
| **Clean-Tree Source Digest Guard (`envinfo.code_state`, `--require-clean`) & Multi-Repeat Range Comparison (`compare.py`)** | **CHERRY-PICK (Benchmark)** | Small, zero-dependency (~220 LOC) harness upgrade that stops GPU nondeterminism (`0.005–0.016 IoU`) and mid-run edits from tainting Goal 10–19 ablation verdicts. |
| **`claude-moppet` Groom Outputs (`baseline-00-r1`, `clean-g0-r1`) & `pipeline_v3.py`** | **LET GO** | Baseline `f8b84fc` geometry with all legacy defects intact (crown horn, bald part gap, woolly Rex cap, pasted temples, 66% rear skin bleed). Completely superseded by `agy-crybaby` Goals 03–09. |
| **Goal 03 Rejected Flags (`voxel_spacing=per_axis`, `drop_unexplained_hair`, `far_air_dilate_px` sweep)** | **LET GO** | Claude's own clean repeats proved none passed Gate 03; `agy-crybaby` Goal 03 already solved the root cause with soft confidence-weighted occupancy + azimuthal radial-envelope carving (`+0.096` dev-val IoU). |
| **Duplicate `src/moppet/hairbench/` 29-Module Parallel CLI & Frozen Mirror Tree** | **LET GO (Keep Selective Pieces Only)** | Merging an entire parallel benchmark framework alongside `agy-crybaby/src/moppet/hair/{eval_metrics,benchmark_cli}.py` creates two conflicting evaluation stacks; cherry-pick only the targeted algorithms (`envinfo`, `compare`, hole-filled outlines, `scalp_vertex_mesh_indices`, `parity` formulas) into `agy-crybaby`'s existing modules. |
| **Ear-Label Retrofit on Legacy Vela Scalp (`apply_ear_label`)** | **LET GO (Not Needed)** | `agy-crybaby` Goal 04 rebuilds canonical scalps cleanly from scratch with full `~is_ear_pinna` exclusion (`forbidden_ear_pinna_roots = 0`), avoiding the broken 30-vertex legacy Vela scalp file altogether. |

---

## 5. Additional Wind Physics Takeaways for `agy-crybaby` (Goal 13–14 Prep)

Our wind renders also revealed two concrete physics/coupling opportunities worth fixing when `agy-crybaby` reaches Goal 13–14 (Motion & Physics):
1. **Bishop-frame child-offset rotation + halo flyaway damping:** `expand_cbhair_guides_to_strands_torch` currently does pure translational `g_cur_c + child_rest_offsets` (ignoring the comment in its own docstring about `q_cur * conj(q_rest)`!), causing stiff white halo flyaways to spike out of Vela's crown under `8.5 m/s` gusts. Rotating offsets by the parent guide's parallel-transported Bishop delta + damping halo layer 3 offsets will make strong-wind silhouettes far cleaner.
2. **Child-strand head-SDF pushout:** Guide-only 3-capsule collision lets 125K child-strand penetration jump 4× under side wind (`0.67% → 2.95%`, up to `-29.9 mm` into the windward cheek). Adding a fast GPU head-SDF collision projection pass on the deformed child strands will hold penetration near `0%` even in `8.5 m/s` crosswinds.

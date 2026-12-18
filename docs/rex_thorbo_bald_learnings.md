# Rex Thorbo Bald-Head Render — Engineering Learnings & Pipeline Post-Mortem

**Date:** 2026-12-10  
**Project:** `out/rexThorbo_bald`  
**Reference Pack:** `C:\Users\user\AppData\Local\Comfy-Desktop\ComfyUI-Shared\input\characters\rex_thorbo`  
**Playbook Tested:** `docs/bald_head_photoreal_process.md` (Vela Marr bare-head gold standard, Stages `0 → 3` + Cycles OptiX look-dev, strictly no hair)

---

## Executive Summary

Porting the Vela Marr bald-head workflow onto **Rex Thorbo** — a ~40-year-old tanned, weathered, bearded male with a non-90° "profile" turnaround reference — validated the core face-fitting and Cycles OptiX look-dev stack while exposing six concrete pipeline assumptions baked in from Vela Marr.

### Final Verified Parity (`out/rexThorbo_bald/03_skin/studio_bald`)

| View | Skin Tone ΔE (`dL, da, db`) | Per-Pixel Med ΔE (incl. stubble) | Low-Pass Med ΔE | Mean Landmark Err | Hair-Free Fg IoU | Cycles View-Z p50 Err | Camera Solve |
|---|---:|---:|---:|---:|---:|---:|---|
| **Front** (`03-01`) | **0.95** (`+0.57, +0.08, +0.75`) | 8.56 | 7.52 | **1.23 mm** (lips `0.43 mm`) | **0.9869** | `0.270 mm` | `pnp_landmarks` |
| **45°** (`03-02`) | **0.90** (`+0.86, -0.27, +0.00`) | 8.83 | 7.03 | **1.15 mm** (eyes `0.65 mm`) | **0.9637** | `0.238 mm` | `pnp_landmarks` |
| **Profile** (`03-03`) | **0.51** (`+0.42, +0.25, -0.12`) | 10.91 | 8.65 | **2.31 mm** (nose `1.22 mm`) | **0.9836** | `0.190 mm` | `silhouette_orbit+landmarks` |
| **Back** (`03-05`) | **1.70** (`+0.31, -1.52, +0.71`) | 9.47 | 7.91 | — | **0.9641** | `0.338 mm` | `profile_calibrated` (`0.8789` lower-64% IoU) |

- **Mean Skin Lab ΔE (Front / 45° / Profile):** **`0.79`** (target `< 3.5`, ideal `< 3.0`)
- **Face Fit Geometry (`02_face/face_fit_report.json`):** `mean_vertex_move_mm = 1.72`, `max_vertex_move_mm = 6.29`, `loss_lm = 0.00446`, `loss_sym = 8.16e-7`
- **Deliverables:** `03_skin/skin_baked.blend`, `03_skin/skin_baked.glb`, `03_skin/back_cam_calibrated.json`, `03_skin/studio_bald/bare_<view>.png`, `bare_depth_<view>.npy`, `bald_parity_sheet.png`

---

## 1. What Worked Out of the Box

1. **Multi-view face optimization (`fit_face`) generalized cleanly to male anatomy:**
   - Even with all semantic `*_mm` sculpt nudges at `0.0`, MediaPipe-478 PnP + 140-step differentiable landmark/normal/silhouette optimization + Sumner-Popovic deformation transfer locked onto Rex's eyes, brow ridge, straight masculine nose, closed lips, and jawline to **~1.1–1.2 mm** on Front and 45°.
   - Lid-contour 3D eyelash refitting and center lip-seam sealing worked cleanly with zero floating lashes and zero double-lip ghosting.
2. **Automatic chromatic SSS & 4K SkinGen micro-pore baking:**
   - `compute_chromatic_sss_falloff` automatically shifted from Vela Marr's cool lavender falloff to warm crimson human subsurface scatter (`[0.924, 0.312, 0.202]`).
   - 4K front-lock projection preserved fine weathered detail (crow's feet, glabellar lines, forehead creases, skin pores, and short salt-and-pepper stubble).
3. **Cycles OptiX `AgX` look-dev recipe:**
   - The 7-light softbox rig, dual `Light Path` studio world, fitted charcoal crew-neck tee, and skin `Subsurface Weight = 0.20` / `Specular IOR Level = 0.32` transferred smoothly to deeply tanned human skin with only light shader grading (`skin_val = 0.905`, `skin_sat = 1.08`).
4. **32-bit Cycles View-Z depth pass:**
   - `ShaderNodeCameraData("View Z Depth") → Emission` with `view_transform = "Raw"` and 32-bit `OPEN_EXR` matched OpenCV `p_cam[:, 2]` within **`0.19–0.34 mm`** across all four views (`< 0.5 mm` spec).

---

## 2. What Broke & Root Causes (Why Vela Marr Hid These Issues)

### 2.1 `source_blend_path` Silently Ignores `phenotype`
- **Where:** `blender/build_base_hd.py` (lines 461–483)
- **Symptom:** After Stage 2 (`fit_face`), Rex had a ~100 mm slender female neck and ~3 cm low trapezius line (vs ~122 mm male neck and higher traps in the references), creating the largest silhouette mismatch across all four parity views.
- **Root Cause:** When `source_blend_path` is set (`spikes/humanoid-a/body.blend`, which is Vela Marr's female base mesh), `build_base_hd.py` opens the `.blend` directly and bypasses MPFB2 phenotype deserialization (`gender`, `age`, `muscle`, `weight`, `height`). Because `fit_face` only moves vertices with `head_weight > 0`, the neck and shoulders stay locked to Vela's female proportions.
- **What Worked:** Symmetric frontal-plane 2D non-rigid silhouette ICP on `1 - head_weight` vertices + proportional neck-depth scaling + joint retargeting (`out/rexThorbo_bald/_scripts/10_fit_neck_shoulders.py`), plus raising `head_weight` on the exposed neck above the reference collar so photos project cleanly onto the neck instead of falling back to flat body fill.

### 2.2 Heuristic Ingest Segmentation Fails on Beards, Neck Stubble & Shaded Ears
- **Where:** `src/moppet/stages/ingest.py` (`_try_sam2_segment` stub + `_segment_heuristic`, lines 96–261)
- **Symptom:** Dark ash-brown beard/neck stubble and shaded ears were labeled as `hair.png`, while wispy forehead hairs fell inside `skin.png`. Because `bake_skin_pbr.py` masks out `hair.png` plus a `9–23 px` dilation, Rex's jaw beard, neck skin, and ears were partially erased and surrounded by dark halos.
- **Root Cause:** `_try_sam2_segment` currently returns `None`; the Lab-chroma heuristic assumes everything outside the face oval that diverges from bright cheek Lab is scalp hair (true for clean-shaven Vela Marr, false for a bearded subject).
- **What Worked:** A geometry-guided second mask pass after `fit_face` (`out/rexThorbo_bald/_scripts/09_refine_masks.py`): using the fitted 3D mesh rasterized through each solved camera to classify pixels below the mid-ear line / front of ear / anterior neck as skin regardless of beard color, clip anything `> 25 mm` above forehead landmark 10 as non-skin, and strip hair-colored forehead wisps via a Lab log-likelihood ratio.

### 2.3 Iris Pupil Detection Breaks When Catchlights Sit Inside the Pupil
- **Where:** `src/moppet/stages/bake_skin_pbr.py` (`extract_deglared_iris`, lines 553–610)
- **Symptom:** Pass 1 `iris_albedo.png` cropped off-center into the upper eyelid, pulling red eyelid skin into the iris texture.
- **Root Cause:** On `06-04-left-eye.png`, a bright white studio catchlight inside the pupil fragmented the dark `< 28` pupil threshold, causing the connected-component scorer to pick dark upper-lash shadow instead of the true pupil center.
- **What Worked:** Explicitly detecting/filling interior catchlights or locating the outer limbal/iris circle robustly before cropping produced a crisp, centered blue-green iris with golden central heterochromia and clean limbal ring.

### 2.4 Hardcoded 90° Canonical Profile Camera Fails on Non-90° Reference Profiles
- **Where:** `src/moppet/stages/refine_face.py` (lines 1067–1148, 1570–1611)
- **Symptom:** In Pass 1, `03-03-head-profile.png` showed doubled ears, hair projected onto the temple, and a misaligned jaw/beard on the neck.
- **Root Cause:** `03-03-head-profile.png` is closer to a **~54° yaw** view with ~5° roll (flagged in `pack.json`), over a front-facing torso (`-41°` torso yaw). `refine_face.py` skips PnP for any view classified `profile_*` and forces a canonical 90° zero-roll camera; meanwhile, naive full-478 landmark PnP drifts because MediaPipe hallucinates far-side occluded landmarks.
- **What Worked:** Silhouette-orbit + near-side-landmark camera optimization (`out/rexThorbo_bald/_scripts/08_solve_profile_cam.py`), jointly matching exposed forehead–nose–lip–chin silhouette contours and visible near-side landmarks across `(yaw, elevation, roll, distance, shift)`, paired with render-time torso yaw (`-41°`) for the Profile QA render (`fg_iou` jumped from `0.7536` → `0.9836`).

### 2.5 Bald-Head UV Albedo Blending & De-Lighting Pitfalls
- **Where:** `src/moppet/stages/bake_skin_pbr.py` and post-bake finish (`out/rexThorbo_bald/_scripts/14_finish_albedo.py`)
- **Symptoms Observed During Iteration:**
  1. **Jagged temple cutout seams & oval "band-aid" patch across the throat:** Caused by `INTER_NEAREST` upsampling of 512/1024px masks to 4K (`8×8` pixel staircases), a discontinuous `np.where(core, np.clip(blur*1.35 - 0.15, 0, 1), 0)` cliff (`0.525 → 0.0` step), a discontinuous `np.where(alpha >= 1.0, 0.0, dom)` switch, and an overly aggressive downward-normal `down_s` mask (`nz < -0.42`, dilated 5×5) that carved holes straight into the front chin beard and anterior throat.
  2. **Directional key-light shadow baked into albedo:** `03-01-head-front.png` is strongly lit from camera-left; after ratio de-lighting, subject-left still baked ~9 L* darker/redder than subject-right, while the grazing ear tragus baked chalk-pale.
  3. **Flat single-color bald scalp:** Fine when covered by GaussianHair on Vela Marr, but reads like a plastic mannequin cap on a genuinely bald head.
  4. **Nape UV-island dashes & detail-boost seam ringing:** Uncovered base-texture edge dashes survived on the back of the neck when `dom` tapered too early, and high-frequency detail boosting sharpened transition boundaries unless weighted by smooth interior `w_om²`.
- **What Worked (Final C1-Continuous Albedo Finish):**
  - Replace all hard mask clips with **C1 smoothstep `distanceTransform` ramps** (`22 px` around chin beard to keep full grey-flecked chin hairs, `44 px` along jaw/neck, `92 px` across forehead/temples) and bilinearly smoothed 4K masks.
  - Restrict `down_s` strictly to deeply downward-facing submental underside (`nz < -0.66`, strictly behind `y_chin + 14 mm`, strictly above `z_chin - 20 mm`, no dilation) so front chin beard and anterior throat stay 100% photographic.
  - Bilateral low-pass symmetry de-shadowing (plus a fine-scale pass on the left upper cheek handoff), targeted 4K ear/tragus pale specular capping, and 3D mirror-folded clear-skin scalp interpolation with radial-spectrum forehead skin mottle + back-reference nape chroma.

### 2.6 Tooling, Performance & QA Gotchas
1. **CPU `rasterize_zbuffer_np` grid search is too slow for camera calibration:** Running ~2,800 full 53k-vert CPU rasterizations for back-camera calibration took **95 minutes**. Subsampling the mesh or using OpenCV triangle fill / GPU rasterization reduces this to a few seconds.
2. **OpenCV `cv2.putText` double-letter bug on outlines:** In OpenCV 5.1, calling `cv2.putText(..., FONT_HERSHEY_SIMPLEX, thickness=4)` followed by `thickness=1` uses different glyph advance widths, causing progressively offset shadow letters (`Frontt`, `1.04mmm`) and broken `°` glyphs. Switching to PIL `ImageDraw` with TrueType (`arial.ttf`) fixed label clarity immediately.
3. **Lab ΔE interpretation on bearded characters:** Per-pixel Lab ΔE inside `skin.png` (`8.5–10.9`) is dominated by individual grey/brown whisker phase mismatch, even when skin color is dead-on. Reporting **both** `skin_dE_medians` (`0.51–0.95`, true tone parity) and low-pass / per-pixel ΔE avoids false negatives and over-grading.
4. **Light-basis fitting:** Rendering one scene-linear Cycles pass per softbox + exporting Blender's `AgX` LUT (`13_fit_lights.py`) makes studio light calibration deterministic and fast instead of manual trial-and-error.
5. **Concurrent directory isolation:** Two sessions writing to the same `out/<character>` folder will race on `00_ingest`, `02_face`, and `03_skin`. Always isolate A/B or parallel runs in distinct output directories.

---

## 3. Recommended Upstream Backlog for Core `moppet`

| Priority | Target Module | Change | Reference Prototype |
|---|---|---|---|
| **P0** | `blender/build_base_hd.py` + `refine_face.py` | Support male/female seed `.blend`s (or apply `phenotype` deltas) and add symmetric frontal-plane neck/trapezius silhouette ICP + bone retargeting when `source_blend_path` is used. | `out/rexThorbo_bald/_scripts/10_fit_neck_shoulders.py` |
| **P0** | `src/moppet/stages/ingest.py` / `bake_skin_pbr.py` | Add geometry-guided post-`fit_face` skin/hair mask refinement (protects beards, jaw stubble, ears, and anterior neck; removes forehead wisps) — or wire real SAM2 checkpoints into `_try_sam2_segment`. | `out/rexThorbo_bald/_scripts/09_refine_masks.py` |
| **P0** | `src/moppet/stages/bake_skin_pbr.py` | Harden `extract_deglared_iris` against bright specular catchlights inside the pupil (catchlight fill or outer-limbus circle fit before pupil centroiding). | `out/rexThorbo_bald/03_skin/iris_albedo.png` |
| **P1** | `src/moppet/stages/refine_face.py` | Replace hardcoded 90° canonical `profile_*` cameras with silhouette-orbit + near-side-landmark camera solving (`yaw`, `elev`, `roll`, `t`) whenever MediaPipe detects near-side features. | `out/rexThorbo_bald/_scripts/08_solve_profile_cam.py` |
| **P1** | `src/moppet/stages/bake_skin_pbr.py` | Integrate C1 `distanceTransform` UV blending, bilateral low-pass de-shadowing, ear/tragus pale highlight capping, and forehead-spectrum scalp mottle for bald-head-ready 4K albedos. | `out/rexThorbo_bald/_scripts/14_finish_albedo.py` |
| **P2** | Back-cam calibration & QA sheets | Accelerate back-cam silhouette IoU search (subsampled/OpenCV/GPU raster) and use PIL TrueType text + dual `skin_dE_medians` / low-pass ΔE reporting in QA sheets. | `out/rexThorbo_bald/_scripts/02_calibrate_back_cam.py`, `04_qa_parity_sheet.py` |

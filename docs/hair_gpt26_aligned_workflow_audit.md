# Audit Writeup: Pixel-Locked `gpt-image-2.6` Hair-Only Reference Transfer & 6-View Hair Engine v3 Workflow

**Date:** 2026-12-11  
**Character Validated:** Vela Marr (`vela_marr_bald_v2_test` ear-aligned base -> `vela_iter7b_gpt26`)  
**Target Repo:** `C:\Users\Public\Documents\Github\model-workflow\moppet`  
**Python Environment:** `C:\Users\Public\Documents\Github\model-workflow\moppet\.venv\Scripts\python.exe` (PyTorch + CUDA on RTX 4090)  
**Blender Runtime:** `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe` (Cycles OptiX GPU + C++ `libAlembic`)  
**Unit Test Status:** `176/176` full suite baseline verified; targeted Hair v3 + superellipse/ear/beard suites **`10/10 passed in 4.96s`** after code change.

---

## 1. Executive Summary & Root-Cause Diagnosis

Prior Hair Engine v3 runs (`vela_iter5`, `vela_iter6b`) reconstructed Vela Marr's hair directly from the 5 original AI-generated turnaround images (`03-01` through `03-05`). Even after bilateral ear-alignment on the bare 3D head (`out/hair_v2_vela/00_base/skin_baked_ear_aligned.blend`), three structural failure modes persisted:

1. **Inter-View Turnaround Ear Parallax (`step0_report.json` evidence):**
   - Original turnaround references disagreed on vertical ear placement by **`+20 px` downward** on `03-02` (45°) & `03-03` (Profile) vs **`-12 px` to `-18 px` upward** on `03-01` (Front), `03-04` (3/4 Back), and `03-05` (Back), with a **`95.6 px`** residual on ear landmark `234` in `03-03`.
   - This forced `refined_masks_v2` to carve an ear-veto gap directly above the 3D ear, leaving a visible bare-blue wedge above Vela's right ear (`-90°`).
2. **Unobserved Left-Profile Hemisphere (`+90°`):**
   - All three original lateral views (`03-02`, `03-03`, `03-04`) observed Vela's anatomical right side (`-X`). With zero lateral supervision on her anatomical left (`+X`), 360° turntables showed a bare-blue bald spot above her left ear and temple.
3. **Hidden Cranium-Width / Ear-Pinna Extraction Bug (`32` vs `2,502` ear vertices):**
   - In `out/hair_v2_vela/00_base/face_fitted_ear_aligned.npz`, `head_weight > 0.35` spilled down onto the upper shoulders (`z = 1.4025 m`, `|x| = 0.1179 m`), inflating the cranial bounding half-width `ext[0]` from `8.62 cm` to `11.79 cm`.
   - Consequently, `extract_topological_ear_pinna` (`axn > 0.72`) captured only **`30–32` vertices** at the outer helix tip instead of the true **`2,502`-vertex** bilateral ear pinnae, while multi-view voting against the misaligned masks erased scalp follicles right above the ears (creating a U-shaped bald crater in `canonical_scalp.npz`).

**Workflow Solution:** Render calibrated bald 3D turnaround views (including a sagittally mirrored 6th Left-Profile view) -> synthesize Vela's reference haircut directly onto the exact bald 3D renders via **`gpt-image-2.6-sunburst`** -> sub-pixel similarity-lock each generated image back onto its calibrated bare render -> require **explicit human visual approval** -> extract surgical bare-vs-GPT difference-matted hair/skin masks & cranium-clamped `2,502`-ear-vert canonical scalp -> reconstruct Tracks 1, 2, and 3 across all 6 views with Hair Engine v3.

---

## 2. Audit Scope, Clean-Room MIT Compliance & Protected Boundaries

| Audit Check | Status | Verification Evidence |
| :--- | :---: | :--- |
| **Clean-Room MIT Codebase** | PASS | Zero imports from `research_refs/`; zero NC checkpoints/PCA weights; zero Qwen-Image 2.1 usage; zero character-name hardcoding branches in `src/moppet/hair/`. |
| **External Model Usage Boundary** | PASS | OpenAI `gpt-image-2.6-sunburst` (commercial API) is used strictly offline to produce 2D **hair-only reference images** for geometric fitting — zero external neural weights or video frames are distilled into Moppet MIT weights. |
| **Protected Baselines Untouched** | PASS | `out/vela_marr_bald_v2_test/`, `out/hair_v2_vela/00_base/`, `out/rexThorbo_bald/`, `web/moppet-materials.js`, and `eval/thresholds.yaml` were read-only and never mutated. All new outputs live isolated under `out/hair_v3_engine/vela_gpt26_hair_refs/` and `out/hair_v3_engine/vela_iter7*_gpt26/`. |
| **`rea` Workspace Cleanliness** | PASS | `git -C C:\Users\Public\Documents\Github\rea status --short` returned empty (exit 0). |
| **UE5 Groom `.abc` C++ Readback** | PASS | `vela_iter7b_gpt26_ue5_groom.abc` (`59.97 MB`) imported cleanly into Blender 5.3 C++ `libAlembic` in **`47.59 ms`** with all `2,048` `Guides` (`32,768` pts) and `125,000` `RenderStrands` (`2,000,000` pts) intact. |
| **Human Approval Gate Enforced** | PASS | Stage 4 hair fitting was halted after generating and locking the 6 GPT-2.6 views until the user explicitly inspected the 4×6 & 2× ear sheets and replied `approved.`. |

---

## 3. End-to-End 6-Stage Workflow Architecture

```
Untouched Ear-Aligned Bare .blend (00_base)
   │
   ├─► [Stage A] Stage 5 calibrated bare views + render sagittally mirrored 6th Left-Profile view (03-06)
   │              (7-light AgX studio rig + 32-bit float View-Z depth buffers, 768x768)
   │
   ├─► [Stage B] Send (bare_view.png, matching_ref.png) pairs -> OpenAI `gpt-image-2.6-sunburst` (`/v1/images/edits`)
   │              (1024x1024, quality=high; explicit pixel-lock + dense temple-to-ear-rim coverage prompt)
   │
   ├─► [Stage C] Sub-pixel 4-DoF Similarity Lock (tx, ty, scale, rot) onto bare renders
   │              (anchored strictly on exposed face/ears/neck/collar; fixes ~25-30px upward recentering drift!)
   │
   ├─► [Stage D] MANDATORY HUMAN APPROVAL GATE
   │              Inspect 4x6 sheet (Bare / Orig Ref / GPT-2.6 / 50% Overlay) + 2x Ear Close-Up sheet
   │
   ├─► [Stage E] Chromatic Bare-vs-GPT Difference Matting + Cranium-Clamped Ear/Scalp Extraction
   │              (0 pinholes, 0 neck/shoulder slivers, 2,502 ear pinna verts, 1,796 ear-hugging scalp verts)
   │
   └─► [Stage F] 6-View Hair Engine v3 Reconstruction (Iter 7 -> Iter 7b)
                  • Track 1: 125K 16-bounce Light-Linked Cycles + Recessed Root Cap + UE5 Groom `.abc`
                  • Track 2: 125K Cylindrical 3DGS (`.ply` + `.npz`)
                  • Track 3: 64K Bishop-Coupled Real-Time 3DGS (`.cbhair` v2 + ADMM physics @ 24.15 FPS)
                  • 4 Novel 360° Cycles Honesty Checks (-90°, +45°, +90°, unseen +135°)
```

### Stage A — 6-View Bare Input Preparation & Mirrored Left Profile
- **Script:** [prep_vela_6view_bare.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/scripts/prep_vela_6view_bare.py)
- **Non-destructive copy:** Copies the 5 ear-aligned bare studio renders and View-Z depths from `out/hair_v2_vela/00_base/studio_bald/` into `out/hair_v3_engine/vela_gpt26_hair_refs/bare_inputs/`.
- **Exact sagittal X-mirror camera (`03-06-left-profile-head`):** Mirrors `03-03-profile-head` (`C_R = [-0.8087, -0.4110, 1.5422]`) across `x = head_center[0]` to `C_L = [+0.8087, -0.4110, 1.5422]` via `R_L = D_flip @ R_R @ S` (`S = D_flip = diag(-1, 1, 1)`, preserving right-handed `det(R_L) = +1.0`), paired with mirrored `torso_yaw_deg = +48.2°` and auto-mirrored studio lights via `blender/render_studio_bare_cams.py` (`768×768`, `64` samples).
- **Artifact:** [cameras_6view.json](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/cameras_6view.json)

### Stage B — `gpt-image-2.6-sunburst` Hair-Only Transfer
- **Script:** [run_vela_gpt26_hair_transfer.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/scripts/run_vela_gpt26_hair_transfer.py)
- **Endpoint & Parameters:** `POST https://api.openai.com/v1/images/edits` with multipart `image[]`, `model="gpt-image-2.6-sunburst"`, `size="1024x1024"`, `quality="high"`. *(API audit note: `gpt-image-2.6-sunburst` returns HTTP 400 on `input_fidelity`, so it is omitted.)*
- **Reference Pairing:**
  - `03-01` .. `03-05`: `(bare_<view>.png, original_ref_<view>.png)`
  - `03-06-left-profile-head`: `(bare_03-06-left-profile-head.png, ref_03-03-profile-head.png, ref_03-01-front-head.png)` so texture/length match `03-03` while her anatomical **left deep side-part** matches `03-01`.
- **Execution:** Pilot verified on `03-03` (`39.9 s`), followed by 5 parallel workers (`41.4 s` wall-clock). Report: [gpt26_transfer_report.json](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/gpt26_transfer_report.json).

### Stage C — Sub-Pixel 4-DoF Similarity Registration (Critical Catch)
- **Script:** [align_vela_gpt26_to_bare.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/scripts/align_vela_gpt26_to_bare.py)
- **Why required:** Visual inspection of the raw 50% overlays caught that `gpt-image-2.6-sunburst` subtly recentered the added hair mass upward by **`25.5–29.7 px`** (at `768px`) on the 3 profile/3/4-back views. Feeding unaligned outputs into calibrated 3D multi-view sculpting would re-introduce ear alignment error.
- **Method:** Coarse-to-fine (`256px -> 512px`) Powell optimization of 4-DoF similarity `(tx, ty, scale, rot_deg)` minimizing interior Sobel gradient + luminance + silhouette spill loss strictly over the **exposed non-hair face/ears/neck/collar**, then Lanczos-4 warping the `1024×1024` output with flat corner-sampled background fill.
- **Verified Alignment Results ([gpt26_alignment_report.json](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/gpt26_alignment_report.json)):**

| View | `tx (px @ 768)` | `ty (px @ 768)` | `scale` | `rot (deg)` | Exposed Skin MAE (Before -> After) | Exposed Edge Corr `r` (Before -> After) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `03-01-front-head` | `+0.89` | `+1.88` | `1.0019` | `-0.70°` | `9.67 -> 9.65` | `0.471 -> 0.508` |
| `03-02-45-degree-head` | `+6.81` | `+5.02` | `1.0130` | `-0.06°` | `9.30 -> 8.17` | `0.276 -> 0.538` |
| `03-03-profile-head` | `+0.45` | **`+25.53`** | `1.0200` | `-0.02°` | **`11.15 -> 7.58`** | **`0.164 -> 0.408`** |
| `03-04-3-quartes-back-head` | `+5.01` | **`+28.29`** | `0.9801` | `-0.36°` | `8.60 -> 8.34` | `0.281 -> 0.381` |
| `03-05-back-head` | `+6.89` | `-7.50` | `1.0199` | `-0.01°` | `10.51 -> 10.28` | `0.516 -> 0.531` |
| `03-06-left-profile-head` | `+2.01` | **`+29.69`** | `0.9982` | `-0.08°` | **`11.16 -> 7.83`** | **`0.217 -> 0.404`** |

### Stage D — Human Visual Approval Gate
- **Script:** [build_vela_gpt26_approval_sheet.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/scripts/build_vela_gpt26_approval_sheet.py)
- **Sheets inspected & approved by user:**
  - [vela_gpt26_approval_sheet.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/vela_gpt26_approval_sheet.png) (4×6: Bare 3D / Original Ref / Aligned GPT-2.6 / 50% Overlay)
  - [vela_gpt26_ear_closeup_sheet.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/vela_gpt26_ear_closeup_sheet.png) (2× zoom on all 6 ear angles confirming zero ghosting and dense hair right to the top helix rim)

### Stage E — Difference Matting & Cranium-Clamped Ear/Scalp Extraction
- **Script:** [01_extract_masks_and_scalp_6view.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/01_extract_masks_and_scalp_6view.py)
- **Difference Matting:** Because every view has an exact pixel-locked `(bare_rgb, bare_depth, gpt26_aligned_rgb)` triplet, hair and exposed skin are separated via chromatic/Lab difference matting (`g_lab.b* > 127.0` + `diff_bg_rgb > 14.0` to reject cool neck/shoulder edge slivers, `binary_fill_holes` + `15×15` closing strictly excluding exposed blue skin & visible 3D ears to eliminate dark-root crown pinholes).
  - *Audit portability note:* The current Lab `b*`/`B-R` thresholds leverage Vela's strong blue-skin vs blonde-hair chroma separation; generalizing to natural human skin tones (e.g., Rex Thorbo) should combine `||gpt26 - bare||` with a learned/matte alpha edge refiner or skin-chroma GMM sampled directly from `bare_<view>.png`.
- **Cranium-Clamped Ear & Scalp Extraction:** Passing `hw_cran = np.where(verts[:, 2] >= 1.475, hw, np.minimum(hw, 0.30))` to `extract_topological_ear_pinna` and `build_canonical_scalp_map(..., spline_params={"supra_ear_margin_zn": 0.004, "retro_ear_gap_yn": 0.010})` restored:
  - `ear_pinna_verts`: **`32 -> 2,502`** (full bilateral ears, zero cheek/parietal spill)
  - `canonical_scalp_gpt26.npz`: **`1,796` verts / `3,406` faces / `618.33 cm²`**, hugging flush to the top and rear crease of both ears with zero ear overlap.
- **Visual Proof:** [vela_gpt26_masks_and_scalp_proof.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/vela_gpt26_masks_and_scalp_proof.png)

### Stage F — 6-View Hair Engine v3 Reconstruction (`Iter 7 -> Iter 7b`)
- **Initial 6-View Run (`Iter 7`):** [04e_run_vela_v3_iter7_gpt26_6view.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela/04e_run_vela_v3_iter7_gpt26_6view.py)
  - Immediately eliminated the bald spots on both ears (`03-03 = 0.970`, `03-04 = 0.963` with skin bleed dropping `71.6% -> 1.33%`, `03-06 = 0.954`), **but** visual QA caught two regressions:
    1. `01 Front` & `02 45°` side-bob curtains pinched inward (`0.880 -> 0.678` during Track 2) because `build_multiview_hair_volume_v3`'s hardcoded 1-view miss budget (`in_bg_air < 2`) was tuned for 4 views and over-carved 6-view hulls (`156K -> 87K` voxels), compounded by full-ear repulsion (`1,895` pts) and 4 rear/side views outvoting Front/45°.
    2. Track 1 Cycles blonde over-brightened past `c_scale`'s `0.42` floor (`Hair ΔE = 7.87`) due to `32` bounces + `gamma_inv = 0.84` + boosted lights, and the `+0.35 mm` root cap peeked slightly at the crown part.
- **Targeted Fix Run (`Iter 7b`):** [04f_run_vela_v3_iter7b_gpt26_1to1.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela/04f_run_vela_v3_iter7b_gpt26_1to1.py)
  - Upgraded `build_multiview_hair_volume_v3` with proportional 6-view miss tolerance (`max_miss = 2 if len(views) >= 6 else 1`, hull recovered `87K -> 124.4K` voxels, 6-view recall ceiling `01=0.939, 02=0.964, 03=1.000, 04=0.997, 05=0.993, 06=1.000`).
  - Restricted ear repulsion to strictly anterior-facing ear vertices (`vn_y < -0.15`, `d_e < 2.4 mm`, weight `1200`), balanced 6-view Track 2 weights (`Front 1.80×, 45° 1.45×, Back 1.35×`), relaxed `l_air` (`4.2`), raised `l_recall` (`0.85`) and `MAX_MICRO` (`2.4 cm`).
  - Switched Track 1 Cycles to `16` bounces, `gamma_inv_cycles = 1.0`, calm overhead light (`top = 0.72`), 4-step calibration (`c_scale` floor `0.22`), recessed root cap (`offset_m = -0.0005`), and `0.215 -> 0.088 mm` tapered strands.

---

## 4. Production Code Changes (Code Audit Diff Scope)

Only **one** core library file under `src/moppet/` was modified during this workflow:

- **[src/moppet/hair/hair_engine_v3.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/src/moppet/hair/hair_engine_v3.py#L246-L253)** (`build_multiview_hair_volume_v3`, `+6/-4` lines):
  ```python
  max_miss = 2 if len(views) >= 6 else 1
  req = np.where(vis_cnt >= max_miss + 2, vis_cnt - max_miss, np.where(vis_cnt >= 3, vis_cnt - 1, np.maximum(1, vis_cnt)))
  occ_hull = (vis_cnt > 0) & (in_tight >= req) & (in_bg_air <= max_miss) & (~hard_veto)
  ```
  *Backwards compatibility:* For `<= 5` views, behavior is 100% identical to `Iter 5` (`max_miss = 1`). All 10 targeted unit tests pass.

All workflow scripts are archived self-contained under `out/hair_v3_engine/vela_gpt26_hair_refs/` and `out/hair_v3_engine/vela/`:
- [prep_vela_6view_bare.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/scripts/prep_vela_6view_bare.py)
- [run_vela_gpt26_hair_transfer.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/scripts/run_vela_gpt26_hair_transfer.py)
- [align_vela_gpt26_to_bare.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/scripts/align_vela_gpt26_to_bare.py)
- [build_vela_gpt26_approval_sheet.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/scripts/build_vela_gpt26_approval_sheet.py)
- [01_extract_masks_and_scalp_6view.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/01_extract_masks_and_scalp_6view.py)
- [04e_run_vela_v3_iter7_gpt26_6view.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela/04e_run_vela_v3_iter7_gpt26_6view.py)
- [04f_run_vela_v3_iter7b_gpt26_1to1.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela/04f_run_vela_v3_iter7b_gpt26_1to1.py)

---

## 5. Verified Quantitative Progression (`Iter 5 -> Iter 7 -> Iter 7b`)

> **Important Eval Scope Note for Auditors:** `Iter 5` was evaluated against the original 5 AI turnaround refs (4 train + `03-04` held out). `Iter 7` & `Iter 7b` are evaluated against the 6 pixel-locked GPT-2.6 hair-on-model refs (all 6 trained; 4 unseen 360° angles `-90°/+45°/+90°/+135°` inspected visually).

### Summary Comparison Across Runs

| Run & Track | Views Evaluated | Mean Hair IoU | `03-01` Front IoU | `03-02` 45° IoU | `03-03` Prof R IoU | `03-04` 3/4 Back IoU (Skin Bleed) | `03-05` Back IoU (Skin Bleed) | `03-06` Prof L IoU | Mean Hair `ΔE` | `PSNR_hair` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Iter 5 — Track 1 Cycles** | Train4 + HO `03-04` | 0.840 *(T4)* | 0.820 | 0.747 | 0.948 | 0.767 (**`66.77%`**) | 0.845 (`0.46%`) | *N/A* | 4.45 | 17.07 dB |
| **Iter 5 — Track 2 3DGS** | Train4 + HO `03-04` | 0.884 *(T4)* | 0.886 | 0.853 | 0.972 | 0.740 (**`71.64%`**) | 0.826 (`0.46%`) | *N/A* | 0.64 | 24.73 dB |
| **Iter 7 — Track 1 Cycles** | All 6 GPT-2.6 | 0.830 | 0.610 | 0.714 | 0.917 | 0.950 (`1.05%`) | 0.876 (`12.50%`) | 0.913 | 7.87 | 16.55 dB |
| **Iter 7 — Track 2 3DGS** | All 6 GPT-2.6 | 0.870 | 0.678 | 0.790 | 0.970 | 0.963 (`1.33%`) | 0.868 (`12.78%`) | 0.954 | 0.66 | 24.94 dB |
| **Iter 7b — Track 1 Cycles** | All 6 GPT-2.6 | **0.859** | 0.746 | 0.813 | **0.925** | **0.942** (**`1.03%`**) | 0.799 (`13.09%`) | **0.926** | **4.07** | 17.05 dB |
| **Iter 7b — Track 2 3DGS** | All 6 GPT-2.6 | **0.891** | 0.824 | **0.876** | **0.971** | **0.943** (**`1.41%`**) | 0.785 (`13.09%`) | **0.947** | **0.88** | **24.46 dB** |
| **Iter 7b — Track 3 Bishop** | All 6 GPT-2.6 | **0.890** | 0.813 | **0.876** | **0.972** | **0.944** (**`1.34%`**) | 0.788 (`13.09%`) | **0.947** | **0.97** | 23.64 dB |

### Iter 7b Asset & Physics Audit Metrics ([vela_iter7b_gpt26_report.json](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_iter7b_gpt26/vela_iter7b_gpt26_report.json))
- **Track 1 Cycles Blend:** [vela_iter7b_gpt26_track1_cycles.blend](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_iter7b_gpt26/02_track1_cycles/vela_iter7b_gpt26_track1_cycles.blend) (`125,000` strands, `0.0 mm` root drift, `0.0192%` skull penetration)
- **UE5 Groom Alembic:** [vela_iter7b_gpt26_ue5_groom.abc](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_iter7b_gpt26/vela_iter7b_gpt26_ue5_groom.abc) (`59.97 MB`, Ogawa v1, `2,048` guides + `125,000` render strands, Blender C++ `libAlembic` verified in `47.59 ms`)
- **Track 2 3DGS PLY:** [vela_iter7b_gpt26_track2_gaussianhair.ply](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_iter7b_gpt26/03_track2_gaussianhair/vela_iter7b_gpt26_track2_gaussianhair.ply) (`1,875,000` cylindrical Gaussians, `127.5 MB`)
- **Track 3 Unified `.cbhair` v2:** [vela_iter7b_gpt26_unified.cbhair](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_iter7b_gpt26/04_track3_hybrid/vela_iter7b_gpt26_unified.cbhair) (`122.92 KB`, **`24.15 FPS @ 768px`**)
- **ADMM Cosserat Physics Check:** `static_rest_sag_mean = 0.0145 mm`, `static_rest_sag_max = 0.3897 mm`, `mean_stretch_err = 0.0%`, `max_stretch_err = 0.0005%`, `root_drift = 0.0 mm`, `LSI = 0.958`.

---

## 6. Visual Inspection Checklist (Mandatory Audit Artifacts)

Auditors should visually open and scrutinize every sheet below (never rely solely on scalar IoU):

1. **GPT-2.6 Alignment & Approval Sheet:** [vela_gpt26_approval_sheet.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/vela_gpt26_approval_sheet.png) — verify Row 4 (`50% Overlay`) shows zero double-vision ghosting on eyes, nose, lips, ears, neck, and collar across all 6 columns.
2. **GPT-2.6 Ear Close-Up Sheet:** [vela_gpt26_ear_closeup_sheet.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/vela_gpt26_ear_closeup_sheet.png) — verify hair hugs flush to the top rim of all 6 ear views.
3. **Masks & 3D Scalp Proof Sheet:** [vela_gpt26_masks_and_scalp_proof.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_gpt26_hair_refs/vela_gpt26_masks_and_scalp_proof.png) — verify zero pinholes, zero shoulder/neck slivers, full red ear exclusion (`2,502` verts), and zero green scalp gap above either ear.
4. **Iter 7b 4×6 Master Parity Sheet:** [vela_iter7b_gpt26_master_6view.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_iter7b_gpt26/vela_iter7b_gpt26_master_6view.png) — compare Track 1/2/3 silhouettes, side-part position (`+3.20 cm`), lower bob fullness, and blonde tone against Row 1.
5. **Iter 7b 2× Ear Parity Close-Ups:** [vela_iter7b_gpt26_ear_parity.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_iter7b_gpt26/vela_iter7b_gpt26_ear_parity.png) — verify zero bald spot above either ear in both Cycles and 3DGS.
6. **Iter 7b Novel 360° Cycles Honesty Strip:** [vela_iter7b_gpt26_novel_angles.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_iter7b_gpt26/vela_iter7b_gpt26_novel_angles.png) — inspect pure `-90°`, `+45°`, `+90°`, and unseen `+135°` views (specifically note the crown-part thinning defect documented in Section 7.1).

---

## 7. Honest Remaining Defects & Prioritized Audit Recommendations

1. **Defect 1 — Upper-Left Crown Part Thinning in Track 1 Novel `+90° / +135°` Views (`vela_iter7b_gpt26_novel_angles.png` Cols 3–4):**
   - *Cause:* Moving the under-scalp root cap from `+0.35 mm` (Iter 7) to `-0.50 mm` (Iter 7b) eliminated Iter 7's smooth beige crown patch, but tucked the cap *underneath* the bare scalp mesh, allowing a ~1.5 cm blue scalp patch to peek through behind the deep left side-part where parted strands diverge.
   - *Fix:* Place the root cap at `+0.12 mm` with procedural dark-root anisotropic strand-noise shading (not flat diffuse) **and/or** add a dense low-loft crown undercoat pass spanning `part_x ± 1.5 cm` so zero blue scalp shows from overhead/oblique angles.
2. **Defect 2 — `05 Back` Lower Nape Hem Overhang (`IoU = 0.785`, `skin_bleed = 13.09%`, `nonhair_bleed = 23.9%–27.1%`):**
   - *Cause:* In `05 Back` (`elev = -5.93°`), GPT-2.6's nape bob hem sits ~1 cm higher than the chin-length hems in `01 Front`, `03 Profile R`, `04 3/4 Back`, and `06 Profile L`, so 5 views outvote `05 Back`'s single nape cutoff (and because exposed lower neck area in `05 Back` is only `6.65%` of the frame, a 1 cm overhang equals `13%` skin bleed).
   - *Fix:* Enforce a smooth posterior-nape Z-floor (`y > head_center.y + 0.04`) matched to `05 Back`'s nape hem during guide sculpting and post-expansion tip polish, plus validate cross-view hem height consistency inside Stage D's approval QA script *before* approving the 6 GPT-2.6 refs.
3. **Defect 3 — Track 1 Cycles vs Track 2 Gap (`Mean6 IoU 0.859 vs 0.891`, `Hair ΔE 4.07 vs 0.88`, `01 Front 0.746 vs 0.824`):**
   - *Cause:* (a) `Track 1` kept `125,000/125,000` strands (`keep_m` did not prune any HALO clutter because `opac_logit` stayed above `0.28`), (b) Chiang `COLOR` parametrization still shifts slightly cooler/darker on `04 3/4 Back` (`ΔE 6.24`) and `05 Back` (`ΔE 6.12`), and (c) `01 Front`'s lower outer curtains taper slightly thinner in Cycles than 3DGS (`0.746` vs `0.824`).
   - *Fix:* Wire `MELANIN` + log-ratio `Tint` Cycles shader mode (per `HAIR_ENGINE_V3_HANDOFF.md` P1), add L1 sparsity on HALO `opac_logit` so clutter pruning activates, and increase lower-bob strand ribbon width slightly in Track 1.
4. **Defect 4 — Generalizing Stage E Difference Matting Beyond Blue-Skinned Characters:**
   - *Cause:* `01_extract_masks_and_scalp_6view.py` uses `b*`/`B-R` blue-skin chroma gates tailored to Vela Marr.
   - *Fix:* Before running this workflow on natural-skin characters (e.g., Rex Thorbo `rexThorbo_bald_clean_v5`), replace hard blue-skin thresholds with a character-agnostic foreground difference matte (`||gpt26 - bare||` + learned/GMM skin model sampled automatically from `bare_<view>.png` inside `bare_depth < 8.5`!).
5. **Defect 5 — Motion Retraining & UE 5.9 UI Import Pending:**
   - `HairMotionNetV2` (`vela_hair_motion_net_v2.pt`) is still trained on `Iter 5` guides and should be re-trained on `Iter 7b` (after Defect 1 & 2 polish) before regenerating the 360°/wind MP4s.
   - `vela_iter7b_gpt26_ue5_groom.abc` is verified in Blender 5.3 C++ `libAlembic` (`47.59 ms`), but still requires final UI import check inside Unreal Engine 5.9 (`C:\Users\user\Epic Games\UE_5.9`).

---

## 8. Audit Verification Commands

```powershell
# 1. Verify Hair Engine v3 + superellipse/ear/beard unit tests (10 passed in ~5s)
C:\Users\Public\Documents\Github\model-workflow\moppet\.venv\Scripts\python.exe -m pytest C:\Users\Public\Documents\Github\model-workflow\moppet\tests\unit\test_hair_v3_engine.py C:\Users\Public\Documents\Github\model-workflow\moppet\tests\unit\test_superellipse_ear_and_beard.py -q

# 2. Verify full Moppet unit suite (run outside sandbox if verifying Workbench mirror tests)
C:\Users\Public\Documents\Github\model-workflow\moppet\.venv\Scripts\python.exe -m pytest C:\Users\Public\Documents\Github\model-workflow\moppet\tests\unit -q

# 3. Verify Iter 7b UE5 Groom .abc loads cleanly in C++ libAlembic (2,048 Guides + 125,000 RenderStrands)
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-expr "import bpy; bpy.ops.wm.alembic_import(filepath=r'C:\Users\Public\Documents\Github\model-workflow\moppet\out\hair_v3_engine\vela_iter7b_gpt26\vela_iter7b_gpt26_ue5_groom.abc'); [print(o.name, len(o.data.curves), len(o.data.points)) for o in bpy.data.objects if o.type=='CURVES']"

# 4. Verify protected sibling repo remains clean
git -C C:\Users\Public\Documents\Github\rea status --short
```

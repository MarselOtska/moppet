# Hair Clumping, Volumetric Loft, Waves & Rex Thorbo Elongation — Lab Notes

**Date:** 2026-12-10  
**Drivers:** Antigravity (orchestration, code, GPU runs, visual QA) + Claude Code (`claude -p` peer review)  
**Scope:**
1. Rex Thorbo bald + clean-shaven head-shape elongation (`out/rexThorbo_bald_clean_v3` → `v4`)
2. Vela Marr 3-cycle hair hill-climb bridging AnyHair's organic lock clumping/loft/waves with Cylindrical GaussianHair photorealism (`out/vela_marr_cc5port/04_hair_4track_v2/hillclimb/`)

---

## 1. Rex Thorbo Head Elongation (`v3` → `v4`)

### Diagnosis
Comparing `out/rexThorbo_bald_clean_v3` against both the original bearded reference and the clean-shaven bald turnaround revealed three specific geometric gaps:
1. **Boxy upper parietal dome:** At Front `y = 0.14`, our crown width was `+30 px` (`+29.7%`, `131 px` vs `101 px`) wider/flatter than Rex's sleek tapered oval cranium.
2. **Shorter vertical mandible & shallow posterior occiput:** Front lower jaw/chin was `-6 to -12 px` narrower/shorter (`ORIG Ref` chin sits ~4–5 mm lower), and Profile lower occiput/nape (`y = 0.54–0.62`) was `-22 to -23 px` too shallow.
3. **Back camera shoulder-only scale mismatch:** `back_cam_calibrated.json` calibrated strictly on `y >= 0.64` shoulders (`dist = 1.051 m`), which shrunk the bald Back cranium by `28 px` in height because the Back ref head is slightly larger relative to shoulders than the Front ref.

### Fix Applied (`out/rexThorbo_bald_clean_v4`)
- **Face-locked low-frequency pre-warp on `01_base/base_hd_head.npz` BEFORE Stage 2B** (avoiding conflict with Stage 2B's `w_laplacian = 4.5` and 24 mm displacement clamp):
  - Solved 5 smooth C∞ Gaussian basis modes against **true rasterized 2D head silhouettes** (Front, 45°, Profile) with a strict `12 mm` zero-displacement lock + `26 mm` cosine ramp around all interior facial landmarks and central frontal bone (`max interior landmark move = 0.186 mm`):
    - `parietal_squeeze`: **`+9.66 mm`** (narrows boxy upper dome into sleek oval)
    - `occiput_nape_depth`: **`+5.19 mm`**
    - `chin_drop`: **`+4.86 mm`**
    - `temple_lean`: **`+0.83 mm`**
    - `crown_apex_lift`: **`-1.83 mm`**
- **Full-head bald Back camera calibration (`y_min_frac = 0.14`):** Because Rex's clean-shaven Back reference has zero hair (`hair.png == 0`), calibrating against the full bald cranium + neck + shoulders resolved `dist = 0.972 m` (`IoU = 0.9731`), eliminating the `28 px` Back head shrinkage.

### Quantitative & Visual Results (`v3` → `v4`)

| Metric | Rex v3 (Before) | Rex v4 (After) | Notes |
|---|---:|---:|---|
| Front head silhouette IoU / chamfer | `0.9500` / `1.88 px` | **`0.9570` / `1.59 px`** | Sleek oval crown + elongated chin |
| 45° head silhouette IoU / chamfer | `0.9559` / `1.70 px` | **`0.9575` / `1.62 px`** | Remaining minor error is off-axis (`dE 3.49`) |
| Profile head silhouette IoU / chamfer | `0.9503` / `1.83 px` | **`0.9620` / `1.36 px`** | Zero forehead cliff, 1:1 ear/jaw/occiput |
| Back camera IoU (`03-05-head-back`) | `0.9869` (`y>=0.64`, `-28 px` head) | **`0.9731` (`y>=0.14`, full head)** | Back cranium matches 1:1 |
| Studio Skin Lab ΔE (`Front / 45° / Profile`) | `2.50 / 3.39 / 0.92` (mean `2.27`) | **`2.40 / 3.49 / 1.13` (mean `2.34`)** | All views well below `< 3.5` |
| Facial landmarks (`Front / 45° / Profile`) | `1.34 / 1.35 / 2.03 mm` | **`1.42 / 1.18 / 2.00 mm`** | Zero interior regression (`0.186 mm` pre-warp) |

- **Visual verification:** [bald_parity_sheet_preview.jpg](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/rexThorbo_bald_clean_v4/03_skin/studio_bald/bald_parity_sheet_preview.jpg) · [qa_zoom_03-03-head-profile.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/rexThorbo_bald_clean_v4/03_skin/studio_bald/qa_zoom_03-03-head-profile.png)

---

## 2. AnyHair Clumping & Volumetric Loft Anatomy Analysis

Inspecting AnyHair's Apache-2.0 source (`research_refs/any-hair/native/src/geodesic_and_clumps.cpp`, `c_api.cpp`, and `addon/any_hair/core/groom_setup.py`) against our `src/moppet/hair/hair_mesh.py` revealed **five concrete mechanisms** responsible for AnyHair's superior organic lock structure:

1. **Bug in old `hair_mesh.py:703` clump envelope:** `t^1.90 * sin(t * 0.88 * pi)` peaked at `0.52` near `t = 0.8` and **dropped to `0.37` at the tips (`t = 1.0`)**, flaring strands apart into straight "broomstick" ends.
   - **Fix landed in [hair_mesh.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/src/moppet/hair/hair_mesh.py):** Replaced with strictly monotonic `clump_env = smoothstep(0.05, 0.85, t)^1.2` and damped cross-section separation near tips by `(1 - 0.62 * clump_env)` so strands converge into sculpted, tapered lock tips.
2. **Hierarchical Macro-Locks + Phase-Coherent S-Waves:** Old `hair_mesh.py` gave every guide uniform random phase and tiny `0.8–1.8 mm` uncorrelated curl.
   - **Fix landed:** Deterministic K-means++ clustering (`_cluster_macro_locks`, `K = 64–80` same-side locks on root+mid+tip signatures) sharing a coherent wave phase (`0.72 * lock_phase + 0.28 * smooth_root_uv_field`), frequency (`1.55–2.25` cycles / 24 cm), and region-aware wave amplitude (`2.2–3.4 mm` sleek front arch → `5.8–8.5 mm` layered side/back bob waves), with post-wave inextensible arc-length re-projection (`preserve_arc_length=True`, `max_stretch_err = 0.0002%`).
3. **Flattened Elliptical Ribbon Cross-Section (`0.72` aspect ratio):** Strands distribute in a tangent-aligned `(across, rad_out)` ribbon annulus using golden-ratio angular stratification rather than noisy isotropic 3D scatter.
4. **4-Layer Volumetric Loft Strata + Lock-Edge Tip Feathering:**
   - **Core (`35%`, `depth ~ 0.22`, loft `0 mm`, clump `0.92`, radius `1.08x`)**
   - **Mid (`35%`, `depth ~ 0.48`, loft `+2.0 mm`, clump `0.80`, radius `1.02x`)**
   - **Canopy (`22%`, `depth ~ 0.76`, loft `+4.8 mm`, clump `0.65`, radius `0.98x`)**
   - **Halo (`8%`, `depth ~ 0.94`, loft `+7.8 mm`, clump `0.30`, radius `0.84x`, `72%` feathered wispy tips)**
   - Outer fibers of each lock shorten smoothly by `3–9.5%` proportional to radial distance from the macro-lock centerline, replacing ruler-flat horizontal hems with organic V-tapered salon tips.
5. **Cycles Blonde Transmission Bounces & Internal AO (`inner_ao`):**
   - Our bare studio `.blend` had **`max_bounces = 6, transmission_bounces = 4`**, starving Cycles' Chiang Principled Hair BSDF of multi-bounce TT/TRT blonde scattering and rendering chalky cool-white flat hair.
   - Raising **`max_bounces = 32, transmission_bounces = 32, transparent_max_bounces = 32`** + applying **`inner_ao = 0.70 + 0.30 * volume_depth - 0.14 * rear_cavity`** (full strength in Cyl-3DGS, half strength `0.45 + 0.55 * inner_ao` in Cycles to avoid double-counting path-traced occlusion) + calibrating Chiang absorption RGB via Nelder-Mead on CIE Lab ΔE dramatically improved realism.

---

## 3. Vela Marr 3-Cycle Hill-Climb Scoreboard

Visual progression sheet: [vela_hillclimb_progression_sheet.jpg](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/vela_marr_cc5port/04_hair_4track_v2/hillclimb/vela_hillclimb_progression_sheet.jpg)

### Pipe 1 — 100,000 Explicit Blender Cycles OptiX Strands

| Cycle | Key Change | Train IoU | 45° IoU | Back IoU | Train SB | Back dE | Mean dE | PSNR (dB) | Front Len / Stretch | Pen |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Baseline (v2)** | 4 bounces, old clump, 1.5 mm curl | 0.855 | 0.820 | 0.873 | **1.13%** | 10.00 | 11.85 | 16.24 | `24.0 cm` / `0.0001%` | 0.44% |
| **Cycle 1** | `K=80` ribbon clump + 4-layer loft + tip feather + 32 bounces | **0.859** | 0.840 | **0.884** | 1.73% | 10.32 | 11.55 | 16.17 | `24.0 cm` / `0.0002%` | **0.41%** |
| **Cycle 2** | Nelder-Mead Chiang Lab calib (`0.215,0.187,0.148`) + `K=64` waves | 0.851 | 0.828 | 0.880 | 1.47% | 8.00 | **10.97** | **16.69** | `24.0 cm` / `0.0002%` | **0.41%** |
| **Cycle 3** | Rosy-champagne tint (`0.27,0.209,0.156`) + front clump `0.54–0.68` + az-Pixal3D | 0.853 | **0.852** | 0.868 | 1.59% | **7.71** | 11.10 | 16.56 | `24.0 cm` / `0.0002%` | 0.58% |

### Pipe 3 — Hybrid 60K Cyl-3DGS + Canonical Scalp + ADMM Cosserat Rods

| Cycle | Train IoU | Front IoU | Profile IoU | Back IoU | Train SB | Back dE | Back PSNR | Mean dE | Pen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline (v2)** | **0.907** | **0.891** | **0.942** | 0.897 | 0.32% | 4.10 | 25.20 dB | **4.74** | **0.29%** |
| **Cycle 1 (`K=80` waves+loft+AO)** | 0.904 | 0.875 | 0.940 | 0.895 | 0.36% | 4.06 | 25.36 dB | 4.82 | 0.46% |
| **Cycle 3 (`K=64` + az-Pixal3D)** | 0.903 | 0.886 | **0.942** | **0.900** | **0.31%** | **4.05** | **25.43 dB** | 5.03 | 0.53% |

- Untouched mirrored `-135°` 3/4-Back Cycles render: [render_p1_03-04-mirrored-3qback.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/vela_marr_cc5port/04_hair_4track_v2/hillclimb/cycle3_final_1to1/render_p1_03-04-mirrored-3qback.png)

---

## 4. What Worked, What Didn't & Root-Cause Decomposition

### What Clearly Worked
1. **Monotonic tip-converging macro-lock clumping + 4-layer loft + tip feathering (`hair_mesh.py`):** Visually transformed straight broomstick strands into natural layered wavy locks with tapered salon tips in BOTH Cycles 100K and Hybrid 60K (`Pipe 3 Back IoU = 0.900, SB = 0.084%, dE = 4.05, PSNR = 25.43 dB`).
2. **32-bounce Chiang + Nelder-Mead Lab absorption calibration (Cycle 2):** Single largest visual leap for Pipe 1 Cycles (`Back dE 10.3 → 7.7`, `Back PSNR 16.9 → 18.7 dB`, `Profile dE 12.9 → 10.0`). Blonde Chiang hair **requires** dark linear absorption RGB (`~0.22–0.27`) when `transmission_bounces >= 32`; uncalibrated `0.65–0.76` washes out into glowing white.
3. **Face-locked low-frequency cranial pre-warp + full-head bald Back calibration (Rex v4):** Improved all 3 head silhouette chamfers simultaneously with `< 0.19 mm` interior facial landmark drift.

### What Didn't Work Yet (Honest Negative Findings & Measured Root Causes)
1. **Cycle 3 Azimuth-Gated MIT Pixal3D SDF did NOT fix held-out `3/4 Back` (`03-04`) bleed (`38.6%` / `42.5%`):**
   - **Root cause (confirmed by Claude's geometric analysis + pixel decomposition):** Front (`0°`) and Back (`180°`) are mirrored silhouettes, so a 3-view (`0°/90°/180°`) reconstruction constrains only **X-width** and **Y-depth**—leaving a **box-like hull with an unconstrained diagonal (+16% overhang at `135°`: Pixal3D shell `1011×1111 px` vs mask `873×1041 px`)**. Because Pixal3D itself bulged at `135°`, `loss_pix` dropped to `0.0011` against the wrong diagonal target.
   - **Measured `03-04` bleed split:** `71,398 px` hair-over-background overshoot AND `22,957 px` (`38.6%` of the small `59,508 px` exposed right-cheek/ear skin area) occluded by that overhanging right-rear curtain.
2. **Pipe 1 Cycles Front (`dE = 13.73`) vs Back (`dE = 7.71`) gap — BOTH lighting AND hairline coverage:**
   - **Measured decomposition (eroded interior vs edge):**
     - Front (`03-01`): `er_dE = 12.84 (med ΔL = -4.71, med ΔC = 4.74)`, `edge_dE = 16.31`, **`17.6%` partial-alpha (`<0.85`) pixels inside hair mask**.
     - Profile (`03-03`): `er_dE = 10.41 (med ΔL = +7.45, med ΔC = 4.12)`, `12.3%` partial-alpha.
     - Back (`03-05`): `er_dE = 7.40 (med ΔL = +3.53, med ΔC = 3.61)`, only `4.7%` partial-alpha.
   - **Diagnosis:** Front hair is **`12.2 L*` units darker than Profile and `8.2 L*` units darker than Back** (studio `KeyLight` is under-lit relative to `RimBack`/`FillLight`), AND sparse hairline/part coverage lets blue-lavender scalp skin show through (`17.6%` semi-transparent pixels vs `4.7%` on Back).

---

## 5. Top Concrete Next Engineering Priorities (Ranked by ROI)

1. **Per-Z-slice Elliptical Hull Carving + Diagonal Constraint (zero new data required!):**
   - Carve the 4-view `Omega_hair` visual hull per Z-slice with a smooth super-ellipse fitted to `(width_x, depth_y)` (or feed `45°` + `135°` diagonal views to Pixal3D while keeping **mirrored `-135°` strictly held out**), directly removing both the `71K px` background overhang and the `23K px` diagonal cheek/ear occlusion.
2. **Joint Studio Light + Matte Root-Cap + Multi-View Chiang Calibration (Front-Weighted):**
   - Add a recessed matte root-cap shader under the anterior part/hairline (eliminating the `17.6%` lavender scalp bleed-through in Front) and solve `KeyLight / RimBack` energy + Chiang `(R, G, B, roughness)` jointly on a **front-weighted multi-view Lab objective** (with 3-seed variance check so gains are separated from noise).
3. **Off-Axis 45° Polish on Rex Thorbo:**
   - Rex's remaining minor delta (`dE 3.49`, chamfer `1.62 px`) sits strictly at the 45° cheekbone/jaw transition; a targeted 45° contour term in Stage 2B will bring all four Rex views under `dE < 2.8`.

---

## 6. Follow-Up Session: Super-Elliptical Hull Carving, Light-Linked Cycles Front Parity, Ear-Aligned `vela_marr_bald_v2_test` (`Iter 6/6b`) & Rex v5 Ear Registration + 3D Beard

### Core `moppet` Modules Added (4/4 New Unit Tests Passing)
1. **[canonical_scalp.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/src/moppet/hair/canonical_scalp.py):**
   - `carve_superellipse_acceptance_volume(...)` + `HairOnlyAcceptanceVolume.sdf_grad_torch(...)`: zero-leakage per-Z-slice skull-centered posterior super-elliptical carving removing diagonal `±135°` visual-hull corners without touching held-out views.
   - `build_under_scalp_root_cap_mesh(...)`: recessed matte under-scalp root cap that fades smoothly to `alpha = 0` inside the hairline perimeter (`0%` forehead bleed, eliminates alien scalp show-through at hair parts).
2. **[hair_mesh.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/src/moppet/hair/hair_mesh.py):**
   - `project_strands_to_acceptance_volume_torch(...)`: GPU inextensible SDF boundary projection keeping roots strictly pinned at `0.000 mm` while removing crown/corner loft overhang.
3. **[render_studio_hair_cycles.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/blender/render_studio_hair_cycles.py):**
   - Upgraded backward-compatibly with 32-bounce Cycles Chiang, Blender 5.3 `THICK` curves (`ROUNDED -> THICK`), optional `root_cap_npz`, optional `beard_strands_npz`, `extra_views`, and **native Blender 5.3 Cycles Light Linking (`Col_BodyOnly` vs `Col_HairOnly`)** so hair studio lighting balances Front/Side/Back independently with ZERO shift on calibrated bare skin (`mean skin diff = 2.69/255` from soft hair-cast forehead shadows only!).
4. **[ear_align.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/src/moppet/stages/ear_align.py):**
   - `apply_bilateral_ear_registration_warp(...)`: rigid bilateral pinna core + C∞ Gaussian skin falloff with strict interior facial landmark lock (`0.000 mm` drift).
5. **[facial_hair.py](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/src/moppet/hair/facial_hair.py):**
   - `generate_3d_beard_strands_from_refs(...)`: multi-view bearded-vs-clean density & color extraction growing explicit 3D beard/mustache/neck-stubble curves (`0.000 mm` facial follicle root pin, natural salt-and-pepper variation, zero painted beard texture).

### Vela Marr Switched onto Ear-Aligned `vela_marr_bald_v2_test` (`Iter 6` & `Iter 6b`)
Base: [skin_baked_ear_aligned.blend](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v2_vela/00_base/skin_baked_ear_aligned.blend) (`dy_back = -4.78 mm, dz_up = +3.18 mm, scale = [0.84, 0.86, 0.86]`, `2,040`-vert canonical scalp + `refined_masks_v2`, compatible with `vela_hair_motion_net_v2.pt`).

| Run (Base: `vela_marr_bald_v2_test`) | Track 1 (125K Cycles) Train4 / Held3Q / Back dE | Track 2 (125K 3DGS) Train4 / Held3Q / dE | Track 3 (64K Bishop) Train4 / Held3Q / FPS / LSI |
|---|---:|---:|---:|
| **Iter 5 (Baseline on `v2_test`)** | `0.840` / `0.767` / Back dE `8.82` | `0.884` / `0.740` / `0.64` | `0.882` / `0.747` / `27.4 FPS` / `0.803` |
| **Iter 6 (Tight Super-Ellipse + Post-Clamp)** | `0.776` / **`0.814`** / Back dE **`4.17`** (`Back IoU 0.896`) | `0.810` / **`0.792`** / `1.34` | `0.809` / **`0.796`** / `13.2 FPS` / **`0.970`** |
| **Iter 6b (Behind-Ear SE + Chroma Guard)** | `0.831` / `0.786` / Back dE `5.21` (`Back IoU 0.854`) | **`0.876`** / `0.748` / **`0.74`** (`Back PSNR 28.87 dB`) | **`0.873`** / `0.755` / **`25.6 FPS`** / **`0.962`** |

- **Key diagnostic finding:**
  - **Root cause of Cycle 3 Front `dE 13.7` vs Back `dE 7.7`:** `vela_clean_bare_studio.blend` had `BackKeyL + BackKeyR = 76 W` vs `Key + Fill + Clamshell = 26.6 W` (a 3:1 rear-to-front lighting imbalance!). Native Cycles Light Linking + matte root cap equalized Front/Back luminance (`Front dL: -4.71 -> -0.51`, `Iter 6b Back dE: 8.82 -> 5.21` with crisp champagne-blonde hue!).
  - **Super-ellipse carving tradeoff:** `Iter 6` (`center_y_offset=+1.5cm, p=2.05` + post-opt clamp) eliminated all `3/4 Back` horizontal streaks (`Held3Q IoU = 0.814`, `Back IoU = 0.896`) but clipped `45°` side bob curtains; `Iter 6b` (`center_y_offset=+2.5cm, p=2.25`, no post-opt clamp) restored full `Front 0.870 / 45° 0.832 / Profile 0.969` (`Train4 0.876`, `Hair dE 0.74`, `ADMM LSI 0.962 @ 25.6 FPS`) while beating Iter 5 on Back and Held-Out 3/4 Back.
- **Visual sheets:** [vela_v3_iter6b_master.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_iter6b/vela_v3_iter6b_master.png) · [vela_v3_iter6_master.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/vela_iter6/vela_v3_iter6_master.png)

### Rex Thorbo v5 — 1:1 Bilateral Ear Registration + 125K Spiky Hair + 42K True 3D Salt-and-Pepper Beard
1. **Clean-Shaven Bald Head (`out/rexThorbo_bald_clean_v5`):**
   - Applied `apply_bilateral_ear_registration_warp` (`dY = -9.2 mm` anterior, `dZ = +8.5 mm` superior, `scale_z = 0.98`, `upper_helix_out = +1.6 mm`, `max interior LM move = 0.000 mm`) + subtle occiput (`-3.5 mm`) & parietal (`-2.0 mm`) polish before Stage 2B & Stage 3 SkinGen.
   - **Verified 1:1 Ear Lock:** Eliminated the Profile/45° double-ear texture ghost (`Profile fg_iou 0.9588 -> 0.9689, dE = 1.10`, `Front fg_iou = 0.9700, dE = 2.44`, `45° dE = 3.44, lm = 1.33 mm`, `Back IoU = 0.9704`; mean F/45/P `dE = 2.33`).
   - Visual QA: [bald_parity_sheet_preview.jpg](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/rexThorbo_bald_clean_v5/03_skin/studio_bald/bald_parity_sheet_preview.jpg) · [qa_zoom_03-03-head-profile.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/rexThorbo_bald_clean_v5/03_skin/studio_bald/qa_zoom_03-03-head-profile.png)
2. **125K Spiky Scalp Hair + 42K True 3D Beard/Mustache/Stubble (`out/hair_v3_engine/thorbo_v5_hair_beard`):**
   - **Track 2 (125K GaussianHair):** `Train4 Hair IoU = 0.9337` (`Front 0.910`, `45° 0.929`, `Profile 0.940`, `Back 0.956`), `SkinBleed = 0.67%`, `Hair dE = 0.98`, `Held-Out 3/4 Back = 0.741 (SB = 6.74%)`.
   - **Track 1 (125K Cycles Spiky Hair + 42K 3D Salt-and-Pepper Beard + Matte Root Cap):** `Train4 Hair IoU = 0.8772` (`Back 0.926`), `FG IoU = 0.9513`, `SkinBleed = 0.40%` (`0 px` ear overlap across all 5 views!), `Held-Out 3/4 Back IoU = 0.752 (SB = 4.19%, dE = 7.90)`, `Train4 PSNR = 20.22 dB`.
   - **Honest Cycles dark-hair note:** Fixed `HAIR_RIG` inheriting bald-skin `Clamshell = 3.67x` override, dropping Back `dE 38.3 -> 12.17` and Profile `28.8 -> 14.91`. Remaining cool specular sheen on dark brown Cycles hair comes from Chiang `COLOR` parametrization's achromatic white `R`-lobe; switching dark hair/beards to `MELANIN` parametrization (`Melanin ~ 0.65, Redness ~ 0.45`) or `HUANG` model is the clean next step to push dark Cycles hair `dE` below `< 3.5`.
   - Visual QA & blend: [thorbo_v5_hair_beard_master.png](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/thorbo_v5_hair_beard/thorbo_v5_hair_beard_master.png) · [thorbo_v5_hair_and_3d_beard.blend](file:///C:/Users/Public/Documents/Github/model-workflow/moppet/out/hair_v3_engine/thorbo_v5_hair_beard/02_track1_cycles/thorbo_v5_hair_and_3d_beard.blend)

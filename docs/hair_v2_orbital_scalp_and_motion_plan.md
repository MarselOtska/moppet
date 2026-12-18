# Moppet Hair v2: Canonical Orbital Scalp Mapping, Track 1–3 Iterative Sculpting & Clean-Room Neural Motion Plan

**Date:** 2026-12-10  
**Scope:** Engineering post-mortem of the 4-track Vela Marr hair benchmark, anatomical audit against real buzzcut turnarounds (`C:\Users\user\Desktop\buzzcuts`), 3-ring multi-elevation orbital Male/Female canonical scalp architecture, iterative refinement plan for Tracks 1, 2, and 3 (retiring Track 4 `AnyHair`), and clean-room neural movement model training strategy (`MiniMax H3` vs. GPU Sag-Free ADMM Cosserat Rods).

> **Scope & Track Decisions Locked In**
> - **Track 4 (`AnyHair`):** **Retired / archived.** Output was structurally weak (`0.430` Hair IoU, collapsed back/left hemisphere on visual-hull hair shells). Its two worthwhile concepts (explicit scalp binding and disjoint paired bundle mates) are already implemented clean-room under MIT inside `moppet`. No further `AnyHair` work will be performed.
> - **Active Hair R&D Tracks:** **Track 1** (100K Explicit Cycles Strands — strongest wind realism, needs salon-grade iterative sculpting), **Track 2** (Mode C Combined GaussianHair — current overall visual winner, needs 1:1 hairstyle parity), and **Track 3** (Hybrid Cyl-3DGS + Canonical Scalp + Sag-Free ADMM — needs deep mathematical coupling between cylindrical splats and Cosserat rods).

---

## 1. Post-Mortem of the 4-Track Benchmark & Mask/Scalp Audit

Our 4-track run (`out/vela_marr_cc5port/04_hair_4track/vela_4track_master_comparison.png`) eliminated the BiSeNet forehead stripe (`SkinBleed` down to `0.24%` on Track 2 Mode C, `0.34%` on Track 3) and broke the old "hairspray block" wind motion (`Lock Separation Index` jumped `0.39 → 1.11–1.12` with `0.06 mm` rest sag and `0.000%` stretch error).

However, inspecting `out/vela_marr_cc5port/04_hair_4track/step0_clean_bare_and_scalp_diag.png` directly against real anatomical buzzcut turnarounds in `C:\Users\user\Desktop\buzzcuts` reveals **exact geometric errors** in both the 2D reference masks (yellow contour) and the 3D canonical scalp boundary (green dots):

### 1.1 View-by-View Defect Audit

| View | Observed Failure in Step 0 (`step0_clean_bare_and_scalp_diag.png`) | Root Cause | Real Anatomy Observed in `C:\Users\user\Desktop\buzzcuts` |
| :--- | :--- | :--- | :--- |
| **Front (`0°`)** | Yellow mask looped over the upper helix tips of both ears; lacked coverage on both lateral sides of the neck where inner hair curtains tuck behind the jaw/earlobes. | BiSeNet + chroma flood-fill had no 3D ear-mesh veto and misclassified shadowed inner-neck hair as skin/background. | Ears lie **100% outside** the scalp perimeter; hair borders the lateral temple smoothly down to mid-tragus; full hanging curtain fills both neck margins cleanly. |
| **45° (`3/4 Front`)** | Yellow contour cut across the ear, created an artifactual loop/hook anterior to the ear, and reproduced the same lateral-neck gap from a 45° angle. | 2D mask dilation + grazing ear-vs-hair occlusion ambiguity without 3D ear silhouette exclusion. | Clear forward **temporal peak** between brow tail and ear, tapering cleanly into a narrow **pre-auricular sideburn** strictly anterior to the ear root — zero ear overlap. |
| **Profile (`90°`)** *(Most Problematic)* | Missed the true angled temporal hairline, missed the **S-curve wrap around the ear** (supra-auricular & retro-auricular mastoid sulcus), and cut off the diagonal descent into the occipital nape/neck. | Heuristic `ear_x/ear_y/ear_z` ellipsoid box in `canonical_scalp.py` carved a blunt square notch instead of following the real anatomical otobasion/mastoid sulcus. | Continuous 6-segment curve visible in `Buzzcut Woman Angle Reference Sheet.png`, `74f48a8317eea85c2995e6bf52ad3828.jpg`, `d0e92539a247d18536a2e5ada49b18ed.jpg`, and `images.jpg`. |
| **Back (`180°`)** | Acceptable crown dome, but nape lower boundary was overly horizontal instead of naturally tapering behind the mastoids toward the nuchal hollow. | Missing low-elevation (`45°` / looking-up) visibility behind the ears and under the occiput. | Distinct bilateral **mastoid-to-nape taper** (inverted-V or soft-M nuchal line in `Buzzcut Portrait Reference Triptych.png` & `Bright Studio Male Head Turnaround Sheet.png`). |

### 1.2 The 6-Zone Continuous Humanoid Hairline Anatomy (Male vs. Female)

Measured across the 8 buzzcut references (`Bright Studio Male Head Turnaround Sheet.png`, `Buzzcut Woman Angle Reference Sheet.png`, `Platinum Buzzcut Head Turnaround Reference Sheet.png`, `135° Elevated Three-Quarter Portrait Guide.png`, `Buzzcut Portrait Reference Triptych.png`, `74f48a8317eea85c2995e6bf52ad3828.jpg`, `d0e92539a247d18536a2e5ada49b18ed.jpg`, `images.jpg`):

| Hairline Zone | Female Canonical Baseline | Male Canonical Baseline |
| :--- | :--- | :--- |
| **1. Frontal Arch** | Smooth convex oval arch; softer, slightly lower fronto-temporal transition; subtle central widow's-peak optionality. | Broader, flatter central forehead bar with pronounced **fronto-temporal recession ("M-peaks")** above the lateral brow tail. |
| **2. Temporal Peak** | Softly projecting lateral triangle aligned horizontally with the outer brow tail / upper orbital rim. | Sharper, slightly higher angular temporal point projecting toward the lateral brow tail. |
| **3. Pre-Auricular Sideburn** | Fine, pointed taper terminating near upper-to-mid tragus strictly anterior to the ear attachment crease. | Broader, denser vertical band descending to mid/lower tragus (terminating cleanly above the beard transition zone, which stays excluded from scalp). |
| **4. Supra-Auricular Sulcus** | Hugs tightly `1–3 mm` above the superior ear attachment (otobasion superius) — **strictly 0% ear pinna vertices**. | Same tight sulcus wrap around superior ear attachment — **strictly 0% ear pinna vertices**. |
| **5. Retro-Auricular / Mastoid Wrap** | Curves snugly `3–5 mm` behind the posterior ear sulcus, sloping smoothly inward and downward behind the mastoid bone. | Slightly fuller coverage behind the mastoid, sloping steeper downward toward the lateral neck. |
| **6. Occipital Nape Perimeter** | Narrower lateral-to-medial taper descending toward the nuchal center (soft rounded V or gentle twin-lobe taper). | Wider, lower, squarer occipital base with crisp bilateral lateral nape corners. |

---

## 2. Workstream 1: 3-Ring Multi-Elevation Orbital Canonical Mapping (Male & Female)

Four eye-level portrait views (`0°, 45°, 90°, 180°`) are fundamentally blind to three critical anatomical regions: the **superior crown parting**, the **supra-auricular crease**, and the **retro-auricular mastoid / under-ear nape**. Solving this permanently requires a **3-ring multi-elevation orbital canonical baseline** — built **once for Female** and **once for Male** directly on `moppet`'s canonical head mesh topology so every future humanoid character inherits exact hairline & ear-wrap anatomy automatically.

### 2.1 Camera Geometry: 3 Elevation Rings

- **Ring 1 — Eye Level (`Polar 90°`, `Elevation 0°`, 12–24 azimuth steps):** Anchored directly by the `0°–180°` 15°-step Male & Female buzzcut sheets in `C:\Users\user\Desktop\buzzcuts`. Captures exact frontal hairline height, temporal peak, sideburn taper, and nape height.
- **Ring 2 — Elevated Orbital (`Elevation +40° to +45°`, matching `135° Elevated Three-Quarter Portrait Guide.png`, 12 azimuth steps):** Unobstructed view of the frontal-to-temporal arch, crown whorl, parting geometry, and superior ear sulcus.
- **Ring 3 — Low Up-Looking Orbital (`Elevation -30° to -40°`, matching `images.jpg`, 12 azimuth steps):** Directly exposes the underside of the earlobes, retro-auricular mastoid curve, and occipital nape hairline down the neck — completely closing the Profile & 45° blind spots.

### 2.2 Baking Onto Canonical Mesh Topology (Zero-Drift Guarantee)

1. **Topological Ear Pinna Exclusion Group (`EarPinna_Exclude`):** Tagged directly by mesh connectivity on the canonical base head (`mpfb2_hd_v1` and `vitruvian_cc0_v1`) right along the anatomical otobasion crease. Because every wrapped character shares base vertex topology, **ears can never be included in the scalp or hair mask from any camera angle — 0.00% by construction.**
2. **3-Ring Buzzcut Consensus Baking (`build_canonical_scalp_template_from_orbitals`):**
   - Fit our canonical Male and Female base heads to the 3-ring buzzcut reference captures (using PnP facial landmark + silhouette camera alignment, augmented with MiniMax H3 elevated `+45°` and low `-35°` orbital fills for missing rings).
   - Because buzzcut hair hugs the scalp within `1–3 mm`, multi-view voting across all 36 views projects directly onto the true follicle boundary with **sub-millimeter precision**.
   - Extract the closed **6-Zone Geodesic Hairline Spline** on the canonical mesh (symmetrized across $X=0$, storing per-zone control curves + smooth feather weights for baby-hair density taper).
   - Persist two reusable MIT canonical priors:
     - `moppet/assets/scalp/canonical_scalp_female_v2.npz`
     - `moppet/assets/scalp/canonical_scalp_male_v2.npz`
3. **Character-Adaptive Hairline Warp + 3D-Guided 2D Masking (`refine_hair_skin_masks_v2`):**
   - When onboarding a new character, start from the gender-matched canonical scalp template and deform **only** the frontal/temporal forehead curve to match the character's observed hairline while keeping the topological ear sulcus and retro-auricular/nape wrap anatomically intact.
   - Project the 3D `EarPinna_Exclude` mesh mask + bare-head Z-buffer into every calibrated 2D view to hard-veto ear pixels out of `hair_mask` (killing the Front ear-tip inclusion and 45° ear loop permanently).
   - Restrict skin reclamation strictly inside the projected 3D bare head/neck silhouette (`bare_depth < 9.0`), preserving hanging lateral-neck hair curtains inside `head_silhouette.png` (closing the Front & 45° neck-side gaps permanently).

---

## 3. Workstream 2: Iterative Refinement Plan for Tracks 1, 2, and 3

A single core architectural upgrade unlocks simultaneous quality leaps across all three active tracks: replacing unconstrained discrete segment optimization with a **C² Smooth Cosserat-Native Guide Backbone**.

### 3.1 Track 1 — 100K Explicit Cycles Strands (Keep Winning Wind, Fix Style via Iterative Sculpting)

1. **C² Cubic B-Spline Guide Representation (`K_ctrl = 7` control points → `24` evaluated knots):** Eliminates high-frequency crown kinks and "mop" loops by mathematical construction.
2. **5-Pass Anatomical Hair-Sculpting Cycle Array:**
   - **Cycle 1 — Parting Line & Crown Lift:** Carve crisp side-part via dual-hemisphere signed flow repulsion; lock crown zenith height/arch across eye-level + elevated orbital views (`< 2 mm` contour error).
   - **Cycle 2 — Frontal Hairline & Sweeping Bangs:** Multi-view 2D Gabor orientation guidance + feathered hairline root-density ramp + `20%` baby-hair wisps along the 6-zone curved hairline.
   - **Cycle 3 — Side Bob Curtains & Ear/Neck Drape:** Smooth inward-beveled jawline curtains draping cleanly around `EarPinna_Exclude` and hugging both sides of the neck.
   - **Cycle 4 — Back Layering & Feathered Hem:** Match layered back bob texture (`Ref: Back` + `135°` 3/4-back) with staggered per-layer length variation (`±12 mm`).
   - **Cycle 5 — Hierarchical Clumping & Cycles Chiang Color Calibration:** Three-level clumping (`80` macro locks → `400` meso clumps → `100,000` strands via HAAR Eq. 4 + `6%` flyaways) + differentiable Chiang color/melanin/roughness calibration (`ΔE: 9.7 → < 4.5`).

### 3.2 Track 2 — Combined Mode C GaussianHair (Current Winner → 1:1 Hairstyle Parity)

1. **Multi-Elevation Orbital `Omega_hair` v2:** Built from 3D-ear-vetoed masks across calibrated + orbital views so Front/45° jawline curtains and lateral neck hair are never clipped.
2. **Coarse-to-Fine 2-Stage 1:1 Optimization:**
   - **Stage A:** Optimize `1,024` C² B-Spline macro-guides (`Hair IoU > 0.90`).
   - **Stage B:** Refine `80K–100K` cylindrical micro-strands (`~1.6M` prims) with clamped micro-offsets (`<= 3 mm`), anisotropic radius, root-to-tip melanin shading, and **LPIPS perceptual patch loss + multi-scale Gabor alignment** for 1:1 combed ribbon parity.
   - **Target Gate:** `Mean Hair IoU >= 0.92`, `Front/45° >= 0.90`, `SkinBleed <= 0.15%`, `Hair ΔE <= 3.0`, `PSNR >= 25.5 dB`, `Penetration <= 0.8%`.

### 3.3 Track 3 — Hybrid (Deep Study & Unification of Cylindrical Splats + Cosserat Rods)

Three specific mathematical gaps currently limit splat-to-rod fusion:
1. **Material-Frame Twist Transport:** Drive each cylindrical Gaussian's exact orthonormal basis $R_k = [\mathbf{t}_k, \mathbf{d}_{1,k}, \mathbf{d}_{2,k}]$ directly from the Cosserat rod's parallel-transported Bishop/material frame (eliminating axis flips and specular shimmer).
2. **Strain-Aware Covariance Coupling:** Measure local transverse lock-separation strain $\varepsilon_{\perp,i}$ relative to rest pose and smoothly widen/feather `s_rad` (up to `+25%`) when locks fan open under wind, eliminating translucent cracking/popping between separating locks.
3. **Unified Cosserat-Curvature Optimization + Per-Frame Amortized Transmittance:** Optimize directly in C² Cosserat curvature space $(\boldsymbol{\Omega}_0, L)$ and update GPU voxel transmittance incrementally every frame (`~3 ms` on RTX 4090) so one `~130 KB` `.cbhair` asset renders identically across Track 1 Cycles and Track 3 Coupled Cylindrical 3DGS.

---

## 4. Workstream 3: Neural Movement Models — MiniMax H3 vs. Clean-Room Physics Teacher

### 4.1 Direct Technical Comparison

| Criterion | Training Directly on `MiniMax H3` Video Outputs | Training on Clean-Room GPU ADMM Cosserat + 6-DoF Locomotion (Recommended) |
| :--- | :--- | :--- |
| **3D Strand Supervision** | **None.** 2D RGB pixels only; no 3D correspondences, interior layers, or skull-collision contacts; frame-to-frame generative length/parting drift. | **Exact 3D Ground Truth.** Exact 3D knots, Bishop frames, Darboux curvatures, velocities, and Coulomb skull/shoulder contacts at 60 FPS. |
| **Conditioning Control** | **Weak.** Text prompts cannot supply exact `(6-DoF accel, ω, 3D wind field)` pairs for arbitrary unseen game/agent animations. | **Exact Causal Conditioning.** Direct physical pairing of `(a_head, ω_head, α_head, W_wind(x,t))` → 3D guide response. |
| **Clean-Room MIT Provenance** | **Risky.** Distilling weights from proprietary video model outputs (`MiniMax H3` + `Pika` LoRA) jeopardizes 100% clean-room ownership. | **100% Clean-Room MIT.** Derived strictly from first-principles continuum mechanics implemented in PyTorch. |
| **Throughput on RTX 4090** | ~2–4 min per 5s 2D clip. | ~3–4 full 60-FPS 3D clips/sec (**400+ multi-regime clips in ~2–3 min**). |
| **Best Role in Pipeline** | **(1) 3-Ring Orbital Synthesis** (`+45°` / `-35°` static view fill filtered by 3D PnP consistency) + **(2) Perceptual Motion Calibration** (optical-flow bounce & damping tuning; zero H3 pixels/weights in neural training). | **Primary Teacher** for training `HairMotionNet v2`. |

### 4.2 Recommended `HairMotionNet v2` Upgrade (Stretch-Free, `< 5 mm` RMSE)

1. **8-Regime Clean-Room 6-DoF Locomotion + 3D Curl-Noise Turbulent Wind Generator:** `idle_breathe`, `walk_cycle` (`1.8–2.1 Hz`), `jog_and_run` (`2.7–3.4 Hz`), `sprint_and_hard_stop`, `jump_and_land`, `head_whip_turn`, `curl_turbulent_wind` (`1–12 m/s` spatially varying eddies), and `combined_run_plus_wind`.
2. **Intrinsic Local-Frame Rod Parameterization:** Predict local segment tangent rotation deltas and forward-integrate from pinned canonical scalp roots → **exact `0.000 mm` root drift** and **exact `0.000%` stretch error** even under sprints and jumps.
3. **Hybrid Teacher + Self-Supervised Cosserat Physics & Differentiable Capsule Collision Loss:** Drops validation RMSE from `32 mm → < 5 mm` at `< 1.0 ms/frame` GPU inference (`~180–260 KB` FP16).
4. **Style-Conditioned Generalization:** Condition FiLM layers on per-guide geometry descriptors (`rest_length`, `scalp_uv`, `rest_curvature`, `stiffness_class`) across a clean-room library of 12–20 procedural hairstyles so one universal model works out-of-the-box on new characters.

---

## 5. Phased Execution Roadmap & Hard Acceptance Gates

| Phase | Deliverables | Hard Quantitative & Visual Acceptance Gates |
| :--- | :--- | :--- |
| **Phase 1: Canonical Scalp & Mask v2** | 3-ring (`0°, +45°, -35°`) Male & Female canonical scalp templates (`canonical_scalp_female_v2.npz`, `canonical_scalp_male_v2.npz`); topological `EarPinna_Exclude` group; 3D-ear-vetoed 2D mask cleaner (`refine_hair_skin_masks_v2`). | `0.00%` ear pinna overlap across all views; zero 45° pre-auricular loop; continuous 6-zone Profile ear-wrap & lateral-neck coverage visually verified; unit tests passing. |
| **Phase 2: Track 1 (100K Strands) Sculpting** | C² Cubic B-Spline guide backbone + 5-pass anatomical hair-sculpting cycle + Cycles Chiang color calibration. | Zero crown kinks / zero "mop" look; `Hair IoU >= 0.88`, `FG IoU >= 0.92`, `ΔE <= 4.5`, `Penetration <= 0.8%`, `Root = 0.000 mm`. |
| **Phase 3: Track 2 (Mode C) 1:1 Parity** | Orbital `Omega_hair` v2 + coarse-to-fine `80K–100K` cylindrical 3DGS with multi-scale Gabor + LPIPS perceptual loss. | `Mean Hair IoU >= 0.92` (`Front & 45° >= 0.90`), `SkinBleed <= 0.15%`, `NonHairBleed <= 1.8%`, `ΔE <= 3.0`, `PSNR >= 25.5 dB`. |
| **Phase 4: Track 3 Splat-to-Rod Coupling** | Bishop material-frame splat transport, strain-aware radial width coupling, per-frame GPU transmittance, unified `.cbhair` dual-renderer parity. | Zero specular shimmer or lock-cracking under wind/run; `>= 10 FPS` @ 768px; same `.cbhair` clean in Cycles AND 3DGS. |
| **Phase 5: `HairMotionNet v2` Multi-Motion** | 400+ clean-room 8-regime ADMM locomotion/wind clips, local-frame `HairMotionNet v2`, H3 perceptual damping check, multi-action showcase video. | Validation RMSE `<= 5.0 mm`, `0.000%` stretch, `0.000 mm` root drift, `< 0.5%` dynamic collision penetration, `LSI >= 1.0`, `< 1.0 ms/frame`. |

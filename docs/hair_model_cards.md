# Moppet Hair Model Cards — Clean-Room MIT 360° Neural Hair Priors (Goal 07)

**Updated:** 2026-12-11  
**Training Corpus:** `moppet_procedural_hair_corpus_v1` (`800` train grooms / `4,800` calibrated views; `160` in-family val + `40` leave-family-out val; `12` sealed grooms strictly locked & untouched)  
**License (SPDX):** `MIT` (100% clean-room PyTorch architectures + clean-room procedural training data)

---

## Model 1 (Recommended Winner): `MultiViewSpectralPriorNet` (`spectral_pca_vit_v1_mit.pt`)
- **Status:** Retained winning 360° sparse-view prior (opt-in occluded-quadrant regularizer / initializer; zero-leakage observed-view hypothesis selection).
- **Source:** `src/moppet/hair/spectral_pca_prior.py` (`MultiViewSpectralPriorNet`, `CoarseFineHairPriorNet`, `fit_spectral_pca_basis_from_strands`)
- **Artifact:** `benchmarks/hair/runs/goal07_priors/spectral_pca_vit_v1_mit.pt` (gitignored binary, `34.75 MB`)
- **SHA-256:** `8f5fa3523b9da532d476b868c81656e26ba02818f96d48ea78cd61f62e056992`
- **Parameters:** `9,092,644`
- **Representation:** Scalp-local rooted curve encoding via `build_follicle_local_frames` -> 32-mode orthonormal 1D rFFT `SpectralPCABasis` (`10` coarse + `22` fine modes, fitted strictly on the 800 train grooms; train basis reconstruction RMSE = `0.321 mm`). Guarantees exact `0.000 mm` root pinning on any target scalp mesh.
- **Inputs:** `V ∈ {1, 2, 4, 6}` calibrated views `[orientation, seg(hair=1/skin=0.5/bg=0), rel_depth_or_dt_proxy, dir_x, dir_y]` (`5` ch @ `128×128`), 16-D head-centered camera vectors, and `32×32` per-view scalp UV visibility maps.
- **Outputs:** Coarse + fine Spectral PCA grids `(32, 32, 32)`, baldness/occupancy map `(1, 32, 32)`, scale map `(1, 32, 32)`, and calibrated heteroscedastic per-follicle 3D uncertainty map `(1, 32, 32)` (meters).
- **Training Recipe:** `40` epochs (`2,000` AdamW steps, `lr=6e-4 -> 5e-5` cosine, `B=16`, `seed=2026`), uniform view-dropout `V ∈ {1, 2, 4, 6}`, 50% mask distance-transform depth-proxy dropout (enabling zero-depth transfer to real portraits).

### Quantitative Evaluation (`160` In-Family Val + `40` Unseen Leave-Family-Out Val)

| View Budget | Method | In-Fam Obs (mm) | In-Fam Hid (mm) | LFO Unseen Hid (mm) | Spiky/Coily (mm) | Obs IoU | Unseen IoU | Occ F1 | Unc Pearson `r` | Runtime (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1v** (`0°`) | `P0_procedural_init` | 116.3 | 93.8 | 88.7 | 120.9 | 0.527 | 0.602 | 0.700 | -0.34 | 9.0 |
| **1v** (`0°`) | `P1_drape_then_comb` | 62.2 | 60.0 | 63.8 | 45.3 | 0.504 | 0.596 | 0.692 | -0.06 | 9.9 |
| **1v** (`0°`) | `P2_visual_hull_v4` | 67.7 | 62.7 | 66.0 | 45.9 | 0.553 | 0.573 | 0.695 | -0.07 | 9.5 |
| **1v** (`0°`) | `P4_scalp_rectified_flow` | 56.9 | 28.0 | 30.0 | 31.5 | 0.618 | 0.712 | 0.817 | **+0.84** | 17.5 |
| **1v** (`0°`) | **`P3_spectral_pca_vit`** | **28.3** | **16.0** | **21.8** | **11.7** | **0.767** | **0.825** | **0.988** | +0.58 | **8.2** |
| **2v** (`0°,90°`) | `P1_drape_then_comb` | 57.9 | 61.3 | 64.8 | 43.3 | 0.557 | 0.587 | 0.635 | +0.06 | 12.7 |
| **2v** (`0°,90°`) | **`P3_spectral_pca_vit`** | **19.8** | **16.7** | **23.0** | **11.6** | **0.779** | **0.821** | **0.988** | +0.59 | **9.1** |
| **4v** (`0,45,90,180°`) | `P1_drape_then_comb` | 61.5 | 65.7 | 58.1 | 42.7 | 0.500 | 0.527 | 0.598 | +0.09 | 13.1 |
| **4v** (`0,45,90,180°`) | `P2_visual_hull_v4` | 62.0 | 63.9 | 56.6 | 41.1 | 0.547 | 0.554 | 0.611 | +0.05 | 13.4 |
| **4v** (`0,45,90,180°`) | `P4_scalp_rectified_flow` | 33.4 | 31.9 | 35.6 | 29.9 | 0.670 | 0.736 | 0.831 | **+0.83** | 25.9 |
| **4v** (`0,45,90,180°`) | **`P3_spectral_pca_vit`** | **17.8** | **22.4** | **30.9** | **11.7** | **0.797** | **0.825** | **0.989** | +0.60 | **12.3** |
| **6v** (all 6) | **`P3_spectral_pca_vit`** | **17.6** | 48.3* | 55.7* | **11.7** | **0.809** | **0.809** | **0.989** | +0.60 | **14.1** |

*\*Note on 6v "hidden" follicles: with 6 orbit views, >96% of scalp follicles are directly observed; the remaining ~4% strictly unobserved follicles lie on the extreme zenith pole (`n·v <= 0.12`) where the longest crown strands originate, raising mean RMSE over that small pole subset for all methods identically.*

### Direct Styled Prior vs. Hair-Down-Then-Comb Finding
- On **spiky/coily styles** (4v), `P1_drape_then_comb` degrades to **`42.7 mm` RMSE** (collapsing spikes/coils into flat chopped stubs with bald crown gaps), whereas direct styled scalp-local `P3_spectral_pca_vit` achieves **`11.7 mm` RMSE (`-73%`)**! Direct styled scalp-local prediction is decisively superior to hair-down-then-comb initialization.

### Real Development Characters (4-View Fit -> Held-Out `03-04`, Candidate Selected Strictly on Observed Views)
- **Vela Marr (`vela_iter5_4v`):** `R0_no_prior` Train `0.8712` / `03-04` `0.7643` (gap `+0.1069`) -> **`R1_spectral_prior_reg`** Train **`0.8768`** / `03-04` **`0.7733 (+0.0090)`** (gap **`+0.1034`**); tightens over-bloated rear-left lobe toward Vela's actual tapered bob.
- **Rex Thorbo (`thorbo_iter2_4v`):** `R0_no_prior` Train `0.9106` / `03-04` `0.8345` (bleed `15.3%`) -> **`R1_spectral_prior_reg`** Train **`0.9108`** / `03-04` `0.8341` (bleed **`14.8%`**).

---

## Model 2 (Experimental Generative Alternative): `ScalpRectifiedFlow` (`scalp_rectified_flow_v1_mit.pt`)
- **Status:** Experimental generative prior (retained for multi-hypothesis exploration & strong epistemic uncertainty estimation, NOT enabled by default over `MultiViewSpectralPriorNet`).
- **Source:** `src/moppet/hair/scalp_rectified_flow.py` (`ScalpUVConditioner`, `ScalpFieldVariationalEncoder`, `ScalpRectifiedFlowUNet`, `FollicleForwardDecoder`)
- **Artifact:** `benchmarks/hair/runs/goal07_priors/scalp_rectified_flow_v1_mit.pt` (gitignored binary, `23.13 MB`)
- **SHA-256:** `2f9f6db3f4ddf4f14ec96c4cef58303a5f44ce7b69859746a4c00b14e5b825b3`
- **Parameters:** `6,009,376`
- **Training Recipe:** Stage-1 VAE + `FollicleForwardDecoder` (`20` epochs -> `17.90 mm` val 3D RMSE); Stage-2 multi-view `ScalpUVConditioner` (`6` ch `[RGB, hair_mask, skin_mask, rel_depth]`) + `ScalpRectifiedFlowUNet` (`40` epochs, `0.1101` val 4v velocity loss, matched view-dropout & 50% depth-proxy dropout).
- **Strengths & Limitations:** Achieves strong epistemic uncertainty calibration (**Pearson `r = +0.84`** across `M=4` ODE trajectories) and cuts hidden error `~50%` vs non-neural baselines, but trails `MultiViewSpectralPriorNet` (`30.0–35.6 mm` vs `21.8–30.9 mm` LFO hidden RMSE) due to Stage-1 VAE `17.9 mm` reconstruction floor and boundary strand splay on occluded hairline edges (`R2` slightly regressed Vela `03-04` `0.764 -> 0.750`).

---

## Known Failure Modes & Limitations (`goal07_failure_atlas.png`)
- **Extreme unseen front/back length asymmetry (`LFO:shag_mullet`):** All top-4 worst leave-family-out errors (`39.1–43.1 mm`) occur on unseen mullets where short front fringe coexists with very long nape hair; the calibrated uncertainty UV map accurately flags the occipital nape corridor as high-uncertainty (bright red).
- **Domain gap to real multi-view studio photos:** Trained on `1,000` synthetic procedural grooms (32×32 guides); real-world hairstyles should ALWAYS use the prior as an **occluded-quadrant regularizer / initializer (`prior_reg_w ~ 20`)** paired with differentiable multi-view sculpting — never as a standalone replacement for observed image evidence.
- **Root-drift & Penetration Safety:** Both priors enforce `0.000 mm` root drift and `0.00%` interior skull penetration via follicle-local decoding + cranial SDF clearance.

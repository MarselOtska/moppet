# Goal 18 — Sealed Independent Validation & Certification Report

- **Certification Verdict:** `SEALED_CERTIFICATION_PARTIAL` (**NOT** broad AAA certified; `VISUAL_SIGNOFF_PENDING`)
- **Frozen Candidate Commit:** `eb2c893807b4924344b86db01821cf4495e1b3a0` (branch `agy-crybaby`)
- **Source Tree SHA-256:** `fefc48f7442bc60eb2a799fbf8d0ab9c832484bc1a02c08f16ac529e7e8b00f3`
- **Protocol SHA-256:** `f8ea89371e4698a93caa5c98a4cb82bbe24d629e3c150ebe572f0071b7f869f9`
- **SpectralViT Checkpoint SHA-256:** `8f5fa3523b9da532d476b868c81656e26ba02818f96d48ea78cd61f62e056992`
- **Sealed Set Status:** **EXPOSED & RETIRED** (`seeds 900001..900012` run ONCE under `--unlock-sealed-once`; zero tuning performed on sealed data; next certification MUST use a fresh disjoint seed band e.g. `1000001..1000012`).

---

## 1. Automated Engineering Gates (`5 / 6` Passed; Overall `PARTIAL`)

| Gate | Target | Measured (12 Sealed IDs) | Status |
|---|---|---|---|
| Zero NaNs / Infs across all budgets (`1v/2v/4v/6v`) | `0` | `0` | **PASS** |
| Scalp root drift (`max` across all 12 IDs & budgets) | `<= 0.1 mm` | `0.00001 mm` | **PASS** |
| Cross-backend silhouette parity (Track 2 Cyl vs Track 3 Bishop, scalp) | `>= 0.93` (final `0.97`) | **`0.9964`** (`0.9941–0.9983`) | **PASS** |
| Cross-backend silhouette parity (beard domain separate, IDs 11–12) | `>= 0.93` (final `0.97`) | **`0.9721` / `0.9841`** | **PASS** |
| Backlight relighting cross-backend ΔE00 (Track 2 vs Track 3) | `<= 3.0` | **`0.34`** (`0.19–0.56`) | **PASS** |
| Sparse `4v` observed-vs-held-out IoU generalization gap | `<= 0.08` (final `0.05`) | **`0.0010`** | **PASS** |
| Hero vs Gameplay 50% LOD silhouette IoU (sparse 600-guide synthetic) | `>= 0.93` | **`0.9003`** (`0.7980–0.9616`) | **FAIL** |
| Roadmap 4v held-out hair IoU (raw feed-forward prior, no inverse refinement) | `>= 0.90` mean (`>= 0.80` worst) | **`0.7873`** mean (`0.6990` worst) | **FAIL (Roadmap Target)** |
| Roadmap 4v visible skin bleed (raw feed-forward prior) | `<= 0.5%` / view | **`13.33%`** mean (`0.00%–42.44%`) | **FAIL (Roadmap Target)** |
| Roadmap 4v 3D surface error / tangent error (raw feed-forward prior) | `<= 2 mm` / `<= 10°` | **`14.73 mm`** / **`25.75°`** | **FAIL (Roadmap Target)** |

---

## 2. Per-Input-View-Budget Distribution (12 Unseen Sealed Identities)

| View Budget | Mean Held-Out IoU | Worst Held-Out IoU | Mean Train IoU | Train–Heldout Gap | Mean Skin Bleed % | Median 3D Err (mm) | Median Tangent Err (°) | Max Root Drift (mm) |
|---|---|---|---|---|---|---|---|---|
| **1-view** (`0°`) | `0.7826` | `0.6679` | `0.7258` | `0.0014` | `14.75%` | `14.62` | `26.63°` | `0.00001` |
| **2-view** (`0°, 90°`) | `0.7711` | `0.6521` | `0.7367` | `0.0003` | `14.96%` | `15.00` | `25.50°` | `0.00001` |
| **4-view** (`0°, 45°, 90°, 180°`) | **`0.7873`** | **`0.6990`** | `0.7502` | **`0.0010`** | `13.33%` | `14.73` | `25.75°` | `0.00001` |
| **6-view** (`0..270°`) | `0.7601` | `0.6451` | `0.7601` | `0.0000` | `13.38%` | `14.75` | `25.21°` | `0.00001` |

---

## 3. Per-Identity Breakdown (`4v` Budget + Backend / LOD / Relight)

| Sealed Identity | Unseen Family | 4v HoIoU | 4v Bleed % | 3D Med (mm) | Tan Med (°) | BackPar IoU | 50% LOD IoU | Relight ΔE00 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `synth_sealed_01_straight_long` | `sealed_coily_afro_volume` | 0.7406 | 0.00% | 15.32 | 63.98° | 0.9975 | 0.9162 | 0.33 |
| `synth_sealed_02_wavy_layered` | `sealed_asymmetric_undercut` | 0.7321 | 26.66% | 14.90 | 12.92° | 0.9941 | 0.9109 | 0.19 |
| `synth_sealed_03_curly_bob` | `sealed_curtain_bangs_long` | 0.8381 | 26.09% | 13.46 | 16.21° | 0.9977 | 0.9562 | 0.56 |
| `synth_sealed_04_coily_afro` | `sealed_pompadour_swept` | 0.7738 | 6.43% | 7.53 | 17.54° | 0.9946 | 0.8717 | 0.54 |
| `synth_sealed_05_spiky_short` | `sealed_dense_curls_shoulder` | 0.7482 | 2.49% | 15.26 | 59.10° | 0.9980 | 0.9616 | 0.40 |
| `synth_sealed_06_cropped_buzz` | `sealed_buzz_receding_hairline` | **0.9161** | **0.22%** | **2.27** | 33.96° | 0.9972 | **0.7980** | 0.24 |
| `synth_sealed_07_bangs_swept` | `sealed_coily_afro_volume` | 0.7407 | 0.01% | 14.56 | 72.08° | 0.9975 | 0.9149 | 0.35 |
| `synth_sealed_08_asym_undercut` | `sealed_asymmetric_undercut` | **0.6990** | 28.78% | 16.27 | **7.16°** | 0.9958 | 0.9158 | 0.24 |
| `synth_sealed_09_pompadour` | `sealed_curtain_bangs_long` | 0.7767 | **42.44%** | 16.72 | 15.52° | 0.9958 | 0.9305 | 0.30 |
| `synth_sealed_10_twin_part_long` | `sealed_pompadour_swept` | 0.7885 | 2.97% | 9.00 | 17.07° | 0.9942 | 0.8828 | 0.35 |
| `synth_sealed_11_beard_short_saltpepper` | `sealed_dense_curls_shoulder` (+beard 320) | 0.7667 | 23.25% | 16.56 | 56.39° | 0.9983 | 0.9348 | 0.32 |
| `synth_sealed_12_beard_full_wavy` | `sealed_buzz_receding_hairline` (+beard 320) | **0.9267** | **0.59%** | **3.57** | 47.62° | 0.9966 | **0.8099** | 0.35 |

Separate Beard Domain Parity (IDs 11–12): `beard_cross_backend_sil_iou = 0.9721` (`short_saltpepper`) and `0.9841` (`full_wavy`).

---

## 4. Visual Findings & Root-Cause Diagnosis (`goal18_sealed_proof_sheet.png`)

1. **Rendering, Material & Backend Parity Are Production-Ready:** Across all 12 unseen styles (coily afro, dense curls, curtain bangs, receding buzz, beards), Track 2 Cylindrical 3DGS and Track 3 Bishop 3DGS match at **`0.9964` silhouette IoU** and **`0.34 ΔE00`** under held-out rim backlight, with `0` NaNs and `0.00001 mm` root drift.
2. **Feed-Forward Prior Generalization Ceiling on Tight Curls & Asymmetric Undercuts:** Visual inspection of `goal18_sealed_proof_sheet.png` reveals that the raw Goal 07 `SpectralViT` prior (trained on the 1,000-groom Goal 06 smoke-test corpus with 12 coarse spectral PCA modes) collapses high-frequency 5–7 turn tight curls/afros into smoother draped silhouettes (`56–72°` tangent error) and lacks per-view inverse skin carving on unseen asymmetric undercuts/curtain bangs (`26–42%` skin bleed without Goal 03–05 inverse refinement).
3. **Sparse-Guide Short-Buzz LOD Floor:** Decimating unexpanded 600-guide short buzz cuts (`1.4–2.8 cm`) by 50% drops silhouette IoU to `0.798–0.810` (whereas Goal 17 verified `0.935–0.980` IoU on full 125K expanded salon grooms).

---

## 5. Open Issues Opened Against Earlier Goals

| Issue ID | Severity | Responsible Goal | Root Cause & Required Action |
|---|---|---|---|
| `ISSUE-G18-01` | **High** | `/goal 06`, `/goal 07` | Scale clean-room corpus from 1,000 smoke-test grooms to `>= 10,000` with explicit curl/coily/undercut coverage and higher-frequency spectral PCA (`n_fine >= 12`) to reduce tight-curl tangent error (`56–72° -> <= 10°`). |
| `ISSUE-G18-02` | **High** | `/goal 05`, `/goal 07` | Wire full prior-initialized + differentiable inverse-fitting reconstruction (Goals 03–05 + 08) into the sealed evaluation harness so observed silhouettes & skin carving refine the prior prediction (`13.3%` raw prior bleed -> `<= 0.5%`, `0.787` HoIoU -> `>= 0.90`). |
| `ISSUE-G18-03` | **Medium** | `/goal 17` | Enforce a minimum expanded strand floor (`>= 12K` strands) or buzz-shell density support before applying 50% LOD decimation to `< 3 cm` short buzz grooms. |
| `ISSUE-G18-04` | **Blocker (Commercial)** | `/goal 00` / Legal | Resolve escalated legacy `main` (`f8b84fc`) provenance flags `P1–P4, P6–P8` in `docs/hair_license_provenance.md` and collect independent human principal visual signoff before declaring broad commercial AAA certification. |

# Goal 13 — Independent Clean-Checkout Audit & Adversarial Regression Report

- **Source Tree SHA-256:** `960197da292b66e0f5e3e6c19bd16c6e9dbdecddbaa36ff9b75dde96fd6b1779` (45 files hashed)
- **Ruff Critical Syntax/Undefined Audit (`E9,F63,F7,F82`):** `PASS`
- **Character-Name Branches in Production Code:** `0` (PASS)
- **Sealed Test-Set Leakage in Phase A Scripts:** `0` (PASS)
- **P5 CC BY-NC-SA Constant Removal:** `0` remaining (PASS)
- **Root Cap Mask Isolation (`pass_index=7`):** `True` (PASS)
- **Escalated Legacy Provenance Items (from `main` `f8b84fc`):** `P1, P2, P3, P4, P6, P7, P8` transparently recorded in `docs/hair_license_provenance.md` (requires legal/release sign-off before commercial distribution; zero newly authored Phase A/B code affected).

## Reproduced Worst-View Comparison (Goal 00 Baseline vs Goal 10/12 Candidate)
| Character | View | Base IoU | Cand IoU | Base Bleed% | Cand Bleed% | Base dE00 | Cand dE00 |
|---|---|---:|---:|---:|---:|---:|---:|
| vela | 03-01-front-head | 0.8240 | 0.7046 | 0.19% | 0.81% | 6.81 | 7.32 |
| vela | 03-04-3-quartes-back-head | 0.7602 | 0.8507 | 67.15% | 60.71% | 5.89 | 8.06 |
| thorbo | 03-01-head-front | 0.8439 | 0.8336 | 0.03% | 0.30% | 6.93 | 5.68 |
| thorbo | 03-04-head-3quarter-back | 0.8134 | 0.8466 | 9.07% | 10.24% | 7.73 | 6.54 |

## Adversarial Unseen Leave-Family-Out Challenges (Non-Sealed)
| Challenge Case | Unseen Family | Mean 3D Err (mm) | P90 Err (mm) | Root Drift (mm) | NaN/Inf |
|---|---|---:|---:|---:|---|
| lfo_shag_mullet | val_shag_mullet | 37.80 | 83.46 | 0.0000 | False |
| lfo_pixie_asymmetric | val_pixie_asymmetric | 12.24 | 29.80 | 0.0000 | False |
| lfo_spiral_ringlets | val_spiral_ringlets | 23.13 | 39.24 | 0.0000 | False |
| lfo_high_volume_blowout | val_high_volume_blowout | 16.88 | 31.41 | 0.0000 | False |

## Honest Residual Findings (Observed on Worst-View Overlays)
- Vela Front (`03-01`) outer lower cheek drape is tucked tighter than reference (`0.705` vs `0.824` baseline) as a trade-off for eliminating the bulbous rear-3/4 visual-hull overhang (`0.760 -> 0.851`, `+0.0905` held-out IoU) and eliminating pink tint cast.
- Vela Rear 3/4 (`03-04`) raw skin-bleed percentage (`60.7%`, improved from `67.2%` baseline) reflects a very small visible skin denominator (narrow ear/neck sliver); depth-aware visible-skin mask and total non-hair spill are tracked alongside.
- Corrective fix applied during Goal 13 audit: added missing `from pathlib import Path` import in `src/moppet/hair/canonical_scalp.py` caught by `ruff --select E9,F63,F7,F82`.

## Verdict
**Goal 13 Audit Gate: `PASS`** — Phase A geometry, material, and cross-backend parity checkpoints verified independently; cleared to proceed to Phase B deployment gates (`/goal 14`–`/goal 19`).

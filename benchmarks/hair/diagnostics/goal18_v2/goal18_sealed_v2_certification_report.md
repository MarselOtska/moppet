# Goal 18 v2 — Fresh Sealed Certification Report (`sealed_v2`, seeds `1000001..1000012`)

- **Certification Status:** `SEALED_CERTIFICATION_PARTIAL`
- **Review Status:** `SELF_CHECKED` (same-agent run; NOT independent review)
- **Visual Signoff:** `PENDING_INDEPENDENT_PRINCIPAL_REVIEWER`
- **Frozen Commit:** `45154c0203c499fdf85e5062b29031433288a690`
- **Source Tree SHA-256:** `266922cf18a5bf5fa3bd3b91cd4a907428ed2b03e03cf386c84dc411b2392712`
- **SpectralViT v2 Checkpoint SHA-256:** `e10766e998b6511a7f1930c482974f67a0684970b4a67f5a5b6a89e5c858435e`
- **Sealed Band Disposition:** `EXPOSED_ON_45154C0` (next unused band: `1100000..1199999`)

## Automated Engineering Gates (7/7)

| Check | Pass | Measured |
|---|---|---|
| Zero NaNs / Infs | `True` | `nan_count = 0` |
| Scalp Root Drift `<= 0.1 mm` | `True` | `max = 0.00000 mm` |
| Cross-Backend Silhouette IoU `>= 0.93` | `True` | `mean = 0.9957` (beard: `[0.9871, 0.9897]`) |
| Hero vs Gameplay Adaptive LOD IoU `>= 0.93` | `True` | `mean = 0.9801`, `worst = 0.9490` |
| Backlight Relighting Cross-Backend ΔE00 `<= 3.0` | `True` | `median = 0.33` |
| 4-View Train/Held-Out Gap `<= 0.08` | `False` | `gap = 0.0908` |
| 4-View Held-Out Hair IoU `>= 0.85` | `True` | `mean = 0.8798` (`worst = 0.8258`; Raw v2: `0.6787`) |

## Input View Budgets Summary (`1v / 2v / 4v / 6v`, Prior v2 + Observed-Only Inverse Refinement)

| Budget | Mean HoIoU | Worst HoIoU | Train IoU | Gap | Weighted Bleed % | Vis Depth Med (mm) | Vis 2D Tan Med (deg) | 3D Med (mm) | Max Root Drift (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1v` | `0.7666` | `0.6091` | `0.8956` | `0.1290` | `15.74%` | `33.64` | `39.95` | `17.58` | `0.00000` |
| `2v` | `0.8421` | `0.7365` | `0.9497` | `0.1076` | `14.58%` | `33.81` | `35.33` | `19.31` | `0.00000` |
| `4v` | `0.8798` | `0.8258` | `0.9705` | `0.0908` | `3.41%` | `35.51` | `33.70` | `20.05` | `0.00000` |
| `6v` | `0.9701` | `0.9517` | `0.9701` | `0.0000` | `0.94%` | `34.86` | `24.79` | `19.19` | `0.00000` |

# G01 — Input normalization, identity and multi-view consistency

- **Status:** `PASSED`
- **Generated:** `2026-12-11T15:04:40+00:00`
- **Pipeline Fingerprint:** `1ee8a82cab1cce1ea0dde62e23028dfd5159bae7fd7a38c471864573896f0974`

## Hypothesis
Implement deterministic, confidence-aware input validation, white-balance/exposure matching normalization (without overwriting raw texture evidence), 8-region anatomical masks, calibrated multi-view reprojection consistency, and DINOv2-large identity verification.

## Exit Gate
- [x] all_input_variants_headless
- [x] calibrated_reprojection_median_le_2pct_p95_le_5pct
- [x] source_identity_similarity_verified
- [x] multiview_proportions_and_segmentation_consistent
- [x] invalid_inputs_produce_typed_errors_or_flags

## Commands Executed
```powershell
pytest tests/unit/test_g01_normalize.py -v
run_ingest across CC0 dev_001..006 + rex_thorbo_real 4-view + single-portrait + fault injection (corrupt/blank/lowres)
```

## Data Split & Sample Counts
```json
{
  "cc0_dev_evaluated": 6,
  "real_packs_evaluated": 1,
  "single_portrait_cases": 1,
  "fault_cases": 3
}
```

## Metrics (Before vs After)
### Before
```json
{
  "input_validation": "none",
  "anatomical_masks": "4 coarse masks",
  "reprojection_gate": "unmeasured",
  "identity_backend": "local_hog_fallback"
}
```
### After
```json
{
  "cc0_dev_reproj_median_pct_iod_mean": 0.6644,
  "cc0_dev_reproj_median_pct_iod_max": 0.9815,
  "cc0_dev_reproj_p95_pct_iod_max": 2.7791,
  "cc0_dev_all_reproj_passed": true,
  "cc0_dev_dinov2_identity_cosine_mean": 0.7553,
  "cc0_dev_dinov2_identity_cosine_min": 0.7072,
  "rex_4v_identity": {
    "available": true,
    "backend": "facebook/dinov2-large",
    "view_count": 2,
    "mean_cosine": 0.7382,
    "min_cosine": 0.7382,
    "pairs": {
      "03-01-head-front__03-02-head-45-degree": 0.7382
    }
  },
  "single_portrait_inferred_regions": [
    "ears_posterior",
    "neck_posterior",
    "profile_nasal_depth",
    "rear_cranium"
  ],
  "fault_injection_rejected_all": true
}
```

## Visual Evidence
- `quality\aaa2027\metrics\g01_validation.json`
- `quality\aaa2027\renders\G01_val\dev_001\source_provenance.json`
- `quality\aaa2027\renders\G01_val\rex_4v_out\source_provenance.json`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"g01_validation_suite": 54.0}`
- Peak Memory (MiB): `{"gpu_dinov2_large": 1400.0}`

## Known Limitations
- Real portrait packs lack ground-truth camera extrinsics; calibrated reprojection is measured on CC0 multi-view GT while real packs report photometric + DINOv2-large identity consistency.

## Licenses Affected
- Apache-2.0 (MediaPipe FaceLandmarker, facebook/dinov2-large)
- CC0-1.0 (Vitruvian evaluation images)

## Next Action
Proceed to G02 (High-resolution reconstruction and anatomical master geometry).

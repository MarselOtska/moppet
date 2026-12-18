# G02 — Reconstruction and anatomical master geometry

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:29:12+00:00`
- **Pipeline Fingerprint:** `fe7067278e54c2c58f76a1b59d5380d408e34ba0f6a5f565720459eb67aa77d2`

## Hypothesis
Replacing unsmoothed per-vertex HD Adam pulls with sparse 5-pass graph-diffusion displacement preconditioning, bounded secondary anatomical relief (SCM neck tendons, orbital brow, philtrum), and anti-folding penalties eliminates all 756 folded faces and achieves sub-millimeter median calibrated accuracy.

## Exit Gate
- [x] no_disconnected_degenerate_nonfinite_nonmanifold_or_folded
- [x] calibrated_median_le_1_5mm_and_p95_le_4_0mm
- [x] identity_and_silhouette_preserved_without_regression
- [x] neutral_clay_and_raking_light_verified
- [x] emits_master_region_labels_and_confidence_automatically

## Commands Executed
```powershell
pytest tests/unit/test_g02_g03_geometry.py -q
MoppetProject(...).run_stage('base' -> 'fit_face') on dev_001, dev_002 (uninformed neutral), and rex_thorbo_aaa2027
```

## Data Split & Sample Counts
```json
{
  "calibrated_cc0_dev": [
    "dev_001",
    "dev_002"
  ],
  "real_authorized": [
    "rex_thorbo_real (subj_1003)"
  ]
}
```

## Metrics (Before vs After)
### Before
```json
{
  "rex_baseline_body_tris": null,
  "rex_baseline_dinov2": 0.4291,
  "dev_001_pre_diffusion_flipped_faces": 756,
  "dev_001_pre_diffusion_p95_mm": 2.8689
}
```
### After
```json
{
  "dev_001_median_mm": 0.5978,
  "dev_001_p95_mm": 1.9898,
  "dev_002_uninformed_neutral_median_mm": 0.7992,
  "dev_002_uninformed_neutral_p95_mm": 3.0433,
  "rex_body_verts": 105129,
  "rex_body_tris": 210176,
  "rex_flipped_faces_vs_rest": 0,
  "rex_degenerate_faces": 0,
  "rex_non_manifold_edges": 0,
  "rex_connected_components": 1,
  "rex_neck_shoulder_iou_improvement": "0.9361 -> 0.9742",
  "rex_aaa2027_dinov2": 0.5117,
  "dev_001_aaa2027_dinov2": 0.9587
}
```

## Visual Evidence
- `quality/aaa2027/renders/G02_G03_val/dev_001/suite_v2/contact_passes.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_passes.png`
- `quality/aaa2027/golden-assets/rex_thorbo_aaa2027/suite/contact_angles.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"rex_full_build_s": 601.41}`
- Peak Memory (MiB): `{"gpu_rtx4090_vram_est": 6400.0}`

## Known Limitations
- 3D metric millimeter accuracy is measured strictly on synthetic CC0 calibrated GT scans; real-subject Rex Thorbo reports silhouette IoU, mesh integrity, and DINOv2 identity without claiming unmeasured 3D scan GT.

## Licenses Affected
- CC0-1.0 (Vitruvian base)
- Apache-2.0 (MediaPipe, DINOv2)
- First-party code

## Next Action
Proceed to G03 — Production topology, UV unwrapping and detail baking.

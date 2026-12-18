# R02 — Coherent delighted skin textures and aligned PBR maps (G04)

- **Status**: `PASSED`
- **Pipeline Fingerprint**: `15a40ede5f8577ca812cd1091feae61ced08801f5ac04753de0530b0d1030a08`
- **Updated**: `2026-12-11T22:46:18+00:00`
- **Hypothesis / Remediation**: Protecting upper throat from shirt flood-fill, fixing hanging-hair profile thresholds, aligning Vitruvian tile-0 skin_zone_mask (u_center=0.375), removing quarantined Marigold IID roughness, dropping oversharpened 1.55x band gains, and blending pre-auricular scalp sideburn tufts restores continuous relightable 4K skin.

## Measured Metrics
```json
{
  "pbr_validation": {
    "all_finite": true,
    "metallic": 0.0,
    "albedo_linear_p99": 0.4345,
    "max_dielectric_f0": 0.0392,
    "energy_conserved": true,
    "sss_red_dominant": true,
    "normal_max_unit_err": 0.0,
    "normal_xy_relief_std": 0.02717,
    "roughness_range": [
      0.4181,
      0.708
    ],
    "thickness_range": [
      0.1624,
      0.7928
    ],
    "sss_radius_rgb": [
      0.9107,
      0.315,
      0.1682
    ],
    "passed": true
  },
  "mask_refine_hanging_flags": {
    "03-01-head-front": false,
    "03-02-head-45-left": false,
    "03-02-head-45-right": false
  },
  "zone_mask_alignment": {
    "check": "zone_mask_alignment",
    "passed": true,
    "u_centroid": 0.375,
    "expected_u_center": 0.375,
    "u_error": 0.0,
    "right_tile_leak_frac": 0.0
  },
  "albedo_neck_eye_roughness": {
    "check": "albedo_neck_eye_roughness",
    "passed": true,
    "eye_baked_black_frac": 0.0,
    "neck_lower_over_submental_freq_ratio": 0.862,
    "face_roughness_p01": 0.4549,
    "face_roughness_below_036_frac": 0.0
  }
}
```

## Visual & Machine Evidence
- `quality/aaa2027/golden-assets/rex_thorbo_r2027/03_skin/diag_masks_refined.jpg`
- `quality/aaa2027/golden-assets/rex_thorbo_r2027/03_skin/skin_albedo.png`
- `quality/aaa2027/renders/R2027_rex_cycles/contact_r02_light360.png`
- `quality/aaa2027/renders/R2027_rex_webgpu/contact_webgpu_light360.png`

**Next Action**: Proceed to R03.

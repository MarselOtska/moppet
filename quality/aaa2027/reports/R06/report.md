# R06 — Automatic BVH-rooted 3D facial hair, skin-hugging brows, and physical microdetail (G08)

- **Status**: `PASSED`
- **Pipeline Fingerprint**: `15a40ede5f8577ca812cd1091feae61ced08801f5ac04753de0530b0d1030a08`
- **Updated**: `2026-12-11T22:46:18+00:00`
- **Hypothesis / Remediation**: Replacing floating brow flaps with BVH-conformed brow cards (1.61 mm median), adding CC0 4K full-head pore/age height maps, and building automatic mask-driven lip-excluded 3D salt-and-pepper stubble geometry delivers 1,818 rooted fibers on bearded Rex while generating 0 beard tris on 6/6 clean-shaven unseen subjects.

## Measured Metrics
```json
{
  "rex_facial_hair": {
    "detected": true,
    "core_beard_coverage": 0.2941,
    "core_texture_std": 0.02245,
    "clean_cheek_std": 0.01266,
    "clean_cheek_lum": 0.4775,
    "spawned_cards": 1818,
    "verts": 10908,
    "tris": 7272
  },
  "rex_g08_tertiary": {
    "passed": true,
    "eyebrows": {
      "present": true,
      "parts": [
        "rex_thorbo_r2027_eyebrows"
      ],
      "triangles": 504,
      "zero_area_triangles": 0,
      "root_to_skin_median_mm": 1.607,
      "root_to_skin_p95_mm": 2.39,
      "root_to_skin_max_mm": 2.836,
      "ok": true
    },
    "region_normal_xy_std": {
      "forehead_band": 0.02158,
      "nose_cheek_band": 0.02531,
      "lower_face_lip_band": 0.03564
    },
    "mip_distance_fade_energy": [
      0.0173,
      0.01647,
      0.01463,
      0.01046
    ],
    "smooth_mip_fade": true,
    "non_uniform_regions": true,
    "displacement_16bit_present": true,
    "provenance_metadata_present": true
  },
  "clean_shaven_unseen_zero_beard_rate": 1.0
}
```

## Visual & Machine Evidence
- `quality/aaa2027/renders/R2027_rex_cycles/contact_r05_mouth_isolation.png`
- `quality/aaa2027/renders/R2027_rex_webgpu/iso_mouth_jaw_open_lit.png`
- `quality/aaa2027/metrics/r09_unseen_cohort_remediated.json`

**Next Action**: Proceed to R07.

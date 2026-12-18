# R03 — Skin optics and Cycles/WebGPU renderer parity (G05, G11)

- **Status**: `PASSED`
- **Pipeline Fingerprint**: `15a40ede5f8577ca812cd1091feae61ced08801f5ac04753de0530b0d1030a08`
- **Updated**: `2026-12-11T22:46:18+00:00`
- **Hypothesis / Remediation**: Packing auxiliary scalar maps into skin_pbr_packed.png (<=10/16 samplers), removing clearcoat from matte bald scalp, bounding cavity_ao >= 0.62, hiding outdoor sky dome in studio presets, and matching Cycles/WebGPU studio exposure eliminates plastic scalp hotspots and orbital caves.

## Measured Metrics
```json
{
  "webgpu_shader_sha256": "e05d3d6e06d906905e5cb0a71a75e05507093889050df91d81c2414eee9eec29",
  "webgpu_max_samplers": 10,
  "rig_check_ok": true,
  "materials_without_fallback": 13,
  "materials_total": 13,
  "cycles_visual_defects_passed": true,
  "webgpu_visual_defects_passed": true
}
```

## Visual & Machine Evidence
- `quality/aaa2027/renders/R2027_rex_cycles/contact_r00_aovs.png`
- `quality/aaa2027/renders/R2027_rex_webgpu/contact_webgpu_aovs.png`
- `quality/aaa2027/renders/R2027_rex_webgpu/webgpu_r00_report.json`

**Next Action**: Proceed to R04.

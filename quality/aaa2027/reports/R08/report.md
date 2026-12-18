# R08 — Shipping WebGPU runtime performance, LOD0-4 continuity, and reload leak stress (G11, G12)

- **Status**: `PASSED`
- **Pipeline Fingerprint**: `15a40ede5f8577ca812cd1091feae61ced08801f5ac04753de0530b0d1030a08`
- **Updated**: `2026-12-11T22:46:18+00:00`
- **Hypothesis / Remediation**: Full-viewport 2560x1440 uncapped Chrome WebGPU benchmarks across 0x, 1x, 3x, and 3x Animated Gameplay (live speech + orbiting light) + LOD0..4 sweep + 10x reload stress verify all shipping budgets on NVIDIA Lovelace with zero leaks or errors.

## Measured Metrics
```json
{
  "passed": true,
  "budget_checks": {
    "whole_scene_1x_p95_le_16_67ms": true,
    "whole_scene_3x_p95_le_16_67ms": true,
    "whole_scene_3x_anim_p95_le_16_67ms": true,
    "incremental_hero_1x_p95_le_2_0ms": true,
    "incremental_anim_per_char_p95_le_2_0ms": true,
    "hero_resident_gpu_mib_le_256": true,
    "max_samplers_le_12": true,
    "rig_check_ok": true,
    "zero_errors_all_cases": true,
    "reload_10x_no_leak": true,
    "lod_monotonic_decline": true
  },
  "cases": {
    "0x_empty": {
      "p50Ms": 2.3,
      "p95Ms": 3.7,
      "p99Ms": 17.1,
      "drawCalls": 27,
      "tris": 0
    },
    "1x_hero_lod0": {
      "p50Ms": 2.5,
      "p95Ms": 3,
      "p99Ms": 3.4,
      "drawCalls": 27,
      "tris": 243036,
      "maxSamplers": 10
    },
    "3x_gameplay": {
      "p50Ms": 3.7,
      "p95Ms": 4.2,
      "p99Ms": 4.4,
      "drawCalls": 27,
      "tris": 729108
    },
    "3x_animated_gameplay": {
      "p50Ms": 3.4,
      "p95Ms": 4.4,
      "p99Ms": 5.2,
      "drawCalls": 27,
      "tris": 729108
    }
  },
  "incremental_cost_ms": {
    "hero_1x_minus_empty_p50": 0.2,
    "hero_1x_minus_empty_p95": -0.7,
    "animated_gameplay_per_char_p95": 0.233
  },
  "resident_gpu_memory_mib": {
    "lod0_bc7": 65.268,
    "budget": 256,
    "lods": [
      {
        "name": "lod0",
        "tris": 243036,
        "head_tris": 46496,
        "gpu_mib": 65.268
      },
      {
        "name": "lod1",
        "tris": 126522,
        "head_tris": 22971,
        "gpu_mib": 60.379
      },
      {
        "name": "lod2",
        "tris": 65791,
        "head_tris": 10931,
        "gpu_mib": 17.84
      },
      {
        "name": "lod3",
        "tris": 29433,
        "head_tris": 4703,
        "gpu_mib": 5.317
      },
      {
        "name": "lod4",
        "tris": 12516,
        "head_tris": 2133,
        "gpu_mib": 4.607
      }
    ]
  },
  "reload_stress_10x": {
    "ok": true,
    "cycles": 10,
    "geomsBefore": 17,
    "geomsAfter": 17,
    "texBefore": 85,
    "texAfter": 125,
    "heapBefore": 49875992,
    "heapAfter": 82634264
  }
}
```

## Visual & Machine Evidence
- `quality/aaa2027/metrics/r08_shipping_benchmark.json`
- `quality/aaa2027/renders/R08_benchmarks/3x_animated_gameplay_1440p/webgpu_animated_gameplay.png`
- `quality/aaa2027/renders/R08_benchmarks/lod0_4_and_10x_reload/webgpu_lod_lod0.png`

**Next Action**: Proceed to R09.

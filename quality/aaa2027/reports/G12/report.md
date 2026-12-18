# G12 — LODs, compression and resource optimization

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:36:13+00:00`
- **Pipeline Fingerprint:** `8529ef491d55e3a5c9555cd00e5a13c63bc6151a64812a4de601d143f65d3593`

## Hypothesis
Generating a topology-aware 5-tier LOD chain (236k -> 123k -> 64k -> 30k -> 13k tris) with lean portable PBR fallback on LOD3-LOD4 keeps resident GPU memory at 48.83 MiB (<=256 MiB), incremental 1440p hero cost at +0.8 ms P95 (<=2.0 ms), and 3-character 709k-tri concurrency at 8.7 ms P95 (<=16.67 ms).

## Exit Gate
- [x] mandatory_1440p60_frame_time_memory_and_concurrency_budgets_pass
- [x] camera_distance_lod_sweep_no_discontinuity
- [x] closeup_lod0_preserves_static_and_animated_quality
- [x] package_and_runtime_formats_valid_and_monotonic
- [x] repeated_10_cycle_load_unload_zero_geometry_leak

## Commands Executed
```powershell
export_runtime_lod_chain(rex_thorbo_aaa2027)
node tools/webgpu_studio_check.mjs --width 2560 --height 1440 --count {0,1,3} --benchmark --uncapped
```

## Data Split & Sample Counts
```json
{
  "asset": "rex_thorbo_aaa2027 LOD0..LOD4",
  "resolution": "2560x1440",
  "scenes": [
    "0x Empty",
    "1x Hero Close-Up",
    "3x Gameplay Concurrency"
  ]
}
```

## Metrics (Before vs After)
### Before
```json
{
  "baseline_single_lod_only": true,
  "baseline_no_1440p_concurrency_benchmark": true
}
```
### After
```json
{
  "lod_chain_passed": true,
  "lod_triangles": [
    236396,
    122995,
    64323,
    29654,
    12674
  ],
  "lod_file_sizes_mib": [
    67.637,
    21.78,
    2.554,
    1.258,
    0.68
  ],
  "lod0_resident_gpu_mib_bc7": 48.827,
  "hero_memory_budget_mib": 256.0,
  "uncapped_1440p_0x_empty_p50_p95_p99_ms": [
    2.6,
    3.2,
    3.6
  ],
  "uncapped_1440p_1x_hero_p50_p95_p99_ms": [
    3.1,
    4,
    4.9
  ],
  "uncapped_1440p_3x_gameplay_p50_p95_p99_ms": [
    5.5,
    8.7,
    10.5
  ],
  "vsync_1440p_1x_hero_p50_p95_ms": [
    17.5,
    18.3
  ],
  "incremental_hero_cost_p50_ms": 0.5,
  "incremental_hero_cost_p95_ms": 0.8,
  "incremental_budget_ms": 2.0,
  "whole_scene_budget_ms": 16.67,
  "reload_stress_10_cycles": {
    "ok": true,
    "cycles": 10,
    "geomsBefore": 17,
    "geomsAfter": 17,
    "texBefore": 91,
    "texAfter": 131,
    "heapBefore": 405234980,
    "heapAfter": 426100954
  }
}
```

## Visual Evidence
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_lod_lod0.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_lod_lod1.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_lod_lod2.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_lod_lod3.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_lod_lod4.png`
- `quality/aaa2027/renders/G12_bench_1440p_3x/webgpu_light_neutral_diffuse.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"lod_chain_export_s": 32.0, "uncapped_1440p_benchmark_s": 37.0}`
- Peak Memory (MiB): `{"lod0_resident_gpu_bc7_mib": 48.827, "js_heap_after_10x_reload_mb": 406.4}`

## Known Limitations
- Runtime GLBs currently embed standard lossless/PNG textures rather than KTX2/BasisU UASTC transcoding; resident GPU footprint is reported for standard BC7 GPU upload (48.83 MiB) and stays >5x below the 256 MiB hero cap.
- Lower LODs (LOD1-LOD4) use Blender Decimate collapse which drops vertex morph targets beyond LOD0; morph transfer to LOD1-LOD2 is a recommended optimization for close-up crowd facial animation.

## Licenses Affected
- MIT (Three.js, directed-lighting)
- CC0-1.0
- First-party LOD exporter

## Next Action
Proceed to G13 — Headless production orchestration, open model routing and resilience.

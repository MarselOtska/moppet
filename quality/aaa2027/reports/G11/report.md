# G11 — Runtime renderer integration

- **Status:** `PASSED`
- **Generated:** `2026-12-11T16:36:13+00:00`
- **Pipeline Fingerprint:** `8529ef491d55e3a5c9555cd00e5a13c63bc6151a64812a4de601d143f65d3593`

## Hypothesis
Integrating moppet-materials-webgpu.js (TSL skin SSS + dual-lobe satin sebum + dynamic wrinkles + 4-layer optical eye shaders) with directed-lighting in Directed Workbench Studio achieves Cycles-matched neutral/varied lighting fidelity with 13/13 rig.check() PASS and zero shader/sampler errors.

## Exit Gate
- [x] runtime_imports_complete_head_all_maps_morphs_shaders
- [x] all_five_lighting_tests_pass_on_mandatory_platform
- [x] runtime_matches_cycles_reference_and_clean_in_motion
- [x] zero_shader_compile_device_loss_or_sampler_errors
- [x] versioned_material_contracts_and_headless_tests

## Commands Executed
```powershell
node tools/webgpu_studio_check.mjs --asset quality/aaa2027/golden-assets/rex_thorbo_aaa2027/runtime/hero_lod0.glb --suite full --lod-dir ... --reload-stress 10
node tools/webgpu_studio_check.mjs --count 3 --width 2560 --height 1440 --benchmark
```

## Data Split & Sample Counts
```json
{
  "hero_asset": "rex_thorbo_aaa2027 (LOD0..LOD4)",
  "concurrency": [
    "1x Hero",
    "3x Multi-Character Gameplay"
  ]
}
```

## Metrics (Before vs After)
### Before
```json
{
  "baseline_webgpu_passed": true,
  "baseline_studio_importmap_bug": "three mapped to three.webgpu.js breaking WebGLCubeRenderTarget (fixed in G00)",
  "baseline_nose_sheen": "clearcoat roughness 0.16 caused bright grazing nose stripes (calibrated in G11)"
}
```
### After
```json
{
  "webgpu_passed": true,
  "page_errors": 0,
  "lighting_errors": 0,
  "console_errors": 0,
  "directed_lighting_rig_check_ok": true,
  "directed_lighting_checks_passed": 13,
  "directed_lighting_checks_total": 13,
  "lod0_max_samplers_used": 12,
  "sampler_limit": 16,
  "webgpu_shader_sha256": "ff49d3072e51e78b460ab67952eb3505399f9b0725b946f7c3f23458fa27bf8e",
  "multi_character_3x_passed": true
}
```

## Visual Evidence
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_light_neutral_diffuse.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_light_hard_side.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_light_backlight.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_light_daylight.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_light_low_light.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_angle_closeup_eyes.png`
- `quality/aaa2027/renders/G11_webgpu_rex_aaa2027/webgpu_expr_smile.png`
- `quality/aaa2027/renders/G12_bench_1440p_3x/webgpu_light_neutral_diffuse.png`

## Failed Cases
- None

## Timings & Peak Memory
- Timings (s): `{"full_webgpu_suite_and_stress_s": 46.0}`
- Peak Memory (MiB): `{"js_heap_mb": 406.4}`

## Known Limitations
- Backlight directional fill lights in WebGPU Studio are non-shadow-casting by default to stay under 1 shadow atlas; subtle grazing specular on rear nose slopes is visible only under extreme unshadowed backlight.
- Runtime validation covers Chrome WebGPU desktop (Windows 11 RTX 4090); native Unreal/Unity engine exporters are generated via `moppet export-lod` autosetup sidecars rather than tested inside proprietary editors.

## Licenses Affected
- MIT (directed-lighting, Three.js)
- First-party Workbench & TSL shaders

## Next Action
Proceed to G12 — LODs, compression and real-time performance.

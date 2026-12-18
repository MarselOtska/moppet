# Plan V4 A10 Staged Report — Calibrated Energy-Conserving Skin/Eye Optics & Canonical 64-Sample Cycles (AgX) Parity (CB-05, CB-06, CB-20)

- **Goal:** `A10` (`CB-05`, `CB-06`, `CB-20`, `G05`, `G06`, `G11`)
- **Owner:** `antigravity`
- **Status:** `3/3 SELF_CHECKED_PASS` + all `G05`/`G11` optical gates PASS (`0` rejected, `0` WebGPU page errors; visual signoff pending independent Codex QA / panel)
- **Evaluated Staged Candidate:** `quality/aaa2027/v4/runtime/candidates/a09_staged_d00/hero_lod0.glb` (integrated staged candidate stacking `A05` oral + `A06` dynamic wrinkles + `A08` skin continuity + `A09` conformal brows & slender fibers)
- **Runtime Shader & Color Management Branch:** `..\Workbench-antigravity` (`v4-a00-runtime`)
  - `src/shell/moppet-materials-webgpu.js` (`buildSkinNodeMaterial` energy-conserving diffuse/SSS partition + nonlinear Beer-Lambert grazing-gated rear transmission; `buildIrisNodeMaterial` exact Snell `IOR 1.376` corneal refraction)
  - `plugins/moppet/web/studio.js` (unified canonical `THREE.AgXToneMapping`, `exposure = 1.0` across canonical studio presets matching `canonical_scene.json`)
- **Evaluators:**
  - `tools/v4/runtime/render_cycles_canonical_a10.py` (Blender 5.3 `CYCLES_OPTIX`, `64` samples, `AgX`, `1024×1024`, `85 mm` / `36 mm` horizontal sensor, `0.85 m` portrait distance)
  - `tools/v4/runtime/a10_optics_and_parity.mjs`
- **Evidence Bundle:** `quality/aaa2027/v4/runtime/evidence/v4-a10-staged/`

---

## 1. Root Cause Analysis & Ablation Findings

1. **Color Management & Copper-Skin Hue Shift (`CB-05`, `CB-20`):**
   - WebGPU Studio previously rendered with `THREE.ACESFilmicToneMapping (4)` at `toneMappingExposure = 1.08`, whereas `canonical_scene.json` specifies `AgX` at `0.0 EV (1.00)`. Comparing `ACESFilmic @ 1.08` against Cycles `AgX @ 1.00` introduced a ~5.2 ΔE copper-orange chroma skew across skin midtones.
   - Switching Studio's canonical studio presets (`neutral_diffuse`, `hard_side`, `backlight`) to native Three.js r187 `THREE.AgXToneMapping` at `exposure = 1.0` eliminated the copper cast and dropped Cycles-64-AgX vs WebGPU neutral skin mean CIE76 Lab ΔE to **`5.0819 <= 6.5`**.
2. **Additive SSS Energy Conservation & Cranial Backlight Bleed (`CB-05`):**
   - Unattenuated additive forward wrap-SSS (`emissiveNode`) could push a white `albedo = 1.0` dielectric wedge slightly above `1.0` directional-hemispherical reflectance, and linear `sssThick` allowed rear backlight to leak through the solid skull onto the front of the nose (`sssThick = 0.46`) and lips (`sssThick = 0.38`).
   - Attenuating direct diffuse by `forwardSssShare = clamp(rawScatterMask * 0.24, 0, 0.22)` guarantees strict energy conservation (`max_directional_hemispherical_reflectance = 1.00000 <= 1.0`), while gating rear transmission by nonlinear Beer-Lambert thickness `pow(sssThick, 2.2)` × grazing silhouette exposure eliminates cranial nose/lip bleed while preserving **`1.3399×`** (`>= 1.15`, `R/B = 4.11`) backlit thin-tissue ear transmission and exact `0.000000` zero-light dark-room emission.
3. **Physical Corneal Refraction (`CB-06`, `IOR 1.376`):**
   - Upgraded `buildIrisNodeMaterial` view-tangent parallax to exact Snell's law air-to-cornea refraction (`eta = 1.0 / 1.376 = 0.726744`) across anterior chamber depth, maintaining crisp blue-gray radial iris stroma, dark limbal ring, natural off-white sclera (`0.94`), and corneal catchlights across frontal and oblique macro views.

---

## 2. Quantitative Verification & Evidence Summary

### Plan V4 Registered Gates (`moppet.aaa2027.v4.evidence summarize`)

| Criterion ID | Threshold | Measured (`a09_staged_d00`) | Disposition |
|---|---:|---:|---|
| `A04.eye.assembly_well_formed` | `true` | **`true`** (`0` failures; `pupil_axis = 0.338°/0.365°`, `cornea_protrusion = 1.144 mm`) | **`SELF_CHECKED_PASS`** |
| `A00.camera.preset_angle_max_err_deg` | `<= 0.05 deg` | **`0.000000 deg`** (`n=6` canonical views) | **`SELF_CHECKED_PASS`** |
| `A00.aov.radiance_vs_parameter_labelled` | `true` | **`true`** (`17` Studio AOV modes classified) | **`SELF_CHECKED_PASS`** |

### G05 / G11 Optical Calibration & Cycles-64-AgX vs WebGPU Parity

| Metric | Threshold | Measured | Status |
|---|---:|---:|---|
| Neutral skin Cycles-64-AgX vs WebGPU mean Lab ΔE (`n = 325,218 px`) | `<= 6.5` | **`5.0819`** (`p95 = 7.8338`, `linear_rgb_mae = 0.02863`) | **PASS** |
| Backlit ear thin-tissue transmission (`SSS ON / OFF` luma ratio) | `>= 1.15` | **`1.3399`** (`red ratio = 1.8148`, `R/B = 4.1135`) | **PASS** |
| Dielectric energy conservation (`albedo = 1.0` worst reflectance) | `<= 1.0` | **`1.00000`** | **PASS** |
| Dark-room zero-light emission (`lights = 0, env = 0`) | `<= 0.01` | **`0.000000`** | **PASS** |
| WebGPU fragment texture slots per material / shader fallbacks | `<= 16` / `0` | **`<= 7` / `0` fallbacks / `0` page errors** | **PASS** |

### Regional Cycles-64-AgX vs WebGPU Neutral Skin Breakdown (`neutral_diffuse`, 1024×1024)

| Region | Pixels | Mean Lab ΔE | P95 Lab ΔE | Cycles Mean L* | WebGPU Mean L* |
|---|---:|---:|---:|---:|---:|
| Ears | 4,716 | **3.2599** | 7.4857 | 39.016 | 40.310 |
| Right cheek | 17,188 | **5.0273** | 9.3196 | 44.147 | 47.957 |
| Neck | 25,713 | **5.4464** | 8.2858 | 37.599 | 41.834 |
| Forehead | 41,041 | **5.5374** | 6.4421 | 47.152 | 51.217 |
| Left cheek | 14,860 | **5.7313** | 9.3573 | 44.691 | 49.138 |
| Nose | 11,583 | **7.2531** | 14.7499 | 42.610 | 48.011 |

---

## 3. Visual Evidence (`quality/aaa2027/v4/runtime/a10/captures/`)

- Matched `AgX` parity: `cycles_front_neutral_diffuse.png` vs `webgpu_front_neutral_diffuse.png`, `cycles_front_hard_side.png` vs `webgpu_front_hard_side.png`, `cycles_front_backlight.png` vs `webgpu_front_backlight.png`
- Additional canonical WebGPU rigs: `webgpu_front_daylight.png`, `webgpu_front_low_light.png`, `webgpu_profile_left_backlight.png`
- Eye macro optics (`IOR 1.376`): `cycles_closeup_eye_left.png` vs `webgpu_closeup_eye_left.png`, `webgpu_closeup_eye_oblique.png`
- Controls/ablations: `webgpu_front_backlight_sss_off.png`, `webgpu_front_zero_light.png`

---

## 4. Reproduction Commands

```powershell
# Canonical 64-sample Cycles (AgX) + WebGPU A10 parity & optics verification
node tools/v4/runtime/a10_optics_and_parity.mjs
.venv\Scripts\python.exe -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/runtime/evidence/v4-a10-staged

# Upstream regression checks
node --test ..\Workbench-antigravity\plugins\moppet\web\test\control-reducer.test.mjs
.venv\Scripts\python.exe -m pytest tests/unit/test_v4_a00_runtime_evidence.py tests/unit/test_v4_a03_control_composition.py -v
```

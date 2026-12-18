# Plan V4 Goal A06 (`CB-12` / `CB-13` / `CB-14`) — Staged Dynamic Wrinkles, 3-DOF Neck & Timed Speech Report

- **Goal:** `A06` (Coordinated expressions, neck and dynamic skin; audit issues `CB-12`, `CB-13`, `CB-14`)
- **Disposition:** `SELF_CHECKED` (provisional on `A04`/`A05`/`A08` integration; staged on top of `a05_staged_d00` in isolated branch `v4-a06-dynamic-skin` + `v4-a00-runtime`)
- **Owner:** `antigravity`
- **Date (UTC):** `2026-12-12T22:19Z`
- **Staged GLB (gitignored):** `quality/aaa2027/v4/runtime/candidates/a06_staged_d00/hero_lod0.glb` (`sha256: 7dd62ed15088...`, preserves all A05 6-part rigid oral fixes)
- **Code Worktrees:**
  - `..\Workbench-antigravity` (`v4-a00-runtime` @ `717035a`): bilateral `uWrinkleWeightsL`/`uWrinkleWeightsR` + rest-space `positionGeometry.x` hemisphere split + `wrinkle_strength: 0.0` default override in `src/shell/moppet-materials-webgpu.js`; 3-DOF `neckPitch`/`neckYaw`/`neckTilt`, `computeBilateralWrinklesFromMorphs`, and deterministic `TIMED_SPEECH_PHONEME_TRACK` (`sampleTimedSpeechAt`) in `plugins/moppet/web/control-reducer.js` (`7/7` node tests PASS); exact tangent-to-world perturbed shading normals AOV (`tangentWorld`/`bitangentWorld`/`normalWorld`) in `plugins/moppet/web/studio.js`.
  - `..\moppet-v4-a06` (`v4-a06-dynamic-skin`): upgraded `src/moppet/rig/wrinkles.py` (replaced radial cosine fans with localized tapered curved creases; added `compute_bilateral_wrinkle_weights`, `compute_mesh_expression_compression_strain`, `synthesize_mesh_uv_wrinkle_maps`), `tests/unit/test_v4_a06_dynamic_skin_and_expressions.py` (`3/3 PASS`, plus `18/18` legacy wrinkle/rig regression tests PASS).
  - `moppet` (`main`): synced `src/moppet/rig/control_composition.py` + `tests/unit/test_v4_a03_control_composition.py` (`<= 1e-12` JS/Python parity across 50 randomized sequences), `tools/v4/runtime/a06_dynamic_wrinkles_and_neck.mjs`.

## 1. Root Causes Resolved (`CB-12` / `CB-13` / `CB-14`)

1. **Dynamic wrinkles disabled at runtime:** `material_extras.json` exported `"wrinkle_strength": 0.0`, causing `cfg.wrinkle_strength ?? 0.58` to evaluate to `0.0` (`0.0°` normal delta). Fixed to fall back to calibrated `0.85` whenever `wrinkle_strength <= 0.02`, while keeping neutral weights `[0, 0, 0]` (`0.0` Lab ΔE).
2. **Zero bilateral asymmetry (`asymmetry_ratio = 1.0`):** Single symmetric `uWrinkleWeights` activated left and right cheeks/brows identically. Added `uWrinkleWeightsL` / `uWrinkleWeightsR` driven by `computeBilateralWrinklesFromMorphs` and blended smoothly across rest-pose `positionGeometry.x` (`±5 mm` midline transition) with **zero extra texture samplers** (remains 7/16 samplers).
3. **Uniform radial cosine spoke fans & blind UV resize:** Replaced `cos(14 * ang)` crow's-feet and `cos(24 * ang)` perioral spokes in `wrinkles.py` with anatomically localized tapered curved creases, and added `synthesize_mesh_uv_wrinkle_maps` to rasterize actual 3D facial strain/creases directly onto the mesh's true UV islands (eliminating the `bake_skin_pbr.py` `[0.008..0.742]` misalignment).
4. **Geometric-only `normals` AOV:** Upgraded `mode === 'normals'` in `studio.js` to transform `wgpu.tangentNormalNode` into world space via `tangentWorld`/`bitangentWorld`/`normalWorld`, allowing exact live WebGPU measurement of dynamic wrinkle shading-normal angular delta at identical posed geometry.
5. **3-DOF neck tilt & timed phoneme speech:** Added clamped `neckPitch` (`[-30°, +30°]`) alongside `neckYaw`/`neckTilt` (`0` new neck triangle crossings under `yaw=22°, pitch=-14°, tilt=12°`) and replaced the raw sinusoidal speech oscillator with a deterministic `4.0 s` phoneme-keyframed English track (`sampleTimedSpeechAt`) hitting explicit bilabial (`viseme_MM`) and labiodental (`viseme_FF`) closures.

## 2. Verified Criteria (`quality/aaa2027/v4/runtime/evidence/v4-a06-staged/`)

Measured in live WebGPU with deterministic direct rendering (`rig.setEnabled(false)` during A/B comparisons to remove animated film grain while keeping full 5-light rig, IBL, tone mapping, and TSL skin shaders), 2-px-eroded post-tonemap `body` skin mesh-ID masking, and exact screen-space `wrinkle_mask` AOVs:

| Criterion | Threshold | Staged A06 Measured | Negative Control / Breakdown | Disposition |
|---|---|---|---|---|
| `A06.wrinkle.neutral_lab_de` | `<= 0.5` Lab ΔE | **`0.000000`** (max across 5 rigs: `neutral`, `raking`, `backlight`, `daylight`, `dim`) | Leaked neutral weight `0.85` -> **`12.608`** Lab ΔE (caught!) | `SELF_CHECKED_PASS` |
| `A06.wrinkle.normal_delta_deg` | `>= 2.5 deg` | **`2.8705 deg`** (min across 4 expressions) | `brow_raise=3.524°`, `frown=2.871°`, `squint=2.975°`, `smile=3.725°` | `SELF_CHECKED_PASS` |
| `A06.wrinkle.asymmetry_ratio` | `>= 3.0` | **`87.773 : 1`** (min across 4 one-sided controls) | `mouthSmileLeft=3276.87`, `browOuterUpLeft=282.11`, `eyeSquintRight=168.29`, `browDownLeft=87.77` | `SELF_CHECKED_PASS` |
| 3-DOF neck new crossings (`z ∈ [1.42, 1.54]`) | `0` pairs | **`0`** pairs (`yaw=22°, pitch=-14°, tilt=12°`) | `head_max_disp_mm > 15 mm` | PASS |
| WebGPU page errors | `0` | **`0`** | `cb20`, `cb17`, `cb08`, `a03` all refreshed on `717035a` (PASS) | PASS |

## 3. Visual Evidence (`quality/aaa2027/v4/runtime/a06/`)

- Beauty renders: `expr_brow_raise_lit.png` (4 arched frontalis waves), `expr_frown_lit.png` (glabella "11" + procerus + lateral crow's-feet), `expr_smile_lit.png`, `expr_asymmetric_lit.png`, `neck_3dof_yaw22_pitch-14_tilt12.png`, `timed_speech_t0p35.png`..`timed_speech_t2p65.png`.
- Pure skin-masked shading-normal angular heatmaps: `expr_frown_normals_diff.png`, `expr_brow_raise_normals_diff.png`, `expr_smile_normals_diff.png`, `asym_mouthSmileLeft_normals_diff.png`, `asym_browDownLeft_normals_diff.png`.

## 4. Reproduction Commands

```powershell
# 1. Unit tests & Ruff in isolated A06 worktree + moppet JS/Python parity
$env:PYTHONPATH = "..\moppet-v4-a06\src;src"
.venv\Scripts\ruff.exe check ..\moppet-v4-a06\src\moppet\rig\wrinkles.py ..\moppet-v4-a06\tests\unit\test_v4_a06_dynamic_skin_and_expressions.py src\moppet\rig\control_composition.py tests\unit\test_v4_a03_control_composition.py
.venv\Scripts\python.exe -m pytest ..\moppet-v4-a06\tests\unit\test_v4_a06_dynamic_skin_and_expressions.py tests\unit\test_v4_a03_control_composition.py tests\unit\test_v4_a00_runtime_evidence.py -v
node --test ..\Workbench-antigravity\plugins\moppet\web\control-reducer.test.js

# 2. Live WebGPU A06 dynamic skin & neck verification + Plan V4 evidence summary (3/3 SELF_CHECKED_PASS)
node tools/v4/runtime/a06_dynamic_wrinkles_and_neck.mjs
.venv\Scripts\python.exe -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/runtime/evidence/v4-a06-staged
```

## 5. Integration & Provisional Limitations Note

`A06` formally depends on `A04` and `A05`, and dynamic skin visuals will be re-verified after `A08`/`A10`. In `expr_smile_lit.png` and `expr_asymmetric_lit.png`, pre-existing `CB-07` eyelid socket-cap exposure during `eyeSquint` remains owned by `claude`'s `A04` lid solver; once `A02`/`A04` land, re-bake `synthesize_mesh_uv_wrinkle_maps` on the refitted head and re-run `a06_dynamic_wrinkles_and_neck.mjs`.

# Plan V4 — Goal A03 Report: Deterministic Facial Control Composition and Gaze (CB-08)

- **Goal:** `A03` (Audit issue: `CB-08`; provisional on `A02` geometry landing for complete ocular visual signoff per plan)
- **Owner:** `antigravity`
- **Status:** `SELF_CHECKED` (runtime + exported-GLB control composition complete; `goal_ledger.json` transition awaits `A02` reaching `READY_FOR_INDEPENDENT_QA` per dependency guard; no `INDEPENDENT_*` or ocular visual pass claimed here)
- **Workbench Runtime Branch:** `..\Workbench-antigravity` `v4-a00-runtime` @ `c392ce7` (unmerged; `..\Workbench` `forma-workflow` untouched at `b035956`)
- **Exported-GLB Non-UI Composer:** `src/moppet/rig/control_composition.py`
- **Frozen Profile:** `quality/aaa2027/evaluation-profile.yaml` (`sha256: 040c701afb88f951ed8a0a1e0c5c0c8b0ffbbe5ab99e924fbc6dcaceaeafc916` — unchanged)

---

## 1. Architecture & Composition Policy

Policy ID: `orthogonal_slices_max_combine_derived_gaze_follow_v1`, implemented identically in both:
- Browser / Studio WebGPU runtime: `..\Workbench-antigravity\plugins\moppet\web\control-reducer.js` + `studio.js` (`applyComposedControlState`)
- Headless exported-GLB Python runtime (outside Studio UI): `src/moppet/rig/control_composition.py`

### Deterministic Precedence & Slice Separation
1. **Expression slice** (`activeExpr`, or live `speechOverride` when `activeExpr == 'speech'`).
2. **Viseme slice** (`visemeOverride`), max-combined in `[0, 1]`.
3. **Blink slice** (`blinkOverride`: paired scalar or `{left, right}`), max-combined in `[0, 1]`.
4. **Derived per-eye gaze & lid-follow slice**:
   - Supports both paired gaze (`SET_GAZE`: `gazeH ∈ [-25°, +25°]`, `gazeV ∈ [-15°, +15°]`) and independent per-eye overrides (`SET_EYE_GAZE` / `CLEAR_EYE_GAZE`).
   - Near/far vergence (`SET_CONVERGENCE`: `[-5°, +10°]`, default `1.2°` when any gaze `> 0.1°`, `0°` at neutral) applies symmetrically (`leftH = clamp(rawLeftH - conv, -25, 25)`, `rightH = clamp(rawRightH + conv, -25, 25)`), clamping effective horizontal yaw strictly inside physical `±25°` bounds and deriving per-eye `eyeLook{Down,Up,In,Out}{Left,Right}` lid-follow weights.
5. **Explicit morph overrides** (`customMorphOverrides`), max-combined so no UI callback, preset click, or debug pass ever zeroes gaze lid-follow or other orthogonal channels behind the reducer's back.
6. **Bone transforms, wrinkles & optics**:
   - World-axis `YXZ` bone deltas applied in parent-before-child hierarchy order (`neck_01`, `neck_02`, `head`, then `eye_l`, `eye_r`).
   - Strain-coupled wrinkle weights derived purely from final composed morph weights (`computeWrinklesFromMorphs`).
   - `pupilScale ∈ [0.15, 0.85]` and `skinSubsurface ∈ [0, 1]` remain strictly orthogonal to morph weights and bone transforms (`0.0` drift).

---

## 2. Verification Results

| Check | Baseline (`forma-workflow`) | Candidate (`v4-a00-runtime` @ `c392ce7` + `control_composition.py`) | Disposition |
|---|---|---|---|
| `A03.control_order.max_abs_weight_delta` (≤ `1e-6`, 4 pairs across 486 morph channels + bone quats) | `0.95` (FAIL) | **`0.0`** (all 4 pairs, `0` page errors) | **`SELF_CHECKED_PASS`** |
| JS reducer unit suite (`control-reducer.test.js`, 200 random permutations + per-eye gaze + convergence + reset) | — | **6/6 PASS** | PASS |
| Python reducer + JS/Python cross-runtime parity (`test_v4_a03_control_composition.py`, 50 randomized sequences) | — | **3/3 PASS** (`max delta <= 1e-12`) | PASS |
| Exported-GLB non-UI sweep (`hero_lod0.glb`: 25 paired `±25°×±15°` + 8 independent L/R + near/far convergence + pupil + speech/blink/squint/reset) | — | **`0.0` morph/vertex drift**, `<= 1e-12` quat drift | PASS |
| Live WebGPU Studio full sweep (`a03_gaze_convergence_sweep.mjs`: 15 paired + 8 independent + 3 convergence + 3 pupil + speech/blink/squint/gaze + reload/reset) | — | **`0.0` pupil/speech/reload delta**, `0` page errors | PASS |

### Scope Caveat (Per Plan V4 §A03 & `160153Z`)
- Passing A03 proves that identical requested final states produce identical morph arrays, bone quaternions, and render state regardless of event order, both inside Studio WebGPU and on exported GLBs outside Studio UI.
- Complete ocular visual signoff (eliminating NI v2's hidden eye-socket cap cutout at downward gaze and achieving `≤ 0.5 mm` blink closure gap with zero new crossings) belongs to `A02` + `A04` + `A10` and is **not** claimed here.

---

## 3. Evidence & Artifacts
- Baseline FAIL record: `quality/aaa2027/v4/runtime/evidence/forma-workflow/A03.control_order.max_abs_weight_delta.json`
- Candidate PASS record: `quality/aaa2027/v4/runtime/evidence/v4-a00-runtime/A03.control_order.max_abs_weight_delta.json`
- CB-08 dual-pass report & diffs: `quality/aaa2027/v4/runtime/cb08/cb08_worktree_report.json`
- Full WebGPU sweep report & macro renders: `quality/aaa2027/v4/runtime/a03/a03_sweep_report.json`, `paired_h*_v*.png`, `convergence_*.png`, `pupil_*.png`

---

## 4. Independent QA Reproduction Commands

```powershell
# 1. JS pure reducer commutativity & independent gaze unit suite
node --test ..\Workbench-antigravity\plugins\moppet\web\control-reducer.test.js

# 2. Python composer, JS/Python exact parity (<= 1e-12), and exported-GLB non-UI sweep
.venv\Scripts\python.exe -m pytest tests/unit/test_v4_a03_control_composition.py tests/unit/test_v4_a00_runtime_evidence.py -v
.venv\Scripts\python.exe -m ruff check src/moppet/rig/control_composition.py tests/unit/test_v4_a03_control_composition.py

# 3. Live WebGPU Studio CB-08 dual-pass & full A03 gaze/convergence/pupil/speech/reload sweep
node tools/v4/runtime/cb08_control_order.mjs
node tools/v4/runtime/a03_gaze_convergence_sweep.mjs

# 4. Evidence record validation
.venv\Scripts\python.exe -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/runtime/evidence/forma-workflow
.venv\Scripts\python.exe -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/runtime/evidence/v4-a00-runtime
```

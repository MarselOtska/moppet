# Plan V4 A09 Staged Report — Conformal Brow Root Pinning & Slender Anti-Aliased Facial Fibers (CB-09, CB-10)

- **Goal:** `A09` (`CB-09`, `CB-10`, `G08`)
- **Owner:** `antigravity`
- **Status:** `1/1 SELF_CHECKED_PASS` (`0` rejected, `0` WebGPU page errors; visual signoff pending independent Codex QA / panel)
- **Staged Candidate:** `quality/aaa2027/v4/runtime/candidates/a09_staged_d00/hero_lod0.glb` (gitignored binary, stacked on `a08_staged_d00/hero_lod0.glb`, metadata tracked in `candidate_build.json`)
- **Code Branches:**
  - `..\moppet-v4-a09` (`v4-a09-facial-fibers`):
    - `src/moppet/hair/brow_and_fiber_fit.py` (`point_to_mesh_closest`, `measure_brow_root_gaps_mm`, `conformal_pin_brow_cards_to_skin`, `build_slender_tapered_fiber_atlas_rgba`, `taper_facial_hair_cards_to_whiskers`)
    - `blender/build_facial_hair.py` (slender individual-shaft atlas + `0.50–0.56` tip taper for newly built assets)
    - `tests/unit/test_v4_a09_facial_fibers.py` (`3/3` PASS, Ruff clean)
  - `..\Workbench-antigravity` (`v4-a00-runtime`):
    - `src/shell/moppet-materials-webgpu.js` (`buildHairCardNodeMaterial` upgraded with smooth coverage blending over opaque depth-buffered skin, Castano distance mip-coverage compensation `1.05x -> 2.65x`, Kajiya-Kay-inspired longitudinal grazing keratin sheen, and root-to-tip roughness taper; `7/7` JS tests PASS)
- **Runtime Evaluator:** `tools/v4/runtime/a09_facial_fibers.mjs`
- **Evidence Bundle:** `quality/aaa2027/v4/runtime/evidence/v4-a09-staged/`

---

## 1. Root Cause Analysis

1. **`CB-09` (`A09.brow.max_root_gap_mm <= 0.8 mm`):**
   - Exact point-to-triangle distance from all 216 brow root vertices to the posed skin mesh on `rex_thorbo_ni_v2` / `a08_staged_d00` reached **`0.8008 mm`** (`ni_v2` `browOuterUp`) / **`0.8091 mm`** (`a08` `browDown`), violating the `<= 0.80 mm` max gate along the curved lateral supraorbital tail where legacy 4-NN weights drifted off the forehead contour.
2. **`CB-10` (chunky beard chips/scales & binary alpha shimmer):**
   - `build_facial_hair.py` emitted wide merged fiber lobes (`bhw = 0.068..0.092`, `1.50×` halo) onto wide-tipped rectangular cards (`median tip = 1.118 mm`), and `buildHairCardNodeMaterial` amplified alpha `1.22×` with hard binary `alphaTest: 0.16`, creating crunchy flat rectangular chips/scales at macro distance and frame-to-frame binary popping during camera motion.

---

## 2. Systemic General-Purpose Fix

- **Exact Darboux-Frame Brow Pinning (`conformal_pin_brow_cards_to_skin`):** Projects every brow card vertex onto its exact closest skin triangle `(face_idx, bary)` via Ericson analytical closest-point-on-triangle projection, seats root edges cleanly at `0.28 mm` proud of skin (zero skin z-fighting/clipping while remaining `2.8×` below the `0.80 mm` cap), preserves natural distal arch loft (`<= 0.75 mm`), and recomputes exact barycentric `JOINTS_0`/`WEIGHTS_0` plus all 67 ARKit morph targets in each host triangle's Darboux frame `(T, B, N)`.
- **Slender Tapered Beard Fibers & Smooth Coverage WebGPU Shading:**
  - Replaced bloated lobes with slender individual cylindrical shafts (`bhw = 0.048..0.064`, `atlas_alpha_mean = 0.1315`) aligned to glTF root/tip UV orientation (`v_gltf = 1.0` root, `v_gltf = 0.0` tip) and tapered `31,000` card tips cleanly (`1.118 mm -> 0.870 mm`).
  - Upgraded WebGPU `buildHairCardNodeMaterial` to smooth coverage blending (`transparent: true, depthTest: true, depthWrite: false, alphaTest: 0.015`) over the opaque depth-written skin buffer with Castano distance mip-coverage compensation (`1.05x` at `0.36 m` macro -> `2.65x` at `1.10 m` portrait) and grazing keratin sheen.

---

## 3. Quantitative Verification & Evidence Summary

### Plan V4 Registered Gate (`moppet.aaa2027.v4.evidence summarize`)

| Criterion ID | Threshold | Baseline (`rex_thorbo_ni_v2` Negative Control) | Candidate (`a09_staged_d00`) | Disposition |
|---|---:|---:|---:|---|
| `A09.brow.max_root_gap_mm` | `<= 0.80 mm` | `0.8008 mm` (`browOuterUp`, FAIL) | **`0.2810 mm`** (worst across 7 poses, `n=216`) | **`SELF_CHECKED_PASS`** |

### Per-Pose Brow Max Root Gap (`a09_staged_d00`, mm)

- `rest`: `0.2801` | `blink`: `0.2802` | `browInnerUp`: `0.2801` | `browOuterUp`: `0.2801` | `browDown`: `0.2810` | `squint`: `0.2804` | `combo_blink_browDown`: `0.2804`

### Temporal Shimmer, Ablations & Negative Controls

- **16-Frame Micro-Orbit Motion-Compensated Temporal Shimmer (`closeup_beard`, `0.38 m`, `1.017 px/frame` pan):** **`shimmer_mad = 0.005641`** (`<= 0.015` gate PASS; `p95 = 0.022805`).
- **Controlled Ablations (`quality/aaa2027/v4/runtime/a09/captures/`):**
  - `ablation_full.png` — slender, anti-aliased individual hairs with salt-and-pepper whiskers and clean lip boundary
  - `ablation_no_facial_hair_bare_skin.png` — clean bare skin underlayer without painted beard ink
  - `ablation_fibers_only.png` — isolated fiber silhouette confirming zero rectangular chip slabs
- **Unit & Negative-Control Tests:** `3/3` pytest PASS (`>2.0 mm` floating brow tail caught & recovered to `<= 0.35 mm`, slender atlas coverage & tip taper verified, staged GLB verified), Ruff clean, `7/7` Workbench JS tests PASS, `0` WebGPU page errors.

---

## 4. Reproduction Commands

```powershell
# Isolated worktree unit & negative-control tests
.venv\Scripts\ruff.exe check ..\moppet-v4-a09\src\moppet\hair\brow_and_fiber_fit.py ..\moppet-v4-a09\tests\unit\test_v4_a09_facial_fibers.py
$env:PYTHONPATH="..\moppet-v4-a09\src;src"; .venv\Scripts\python.exe -m pytest ..\moppet-v4-a09\tests\unit\test_v4_a09_facial_fibers.py -v

# Live WebGPU ablations, 16-frame shimmer check, & Plan V4 evidence summary
node tools/v4/runtime/a09_facial_fibers.mjs
.venv\Scripts\python.exe -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/runtime/evidence/v4-a09-staged
```

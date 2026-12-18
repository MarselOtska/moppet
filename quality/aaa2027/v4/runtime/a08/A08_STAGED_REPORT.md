# Plan V4 A08 Staged Report — 3D Surface-Aware Skin UV-Seam Equalization & Posterior Nape-Band Continuity (CB-03, CB-04)

- **Goal:** `A08` (`CB-03`, `CB-04`, `G03`, `G04`)
- **Owner:** `antigravity`
- **Status:** `2/2 SELF_CHECKED_PASS` (`0` rejected, `0` WebGPU page errors; visual signoff pending independent Codex QA / panel)
- **Staged Candidate:** `quality/aaa2027/v4/runtime/candidates/a08_staged_d00/hero_lod0.glb` (gitignored binary, stacked on `a06_staged_d00/hero_lod0.glb`, metadata tracked in `candidate_build.json`)
- **Code Branch:** `..\moppet-v4-a08` (`v4-a08-skin-continuity`)
  - `src/moppet/skin/seam_and_nape_continuity.py` (`harmonize_skin_uv_seams_and_nape_band`, `harmonize_skin_tri_uv_albedo`)
  - `src/moppet/stages/bake_skin_pbr.py` (wired after `harmonized_body` & `vit_skin_rgb` blending; logged to `material_metadata.json["skin_continuity"]`)
  - `tests/unit/test_v4_a08_skin_continuity.py` (`2/2` PASS, Ruff clean)
- **Runtime Evaluator:** `tools/v4/runtime/a08_skin_continuity.mjs`
- **Evidence Bundle:** `quality/aaa2027/v4/runtime/evidence/v4-a08-staged/`

---

## 1. Root Cause Analysis

Exact `geom_metrics.albedo_continuity` diagnosis (matching `tools/v4/a00_controls.py:59-73`) on `rex_thorbo_ni_v2` / `a06_staged_d00` identified two distinct texture-baking artifacts in `bake_skin_pbr.py`:

1. **`CB-03` — Posterior Nape Collar Band (`neck_band_de_max = 5.266` on `ni_v2`, `5.353` on `a06`, threshold `<= 4.0`)**:
   - `bake_skin_pbr.py:1604-1639` blended `albedo_rgb` into `harmonized_body` along scalar `uv_hw` thresholds without 3D-surface CIE L\*a\*b\* continuity, leaving a pale horizontal collar band at the posterior nape (`[0.000, +0.105, 1.513]`).
2. **`CB-04` — Posterior Midline & Collar UV Seams (`uv_seam_de_p99 = 4.510` on `ni_v2`, `4.587` on `a06`, threshold `<= 3.0`)**:
   - 3D-coincident vertices split across UV boundaries (posterior midline `u = 0.009` vs `u = 0.741`, crown pole, and submental neck-head collar seam) sampled unmatched colors on opposite UV island edges.

---

## 2. Systemic General-Purpose Fix

Implemented `harmonize_skin_uv_seams_and_nape_band()` in `src/moppet/skin/seam_and_nape_continuity.py` and wired its Blender tri-UV adapter `harmonize_skin_tri_uv_albedo()` directly into `src/moppet/stages/bake_skin_pbr.py`:

- **Pass 1 (3D Surface-Aware Nape/Collar Lab Harmonization):** Computes 3D welded-vertex `22 mm` neighborhoods over the neck and posterior nape collar (`neck_mask` + smooth posterior collar band), applies 3 iterations of isotropic CIE L\*a\*b\* surface diffusion rasterized onto the UV grid with Euclidean distance-transform gutter dilation (`6 px`) and resolution-scaled Gaussian feathering. Hard-zeroed on the anterior face (`y < -0.020 m, z > z_neck_max + 0.012 m`) so facial identity, freckles, age marks, and pores stay untouched.
- **Pass 2 (3D-Welded Cross-UV-Seam Equalization):** Identifies all 65 head+neck UV-seam vertex groups sharing 3D coordinates with distinct UVs, computes per-group target Lab means, rasterizes barycentric inward-feathered deltas across seam-adjacent faces, and dilates `10 px` outward into UV gutters so GPU bilinear filtering never bleeds seams.

---

## 3. Quantitative Verification & Evidence Summary

### Plan V4 Registered Gates (`moppet.aaa2027.v4.evidence summarize`)

| Criterion ID | Threshold | Baseline (`rex_thorbo_ni_v2` Negative Control) | Candidate (`a08_staged_d00`) | Disposition |
|---|---:|---:|---:|---|
| `A08.skin.uv_seam_de_p99` | `<= 3.0 ΔE76` | `4.510` (FAIL, max `5.714`) | **`1.447`** (max `2.078`, `n=65`) | **`SELF_CHECKED_PASS`** |
| `A08.skin.neck_band_de_max` | `<= 4.0 ΔE76` | `5.266` (FAIL, p99 `3.679`) | **`0.543`** (p99 `0.489`, `n=249`) | **`SELF_CHECKED_PASS`** |

### Additional G04 / G08 Diagnostics & Negative Controls

- **Anterior Face Identity Preservation (`y < -0.04 m, z > 1.55 m`, `n = 28,284` verts vs `a06_staged_d00`):** `mean_lab_de = 0.000000`, `p95_lab_de = 0.000000`, `max_lab_de = 0.000000` (`< 0.05` gate PASS).
- **Dielectric Metallic Factor:** `0.0` (PASS).
- **Synthetic Negative Control (`test_v4_a08_skin_continuity.py`):** Injected `~9.0 ΔE` UV seam + `~11.7 ΔE` horizontal nape band on a curved cylinder -> fails pre-check (`9.014 > 3.0`, `11.715 > 4.0`) and recovers cleanly (`<= 3.0`, `<= 4.0`) across both glTF UV and Blender tri-UV adapters (`2/2` pytest PASS, Ruff clean).
- **WebGPU Runtime Errors:** `0` page errors across 28 matched before/after `1280×1280` captures (`back`, `135_left`, `135_right`, `profile_left`, `front`, `closeup_nape_back` in `albedo`, `lit`, and `raking`).

---

## 4. Visual Evidence (`quality/aaa2027/v4/runtime/a08/captures/`)

- Rear albedo & lit: `before_ni_v2_back_albedo.png` vs `after_a08_back_albedo.png`, `before_ni_v2_back_lit.png` vs `after_a08_back_lit.png`, `before_ni_v2_back_raking.png` vs `after_a08_back_raking.png`
- Rear-oblique (`±135°`): `before_ni_v2_135_left_albedo.png` vs `after_a08_135_left_albedo.png`, `after_a08_135_right_albedo.png`
- Nape macro: `before_ni_v2_closeup_nape_back_albedo.png` vs `after_a08_closeup_nape_back_albedo.png`
- Front identity check: `before_ni_v2_front_lit.png` vs `after_a08_front_lit.png`

---

## 5. Reproduction Commands

```powershell
# Unit & negative-control tests (isolated worktree)
.venv\Scripts\ruff.exe check ..\moppet-v4-a08\src\moppet\skin\seam_and_nape_continuity.py ..\moppet-v4-a08\tests\unit\test_v4_a08_skin_continuity.py
$env:PYTHONPATH="..\moppet-v4-a08\src;src"; .venv\Scripts\python.exe -m pytest ..\moppet-v4-a08\tests\unit\test_v4_a08_skin_continuity.py -v

# Live WebGPU runtime verification + Plan V4 evidence summary
node tools/v4/runtime/a08_skin_continuity.mjs
.venv\Scripts\python.exe -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/runtime/evidence/v4-a08-staged
```

# Plan V4 — Staged Goal A07 Report: Deformation-Preserving LOD0..LOD4 & Hero Morph Memory Architecture (CB-15, CB-16, CB-17)

- **Goal:** `A07` (Audit issues: `CB-15`, `CB-16`, `CB-17`; staged in isolated branches per Plan V4 §3, ready to replay and integrate once `A02`–`A06` land; `goal_ledger.json` untouched until `A06` completes)
- **Owner:** `antigravity`
- **Staged Code Branches (Unmerged, No Push):**
  - LOD exporter & packager: `..\moppet-v4-a07` on branch `v4-a07-lod-resources` (`blender/export_lod_chain.py`, `src/moppet/export/aaa2027_packager.py`, `tests/unit/test_v4_a07_lod_and_morph_budget.py`)
  - Runtime reload disposal (`CB-17`): `..\Workbench-antigravity` on branch `v4-a00-runtime` @ `c392ce7`
- **Test Candidate (Read-Only Input):** `quality/aaa2027/v4/A02/candidates/d00_ni_v2_deterministic/03_skin/skin_baked.blend` → exported to gitignored `quality/aaa2027/v4/runtime/candidates/a07_staged_d00/hero_lod{0..4}.glb`
- **Frozen Profile:** `quality/aaa2027/evaluation-profile.yaml` (`sha256: 040c701afb88f951ed8a0a1e0c5c0c8b0ffbbe5ab99e924fbc6dcaceaeafc916` — unchanged)

---

## 1. Architectural Fixes Implemented

### CB-16 — Hero Morph Allocation Budget (`317.775 MiB → 183.952 MiB ≤ 256.0 MiB`)
- **Root cause:** `body_hd_mesh` placed ~140k motionless below-shoulder torso/limb vertices in the same glTF primitive as the morphed head, causing Three.js r187 `MorphNode` to allocate `201,981,952` bytes (`192.625 MiB`) of Float32 RGBA `DataArrayTexture` memory for 67 facial morphs across the entire full body.
- **Fix (`_split_morphed_head_and_static_torso` + `_prune_inactive_shape_keys`):**
  - Splits `_body` cleanly into:
    - `<orig_body_name>` (active head/neck/upper-shoulder faces where `max_k ||delta_k(v)|| > 1e-6 m` or `z >= 1.25 m`, preserving all 67 ARKit+viseme shape keys and full `a00_replay.py` / `lod_continuity` compatibility).
    - `<prefix>_torso_limbs_mesh` (static below-chest torso/limbs with **0 shape keys** → **`0` bytes** MorphNode texture, sharing the exact same `skin_pbr` material, armature, skin weights, UVs, and locked custom split normals across the split seam).
  - Prunes zero-displacement (`< 0.01 mm`) morph targets on auxiliary meshes (`mouth`, `tearlines`, `brows`, `lashes`, `facial_hair`) without ever touching the 67 targets on `<orig_body_name>`.
  - Head-level (`z >= 1.44 m`) rest, blink, and smile+jawOpen+viseme_aa geometry matches unsplit `d00/03_skin/skin_baked.glb` to **`<= 0.05 mm`** (`test_a07_staged_lod0_head_deformation_matches_unsplit_baseline_within_submillimeter`).

### CB-15 — Deformation, Fiber, and Oral Continuity Across `LOD0..LOD4`
- **Root cause:** `blender/export_lod_chain.py` previously called `o.shape_key_clear()` before `DECIMATE` (`arkit_missing = 52` on LOD1..4), dropped `facial_hair` to `0.0` at LOD3/4 without coverage fallback, and culled oral meshes (`oral_ratio = 0.0`) at LOD4.
- **Fix (`_decimate_preserving_shape_keys` + `_thin_card_islands_preserving_shape_keys`):**
  - Snapshots rest coordinates & all shape-key deltas prior to `DECIMATE` (`COLLAPSE`), transfers all 67 morph delta fields onto decimated vertices via `mathutils.kdtree.KDTree` (`k=4` inverse-distance weighted interpolation, exact copy when `d0 < 1e-7`), and exports `export_morph=True` on **all 5 LODs (`LOD0..LOD4`)**.
  - Replaces collapse decimation on disconnected beard cards with deterministic spatial island thinning (`1.00 / 0.55 / 0.25 / 0.10 / 0.05`), preserving crisp card UVs and exact morph weights across `LOD0..LOD4` plus explicit `moppet_fiber_coverage_bake` metadata on `LOD3..LOD4`.
  - Retains decimated oral geometry across all 5 LODs (`1.00 / 0.65 / 0.40 / 0.22 / 0.12`) plus `moppet_distant_mouth` metadata on `LOD3..LOD4`.

---

## 2. Per-LOD Metrics & Continuity Table (`d00` Staged Export)

| LOD | Total Tris | Head+Neck Tris (G03 Target) | Skin ARKit Controls (`missing`) | Oral Present | Facial Fibers | Morph Texture (`MiB`) | File Size (`MiB`) |
|---:|---:|---:|---:|---|---|---:|---:|
| `LOD0` | `298,484` | **`46,862`** (`40k–60k`) | `67` (`0`) | Yes | Yes (`1.00`) | **`183.952`** (≤ 256) | `163.793` |
| `LOD1` | `157,162` | **`21,737`** (`20k–30k`) | `67` (`0`) | Yes | Yes (`0.55`) | `88.865` | `86.295` |
| `LOD2` | `79,868` | **`10,625`** (`10k–15k`) | `67` (`0`) | Yes | Yes (`0.25`) | `48.157` | `32.638` |
| `LOD3` | `36,913` | **`4,997`** (`4k–6k`) | `67` (`0`) | Yes (+fallback) | Yes (`0.10` +fallback) | `25.369` | `14.232` |
| `LOD4` | `18,580` | **`2,420`** (`1.5k–3k`) | `67` (`0`) | Yes (+fallback) | Yes (`0.05` +fallback) | `11.436` | `7.652` |

### LOD0 MorphNode Per-Mesh Breakdown (Baseline vs Staged)
| Mesh | Baseline NI v2 (`bytes`) | Staged `v4-a07-lod-resources` (`bytes`) | Delta |
|---|---:|---:|---:|
| `*_body_hd_mesh` | `201,981,952` (`192.6 MiB`) | **`65,863,680`** (`62.8 MiB`) | **`-129.8 MiB`** |
| `hero_torso_limbs_mesh` | *(merged into body)* | **`0`** (`0.0 MiB`) | `0` |
| `*_facial_hair` | `115,802,112` (`110.4 MiB`) | `115,802,112` (`110.4 MiB`) | *(further reducible in A09 fiber rework)* |
| `*_mouth` | `13,172,736` (`12.6 MiB`) | **`9,437,184`** (`9.0 MiB`) | `-3.6 MiB` |
| `*_eye_tearline_{l,r}` + `brows` + `lashes` | `2,254,240` | **`1,784,384`** | `-0.4 MiB` |
| **Total LOD0** | **`333,211,040` (`317.775 MiB`)** | **`192,887,360` (`183.952 MiB`)** | **`-133.823 MiB` (PASS ≤ 256)** |

---

## 3. Live WebGPU Mid-Sentence Approach/Recede Silhouette IoU (`a07_lod_continuity.mjs`)

Measured in live WebGPU Studio (`v4-a00-runtime`) with active `smile + viseme_aa + gaze(10°, -4°)` across all 4 adjacent switch boundaries (`valid_foreground_masks = true`, `page_errors = 0`):

| Boundary | Switch Distance | Coverage (Hi / Lo) | Adjacent Silhouette IoU (≥ 0.96) | Active Speech Morphs (Both LODs) |
|---|---:|---|---:|---|
| `lod0 → lod1` | `1.05 m` | `33.07%` / `33.03%` | **`0.998740`** | Yes (`67` targets, `viseme_aa=0.95`) |
| `lod1 → lod2` | `1.65 m` | `21.87%` / `21.84%` | **`0.998041`** | Yes (`67` targets, `viseme_aa=0.95`) |
| `lod2 → lod3` | `2.45 m` | `17.81%` / `17.79%` | **`0.997558`** | Yes (`67` targets, `viseme_aa=0.95`) |
| `lod3 → lod4` | `3.40 m` | `14.48%` / `14.48%` | **`0.997261`** | Yes (`67` targets, `viseme_aa=0.95`) |

- **All 7 automated A07 criteria (5 staged LOD/memory + 2 `v4-a00-runtime` CB-17 reload) achieve `SELF_CHECKED_PASS`** (`0` rejected, `0` stale):
  - `A07.lod.facial_controls_retained`: `true`
  - `A07.lod.facial_fiber_continuity`: `true`
  - `A07.lod.oral_present`: `true`
  - `A07.lod.silhouette_iou_min`: `0.997261` (≥ `0.96`)
  - `A07.mem.morph_texture_mib`: `183.952 MiB` (≤ `256.0 MiB`)
  - `A07.mem.reload_texture_count_growth` (`v4-a00-runtime`): `0` (≤ `0`)
  - `A07.mem.reload_growth_pct` (`v4-a00-runtime`): `-0.003%` (≤ `5.0%`)
- **Integration Note:** Visual continuity (`VISUAL.lod_continuity`) and final A07 gate promotion must be re-run on the integrated candidate once `A02`–`A06` (and `A09` facial fiber rework) complete.

---

## 4. Reproduction Commands

```powershell
# 1. Re-export staged LOD0..4 from d00 blend using v4-a07-lod-resources worktree
$env:PYTHONPATH = "C:\Users\Public\Documents\Github\model-workflow\moppet-v4-a07\src"
.venv\Scripts\python.exe -c "from pathlib import Path; from moppet.export.aaa2027_packager import export_runtime_lod_chain; export_runtime_lod_chain(Path('quality/aaa2027/v4/A02/candidates/d00_ni_v2_deterministic/03_skin/skin_baked.blend'), Path('quality/aaa2027/v4/runtime/candidates/a07_staged_d00'), prefix='hero', material_extras_json=Path('quality/aaa2027/v4/A02/candidates/d00_ni_v2_deterministic/03_skin/material_extras.json'))"

# 2. Run A07 unit tests & Ruff in isolated worktree
.venv\Scripts\python.exe -m ruff check ..\moppet-v4-a07\blender\export_lod_chain.py ..\moppet-v4-a07\src\moppet\export\aaa2027_packager.py ..\moppet-v4-a07\tests\unit\test_v4_a07_lod_and_morph_budget.py
.venv\Scripts\python.exe -m pytest ..\moppet-v4-a07\tests\unit\test_v4_a07_lod_and_morph_budget.py -v

# 3. Run live WebGPU mid-sentence LOD continuity sweep & validate staged evidence
node tools/v4/runtime/a07_lod_continuity.mjs
.venv\Scripts\python.exe -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/runtime/evidence/v4-a07-staged
```

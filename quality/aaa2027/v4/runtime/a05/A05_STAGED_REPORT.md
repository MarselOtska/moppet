# Plan V4 Goal A05 (`CB-11` / `CB-12`) — Staged 6-Part Rigid Oral Assembly Report

- **Goal:** `A05` (Oral reconstruction, contact and speech mechanics; audit issues `CB-11`, `CB-12`)
- **Disposition:** `SELF_CHECKED` (provisional on `A02`/`A04` integration; staged on `d00_ni_v2_deterministic` in isolated branch `v4-a05-oral-anatomy`)
- **Owner:** `antigravity`
- **Date (UTC):** `2026-12-12T21:58Z`
- **Source Blend:** `quality/aaa2027/v4/A02/candidates/d00_ni_v2_deterministic/03_skin/skin_baked.blend`
- **Staged GLB (gitignored):** `quality/aaa2027/v4/runtime/candidates/a05_staged_d00/hero_lod0.glb` (`sha256: 939eb47290dd...`)
- **Code Worktrees:**
  - `..\moppet-v4-a05` (`v4-a05-oral-anatomy`): `src/moppet/oral/oral_assembly.py`, `blender/rebuild_oral_stage.py`, `tests/unit/test_v4_a05_oral_assembly.py`
  - `..\Workbench-antigravity` (`v4-a00-runtime`): `plugins/moppet/web/control-reducer.js` (`viseme_aa` de-stacking), `src/shell/moppet-materials-webgpu.js` (dark interior cavity shading, soft-wet tongue clearcoat calibration, gum shadow exclusion)
  - `moppet` (`main`): `src/moppet/rig/control_composition.py`, `tools/v4/runtime/a05_oral_phonemes.mjs`, `tools/v4/runtime/lib_evidence.mjs`

## 1. Root-Cause Diagnosis (`CB-11` / `CB-12`)

1. **Unlabelled monolithic oral primitive (`gm.oral_rigidity = 9.669 mm`):** `rex_thorbo_ni_v2_mouth` (`17,548` tris) packed 41 UV-island components (16 upper teeth, 16 lower teeth, mandibular gums, 832-tri tongue, upper gums/palate/cavity, and 6 UV-seam bridging quads) into one unlabelled primitive with mixed bone weights (`tongue` weighted across teeth and cavity).
2. **Non-rigid dental morph deformation:** Raw Vitruvian L3 morphs deformed and spread individual teeth (`2.774 mm` RMS on `jawRight`, `2.720 mm` on `jawLeft`, `2.377 mm` on `mouthRight`, `0.955 mm` on `mouthPucker`, `0.345 mm` on `jawOpen`), creating interdental triangular gaps in `viseme_O`.
3. **Planar red vestibular shelf, midline V-notch, and mouth-corner flaps (`viseme_aa` / `jaw_open`):** `comp 0` contained a detached anterior inner-lip vestibular curtain hanging below and forward of the upper central incisors, blocking the upper teeth and folding across the aperture, compounded by `viseme_aa` double-stacking `jawOpen: 0.65` on top of `viseme_aa: 0.95` (`-33.9 mm` mandible drop).
4. **Undersampled flat tongue (`832` tris < `2,000` gate):** Raw tongue failed `A05.oral.tongue_tris >= 2,000` and exhibited a flat glossy slab glare.

## 2. Systemic Fix Implemented

- **De-stacked `viseme_aa` preset:** Updated both `control-reducer.js` and `control_composition.py` (`jawOpen: 0.12, viseme_aa: 0.88, mouthLowerDownLeft: 0.18, mouthLowerDownRight: 0.18`), maintaining `<= 1e-12` JS/Python parity.
- **UV-split 6-part oral partitioning (`moppet.oral.oral_assembly` + `blender/rebuild_oral_stage.py`):** Partitions Vitruvian's unified mouth mesh deterministically on UV-split corner topology into 6 explicitly labelled primitives exporting `mesh.extras.moppet_oral_part`:

| Oral Part (`moppet_oral_part`) | Mesh Name | Verts | Tris | Morph Targets | Bone Binding | Rigid Non-Rigid RMS |
|---|---|---:|---:|---:|---|---:|
| `maxillary_teeth` | `rex_thorbo_a05_teeth_upper` | 2,000 | 3,456 | 0 | `head` (100%) | `0.000000 mm` |
| `mandibular_teeth` | `rex_thorbo_a05_teeth_lower` | 2,000 | 3,456 | 19 (SE(3)) | `jaw` (100%) | `0.000035 mm` |
| `maxillary_gums` | `rex_thorbo_a05_gums_upper` | 2,161 | 3,688 | 0 | `head` (100%) | `0.000000 mm` |
| `mandibular_gums` | `rex_thorbo_a05_gums_lower` | 1,445 | 2,474 | 19 (SE(3)) | `jaw` (100%) | `0.000035 mm` |
| `tongue` | `rex_thorbo_a05_tongue` | 1,713 | 3,328 | 19 (L1 subsurf) | `tongue` (100%) | deformable |
| `oral_cavity` | `rex_thorbo_a05_oral_cavity_mouth` | 2,173 | 3,642 | 48 | `head` (100%) | retracted behind arches |

- **Exact SE(3) Kabsch dental projection:** Projects every active morph target on `mandibular_teeth` onto its exact proper rigid transform (`R, t`) and applies the identical rigid transform to `mandibular_gums`, guaranteeing zero tooth bending, zero interdental spreading, and zero tooth-gum socket slip.
- **Anterior aperture curtain removal & dark cavity shading:** Discards the detached anterior vestibular apron spanning across the open mouth aperture, restricts `maxillary_gums` to the hard palate (`y <= ut_y_max + 2 mm`), recesses lateral buccal walls behind both arches, and calibrates `oral_cavity` as matte deep pharyngeal mucosa (`0x2b1014`, `roughness=0.80`, `clearcoat=0.0`) with softer wet tongue clearcoat (`0.06`).
- **Level-1 Catmull-Clark subdivided tongue + dorsal median sulcus:** Raises `tongue` from `832` -> `3,328` tris preserving all 19 shape keys and sculpts an anatomical longitudinal median groove and rounded lateral margins.

## 3. Verified Criteria (`quality/aaa2027/v4/runtime/evidence/v4-a05-staged/`)

| Criterion | Threshold | Baseline NI v2 | Staged A05 | Disposition |
|---|---|---|---|---|
| `A05.oral.parts_labelled` | `True` | `False` | `True` (6 parts) | `SELF_CHECKED_PASS` |
| `A05.oral.teeth_gums_tris` | `>= 6,000` | unlabelled | `13,074` | `SELF_CHECKED_PASS` |
| `A05.oral.tongue_tris` | `>= 2,000` | `832` (unlabelled) | `3,328` | `SELF_CHECKED_PASS` |
| `A05.oral.dental_nonrigid_mm` | `<= 0.05 mm` | `9.669 mm` | `0.000035 mm` | `SELF_CHECKED_PASS` |
| `A05.oral.open_pose_penetration_mm` | `<= 0.30 mm` | unverified | `0.0000 mm` (11 poses + neg control `3.54 mm`) | `SELF_CHECKED_PASS` |
| Closed-mouth oral bleed (`neutral`, `viseme_MM`) | `0 px` | — | `0 px` / `0 px` (mesh-ID pass) | PASS |
| WebGPU page errors | `0` | — | `0` | PASS |

## 4. Visual Evidence (Matched Mouth Macro Camera, Neutral Lighting)

- `before_ni_v2_viseme_aa.png` -> `after_a05_viseme_aa.png` & `after_a05_viseme_aa_oblique22.png`: Planar red vestibular shelf, midline V-notch, and lateral corner flaps removed; rigid dental arches, curved subdivided tongue, and dark pharyngeal occlusion restored.
- `before_ni_v2_viseme_O.png` -> `after_a05_viseme_O.png`: Upper red shelf, corner flaps, and tooth spreading gaps eliminated.
- `after_a05_jaw_open.png`, `after_a05_viseme_FF.png`, `after_a05_viseme_EE.png`, `after_a05_viseme_MM.png`, `after_a05_neutral.png`, `after_a05_tongue_out.png`, `after_a05_smile.png`: Clean phoneme contacts, zero closed-mouth bleed, smooth tongue protrusion without rim glare.

## 5. Reproduction Commands

```powershell
# 1. Headless Blender 5.3 rebuild of 6-part rigid oral stage on d00
& "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" -b --factory-startup --python-exit-code 1 `
  --python "..\moppet-v4-a05\blender\rebuild_oral_stage.py" -- `
  "quality\aaa2027\v4\runtime\candidates\a05_staged_d00\_rebuild_oral_stage_in.json" `
  "quality\aaa2027\v4\runtime\a05\oral_manifest.json"

# 2. Unit tests (3/3 PASS including 12 mm anterior poke negative control) & Ruff
$env:PYTHONPATH = "..\moppet-v4-a05\src;src"
.venv\Scripts\ruff.exe check ..\moppet-v4-a05\src\moppet\oral ..\moppet-v4-a05\blender\rebuild_oral_stage.py ..\moppet-v4-a05\tests\unit\test_v4_a05_oral_assembly.py
.venv\Scripts\python.exe -m pytest ..\moppet-v4-a05\tests\unit\test_v4_a05_oral_assembly.py -v

# 3. Live WebGPU mouth-macro phoneme suite & Plan V4 evidence check (5/5 SELF_CHECKED_PASS)
node tools/v4/runtime/a05_oral_phonemes.mjs
.venv\Scripts\python.exe -m moppet.aaa2027.v4.evidence summarize quality/aaa2027/v4/runtime/evidence/v4-a05-staged
```

## 6. Integration Note

`A05` formally depends on `A02` and `A03` and shares a QA checkpoint with `A04`. Once `claude` merges `A02`/`A04`, invoke `rebuild_oral_stage.py` directly on the refitted `03_skin/skin_baked.blend` before `export_lod_chain.py`, re-run `a05_oral_phonemes.mjs`, and hand `A04+A05` to `codex` for independent QA.

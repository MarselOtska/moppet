# Plan V4 — Staged Goal A11 Pre-Integration Report (A11.4): WebGPU BC7 Mode-6 `<= 256 MiB` Total Hero VRAM (`239.16 MiB`), Cylindrical Hair Normals, Velvety Tongue, Skin Meso-Detail & Coherent Brows, `c10a440` + Detached-`main` Evidence Compatibility, & Opt-In `Comfy-Org/Direct3D-v3 1.1`

- **Goal:** `A11` / `A11.4` Pre-Integration (Antigravity-owned WebGPU BC7 texture pipeline, runtime shaders, map/geometry fidelity upgrades, oral, dynamic skin, LOD/memory, skin continuity, facial fibers, optics, cache integrity, and opt-in `Direct3D-v3 1.1` adapter unified and verified across **two distinct identities & mesh topologies** under Claude's `c10a440` provenance-bound `evidence.py` AND backward-compatible with standalone detached `main`; upstream `03_skin` collar remediation `A08.2` next; `A12` final certification remains **`BLOCKED` / `NOT_CERTIFIED`**)
- **Owner:** `antigravity`
- **Unified Candidates (gitignored `.glb` + `.bc7pack` binaries; tracked build & LOD manifests in `a11_preint/` and `a11_vela_marr/`):**
  1. **Rex Thorbo (Vitruvian CC0, bearded male):** `quality/aaa2027/v4/runtime/candidates/a11_preint_d00/hero_lod{0..4}.glb` (+ `.bc7pack`)
     - **`hero_lod0.glb` SHA-256:** `45b2fd745ff2a331a6e52bc4b07b2e6365be533bbc5d2933cb0aa76379d312d8`
     - **Evidence Bundle:** `quality/aaa2027/v4/runtime/evidence/v4-a11-preint/` (**`22/22 SELF_CHECKED_PASS`**, `0` rejected, `0` failed, `0` WebGPU page errors, full `c10a440` `provenance` + `measured.source` + `coverage: "full"` verified)
  2. **Vela Marr (MPFB2 `base.001` -> `vela_marr_bald_v2_test_body`, clean-shaven female, `0` beard meshes):** `quality/aaa2027/v4/runtime/candidates/a11_preint_vela_marr/hero_lod{0..4}.glb` (+ `.bc7pack`)
     - **`hero_lod0.glb` SHA-256:** `8213e065abf216c57daf52bd33f262165eca20e3ba725bbb76a078c103d4abae`
     - **Evidence Bundle:** `quality/aaa2027/v4/runtime/evidence/v4-a11-vela-marr/` (**`22/22 SELF_CHECKED_PASS`**, `0` rejected, `0` failed, `0` WebGPU page errors, clean-shaven invariant verified)
  3. **Runtime Worktree (`v4-a00-runtime`):** `quality/aaa2027/v4/runtime/evidence/v4-a00-runtime/` (**`5/5 SELF_CHECKED_PASS`** refreshed via `refresh_v4_a00_worktree_evidence.mjs`; historical failing baselines in `evidence/*.json` and `evidence/forma-workflow/*.json` preserved **byte-for-byte untouched**)
  4. **Cache Integrity (`A01`):** `quality/aaa2027/v4/A01/evidence/A01.cache.tampered_reuse.json` (**`1/1 SELF_CHECKED_PASS`**, `16/16` fault scenarios, dual `c10a440` + detached-`main` compatibility verified by monkeypatched regression lock)
- **Paired Before/After + Hard Raking Visual Evidence for Codex QA:**
  - `quality/aaa2027/v4/runtime/a11_preint/captures/a11_4_vs_a11_3b_paired_comparison.png` (`A11.3b @ a1502af` vs `A11.4` across Rex neutral eyes/skin, open mouth `viseme_aa`, beard/philtrum/lips macro, held full blink `1.0`, Vela Marr eyes/brows, plus zero-fill `hard_side` raking light eye macro & Vela full blink `1.0`)
  - Zero-fill hard raking side-light macro: `quality/aaa2027/v4/runtime/a11_preint/captures/a11_closeup_eyes_raking.png`
- **Frozen Evaluation Profile:** `quality/aaa2027/evaluation-profile.yaml` (`sha256: 040c701afb88f951ed8a0a1e0c5c0c8b0ffbbe5ab99e924fbc6dcaceaeafc916` — unchanged)
- **Active Staged Code Revisions (Local Commits Only, No Push):**
  - `..\Workbench-antigravity` (`v4-a00-runtime` @ `d3b6e5f`): native WebGPU `bc7-rgba-unorm[-srgb]` `.bc7pack` loader (`THREE.CompressedTexture(RGBA_BPTC_Format)` with zero RGBA8 leak), satin skin clearcoat, velvety moist tongue roughness remap (`[0.54..0.76]` overriding `Mouth_Roughness` `0.27` enamel gloss), warm-keratin matte beard/brow specular/sheen calibration, soft eye-occlusion rim (`smoothstep(0.62, 0.96)`, max opacity `0.11`), plus `A11.3b` cornea/tearline/hair/correctives (`9/9` `node --test` PASS)
  - `..\moppet-v4-a05` (`v4-a05-oral-anatomy` @ `ccd251c`), `a06` (`f3cc76a`), `a07` (`ea9b489`), `a08` (`a4de87f`), `a09` (`3a5f480`)

---

## 1. `A11.4` Engineering & Visual Fidelity Upgrades (`bc7_pack.py`, `aaa_fidelity_maps.py`, `d3b6e5f`)

All improvements are general-purpose pipeline/shader changes with zero per-character overrides:

1. **Native WebGPU BC7 Mode-6 Texture Pipeline (`<= 256 MiB` Total Hero Resident VRAM — `bc7_pack.py`, `moppet-materials-webgpu.js`):**
   - **Root cause:** Uncompressed RGBA8 textures consumed `251.333 MiB` with mipmaps on Rex LOD0 (`441.565 MiB` total incremental hero VRAM, exceeding the `256.0 MiB` G12 hero budget).
   - **Fix:** Implemented vectorized Khronos BC7 Mode-6 compression (`16 B / 4×4 block = 1 B/px`, gamma-correct sRGB and unit-renormalized tangent-normal mipchains down to `1×1`, PSNR `>= 42 dB`, exact `0/255` alpha endpoints) writing `<glb>.bc7pack` (`CBBC7PK1`) sidecars while keeping lossless PNGs inside `.glb` for Blender Cycles & Python evaluators. `moppet-materials-webgpu.js` loads `.bc7pack` when `device.features.has('texture-compression-bc')` and retires uncompressed `ImageBitmap`s before first render; pruned 7 upper-orbital `< 0.65 mm` RBF-leakage morphs on `facial_hair` (`-13.9 MiB`, leaving all `67` skin ARKit controls untouched).
   - **Result:** Rex LOD0 texture VRAM dropped **`251.333 -> 62.834 MiB`** (`-188.50 MiB`), and **total incremental 1× hero logical GPU VRAM dropped `441.565 -> 239.164 MiB <= 256.0 MiB`** (`16.84 MiB` under budget, `0` errors, `0` fallbacks, `0.00%` 10× reload leak).
2. **Cylindrical + Skin-Conformed Facial-Hair Card Normals & Keratin Roughness (`conform_facial_hair_card_normals_to_skin`, `buildHairCardNodeMaterial`):**
   - **Root cause:** Both `skin_albedo` (`min (R-B)/R = 0.356`) and `facial_hair COLOR_0` (`min warm = 0.379`) had zero grey texels/vertices; the razor-sharp silvery-grey philtrum patch in both Cycles and WebGPU was white dielectric/sheen specular reflection on flat ribbon quads whose cross-ribbon normals flipped `N.x` sign across the philtrum parting line `x = 0` (`p90 |N·H| = 0.954`).
   - **Fix:** Blends facial-hair card normals toward `normalize(0.76 * N_skin + 0.24 * N_card + cyl_cross_width)`, re-orthonormalizes `TANGENT`, sets glTF `roughnessFactor = 0.62` for Blender Cycles parity, and calibrates WebGPU hair roughness (`0.58`), specular (`0.20`), and warm-keratin sheen (`0.14`). **Result:** Philtrum silvery-grey step 100% eliminated in both Cycles-64 and WebGPU (`a11_closeup_beard.png`, `a11_mouth_viseme_aa.png`).
3. **Velvety Moist Tongue Optics (`buildOralNodeMaterial`):**
   - **Root cause:** Shared `Mouth_Roughness` (`G = 0.259..0.301`) gave the tongue mirror-plastic gloss (`0.258`) + `0.14` clearcoat.
   - **Fix:** Remapped `isTongue` `roughnessNode` into `[0.54..0.76]` with subtle `0.06` clearcoat (`0.48` roughness) while preserving glossy wet enamel teeth (`IOR 1.56`, `clearcoat: 0.65`) and wet gums. **Result:** Plastic tongue highlight eliminated (`a11_mouth_viseme_aa.png`).
4. **Skin Age/Meso-Detail Restoration, Lip Pleats, TPDF Dithering & Sub-Beard Matting (`aaa_fidelity_maps.py`, `moppet-materials-webgpu.js`):**
   - Restored coherent linear crease retention (`0.34..0.92` normal, `0.38..0.88` albedo, `0.95/0.92` fine detail) for authentic forehead/glabellar/crow's-feet age structure, added vertical lip vermilion micro-pleats, deterministic triangular-PDF dithering (`±0.5/255`) before 8-bit PNG encoding (killing cheek contour rings), pore roughness micro-variance, and sub-beard skin matting (`roughness >= 0.72`, `oilZone = 0` under beard roots; automatic no-op on clean-shaven Vela Marr).
5. **Coherent 2,400-Hair Herringbone Eyebrow Shell Atlas & Staggered Tapered Eyelashes (`upgrade_eyebrow_atlas_feathered_hairs`, `upgrade_eyelash_atlas_tapered_hairs`):**
   - Replaced sparse 620-stroke criss-cross brow lattice with 2,400 coherent spine-converging hairs + soft follicular spine core + strict `0.0` 6-px 4-border fade sampled from dark supraorbital hair pigment (`p8..p22 * 0.58`), and staggered eyelash fiber lengths (`0.64..0.96`) with quadratic distal tip taper + softened eye-occlusion rim.
6. **Dual `c10a440` + Detached-`main` Provenance Compatibility & Opt-In `Comfy-Org/Direct3D-v3 1.1` Adapter:**
   - Updated `dag_service.py`, `lib_evidence.mjs`, and all A00/A11 verifiers to emit Claude's `c10a440` `provenance` + `criterion` fields while guarding `make_record(source=...)` via `inspect.signature` so standalone detached `main` never raises `TypeError` (locked by unit test `test_a01_cli_verifier_detached_main_legacy_evidence_compat`).
   - Downloaded all 4 owner-directed `Comfy-Org/Direct3D-v3 1.1` weights (`6.5 GB`: `dino_v3_vit_h_bf16` + `512/1024/1536` `int8_convrot`) to `ComfyUI-Shared\models`, recorded SHA-256 checksums + MIT (`wushuang98/Direct3D-V3`) + DINOv3 License in `model-registry.json` / `license-manifest.json`, exposed in `moppet doctor`, and wired opt-in headless adapter `src/moppet/stages/direct3d_v3_refiner.py` + `assets/workflows/direct3d_v3_multiview_1536_api.json` (default `moppet build` and `A11.4` remain 100% independently runnable without invoking it).

---

## 2. Two-Identity Cross-Topology Verification (`22/22` Rex + `22/22` Vela Marr + `5/5` Worktree + `1/1` A01)

All `50` passing records independently validate under `c10a440` `moppet.aaa2027.v4.evidence:check_record` with explicit `provenance`, `coverage: "full"`, and verified `measured.source` JSON pointers (`0` rejected, `0` failed, `0` WebGPU page errors, `0` shader fallbacks):

| Criterion ID | Threshold | Rex Thorbo (`a11_preint_d00`) | Vela Marr (`a11_preint_vela_marr`) | Disposition |
|---|---|---|---|---|
| `A00.camera.preset_angle_max_err_deg` | `<= 0.05 deg` | **`0.0000 deg`** | **`0.0000 deg`** | `SELF_CHECKED_PASS` |
| `A00.aov.radiance_vs_parameter_labelled` | `== true` | **`true`** (`17` modes) | **`true`** (`17` modes) | `SELF_CHECKED_PASS` |
| `A01.cache.tampered_reuse` *(A01)* | `<= 0` | **`0`** (`16/16` faults) | **`0`** (`16/16` faults) | `SELF_CHECKED_PASS` |
| `A03.control_order.max_abs_weight_delta` | `<= 1e-6` | **`0.000000`** (`397` ch) | **`0.000000`** (`214` ch) | `SELF_CHECKED_PASS` |
| `A04.eye.assembly_well_formed` | `== true` | **`true`** | **`true`** | `SELF_CHECKED_PASS` |
| `A05.oral.parts_labelled` | `== true` | **`true`** (`6` parts) | **`true`** (`6` parts) | `SELF_CHECKED_PASS` |
| `A05.oral.teeth_gums_tris` | `>= 6,000` | **`13,074`** | **`9,344`** | `SELF_CHECKED_PASS` |
| `A05.oral.tongue_tris` | `>= 2,000` | **`3,328`** | **`7,168`** | `SELF_CHECKED_PASS` |
| `A05.oral.dental_nonrigid_mm` | `<= 0.05 mm` | **`0.000035 mm`** | **`0.000001 mm`** | `SELF_CHECKED_PASS` |
| `A05.oral.open_pose_penetration_mm` | `<= 0.30 mm` | **`0.0000 mm`** (`0 px` bleed) | **`0.0000 mm`** (`0 px` bleed) | `SELF_CHECKED_PASS` |
| `A06.wrinkle.neutral_lab_de` | `<= 0.50` | **`0.000000`** (5 lights) | **`0.000000`** (5 lights) | `SELF_CHECKED_PASS` |
| `A06.wrinkle.normal_delta_deg` | `>= 2.50 deg` | **`3.4849 deg`** | **`4.5552 deg`** | `SELF_CHECKED_PASS` |
| `A06.wrinkle.asymmetry_ratio` | `>= 3.00` | **`12.567`** | **`9.816`** | `SELF_CHECKED_PASS` |
| `A07.lod.facial_controls_retained` | `== true` | **`true`** (`67` across LOD0..4) | **`true`** (`67` across LOD0..4) | `SELF_CHECKED_PASS` |
| `A07.lod.facial_fiber_continuity` | `== true` | **`true`** (bearded + fallback) | **`true`** (clean-shaven `0` beards) | `SELF_CHECKED_PASS` |
| `A07.lod.oral_present` | `== true` | **`true`** | **`true`** | `SELF_CHECKED_PASS` |
| `A07.lod.silhouette_iou_min` | `>= 0.96` | **`0.997335`** | **`0.995710`** | `SELF_CHECKED_PASS` |
| `A07.mem.morph_texture_mib` | `<= 256.0 MiB` | **`148.260 MiB`** (`146.752` static) | **`25.115 MiB`** (`23.607` static) | `SELF_CHECKED_PASS` |
| `A07.mem.reload_growth_pct` | `<= 5.0%` | **`-0.0071%`** (10 cycles) | **`0.0000%`** (10 cycles) | `SELF_CHECKED_PASS` |
| `A07.mem.reload_texture_count_growth` | `<= 0` | **`0`** | **`0`** | `SELF_CHECKED_PASS` |
| `A08.skin.uv_seam_de_p99` | `<= 3.0` | **`1.209`** (`65` seam groups) | **`0.846`** (from `41.371`, `377` groups) | `SELF_CHECKED_PASS` |
| `A08.skin.neck_band_de_max` | `<= 4.0` | **`0.599`** (`148` neck verts) | **`0.783`** (from `6.973`, `955` verts) | `SELF_CHECKED_PASS` |
| `A09.brow.max_root_gap_mm` | `<= 0.80 mm` | **`0.2810 mm`** (`216` roots) | **`0.2811 mm`** (`216` roots) | `SELF_CHECKED_PASS` |

### Canonical 64-Sample Cycles (`AgX`) vs Live WebGPU Optics
- **Rex Thorbo (`294,822 px`):** Mean Lab ΔE = **`4.8926 <= 6.5`** (P95 `7.6834`), Backlit ear luma ratio = **`1.3427 >= 1.15`**, Zero-light emission = **`0.000000`**, 16f beard shimmer MAD = **`0.005596 <= 0.015`**.
- **Vela Marr (`329,746 px`):** Mean Lab ΔE = **`2.7784 <= 6.5`** (P95 `4.3127`), Backlit ear luma ratio = **`1.2830 >= 1.15`**, Zero-light emission = **`0.000000`**, Clean-shaven invariant = **`0` beard/stubble meshes**.

---

## 3. Real `2560×1440` WebGPU Runtime Performance, Resident LOD Sweep & `<= 256 MiB` BC7 VRAM (`perf_1440p_metrics.json`)

Measured undisturbed via `node tools/v4/runtime/a11_perf_1440p.mjs` on **NVIDIA GeForce RTX 4090** (`driver 621.47`, `WebGPUBackend`, `isFallbackAdapter=false`, `2560×1440` `pixelRatio=1`, uncapped RAF):

| Workload (`2560×1440`) | Tris / Meshes | RAF P50 / **P95** (`ms`) | CPU Work P95 (`ms`) | Budget Verdict |
|---|---:|---:|---:|---|
| `0x_empty_scene` | `0` / `0` | `2.9` P95 | — | Baseline (`324.21 MiB` 1440p studio env/post) |
| `1x_hero_lod0_static` | `299,504` / `19` | **`3.8`** P95 | — | **`<= 16.67 ms` PASS** (incr **`+0.9 ms <= 2.0 ms`**) |
| `1x_hero_lod0_talking_orbit` | `299,504` / `19` | **`3.4`** P95 | **`0.4`** incr | **`<= 16.67 ms` PASS** (incr **`+0.5 ms <= 2.0 ms`**) |
| `3x_heroes_lod0_talking_gameplay` | `898,512` / `57` | **`4.9`** P95 | — | **`<= 16.67 ms` PASS** (`0` fallbacks, `<= 16` samplers) |
| `bidirectional_lod_sweep_talking` (`LOD0..4..0` resident) | `299,504 -> 18,580 -> 299,504` | max P95 **`7.6`** (`0.5 ms` switch) | — | **`<= 16.67 ms` PASS** (`auto_lod_hysteresis_verified = true`) |
| **1× Hero Incremental Resident GPU VRAM (BC7)** | `14` BC7 packs (`62.83 MiB`) + morph (`146.75 MiB`) + geom (`29.58 MiB`) | **`239.164 MiB`** (`563.374 - 324.210`) | — | **`<= 256.0 MiB` PASS** (`16.836 MiB` headroom!) |

### Honest Open Items Recorded (Do Not Waive)
1. **Upstream `03_skin` Bake Collar / Shoulder / Neck-Stubble (`A08.2` — Claimed by Antigravity):** Raw `03_skin` `skin_baked.blend` still exhibits a stepped collar edge, grey shoulder synthesis bands, and etched neck stubble upstream of runtime finalization (exposed by Codex's `skin05` Cycles renders); next immediate task in `src/moppet/stages/bake_skin_pbr.py` & `src/moppet/skin/*` along with memory-lean slab `uv_dilate`.
2. **Upstream `A02`/`A04` Lid-Solver & Combination Poses (Claude's Lane) & Upstream Fit Lash/Brow Binding (Codex's Lane):** Full lid-solver + attachment carry integration awaits Claude's `runtime_finalize` and Codex's `apply_face_fit.py` updates.
3. **External Certification Gates (`A12`):** Independent Codex QA visual review, `>= 50` unseen identity cohort, mid-tier GPU profiling, and 3-reviewer blind panel remain external blockers (`NOT_CERTIFIED`).

---

## 4. Commercial Rights & Model/Dependency License Audit

Audited `quality/aaa2027/model-registry.json` and `quality/aaa2027/license-manifest.json`:
- **Active Release-Eligible Stack (`0` quarantined weights invoked):** `mediapipe_face_landmarker` (`Apache-2.0`), `dinov2_large` (`Apache-2.0`), `vitruvian_cc0_base` (`CC0-1.0`), `mpfb2_hd_base` (`CC0-1.0`), `marigold_v2_albedo` (`Apache-2.0` + `Qwen-Image-Edit-2509` `Apache-2.0`), `pixal3d_mv` (`MIT` + DINOv3 License, owner-approved), `direct3d_v3_1_1` (opt-in adapter only, owner-directed 2026-12-12, `MIT` `wushuang98/Direct3D-V3` + DINOv3 License `facebook/dinov3-vith16plus-pretrain-lvd1689m`, all 4 local weight SHA-256s recorded), `moppet` / `moppet_core` / `three.js r187` / `directed-lighting` (`MIT`).
- **Quarantined Models (`quarantined_from_release = true`, verified absent):** `marigold_normals_and_iid_v1_1`, `qwen_image_2_1_edit`, `blip_3d_and_hunyuan3d`.

---

## 5. Reproduction Commands

```powershell
# 1. Build & verify Rex Thorbo unified LOD0..4 (+ BC7 packs) + 22 gates + 1440p perf/VRAM sweep
.venv\Scripts\python.exe tools\v4\runtime\build_a11_preint_candidate.py
node tools/v4/runtime/a11_preint_verification.mjs
node tools/v4/runtime/a11_perf_1440p.mjs

# 2. Build & verify Vela Marr (MPFB2 clean-shaven female) cohort LOD0..4 (+ BC7 packs) + 22 gates
.venv\Scripts\python.exe tools\v4\runtime\build_a11_vela_marr_cohort.py
node tools/v4/runtime/a11_vela_marr_verification.mjs

# 3. Refresh v4-a00-runtime worktree evidence (preserving historical failing baselines) & paired sheet
node tools/v4/runtime/refresh_v4_a00_worktree_evidence.mjs
.venv\Scripts\python.exe tools\v4\runtime\build_a11_paired_comparison.py

# 4. Run A01 + all 37 Antigravity/BC7/Direct3D-v3/skin pytest tests + 9 Workbench JS tests + Ruff
.venv\Scripts\python.exe -m moppet.aaa2027.dag_service --verify-a01
.venv\Scripts\python.exe -m pytest tests/unit/test_direct3d_v3_refiner.py tests/unit/test_v4_bc7_pack.py tests/unit/test_v4_a01_cache_integrity.py tests/unit/test_v4_a00_runtime_evidence.py tests/unit/test_v4_a03_control_composition.py tests/unit/test_v4_a11_preint_bundle.py tests/unit/test_g04_g05_skin_pbr.py tests/unit/test_skin_and_hair.py -v
node --test ..\Workbench-antigravity\plugins\moppet\web\control-reducer.test.js
```

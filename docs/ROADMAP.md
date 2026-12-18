# Moppet Consolidated Roadmap & Status

This document consolidates the former root planning, handoff, and ledger files (`MOPPET_PLAN_V4_AUDIT_REMEDIATION.md`, `plan.md`, `planv6.md`, `planv7.md`, `GOAL.md`, `HAIR_GOAL_LEDGER.md`, `HAIR_AGENT_HANDOFF.md`, `HAIR_ENGINE_V3_HANDOFF.md`, and `HAIR_ENGINE_V4_HANDOFF.md`) into a single reference. Verbatim historical copies remain permanently preserved on GitHub under `rollback/2026-12-14-local-main` and `rollback/2026-12-14-dirty-wip`.

---

## 1. Non-Negotiable Governance Rules

- **Clean-room commercial-safe architecture:** Implement from mathematical descriptions and independently authored code; record provenance and SPDX licenses. Do not incorporate Reallusion assets, non-commercial weights (e.g., CC BY-NC) into shipping code, or ambiguous-rights third-party datasets without explicit owner approval.
- **No character-specific hacks:** Character names (`rex_thorbo`, `vela_marr`, etc.) are evaluation cases only—never production branches, hardcoded per-subject offsets, manual camera masks, or hand-groomed test exceptions.
- **Headless reproducibility:** Reconstruction, baking, rendering, evaluation, and export run headlessly with deterministic seeds, SHA-256 input/output manifests, and frozen camera/lighting/tone-mapping rigs for paired comparisons.
- **Three separate outcomes (no self-certification):** Report **(1) engineering pass**, **(2) independent human visual review**, and **(3) release/legal approval** separately. Automated tests and VLMs are triage tools, never visual certification.
- **Frozen thresholds & sealed splits:** Never weaken `eval/thresholds.yaml` or `quality/aaa2027/evaluation-profile.yaml`. Retired hair sealed bands (`900,000..999,999`, `1,000,000..1,099,999`, `1,100,000..1,199,999`, `1,200,000..1,299,999`) must never be reused; next unused band is **`1,300,000..1,399,999`**.

---

## 2. Workstream A — Digital-Human Head, Skin, Rig & Runtime (Plan V4: A00–A12)

Target: 2027/28 AAA hero head, neck, shoulders, skin, eyes, oral anatomy, facial fibers, and real-time Three.js / WebGPU delivery (`quality/aaa2027/v4/goal_ledger.json`).

### Goal Queue & Consolidated Branch State (`v4-consolidated-clean`)

| Goal | Scope | Key Modules / Tests Consolidated | Status |
| :--- | :--- | :--- | :--- |
| **A00** | Truthful gates, criterion evidence, frozen profiles, scene node keys | `src/moppet/aaa2027/v4/{evidence,geom_metrics,glb_scene,ledger}.py`, `tools/v4/a00_*.py` | Engineering consolidated; runtime Studio hash evidence refresh needed after Workbench updates |
| **A01** | Cache integrity, atomic outputs, immutable ingest masks, Vitruvian CC0 provenance | `src/moppet/aaa2027/dag_service.py`, `src/moppet/core/paths.py`, `src/moppet/skin/mask_refine.py` | Engineering consolidated |
| **A02** | Identity-specific anatomy, deterministic fit, origin-invariant anchors, sparse accessors, runtime finalize | `src/moppet/stages/{ingest,features,refine_face}.py`, `src/moppet/fit3d/{identity_refine,profile_cam,metric_relief}.py`, `src/moppet/aaa2027/v4/runtime_finalize.py` | Engineering consolidated; clean fresh renders queued |
| **A03** | Deterministic per-frame control composition, gaze, lipsync, neck lineage routing | `src/moppet/rig/control_composition.py`, `src/moppet/anim/lipsync.py`, `tests/unit/test_v4_a03_control_composition.py` | Engineering approved (R2); visual check on fresh renders |
| **A04** | Collision-constrained eyelids & ocular integration | `src/moppet/aaa2027/v4/lid_solver.py`, `tests/unit/test_v4_a04_lid_solver.py` | Lid solver consolidated; ocular geometry/canthus follow-up open (`rollback/2026-12-14-v4-antigravity2-ocular-optics`) |
| **A05–A06** | Oral anatomy, phoneme mechanics, dynamic wrinkle strain maps, body/neck deformation | `blender/build_vitruvian_cc0.py`, `src/moppet/skin/pbr_maps_aaa2027.py` | Core merged; secondary anatomy & full-body WIP archived in `rollback/2026-12-14-v4-claude{2,3}-*` |
| **A07** | Deformation-preserving LOD0–4 chain & Khronos glTF 2.0 compliance | `blender/export_lod_chain.py`, `src/moppet/core/mesh_io.py`, `src/moppet/export/glb_conformance.py` | Engineering consolidated (`0` Khronos errors/warnings) |
| **A08** | Relightable 4K skin PBR, collar/sagittal UV seams, metric relief, vermilion, polar iris | `src/moppet/stages/bake_skin_pbr.py`, `src/moppet/skin/{collar_continuity,pbr_maps_aaa2027}.py` | Engineering consolidated; wet-caruncle recovery & tearline shadow-ray isolation ready for fresh renders |
| **A09–A10** | Facial fibers (lashes, brows, beard attachment) & Cycles/WebGPU shader parity | `blender/build_facial_hair.py`, `src/moppet/fit3d/facial_hair_surface.py`, `web/moppet-materials-webgpu.js` | Engineering consolidated; fresh paired neutral/raking renders required |
| **A11** | Integrated Workbench WebGPU runtime (BC7 VRAM <= 256 MiB, single-root LOD, 1440p perf) | `tools/v4/runtime/*.mjs`, `Workbench-antigravity` `v4-antigravity-a11-lod-single-root` | Resident LOD R2 approved; standalone count-reload (`1->2->1`, `1->0->1`) & family-resync R4 pending in Workbench |
| **A12** | Fresh sealed evaluation & external human panel certification | `eval/run_all.py`, `quality/aaa2027/evaluation-profile.yaml` | **Not started / `VISUAL_SIGNOFF_PENDING`** |

---

## 3. Workstream B — Hair Fidelity, Grooming, Retargeting & Runtime (V3–V7: Goals 00–81)

Target: automatic reference-image-to-production strand groom reconstruction, character-independent retargeting, physically plausible motion, and offline/real-time parity.

### Architecture (Preserve & Evolve)

- **Canonical representation:** Scalp-anchored clamped cubic B-spline guides (`2,048` adaptive), `125K` explicit strands, hierarchical lock/micro-clump/fiber structure, lossless `.cbhair` v3 codec (`src/moppet/hair/`).
- **Render tracks:**
  - **Track 1 (Offline reference):** Blender Cycles thick curves (`Principled Hair` CHIANG / HUANG, 32 bounces, 8-light studio calibration).
  - **Track 2/3 (Inverse & real-time):** Cylindrical 3DGS, Bishop-frame ribbon 3DGS, WebGPU WGSL directional-cavity strand shader, derived alpha-hashed hair cards, and Unreal Engine 5.9 Groom Alembic export.
- **Priors & physics:** Clean-room procedural corpus + trained MIT neural priors (`benchmarks/hair/runs/goal07_priors*`, `goal24_priors_10k/v5_local_patch_prior_10k.pt`), ADMM Cosserat rod solver (`admm_cosserat_rod.py`), and neural motion distillation (`motion_v2.py`).

### Historical Milestones & Audit Dispositions

- **V4–V6 (`/goal 00–63`):** Reached **`ENGINEERING_PASS / VISUAL_AND_LEGAL_SIGNOFF_PENDING`** (`aaa_certified: false`). Delivered lossless `.cbhair` v3, 8-light Cycles EXR rig, 36 clean-room scalp geometries, hairline-anchored anatomical retargeting, live UE 5.9 Groom import/cook (`62.5K` curves), Chrome WebGPU WGSL shader (`~3 ms` p50), and retired Sealed-V4 band (`1,200,000..1,299,999`). Legacy legal items `P1–P4, P6–P8` remain pending human legal review; external commissioned artist control grooms remain `BLOCKED_DATA`.
- **V7 Audit-Driven Recovery (`/goal 64–81`):** Independent audit rejected AAA/cinematic visual signoff and prioritized fixing visible structural defects over metrics:
  1. **Delivery-surface binding:** Bind scalp and facial hair roots directly to the actual evaluated/deformed rendered surface (`<= 0.1 mm` drift), eliminating surface mismatch between fitted and Cycles/runtime meshes.
  2. **Source hairstyle fidelity:** Recover true lock separation, parting, staggered ends, asymmetric volume, and platinum light transmission on blonde hair, plus irregular multi-direction spikes and natural skin-visible stubble/whiskers on facial hair.
  3. **Optical coverage parity:** Calibrate sparse fiber alpha/radiometry against Cycles rather than matching dense silhouettes alone.
  4. **Transfer, rest equilibrium & runtime:** Preserve source silhouette during cross-head swaps (no crown height drift or forehead fringe collapse), establish zero-wind rest equilibrium before wind/motion tests, and deliver true real-time WebGPU strands.
  - Active V7 worktree commits are archived on GitHub under `rollback/2026-12-14-hair-v7-codex`, `rollback/2026-12-14-hair-v7-neon`, and `rollback/2026-12-14-hair-v7-neon2`.

---

## 4. Next Immediate Actions (Fresh-Render Restart)

1. Run fresh headless `--pipe deterministic` builds from clean reference inputs into `out/` on `v4-consolidated-clean` and inspect Cycles + Workbench WebGPU neutral/raking/oblique renders.
2. Complete the remaining standalone A11.9 count-reload/family-resync R4 fix in `Workbench-antigravity` and refresh A00 runtime evidence hashes.
3. Isolate and visually verify the eye-canthus/tearline shader & wet-caruncle recovery on fresh `B0` renders (holding socket geometry separately).
4. Selectively integrate reviewed WIP lanes (`antigravity2` ocular, `claude2` secondary anatomy, `claude3` body deformation, `hair/v7-*`) one verified milestone at a time from their GitHub rollback tags.

---

## 5. GitHub Rollback & Archive Map (`MarselOtska/moppet`)

> These tags live in the private development archive. The public repository starts from a single snapshot
> commit and does not carry them, so the `rollback/...` and `checkpoint/...` references in this document
> cannot be checked out from it.

| Tag | Contents |
| :--- | :--- |
| `checkpoint/2026-12-14-v4-consolidated-clean` | Clean consolidated V4 codebase after 464.6 GB purge |
| `rollback/2026-12-14-origin-main` | Pre-cleanup remote `main` (`da098fb`) |
| `rollback/2026-12-14-local-main` | Pre-cleanup local `main` (`f6323d5`, contains all original root `.md` files verbatim) |
| `rollback/2026-12-14-dirty-wip` | Snapshot of pre-cleanup uncommitted working tree |
| `rollback/2026-12-14-v4-{codex-identity,antigravity-a03,antigravity-a08-glb,claude-a02}` | Individual V4 lanes merged into `v4-consolidated-clean` |
| `rollback/2026-12-14-v4-{claude2-secondary-anatomy,claude3-body-deformation,antigravity2-ocular-optics}` | Archived experimental/WIP V4 lanes |
| `rollback/2026-12-14-hair-v7-{codex,neon,neon2}` | Archived V7 hair worktrees (including dirty WIP) |
| `rollback/2026-12-14-moppet-v4-consolidated` & `...-v4-a05..a09` | Historical V4 consolidation and stage branches |

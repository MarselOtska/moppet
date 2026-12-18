# Moppet — Hair Fidelity Roadmap: 2026/27 AAA

Agent-agnostic execution contract for one or more implementation agents, with independent release validation (`agy-crybaby` worktree).

- **Target:** Automatic reference-image-to-production-groom reconstruction, offline and real-time (Track 1 Cycles prioritized as hero offline reference).
- **Scope:** Scalp hair, facial hair, materials, export, motion, LODs, and automated quality assurance.
- **Basis:** Moppet Hair Pipeline & Rendering Approaches Technical Review Brief, plus Rex Thorbo v5 and Vela Marr v3/iter5/iter7 proof sheets.
- **Worktree / Branch:** `agy-crybaby` branched from `main` (`f8b84fc`).

## Non-Negotiable Constraints
1. Preserve the clean-room, MIT-distributable architecture. Implement from mathematical descriptions and independently authored code; never copy restricted source, weights, assets, datasets, or shaders. Record provenance and SPDX identifiers for dependencies, training data, and generated assets.
2. Retain the canonical scalp-anchored groom as source of truth. Cycles, cylindrical 3DGS, Bishop 3DGS, cards, and Unreal consume equivalent geometry and physical material intent with documented LOD/representation differences.
3. Zero character-name branches, zero per-character parameter sets, zero hard-coded camera masks, zero reference-texture projections at runtime, zero hand-groomed test-character exceptions.
4. Headless execution is mandatory for reconstruction, training, rendering, evaluation, and export; engine integration uses unattended editor/commandlet runs.
5. Freeze base head geometry, camera calibration, lighting, crop, and tone mapping during paired hair comparisons.
6. Never bake view-specific lighting or specular highlights into intrinsic pigment. Never improve IoU by inflating opacity, strand width, masks, or caps at the expense of physical realism.
7. Preserve true root binding (`<= 0.1 mm` drift), intended strand lengths, scalp/face separation, animation readiness, and API/serialization compatibility.
8. Never replace visual evaluation with one scalar; check worst views and produce comparable proof sheets.
9. **Agent-Agnostic Review Honesty:** A same-agent replay is useful reproducibility evidence (`review_status: SELF_CHECKED`), NOT independent review (`INDEPENDENTLY_REVIEWED`). Keep engineering completion (`ENGINEERING_PASS`) strictly separate from independent human visual signoff (`VISUAL_SIGNOFF_PENDING`).

## Goals Checklist (`/goal 00` – `/goal 19`)
- [x] `/goal 00` — Audit, reproduce and establish the baseline (`f6dadb1`)
- [x] `/goal 01` — Repair evaluation, splits and camera/mask validity (`931a3d4`)
- [x] `/goal 02` — Validate canonical representation and isolate rendering from geometry (`c165a7b`)
- [x] `/goal 03` — Improve sparse-view acceptance volume and visibility (`5daef5b`, v4.2 observed-limb upgrade `8a96d06`)
- [x] `/goal 04` — Reconstruct scalp zones, hairline, parting and roots (`07c4aae`)
- [x] `/goal 05` — Resolve 3D orientation, root-to-tip connectivity and guide capacity (`8c58300`)
- [x] `/goal 06` — Build clean-room procedural groom corpus (`cdbe437`, scaled to 2,000 grooms `8a96d06`)
- [x] `/goal 07` — Train and compare 360° priors (`b9f170c`, 32-mode `SpectralViT v2` + observed-only inverse refinement `8a96d06`)
- [x] `/goal 08` — Rebuild salon expansion quality and strand-scale detail (`e6403ea`, v4.2 medial-only nape lift & silky/spiky upgrade `8a96d06`)
- [x] `/goal 09` — Recover intrinsic hair pigment and variation (`51ae8df`, v4.2 root-band & lock-correlated streaks `8a96d06`)
- [x] `/goal 10` — Bring Cycles to offline reference quality (`9b414fd`, v4.2 Track 1 1:1 fidelity & Cycles wind MP4 `8a96d06`)
- [x] `/goal 11` — Facial hair, beard and brows/eyelashes integration (`1555b53`, v4.2 translucent 42K salt-and-pepper stubble `8a96d06`)
- [x] `/goal 12` — Align Gaussian and Bishop backends with canonical groom (`2f4bd05`)
- [x] `/goal 13` — Clean-checkout audit and adversarial regression (`86db982`, `review_status: SELF_CHECKED`)
- [x] `/goal 14` — Dynamics and deformation fidelity (`5fd9544`)
- [x] `/goal 15` — Verify Unreal groom in a real engine (`95a7bf7` — live UE 5.9.0-61469031)
- [x] `/goal 16` — Browser runtime and WebGPU representation (`0033d1a` — live Chrome 1080p WebGPU)
- [x] `/goal 17` — Production asset packaging, LOD and scale (`eb2c893`, buzz-cut LOD floor CLOSED `ISSUE-G18-03` in `8a96d06`)
- [ ] `/goal 18` — Sealed independent validation and visual signoff (`9c10276` PARTIAL `6/7` gates PASS on `sealed_v2` `1000001..1000012`: `0.8798` 4v HoIoU, `0.9801` LOD, `3.41%` bleed, `0.0908` gap vs `<=0.08`; next unused band `1100000..1199999`)
- [x] `/goal 19` — Release and permanent regression contract (`43ae4e5`, updated to `v4.2-rc2` with Track 1 Cycles wind MP4 & `sealed_v2`)

---

## Moppet V5 — Visual Fidelity, Groom Authoring and Character Retargeting (`/goal 20` – `/goal 33`)

Agent-agnostic continuation of goals `00–19` (December 2026). Preserves all prior branches, baseline assets, CI, and historical completion records. Upgrades Moppet from an image-to-hair reconstruction engine into a **reusable, artist-quality, physically shaded, animatable, and character-retargetable digital hairstyle system** with five clean representations (`HairstyleDefinition`, `CanonicalGroom`, `CharacterGroomBinding`, `GroomSimulationState`, `GroomRenderAsset`).

### V5 Goals Checklist (`/goal 20` – `/goal 33`)
- [x] `/goal 20` — (P0) Reproduce and isolate actual visual failures via paired 1K/2K multi-angle diagnostic passes (Cycles vs Bishop), blonde washout root-cause isolation, and clean-room QC artist groom comparison (`SELF_CHECKED`)
- [x] `/goal 21` — (P0) Semantic hairstyle structure (`HairstyleDefinition`), signed root-to-tip flow across parts without smoothing, and multi-view contradiction/uncertainty quantification (`SELF_CHECKED`)
- [ ] `/goal 22` — (P0) Hierarchical lock authoring (`Zone -> Primary -> Secondary -> Micro-clump -> Fiber`) and multiscale fiber grooming with adaptive guides, calibrated physical fiber diameters, and non-uniform locks/spikes
- [ ] `/goal 23` — (P0) Physically calibrated lookdev and intrinsic material (solving Vela platinum washout & Rex highlights/stubble consistency across Cycles and Bishop under 5+ matched lights)
- [ ] `/goal 24` — (P1) Scale and diversify clean-room neural prior training (`2K -> 5K -> 10K+` learning curves, held-out parameter ranges/families, signed flow/length/curvature/contact losses)
- [ ] `/goal 25` — (P0/P1) Canonical reusable hairstyle asset (`.cbhair` v3 with v2 migration) and separate target-bind schema + semantic authoring operations (part/whorl/lock/comb/trim/color/sim)
- [ ] `/goal 26` — (P0/P1) Automatic character scalp registration and rest-pose retargeting (Vela & Rex styles each transferred onto `>= 6` distinct heads spanning `>= 2` topologies, `<= 0.1 mm` root err, `<= 2%` P95 length change)
- [ ] `/goal 27` — (P0/P1) Rigged surface deformation and separate facial hair binding (skinned + blendshape target triangles, jaw/cheek/lip/expression tracking, zero double transforms, optional bone-chain export)
- [ ] `/goal 28` — (P1) Style-preserving contact and motion (guide-guide contact, friction, volume preservation / Eulerian-Lagrangian comparison, animated colliders, length/diameter drag, 10+ motion regimes, child pen `<= 0.1%`)
- [ ] `/goal 29` — (P1/P2) Modern strand rasterization and visibility (A/B Bishop ribbon vs coverage-preserving strand-segment deferred rasterizer, analytic line filtering, temporal reprojection, adaptive lock-aware LOD)
- [ ] `/goal 30` — (P1/P2) Real engine binding and portable delivery (live UE 5.9 source & retargeted swap animation + Cook, Blender surface deform + USD BasisCurves, glTF card fallback, WebGPU 1080p benchmark)
- [ ] `/goal 31` — (P0 design / final after 22–30) Visual benchmark and independent approval package (1080p/2K 36+ views, 5+ lights, raw-frame motion clips, randomized blinded A/B rubric vs clean-room QC control; `VISUAL_SIGNOFF_PENDING` until independent human approval)
- [ ] `/goal 32` — (P2) Fresh single-run certification on unused sealed band (`1100000..1199999`, `>= 24` unseen identities spanning novel topologies/rigs/motion/lights) and commercial provenance disposition
- [ ] `/goal 33` — (P2) Reusable hairstyle library (`>= 6` canonical styles + bindings + LODs), headless CLI (`reconstruct/edit/bind/animate/export/validate`), two real animated character swaps, and full permanent regression coverage

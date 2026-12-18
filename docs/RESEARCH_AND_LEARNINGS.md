# Moppet Specification, Empirical Learnings & Research Index

This document consolidates `# moppet brief.md`, `moppet_brief.md`, `EXPERIMENTS.md`, `report.md`, and `Research Papers.md` into one clean reference. Frozen evaluation thresholds live in `eval/thresholds.yaml` and are verified against Section 2 below by `python eval/check_thresholds.py`.

---

## 1. Product Specification & Asset Quality Bar

Build a headless CLI (`moppet`) that takes 1 to N reference images of a character and outputs a rigged, textured, render-ready 3D character (head first, full body when visible; plausible fitted body when head-only) targeting **Blender / Cycles** offline reference and **glTF / GLB for Three.js WebGPU** (plus FBX/USD export).

- **Topology:** One fixed manifold quad topology per adapter (~70K at SubD 1, clean at SubD 2) with animation-ready edge loops around eyes, mouth, and joints. No self-intersections; shared UV layout preserved.
- **PBR Skin & Detail:** De-lighted albedo, pore-level normal and 16-bit displacement (4K minimum, 8K head option), roughness, specular F0, subsurface thickness, and cavity AO.
- **Anatomy & Rig:** Separate cornea, iris, sclera, tearline, eye occlusion, teeth, tongue, lashes, brows, hair; clean skeleton, skin weights (<= 4 influences/vertex), and >= 52 ARKit facial blendshapes (+ 15 visemes).
- **Clean-room rule:** Match Character Creator 5 HD / MetaHuman quality bars with zero Reallusion or restricted third-party assets. Log every dependency license in `LICENSES.md` / `docs/hair_license_provenance.md`.

### Triangle Budgets by Character Role (LOD0)

| Character Type / Genre | Target Triangles (LOD0) | Use Case |
| :--- | :---: | :--- |
| Background NPCs / Crowds | 5k – 20k | Open-world crowds, distant NPCs, RTS units |
| Multiplayer / Competitive | 40k – 80k | Hero shooters, battle royales, 10–100+ characters on screen |
| **Single-Player Hero (Primary Target)** | **80k – 150k** | Third-person action-adventure protagonists (PC / PS5 / Xbox) |
| **Cinematic / Close-Up Hero (Stretch)** | **150k – 250k+** | Narrative facial close-ups, strand hair, layered cloth/gear |

---

## 2. Frozen Geometry Evaluation Contract (`eval/thresholds.yaml`)

All three tiers are measured by scripts in `eval/`, kept separate from the fitting code. Images are normalized to 2048 px on the long edge.

- **Tier A, reprojection (every input image of every subject):** solve the camera (pose, focal length, lens distortion), render the mesh from it, and require:
  - silhouette IoU >= 0.995
  - mean landmark error <= 1.5 px (68+ face landmarks, plus body joints when visible)
  - contour chamfer distance <= 1.5 px
- **Tier B, true 3D (synthetic ground truth):** build a test set of at least 5 ground-truth head/body meshes never used for tuning, render at known cameras, run the pipeline, align rigidly, and measure face surface distance:
  - with 3 or more views: mean <= 0.5 mm, p95 <= 1.5 mm
  - with 1 view: report the numbers. Target mean <= 1.5 mm. Label depth as prior-based in output metadata.
- **Tier C, held-out view (any subject with 4 or more images):** leave one image out, fit on the rest, and require silhouette IoU >= 0.97 on the held-out view.
- **Anti-gaming rules:** One mesh must pass every view (no view-dependent deformation or image cards), topology stays manifold with zero self-intersections, and blendshapes/ROM poses must not interpenetrate. Thresholds in `eval/thresholds.yaml` must never be relaxed; report unmet targets honestly with evidence.

---

## 3. Key Empirical Learnings (from `report.md` & `EXPERIMENTS.md`)

1. **Always evaluate the rendered (post-shape-key) mesh for ground truth:** An early synthetic GT bug mutated `mesh.vertices` on a mesh with 67 shape keys—Blender evaluated from key blocks instead, causing a 2.7–3.8 mm GT mismatch that invalidated all pre-fix synthetic Tier B scores. Fixing GT extraction to use the evaluated mesh dropped silhouette contour error from 1.4–2.2 px to 0.0 px median.
2. **Landmark detector floor vs. true cameras:** Against true synthetic cameras, MediaPipe 2D landmarks exhibit a ~3.4–3.5 px mean Sampson floor (median ~3.1 px), making a 1.5 px landmark gate unreachable from MediaPipe labels alone without denser/refined correspondences.
3. **AI-generated multi-view reference sheets are not strictly 3D-consistent:** Generated portraits drift in hairstyle, proportions, and perspective across views; measure the per-view consistency ceiling and downweight inconsistent views instead of forcing impossible rigid alignment.
4. **Why generic shading (SH / Lambertian) fails sub-mm depth while dense feature/NCC plane-sweep works:** Smooth photometric / SH-shading losses drop while 3D shape error *rises* due to albedo/shadow/SSS model mismatch. Conversely, guided patch-NCC plane sweep around the template on textured keypoints reaches **0.30 mm median error** (`eval/diag_sweep.py`).
5. **Monocular depth priors (e.g., MoGe) lack metric scale:** Useful as normal/FOV cues, not as raw metric face-fit initializers (~10–12 mm error even after template-width scaling).
6. **Non-human / non-A-pose inputs require explicit adapters:** Fixed human quad topology (`mpfb2_hd_v1` / `vitruvian_cc0_v1`) cannot fit quadrupeds or occluded street poses; reject incompatible anatomy explicitly (`IncompatibleAnatomyError`) or route through dedicated species adapters.
7. **Seeded determinism is essential for controlled ablations:** Unseeded CUDA face-fit rebuilds varied by up to 2.6 mm; `--pipe deterministic` (`torch.use_deterministic_algorithms`) produces geometry-identical rebuilds at the same runtime.
8. **Scalar metrics hide severe visual/geometric defects:** Always follow happy-path metrics with state-transition tests (e.g., LOD count reloads `1->2->1`, `1->0->1`, family switches), negative controls, and direct inspection of evaluated mesh rays, raw EXR buffers, and Khronos glTF 2.0 validation.

---

## 4. Clean-Room Research Paper Index

Use papers below as mathematical and architectural references only; verify SPDX license compatibility before using any external code or weights.

### Single-Image & Multi-View 3D Reconstruction / Retexturing
- **Direct3D-V3** (SIGGRAPH Asia 2026, MIT): https://github.com/DreamTechAI/Direct3D-V3 | https://huggingface.co/wushuang98/Direct3D-V3
- **InstantMesh** (2024): https://arxiv.org/html/2404.07191v1
- **TripoSR** (2024): https://ar5iv.labs.arxiv.org/html/2403.02151
- **Structured 3D Latents / TRELLIS** (2024): https://arxiv.org/pdf/2412.01506v1
- **TripoSG** (2025): https://arxiv.org/pdf/2502.06608
- **Hunyuan3D 2.1** (2025): https://arxiv.org/html/2506.15442v1
- **Hunyuan3D-Buffalo 1.0** (2026): https://arxiv.org/html/2608.02711v3 | https://tencent-hunyuan.github.io/Hunyuan3D-Buffalo1.0/
- **Pixal3D** (2026): https://arxiv.org/html/2605.10922
- **PixARMesh** (2026): https://arxiv.org/html/2603.05888v1
- **Dehallu3D** (2026): https://arxiv.org/html/2603.01601v1
- **Meshy T2** (2026): https://arxiv.org/html/2607.28675v3
- **BTC3D** (2026): https://arxiv.org/html/2609.39709v1
- **Spe3DUp** (2026): https://arxiv.org/html/2611.34141
- **SemTex** (SIGGRAPH Asia 2026): semantic single-image mesh texturing
- **TripoSplat** (SIGGRAPH 2026): https://github.com/VAST-AI-Research (controllable 3DGS budget)
- **BLIP-3D** (Salesforce AI Research, arXiv 2612.04855 — **CC BY-NC 4.0, TEST ONLY, not shippable**): https://arxiv.org/abs/2612.04855 | https://github.com/SalesforceAIResearch/BLIP-3D — Takeaways: dense DINOv3 patch tokens carry geometry; coarse-to-fine cascaded stages outperform joint cross-stream attention; multi-view conditioning improves opposite-side consistency (`DINOv2` sim `0.858` vs `0.804`); `CD` / `F@tau` vocabulary useful as supplemental metrics alongside Tier B mm bounds.

### Parts, Rigging, Agentic 3D & Surveys
- **FlexPart** (NeurIPS 2026): https://arxiv.org/html/2610.31671v1
- **AniGen** (SIGGRAPH 2026 — joint shape, skeleton & skinning): https://arxiv.org/html/2611.08861v1
- **Articraft** (NeurIPS 2026): https://arxiv.org/html/2605.15187v1
- **KaiNinja** (2026): https://arxiv.org/html/2609.15659v2
- **CoLa3D** (2026): https://arxiv.org/html/2611.03533v2
- **Procedura** (2026): https://arxiv.org/html/2608.26238v1
- **HoloCode** (NeurIPS 2026): https://holocode3d.github.io/
- **Building Rome from a Single Image** (2026): https://arxiv.org/html/2610.08790v1
- **Unravel** (2026): https://arxiv.org/html/2610.16146v1
- **Surveys:** Recent Advances in 3D Object and Scene Generation (https://arxiv.org/pdf/2504.11734), From Visual Synthesis to Interactive Worlds (https://arxiv.org/html/2604.23629v2), Frontiers of 3D (https://journal.hep.com.cn/fcs/EN/collections/1188541061757985240).

### Production AAA Hair References (Clean-Room Mathematical Inspiration)
- **MachineGames** (SIGGRAPH 2025): real-time 60 Hz strand hair rasterization & shading (*Indiana Jones and the Great Circle*)
- **EA Frostbite** (2026): hybrid Eulerian/Lagrangian hair physics, volume preservation, multiple scattering, and fine antialiasing
- **Unreal Engine 5.9 Groom:** skeletal mesh barycentric binding, guide deformation, and adaptive strand LODs
- **SAFE-Hair** (NeurIPS 2026), **GroomLight** (CVPR 2025), **Im2Haircut** (2025), **HairGS** (2025), **Deferred Software Hair Rasterization** (2026), **NVIDIA RTX Hair** (2025)

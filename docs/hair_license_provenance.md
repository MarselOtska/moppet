# Moppet Hair Pipeline — Clean-Room Provenance & SPDX Dependency Inventory

**Updated:** 2026-12-11  
**Baseline Commit:** `f8b84fc` (branch `agy-crybaby`)  
**Architecture License:** `MIT` (clean-room original source in `src/moppet/hair/`, `blender/`, `web/`, `rust/`)

---

## 1. Clean-Room Boundary Policy & Audited Inheritance Findings (`P1–P8`)

> **Public snapshot (2026-12-14).** This repository is a single-commit snapshot of the development tree.
> The items below are recorded as they were audited; in this repository they stand as follows.
> - `P1`, `P2`: `src/moppet/hair/scalp_rectified_flow.py` is withheld. A placeholder with the same name raises `WithheldFromPublicRelease`.
> - `P4`: `src/moppet/hair/gaussian_hair_cuda.cu` is withheld. The reference rasterizer is used instead.
> - `P6`: the four legacy `assets/scalp/*.npz` templates are withheld.
> - `P7`: `cbarbaby_brief.md` and `cbarbaby_brief_files/` are not in this repository or its history.
> - `P8`: a root `LICENSE` (MIT) is present. The `LICENSES.md` additions listed under `P8` are still open.
>
> `P1`, `P2`, `P4` and `P6` remain unresolved: withholding the files is not a ruling on them.

1. **New Goal 00–19 code, datasets, and weights are 100% clean-room MIT:**
   - All modules authored on branch `agy-crybaby` (`eval_metrics.py`, `benchmark_cli.py`, `procedural_corpus.py`, `intrinsic_pigment.py`, Goals 03–09 algorithmic upgrades, procedural corpus shards, and `spectral_pca_vit_v1_mit.pt` / `scalp_rectified_flow_v1_mit.pt` checkpoints trained solely on our clean-room procedural corpus) are original MIT-clean code/weights with zero copied source, weights, or restricted datasets.
   - Read-only research checkouts under `../research_refs/` are never imported into production modules.
2. **Transparent Audit of Inherited `main` (`f8b84fc`) Provenance Items (`P1–P8`, surfaced during cross-branch audit):**
   The baseline checkout `f8b84fc` inherited several pre-existing files whose provenance requires explicit legal/release resolution before claiming commercial MIT-only distribution:
   - **`P1` (High — Escalated):** `src/moppet/hair/scalp_rectified_flow.py` (`_shift_2d`, `jump_flood_nearest_fill`, and encoder/UNet scaffolding inherited from `f8b84fc`) closely mirrors SAFE-Hair (`safe_hair/models/conditioning.py`).
   - **`P2` (High — Escalated):** `src/moppet/hair/scalp_rectified_flow.py` (`export_ue_groom_alembic` and Ogawa container builders inherited from `f8b84fc`) mirrors `any-hair` (`Apache-2.0`, DSH Studio) class-for-class. Requires Apache-2.0 NOTICE attribution or a clean-room rewrite before release.
   - **`P3` (Medium — Escalated):** Upstream SAFE-Hair repository lists `Apache-2.0` in `pyproject.toml` without a root `LICENSE` file (and its pretrained checkpoint is non-commercial — we do **not** use its checkpoint; our checkpoint is trained strictly on our Goal 06 procedural corpus).
   - **`P4` (High — Escalated):** `src/moppet/hair/gaussian_hair_cuda.cu` (inherited from `f8b84fc`) was originally authored after inspecting Inria 3DGS `forward.cu` (non-commercial research license; `docs/hair_4track_research_and_spec.md:39`). Requires legal sign-off or clean-room kernel rewrite before commercial distribution.
   - **`P5` (Medium — RESOLVED on `agy-crybaby`):** The piecewise cosine-similarity curve `where(c <= 0.9, 1 - 1.63*c^5, 0.4 - 0.4*c)` (matching CC BY-NC-SA GaussianHaircut/Im2Haircut) in `hair_engine_v3.py`, `hair_mesh.py`, and `spectral_pca_prior.py` has been replaced with a clean-room standard Hermite smoothstep `1 - smoothstep(0.55, 1.0, csim)`.
   - **`P6` (Medium — Escalated):** Legacy `assets/scalp/canonical_scalp_{female,male}_v2.npz` and `*_10sample_prob.npz` were calibrated on private buzz-cut references augmented with a `TEST-ONLY` video model (`docs/hair_v2_orbital_scalp_and_motion_plan.md:28,56`). Goal 04 rebuilds anatomical scalps procedurally from head geometry, reducing dependence on legacy priors, but the legacy `.npz` files remain in `assets/scalp/` pending replacement/sign-off.
   - **`P7` (Medium — Escalated):** `cbarbaby_brief.md` and `cbarbaby_brief_files/` (saved third-party HTML page on `main`) must be excluded from any commercial distribution archive. Removed from unified `main` (and ignored via `.gitignore`); remains only in pre-merge local baseline history and must not be distributed.
   - **`P8` (Low — Open):** Root `LICENSE` file and updated `LICENSES.md` (covering `PyYAML`, `onnxruntime`, vendored `three.js`, and `P2` notices) must be finalized before Goal 19 release tagging.
3. **Non-commercial / test-only assets isolated.**
   - MiniMax H3 optical-flow videos (`../moppet/out/hair_v3_engine/h3_references/`) are strictly visual evaluation references; never distilled into MIT neural weights.
   - All newly added training data (procedural synthetic corpus in `/goal 06`) is generated deterministically from clean-room mathematical curves on parametric scalps (`MIT` / `CC0-1.0`).

---

## 2. Active Runtime & Build Dependency Inventory (SPDX)

| Component | Version / Source | Role in Hair Pipeline | SPDX License | Commercial / Provenance Status |
| :--- | :--- | :--- | :--- | :--- |
| `moppet` (this repo) | `0.1.0` (`f8b84fc`) | Core clean-room hair engine, CLI, shaders, exporters | `MIT` | First-party clean-room |
| Python | `3.12.13` | Runtime | `PSF-2.0` | Permissive |
| PyTorch | `2.11.0+cu128` | Differentiable sculpting, 3DGS, ADMM, priors, motion | `BSD-3-Clause` | Permissive |
| NumPy | `2.5.4` | Geometry & array operations | `BSD-3-Clause` | Permissive |
| SciPy | `1.18.1` | KDTree, distance transforms, sparse graphs, Nelder-Mead | `BSD-3-Clause` | Permissive |
| OpenCV (`opencv-python-headless`) | `5.1.0` | Image I/O, Gabor/DoG filtering, morphology, Lab transforms | `Apache-2.0` | Permissive |
| Pillow (`PIL`) | `13.0.0` | Texture & sheet I/O | `MIT-CMU` | Permissive |
| `trimesh` | `5.2.2` | Mesh/GLB handling | `MIT` | Permissive |
| `pydantic` / `typer` / `rich` | repo deps | Config schema & CLI | `MIT` | Permissive |
| `pytest` / `ruff` | dev deps | Unit tests & linting | `MIT` | Dev-only |
| NVIDIA CUDA Toolkit (`nvcc`) | `13.4` (driver `621.47`) | JIT compilation of clean-room `gaussian_hair_cuda.cu` | Proprietary SDK (tool) | Build/runtime toolchain; kernel source is `MIT` |
| Blender | `5.3.0` | Headless Cycles OptiX offline rendering & `.blend` export | `GPL-2.0-or-later` | External CLI tool; rendered outputs & exported grooms unencumbered |
| Unreal Engine | `5.9` (`UnrealEditor-Cmd.exe`) | Unattended Alembic `.abc` groom import & runtime validation | Proprietary EULA | External target engine verification |
| Three.js (vendored `r187`) | `web/` | Browser WebGL/WebGPU hair cards & splat runtime | `MIT` | Permissive |
| `moppet_core` (Rust `std`) | `rust/moppet_core/` | Zero-crate CPU acceleration kernels | `MIT` | First-party clean-room |
| MediaPipe Face Landmarker | `assets/face_landmarker.task` | 478-point facial landmark detection (beard/face domains) | `Apache-2.0` | Permissive |
| MPFB2 / Vitruvian base meshes | `assets/scalp/` | CC0 base cranial topology & canonical scalp templates | `CC0-1.0` | Assets CC0 (confirm upstream target provenance before shipping; zero GPL add-on code used) |

---

## 3. Data & Checkpoint Inventory at Baseline (`f8b84fc`)

| Asset / Dataset | Path (Read-Only Reference) | Provenance & Split Policy | Status at Baseline |
| :--- | :--- | :--- | :--- |
| Vela Marr reference pack | `../moppet/out/hair_v2_vela/00_base/` & ComfyUI-Shared input | Development real/reference character (`draped` blonde bob); views `03-01,02,03,05` train, `03-04` dev-validation | Present & hashed in `baseline/manifest.json` |
| Vela Marr 6-view GPT-2.6 pack | `../moppet/out/hair_v3_engine/vela_gpt26_hair_refs/` | Generated 6-view alignment pack (`vela_iter7` fitted all 6 views — no held-out) | Present & hashed; flagged as 6-view fit only |
| Rex Thorbo reference pack | `../moppet/out/hair_v3_engine/thorbo/00_base/` & `rexThorbo_bald_clean_v5` | Development real/reference character (`spiky_short` + salt-and-pepper beard); `03-04` dev-validation | Present & hashed in `baseline/manifest.json` |
| Additional character packs | `ComfyUI-Shared/input/characters/{george,prospector,thessk_vor,zyra_oon}` & `eval/synthetic/subj_1001..1005` | Candidate diverse dev/sealed packs; must be audited for license/consent & partitioned before optimization | Inventoried in `/goal 01` |
| Clean-room synthetic groom corpus | `benchmarks/hair/corpus/` (planned `/goal 06`) | 100% deterministic clean-room procedural curves + Cycles renders (`MIT`/`CC0-1.0`) | Not yet generated (created in `/goal 06`) |
| `ScalpRectifiedFlowUNet` / `CoarseFineHairPriorNet` weights | `src/moppet/hair/scalp_rectified_flow.py`, `spectral_pca_prior.py` | Clean-room MIT architectures | **Untrained at baseline** (trained in `/goal 07`) |
| `HairMotionNetV2` baseline weights | `../moppet/out/hair_v3_engine/{vela,thorbo}_motion/*_hair_motion_net_v2.pt` | Trained strictly on clean-room ADMM Cosserat teacher rollouts (`MIT`) | Present (`~224 KB` each) |

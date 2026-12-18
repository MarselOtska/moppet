# moppet

Created by [@MarselOtska](https://github.com/MarselOtska).

**Website:** https://marselotska.github.io/moppet/

[![moppet landing page](site/screenshot.png)](https://marselotska.github.io/moppet/)

`#3d` `#digital-human` `#character-creator` `#photo-to-3d` `#blender` `#threejs` `#webgpu` `#gltf` `#mcp`

**moppet** turns a set of reference photos into a rigged, textured, realistic 3D character. It runs locally and headless, the code is MIT, and the base meshes are CC0. Output targets are **Three.js / WebGPU**, **Blender / Cycles**, **Unreal Engine**, and **Directed Workbench**.

> **Where it stands.** This is work in progress. Most stages are engineering-complete, but nothing has passed independent human visual review yet, and a fresh end-to-end build is the next item on the roadmap. See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the state of each goal. This repository starts from a single snapshot of the development tree; the earlier history is not published.

## Getting Started

### 1. What you need

| Requirement | Notes |
| :--- | :--- |
| **Python 3.12+** | In a virtual environment at `.venv`. |
| **Blender** | Developed against Blender 5.3. Found through `MOPPET_BLENDER`, `BLENDER_BIN`, `PATH`, or the standard install folder. The default base mesh (`mpfb2_hd_v1`) needs the MPFB2 extension (`blender_org.mpfb`) installed in that Blender. |
| **NVIDIA GPU with CUDA** | Used for the face fit and Marigold. The development machine has 24 GB of VRAM. `moppet build --cpu-only` and `MOPPET_FIT_DEVICE=cpu` give a slower CPU path. |
| **Rust toolchain** (optional) | Builds the `moppet_core` acceleration library. Without it moppet falls back to NumPy. |

Development so far has been on Windows 11 in PowerShell. Commands below are shown for PowerShell and for macOS/Linux (bash/zsh); only the venv activation line differs. Expect rough edges on macOS and Linux (and tell me about them). Macs have no CUDA, so use the CPU path there (`--cpu-only`, see the table above).

### 2. Install

```powershell
# Windows (PowerShell)
git clone https://github.com/MarselOtska/moppet.git
cd moppet
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,gpu]"
```

```bash
# macOS / Linux (bash or zsh)
git clone https://github.com/MarselOtska/moppet.git
cd moppet
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,gpu]"
```

`dev` brings pytest and Ruff. `gpu` brings PyTorch, diffusers, transformers, MediaPipe and trimesh, which a real build needs.

Optional Rust core:

```powershell
cargo build --release --manifest-path rust/moppet_core/Cargo.toml
```

### 3. Check the machine

```powershell
moppet doctor
```

`doctor` prints a JSON report. What to look at:

- `blender` — a path, not `NOT FOUND`.
- `mediapipe_model` — ships in the repository at `assets/face_landmarker.task`.
- `cuda_available`, `vram_free_mb` — if CUDA is `false` on a machine with an NVIDIA card, install the CUDA build of PyTorch from pytorch.org.
- `rust_core.loaded` — `false` is fine; it only means the NumPy fallback is in use.
- `comfy_busy` — `true` means a local ComfyUI is using the GPU. Let it finish before a GPU build.
- `workbench`, `jolteon` — sibling checkouts that `doctor` reports on. `NOT FOUND` does not stop a build.

Settings you can override with environment variables:

| Variable | Purpose |
| :--- | :--- |
| `MOPPET_BLENDER` / `BLENDER_BIN` | Path to the Blender executable. |
| `MOPPET_MODELS_DIR` | Folder of locally cached models (a ComfyUI shared `models` folder or a Hugging Face hub cache). |
| `MOPPET_MP_MODEL` | Path to a MediaPipe FaceLandmarker `.task` file. |
| `MOPPET_RUST_LIB` / `MOPPET_DISABLE_RUST=1` | Point at a built `moppet_core` library, or turn it off. |
| `MOPPET_FIT_DEVICE=cpu\|cuda` | Device for the face-fit optimization. |

### 4. Build your first character

Put your reference images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`) in one folder. moppet recognizes each view from its file name, so name them for what they show: `front.png`, `three_quarter_left.png`, `profile_left.png`, `back.png`. Front, three-quarter, profile and back are the four recommended views; ingest lists any it cannot find under `missing_recommended_views`. Eye close-ups (`left-eye.png`) and expressions (`smile.png`, `blink.png`) are used when present.

```powershell
moppet init out/demo path/to/refs --name demo
moppet build out/demo --from ingest --to eval --pipe deterministic
moppet deliver out/demo
```

- `init` writes the character recipe.
- `build` runs the stages in order — `ingest`, `base`, `fit_face`, `skin`, `hair`, `eval` — into `00_ingest` … `05_eval` under the project folder. Use `--from` and `--to` to rerun only part of the range after a change.
- Look at `05_eval/compare_sheet.png` and `05_eval/metrics.json` first.
- `deliver` writes GLB, FBX and USD exports, a turntable, overlay heatmaps and a metrics file.

`out/` is gitignored; keep builds there.

### Face-Fit Pipes

| Pipe | Flag / Env | Behavior |
| :--- | :--- | :--- |
| `deterministic` | `--pipe deterministic` or `MOPPET_DETERMINISTIC=1` | Seeded PyTorch fit (`torch.use_deterministic_algorithms`). Geometry-identical rebuilds; default for Plan V4 candidate builders (`tools/v4/build_candidate.py`). |
| `standard` | `--pipe standard` (legacy CLI default) | Unseeded CUDA optimization (up to ~2.6 mm rebuild variance). |

### Driving it from an agent

The install also provides `moppet-mcp`, an MCP server that exposes the same build, score and refine steps as tools. [`skills/moppet-director/SKILL.md`](skills/moppet-director/SKILL.md) is the playbook an agent follows: ingest and audit, then three checkpoints (face, skin and eyes, hair) that each end with a person approving the result.

## Pipeline Architecture

1. **Stage 0 — `ingest` (`src/moppet/stages/ingest.py`, `src/moppet/ingest/`)**
   - Multi-view reference audit, MediaPipe 478 facial landmarks (Apache-2.0), semantic segmentation (`skin`, `hair`, `head_silhouette`, `shirt`), 2D Gabor hair orientation/part-line fields, and Marigold normal/IID maps.
2. **Stage 1 — `base` (`src/moppet/base/`, `blender/build_vitruvian_cc0.py`)**
   - Pluggable `BaseMeshAdapter` / `BaseTopologyManifest` contract with fixed quad topology, 53-bone skeleton, 67 facial morph targets (52 ARKit + 15 visemes), 4-layer digital-human eyes (`iris`, `cornea`, `eye_occlusion`, `tearline`), oral anatomy, and morph-bound lashes/brows.
   - Ships with `mpfb2_hd_v1` and `vitruvian_cc0_v1` (CC0 4K skin/eye/mouth maps cached in `.cache/vitruvian_cc0/textures/4K_png/`).
3. **Stage 2 — `fit_face` (`src/moppet/stages/refine_face.py`, `src/moppet/fit3d/`)**
   - Multi-view PyTorch differentiable optimization against landmarks, surface normals, and silhouettes, plus Sumner & Popović deformation transfer adapting all 67 morphs to the fitted head.
   - Includes origin-invariant camera anchor sanitization, profile camera stability, and metric facial relief (`src/moppet/fit3d/metric_relief.py`).
4. **Stage 3 — `skin` (`src/moppet/stages/bake_skin_pbr.py`, `src/moppet/skin/`, `blender/apply_skin_pbr.py`)**
   - 4K relightable PBR baker (ratio de-lighting, z-buffer visibility + front-locked projection, collar & sagittal UV-seam continuity, Langer/pore physical relief, vermilion lip masking, polar de-glared iris extraction, and facial hair decomposition).
5. **Stage 4 — `hair` (`src/moppet/hair/`, `src/moppet/stages/hair_*.py`)**
   - Canonical scalp-anchored strand representation (`2,048` B-spline guides, up to `125K` strands, `.cbhair` v3 lossless codec), multi-track renderers (Cycles CHIANG/HUANG, Cylindrical 3DGS, Bishop 3DGS, hair cards, WebGPU WGSL, Unreal Engine Groom Alembic), anatomical retargeting, and Cosserat/neural motion.
6. **Stage 5 — `eval`, Export & Runtime (`eval/`, `src/moppet/export/`, `web/`, `tools/v4/`)**
   - Khronos glTF 2.0 sanitizer & conformance checker (`src/moppet/core/mesh_io.py`, `src/moppet/export/glb_conformance.py`), deterministic control composition (`src/moppet/rig/control_composition.py`), deformation-preserving LOD chains (`blender/export_lod_chain.py`), WebGPU TSL shaders (`web/moppet-materials-webgpu.js`), and `moppet deliver` (GLB/FBX/USD + turntables + metrics).

The `vitruvian_cc0_v1` base reads the CC0 Vitruvian assets (`char.blend` and the rest, from `Upliner/CharMorph-Vitruvian`) out of `.cache/vitruvian_cc0/`. That folder is not in the repository; fetch the assets there before you select that adapter.

## Testing & Linting

```powershell
python -m pytest tests/unit/ -m "not gpu"
python eval/check_thresholds.py
ruff check src tests
```

Tests that need a local GPU or Blender carry `@pytest.mark.gpu`; `-m "not gpu"` skips them.

## Contributing

Issues and pull requests are welcome on [GitHub](https://github.com/MarselOtska/moppet). Send a bug fix straight away. For anything larger, an issue first saves you building something that has to be redone.

### What we are looking for

- **Builds on faces we have not seen.** Run a `--pipe deterministic` build on your own reference set and tell us where it breaks: a wrong jaw, eyelids that do not close, texture seams, hair that floats. An issue with the ingest audit, `05_eval/metrics.json` and the compare sheet is useful even with no fix attached. Our own test characters are only evaluation cases, so new subjects teach us the most.
- **Eyes.** Eyelid and ocular integration is open: canthus geometry, the tearline, the wet caruncle (roadmap A04 and A08).
- **Hair.** An independent audit declined to sign off the hair and listed visible defects to fix first: bind roots to the deformed surface that is actually rendered; recover the source hairstyle (lock separation, parting, staggered ends, asymmetric volume); match Cycles coverage with sparse real-time fibers; reach a stable rest pose before any wind or motion test; deliver real-time WebGPU strands (roadmap Workstream B).
- **Clean-room replacements for the withheld hair pieces.** Four pieces of the hair work are not in this repository (see [Licence](#licence)): the scalp rectified-flow prior, the Unreal groom Alembic exporter, the CUDA tile rasterizer kernel, and the legacy scalp templates. A replacement written from the maths, without reading the third-party code they resemble, would put each one back.
- **Secondary anatomy and body deformation.** Oral anatomy, wrinkle maps, and neck and shoulder deformation (roadmap A05–A06).
- **Runtime and export.** The Three.js / WebGPU materials in `web/`, the LOD chain, glTF conformance, and import paths for Unreal, Unity and Blender.
- **Honest eyes on the results.** Character artists, groomers, and anyone who can say why a face looks wrong. No part of this has passed independent human visual review (roadmap A12 has not started), and automated metrics do not stand in for one. Artist-made control grooms with clear rights are a specific gap.
- **New base meshes and species.** Adapters for the `BaseMeshAdapter` contract in `src/moppet/base/`, built on CC0 or similarly permissive assets.
- **Other platforms.** macOS, Linux and non-CUDA fixes.
- **Licence checks.** [`LICENSES.md`](LICENSES.md) has entries marked "confirm upstream", such as the Marigold weights and the MPFB2 target provenance. Verifying one, with a link to the upstream terms, is a real contribution.
- **Documentation.** If a setup step here cost you an hour, fix the step.

### Ground rules

- **Keep it commercial-safe.** Contribute code you wrote, or code under a permissive licence. No non-commercial weights (CC BY-NC and the like), no Reallusion or other proprietary assets, and no reference images or datasets whose rights are unclear. A new third-party model, asset or library gets a row in `LICENSES.md`.
- **No per-character fixes.** The named test characters are evaluation cases. A fix has to work on a subject it has never seen: no hard-coded offsets, hand-made masks or special cases keyed on a name.
- **Headless and reproducible.** Stages run without a GUI and with fixed seeds, so the same inputs give the same outputs.
- **Do not loosen a threshold to get a pass.** `eval/thresholds.yaml` and `quality/aaa2027/evaluation-profile.yaml` are frozen. If you think one is wrong, open an issue instead of changing it in a pull request.
- **Say what was checked.** "The tests pass" and "it looks right" are different claims. Report them separately, and show renders for the second.

### Before you open a pull request

- `ruff check src tests` and `python -m pytest tests/unit/ -m "not gpu"` pass.
- A bug fix comes with a regression test.
- A visual change comes with before-and-after renders from the same camera.
- The description names the stage you touched, links any related issue, and lists the checks you ran.
- Commit subjects are short and imperative, such as `Fix eyelid alignment during face fitting`.

Code style and repository layout are in [`AGENTS.md`](AGENTS.md). Contributions are accepted under the MIT licence, the same as the rest of the project.

## Licence

moppet is released under the [MIT licence](LICENSE). Use it as you see fit: in commercial work, in closed-source products, in research, as a fork, or as parts lifted into something else. You do not need to ask.

**Attribution is welcome but not required.** You do not have to credit moppet in your game, film, paper or product. If you want to, a mention or a link back to this repository is appreciated: getting here took a lot of Neon, Fable and Codex tokens, all of them spent before Astra 6.3 dropped. The one condition the MIT licence itself sets is that its copyright and permission notice stays with copies of the code.

The MIT licence covers moppet's own code. The tools, models and assets it calls or loads — Blender, MPFB2, MediaPipe, Marigold, the base meshes, and any optional local models — keep their own licences, listed in [`LICENSES.md`](LICENSES.md). Read that file before a commercial release: some entries still say "confirm upstream", and the models marked TEST ONLY are local benchmarking experiments that are not cleared for commercial use.

**Left out of this repository.** The project's own provenance audit ([`docs/hair_license_provenance.md`](docs/hair_license_provenance.md), items P1, P2, P4 and P6) has not cleared these parts of the hair work, so they are not published here:

- The scalp rectified-flow prior and the Unreal groom Alembic exporter. `src/moppet/hair/scalp_rectified_flow.py` is a placeholder, and calling anything in it raises `WithheldFromPublicRelease`.
- The CUDA tile rasterizer kernel. The Gaussian hair code falls back to its reference rasterizer.
- The legacy scalp templates in `assets/scalp/`. The `hairbench` V3 reconstruction needs them and stops with an error that names the missing file.

Only the files that audit names were removed. The rest of the tree has not had a separate provenance review.

## Documentation Map

- **[`docs/ROADMAP.md`](docs/ROADMAP.md)** — Consolidated Head V4 (A00–A12) and Hair V3–V7 (Goals 00–81) roadmap, governance rules, and current status.
- **[`docs/RESEARCH_AND_LEARNINGS.md`](docs/RESEARCH_AND_LEARNINGS.md)** — Product spec, triangle budgets, frozen Tier A/B/C geometry thresholds, empirical engineering findings, and clean-room research paper index.
- **[`AGENTS.md`](AGENTS.md)** & **[`CLAUDE.md`](CLAUDE.md)** — Contributor guidelines and multi-agent shared-mailbox startup conventions.
- **[`LICENSE`](LICENSE)** & **[`LICENSES.md`](LICENSES.md)** — The MIT licence for moppet, and the licences of the third-party components it uses.
- **[`docs/`](docs/)** — Subsystem deep dives (`bald_head_photoreal_process.md`, `hair_4track_research_and_spec.md`, `hair_license_provenance.md`, `cc5_port_plan.md`, `CYCLE_LEARNINGS.md`, etc.).

## Credits

moppet started as a fork of [charbaby](https://github.com/directed-games/charbaby) (MIT). See NOTICE.

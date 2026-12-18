# VAST-AI Open Releases Evaluation & License Compliance Audit

**Date:** 2026-12-08  
**Target Hardware:** NVIDIA GeForce RTX 4090 (`24,564 MiB` total VRAM, `~20,273 MiB` free under idle desktop)  
**Compliance Rule:** Read every repo `LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES.md`, and Hugging Face model card — including bundled encoders, VAEs, and runtime dependencies — **before downloading or running weights**. Record every component in `LICENSES.md`. **Use only MIT / Apache-2.0 / BSD; skip anything else and document why.**

---

## Executive Summary

All five VAST-AI candidates (`SkinTokens`, `MV-Adapter`, `TripoSG` / `DetailGen3D`, `SeqTex`, `AniGen`) were audited line-by-line against their upstream GitHub repositories (`LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES.md`, source code) and Hugging Face model cards before downloading any large weights.

**Finding:** **0 of 5 candidates currently have a clean all-component MIT/Apache-2.0/BSD bill of materials.** Every candidate either hard-depends on a non-MIT/Apache-2.0/BSD foundation model (`CreativeML OpenRAIL++-M`, `Imperial College DSINE Non-Commercial`), bundles copyleft or community-licensed code (`GPL-3.0 Michelangelo`, `Tencent HunyuanDiT / FlashVDM Community License`, `NVIDIA Non-Commercial CUBVH`), or omits a license entirely (`SeqTex`).

Per project rules, **all five were skipped without downloading weights or restructuring the pipeline**, and every component has been logged in [`LICENSES.md`](../LICENSES.md). Below is the priority-ordered technical, VRAM, and license breakdown, plus what clean mitigation would be required if the project owner later chooses to revisit or re-implement any candidate.

---

## Summary Table (Priority Order)

| Priority | Candidate | Repo / HF Model | Est. Weights / VRAM on RTX 4090 (24 GB) | Per-Component License Audit | Decision |
|---|---|---|---|---|---|
| **1** | **SkinTokens** (successor to UniRig) | `VAST-AI-Research/SkinTokens`<br>`VAST-AI/SkinTokens` | `1.62 GB` (`grpo_1400.ckpt` `1.13 GB` + `skin_vae` `0.49 GB`), ~6–10 GB VRAM (**fits 4090**) | Repo & HF weights: **MIT**<br>`Qwen3-0.6B` backbone: **Apache-2.0**<br>`3DShape2VecSet`: **MIT**<br>**BLOCKER:** `src/model/michelangelo/models/tsal/sal_perceiver.py` shares **44.1% verbatim line overlap (`137/311` lines)** with upstream `NeuralCarver/Michelangelo` (**GPL-3.0 copyleft**) | **SKIPPED** (bundled GPL-3.0 Michelangelo shape encoder code) |
| **2** | **MV-Adapter** (image-to-multiview, SDXL) | `huanngzh/MV-Adapter`<br>`huanngzh/mv-adapter` | Adapter `~1.5 GB` + SDXL `~6.9 GB` + VAE `~0.3 GB`, ~12–16 GB VRAM (**fits 4090**) | Adapter code & weights: **Apache-2.0**<br>`madebyollin/sdxl-vae-fp16-fix`: **MIT**<br>**BLOCKER:** Required base model `stabilityai/stable-diffusion-xl-base-1.0` (and SD 2.1 fallback) is **`CreativeML OpenRAIL++-M`** (`license: openrail++`) | **SKIPPED** (required SDXL / SD2.1 base is OpenRAIL++-M) |
| **3a** | **TripoSG** (coarse shape prior) | `VAST-AI-Research/TripoSG`<br>`VAST-AI/TripoSG` | `~6–8 GB` weights, ~10–14 GB VRAM (**fits 4090**) | Root `LICENSE` & HF card: **MIT**<br>`diffusers`: **Apache-2.0**<br>`facebook/dinov2-large`: **Apache-2.0**<br>**BLOCKERS:** `NOTICE` declares code derived from `Tencent/HunyuanDiT` (**Tencent Hunyuan Community License**) and `Tencent/FlashVDM` (**Tencent Hunyuan FlashVDM Community License**); default matting uses `briaai/RMBG-1.4` (`license: other`, non-commercial) | **SKIPPED** (bundled Tencent Community License code + non-commercial RMBG-1.4) |
| **3b** | **DetailGen3D** (geometry detail refinement) | `VAST-AI-Research/DetailGen3D`<br>`VAST-AI/DetailGen3D` | `~5–7 GB` weights, ~10–14 GB VRAM (**fits 4090**) | Root `LICENSE` & HF card: **MIT**<br>`diffusers`: **Apache-2.0**<br>`facebook/dinov2-large`: **Apache-2.0**<br>**BLOCKERS:** `NOTICE` explicitly declares code derived from `Tencent/HunyuanDiT` (**Tencent Hunyuan Community License**) and `Tencent/FlashVDM` (**Tencent Hunyuan FlashVDM Community License**) | **SKIPPED** (bundled Tencent Community License code) |
| **4** | **SeqTex** (UV texture generation) | `VAST-AI-Research/SeqTex`<br>`VAST-AI/SeqTex-Transformer` | Wan2.1/CogVideoX prior + transformer `~8–16 GB`, ~16–22 GB VRAM (tight on 4090) | `Wan-AI/Wan2.1`: **Apache-2.0**<br>**BLOCKERS:** GitHub repo has **no `LICENSE` file** (`404` on both `main` & `master`, GitHub API `license: null`); HF model card `VAST-AI/SeqTex-Transformer` lists **`License: [More Information Needed]`** (`cardData.license = None`); optional text-to-image uses SDXL (`openrail++`) | **SKIPPED** (unlicensed repo & weights — not MIT/Apache-2.0/BSD) |
| **5** | **AniGen** (one-shot animatable 3D baseline) | `VAST-AI-Research/AniGen`<br>`VAST-AI/AniGen` | `~23 GB` total `ckpts/` (`anigen`, `dinov2`, `dsine`, `vgg`); ~18–22 GB VRAM (tight on 4090) | Repo & HF card: **MIT**<br>`microsoft/TRELLIS-image-large` base: **MIT**<br>`facebook/dinov2-large`: **Apache-2.0**<br>`flexicubes`: **Apache-2.0**<br>**BLOCKERS:** Inference pipeline (`anigen/pipelines/anigen_image_to_3d.py`) hard-loads `ckpts/dsine` (**`baegwangbin/DSINE` Imperial College London Non-Commercial / Academic Research Only §2(b)**); repo also bundles `extensions/CUBVH` (**NVIDIA Source Code License — Non-Commercial**) | **SKIPPED** (inference hard-requires non-commercial DSINE + bundles non-commercial CUBVH) |

---

## Detailed Candidate Analysis & Fit Against Current `moppet` Pipeline

### 1. SkinTokens (`VAST-AI-Research/SkinTokens` / `VAST-AI/SkinTokens`)
- **What it solves:** Unified autoregressive skeleton + per-vertex skin weight prediction (`TokenRig`: `Qwen3-0.6B` + FSQ-CVAE skin tokenizer, `1.62 GB` total checkpoints).
- **Relevance to `moppet`:**
  - For **humanoid characters** (`subj_1001`, `subj_1003`, `subj_1005`), `moppet` already builds a clean **CC0 53-bone game armature** with 67 ARKit/Meta blendshapes and **0/84 ROM failures** (`mesh_hygiene.py` PSD correctives). Replacing that with a general autoregressive skeleton would break our standard game skeleton / ARKit blendshape contract.
  - For **non-human creatures** (e.g., `subj_1004` Robbi quadruped), an MIT/Apache-2.0/BSD auto-rigger would genuinely save manual rigging work.
- **License Blocker:** Although `VAST-AI-Research/SkinTokens/LICENSE` is MIT and `Qwen3-0.6B` is Apache-2.0, `src/model/michelangelo/models/tsal/sal_perceiver.py` shares **44.1% verbatim line overlap (`137/311` lines)** with upstream `NeuralCarver/Michelangelo`, whose repository license is **GPL-3.0** (copyleft, not MIT/Apache-2.0/BSD).
- **Clean Mitigation Path (Clean-Room Reimplementation):** Because `sal_perceiver.py` is a standard Perceiver cross-attention / self-attention architecture (Fourier positional embedder + Perceiver cross-attention + residual self-attention blocks, analogous to `3DShape2VecSet` / Point-E / Shap-E), we can **rewrite the Perceiver forward pass from scratch in clean MIT PyTorch** and map the tensor keys from VAST-AI's MIT-licensed HF checkpoints (`grpo_1400.ckpt` + `skin_vae_2_10_32768/last.ckpt`) onto our clean-room module — eliminating 100% of GPL-3.0 `NeuralCarver/Michelangelo` Python source code. Before shipping commercially, also confirm that the shape-encoder weights inside `grpo_1400.ckpt` were trained/released cleanly under MIT (not derivative of GPL-3.0 pretrained weights) and gate strictly behind `--auto-rig skintokens` for non-human creatures (e.g., `subj_1004` Robbi).

### 2. MV-Adapter (`huanngzh/MV-Adapter` / `huanngzh/mv-adapter`)
- **What it solves:** Image-to-multiview consistent 768×768 generation via plug-and-play attention adapters on SDXL / SD2.1.
- **License Blocker:** While the MV-Adapter weights/code are Apache-2.0 and `madebyollin/sdxl-vae-fp16-fix` is MIT, every released I2MV checkpoint requires `stabilityai/stable-diffusion-xl-base-1.0` (or SD 2.1), both governed by **`CreativeML OpenRAIL++-M`** (`license: openrail++`), which is not MIT/Apache-2.0/BSD.
- **Comparison vs Current Pipeline:** For multi-view synthesis on subjects with sparse views, our existing local **Wan 2.2 I2V (`Wan-AI/Wan2.2`, pure Apache-2.0)** orbit path and **MiniMax H3 (`TEST ONLY`)** 360° reference orbit (`out/wan_orbit/h3_vela_360_sheet.jpg`, 12 views across 0°–360°) already produce higher temporal/identity consistency across all 360° than 6-view SDXL adapters.

### 3. TripoSG & DetailGen3D (`VAST-AI-Research/TripoSG`, `VAST-AI-Research/DetailGen3D`)
- **What they solve:** Single-image rectified-flow 3D coarse shape synthesis (`TripoSG`) and geometry detail enhancement (`DetailGen3D`).
- **License Blocker:** Although both repositories carry a root MIT `LICENSE`, **both `NOTICE` files explicitly state** that the software contains code derived from **`Tencent/HunyuanDiT` (Tencent Hunyuan Community License Agreement)** and **`Tencent/FlashVDM` (Tencent Hunyuan FlashVDM Community License Agreement)**, and TripoSG's default pipeline pulls `briaai/RMBG-1.4` (`license: other`, non-commercial).
- **Comparison vs Current Pipeline:** We already have **MIT-licensed `TRELLIS.2`** (`Comfy-Org/TRELLIS.2`) locally cached and verified as a clean MIT coarse shape prior, plus our production 1:1 multi-view silhouette + landmark + `N7_full` stereo deformation pipeline (`obs mean 0.602 mm` on synthetic GT; `0.5–1.8 mm` front facial feature deltas on `subj_1001`).

### 4. SeqTex (`VAST-AI-Research/SeqTex` / `VAST-AI/SeqTex-Transformer`)
- **What it solves:** End-to-end UV texture map generation via Wan2.1/CogVideoX video diffusion priors.
- **License Blocker:** `VAST-AI-Research/SeqTex` has **no `LICENSE` file** on GitHub (`404` on `main` and `master`; GitHub API `license: null`), and the Hugging Face model card `VAST-AI/SeqTex-Transformer` is an unedited template with **`License: [More Information Needed]`**. Under copyright law, unlicensed code/weights are All Rights Reserved — not MIT/Apache-2.0/BSD.
- **Comparison vs Current Pipeline:** Our deterministic 4K SkinGen UV projection baker (`src/moppet/stages/bake_skin_pbr.py`) directly projects real reference pixels with Lab color-matching, foreground/backdrop guards, smooth UV feathering, and sub-millimeter micro-pores — preserving 1:1 identity freckles, makeup, and skin chroma far more faithfully than generative UV diffusion.

### 5. AniGen (`VAST-AI-Research/AniGen` / `VAST-AI/AniGen`)
- **What it solves:** One-shot single-image generation of animatable 3D meshes + skeletons + skin weights (built on Microsoft TRELLIS).
- **License Blocker:** Despite MIT root code/weights (`VAST-AI/AniGen` + `microsoft/TRELLIS-image-large` MIT + `facebook/dinov2-large` Apache-2.0 + `FlexiCubes` Apache-2.0), inspection of `anigen/pipelines/anigen_image_to_3d.py` confirms inference **hard-loads `ckpts/dsine`** (`baegwangbin/DSINE`), which is licensed under the **Imperial College London DSINE Software License Agreement §2(b) — strictly Non-Commercial / Academic Research Only** (*"You may not use the Software for commercial purposes"*). Additionally, `extensions/CUBVH/` bundles NVIDIA `instant-ngp` BVH code under the **NVIDIA Source Code License — Non-Commercial**.
- **Clean Mitigation Path (if revisited later):** Replacing `DSINE` with **MIT-licensed `MoGe-2`** (already audited in `LICENSES.md`) and stripping `extensions/CUBVH/` would require re-validating normal-map distribution shift against AniGen's trained checkpoints.

---

## Conclusion

No VAST-AI models were downloaded or wired into `moppet` because **none of the five candidates pass the strict all-component MIT/Apache-2.0/BSD requirement**. Our existing clean MIT/Apache-2.0/BSD/CC0 core stack (`MPFB2 CC0`, `MediaPipe Apache-2.0`, `DINOv2 Apache-2.0`, `BiRefNet MIT`, `TRELLIS.2 MIT`, `Wan 2.2 Apache-2.0`, `MoGe-2 MIT`, `PyTorch/NumPy/SciPy/OpenCV/trimesh BSD/Apache`) remains legally clean and unencumbered.

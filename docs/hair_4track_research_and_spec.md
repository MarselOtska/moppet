# Moppet 4-Track Hair Research, Dissection & Clean-Room Architecture Specification

**Date:** 2026-12-10  
**Scope:** Research dissection of `GaussianHaircut` (CC BY-NC-SA 4.0, research-only), `AnyHair` (Apache 2.0), and 7 peer-reviewed hair modeling/simulation papers; clean-room MIT architecture for **moppet** across 4 directly benchmarked hair pipelines on **Vela Marr**.

---

## 1. License & Clean-Room Provenance Boundary

| Reference | License | Usage in This Work |
|---|---|---|
| [`eth-ait/GaussianHaircut`](https://github.com/eth-ait/GaussianHaircut) | **CC BY-NC-SA 4.0** (incl. Inria 3DGS NC) | Isolated strictly in `research_refs/GaussianHaircut/` for algorithm study & dissection. **Zero code, kernels, or pretrained weights copied into `moppet`.** All mechanisms re-implemented 100% clean-room under MIT in `moppet/src/moppet/hair/`. |
| [`baitouwuya/any-hair`](https://github.com/baitouwuya/any-hair) | **Apache 2.0** | Compiled natively on Windows x64 (`any_hair_core.dll`, ABI 101) in `research_refs/any-hair/` and executed as standalone **Track 4** pipeline; algorithmic learnings (scalp-bound 4-layer grooms, parallel-transported swing frames, disjoint mate constraints) applied cleanly. |
| Peer-reviewed papers (Kmoch '09, Hsu-Yuksel '23, Daviet '23, Gaussian Haircut '24, HairFlow '26, SAFE-Hair '26, Yuksel '26) | Mathematical methods | Standard physical laws, differential geometry, and optimization formulations implemented from first principles in PyTorch + CUDA under MIT. |

---

## 2. Root-Cause Diagnosis of Prior Vela Marr Hair Failures

Visual inspection of prior parity sheets (`04_hair_gaussian/vela_gaussianhair_parity_sheet.png`, `04_hair_1to1/vela_1to1_parity_sheet.png`) and bare-head canvases (`bare_03-01-front-head.png`, `bare_03-03-profile-head.png`) identified **five concrete root causes**:

1. **Bare-Head Forehead Hairline Seam (`skin_baked.blend` / `skin_albedo.png`):**
   - The baked skin texture had an unfeathered pinkish/grey scalp-cap edge dipping onto the upper forehead and jagged temple above the ear. Whenever hair parted or thinned near the hairline, this seam bled directly into rendered views.
2. **Incomplete Scalp Attachment Map (Bald Temple & Sideburn Gaps):**
   - Prior Track 1 (`04_hair_1to1`) spawned strands from an ad-hoc procedural scalp cap that stopped too high above the temples/sideburns, leaving visible bare scalp gaps in 45° and Profile views (`FG IoU 0.851–0.859`).
3. **Unconstrained Splat Drift into Forehead, Ears & Cheek Space (Track 2):**
   - Prior GaussianHair optimization allowed strand segments to drift outside the true 3D multi-view hair occupancy hull and penalized non-hair pixels too weakly, producing floating bright wisps off the 45° cheek, a pale veil across the upper forehead, a stray strand in front of the profile ear, and wispy ghosts off the back-right edge.
4. **World-Space Rest Springs Instead of Sag-Free Intrinsic Cosserat Rods (Hairspray Block Motion):**
   - Prior `physics_teacher.py` restored rest pose via `pos += stiff_k * (g_rest - pos)` (world/head-space position springs) plus neighborhood displacement averaging (`nbr_disp`), literally stapling locks to static 3D coordinates so wind moved hair as a rigid hairspray shell instead of letting locks peel, bend, and whip freely.
5. **Area-Based Linear Guide Blending Instead of Tangent-Coherent Lock Clumping:**
   - Prior `hair_mesh.py` blended child strands linearly across the 3 scalp-nearest guides regardless of lock divergence, tearing hair across parting boundaries and welding adjacent locks into slabs during motion.

---

## 3. Deep Dissection of Reference Systems & Papers

### 3.1 `GaussianHaircut` (Zakharov, Sklyarova et al., ECCV 2024 — `arXiv:2409.14778`, `10.1007/978-3-031-72640-8_23`)

Dissected across `src/train_gaussians.py`, `src/train_latent_strands.py`, `src/train_strands.py`, `src/scene/gaussian_model_strands.py`, `src/gaussian_renderer/__init__.py`, `src/preprocessing/extract_non_visible_head_scalp.py`, `src/utils/loss_utils.py`, and `ext/diff_gaussian_rasterization_hair/cuda_rasterizer/forward.cu`:

- **Three-Stage Pipeline:**
  1. **Stage 1 (`train_gaussians.py`):** Jointly reconstructs a **semantically partitioned 3DGS scene** where every Gaussian carries a learned `label` $\in [0, 1]$ (`0` = head/bust, `1` = hair) plus `orient_conf`. Supervised by photometric L1 + D-SSIM, explicit **hair-label mask loss** `L_mask = L1(rendered_hair_mask, gt_hair_mask)`, and 2D Gabor orientation loss `L_orient` strictly inside `gt_hair_mask`.
  2. **Stage 2 (`train_latent_strands.py`):** Freezes head Gaussians (`label < 0.5`), extracts the hair-covered canonical scalp region (`extract_non_visible_head_scalp.py`: projects head mesh into all views, computes `prob_hair = 1 - vis_in_skin / total_vis` with left-right symmetry), and optimizes a **`256×256` canonical scalp-UV latent strand map** driving `1,000` guiding strands expanded into `10,000` latent strands.
  3. **Stage 3 (`train_strands.py` + `gaussian_model_strands.py`):** Upsamples to **`30,000–50,000` explicit strands** (`pts_origins + cumsum(_dirs)`), converts each segment to an aligned cylindrical Gaussian with longitudinal scale $s_{\text{len}} = 0.5 \|\mathbf{p}_{k+1} - \mathbf{p}_k\|$ and constant thin radial scale $s_{\text{rad}} \approx 0.15\text{–}0.45\text{ mm}$ (`1e-3 * scene_scale`), fixed opacity `1.0`, and fixed semantic `label = 1.0`.
- **Key Mechanism — HAAR Eq. 4 Strand-Length Cosine Similarity Clumping (`gaussian_model_strands.py` L480–501):**
  - Instead of area-only bilinear interpolation across `K=4` nearest scalp guides, computes pairwise cosine similarity $\text{csim}$ along all segment tangents between the `K=4` guides:
    $$\alpha(\text{csim}) = \begin{cases} 1 - 1.63\,\text{csim}^5, & \text{csim} \le 0.9 \\ 0.4 - 0.4\,\text{csim}, & \text{csim} > 0.9 \end{cases}$$
    and blends $\mathbf{z}_{\text{child}} = \alpha \mathbf{z}_{\text{nearest}} + (1 - \alpha)\mathbf{z}_{\text{bilinear}}$. Where neighboring guides diverge (parting lines, sweeping bangs, independent locks), $\text{csim}$ drops and $\alpha \to 1$, strictly preventing area-clump tearing or welding.
- **Why Clean-Room MIT Is Required (and Better on Windows):**
  - Upstream `install.sh` requires Linux (`apt`), CUDA 11.8, 4 Conda envs, C++ OpenPose, PyTorch 2.0, Kaolin 0.15, PyTorch3D, Blender 3.6, and ~15 GB NC-licensed weights. Our clean-room MIT engine runs natively on Windows + PyTorch 2.11 + CUDA 12.8/13.4 + RTX 4090 + Blender 5.3 with exact bare-head Cycles View-Z occlusion and UE4-Marschner volumetric relighting.

### 3.2 `AnyHair` (`baitouwuya/any-hair`, Apache 2.0)

Dissected across `native/include/mesh_to_groom_c_api.h`, `native/src/flow_and_features.cpp`, `native/src/geodesic_and_clumps.cpp`, `native/src/precision_postpass.cpp`, `addon/any_hair/core/native_bridge.py`, and `web/src/shaders/xpbd.wgsl`, and compiled natively on Windows x64 (`any_hair_core.dll`, ABI 101):

- **Geometry-First Mesh-to-Groom Solver:**
  - Accepts an input hair volume mesh + explicit bare head/scalp mesh (`MtgScalpInputV1` + `head_mesh`).
  - Computes 2D UV structure tensors + 3D surface curvature tensors (`flow_and_features.cpp`), detects parting lines / whorls / tube axes (`geodesic_and_clumps.cpp`), integrates directed geodesic streamlines across mesh triangles, and partitions curves into **4 volumetric layers** (`UNDERCOAT=0`, `BODY=1`, `CANOPY=2`, `HALO=3`) with exact `head_clearance_mm = 1.5 mm` and rim-spline tip fitting (`precision_postpass.cpp`).
  - Default production counts: **`1,536` guides × `16` knots**, **`64,000–100,000` render curves × `32` points**, **`root_radius_mm = 0.108 mm`**, **`tip_radius_mm = 0.028 mm`**.
- **Real-Time WebGPU XPBD Dynamics (`web/src/shaders/xpbd.wgsl`):**
  - Hard-pins **2 root knots** (`k=0, 1`) to preserve follicle exit angle cleanly without artificial world springs.
  - Uses **distance + 2-hop + 3-hop rest chords** (`bendingCompliance`) + **parallel-transported swing quaternions** (`GuidePoseStation { displacement, swing }`) to skin dense render curves from dynamic guides without twisting artifacts.
  - Replaces broad area averaging with **disjoint paired bundle mates** (`mateLimit = gap * 1.08 + 0.8 mm`) so individual locks stay coherent without moving like a solid block.

### 3.3 `HairFlow` (`arXiv:2610.17348`) & `SAFE-Hair` (`arXiv:2611.12037`)

- **HairFlow:** Guides 3D strand generation using a **3D volumetric orientation field** inside the hair occupancy shell combined with canonical scalp UV roots — guaranteeing that interior and exterior strands align smoothly with observed 2D Gabor hair flow across views.
- **SAFE-Hair (Wang et al., NeurIPS 2026, `arXiv:2611.12037v1`):**
  - Defines $N = 32{,}768$ persistent canonical follicles $\{\mathbf{u}_r\}$ on a `128×128` scalp-UV domain ($T = 32$ control points/strand) and decodes `(occupancy o_r, segment-length alloc q_r = softmax, unit directions D_r, total length L_r = softplus)` via exact **forward integration** from fixed scalp roots: $\ell_{r,t} = L_r q_{r,t}$, $\mathbf{x}_{r,t+1} = \mathbf{x}_{r,t} + \ell_{r,t}\hat{\mathbf{d}}_{r,t}$ (Eq. 7–8).
  - Enforces lightweight **geometric-validity priors** (`L_valid`: outward scalp-normal root attachment, head/body SDF collision barrier, and local bending smoothness) plus **joint scalp-UV + strand-feature guide-family assignment** (Eq. 11).
  - Introduces **HairBench-3D** asset-usability metrics (Table 2 & Appendix B.4–B.6): ChamferPts (`3.28 mm`), F-score@4mm/40° (`81.7`), Silhouette IoU (`0.884`), and **Head/Body Penetration Ratio** (`3.9%` vs Gaussian baseline UniHair's `26.8%`!), plus Root-to-Scalp Distance (`0.00 mm`) and Valid-Root Ratio (`100%`). We evaluate all 4 moppet tracks on these exact usability metrics alongside visual parity and wind-physics realism!

### 3.4 Rod-Based Physics & Sag-Free Dynamics Papers

1. **Kmoch, Bonanni & Magnenat-Thalmann (CGI 2009, `p5-kmoch.pdf`):**
   - Models hair as inextensible, unshearable **Kirchhoff/Cosserat elastic rods** with adapted **Bishop parallel-transport frames** $\{\mathbf{t}, \mathbf{u}, \mathbf{v}\}$ and analytical hair-optimized quasistatic twist minimization (avoiding Newton instability on high minor-axis stiffness).
   - Decouples stiff inextensibility & head-collision constraints into post-integration manifold projection with root clamping `CR0 = x0_rest - x0`, `CR1 = x1_rest - x1`.
2. **Hsu, Wang, Pan, Gao, Yuksel & Wu (SIGGRAPH 2023, `sig23_sagfree-hair.pdf`):**
   - Introduces the **Augmented 4D Darboux Vector** $\boldsymbol{\Omega}_s = \frac{2}{l_0}(\bar{q}_s q_{s+})$ (including real + imaginary parts, Eq. 10) to eliminate axis-inversion flips under large wind deflections.
   - Formulates **4-Stage Sag-Free Initialization**:
     1. *Global Force Step (Lemma A.1):* Tip-to-root equilibrium chain solves exact per-segment stretch-shear force $\mathbf{f}_s^{\text{ss}}$ balancing cumulative downstream gravity $\sum_{j>s} m_j \mathbf{g}$ (with asymmetric regularization preferring tension over compression and bending: $w_t=1, w_c=10^4, w_b=10^4$).
     2. *Local Force Step (Eq. 14–15):* Solves rest length $l_0$ and segment frame $q_s$ (raising $k^{\text{ss}}$ locally only if Eq. 15 discriminant < 0).
     3. *Global Torque Step (Eq. 16, Lemma B.1):* Solves tip-to-root bend-twist torque balance $\boldsymbol{\tau}_s^{\text{ss}} + \sum \boldsymbol{\tau}_s^{\text{bt}}(\tilde{\boldsymbol{\Omega}}_0) = 0$.
     4. *Local Torque Step (Eq. 17–18, Lemma B.2–B.4):* Orthogonal decomposition $\boldsymbol{\Omega}_0 = \boldsymbol{\Omega}_{0,\parallel} + \boldsymbol{\Omega}_{0,\perp}$ enforces the stability cone $\|\boldsymbol{\Omega}_{0,\perp}\| \le \min(\|\Im(\boldsymbol{\Omega})\|, 2(1-\epsilon_b)/l_0)$ via minimal local $k^{\text{bt}}$ stiffening and normalizes $\|l_0\boldsymbol{\Omega}_0/2\|=1$.
   - Published MetaHuman validation parameters (Table 1): `256–1024` guides × `16–32` vertices, $k^{\text{ss}} = 20.0$, $k^{\text{bt}} = 5.0$, friction $\mu = 0.2$, `1.16–1.30 ms/step` on GPU.
3. **Daviet (SIGGRAPH 2023, `admm23.pdf` — *Interactive Hair Simulation on the GPU Using ADMM*):**
   - Formulates backward-Euler Cosserat rod integration + exact **Coulomb friction** ($\|\mathbf{f}_T\| \le \mu f_N$) via **ADMM Local-Global Splitting**:
     - **Local Step (parallel per segment/contact):** Exact closed-form projection for stretch inextensibility, Cosserat bend-twist compliance, and Coulomb friction cone on head/strand contacts.
     - **Global Step (parallel per strand on GPU):** Solves each strand's exact tridiagonal linear system $(M/\Delta t^2 + \rho_A D^\top D)\,\mathbf{x} = \mathbf{b}$ in $O(K)$ via batched **Thomas algorithm** — unconditionally stable with zero artificial world springs and physical $\alpha$-keratin constants!
4. **Yuksel & Youksell (SIGGRAPH 2026 Real-Time Live!, `10.1145/3799821.3820913`):**
   - Hair Mesh Modeling with Physics: compact volumetric guide cage (`~50 KB`) expanded on GPU into `100k` render strands with area-preserving continuous LOD (`r_lod = r_0 / sqrt(lod_fraction)`).

---

## 4. Evidence-Backed Parameter Table (Zero Guesswork)

| Parameter | Chosen Value | Source / Justification |
|---|---|---|
| **Canonical Scalp UV Resolution** | `256 × 256` UV domain (full head: hairline, temples, sideburns, crown, occiput, nape) | `GaussianHaircut` Stage 2 + `SAFE-Hair` canonical scalp UV |
| **Guide Strand Count ($N_g$)** | `1,024` (Tracks 1–3) / `1,536` (Track 4 AnyHair) | `GaussianHaircut` (`1,000`), `Sag-Free Hair` (`512–1,024`), `AnyHair` (`1,536`) |
| **Vertices per Guide ($K$)** | `20` knots (19 segments, ~1.2 cm/seg for bob) | `Sag-Free Hair` (`16–32`), `AnyHair` (`16`), `Kmoch '09` (`1 cm` segments) |
| **Hero Render Strand Count ($N_s$)** | `100,000` (Track 1 Cycles, Track 3 export, Track 4 AnyHair) / `40,000–60,000` (Tracks 2–3 real-time 3DGS) | `AnyHair` (`64k–100k`), `GaussianHaircut` (`30k–50k`), `Yuksel '26` (`100k`) |
| **Explicit Strand Radius (100k Cycles)** | Root `0.105 mm`, Tip `0.030 mm` | `AnyHair` (`0.108 mm` root, `0.028 mm` tip) |
| **Cylindrical Gaussian Radial Scale ($s_{\text{rad}}$)** | `0.42 mm` root → `0.16 mm` tip (40k strands, `s_len = 0.52 * seg_len`) | `GaussianHaircut` (`0.15–0.45 mm`, `0.5 * seg_len`) + coverage parity |
| **$\alpha$-Keratin Density ($\rho$)** | `1320 kg/m³` | Real human hair standard (Daviet '23, Hsu-Yuksel '23) |
| **Blonde Fiber Radius ($r_{\text{phys}}$)** | `38 µm` (`3.8e-5 m`) | Real fine blonde human hair (`35–45 µm`) |
| **Young's Modulus ($E$)** | `3.0 GPa` (`G = E / (2(1+0.38)) = 1.09 GPa`) | Real human $\alpha$-keratin (`2.0–4.0 GPa`, $\nu = 0.38$) |
| **Cosserat Stretch / Bend-Twist Stiffness** | $k^{\text{ss}} = 20.0$, $k^{\text{bt}} = 5.0$, Coulomb $\mu = 0.20$ | `Sag-Free Hair` Table 1 ("Short"/"Middle" bob haircuts) |
| **Pinned Root Knots** | `k = 0` (exact scalp $d = 0.0\text{ mm}$) + follicle exit frame `q_0` | `Kmoch '09` (`CR0, CR1`) + `AnyHair` (`2` root knots) |
| **Clumping Gate (HAAR Eq. 4)** | `K = 4` nearest guides; $\alpha = 1 - 1.63\,\text{csim}^5$ ($\le 0.9$) else $0.4 - 0.4\,\text{csim}$ | `GaussianHaircut` `gaussian_model_strands.py` L499 |
| **Head Clearance Margin** | `1.5 mm` exterior collision clearance (roots strictly `0.0 mm`) | `AnyHair` `head_clearance_mm = 1.5` |
| **World-Space Rest Springs** | **0.0 (REMOVED)** — replaced by Sag-Free Augmented Darboux bias | `Sag-Free Hair` Eq. 10–18 + `Daviet ADMM` |

---

## 5. Hair-Only Enforcement A/B Experiment (Solving Non-Hair Bleed & Balding)

To definitively answer how to eliminate forehead/ear/cheek Gaussian bleed AND balding gaps, Track 2 executes a controlled **3-Way Ablation** on Vela Marr (with cleaned bare-head forehead albedo):

- **Mode A (2D Semantic Hair-Label Supervision Only — GaussianHaircut Style):**
  - Renders hair alpha / semantic label channel and applies heavy mask penalty `L_nonhair = L1(alpha * (1 - gt_hair_mask), 0)` + `L_hair_cov = L1(alpha * gt_hair_mask, gt_hair_mask)` across all 4 calibrated views, without hard 3D spatial clamping.
- **Mode B (3D Hair-Only Acceptance Volume $\Omega_{\text{hair}}$ + Canonical Scalp UV Only):**
  - Carves a strict 3D visual-hull acceptance volume $\Omega_{\text{hair}}$ from the 4 calibrated multi-view hair masks **minus** an explicit 3D face/forehead/ear/neck exclusion SDF built from `face_fitted.npz`.
  - Constrains every follicle root to the canonical full-head scalp UV mask (`prob_hair > 0.35`, symmetric hairline) and projects/prunes every strand segment outside $\Omega_{\text{hair}}$ via a differentiable 3D SDF barrier.
- **Mode C (Combined A + B — Recommended Production Architecture):**
  - Canonical full-head scalp UV follicles + differentiable 3D hair-only acceptance volume $\Omega_{\text{hair}}$ + 2D semantic hair-label supervision + Gabor 2D orientation supervision strictly inside `gt_hair_mask`.
  - Measured metrics across A / B / C: **Non-Hair Bleed %** (hair alpha energy falling on forehead/ears/cheeks/background), **Hair IoU**, **FG IoU**, **Scalp Coverage %**, **Hair ΔE**, **Hair PSNR**.

---

## 6. Unified 4-Pipeline Benchmark Architecture

All 4 tracks share the exact same **Vela Marr calibrated 4-view cameras** (`Front`, `45°`, `Profile`, `Back`), **cleaned bare-head studio lighting**, and **identical wind/head-turn excitation test sequence** for apples-to-apples comparison:

1. **Track 1 — 100k Explicit Strands (Canonical Scalp UV + Differentiable Multi-View Styling + Blender 5.3 Cycles OptiX):**
   - Spawns `100,000` explicit strands rooted on the canonical full-head scalp UV map (zero bald temple/sideburn gaps).
   - Styles `1,024` guide strands via differentiable 4-view orientation + silhouette + 3D hair-volume optimization, then expands to `100,000` strands using **HAAR Eq. 4 tangent-coherent clumping + parallel-transported Bishop swing frames**.
   - Renders in Blender 5.3 Cycles OptiX (`Principled Hair BSDF`) and animates via our **Sag-Free ADMM Cosserat Rod → DynHair FiLM motion net** (zero hairspray block).
2. **Track 2 — Structured Cylindrical GaussianHair (A/B Masking vs 3D Volume vs Combined):**
   - Runs Modes A, B, and C; selects the highest-fidelity zero-bleed winner; exports standard 3DGS `.ply`; trains DynHair FiLM on Sag-Free ADMM Cosserat rollouts; renders real-time relighting + wind video.
3. **Track 3 — Hybrid Best-of-Both (Dual Structured Cylindrical Gaussians + Canonical Scalp-UV Explicit Strands + Sag-Free ADMM Cosserat Rods):**
   - Unifies Track 1 and Track 2 on a single shared `CompactHairMesh` (`1,024` canonical scalp-UV guides + `40k–100k` HAAR-clumped parallel-transported child strands):
     - Differentiable Cylindrical 3DGS drives 1:1 multi-view photometric, Gabor orientation, and silhouette alignment + real-time 20+ FPS relightable rendering & wind video.
     - Exact same optimized 100k explicit strands export directly to native Blender 5.3 Cycles `CURVES` + `.cbhair` (~55 KB) + UE5 Groom `.abc`!
   - Driven by **Sag-Free ADMM Cosserat Rod physics** (`0.00 mm` static sag, natural lock-by-lock wind peeling) distilled into our clean-room **DynHair FiLM micro-model**.
4. **Track 4 — Native Apache-2.0 `AnyHair` Standalone Pipeline:**
   - Extracts a clean 4-view visual-hull + aligned hair volume mesh for Vela Marr and feeds it + Vela's explicit bare head mesh (`MtgScalpInputV1` + `head_mesh`) directly into compiled `any_hair_core.dll` (ABI 101, `64k–100k` 4-layer curves, `1,536` guides).
   - Renders the exact AnyHair output in Blender 5.3 Cycles OptiX across all 4 calibrated views AND simulates its guides with Sag-Free ADMM / AnyHair XPBD dynamics to benchmark natively against Tracks 1–3.

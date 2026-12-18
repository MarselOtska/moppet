# Neural Movement, Relightable 3DGS Hair & Cloud Training Plan (NeDO + H3 + H100/RTX 6000)

This plan specifies how `moppet` evolves from our **1:1 static photorealistic rigged character + 180-view (2°-step) ultra-fine needle-Gaussian hair** into **real-time interactive neural movement, relighting, and universal non-humanoid generalization** — utilizing **Apache-2.0 NeDO / Tiny-NeDO**, **MiniMax H3 synthetic multi-view/motion/relighting videos**, and **Google AI Ultra cloud compute (H100 / RTX 6000, 1,000–2,000 compute units/month)**.

---

## 1. Unified Real-Time Architecture (Fixed-Topology Mesh + Rigged 3DGS + Tiny-NeDO)

```mermaid
flowchart LR
    A["Locked 1:1 Bare Head + Body GLB<br/>(53 Bones + ARKit 52 Morphs + Zero-Makeup 4K Skin)"] --> B["SDF Collider Proxy<br/>(Head, Ears, Neck, Shoulders)"]
    A --> C["180-View (2 deg) Needle-3DGS Hair<br/>(80k sub-mm needles in hair_splats.ply)"]
    C --> D["Extracted 192 Elastic Guide Strands<br/>(Cosserat Rods + Frenet Frames)"]
    B --> E["Tiny-NeDO WebGPU Solver<br/>(~110K GNN, Apache-2.0, <2ms/frame)"]
    D --> E
    E --> F["Deformed Rod Frames -> Rigidly Drive<br/>80k Needle Gaussians (Zero Penetration!)"]
    G["H3 Orbiting-Light Videos"] --> H["Compact Neural Hair Appearance MLP<br/>(Marschner Anisotropic Sheen + Shadow)"]
    F --> I["Three.js WebGPU Real-Time Renderer<br/>(Mesh + Dithered Lashes + Dynamic 3DGS Hair)"]
    H --> I
```

### Why Needle-Gaussian 3DGS + Elastic Guide Rods + Tiny-NeDO Works
1. **Static Fidelity (Already Built):** `moppet/src/moppet/stages/hair_gaussian_splats.py` reconstructs `~60k–80k` ultra-fine anisotropic needle Gaussians (`~2.3 × 0.48 mm`) from **180 dense 2°-step H3 orbital views + 4 real turnaround views**, depth-occluded by our exact locked bare-head Z-buffer, and exports standard binary 3DGS `hair_splats.ply` + `hair_splats_rig.json`.
2. **Strand-to-Splat Binding (Next Milestone):**
   - Extract `128–256` continuous 3D guide strands directly through the high-density needle-Gaussian field by tracing anisotropic principal axes (`quat` major axis) from scalp roots (`d_head <= 4 mm`) downward to tips.
   - Bind each needle Gaussian $i$ to its nearest guide-rod segment $(s, u)$ in local Frenet-Serret coordinates $(\Delta p_i, \Delta R_i)$ with smooth multi-rod LBS weights ($K=3$ nearest strands) so curls and flyaways deform smoothly without tearing.
   - Similarly, for **non-human appendages** (like Thessk Vor's translucent iridescent **fin ears**, antennae, tails, or cloth), bind fin control lattices or clothing meshes directly to the same elastic graph!
3. **Penetration-Free Real-Time Physics via NeDO / Tiny-NeDO (`zhojyu/nedo`, Apache-2.0):**
   - **Reference:** Jingyu Zhou, Miles Macklin, Anka He Chen et al., *NeDO: Neural Deformable Optimizer* (`github.com/zhojyu/nedo`, **Apache-2.0**, `zhoujingyu.com/nedo/`).
   - **Why NeDO beats naive XPBD or unconstrained neural deformers:** NeDO trains a tiny ~110K-parameter Graph Neural Network to act as an **iterative implicit-Euler energy minimizer** with **interleaved analytical collision/penetration truncation** against a signed distance field (head, ears, shoulders).
   - **Tiny-NeDO in Three.js WebGPU:** Because `192 guide strands × 12 segments = 2,304 nodes`, a 4-iteration Tiny-NeDO pass executes in **`< 2.0 ms/frame`** in WebGPU compute shaders, guaranteeing:
     - **Zero hair-through-face / hair-through-ear / hair-through-shoulder penetration**,
     - Smooth natural inertia, bounce, and head-turn lag,
     - Exact skinning compatibility when the head bone (`head`, `neck_01`) rotates or ARKit 52 blendshapes animate!

---

## 2. Synthetic Data Generation Pipeline Using MiniMax H3 + Blender

We can generate three complementary H3 video datasets per character using our exact turnaround photos as anchors:

| H3 Capture Type | Anchor Setup | Frames / Resolution | Exact Downstream Purpose |
| :--- | :--- | :--- | :--- |
| **1. Dense 360° Static Orbit** *(already proven on Vela Marr!)* | 3 anchored arcs (`0->90`, `90->180`, `180->360`), static expression & lighting | `372` frames -> sample **`180` views (every 2°)** | Ultra-fine 80k needle-Gaussian static hair (`hair_splats.ply`) + 3D visual-hull prior for complex non-human crests/fins |
| **2. Frozen-Head 360° Relighting Sweep** | `first_frame = last_frame = real_ref` (`Front`, `45°`, `Profile`, `Back`), orbiting soft key light | `4 × 60 = 240` frames | Trains compact **Neural Hair & Skin Relighting MLP** (`SH-1 -> Marschner` directional specular glint + self-shadowing) |
| **3. Controlled Head-Turn & Gentle Wind Motion** | Anchor neutral start -> `±25°` yaw/nod + light fan breeze | `120–180` frames | Extracts 2D optical-flow strand displacement curves to auto-calibrate **Tiny-NeDO** bend stiffness, stretch resistance, and damping per hairstyle! |

---

## 3. Google AI Ultra Cloud Training Plan (H100 / RTX 6000 — 1,000–2,000 CU/Month)

With **1,000–2,000 compute units/month** on H100 (80 GB) or RTX 6000 Ada (48 GB), we should NOT waste compute training giant end-to-end 3D foundation models from scratch. Instead, we train **3 surgical, high-leverage specialist models** that directly solve our exact observed bottlenecks across humans, non-human humanoids (Thessk Vor), and future organics:

### Track 1: Universal Humanoid & Non-Human Anatomical Keypoint + Part Segmenter
- **Problem Solved:** As proven on **Thessk Vor**, human-only detectors (`MediaPipe 478`, `SAM2` human prompts) completely fail on non-human humanoids (`0/478` landmarks; `88.5%` broken silhouette; `52%` hallucinated hair on a bald amphibian!).
- **Architecture:** Frozen `DINOv2-Base` (Apache-2.0) backbone + lightweight multi-scale heatmap decoder predicting **64 universal humanoid anatomical pins** (bilateral eye centers/canthi/lids, nostrils/snout, mouth corners/vermilion, chin/jaw, ear/fin attachment roots, cranial crest ridge points) + **5 semantic masks** (`solid_head`, `translucent_appendage`, `hair_or_fur`, `eyes`, `clothing`).
- **Training Data (100% Automated Synthetic):**
  - Generate **40 diverse synthetic characters** in headless Blender (15 diverse humans + 15 non-human humanoids: amphibians, elves, horns, snouts, crests, fin ears + 10 stylized/creature organics) × 24 viewpoints × 4 lighting conditions = **`3,840` exact ground-truth RGB + 64-pin + 5-mask training frames**, augmented with **`1,200` H3 photorealistic restyled frames** (pseudo-labeled via exact pixel-aligned Blender renders!).
- **Compute Budget:** **~45–70 CU** (`~6–8 hours` on 1× H100).
- **Acceptance Gate:** `<= 1.5 mm` median landmark error on BOTH human refs (Vela Marr, `subj_1003`) AND non-human humanoids (Thessk Vor), `>= 0.97` foreground/fin/hair mIoU!

### Track 2: Character-Conditioned `Tiny-NeDO` Hair, Fin & Cloth Physics Optimizer
- **Problem Solved:** Real-time, zero-penetration elastic dynamics for 3DGS hair guide strands, translucent fin ears, and garments without running slow CPU cloth solvers or suffering clip-through artifacts.
- **Architecture:** Apache-2.0 **Tiny-NeDO** (`~110K` params, message-passing GNN on strand/mesh edges + head-SDF node features, unrolled 4-step implicit Euler with analytical SDF projection).
- **Training Data (100% Synthetic Physics Rollouts):**
  - Simulate **2,000 high-accuracy IPC / sub-stepped XPBD ground-truth trajectories** (each `150` frames of head turns, nods, walk bounces, and wind gusts) across 20 head/neck SDF proxies and 12 hairstyles (short crop, layered bob, long straight, wavy, curls, fin membranes, capes) -> **`300,000` physics transition pairs**.
- **Compute Budget:** **~120–180 CU** (`~16–22 hours` on 1× H100).
- **Export:** Quantized FP16/ONNX weights (`< 250 KB`) compiled directly into `moppet/web/` Three.js WebGPU compute shaders!
- **Acceptance Gate:** `< 0.5 mm` head/ear penetration across 100 unseen test motions, `< 2.0 ms/frame` inference in WebGPU.

### Track 3: Relightable Neural Hair & Organic Surface Appearance Decoder (SH -> Marschner)
- **Problem Solved:** Standard static 3DGS bakes fixed studio lighting into `f_dc`, looking flat when the user rotates lights or moves a character into a dramatic game/cinematic scene.
- **Architecture:** Compact per-splat / shared MLP (`3 × 64` hidden units, `< 40K` params) taking `(albedo_base, strand_tangent, view_dir, env_light_sh2)` and outputting view/light-dependent **Marschner R / TT / TRT anisotropic hair sheen** + soft scalp ambient occlusion.
- **Training Data:**
  - **20 H3 frozen-head orbiting-light videos** (across blonde, brunette, auburn, silver, curly, straight, wet amphibian scales, iridescent fins) + **Blender Cycles ground-truth relit hair grooms** (500 lighting environments).
- **Compute Budget:** **~40–60 CU** (`~5–8 hours` on 1× RTX 6000 / H100).
- **Acceptance Gate:** `>= 32 dB` PSNR on held-out novel light angles, zero dark-ring specular artifacts.

### Total Monthly Budget Summary
- **All 3 Tracks Combined:** **`~205–310 CU`** — using only **~15–25%** of a `1,000–2,000 CU/month` Google AI Ultra plan, leaving massive headroom for multi-species organic expansion (quadrupeds, creatures, full-body garments)!

---

## 4. Immediate Next Engineering Milestones
1. **Milestone 1 (Local RTX 4090 — Ready Now):** Extract 192 guide strands from our locked 180-view `hair_splats.ply` (`moppet/src/moppet/stages/hair_strands_from_3dgs.py`) and bind every needle Gaussian to its parent rod Frenet frame.
2. **Milestone 2 (H3 Local ComfyUI):** Capture one frozen-head 360° relighting sweep + one ±25° head-turn motion clip on Vela Marr to validate Track 2 & Track 3 data ingestion.
3. **Milestone 3 (Cloud H100 — Track 1 First):** Train the **Universal 64-Pin Humanoid Detector** so non-human humanoids (Thessk Vor + next organics) plug straight into the exact same automated sub-millimeter pipeline as humans!
4. **Milestone 4 (Cloud H100 -> WebGPU):** Train **Tiny-NeDO** (Track 2) and wire live animated 3DGS hair + fin-ear physics into `moppet/web/`.

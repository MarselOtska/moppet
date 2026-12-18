# Moppet Hair Data Card — Clean-Room MIT Procedural Groom Corpus v1

**Corpus ID:** `moppet_procedural_hair_corpus_v1`  
**Schema Version:** `1.0.0`  
**License (SPDX):** `MIT`  
**Generator Module:** `src/moppet/hair/procedural_corpus.py`  
**Build Script:** `benchmarks/hair/build_goal06_corpus.py`  
**Manifest:** `benchmarks/hair/manifests/corpus_v1_manifest.json`  
**Generated:** 2026-12-11 (deterministic, RTX 4090 CUDA 12.8)

---

## 1. Purpose & Clean-Room Provenance
`moppet_procedural_hair_corpus_v1` is a 100% clean-room, MIT-licensed synthetic 3D groom corpus constructed purely from deterministic mathematical curve equations on parametric morphed cranial surfaces and rendered with Moppet's clean-room MIT cylindrical 3DGS renderer (`gaussian_hair.py`).

- **Zero third-party datasets:** No USC-HairSalon, CT2Hair, HairStep, MetaHumans, or scraped web assets.
- **Zero real people's images or biometric identities:** Every head morphology and hairstyle is procedurally synthesized from integer seeds.
- **Reproducibility:** Given `(split, family, seed, groom_id)`, `sample_groom_params` + `generate_procedural_groom` + `render_procedural_groom_views` reproduce bit-identical geometry and deterministic renders.

---

## 2. Partitioning & Zero-Leakage Guarantee
Splits are strictly isolated by **seed range**, **groom ID**, **cranial morphology (head width radius `head_rx`)**, and **unseen style families**:

| Partition | Grooms | Views (6/groom) | Seed Range | Head Width `head_rx` | Style Families | Disk Status |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `train` | 800 | 4,800 | `100000..100799` | `[78.0, 86.0] mm` | 10 core families (80 each) | 8 shards (`train_shard_000..007.npz`) |
| `val` (in-family) | 160 | 960 | `500000..500159` | `[73.0, 77.5] ∪ [86.5, 91.0] mm` | 10 core families (16 each) | 2 shards (`val_shard_000..001.npz`) |
| `val` (leave-family-out) | 40 | 240 | `500160..500199` | `[73.0, 77.5] ∪ [86.5, 91.0] mm` | 4 unseen families (10 each) | Included in `val_shard_001.npz` |
| `sealed` (reserved Goal 18) | 12 | 72 | `900000..999999` | Reserved | 6 reserved unseen families | **Locked (`allow_sealed=True` required); NOT generated on disk** |

### Style Families
- **Train (10 core families):** `straight_bob`, `straight_long_layered`, `wavy_shoulder`, `wavy_long_swept`, `curly_medium`, `coily_short_crown`, `spiky_short_crop`, `short_side_sweep`, `cropped_buzz_fade`, `bangs_fringe_bob`.
- **Validation Leave-Family-Out (4 unseen families):** `val_shag_mullet`, `val_pixie_asymmetric`, `val_spiral_ringlets`, `val_high_volume_blowout`.
- **Sealed Reserved (6 unseen families, Goal 18 only):** `sealed_coily_afro_volume`, `sealed_asymmetric_undercut`, `sealed_curtain_bangs_long`, `sealed_pompadour_swept`, `sealed_dense_curls_shoulder`, `sealed_buzz_receding_hairline` (locked to `benchmarks/hair/manifests/sealed_protocol.json`, SHA-256 `9ae59869c251468b35435bc1552b84fb13963040e8006be35b28b6a6fbd4f408`).

---

## 3. Physical Invariants & Coverage
Every generated groom enforces:
- **Exact root attachment:** `0.000 mm` root drift on its parametric morphed cranial ellipsoid (`32 × 32` canonical Lambert UV grid, `P = 24` points per strand).
- **Zero interior anatomy penetration:** Analytical radial clearance enforced against the morphed head/jaw/ear surface along the entire root-to-tip curve.
- **Physical melanin pigment:** Beer-Lambert absorption from `(eumelanin, pheomelanin, white_frac)` with individual gray/silver fiber sampling (not flat RGB paint).
- **Separate facial hair domain:** `254 / 1,000` grooms include a separate jawline/chin/lip facial hair domain (`stubble`, `short_boxed`, `full_beard`, `mustache_goatee`) rendered onto the portrait RGB while keeping `hair_mask_gt` strictly scalp-hair only.
- **Hard-case coverage (1,000 grooms):** `facial_hair` (254), `fine_blonde` (230), `curly_coily` (202), `noisy_mask` (167), `camera_error` (128), `cropped` (126), `asymmetric` (106), `dark_spiky` (96).

---

## 4. Shard Tensor Schema (`*.npz`, 100 grooms/shard, 486.7 MB total)
Each calibrated view (`yaws = [0°, 45°, 90°, 135°, 180°, 270°]`, `128 × 128`) provides:
- `occ_uv` `(B, 32, 32)` `float32`: binary follicle occupancy on canonical scalp UV
- `roots_uv_grid`, `normals_uv_grid` `(B, 32, 32, 3)` `float32`: exact cranial root positions (meters) & outward unit normals
- `strands_world` `(B, 1024, 24, 3)` `float32`: exact root-anchored 3D world strands (meters)
- `strand_pigment` `(B, 1024, 3)` `float32`: intrinsic linear RGB pigment (lighting-independent)
- `rgb_u8` `(B, 6, 128, 128, 3)` `uint8`: watertight triangle-Z-buffered Lambertian head + cylindrical 3DGS shaded hair (+ optional separate beard)
- `pigment_u8` `(B, 6, 128, 128, 3)` `uint8`: unlit intrinsic scalp hair pigment buffer
- `hair_mask_gt_u8`, `hair_mask_obs_u8`, `skin_mask_u8` `(B, 6, 128, 128)` `uint8`: clean GT scalp mask, optional hard-case noisy mask, and visible bare-skin mask
- `hair_depth_f16`, `bare_depth_f16` `(B, 6, 128, 128)` `float16`: exact visible hair depth & watertight bare-head depth (meters)
- `tangent_xy_f16` `(B, 6, 128, 128, 2)` `float16`: Z-buffered projected 2D GT fiber tangents
- `visibility_uv_u8` `(B, 6, 32, 32)` `uint8`: per-view front-facing scalp UV visibility mask
- `K`, `R_gt`, `t_gt`, `R_obs`, `t_obs`: exact ground-truth & optional hard-case jittered OpenCV camera matrices
- `meta_json`: serialized list of full `ProceduralGroomParams` dicts per groom

---

## 5. Dual-Prior Training Smoke Verification
Verified loading directly from `train_shard_000.npz` and evaluating on `val_shard_000.npz` (30 steps, batch size 8, seed 2026, RTX 4090):
- **`ScalpRectifiedFlowUNet` + `ScalpUVConditioner` + `ScalpFieldVariationalEncoder`:** `1.2061 -> 0.8508` train loss (`val = 0.8428`, finite, 8.8s)
- **`CoarseFineHairPriorNet` (Spectral-PCA ViT):** `0.6956 -> 0.1156` train loss (`val = 0.1074`, finite, 9.4s)

Visual verification artifacts:
- `benchmarks/hair/diagnostics/goal06/goal06_corpus_examples.png`
- `benchmarks/hair/diagnostics/goal06/goal06_distribution_plots.png`
- `benchmarks/hair/diagnostics/goal06/goal06_smoke_train.json`

---

## 6. Known Limitations & Scaling Policy
- Initial size (`1,000` grooms = `6,000` calibrated views) is sized to validate prior learning curves and compute efficiency before considering scaling toward `10k+` grooms.
- Procedural strands are synthesized at `32 × 32` canonical UV guide resolution (`<= 1,024` follicles) without salon micro-clumping; salon fiber expansion (`125K` strands) is handled downstream in `/goal 08`.
- Synthetic renders use Moppet's cylindrical 3DGS shader rather than full Cycles path tracing (fast `0.77s/groom` generation); real-world domain gap is explicitly benchmarked against Vela Marr and Rex Thorbo in `/goal 07`.

# Moppet Hair Evaluation Metric Specification (Frozen in `/goal 01`)

**Version:** `1.0`  
**Implementation:** `src/moppet/hair/eval_metrics.py`  
**Unit Test Fixtures:** `tests/unit/test_hair_eval_metrics.py`

---

## 1. Pixel-Space & Coordinate Conventions
- **World space:** Right-handed meters, Z-up, `-Y` forward (facing front camera), `+X` subject-left.
- **OpenCV cameras:** `p_cam = R @ p_world + t`, `u = fx * x/z + cx`, `v = fy * y/z + cy`.
- **Blender Cycles vs OpenCV pixel center offset:**
  - Blender Cycles treats `(0, 0)` as the top-left corner of pixel `(0, 0)`, placing pixel `(px, py)` center at `(px + 0.5, py + 0.5)`.
  - `gaussian_hair_cuda.cu` evaluates pixels at `(px, py)`.
  - `opencv_to_blender_camera_params(..., pixel_center_convention="center")` reconciles the exact `0.5 px` shift whenever synthetic analytic camera fixtures compare CUDA rasterization and Cycles directly.

## 2. Mask Thresholds & Domain Separation
- **Ground-truth binary mask threshold:** `mask_thresh = 0.50`.
- **Primary predicted hair alpha threshold:** `alpha_thresh = 0.35`, **always accompanied by the full sensitivity curve** across `alpha_thresh in {0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80}`.
- **Domain separation:**
  - `gt_hair`: scalp hair only (excludes face/body/background/beard).
  - `gt_beard`: facial hair evaluated independently (`beard_iou`) when present.
  - `fg_iou`: full foreground silhouette (`(bare_fg | pred_hair)` vs `(gt_fg | gt_hair)`), reported separately from `hair_iou`.
  - **Root cap exclusion rule:** In Cycles renders, an under-scalp root cap MUST NOT share `pass_index = 5` with hair strands when measuring strand silhouette coverage (audited in `/goal 02`).

## 3. Depth-Aware Visible Non-Hair Skin & Ear Contamination
- `vis_nonhair_skin = (gt_skin > 0.50) & (~gt_hair_in_front) & (~gt_beard) & bare_fg`.
- `vis_ear_nonhair = (ear_pinna_2d > 0.50) & (~gt_hair_in_front) & (~gt_beard) & bare_fg`.
- Hair legitimately covering the ear pinna or cheek in ground truth is **never** counted as a false positive.
- **Per-view false-positive skin fraction:** `skin_bleed_pct = 100 * |pred_hair & vis_nonhair_skin| / |vis_nonhair_skin|`.
- **Per-view visible ear contamination:** `ear_contamination_pct = 100 * |pred_hair & vis_ear_nonhair| / |vis_ear_nonhair|`.
- **Fraction of predicted hair outside target:** `fp_outside_target_pct = 100 * |pred_hair & (~gt_hair)| / |pred_hair|`.
- **Exact reconciliation rule:** Every view stores integer `raw_counts` (`hair_tp`, `hair_fp`, `hair_fn`, `hair_union`, `vis_skin_fp`, `vis_skin_den`, `vis_ear_fp`, `vis_ear_den`). Weighted aggregate bleed MUST satisfy `skin_bleed_pixel_weighted_pct == 100 * sum(vis_skin_fp) / sum(vis_skin_den)` exactly. Both unweighted per-view mean, worst-view, and pixel-weighted aggregate are reported.

## 4. Boundary, Silhouette, Tangent, and Depth Metrics
- **Boundary F-score:** `boundary_f1_2px` and `boundary_f1_4px` on 1-pixel morphological contours.
- **Symmetric Chamfer distance:** `chamfer_px` in pixels.
- **Signed silhouette distance:** predicted contour distance against GT signed distance field (`+` outside GT, `-` inside GT): `mean`, `median`, `p90_abs`.
- **Unsigned hair tangent angular error:** `arccos(|t_pred · t_gt|)` in `[0°, 90°]` over reliable eroded hair pixels (`orient_conf >= 0.25`): `median`, `p90`, `mean`.
- **Visible surface depth error (synthetic GT):** `|z_pred - z_gt| * 1000` in mm over valid overlapping foreground hair pixels: `median`, `p95`, `mean`.

## 5. Colorimetry & Perceptual Metrics
- **Color transform pipeline:** `uint8 sRGB / 255.0` → exact IEC 61966-2-1 `srgb_to_linear` → `M_sRGB_to_XYZ` (D65) → exact `CIE L*a*b*` (float64, no 8-bit OpenCV quantization).
- **Primary color error:** Exact **Sharma-Wu-Dalal (2005) CIEDE2000** (`delta_e_2000_mean`, `delta_e_2000_med`, `delta_e_2000_p90`) computed over the **3px-eroded common hair mask** (`erode(pred_hair & gt_hair, r=3)`).
- **Legacy baseline traceability:** `legacy_dE76_palette` (distance of medians) and `legacy_dE76_pixel_med` are retained strictly for baseline reconciliation and never used as gates.
- **Auxiliary image metrics (not primary geometry gates):** `psnr_common_hair`, `psnr_full`, `ssim_common_hair`, `ssim_boundary`, and clean-room MIT multi-scale Sobel gradient L1 (`perceptual_ms_grad_common`, `perceptual_ms_grad_boundary`).

## 6. Reference Consistency & Splits
- `validate_reference_consistency` checks head containment, 3D→2D landmark reprojection error, segmentation sharpness, and leave-one-out multi-view hair visual-hull support, producing per-view status (`VALID | DOWNWEIGHTED | REJECTED`), weights, and per-pixel `uncertainty_mask`s. Both raw and confidence-weighted metrics are reported.
- `validate_split_manifest` guarantees zero identity, synthetic-family, or view overlap across `train`, `dev_val`, and `sealed_final` partitions and verifies canonical SHA-256 manifest integrity.

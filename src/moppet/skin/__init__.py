"""Clean-room SkinGen 4K/8K PBR skin subsystem: Rust/NumPy kernels, UV inpainting, and layer stack."""

from moppet.skin.rust_ops import (
    build_hair_card_strips_fast,
    compute_rolls_from_out_normals,
    has_rust_skin_hair_ops,
    oklab_harmonize,
    oklab_to_srgb_np,
    rnm_blend_fast,
    srgb_to_oklab_np,
    uv_dilate,
    uv_inpaint_multiscale,
)
from moppet.skin.skingen import (
    SkinLayer,
    apply_skingen_stack,
    compute_chromatic_sss_falloff,
    harmonize_head_to_body_oklab,
    parse_srgb_color,
    synthesize_cavity_and_zone_roughness,
)
from moppet.skin.uv_inpaint import (
    SKIN_ZONES,
    ZONE_ORDER,
    SkinZoneSpec,
    build_temples_mask,
    build_zone_masks_dict,
    find_local_lama_model,
    inpaint_uv_regions,
    synthesize_skin_zone_mask,
)

__all__ = [
    "SKIN_ZONES",
    "ZONE_ORDER",
    "SkinLayer",
    "SkinZoneSpec",
    "apply_skingen_stack",
    "build_hair_card_strips_fast",
    "build_temples_mask",
    "build_zone_masks_dict",
    "compute_chromatic_sss_falloff",
    "compute_rolls_from_out_normals",
    "find_local_lama_model",
    "harmonize_head_to_body_oklab",
    "has_rust_skin_hair_ops",
    "inpaint_uv_regions",
    "oklab_harmonize",
    "oklab_to_srgb_np",
    "parse_srgb_color",
    "rnm_blend_fast",
    "srgb_to_oklab_np",
    "synthesize_cavity_and_zone_roughness",
    "synthesize_skin_zone_mask",
    "uv_dilate",
    "uv_inpaint_multiscale",
]

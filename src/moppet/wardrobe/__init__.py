"""Phase 4 Wardrobe Engine: barycentric cage conforming, multi-layer collision push-out,
4-bone skin-weight transfer, occluded body culling, and CC0 starter wardrobe presets.
"""

from moppet.wardrobe.conform import (
    ConformedGarment,
    GarmentSlot,
    bind_garment_cage,
    conform_wardrobe_stack,
    measure_surface_penetration,
)
from moppet.wardrobe.cull_body import (
    CullResult,
    build_protected_body_mask,
    cull_occluded_body_faces,
)
from moppet.wardrobe.rust_ops import (
    bary_cage_conform,
    cull_hidden_body_faces,
    decimate_mesh_qem,
    has_wardrobe_lod_rust_ops,
    layer_collision_pushout,
    transfer_skin_weights,
)
from moppet.wardrobe.starter_wardrobe import (
    STARTER_WARDROBE_PALETTES,
    VELA_MARR_NEWS_OUTFIT_1_PALETTE,
    build_bodysuit_turnaround,
    build_boots,
    build_starter_wardrobe,
    build_tailored_suit_blazer_trousers,
    build_trousers,
    build_tshirt,
)
from moppet.wardrobe.transfer_weights import transfer_garment_skin_weights

__all__ = [
    "ConformedGarment",
    "CullResult",
    "GarmentSlot",
    "STARTER_WARDROBE_PALETTES",
    "VELA_MARR_NEWS_OUTFIT_1_PALETTE",
    "bary_cage_conform",
    "bind_garment_cage",
    "build_bodysuit_turnaround",
    "build_boots",
    "build_protected_body_mask",
    "build_starter_wardrobe",
    "build_tailored_suit_blazer_trousers",
    "build_trousers",
    "build_tshirt",
    "conform_wardrobe_stack",
    "cull_hidden_body_faces",
    "cull_occluded_body_faces",
    "decimate_mesh_qem",
    "has_wardrobe_lod_rust_ops",
    "layer_collision_pushout",
    "measure_surface_penetration",
    "transfer_garment_skin_weights",
    "transfer_skin_weights",
]

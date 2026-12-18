"""Phase 4 Export Subsystem: Role-based LOD0-LOD3 Baker, `character.moppet.json` Sidecar,
OpenUSD Hair Groom Exporter, and Multi-Engine Auto-Setup Generators (Blender, UE5, Unity).
"""

from moppet.export.engine_autosetup import (
    generate_all_autosetup_scripts,
    generate_blender_autosetup,
    generate_ue5_autosetup,
    generate_unity_autosetup,
)
from moppet.export.lod_baker import (
    LIGHT_ROOM_PRESETS,
    LUT_PRESETS,
    ROLE_LOD_INDEX,
    ROLE_TRIANGLE_BUDGETS,
    LodMesh,
    bake_lod_chain,
    bake_role_lods,
    build_moppet_sidecar,
    export_hair_groom_usda,
    write_moppet_sidecar,
)

__all__ = [
    "LIGHT_ROOM_PRESETS",
    "LUT_PRESETS",
    "LodMesh",
    "ROLE_LOD_INDEX",
    "ROLE_TRIANGLE_BUDGETS",
    "bake_lod_chain",
    "bake_role_lods",
    "build_moppet_sidecar",
    "export_hair_groom_usda",
    "generate_all_autosetup_scripts",
    "generate_blender_autosetup",
    "generate_ue5_autosetup",
    "generate_unity_autosetup",
    "write_moppet_sidecar",
]

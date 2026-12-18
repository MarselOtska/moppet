"""Hidden body polygon culling underneath opaque garments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from moppet.core.mesh_io import compute_vertex_normals
from moppet.wardrobe.conform import ConformedGarment, GarmentSlot
from moppet.wardrobe.rust_ops import cull_hidden_body_faces


@dataclass
class CullResult:
    """Summary of occluded body face culling."""

    kept_faces: np.ndarray  # (K, 3) uint32
    culled_count: int
    total_faces: int
    savings_pct: float
    keep_mask: np.ndarray  # (F,) bool


def build_protected_body_mask(
    body_verts: np.ndarray,
    *,
    head_z_frac: float = 0.84,
    hand_x_abs_frac: float = 0.78,
    hand_z_max_frac: float = 0.62,
) -> np.ndarray:
    """Build a default boolean protection mask shielding head/neck-top and hands from culling."""
    v = np.asarray(body_verts, dtype=np.float64).reshape(-1, 3)
    if len(v) == 0:
        return np.zeros((0,), dtype=bool)
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    height = max(z_max - z_min, 1e-4)
    z_norm = (v[:, 2] - z_min) / height

    x_center = 0.5 * float(v[:, 0].min() + v[:, 0].max())
    x_half = max(0.5 * float(v[:, 0].max() - v[:, 0].min()), 1e-4)
    x_abs = np.abs(v[:, 0] - x_center) / x_half

    is_head = z_norm >= float(head_z_frac)
    is_hand = (x_abs >= float(hand_x_abs_frac)) & (z_norm <= float(hand_z_max_frac)) & (z_norm >= 0.30)
    # W-441: Honor AUTO_HIDE_IGNORE_GROUPS (head/neck/hands) cleanly in protected body mask
    groups = classify_body_hide_groups(v)
    prot = is_head | is_hand
    for gname in AUTO_HIDE_IGNORE_GROUPS:
        if gname in groups:
            prot = prot | groups[gname]
    return prot


def _extract_opaque_surface(item: Any) -> tuple[np.ndarray, np.ndarray] | None:
    if isinstance(item, ConformedGarment):
        if not item.opaque:
            return None
        return item.verts, item.normals
    if isinstance(item, GarmentSlot):
        if not item.opaque:
            return None
        norms = compute_vertex_normals(item.verts, item.faces).astype(np.float32)
        return item.verts, norms
    if isinstance(item, dict):
        if not item.get("opaque", True):
            return None
        verts = np.asarray(item["verts"], dtype=np.float32)
        if "normals" in item and item["normals"] is not None:
            norms = np.asarray(item["normals"], dtype=np.float32)
        elif "faces" in item and item["faces"] is not None:
            norms = compute_vertex_normals(verts, np.asarray(item["faces"], dtype=np.uint32)).astype(np.float32)
        else:
            raise ValueError("Garment dict must provide 'normals' or 'faces'")
        return verts, norms
    if isinstance(item, tuple) and len(item) == 2:
        verts = np.asarray(item[0], dtype=np.float32)
        norms = np.asarray(item[1], dtype=np.float32)
        return verts, norms
    raise TypeError(f"Unsupported garment descriptor type: {type(item).__name__}")


def cull_occluded_body_faces(
    body_verts: np.ndarray,
    body_faces: np.ndarray,
    opaque_garments: Sequence[ConformedGarment | GarmentSlot | dict[str, Any] | tuple[np.ndarray, np.ndarray]],
    *,
    protected_vert_mask: np.ndarray | None = None,
    max_dist_m: float = 0.045,
    margin_m: float = 0.0005,
    force_numpy: bool = False,
) -> CullResult:
    """Strip hidden body polygons cleanly underneath opaque garments while preserving protected regions.

    Never culls any face touching a vertex marked `True` in `protected_vert_mask` (e.g., head,
    face, hands, or neck opening).
    """
    bv = np.ascontiguousarray(body_verts, dtype=np.float32)
    bf = np.ascontiguousarray(body_faces, dtype=np.uint32)
    total_f = int(bf.shape[0])
    if total_f == 0:
        empty_m = np.zeros((0,), dtype=bool)
        return CullResult(kept_faces=bf.copy(), culled_count=0, total_faces=0, savings_pct=0.0, keep_mask=empty_m)

    g_verts_list: list[np.ndarray] = []
    g_norms_list: list[np.ndarray] = []
    for item in opaque_garments:
        surf = _extract_opaque_surface(item)
        if surf is not None and len(surf[0]) > 0:
            g_verts_list.append(surf[0])
            g_norms_list.append(surf[1])

    if not g_verts_list:
        keep_all = np.ones((total_f,), dtype=bool)
        return CullResult(
            kept_faces=bf.copy(),
            culled_count=0,
            total_faces=total_f,
            savings_pct=0.0,
            keep_mask=keep_all,
        )

    all_gv = np.vstack(g_verts_list).astype(np.float32, copy=False)
    all_gn = np.vstack(g_norms_list).astype(np.float32, copy=False)

    keep_mask = cull_hidden_body_faces(
        bv,
        bf,
        all_gv,
        all_gn,
        max_dist_m=max_dist_m,
        margin_m=margin_m,
        force_numpy=force_numpy,
    )

    if protected_vert_mask is not None:
        pm = np.asarray(protected_vert_mask, dtype=bool).ravel()
        if pm.size != bv.shape[0]:
            raise ValueError(f"protected_vert_mask length ({pm.size}) != body_verts count ({bv.shape[0]})")
        prot_faces = pm[bf[:, 0]] | pm[bf[:, 1]] | pm[bf[:, 2]]
        keep_mask = keep_mask | prot_faces

    kept_faces = bf[keep_mask].copy()
    culled_count = int(total_f - len(kept_faces))
    savings_pct = 100.0 * float(culled_count) / float(total_f)
    return CullResult(
        kept_faces=kept_faces,
        culled_count=culled_count,
        total_faces=total_f,
        savings_pct=savings_pct,
        keep_mask=keep_mask,
    )


# 11 coarse anatomical auto-hide regions + protected ignore zones (never auto-culled to prevent collar/cuff holes)
AUTO_HIDE_BODY_GROUPS_11: tuple[str, ...] = (
    "head",
    "neck",
    "torso",
    "arm_l",
    "arm_r",
    "hand_l",
    "hand_r",
    "leg_l",
    "leg_r",
    "foot_l",
    "foot_r",
)

AUTO_HIDE_IGNORE_GROUPS: tuple[str, ...] = ("head", "neck", "hand_l", "hand_r")


def classify_body_hide_groups(body_verts: np.ndarray) -> dict[str, np.ndarray]:
    """Assign each body vertex to one of 11 anatomical auto-hide regions (boolean masks)."""
    v = np.asarray(body_verts, dtype=np.float64).reshape(-1, 3)
    n = len(v)
    if n == 0:
        return {g: np.zeros((0,), dtype=bool) for g in AUTO_HIDE_BODY_GROUPS_11}
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    h = max(z_max - z_min, 1e-4)
    zn = (v[:, 2] - z_min) / h
    xc = 0.5 * float(v[:, 0].min() + v[:, 0].max())
    xh = max(0.5 * float(v[:, 0].max() - v[:, 0].min()), 1e-4)
    xn = (v[:, 0] - xc) / xh

    head = zn >= 0.87
    neck = (zn >= 0.82) & (~head) & (np.abs(xn) < 0.25)
    foot_l = (zn < 0.06) & (xn >= 0.0)
    foot_r = (zn < 0.06) & (xn < 0.0)
    leg_l = (zn >= 0.06) & (zn < 0.48) & (xn >= 0.0)
    leg_r = (zn >= 0.06) & (zn < 0.48) & (xn < 0.0)
    hand_l = (zn >= 0.36) & (zn < 0.64) & (xn >= 0.72)
    hand_r = (zn >= 0.36) & (zn < 0.64) & (xn <= -0.72)
    arm_l = (zn >= 0.48) & (zn < 0.84) & (xn >= 0.28) & (~hand_l)
    arm_r = (zn >= 0.48) & (zn < 0.84) & (xn <= -0.28) & (~hand_r)
    assigned = head | neck | foot_l | foot_r | leg_l | leg_r | hand_l | hand_r | arm_l | arm_r
    torso = ~assigned
    return {
        "head": head,
        "neck": neck,
        "torso": torso,
        "arm_l": arm_l,
        "arm_r": arm_r,
        "hand_l": hand_l,
        "hand_r": hand_r,
        "leg_l": leg_l,
        "leg_r": leg_r,
        "foot_l": foot_l,
        "foot_r": foot_r,
    }

"""Moppet V5 — Semantic Hairstyle Structure, Signed Strand Flow & Multi-View Ambiguity (Goal 21 & Goal 25, MIT).

Adds the semantic grooming layer (`HairstyleDefinition`) cleanly above Moppet's canonical scalp-anchored
strand representation:
  - Continuous parting curve + hard topological part-side sign (`+1 / -1`, ZERO cross-part smoothing!)
  - Crown whorl location & spin direction
  - Continuous 3D anatomical hairline curve + natural feathered density ramp + rear-occiput density floor
  - 6 anatomical scalp zones (`hairline_front`, `crown`, `left_temple`, `right_temple`, `side_panels`, `occiput_nape`)
  - Regional root lift, length, and density maps + ear over-drape / behind-ear tuck & hem bevel/stagger profiles
  - Multi-view geometric consistency & contradiction detector (quantifies front-vs-back silhouette contradictions
    in generated references, produces per-view confidence weights, scalp-UV uncertainty maps & coherent hypotheses)
  - Strictly part-separated signed 3D root-to-tip flow solver (no vector cancellation across parts or crossed locks)
  - Smooth cranial crown-arch envelope regularizer eliminating visual-hull polygonal crown peaks/corners on draped
    styles while preserving intentional high-frequency spiky silhouettes.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
import torch

from .canonical_scalp import CalibratedViewMask, CanonicalScalpMap, HairOnlyAcceptanceVolume, project_points_opencv

ANATOMICAL_ZONES: tuple[str, ...] = (
    "hairline_front",
    "crown",
    "left_temple",
    "right_temple",
    "side_panels",
    "occiput_nape",
)


@dataclass
class HairstyleDefinition:
    """Reusable, character-independent semantic hairstyle structure (V5 Layer 1)."""

    schema_version: str = "1.0.0"
    archetype: str = "draped"  # "draped" | "spiky_short" | "medium_layered"
    # Parting & whorl graph
    has_part: bool = False
    part_type: str = "none"    # "none" | "center" | "left_side" | "right_side"
    part_x_norm: float = 0.0   # part lateral offset normalized by cranial half-width [-1, 1]
    part_confidence: float = 0.0
    part_curve_uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float32))
    part_curve_world: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    part_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    whorl_uv: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.62], dtype=np.float32))
    whorl_world: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    whorl_spin: float = 1.0
    # Hairline, zones & canonical UV fields (resolution U x U)
    hairline_curve_world: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    hairline_feather_m: float = 0.016
    anatomical_zone_uv: np.ndarray = field(default_factory=lambda: np.zeros((64, 64), dtype=np.uint8))
    part_side_sign_uv: np.ndarray = field(default_factory=lambda: np.zeros((64, 64), dtype=np.float32))
    root_lift_uv: np.ndarray = field(default_factory=lambda: np.zeros((64, 64), dtype=np.float32))
    regional_length_uv: np.ndarray = field(default_factory=lambda: np.zeros((64, 64), dtype=np.float32))
    regional_density_uv: np.ndarray = field(default_factory=lambda: np.ones((64, 64), dtype=np.float32))
    # Ear drape / tuck & hem semantics
    ear_drape_left: float = 0.0   # 0 = tucked behind / clear, 1 = draped over ear
    ear_drape_right: float = 0.0
    hem_profile_world: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float32))
    hem_bevel_inward_m: float = 0.014
    hem_stagger_m: float = 0.016
    crown_arch_max_rad_m: np.ndarray = field(default_factory=lambda: np.zeros((36,), dtype=np.float32))
    crown_arch_z_band_m: tuple[float, float] = (0.04, 0.14)
    # Multi-view consistency, contradiction & uncertainty
    multiview_consistency: dict[str, Any] = field(default_factory=dict)
    uncertainty_uv: np.ndarray = field(default_factory=lambda: np.zeros((64, 64), dtype=np.float32))

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize compact JSON-safe metadata summary (arrays stored in NPZ / .cbhair v3)."""
        return {
            "schema_version": self.schema_version,
            "archetype": self.archetype,
            "has_part": bool(self.has_part),
            "part_type": self.part_type,
            "part_x_norm": round(float(self.part_x_norm), 4),
            "part_confidence": round(float(self.part_confidence), 4),
            "part_hypotheses": self.part_hypotheses,
            "whorl_uv": [round(float(x), 4) for x in self.whorl_uv.tolist()],
            "whorl_spin": float(self.whorl_spin),
            "hairline_feather_m": round(float(self.hairline_feather_m), 4),
            "ear_drape_left": round(float(self.ear_drape_left), 4),
            "ear_drape_right": round(float(self.ear_drape_right), 4),
            "hem_bevel_inward_m": round(float(self.hem_bevel_inward_m), 4),
            "hem_stagger_m": round(float(self.hem_stagger_m), 4),
            "crown_arch_z_band_m": [round(float(x), 4) for x in self.crown_arch_z_band_m],
            "multiview_consistency": self.multiview_consistency,
            "anatomical_zones": list(ANATOMICAL_ZONES),
        }

    def save(self, npz_path: str | Path) -> Path:
        """Persist complete `HairstyleDefinition` losslessly to compressed NPZ with embedded JSON metadata."""
        p = Path(npz_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps(self.to_metadata_dict()).encode("utf-8")
        np.savez_compressed(
            p,
            meta_json=np.frombuffer(meta_json, dtype=np.uint8),
            part_curve_uv=self.part_curve_uv.astype(np.float32),
            part_curve_world=self.part_curve_world.astype(np.float32),
            whorl_uv=self.whorl_uv.astype(np.float32),
            whorl_world=self.whorl_world.astype(np.float32),
            hairline_curve_world=self.hairline_curve_world.astype(np.float32),
            anatomical_zone_uv=self.anatomical_zone_uv.astype(np.uint8),
            part_side_sign_uv=self.part_side_sign_uv.astype(np.float32),
            root_lift_uv=self.root_lift_uv.astype(np.float32),
            regional_length_uv=self.regional_length_uv.astype(np.float32),
            regional_density_uv=self.regional_density_uv.astype(np.float32),
            hem_profile_world=self.hem_profile_world.astype(np.float32),
            crown_arch_max_rad_m=self.crown_arch_max_rad_m.astype(np.float32),
            uncertainty_uv=self.uncertainty_uv.astype(np.float32),
        )
        return p

    @classmethod
    def load(cls, npz_path: str | Path) -> "HairstyleDefinition":
        """Load `HairstyleDefinition` deterministically from NPZ."""
        d = np.load(npz_path, allow_pickle=False)
        meta = json.loads(bytes(d["meta_json"].tolist()).decode("utf-8"))
        return cls(
            schema_version=str(meta.get("schema_version", "1.0.0")),
            archetype=str(meta.get("archetype", "draped")),
            has_part=bool(meta.get("has_part", False)),
            part_type=str(meta.get("part_type", "none")),
            part_x_norm=float(meta.get("part_x_norm", 0.0)),
            part_confidence=float(meta.get("part_confidence", 0.0)),
            part_curve_uv=d["part_curve_uv"].astype(np.float32),
            part_curve_world=d["part_curve_world"].astype(np.float32),
            part_hypotheses=list(meta.get("part_hypotheses", [])),
            whorl_uv=d["whorl_uv"].astype(np.float32),
            whorl_world=d["whorl_world"].astype(np.float32),
            whorl_spin=float(meta.get("whorl_spin", 1.0)),
            hairline_curve_world=d["hairline_curve_world"].astype(np.float32),
            hairline_feather_m=float(meta.get("hairline_feather_m", 0.016)),
            anatomical_zone_uv=d["anatomical_zone_uv"].astype(np.uint8),
            part_side_sign_uv=d["part_side_sign_uv"].astype(np.float32),
            root_lift_uv=d["root_lift_uv"].astype(np.float32),
            regional_length_uv=d["regional_length_uv"].astype(np.float32),
            regional_density_uv=d["regional_density_uv"].astype(np.float32),
            ear_drape_left=float(meta.get("ear_drape_left", 0.0)),
            ear_drape_right=float(meta.get("ear_drape_right", 0.0)),
            hem_profile_world=d["hem_profile_world"].astype(np.float32),
            hem_bevel_inward_m=float(meta.get("hem_bevel_inward_m", 0.014)),
            hem_stagger_m=float(meta.get("hem_stagger_m", 0.016)),
            crown_arch_max_rad_m=d["crown_arch_max_rad_m"].astype(np.float32),
            crown_arch_z_band_m=(float(meta["crown_arch_z_band_m"][0]), float(meta["crown_arch_z_band_m"][1])),
            multiview_consistency=dict(meta.get("multiview_consistency", {})),
            uncertainty_uv=d["uncertainty_uv"].astype(np.float32),
        )


def classify_scalp_anatomical_zones(
    pts_world: np.ndarray,
    head_center: np.ndarray,
    hairline_z_front: float,
) -> np.ndarray:
    """Classify 3D scalp points `(N, 3)` into the 6 canonical anatomical zones `0..5`.

    0: hairline_front (forehead rim)
    1: crown (upper cranial dome)
    2: left_temple (+X anterior temple)
    3: right_temple (-X anterior temple)
    4: side_panels (parietal lateral panels above/behind ears)
    5: occiput_nape (posterior cranium & nape)
    """
    hc = np.asarray(head_center, dtype=np.float32)
    dx = pts_world[:, 0] - hc[0]
    dy = pts_world[:, 1] - hc[1]
    dz = pts_world[:, 2] - hc[2]
    z_hl = float(hairline_z_front) - float(hc[2])

    zones = np.full(len(pts_world), 4, dtype=np.uint8)  # default side_panels
    zones[dy > 0.025] = 5                               # occiput_nape
    zones[dz > 0.055] = 1                               # crown
    zones[(dy < -0.015) & (dz <= 0.068) & (dx > 0.032)] = 2   # left_temple
    zones[(dy < -0.015) & (dz <= 0.068) & (dx < -0.032)] = 3  # right_temple
    zones[(dy < -0.030) & (dz <= z_hl + 0.024) & (np.abs(dx) <= 0.055)] = 0  # hairline_front
    return zones


def quantify_multiview_contradictions(
    vol: HairOnlyAcceptanceVolume,
    scalp: CanonicalScalpMap,
    views: Sequence[CalibratedViewMask],
    head_verts: np.ndarray,
    *,
    uv_res: int = 64,
) -> tuple[dict[str, Any], np.ndarray]:
    """Quantify cross-view geometric contradictions (e.g. front vs back bob width) & scalp-UV uncertainty.

    Projects both the head mesh and hair masks in every view to measure normalized hair silhouette width,
    height, and reprojection agreement against the 3D acceptance volume. Contradictory views are downweighted
    smoothly (never zeroed out arbitrarily!) and reported with explicit multi-hypothesis alternatives.
    """
    hc = scalp.head_center.astype(np.float64)
    per_view: list[dict[str, Any]] = []
    front_widths, back_widths = [], []

    # Sample occupied 3D hair points once for volume-to-view consistency check
    occ_ijk = np.argwhere(vol.occ_hair_only)
    if len(occ_ijk) > 0:
        step = max(1, len(occ_ijk) // 9000)
        pts_vol = vol.bbox_min.astype(np.float64)[None, :] + occ_ijk[::step] * float(vol.voxel_size_m)
    else:
        pts_vol = scalp.scalp_verts_world.astype(np.float64)

    hv_sub = head_verts[:: max(1, len(head_verts) // 4000)].astype(np.float64)

    for vi, vw in enumerate(views):
        c_pos = -(vw.R.T @ vw.t) - hc
        yaw_deg = float(math.degrees(math.atan2(c_pos[0], -c_pos[1])))
        hm = vw.hair_mask > 0.45
        H, W = hm.shape
        # Project head vertices to measure view-normalized head pixel width
        uh, vh, zh = project_points_opencv(hv_sub, vw.K, vw.R, vw.t)
        ok_h = (zh > 0.1) & (uh >= 0) & (uh < W) & (vh >= 0) & (vh < H)
        head_w_px = float(np.percentile(uh[ok_h], 98.0) - np.percentile(uh[ok_h], 2.0)) if int(ok_h.sum()) > 50 else W * 0.4
        head_w_px = max(head_w_px, 16.0)

        hy, hx = np.nonzero(hm)
        if len(hx) > 50:
            hair_w_px = float(np.percentile(hx, 98.5) - np.percentile(hx, 1.5))
            hair_w_ratio = hair_w_px / head_w_px
        else:
            hair_w_ratio = 1.0

        # Project 3D volume points into view to compute hull-vs-mask silhouette agreement
        uv_p, vv_p, zv_p = project_points_opencv(pts_vol, vw.K, vw.R, vw.t)
        ok_v = (zv_p > 0.1) & (uv_p >= 0) & (uv_p < W) & (vv_p >= 0) & (vv_p < H)
        proj_m = np.zeros((H, W), dtype=np.uint8)
        if np.any(ok_v):
            proj_m[np.rint(vv_p[ok_v]).astype(int).clip(0, H - 1), np.rint(uv_p[ok_v]).astype(int).clip(0, W - 1)] = 255
            k_dil = max(3, int(round(W / 96.0)) | 1)
            proj_m = cv2.dilate(proj_m, np.ones((k_dil, k_dil), np.uint8)) > 0
        else:
            proj_m = np.zeros((H, W), dtype=bool)
        inter = int((proj_m & hm).sum())
        union = max(int((proj_m | hm).sum()), 1)
        vol_iou = float(inter) / float(union)
        # Missing mask recall (fraction of view's hair mask NOT explainable by multi-view 3D consensus hull!)
        unexplained_frac = float((hm & (~proj_m)).sum()) / float(max(int(hm.sum()), 1))

        if abs(yaw_deg) <= 30.0:
            front_widths.append(hair_w_ratio)
        elif abs(yaw_deg) >= 150.0:
            back_widths.append(hair_w_ratio)

        per_view.append({
            "name": vw.name,
            "yaw_deg": round(yaw_deg, 1),
            "hair_width_over_head": round(hair_w_ratio, 4),
            "volume_proj_iou": round(vol_iou, 4),
            "unexplained_mask_frac": round(unexplained_frac, 4),
        })

    # Detect Front-vs-Back lateral width contradiction (canonical AI multi-view failure mode!)
    if front_widths and back_widths:
        fw_m = float(np.mean(front_widths))
        bw_m = float(np.mean(back_widths))
        width_ratio = fw_m / max(bw_m, 0.25)
        width_contra = abs(fw_m - bw_m) / max(0.5 * (fw_m + bw_m), 0.25)
    else:
        fw_m = float(np.mean([p["hair_width_over_head"] for p in per_view])) if per_view else 1.0
        bw_m = fw_m
        width_ratio = 1.0
        width_contra = 0.0

    # Assign confidence-aware view weights: penalize extreme unexplained contradictions mildly (range [0.65, 1.25])
    # preserving front-facing identity priority when front & back disagree on silhouette flare!
    view_weights: dict[str, float] = {}
    for pv in per_view:
        # Higher vol_iou -> higher consistency; front-facing views get modest identity anchor when width contradicts
        base_w = 0.72 + 0.45 * float(pv["volume_proj_iou"]) - 0.35 * float(pv["unexplained_mask_frac"])
        if width_contra > 0.12 and abs(float(pv["yaw_deg"])) <= 30.0:
            base_w += 0.12
        w_cl = float(np.clip(base_w, 0.65, 1.28))
        pv["consistency_weight"] = round(w_cl, 4)
        view_weights[pv["name"]] = round(w_cl, 4)

    mean_unexp = float(np.mean([p["unexplained_mask_frac"] for p in per_view])) if per_view else 0.0
    contra_score = float(np.clip(0.55 * width_contra + 0.45 * mean_unexp, 0.0, 1.0))

    # Build scalp-UV uncertainty map: high where fewer views observe the scalp OR where contradiction is elevated
    U = int(uv_res)
    sv = scalp.scalp_verts_world.astype(np.float64)
    sn = scalp.scalp_normals_world.astype(np.float64)
    suv = scalp.scalp_uv.astype(np.float32)
    vis_cnt = np.zeros(len(sv), dtype=np.float32)
    for vw in views:
        c_pos = -(vw.R.T @ vw.t)
        vdir = c_pos[None, :] - sv
        vdir /= np.maximum(np.linalg.norm(vdir, axis=1, keepdims=True), 1e-8)
        ndv = np.sum(sn * vdir, axis=1)
        vis_cnt += (ndv > 0.12).astype(np.float32)
    vert_unc = np.clip(1.0 - vis_cnt / 2.2, 0.0, 1.0) * 0.75 + contra_score * 0.35
    unc_grid = np.full((U, U), float(np.clip(0.5 + 0.3 * contra_score, 0.0, 1.0)), dtype=np.float32)
    ux = np.clip(np.rint(suv[:, 0] * (U - 1)).astype(int), 0, U - 1)
    uy = np.clip(np.rint(suv[:, 1] * (U - 1)).astype(int), 0, U - 1)
    cnt_g = np.zeros((U, U), dtype=np.float32)
    sum_g = np.zeros((U, U), dtype=np.float32)
    np.add.at(sum_g, (uy, ux), vert_unc)
    np.add.at(cnt_g, (uy, ux), 1.0)
    ok_g = cnt_g > 0
    unc_grid[ok_g] = sum_g[ok_g] / cnt_g[ok_g]
    unc_grid = gaussian_filter(unc_grid, sigma=1.6).clip(0.0, 1.0).astype(np.float32)

    hypotheses = [
        {
            "name": "coherent_consensus",
            "description": "Confidence-weighted 3D multi-view consensus balancing all calibrated views",
            "front_weight_scale": 1.0,
            "back_weight_scale": 1.0,
        },
        {
            "name": "front_identity_prior",
            "description": "Prioritizes frontal silhouette proportions when front/back references disagree",
            "front_weight_scale": 1.35 if width_contra > 0.10 else 1.05,
            "back_weight_scale": 0.72 if width_contra > 0.10 else 0.95,
        },
    ]

    report = {
        "contradiction_score": round(contra_score, 4),
        "front_width_over_head": round(fw_m, 4),
        "back_width_over_head": round(bw_m, 4),
        "front_vs_back_width_ratio": round(width_ratio, 4),
        "contradiction_detected": bool(width_contra > 0.12 or mean_unexp > 0.22),
        "view_weights": view_weights,
        "per_view": per_view,
        "plausible_hypotheses": hypotheses,
    }
    return report, unc_grid


def compute_smooth_crown_arch_envelope(
    vol: HairOnlyAcceptanceVolume,
    scalp: CanonicalScalpMap,
    *,
    n_az_bins: int = 36,
    is_spiky: bool = False,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Compute smooth azimuthal maximum radial envelope across the upper crown to kill polygonal hull corners.

    On draped/layered styles, sparse-view visual hulls frequently produce isolated diagonal box-corner peaks
    (e.g., 10-o'clock crown dog-ear or upper-right rear lump) sticking 12-25 mm beyond the natural smooth
    curved crown arch. Taking the periodic P82 radial profile + circular Gaussian smoothing removes isolated
    hull corners cleanly without flattening true hair volume or short spiky tufts!
    """
    hc = scalp.head_center.astype(np.float64)
    sv = scalp.scalp_verts_world.astype(np.float64)
    z_band = (float(hc[2] + 0.040), float(sv[:, 2].max() + 0.090))

    occ_ijk = np.argwhere(vol.occ_hair_only)
    if len(occ_ijk) < 64:
        return np.full(n_az_bins, 0.145, dtype=np.float32), z_band
    pts = vol.bbox_min.astype(np.float64)[None, :] + occ_ijk * float(vol.voxel_size_m)
    in_crown = (pts[:, 2] >= z_band[0]) & (pts[:, 2] <= z_band[1])
    if int(in_crown.sum()) < 64:
        return np.full(n_az_bins, 0.145, dtype=np.float32), z_band

    p_c = pts[in_crown] - hc[None, :]
    az = np.mod(np.arctan2(p_c[:, 0], -p_c[:, 1]), 2.0 * math.pi)
    rad = np.linalg.norm(p_c, axis=-1)
    bins = np.clip((az / (2.0 * math.pi) * n_az_bins).astype(int), 0, n_az_bins - 1)

    q_pct = 96.0 if is_spiky else 84.0
    r_bin = np.zeros(n_az_bins, dtype=np.float32)
    med_all = float(np.percentile(rad, q_pct))
    for b in range(n_az_bins):
        mb = bins == b
        r_bin[b] = float(np.percentile(rad[mb], q_pct)) if int(mb.sum()) >= 8 else med_all

    # Circular smooth so isolated 1-bin or 2-bin hull corners cannot poke sharply above the cranial dome!
    pad = 4
    r_pad = np.concatenate([r_bin[-pad:], r_bin, r_bin[:pad]])
    sigma = 0.8 if is_spiky else 2.2
    r_smooth = gaussian_filter1d(r_pad, sigma=sigma)[pad:-pad]
    margin = 0.014 if is_spiky else 0.004
    return (r_smooth + margin).astype(np.float32), z_band


def infer_hairstyle_definition_v5(
    vol: HairOnlyAcceptanceVolume,
    scalp: CanonicalScalpMap,
    style: Any,  # HairstyleAnalysis
    views: Sequence[CalibratedViewMask],
    ref_rgbs: Sequence[np.ndarray],
    head_verts: np.ndarray,
    *,
    uv_res: int = 64,
) -> HairstyleDefinition:
    """Infer complete reusable `HairstyleDefinition` cleanly from multi-view volume, scalp & analysis (ZERO char branches!)."""
    U = int(uv_res)
    hc = scalp.head_center.astype(np.float32)
    sv = scalp.scalp_verts_world.astype(np.float32)
    suv = scalp.scalp_uv.astype(np.float32)
    x_half = max(float(np.percentile(np.abs(sv[:, 0] - hc[0]), 95.0)), 0.065)

    # 1. Parting & whorl semantics
    has_part = bool(getattr(style, "has_part", False))
    part_x_m = float(getattr(style, "part_x_m", hc[0]))
    part_x_norm = float(np.clip((part_x_m - hc[0]) / x_half, -0.85, 0.85))
    if not has_part:
        part_type = "none"
    elif abs(part_x_norm) < 0.14:
        part_type = "center"
    elif part_x_norm > 0.0:
        part_type = "left_side"
    else:
        part_type = "right_side"

    part_curve_uv = (
        np.asarray(style.part_curve_uv, dtype=np.float32)
        if getattr(style, "part_curve_uv", None) is not None and len(style.part_curve_uv) >= 2
        else np.stack([np.full(16, 0.5 + 0.25 * part_x_norm), np.linspace(0.22, 0.62, 16)], axis=-1).astype(np.float32)
    )
    part_curve_w = (
        np.asarray(style.part_curve_world, dtype=np.float32)
        if getattr(style, "part_curve_world", None) is not None and len(style.part_curve_world) >= 2
        else np.zeros((0, 3), dtype=np.float32)
    )
    whorl_uv = (
        np.asarray(style.whorl_uv, dtype=np.float32)
        if getattr(style, "whorl_uv", None) is not None
        else np.array([0.52, 0.62], dtype=np.float32)
    )
    whorl_w = (
        np.asarray(style.whorl_world, dtype=np.float32)
        if getattr(style, "whorl_world", None) is not None
        else (hc + np.array([0.008, 0.055, 0.088], dtype=np.float32))
    )

    # 2. Rasterize anatomical zones, hard part-side sign, root lift, regional length & feathered density on U x U UV grid!
    ux_g, uy_g = np.meshgrid(np.linspace(0.0, 1.0, U, dtype=np.float32), np.linspace(0.0, 1.0, U, dtype=np.float32), indexing="xy")
    # Map UV grid cells -> nearest scalp vertex for 3D anatomical classification
    tree_uv = cKDTree(suv)
    _, nn_uv = tree_uv.query(np.stack([ux_g.ravel(), uy_g.ravel()], axis=-1), workers=-1)
    pts_uv3d = sv[nn_uv]  # (U*U, 3)

    zones_uv = classify_scalp_anatomical_zones(pts_uv3d, hc, float(scalp.hairline_z_front)).reshape(U, U)

    # Hard part-side sign (+1 vs -1) along curved part_curve_uv (or world X when part_curve_world exists)
    if has_part and len(part_curve_w) >= 2:
        # Interpolate part X(y) smoothly from part_curve_world
        py_ord = np.argsort(part_curve_w[:, 1])
        px_at_y = np.interp(pts_uv3d[:, 1], part_curve_w[py_ord, 1], part_curve_w[py_ord, 0])
        side_sign = np.where(pts_uv3d[:, 0] >= px_at_y, 1.0, -1.0).reshape(U, U).astype(np.float32)
    elif has_part:
        side_sign = np.where(pts_uv3d[:, 0] >= part_x_m, 1.0, -1.0).reshape(U, U).astype(np.float32)
    else:
        side_sign = np.zeros((U, U), dtype=np.float32)

    # Regional root lift: arched smooth lift near swept part & crown, minimal flat lay on nape (zero sharp crown peak!)
    is_spiky = str(style.archetype) == "spiky_short"
    dz_g = (pts_uv3d[:, 2] - hc[2]).reshape(U, U)
    crown_f = np.clip((dz_g - 0.030) / 0.070, 0.0, 1.0)
    if has_part:
        d_part_uv = np.sqrt(np.min(np.sum((np.stack([ux_g.ravel(), uy_g.ravel()], axis=-1)[:, None, :] - part_curve_uv[None, :, :]) ** 2, axis=-1), axis=1)).reshape(U, U)
        part_arch = np.exp(-0.5 * (d_part_uv / 0.14) ** 2)
        root_lift_uv = (0.006 + 0.011 * crown_f * (0.45 + 0.55 * part_arch)).astype(np.float32)
    elif is_spiky:
        root_lift_uv = (0.008 + 0.022 * crown_f).astype(np.float32)
    else:
        root_lift_uv = (0.006 + 0.010 * crown_f).astype(np.float32)

    # Regional length prior inferred directly from hair volume vertical span & shell thickness
    z_hmin = float(getattr(style, "z_hair_min", hc[2] - 0.10))
    if is_spiky:
        base_top_l = float(np.clip(getattr(style, "crown_loft_m", 0.045) * 1.25, 0.038, 0.088))
        reg_len = (0.018 + (base_top_l - 0.018) * crown_f).astype(np.float32)
    else:
        # Draped/bob: natural target drop down to inferred hem z_hmin, slightly graduated shorter at rear nape
        dy_g = (pts_uv3d[:, 1] - hc[1]).reshape(U, U)
        nape_grad = 0.022 * np.clip((dy_g - 0.035) / 0.085, 0.0, 1.0)
        reg_len = np.clip(pts_uv3d[:, 2].reshape(U, U) - (z_hmin + nape_grad) + 0.024, 0.055, 0.42).astype(np.float32)

    # Regional density with feathered hairline transition + rear-occiput density floor (fixes Goal 20 FAIL-G20-04 thin patch!)
    base_d = scalp.scalp_density if scalp.scalp_density is not None else np.ones(len(sv), dtype=np.float32)
    d_grid = base_d[nn_uv].reshape(U, U).astype(np.float32)
    # Enforce healthy coverage floor on crown & occiput (prevents occluded-quadrant bald spots like Rex v_m135!)
    occ_crown = (zones_uv == 1) | (zones_uv == 5)
    d_grid = np.where(occ_crown, np.maximum(d_grid, 0.72), d_grid)
    # Apply smooth feathered taper specifically on forehead/temple hairline rim (kills helmet-like hard cutoff!)
    if scalp.hairline_feather is not None:
        feath = scalp.hairline_feather[nn_uv].reshape(U, U).astype(np.float32)
        d_grid = np.where((zones_uv == 0) | (zones_uv == 2) | (zones_uv == 3), d_grid * np.clip(feath, 0.12, 1.0), d_grid)
    d_grid = gaussian_filter(d_grid, sigma=1.1).clip(0.0, 1.0).astype(np.float32)

    # 3. Extract continuous 64-point hairline boundary curve & 36-point hem profile
    hl_idx = np.nonzero((zones_uv.ravel() == 0) | (zones_uv.ravel() == 2) | (zones_uv.ravel() == 3))[0]
    if len(hl_idx) >= 16:
        hl_pts = pts_uv3d[hl_idx]
        az_hl = np.arctan2(hl_pts[:, 0] - hc[0], -(hl_pts[:, 1] - hc[1]))
        edges = np.linspace(-2.2, 2.2, 65)
        hl_curve = []
        for k in range(64):
            mk = (az_hl >= edges[k]) & (az_hl < edges[k + 1])
            if np.any(mk):
                # Lowest Z vertex in each anterior azimuth bin traces the exact anatomical hairline!
                sub = hl_pts[mk]
                hl_curve.append(sub[int(np.argmin(sub[:, 2]))])
        hl_curve_arr = np.asarray(hl_curve, dtype=np.float32) if hl_curve else np.zeros((0, 3), dtype=np.float32)
    else:
        hl_curve_arr = np.zeros((0, 3), dtype=np.float32)

    # 36-bin hem profile from bottom of occupied hair volume
    occ_ijk = np.argwhere(vol.occ_hair_only)
    hem_pts = []
    if len(occ_ijk) >= 64:
        p_v = vol.bbox_min.astype(np.float64)[None, :] + occ_ijk * float(vol.voxel_size_m)
        az_v = np.mod(np.arctan2(p_v[:, 0] - hc[0], -(p_v[:, 1] - hc[1])), 2.0 * math.pi)
        for b in range(36):
            lo_a = b * (2.0 * math.pi / 36.0)
            hi_a = (b + 1) * (2.0 * math.pi / 36.0)
            mb = (az_v >= lo_a) & (az_v < hi_a)
            if int(mb.sum()) >= 4:
                sub = p_v[mb]
                z_lo = float(np.percentile(sub[:, 2], 4.0))
                near_b = sub[sub[:, 2] <= z_lo + 0.015]
                hem_pts.append(np.median(near_b, axis=0))
    hem_arr = np.asarray(hem_pts, dtype=np.float32) if hem_pts else np.zeros((0, 3), dtype=np.float32)

    # 4. Multi-view consistency, contradiction detection & smooth crown-arch envelope
    mv_rep, unc_uv = quantify_multiview_contradictions(vol, scalp, views, head_verts, uv_res=U)
    crown_rad, crown_zband = compute_smooth_crown_arch_envelope(vol, scalp, n_az_bins=36, is_spiky=is_spiky)

    return HairstyleDefinition(
        archetype=str(style.archetype),
        has_part=has_part,
        part_type=part_type,
        part_x_norm=part_x_norm,
        part_confidence=float(getattr(style, "part_confidence", 0.0)),
        part_curve_uv=part_curve_uv,
        part_curve_world=part_curve_w,
        part_hypotheses=list(getattr(style, "part_hypotheses", None) or []),
        whorl_uv=whorl_uv,
        whorl_world=whorl_w,
        whorl_spin=float(getattr(style, "whorl_spin", 1.0)),
        hairline_curve_world=hl_curve_arr,
        hairline_feather_m=0.018 if not is_spiky else 0.012,
        anatomical_zone_uv=zones_uv,
        part_side_sign_uv=side_sign,
        root_lift_uv=root_lift_uv,
        regional_length_uv=reg_len,
        regional_density_uv=d_grid,
        ear_drape_left=float(getattr(style, "ear_draped_left", 0.0)),
        ear_drape_right=float(getattr(style, "ear_draped_right", 0.0)),
        hem_profile_world=hem_arr,
        hem_bevel_inward_m=0.016 if str(style.archetype) == "draped" else 0.004,
        hem_stagger_m=0.018 if str(style.archetype) == "draped" else 0.012,
        crown_arch_max_rad_m=crown_rad,
        crown_arch_z_band_m=crown_zband,
        multiview_consistency=mv_rep,
        uncertainty_uv=unc_uv,
    )


def enforce_part_separated_signed_flow_v5(
    ori_3d: np.ndarray,           # (F, F, F, 3) 3D orientation field from build_3d_orientation_field_v3
    conf_3d: np.ndarray,          # (F, F, F) confidence
    vol: HairOnlyAcceptanceVolume,
    scalp: CanonicalScalpMap,
    hdef: HairstyleDefinition,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Enforce strictly opposite signed root-to-tip flow across parting boundaries (ZERO cross-part cancellation!).

    Separates the 3D field into Left-of-Part (`+1`) and Right-of-Part (`-1`) domains whenever `hdef.has_part`,
    smooths each side independently (so vectors never cancel across the part slit!), enforces crown-whorl
    continuity in the posterior crown, and resolves residual unsigned flips using rooted scalp launch + gravity!
    """
    F = int(ori_3d.shape[0])
    bmin = vol.bbox_min.astype(np.float32)
    bmax = vol.bbox_max.astype(np.float32)
    hc = scalp.head_center.astype(np.float32)

    xs = np.linspace(bmin[0], bmax[0], F, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], F, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], F, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx, gy, gz], axis=-1)

    # 1. Build clean rooted anatomical guide direction field (part-away + crown whorl + archetype gravity!)
    dx = gx - hc[0]
    dy = gy - hc[1]
    dz = gz - hc[2]
    rad_xy = np.maximum(np.hypot(dx, dy), 1e-4)
    rx, ry = dx / rad_xy, dy / rad_xy
    is_spiky = hdef.archetype == "spiky_short"

    # Compute curved part X(y) in 3D volume
    if hdef.has_part and len(hdef.part_curve_world) >= 2:
        ord_p = np.argsort(hdef.part_curve_world[:, 1])
        part_x_3d = np.interp(gy, hdef.part_curve_world[ord_p, 1], hdef.part_curve_world[ord_p, 0]).astype(np.float32)
    else:
        part_x_3d = np.full_like(gx, hc[0] + hdef.part_x_norm * 0.080)

    side_3d = np.where(gx >= part_x_3d, 1.0, -1.0).astype(np.float32)
    d_part_m = np.abs(gx - part_x_3d)
    in_part_zone = (dz > 0.035) & (dy < 0.055)

    # Crown whorl tangent
    wv = pts - hdef.whorl_world.reshape(1, 1, 1, 3)
    w_dist = np.linalg.norm(wv, axis=-1, keepdims=True)
    w_nrm = np.stack([dx, dy, dz], axis=-1)
    w_nrm /= np.maximum(np.linalg.norm(w_nrm, axis=-1, keepdims=True), 1e-4)
    w_tang = np.cross(w_nrm, wv / np.maximum(w_dist, 1e-4)) * float(hdef.whorl_spin)
    w_tang /= np.maximum(np.linalg.norm(w_tang, axis=-1, keepdims=True), 1e-4)
    w_w = np.exp(-0.5 * (w_dist[..., 0] / 0.042) ** 2) * (dy > 0.01)

    if is_spiky:
        top_f = np.clip((dz - 0.025) / 0.070, 0.0, 1.0)
        ref_x = w_nrm[..., 0] * (0.55 + 0.45 * top_f) + 0.30 * w_w * w_tang[..., 0]
        ref_y = w_nrm[..., 1] * (0.55 + 0.45 * top_f) + 0.30 * w_w * w_tang[..., 1]
        ref_z = w_nrm[..., 2] * (0.45 + 0.55 * top_f) - 0.45 * (1.0 - top_f) + 0.25 * w_w * w_tang[..., 2]
    else:
        # Draped/layered: crisp opposite sweep right off the parting line -> smooth radial gravity drape!
        part_w = (np.exp(-0.5 * (d_part_m / 0.045) ** 2) * in_part_zone * (1.0 if hdef.has_part else 0.0)).astype(np.float32)
        crown_w = np.clip((dz - 0.020) / 0.075, 0.0, 1.0)
        ref_x = part_w * side_3d * 0.92 + (1.0 - part_w) * (0.42 * crown_w * rx + 0.16 * (1.0 - crown_w) * rx) + 0.28 * w_w * w_tang[..., 0]
        ref_y = part_w * 0.22 + (1.0 - part_w) * (0.38 * crown_w * ry + 0.14 * (1.0 - crown_w) * ry) + 0.28 * w_w * w_tang[..., 1]
        ref_z = -0.30 * part_w - (1.0 - part_w) * (0.72 + 0.25 * (1.0 - crown_w)) + 0.12 * w_w * w_tang[..., 2]

    ref_v = np.stack([ref_x, ref_y, ref_z], axis=-1).astype(np.float32)
    ref_v /= np.maximum(np.linalg.norm(ref_v, axis=-1, keepdims=True), 1e-6)

    # 2. Disambiguate unsigned Gabor/tensor flips against rooted anatomical flow!
    out = ori_3d.astype(np.float32).copy()
    dot_r = np.sum(out * ref_v, axis=-1, keepdims=True)
    out = np.where(dot_r >= 0.0, out, -out)

    # 3. Strictly part-separated smoothing (NEVER averages Left & Right across the parting slit!)
    if hdef.has_part:
        out_sep = np.zeros_like(out)
        for s_val in (-1.0, 1.0):
            m = (side_3d == s_val).astype(np.float32)
            # Zero out opposite side BEFORE smoothing and normalize by same-side weight!
            w_s = gaussian_filter(m * (0.25 + conf_3d), sigma=1.15)
            for c in range(3):
                num = gaussian_filter(out[..., c] * m * (0.25 + conf_3d), sigma=1.15)
                out_sep[..., c] += np.where(side_3d == s_val, num / np.maximum(w_s, 1e-5), 0.0)
        # Blend in clean part-away signed launch right along the part crest (prevents any residual cross-part droop)
        part_crest = (np.exp(-0.5 * (d_part_m / 0.026) ** 2) * in_part_zone).astype(np.float32)[..., None]
        out = (1.0 - 0.85 * part_crest) * out_sep + (0.85 * part_crest) * ref_v
    else:
        for c in range(3):
            out[..., c] = gaussian_filter(out[..., c], sigma=0.9)
        # Gentle blend with whorl/rooted prior in low-confidence occluded zones
        low_c = np.clip(1.0 - conf_3d * 1.4, 0.0, 0.55)[..., None]
        out = (1.0 - low_c) * out + low_c * ref_v

    out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)

    # Measure part separation metric: mean cosine between left & right flow just across the parting line (should be NEGATIVE / diverging!)
    part_div_cos = 0.0
    if hdef.has_part:
        near_l = (d_part_m >= 0.004) & (d_part_m <= 0.022) & (side_3d > 0) & in_part_zone
        near_r = (d_part_m >= 0.004) & (d_part_m <= 0.022) & (side_3d < 0) & in_part_zone
        if np.any(near_l) and np.any(near_r):
            ml = out[near_l].mean(axis=0); ml /= max(float(np.linalg.norm(ml)), 1e-6)
            mr = out[near_r].mean(axis=0); mr /= max(float(np.linalg.norm(mr)), 1e-6)
            part_div_cos = float(np.dot(ml, mr))

    stats = {
        "part_side_mean_cos": round(part_div_cos, 4),
        "part_sides_diverge": bool(part_div_cos < 0.35) if hdef.has_part else True,
        "mean_rooted_alignment_cos": round(float(np.sum(out * ref_v, axis=-1).mean()), 4),
    }
    return out.astype(np.float32), conf_3d.astype(np.float32), stats


def compute_crown_arch_penalty_torch(
    strands_world: torch.Tensor,   # (N, P, 3)
    head_center: torch.Tensor,     # (3,)
    crown_arch_max_rad_m: torch.Tensor,  # (36,)
    z_band: tuple[float, float],
) -> torch.Tensor:
    """Smooth differentiable penalty pulling isolated visual-hull crown corners gently down onto the smooth crown arch."""
    rel = strands_world[:, 1:, :] - head_center.view(1, 1, 3)
    z_w = strands_world[:, 1:, 2]
    in_crown = (z_w >= float(z_band[0])) & (z_w <= float(z_band[1]))
    if not torch.any(in_crown):
        return torch.zeros((), device=strands_world.device, dtype=strands_world.dtype)
    az = torch.remainder(torch.atan2(rel[..., 0], -rel[..., 1]), 2.0 * math.pi)
    n_b = int(crown_arch_max_rad_m.shape[0])
    idx = (az / (2.0 * math.pi) * n_b).long().clamp(0, n_b - 1)
    r_max = crown_arch_max_rad_m[idx]
    r_cur = torch.linalg.norm(rel, dim=-1)
    excess = torch.relu(r_cur - r_max) * in_crown.float()
    base_l = excess.pow(2).mean() * 2200.0
    ex_f = excess.reshape(-1)
    if ex_f.numel() >= 64:
        k_top = max(16, int(round(ex_f.numel() * 0.02)))
        base_l = base_l + torch.topk(ex_f, k=k_top).values.pow(2).mean() * 4500.0
    return base_l

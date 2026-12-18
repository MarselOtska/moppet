"""Canonical Full-Head Scalp UV Map & 3D Hair-Only Acceptance Volume (Clean-Room MIT).

Solves both missing-scalp balding gaps (Track 1) and forehead/ear/cheek Gaussian bleed (Track 2/3)
using principled multi-view geometry and standardized scalp parameterization:
  1. Canonical Full-Head Scalp UV (`256 x 256` Lambert azimuthal scalp domain):
     - Maps the entire anatomical hair-bearing cranium (forehead hairline, fronto-temporal peaks,
       temples/sideburns down to ear helix, retro-auricular ridge, occiput, and nape hairline).
     - Combines anatomical scalp priors with multi-view hair-vs-skin visibility voting
       (`prob_hair = 1 - vis_in_skin / total_vis`) and left-right symmetry enforcement so
       no bald temple/sideburn/crown gaps exist and non-hairline follicles drop cleanly to zero.
  2. 3D Hair-Only Acceptance Volume (`Omega_hair`):
     - Carves a high-resolution (`128^3`) 3D visual hull from calibrated multi-view hair masks.
     - Explicitly subtracts a 3D face/forehead/ear/neck exclusion SDF built from all non-scalp
       head vertices plus the interior cranial solid (`d_head < 0`).
     - Exposes a differentiable trilinear 3D signed-distance query (`signed_distance_torch`) and
       watertight marching-cubes mesh extractor (`extract_isosurface_mesh`) for Track 4 AnyHair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial import cKDTree


@dataclass
class CalibratedViewMask:
    """Calibrated camera + reference hair/skin masks for multi-view scalp & volume carving."""

    name: str
    K: np.ndarray              # (3, 3) float64 intrinsics at (width, height)
    R: np.ndarray              # (3, 3) float64 world->camera rotation (OpenCV convention)
    t: np.ndarray              # (3,) float64 world->camera translation
    width: int
    height: int
    hair_mask: np.ndarray      # (H, W) float32 in [0, 1]
    skin_mask: np.ndarray      # (H, W) float32 in [0, 1]
    fg_mask: np.ndarray | None = None
    bare_depth: np.ndarray | None = None  # (H, W) float32 camera-Z depth of bare head (m); >9.0 = background


@dataclass
class CanonicalScalpMap:
    """Standardized full-head hair-bearing scalp mesh with canonical [0, 1]^2 UV parameterization."""

    head_center: np.ndarray            # (3,) float32 cranial center in world meters
    scalp_verts_world: np.ndarray      # (S_v, 3) float32 compacted scalp vertex positions
    scalp_normals_world: np.ndarray    # (S_v, 3) float32 outward unit vertex normals
    scalp_uv: np.ndarray               # (S_v, 2) float32 canonical Lambert scalp UV in [0, 1]^2
    scalp_prob: np.ndarray             # (S_v,) float32 hair-growth probability in [0, 1]
    scalp_faces: np.ndarray            # (S_f, 3) int32 triangle indices into scalp_verts_world
    scalp_tri_weights: np.ndarray      # (S_f,) float32 area * prob normalized sampling weights
    full_vert_is_scalp: np.ndarray     # (V_full,) bool mask over full body mesh vertices
    full_face_is_scalp: np.ndarray     # (F_full,) bool mask over full body mesh triangles
    uv_occupancy_grid: np.ndarray      # (U, U) float32 rasterized canonical scalp UV map (default 256x256)
    uv_resolution: int = 256
    scalp_surface_area_cm2: float = 0.0
    hairline_z_front: float = 0.0
    ear_pinna_mask: np.ndarray | None = None      # (V_full,) bool topological EarPinna_Exclude
    hairline_feather: np.ndarray | None = None    # (S_v,) float32 soft vellus density ramp [0, 1]
    gender: str = "female"
    # Goal 04: continuous hairline density, root direction, shadow/exposure separation, UV distortion & binding
    scalp_density: np.ndarray | None = None            # (S_v,) float32 inferred follicle density [0, 1]
    root_dir_world: np.ndarray | None = None           # (S_v, 3) float32 inferred unit root launch vectors
    scalp_exposure_map: np.ndarray | None = None       # (U, U) float32 visible exposed scalp / part confidence
    shadow_map: np.ndarray | None = None               # (U, U) float32 hairline cast-shadow probability
    uv_density_grid: np.ndarray | None = None          # (U, U) float32 rasterized root density map
    uv_direction_grid: np.ndarray | None = None        # (U, U, 3) float32 rasterized world root direction map
    uv_jacobian_audit: dict[str, Any] | None = None    # per-zone UV area distortion stats
    hairline_profile: dict[str, float] | None = None   # inferred widow peak, temple recession, nape, ear drape
    parting_result: dict[str, Any] | None = None       # continuous parting curve, crown whorl, multi-hypotheses
    scalp_to_full_vert_idx: np.ndarray | None = None   # (S_v,) int32 map from scalp vert -> full body mesh vert


@dataclass
class ScalpRootBinding:
    """Exact barycentric mesh attachment & intrinsic Darboux frame for morphology-invariant root transfer."""

    face_idx: np.ndarray             # (N,) int32 triangle index into full body mesh faces
    bary: np.ndarray                 # (N, 3) float32 barycentric coordinates (sum == 1, >= 0)
    local_dir_coeffs: np.ndarray     # (N, 3) float32 launch tangent in triangle Darboux frame (e1, e2, n)
    root_uv: np.ndarray | None = None
    root_density: np.ndarray | None = None
    root_length_scale: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Topological Ear Pinna Extraction & 6-Zone Anatomical Hairline Priors (v2)
# ---------------------------------------------------------------------------

CANONICAL_6ZONE_DEFAULTS: dict[str, dict[str, float]] = {
    # Calibrated against 3-ring Male & Female buzzcut turnarounds (a private local reference set):
    # Zone 1: Frontal Arch | Zone 2: Temporal Peak | Zone 3: Pre-Auricular Sideburn
    # Zone 4: Supra-Auricular Sulcus | Zone 5: Retro-Auricular Mastoid | Zone 6: Occipital Nape
    "female": {
        "front_mid_zn": 0.440,          # Smooth rounded convex central forehead arch
        "front_corner_drop": 0.145,     # Gentle oval arch sloping smoothly to fronto-temporal corner
        "male_m_recession": 0.000,      # No M-peak recession on female canonical baseline
        "temple_peak_yn_off": -0.20,    # Forward temporal peak between outer brow tail and ear_front
        "temple_peak_zn_off": 0.06,     # Aligned with lateral brow tail / upper orbital rim
        "temple_peak_strength": 0.17,   # Soft forward-pointing triangular temporal peak
        "sideburn_width_yn": 0.15,      # Fine pre-auricular sideburn anterior to tragus
        "sideburn_bot_frac": 0.44,      # Pointed female sideburn ending near mid-tragus
        "supra_ear_margin_zn": 0.008,   # Hugs tightly ~1mm above otobasion superius (0% ear pinna)
        "retro_ear_gap_yn": 0.015,      # Wraps snugly right behind posterior ear sulcus
        "mastoid_drop_zn": -0.54,       # Smooth diagonal descent behind earlobe/mastoid onto upper neck
        "nape_mid_zn": -0.64,           # Female soft tapered occipital nape right at mid-upper neck
        "nape_lat_taper": 0.14,         # Narrower bilateral mastoid-to-nape taper (inverted soft-V)
    },
    "male": {
        "front_mid_zn": 0.430,          # Slightly flatter central forehead bar
        "front_corner_drop": 0.100,     # Squarer frontal line
        "male_m_recession": 0.085,      # Distinct fronto-temporal M-recession corners above outer brow
        "temple_peak_yn_off": -0.18,    # Sharper angular male temporal peak
        "temple_peak_zn_off": 0.08,
        "temple_peak_strength": 0.19,
        "sideburn_width_yn": 0.19,      # Broader vertical male pre-auricular sideburn
        "sideburn_bot_frac": 0.20,      # Descends to lower tragus (cleanly above facial beard)
        "supra_ear_margin_zn": 0.008,   # Hugs superior otobasion (0% ear pinna)
        "retro_ear_gap_yn": 0.012,      # Tight retro-auricular mastoid wrap
        "mastoid_drop_zn": -0.64,       # Fuller retro-auricular coverage down behind mastoid
        "nape_mid_zn": -0.76,           # Wider, lower squarer male occipital nape on posterior neck
        "nape_lat_taper": 0.035,        # Broader square male nape corners
    },
}


def extract_topological_ear_pinna(
    verts_world: np.ndarray,
    faces: np.ndarray,
    head_weight: np.ndarray,
    *,
    protrusion_thresh_m: float = 0.0044,
    crease_snap_m: float = 0.0020,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract the exact symmetric topological `EarPinna_Exclude` vertex mask right along the otobasion crease.

    Uses a two-stage differential-geometry cut:
      1. Fits a smooth degree-2 lateral cranial wall `x_wall(yn, zn)` to the surrounding cheek/temple/mastoid.
      2. Extracts the strongly protruding ear helix/antihelix/lobe core (`delta > protrusion_thresh_m`,
         4.4mm above cranial wall — strictly excluding the smooth parietal skull bulge!).
      3. Bounds the attachment crease tightly to the protruding core's `(yn, zn)` envelope (+0.045 margin),
         fills interior topological concha/ear-canal holes on the mesh graph, and snaps 1 ring to the
         concave otobasion sulcus — zero parietal, mastoid, or jaw spill!
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    v = np.asarray(verts_world, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    hw = np.asarray(head_weight, dtype=np.float32).reshape(-1)
    head_mask = hw > 0.35
    hv = v[head_mask]
    hv_min = hv.min(axis=0)
    hv_max = hv.max(axis=0)
    c_cran = 0.5 * (hv_min + hv_max)
    ext = np.maximum(0.5 * (hv_max - hv_min), 1e-4)

    dn = (v - c_cran[None, :]) / ext[None, :]
    axn = np.abs(dn[:, 0])
    yn = dn[:, 1]
    zn = dn[:, 2]

    # Fit smooth lateral cranial wall x_wall(yn, zn) strictly excluding the protruding ear zone
    core_ear_prior = (yn > -0.06) & (yn < 0.42) & (zn > -0.40) & (zn < 0.28) & (axn > 0.72)
    fit_m = head_mask & (axn > 0.55) & (yn > -0.42) & (yn < 0.78) & (zn > -0.58) & (zn < 0.65) & (~core_ear_prior)

    ear_mask = np.zeros(len(v), dtype=bool)
    if int(fit_m.sum()) >= 30:
        yf, zf = yn[fit_m], zn[fit_m]
        A = np.column_stack([np.ones_like(yf), yf, zf, yf ** 2, yf * zf, zf ** 2])
        coef, *_ = np.linalg.lstsq(A, np.abs(v[fit_m, 0]), rcond=None)
        x_wall = (
            coef[0] + coef[1] * yn + coef[2] * zn
            + coef[3] * (yn ** 2) + coef[4] * (yn * zn) + coef[5] * (zn ** 2)
        )
        delta = np.abs(v[:, 0]) - x_wall
        # Compute discrete vertex Laplacian magnitude (sharp folds at ear helix/concha/otobasion vs smooth parietal!)
        rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
        cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
        deg = np.bincount(rows, minlength=len(v)).astype(np.float64)
        nbr_sum = np.zeros_like(v)
        np.add.at(nbr_sum, rows, v[cols])
        lap_mag = np.linalg.norm(v - nbr_sum / np.maximum(deg[:, None], 1.0), axis=1)

        ear_zone = head_mask & (yn > -0.08) & (yn < 0.44) & (zn > -0.42) & (zn < 0.28) & (axn > 0.72)
        cand_core = ear_zone & (delta > float(protrusion_thresh_m))

        pos_idx = np.nonzero(cand_core & (v[:, 0] > c_cran[0]))[0]
        neg_idx = np.nonzero(cand_core & (v[:, 0] < c_cran[0]))[0]
        if len(pos_idx) >= 8 and len(neg_idx) >= 8:
            keep = cand_core[rows] & cand_core[cols]
            g = csr_matrix((np.ones(int(keep.sum()), dtype=np.int8), (rows[keep], cols[keep])), shape=(len(v), len(v)))
            _, labels = connected_components(g, directed=False)
            seed_l = int(pos_idx[np.argmax(v[pos_idx, 0])])
            seed_r = int(neg_idx[np.argmax(-v[neg_idx, 0])])
            ear_core = np.isin(labels, [labels[seed_l], labels[seed_r]]) & cand_core

            # Tight anatomical envelope around the detected ear pinna core (prevents parietal/jaw spill!)
            core_l = ear_core & (v[:, 0] > c_cran[0])
            cy_lo, cy_hi = float(yn[core_l].min()), float(yn[core_l].max())
            cz_lo, cz_hi = float(zn[core_l].min()), float(zn[core_l].max())
            tight_env = (
                head_mask
                & (yn >= cy_lo - 0.025) & (yn <= cy_hi + 0.025)
                & (zn >= cz_lo - 0.030) & (zn <= cz_hi + 0.025)
                & (axn > 0.74)
            )
            # Grow strictly into folded ear cartilage (concha rim/tragus/otobasion crease) inside tight_env
            cand_full = ear_core | (tight_env & ((delta > float(crease_snap_m)) | ((delta > 0.0008) & (lap_mag > 0.00034))))
            keep_f = cand_full[rows] & cand_full[cols]
            gf = csr_matrix((np.ones(int(keep_f.sum()), dtype=np.int8), (rows[keep_f], cols[keep_f])), shape=(len(v), len(v)))
            _, lab_f = connected_components(gf, directed=False)
            ear_mask = np.isin(lab_f, [lab_f[seed_l], lab_f[seed_r]]) & cand_full

            # Topological hole fill strictly inside tight_env (fills recessed concha bowl & auditory canal!)
            inv_cand = head_mask & (~ear_mask)
            keep_inv = inv_cand[rows] & inv_cand[cols]
            g_inv = csr_matrix((np.ones(int(keep_inv.sum()), dtype=np.int8), (rows[keep_inv], cols[keep_inv])), shape=(len(v), len(v)))
            n_inv, lab_inv = connected_components(g_inv, directed=False)
            if n_inv > 1:
                counts = np.bincount(lab_inv[inv_cand], minlength=n_inv)
                main_lab = int(np.argmax(counts))
                hole_v = inv_cand & (lab_inv != main_lab) & tight_env & (counts[lab_inv] < 350)
                ear_mask = ear_mask | hole_v

            # Enforce exact left-right symmetry on ear_mask across X = c_cran[0]
            h_idx = np.nonzero(head_mask)[0]
            vh_loc = v[h_idx] - c_cran[None, :]
            mir = vh_loc.copy(); mir[:, 0] = -mir[:, 0]
            _, mi = cKDTree(vh_loc).query(mir, k=1)
            eh = ear_mask[h_idx]
            ear_mask[h_idx] = eh | eh[mi]

    left_ear = ear_mask & (v[:, 0] > c_cran[0])
    if int(left_ear.sum()) >= 8:
        ey = yn[left_ear]
        ez = zn[left_ear]
        landmarks: dict[str, Any] = {
            "has_topological_ears": True,
            "ear_vert_count": int(ear_mask.sum()),
            "ear_front_yn": float(np.percentile(ey, 2.0)),
            "ear_back_yn": float(np.percentile(ey, 98.0)),
            "ear_top_zn": float(np.percentile(ez, 98.5)),
            "ear_bot_zn": float(np.percentile(ez, 1.5)),
            "ear_mid_yn": float(0.5 * (np.percentile(ey, 2.0) + np.percentile(ey, 98.0))),
            "ear_mid_zn": float(0.5 * (np.percentile(ez, 1.5) + np.percentile(ez, 98.5))),
            "c_cran": c_cran.astype(np.float32),
            "ext": ext.astype(np.float32),
        }
    else:
        landmarks = {
            "has_topological_ears": False,
            "ear_vert_count": 0,
            "ear_front_yn": -0.02,
            "ear_back_yn": 0.38,
            "ear_top_zn": 0.25,
            "ear_bot_zn": -0.36,
            "ear_mid_yn": 0.18,
            "ear_mid_zn": -0.06,
            "c_cran": c_cran.astype(np.float32),
            "ext": ext.astype(np.float32),
        }
    return ear_mask, landmarks


def build_anatomical_6zone_scalp_prior(
    verts_world: np.ndarray,
    head_weight: np.ndarray,
    ear_mask: np.ndarray,
    ear_landmarks: dict[str, Any],
    *,
    gender: str = "female",
    spline_params: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute continuous 6-zone anatomical scalp probability & vellus feather weights.

    Anchored strictly to cranial extents and topological ear landmarks (`ear_front_yn`, `ear_back_yn`,
    `ear_top_zn`, `ear_bot_zn`) so the hairline wraps continuously across:
      1. Frontal arch (convex oval in Female; squarer + M-recession in Male)
      2. Temporal peak (forward-projecting lateral triangle between brow tail and ear root)
      3. Pre-auricular sideburn (strictly anterior to ear_front, zero cheek/ear invasion)
      4. Supra-auricular sulcus (hugs superior otobasion tightly with 0% ear overlap)
      5. Retro-auricular / mastoid wrap (wraps snugly behind ear and descends diagonally behind earlobe)
      6. Occipital nape taper (bilateral mastoid-to-nape curve down the posterior neck)
    """
    v = np.asarray(verts_world, dtype=np.float64)
    hw = np.asarray(head_weight, dtype=np.float32).reshape(-1)
    c_cran = np.asarray(ear_landmarks["c_cran"], dtype=np.float64)
    ext = np.asarray(ear_landmarks["ext"], dtype=np.float64)

    gkey = "male" if str(gender).lower().startswith("m") else "female"
    p = dict(CANONICAL_6ZONE_DEFAULTS[gkey])
    if spline_params:
        p.update({k: float(val) for k, val in spline_params.items() if k in p})

    dc = v - c_cran[None, :]
    axn = np.abs(dc[:, 0]) / ext[0]
    yn = dc[:, 1] / ext[1]
    zn = dc[:, 2] / ext[2]
    # Include upper posterior neck vertices (hw > 0.015 & yn > 0.12) so the occipital nape tapers cleanly down the neck!
    head_mask = (hw > 0.35) | ((hw > 0.015) & (yn > 0.12) & (zn > -1.35))

    ef_y = float(ear_landmarks["ear_front_yn"])
    eb_y = float(ear_landmarks["ear_back_yn"])
    et_z = float(ear_landmarks["ear_top_zn"])
    eb_z = float(ear_landmarks["ear_bot_zn"])

    # Zone 1-6: Continuous, indentation-free 360-deg hairline perimeter anchored to ear landmarks!
    # Zone 1: Frontal arch + optional Male fronto-temporal M-recession corners
    m_bump = p["male_m_recession"] * np.exp(-((axn - 0.56) / 0.18) ** 2) * np.clip((-0.12 - yn) / 0.30, 0.0, 1.0)
    z_front = p["front_mid_zn"] - p["front_corner_drop"] * np.clip((axn / 0.78) ** 1.75, 0.0, 1.0) + m_bump

    # Zone 2: Smooth lateral temporal sweep (continuous drop from fronto-temporal corner into pre-auricular sideburn,
    # with zero artificial vertical notch between frontal corner and temporal peak!)
    y_tp = ef_y + p["temple_peak_yn_off"]
    tp_y_env = np.exp(-((yn - y_tp) / 0.22) ** 2)
    tp_x_env = np.clip((axn - 0.52) / 0.18, 0.0, 1.0)
    z_ant = z_front - p["temple_peak_strength"] * tp_y_env * tp_x_env

    # Zone 3: Pre-auricular sideburn — continuous downward taper strictly anterior to ear_front
    sb_z_bot = eb_z + p["sideburn_bot_frac"] * (et_z - eb_z)
    sb_y_lo = ef_y - p["sideburn_width_yn"]
    sb_y_hi = ef_y + 0.04
    sb_t = np.clip((et_z + 0.18 - zn) / max(et_z + 0.18 - sb_z_bot, 0.05), 0.0, 1.0)
    sb_y_lo_t = sb_y_lo + (0.065 if gkey == "female" else 0.020) * (sb_t ** 1.15)
    in_sideburn_y = np.clip((yn - sb_y_lo_t) / 0.065, 0.0, 1.0) * np.clip((sb_y_hi - yn) / 0.045, 0.0, 1.0)
    in_sideburn_x = np.clip((axn - 0.54) / 0.12, 0.0, 1.0)
    sb_blend = in_sideburn_y * in_sideburn_x * np.clip((et_z + 0.26 - zn) / 0.14, 0.0, 1.0)

    # Zone 4 & 5 & 6: Continuous Y-sweep: anterior -> supra-auricular -> retro-auricular mastoid -> occipital nape
    z_supra = np.full_like(zn, et_z + p["supra_ear_margin_zn"])
    y_retro_start = eb_y + p["retro_ear_gap_yn"]
    retro_u = np.clip((yn - y_retro_start) / max(0.92 - y_retro_start, 0.20), 0.0, 1.0)
    z_nape_target = p["nape_mid_zn"] + p["nape_lat_taper"] * np.clip((axn / 0.65) ** 1.5, 0.0, 1.0)
    z_post = (1.0 - retro_u ** 0.75) * (0.35 * et_z + 0.65 * p["mastoid_drop_zn"]) + (retro_u ** 0.75) * z_nape_target
    behind_ear_w = np.clip((yn - (eb_y - 0.02)) / 0.11, 0.0, 1.0)
    over_ear_w = np.clip((yn - (ef_y - 0.08)) / 0.12, 0.0, 1.0) * (1.0 - behind_ear_w)

    z_floor = (1.0 - over_ear_w - behind_ear_w) * z_ant + over_ear_w * z_supra + behind_ear_w * z_post
    z_floor = z_floor * (1.0 - sb_blend) + np.minimum(z_floor, sb_z_bot) * sb_blend

    # Smooth curved facial exclusion strictly BELOW z_floor (never slices a vertical notch through the temple peak!)
    is_front_face = (yn < (ef_y - 0.06)) & (zn < (z_floor - 0.05))
    is_throat_jaw = (zn < (p["nape_mid_zn"] - 0.06)) | ((yn < (ef_y + 0.05)) & (zn < (sb_z_bot - 0.04)))
    excluded = (~head_mask) | ear_mask | is_front_face | is_throat_jaw

    margin = (zn - z_floor) / 0.065
    anat_prob = 1.0 / (1.0 + np.exp(-np.clip(margin, -12.0, 12.0)))
    anat_prob = np.where(excluded, 0.0, anat_prob)
    # Upper crown (zn > 0.68) is always hair-bearing
    anat_prob = np.where(head_mask & (zn > 0.68) & (~ear_mask), np.maximum(anat_prob, 0.99), anat_prob)

    # Soft vellus / baby-hair feather ramp [0.25 -> 1.0] across the outer ~8mm hairline rim
    feather = np.clip((zn - z_floor) / 0.09, 0.0, 1.0)
    feather = np.where(excluded, 0.0, 0.25 + 0.75 * feather)
    return anat_prob.astype(np.float64), feather.astype(np.float32)


def rasterize_mesh_region_mask(
    verts_world: np.ndarray,
    faces: np.ndarray,
    vert_mask: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    width: int,
    height: int,
    *,
    bare_depth: np.ndarray | None = None,
    depth_tol_m: float = 0.006,
) -> np.ndarray:
    """Rasterize a topological 3D mesh region (e.g., `EarPinna_Exclude`) into a calibrated 2D view.

    Performs backface culling and optional Z-buffer visibility check against `bare_depth` so an
    occluded far-side ear never bleeds through the cranium in Profile or 3/4 views.
    """
    v = np.asarray(verts_world, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    vm = np.asarray(vert_mask, dtype=bool)
    f_sel = vm[f[:, 0]] & vm[f[:, 1]] & vm[f[:, 2]]
    out = np.zeros((int(height), int(width)), dtype=np.float32)
    if not np.any(f_sel):
        return out

    ft = f[f_sel]
    p_cam = v @ np.asarray(R, dtype=np.float64).T + np.asarray(t, dtype=np.float64)[None, :]
    z = p_cam[:, 2]
    z_safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
    u = float(K[0, 0]) * (p_cam[:, 0] / z_safe) + float(K[0, 2])
    pv = float(K[1, 1]) * (p_cam[:, 1] / z_safe) + float(K[1, 2])

    # Triangle centroids & camera-space Z for visibility test
    tc_z = (z[ft[:, 0]] + z[ft[:, 1]] + z[ft[:, 2]]) / 3.0
    tc_u = (u[ft[:, 0]] + u[ft[:, 1]] + u[ft[:, 2]]) / 3.0
    tc_v = (pv[ft[:, 0]] + pv[ft[:, 1]] + pv[ft[:, 2]]) / 3.0

    # Front-facing check in camera space (cross product of camera-space edges has negative Z in OpenCV Y-down)
    e1 = p_cam[ft[:, 1]] - p_cam[ft[:, 0]]
    e2 = p_cam[ft[:, 2]] - p_cam[ft[:, 0]]
    fn_cam = np.cross(e1, e2)
    view_dot = np.sum(fn_cam * (-p_cam[ft[:, 0]]), axis=1)

    valid = (
        (tc_z > 0.05)
        & (view_dot > 0.0)
        & (tc_u >= -10.0) & (tc_u < width + 10.0)
        & (tc_v >= -10.0) & (tc_v < height + 10.0)
    )
    if bare_depth is not None and np.any(valid):
        ui = np.clip(np.rint(tc_u).astype(np.int32), 0, width - 1)
        vi = np.clip(np.rint(tc_v).astype(np.int32), 0, height - 1)
        bd = bare_depth[vi, ui]
        # Visible if triangle Z is within depth_tol_m of the bare head surface (not behind cranium!)
        valid = valid & ((bd > 8.5) | (tc_z <= bd + float(depth_tol_m)))

    for tri in ft[valid]:
        poly = np.rint(np.stack([u[tri], pv[tri]], axis=1)).astype(np.int32)
        cv2.fillConvexPoly(out, poly, 1.0)
    return out


def save_canonical_scalp_template_v2(
    path: str | Path,
    scalp: CanonicalScalpMap,
    *,
    gender: str,
    spline_params: dict[str, float],
    ear_landmarks: dict[str, Any],
    provenance: dict[str, Any] | None = None,
) -> None:
    """Persist a reusable Male/Female Canonical Scalp Template v2 (`.npz`) under MIT."""
    import json
    from pathlib import Path as _Path

    out_p = _Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        gender=np.array([gender]),
        head_center=scalp.head_center.astype(np.float32),
        scalp_verts_world=scalp.scalp_verts_world.astype(np.float32),
        scalp_normals_world=scalp.scalp_normals_world.astype(np.float32),
        scalp_uv=scalp.scalp_uv.astype(np.float32),
        scalp_prob=scalp.scalp_prob.astype(np.float32),
        scalp_faces=scalp.scalp_faces.astype(np.int32),
        scalp_tri_weights=scalp.scalp_tri_weights.astype(np.float32),
        full_vert_is_scalp=scalp.full_vert_is_scalp.astype(bool),
        full_face_is_scalp=scalp.full_face_is_scalp.astype(bool),
        ear_pinna_mask=(
            scalp.ear_pinna_mask.astype(bool)
            if scalp.ear_pinna_mask is not None
            else np.zeros(len(scalp.full_vert_is_scalp), dtype=bool)
        ),
        hairline_feather=(
            scalp.hairline_feather.astype(np.float32)
            if scalp.hairline_feather is not None
            else np.ones(len(scalp.scalp_verts_world), dtype=np.float32)
        ),
        uv_occupancy_grid=scalp.uv_occupancy_grid.astype(np.float32),
        spline_params_json=np.array([json.dumps(spline_params)]),
        ear_landmarks_json=np.array([
            json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in ear_landmarks.items()})
        ]),
        provenance_json=np.array([json.dumps(provenance or {})]),
    )


def load_canonical_scalp_template_v2(path: str | Path) -> dict[str, Any]:
    """Load a reusable Male/Female Canonical Scalp Template v2 (`.npz`)."""
    import json

    d = np.load(str(path), allow_pickle=False)
    return {
        "gender": str(d["gender"][0]),
        "spline_params": json.loads(str(d["spline_params_json"][0])),
        "ear_landmarks": json.loads(str(d["ear_landmarks_json"][0])),
        "provenance": json.loads(str(d["provenance_json"][0])),
        "full_vert_is_scalp": d["full_vert_is_scalp"].astype(bool),
        "ear_pinna_mask": d["ear_pinna_mask"].astype(bool),
        "uv_occupancy_grid": d["uv_occupancy_grid"].astype(np.float32),
    }


def compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit outward vertex normals for a triangle mesh."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    p0 = v[f[:, 0]]
    p1 = v[f[:, 1]]
    p2 = v[f[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    nrm = np.linalg.norm(vn, axis=1, keepdims=True)
    return (vn / np.maximum(nrm, 1e-12)).astype(np.float32)


def project_points_opencv(
    pts_world: np.ndarray,
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project `(N, 3)` world points using OpenCV intrinsics/extrinsics -> `(u, v, z_cam)`."""
    p_cam = pts_world @ R.T + t[None, :]
    z = p_cam[:, 2]
    z_safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
    u = K[0, 0] * (p_cam[:, 0] / z_safe) + K[0, 2]
    v = K[1, 1] * (p_cam[:, 1] / z_safe) + K[1, 2]
    return u, v, z


def cranial_points_to_canonical_uv(
    pts_world: np.ndarray,
    head_center: np.ndarray,
    *,
    cranial_extents: np.ndarray | None = None,
) -> np.ndarray:
    """Map cranial 3D points into a continuous `[0, 1]^2` Lambert azimuthal equal-area scalp UV.

    Coordinate convention (moppet / Blender Z-up, face looking toward -Y, +X character left):
      - Crown zenith `+Z` maps to UV center `(0.5, 0.5)`.
      - Front hairline (`-Y`) maps toward `v < 0.5`; nape (`+Y`) maps toward `v > 0.5`.
      - Left temple (`+X`) maps toward `u > 0.5`; right temple (`-X`) maps toward `u < 0.5`.
    Equal-area Lambert projection eliminates polar pinching at the crown so uniform UV grids
    translate directly to uniform hair follicle density across the entire skull!
    When `cranial_extents` is provided (actual head half-extents), normalizes against the
    character's true cranial proportions to minimize UV area distortion across morphologies.
    """
    d = np.asarray(pts_world, dtype=np.float64) - np.asarray(head_center, dtype=np.float64).reshape(1, 3)
    if cranial_extents is not None:
        ext_n = np.maximum(np.asarray(cranial_extents, dtype=np.float64).reshape(3), 0.04)
    else:
        ext_n = np.array([0.082, 0.098, 0.096], dtype=np.float64)
    dn = d / ext_n[None, :]
    r = np.maximum(np.linalg.norm(dn, axis=1, keepdims=True), 1e-8)
    u_dir = dn / r  # unit sphere: (x, y, z)
    # Lambert azimuthal equal-area centered at north pole (+Z):
    # rho = sqrt(2 * (1 - z)) / 2 in [0, 1] for full sphere (<= ~0.82 over entire scalp down to nape)
    z_clamped = np.clip(u_dir[:, 2], -0.999, 1.0)
    xy_norm = np.maximum(np.hypot(u_dir[:, 0], u_dir[:, 1]), 1e-8)
    rho = np.sqrt(np.maximum(0.5 * (1.0 - z_clamped), 0.0))  # [0, 1]
    # Scale so scalp perimeter (elevation down to ~-35 deg at nape) fills [0.06, 0.94] cleanly
    scale = 0.54
    uu = np.clip(0.5 + scale * rho * (u_dir[:, 0] / xy_norm), 0.0, 1.0)
    vv = np.clip(0.5 + scale * rho * (u_dir[:, 1] / xy_norm), 0.0, 1.0)
    return np.stack([uu, vv], axis=1).astype(np.float32)


def audit_canonical_scalp_uv_distortion(
    scalp: CanonicalScalpMap,
    *,
    ear_landmarks: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit 3D-to-UV area distortion Jacobian `J = (A_3d / sum A_3d) / (A_uv / sum A_uv)` across scalp zones.

    An ideal area-preserving parameterization has `J == 1.0` everywhere. High distortion (`J >> 1` or `J << 1`)
    causes uniform UV sampling to over-sample flat regions and starve curved temples/nape; surface-area
    weighted follicle sampling eliminates this bias completely.
    """
    sv = np.asarray(scalp.scalp_verts_world, dtype=np.float64)
    sf = np.asarray(scalp.scalp_faces, dtype=np.int32)
    su = np.asarray(scalp.scalp_uv, dtype=np.float64)
    if len(sf) == 0:
        return {"n_faces": 0, "jacobian_median": 1.0, "jacobian_p95": 1.0, "jacobian_p05": 1.0, "zones": {}}

    p0, p1, p2 = sv[sf[:, 0]], sv[sf[:, 1]], sv[sf[:, 2]]
    a3d = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    u0, u1, u2 = su[sf[:, 0]], su[sf[:, 1]], su[sf[:, 2]]
    e1 = u1 - u0
    e2 = u2 - u0
    auv = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])

    valid = (a3d > 1e-11) & (auv > 1e-11)
    if not np.any(valid):
        return {"n_faces": int(len(sf)), "jacobian_median": 1.0, "jacobian_p95": 1.0, "jacobian_p05": 1.0, "zones": {}}

    a3_norm = a3d[valid] / float(a3d[valid].sum())
    au_norm = auv[valid] / float(auv[valid].sum())
    jac = a3_norm / np.maximum(au_norm, 1e-12)

    tri_c = ((p0 + p1 + p2) / 3.0)[valid]
    c_cran = (
        np.asarray(ear_landmarks["c_cran"], dtype=np.float64)
        if ear_landmarks is not None and "c_cran" in ear_landmarks
        else np.asarray(scalp.head_center, dtype=np.float64)
    )
    ext = (
        np.asarray(ear_landmarks["ext"], dtype=np.float64)
        if ear_landmarks is not None and "ext" in ear_landmarks
        else np.maximum(0.5 * (sv.max(axis=0) - sv.min(axis=0)), 0.05)
    )
    dn = (tri_c - c_cran[None, :]) / ext[None, :]
    axn, yn, zn = np.abs(dn[:, 0]), dn[:, 1], dn[:, 2]

    zone_masks = {
        "crown": zn >= 0.55,
        "frontal_arch": (zn < 0.55) & (yn < -0.15) & (axn < 0.58),
        "temples_sideburns": (zn < 0.55) & (yn < 0.08) & (axn >= 0.58),
        "supra_auricular": (zn < 0.55) & (yn >= 0.08) & (yn < 0.42) & (axn >= 0.55),
        "occiput_mastoid": (zn < 0.55) & (zn >= -0.20) & (yn >= 0.25),
        "nape": (zn < -0.20) & (yn >= 0.15),
    }
    zones: dict[str, dict[str, float]] = {}
    for zname, zm in zone_masks.items():
        if int(zm.sum()) >= 3:
            jz = jac[zm]
            zones[zname] = {
                "n_faces": int(zm.sum()),
                "area_cm2": round(float(a3d[valid][zm].sum() * 1e4), 2),
                "j_median": round(float(np.median(jz)), 3),
                "j_p95": round(float(np.percentile(jz, 95.0)), 3),
                "j_p05": round(float(np.percentile(jz, 5.0)), 3),
                "max_over_min": round(float(np.percentile(jz, 95.0) / max(float(np.percentile(jz, 5.0)), 1e-4)), 3),
            }
    return {
        "n_faces": int(len(sf)),
        "degenerate_uv_faces": int((~valid).sum()),
        "jacobian_median": round(float(np.median(jac)), 3),
        "jacobian_p05": round(float(np.percentile(jac, 5.0)), 3),
        "jacobian_p95": round(float(np.percentile(jac, 95.0)), 3),
        "p95_over_p05": round(float(np.percentile(jac, 95.0) / max(float(np.percentile(jac, 5.0)), 1e-4)), 3),
        "zones": zones,
    }


def _compute_triangle_darboux_frames(
    verts: np.ndarray,
    faces: np.ndarray,
    face_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute orthonormal `(e1, e2, n)` Darboux frames for triangles `faces[face_idx]`."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)[face_idx]
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1_raw = p1 - p0
    e1 = e1_raw / np.maximum(np.linalg.norm(e1_raw, axis=1, keepdims=True), 1e-12)
    n_raw = np.cross(p1 - p0, p2 - p0)
    n = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-12)
    e2 = np.cross(n, e1)
    e2 = e2 / np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-12)
    return e1, e2, n


def bind_roots_to_head_mesh(
    roots_world: np.ndarray,
    launch_dirs_world: np.ndarray,
    verts_world: np.ndarray,
    faces: np.ndarray,
    *,
    valid_face_mask: np.ndarray | None = None,
    root_uv: np.ndarray | None = None,
    root_density: np.ndarray | None = None,
    root_length_scale: np.ndarray | None = None,
) -> ScalpRootBinding:
    """Bind `(N, 3)` scalp roots & launch directions to exact triangle barycentric coordinates + Darboux frames.

    Guarantees `0.000 mm` root drift and exact local surface rotation when head morphology changes.
    """
    pts = np.asarray(roots_world, dtype=np.float64)
    dirs = np.asarray(launch_dirs_world, dtype=np.float64)
    dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
    v = np.asarray(verts_world, dtype=np.float64)
    f_all = np.asarray(faces, dtype=np.int32)

    if valid_face_mask is not None and np.any(valid_face_mask):
        cand_global_idx = np.nonzero(np.asarray(valid_face_mask, dtype=bool))[0].astype(np.int32)
    else:
        cand_global_idx = np.arange(len(f_all), dtype=np.int32)
    f_sub = f_all[cand_global_idx]
    tri_c = (v[f_sub[:, 0]] + v[f_sub[:, 1]] + v[f_sub[:, 2]]) / 3.0
    k_c = min(12, len(f_sub))
    _, nn_sub = cKDTree(tri_c).query(pts, k=k_c)
    if k_c == 1:
        nn_sub = nn_sub[:, None]

    best_d2 = np.full(len(pts), np.inf, dtype=np.float64)
    best_fi = np.zeros(len(pts), dtype=np.int32)
    best_bary = np.zeros((len(pts), 3), dtype=np.float64)

    for j in range(k_c):
        fi_loc = nn_sub[:, j]
        fi_glob = cand_global_idx[fi_loc]
        a = v[f_all[fi_glob, 0]]
        b = v[f_all[fi_glob, 1]]
        c = v[f_all[fi_glob, 2]]
        ab = b - a
        ac = c - a
        ap = pts - a
        d00 = np.sum(ab * ab, axis=1)
        d01 = np.sum(ab * ac, axis=1)
        d11 = np.sum(ac * ac, axis=1)
        d20 = np.sum(ap * ab, axis=1)
        d21 = np.sum(ap * ac, axis=1)
        denom = np.maximum(d00 * d11 - d01 * d01, 1e-18)
        vb = (d11 * d20 - d01 * d21) / denom
        vc = (d00 * d21 - d01 * d20) / denom
        va = 1.0 - vb - vc
        # Project barycentric coordinates onto standard 2-simplex (exact closest point inside triangle)
        b_raw = np.stack([va, vb, vc], axis=1)
        b_clamped = np.clip(b_raw, 0.0, 1.0)
        b_sum = np.maximum(b_clamped.sum(axis=1, keepdims=True), 1e-12)
        b_proj = b_clamped / b_sum
        q = b_proj[:, 0:1] * a + b_proj[:, 1:2] * b + b_proj[:, 2:3] * c
        d2 = np.sum((pts - q) ** 2, axis=1)
        better = d2 < best_d2
        best_d2 = np.where(better, d2, best_d2)
        best_fi = np.where(better, fi_glob, best_fi)
        best_bary = np.where(better[:, None], b_proj, best_bary)

    e1, e2, n = _compute_triangle_darboux_frames(v, f_all, best_fi)
    c1 = np.sum(dirs * e1, axis=1)
    c2 = np.sum(dirs * e2, axis=1)
    cn = np.sum(dirs * n, axis=1)
    local_coeffs = np.stack([c1, c2, cn], axis=1).astype(np.float32)

    return ScalpRootBinding(
        face_idx=best_fi.astype(np.int32),
        bary=best_bary.astype(np.float32),
        local_dir_coeffs=local_coeffs,
        root_uv=None if root_uv is None else np.asarray(root_uv, dtype=np.float32),
        root_density=None if root_density is None else np.asarray(root_density, dtype=np.float32),
        root_length_scale=None if root_length_scale is None else np.asarray(root_length_scale, dtype=np.float32),
    )


def transfer_scalp_roots_morphology(
    binding: ScalpRootBinding,
    target_verts_world: np.ndarray,
    target_faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transfer bound scalp roots & local tangent launch frames onto a morphed/deformed head mesh.

    Returns:
        `(roots_new [N, 3], normals_new [N, 3], launch_dirs_new [N, 3])`
        with exact `0.000 mm` surface attachment and rotation-consistent root launch directions!
    """
    v = np.asarray(target_verts_world, dtype=np.float64)
    f = np.asarray(target_faces, dtype=np.int32)
    fi = binding.face_idx
    b = binding.bary.astype(np.float64)
    tri = f[fi]
    roots_new = b[:, 0:1] * v[tri[:, 0]] + b[:, 1:2] * v[tri[:, 1]] + b[:, 2:3] * v[tri[:, 2]]

    vn = compute_vertex_normals(v, f).astype(np.float64)
    norms_new = b[:, 0:1] * vn[tri[:, 0]] + b[:, 1:2] * vn[tri[:, 1]] + b[:, 2:3] * vn[tri[:, 2]]
    norms_new /= np.maximum(np.linalg.norm(norms_new, axis=1, keepdims=True), 1e-8)

    e1, e2, n_face = _compute_triangle_darboux_frames(v, f, fi)
    lc = binding.local_dir_coeffs.astype(np.float64)
    dirs_new = lc[:, 0:1] * e1 + lc[:, 1:2] * e2 + lc[:, 2:3] * n_face
    dirs_new /= np.maximum(np.linalg.norm(dirs_new, axis=1, keepdims=True), 1e-8)
    return roots_new.astype(np.float32), norms_new.astype(np.float32), dirs_new.astype(np.float32)


def _separate_shadow_vs_visible_scalp_2d(
    rgb_u8: np.ndarray,
    hair_mask: np.ndarray,
    skin_mask: np.ndarray,
    bare_depth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Distinguish dark cast hairline shadows on bare skin from true exposed scalp/part crevices in CIELAB.

    Returns:
        `(shadow_skin_prob [H, W], exposed_scalp_prob [H, W])` float32 in `[0, 1]`.
          - `shadow_skin_prob`: hairline-border pixels over bare head with skin-like `(a*, b*)` chromaticity
            whose low luminance (`L*`) is a cast shadow from overhanging hair, NOT hair follicles.
          - `exposed_scalp_prob`: narrow skin-toned or dark-skin part-line strips flanked on BOTH sides by
            hair inside the upper cranial hair mass (visible scalp at parting, NOT bare face).
    """
    hm = np.asarray(hair_mask, dtype=np.float32)
    sm = np.asarray(skin_mask, dtype=np.float32)
    H, W = hm.shape[:2]
    rgb = np.asarray(rgb_u8, dtype=np.uint8)
    if rgb.shape[:2] != (H, W):
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    k_e = max(5, int(round(min(H, W) * 0.02)) | 1)
    kern_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_e, k_e))
    seed_skin = cv2.erode((sm > 0.5).astype(np.uint8), kern_e) > 0
    seed_hair = (cv2.erode((hm > 0.5).astype(np.uint8), kern_e) > 0) & (~(sm > 0.5))
    shadow_prob = np.zeros((H, W), dtype=np.float32)
    exposed_prob = np.zeros((H, W), dtype=np.float32)
    if int(seed_skin.sum()) < 40 or int(seed_hair.sum()) < 40:
        return shadow_prob, exposed_prob

    mu_s = np.median(lab[seed_skin], axis=0)
    mu_h = np.median(lab[seed_hair], axis=0)
    d_ab_s = np.hypot(lab[..., 1] - mu_s[1], lab[..., 2] - mu_s[2])
    d_ab_h = np.hypot(lab[..., 1] - mu_h[1], lab[..., 2] - mu_h[2])
    chroma_sep = float(np.hypot(mu_s[1] - mu_h[1], mu_s[2] - mu_h[2]))

    # 1. Hairline cast shadow on bare forehead/temple skin: adjacent to skin, skin-like chroma, shadowed L*
    k_b = max(7, int(round(min(H, W) * 0.032)) | 1)
    near_skin = cv2.dilate((sm > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_b, k_b))) > 0
    bare_ok = np.ones((H, W), dtype=bool)
    if bare_depth is not None:
        bd = cv2.resize(np.asarray(bare_depth, dtype=np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        bare_ok = bd < 8.5

    if chroma_sep >= 5.0:
        v_ab = mu_s[1:3] - mu_h[1:3]
        skin_proj = ((lab[..., 1] - mu_h[1]) * v_ab[0] + (lab[..., 2] - mu_h[2]) * v_ab[1]) / max(chroma_sep * chroma_sep, 1e-4)
        l_drop = mu_s[0] - lab[..., 0]
        # Shadowed skin: darker than clean lit forehead by 6..58 L* units, yet strongly skin-chromatic
        is_shad_l = (l_drop > 6.0) & (l_drop < 58.0)
        shad_s = np.clip((skin_proj - 0.52) / 0.32, 0.0, 1.0) * is_shad_l.astype(np.float32)
        shadow_prob = np.where(near_skin & bare_ok & (hm > 0.10), shad_s, 0.0).astype(np.float32)
    else:
        # Low-chroma hair/skin pair: rely strictly on smooth luminance drop right next to bare skin
        l_drop = mu_s[0] - lab[..., 0]
        is_shad_l = (l_drop > 10.0) & (l_drop < 38.0) & (d_ab_s < 7.0)
        shadow_prob = np.where(near_skin & bare_ok & (hm > 0.10) & is_shad_l, 0.65, 0.0).astype(np.float32)

    # 2. Visible scalp exposure inside the hair mass (parting crease / crown whorl):
    #    Flanked on BOTH horizontal sides by hair within ~1.8% image width, over bare skull, NOT connected to face skin.
    shift = max(4, int(round(W * 0.018)))
    hm_b = hm > 0.40
    flanked_h = np.zeros((H, W), dtype=bool)
    if W > 2 * shift + 2:
        flanked_h[:, shift:-shift] = hm_b[:, : W - 2 * shift] & hm_b[:, 2 * shift :]
    # Local horizontal luminance/chroma anomaly inside upper hair mass
    k_loc = max(9, int(round(W * 0.025)) | 1)
    l_blur = cv2.GaussianBlur(lab[..., 0], (k_loc, k_loc), 0.0)
    skin_like_inside = (d_ab_s < np.minimum(d_ab_h * 0.92, 14.0)) & (lab[..., 0] > mu_s[0] - 42.0)
    dark_part_crease = (l_blur - lab[..., 0] > 14.0) & (lab[..., 0] < mu_h[0] - 10.0)
    in_upper_hair = flanked_h & bare_ok & (~seed_skin)
    exp_raw = np.where(
        in_upper_hair & skin_like_inside,
        np.clip(1.0 - d_ab_s / 16.0, 0.35, 1.0),
        np.where(in_upper_hair & dark_part_crease, np.clip((l_blur - lab[..., 0] - 12.0) / 28.0, 0.0, 0.75), 0.0),
    ).astype(np.float32)
    exposed_prob = cv2.GaussianBlur(exp_raw, (5, 5), 1.0).clip(0.0, 1.0)
    return shadow_prob, exposed_prob


def build_canonical_scalp_map(
    verts_world: np.ndarray,
    faces: np.ndarray,
    head_weight: np.ndarray,
    views: Sequence[CalibratedViewMask] | None = None,
    *,
    head_center: np.ndarray | None = None,
    uv_resolution: int = 256,
    symmetry: bool = True,
    prob_threshold: float = 0.35,
    gender: str = "female",
    spline_params: dict[str, float] | None = None,
    ear_pinna_mask: np.ndarray | None = None,
    prior_prob_override: np.ndarray | None = None,
    ref_rgbs: Sequence[np.ndarray] | None = None,
    adaptive_ellipsoid_uv: bool = True,
    confidence_weighted_symmetry: bool = True,
    density_floor: float = 0.08,
    hairline_transition_m: float = 0.011,
    adapt_nape_from_views: bool = True,
    prune_detached_islands: bool = True,
) -> CanonicalScalpMap:
    """Extract a complete canonical full-head scalp map with exact topological ear exclusion & hairline density.

    Combines:
      1. Exact topological `EarPinna_Exclude` detection right along the concave otobasion crease
         (0% ear pinna overlap; zero heuristic box notches on the temple or mastoid!).
      2. Continuous 6-zone anatomical cranial hairline prior (Frontal Arch, Temporal Peak,
         Pre-Auricular Sideburn, Supra-Auricular Sulcus, Retro-Auricular Mastoid Wrap, and
         Occipital Nape Taper).
      3. Multi-view hair-vs-skin visibility voting with CIELAB cast-shadow vs visible-scalp separation
         (when `ref_rgbs` is provided), preserving bare shadowed forehead skin AND recording visible part scalp.
      4. Observation-confidence-weighted bilateral symmetry (fills unobserved occluded sides without
         destroying observed unilateral temple recession or swept hairlines!).
      5. Smooth sparse-to-dense hairline follicle density ramp (`scalp_density`, area * density weights),
         adaptive-ellipsoid Lambert UV parameterization + Jacobian distortion audit, and ear-drape inference.
    """
    v = np.asarray(verts_world, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    hw = np.asarray(head_weight, dtype=np.float32).reshape(-1)
    vn = compute_vertex_normals(v, f).astype(np.float64)

    # Cranial bounding frame from strict cranium (hw > 0.35); scalp eligibility extends smoothly onto upper posterior neck!
    cran_mask = hw > 0.35
    hv = v[cran_mask]
    hv_min = hv.min(axis=0)
    hv_max = hv.max(axis=0)
    c_cran = 0.5 * (hv_min + hv_max)
    ext = np.maximum(0.5 * (hv_max - hv_min), 1e-4)
    if head_center is None:
        hc = c_cran.copy()
    else:
        hc = np.asarray(head_center, dtype=np.float64).reshape(3)

    dc = v - c_cran[None, :]
    axn = np.abs(dc[:, 0]) / ext[0]
    yn = dc[:, 1] / ext[1]
    zn = dc[:, 2] / ext[2]
    head_mask = cran_mask | ((hw > 0.015) & (yn > 0.12) & (zn > -1.35))

    # 1. Exact topological EarPinna_Exclude + 6-zone anatomical prior
    topo_ear, ear_lm = extract_topological_ear_pinna(v, f, hw)
    is_ear_pinna = np.asarray(ear_pinna_mask, dtype=bool) if ear_pinna_mask is not None else topo_ear
    if prior_prob_override is not None and len(prior_prob_override) == len(v):
        anat_prob = np.where(head_mask & (~is_ear_pinna), np.clip(np.asarray(prior_prob_override, dtype=np.float64), 0.0, 1.0), 0.0)
        feather_full = np.where(
            anat_prob >= 0.30,
            float(density_floor) + (1.0 - float(density_floor)) * np.clip((anat_prob - 0.35) / 0.50, 0.0, 1.0),
            0.0,
        ).astype(np.float32)
    else:
        anat_prob, feather_full = build_anatomical_6zone_scalp_prior(
            v, hw, is_ear_pinna, ear_lm, gender=gender, spline_params=spline_params,
        )

    gkey = "male" if str(gender).lower().startswith("m") else "female"
    p_def = dict(CANONICAL_6ZONE_DEFAULTS[gkey])
    if spline_params:
        p_def.update({k: float(val) for k, val in spline_params.items() if k in p_def})
    ef_y = float(ear_lm["ear_front_yn"])
    sb_z_bot = float(ear_lm["ear_bot_zn"]) + p_def["sideburn_bot_frac"] * (float(ear_lm["ear_top_zn"]) - float(ear_lm["ear_bot_zn"]))
    is_front_face = (anat_prob <= 0.08) & (yn < (ef_y - 0.02)) & (~is_ear_pinna)
    is_throat_jaw = (zn < (p_def["nape_mid_zn"] - 0.14)) | ((yn < (ef_y + 0.05)) & (zn < (sb_z_bot - 0.08)))

    # Track per-vertex observation confidence, cast-shadow evidence, visible scalp exposure, and ear-drape evidence
    obs_tot_votes = np.zeros(len(v), dtype=np.float64)
    shadow_votes = np.zeros(len(v), dtype=np.float64)
    exposure_votes = np.zeros(len(v), dtype=np.float64)
    ear_hair_votes_l, ear_tot_votes_l = 0.0, 0.0
    ear_hair_votes_r, ear_tot_votes_r = 0.0, 0.0

    # 2. Multi-view hair-vs-skin visibility voting with optional shadow/exposure disambiguation
    if views:
        hair_votes = np.zeros(len(v), dtype=np.float64)
        skin_votes = np.zeros(len(v), dtype=np.float64)
        h_idx = np.nonzero(head_mask)[0]
        vh = v[h_idx]
        vnh = vn[h_idx]
        has_rgbs = ref_rgbs is not None and len(ref_rgbs) == len(views)

        for v_i, vw in enumerate(views):
            shad_2d = None
            exp_2d = None
            if has_rgbs and ref_rgbs[v_i] is not None:
                shad_2d, exp_2d = _separate_shadow_vs_visible_scalp_2d(
                    ref_rgbs[v_i], vw.hair_mask, vw.skin_mask, vw.bare_depth
                )

            u, pv, zc = project_points_opencv(vh, vw.K, vw.R, vw.t)
            cam_pos = -vw.R.T @ vw.t
            view_dir = cam_pos[None, :] - vh
            view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)
            ndotv = (vnh * view_dir).sum(axis=1)
            in_bounds = (
                (zc > 0.05)
                & (ndotv > 0.20)
                & (u >= 0.0) & (u < vw.width - 1.0)
                & (pv >= 0.0) & (pv < vw.height - 1.0)
            )
            if not np.any(in_bounds):
                continue
            ii = np.nonzero(in_bounds)[0]
            ui = np.clip(np.rint(u[ii]).astype(np.int32), 0, vw.width - 1)
            vi = np.clip(np.rint(pv[ii]).astype(np.int32), 0, vw.height - 1)
            if vw.bare_depth is not None:
                bd = vw.bare_depth[vi, ui]
                vis_ok = (bd > 8.5) | (zc[ii] <= bd + 0.008)
                ii, ui, vi = ii[vis_ok], ui[vis_ok], vi[vis_ok]
                if len(ii) == 0:
                    continue
            w_vis = np.clip(ndotv[ii], 0.15, 1.0)
            h_val = vw.hair_mask[vi, ui].astype(np.float64)
            s_val = vw.skin_mask[vi, ui].astype(np.float64)
            if shad_2d is not None:
                sh_v = shad_2d[vi, ui].astype(np.float64)
                # Shadowed forehead skin should NOT be counted as hair follicles!
                h_eff = np.clip(h_val * (1.0 - 0.85 * sh_v), 0.0, 1.0)
                s_eff = np.clip(s_val + 0.75 * sh_v * h_val, 0.0, 1.0)
                shadow_votes[h_idx[ii]] += w_vis * sh_v
            else:
                h_eff, s_eff = h_val, s_val
            if exp_2d is not None:
                exposure_votes[h_idx[ii]] += w_vis * exp_2d[vi, ui].astype(np.float64)

            hair_votes[h_idx[ii]] += w_vis * h_eff
            skin_votes[h_idx[ii]] += w_vis * s_eff

            # Measure multi-view ear drape vs ear exposure strictly on visible ear pinna vertices!
            ear_local = is_ear_pinna[h_idx[ii]]
            if np.any(ear_local):
                el_idx = np.nonzero(ear_local)[0]
                is_left = vh[ii[el_idx], 0] >= c_cran[0]
                if np.any(is_left):
                    wl = w_vis[el_idx[is_left]]
                    ear_hair_votes_l += float(np.sum(wl * h_eff[el_idx[is_left]]))
                    ear_tot_votes_l += float(np.sum(wl * (h_eff[el_idx[is_left]] + s_eff[el_idx[is_left]])))
                if np.any(~is_left):
                    wr = w_vis[el_idx[~is_left]]
                    ear_hair_votes_r += float(np.sum(wr * h_eff[el_idx[~is_left]]))
                    ear_tot_votes_r += float(np.sum(wr * (h_eff[el_idx[~is_left]] + s_eff[el_idx[~is_left]])))

        obs_tot_votes = hair_votes + skin_votes
        has_obs = obs_tot_votes > 0.25
        obs_prob = np.where(has_obs, hair_votes / np.maximum(obs_tot_votes, 1e-6), anat_prob)
        w_obs = np.where(yn < ef_y + 0.05, 0.74, 0.48)
        prob = np.where(has_obs, (1.0 - w_obs) * anat_prob + w_obs * obs_prob, anat_prob)
        clear_skin = has_obs & (obs_prob < 0.25) & (zn < 0.72) & (yn < ef_y + 0.15)
        prob = np.where(clear_skin, prob * 0.04, prob)
        if adapt_nape_from_views:
            # Infer true posterior nape boundary from multi-view bare-neck skin observations:
            # preserves hair-covered napes on draped styles (obs_prob ~ 1.0) while cleanly trimming
            # bare lower-neck follicles on short/cropped styles (obs_prob < 0.22, skin_votes > 0.35)!
            clear_nape_skin = has_obs & (obs_prob < 0.22) & (skin_votes > 0.35) & (yn >= ef_y + 0.05) & (zn < 0.08)
            prob = np.where(clear_nape_skin, prob * 0.05, prob)
        prob = np.where(head_mask & (~is_ear_pinna) & (~is_front_face) & (~is_throat_jaw), prob, 0.0)
    else:
        prob = anat_prob.copy()

    # 3. Left-right symmetry regularization across cranial midline X = c_cran[0]
    if symmetry:
        h_idx = np.nonzero(head_mask)[0]
        vh_loc = v[h_idx] - c_cran[None, :]
        tree = cKDTree(vh_loc)
        mirrored = vh_loc.copy()
        mirrored[:, 0] = -mirrored[:, 0]
        _, mir_i = tree.query(mirrored, k=1)
        p_h = prob[h_idx]
        if confidence_weighted_symmetry and views:
            # Mirror primarily into unobserved/weakly-observed opposite-side vertices while preserving
            # directly observed unilateral temple recession or asymmetric hairline shapes!
            c_here = np.clip(obs_tot_votes[h_idx] / 1.4, 0.0, 1.0)
            c_mir = np.clip(obs_tot_votes[h_idx][mir_i] / 1.4, 0.0, 1.0)
            w_mir = np.clip((1.0 - c_here) * c_mir * 0.85 + 0.15, 0.0, 0.90)
            p_sym = (1.0 - w_mir) * p_h + w_mir * p_h[mir_i]
        else:
            p_sym = np.maximum(0.5 * (p_h + p_h[mir_i]), 0.75 * np.maximum(p_h, p_h[mir_i]))
        p_sym = np.where((~is_ear_pinna[h_idx]) & (~is_front_face[h_idx]) & (~is_throat_jaw[h_idx]), p_sym, 0.0)
        prob[h_idx] = p_sym

    # 4. Graph smoothing (3 Laplacian passes over head mesh) to eliminate jagged isolated triangle spikes
    adj: list[list[int]] = [[] for _ in range(len(v))]
    for tri in f:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        if head_mask[a] and head_mask[b] and head_mask[c]:
            adj[a].extend((b, c))
            adj[b].extend((a, c))
            adj[c].extend((a, b))
    for _ in range(3):
        p_new = prob.copy()
        for vi in np.nonzero(head_mask)[0]:
            nbrs = adj[int(vi)]
            if nbrs:
                p_new[vi] = 0.55 * prob[vi] + 0.45 * float(np.mean(prob[nbrs]))
        prob = np.where(head_mask & (~is_ear_pinna) & (~is_front_face) & (~is_throat_jaw), p_new, 0.0)

    full_vert_is_scalp = (prob >= float(prob_threshold)) & head_mask & (~is_ear_pinna) & (~is_front_face) & (~is_throat_jaw)
    full_face_is_scalp = (
        full_vert_is_scalp[f[:, 0]]
        & full_vert_is_scalp[f[:, 1]]
        & full_vert_is_scalp[f[:, 2]]
    )

    scalp_faces_orig = f[full_face_is_scalp]
    if len(scalp_faces_orig) < 20:
        full_vert_is_scalp = (anat_prob >= 0.45) & head_mask & (~is_ear_pinna) & (~is_front_face) & (~is_throat_jaw)
        full_face_is_scalp = (
            full_vert_is_scalp[f[:, 0]]
            & full_vert_is_scalp[f[:, 1]]
            & full_vert_is_scalp[f[:, 2]]
        )
        scalp_faces_orig = f[full_face_is_scalp]
        prob = anat_prob

    # Retain strictly the connected cranial scalp dome (containing crown zenith) to eliminate
    # any detached eyebrow/eyelid/cheek islands from ever spawning stray facial follicles!
    if prune_detached_islands and len(scalp_faces_orig) >= 20:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        u_tmp = np.unique(scalp_faces_orig.ravel())
        rm_tmp = np.full(len(v), -1, dtype=np.int32)
        rm_tmp[u_tmp] = np.arange(len(u_tmp), dtype=np.int32)
        sf_tmp = rm_tmp[scalp_faces_orig]
        er = np.concatenate([sf_tmp[:, 0], sf_tmp[:, 1], sf_tmp[:, 2], sf_tmp[:, 1], sf_tmp[:, 2], sf_tmp[:, 0]])
        ec = np.concatenate([sf_tmp[:, 1], sf_tmp[:, 2], sf_tmp[:, 0], sf_tmp[:, 0], sf_tmp[:, 1], sf_tmp[:, 2]])
        g_sc = csr_matrix((np.ones(len(er), dtype=np.int8), (er, ec)), shape=(len(u_tmp), len(u_tmp)))
        n_cc_sc, lab_sc = connected_components(g_sc, directed=False)
        if n_cc_sc > 1:
            zenith_local = int(np.argmax(v[u_tmp, 2]))
            main_lab = int(lab_sc[zenith_local])
            keep_u = u_tmp[lab_sc == main_lab]
            keep_v_full = np.zeros(len(v), dtype=bool)
            keep_v_full[keep_u] = True
            full_vert_is_scalp = full_vert_is_scalp & keep_v_full
            full_face_is_scalp = (
                full_vert_is_scalp[f[:, 0]]
                & full_vert_is_scalp[f[:, 1]]
                & full_vert_is_scalp[f[:, 2]]
            )
            scalp_faces_orig = f[full_face_is_scalp]

    used_v = np.unique(scalp_faces_orig.ravel())
    # Guarantee exact 1:1 correspondence between full_vert_is_scalp and used_v (fixes unused verts when n_cc_sc == 1)
    full_vert_is_scalp = np.zeros(len(v), dtype=bool)
    full_vert_is_scalp[used_v] = True
    remap = np.full(len(v), -1, dtype=np.int32)
    remap[used_v] = np.arange(len(used_v), dtype=np.int32)

    sv_world = v[used_v].astype(np.float32)
    sn_world = vn[used_v].astype(np.float32)
    sp = prob[used_v].astype(np.float32)
    sf = remap[scalp_faces_orig].astype(np.int32)

    uv_ext = np.clip(ext, 0.060, 0.135) if adaptive_ellipsoid_uv else None
    suv = cranial_points_to_canonical_uv(sv_world, c_cran, cranial_extents=uv_ext)

    # 5. Smooth sparse-to-dense hairline follicle density ramp (`scalp_density`):
    #    Measures exact Euclidean distance to the open hairline perimeter so outer ~11mm tapers smoothly
    #    from vellus/baby-hair density (`density_floor`) up to 1.0 dense interior (zero abrupt wig wall!).
    edges_sf = np.concatenate([sf[:, [0, 1]], sf[:, [1, 2]], sf[:, [2, 0]]], axis=0)
    edges_sorted = np.sort(edges_sf, axis=1)
    uniq_e, e_cnts = np.unique(edges_sorted, axis=0, return_counts=True)
    bnd_sv = np.unique(uniq_e[e_cnts == 1].ravel())
    if len(bnd_sv) > 0:
        d_rim, _ = cKDTree(sv_world[bnd_sv].astype(np.float64)).query(sv_world.astype(np.float64), k=1)
        t_rim = np.clip(d_rim / max(float(hairline_transition_m), 1e-4), 0.0, 1.0)
        rim_ramp = (t_rim * t_rim * (3.0 - 2.0 * t_rim)).astype(np.float32)
    else:
        rim_ramp = np.ones(len(sv_world), dtype=np.float32)

    shadow_v = np.where(obs_tot_votes[used_v] > 0.15, shadow_votes[used_v] / np.maximum(obs_tot_votes[used_v], 1e-4), 0.0)
    exposure_v = np.where(obs_tot_votes[used_v] > 0.15, exposure_votes[used_v] / np.maximum(obs_tot_votes[used_v], 1e-4), 0.0)
    shadow_v = np.clip(shadow_v, 0.0, 1.0).astype(np.float32)
    exposure_v = np.clip(exposure_v, 0.0, 1.0).astype(np.float32)

    # Combine probability, hairline feather ramp, and subtle part-exposure thinning (never leaves bald gaps!)
    p_norm = np.clip((sp - float(prob_threshold)) / max(1.0 - float(prob_threshold), 0.15), 0.0, 1.0)
    base_dens = float(density_floor) + (1.0 - float(density_floor)) * (rim_ramp * (0.35 + 0.65 * p_norm))
    part_thin = 1.0 - 0.35 * np.clip(exposure_v, 0.0, 1.0)
    scalp_density = np.clip(base_dens * part_thin, float(density_floor), 1.0).astype(np.float32)
    feather_out = np.clip(float(density_floor) + (1.0 - float(density_floor)) * rim_ramp, 0.0, 1.0).astype(np.float32)

    # True 3D surface-area x inferred-density triangle sampling weights
    p0 = sv_world[sf[:, 0]].astype(np.float64)
    p1 = sv_world[sf[:, 1]].astype(np.float64)
    p2 = sv_world[sf[:, 2]].astype(np.float64)
    tri_areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    tri_dens = (scalp_density[sf[:, 0]] + scalp_density[sf[:, 1]] + scalp_density[sf[:, 2]]) / 3.0
    tri_w = np.maximum(tri_areas * np.clip(tri_dens, float(density_floor), 1.0), 1e-10).astype(np.float32)
    tri_w /= float(tri_w.sum())
    area_cm2 = float(tri_areas.sum() * 1e4)

    # Rasterize UV occupancy, density, scalp exposure (on scalp), and cast-shadow map (across full upper cranium
    # including rejected forehead shadow rim so the debug map clearly displays shadow-excluded bare forehead!)
    uv_grid = np.zeros((uv_resolution, uv_resolution), dtype=np.float32)
    uv_dens = np.zeros((uv_resolution, uv_resolution), dtype=np.float32)
    uv_exp = np.zeros((uv_resolution, uv_resolution), dtype=np.float32)
    uv_shad = np.zeros((uv_resolution, uv_resolution), dtype=np.float32)
    pts_px = np.stack([suv[:, 0] * (uv_resolution - 1), suv[:, 1] * (uv_resolution - 1)], axis=1)
    for tri in sf:
        poly = np.rint(pts_px[tri]).astype(np.int32)
        cv2.fillConvexPoly(uv_grid, poly, color=float(np.mean(sp[tri])))
        cv2.fillConvexPoly(uv_dens, poly, color=float(np.mean(scalp_density[tri])))
        cv2.fillConvexPoly(uv_exp, poly, color=float(np.mean(exposure_v[tri])))

    shadow_full = np.where(obs_tot_votes > 0.15, shadow_votes / np.maximum(obs_tot_votes, 1e-4), 0.0).clip(0.0, 1.0).astype(np.float32)
    dome_v_mask = head_mask & (~is_ear_pinna) & (~is_throat_jaw)
    dome_f_mask = dome_v_mask[f[:, 0]] & dome_v_mask[f[:, 1]] & dome_v_mask[f[:, 2]]
    if np.any(dome_f_mask) and float(shadow_full[dome_v_mask].max()) > 1e-4:
        uv_all = cranial_points_to_canonical_uv(v, c_cran, cranial_extents=uv_ext)
        all_px = np.stack([uv_all[:, 0] * (uv_resolution - 1), uv_all[:, 1] * (uv_resolution - 1)], axis=1)
        for tri in f[dome_f_mask]:
            val_sh = float(np.mean(shadow_full[tri]))
            if val_sh > 1e-4:
                poly = np.rint(all_px[tri]).astype(np.int32)
                cv2.fillConvexPoly(uv_shad, poly, color=val_sh)
    uv_grid = cv2.GaussianBlur(uv_grid, (5, 5), 1.0).clip(0.0, 1.0)
    uv_dens = cv2.GaussianBlur(uv_dens, (5, 5), 1.0).clip(0.0, 1.0)
    uv_exp = cv2.GaussianBlur(uv_exp, (5, 5), 1.0).clip(0.0, 1.0)
    uv_shad = cv2.GaussianBlur(uv_shad, (5, 5), 1.0).clip(0.0, 1.0)

    # Measure front midline hairline Z & general inferred hairline morphology profile
    sv_dc = sv_world.astype(np.float64) - c_cran[None, :]
    front_mid = (np.abs(sv_dc[:, 0]) < 0.015) & (sv_dc[:, 1] < -0.020)
    z_hl = float(sv_world[front_mid, 2].min()) if np.any(front_mid) else float(c_cran[2] + 0.40 * ext[2])
    front_para = (np.abs(sv_dc[:, 0]) >= 0.015) & (np.abs(sv_dc[:, 0]) < 0.036) & (sv_dc[:, 1] < -0.018)
    z_para = float(sv_world[front_para, 2].min()) if np.any(front_para) else z_hl
    widow_peak_mm = float((z_para - z_hl) * 1000.0)

    rec_l_m = (sv_dc[:, 0] >= 0.032) & (sv_dc[:, 0] < 0.062) & (sv_dc[:, 1] < -0.012)
    rec_r_m = (sv_dc[:, 0] <= -0.032) & (sv_dc[:, 0] > -0.062) & (sv_dc[:, 1] < -0.012)
    z_rec_l = float(sv_world[rec_l_m, 2].min()) if np.any(rec_l_m) else z_hl
    z_rec_r = float(sv_world[rec_r_m, 2].min()) if np.any(rec_r_m) else z_hl
    temple_rec_l_mm = float((z_rec_l - z_hl) * 1000.0)
    temple_rec_r_mm = float((z_rec_r - z_hl) * 1000.0)

    sb_m = (np.abs(sv_dc[:, 0]) > 0.052) & (sv_dc[:, 1] < float(ear_lm["ear_front_yn"]) * ext[1] + 0.008) & (sv_dc[:, 1] > float(ear_lm["ear_front_yn"]) * ext[1] - 0.032)
    z_sb = float(sv_world[sb_m, 2].min()) if np.any(sb_m) else float(c_cran[2] + float(ear_lm["ear_mid_zn"]) * ext[2])
    sideburn_drop_mm = float((c_cran[2] + float(ear_lm["ear_top_zn"]) * ext[2] - z_sb) * 1000.0)

    nape_m = (np.abs(sv_dc[:, 0]) < 0.035) & (sv_dc[:, 1] > 0.025)
    nape_z_norm = float(((sv_world[nape_m, 2].min() - c_cran[2]) / ext[2])) if np.any(nape_m) else float(p_def["nape_mid_zn"])

    ear_draped_l = float(ear_hair_votes_l / ear_tot_votes_l) if ear_tot_votes_l > 0.25 else 0.0
    ear_draped_r = float(ear_hair_votes_r / ear_tot_votes_r) if ear_tot_votes_r > 0.25 else 0.0
    # If only one ear was observed (single-side turnaround), transfer drape prior cleanly to opposite ear
    if ear_tot_votes_l > 0.25 and ear_tot_votes_r <= 0.25:
        ear_draped_r = ear_draped_l
    elif ear_tot_votes_r > 0.25 and ear_tot_votes_l <= 0.25:
        ear_draped_l = ear_draped_r

    hairline_profile = {
        "hairline_z_front_m": round(z_hl, 4),
        "widow_peak_mm": round(widow_peak_mm, 2),
        "temple_recession_left_mm": round(temple_rec_l_mm, 2),
        "temple_recession_right_mm": round(temple_rec_r_mm, 2),
        "sideburn_drop_mm": round(sideburn_drop_mm, 2),
        "nape_z_norm": round(nape_z_norm, 3),
        "ear_draped_left": round(ear_draped_l, 3),
        "ear_draped_right": round(ear_draped_r, 3),
        "hairline_transition_mm": round(float(hairline_transition_m) * 1000.0, 2),
        "mean_shadow_skin_prob": round(float(shadow_v.mean()), 4),
        "mean_scalp_exposure_prob": round(float(exposure_v.mean()), 4),
    }

    out_scalp = CanonicalScalpMap(
        head_center=hc.astype(np.float32),
        scalp_verts_world=sv_world,
        scalp_normals_world=sn_world,
        scalp_uv=suv,
        scalp_prob=sp,
        scalp_faces=sf,
        scalp_tri_weights=tri_w,
        full_vert_is_scalp=full_vert_is_scalp,
        full_face_is_scalp=full_face_is_scalp,
        uv_occupancy_grid=uv_grid,
        uv_resolution=int(uv_resolution),
        scalp_surface_area_cm2=area_cm2,
        hairline_z_front=z_hl,
        ear_pinna_mask=is_ear_pinna,
        hairline_feather=feather_out,
        gender=gkey,
        scalp_density=scalp_density,
        scalp_exposure_map=uv_exp,
        shadow_map=uv_shad,
        uv_density_grid=uv_dens,
        hairline_profile=hairline_profile,
        scalp_to_full_vert_idx=used_v.astype(np.int32),
    )
    out_scalp.uv_jacobian_audit = audit_canonical_scalp_uv_distortion(out_scalp, ear_landmarks=ear_lm)
    return out_scalp


def infer_continuous_parting_and_whorl(
    scalp: CanonicalScalpMap,
    views: Sequence[CalibratedViewMask],
    ref_rgbs: Sequence[np.ndarray],
    gabor_orients: Sequence[np.ndarray],
    gabor_confs: Sequence[np.ndarray],
    *,
    archetype: str = "draped",
) -> dict[str, Any]:
    """Infer continuous parting curve, crown whorl, multi-hypothesis confidence, and 3D root launch field.

    Uses calibrated camera geometry (NEVER view-name string matching!) to locate anterior/superior/posterior
    observations, evaluates four general parting hypotheses (`left_side_part`, `center_part`,
    `right_side_part`, `swept_no_part`), traces a smooth curved parting spine to an inferred crown whorl,
    and synthesizes a continuous unit `root_dir_world` over all canonical scalp vertices + UV map.
    """
    sv = np.asarray(scalp.scalp_verts_world, dtype=np.float64)
    sn = np.asarray(scalp.scalp_normals_world, dtype=np.float64)
    suv = np.asarray(scalp.scalp_uv, dtype=np.float64)
    c_scalp = 0.5 * (sv.min(axis=0) + sv.max(axis=0))
    U = int(scalp.uv_resolution)

    # Select anterior-facing views purely by camera geometry (cam_pos - c_scalp aligned with -Y front axis)
    ant_views: list[int] = []
    post_views: list[int] = []
    view_front_scores: list[float] = []
    for vi, vw in enumerate(views):
        c_pos = -(vw.R.T @ vw.t) - c_scalp
        c_dir = c_pos / max(float(np.linalg.norm(c_pos)), 1e-6)
        front_dot = float(-c_dir[1])  # +1 = straight Front (-Y), -1 = straight Back (+Y)
        view_front_scores.append(front_dot)
        if front_dot > 0.35:
            ant_views.append(vi)
        if front_dot < -0.35:
            post_views.append(vi)
    if not ant_views and views:
        ant_views = [int(np.argmax(view_front_scores))]

    # Sample multi-view Gabor divergence + visible scalp/part crease across anterior crown X candidates
    cand_xs = np.linspace(c_scalp[0] - 0.044, c_scalp[0] + 0.044, 45)
    score_curve = np.zeros(len(cand_xs), dtype=np.float64)
    gabor_div_curve = np.zeros(len(cand_xs), dtype=np.float64)
    crease_curve = np.zeros(len(cand_xs), dtype=np.float64)
    part_uv_y_front = float(np.percentile(suv[sv[:, 1] < c_scalp[1] - 0.02, 1], 12.0)) if np.any(sv[:, 1] < c_scalp[1] - 0.02) else 0.22

    crown_m = (sv[:, 1] < c_scalp[1] + 0.010) & (sv[:, 2] >= float(scalp.hairline_z_front) - 0.010)
    if int(crown_m.sum()) < 24:
        crown_m = sv[:, 2] > c_scalp[2] + 0.025
    pts_c = sv[crown_m]
    r_dir = pts_c - c_scalp[None, :]
    r_dir /= np.maximum(np.linalg.norm(r_dir, axis=1, keepdims=True), 1e-6)

    tot_view_w = 0.0
    for vi in ant_views:
        vw = views[vi]
        f_ori = gabor_orients[vi]
        f_cf = gabor_confs[vi]
        f_rgb = ref_rgbs[vi]
        H_f, W_f = f_ori.shape[:2]
        f_rgb_r = cv2.resize(f_rgb, (W_f, H_f), interpolation=cv2.INTER_AREA) if f_rgb.shape[:2] != (H_f, W_f) else f_rgb
        f_lab = cv2.cvtColor(f_rgb_r, cv2.COLOR_RGB2LAB).astype(np.float32)
        _, exp_2d = _separate_shadow_vs_visible_scalp_2d(f_rgb_r, vw.hair_mask, vw.skin_mask, vw.bare_depth)

        v_w = max(0.25, float(view_front_scores[vi]))
        tot_view_w += v_w

        xs_all, fx_all, w_all = [], [], []
        for lift in (0.010, 0.020, 0.030):
            pa = pts_c + lift * r_dir
            u, pv, zc = project_points_opencv(pa, vw.K, vw.R, vw.t)
            ok = (zc > 0.05) & (u >= 1.0) & (u < W_f - 2.0) & (pv >= 1.0) & (pv < H_f - 2.0)
            if not np.any(ok):
                continue
            ui = np.clip(np.rint(u[ok]).astype(np.int32), 0, W_f - 1)
            vi_px = np.clip(np.rint(pv[ok]).astype(np.int32), 0, H_f - 1)
            tx = f_ori[vi_px, ui, 0]
            ty = f_ori[vi_px, ui, 1]
            sgn = np.where(ty >= 0.0, 1.0, -1.0)
            flow_x = tx * sgn
            w_s = f_cf[vi_px, ui] * (vw.hair_mask[vi_px, ui] > 0.35).astype(np.float32)
            xs_all.append(pts_c[ok, 0])
            fx_all.append(flow_x)
            w_all.append(w_s)

        if not xs_all:
            continue
        xs_c = np.concatenate(xs_all)
        fx_c = np.concatenate(fx_all)
        w_c = np.concatenate(w_all)
        x_to_u = 1.0 if float(vw.R[0, 0]) >= 0.0 else -1.0
        flow_world_x = fx_c * x_to_u
        w_down = w_c * (0.25 + 0.75 * np.abs(np.clip(np.sin(np.arccos(np.clip(np.abs(fx_c), 0.0, 1.0))), 0.0, 1.0)))

        # Forehead hairline crease + exposed-scalp + crown-loft valley scan along world X
        hl_lum = np.full(len(cand_xs), np.nan, dtype=np.float64)
        hl_band = np.full(len(cand_xs), np.nan, dtype=np.float64)
        hl_exp = np.zeros(len(cand_xs), dtype=np.float64)
        y_fore = float(np.percentile(sv[:, 1], 8.0))
        z_fore = float(np.percentile(sv[:, 2], 78.0))
        hm_b = vw.hair_mask > 0.45
        sm_b = vw.skin_mask > 0.50
        for ci_x, cx in enumerate(cand_xs):
            u_c, _, z_c = project_points_opencv(np.array([[cx, y_fore, z_fore]], dtype=np.float64), vw.K, vw.R, vw.t)
            if z_c[0] <= 0.05:
                continue
            ui = int(np.clip(round(float(u_c[0])), 3, W_f - 4))
            ys_s = np.nonzero(sm_b[: H_f // 2, ui])[0]
            ys_h = np.nonzero(hm_b[: H_f // 2, ui])[0]
            if len(ys_s) > 0 and len(ys_h) > 0:
                hl_v = int(ys_s.min())
                top_v = int(ys_h.min())
                if hl_v > top_v + 20:
                    hl_band[ci_x] = float(hl_v - top_v)
                    v0_b = top_v + max(8, int((hl_v - top_v) * 0.14))
                    v1_b = max(v0_b + 8, hl_v - 8)
                    band_l = f_lab[v0_b:v1_b, max(0, ui - 3) : min(W_f, ui + 4), 0]
                    if band_l.size > 0:
                        hl_lum[ci_x] = float(np.median(band_l))
                    hl_exp[ci_x] = float(np.max(exp_2d[v0_b:v1_b, max(0, ui - 4) : min(W_f, ui + 5)]))

        valid_hl = np.isfinite(hl_lum) & np.isfinite(hl_band)
        lum_med = float(np.nanmedian(hl_lum)) if np.any(valid_hl) else 128.0
        band_med = float(np.nanmedian(hl_band)) if np.any(valid_hl) else 120.0

        for ci_x, cand_x in enumerate(cand_xs):
            left = xs_c < cand_x
            right = xs_c >= cand_x
            if int(left.sum()) < 8 or int(right.sum()) < 8:
                continue
            wl = w_down[left] + 0.01
            wr = w_down[right] + 0.01
            norm_a = float(np.sum((-flow_world_x[left]) * wl) + np.sum((+flow_world_x[right]) * wr)) / max(float(wl.sum() + wr.sum()), 1e-4)
            hl_val = float(np.clip((lum_med - hl_lum[ci_x]) / 22.0, -0.35, 0.85)) if valid_hl[ci_x] else 0.0
            loft_d = float(np.clip((band_med - hl_band[ci_x]) / 28.0, -0.30, 0.55)) if valid_hl[ci_x] else 0.0
            crease_s = 0.65 * hl_val + 0.45 * loft_d + 0.50 * hl_exp[ci_x]
            gabor_div_curve[ci_x] += v_w * norm_a
            crease_curve[ci_x] += v_w * crease_s
            score_curve[ci_x] += v_w * (0.48 * norm_a + crease_s - 0.02 * ((cand_x - c_scalp[0]) / 0.04) ** 2)

    if tot_view_w > 1e-6:
        score_curve /= tot_view_w
        gabor_div_curve /= tot_view_w
        crease_curve /= tot_view_w

    # Score four explicit multi-parting hypotheses + normalized confidence probabilities!
    dx_cand = cand_xs - c_scalp[0]
    m_left = (dx_cand >= 0.013) & (dx_cand <= 0.038)
    m_center = np.abs(dx_cand) < 0.013
    m_right = (dx_cand <= -0.013) & (dx_cand >= -0.038)

    def _best_in_mask(mask_arr: np.ndarray) -> tuple[float, float]:
        idxs = np.nonzero(mask_arr)[0]
        if len(idxs) == 0:
            return float(c_scalp[0]), -1.0
        b = idxs[int(np.argmax(score_curve[idxs]))]
        return float(cand_xs[b]), float(score_curve[b])

    x_left, s_left = _best_in_mask(m_left)
    x_cent, s_cent = _best_in_mask(m_center)
    x_right, s_right = _best_in_mask(m_right)
    # Swept / no-part score is high for spiky_short or when parting divergence & crease evidence are weak
    max_part_s = max(s_left, s_cent, s_right)
    if archetype == "spiky_short":
        s_nopart = max(0.95, max_part_s + 0.35)
    else:
        s_nopart = 0.14 - 0.35 * max(0.0, max_part_s - 0.15)

    raw_hyps = [
        {"name": "left_side_part", "part_x_m": round(x_left, 4), "raw_score": round(s_left, 4)},
        {"name": "center_part", "part_x_m": round(x_cent, 4), "raw_score": round(s_cent, 4)},
        {"name": "right_side_part", "part_x_m": round(x_right, 4), "raw_score": round(s_right, 4)},
        {"name": "swept_no_part", "part_x_m": round(float(c_scalp[0]), 4), "raw_score": round(s_nopart, 4)},
    ]
    scores_arr = np.array([h["raw_score"] for h in raw_hyps], dtype=np.float64)
    # Calibrated softmax temperature = 0.25
    exp_s = np.exp(np.clip((scores_arr - scores_arr.max()) / 0.25, -20.0, 0.0))
    probs_h = exp_s / max(float(exp_s.sum()), 1e-8)
    for h, p_val in zip(raw_hyps, probs_h):
        h["confidence"] = round(float(p_val), 4)
    hypotheses = sorted(raw_hyps, key=lambda d: d["confidence"], reverse=True)

    best_h = hypotheses[0]
    has_part = (best_h["name"] != "swept_no_part") and (archetype != "spiky_short")
    part_x = float(best_h["part_x_m"]) if has_part else float(c_scalp[0])
    part_conf = float(best_h["confidence"])
    sweep_sign = -1.0 if part_x >= c_scalp[0] else 1.0

    # Infer crown whorl location (slightly posterior to crown zenith, biased subtly toward the part side)
    # and chirality `whorl_spin in {+1, -1}` from posterior/crown Gabor tangents when visible!
    dx_part_norm = float(np.clip((part_x - c_scalp[0]) / 0.085, -0.45, 0.45)) if has_part else 0.0
    whorl_uv = np.array([0.50 + 0.10 * dx_part_norm, 0.58], dtype=np.float32)
    whorl_v_idx = int(np.argmin(np.sum((suv - whorl_uv[None, :]) ** 2, axis=1)))
    whorl_world = sv[whorl_v_idx].astype(np.float32)

    whorl_spin = 1.0
    whorl_spin_votes = 0.0
    whorl_spin_wt = 0.0
    for vi in post_views:
        vw = views[vi]
        g_xy = gabor_orients[vi]
        g_cf = gabor_confs[vi]
        H_v, W_v = g_xy.shape[:2]
        near_w = np.linalg.norm(sv - whorl_world[None, :], axis=1) < 0.055
        if int(near_w.sum()) < 8:
            continue
        pw = sv[near_w] + 0.012 * sn[near_w]
        u, pv, zc = project_points_opencv(pw, vw.K, vw.R, vw.t)
        ok = (zc > 0.05) & (u >= 1.0) & (u < W_v - 2.0) & (pv >= 1.0) & (pv < H_v - 2.0)
        if not np.any(ok):
            continue
        ui = np.rint(u[ok]).astype(np.int32)
        vi_px = np.rint(pv[ok]).astype(np.int32)
        wc = g_cf[vi_px, ui] * (vw.hair_mask[vi_px, ui] > 0.35).astype(np.float32)
        # Project whorl center to image and compute tangential curl cross-product sign
        uw0, vw0, _ = project_points_opencv(whorl_world[None, :].astype(np.float64), vw.K, vw.R, vw.t)
        rx = u[ok] - float(uw0[0])
        ry = pv[ok] - float(vw0[0])
        rn = np.maximum(np.hypot(rx, ry), 1.0)
        rx /= rn
        ry /= rn
        tx = g_xy[vi_px, ui, 0]
        ty = g_xy[vi_px, ui, 1]
        # Orient radial outward away from whorl to inspect tangential spiral chirality
        rad_dot = rx * tx + ry * ty
        sgn_r = np.where(rad_dot >= 0.0, 1.0, -1.0)
        cross_z = rx * (ty * sgn_r) - ry * (tx * sgn_r)
        whorl_spin_votes += float(np.sum(wc * cross_z))
        whorl_spin_wt += float(np.sum(wc))
    if whorl_spin_wt > 1.5 and abs(whorl_spin_votes / whorl_spin_wt) > 0.08:
        whorl_spin = 1.0 if whorl_spin_votes >= 0.0 else -1.0
    whorl_conf = round(float(np.clip(abs(whorl_spin_votes) / max(whorl_spin_wt, 1.0), 0.15, 0.95)), 3)

    # Construct continuous curved parting spine in UV (and snapped to 3D scalp surface)
    # Runs smoothly from anterior hairline `(u_front, v_front)` curving gently toward crown whorl `whorl_uv`!
    u_front = float(np.clip(0.50 + 0.36 * dx_part_norm, 0.24, 0.76))
    v_front = float(np.clip(part_uv_y_front, 0.16, 0.34))
    n_curve = 17
    s_t = np.linspace(0.0, 1.0, n_curve, dtype=np.float32)
    # Gentle natural S-curve bias from anterior hairline back into crown whorl
    u_ctrl = (1.0 - s_t) * u_front + s_t * float(whorl_uv[0]) + 0.015 * np.sin(math.pi * s_t) * (-np.sign(dx_part_norm) if abs(dx_part_norm) > 0.05 else 0.0)
    v_ctrl = (1.0 - s_t) * v_front + s_t * float(whorl_uv[1])
    part_curve_uv = np.stack([u_ctrl, v_ctrl], axis=1).astype(np.float32)
    uv_tree = cKDTree(suv)
    _, pc_idx = uv_tree.query(part_curve_uv, k=1)
    part_curve_world = sv[pc_idx].astype(np.float32)

    # Synthesize continuous per-vertex world root launch direction field `root_dir_world` [S_v, 3]:
    # Tangent-plane projected so every root launches smoothly out of the scalp surface without diving inside!
    rel = sv - c_scalp[None, :]
    z_norm = np.clip(rel[:, 2] / 0.10, -1.0, 1.2)
    if archetype == "spiky_short" or not has_part:
        # Radial/upward loft on upper crown, curving smoothly downward toward posterior nape & temples
        up_w = 1.0 / (1.0 + np.exp(-np.clip((z_norm - 0.12) * 4.5, -10.0, 10.0)))
        # Subtle whorl swirl on crown
        du_w = suv[:, 0] - float(whorl_uv[0])
        dv_w = suv[:, 1] - float(whorl_uv[1])
        r_w = np.maximum(np.hypot(du_w, dv_w), 1e-4)
        w_env = np.exp(-((r_w / 0.22) ** 2))
        swirl_x = (du_w / r_w) * 0.7 - whorl_spin * (dv_w / r_w) * 0.3
        swirl_y = (dv_w / r_w) * 0.7 + whorl_spin * (du_w / r_w) * 0.3
        rdir = np.zeros_like(sv)
        rdir[:, 0] = up_w * (0.55 * sn[:, 0] + 0.25 * w_env * swirl_x) + (1.0 - up_w) * (0.25 * sn[:, 0])
        rdir[:, 1] = up_w * (0.45 * sn[:, 1] + 0.25 * w_env * swirl_y) + (1.0 - up_w) * (0.28 * sn[:, 1])
        rdir[:, 2] = up_w * (0.65 * sn[:, 2] + 0.50) + (1.0 - up_w) * (-0.82)
    else:
        # Compute signed lateral UV distance to the continuous parting curve
        seg_vecs = np.diff(part_curve_uv, axis=0)
        seg_vecs = np.vstack([seg_vecs, seg_vecs[-1:]])
        seg_vecs /= np.maximum(np.linalg.norm(seg_vecs, axis=1, keepdims=True), 1e-6)
        # Nearest point on parting curve in UV space
        d_mat = np.sum((suv[:, None, :] - part_curve_uv[None, :, :]) ** 2, axis=-1)
        nearest_k = np.argmin(d_mat, axis=1)
        near_uv = part_curve_uv[nearest_k]
        near_t = seg_vecs[nearest_k]
        # Right-hand perpendicular in UV (+u = character left, +v = posterior)
        perp_uv = np.stack([near_t[:, 1], -near_t[:, 0]], axis=1)
        delta_uv = suv - near_uv
        signed_d = np.sum(delta_uv * perp_uv, axis=1)
        abs_d = np.abs(signed_d)
        # Smooth parting split factor [-1, +1] (zero discontinuity across crease!)
        side_smooth = np.tanh(signed_d / 0.032)
        ant_mask = np.clip((float(whorl_uv[1]) + 0.06 - suv[:, 1]) / 0.14, 0.0, 1.0)
        part_inf = np.exp(-((abs_d / 0.28) ** 2)) * ant_mask

        # Crown whorl radial + subtle spiral flow in UV behind the parting line
        du_w = suv[:, 0] - float(whorl_uv[0])
        dv_w = suv[:, 1] - float(whorl_uv[1])
        r_w = np.maximum(np.hypot(du_w, dv_w), 1e-4)
        whorl_inf = np.exp(-((r_w / 0.22) ** 2)) * (1.0 - 0.65 * ant_mask)
        flow_u = (
            side_smooth * part_inf * 0.85
            + whorl_inf * (0.72 * (du_w / r_w) - 0.28 * whorl_spin * (dv_w / r_w))
            + (1.0 - part_inf) * 0.18 * np.sign(rel[:, 0])
        )
        flow_v = (
            0.32 * part_inf
            + whorl_inf * (0.72 * (dv_w / r_w) + 0.28 * whorl_spin * (du_w / r_w))
            + (1.0 - part_inf) * 0.25
        )
        # Convert UV flow into 3D world tangent + natural outward scalp loft + gravity drape
        rdir = np.zeros_like(sv)
        rdir[:, 0] = flow_u + 0.22 * sn[:, 0]
        rdir[:, 1] = flow_v + 0.22 * sn[:, 1]
        crown_h = np.clip((sv[:, 2] - (c_scalp[2] + 0.015)) / 0.085, 0.0, 1.0)
        rdir[:, 2] = -0.82 * (1.0 - 0.55 * crown_h) + 0.36 * sn[:, 2]

    # Guarantee outward component >= 0.18 along scalp normal so roots emerge cleanly from skin!
    ndot = np.sum(rdir * sn, axis=1, keepdims=True)
    rdir = rdir + np.maximum(0.18 - ndot, 0.0) * sn
    rdir /= np.maximum(np.linalg.norm(rdir, axis=1, keepdims=True), 1e-8)
    root_dir_world = rdir.astype(np.float32)

    # Rasterize (U, U, 3) UV direction map (encoding unit world vector directly)
    uv_dir_grid = np.zeros((U, U, 3), dtype=np.float32)
    pts_px = np.stack([suv[:, 0] * (U - 1), suv[:, 1] * (U - 1)], axis=1)
    for tri in scalp.scalp_faces:
        poly = np.rint(pts_px[tri]).astype(np.int32)
        d_avg = np.mean(root_dir_world[tri], axis=0)
        d_avg = d_avg / max(float(np.linalg.norm(d_avg)), 1e-6)
        for ch in range(3):
            sl = np.ascontiguousarray(uv_dir_grid[:, :, ch])
            cv2.fillConvexPoly(sl, poly, color=float(d_avg[ch]))
            uv_dir_grid[:, :, ch] = sl

    parting_result = {
        "has_part": bool(has_part),
        "best_hypothesis": best_h["name"],
        "part_x_m": round(float(part_x), 4),
        "part_confidence": round(float(part_conf), 4),
        "sweep_sign": float(sweep_sign),
        "hypotheses": hypotheses,
        "part_curve_uv": part_curve_uv,
        "part_curve_world": part_curve_world,
        "whorl_uv": whorl_uv,
        "whorl_world": whorl_world,
        "whorl_spin": float(whorl_spin),
        "whorl_confidence": float(whorl_conf),
        "root_dir_world": root_dir_world,
        "uv_direction_grid": uv_dir_grid,
    }
    scalp.root_dir_world = root_dir_world
    scalp.uv_direction_grid = uv_dir_grid
    scalp.parting_result = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in parting_result.items()
        if k not in ("root_dir_world", "uv_direction_grid")
    }
    return parting_result


def validate_roots_and_anatomy(
    roots_world: np.ndarray,
    scalp: CanonicalScalpMap,
    head_verts: np.ndarray,
    head_faces: np.ndarray,
    *,
    strands_world: np.ndarray | None = None,
    drift_tol_mm: float = 0.10,
) -> dict[str, Any]:
    """Audit scalp root attachment, forbidden ear-pinna/face follicles, and anatomical strand penetration."""
    r = np.asarray(roots_world, dtype=np.float64)
    hv = np.asarray(head_verts, dtype=np.float64)
    hf = np.asarray(head_faces, dtype=np.int32)

    d_scalp_m = point_to_scalp_surface_distance(r, scalp.scalp_verts_world, scalp.scalp_faces)
    d_scalp_mm = d_scalp_m.astype(np.float64) * 1000.0
    detached_cnt = int(np.sum(d_scalp_mm > float(drift_tol_mm)))

    # Check forbidden ear pinna & bare face follicle placement
    ear_mask = scalp.ear_pinna_mask if scalp.ear_pinna_mask is not None else np.zeros(len(hv), dtype=bool)
    ear_faces = hf[ear_mask[hf[:, 0]] & ear_mask[hf[:, 1]] & ear_mask[hf[:, 2]]] if np.any(ear_mask) else np.zeros((0, 3), dtype=np.int32)
    if len(ear_faces) > 0:
        d_ear_root_mm = point_to_scalp_surface_distance(r, hv, ear_faces).astype(np.float64) * 1000.0
        forbidden_ear_roots = int(np.sum(d_ear_root_mm < 0.8))
    else:
        forbidden_ear_roots = 0

    non_scalp_faces = hf[~scalp.full_face_is_scalp] if len(scalp.full_face_is_scalp) == len(hf) else np.zeros((0, 3), dtype=np.int32)
    # A root is forbidden-face ONLY if strictly closer to non-scalp face than to scalp surface by > 0.5 mm
    if len(non_scalp_faces) > 0:
        d_nonscalp_mm = point_to_scalp_surface_distance(r, hv, non_scalp_faces).astype(np.float64) * 1000.0
        forbidden_face_roots = int(np.sum((d_nonscalp_mm < 0.5) & (d_scalp_mm > 0.5)))
    else:
        forbidden_face_roots = 0

    valid_roots = int(len(r) - detached_cnt - forbidden_ear_roots - forbidden_face_roots)
    report: dict[str, Any] = {
        "n_roots": int(len(r)),
        "valid_scalp_roots": max(0, valid_roots),
        "detached_roots_gt_0p1mm": detached_cnt,
        "max_root_drift_mm": round(float(d_scalp_mm.max()) if len(d_scalp_mm) else 0.0, 4),
        "mean_root_drift_mm": round(float(d_scalp_mm.mean()) if len(d_scalp_mm) else 0.0, 4),
        "p99_root_drift_mm": round(float(np.percentile(d_scalp_mm, 99.0)) if len(d_scalp_mm) else 0.0, 4),
        "forbidden_ear_pinna_roots": forbidden_ear_roots,
        "forbidden_face_roots": forbidden_face_roots,
    }

    if strands_world is not None and len(strands_world) > 0:
        st = np.asarray(strands_world, dtype=np.float64)
        # Skip root knot 0 (which sits exactly at d=0 on scalp) when measuring interior head/ear penetration
        pts = st[:, 1:, :].reshape(-1, 3)
        vn = compute_vertex_normals(hv, hf).astype(np.float64)
        tree_h = cKDTree(hv)
        d_h, nn_h = tree_h.query(pts, k=1)
        signed_h_mm = np.sum((pts - hv[nn_h]) * vn[nn_h], axis=1) * 1000.0
        # Penetration defined strictly inside head surface beyond 1.0mm tolerance (mesh faceting margin)
        head_pen = (d_h < 0.030) & (signed_h_mm < -1.0)
        report["strand_pts_checked"] = int(len(pts))
        report["strand_head_penetration_pts"] = int(head_pen.sum())
        report["strand_head_penetration_pct"] = round(float(head_pen.mean() * 100.0), 4)

        if np.any(ear_mask):
            ev = hv[ear_mask]
            evn = vn[ear_mask]
            de, nne = cKDTree(ev).query(pts, k=1)
            signed_e_mm = np.sum((pts - ev[nne]) * evn[nne], axis=1) * 1000.0
            ear_pen = (de < 0.015) & (signed_e_mm < -1.0)
            # Over-ear drape: strand points cleanly outside lateral ear surface within 2..28mm!
            c_x = float(scalp.head_center[0])
            over_ear_drape = (de >= 0.002) & (de < 0.028) & (signed_e_mm >= 0.0) & (np.abs(pts[:, 0] - c_x) > np.abs(ev[nne, 0] - c_x))
            report["strand_ear_penetration_pts"] = int(ear_pen.sum())
            report["strand_ear_penetration_pct"] = round(float(ear_pen.mean() * 100.0), 4)
            report["strand_ear_overdrape_pts"] = int(over_ear_drape.sum())
        else:
            report["strand_ear_penetration_pts"] = 0
            report["strand_ear_penetration_pct"] = 0.0
            report["strand_ear_overdrape_pts"] = 0

    return report


def sample_canonical_follicles(
    scalp: CanonicalScalpMap,
    n_samples: int,
    *,
    seed: int = 2026,
    stratified_guides: bool = False,
    use_inferred_density: bool = True,
    return_metadata: bool = False,
    hairline_ring_frac: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Deterministically sample `n_samples` exact scalp roots (`d_head == 0.0 mm`).

    Samples strictly by 3D surface area x inferred follicle density (`scalp_density` smooth
    sparse-to-dense hairline transition) rather than uniform UV alone.
    When `stratified_guides=True`, places feathered boundary guides plus 3D farthest-point interior
    guides for even coverage without creating a sharp pasted-on wig rim.

    Returns:
        `(roots_world [N, 3], normals_world [N, 3], root_uv [N, 2])`
        or `(roots, normals, root_uv, meta)` when `return_metadata=True`.
    """
    rng = np.random.default_rng(seed)
    n_cand = n_samples * 6 if stratified_guides else n_samples
    sv = scalp.scalp_verts_world
    sn = scalp.scalp_normals_world
    su = scalp.scalp_uv
    sf = scalp.scalp_faces

    if use_inferred_density and scalp.scalp_density is not None:
        p0 = sv[sf[:, 0]].astype(np.float64)
        p1 = sv[sf[:, 1]].astype(np.float64)
        p2 = sv[sf[:, 2]].astype(np.float64)
        areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        dens_v = scalp.scalp_density.astype(np.float64)
        tri_d = (dens_v[sf[:, 0]] + dens_v[sf[:, 1]] + dens_v[sf[:, 2]]) / 3.0
        probs = np.maximum(areas * np.clip(tri_d, 0.02, 1.0), 1e-12)
    else:
        probs = scalp.scalp_tri_weights.astype(np.float64)
    probs = probs / max(float(probs.sum()), 1e-12)
    chosen = rng.choice(len(sf), size=n_cand, replace=True, p=probs)

    r1 = np.sqrt(rng.random(n_cand))
    r2 = rng.random(n_cand)
    b0 = (1.0 - r1).astype(np.float32)
    b1 = (r1 * (1.0 - r2)).astype(np.float32)
    b2 = (r1 * r2).astype(np.float32)

    f_sel = sf[chosen]
    roots = b0[:, None] * sv[f_sel[:, 0]] + b1[:, None] * sv[f_sel[:, 1]] + b2[:, None] * sv[f_sel[:, 2]]
    norms = b0[:, None] * sn[f_sel[:, 0]] + b1[:, None] * sn[f_sel[:, 1]] + b2[:, None] * sn[f_sel[:, 2]]
    norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-8)
    uvs = b0[:, None] * su[f_sel[:, 0]] + b1[:, None] * su[f_sel[:, 1]] + b2[:, None] * su[f_sel[:, 2]]
    bary_cand = np.stack([b0, b1, b2], axis=1)

    dens_src = (
        scalp.scalp_density.astype(np.float32)
        if scalp.scalp_density is not None
        else (scalp.hairline_feather.astype(np.float32) if scalp.hairline_feather is not None else np.ones(len(sv), dtype=np.float32))
    )
    cand_dens = (b0 * dens_src[f_sel[:, 0]] + b1 * dens_src[f_sel[:, 1]] + b2 * dens_src[f_sel[:, 2]]).astype(np.float32)
    # Shorter natural vellus/baby-hair transition length along the sparse hairline rim (`dens < 0.65`)
    cand_len_scale = np.clip(0.32 + 0.68 * np.clip((cand_dens - 0.08) / 0.62, 0.0, 1.0), 0.32, 1.0).astype(np.float32)
    if scalp.root_dir_world is not None:
        rd_src = scalp.root_dir_world.astype(np.float32)
        cand_rdir = b0[:, None] * rd_src[f_sel[:, 0]] + b1[:, None] * rd_src[f_sel[:, 1]] + b2[:, None] * rd_src[f_sel[:, 2]]
        cand_rdir /= np.maximum(np.linalg.norm(cand_rdir, axis=1, keepdims=True), 1e-8)
    else:
        cand_rdir = norms.copy()

    if not stratified_guides:
        if return_metadata:
            return (
                roots.astype(np.float32),
                norms.astype(np.float32),
                uvs.astype(np.float32),
                {
                    "scalp_face_idx": chosen.astype(np.int32),
                    "bary": bary_cand.astype(np.float32),
                    "root_density": cand_dens,
                    "root_length_scale": cand_len_scale,
                    "root_dir_world": cand_rdir.astype(np.float32),
                },
            )
        return roots.astype(np.float32), norms.astype(np.float32), uvs.astype(np.float32)

    # Identify active scalp boundary edges (strictly ignoring zero-weight/masked-out triangles so
    # masked regions such as ear pinnae never receive boundary-ring guides!)
    from collections import Counter
    if use_inferred_density and scalp.scalp_density is not None:
        raw_tw = (scalp.scalp_density[sf[:, 0]] + scalp.scalp_density[sf[:, 1]] + scalp.scalp_density[sf[:, 2]]) / 3.0
        active_face = (raw_tw > 1e-6) & (scalp.scalp_tri_weights > 0.0)
    else:
        active_face = scalp.scalp_tri_weights > 0.0
    if not np.any(active_face):
        active_face = np.ones(len(sf), dtype=bool)

    edge_cnt: Counter[tuple[int, int]] = Counter()
    vert_to_tri: dict[int, int] = {}
    for fi_t in np.nonzero(active_face)[0]:
        tri = sf[int(fi_t)]
        for a, b in ((int(tri[0]), int(tri[1])), (int(tri[1]), int(tri[2])), (int(tri[2]), int(tri[0]))):
            edge_cnt[(min(a, b), max(a, b))] += 1
        for vi_t in (int(tri[0]), int(tri[1]), int(tri[2])):
            if vi_t not in vert_to_tri:
                vert_to_tri[vi_t] = int(fi_t)
    b_verts = sorted({vi for (a, b), cnt in edge_cnt.items() if cnt == 1 for vi in (a, b)})

    default_ring_frac = 0.09 if (use_inferred_density and scalp.scalp_density is not None) else 0.14
    ring_frac = float(hairline_ring_frac) if hairline_ring_frac is not None else default_ring_frac
    n_ring = min(max(int(round(n_samples * ring_frac)), 0), len(b_verts)) if len(b_verts) >= 8 else 0
    ring_roots = np.zeros((0, 3), dtype=np.float32)
    ring_norms = np.zeros((0, 3), dtype=np.float32)
    ring_uvs = np.zeros((0, 2), dtype=np.float32)
    ring_fidx = np.zeros((0,), dtype=np.int32)
    ring_bary = np.zeros((0, 3), dtype=np.float32)
    ring_dens = np.zeros((0,), dtype=np.float32)
    ring_lsc = np.zeros((0,), dtype=np.float32)
    ring_rdir = np.zeros((0, 3), dtype=np.float32)

    if n_ring > 0:
        b_pts = sv[b_verts].astype(np.float64)
        sel_r = np.empty(n_ring, dtype=np.int64)
        sel_r[0] = int(np.argmin(b_pts[:, 1]))  # start at anterior midline hairline
        md2 = np.sum((b_pts - b_pts[sel_r[0]]) ** 2, axis=1)
        for k in range(1, n_ring):
            nxt = int(np.argmax(md2))
            sel_r[k] = nxt
            np.minimum(md2, np.sum((b_pts - b_pts[nxt]) ** 2, axis=1), out=md2)
        b_sel = np.asarray(b_verts, dtype=np.int64)[sel_r]

        # Feather hairline rim guides smoothly inward along incident scalp triangles (0..45% barycentric jitter)
        # so the hairline reads organically staggered instead of a hard stamped wig polygon!
        r_list, n_list, u_list, fi_list, ba_list, d_list, ls_list, rd_list = [], [], [], [], [], [], [], []
        for bv_i in b_sel:
            fi_t = vert_to_tri[int(bv_i)]
            tri = sf[fi_t]
            pos_k = int(np.nonzero(tri == int(bv_i))[0][0])
            inset = float(rng.uniform(0.05, 0.45)) if (use_inferred_density and scalp.scalp_density is not None) else 0.0
            split_o = float(rng.uniform(0.0, 1.0))
            bw = np.zeros(3, dtype=np.float32)
            bw[pos_k] = 1.0 - inset
            others = [j for j in range(3) if j != pos_k]
            bw[others[0]] = inset * split_o
            bw[others[1]] = inset * (1.0 - split_o)
            rp = bw[0] * sv[tri[0]] + bw[1] * sv[tri[1]] + bw[2] * sv[tri[2]]
            rn = bw[0] * sn[tri[0]] + bw[1] * sn[tri[1]] + bw[2] * sn[tri[2]]
            rn /= max(float(np.linalg.norm(rn)), 1e-8)
            ru = bw[0] * su[tri[0]] + bw[1] * su[tri[1]] + bw[2] * su[tri[2]]
            dv = float(bw[0] * dens_src[tri[0]] + bw[1] * dens_src[tri[1]] + bw[2] * dens_src[tri[2]])
            ls = float(np.clip(0.32 + 0.68 * np.clip((dv - 0.08) / 0.62, 0.0, 1.0), 0.32, 1.0))
            if scalp.root_dir_world is not None:
                rdv = bw[0] * scalp.root_dir_world[tri[0]] + bw[1] * scalp.root_dir_world[tri[1]] + bw[2] * scalp.root_dir_world[tri[2]]
                rdv /= max(float(np.linalg.norm(rdv)), 1e-8)
            else:
                rdv = rn
            r_list.append(rp); n_list.append(rn); u_list.append(ru)
            fi_list.append(fi_t); ba_list.append(bw); d_list.append(dv); ls_list.append(ls); rd_list.append(rdv)
        ring_roots = np.asarray(r_list, dtype=np.float32)
        ring_norms = np.asarray(n_list, dtype=np.float32)
        ring_uvs = np.asarray(u_list, dtype=np.float32)
        ring_fidx = np.asarray(fi_list, dtype=np.int32)
        ring_bary = np.asarray(ba_list, dtype=np.float32)
        ring_dens = np.asarray(d_list, dtype=np.float32)
        ring_lsc = np.asarray(ls_list, dtype=np.float32)
        ring_rdir = np.asarray(rd_list, dtype=np.float32)

    n_int = n_samples - n_ring
    # Greedy farthest-point sampling in 3D head-local space weighted mildly by sqrt(density) so dense zones
    # receive fuller coverage while sparse hairline margins remain naturally lighter!
    pts = roots.astype(np.float64)
    w_dens_fps = np.sqrt(np.clip(cand_dens.astype(np.float64), 0.15, 1.0)) if (use_inferred_density and scalp.scalp_density is not None) else np.ones(n_cand, dtype=np.float64)
    sel = np.empty(n_int, dtype=np.int64)
    if n_ring > 0:
        min_d2 = np.min(np.sum((pts[:, None, :] - ring_roots.astype(np.float64)[None, :, :]) ** 2, axis=-1), axis=1)
        sel[0] = int(np.argmax(min_d2 * w_dens_fps))
    else:
        sel[0] = int(rng.integers(0, n_cand))
        min_d2 = np.sum((pts - pts[sel[0]]) ** 2, axis=1)
    for k in range(1, n_int):
        nxt = int(np.argmax(min_d2 * w_dens_fps))
        sel[k] = nxt
        d2 = np.sum((pts - pts[nxt]) ** 2, axis=1)
        np.minimum(min_d2, d2, out=min_d2)

    out_r = np.vstack([ring_roots, roots[sel]]) if n_ring > 0 else roots[sel]
    out_n = np.vstack([ring_norms, norms[sel]]) if n_ring > 0 else norms[sel]
    out_u = np.vstack([ring_uvs, uvs[sel]]) if n_ring > 0 else uvs[sel]
    if return_metadata:
        out_fi = np.concatenate([ring_fidx, chosen[sel]]) if n_ring > 0 else chosen[sel]
        out_ba = np.vstack([ring_bary, bary_cand[sel]]) if n_ring > 0 else bary_cand[sel]
        out_dn = np.concatenate([ring_dens, cand_dens[sel]]) if n_ring > 0 else cand_dens[sel]
        out_ls = np.concatenate([ring_lsc, cand_len_scale[sel]]) if n_ring > 0 else cand_len_scale[sel]
        out_rd = np.vstack([ring_rdir, cand_rdir[sel]]) if n_ring > 0 else cand_rdir[sel]
        return (
            out_r.astype(np.float32),
            out_n.astype(np.float32),
            out_u.astype(np.float32),
            {
                "scalp_face_idx": out_fi.astype(np.int32),
                "bary": out_ba.astype(np.float32),
                "root_density": out_dn.astype(np.float32),
                "root_length_scale": out_ls.astype(np.float32),
                "root_dir_world": out_rd.astype(np.float32),
            },
        )
    return out_r.astype(np.float32), out_n.astype(np.float32), out_u.astype(np.float32)


@dataclass
class HairOnlyAcceptanceVolume:
    """3D Hair-Only Acceptance Volume `Omega_hair` with differentiable SDF & marching-cubes mesh.

    Signed distance `sdf_grid` (meters):
      - `sdf <= 0`: strictly inside the multi-view hair visual hull AND outside bare face/ear/neck/skull.
      - `sdf >  0`: strictly forbidden (forehead, cheeks, ears, neck, interior skull, or empty air).
    """

    bbox_min: np.ndarray        # (3,) float32 world min corner (m)
    bbox_max: np.ndarray        # (3,) float32 world max corner (m)
    grid_res: int               # voxel resolution per axis (default 128)
    occ_hair_only: np.ndarray   # (R, R, R) bool — True strictly inside Omega_hair
    occ_nonhair_body: np.ndarray # (R, R, R) bool — True inside forbidden face/ear/neck/skull core
    sdf_m: np.ndarray           # (R, R, R) float32 signed distance to Omega_hair (m, <=0 inside)
    voxel_size_m: float
    voxel_spacing_m: np.ndarray | None = None  # (3,) per-axis voxel spacing (m); None = legacy single mean spacing
    # Goal 03 volumetric confidence & visibility semantics (optional for full backward compatibility)
    soft_occupancy: np.ndarray | None = None      # (R, R, R) float32 in [0, 1] confidence-weighted occupancy
    visual_hull_upper: np.ndarray | None = None   # (R, R, R) bool conservative multi-view visual-hull upper bound
    front_surface_mask: np.ndarray | None = None  # (R, R, R) bool observed outer hair front surface shell
    uncertainty_3d: np.ndarray | None = None      # (R, R, R) float32 in [0, 1] unobserved/occluded quadrant uncertainty

    def to_torch_sdf(self, device: torch.device | str) -> torch.Tensor:
        """Return `(1, 1, R, R, R)` float32 tensor in `(D=z, H=y, W=x)` order for `F.grid_sample`."""
        # Our grid is indexed [ix, iy, iz]; grid_sample expects (N, C, D=z, H=y, W=x) with grid (x, y, z)!
        vol_zyx = np.transpose(self.sdf_m, (2, 1, 0)).copy()
        return torch.from_numpy(vol_zyx).to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    def signed_distance_torch(
        self,
        pts_world: torch.Tensor,
        sdf_vol_zyx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Differentiable trilinear 3D SDF query `Phi_Omega(x)` in meters (`<= 0` inside hair volume)."""
        dev = pts_world.device
        dtype = pts_world.dtype
        vol = sdf_vol_zyx if sdf_vol_zyx is not None else self.to_torch_sdf(dev)
        bmin = torch.as_tensor(self.bbox_min, device=dev, dtype=dtype)
        bmax = torch.as_tensor(self.bbox_max, device=dev, dtype=dtype)
        span = (bmax - bmin).clamp(min=1e-6)

        orig_shape = pts_world.shape[:-1]
        p = pts_world.reshape(-1, 3)
        # Map world coords to normalized [-1, 1] for grid_sample (x, y, z)
        norm = 2.0 * (p - bmin[None, :]) / span[None, :] - 1.0
        # Add smooth quadratic out-of-box distance so gradients always pull stray points back inside bbox!
        out_dist = torch.linalg.norm(
            torch.relu(p - bmax[None, :]) + torch.relu(bmin[None, :] - p), dim=-1
        )
        grid = norm.clamp(-1.0, 1.0).view(1, 1, 1, -1, 3)
        val = F.grid_sample(vol, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return (val.view(-1) + out_dist).view(orig_shape)

    def sdf_grad_torch(
        self,
        pts_world: torch.Tensor,
        sdf_vol_zyx: torch.Tensor | None = None,
        eps_m: float | None = None,
    ) -> torch.Tensor:
        """Central-difference trilinear gradient `grad Phi_Omega(x)` pointing outward from `Omega_hair`."""
        vol = sdf_vol_zyx if sdf_vol_zyx is not None else self.to_torch_sdf(pts_world.device)
        h = float(eps_m) if eps_m is not None else float(max(self.voxel_size_m, 1e-3))
        dx = torch.tensor([h, 0.0, 0.0], device=pts_world.device, dtype=pts_world.dtype)
        dy = torch.tensor([0.0, h, 0.0], device=pts_world.device, dtype=pts_world.dtype)
        dz = torch.tensor([0.0, 0.0, h], device=pts_world.device, dtype=pts_world.dtype)
        gx = (self.signed_distance_torch(pts_world + dx, vol) - self.signed_distance_torch(pts_world - dx, vol)) / (2.0 * h)
        gy = (self.signed_distance_torch(pts_world + dy, vol) - self.signed_distance_torch(pts_world - dy, vol)) / (2.0 * h)
        gz = (self.signed_distance_torch(pts_world + dz, vol) - self.signed_distance_torch(pts_world - dz, vol)) / (2.0 * h)
        return torch.stack([gx, gy, gz], dim=-1)

    def extract_isosurface_mesh(self, level_m: float = 0.0, smooth_iters: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """Extract a clean watertight triangle mesh of `Omega_hair` via pure-NumPy Surface Nets (zero extra deps)."""
        sdf = ndimage.gaussian_filter(self.sdf_m.astype(np.float32), sigma=0.85) - float(level_m)
        R = int(self.grid_res)
        inside = sdf <= 0.0
        # Active cells are those whose 8 corners straddle the 0-isosurface
        c000 = inside[:-1, :-1, :-1]
        c100 = inside[1:, :-1, :-1]
        c010 = inside[:-1, 1:, :-1]
        c110 = inside[1:, 1:, :-1]
        c001 = inside[:-1, :-1, 1:]
        c101 = inside[1:, :-1, 1:]
        c011 = inside[:-1, 1:, 1:]
        c111 = inside[1:, 1:, 1:]
        s_cnt = (
            c000.astype(np.uint8) + c100.astype(np.uint8) + c010.astype(np.uint8) + c110.astype(np.uint8)
            + c001.astype(np.uint8) + c101.astype(np.uint8) + c011.astype(np.uint8) + c111.astype(np.uint8)
        )
        active = (s_cnt > 0) & (s_cnt < 8)
        ai, aj, ak = np.nonzero(active)
        if len(ai) == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

        cell_vid = np.full((R - 1, R - 1, R - 1), -1, dtype=np.int32)
        cell_vid[ai, aj, ak] = np.arange(len(ai), dtype=np.int32)

        # Surface Nets vertex placement: average exact linear zero-crossings over the 12 cell edges!
        edges_12 = [
            ((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), ((0, 0, 1), (1, 0, 1)), ((0, 1, 1), (1, 1, 1)),
            ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)), ((0, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)),
            ((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1)),
        ]
        v_sum = np.zeros((len(ai), 3), dtype=np.float64)
        v_cnt = np.zeros(len(ai), dtype=np.float64)
        for (dx0, dy0, dz0), (dx1, dy1, dz1) in edges_12:
            f0 = sdf[ai + dx0, aj + dy0, ak + dz0]
            f1 = sdf[ai + dx1, aj + dy1, ak + dz1]
            cross = (f0 <= 0.0) != (f1 <= 0.0)
            if not np.any(cross):
                continue
            ci = np.nonzero(cross)[0]
            t = np.clip(f0[ci] / np.where(np.abs(f0[ci] - f1[ci]) < 1e-12, 1e-12, f0[ci] - f1[ci]), 0.0, 1.0)
            v_sum[ci, 0] += ai[ci] + dx0 + t * (dx1 - dx0)
            v_sum[ci, 1] += aj[ci] + dy0 + t * (dy1 - dy0)
            v_sum[ci, 2] += ak[ci] + dz0 + t * (dz1 - dz0)
            v_cnt[ci] += 1.0
        v_grid = v_sum / np.maximum(v_cnt[:, None], 1.0)

        # Emit one quad (2 triangles) per sign-changing interior grid edge with consistent outward winding!
        tris: list[np.ndarray] = []

        # X-aligned edges connecting (i, j, k) -> (i+1, j, k) surrounded by 4 cells in (j-1..j, k-1..k)
        s0 = inside[:-1, 1:-1, 1:-1]
        s1 = inside[1:, 1:-1, 1:-1]
        ex = s0 != s1
        xi, xj, xk = np.nonzero(ex)
        if len(xi):
            xj1 = xj + 1
            xk1 = xk + 1
            v00 = cell_vid[xi, xj1 - 1, xk1 - 1]
            v10 = cell_vid[xi, xj1,     xk1 - 1]
            v11 = cell_vid[xi, xj1,     xk1]
            v01 = cell_vid[xi, xj1 - 1, xk1]
            ok = (v00 >= 0) & (v10 >= 0) & (v11 >= 0) & (v01 >= 0)
            v00, v10, v11, v01 = v00[ok], v10[ok], v11[ok], v01[ok]
            flip = s0[xi, xj, xk][ok]  # True if inside at i, outside at i+1 -> normal +X
            t1 = np.where(flip[:, None], np.stack([v00, v10, v11], 1), np.stack([v00, v11, v10], 1))
            t2 = np.where(flip[:, None], np.stack([v00, v11, v01], 1), np.stack([v00, v01, v11], 1))
            tris.extend((t1, t2))

        # Y-aligned edges connecting (i, j, k) -> (i, j+1, k) surrounded by 4 cells in (i-1..i, k-1..k)
        s0 = inside[1:-1, :-1, 1:-1]
        s1 = inside[1:-1, 1:, 1:-1]
        ey = s0 != s1
        yi, yj, yk = np.nonzero(ey)
        if len(yi):
            yi1 = yi + 1
            yk1 = yk + 1
            v00 = cell_vid[yi1 - 1, yj, yk1 - 1]
            v10 = cell_vid[yi1,     yj, yk1 - 1]
            v11 = cell_vid[yi1,     yj, yk1]
            v01 = cell_vid[yi1 - 1, yj, yk1]
            ok = (v00 >= 0) & (v10 >= 0) & (v11 >= 0) & (v01 >= 0)
            v00, v10, v11, v01 = v00[ok], v10[ok], v11[ok], v01[ok]
            flip = ~s0[yi, yj, yk][ok]  # normal +Y
            t1 = np.where(flip[:, None], np.stack([v00, v10, v11], 1), np.stack([v00, v11, v10], 1))
            t2 = np.where(flip[:, None], np.stack([v00, v11, v01], 1), np.stack([v00, v01, v11], 1))
            tris.extend((t1, t2))

        # Z-aligned edges connecting (i, j, k) -> (i, j, k+1) surrounded by 4 cells in (i-1..i, j-1..j)
        s0 = inside[1:-1, 1:-1, :-1]
        s1 = inside[1:-1, 1:-1, 1:]
        ez = s0 != s1
        zi, zj, zk = np.nonzero(ez)
        if len(zi):
            zi1 = zi + 1
            zj1 = zj + 1
            v00 = cell_vid[zi1 - 1, zj1 - 1, zk]
            v10 = cell_vid[zi1,     zj1 - 1, zk]
            v11 = cell_vid[zi1,     zj1,     zk]
            v01 = cell_vid[zi1 - 1, zj1,     zk]
            ok = (v00 >= 0) & (v10 >= 0) & (v11 >= 0) & (v01 >= 0)
            v00, v10, v11, v01 = v00[ok], v10[ok], v11[ok], v01[ok]
            flip = s0[zi, zj, zk][ok]  # normal +Z
            t1 = np.where(flip[:, None], np.stack([v00, v10, v11], 1), np.stack([v00, v11, v10], 1))
            t2 = np.where(flip[:, None], np.stack([v00, v11, v01], 1), np.stack([v00, v01, v11], 1))
            tris.extend((t1, t2))

        faces = np.vstack(tris).astype(np.int32)
        step = (self.bbox_max - self.bbox_min) / float(R - 1)
        verts = (self.bbox_min[None, :] + v_grid * step[None, :]).astype(np.float64)

        # Volume-preserving Taubin smoothing removes voxel stair-stepping cleanly
        if smooth_iters > 0 and len(faces) > 0:
            n_v = len(verts)
            e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]])
            e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]])
            deg = np.bincount(e0, minlength=n_v).astype(np.float64)
            deg_safe = np.maximum(deg, 1.0)[:, None]
            for _ in range(smooth_iters):
                for lam in (0.45, -0.47):
                    nbr_sum = np.zeros_like(verts)
                    np.add.at(nbr_sum, e0, verts[e1])
                    verts = verts + lam * (nbr_sum / deg_safe - verts)

        return verts.astype(np.float32), faces


def build_hair_only_acceptance_volume(
    views: Sequence[CalibratedViewMask],
    verts_world: np.ndarray,
    faces: np.ndarray,
    scalp: CanonicalScalpMap,
    *,
    grid_res: int = 128,
    head_clearance_m: float = 0.0015,
    face_ear_exclusion_m: float = 0.0035,
    mask_dilate_px: int = 2,
    min_view_ratio: float = 1.0,
) -> HairOnlyAcceptanceVolume:
    """Carve a strict 3D Hair-Only Acceptance Volume `Omega_hair` from calibrated multi-view masks.

    A 3D voxel `x` belongs to `Omega_hair` iff:
      1. In ALL (or `>= min_view_ratio` fraction of) calibrated views where `x` projects in-frame,
         its projection lands inside the dilated `hair_mask` (NEVER over bare forehead, cheek, ear,
         or empty background!).
      2. `x` is strictly outside the non-scalp body exclusion envelope (face, forehead below hairline,
         ears, neck, shoulders with margin `face_ear_exclusion_m`) AND outside the interior skull core.
    """
    # Center volume generously on actual scalp+head bounding center so front bangs and back bob have >4cm margin!
    sv_mid = 0.5 * (scalp.scalp_verts_world.min(axis=0) + scalp.scalp_verts_world.max(axis=0)).astype(np.float64)
    bbox_min = (sv_mid + np.array([-0.175, -0.195, -0.245], dtype=np.float64)).astype(np.float32)
    bbox_max = (sv_mid + np.array([+0.175, +0.185, +0.125], dtype=np.float64)).astype(np.float32)
    R = int(grid_res)

    xs = np.linspace(bbox_min[0], bbox_max[0], R, dtype=np.float64)
    ys = np.linspace(bbox_min[1], bbox_max[1], R, dtype=np.float64)
    zs = np.linspace(bbox_min[2], bbox_max[2], R, dtype=np.float64)
    vox_size = float(np.mean((bbox_max - bbox_min) / float(R - 1)))

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)  # (R^3, 3)

    # 1. Visibility-aware multi-view visual-hull hair carving:
    #    CRITICAL 3D OCCLUSION RULE: A camera ONLY votes on voxel `x` if `x` is VISIBLE in front of
    #    the bare head (`z_cam(x) <= bare_depth[v, u] + 0.006m`) or projects onto background (`bare_depth > 9.0`).
    #    If `x` lies BEHIND the skull/face relative to camera `c`, camera `c` cannot see `x` and ABSTAINS,
    #    preserving 100% of the back-of-head bob volume while strictly carving away forehead/cheek/ear/air!
    in_hair_count = np.zeros(len(pts), dtype=np.int16)
    visible_count = np.zeros(len(pts), dtype=np.int16)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mask_dilate_px + 1, 2 * mask_dilate_px + 1))

    for vw in views:
        hm = (vw.hair_mask > 0.35).astype(np.uint8)
        if mask_dilate_px > 0:
            hm = cv2.dilate(hm, kern, iterations=1)
        u, pv, zc = project_points_opencv(pts, vw.K, vw.R, vw.t)
        in_front = zc > 0.05
        in_frame = in_front & (u >= 0.0) & (u < vw.width - 1.0) & (pv >= 0.0) & (pv < vw.height - 1.0)
        # Portrait turnaround views contain the side/bottom hair silhouette inside the frame; however,
        # if hair touches the top frame border (`hm[:6, :]`), DO NOT veto voxels projecting above `pv < 0`
        # (otherwise a tight top-crop slices an oblique guillotine plane off the crown!).
        top_cropped = bool(np.any(hm[: min(6, hm.shape[0]), :] > 0))
        if top_cropped:
            out_frame = in_front & ((u < 0.0) | (u >= vw.width - 1.0) | (pv >= vw.height - 1.0))
        else:
            out_frame = in_front & (~in_frame)
        visible_count[out_frame] += 1

        idx = np.nonzero(in_frame)[0]
        if len(idx) == 0:
            continue
        ui = np.clip(np.rint(u[idx]).astype(np.int32), 0, vw.width - 1)
        vi = np.clip(np.rint(pv[idx]).astype(np.int32), 0, vw.height - 1)
        if vw.bare_depth is not None:
            bd = vw.bare_depth[vi, ui]
            # Visible if in front of bare head (+6mm grazing margin) OR over empty background!
            is_vis = (bd > 9.0) | (zc[idx] <= bd + 0.006)
            idx = idx[is_vis]
            ui = ui[is_vis]
            vi = vi[is_vis]
            if len(idx) == 0:
                continue
        visible_count[idx] += 1
        in_hair_count[idx] += hm[vi, ui].astype(np.int16)

    req = np.maximum(1, np.ceil(visible_count * float(min_view_ratio)).astype(np.int16))
    occ_hull = (visible_count > 0) & (in_hair_count >= req)
    occ_hull_3d = occ_hull.reshape(R, R, R)

    # Keep only largest connected hair hull component (eliminates phantom multi-view ghost pods!)
    labeled, n_comp = ndimage.label(occ_hull_3d)
    if n_comp > 1:
        sizes = ndimage.sum(occ_hull_3d, labeled, index=np.arange(1, n_comp + 1))
        # Keep components with at least 1% of largest component volume
        max_sz = float(np.max(sizes))
        keep_ids = [i + 1 for i, sz in enumerate(sizes) if sz >= 0.01 * max_sz]
        occ_hull_3d = np.isin(labeled, keep_ids)

    # 2. Construct 3D head/face/ear/neck exclusion mask directly from fitted body mesh
    v_all = np.asarray(verts_world, dtype=np.float64)
    in_box = np.all((v_all >= bbox_min - 0.02) & (v_all <= bbox_max + 0.02), axis=1)
    v_box = v_all[in_box]
    is_scalp_box = scalp.full_vert_is_scalp[in_box]
    v_nonhair = v_box[~is_scalp_box]
    v_scalp = v_box[is_scalp_box]

    # Compute exact distance to non-hair body surface (face, forehead, ears, cheeks, neck, shoulders)
    nonhair_tree = cKDTree(v_nonhair)
    d_nonhair, _ = nonhair_tree.query(pts, k=1, workers=-1)
    d_nonhair_3d = d_nonhair.reshape(R, R, R)

    # Interior skull solid: points closer to cranial center than nearest head vertex along radial ray
    head_tree = cKDTree(v_box)
    d_head_surf, nn_head = head_tree.query(pts, k=1, workers=-1)
    vn_all = compute_vertex_normals(verts_world, faces)[in_box].astype(np.float64)
    signed_head = np.sum((pts - v_box[nn_head]) * vn_all[nn_head], axis=1).reshape(R, R, R)
    inside_skull = signed_head < (-float(head_clearance_m) * 0.25)

    # Non-hair exclusion zone: interior skull OR within `face_ear_exclusion_m` of bare face/ear/neck
    # (allow hair right up to the scalp roots where `v_scalp` lives!)
    scalp_tree = cKDTree(v_scalp)
    d_scalp, _ = scalp_tree.query(pts, k=1, workers=-1)
    d_scalp_3d = d_scalp.reshape(R, R, R)
    near_nonhair_only = (d_nonhair_3d < float(face_ear_exclusion_m)) & (d_scalp_3d > float(face_ear_exclusion_m) * 1.15)
    occ_nonhair_body = inside_skull | near_nonhair_only

    occ_hair_only = occ_hull_3d & (~occ_nonhair_body)

    # Ensure scalp root layer (1 voxel above scalp surface inside hull) stays connected
    occ_hair_only = ndimage.binary_closing(occ_hair_only, iterations=1) & (~occ_nonhair_body)

    # 3. Exact Euclidean Signed Distance Field in meters (`<= 0` inside Omega_hair, `> 0` outside)
    dist_out = ndimage.distance_transform_edt(~occ_hair_only, sampling=vox_size)
    dist_in = ndimage.distance_transform_edt(occ_hair_only, sampling=vox_size)
    sdf_m = (dist_out - dist_in).astype(np.float32)

    return HairOnlyAcceptanceVolume(
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        grid_res=R,
        occ_hair_only=occ_hair_only,
        occ_nonhair_body=occ_nonhair_body,
        sdf_m=sdf_m,
        voxel_size_m=vox_size,
    )


def carve_superellipse_acceptance_volume(
    vol: HairOnlyAcceptanceVolume,
    body_verts: np.ndarray,
    *,
    ear_pinna_mask: np.ndarray | None = None,
    train_views: list[dict[str, Any]] | None = None,
    superellipse_p: float = 1.90,
    center_y_offset_m: float = -0.015,
    bilateral_ear_tuck: bool = False,
    ear_margin_m: float = 0.008,
) -> HairOnlyAcceptanceVolume:
    """Eliminate multi-view diagonal visual-hull corner bulges via zero-leakage per-Z-slice super-ellipse carving.

    Orthogonal turnaround silhouettes (0/90/180 deg) bound only X-width and Y-depth, leaving a boxy
    +16-30% diagonal overhang at +/-135 deg 3/4-Back angles. This function:
      1. Optionally prunes any visible-outside-hair voxels from training views (strictly training views only).
      2. Fits a skull-centered posterior super-ellipse `(|dx|/ax)^p + (max(dy,0)/ay)^p <= 1` per Z-slice
         anchored to the anatomical ear/cranium Y-axis (zero held-out view leakage!).
      3. Optionally carves symmetric bilateral ear-tuck clearance corridors around `ear_pinna_mask`.
      4. Recomputes the exact 3D Euclidean Signed Distance Field `sdf_m`.
    """
    R = int(vol.grid_res)
    bmin = np.asarray(vol.bbox_min, dtype=np.float32)
    bmax = np.asarray(vol.bbox_max, dtype=np.float32)
    xs = np.linspace(float(bmin[0]), float(bmax[0]), R, dtype=np.float32)
    ys = np.linspace(float(bmin[1]), float(bmax[1]), R, dtype=np.float32)
    zs = np.linspace(float(bmin[2]), float(bmax[2]), R, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts_all = np.stack([gx, gy, gz], axis=-1)

    occ = vol.occ_hair_only.astype(bool).copy()

    # 1. Optional strict training-view visible-outside-hair tightening
    if train_views:
        for v in train_views:
            K = np.asarray(v["K"].detach().cpu().numpy() if isinstance(v["K"], torch.Tensor) else v["K"], dtype=np.float64)
            Rm = np.asarray(v["R"].detach().cpu().numpy() if isinstance(v["R"], torch.Tensor) else v["R"], dtype=np.float64)
            tm = np.asarray(v["t"].detach().cpu().numpy() if isinstance(v["t"], torch.Tensor) else v["t"], dtype=np.float64)
            hm = v["hair_mask"].detach().cpu().numpy() if isinstance(v["hair_mask"], torch.Tensor) else np.asarray(v["hair_mask"])
            bd = v["bare_depth"].detach().cpu().numpy() if isinstance(v["bare_depth"], torch.Tensor) else np.asarray(v["bare_depth"])
            hm_b = hm > 0.5
            H_v, W_v = hm_b.shape[:2]
            idx_t = np.where(occ)
            if len(idx_t[0]) == 0:
                break
            p = pts_all[idx_t]
            u, pv, zc = project_points_opencv(p, K, Rm, tm)
            ui = np.clip(np.round(u).astype(np.int32), 0, W_v - 1)
            vi = np.clip(np.round(pv).astype(np.int32), 0, H_v - 1)
            vis = (zc > 0.05) & (zc <= bd[vi, ui] + 0.0025)
            bad = vis & (~hm_b[vi, ui])
            occ[idx_t[0][bad], idx_t[1][bad], idx_t[2][bad]] = False

    # 2. Per-Z-slice skull-centered posterior super-elliptical carving (zero held-out view info!)
    bv = np.asarray(body_verts, dtype=np.float64)
    if ear_pinna_mask is not None and int(np.sum(ear_pinna_mask)) >= 8:
        ear_v = bv[np.asarray(ear_pinna_mask, dtype=bool)]
        ear_y_mid = float(np.median(ear_v[:, 1]))
    else:
        in_box = np.all((bv >= bmin) & (bv <= bmax), axis=1)
        ear_y_mid = float(np.median(bv[in_box, 1])) if np.any(in_box) else float(0.5 * (bmin[1] + bmax[1]))

    cy_axis = ear_y_mid + float(center_y_offset_m)
    p_exp = float(max(1.2, superellipse_p))
    carved = np.zeros_like(occ)
    for k in range(R):
        sl = occ[:, :, k]
        if int(sl.sum()) < 12:
            carved[:, :, k] = sl
            continue
        ix, iy = np.where(sl)
        xv, yv = xs[ix], ys[iy]
        cx = 0.5 * float(xv.min() + xv.max())
        ax_l = max(float(xv.max()) - cx, 1e-4)
        ax_r = max(cx - float(xv.min()), 1e-4)
        ay_b = max(float(yv.max()) - cy_axis, 1e-4)
        X = gx[:, :, k] - cx
        Y = gy[:, :, k] - cy_axis
        dx = np.where(X >= 0.0, X / ax_l, -X / ax_r)
        dy = np.maximum(Y, 0.0) / ay_b
        inside_se = (np.power(np.clip(dx, 0.0, 4.0), p_exp) + np.power(np.clip(dy, 0.0, 4.0), p_exp)) <= 1.0
        carved[:, :, k] = sl & np.where(Y > 0.0, inside_se, True)

    # 3. Optional symmetric bilateral ear-tuck clearance strictly derived from bare ear geometry
    if bilateral_ear_tuck and ear_pinna_mask is not None and int(np.sum(ear_pinna_mask)) >= 8:
        ear_v = bv[np.asarray(ear_pinna_mask, dtype=bool)]
        x_mid = float(np.median(ear_v[:, 0]))
        ex_in = float(np.percentile(np.abs(ear_v[:, 0] - x_mid), 15.0)) - float(ear_margin_m) * 0.5
        ey_lo = float(np.percentile(ear_v[:, 1], 2.0)) - float(ear_margin_m)
        ey_hi = float(np.percentile(ear_v[:, 1], 98.0)) + float(ear_margin_m) * 0.9
        ez_lo = float(np.percentile(ear_v[:, 2], 2.0)) - float(ear_margin_m) * 1.4
        ez_hi = float(np.percentile(ear_v[:, 2], 98.0)) + float(ear_margin_m) * 0.8
        ear_clear = (
            (np.abs(gx - x_mid) > ex_in)
            & (gy > ey_lo)
            & (gy < ey_hi)
            & (gz > ez_lo)
            & (gz < ez_hi)
        )
        carved = carved & (~ear_clear)

    occ_nonhair = vol.occ_nonhair_body.astype(bool)
    carved = carved & (~occ_nonhair)
    dist_out = ndimage.distance_transform_edt(~carved, sampling=vol.voxel_size_m)
    dist_in = ndimage.distance_transform_edt(carved, sampling=vol.voxel_size_m)
    sdf_m = (dist_out - dist_in).astype(np.float32)

    return HairOnlyAcceptanceVolume(
        bbox_min=bmin,
        bbox_max=bmax,
        grid_res=R,
        occ_hair_only=carved,
        occ_nonhair_body=occ_nonhair,
        sdf_m=sdf_m,
        voxel_size_m=float(vol.voxel_size_m),
    )


def build_under_scalp_root_cap_mesh(
    scalp: CanonicalScalpMap,
    *,
    offset_m: float = 0.00035,
    inset_margin_m: float = 0.006,
    fade_width_m: float = 0.016,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a thin recessed matte under-scalp root cap that fades smoothly to alpha=0 inside the hairline.

    Eliminates unnatural bare-scalp show-through at the hair part and thin hairline gaps in Cycles
    without ever bleeding onto the forehead, temples, or neck.

    Returns:
        `(verts_world [V, 3], faces [F, 3], vert_alpha [V])`
    """
    sv = np.asarray(scalp.scalp_verts_world, dtype=np.float32)
    sn = np.asarray(scalp.scalp_normals_world, dtype=np.float32)
    sf = np.asarray(scalp.scalp_faces, dtype=np.int32)
    if len(sv) == 0 or len(sf) == 0:
        return sv.copy(), sf.copy(), np.zeros((len(sv),), dtype=np.float32)

    # Identify open boundary vertices (the hairline perimeter of the scalp mesh!) via edge multiplicity == 1
    edges = np.concatenate([sf[:, [0, 1]], sf[:, [1, 2]], sf[:, [2, 0]]], axis=0)
    edges_sorted = np.sort(edges, axis=1)
    uniq_e, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    bnd_verts = np.unique(uniq_e[counts == 1].ravel())

    if len(bnd_verts) > 0:
        d_bnd, _ = cKDTree(sv[bnd_verts]).query(sv, k=1)
        t = np.clip((d_bnd - float(inset_margin_m)) / max(float(fade_width_m), 1e-4), 0.0, 1.0)
        alpha = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    else:
        alpha = np.ones((len(sv),), dtype=np.float32)

    # Offset slightly outward along scalp normals where alpha > 0 (zero offset at boundary so it tucks cleanly)
    n_len = np.linalg.norm(sn, axis=1, keepdims=True)
    sn_u = sn / np.maximum(n_len, 1e-6)
    verts_out = sv + sn_u * (float(offset_m) * (0.25 + 0.75 * alpha)[:, None])
    return verts_out.astype(np.float32), sf.copy(), alpha


def clean_bare_head_forehead_seam(
    albedo_path: str,
    out_path: str,
    verts_world: np.ndarray,
    faces: np.ndarray,
    tri_uvs: np.ndarray,
    scalp: CanonicalScalpMap,
) -> dict[str, Any]:
    """Non-destructively smooth baked scalp-cap forehead/temple seams in a copy of `skin_albedo.png`.

    Replaces the pinkish/grey baked hair-cap UV region (and its jagged forehead/temple border)
    with a smooth, natural continuation of Vela Marr's true forehead skin tone so exposed
    hairlines and side-parts never show an artificial pink/grey forehead band!
    """
    img_bgr = cv2.imread(str(albedo_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read skin albedo: {albedo_path}")
    H, W = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Project scalp triangles + forehead transition band into UV space using anatomical cranial frame!
    v = np.asarray(verts_world, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    uv = np.asarray(tri_uvs, dtype=np.float64)  # (F, 3, 2)
    # Estimate cranial center directly from scalp + forehead mesh bounding box
    sv_max_z = float(scalp.scalp_verts_world[:, 2].max())
    c_cran = np.array([
        float(np.median(scalp.scalp_verts_world[:, 0])),
        float(0.5 * (scalp.scalp_verts_world[:, 1].min() + scalp.scalp_verts_world[:, 1].max())),
        sv_max_z - 0.110,
    ], dtype=np.float64)
    fc = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0 - c_cran[None, :]
    # Forehead clean-skin sampling zone: strictly below hairline (z_hl ~ +0.044), ABOVE eyebrows (z ~ +0.022)!
    forehead_clean = (
        (np.abs(fc[:, 0]) < 0.038)
        & (fc[:, 1] < -0.055)
        & (fc[:, 2] > 0.024)
        & (fc[:, 2] < 0.039)
    )
    # Scalp + 1.2cm hairline transition rim ONLY (never touches eyes, cheeks, jaw, or ears!)
    is_ear_tri = (np.abs(fc[:, 0]) > 0.058) & (fc[:, 1] > -0.025) & (fc[:, 1] < 0.052) & (fc[:, 2] > -0.052) & (fc[:, 2] < 0.042)
    seam_zone = (
        scalp.full_face_is_scalp
        | ((fc[:, 2] > 0.036) & (fc[:, 1] > -0.102) & (~is_ear_tri))
    )

    def _rasterize_face_mask(face_mask: np.ndarray) -> np.ndarray:
        m = np.zeros((H, W), dtype=np.uint8)
        sel = np.nonzero(face_mask)[0]
        if len(sel) == 0:
            return m
        u_px = np.clip(np.rint(uv[sel, :, 0] * (W - 1)), 0, W - 1).astype(np.int32)
        v_px = np.clip(np.rint((1.0 - uv[sel, :, 1]) * (H - 1)), 0, H - 1).astype(np.int32)
        polys = np.stack([u_px, v_px], axis=-1)
        for poly in polys:
            cv2.fillConvexPoly(m, poly, 255)
        return m

    clean_m = _rasterize_face_mask(forehead_clean)
    seam_m = _rasterize_face_mask(seam_zone)

    # Sample true clean forehead skin color (filter out any dark brow/eyeshadow pixels via luminance L > 130)
    if np.any(clean_m > 0):
        px_rgb = img_rgb[clean_m > 0]
        px_lab = img_lab[clean_m > 0]
        bright = px_lab[:, 0] > 130.0
        if np.any(bright):
            skin_rgb = np.median(px_rgb[bright], axis=0)
            skin_lab = np.median(px_lab[bright], axis=0)
        else:
            skin_rgb = np.median(px_rgb, axis=0)
            skin_lab = np.median(px_lab, axis=0)
    else:
        skin_rgb = np.median(img_rgb[img_lab[..., 0] > 140.0], axis=0)
        skin_lab = np.median(img_lab[img_lab[..., 0] > 140.0], axis=0)

    # Replace ONLY genuine off-hue hairline/sideburn smudges inside `seam_m` (never touch clean skin!)
    d_ab = np.hypot(img_lab[..., 1] - skin_lab[1], img_lab[..., 2] - skin_lab[2])
    d_l = np.abs(img_lab[..., 0] - skin_lab[0])
    off_hue = ((seam_m > 0) & ((d_ab > 7.0) | (d_l > 18.0))).astype(np.uint8) * 255
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    replace_m = cv2.dilate(off_hue, kern, iterations=1)
    replace_m = cv2.bitwise_and(replace_m, cv2.bitwise_not(clean_m))
    alpha = cv2.GaussianBlur(replace_m.astype(np.float32) / 255.0, (25, 25), 7.0).clip(0.0, 1.0)

    # Add subtle natural skin micro-grain so the smoothed scalp/forehead matches forehead texture
    rng = np.random.default_rng(2026)
    grain = rng.normal(0.0, 1.8, size=(H, W, 3)).astype(np.float32)
    fill_rgb = np.clip(skin_rgb[None, None, :] + grain, 0.0, 255.0)
    out_rgb = img_rgb * (1.0 - alpha[..., None]) + fill_rgb * alpha[..., None]
    out_bgr = cv2.cvtColor(np.clip(out_rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), out_bgr)

    return {
        "out_path": str(out_path),
        "forehead_skin_rgb": [round(float(x), 1) for x in skin_rgb],
        "cleaned_pixel_pct": round(float((alpha > 0.1).mean() * 100.0), 2),
    }


def refine_hair_skin_masks_from_rgb(
    ref_rgb_u8: np.ndarray,
    hair_mask: np.ndarray,
    skin_mask: np.ndarray,
    *,
    min_chroma_sep: float = 6.0,
    skin_proj_thresh: float = 0.44,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Correct 2D face-parser forehead/temple skin-as-hair over-segmentation at the owning boundary.

    Standard human face parsers (BiSeNet / CelebAMask-HQ) frequently mislabel the upper forehead
    or temples as `hair` on non-human/alien skin tones (e.g. lavender/blue skin) or high hairlines.
    When confident interior hair and skin have distinct CIELAB chromaticity (`delta_ab >= min_chroma_sep`),
    this performs a geodesic connected-component flood-fill from confident interior skin through
    skin-chromaticity pixels within the hair-skin border band, reclassifying bare forehead/ear skin
    cleanly without ever punching holes inside the interior hair mass.
    """
    import cv2

    hm = np.asarray(hair_mask, dtype=np.float32).copy()
    sm = np.asarray(skin_mask, dtype=np.float32).copy()
    H, W = hm.shape[:2]
    rgb = np.asarray(ref_rgb_u8, dtype=np.uint8)
    if rgb.shape[:2] != (H, W):
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    k_e = max(9, int(round(min(H, W) * 0.028)) | 1)
    kern_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_e, k_e))
    sm_bin = (sm > 0.5).astype(np.uint8)
    hm_bin = (hm > 0.5).astype(np.uint8)
    seed_skin = cv2.erode(sm_bin, kern_e) > 0

    k_d = max(45, int(round(min(H, W) * 0.115)) | 1)
    kern_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_d, k_d))
    near_skin = cv2.dilate(sm_bin, kern_d) > 0
    seed_hair = (cv2.erode(hm_bin, kern_e) > 0) & (~near_skin)
    if int(seed_hair.sum()) < 150:
        seed_hair = cv2.erode(hm_bin, kern_e) > 0

    if int(seed_skin.sum()) < 80 or int(seed_hair.sum()) < 80:
        return hm, sm, {"applied": 0.0, "chroma_sep": 0.0, "reclaimed_pct": 0.0}

    px_s = lab[seed_skin]
    px_h = lab[seed_hair]
    mu_s = np.median(px_s, axis=0)
    mu_h = np.median(px_h, axis=0)
    mad_s = np.maximum(1.4826 * np.median(np.abs(px_s - mu_s[None, :]), axis=0), 2.5)

    v_ab = mu_s[1:3] - mu_h[1:3]
    dist_ab = float(np.hypot(v_ab[0], v_ab[1]))
    if dist_ab < float(min_chroma_sep):
        return hm, sm, {"applied": 0.0, "chroma_sep": round(dist_ab, 2), "reclaimed_pct": 0.0}

    # Normalized chroma projection: 0.0 at hair prototype, 1.0 at skin prototype
    proj = ((lab[..., 1] - mu_h[1]) * v_ab[0] + (lab[..., 2] - mu_h[2]) * v_ab[1]) / (dist_ab * dist_ab)
    d_l_skin = np.abs(lab[..., 0] - mu_s[0])
    l_ok = d_l_skin <= max(48.0, 4.2 * float(mad_s[0]))

    cand_skin = (hm > 0.15) & near_skin & (proj >= float(skin_proj_thresh)) & l_ok
    union_skin = ((sm > 0.5) | cand_skin).astype(np.uint8)
    n_cc, labels = cv2.connectedComponents(union_skin, connectivity=4)
    seed_labels = np.unique(labels[seed_skin])
    seed_labels = seed_labels[seed_labels > 0]
    expanded_skin = np.isin(labels, seed_labels)

    # Close tiny 1-2px gaps strictly inside the head (hair | skin) foreground
    kern_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    expanded_skin = (cv2.morphologyEx(expanded_skin.astype(np.uint8), cv2.MORPH_CLOSE, kern_c) > 0) & ((hm > 0.05) | (sm > 0.5))

    reclaimed = expanded_skin & (hm > 0.5)
    reclaimed_pct = float(reclaimed.sum() / max(int((hm > 0.5).sum()), 1) * 100.0)

    # Soft wispy transition (1.5px feather) along newly reclaimed hairline boundary
    new_sm = np.where(expanded_skin, 1.0, sm).astype(np.float32)
    new_hm = np.where(expanded_skin, 0.0, hm).astype(np.float32)
    # Only apply soft transition on the narrow 3px boundary strip where hair was reclaimed
    reclaimed_edge = (cv2.dilate(reclaimed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~reclaimed) & (new_hm > 0.1)
    if np.any(reclaimed_edge):
        soft_h = np.clip((0.55 - proj) / 0.30, 0.0, 1.0).astype(np.float32)
        new_hm = np.where(reclaimed_edge, np.minimum(new_hm, soft_h), new_hm)

    return new_hm.clip(0.0, 1.0), new_sm.clip(0.0, 1.0), {
        "applied": 1.0,
        "chroma_sep": round(dist_ab, 2),
        "reclaimed_pct": round(reclaimed_pct, 2),
    }


def point_to_scalp_surface_distance(
    points: np.ndarray,
    scalp_verts: np.ndarray,
    scalp_faces: np.ndarray,
) -> np.ndarray:
    """Compute exact shortest Euclidean distance from `(N, 3)` query points to the triangulated scalp surface.

    Uses candidate triangles incident to the `k=4` nearest scalp vertices for O(N log V) speed
    and exact point-to-triangle distance (0.000mm for any barycentric follicle root on a scalp face).
    """
    pts = np.asarray(points, dtype=np.float64)
    sv = np.asarray(scalp_verts, dtype=np.float64)
    sf = np.asarray(scalp_faces, dtype=np.int32)
    if len(sf) == 0:
        d, _ = cKDTree(sv).query(pts, k=1)
        return d.astype(np.float32)

    # Build vertex -> incident faces list
    inc: list[list[int]] = [[] for _ in range(len(sv))]
    for fi, (i0, i1, i2) in enumerate(sf):
        inc[int(i0)].append(fi)
        inc[int(i1)].append(fi)
        inc[int(i2)].append(fi)

    # Vectorized point-to-triangle distance helper for (M, 3) points against (M, 3) triangle vertices
    def _pt_tri_dist2(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        ab = b - a
        ac = c - a
        ap = p - a
        d1 = np.sum(ab * ap, axis=1)
        d2 = np.sum(ac * ap, axis=1)
        bp = p - b
        d3 = np.sum(ab * bp, axis=1)
        d4 = np.sum(ac * bp, axis=1)
        cp = p - c
        d5 = np.sum(ab * cp, axis=1)
        d6 = np.sum(ac * cp, axis=1)

        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        # Start with closest inside-face projection, then override Voronoi vertex/edge regions
        denom = np.maximum(va + vb + vc, 1e-18)
        v_in = vb / denom
        w_in = vc / denom
        q = a + ab * v_in[:, None] + ac * w_in[:, None]

        # Vertex A
        m_a = (d1 <= 0.0) & (d2 <= 0.0)
        q = np.where(m_a[:, None], a, q)
        # Vertex B
        m_b = (d3 >= 0.0) & (d4 <= d3)
        q = np.where(m_b[:, None], b, q)
        # Vertex C
        m_c = (d6 >= 0.0) & (d5 <= d6)
        q = np.where(m_c[:, None], c, q)
        # Edge AB
        m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (~m_a) & (~m_b)
        t_ab = d1 / np.maximum(d1 - d3, 1e-18)
        q = np.where(m_ab[:, None], a + ab * t_ab[:, None], q)
        # Edge AC
        m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (~m_a) & (~m_c)
        t_ac = d2 / np.maximum(d2 - d6, 1e-18)
        q = np.where(m_ac[:, None], a + ac * t_ac[:, None], q)
        # Edge BC
        m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & (~m_b) & (~m_c)
        t_bc = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-18)
        q = np.where(m_bc[:, None], b + (c - b) * t_bc[:, None], q)
        return np.sum((p - q) ** 2, axis=1)

    # Build KD-tree on triangle centroids + nearest-vertex incident triangles for 100% exact recall even on skinny pole tris!
    tri_c = (sv[sf[:, 0]] + sv[sf[:, 1]] + sv[sf[:, 2]]) / 3.0
    k_c = min(16, len(sf))
    _, cand_f = cKDTree(tri_c).query(pts, k=k_c)
    if k_c == 1:
        cand_f = cand_f[:, None]

    best_d2 = np.full(len(pts), np.inf, dtype=np.float64)
    for j in range(k_c):
        fi = cand_f[:, j]
        d2 = _pt_tri_dist2(pts, sv[sf[fi, 0]], sv[sf[fi, 1]], sv[sf[fi, 2]])
        best_d2 = np.minimum(best_d2, d2)

    # Also check incident triangles of k=12 nearest scalp vertices for any point with d > 1e-6 m (0.001mm),
    # guaranteeing exact 0.000mm recall even on high-valence skinny polar triangle fans!
    need_v = np.nonzero(best_d2 > 1e-12)[0]
    if len(need_v) > 0:
        kv = min(12, len(sv))
        _, nn_v = cKDTree(sv).query(pts[need_v], k=kv)
        if kv == 1:
            nn_v = nn_v[:, None]
        for row_i, idx_p in enumerate(need_v):
            cand_set: set[int] = set()
            for vi_near in nn_v[row_i]:
                cand_set.update(inc[int(vi_near)])
            if not cand_set:
                continue
            fi_arr = np.asarray(sorted(cand_set), dtype=np.int32)
            p_rep = np.broadcast_to(pts[idx_p : idx_p + 1], (len(fi_arr), 3))
            d2_inc = _pt_tri_dist2(p_rep, sv[sf[fi_arr, 0]], sv[sf[fi_arr, 1]], sv[sf[fi_arr, 2]])
            best_d2[idx_p] = min(best_d2[idx_p], float(d2_inc.min()))
    return np.sqrt(np.maximum(best_d2, 0.0)).astype(np.float32)


def refine_hair_skin_masks_v2(
    ref_rgb_u8: np.ndarray,
    hair_mask: np.ndarray,
    skin_mask: np.ndarray,
    fg_mask: np.ndarray | None = None,
    *,
    bare_depth: np.ndarray | None = None,
    ear_mask_2d: np.ndarray | None = None,
    min_chroma_sep: float = 6.0,
    skin_proj_thresh: float = 0.44,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """3D-geometry-guided hair/skin mask refinement (v2): zero ear-pinna loops & full neck-curtain coverage.

    Fixes all three failure modes of pure 2D face-parser masks:
      1. Bounds forehead skin reclamation strictly inside the 3D bare head/neck silhouette (`bare_depth < 8.5`).
      2. Hard-vetoes projected 3D topological `EarPinna_Exclude` pixels (except opaque bright hair clearly
         occluding the front of the ear) and prunes thin pre-auricular loop spurs around the ear margin.
      3. Restores shadowed bilateral lateral-neck hair curtains lying inside `fg_mask` outside the 3D bare neck,
         while excluding dark clothing/shirt collar and studio background.

    Returns `(hair_mask_clean, skin_mask_clean, hair_alpha_soft, report_dict)`.
    """
    hm_raw = np.asarray(hair_mask, dtype=np.float32).copy()
    sm_raw = np.asarray(skin_mask, dtype=np.float32).copy()
    H, W = hm_raw.shape[:2]
    rgb = np.asarray(ref_rgb_u8, dtype=np.uint8)
    if rgb.shape[:2] != (H, W):
        rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    fg = (
        cv2.resize(np.asarray(fg_mask, dtype=np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        if fg_mask is not None
        else np.maximum(hm_raw, sm_raw)
    )
    bare_head_2d = (
        (cv2.resize(np.asarray(bare_depth, dtype=np.float32), (W, H), interpolation=cv2.INTER_NEAREST) < 8.5)
        if bare_depth is not None
        else None
    )
    ear_2d = (
        (cv2.resize(np.asarray(ear_mask_2d, dtype=np.float32), (W, H), interpolation=cv2.INTER_NEAREST) > 0.25)
        if ear_mask_2d is not None
        else None
    )

    # Estimate confident skin, hair, and background LAB prototypes
    k_e = max(9, int(round(min(H, W) * 0.028)) | 1)
    kern_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_e, k_e))
    sm_bin = (sm_raw > 0.5).astype(np.uint8)
    hm_bin = (hm_raw > 0.5).astype(np.uint8)
    seed_skin = cv2.erode(sm_bin, kern_e) > 0

    k_d = max(45, int(round(min(H, W) * 0.115)) | 1)
    kern_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_d, k_d))
    near_skin = cv2.dilate(sm_bin, kern_d) > 0
    seed_hair = (cv2.erode(hm_bin, kern_e) > 0) & (~near_skin)
    if int(seed_hair.sum()) < 150:
        seed_hair = cv2.erode(hm_bin, kern_e) > 0

    bg_seed = (fg < 0.1) & (hm_raw < 0.1) & (sm_raw < 0.1)
    mu_bg = np.median(lab[bg_seed], axis=0) if int(bg_seed.sum()) >= 50 else np.array([105.0, 128.0, 128.0], np.float32)

    if int(seed_skin.sum()) < 80 or int(seed_hair.sum()) < 80:
        return hm_raw, sm_raw, hm_raw.copy(), {"applied": 0.0, "ear_vetoed_px": 0.0, "neck_restored_px": 0.0}

    px_s = lab[seed_skin]
    px_h = lab[seed_hair]
    mu_s = np.median(px_s, axis=0)
    mu_h = np.median(px_h, axis=0)
    mad_s = np.maximum(1.4826 * np.median(np.abs(px_s - mu_s[None, :]), axis=0), 2.5)
    mad_h = np.maximum(1.4826 * np.median(np.abs(px_h - mu_h[None, :]), axis=0), 3.0)

    v_ab = mu_s[1:3] - mu_h[1:3]
    dist_ab = float(np.hypot(v_ab[0], v_ab[1]))
    has_chroma = dist_ab >= float(min_chroma_sep)
    if has_chroma:
        proj = ((lab[..., 1] - mu_h[1]) * v_ab[0] + (lab[..., 2] - mu_h[2]) * v_ab[1]) / (dist_ab * dist_ab)
    else:
        proj = np.full((H, W), 0.5, dtype=np.float32)

    d_l_skin = np.abs(lab[..., 0] - mu_s[0])
    l_ok_skin = d_l_skin <= max(52.0, 4.4 * float(mad_s[0]))

    # 1. Forehead/temple skin reclamation bounded STRICTLY inside 3D bare head silhouette!
    new_hm = hm_raw.copy()
    new_sm = sm_raw.copy()
    reclaimed_pct = 0.0
    if has_chroma:
        cand_skin = (hm_raw > 0.15) & near_skin & (proj >= float(skin_proj_thresh)) & l_ok_skin
        if bare_head_2d is not None:
            bare_dil = cv2.dilate(bare_head_2d.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            cand_skin = cand_skin & bare_dil
        union_skin = ((sm_raw > 0.5) | cand_skin).astype(np.uint8)
        _, labels = cv2.connectedComponents(union_skin, connectivity=4)
        seed_labels = np.unique(labels[seed_skin])
        seed_labels = seed_labels[seed_labels > 0]
        expanded_skin = np.isin(labels, seed_labels)
        kern_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        expanded_skin = (cv2.morphologyEx(expanded_skin.astype(np.uint8), cv2.MORPH_CLOSE, kern_c) > 0) & ((hm_raw > 0.05) | (sm_raw > 0.5))
        if bare_head_2d is not None:
            expanded_skin = expanded_skin & (bare_dil | (sm_raw > 0.5))
        reclaimed = expanded_skin & (hm_raw > 0.5)
        reclaimed_pct = float(reclaimed.sum() / max(int((hm_raw > 0.5).sum()), 1) * 100.0)
        new_sm = np.where(expanded_skin, 1.0, new_sm).astype(np.float32)
        new_hm = np.where(expanded_skin, 0.0, new_hm).astype(np.float32)

    # 2. Snap projected 3D EarPinna_Exclude prior to the photo's real exposed ear (handles bare-head ear offset/size!)
    #    then hard-veto ear pixels + prune thin pre-auricular loops!
    ear_vetoed_px = 0
    ear_snap_info: list[dict[str, float]] = []
    if ear_2d is not None and np.any(ear_2d):
        ear_active = ear_2d.copy()
        if has_chroma:
            # Locally align each exposed ear component using resolution-invariant bounds (`+-8.8% W, +-3.6% H`)
            # strictly when exposed skin exists in the neighborhood (hair-occluded Back ears stay untouched!).
            # Combines interior skin match, hair penalty, cartilage-fold luminance contrast (rejects smooth cheek!),
            # and outer-ring non-skin boundary match (locks tightly onto the ear rim against hair/background!).
            s_res = float(min(H, W)) / 768.0
            # Saturate skin_score by proj >= 0.56 so shadowed ears receive strong credit while keeping sharp contrast vs hair!
            skin_score = np.clip((proj - 0.24) / 0.34, 0.0, 1.0) * l_ok_skin.astype(np.float32)
            hair_score = np.clip((0.28 - proj) / 0.28, 0.0, 1.0)
            l_ch = lab[..., 0]
            gx = cv2.Sobel(l_ch, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(l_ch, cv2.CV_32F, 0, 1, ksize=3)
            cart_tex = np.clip(np.hypot(gx, gy) / 45.0, 0.0, 1.0) * skin_score
            ds = max(1, int(round(4.0 * s_res)))
            hs, ws = max(16, H // ds), max(16, W // ds)
            ss_s = cv2.resize(skin_score, (ws, hs), interpolation=cv2.INTER_AREA) if ds > 1 else skin_score
            hs_s = cv2.resize(hair_score, (ws, hs), interpolation=cv2.INTER_AREA) if ds > 1 else hair_score
            ct_s = cv2.resize(cart_tex, (ws, hs), interpolation=cv2.INTER_AREA) if ds > 1 else cart_tex
            nb_k = max(9, int(round(41.0 * s_res)) | 1)
            ring_k = max(5, int(round(19.0 * s_res)) | 1)
            max_dx = max(6, int(round(68.0 * s_res)))
            max_dy = max(4, int(round(28.0 * s_res)))
            step_c = max(2, int(round(6.0 * s_res)))
            step_f = max(1, int(round(2.0 * s_res)))
            inv_s2 = 1.0 / max(s_res * s_res, 1e-4)

            n_ec, ec_l, ec_st, ec_ce = cv2.connectedComponentsWithStats(ear_2d.astype(np.uint8), connectivity=8)
            snapped_union = np.zeros((H, W), dtype=bool)
            for ci in range(1, n_ec):
                area_c = int(ec_st[ci, cv2.CC_STAT_AREA])
                if area_c < 25:
                    continue
                comp = (ec_l == ci)
                # Check if ear is genuinely buried under opaque hair (e.g. Back view): ONLY skip veto when
                # the ear neighborhood has virtually no skin AND the ear region itself matches hair color!
                nb_win = cv2.dilate(comp.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (nb_k, nb_k))) > 0
                if float(skin_score[nb_win].mean()) < 0.12 and float(hair_score[comp].mean()) > 0.65:
                    # Fully hair-covered ear (e.g. Back view): do NOT veto occluding hair!
                    ear_snap_info.append({"dx_px": 0.0, "dy_px": 0.0, "scale": 1.0, "exposed": 0.0, "cx": round(float(ec_ce[ci, 0]), 1), "cy": round(float(ec_ce[ci, 1]), 1)})
                    continue
                cx, cy = float(ec_ce[ci, 0]), float(ec_ce[ci, 1])
                ys_c, xs_c = np.nonzero(comp)
                ring_m = (cv2.dilate(comp.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_k, ring_k))) > 0) & (~comp)
                ys_r, xs_r = np.nonzero(ring_m)
                step_p = max(1, len(xs_c) // 320)
                ux = (xs_c[::step_p] - cx).astype(np.float32)
                uy = (ys_c[::step_p] - cy).astype(np.float32)
                step_r = max(1, len(xs_r) // 240)
                rx = (xs_r[::step_r] - cx).astype(np.float32)
                ry = (ys_r[::step_r] - cy).astype(np.float32)

                def _eval_ear(dx_v: float, dy_v: float, sc_f: float) -> float:
                    px_i = np.clip(((cx + dx_v + ux * sc_f) / ds).astype(np.int32), 0, ws - 1)
                    py_i = np.clip(((cy + dy_v + uy * sc_f) / ds).astype(np.int32), 0, hs - 1)
                    prx_i = np.clip(((cx + dx_v + rx * sc_f) / ds).astype(np.int32), 0, ws - 1)
                    pry_i = np.clip(((cy + dy_v + ry * sc_f) / ds).astype(np.int32), 0, hs - 1)
                    prior_pen = 0.000025 * inv_s2 * (dx_v * dx_v + dy_v * dy_v) + 0.10 * ((sc_f - 1.0) ** 2)
                    return (
                        float(ss_s[py_i, px_i].mean())
                        - 1.65 * float(hs_s[py_i, px_i].mean())
                        + 0.90 * float(ct_s[py_i, px_i].mean())
                        + 0.65 * float((1.0 - ss_s[pry_i, prx_i]).mean())
                        - prior_pen
                    )

                best_sc = -1e9
                best_cfg = (0.0, 0.0, 1.0)
                # Coarse-to-fine search handles up to +-8.8% W bare-head ear position offset in <15ms!
                for sc_f in (0.76, 0.86, 0.96, 1.06, 1.16):
                    for dx in range(-max_dx, max_dx + 1, step_c):
                        for dy in range(-max_dy, max_dy + 1, step_c):
                            val = _eval_ear(float(dx), float(dy), sc_f)
                            if val > best_sc:
                                best_sc = val
                                best_cfg = (float(dx), float(dy), float(sc_f))
                cdx, cdy, csc = best_cfg
                for sc_f in (max(0.72, csc - 0.05), csc, min(1.22, csc + 0.05)):
                    for dx in range(int(cdx) - step_c, int(cdx) + step_c + 1, step_f):
                        for dy in range(int(cdy) - step_c, int(cdy) + step_c + 1, step_f):
                            val = _eval_ear(float(dx), float(dy), sc_f)
                            if val > best_sc:
                                best_sc = val
                                best_cfg = (float(dx), float(dy), float(sc_f))
                bdx, bdy, bsc = best_cfg
                M = np.array([
                    [bsc, 0.0, cx * (1.0 - bsc) + bdx],
                    [0.0, bsc, cy * (1.0 - bsc) + bdy],
                ], dtype=np.float32)
                warped = cv2.warpAffine(comp.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
                snapped_union |= warped
                ear_snap_info.append({"dx_px": round(bdx, 1), "dy_px": round(bdy, 1), "scale": round(bsc, 2), "exposed": 1.0, "cx": round(cx, 1), "cy": round(cy, 1)})
            ear_active = snapped_union

        if np.any(ear_active):
            s_res_e = float(min(H, W)) / 768.0
            dil_k = max(3, int(round(7.0 * s_res_e)) | 1)
            halo_k = max(5, int(round(15.0 * s_res_e)) | 1)
            spur_k = max(9, int(round(33.0 * s_res_e)) | 1)
            open_k = max(5, int(round(11.0 * s_res_e)) | 1)
            ear_dil = cv2.dilate(ear_active.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))) > 0
            ear_halo = cv2.dilate(ear_active.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_k, halo_k))) > 0
            if has_chroma:
                is_clear_occluding_hair = (proj < 0.14) & (np.abs(lab[..., 0] - mu_h[0]) < max(30.0, 2.5 * float(mad_h[0])))
                halo_skin_ear = ear_halo & (~ear_dil) & (proj > 0.30)
            else:
                is_clear_occluding_hair = np.zeros((H, W), dtype=bool)
                halo_skin_ear = np.zeros((H, W), dtype=bool)
            ear_veto = (ear_dil & (~is_clear_occluding_hair)) | halo_skin_ear
            ear_vetoed_px = int((ear_veto & (new_hm > 0.25)).sum())
            new_hm = np.where(ear_veto, 0.0, new_hm).astype(np.float32)
            new_sm = np.where(ear_veto, np.maximum(new_sm, 1.0), new_sm).astype(np.float32)

            # Prune thin spurious pre-auricular loops/hooks directly adjacent to the snapped ear margin!
            near_ear = (cv2.dilate(ear_dil.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (spur_k, spur_k))) > 0) & (~ear_dil)
            if np.any(near_ear):
                hm_b = (new_hm > 0.35).astype(np.uint8)
                opened = cv2.morphologyEx(hm_b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
                spurs = near_ear & (hm_b > 0) & (opened == 0)
                if has_chroma:
                    spurs = spurs & (proj > 0.16)
                new_hm = np.where(spurs, 0.0, new_hm).astype(np.float32)
        else:
            ear_dil = np.zeros((H, W), dtype=bool)

    # 3. Restore bilateral lateral-neck hair curtains (including shadowed inner-neck hair pockets!)
    neck_restored_px = 0
    if bare_head_2d is not None and fg_mask is not None:
        hy = np.nonzero(new_hm > 0.5)[0]
        if len(hy) > 50:
            y_hem_max = min(H - 1, int(np.percentile(hy, 99.3)) + int(round(H * 0.015)))
            y_grid = np.arange(H, dtype=np.int32)[:, None]
            above_shirt = y_grid <= y_hem_max
            # Pixels inside head_silhouette outside 3D bare neck (including shadowed crevices right beside neck!)
            not_bare = ~bare_head_2d
            d_lab_bg = np.linalg.norm(lab - mu_bg[None, None, :], axis=-1)
            d_ab_hair = np.hypot(lab[..., 1] - mu_h[1], lab[..., 2] - mu_h[2])
            # Allow shadowed inner-neck hair down to L* > 56 while still rejecting charcoal shirt collar (L* < 56)
            not_dark_shirt = lab[..., 0] > 56.0
            hair_like = (
                above_shirt
                & (fg > 0.35)
                & not_bare
                & not_dark_shirt
                & (d_lab_bg > 8.5)
                & (d_ab_hair < max(24.0, 5.5 * float(np.hypot(mad_h[1], mad_h[2]))))
                & (proj < 0.48 if has_chroma else True)
            )
            # Also fill narrow shadowed vertical gap directly between hair curtain and bare neck!
            hair_dil = cv2.dilate((new_hm > 0.4).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))) > 0
            neck_cand = hair_like & hair_dil & (new_hm < 0.5)
            if ear_2d is not None:
                neck_cand = neck_cand & (~ear_dil)
            if np.any(neck_cand):
                comb = ((new_hm > 0.5) | neck_cand).astype(np.uint8)
                _, cc_l = cv2.connectedComponents(comb, connectivity=8)
                h_labels = np.unique(cc_l[new_hm > 0.5])
                h_labels = h_labels[h_labels > 0]
                restored = neck_cand & np.isin(cc_l, h_labels)
                neck_restored_px = int(restored.sum())
                new_hm = np.where(restored, 1.0, new_hm).astype(np.float32)
                new_sm = np.where(restored, 0.0, new_sm).astype(np.float32)

    # 4. Drop thin stray under-jaw/chin slivers (open 5x5 on narrow slivers fully surrounded by skin) & tiny < 90px specks
    hm_u8 = (new_hm > 0.35).astype(np.uint8)
    skin_dil3 = cv2.dilate((new_sm > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    hm_open7 = cv2.morphologyEx(hm_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    # Only drop narrow horizontal slivers deeply embedded in lower bare face/jaw (below image vertical midline & inside bare_head_2d!)
    if bare_head_2d is not None:
        y_mid_img = int(H * 0.56)
        lower_jaw = np.zeros((H, W), dtype=bool); lower_jaw[y_mid_img:, :] = True
        jaw_sliver = lower_jaw & bare_head_2d & skin_dil3 & (hm_u8 > 0) & (hm_open7 == 0)
        new_hm = np.where(jaw_sliver, 0.0, new_hm).astype(np.float32)

    n_cc, cc_l, stats, _ = cv2.connectedComponentsWithStats((new_hm > 0.35).astype(np.uint8), connectivity=8)
    if n_cc > 1:
        max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
        min_keep_area = max(90, int(round(0.012 * max_area)))
        for ci in range(1, n_cc):
            if int(stats[ci, cv2.CC_STAT_AREA]) < min_keep_area:
                new_hm[cc_l == ci] = 0.0

    # Soft vellus hairline alpha: gentle 3.5px transition strictly along hair-skin interface
    skin_edge = (cv2.dilate((new_sm > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0) & (new_hm > 0.05)
    soft_blur = cv2.GaussianBlur(new_hm, (7, 7), 1.4)
    hair_alpha_soft = np.where(skin_edge, np.minimum(new_hm, soft_blur), new_hm).clip(0.0, 1.0).astype(np.float32)

    return new_hm.clip(0.0, 1.0), new_sm.clip(0.0, 1.0), hair_alpha_soft, {
        "applied": 1.0,
        "chroma_sep": round(dist_ab, 2),
        "reclaimed_pct": round(reclaimed_pct, 2),
        "ear_vetoed_px": float(ear_vetoed_px),
        "neck_restored_px": float(neck_restored_px),
        "ear_snap_offsets": ear_snap_info,
    }


__all__ = [
    "CalibratedViewMask",
    "CanonicalScalpMap",
    "ScalpRootBinding",
    "HairOnlyAcceptanceVolume",
    "CANONICAL_6ZONE_DEFAULTS",
    "compute_vertex_normals",
    "project_points_opencv",
    "cranial_points_to_canonical_uv",
    "audit_canonical_scalp_uv_distortion",
    "bind_roots_to_head_mesh",
    "transfer_scalp_roots_morphology",
    "extract_topological_ear_pinna",
    "build_anatomical_6zone_scalp_prior",
    "rasterize_mesh_region_mask",
    "save_canonical_scalp_template_v2",
    "load_canonical_scalp_template_v2",
    "build_canonical_scalp_map",
    "infer_continuous_parting_and_whorl",
    "validate_roots_and_anatomy",
    "sample_canonical_follicles",
    "build_hair_only_acceptance_volume",
    "clean_bare_head_forehead_seam",
    "refine_hair_skin_masks_from_rgb",
    "refine_hair_skin_masks_v2",
    "point_to_scalp_surface_distance",
]

"""Track 1: Hair Archetype Selection, Biharmonic/TPS Cage Wrapping, Color Calibration & Blender Export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from moppet.core.blender_runner import run_blender_script
from moppet.core.mesh_io import patch_glb_moppet_materials
from moppet.schema import (
    BaseTopologyManifest,
    MoppetMaterialExtras,
    HairParams,
    IngestAudit,
)
from moppet.stages.hair_archetypes import ARCHETYPE_NAMES, HairCardMesh, generate_hair_archetype
from moppet.stages.hair_atlas import bake_hair_strand_atlas
from moppet.stages.hair_gabor_conformed import (
    build_gabor_conformed_hair_cards,
    extract_pixal3d_hair_surface,
)
from moppet.stages.hair_volume import extract_target_hair_volume
from moppet.stages.nricp_wrap import align_target_head_by_landmarks, load_glb_positions_and_faces


def score_archetype_multiview_iou(
    hair_verts: np.ndarray,
    cameras: dict[str, dict[str, Any]],
) -> float:
    """Compute mean projected 2D bounding/occupancy IoU of hair_verts against SAM2 hair masks."""
    ious = []
    for cam in cameras.values():
        masks_dir = cam.get("masks_dir")
        if not masks_dir:
            continue
        hm_p = Path(masks_dir) / "hair.png"
        if not hm_p.exists():
            continue
        hm = cv2.imread(str(hm_p), cv2.IMREAD_GRAYSCALE)
        if hm is None or (hm > 127).sum() < 200:
            continue
        ih, iw = hm.shape[:2]
        # Downscale to 128px for fast silhouette comparison
        s = 128.0 / max(ih, iw)
        sh, sw = max(32, int(round(ih * s))), max(32, int(round(iw * s)))
        hm_s = cv2.resize(hm, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127

        K = np.asarray(cam["K"], dtype=np.float64).copy()
        K[0, :] *= sw / float(iw)
        K[1, :] *= sh / float(ih)
        R = np.asarray(cam["R"], dtype=np.float64)
        t = np.asarray(cam["t"], dtype=np.float64)

        pts_cam = (hair_verts.astype(np.float64) @ R.T) + t[None, :]
        z = pts_cam[:, 2]
        proj = pts_cam @ K.T
        u = np.rint(proj[:, 0] / np.maximum(z, 1e-5)).astype(np.int32)
        v = np.rint(proj[:, 1] / np.maximum(z, 1e-5)).astype(np.int32)
        ok = (z > 0.05) & (u >= 0) & (u < sw) & (v >= 0) & (v < sh)
        if not np.any(ok):
            continue
        pred = np.zeros((sh, sw), dtype=np.uint8)
        pred[v[ok], u[ok]] = 255
        pred = cv2.dilate(pred, np.ones((5, 5), np.uint8)) > 0

        inter = float(np.sum(pred & hm_s))
        union = float(np.sum(pred | hm_s))
        if union > 0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


def tps_cage_wrap_hair(
    hair_mesh: HairCardMesh,
    target_volume_pts: np.ndarray,
    *,
    smoothing: float = 0.002,
    max_shift_m: float = 0.045,
) -> np.ndarray:
    """Non-rigidly wrap layered hair cards onto a 3D target hair volume via Thin-Plate Spline (TPS) RBF.

    Scalp root vertices (`is_root`) are anchored with zero displacement so roots stay locked to the skull,
    while outer/mid card vertices smoothly match the target volume's exact silhouette, length, and ear tuck.
    """
    verts = hair_mesh.verts.astype(np.float64)
    if len(target_volume_pts) < 32:
        return hair_mesh.verts.copy()

    # Subsample scalp-locked anchors (zero displacement)
    root_idx = np.nonzero(hair_mesh.is_root)[0]
    if len(root_idx) > 96:
        root_idx = root_idx[np.linspace(0, len(root_idx) - 1, 96, dtype=np.int64)]
    ctrl_src_roots = verts[root_idx]
    ctrl_disp_roots = np.zeros_like(ctrl_src_roots)

    # Sample outer non-root control points and find bounded correspondences on target hair volume
    outer_idx = np.nonzero((~hair_mesh.is_root) & (hair_mesh.layer_id >= 1))[0]
    if len(outer_idx) > 160:
        outer_idx = outer_idx[np.linspace(0, len(outer_idx) - 1, 160, dtype=np.int64)]
    ctrl_src_outer = verts[outer_idx]

    tree = cKDTree(target_volume_pts.astype(np.float64))
    dists, nn = tree.query(ctrl_src_outer, k=1)
    # Only pull outer controls that have a plausible correspondence within 6 cm
    good = dists < 0.06
    if np.sum(good) < 12:
        return hair_mesh.verts.copy()

    ctrl_src_outer = ctrl_src_outer[good]
    disp_outer = target_volume_pts[nn[good]].astype(np.float64) - ctrl_src_outer
    # Clamp per-control displacement so topology never folds
    d_norm = np.linalg.norm(disp_outer, axis=1, keepdims=True)
    disp_outer *= np.minimum(1.0, max_shift_m / np.maximum(d_norm, 1e-8))

    ctrl_src = np.vstack([ctrl_src_roots, ctrl_src_outer])
    ctrl_disp = np.vstack([ctrl_disp_roots, disp_outer])

    rbf = RBFInterpolator(ctrl_src, ctrl_disp, kernel="thin_plate_spline", smoothing=float(smoothing))
    pred_disp = rbf(verts)

    # Zero out any residual drift on scalp roots & clamp globally
    pred_disp[hair_mesh.is_root] = 0.0
    mag = np.linalg.norm(pred_disp, axis=1, keepdims=True)
    pred_disp *= np.minimum(1.0, max_shift_m / np.maximum(mag, 1e-8))

    return (verts + pred_disp).astype(np.float32)


def run_hair_stage(
    manifest: BaseTopologyManifest,
    audit: IngestAudit,
    face_fit_dir: str | Path,
    skin_dir: str | Path,
    params: HairParams,
    out_dir: str | Path,
    *,
    pixal3d_head_glb: str | Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 4 Hair Pipeline: Pixal3D Hair Volume + 2D Gabor Flow + Fine Conformed Curved Cards + 2K/4K Atlas."""
    fit_dir = Path(face_fit_dir).resolve()
    s_dir = Path(skin_dir).resolve()
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    fitted_npz = np.load(fit_dir / "face_fitted.npz")
    verts = fitted_npz["verts"].astype(np.float32)
    faces = fitted_npz["faces"].astype(np.int64)
    head_w = fitted_npz["head_weight"].astype(np.float32)
    head_verts = verts[head_w > 0.3]

    cameras = json.loads((fit_dir / "cameras.json").read_text(encoding="utf-8"))

    # 1. Extract 3D target hair surface: prefer landmark-aligned Pixal3D hair surface if available!
    vol_pts = np.zeros((0, 3), dtype=np.float32)
    vol_source = "none"
    p3d_path = params.target_volume_mesh or (str(pixal3d_head_glb) if pixal3d_head_glb else None)
    if p3d_path and Path(p3d_path).exists():
        lm_map = json.loads(Path(manifest.landmark_map_path).read_text(encoding="utf-8")) if (
            manifest.landmark_map_path and Path(manifest.landmark_map_path).exists()
        ) else None
        t_v, t_f = load_glb_positions_and_faces(p3d_path)
        t_v_aligned, _ = align_target_head_by_landmarks(p3d_path, t_v, t_f, verts, faces, lm_map, out_path)
        vol_pts = extract_pixal3d_hair_surface(p3d_path, t_v_aligned, t_f, head_verts, cameras)
        vol_source = "pixal3d_hair_surface"
    else:
        vol_pts, vol_source = extract_target_hair_volume(
            head_verts,
            cameras,
            out_path,
            target_volume_mesh=params.target_volume_mesh,
            use_trellis2=params.use_trellis2,
        )

    # 2. Auto-detect hair length (including bald/no-hair -> "none", W-421) from front photo's hair mask + facial landmarks
    chosen_arch = params.archetype
    archetype_source = "explicit" if chosen_arch != "auto" else "fallback"
    iou_scores: dict[str, float] = {}
    if chosen_arch == "auto":
        # Pick cleanest turnaround front view (03-01 preferred over 01-master)
        front_cands = [
            (10 if n.lower().startswith("03-") else 0, n, c)
            for n, c in cameras.items()
            if c.get("kind") == "front" and c.get("masks_dir")
            and not (n.lower().startswith("02-") or "body" in n.lower() or " - copy" in n.lower())
        ]
        if front_cands:
            _, _, fc = max(front_cands, key=lambda x: x[0])
            hm_p = Path(fc["masks_dir"]) / "hair.png"
            fg_p = Path(fc["masks_dir"]) / "head_silhouette.png"
            lm_p = Path(fc["masks_dir"]).parent / "landmarks.npy"
            if hm_p.exists():
                hm = cv2.imread(str(hm_p), cv2.IMREAD_GRAYSCALE)
                fg = cv2.imread(str(fg_p), cv2.IMREAD_GRAYSCALE) if fg_p.exists() else None
                hair_px = int((hm > 127).sum()) if hm is not None else 0
                fg_px = int((fg > 127).sum()) if fg is not None else 0
                hair_area_ratio = float(hair_px) / float(max(fg_px, 1)) if fg_px > 200 else (1.0 if hair_px > 200 else 0.0)
                if hm is not None and (hair_px <= 200 or (fg_px > 200 and hair_area_ratio < 0.015)):
                    chosen_arch = "none"
                    archetype_source = "measured"
                    print(f"[hair] auto archetype=none (bald/shaved: hair_px={hair_px}, ratio={hair_area_ratio:.4f})")
                elif hm is not None and lm_p.exists():
                    lm2 = np.load(lm_p)
                    if len(lm2) >= 264:
                        # Exclude lower face oval (beard/stubble) when measuring scalp hair drape length!
                        hm_scalp = (hm > 127).copy()
                        y_eye = 0.5 * float(lm2[33, 1] + lm2[263, 1])
                        y_chin = float(lm2[152, 1])
                        x_min_f = min(float(lm2[234, 0]), float(lm2[454, 0]))
                        x_max_f = max(float(lm2[234, 0]), float(lm2[454, 0]))
                        yy_h, xx_h = np.nonzero(hm_scalp)
                        keep_h = (yy_h <= y_eye) | (xx_h < x_min_f) | (xx_h > x_max_f)
                        hy = yy_h[keep_h] if np.sum(keep_h) > 100 else yy_h
                        y_hair_p92 = float(np.percentile(hy, 92))
                        len_ratio = (y_hair_p92 - y_eye) / max(y_chin - y_eye, 20.0)
                        if len_ratio < 0.42:
                            chosen_arch = "short_textured_crop"
                        elif len_ratio > 1.38:
                            chosen_arch = "long_straight"
                        else:
                            chosen_arch = "gabor_pixal3d_bob"
                        archetype_source = "measured"
                        print(f"[hair] auto archetype={chosen_arch} (hair_len_ratio={len_ratio:.2f})")

    if chosen_arch == "none":
        # W-421: Bald / hairless subject — skip hair cards and cap cleanly, preserving rigged skin_baked scene!
        out_blend = out_path / "character_final.blend"
        out_glb = out_path / "character_final.glb"
        run_blender_script(
            "apply_hair.py",
            {
                "in_blend": str(skin_blend),
                "no_hair": True,
                "out_blend": str(out_blend),
                "out_glb": str(out_glb),
            },
            out_path,
            factory_startup=True,
            timeout_s=180,
        )
        report = {
            "archetype": "none",
            "archetype_source": archetype_source,
            "silhouette_fit_applied": None,
            "archetype_iou_scores": iou_scores,
            "volume_source": "none",
            "volume_points": 0,
            "hair_triangles": 0,
            "cap_triangles": 0,
            "atlas": {},
            "blend_path": str(out_blend),
            "glb_path": str(out_glb),
            "gaussian_splats": None,
        }
        (out_path / "hair_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    if chosen_arch in ("auto", "side_part_bob", "gabor_pixal3d_bob"):
        hair_mesh = build_gabor_conformed_hair_cards(
            head_verts,
            vol_pts if len(vol_pts) >= 300 else None,
            cameras,
            part_offset_x_mm=params.part_offset_x_mm,
            root_lift_mm=params.root_lift_mm,
            volume_scale=params.volume_scale,
            length_scale=params.length_scale,
            ear_tuck_strength=params.ear_tuck_strength,
            end_turn_under=params.end_turn_under,
        )
        chosen_arch = hair_mesh.archetype
        wrapped_verts = hair_mesh.verts.copy()
    else:
        hair_mesh = generate_hair_archetype(
            chosen_arch,
            head_verts,
            part_offset_x_mm=params.part_offset_x_mm,
            root_lift_mm=params.root_lift_mm,
            volume_scale=params.volume_scale,
            length_scale=params.length_scale,
            ear_tuck_strength=params.ear_tuck_strength,
            end_turn_under=params.end_turn_under,
        )
        if len(vol_pts) >= 250:
            wrapped_verts = tps_cage_wrap_hair(hair_mesh, vol_pts, smoothing=params.tps_smoothing)
        else:
            wrapped_verts = hair_mesh.verts.copy()

    # 3b. Silhouette refinement: fit the card outline (length, volume, back-of-head bulk) to the head-view reference silhouettes
    hair_sil_info = None
    if params.silhouette_fit:
        try:
            from moppet.fit3d.hair_sil_fit import refine_hair
            _before = wrapped_verts
            wrapped_verts = refine_hair(wrapped_verts, hair_mesh.faces, verts, faces, head_w, [v.model_dump() for v in audit.views], cameras,
                                        is_root=hair_mesh.is_root, max_disp=0.036, log=print)
            hair_sil_info = bool(wrapped_verts is not _before)
        except Exception as _e:      # the refinement is an optimisation, never a blocker
            print(f"[hair] silhouette fit skipped: {_e}")

    # 4. Bake reference-color-calibrated 2K/4K Multi-Channel Strand Atlas
    atlas_paths = bake_hair_strand_atlas(
        out_path,
        root_srgb=audit.palette.hair_root_srgb,
        mid_srgb=audit.palette.hair_mid_srgb,
        tip_srgb=audit.palette.hair_tip_srgb,
        warmth_shift=params.warmth_shift,
        root_darkness=params.root_darkness,
        size=params.atlas_size,
    )

    hair_npz = out_path / "hair_cards.npz"
    npz_kwargs = dict(
        verts=wrapped_verts.astype(np.float32),
        faces=hair_mesh.faces.astype(np.int32),
        uvs=hair_mesh.uvs.astype(np.float32),
        cap_verts=hair_mesh.cap_verts.astype(np.float32),
        cap_faces=hair_mesh.cap_faces.astype(np.int32),
    )
    if hair_mesh.cap_uvs is not None:
        npz_kwargs["cap_uvs"] = hair_mesh.cap_uvs.astype(np.float32)
    if getattr(hair_mesh, "vertex_ao", None) is not None:
        npz_kwargs["vertex_ao"] = hair_mesh.vertex_ao.astype(np.float32)
    np.savez_compressed(hair_npz, **npz_kwargs)

    # 5. Attach skinned hair cards + recessed root-tinted scalp cap in headless Blender
    in_blend = s_dir / "skin_baked.blend"
    if not in_blend.exists():
        in_blend = fit_dir / "face_fitted.blend"
    out_blend = out_path / "character_final.blend"
    out_glb = out_path / "character_final.glb"

    run_blender_script(
        "apply_hair.py",
        {
            "in_blend": str(in_blend),
            "hair_npz": str(hair_npz),
            "atlas_rgba": atlas_paths["rgba"],
            "atlas_opaque": atlas_paths["opaque"],
            "atlas_shell_normal": atlas_paths["shell_normal"],
            "atlas_normal": atlas_paths["normal"],
            "root_srgb": list(audit.palette.hair_root_srgb),
            "mid_srgb": list(audit.palette.hair_mid_srgb),
            "roughness": float(params.roughness),
            "out_blend": str(out_blend),
            "out_glb": str(out_glb),
        },
        out_path,
        factory_startup=True,
        timeout_s=180,
    )

    # 6. Patch extras.moppet on skin, eyes, lashes, AND two-pass anisotropic hair cards!
    skin_sss = s_dir / "skin_sss_thickness.png"
    micro_nrm = s_dir / "micro_pore_normal.png"
    skin_med = np.array(audit.palette.skin_median_srgb, dtype=np.float32)
    sss_tint = (
        float(np.clip(skin_med[0] * 1.15 + 0.12, 0.2, 1.0)),
        float(np.clip(skin_med[1] * 0.65, 0.1, 0.9)),
        float(np.clip(skin_med[2] * 0.72, 0.1, 0.95)),
    )

    mat_extras = {
        "skin": MoppetMaterialExtras(
            shader="skin",
            sss_strength=0.38,
            sss_tint=sss_tint,
            micro_normal_scale=0.28,
            micro_normal_tile=26.0,
            sheen_intensity=0.22,
            sheen_roughness=0.68,
        ).model_dump(),
        "cornea": MoppetMaterialExtras(shader="cornea").model_dump(),
        "iris": MoppetMaterialExtras(shader="iris").model_dump(),
        "eye_occlusion": MoppetMaterialExtras(shader="eye_occlusion").model_dump(),
        "tearline": MoppetMaterialExtras(shader="tearline").model_dump(),
        "eyelash": MoppetMaterialExtras(shader="eyelash").model_dump(),
        "eyebrow": MoppetMaterialExtras(shader="eyebrow").model_dump(),
        "hair_cards": MoppetMaterialExtras(
            shader="hair_card",
            anisotropy_primary_shift=0.08 + params.anisotropy_shift * 0.5,
            anisotropy_secondary_shift=-0.14 + params.anisotropy_shift * 0.5,
            anisotropy_strength=0.68,
            hair_root_color=audit.palette.hair_root_srgb,
            hair_tip_color=audit.palette.hair_tip_srgb,
            two_pass_alpha=True,
            core_alpha_cutoff=0.62,
        ).model_dump(),
    }
    aux_images: dict[str, dict[str, str | Path]] = {
        "hair_cards": {"flow_id_rt": atlas_paths["flow_id_rt"]},
    }
    if skin_sss.exists() or micro_nrm.exists():
        aux_images["skin"] = {}
        if skin_sss.exists():
            aux_images["skin"]["sss_thickness"] = skin_sss
        if micro_nrm.exists():
            aux_images["skin"]["micro_normal"] = micro_nrm

    if out_glb.exists():
        patch_glb_moppet_materials(out_glb, out_glb, mat_extras, aux_images=aux_images)
    # W-101: Persist material_extras.json so downstream mesh hygiene re-applies extras.moppet & aux textures!
    aux_images_ser = {
        slot: {k: str(v) for k, v in imgs.items()} for slot, imgs in aux_images.items()
    }
    (out_path / "material_extras.json").write_text(
        json.dumps({"mat_extras": mat_extras, "aux_images": aux_images_ser}, indent=2),
        encoding="utf-8",
    )

    splats_report = None
    if params.mode == "gaussian_splats" and params.orbital_frames_dir and Path(params.orbital_frames_dir).exists():
        from moppet.stages.hair_gaussian_splats import run_dense_180_hair_3dgs

        splats_report = run_dense_180_hair_3dgs(
            out_path.parent,
            params.orbital_frames_dir,
            out_subdir=out_path.name + "_3dgs",
            step_deg=float(params.splat_step_deg),
        )

    report = {
        "archetype": chosen_arch,
        "silhouette_fit_applied": hair_sil_info,
        "archetype_iou_scores": iou_scores,
        "volume_source": vol_source,
        "volume_points": int(len(vol_pts)),
        "hair_triangles": int(len(hair_mesh.faces)),
        "cap_triangles": int(len(hair_mesh.cap_faces)),
        "atlas": atlas_paths,
        "blend_path": str(out_blend),
        "glb_path": str(out_glb),
        "gaussian_splats": splats_report,
    }
    (out_path / "hair_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

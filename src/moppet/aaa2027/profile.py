"""Versioned evaluation profile, critical failure gates, runtime budgets, and asset schema for AAA 2027."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from moppet.aaa2027.state import ensure_workspace_dirs, quality_root, sha256_file

EVALUATION_PROFILE: dict[str, Any] = {
    "profile_version": "1.0.0",
    "target": "AAA2027_HEAD_NO_SCALP_HAIR",
    "scope": {
        "included": [
            "head_and_neck_geometry",
            "production_topology_and_uvs",
            "delighted_pbr_skin_materials",
            "multilayer_skin_shader",
            "4layer_optical_eyes_lids_tearfilm_lashes",
            "lips_teeth_gums_tongue_oral_cavity",
            "tertiary_pores_eyebrows_facial_vellus",
            "anatomical_facial_and_neck_rig",
            "dynamic_wrinkle_maps_and_strain_shading",
            "webgpu_directed_lighting_runtime_and_workbench",
            "progressive_lods_and_resource_budgets",
            "headless_dag_and_license_audit",
        ],
        "excluded": [
            "scalp_hair",
            "full_body_certification",
        ],
    },
    "canonical_render_profile": {
        "units": "metres",
        "axes": {"up": "+Z", "front": "-Y", "left": "+X"},
        "camera": {
            "sensor_fit": "HORIZONTAL",
            "sensor_width_mm": 36.0,
            "focal_length_mm": 85.0,
            "portrait_distance_m": 0.85,
            "closeup_distance_m": 0.38,
            "resolution_px": [1024, 1024],
            "contact_sheet_tile_px": 512,
        },
        "color_management": {
            "working_space": "Linear Rec.709",
            "reference_view_transform": "AgX",
            "runtime_tone_mapping": "ACESFilmic / directed-lighting displayOf",
            "exposure_ev": 0.0,
            "white_balance_k": 5600,
        },
        "lighting_rigs": [
            "neutral_diffuse",
            "hard_side",
            "backlight",
            "daylight",
            "low_light",
        ],
        "diagnostic_passes": ["clay", "normal", "albedo", "wireframe"],
        "camera_angles": [
            "front",
            "45_left",
            "45_right",
            "profile_left",
            "profile_right",
            "back",
            "closeup_eyes_lips",
        ],
        "offline_reference_renderer": "Blender 5.3 Cycles OptiX (64 spp, OpenImageDenoise)",
        "runtime_renderer": "Three.js r187 WebGPU + directed-lighting + Directed Workbench",
    },
    "reference_platform": {
        "label": "PROVISIONAL_DESKTOP_WEBGPU_1440P60",
        "is_shipping_certified": False,
        "hardware": {
            "gpu": "NVIDIA GeForce RTX 4090 (24 GiB)",
            "cpu": "AMD Ryzen 9 7950X3D 16-Core",
            "os": "Windows 11",
            "browser": "Google Chrome WebGPU",
        },
        "budgets": {
            "resolution": [2560, 1440],
            "target_fps": 60,
            "whole_scene_p95_frame_ms_max": 16.67,
            "hero_head_incremental_p95_ms_max": 2.0,
            "hero_head_resident_gpu_mib_max": 256.0,
            "max_samplers_per_stage": 16,
            "cold_asset_gen_max_s": 600.0,
            "cold_asset_gen_vram_mib_max": 20480.0,
            "gameplay_scene_character_count": 3,
            "gameplay_camera_distance_m": 1.6,
            "closeup_camera_distance_m": 0.45,
        },
    },
    "stage_thresholds": {
        "G01_input_consistency": {
            "calibrated_mv_landmark_reproj_median_iod_pct_max": 2.0,
            "calibrated_mv_landmark_reproj_p95_iod_pct_max": 5.0,
            "identity_cosine_min": 0.80,
            "min_resolution_px": 256,
        },
        "G02_master_geometry": {
            "calibrated_surface_median_mm_max": 1.5,
            "calibrated_surface_p95_mm_max": 4.0,
            "max_unexpected_disconnected_skin_components": 0,
            "max_degenerate_faces": 0,
            "max_non_finite_vertices": 0,
            "max_skin_self_intersections": 0,
        },
        "G03_topology_uv_bake": {
            "max_unintended_uv_overlaps": 0,
            "max_flipped_uv_tris": 0,
            "min_face_texel_share_pct": 40.0,
            "min_uv_padding_px": 8,
            "roundtrip_max_vertex_drift_mm": 0.05,
        },
        "G04_relightable_materials": {
            "relighting_shadow_shift_correlation_min": 0.65,
            "calibrated_relight_lab_de_improvement_vs_baseline": True,
            "max_metallic_on_skin": 0.01,
            "min_valid_uv_coverage_pct": 95.0,
        },
        "G05_skin_shader": {
            "energy_conservation_max_reflectance": 1.0,
            "backlit_ear_transmission_ratio_min": 1.15,
            "offline_vs_runtime_neutral_lab_de_max": 6.5,
        },
        "G06_eyes_lids_lashes": {
            "gaze_range_horizontal_deg": 25.0,
            "gaze_range_vertical_deg": 15.0,
            "max_unintended_eye_lid_penetration_mm": 0.25,
            "cornea_ior_reference": 1.376,
        },
        "G07_lips_oral_cavity": {
            "max_closed_mouth_teeth_bleed_px": 0,
            "min_teeth_gums_tris": 6000,
            "min_tongue_tris": 2000,
            "max_open_pose_penetration_mm": 0.30,
        },
        "G08_tertiary_brows_vellus": {
            "min_regional_pore_anisotropy_ratio": 1.15,
            "max_floating_brow_root_gap_mm": 0.8,
            "temporal_shimmer_mad_max": 0.015,
        },
        "G09_facial_neck_rig": {
            "min_arkit_controls": 52,
            "blink_closure_residual_gap_mm_max": 0.5,
            "max_new_interpenetration_tris": 0,
            "required_test_clips": [
                "neutral",
                "blink",
                "squint",
                "gaze_sweep",
                "smile",
                "frown",
                "surprise",
                "asymmetric",
                "speech_visemes",
                "jaw_open",
                "neck_turn_tilt",
            ],
        },
        "G10_dynamic_wrinkles": {
            "neutral_vs_g08_max_lab_de": 0.5,
            "min_expression_normal_delta_deg": 2.5,
            "asymmetry_isolation_ratio_min": 3.0,
        },
        "G11_runtime_integration": {
            "max_webgpu_console_errors": 0,
            "max_samplers_per_material": 16,
            "rig_check_must_pass": True,
        },
        "G12_lods_performance": {
            "lod_head_neck_targets": {
                "LOD0": [40000, 60000],
                "LOD1": [20000, 30000],
                "LOD2": [10000, 15000],
                "LOD3": [4000, 6000],
                "LOD4": [1500, 3000],
            },
            "lod_transition_silhouette_iou_min": 0.96,
            "repeated_load_unload_cycles": 10,
            "max_memory_growth_pct": 5.0,
        },
        "G14_blind_benchmark": {
            "min_unseen_identities": 50,
            "weighted_visual_mean_min": 9.0,
            "per_dimension_mean_min": 8.5,
            "lower_tail_p10_min": 8.5,
            "blind_ab_comparable_or_better_min": 0.80,
            "automatic_acceptance_rate_min": 0.95,
            "per_asset_weighted_min": 8.5,
            "per_asset_dim_min": 8.0,
            "critical_failures_certified_max": 0,
            "human_reviewers_required_for_shipping_cert": 3,
        },
    },
    "visual_rubric_weights": {
        "identity_and_proportions": 0.12,
        "anatomical_geometry_face_neck": 0.14,
        "base_textures_and_relightability": 0.10,
        "skin_shader_and_lighting_response": 0.14,
        "eyes_and_eyelid_integration": 0.14,
        "mouth_and_lips": 0.08,
        "tertiary_detail": 0.08,
        "facial_animation_and_dynamic_materials": 0.15,
        "temporal_stability_and_lod_continuity": 0.05,
    },
    "critical_failures": [
        "broken_anatomy",
        "gross_likeness_failure",
        "implausible_gaze",
        "missing_eye_or_mouth_parts",
        "visible_mesh_holes",
        "texture_corruption",
        "facial_motion_breakdown",
        "unlicensed_dependency",
        "unsupported_export",
        "renderer_crash",
        "security_or_provenance_failure",
    ],
    "regression_tolerances": {
        "max_new_critical_failures": 0,
        "max_visual_dimension_drop": 0.2,
        "max_identity_cosine_drop": 0.02,
        "max_p95_frame_time_increase_pct": 5.0,
        "numerical_reproducibility_vertex_mm": 0.05,
        "numerical_reproducibility_image_mae": 0.005,
    },
}

ASSET_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "AAA2027DigitalHumanAsset",
    "version": "1.0.0",
    "directory_contract": {
        "manifest.json": "Schema version, input/artifact SHA-256 hashes, lineage, licenses, confidence, metric scale",
        "source/": "Protected references or manifest pointers (never included in public runtime export)",
        "master/": "Dense master sculpt/displacement, canonical neutral mesh, master 4K/8K authoring maps",
        "materials/": "Material contract JSON (linear/sRGB rules, channel packing, dielectric F0, SSS distances, fallback)",
        "geometry/": "Separated head/neck, 4-layer eyes, oral cavity/teeth/gums/tongue, lashes, brows, vellus, LOD0..LOD4",
        "rig/": "Canonical skeleton, FACS/ARKit control mapping, morphs, pose-space correctives, dynamic wrinkle drivers",
        "runtime/": "Packaged GLB (with extras.moppet + WebGPU/WebGL fallback) + character.moppet.json sidecar",
        "previews/": "Neutral, multi-angle, 5-lighting, clay/normal/albedo/wireframe, close-up and motion renders",
        "validation/": "Objective metrics, mesh/blendshape/export/runtime checks, performance trace, pass/fail decision",
    },
    "intentional_open_boundaries": {
        "head_body_mesh": ["lower_torso_or_neck_base_cap", "eyelid_or_nostril_if_socket_backed"],
        "eye_occlusion": ["posterior_open_shell"],
        "eye_tearline": ["meniscus_strip_perimeter"],
        "eyelashes": ["card_or_strand_open_sheet"],
        "eyebrows": ["card_or_strand_open_sheet"],
        "vellus_hair": ["strand_or_card_open_sheet"],
        "oral_cavity": ["posterior_pharynx_cap"],
    },
    "material_channel_contract": {
        "skin_albedo": {"color_space": "sRGB", "bit_depth": 8, "channels": "RGB", "baked_lighting_allowed": False},
        "skin_normal": {"color_space": "Non-Color", "bit_depth": 8, "channels": "RGB_tangent_MikkTSpace_OpenGL_Y_up"},
        "skin_micro_normal": {"color_space": "Non-Color", "bit_depth": 8, "channels": "RGB_tiled_tangent"},
        "skin_displacement": {"color_space": "Non-Color", "bit_depth": 16, "channels": "R_height_meters_0.5_mid"},
        "skin_roughness": {"color_space": "Non-Color", "bit_depth": 8, "channels": "R_linear_roughness"},
        "skin_specular_f0": {"color_space": "Non-Color", "bit_depth": 8, "channels": "R_dielectric_f0_scale"},
        "skin_sss_thickness": {"color_space": "Non-Color", "bit_depth": 8, "channels": "R_transmission_thickness"},
        "skin_cavity": {"color_space": "Non-Color", "bit_depth": 8, "channels": "R_geometric_crease_ao"},
        "skin_zone_mask": {"color_space": "Non-Color", "bit_depth": 8, "channels": "RGBA_rough_sss_region_id"},
        "wrinkle_mask": {"color_space": "Non-Color", "bit_depth": 8, "channels": "RGB_brow_forehead_nasolabial"},
        "wrinkle_normal_set1": {"color_space": "Non-Color", "bit_depth": 8, "channels": "RGB_brow_furrow_squint"},
        "wrinkle_normal_set2": {"color_space": "Non-Color", "bit_depth": 8, "channels": "RGB_forehead_raise"},
        "wrinkle_normal_set3": {"color_space": "Non-Color", "bit_depth": 8, "channels": "RGB_smile_nasolabial_lip"},
    },
}


def write_evaluation_profile(qroot: Path | None = None) -> tuple[Path, str]:
    qr = ensure_workspace_dirs(qroot)
    path = qr / "evaluation-profile.yaml"
    path.write_text(yaml.safe_dump(EVALUATION_PROFILE, sort_keys=False), encoding="utf-8")
    return path, sha256_file(path)


def write_asset_schema(qroot: Path | None = None) -> tuple[Path, str]:
    qr = ensure_workspace_dirs(qroot)
    path = qr / "asset-schema.json"
    path.write_text(json.dumps(ASSET_SCHEMA, indent=2) + "\n", encoding="utf-8")
    return path, sha256_file(path)

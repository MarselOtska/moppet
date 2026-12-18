"""Typed Pydantic schemas for moppet recipes, manifests, stages, and material extras."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Pluggable Base Mesh Topology Contract
# ---------------------------------------------------------------------------

class BarycentricRef(BaseModel):
    face_idx: int = Field(ge=0)
    bary: tuple[float, float, float]


class EyeSocketSpec(BaseModel):
    center: tuple[float, float, float]
    radius: float = Field(gt=0.0)
    lid_ring_verts: list[int] = Field(default_factory=list)
    upper_lid_verts: list[int] = Field(default_factory=list)
    lower_lid_verts: list[int] = Field(default_factory=list)


class RigSpec(BaseModel):
    skeleton_name: str = "moppet_game_53"
    bone_count: int = Field(ge=1)
    head_bone: str = "head"
    neck_bone: str = "neck_01"
    eye_left_bone: str = "eye_l"
    eye_right_bone: str = "eye_r"
    jaw_bone: str = "jaw"
    license: str = "CC0-1.0"


class BaseTopologyManifest(BaseModel):
    """Contract every pluggable base mesh adapter must satisfy."""

    adapter_id: str
    version: str = "1.0.0"
    license: str = "CC0-1.0"
    vertex_count: int = Field(ge=1)
    face_count: int = Field(ge=1)
    subdiv_level: int = Field(default=1, ge=0, le=3)
    uv_layers: list[str] = Field(default_factory=lambda: ["UVMap"])
    head_npz_path: str
    blend_path: str
    glb_path: str
    landmark_map_path: str | None = None
    stiffness_mask_path: str | None = None
    front_lock_mask_path: str | None = None
    cavity_uv_mask_path: str | None = None
    skin_zone_mask_path: str | None = None
    joint_regressor_path: str | None = None
    morph_bank_dir: str | None = None
    species_tier: Literal["humanoid_hd_v2", "stylized_humanoid", "quadruped_cc0", "custom_species_autorig"] = "humanoid_hd_v2"
    region_masks: dict[str, list[int]] = Field(default_factory=dict)
    eye_sockets: dict[str, EyeSocketSpec] = Field(default_factory=dict)
    rig_spec: RigSpec
    morph_names: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 0: Reference Ingestion & Audit
# ---------------------------------------------------------------------------

ViewKind = Literal[
    "front",
    "three_quarter_left",
    "three_quarter_right",
    "profile_left",
    "profile_right",
    "back",
    "three_quarter_back_left",
    "three_quarter_back_right",
    "eye_closeup",
    "body_front",
    "body_profile",
    "expression",
    "unknown",
]


class ReferenceView(BaseModel):
    name: str
    kind: ViewKind
    image_path: str
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    landmarks_path: str | None = None
    landmark_visibility_path: str | None = None
    eyelid_landmarks_path: str | None = None
    profile_landmarks_path: str | None = None
    estimated_yaw_deg: float | None = None
    landmark_backend: str = "mediapipe_478"
    eyelid_only_mediapipe: bool = False
    masks_dir: str | None = None
    normal_path: str | None = None
    iid_albedo_path: str | None = None
    iid_roughness_path: str | None = None
    gabor_path: str | None = None
    landmark_count: int = 0
    has_face: bool = False
    # G01 confidence-aware normalization & provenance metadata (optional for full backward compatibility)
    source_sha256: str | None = None
    normalized_match_path: str | None = None
    confidence_map_path: str | None = None
    estimated_camera: dict | None = None
    head_pose_deg: dict[str, float] = Field(default_factory=dict)
    iod_px: float | None = None
    uncertainty_flags: list[str] = Field(default_factory=list)
    observed_regions: list[str] = Field(default_factory=list)
    inferred_regions: list[str] = Field(default_factory=list)


class ColorPalette(BaseModel):
    skin_median_srgb: tuple[float, float, float] = (0.72, 0.58, 0.52)
    hair_root_srgb: tuple[float, float, float] = (0.45, 0.39, 0.33)
    hair_mid_srgb: tuple[float, float, float] = (0.78, 0.72, 0.64)
    hair_tip_srgb: tuple[float, float, float] = (0.86, 0.81, 0.74)
    lip_median_srgb: tuple[float, float, float] = (0.62, 0.38, 0.42)
    brow_median_srgb: tuple[float, float, float] = (0.45, 0.37, 0.33)
    eyeshadow_srgb: tuple[float, float, float] = (0.48, 0.36, 0.46)


class IngestAudit(BaseModel):
    refs_dir: str
    views: list[ReferenceView] = Field(default_factory=list)
    missing_recommended_views: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    palette: ColorPalette = Field(default_factory=ColorPalette)
    has_beard: bool = False
    beard_score: float = 0.0
    facial_hair_regions: list[str] = Field(default_factory=list)
    # G01 pack-level input mode, provenance & multi-view consistency summary
    input_mode: str = "multi_view_portrait"
    uncertainty_flags: list[str] = Field(default_factory=list)
    observed_regions: list[str] = Field(default_factory=list)
    inferred_regions: list[str] = Field(default_factory=list)
    provenance_path: str | None = None


# ---------------------------------------------------------------------------
# Tunable Stage Parameters (Agent Semantic Control Surface)
# ---------------------------------------------------------------------------

class BaseParams(BaseModel):
    adapter: str = "mpfb2_hd_v1"
    name: str = "character"
    source_blend_path: str | None = None
    arm_deg: float = Field(default=20.0, ge=0.0, le=45.0)   # arms-down rest: upper-arm abduction from vertical (10 pressed the hands into the thighs and the arms into the ribs: 226 + 72 rest self-intersections, 37/84 ROM failures; 20/14 gives 0 hand-thigh SIs)
    fore_deg: float = Field(default=14.0, ge=0.0, le=45.0)
    stance_m: float | None = Field(default=0.17, ge=0.05, le=0.6)   # ankle-to-ankle distance of the standing rest pose (photographed stance ~0.10 x height); None keeps the template's A-pose legs
    arms_down: bool = True   # bake the arms-down reference rest pose into the A-pose source body (blender/pose_arms.py)
    subdiv_level: int = Field(default=1, ge=0, le=2)
    phenotype: dict = Field(
        default_factory=lambda: {
            "gender": 0.0,
            "age": 0.5,
            "muscle": 0.5,
            "weight": 0.4,
            "proportions": 0.9,
            "height": 0.55,
            "cupsize": 0.6,
            "firmness": 0.6,
            "race": {"asian": 0.1, "caucasian": 0.8, "african": 0.1},
        }
    )
    targets: dict[str, float] = Field(default_factory=dict)
    skin_tint_srgb: str = "#D4B5A0"
    skin_keep_chroma: float = Field(default=0.25, ge=0.0, le=1.0)
    torso_side_depth_correction: float = Field(default=0.10, ge=-0.25, le=0.35)
    include_3d_brows: bool = True
    include_3d_lashes: bool = True
    include_4layer_eyes: bool = True


class FaceFitParams(BaseModel):
    coarse_target_mesh: str | None = None
    enable_nricp: bool = True
    nricp_iterations: int = Field(default=6, ge=1, le=20)
    enable_diff_refine: bool = True
    refine_steps: int = Field(default=120, ge=10, le=500)
    learning_rate: float = Field(default=4e-4, gt=0.0, le=0.05)
    w_landmark: float = Field(default=2.5, ge=0.0)
    w_normal: float = Field(default=1.2, ge=0.0)
    w_silhouette: float = Field(default=1.5, ge=0.0)
    w_laplacian: float = Field(default=4.5, ge=0.0)
    w_edge: float = Field(default=1.0, ge=0.0)
    w_symmetry: float = Field(default=0.4, ge=0.0)
    w_anchor: float = Field(default=0.5, ge=0.0)
    use_deformation_transfer: bool = True
    # Known-camera multi-view mode: JSON {view_stem: {K,R,t,width,height}} in the template world frame (Z up, metres). When set, the face is fitted by
    # guided plane-sweep multi-view stereo (fit3d.sweep_fit, approach H) instead of the landmark/silhouette optimiser.
    known_cameras: str | None = None
    # Optional per-view bare-head silhouette & bald image paths ({view_name: path}, e.g. from hair-removed diffuse refs)
    # so cranium, ears, sharp lower jawline, and chin profile fit 1:1 without hair occlusion!
    bare_silhouettes: dict[str, str] | None = None
    bare_images: dict[str, str] | None = None
    close_lip_seam: bool = True
    # High-level semantic sculpt nudges (in mm, applied smoothly per anatomical mask)
    cheekbone_prominence_mm: float = Field(default=0.0, ge=-8.0, le=8.0)
    jaw_taper_mm: float = Field(default=0.0, ge=-10.0, le=10.0)
    chin_projection_mm: float = Field(default=0.0, ge=-8.0, le=8.0)
    submental_tighten_mm: float = Field(default=0.0, ge=-6.0, le=10.0)
    almond_eye_tilt_mm: float = Field(default=0.0, ge=-4.0, le=5.0)
    nose_bridge_height_mm: float = Field(default=0.0, ge=-6.0, le=6.0)
    nose_tip_drop_mm: float = Field(default=0.0, ge=-6.0, le=6.0)
    nose_width_mm: float = Field(default=0.0, ge=-6.0, le=6.0)
    eyelid_hood_amount: float = Field(default=0.0, ge=-0.35, le=0.45)
    upper_lip_volume_mm: float = Field(default=0.0, ge=-4.0, le=4.0)
    lower_lip_volume_mm: float = Field(default=0.0, ge=-4.0, le=4.0)
    bezier_pins_path: str | None = None
    morph_preset_path: str | None = None
    enable_auto_rerig: bool = True
    enable_sculpt_cycles: bool = True
    solve_profile_camera: bool = True
    fit_neck_shoulders: bool = True
    neck_tee_allowance_mm: float = Field(default=3.5, ge=0.0, le=12.0)
    anatomy_detail_strength: float = Field(default=0.65, ge=0.0, le=1.5)


class SkinParams(BaseModel):
    texture_size: int = Field(default=4096, ge=1024, le=8192)
    grazing_cutoff: float = Field(default=0.35, ge=0.05, le=0.8)
    visibility_eps_m: float = Field(default=0.0045, gt=0.0, le=0.05)
    delight_strength: float = Field(default=0.85, ge=0.0, le=1.0)
    delight_blur_sigma_px: float = Field(default=28.0, ge=4.0, le=128.0)
    specular_suppress: float = Field(default=0.5, ge=0.0, le=1.0)
    front_lock_boost: float = Field(default=12.0, ge=1.0, le=50.0)
    brow_skin_suppression: float = Field(default=0.75, ge=0.0, le=1.0)
    blink_lid_blend: float = Field(default=0.85, ge=0.0, le=1.0)
    pore_normal_strength: float = Field(default=0.45, ge=0.0, le=1.5)
    freckle_contrast: float = Field(default=1.0, ge=0.5, le=1.8)
    eyeshadow_strength: float = Field(default=1.0, ge=0.0, le=1.6)
    sss_strength: float = Field(default=0.38, ge=0.0, le=1.0)
    sss_tint_srgb: tuple[float, float, float] | None = None
    lip_roughness: float = Field(default=0.46, ge=0.1, le=0.9)
    tzone_roughness: float = Field(default=0.44, ge=0.1, le=0.9)
    cheek_roughness: float = Field(default=0.58, ge=0.1, le=0.9)
    eyeshadow_roughness: float = Field(default=0.72, ge=0.1, le=0.95)
    inpaint_backend: Literal["auto", "lama", "rust", "numpy"] = "auto"
    inpaint_detail_preserve: float = Field(default=0.35, ge=0.0, le=1.0)
    harmonize_body_oklab: bool = True
    harmonize_strength: float = Field(default=0.92, ge=0.0, le=1.0)
    sss_falloff_rgb: tuple[float, float, float] | None = None
    layers: list[dict] = Field(default_factory=list)
    wrinkle_strength: float = Field(default=0.65, ge=0.0, le=1.5)
    refine_masks_with_geometry: bool = True
    enable_bald_finish: bool = True
    symmetry_deshadow_strength: float = Field(default=0.9, ge=0.0, le=1.0)
    scalp_mottle_strength: float = Field(default=0.9, ge=0.0, le=1.5)
    detail_band_gains: tuple[float, float, float, float] = (1.55, 1.35, 1.18, 1.10)
    smooth_roughness_hairline: bool = True
    bake_agx_grade: bool = False
    macro_normal_strength: float = Field(default=0.58, ge=0.0, le=1.5)
    enable_dynamic_wrinkles: bool = True


class HairParams(BaseModel):
    mode: Literal["archetype_cage", "ovoxel_fallback", "gaussian_splats", "auto"] = "archetype_cage"
    archetype: str = "auto"  # "auto" | "side_part_bob" | "long_straight" | "medium_layered_wave" | "short_textured_crop" | path
    orbital_frames_dir: str | None = None
    splat_step_deg: float = Field(default=2.0, ge=1.0, le=30.0)
    target_volume_mesh: str | None = None
    use_trellis2: bool = False
    tps_smoothing: float = Field(default=0.002, ge=0.0, le=0.2)
    silhouette_fit: bool = True  # refine hair-card outline to the head-view reference silhouettes (accepted only if mean IoU improves)
    max_triangles: int = Field(default=25000, ge=2000, le=60000)
    part_offset_x_mm: float = Field(default=0.0, ge=-45.0, le=45.0)
    root_lift_mm: float = Field(default=6.0, ge=0.0, le=25.0)
    volume_scale: float = Field(default=1.0, ge=0.7, le=1.4)
    length_scale: float = Field(default=1.0, ge=0.6, le=1.6)
    ear_tuck_strength: float = Field(default=0.65, ge=0.0, le=1.0)
    end_turn_under: float = Field(default=0.35, ge=-0.5, le=1.0)
    scalp_root_blend: float = Field(default=0.85, ge=0.0, le=1.0)
    warmth_shift: float = Field(default=0.0, ge=-0.3, le=0.3)
    root_darkness: float = Field(default=0.32, ge=0.0, le=0.8)
    anisotropy_shift: float = Field(default=0.12, ge=-0.4, le=0.4)
    roughness: float = Field(default=0.36, ge=0.15, le=0.85)
    atlas_size: int = Field(default=2048, ge=1024, le=4096)
    base_color_map_strength: float = Field(default=1.0, ge=0.0, le=1.0)
    dye_color_a: tuple[float, float, float] | None = None
    dye_strength_a: float = Field(default=0.0, ge=0.0, le=1.0)
    dye_color_b: tuple[float, float, float] | None = None
    dye_strength_b: float = Field(default=0.0, ge=0.0, le=1.0)
    export_groom_curves: bool = False
    ref_edit_model: Literal["nano_banana", "moss", "gpt_image_2_6", "custom_comfy"] = "nano_banana"
    use_length_matrix_comb: bool = True
    use_pixal3d_shell: bool = True


class CharacterRecipe(BaseModel):
    name: str = "character"
    refs_dir: str
    base: BaseParams = Field(default_factory=BaseParams)
    face: FaceFitParams = Field(default_factory=FaceFitParams)
    skin: SkinParams = Field(default_factory=SkinParams)
    hair: HairParams = Field(default_factory=HairParams)


# ---------------------------------------------------------------------------
# glTF extras.moppet Material Metadata Contract (Consumed by Three.js Viewer)
# ---------------------------------------------------------------------------

class MoppetMaterialExtras(BaseModel):
    version: int = 1
    shader: Literal["skin", "cornea", "iris", "eye_occlusion", "tearline", "hair_card", "eyelash", "eyebrow"]
    sss_strength: float = 0.0
    sss_tint: tuple[float, float, float] = (0.85, 0.32, 0.25)
    sss_falloff_rgb: tuple[float, float, float] | None = None
    cavity_ao_strength: float = 0.72
    oil_specular_strength: float = 0.16
    oil_specular_roughness: float = 0.28
    micro_normal_scale: float = 0.35
    micro_normal_tile: float = 24.0
    sheen_intensity: float = 0.22
    sheen_roughness: float = 0.65
    eye_occlusion_opacity: float = 0.34
    tearline_opacity: float = 0.28
    iris_color: tuple[float, float, float] | None = None
    iris_inner_color: tuple[float, float, float] | None = None
    iris_inner_scale: float = 0.42
    limbus_dark_scale: float = 0.55
    pupil_scale: float = 0.36
    sclera_brightness: float = 0.94
    eye_corner_tint: tuple[float, float, float] | None = None
    anisotropy_primary_shift: float = 0.08
    anisotropy_secondary_shift: float = -0.14
    anisotropy_strength: float = 0.65
    base_color_map_strength: float = 1.0
    hair_root_color: tuple[float, float, float] = (0.35, 0.30, 0.25)
    hair_tip_color: tuple[float, float, float] = (0.86, 0.81, 0.74)
    dye_color_a: tuple[float, float, float] | None = None
    dye_strength_a: float = 0.0
    dye_color_b: tuple[float, float, float] | None = None
    dye_strength_b: float = 0.0
    wrinkle_strength: float = 0.0
    two_pass_alpha: bool = False
    core_alpha_cutoff: float = 0.62
    aux_textures: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 3-Metric Evaluation Result
# ---------------------------------------------------------------------------

class EvalMetrics(BaseModel):
    landmark_error_mm: float | None = None
    landmark_error_ipd_pct: float | None = None
    identity_cosine_front: float | None = None
    identity_cosine_tq: float | None = None
    identity_backend: str = "none"
    normal_cosine_front: float | None = None
    silhouette_iou_front: float | None = None
    silhouette_iou_tq: float | None = None
    silhouette_iou_profile: float | None = None
    blink_closure_gap_mm: float | None = None
    nostril_dark_ratio: float | None = None
    total_triangles: int = 0
    hair_triangles: int = 0
    bone_count: int = 0
    morph_count: int = 0
    passed_gates: bool = False
    gate_failures: list[str] = Field(default_factory=list)


def save_json(model: BaseModel, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(model.model_dump_json(indent=2), encoding="utf-8")
    return p


def load_json(model_cls: type[BaseModel], path: str | Path):
    return model_cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

"""Canonical criterion registry for Plan V4.

Each criterion names how it is measured (unit, denominator, coordinate frame, sample domain), how
its threshold is found (a key path into the frozen `quality/aaa2027/evaluation-profile.yaml`, or
an explicit plan value for audit fixtures), and which reviewer role may settle it. Legacy rows from
the audit's 338-row register map onto canonical IDs through `aliases`, so repeated rows never
count twice.

Kinds:
- ``max``: pass when value <= threshold.
- ``min``: pass when value >= threshold.
- ``eq``: pass when value == threshold.
- ``true``: pass when value is True (structural contract checks).
- ``visual``: no automated pass exists; needs a `qa` or `panel` record with an explicit decision.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
PROFILE_PATH = ROOT / "quality" / "aaa2027" / "evaluation-profile.yaml"
# The original profile hash at the start of Plan V4 (2026-12-12). A change means someone edited a
# frozen threshold file, and every disposition becomes INSUFFICIENT_EVIDENCE until it is restored.
FROZEN_PROFILE_SHA256: str | None = None  # filled by tools/v4/a00_freeze.py into the ledger


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def profile_sha256() -> str:
    return sha256_file(PROFILE_PATH)


def load_profile() -> dict[str, Any]:
    return yaml.safe_load(PROFILE_PATH.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Criterion:
    id: str
    goals: tuple[str, ...]  # V4 goals first (A00..A12), then original (G00..G15)
    kind: str  # max | min | eq | true | visual
    unit: str
    denominator: str
    frame: str
    sample_domain: str
    profile_key: str | None = None  # dotted path into evaluation-profile.yaml
    plan_value: Any = None  # explicit Plan V4 value when the profile has none
    roles: tuple[str, ...] = ("implementation", "qa", "panel")  # roles whose record can settle it
    proxy_for: str | None = None  # set when this is a labelled proxy, never a gate
    audit_issues: tuple[str, ...] = ()
    proposed: bool = False  # True: a Plan V4 numeric choice, not an original profile threshold
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def origin(self) -> str:
        if self.profile_key:
            return "original_profile"
        return "plan_v4_proposed" if self.proposed else "plan_v4"

    def threshold(self, profile: dict[str, Any] | None = None) -> Any:
        if self.profile_key is None:
            return self.plan_value
        node: Any = profile if profile is not None else load_profile()
        for part in self.profile_key.split("."):
            node = node[part]
        return node


_VISUAL = ("qa", "panel")
_GEOM_FRAME = "asset local metres, Z up, front -Y, rest = bind pose"

CRITERIA: dict[str, Criterion] = {}


def _add(c: Criterion) -> None:
    if c.id in CRITERIA:
        raise ValueError(f"duplicate criterion {c.id}")
    CRITERIA[c.id] = c


# --- A00 evidence integrity --------------------------------------------------------------------
_add(Criterion("A00.profile.unchanged", ("A00", "G00"), "true", "bool", "1 profile file", "n/a",
               "evaluation-profile.yaml and eval/thresholds.yaml SHA-256 vs frozen values"))
_add(Criterion("A00.publisher.no_literal_verdicts", ("A00", "G14", "G15"), "true", "bool",
               "every status assignment in tools/publish_next_iteration_reports.py", "n/a",
               "static scan of publisher source", audit_issues=("CB-19",)))

_add(Criterion("A00.camera.preset_angle_max_err_deg", ("A00", "A10", "G00"), "max", "deg",
               "canonical view presets (front, 45_left, 45_right, profile_left, profile_right, back) + canonical 85 mm/36 mm HFOV",
               "runtime camera world degrees", "Studio camera presets vs quality/aaa2027/v4/A00/canonical_scene.json",
               plan_value=0.05, proposed=True, audit_issues=("CB-20",)))
_add(Criterion("A00.aov.radiance_vs_parameter_labelled", ("A00", "A10", "G00", "G11"), "true", "bool",
               "all Studio debug pass modes", "n/a",
               "Studio getAovCatalog() vs canonical_scene.json radiance_vs_parameter_passes",
               plan_value=True, audit_issues=("CB-20",)))

# --- G02 / A02 geometry --------------------------------------------------------------------------
_add(Criterion("G02.skin.self_crossing_pairs_rest", ("A02", "G02"), "max", "triangle pairs",
               "head-level skin triangle pairs (z >= neck cut) after welding, excluding pairs that share a welded vertex",
               _GEOM_FRAME, "rest pose, LOD0 skin primitive",
               profile_key="stage_thresholds.G02_master_geometry.max_skin_self_intersections",
               audit_issues=("CB-02", "CB-07"), aliases=("G02|max skin self intersections = 0",)))
_add(Criterion("G02.skin.degenerate_faces", ("A02", "G02"), "max", "triangles", "all skin triangles",
               _GEOM_FRAME, "rest pose",
               profile_key="stage_thresholds.G02_master_geometry.max_degenerate_faces",
               aliases=("G02|max degenerate faces = 0",)))
_add(Criterion("G02.skin.nonfinite_vertices", ("A02", "G02"), "max", "vertices", "all skin vertices",
               _GEOM_FRAME, "rest pose",
               profile_key="stage_thresholds.G02_master_geometry.max_non_finite_vertices",
               aliases=("G02|max non finite vertices = 0",)))

# --- G09 / A04 lids -----------------------------------------------------------------------------
_add(Criterion("G09.skin.new_crossing_pairs_vs_rest", ("A04", "A06", "G09"), "max", "triangle pairs",
               "crossing pairs in posed set minus rest set (same welded indices)", _GEOM_FRAME,
               "every sampled control state (blink 0..1 dense, squint, smile, jaw, combos)",
               profile_key="stage_thresholds.G09_facial_neck_rig.max_new_interpenetration_tris",
               audit_issues=("CB-07",), aliases=("G09|max new interpenetration tris = 0",)))
_add(Criterion("A04.lid.max_closure_gap_mm", ("A04", "G09"), "max", "mm",
               "every upper-margin vertex, distance to the lower-lid surface at full blink",
               _GEOM_FRAME, "eyeBlink{L,R}=1, alone and combined",
               profile_key="stage_thresholds.G09_facial_neck_rig.blink_closure_residual_gap_mm_max",
               audit_issues=("CB-07",),
               aliases=("G09|blink closure residual gap mm max = 0.5", "NI hard|blink closure residual gap mm max = 0.5")))
_add(Criterion("A04.lid.max_eye_penetration_mm", ("A04", "G06"), "max", "mm",
               "every lid-region skin vertex, signed depth inside the globe/cornea surface",
               _GEOM_FRAME, "blink 0..1 dense, gaze +/-25 H +/-15 V, squint, combos",
               profile_key="stage_thresholds.G06_eyes_lids_lashes.max_unintended_eye_lid_penetration_mm",
               audit_issues=("CB-07", "CB-08"), aliases=("G06|max unintended eye lid penetration mm = 0.25",)))
_add(Criterion("A04.lid.socket_cap_exposed_verts", ("A04", "A02", "G06", "G09"), "max", "vertices",
               "skin vertices inside the globe at rest (hidden socket cap) that end up outside the globe surface",
               _GEOM_FRAME, "blink 0..1, lookDown/lookUp correctives, squint, combos",
               plan_value=0, proposed=True, audit_issues=("CB-07", "CB-08")))
_add(Criterion("A04.gaze.apex_to_skin_mm_PROXY", ("A04",), "visual", "mm", "eye apex", _GEOM_FRAME,
               "legacy G06 predicate", proxy_for="A04.lid.max_eye_penetration_mm", roles=_VISUAL,
               audit_issues=("CB-08",)))

# --- A03 control composition --------------------------------------------------------------------
_add(Criterion("A03.control_order.max_abs_weight_delta", ("A03", "G09", "G11"), "max",
               "max |weight| difference", "all morph channels on all meshes, plus eye-bone quaternion components",
               "runtime", "identical requested final state reached by different control orders",
               plan_value=1e-6, proposed=True, audit_issues=("CB-08",)))

# --- G07 / A05 oral -----------------------------------------------------------------------------
_add(Criterion("A05.oral.parts_labelled", ("A05", "G07"), "true", "bool",
               "oral assembly primitives", _GEOM_FRAME,
               "maxillary teeth, mandibular teeth, gums, tongue, cavity declared as separate parts",
               plan_value=True, audit_issues=("CB-11",)))
_add(Criterion("A05.oral.teeth_gums_tris", ("A05", "G07"), "min", "triangles",
               "triangles of labelled dental+gum parts only (never aggregated with other oral parts)",
               _GEOM_FRAME, "LOD0", profile_key="stage_thresholds.G07_lips_oral_cavity.min_teeth_gums_tris",
               audit_issues=("CB-11",), aliases=("G07|min teeth gums tris = 6000",)))
_add(Criterion("A05.oral.tongue_tris", ("A05", "G07"), "min", "triangles",
               "triangles of the labelled tongue part only", _GEOM_FRAME, "LOD0",
               profile_key="stage_thresholds.G07_lips_oral_cavity.min_tongue_tris",
               audit_issues=("CB-11",), aliases=("G07|min tongue tris = 2000",)))
_add(Criterion("A05.oral.dental_nonrigid_mm", ("A05", "G07"), "max", "mm",
               "per labelled dental part (or per connected oral component when unlabelled), RMS residual after best rigid fit of morph displacement",
               _GEOM_FRAME, "every face control at weight 1", plan_value=0.05, proposed=True, audit_issues=("CB-11",)))
_add(Criterion("A05.oral.open_pose_penetration_mm", ("A05", "G07"), "max", "mm",
               "oral-part vertices inside lip/skin surface", _GEOM_FRAME, "all visemes and in-betweens",
               profile_key="stage_thresholds.G07_lips_oral_cavity.max_open_pose_penetration_mm",
               audit_issues=("CB-11",), aliases=("G07|max open pose penetration mm = 0.3",)))

# --- G12 / A07 LOD and resources ----------------------------------------------------------------
_add(Criterion("A07.lod.facial_controls_retained", ("A07", "G12"), "true", "bool",
               "every LOD1..4 skin primitive: required ARKit controls as morphs or declared bone/basis equivalents",
               "n/a", "LOD0..LOD4 GLBs", plan_value=True, audit_issues=("CB-15",)))
_add(Criterion("A07.lod.facial_fiber_continuity", ("A07", "A09", "G12"), "true", "bool",
               "every LOD: facial-fiber geometry present or a declared baked coverage fallback",
               "n/a", "LOD0..LOD4 GLBs", plan_value=True, audit_issues=("CB-15",)))
_add(Criterion("A07.lod.oral_present", ("A07", "G12"), "true", "bool",
               "every LOD: oral assembly present or a declared distant mouth representation",
               "n/a", "LOD0..LOD4 GLBs", plan_value=True, audit_issues=("CB-15",)))
_add(Criterion("A07.lod.triangle_monotonic_PROXY", ("A07",), "visual", "bool", "LOD chain", "n/a",
               "legacy G12 predicate", proxy_for="A07.lod.silhouette_iou_min", roles=_VISUAL,
               aliases=("R08.1|lod monotonic decline",)))
_add(Criterion("A07.lod.silhouette_iou_min", ("A07", "G12"), "min", "IoU",
               "every adjacent LOD pair at its switch distance, mid-sentence", "runtime camera",
               "approach and recede sweep", profile_key="stage_thresholds.G12_lods_performance.lod_transition_silhouette_iou_min",
               audit_issues=("CB-15",), aliases=("G12|lod transition silhouette iou min = 0.96",)))
_add(Criterion("A07.mem.morph_texture_mib", ("A07", "G12"), "max", "MiB (2^20 bytes)",
               "logical bytes requested by three.js r187 MorphNode float RGBA DataArrayTextures, all meshes of one hero LOD0",
               "n/a", "static computation from the GLB (allocation request, not driver residency)",
               profile_key="reference_platform.budgets.hero_head_resident_gpu_mib_max",
               audit_issues=("CB-16",)))
_add(Criterion("A07.mem.reload_growth_pct", ("A07", "G12"), "max", "percent",
               "tracked live bytes (textures + buffers) after 10 load/unload cycles vs after warmup",
               "runtime", "10 cycles, GPU work complete", profile_key="stage_thresholds.G12_lods_performance.max_memory_growth_pct",
               audit_issues=("CB-17",), aliases=("G12|max memory growth pct = 5.0",)))
_add(Criterion("A07.mem.reload_texture_count_growth", ("A07", "G12"), "max", "textures",
               "renderer.info.memory.textures after 10 cycles minus after warmup", "runtime",
               "10 cycles", plan_value=0, audit_issues=("CB-17",)))

# --- A01 cache ----------------------------------------------------------------------------------
_add(Criterion("A01.cache.tampered_reuse", ("A01", "G13"), "max", "stages", "fault-injected stage artifacts returned as cached success",
               "n/a", "corrupt, truncate, delete, replace each artifact", plan_value=0, audit_issues=("CB-18",)))

# --- A06 / A08 / A09 / A10 (visual and numeric, populated as the goals start) -------------------
_add(Criterion("A09.brow.max_root_gap_mm", ("A09", "G08"), "max", "mm", "every brow card root, distance to deformed skin",
               _GEOM_FRAME, "rest, blink, brow controls",
               profile_key="stage_thresholds.G08_tertiary_brows_vellus.max_floating_brow_root_gap_mm",
               audit_issues=("CB-09",), aliases=("G08|max floating brow root gap mm = 0.8",)))
_add(Criterion("A09.brow.root_gap_median_PROXY", ("A09",), "visual", "mm", "brow roots", _GEOM_FRAME,
               "legacy median/P95 predicate", proxy_for="A09.brow.max_root_gap_mm", roles=_VISUAL))

_add(Criterion("A04.eye.assembly_well_formed", ("A04", "A10", "G06"), "true", "bool",
               "both eyes: parts present, pupil axis, pupil rim circularity, iris enclosed by the corneal shell, "
               "corneal protrusion, outward winding, left/right pupil ratio (geom_metrics.EYE_TOLERANCES)",
               "project frame, rest pose", "runtime LOD0 eye meshes and iris baseColor texture",
               plan_value=True, proposed=True, audit_issues=("CB-06",)))
_add(Criterion("A08.skin.uv_seam_de_p99", ("A08", "G03", "G04"), "max", "DeltaE76",
               "UV-seam vertex groups on head-and-neck skin (dominant joint in the neck_01 subtree; same 3D position, different UVs), P99 over groups",
               "surface (bind pose)", "runtime LOD0 skin baseColor texture, bilinear",
               plan_value=3.0, proposed=True, audit_issues=("CB-03", "CB-04")))
_add(Criterion("A08.skin.neck_band_de_max", ("A08", "G04"), "max", "DeltaE76",
               "skin vertices whose dominant joint is a neck joint; Delta E to the 20 mm neighbourhood median",
               "surface (bind pose)", "runtime LOD0 skin baseColor texture, bilinear",
               plan_value=4.0, proposed=True, audit_issues=("CB-03",)))
_add(Criterion("A06.wrinkle.neutral_lab_de", ("A06", "G10"), "max", "DeltaE (Lab)",
               "skin pixels of the canonical neutral render, dynamic wrinkles on vs off", "canonical scene",
               "neutral pose, five lighting rigs", profile_key="stage_thresholds.G10_dynamic_wrinkles.neutral_vs_g08_max_lab_de",
               audit_issues=("CB-13",), aliases=("G10|neutral vs g08 max lab de = 0.5",)))
_add(Criterion("A06.wrinkle.normal_delta_deg", ("A06", "G10"), "min", "deg",
               "shading-normal change in each activated wrinkle region at full expression", "canonical scene",
               "brow, frown, squint, smile", profile_key="stage_thresholds.G10_dynamic_wrinkles.min_expression_normal_delta_deg",
               audit_issues=("CB-13",), aliases=("G10|min expression normal delta deg = 2.5",)))
_add(Criterion("A06.wrinkle.asymmetry_ratio", ("A06", "G10"), "min", "ratio",
               "activated-side / opposite-side normal change for one-sided controls", "canonical scene",
               "asymmetric expressions", profile_key="stage_thresholds.G10_dynamic_wrinkles.asymmetry_isolation_ratio_min",
               audit_issues=("CB-13",), aliases=("G10|asymmetry isolation ratio min = 3.0",)))

for _cid, _goals, _issues in [
    ("VISUAL.blink_clean", ("A04", "G09"), ("CB-07",)),
    ("VISUAL.gaze_no_cutout", ("A04", "G06"), ("CB-08",)),
    ("VISUAL.viseme_oral_plausible", ("A05", "G07"), ("CB-11",)),
    ("VISUAL.lod_continuity", ("A07", "G12"), ("CB-15",)),
    ("VISUAL.skin_no_nape_band", ("A08", "G04"), ("CB-03",)),
    ("VISUAL.facial_fibers", ("A09", "G08"), ("CB-09", "CB-10")),
    ("VISUAL.eye_optics", ("A10", "G06"), ("CB-06",)),
]:
    _add(Criterion(_cid, _goals, "visual", "decision", "independent reviewer", "canonical scene",
                   "canonical validation scene, full motion", roles=_VISUAL, audit_issues=_issues))


def get(cid: str) -> Criterion:
    try:
        return CRITERIA[cid]
    except KeyError as exc:
        raise KeyError(f"unknown criterion {cid!r}; add it to criteria.py first") from exc


def alias_index() -> dict[str, str]:
    """Legacy register row (``goal|criterion``) -> canonical criterion id."""
    out: dict[str, str] = {}
    for c in CRITERIA.values():
        for a in c.aliases:
            out[a] = c.id
    return out

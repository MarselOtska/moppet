"""5-Cycle Iterative Render-to-Reference Pointmap Sculpting & V+H Verification.

Clean-room Subsystem 14 implementation:
- Explicit render-to-reference horizontal (`dx`) and vertical (`dy`) pixel AND mm/cm
  pointmap verification (`compute_vh_pointmap_error`, `VHVerificationReport`).
- 5 ordered, region-masked anatomical sculpting cycles:
    1. `face_structure`
    2. `nose_structure`
    3. `eye_shape`
    4. `ear_shape`
    5. `lips`
- Back-projects 2D pointmap residuals to 3D deltas and runs bounded multi-pass
  `cb_pointmap_sculpt_step_f32` passes with strict `mesh_edge_quality` manifold guards.
- Automatically updates surface-barycentric `eye_bindings` (lashes/tearline/occlusion)
  and `joint_regressor` rest-pose joints after sculpting completes!
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from moppet.anim.rust_ops import pointmap_sculpt_step
from moppet.rig.eye_attach_align import BaryAttachmentBinding, apply_attachment_alignment
from moppet.rig.joint_from_vert import JointRegressor, JointSpec, UpdatedRig, recompute_rig_from_mesh
from moppet.rig.rust_ops import mesh_edge_quality, project_points_pinhole

SCULPT_CYCLES: tuple[str, ...] = (
    "face_structure",
    "nose_structure",
    "eye_shape",
    "ear_shape",
    "lips",
)


@dataclass
class PointmapCorrespondence:
    """Render-to-reference 2D pointmap correspondence anchored to a mesh vertex."""

    view_name: str
    region: str
    mesh_vert_idx: int
    rendered_px: tuple[float, float] | None
    reference_px: tuple[float, float]
    weight: float = 1.0
    support_radius_m: float = 0.03

    def __post_init__(self) -> None:
        self.view_name = str(self.view_name)
        self.region = str(self.region)
        self.mesh_vert_idx = int(self.mesh_vert_idx)
        if self.rendered_px is not None:
            self.rendered_px = (float(self.rendered_px[0]), float(self.rendered_px[1]))
        self.reference_px = (float(self.reference_px[0]), float(self.reference_px[1]))
        self.weight = max(float(self.weight), 0.0)
        self.support_radius_m = max(float(self.support_radius_m), 1e-4)


@dataclass
class VHVerificationReport:
    """Explicit horizontal (dx) & vertical (dy) render-to-reference alignment report."""

    cycle_name: str
    mean_dx_px: float
    mean_dy_px: float
    rms_px: float
    mean_dx_mm: float
    mean_dy_mm: float
    rms_mm: float
    max_err_px: float
    passed_horizontal: bool
    passed_vertical: bool
    n_correspondences: int = 0
    rms_dx_px: float = 0.0
    rms_dy_px: float = 0.0
    mean_dx_cm: float = 0.0
    mean_dy_cm: float = 0.0
    signed_mean_dx_px: float = 0.0
    signed_mean_dy_px: float = 0.0


@dataclass
class SculptCyclesResult:
    """Full output of `run_sculpt_cycles()` including per-cycle V+H reports & auto-updates."""

    deformed_verts: np.ndarray  # (V, 3) float32
    initial_report: VHVerificationReport
    final_report: VHVerificationReport
    cycle_reports_before: dict[str, VHVerificationReport] = field(default_factory=dict)
    cycle_reports_after: dict[str, VHVerificationReport] = field(default_factory=dict)
    passes_executed: dict[str, int] = field(default_factory=dict)
    quality_report: dict[str, float | int] = field(default_factory=dict)
    updated_attachments: dict[str, np.ndarray] = field(default_factory=dict)
    updated_rig: UpdatedRig | None = None


def _extract_cam_mats(cam: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_mat = np.asarray(cam["K"], dtype=np.float64).reshape(3, 3)
    r_mat = np.asarray(cam["R"], dtype=np.float64).reshape(3, 3)
    t_vec = np.asarray(cam["t"], dtype=np.float64).reshape(3)
    return k_mat, r_mat, t_vec


def compute_vh_pointmap_error(
    verts: np.ndarray,
    correspondences: Sequence[PointmapCorrespondence],
    cameras: Mapping[str, Mapping[str, Any]],
    *,
    cycle_name: str = "all",
    tol_px: float = 1.5,
    force_numpy: bool = False,
) -> tuple[VHVerificationReport, list[dict[str, Any]]]:
    """Project `mesh_vert_idx` through each camera and measure horizontal (`dx`) & vertical (`dy`) errors.

    Reports errors in pixels (`px`), millimeters (`mm`), and centimeters (`cm`) along BOTH
    horizontal (`dx`) and vertical (`dy`) axes, plus back-projected 3D world displacement vectors.
    """
    v_arr = np.asarray(verts, dtype=np.float64)
    if v_arr.ndim != 2 or v_arr.shape[1] != 3:
        raise ValueError(f"verts must have shape (V, 3), got {v_arr.shape}")
    n_v = len(v_arr)
    tol = max(float(tol_px), 0.0)

    # Group valid correspondences by view for batched projection
    by_view: dict[str, list[PointmapCorrespondence]] = {}
    for c in correspondences:
        if c.view_name in cameras and 0 <= c.mesh_vert_idx < n_v:
            by_view.setdefault(c.view_name, []).append(c)

    records: list[dict[str, Any]] = []
    dx_px_list: list[float] = []
    dy_px_list: list[float] = []
    dx_mm_list: list[float] = []
    dy_mm_list: list[float] = []

    for vname, clist in by_view.items():
        k_mat, r_mat, t_vec = _extract_cam_mats(cameras[vname])
        k_inv = np.linalg.inv(k_mat)
        fx = max(abs(float(k_mat[0, 0])), 1e-6)
        fy = max(abs(float(k_mat[1, 1])), 1e-6)

        v_idxs = np.array([c.mesh_vert_idx for c in clist], dtype=np.int64)
        pts_3d = v_arr[v_idxs]
        uv_proj, depth = project_points_pinhole(pts_3d, k_mat, r_mat, t_vec, force_numpy=force_numpy)

        for i, c in enumerate(clist):
            z_c = float(depth[i])
            if z_c <= 1e-4:
                continue
            u_cur = float(uv_proj[i, 0])
            v_cur = float(uv_proj[i, 1])
            u_ref, v_ref = c.reference_px

            dx_px = u_ref - u_cur
            dy_px = v_ref - v_cur
            err_px = float(np.hypot(dx_px, dy_px))

            # Exact pinhole back-projection at depth z_c
            dx_m = dx_px * z_c / fx
            dy_m = dy_px * z_c / fy
            dx_mm = dx_m * 1000.0
            dy_mm = dy_m * 1000.0
            err_mm = float(np.hypot(dx_mm, dy_mm))

            rhs_cam = np.array([dx_px * z_c, dy_px * z_c, 0.0], dtype=np.float64)
            d_cam = k_inv @ rhs_cam
            d_world = r_mat.T @ d_cam

            dx_px_list.append(dx_px)
            dy_px_list.append(dy_px)
            dx_mm_list.append(dx_mm)
            dy_mm_list.append(dy_mm)

            records.append(
                {
                    "view_name": vname,
                    "region": c.region,
                    "mesh_vert_idx": c.mesh_vert_idx,
                    "rendered_px": (u_cur, v_cur),
                    "reference_px": (u_ref, v_ref),
                    "dx_px": dx_px,
                    "dy_px": dy_px,
                    "err_px": err_px,
                    "dx_mm": dx_mm,
                    "dy_mm": dy_mm,
                    "err_mm": err_mm,
                    "dx_cm": dx_mm / 10.0,
                    "dy_cm": dy_mm / 10.0,
                    "err_cm": err_mm / 10.0,
                    "depth_m": z_c,
                    "delta_world_m": d_world.astype(np.float32),
                    "weight": c.weight,
                    "support_radius_m": c.support_radius_m,
                }
            )

    if not records:
        empty = VHVerificationReport(
            cycle_name=cycle_name,
            mean_dx_px=0.0,
            mean_dy_px=0.0,
            rms_px=0.0,
            mean_dx_mm=0.0,
            mean_dy_mm=0.0,
            rms_mm=0.0,
            max_err_px=0.0,
            passed_horizontal=True,
            passed_vertical=True,
            n_correspondences=0,
        )
        return empty, records

    dx_px_arr = np.asarray(dx_px_list, dtype=np.float64)
    dy_px_arr = np.asarray(dy_px_list, dtype=np.float64)
    dx_mm_arr = np.asarray(dx_mm_list, dtype=np.float64)
    dy_mm_arr = np.asarray(dy_mm_list, dtype=np.float64)

    err_px_arr = np.hypot(dx_px_arr, dy_px_arr)
    err_mm_arr = np.hypot(dx_mm_arr, dy_mm_arr)

    mean_dx_px = float(np.mean(np.abs(dx_px_arr)))
    mean_dy_px = float(np.mean(np.abs(dy_px_arr)))
    rms_dx_px = float(np.sqrt(np.mean(dx_px_arr ** 2)))
    rms_dy_px = float(np.sqrt(np.mean(dy_px_arr ** 2)))
    rms_px = float(np.sqrt(np.mean(err_px_arr ** 2)))

    mean_dx_mm = float(np.mean(np.abs(dx_mm_arr)))
    mean_dy_mm = float(np.mean(np.abs(dy_mm_arr)))
    rms_mm = float(np.sqrt(np.mean(err_mm_arr ** 2)))
    max_err_px = float(np.max(err_px_arr))

    report = VHVerificationReport(
        cycle_name=cycle_name,
        mean_dx_px=mean_dx_px,
        mean_dy_px=mean_dy_px,
        rms_px=rms_px,
        mean_dx_mm=mean_dx_mm,
        mean_dy_mm=mean_dy_mm,
        rms_mm=rms_mm,
        max_err_px=max_err_px,
        passed_horizontal=bool(rms_dx_px <= tol),
        passed_vertical=bool(rms_dy_px <= tol),
        n_correspondences=len(records),
        rms_dx_px=rms_dx_px,
        rms_dy_px=rms_dy_px,
        mean_dx_cm=mean_dx_mm / 10.0,
        mean_dy_cm=mean_dy_mm / 10.0,
        signed_mean_dx_px=float(np.mean(dx_px_arr)),
        signed_mean_dy_px=float(np.mean(dy_px_arr)),
    )
    return report, records


def _resolve_region_mask(
    region_masks: Mapping[str, np.ndarray | Sequence[int]] | None,
    cycle_name: str,
    n_verts: int,
) -> np.ndarray | None:
    if not region_masks or cycle_name not in region_masks:
        return None
    raw = region_masks[cycle_name]
    arr = np.asarray(raw)
    if arr.ndim == 1 and arr.size == n_verts and np.issubdtype(arr.dtype, np.floating):
        return np.clip(arr.astype(np.float32), 0.0, 1.0)
    if arr.ndim == 1 and arr.size == n_verts and arr.dtype == bool:
        return arr.astype(np.float32)
    # Treat as vertex index list
    mask = np.zeros((n_verts,), dtype=np.float32)
    idxs = arr.astype(np.int64).ravel()
    valid = idxs[(idxs >= 0) & (idxs < n_verts)]
    mask[valid] = 1.0
    return mask


def run_sculpt_cycles(
    verts: np.ndarray,
    faces: np.ndarray,
    correspondences: Sequence[PointmapCorrespondence],
    cameras: Mapping[str, Mapping[str, Any]],
    *,
    region_masks: Mapping[str, np.ndarray | Sequence[int]] | None = None,
    cycles: Sequence[str] = SCULPT_CYCLES,
    passes_per_cycle: int = 4,
    tol_px: float = 1.5,
    max_step_m: float = 0.006,
    step_gain: float = 0.85,
    eye_bindings: Mapping[str, BaryAttachmentBinding] | Sequence[BaryAttachmentBinding] | None = None,
    joint_regressor: JointRegressor | None = None,
    rest_joints: Sequence[JointSpec] | None = None,
    force_numpy: bool = False,
) -> SculptCyclesResult:
    """Execute 5 ordered anatomical pointmap sculpting cycles with V+H verification & auto-updates.

    For each cycle (`face_structure`, `nose_structure`, `eye_shape`, `ear_shape`, `lips`):
      1. Computes explicit horizontal (`dx`) & vertical (`dy`) pixel/mm residuals.
      2. Back-projects residuals into 3D world deltas and applies `pointmap_sculpt_step`
         inside the cycle's region mask with manifold quality backtracking (`mesh_edge_quality`).
      3. Stops early once both horizontal & vertical RMS converge below `tol_px`.
    After all cycles finish:
      - Automatically re-aligns every ocular/oral attachment in `eye_bindings` so eyelashes,
        tearlines, and eye-occlusion shells stay flush on the newly sculpted eyelids.
      - Automatically recomputes rest-pose joints via `recompute_rig_from_mesh` when
        `joint_regressor` and `rest_joints` are supplied.
    """
    rest_v = np.asarray(verts, dtype=np.float32)
    if rest_v.ndim != 2 or rest_v.shape[1] != 3 or len(rest_v) == 0:
        raise ValueError(f"verts must have shape (V, 3) with V > 0, got {rest_v.shape}")
    f_arr = np.asarray(faces, dtype=np.uint32)
    if f_arr.ndim != 2 or f_arr.shape[1] != 3 or len(f_arr) == 0:
        raise ValueError(f"faces must have shape (F, 3) with F > 0, got {f_arr.shape}")

    cur_v = rest_v.copy()
    init_report, _ = compute_vh_pointmap_error(
        cur_v, correspondences, cameras, cycle_name="all", tol_px=tol_px, force_numpy=force_numpy
    )

    reports_before: dict[str, VHVerificationReport] = {}
    reports_after: dict[str, VHVerificationReport] = {}
    passes_exec: dict[str, int] = {}

    gain = float(np.clip(step_gain, 0.05, 1.5))
    cap_step = max(float(max_step_m), 0.0)
    n_passes_max = max(0, int(passes_per_cycle))

    for cycle in cycles:
        cyc_corr = [c for c in correspondences if c.region == cycle and c.view_name in cameras]
        rep_before, recs = compute_vh_pointmap_error(
            cur_v, cyc_corr, cameras, cycle_name=cycle, tol_px=tol_px, force_numpy=force_numpy
        )
        reports_before[cycle] = rep_before
        passes_exec[cycle] = 0

        if not cyc_corr or not recs or (rep_before.passed_horizontal and rep_before.passed_vertical):
            reports_after[cycle] = rep_before
            continue

        rmask = _resolve_region_mask(region_masks, cycle, len(cur_v))
        cur_rep = rep_before
        cur_recs = recs

        for _p in range(n_passes_max):
            if cur_rep.passed_horizontal and cur_rep.passed_vertical:
                break

            # Build per-anchor inputs from current back-projected 3D deltas
            anchor_pos = np.array([cur_v[r["mesh_vert_idx"]] for r in cur_recs], dtype=np.float32)
            anchor_dlt = np.array([r["delta_world_m"] * gain for r in cur_recs], dtype=np.float32)
            anchor_rad = np.array([r["support_radius_m"] for r in cur_recs], dtype=np.float32)
            anchor_wt = np.array([r["weight"] for r in cur_recs], dtype=np.float32)

            # Backtracking line search ensuring zero degenerate/flipped triangles and RMS reduction
            step_scale = 1.0
            accepted = False
            for _bt in range(5):
                cand = pointmap_sculpt_step(
                    cur_v,
                    anchor_pos,
                    anchor_dlt * step_scale,
                    anchor_rad,
                    anchor_wt,
                    region_mask=rmask,
                    max_step_m=cap_step,
                    force_numpy=force_numpy,
                )
                q = mesh_edge_quality(rest_v, cand, f_arr, force_numpy=force_numpy)
                if q["degenerate_count"] == 0 and q["flipped_count"] == 0:
                    cand_rep, cand_recs = compute_vh_pointmap_error(
                        cand, cyc_corr, cameras, cycle_name=cycle, tol_px=tol_px, force_numpy=force_numpy
                    )
                    if cand_rep.rms_px <= cur_rep.rms_px + 1e-4:
                        cur_v = cand
                        cur_rep = cand_rep
                        cur_recs = cand_recs
                        passes_exec[cycle] += 1
                        accepted = True
                        break
                step_scale *= 0.5

            if not accepted:
                break

        reports_after[cycle] = cur_rep

    final_report, _ = compute_vh_pointmap_error(
        cur_v, correspondences, cameras, cycle_name="all", tol_px=tol_px, force_numpy=force_numpy
    )
    final_q = mesh_edge_quality(rest_v, cur_v, f_arr, force_numpy=force_numpy)

    # Automatic surface-barycentric attachment re-alignment (lashes, tearline, eye occlusion)
    updated_attachments: dict[str, np.ndarray] = {}
    if eye_bindings is not None:
        if isinstance(eye_bindings, Mapping):
            items = list(eye_bindings.items())
        else:
            items = [(b.name, b) for b in eye_bindings]
        for bname, binding in items:
            updated_attachments[str(bname)] = apply_attachment_alignment(
                cur_v, f_arr, binding, force_numpy=force_numpy
            )

    # Automatic joint-from-vertex auto-re-rigging
    updated_rig: UpdatedRig | None = None
    if joint_regressor is not None and rest_joints is not None:
        updated_rig = recompute_rig_from_mesh(
            cur_v, joint_regressor, rest_joints, force_numpy=force_numpy
        )

    return SculptCyclesResult(
        deformed_verts=cur_v.astype(np.float32),
        initial_report=init_report,
        final_report=final_report,
        cycle_reports_before=reports_before,
        cycle_reports_after=reports_after,
        passes_executed=passes_exec,
        quality_report=final_q,
        updated_attachments=updated_attachments,
        updated_rig=updated_rig,
    )

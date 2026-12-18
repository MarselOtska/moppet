"""Auto-re-rigging, sparse joint-from-vertex regression, and Rust geometry/rig kernels."""

from moppet.rig.joint_from_vert import (
    EyeElementFix,
    EyeSocketRingSpec,
    JointRegressor,
    JointSpec,
    UpdatedRig,
    build_joint_regressor_from_mesh,
    fix_eye_elements,
    load_joint_regressor_json,
    recompute_rig_from_mesh,
    save_joint_regressor_json,
)
from moppet.rig.rust_ops import (
    eval_sparse_joint_regressor,
    has_geom_rig_rust_kernels,
    mesh_edge_quality,
    project_points_pinhole,
    rbf_bezier_displace,
)

__all__ = [
    "EyeElementFix",
    "EyeSocketRingSpec",
    "JointRegressor",
    "JointSpec",
    "UpdatedRig",
    "build_joint_regressor_from_mesh",
    "eval_sparse_joint_regressor",
    "fix_eye_elements",
    "has_geom_rig_rust_kernels",
    "load_joint_regressor_json",
    "mesh_edge_quality",
    "project_points_pinhole",
    "rbf_bezier_displace",
    "recompute_rig_from_mesh",
    "save_joint_regressor_json",
]

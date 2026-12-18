"""Goal 03 evidence script (analysis only, not library code, no unit tests): where the true hair of a synthetic
case lies outside the acceptance volume, by the engine's unobserved rear region, by distance from the head and
by zone. Writes benchmarks/hair/runs/volume-g0/missing_true_hair.json.

Run from the checkout root with PYTHONPATH=src:
    python benchmarks/hair/scripts/missing_true_hair.py synth_rex_g0 synth_vela_g0
The rear region repeats the engine's rule (hair_engine_v3.py 280-299); the box centre is recovered from the
engine's box offsets (lines 200-202), so a change there must be mirrored here."""
import json, math, sys
from pathlib import Path
import numpy as np
from moppet.hair.pipeline_v3 import build_acceptance_volume
from moppet.hairbench.cases import load_case
from moppet.hairbench.volume_evidence import occupancy_from_points, voxel_centers, zone_indices
from moppet.hairbench.extent import ZONES

root = Path(".").resolve()
out = {}
for cn in sys.argv[1:]:
    case = load_case(f"benchmarks/hair/manifests/cases/{cn}.json")
    fit = [v for v, d in case["views"].items() if d["split"] == "fit"]
    vol, body_sdf, inp, cfg = build_acceptance_volume(case, fit, root=root, log=lambda s: None)
    hull = np.asarray(vol.occ_hair_only, bool)
    R = hull.shape[0]
    strands = np.load(root / case["synthetic"]["ground_truth_strands"])["strands"].astype(np.float64)
    dense = np.concatenate([strands[:, :-1] + (strands[:, 1:] - strands[:, :-1]) * f for f in np.linspace(0, 1, 8, endpoint=False)] + [strands[:, -1:]], axis=1).reshape(-1, 3)
    truth = occupancy_from_points(dense, vol.bbox_min, vol.bbox_max, R)
    c = voxel_centers(vol.bbox_min, vol.bbox_max, R).reshape(R, R, R, 3)
    lo, hi = np.asarray(vol.bbox_min, float), np.asarray(vol.bbox_max, float)
    # the engine's box is built around sv_mid = scalp midpoint; recover it from the box
    sv_mid = lo + np.array([0.190, 0.205, 0.260])
    signs = []
    for v in inp.views:
        cp = -(v.R.T @ v.t) - sv_mid
        yaw = abs(math.degrees(math.atan2(float(cp[0]), float(-cp[1]))))
        if 25 < yaw < 155:
            signs.append(1 if cp[0] >= 0 else -1)
    unobs = np.zeros(hull.shape, bool)
    if signs and len(set(signs)) == 1:
        unobs = ((c[..., 0] - sv_mid[0]) * signs[0] < 0) & (c[..., 1] > sv_mid[1] + 0.010)
    missing = truth & ~hull
    body = np.asarray(vol.occ_nonhair_body, bool)
    d = np.asarray(body_sdf)
    rec = {
        "true_voxels": int(truth.sum()), "missing_voxels": int(missing.sum()), "missing_share": float(missing.sum() / truth.sum()),
        "lateral_camera_sides": signs,
        "missing_in_unobserved_rear_region": int((missing & unobs).sum()),
        "true_in_unobserved_rear_region": int((truth & unobs).sum()),
        "missing_share_of_true_in_unobserved_rear": float((missing & unobs).sum() / max(1, (truth & unobs).sum())),
        "missing_share_of_true_elsewhere": float((missing & ~unobs).sum() / max(1, (truth & ~unobs).sum())),
        "missing_inside_body_exclusion": int((missing & body).sum()),
        "missing_within_3mm_of_body": int((missing & ~body & (d < 0.003)).sum()),
        "missing_beyond_3mm": int((missing & ~body & (d >= 0.003)).sum()),
    }
    zi = zone_indices(c.reshape(-1, 3), np.asarray(case["head_center"], float)).reshape(R, R, R)
    rec["missing_beyond_3mm_by_zone"] = {z: int((missing & ~body & (d >= 0.003) & (zi == i)).sum()) for i, z in enumerate(ZONES) if (truth & (zi == i)).any()}
    rec["missing_beyond_3mm_in_unobserved_rear"] = int((missing & ~body & (d >= 0.003) & unobs).sum())
    out[cn] = rec
    print(cn, json.dumps(rec))
Path("benchmarks/hair/runs/volume-g0/missing_true_hair.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

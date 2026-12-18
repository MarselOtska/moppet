"""Apply a calibrated nape trim and a surface-following crown undercoat to Vela 7b."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import Delaunay, cKDTree

ENGINE = Path(__file__).resolve().parents[1] / "out/hair_v3_engine"
BASE = ENGINE / "vela_iter7b_gpt26"
REF = ENGINE / "vela_gpt26_hair_refs"
OUT = ENGINE / "vela_iter7c_crown_nape"
BACK = "03-05-back-head"


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def trim_nape(strands, camera, mask, center):
    # Raise only knots below the posterior hem. A lock can enter and leave the
    # projected silhouette several times before its tip reaches the jaw.
    rows = np.arange(mask.shape[0])[:, None]
    hem = np.where(mask > 127, rows, -1).max(axis=0)
    columns = np.flatnonzero(hem >= 0)
    if not len(columns):
        raise ValueError("Back hair mask is empty")
    hem = median_filter(np.interp(np.arange(mask.shape[1]), columns, hem[columns]), size=9)
    projection = np.asarray(camera["K_res"]) @ np.column_stack((camera["R"], np.ravel(camera["t"])))
    # Columns at the outline include ears and the side of the crown. Estimate
    # the lower bob line from the central half of the observed back silhouette.
    mid_columns = columns[len(columns)//4:3*len(columns)//4]
    hem = np.maximum(hem, np.median(hem[mid_columns]) - 6)
    count = len(strands)
    result = strands.copy()
    cut_count = 0
    for start in range(0, count, 8192):
        chunk = strands[start:start+8192].astype(np.float32)
        pixels = chunk @ projection[:, :3].T + projection[:, 3]
        x = pixels[..., 0] / pixels[..., 2]
        y = pixels[..., 1] / pixels[..., 2]
        posterior = np.clip((chunk[..., 1] - center[1] - .012) / .026, 0, 1)
        posterior = posterior ** 2 * (3 - 2 * posterior)
        limit = np.interp(x.ravel(), np.arange(len(hem)), hem).reshape(x.shape) + 2
        # Solve the pinhole projection for the vertical world displacement that
        # brings each knot to the hem. Keep a soft tip and cap the lift at 22 mm.
        denominator = limit * projection[2, 2] - projection[1, 2]
        lift = np.clip((y - limit) * pixels[..., 2] / denominator, 0, .022)
        lift *= .94 * posterior
        lift[:, 0] = 0
        result[start:start+len(chunk), :, 2] += lift.astype(result.dtype)
        cut_count += int((lift > 1e-6).any(axis=1).sum())
    return result, cut_count


def crown_fibers(scalp, part_x, knots, count=20000):
    rng = np.random.default_rng(703)
    vertices = scalp["scalp_verts_world"]
    top = vertices[scalp["scalp_normals_world"][:, 2] > .32]
    surface = Delaunay(top[:, :2])
    peak = vertices[np.argmax(vertices[:, 2])]
    # Feather coverage at the part boundaries by sampling an elliptical root distribution.
    roots = rng.normal([part_x - .004, peak[1]], [.017, .027], (count, 2))
    angle = rng.normal(.48, .24, count)
    side = np.where(roots[:, 0] < part_x, -1., 1.)
    direction = np.column_stack((side*np.cos(angle), np.sin(angle)))
    length = rng.uniform(.005, .014, count)
    t = np.linspace(0, 1, knots)
    xy = roots[:, None, :] + (length[:, None] * direction)[:, None, :] * t[None, :, None]
    simplex = surface.find_simplex(xy)
    valid = (simplex >= 0).all(axis=1)
    xy, simplex = xy[valid], simplex[valid]
    transform = surface.transform[simplex]
    bary = np.einsum("...ij,...j->...i", transform[..., :2, :], xy - transform[..., 2, :])
    weights = np.concatenate((bary, 1-bary.sum(axis=-1, keepdims=True)), axis=-1)
    z = (weights * top[surface.simplices[simplex], 2]).sum(axis=-1)
    z += .00012 + .0006 * np.sin(np.pi * t) + .00025 * t
    return np.dstack((xy, z)).astype(np.float32)


def main():
    OUT.mkdir(exist_ok=True)
    cam_doc = json.loads((REF / "cameras_6view.json").read_bytes())
    camera = cam_doc["cams"][BACK]
    mask = cv2.imread(str(REF / "masks_6view" / BACK / "hair.png"), cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (camera["res_w"], camera["res_h"]), interpolation=cv2.INTER_AREA)
    baseline = json.loads((BASE / "vela_iter7b_gpt26_report.json").read_bytes())
    track1 = load_npz(next((BASE / "02_track1_cycles").glob("*track1.npz")))
    source = track1["strands"]
    cut, count = trim_nape(source, camera, mask, cam_doc["head_center"])
    with np.load(REF / "canonical_scalp_gpt26.npz") as scalp:
        undercoat = crown_fibers(scalp, baseline["style"]["part_x_m"], cut.shape[1])
    state = load_npz(next((BASE / "03_track2_gaussianhair").glob("*state.npz")))
    nearest = cKDTree(source[:, 0]).query(undercoat[:, 0])[1]
    # Inherit local source root shades. The small spread keeps the undercoat articulated.
    color = track1["strand_rgb_lin"][nearest, :1].astype(np.float32)
    gradient = np.linspace(.78, 1.12, cut.shape[1])[None, :, None]
    track1["strand_rgb_lin"] = np.concatenate((track1["strand_rgb_lin"], (color*gradient).astype(np.float16)))
    for field in ("child_guide_idx", "child_guide_w"):
        track1[field] = np.concatenate((track1[field], track1[field][nearest]))
    track1["strand_layer"] = np.concatenate((track1["strand_layer"], np.zeros(len(nearest), dtype=track1["strand_layer"].dtype)))
    track1["strands"] = np.concatenate((cut, undercoat))
    np.savez_compressed(OUT / "cycles_strands.npz", **track1)

    # Gaussian and runtime tracks share the corrected nape. The extra fine fibers
    # cover the Cycles part where individual rendered strands reveal the blue scalp.
    state["strands"] = cut.astype(state["strands"].dtype)
    controls, guides_cut = trim_nape(state["guide_ctrl_refined"], camera, mask, cam_doc["head_center"])
    state["guide_ctrl_refined"] = controls
    np.savez_compressed(OUT / "gaussian_state.npz", **state)
    config = json.loads((BASE / "02_track1_cycles/_track1_cycles_in.json").read_bytes())
    config.update(out_dir=str(OUT), out_blend=str(OUT / "vela_crown_nape.blend"), strands_npz=str(OUT / "cycles_strands.npz"))
    (OUT / "cycles_config.json").write_text(json.dumps(config, indent=2))
    stats = {"original_strands": len(source), "trimmed_strands": count, "undercoat_strands": len(nearest),
             "trimmed_guides": guides_cut, "max_original_root_displacement_m": float(np.abs(source[:, 0] - cut[:, 0]).max())}
    (OUT / "geometry.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()

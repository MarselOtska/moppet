"""Export the polished groom and score its six views using the 7b camera and scoring recipe."""
import json
import runpy

import cv2
import numpy as np
import torch

from moppet.hair import gaussian_hair as gauss
from moppet.hair import hybrid_coupling as hybrid
from moppet.hair.bspline_backbone import build_clamped_cubic_bspline_matrix, evaluate_bspline_strands
from moppet.hair.scalp_rectified_flow import export_ue_groom_alembic
from polish_vela_groom import BASE, ENGINE, OUT, REF, load_npz


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32)


def transmittance(strands, center, rig):
    # Each ray samples the same full-groom density grid. Bound the number of
    # simultaneous ray samples so a second renderer can use the same GPU.
    local = strands - center
    grid, lo, hi = gauss.build_hair_density_grid_torch(local, grid_res=rig.grid_res)
    middle = ((local[:, :-1] + local[:, 1:]) * .5).reshape(-1, 3)
    direct = middle.new_empty(len(rig.lights), len(middle))
    scatter = torch.empty_like(direct)
    for i, light in enumerate(rig.lights):
        direction = tensor(light.direction)
        direction /= direction.norm().clamp_min(1e-6)
        for start in range(0, len(middle), 65536):
            rows = slice(start, start+65536)
            direct[i, rows], scatter[i, rows] = gauss.raymarch_dual_scatter_torch(
                middle[rows], direction.expand_as(middle[rows]), grid, lo, hi,
                sigma_ext=rig.sigma_ext, n_steps=12, max_dist_m=.22)
    return direct, scatter


def export_guides(state, cycles):
    old = hybrid.load_unified_cbhair_v2(next((BASE / "04_track3_hybrid").glob("*.cbhair")))
    header = old.pop("header")
    old.update(guide_ctrl=state["guide_ctrl_refined"], guide_roots=state["guide_roots"],
               guide_uv=state["guide_uv"], guide_normals=state["guide_normals"])
    hybrid.save_unified_cbhair_v2(OUT / "vela_crown_nape.cbhair", **old,
                                 metadata={**header["metadata"], "version": "vela_iter7c_crown_nape"})
    matrix = build_clamped_cubic_bspline_matrix(n_ctrl=8, n_eval=16, device="cpu")
    guides = evaluate_bspline_strands(tensor(old["guide_ctrl"]), matrix).cpu().numpy()
    export_ue_groom_alembic(OUT / "vela_crown_nape.abc", guide_strands=guides, render_strands=cycles["strands"],
                            guide_rgb=np.repeat(old["guide_albedo_lin"][:, None], 16, axis=1),
                            guide_uv=old["guide_uv"], render_uv=old["guide_uv"][cycles["child_guide_idx"][:, 0]],
                            render_rgb=cycles["strand_rgb_lin"], root_width_m=.00021, tip_width_m=.000085)


def read_image(path, size, color=False):
    im = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if color else im.astype(np.float32) / 255


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    driver = runpy.run_path(str(ENGINE / "vela/04f_run_vela_v3_iter7b_gpt26_1to1.py"))
    score = driver["_eval_view_metrics"]
    cameras = json.loads((REF / "cameras_6view.json").read_bytes())
    state = load_npz(OUT / "gaussian_state.npz")
    cycles = load_npz(OUT / "cycles_strands.npz")
    export_guides(state, cycles)
    # Preserve the fitter's original FP32 positions when rendering both Gaussian tracks.
    strands = cycles["strands"][:len(state["strands"])]
    results = {}
    rig = gauss.GaussianHairLightRig()
    for track in (2, 3):
        rows = slice(None) if track == 2 else np.linspace(0, len(strands)-1, 64000, dtype=int)
        strands_gpu = tensor(strands[rows])
        radius = tensor(state["rad_mult"][rows])
        if track == 2:
            fibers = gauss.strands_to_cylindrical_gaussians(strands_gpu, root_radius_m=.00040, tip_radius_m=.00017,
                                                           length_scale=.64, radius_mult=radius, max_radius_m=.0017)
            project = gauss.project_cylindrical_gaussians
        else:
            fibers = hybrid.strands_to_bishop_coupled_gaussians(strands_gpu, root_radius_m=.00046, tip_radius_m=.00020,
                                                               ribbon_aspect=1.30, radius_mult=radius, max_radius_m=.0019)
            project = hybrid.project_bishop_coupled_gaussians
        direct, scatter = transmittance(strands_gpu, tensor(cameras["head_center"]), rig)
        albedo = tensor(state["albedo_lin"][rows]).reshape(-1, 3)
        opacity = tensor(state["opac"][rows]).reshape(-1)
        roughness = tensor(state["roughness"][rows]).reshape(-1)
        scores = {}
        for name, cam in cameras["cams"].items():
            width, height = cam["res_w"], cam["res_h"]
            size = (width, height)
            rot, trans = tensor(cam["R"]), tensor(cam["t"]).reshape(3)
            xy, z, conic, rad, _ = project(fibers, tensor(cam["K_res"]), rot, trans, width, height)
            color = gauss.compute_gaussian_hair_scattering(fibers.means, fibers.tangents, albedo, roughness,
                                                           -rot.T @ trans, rig, t_dir_lights=direct,
                                                           t_ms_lights=scatter, output_srgb=True)
            bare = read_image(cam["bare_png"], size, True)
            depth = cv2.resize(np.load(cam["bare_depth_npy"]), size, interpolation=cv2.INTER_NEAREST)
            # Keep geometry and lighting on the host. Only the tiled raster pass
            # needs a CUDA device, which leaves room for the production renderer.
            inputs = (xy, z, conic, color, opacity, rad, tensor(bare)/255, tensor(depth))
            rgb, alpha = gauss.rasterize_cylindrical_hair(*(value.cuda() for value in inputs),
                                                         head_margin=.0020, depth_tau=.0024)
            rgb = (rgb.clamp(0, 1)*255).round().byte().cpu().numpy()
            cv2.imwrite(str(OUT / f"track{track}_{name}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            masks = REF / "masks_6view" / name
            ref = read_image(REF / "gpt26_aligned" / f"gpt26_aligned_{name}.png", size, True)
            labels = [read_image(masks / f"{field}.png", size) for field in ("hair", "skin", "head_silhouette")]
            scores[name] = score(rgb, ref, alpha.cpu().numpy(), *labels, depth)
            if track == 2 and name.startswith("03-01"):
                gauss.export_gaussian_hair_ply(OUT / "vela_crown_nape.ply", fibers, color, opacity)
            print(f"Scored track {track} {name}", flush=True)
        results[f"track{track}_per_view"] = scores
        del xy, z, conic, rad, color, fibers, strands_gpu, radius, direct, scatter, albedo, opacity, roughness
        torch.cuda.empty_cache()
    (OUT / "gaussian_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

"""Re-render a stored legacy run's state through the cylindrical and Bishop Gaussian tracks.

The legacy scripts stored the final strands (float32), and the fitted per-segment colour, opacity, radius
multiplier and roughness (float16). Rendering those again, forward only, with each script's own constants
answers a narrower question than a full replay: does each backend still turn the same state into the same
image and the same reported numbers? It needs no fitting and little GPU memory.

No half-pixel correction is applied here: the point is to reproduce what the legacy scripts drew.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from moppet.core.paths import package_root
from moppet.hairbench.cases import load_bare_depth, load_view_reference
from moppet.hairbench.legacy_eval import load_driver_module

_TRACKS = {
    "cylindrical": ("track2_per_view", "03_track2_gaussianhair", "track2_gaussianhair_"),
    "bishop": ("track3_per_view", "04_track3_hybrid", "track3_bishop_"),
}


def rerender_stored_gaussian_tracks(run: str, params: dict, stored_dir: Path | str, out_dir: Path | str, *, root: Path | None = None, device=None) -> dict:
    import torch

    from moppet.hair.gaussian_hair import (
        GaussianHairLightRig,
        compute_gaussian_hair_scattering,
        compute_hair_transmittance_multi_light,
        project_cylindrical_gaussians,
        rasterize_cylindrical_hair,
        strands_to_cylindrical_gaussians,
    )
    from moppet.hair.hybrid_coupling import project_bishop_coupled_gaussians, strands_to_bishop_coupled_gaussians

    root = Path(root) if root is not None else package_root()
    stored_dir, out_dir = Path(stored_dir), Path(out_dir)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case = json.loads((root / params["case"]).read_text(encoding="utf-8"))
    legacy_metric = load_driver_module(root / params["driver"])._eval_view_metrics
    report = json.loads((stored_dir / params["report"]).read_text(encoding="utf-8"))

    with np.load(stored_dir / params["strands_npz"]) as z:
        strands = z["strands"].astype(np.float32)
    with np.load(stored_dir / params["state_npz"]) as z:
        albedo = z["albedo_lin"].astype(np.float32)
        opac = z["opac"].astype(np.float32)
        rad_mult = z["rad_mult"].astype(np.float32)
        rough = z["roughness"].astype(np.float32)
    n = strands.shape[0]

    views = {}
    for vn, v in case["views"].items():
        ref = load_view_reference(case, vn, root=root)
        w, h = int(v["width"]), int(v["height"])
        bare = cv2.cvtColor(cv2.resize(cv2.imread(str(root / v["bare_image"]), cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        views[vn] = {"ref": ref, "bare": bare, "bd": load_bare_depth(case, vn, root=root), "v": v}

    out: dict = {"run": run, "n_strands": int(n)}
    with torch.no_grad():
        light_rig = GaussianHairLightRig()
        hc_t = torch.as_tensor(case["head_center"], device=dev, dtype=torch.float32)
        f32 = lambda a: torch.as_tensor(a, device=dev, dtype=torch.float32)

        def render_track(track: str, gaussians, project, col, rg, op, st) -> dict:
            key, sub, prefix = _TRACKS[track]
            (out_dir / sub).mkdir(parents=True, exist_ok=True)
            t_dir, t_ms = compute_hair_transmittance_multi_light(st, hc_t, light_rig)
            per_view: dict = {}
            for vn, d in views.items():
                v = d["v"]
                k, r, t = f32(v["K"]), f32(v["R"]), f32(v["t"])
                cam_pos = f32(-np.asarray(v["R"], np.float64).T @ np.asarray(v["t"], np.float64))
                xy, depth, conic, rad, _ = project(gaussians, k, r, t, int(v["width"]), int(v["height"]))
                rgb = compute_gaussian_hair_scattering(gaussians.means, gaussians.tangents, col, rg, cam_pos, light_rig, t_dir_lights=t_dir, t_ms_lights=t_ms, output_srgb=True)
                img, alp = rasterize_cylindrical_hair(
                    xy, depth, conic, rgb, op, rad, f32(d["bare"].astype(np.float32) / 255.0), f32(d["bd"]),
                    head_margin=float(params["head_margin_m"]), depth_tau=float(params["depth_tau_m"]),
                )
                im_u8 = (img.clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
                al = alp.clamp(0.0, 1.0).cpu().numpy()
                cv2.imwrite(str(out_dir / sub / f"{prefix}{vn}.png"), cv2.cvtColor(im_u8, cv2.COLOR_RGB2BGR))
                np.save(out_dir / sub / f"{prefix}alpha_{vn}.npy", al.astype(np.float16))
                ref = d["ref"]
                got = legacy_metric(im_u8, ref.ref_rgb, al, ref.ref_hair, ref.visible_skin, ref.ref_foreground, d["bd"])
                want = report[key][vn]
                entry = {"legacy_metrics": got, "reported": want, "abs_delta": {m: abs(float(got[m]) - float(want[m])) for m in want if m in got}}
                stored_png = stored_dir / sub / f"{prefix}{vn}.png"
                if stored_png.exists():
                    old = cv2.cvtColor(cv2.imread(str(stored_png), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.int16)
                    diff = np.abs(old - im_u8.astype(np.int16))
                    entry["mean_abs_level_diff"] = float(diff.mean())
                    entry["pct_px_diff_gt_2_levels"] = float((diff.max(axis=-1) > 2).mean() * 100.0)
                per_view[vn] = entry
            metrics = sorted({m for e in per_view.values() for m in e["abs_delta"]})
            return {
                "per_view": per_view,
                "worst_abs_delta": {m: max(e["abs_delta"].get(m, 0.0) for e in per_view.values()) for m in metrics},
                "worst_mean_abs_level_diff": max(e.get("mean_abs_level_diff", float("nan")) for e in per_view.values()),
            }

        st_all = f32(strands)
        cp = params["cylindrical"]
        cyl = strands_to_cylindrical_gaussians(
            st_all, root_radius_m=cp["root_radius_m"], tip_radius_m=cp["tip_radius_m"], length_scale=cp["length_scale"],
            radius_mult=f32(rad_mult), max_radius_m=cp["max_radius_m"],
        )
        out["cylindrical"] = render_track("cylindrical", cyl, project_cylindrical_gaussians, f32(albedo.reshape(-1, 3)), f32(rough.reshape(-1)), f32(opac.reshape(-1)), st_all)
        del cyl
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        bp = params["bishop"]
        sel = np.linspace(0, n - 1, int(bp["n_strands"]), dtype=np.int64)
        st_sel = f32(strands[sel])
        bish = strands_to_bishop_coupled_gaussians(
            st_sel, root_radius_m=bp["root_radius_m"], tip_radius_m=bp["tip_radius_m"], ribbon_aspect=bp["ribbon_aspect"],
            radius_mult=f32(rad_mult[sel]), max_radius_m=bp["max_radius_m"],
        )
        out["bishop"] = render_track("bishop", bish, project_bishop_coupled_gaussians, f32(albedo[sel].reshape(-1, 3)), f32(rough[sel].reshape(-1)), f32(opac[sel].reshape(-1)), st_sel)
    (out_dir / "rerender_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def rerender_stored_cycles(run: str, params: dict, stored_dir: Path | str, out_dir: Path | str, *, root: Path | None = None, timeout_s: int = 1500) -> dict:
    """Render the stored Track 1 strands again with the stored Cycles configuration, into ``out_dir``.

    Only the output folder is changed (and no .blend is saved); everything else is the stored config.
    Returns per-view image differences against the stored renders and the legacy metrics of the new
    renders beside the stored report.
    """
    import subprocess

    from moppet.core.paths import blender_scripts_dir, find_blender
    from moppet.hairbench.legacy_eval import recompute_track1_from_stored

    root = Path(root) if root is not None else package_root()
    stored_dir, out_dir = Path(stored_dir), Path(out_dir)
    t1_stored = stored_dir / "02_track1_cycles"
    t1_out = out_dir / "02_track1_cycles"
    t1_out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((t1_stored / "_track1_cycles_in.json").read_text(encoding="utf-8"))
    cfg["out_dir"] = str(t1_out)
    cfg.pop("out_blend", None)
    in_j, out_j = t1_out / "_track1_cycles_in.json", t1_out / "_track1_cycles_out.json"
    in_j.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    blender = find_blender()
    if blender is None:
        raise RuntimeError("Blender not found")
    cmd = [str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(blender_scripts_dir() / "render_studio_hair_cycles.py"), "--", str(in_j), str(out_j)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    (t1_out / "blender_log.txt").write_text(proc.stdout[-20000:] + "\n--- stderr ---\n" + proc.stderr[-5000:], encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Blender Cycles re-render failed (rc={proc.returncode}); see {t1_out / 'blender_log.txt'}")
    backend = json.loads(out_j.read_text(encoding="utf-8")).get("backend") if out_j.exists() else None

    case = json.loads((root / params["case"]).read_text(encoding="utf-8"))
    report = json.loads((stored_dir / params["report"]).read_text(encoding="utf-8"))["track1_per_view"]
    prefix = cfg["prefix"] + "_"
    got = recompute_track1_from_stored(root / params["driver"], root / case["source_step0_report"], t1_out, list(report), prefix=prefix)
    per_view: dict = {}
    for vn, want in report.items():
        entry = {"legacy_metrics": got[vn], "reported": want, "abs_delta": {m: abs(float(got[vn][m]) - float(want[m])) for m in want if m in got[vn]}}
        new = cv2.imread(str(t1_out / f"{prefix}{vn}.png"), cv2.IMREAD_COLOR).astype(np.int16)
        old = cv2.imread(str(t1_stored / f"{prefix}{vn}.png"), cv2.IMREAD_COLOR).astype(np.int16)
        diff = np.abs(new - old)
        entry["mean_abs_level_diff"] = float(diff.mean())
        entry["pct_px_diff_gt_2_levels"] = float((diff.max(axis=-1) > 2).mean() * 100.0)
        m_new = cv2.imread(str(t1_out / f"{prefix}mask_{vn}.png"), 0) > 127
        m_old = cv2.imread(str(t1_stored / f"{prefix}mask_{vn}.png"), 0) > 127
        entry["mask_iou_new_vs_stored"] = float((m_new & m_old).sum() / max((m_new | m_old).sum(), 1))
        per_view[vn] = entry
    metrics = sorted({m for e in per_view.values() for m in e["abs_delta"]})
    res = {
        "run": run, "backend": backend, "per_view": per_view,
        "worst_abs_delta": {m: max(e["abs_delta"].get(m, 0.0) for e in per_view.values()) for m in metrics},
        "worst_mean_abs_level_diff": max(e["mean_abs_level_diff"] for e in per_view.values()),
        "worst_mask_iou_new_vs_stored": min(e["mask_iou_new_vs_stored"] for e in per_view.values()),
    }
    (out_dir / "rerender_cycles_report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def cap_effect_on_cycles_mask(stored_dir: Path | str, out_dir: Path | str, *, samples: int = 8, timeout_s: int = 1500) -> dict:
    """How much of a stored run's Cycles "hair mask" is the scalp cap rather than strands.

    Renders the stored Track 1 configuration twice, once as stored and once with ``root_cap_npz`` removed,
    and compares the hair-mask pass of the two (the beauty pass is rendered at a low sample count and not
    used). Everything else in the configuration is unchanged.
    """
    import subprocess

    from moppet.core.paths import blender_scripts_dir, find_blender

    stored_dir, out_dir = Path(stored_dir), Path(out_dir)
    base = json.loads((stored_dir / "02_track1_cycles" / "_track1_cycles_in.json").read_text(encoding="utf-8"))
    if not base.get("root_cap_npz"):
        return {"has_cap": False}
    blender = find_blender()
    if blender is None:
        raise RuntimeError("Blender not found")
    masks: dict[str, dict[str, np.ndarray]] = {}
    for variant in ("with_cap", "without_cap"):
        d = out_dir / f"cap_{variant}"
        d.mkdir(parents=True, exist_ok=True)
        cfg = dict(base, out_dir=str(d), samples=int(samples))
        cfg.pop("out_blend", None)
        for k in ("animated_strands_npy", "turntable_angles_deg"):
            cfg.pop(k, None)
        if variant == "without_cap":
            cfg.pop("root_cap_npz")
        in_j, out_j = d / "_in.json", d / "_out.json"
        in_j.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        proc = subprocess.run(
            [str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(blender_scripts_dir() / "render_studio_hair_cycles.py"), "--", str(in_j), str(out_j)],
            capture_output=True, text=True, timeout=timeout_s,
        )
        if proc.returncode != 0:
            (d / "blender_log.txt").write_text(proc.stdout[-20000:] + "\n--- stderr ---\n" + proc.stderr[-5000:], encoding="utf-8")
            raise RuntimeError(f"Blender failed for {variant}; see {d / 'blender_log.txt'}")
        masks[variant] = {p.name.split("_mask_", 1)[1][:-4]: cv2.imread(str(p), 0) > 127 for p in sorted(d.glob("*_mask_*.png"))}
    per_view = {}
    for vn, with_cap in masks["with_cap"].items():
        without = masks["without_cap"][vn]
        per_view[vn] = {
            "mask_px_with_cap": int(with_cap.sum()),
            "mask_px_without_cap": int(without.sum()),
            "cap_only_px": int((with_cap & ~without).sum()),
            "cap_only_share_of_mask": float((with_cap & ~without).sum() / max(with_cap.sum(), 1)),
        }
    res = {"has_cap": True, "per_view": per_view, "worst_cap_only_share": max(v["cap_only_share_of_mask"] for v in per_view.values())}
    (out_dir / "cap_effect.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res

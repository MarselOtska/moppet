"""Synthetic cases: a groom that is known exactly, seen through the cameras of an existing case and from an orbit.

The groom's strands are rendered with the coverage renderer over the case's own bare-head renders, which
gives reference images, hair masks and the true depth of the visible hair for every view. Orbit views use
a depth map of the head mesh as the occluder and are never fitted. Because the same renderer makes the
references and scores the reconstructions, a perfect reconstruction scores exactly; nothing here says how
well the renderer matches a photograph.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from moppet.core.paths import package_root
from moppet.hairbench.camera import Camera, orbit_camera
from moppet.hairbench.cases import BARE_DEPTH_BACKGROUND_M, UNITS
from moppet.hairbench.meshdepth import mesh_depth_map
from moppet.hairbench.protocol import camera_yaw_deg
from moppet.hairbench.render import CoverageSettings, render_strand_coverage, render_strand_depth

DEFAULT_ORBIT_YAWS_DEG = tuple(float(a) for a in range(0, 360, 30))
DEFAULT_ELEVATED = ((0.0, 40.0), (180.0, 40.0))            # (yaw, pitch) in degrees
HAIR_BASE_RGB = (0.42, 0.30, 0.20)
ORBIT_BACKGROUND_RGB = (120, 122, 126)
ORBIT_HEAD_RGB = (176, 140, 120)


def strand_colours(n: int, seed: int, *, base_rgb: Sequence[float] = HAIR_BASE_RGB, spread: float = 0.35) -> np.ndarray:
    """One colour per strand: the base colour times a log-normal gain, so neighbouring strands differ in lightness."""
    gain = np.exp(np.random.default_rng(seed).normal(0.0, spread, size=n))
    return np.clip(np.asarray(base_rgb, dtype=np.float64)[None, :] * gain[:, None], 0.0, 1.0).astype(np.float32)


def _rel(path: Path, root: Path) -> str:
    return os.path.relpath(str(path), str(root)).replace("\\", "/")


def _write_view(folder: Path, strands: np.ndarray, colours: np.ndarray, cam: Camera, bare_rgb: np.ndarray, bare_depth: np.ndarray, settings: CoverageSettings) -> None:
    folder.mkdir(parents=True)
    shown = render_strand_coverage(strands, cam, bare_depth, settings=settings, background_rgb=bare_rgb, strand_rgb=colours)
    depth = render_strand_depth(strands, cam, bare_depth, settings=settings)
    hair = shown["alpha"] > 0.5
    skin = (bare_depth < BARE_DEPTH_BACKGROUND_M) & ~hair
    cv2.imwrite(str(folder / "image.png"), cv2.cvtColor(shown["rgb"], cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(folder / "hair.png"), np.where(hair, np.maximum(np.round(shown["alpha"] * 255.0), 128), np.minimum(np.round(shown["alpha"] * 255.0), 127)).astype(np.uint8))
    cv2.imwrite(str(folder / "skin.png"), np.where(skin, 255, 0).astype(np.uint8))
    cv2.imwrite(str(folder / "foreground.png"), np.where(hair | skin, 255, 0).astype(np.uint8))
    np.save(folder / "gt_hair_depth.npy", depth["depth"].astype(np.float32))


def build_synthetic_case(
    source_case: dict,
    strands: np.ndarray,
    *,
    name: str,
    data_dir: Path | str,
    root: Path | None = None,
    orbit_yaws_deg: Sequence[float] = DEFAULT_ORBIT_YAWS_DEG,
    elevated: Sequence[tuple[float, float]] = DEFAULT_ELEVATED,
    settings: CoverageSettings = CoverageSettings(),
    seed: int = 2026,
) -> dict:
    """Write the files of a synthetic case under ``data_dir/name`` and return its manifest.

    Every view of ``source_case`` is kept with its camera, bare-head render and split. Orbit views at
    ``orbit_yaws_deg`` (level) and ``elevated`` (yaw, pitch) are added as development-validation views.
    """
    root = Path(root) if root is not None else package_root()
    out = Path(data_dir) / name
    if out.exists():
        raise FileExistsError(f"synthetic case folder already exists: {out}")
    strands = np.asarray(strands, dtype=np.float32)
    colours = strand_colours(len(strands), seed)
    out.mkdir(parents=True)
    np.savez_compressed(out / "ground_truth_strands.npz", strands=strands)
    center = np.asarray(source_case["head_center"], dtype=np.float64)
    views: dict[str, dict] = {}

    def entry(vn: str, cam: Camera, split: str, bare_image: str, bare_depth: str, orbit: dict | None) -> dict:
        folder = out / vn
        return {
            "split": split, "width": cam.width, "height": cam.height,
            "K": np.asarray(cam.K).tolist(), "R": np.asarray(cam.R).tolist(), "t": np.asarray(cam.t).tolist(),
            "image": _rel(folder / "image.png", root), "hair_mask": _rel(folder / "hair.png", root),
            "skin_mask": _rel(folder / "skin.png", root), "foreground_mask": _rel(folder / "foreground.png", root),
            "bare_image": bare_image, "bare_depth": bare_depth,
            "gt_hair_depth": _rel(folder / "gt_hair_depth.npy", root), "orbit": orbit,
        }

    for vn, v in source_case["views"].items():
        cam = Camera.from_view(v)
        bare = cv2.cvtColor(cv2.resize(cv2.imread(str(root / v["bare_image"]), cv2.IMREAD_COLOR), (cam.width, cam.height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        depth = np.load(root / v["bare_depth"]).astype(np.float32)
        if depth.shape[:2] != (cam.height, cam.width):
            depth = cv2.resize(depth, (cam.width, cam.height), interpolation=cv2.INTER_NEAREST)
        _write_view(out / vn, strands, colours, cam, bare, depth, settings)
        views[vn] = entry(vn, cam, v["split"], v["bare_image"], v["bare_depth"], None)

    fit = [vn for vn, v in source_case["views"].items() if v["split"] == "fit"]
    base_name = min(fit or list(source_case["views"]), key=lambda vn: abs(camera_yaw_deg(source_case["views"][vn], center)))
    base = Camera.from_view(source_case["views"][base_name])
    base_yaw = camera_yaw_deg(source_case["views"][base_name], center)
    with np.load(root / source_case["head_mesh"]) as mesh:
        mesh_v, mesh_f = mesh["verts"], mesh["faces"]
    for yaw, pitch in [(float(y), 0.0) for y in orbit_yaws_deg] + [(float(y), float(p)) for y, p in elevated]:
        vn = f"orbit_y{int(round(yaw)) % 360:03d}" + (f"_p{int(round(pitch)):+03d}" if pitch else "")
        cam = orbit_camera(base, center, yaw_deg=yaw - base_yaw, pitch_deg=pitch)
        depth = mesh_depth_map(mesh_v, mesh_f, cam)
        bare = np.empty((cam.height, cam.width, 3), np.uint8)
        bare[:] = ORBIT_BACKGROUND_RGB
        bare[depth < BARE_DEPTH_BACKGROUND_M] = ORBIT_HEAD_RGB
        _write_view(out / vn, strands, colours, cam, bare, depth, settings)
        cv2.imwrite(str(out / vn / "bare.png"), cv2.cvtColor(bare, cv2.COLOR_RGB2BGR))
        np.save(out / vn / "bare_depth.npy", depth)
        views[vn] = entry(vn, cam, "dev_validation", _rel(out / vn / "bare.png", root), _rel(out / vn / "bare_depth.npy", root), {"yaw_deg": yaw, "pitch_deg": pitch, "base_view": base_name})

    case = {
        "name": name,
        "character": f"synthetic:{source_case.get('character', source_case['name'])}",
        "units": dict(UNITS),
        "head_center": [float(x) for x in center],
        "synthetic": {
            "source_case": source_case["name"],
            "ground_truth_strands": _rel(out / "ground_truth_strands.npz", root),
            "n_strands": int(strands.shape[0]),
            "n_points": int(strands.shape[1]),
            "coverage": asdict(settings),
            "colour_seed": int(seed),
            "limits": "references and scores come from the same coverage renderer; occluder of orbit views is the head mesh without clothing",
        },
        "views": views,
    }
    for key in ("head_mesh", "scalp", "head_blend", "studio_config"):
        if source_case.get(key):
            case[key] = source_case[key]
    return case

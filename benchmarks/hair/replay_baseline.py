# SPDX-License-Identifier: MIT
"""Replay the four local development archives into new, isolated directories."""

import argparse
import functools
import hashlib
import json
import os
import random
import runpy
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "out/hair_v3_engine"
BENCH = ROOT / "benchmarks/hair"
DRIVERS = {
    "vela_iter5": "vela/04b_run_vela_v3_iter5_360_perfection.py",
    "thorbo_iter2": "thorbo/01_run_thorbo_v3_tracks123.py",
    "vela_iter7_gpt26": "vela/04e_run_vela_v3_iter7_gpt26_6view.py",
    "thorbo_v5_hair_beard": "thorbo/01b_run_thorbo_v5_hair_and_3d_beard.py",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def ref(path):
    return (
        str(path.relative_to(ROOT).as_posix())
        if path.is_relative_to(ROOT)
        else str(path)
    )


def verify_replay_inputs(case, dest, mode):
    manifest_path = BENCH / "baseline/manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    expected = manifest["files"]
    spec = manifest["cases"][case]
    cfg = json.loads((ROOT / spec["cycles_config"]).read_bytes())
    names = {spec["cycles_config"], spec["cameras"], spec["driver"]}
    for view in spec["views"].values():
        names.update(v for k, v in view.items() if k != "role")
    config_files = (
        ("in_blend", "studio_cfg_json")
        if mode == "full"
        else (
            "in_blend",
            "strands_npz",
            "studio_cfg_json",
            "beard_strands_npz",
            "root_cap_npz",
        )
    )
    names.update(ref(Path(cfg[k])) for k in config_files if k in cfg)
    names.update(name for name in expected if name.startswith("blender/render_studio_"))
    if mode == "full":
        names.update(
            name
            for name in expected
            if name.startswith(("src/moppet/hair/", "src/moppet/rig/"))
        )
        inputs = {
            "vela_iter5": (
                "out/hair_v2_vela/00_base/face_fitted_ear_aligned.npz",
                "out/hair_v2_vela/00_base/canonical_scalp.npz",
            ),
            "vela_iter7_gpt26": (
                "out/hair_v2_vela/00_base/face_fitted_ear_aligned.npz",
                "out/hair_v3_engine/vela_gpt26_hair_refs/canonical_scalp_gpt26.npz",
                "out/hair_v3_engine/vela_gpt26_hair_refs/bare_inputs/_studio_cfg_local.json",
            ),
            "thorbo_iter2": (
                "out/hair_v3_engine/thorbo/00_base/canonical_scalp.npz",
                "out/rexThorbo_bald/02_face/face_fitted.npz",
            ),
            "thorbo_v5_hair_beard": (
                "assets/scalp/canonical_scalp_male_v2.npz",
                "out/rexThorbo_bald_clean_v5/02_face/face_fitted.npz",
                "out/rexThorbo_bald_clean_v5/01_base/landmark_map.json",
                "out/hair_v3_engine/thorbo/00_prepare_thorbo_step0.py",
            ),
        }
        names.update(inputs[case])
        auxiliary = json.loads((BENCH / "baseline/auxiliary_inputs.json").read_bytes())[
            "files"
        ]
        expected.update(auxiliary)
        names.update(k for k in auxiliary if Path(k).suffix == ".dll")
        if case == "thorbo_v5_hair_beard":
            names.update(
                k for k in expected if Path(k).name == "polish_thorbo_v5_cycles.py"
            )
            names.update(
                k
                for k in auxiliary
                if k.startswith(("out/rexThorbo_bald/", "out/rexThorbo_bald_clean_v5/"))
            )
    for name in sorted(names):
        path = ROOT / name
        if not path.is_file() or sha(path) != expected[name]["sha256"]:
            raise ValueError(f"Frozen replay input missing or changed: {name}")
    write_json(
        dest / "verified.json",
        {"manifest_sha256": sha(manifest_path), "files": sorted(names)},
    )


def cycles_command(case, dest, archived_settings=False):
    cfg_path = ARCHIVE / case / "02_track1_cycles/_track1_cycles_in.json"
    cfg = json.loads(cfg_path.read_bytes())
    files = [
        cfg_path,
        ROOT / "blender/render_studio_hair_cycles.py",
        ROOT / "blender/render_studio_bald.py",
    ]
    files.extend(
        Path(cfg[k])
        for k in (
            "in_blend",
            "strands_npz",
            "studio_cfg_json",
            "root_cap_npz",
            "beard_strands_npz",
        )
        if k in cfg
    )
    write_json(dest / "inputs.json", {ref(p): sha(p) for p in files})
    cfg["out_dir"] = str(dest)
    cfg.pop("out_blend", None)  # Saving an extra scene is optional in the renderer.
    bootstrap = []
    if archived_settings:
        settings = json.loads(
            (BENCH / "baseline" / (case + "-scene.json")).read_bytes()
        )
        for key in ("max_bounces", "transmission_bounces", "transparent_max_bounces"):
            cfg[key] = settings[key]
        for key in ("curve_shape", "curve_subdivisions"):
            cfg["hair_material"][key] = settings[key]
        cfg["archive_sample_clamp_indirect"] = settings["sample_clamp_indirect"]
        bootstrap = ["-P", str(BENCH / "apply_archive_clamp.py")]
    write_json(dest / "config.json", cfg)
    blender = Path(
        os.environ.get(
            "BLENDER_EXE", "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe"
        )
    )
    return [
        str(blender),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        *bootstrap,
        "-P",
        str(files[1]),
        "--",
        str(dest / "config.json"),
        str(dest / "rendered.json"),
    ]


def full_worker(case, dest):
    import numpy as np
    import torch

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    driver = ARCHIVE / DRIVERS[case]
    source = driver.read_text(encoding="utf-8")
    legacy_root = (
        'ROOT = Path(r"C:\\Users\\Public\\Documents\\Github\\model-workflow\\moppet")'
    )
    if source.count(legacy_root) != 1:
        raise ValueError("Legacy workspace layout changed")
    source = source.replace(legacy_root, "ROOT = REPLAY_ROOT")
    args = []
    # Rex's driver computes OUT inside main and also uses iter-name in filenames.
    if case == "thorbo_iter2":
        original = '    OUT = ROOT / "out" / "hair_v3_engine" / args.iter_name'
        if source.count(original) != 1:
            raise ValueError("Rex output layout changed")
        source = source.replace(original, "    OUT = REPLAY_DEST")
        args = ["--iter-name", case]
    staged = dest / "driver-replay.py"
    staged.write_text(source, encoding="utf-8")
    loaded = runpy.run_path(
        str(staged), init_globals={"REPLAY_DEST": dest, "REPLAY_ROOT": ROOT}
    )
    env = loaded["main"].__globals__
    env["OUT"] = dest
    env["ART"] = dest / "sheets"
    env["ART"].mkdir()
    sys.argv = [str(driver), *args]
    stages = {}

    def timed(name, function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.monotonic()
            result = function(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            stages.setdefault(name, []).append(round(time.monotonic() - start, 4))
            return result

        return call

    for name in (
        "build_multiview_hair_volume_v3",
        "build_3d_orientation_field_v3",
        "trace_guides_from_strand_field_v3",
        "sculpt_guides_differentiable_v3",
        "expand_4layer_salon_strands_v3",
        "_run_blender_cycles",
        "export_gaussian_hair_ply",
        "save_unified_cbhair_v2",
        "export_ue_groom_alembic",
    ):
        if name in env:
            env[name] = timed(name, env[name])
    try:
        env["main"]()
        if case == "thorbo_iter2":
            # The saved final config uses the driver's second, occupancy-transfer pass.
            sys.argv.append("--recal-track1-only")
            env["main"]()
        elif case == "thorbo_v5_hair_beard":
            # This external historical pass produced the archived 42K beard/config.
            # Keep the unpolished report too, including the cylindrical observations.
            base_report = dest / (case + "_report.json")
            write_json(dest / "pre_polish.json", json.loads(base_report.read_bytes()))
            polish_path = (
                Path(env["REX_ORIG_REFS"]).parent / "polish_thorbo_v5_cycles.py"
            )
            polish = runpy.run_path(str(polish_path))
            polish["main"].__globals__["OUT"] = dest
            polish["main"]()
    finally:
        import psutil

        write_json(
            dest / "profile.json",
            {
                "completed_calls_seconds": stages,
                "peak_pytorch_allocated_bytes": torch.cuda.max_memory_allocated()
                if torch.cuda.is_available()
                else None,
                "worker_peak_working_set_bytes": getattr(
                    psutil.Process().memory_info(), "peak_wset", None
                ),
            },
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["cycles", "archive-settings", "full", "_worker"])
    ap.add_argument("case", choices=DRIVERS)
    ap.add_argument("run_id")
    args = ap.parse_args()
    if not args.run_id or not all(c.isalnum() or c in "-_" for c in args.run_id):
        ap.error("run_id must be a filename label")
    mode = "full" if args.mode == "_worker" else args.mode
    dest = BENCH / "runs" / args.run_id / args.case / mode
    if args.mode == "_worker":
        full_worker(args.case, dest)
        return
    dest.mkdir(parents=True, exist_ok=False)
    verify_replay_inputs(args.case, dest, mode)
    if mode in ("cycles", "archive-settings"):
        command = cycles_command(
            args.case, dest, archived_settings=mode == "archive-settings"
        )
    else:
        command = [sys.executable, "-u", __file__, "_worker", args.case, args.run_id]
    write_json(dest / "command.json", command)
    start = time.monotonic()
    peak_rss = 0
    import psutil

    with (
        (dest / "log.txt").open("wb") as log,
        subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONHASHSEED": "42", "PYTHONUTF8": "1"},
        ) as result,
    ):
        worker = psutil.Process(result.pid)
        while result.poll() is None:
            try:
                group = [worker, *worker.children(recursive=True)]
                rss = sum(p.memory_info().rss for p in group)
                peak_rss = max(peak_rss, rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            try:
                result.wait(timeout=1)
            except subprocess.TimeoutExpired:
                continue
    write_json(
        dest / "status.json",
        {
            "exit_code": result.returncode,
            "sampled_peak_tree_working_set_bytes": peak_rss,
            "elapsed_seconds": round(time.monotonic() - start, 3),
        },
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()

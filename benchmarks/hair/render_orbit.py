# SPDX-License-Identifier: MIT
"""Render the existing headless Cycles orbit as an unscored development preview."""

import argparse
import json
import subprocess
import time
from pathlib import Path

from replay_baseline import (
    DRIVERS,
    cycles_command,
    verify_replay_inputs,
    write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=DRIVERS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    verify_replay_inputs(args.case, dest, "cycles")
    stats = {}
    for elevation, step in ((4, 10), (25, 90), (-15, 90)):
        frames = dest / f"elevation_{elevation}"
        frames.mkdir()
        command = cycles_command(args.case, frames, archived_settings=True)
        config = frames / "config.json"
        cfg = json.loads(config.read_bytes())
        cfg.update(
            turntable_angles_deg=list(range(0, 360, step)),
            turntable_elev_deg=elevation,
            res=384,
            samples=16,
            prefix="orbit",
        )
        write_json(config, cfg)
        start = time.monotonic()
        with (frames / "log.txt").open("wb") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        outputs = json.loads((frames / "rendered.json").read_bytes())[
            "turntable_frames"
        ]
        if len(outputs) != 360 // step or not all(Path(p).is_file() for p in outputs):
            raise RuntimeError("Incomplete orbit")
        stats[elevation] = {
            "views": len(outputs),
            "elapsed_s": time.monotonic() - start,
        }
        if step == 10:
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-n",
                    "-framerate",
                    "10",
                    "-i",
                    str(frames / "orbit_tt_%04d.png"),
                    "-c:v",
                    "libx264",
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                    str(dest / "turntable.mp4"),
                ],
                check=True,
            )
    write_json(
        dest / "status.json",
        {"purpose": "visual sanity only", "case": args.case, "elevations": stats},
    )


if __name__ == "__main__":
    main()

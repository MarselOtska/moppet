# SPDX-License-Identifier: MIT
"""Compare independent goal 00 refits, retaining every view and failed tolerance."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from replay_baseline import BENCH, write_json

ALLOWANCE = {
    "hair_iou": 0.005,
    "skin_bleed_pct": 0.1,
    "hair_dE_palette": 0.5,
    "psnr_full": 0.5,
    "psnr_hair": 0.5,
}


def read_report(directory):
    status = json.loads((directory / "status.json").read_bytes())
    if status["exit_code"]:
        raise RuntimeError(f"Replay failed in {directory}")
    return json.loads(next(directory.glob("*report.json")).read_bytes())


def logged_sculpt_iou(directory):
    pattern = r"\[Sculpt v3 \| it\s+(\d+)/\d+\] meanIoU=([\d.]+)"
    return {
        int(i): float(v)
        for i, v in re.findall(
            pattern, (directory / "log.txt").read_text(encoding="utf-8")
        )
    }


def difference(a, b, views):
    expected = {"observations": [], "counts": {}}
    for number in range(1, 4):
        key = f"track{number}_per_view"
        if any(set(report.get(key, {})) != set(views) for report in (a, b)):
            raise ValueError(f"Missing or mismatched views for {key}")
        for view, before in a[key].items():
            after = b[key][view]
            for metric, allowance in ALLOWANCE.items():
                if metric not in before or metric not in after:
                    raise ValueError(f"Missing {metric} for {key} {view}")
                if not np.isfinite([before[metric], after[metric]]).all():
                    raise ValueError(f"Nonfinite {metric} for {key} {view}")
                delta = round(after[metric] - before[metric], 6)
                expected["observations"].append(
                    {
                        "track": number,
                        "view": view,
                        "metric": metric,
                        "first": before[metric],
                        "second": after[metric],
                        "delta": delta,
                        "within": abs(delta) <= allowance,
                    }
                )
    expected["counts"] = {
        name: sum(row["within"] == value for row in expected["observations"])
        for name, value in (("within", True), ("outside", False))
    }
    return expected


def geometry(a, b):
    result = {}
    for field in (
        "guide_roots",
        "guide_uv",
        "child_guide_idx",
        "guide_ctrl_refined",
        "strands",
    ):
        first, second = a[field], b[field]
        if first.shape != second.shape or not (
            np.isfinite(first).all() and np.isfinite(second).all()
        ):
            raise ValueError(f"Shape mismatch or nonfinite geometry: {field}")
        result[field] = {
            "shape": list(first.shape),
            "bit_equal": np.array_equal(first, second),
        }
        if field in ("guide_ctrl_refined", "guide_roots", "strands"):
            displacement = np.linalg.norm(
                first.astype(np.float32) - second.astype(np.float32), axis=-1
            )
            result[field]["indexed_position_diff_mm_p50_p95_max"] = (
                np.percentile(displacement, [50, 95, 100]) * 1000
            ).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=("vela_iter5", "thorbo_iter2"),
        default=("vela_iter5", "thorbo_iter2"),
        help="Explicit subset for a partial investigation. Both cases are required for the gate.",
    )
    args = parser.parse_args()
    if (BENCH / "runs" / args.first).resolve() == (
        BENCH / "runs" / args.second
    ).resolve():
        parser.error("Specify two independent run directories")
    manifest = json.loads((BENCH / "baseline/manifest.json").read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    rows, result = [], {}
    for case in dict.fromkeys(args.cases):
        a, b = [
            BENCH / "runs" / label / case / "full"
            for label in (args.first, args.second)
        ]
        diffs = difference(
            read_report(a), read_report(b), manifest["cases"][case]["views"]
        )
        rows.extend({"case": case, **row} for row in diffs["observations"])
        with (
            np.load(next(a.glob("03*/*_state.npz"))) as x,
            np.load(next(b.glob("03*/*_state.npz"))) as y,
        ):
            result[case] = {
                **diffs["counts"],
                "geometry": geometry(x, y),
                "sculpt_mean_iou_at_logged_precision": [
                    logged_sculpt_iou(a),
                    logged_sculpt_iou(b),
                ],
            }
    write_json(
        args.output / "summary.json",
        {
            "allowances": ALLOWANCE,
            "runs": [args.first, args.second],
            "cases": result,
            "missing_cases": sorted({"vela_iter5", "thorbo_iter2"} - set(result)),
        },
    )
    with (args.output / "per_view.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    raise SystemExit(
        int(len(result) != 2 or any(c["outside"] for c in result.values()))
    )


if __name__ == "__main__":
    main()

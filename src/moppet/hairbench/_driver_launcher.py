"""Run one frozen driver script as ``__main__`` and report its peak GPU memory on the way out."""

from __future__ import annotations

import json
import runpy
import sys

GPU_PEAK_MARKER = "HAIRBENCH_GPU_PEAK="


def main() -> None:
    driver = sys.argv[1]
    sys.argv = [driver] + sys.argv[2:]
    try:
        runpy.run_path(driver, run_name="__main__")
    finally:
        info: dict[str, float] = {}
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            info = {
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
            }
        print(GPU_PEAK_MARKER + json.dumps(info), flush=True)


if __name__ == "__main__":
    main()

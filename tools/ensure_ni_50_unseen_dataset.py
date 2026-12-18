"""Expand and freeze quality/aaa2027/dataset-manifest.json to 20 dev / 20 holdout / 50 final_unseen."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moppet.aaa2027.dataset import ensure_frozen_dataset


def main() -> None:
    res = ensure_frozen_dataset(
        n_dev=20,
        n_holdout=20,
        n_final_unseen=50,
        res=512,
        samples=16,
        force_regenerate=False,
    )
    splits = res["split_summaries"]
    assert splits["cc0_gt_dev"]["count"] == 20, splits
    assert splits["cc0_gt_holdout"]["count"] == 20, splits
    assert splits["cc0_gt_final_unseen"]["count"] == 50, splits
    assert res["identity_leakage_passed"] is True, res
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

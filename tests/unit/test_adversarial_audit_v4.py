"""Goal 13 Adversarial Audit Unit Tests — Zero Character Branches, Zero Sealed Leakage, Clean-Room & Repeat Guards."""
from __future__ import annotations

import ast
import json
from pathlib import Path

from moppet.hair.eval_metrics import compare_repeat_ranges, compute_source_tree_digest, validate_split_manifest

REPO_ROOT = Path(__file__).resolve().parents[2]
HAIR_SRC = REPO_ROOT / "src" / "moppet" / "hair"
BLENDER_SRC = REPO_ROOT / "blender"
MANIFEST_DIR = REPO_ROOT / "benchmarks" / "hair" / "manifests"


def test_zero_hidden_character_name_branches_in_production_hair_code() -> None:
    """AST scan verifying zero production code in src/moppet/hair/ or blender/ branches on test character names."""
    banned = ("vela", "thorbo", "marr", "george", "prospector", "zyra", "thessk")
    violations: list[str] = []
    for folder in (HAIR_SRC, BLENDER_SRC):
        for py_file in sorted(folder.glob("*.py")):
            if py_file.name == "benchmark_cli.py":
                continue  # CLI manifest helper legitimately reads manifest case names
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, (ast.If, ast.Compare)):
                    src_seg = ast.unparse(node).lower()
                    for name in banned:
                        if f'"{name}' in src_seg or f"'{name}" in src_seg:
                            violations.append(f"{py_file.name}:{getattr(node, 'lineno', 0)} -> {name}")
    assert not violations, f"Found hidden character-name branches in production code: {violations}"


def test_zero_p5_cc_by_nc_sa_constants_in_production_source() -> None:
    """Verify P5 non-commercial curve constant (1.63 * c^5) has been completely removed from src/moppet/hair/."""
    hits = []
    for py_file in sorted(HAIR_SRC.glob("*.py")):
        txt = py_file.read_text(encoding="utf-8")
        if "1.63 *" in txt or "1.63*" in txt:
            hits.append(py_file.name)
    assert not hits, f"Found P5 1.63 curve constant in: {hits}"


def test_zero_sealed_test_set_leakage_in_phase_a_scripts() -> None:
    """Verify Phase A scripts (Goals 00-12) never unlock or fit on the sealed test set."""
    bench_dir = REPO_ROOT / "benchmarks" / "hair"
    leaks = []
    for py_file in sorted(bench_dir.glob("run_goal0*.py")) + sorted(bench_dir.glob("run_goal1[012]*.py")):
        txt = py_file.read_text(encoding="utf-8")
        if "allow_sealed=True" in txt or "allow_sealed = True" in txt:
            leaks.append(py_file.name)
    assert not leaks, f"Sealed test set unlocked in Phase A scripts: {leaks}"

    # Verify frozen dev and sealed protocol manifests still validate with zero leakage
    for mf in ("dev_split_manifest.json", "sealed_protocol.json"):
        p = MANIFEST_DIR / mf
        if p.exists():
            doc = json.loads(p.read_text(encoding="utf-8"))
            if "cases" in doc:
                res = validate_split_manifest(doc)
                assert res["valid"], f"Manifest {mf} invalid: {res['errors']}"


def test_source_tree_digest_and_repeat_range_comparator() -> None:
    """Verify source-tree digest determinism and 3-repeat non-overlapping range comparator."""
    d1 = compute_source_tree_digest(REPO_ROOT)
    d2 = compute_source_tree_digest(REPO_ROOT)
    assert d1["tree_sha256"] == d2["tree_sha256"] and d1["n_files"] >= 12

    assert compare_repeat_ranges([0.80, 0.81, 0.82], [0.83, 0.84, 0.85], higher_is_better=True)["verdict"] == "better"
    assert compare_repeat_ranges([0.80, 0.82, 0.84], [0.83, 0.85, 0.86], higher_is_better=True)["verdict"] == "overlapping"
    assert compare_repeat_ranges([9.0, 9.2, 9.4], [7.0, 7.2, 7.5], higher_is_better=False)["verdict"] == "better"
    assert compare_repeat_ranges([0.80, 0.81], [0.85, 0.86], higher_is_better=True)["verdict"] == "insufficient_repeats"

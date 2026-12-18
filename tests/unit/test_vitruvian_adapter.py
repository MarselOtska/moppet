"""Unit tests for the pluggable CC0 Vitruvian base mesh adapter (`vitruvian_cc0_v1`)."""

from __future__ import annotations

import ast
from pathlib import Path

from moppet.base.manifest import DEFAULT_REGISTRY
import moppet.base.vitruvian_cc0_adapter  # noqa: F401
from moppet.base.vitruvian_cc0_adapter import VitruvianCC0Adapter


def test_vitruvian_adapter_registered():
    assert "vitruvian_cc0_v1" in DEFAULT_REGISTRY.list_adapters()
    adapter = DEFAULT_REGISTRY.create("vitruvian_cc0_v1")
    assert isinstance(adapter, VitruvianCC0Adapter)
    assert adapter.adapter_id == "vitruvian_cc0_v1"


def test_vitruvian_arkit_and_viseme_recipe_coverage():
    """Verify build_vitruvian_cc0.py maps all 52 canonical ARKit morphs + 15 visemes (67 total)."""
    repo = Path(__file__).resolve().parents[2]
    src = (repo / "blender" / "build_vitruvian_cc0.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    recipes = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "ARKIT_AND_VISEME_RECIPES":
            recipes = ast.literal_eval(node.value)
            break
    assert isinstance(recipes, dict)
    assert len(recipes) == 67

    # Import canonical ARKIT_52 list from eval/blendshape_checks.py
    bc_src = (repo / "eval" / "blendshape_checks.py").read_text(encoding="utf-8")
    bc_tree = ast.parse(bc_src)
    arkit_52 = None
    for node in bc_tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", "") == "ARKIT_52":
                    arkit_52 = ast.literal_eval(node.value)
    assert arkit_52 is not None and len(arkit_52) == 52
    missing = [m for m in arkit_52 if m not in recipes]
    assert missing == [], f"Missing ARKit-52 morphs in vitruvian_cc0_v1: {missing}"
    visemes = [k for k in recipes if k.startswith("viseme_")]
    assert len(visemes) == 15

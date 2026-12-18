"""Unit tests for Comfy-Org/Direct3D-v3 discovery, registry metadata, and multi-view API prompt builder."""

from __future__ import annotations

import json
from pathlib import Path

from moppet.core.paths import find_direct3d_v3_models, package_root
from moppet.stages.direct3d_v3_refiner import (
    Direct3DV3Config,
    build_direct3d_v3_comfy_prompt,
    queue_direct3d_v3_refinement,
)


def test_build_direct3d_v3_prompt_4view_cascade() -> None:
    prompt = build_direct3d_v3_comfy_prompt(
        "3d/rex_coarse.glb",
        "refs/front.png",
        left_image_rel="refs/left.png",
        right_image_rel="refs/right.png",
        back_image_rel="refs/back.png",
    )
    classes = [node["class_type"] for node in prompt.values()]
    assert "Direct3DV3Conditioning" in classes
    assert classes.count("Direct3DV3UpsampleStage") == 2
    assert classes.count("KSampler") == 3
    assert classes.count("UNETLoader") == 3
    assert "Direct3DV3Decode" in classes
    assert "MeshSmoothNormals" in classes
    assert "SaveGLB" in classes
    # Every node reference must resolve to an existing node id in the prompt
    for nid, node in prompt.items():
        for inp_val in node["inputs"].values():
            if isinstance(inp_val, list) and len(inp_val) == 2 and isinstance(inp_val[0], str):
                assert inp_val[0] in prompt, f"Dangling link from node {nid} to {inp_val[0]}"


def test_build_direct3d_v3_prompt_single_stage_and_template_parity() -> None:
    cfg = Direct3DV3Config(stages=(1536,), seed=99)
    prompt = build_direct3d_v3_comfy_prompt("3d/coarse.glb", "refs/front.png", config=cfg)
    cond = next(n for n in prompt.values() if n["class_type"] == "Direct3DV3Conditioning")
    assert cond["inputs"]["resolution"] == "1536"
    assert "left_image" not in cond["inputs"]
    assert sum(1 for n in prompt.values() if n["class_type"] == "Direct3DV3UpsampleStage") == 0

    tpl = json.loads((package_root() / "assets" / "workflows" / "direct3d_v3_multiview_1536_api.json").read_text(encoding="utf-8"))
    assert tpl["8"]["class_type"] == "Direct3DV3Conditioning"
    assert tpl["17"]["class_type"] == "Direct3DV3Decode"
    assert tpl["19"]["class_type"] == "SaveGLB"


def test_direct3d_v3_dry_run_and_registry_commercial_classification() -> None:
    res = queue_direct3d_v3_refinement("3d/coarse.glb", "refs/front.png", dry_run=True)
    assert res["dry_run"] is True
    assert "prompt" in res
    discovered = find_direct3d_v3_models()
    if len(discovered) == 4:
        assert res["ok"] is True
        assert res["missing_weights"] == []

    reg_path = package_root() / "quality" / "aaa2027" / "model-registry.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in reg["models"]}
    assert "direct3d_v3_1_1" in by_id
    d3d = by_id["direct3d_v3_1_1"]
    assert d3d["commercial_redistribution_ok"] is True
    assert d3d["quarantined_from_release"] is False
    assert "MIT" in d3d["license"] and "DINOv3" in d3d["license"]
    assert "blip_3d_and_hunyuan3d" in by_id
    assert by_id["blip_3d_and_hunyuan3d"]["quarantined_from_release"] is True
    for p in d3d.get("local_files", {}).values():
        assert Path(p).exists()

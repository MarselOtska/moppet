"""Plan V4: the candidate builder must never write inside the golden assets."""

from __future__ import annotations

import importlib.util
import sys

import pytest

from moppet.aaa2027.v4.criteria import ROOT


def _builder():
    spec = importlib.util.spec_from_file_location("build_candidate", ROOT / "tools" / "v4" / "build_candidate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("out", ["quality/aaa2027/golden-assets/rex_thorbo_ni_v2",
                                 "quality/aaa2027/golden-assets/new_candidate",
                                 "quality/aaa2027/golden-assets"])
def test_refuses_golden_output(monkeypatch, out):
    mod = _builder()
    monkeypatch.setattr(sys, "argv", ["build_candidate.py", "--family", "rex_thorbo_ni_v2", "--out", out])
    with pytest.raises(SystemExit, match="refusing to build inside golden-assets"):
        mod.main()


def test_refuses_existing_output(monkeypatch, tmp_path):
    if not (ROOT / "quality/aaa2027/golden-assets/rex_thorbo_ni_v2/recipe.json").is_file():
        pytest.skip("golden NI v2 not present")
    mod = _builder()
    monkeypatch.setattr(sys, "argv", ["build_candidate.py", "--family", "rex_thorbo_ni_v2", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="output exists"):
        mod.main()


def test_refuses_output_inside_source(monkeypatch, tmp_path):
    src = tmp_path / "proj"
    src.mkdir()
    (src / "recipe.json").write_text("{}", encoding="utf-8")
    mod = _builder()
    monkeypatch.setattr(sys, "argv", ["build_candidate.py", "--source", str(src), "--out", str(src / "cand")])
    with pytest.raises(SystemExit, match="refusing to build inside the source project"):
        mod.main()


def test_family_and_source_are_exclusive(monkeypatch, tmp_path):
    mod = _builder()
    monkeypatch.setattr(sys, "argv", ["build_candidate.py", "--family", "x", "--source", str(tmp_path), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit):
        mod.main()

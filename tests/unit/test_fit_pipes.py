"""The two face-fit pipes (README, Pipes) select the fit's determinism through the environment."""

import pytest

from moppet.pipeline import PIPES, set_fit_pipe


def test_pipes_set_and_clear_determinism(monkeypatch):
    monkeypatch.delenv("MOPPET_DETERMINISTIC", raising=False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    assert PIPES == ("standard", "deterministic")
    set_fit_pipe("deterministic")
    import os

    assert os.environ["MOPPET_DETERMINISTIC"] == "1"
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]
    set_fit_pipe("standard")
    assert "MOPPET_DETERMINISTIC" not in os.environ


def test_unknown_pipe_rejected():
    with pytest.raises(ValueError):
        set_fit_pipe("fast")

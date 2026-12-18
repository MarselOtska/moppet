"""Environment record written beside every benchmark run."""

from __future__ import annotations

import subprocess

from moppet.core.paths import package_root
from moppet.hairbench.envinfo import collect_environment


def test_environment_record_names_the_commit_the_code_was_run_from() -> None:
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=package_root(), capture_output=True, text=True).stdout.strip()

    env = collect_environment()

    assert env["git"]["commit"] == head
    assert isinstance(env["git"]["dirty"], bool)


def test_environment_record_has_the_fields_a_reproduction_needs() -> None:
    env = collect_environment()

    for key in ("python", "platform", "packages", "gpu", "blender", "git", "cpu_count"):
        assert key in env, key
    assert {"numpy", "torch", "scipy", "cv2"} <= set(env["packages"])


def test_a_new_untracked_source_file_marks_the_checkout_dirty(tmp_path) -> None:
    from moppet.hairbench.envinfo import _git

    def git(*a: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    git("add", "a.py")
    git("commit", "-q", "-m", "init")
    assert _git(tmp_path)["dirty"] is False

    (tmp_path / "new_module.py").write_text("y = 2\n")

    assert _git(tmp_path)["dirty"] is True


def test_the_environment_record_separates_edited_source_from_other_untracked_files() -> None:
    git = collect_environment()["git"]

    assert isinstance(git["source_modified"], list) and isinstance(git["source_untracked"], list)
    assert len(git["source_digest"]) == 64

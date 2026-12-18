"""Files a .blend refers to by a path outside the frozen mirror. Runs Blender (a few seconds); skipped without it."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from moppet.core.paths import find_blender
from moppet.hairbench.blendpaths import blend_file_references, references_outside

_MAKE = """
import bpy, sys
out, outside_png = sys.argv[sys.argv.index("--") + 1:]
img = bpy.data.images.new("abs_tex", 4, 4)
img.filepath_raw = outside_png
img.source = "FILE"
rel = bpy.data.images.new("rel_tex", 4, 4)
rel.filepath_raw = "//textures/skin.png"
rel.source = "FILE"
img.use_fake_user = True      # a datablock nothing uses is not written to the file
rel.use_fake_user = True
bpy.ops.wm.save_as_mainfile(filepath=out)
"""


def test_an_image_referenced_by_an_absolute_path_outside_the_mirror_is_found_and_a_relative_one_is_not(tmp_path: Path) -> None:
    blender = find_blender()
    if blender is None:
        pytest.skip("Blender not installed")
    mirror = tmp_path / "mirror"
    (mirror / "scene").mkdir(parents=True)
    blend = mirror / "scene" / "head.blend"
    outside = tmp_path / "live" / "tex" / "hair.png"
    script = tmp_path / "make.py"
    script.write_text(_MAKE, encoding="utf-8")
    made = subprocess.run([str(blender), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script), "--", str(blend), str(outside)], capture_output=True, text=True, timeout=300)
    assert made.returncode == 0 and blend.is_file(), made.stdout[-800:]

    refs = blend_file_references(blend)

    by_name = {r["name"]: r for r in refs}
    assert {"abs_tex", "rel_tex"} <= set(by_name)
    assert Path(by_name["abs_tex"]["abspath"]) == outside
    assert [r["name"] for r in references_outside(refs, [mirror])] == ["abs_tex"]

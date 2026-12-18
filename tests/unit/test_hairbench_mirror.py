"""Frozen-input mirror for hair benchmarks: path rewriting, closure discovery and hash verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from moppet.hairbench.mirror import (
    PrefixMap,
    mirror_closure,
    sha256_file,
    verify_mirror,
)


def _win(p: Path) -> str:
    return str(p).replace("/", "\\")


def test_rewrite_text_handles_backslash_json_escaped_and_forward_slash_spellings(tmp_path: Path) -> None:
    src = tmp_path / "live"
    dst = tmp_path / "mirror"
    pm = PrefixMap([(src, dst)])
    bs = _win(src) + "\\out\\a.png"
    js = bs.replace("\\", "\\\\")
    fs = bs.replace("\\", "/")

    out, n = pm.rewrite_text(f'A = r"{bs}"\nB = "{js}"\nC = "{fs}"\n')

    assert n == 3
    assert _win(src) not in out and _win(src).replace("\\", "\\\\") not in out
    assert out.count(_win(dst)) + out.count(_win(dst).replace("\\", "\\\\")) + out.count(_win(dst).replace("\\", "/")) == 3
    # Each spelling keeps its own separator style so the surrounding file stays valid.
    assert f'A = r"{_win(dst)}\\out\\a.png"' in out
    assert f'B = "{_win(dst).replace(chr(92), chr(92) * 2)}\\\\out\\\\a.png"' in out
    assert f'C = "{_win(dst).replace(chr(92), "/")}/out/a.png"' in out


def test_rewrite_text_prefers_the_longest_matching_prefix(tmp_path: Path) -> None:
    outer = tmp_path / "live"
    inner = outer / "special"
    pm = PrefixMap([(outer, tmp_path / "m_outer"), (inner, tmp_path / "m_inner")])

    out, n = pm.rewrite_text(_win(inner / "x.bin"))

    assert n == 1
    assert out == _win(tmp_path / "m_inner" / "x.bin")


def test_rewrite_text_does_not_touch_a_sibling_that_only_shares_the_name_prefix(tmp_path: Path) -> None:
    pm = PrefixMap([(tmp_path / "moppet", tmp_path / "mirror")])
    sibling = _win(tmp_path / "moppet-other" / "x.bin")

    out, n = pm.rewrite_text(sibling)

    assert (out, n) == (sibling, 0)


def test_mirror_closure_copies_binaries_byte_exact_and_rewrites_json_references(tmp_path: Path) -> None:
    live = tmp_path / "live"
    (live / "out" / "base").mkdir(parents=True)
    blob = live / "out" / "base" / "scalp.npz"
    blob.write_bytes(bytes(range(256)) * 4)
    report = live / "out" / "base" / "report.json"
    report.write_text(json.dumps({"scalp": _win(blob), "n": 3}), encoding="utf-8")
    mirror = tmp_path / "mirror"

    man = mirror_closure([report], PrefixMap([(live, mirror)]))

    m_blob = mirror / "out" / "base" / "scalp.npz"
    m_report = mirror / "out" / "base" / "report.json"
    assert m_blob.read_bytes() == blob.read_bytes()
    assert json.loads(m_report.read_text(encoding="utf-8"))["scalp"] == _win(m_blob)
    by_dst = {e["dst"]: e for e in man["files"]}
    e_blob, e_rep = by_dst[str(m_blob)], by_dst[str(m_report)]
    assert e_blob["sha256_src"] == e_blob["sha256_dst"] == sha256_file(blob)
    assert e_blob["rewrites"] == 0
    assert e_rep["rewrites"] == 1 and e_rep["sha256_src"] != e_rep["sha256_dst"]
    assert e_rep["sha256_src"] == sha256_file(report)


def test_mirror_closure_follows_directory_references_and_skips_oversized_directories(tmp_path: Path) -> None:
    live = tmp_path / "live"
    masks = live / "masks" / "front"
    masks.mkdir(parents=True)
    (masks / "hair.png").write_bytes(b"h" * 10)
    (masks / "skin.png").write_bytes(b"s" * 10)
    big = live / "whole_project"
    big.mkdir()
    (big / "huge.bin").write_bytes(b"x" * 5000)
    report = live / "report.json"
    report.write_text(json.dumps({"masks_dir": _win(masks), "source_project": _win(big)}), encoding="utf-8")
    mirror = tmp_path / "mirror"

    man = mirror_closure([report], PrefixMap([(live, mirror)]), max_dir_bytes=1000)

    assert (mirror / "masks" / "front" / "hair.png").read_bytes() == b"h" * 10
    assert (mirror / "masks" / "front" / "skin.png").exists()
    assert not (mirror / "whole_project").exists()
    assert [s["src"] for s in man["skipped_large_dirs"]] == [str(big)]


def test_mirror_closure_reports_referenced_paths_that_do_not_exist(tmp_path: Path) -> None:
    live = tmp_path / "live"
    live.mkdir()
    report = live / "report.json"
    report.write_text(json.dumps({"gone": _win(live / "missing.npz")}), encoding="utf-8")

    man = mirror_closure([report], PrefixMap([(live, tmp_path / "mirror")]))

    assert man["missing"] == [str(live / "missing.npz")]


def test_mirror_closure_refuses_a_seed_outside_every_mapped_prefix(tmp_path: Path) -> None:
    stray = tmp_path / "elsewhere" / "a.json"
    stray.parent.mkdir()
    stray.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="outside every mapped prefix"):
        mirror_closure([stray], PrefixMap([(tmp_path / "live", tmp_path / "mirror")]))


def test_verify_mirror_reports_a_mirrored_file_that_changed_and_a_source_that_drifted(tmp_path: Path) -> None:
    live = tmp_path / "live"
    live.mkdir()
    a = live / "a.bin"
    b = live / "b.bin"
    a.write_bytes(b"aaaa")
    b.write_bytes(b"bbbb")
    mirror = tmp_path / "mirror"
    man = mirror_closure([a, b], PrefixMap([(live, mirror)]))
    assert verify_mirror(man) == []

    (mirror / "a.bin").write_bytes(b"tampered")
    b.write_bytes(b"live file was regenerated")

    problems = verify_mirror(man, check_sources=True)

    assert sorted(p["kind"] for p in problems) == ["mirror_changed", "source_drifted"]
    assert {p["kind"]: Path(p["path"]).name for p in problems} == {"mirror_changed": "a.bin", "source_drifted": "b.bin"}


def test_mirror_closure_is_repeatable_and_keeps_existing_identical_copies(tmp_path: Path) -> None:
    live = tmp_path / "live"
    live.mkdir()
    a = live / "a.bin"
    a.write_bytes(b"aaaa")
    mirror = tmp_path / "mirror"
    pm = PrefixMap([(live, mirror)])
    first = mirror_closure([a], pm)
    mtime = (mirror / "a.bin").stat().st_mtime_ns

    second = mirror_closure([a], pm)

    assert (mirror / "a.bin").stat().st_mtime_ns == mtime
    assert [e["sha256_dst"] for e in second["files"]] == [e["sha256_dst"] for e in first["files"]]


def test_mirror_closure_refuses_to_overwrite_a_mirror_copy_whose_source_changed(tmp_path: Path) -> None:
    live = tmp_path / "live"
    live.mkdir()
    a = live / "a.bin"
    a.write_bytes(b"aaaa")
    mirror = tmp_path / "mirror"
    pm = PrefixMap([(live, mirror)])
    mirror_closure([a], pm)
    a.write_bytes(b"changed upstream")

    with pytest.raises(RuntimeError, match="frozen copy differs"):
        mirror_closure([a], pm)
    assert (mirror / "a.bin").read_bytes() == b"aaaa"


def test_unmapped_absolute_paths_lists_only_paths_outside_the_allowed_roots(tmp_path: Path) -> None:
    from moppet.hairbench.mirror import unmapped_absolute_paths

    mirror = tmp_path / "mirror"
    inside = _win(mirror / "out" / "a.png")
    text = (
        'BLENDER = Path(r"C:\\Program Files\\Blender Foundation").glob("Blender 5*/blender.exe")\n'
        f'A = r"{inside}"\n'
        f'B = "{inside.replace(chr(92), chr(92) * 2)}"\n'
        'C = "D:/data/x.png"\n'
        'not_a_path = "ratio 3:/ 4"\n'
    )

    assert unmapped_absolute_paths(text, [mirror]) == ["C:\\Program Files\\Blender Foundation", "D:/data/x.png"]


def test_a_path_that_climbs_out_of_the_mirror_with_dot_dot_is_reported(tmp_path: Path) -> None:
    from moppet.hairbench.mirror import unmapped_absolute_paths

    mirror = tmp_path / "mirror"
    escape = _win(mirror / "out") + "\\..\\..\\elsewhere\\x.npz"
    stays = _win(mirror / "out") + "\\run\\..\\base\\scalp.npz"
    text = f'A = r"{escape}"\nB = r"{stays}"\n'

    assert unmapped_absolute_paths(text, [mirror]) == [escape]


def test_network_paths_are_reported_in_raw_and_escaped_spelling(tmp_path: Path) -> None:
    from moppet.hairbench.mirror import unmapped_absolute_paths

    text = 'A = r"\\\\fileserver\\share\\refs\\front.png"\nB = "\\\\\\\\nas\\\\hair\\\\x.npz"\nC = "\\\\d+ is a pattern, not a path"\n'

    assert unmapped_absolute_paths(text, [tmp_path]) == ["\\\\fileserver\\share\\refs\\front.png", "\\\\nas\\hair\\x.npz"]


def test_relative_climbs_and_home_or_environment_lookups_are_listed_for_review() -> None:
    from moppet.hairbench.mirror import dynamic_path_constructs

    text = (
        'LIVE = ROOT / ".." / "moppet" / "out"\n'
        'IMG = "../moppet/out/a.png"\n'
        'HOME = Path.home() / "refs"\n'
        'TMP = os.path.expandvars("%USERPROFILE%\\\\refs")\n'
        'fine = ROOT / "out" / "base"\n'
    )

    found = dynamic_path_constructs(text)

    assert [line for line, _ in found] == [1, 2, 3, 4]

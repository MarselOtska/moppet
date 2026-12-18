"""Frozen-input mirror for hair benchmarks.

Benchmark inputs (reference images, masks, cameras, bare-head assets, saved run configurations and the
scripts that produced a baseline) live in folders that other tools keep writing to. A benchmark must not
depend on a file that can change underneath it, and a replay must never write next to the original.

``mirror_closure`` copies a set of seed files, plus everything their JSON refers to, under new roots given
by a ``PrefixMap``. Binary files are copied byte for byte. Text files (``.json``, ``.py``) have every path
below a mapped prefix rewritten to point into the mirror, so a mirrored script or config reads and writes
only inside the mirror. Every copy is recorded with the sha256 of its source and of the mirrored bytes;
``verify_mirror`` re-checks them.
"""

from __future__ import annotations

import hashlib
import ntpath
import os
import re
import shutil
from collections import deque
from pathlib import Path
from typing import Iterable, Sequence

TEXT_SUFFIXES = (".json", ".py")
FOLLOW_SUFFIXES = (".json",)
DEFAULT_MAX_DIR_BYTES = 64 * 1024 * 1024

_NAME_CONTINUES = r"(?![A-Za-z0-9_\-.])"
_PATH_TAIL = r"""[^"'\r\n<>|*?]*"""


def sha256_file(path: Path | str, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_bytes)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _win(p: Path | str) -> str:
    return str(p).replace("/", "\\")


def _spellings(win_path: str) -> tuple[str, str, str]:
    """Backslash, JSON-escaped and forward-slash spellings of one Windows-style path."""
    return win_path, win_path.replace("\\", "\\\\"), win_path.replace("\\", "/")


class PrefixMap:
    """Ordered source-root -> mirror-root mapping; the longest matching source root wins."""

    def __init__(self, pairs: Sequence[tuple[Path | str, Path | str]]) -> None:
        self.pairs: list[tuple[Path, Path]] = sorted(
            ((Path(s), Path(d)) for s, d in pairs), key=lambda sd: len(str(sd[0])), reverse=True
        )
        alts: list[str] = []
        self._by_spelling: dict[str, tuple[int, int]] = {}
        for i, (src, _dst) in enumerate(self.pairs):
            for k, sp in enumerate(_spellings(_win(src))):
                # The JSON-escaped spelling must be tried before the plain one it contains no match for,
                # and longer prefixes before shorter: alternation order is priority order.
                self._by_spelling[sp.lower()] = (i, k)
                alts.append(re.escape(sp))
        self._prefix_re = re.compile("(" + "|".join(alts) + ")" + _NAME_CONTINUES, re.IGNORECASE) if alts else None
        self._ref_re = (
            re.compile("(" + "|".join(alts) + ")" + _NAME_CONTINUES + "(" + _PATH_TAIL + ")", re.IGNORECASE)
            if alts
            else None
        )

    def as_json(self) -> list[list[str]]:
        return [[str(s), str(d)] for s, d in self.pairs]

    def map_path(self, path: Path | str) -> Path | None:
        p = os.path.normcase(os.path.abspath(str(path)))
        for src, dst in self.pairs:
            s = os.path.normcase(os.path.abspath(str(src)))
            if p == s:
                return dst
            if p.startswith(s + os.sep):
                return dst / os.path.abspath(str(path))[len(s) + 1 :]
        return None

    def rewrite_text(self, text: str) -> tuple[str, int]:
        """Point every path below a mapped source root at its mirror root, keeping each path's spelling."""
        if self._prefix_re is None:
            return text, 0

        def _sub(m: re.Match[str]) -> str:
            i, k = self._by_spelling[m.group(1).lower()]
            return _spellings(_win(self.pairs[i][1]))[k]

        return self._prefix_re.subn(_sub, text)

    def referenced_source_paths(self, text: str) -> list[Path]:
        """Every path below a mapped source root that ``text`` mentions, in order of first mention."""
        if self._ref_re is None:
            return []
        seen: dict[str, Path] = {}
        for m in self._ref_re.finditer(text):
            i, k = self._by_spelling[m.group(1).lower()]
            tail = m.group(2)
            if k == 1:
                tail = tail.replace("\\\\", "\\")
            tail = tail.replace("/", "\\").rstrip(" \t,;)]}")
            p = Path(_win(self.pairs[i][0]) + tail)
            seen.setdefault(os.path.normcase(str(p)), p)
        return list(seen.values())


def _dir_exceeds(path: Path, max_bytes: int) -> bool:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                continue
            if total > max_bytes:
                return True
    return False


def _files_under(path: Path) -> list[Path]:
    return sorted(Path(root) / name for root, _dirs, files in os.walk(path) for name in files)


def _mirrored_bytes(src: Path, prefix_map: PrefixMap, text_suffixes: Iterable[str]) -> tuple[bytes, bytes, int, str | None]:
    """Return (source bytes, bytes to store, number of rewrites, decoded source text or None)."""
    raw = src.read_bytes()
    if src.suffix.lower() in tuple(text_suffixes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw, raw, 0, None
        new_text, n = prefix_map.rewrite_text(text)
        return raw, (new_text.encode("utf-8") if n else raw), n, text
    return raw, raw, 0, None


def mirror_closure(
    seeds: Sequence[Path | str],
    prefix_map: PrefixMap,
    *,
    max_dir_bytes: int = DEFAULT_MAX_DIR_BYTES,
    text_suffixes: Iterable[str] = TEXT_SUFFIXES,
    follow_suffixes: Iterable[str] = FOLLOW_SUFFIXES,
) -> dict:
    """Mirror ``seeds`` and everything their JSON refers to; return the manifest of what was copied.

    Seed directories are copied whole. A directory that is only *referred to* is copied when it holds at
    most ``max_dir_bytes``; larger ones are listed under ``skipped_large_dirs`` so nothing is skipped
    silently. An existing mirror copy is kept when it already equals what would be written, and is never
    overwritten when it differs: a frozen input does not change under a benchmark.
    """
    follow = tuple(s.lower() for s in follow_suffixes)
    queue: deque[tuple[Path, bool, str]] = deque()
    for s in seeds:
        sp = Path(s)
        if prefix_map.map_path(sp) is None:
            raise ValueError(f"seed is outside every mapped prefix: {sp}")
        queue.append((sp, True, "seed"))

    done: set[str] = set()
    files: list[dict] = []
    skipped: list[dict] = []
    missing: list[str] = []

    while queue:
        src, explicit, via = queue.popleft()
        key = os.path.normcase(str(src))
        if key in done:
            continue
        done.add(key)
        if src.is_dir():
            if not explicit and _dir_exceeds(src, max_dir_bytes):
                skipped.append({"src": str(src), "referenced_by": via})
                continue
            for f in _files_under(src):
                queue.append((f, True, via))
            continue
        if not src.is_file():
            missing.append(str(src))
            continue

        dst = prefix_map.map_path(src)
        assert dst is not None
        raw, out_bytes, n_rewrites, text = _mirrored_bytes(src, prefix_map, text_suffixes)
        sha_dst = _sha256_bytes(out_bytes)
        if dst.exists():
            if sha256_file(dst) != sha_dst:
                raise RuntimeError(f"frozen copy differs from what its source now produces: {dst} <- {src}")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if n_rewrites:
                dst.write_bytes(out_bytes)
            else:
                shutil.copyfile(src, dst)
        files.append(
            {
                "src": str(src),
                "dst": str(dst),
                "bytes": len(out_bytes),
                "sha256_src": _sha256_bytes(raw),
                "sha256_dst": sha_dst,
                "rewrites": n_rewrites,
            }
        )
        if text is not None and src.suffix.lower() in follow:
            for ref in prefix_map.referenced_source_paths(text):
                if os.path.normcase(str(ref)) not in done:
                    queue.append((ref, False, str(src)))

    files.sort(key=lambda e: e["dst"].lower())
    return {
        "prefix_map": prefix_map.as_json(),
        "files": files,
        "skipped_large_dirs": skipped,
        "missing": sorted(set(missing)),
    }


def verify_mirror(manifest: dict, *, check_sources: bool = False) -> list[dict]:
    """Re-hash every mirrored file (and, optionally, its source); return the discrepancies found."""
    problems: list[dict] = []
    for e in manifest["files"]:
        dst = Path(e["dst"])
        if not dst.is_file():
            problems.append({"kind": "mirror_missing", "path": str(dst)})
        elif sha256_file(dst) != e["sha256_dst"]:
            problems.append({"kind": "mirror_changed", "path": str(dst)})
        if check_sources:
            src = Path(e["src"])
            if not src.is_file():
                problems.append({"kind": "source_missing", "path": str(src)})
            elif sha256_file(src) != e["sha256_src"]:
                problems.append({"kind": "source_drifted", "path": str(src)})
    return problems


_ABS_PATH_RE = re.compile(r"""(?<![A-Za-z0-9])([A-Za-z]:(?:\\\\|\\|/)[^"'\r\n<>|*?]*)""")
# A network path at the start of a string literal, written raw (\\server\share) or escaped (\\\\server\\share).
_UNC_RE = re.compile(r"""(?<=["'])((?:\\\\\\\\|\\\\)[A-Za-z0-9_.$-]+(?:\\\\|\\)[^"'\r\n<>|*?]*)""")
_DYNAMIC_PATH_RES = tuple(
    re.compile(p)
    for p in (
        r"""["']\.\.["']""",                      # a ".." path component
        r"""["'][^"'\r\n]*\.\.[\\/]""",            # a literal that climbs: "../x" or "a\..\x"
        r"""\bPath\.home\(""",
        r"""\bexpanduser\(""",
        r"""\bexpandvars\(""",
        r"""%[A-Za-z_][A-Za-z0-9_]*%""",
        r"""\bos\.environ\b""",
        r"""\bgetenv\(""",
    )
)


def unmapped_absolute_paths(text: str, allowed_roots: Sequence[Path | str]) -> list[str]:
    """Absolute Windows and network paths mentioned in ``text`` that do not resolve under any of ``allowed_roots``.

    A mirrored script or config that still names a path outside the mirror can read a file that is not
    frozen, or write somewhere it must not; this lists them so each one is a decision and not an accident.
    Paths are normalised first, so one that starts inside a root and climbs out with ``..`` is listed.
    """
    roots = [os.path.normcase(ntpath.normpath(_win(r))).rstrip("\\") for r in allowed_roots]
    found: dict[str, str] = {}
    for m in _ABS_PATH_RE.finditer(text):
        shown = m.group(1).replace("\\\\", "\\").rstrip(" \t,;)]}")
        norm = os.path.normcase(ntpath.normpath(shown.replace("/", "\\"))).rstrip("\\")
        if any(norm == r or norm.startswith(r + "\\") for r in roots):
            continue
        found.setdefault(norm, shown)
    for m in _UNC_RE.finditer(text):
        raw = m.group(1).rstrip(" \t,;)]}")
        shown = raw.replace("\\\\", "\\") if raw.startswith("\\\\\\\\") else raw
        found.setdefault(os.path.normcase(shown), shown)
    return list(found.values())


def dynamic_path_constructs(text: str) -> list[tuple[int, str]]:
    """Lines (1-based number, text) that build a path a prefix check cannot follow.

    Relative climbs (``".."``), the home folder and environment lookups can all lead outside the mirror
    without naming an absolute path. They are listed for a person to read, not judged here.
    """
    out: list[tuple[int, str]] = []
    for i, line in enumerate(text.splitlines(), start=1):
        if any(r.search(line) for r in _DYNAMIC_PATH_RES):
            out.append((i, line.strip()))
    return out

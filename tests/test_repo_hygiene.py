"""Repository hygiene that broke, or nearly broke, on other platforms: deprecated pandas options, file names that differ
only by case, and relative Markdown links whose case does not match the file on disk (fine on Windows and macOS, broken
on Linux and on GitHub)."""

from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".git", "runs", "node_modules", ".venv", "venv", "build", "dist", "htmlcov"}


def _walk(suffixes=None):
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        for f in files:
            if suffixes is None or f.endswith(suffixes):
                yield Path(base) / f


def test_no_pandas_float_precision_argument():
    """pandas 3.1 deprecates read_csv(float_precision=...); this repository has no use for it."""
    offenders = []
    for path in list(ROOT.glob("bioage/**/*.py")) + list(ROOT.glob("scripts/**/*.py")) + list(ROOT.glob("tests/**/*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and any(k.arg == "float_precision" for k in node.keywords):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, offenders


def test_no_two_files_differ_only_by_case():
    """Windows and macOS merge such files silently; Linux keeps both."""
    seen = {}
    clashes = []
    for p in _walk():
        rel = p.relative_to(ROOT).as_posix()
        if rel.lower() in seen and seen[rel.lower()] != rel:
            clashes.append((seen[rel.lower()], rel))
        seen[rel.lower()] = rel
    assert not clashes, clashes


_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_FENCE = re.compile(r"```.*?```", re.S)


def _exact_case_exists(path: Path) -> bool:
    """True only if every component of `path` below ROOT is spelled exactly as it is on disk (os.path.exists is not enough on
    a case-insensitive file system)."""
    try:
        rel = path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return True  # points outside the repository: not ours to check
    cur = ROOT
    for part in rel.parts:
        if part not in os.listdir(cur):
            return False
        cur = cur / part
    return True


def _markdown_files():
    return sorted(p for p in _walk((".md",)) if p.name != "node_modules")


@pytest.mark.parametrize("md", _markdown_files(), ids=lambda p: p.relative_to(ROOT).as_posix())
def test_relative_markdown_links_resolve_with_exact_case(md):
    text = _FENCE.sub("", md.read_text(encoding="utf-8"))
    broken = []
    for target in _LINK.findall(text):
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
            continue  # a URL or an in-page anchor
        file_part = target.split("#", 1)[0].split("?", 1)[0]
        if not file_part:
            continue
        if not _exact_case_exists((md.parent / file_part)):
            broken.append(target)
    assert not broken, f"{md.relative_to(ROOT)}: {broken}"

"""Repository hygiene tests enforcing strict English-only policy across tracked files."""

from __future__ import annotations

import pathlib
import re

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")
_SKIP_DIRS = {".git", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__", "data", "outputs"}
_TEXT_EXTS = {".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".svg", ".json", ".jsonl", ".html", ".css", ".js", ".tex"}


def test_repository_is_strictly_english_only() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    offenders: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file() or any(part in _SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in _TEXT_EXTS:
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        if _CJK_RE.search(content):
            offenders.append(str(path.relative_to(root)))
    assert offenders == [], f"Non-English CJK characters found in repository files: {offenders}"

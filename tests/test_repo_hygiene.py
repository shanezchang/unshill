"""Repository hygiene tests enforcing English-only policy and LaTeX manuscript integrity."""

from __future__ import annotations

import pathlib
import re

import pytest

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")
_SKIP_DIRS = {".git", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__", "data", "outputs"}
_TEXT_EXTS = {
    ".py",
    ".md",
    ".yaml",
    ".yml",
    ".toml",
    ".txt",
    ".svg",
    ".json",
    ".jsonl",
    ".html",
    ".css",
    ".js",
    ".tex",
    ".bib",
}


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


def test_latex_manuscript_integrity() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    paper_dir = root / "paper"
    if not (paper_dir / "main.tex").exists():
        pytest.skip("Manuscript LaTeX source omitted from anonymous code artifact")
    assert (paper_dir / "main.tex").exists()

    bib_text = (paper_dir / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib_text))
    assert len(bib_keys) >= 10

    tex_files = sorted(paper_dir.rglob("*.tex"))
    all_labels: set[str] = set()
    all_refs: set[str] = set()
    all_cites: set[str] = set()

    for tf in tex_files:
        text = tf.read_text(encoding="utf-8")
        # Strip LaTeX comments before checking environments and references.
        cleaned = re.sub(r"(?<!\\)%.*", "", text)

        tex_root = paper_dir / "usenix_sec27" if "usenix_sec27" in tf.parts else paper_dir
        for inc in re.findall(r"\\input\{([^}]+)\}", cleaned):
            rel = inc if inc.endswith(".tex") else f"{inc}.tex"
            target = (tex_root / rel).resolve()
            assert target.exists(), f"Missing LaTeX \\input target: {inc} (from {tf.relative_to(root)})"

        all_labels.update(re.findall(r"\\label\{([^}]+)\}", cleaned))
        all_refs.update(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", cleaned))
        for raw_cite in re.findall(r"\\cite[pt]?\{([^}]+)\}", cleaned):
            for key in raw_cite.split(","):
                k = key.strip()
                if k:
                    all_cites.add(k)

        begins = re.findall(r"\\begin\{([^}]+)\}", cleaned)
        ends = re.findall(r"\\end\{([^}]+)\}", cleaned)
        assert sorted(begins) == sorted(ends), (
            f"Unbalanced LaTeX environments in {tf.relative_to(root)}: begins={begins} ends={ends}"
        )

    missing_cites = sorted(all_cites - bib_keys)
    assert missing_cites == [], f"Undefined BibTeX citations: {missing_cites}"
    missing_refs = sorted(all_refs - all_labels)
    assert missing_refs == [], f"Undefined LaTeX \\ref labels: {missing_refs}"


def test_paper_prose_anti_ai_hygiene() -> None:
    """Enforce concise academic register and ban common AI-slop prose tells."""
    root = pathlib.Path(__file__).resolve().parents[1]
    paper_dir = root / "paper"
    if not (paper_dir / "sections").exists():
        pytest.skip("Manuscript LaTeX source omitted from anonymous code artifact")
    prose_groups: list[tuple[str, list[pathlib.Path]]] = [
        (
            "preprint",
            sorted((paper_dir / "sections").glob("*.tex")) + sorted((paper_dir / "tables").glob("*.tex")),
        )
    ]
    usenix_sec = paper_dir / "usenix_sec27" / "sections"
    if usenix_sec.exists():
        prose_groups.append(
            (
                "usenix_sec27",
                sorted(usenix_sec.glob("*.tex")) + sorted((paper_dir / "usenix_sec27" / "tables").glob("*.tex")),
            )
        )
    banned_re = re.compile(
        r"\b(delve|delves|delving|holistic|synergy|synergistic|tapestry|pivotal|"
        r"revolutionary|groundbreaking|seamlessly|crucially|notably|paradigm|"
        r"paradigms|concurrently)\b",
        re.IGNORECASE,
    )
    hits: list[str] = []

    for label, prose_files in prose_groups:
        em_dash_total = 0
        for tf in prose_files:
            text = re.sub(r"(?<!\\)%.*", "", tf.read_text(encoding="utf-8"))
            if tf.parent.name == "sections":
                em_dash_total += len(re.findall(r"(?<!-)---(?!-)", text)) + text.count("\u2014")
            for m in banned_re.finditer(text):
                hits.append(f"{tf.relative_to(paper_dir)}:{m.group(0)}")
            assert "Consider an engineering lead" not in text, (
                f"Cliché vignette opener found in {tf.name}"
            )
        assert em_dash_total <= 6, f"Excessive em-dashes in {label} prose: {em_dash_total} > 6"

    assert hits == [], f"Banned AI-slop buzzwords in manuscript: {hits}"


def test_no_unofficial_reddit_scrapers_in_src() -> None:
    """Enforce RFR-ready data governance: zero unofficial third-party Reddit scraper adapters in src/."""
    root = pathlib.Path(__file__).resolve().parents[1]
    forbidden_re = re.compile(r"ensembledata|pullpush|arctic_shift", re.IGNORECASE)
    offenders: list[str] = []
    for path in (root / "src").rglob("*.py"):
        content = path.read_text(encoding="utf-8", errors="replace")
        if forbidden_re.search(content):
            offenders.append(str(path.relative_to(root)))
    assert offenders == [], f"Unofficial scraper references found in src/: {offenders}"


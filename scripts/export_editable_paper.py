"""Export the modular LaTeX manuscript (v3.0) into clean, human-editable working formats
without compiling a PDF:
  1. outputs/paper_v1/editable/Unshill_v3.0_Editable_Draft.md   (single-file Markdown for BaoCode / Obsidian)
  2. outputs/paper_v1/editable/Unshill_v3.0_Editable_Draft.docx (clean Word document for Track Changes / Comments)
  3. outputs/paper_v1/editable/Unshill_v3.0_Overleaf_Source.zip (direct Overleaf upload package, ACL author-year style)
"""

from __future__ import annotations

import pathlib
import re
import zipfile

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor


def _parse_bib(bib_path: pathlib.Path) -> dict[str, dict[str, str]]:
    text = bib_path.read_text(encoding="utf-8")
    entries: dict[str, dict[str, str]] = {}
    for m in re.finditer(r"@(\w+)\{([^,\s]+)\s*,(.*?)\n\}", text, re.DOTALL):
        key = m.group(2).strip()
        body = m.group(3)
        fields: dict[str, str] = {}
        for fm in re.finditer(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", body, re.DOTALL):
            val = re.sub(r"\s+", " ", fm.group(2)).strip()
            val = val.replace("{", "").replace("}", "").replace('\\"', "")
            fields[fm.group(1).lower()] = val
        authors = fields.get("author", "Unknown").split(" and ")
        first_last = authors[0].split(",")[0].strip() if "," in authors[0] else authors[0].split()[-1]
        if len(authors) == 1:
            short_a = first_last
        elif len(authors) == 2 and authors[1].strip().lower() != "others":
            second_last = authors[1].split(",")[0].strip() if "," in authors[1] else authors[1].split()[-1]
            short_a = f"{first_last} & {second_last}"
        else:
            short_a = f"{first_last} et al."
        yr = fields.get("year", "n.d.")
        fields["short_cite"] = f"{short_a}, {yr}"
        fields["text_cite"] = f"{short_a} ({yr})"
        entries[key] = fields
    return entries


_REF_NAMES = {
    "fig:hero-contrast": "Figure 1",
    "fig:wild-empirical": "Figure 2",
    "fig:pipeline": "Figure 3",
    "fig:audit-errors": "Figure 4",
    "fig:pareto-srr": "Figure 5",
    "tab:positioning": "Table 1",
    "tab:wild-baselines": "Table 2",
    "tab:provenance-ablations": "Table 3",
    "tab:contamination-suppression": "Table 4",
    "sec:intro": "Section 1",
    "sec:related": "Section 2",
    "sec:problem": "Section 3",
    "sec:audit": "Section 4",
    "sec:framework": "Section 5",
    "sec:experiments": "Section 6",
    "sec:conclusion": "Section 7",
    "app:criteria": "Appendix A",
    "app:diagnostic": "Appendix B",
    "app:generalization": "Appendix C",
    "prop:camouflage": "Proposition 1",
    "eq:lift": "Eq. (1)",
    "eq:bipartite": "Eq. (2)",
    "eq:js": "Eq. (3)",
    "eq:logodds": "Eq. (4)",
}


def _clean_tex(text: str, bib: dict[str, dict[str, str]], *, is_appendix: bool = False) -> str:
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\input\{(?:figures|tables)/[^}]+\}", "", text)
    text = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", "", text, flags=re.DOTALL)
    text = re.sub(r"\\label\{[^}]+\}", "", text)

    repls = {
        "\\unshill{}": "Unshill",
        "\\unshill": "Unshill",
        "\\bench{}": "UnshillBench",
        "\\bench": "UnshillBench",
        "\\signalbench{}": "SignalBench",
        "\\signalbench": "SignalBench",
        "\\contbench{}": "ContaminationBench",
        "\\contbench": "ContaminationBench",
        "\\lift": "EntityLift",
        "\\hhi": "HHI",
        "\\trust": "Trust",
        "\\shingle": "Dup",
        "\\jsdiv": "D_JS",
        "\\promoSubs": "S_promo",
        "\\graph": "G",
        "\\tree": "T",
        "\\users": "U",
        "\\subs": "S",
        "\\entities": "E",
        "\\,": " ",
        "\\ ": " ",
        "~": " ",
        "---": " — ",
        "--": "–",
        "\\%": "%",
        "\\&": "&",
        "\\_": "_",
        "\\$": "$",
        "``": '"',
        "''": '"',
    }
    for k, v in repls.items():
        text = text.replace(k, v)

    def _sub_citep(m: re.Match[str]) -> str:
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        return "(" + "; ".join(bib.get(k, {}).get("short_cite", k) for k in keys) + ")"

    def _sub_citet(m: re.Match[str]) -> str:
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        return ", ".join(bib.get(k, {}).get("text_cite", k) for k in keys)

    text = re.sub(r"\\citep\{([^}]+)\}", _sub_citep, text)
    text = re.sub(r"\\citet\{([^}]+)\}", _sub_citet, text)
    text = re.sub(
        r"(?:Figure|Table|Section|Appendix|Proposition|Eq\.)\s+\\(?:eq)?ref\{([^}]+)\}",
        lambda m: _REF_NAMES.get(m.group(1), m.group(1)),
        text,
    )
    text = re.sub(r"\\(?:eq)?ref\{([^}]+)\}", lambda m: _REF_NAMES.get(m.group(1), m.group(1)), text)

    text = re.sub(r"\\begin\{abstract\}\s*", "## Abstract\n\n", text)
    text = re.sub(r"\s*\\end\{abstract\}", "", text)
    if is_appendix:
        text = re.sub(r"\\section\*?\{([^}]+)\}", r"\n### Appendix: \1\n", text)
    else:
        text = re.sub(r"\\section\*?\{([^}]+)\}", r"\n## \1\n", text)
    text = re.sub(r"\\subsection\*?\{([^}]+)\}", r"\n### \1\n", text)
    text = re.sub(r"\\paragraph\{([^}]+)\}", r"\n**\1** ", text)
    text = re.sub(r"\\begin\{enumerate\}|\\end\{enumerate\}|\\begin\{itemize\}|\\end\{itemize\}", "", text)
    text = re.sub(r"\\item\s+", "\n- ", text)
    text = re.sub(r"\\begin\{proposition\}\[([^\]]+)\]", r"\n> **Proposition 1 (\1).** ", text)
    text = re.sub(r"\\end\{proposition\}", "", text)
    text = re.sub(r"\\begin\{proof\}\[([^\]]+)\]", r"\n> *\1.* ", text)
    text = re.sub(r"\\end\{proof\}", "", text)
    text = re.sub(
        r"\\begin\{equation\}\s*\\begin\{aligned\}(.*?)\\end\{aligned\}\s*\\end\{equation\}",
        lambda m: "\n$$\n" + m.group(1).strip() + "\n$$\n",
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"\\begin\{equation\}(.*?)\\end\{equation\}",
        lambda m: "\n$$\n" + m.group(1).strip() + "\n$$\n",
        text,
        flags=re.DOTALL,
    )

    for _ in range(3):
        text = re.sub(r"\\textbf\{([^{}]+)\}", r"**\1**", text)
        text = re.sub(r"\\emph\{([^{}]+)\}", r"*\1*", text)
        text = re.sub(r"\\texttt\{([^{}]+)\}", r"`\1`", text)
        text = re.sub(r"\\operatorname\{([^{}]+)\}", r"\1", text)
        text = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", text)
        text = re.sub(r"\\mathbf\{([^{}]+)\}", r"\1", text)
        text = re.sub(r"\\mathcal\{([^{}]+)\}", r"\1", text)
        text = re.sub(r"\\mathbb\{([^{}]+)\}", r"\1", text)

    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_latex_tables(tables_tex: pathlib.Path) -> list[tuple[str, list[list[str]]]]:
    raw = tables_tex.read_text(encoding="utf-8")
    parsed: list[tuple[str, list[list[str]]]] = []
    for m in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", raw, re.DOTALL):
        blk = m.group(1)
        cap_m = re.search(r"\\caption\{(.*)\}\s*\\label", blk, re.DOTALL)
        cap = re.sub(r"\s+", " ", cap_m.group(1).strip()) if cap_m else ""
        tab_m = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", blk, re.DOTALL)
        if not tab_m:
            continue
        rows: list[list[str]] = []
        for line in tab_m.group(1).splitlines():
            ln = line.strip()
            if not ln or ln.startswith(("\\toprule", "\\midrule", "\\bottomrule", "\\cmidrule", "%")):
                continue
            if "\\multicolumn" in ln:
                continue
            ln = re.sub(r"\\\\\s*$", "", ln)
            cells = [c.strip() for c in ln.split("&")]
            clean_cells = []
            for c in cells:
                c = c.replace("\\cmark", "Yes").replace("\\xmark", "--")
                c = c.replace("$\\downarrow$", " (↓)").replace("$\\uparrow$", " (↑)")
                c = c.replace("$<$", "<").replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
                c = re.sub(r"\\textbf\{([^}]+)\}", r"\1", c)
                c = re.sub(r"\\citep\{[^}]+\}", "", c)
                c = re.sub(r"\\unshill\{\}", "Unshill", c)
                clean_cells.append(c.strip())
            if len(clean_cells) >= 2:
                rows.append(clean_cells)
        parsed.append((cap, rows))
    return parsed


def _md_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    hdr = "| " + " | ".join(rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in rows[0]) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join([hdr, sep, *body])


def _add_word_table(document: docx.Document, caption: str, rows: list[list[str]]) -> None:
    if not rows:
        return
    p_cap = document.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(8)
    p_cap.paragraph_format.space_after = Pt(3)
    rc = p_cap.add_run(caption)
    rc.bold = True
    rc.font.size = Pt(9)
    rc.font.color.rgb = RGBColor(0x22, 0x26, 0x2E)

    tbl = document.add_table(rows=len(rows), cols=len(rows[0]))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Light List"
    for r_i, row in enumerate(rows):
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            cell.text = ""
            run = cell.paragraphs[0].add_run(val)
            run.font.size = Pt(8)
            run.font.name = "Calibri"
            if r_i == 0:
                run.bold = True
    document.add_paragraph().paragraph_format.space_after = Pt(2)


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[1]
    paper_dir = root / "paper"
    out_dir = root / "outputs/paper_v1/editable"
    out_dir.mkdir(parents=True, exist_ok=True)

    bib = _parse_bib(paper_dir / "references.bib")
    pos_tables = _parse_latex_tables(paper_dir / "tables/positioning.tex")
    res_tables = _parse_latex_tables(paper_dir / "tables/results.tex")

    section_files = [
        ("00_abstract.tex", None, False),
        ("01_introduction.tex", "fig1", False),
        ("02_related_work.tex", "tab1", False),
        ("03_problem_formulation.tex", None, False),
        ("04_empirical_audit.tex", "fig2", False),
        ("05_framework.tex", "fig3", False),
        ("06_experiments.tex", "exp_block", False),
        ("07_conclusion.tex", None, False),
        ("07_limitations_ethics.tex", None, False),
        ("08_appendix.tex", None, True),
    ]

    md_parts: list[str] = [
        "# Unshill: Auditing and Defending LLM Market Intelligence Against Undisclosed Astroturfing on Reddit",
        "",
        "> **Editable Working Draft (v3.0 — ACL Author-Year & Layered SVG Edition)**",
        "> - Leave inline notes anywhere as `[SHANE: ...]` and ask me to apply revisions back into `paper/`.",
        "> - All 5 figures have layered editable `.svg` source files in `paper/figures/` (openable in Figma, Inkscape, Draw.io, or browser).",
        "",
    ]

    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)

    title_p = doc.add_heading(
        "Unshill: Auditing and Defending LLM Market Intelligence Against Undisclosed Astroturfing on Reddit",
        level=0,
    )
    title_p.runs[0].font.color.rgb = RGBColor(0x14, 0x16, 0x1A)
    sub_p = doc.add_paragraph(
        "Shuai Zhang · Independent Research / Open-Source Release · v3.0 Editable Draft (ACL Author-Year Style · 5 Vector SVG Figures)"
    )
    sub_p.runs[0].font.size = Pt(9.5)
    sub_p.runs[0].font.color.rgb = RGBColor(0x55, 0x5B, 0x66)

    def _add_rich_runs(p: docx.text.paragraph.Paragraph, text: str) -> None:
        tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text)
        for tok in tokens:
            if not tok:
                continue
            if tok.startswith("**") and tok.endswith("**"):
                r = p.add_run(tok[2:-2])
                r.bold = True
            elif tok.startswith("*") and tok.endswith("*"):
                r = p.add_run(tok[1:-1])
                r.italic = True
            elif tok.startswith("`") and tok.endswith("`"):
                r = p.add_run(tok[1:-1])
                r.font.name = "Consolas"
                r.font.size = Pt(9)
            else:
                r = p.add_run(tok)
            if r.font.size is None:
                r.font.size = Pt(10.5)

    def _emit_md_and_docx_text(clean_md: str) -> None:
        md_parts.append(clean_md)
        md_parts.append("")
        for block in clean_md.split("\n\n"):
            b = block.strip()
            if not b:
                continue
            if b.startswith("## "):
                doc.add_heading(b[3:].strip(), level=1)
            elif b.startswith("### "):
                doc.add_heading(b[4:].strip(), level=2)
            elif b.startswith("$$"):
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.35)
                r = p.add_run(b.replace("$$", "").strip())
                r.font.name = "Cambria Math"
                r.font.size = Pt(9.5)
            elif b.startswith("- "):
                for ln in b.splitlines():
                    ln = ln.strip()
                    if ln.startswith("- "):
                        p = doc.add_paragraph(style="List Bullet")
                        _add_rich_runs(p, ln[2:].strip())
            else:
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(5)
                _add_rich_runs(p, b.lstrip("> ").strip())

    def _embed_image(fig_label: str, img_path: pathlib.Path, rel_md_path: str, svg_hint: str) -> None:
        if not img_path.exists():
            return
        md_parts.append(f"![{fig_label}]({rel_md_path})")
        md_parts.append(f"*{fig_label}* (Editable SVG source: `{svg_hint}`)")
        md_parts.append("")
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(6)
        p.add_run().add_picture(str(img_path), width=Inches(6.6))
        pc = doc.add_paragraph()
        rc = pc.add_run(f"{fig_label}  [Editable vector source: {svg_hint}]")
        rc.italic = True
        rc.font.size = Pt(8.8)
        rc.font.color.rgb = RGBColor(0x4A, 0x50, 0x5C)

    for fname, hook, is_app in section_files:
        raw_tex = (paper_dir / "sections" / fname).read_text(encoding="utf-8")
        if is_app:
            md_parts.append("## Appendix\n")
            doc.add_heading("Appendix", level=1)
        cleaned = _clean_tex(raw_tex, bib, is_appendix=is_app)
        _emit_md_and_docx_text(cleaned)

        if hook == "fig1":
            _embed_image(
                "Figure 1: Overview of link-less astroturfing, the filtering backfire effect, and Unshill upstream defense",
                paper_dir / "figures/fig1_teaser_backfire.png",
                "../../../paper/figures/fig1_teaser_backfire.png",
                "paper/figures/fig1_teaser_backfire.svg",
            )
        elif hook == "tab1" and pos_tables:
            cap, rows = pos_tables[0]
            md_parts.append(f"**Table 1.** {_clean_tex(cap, bib)}\n\n{_md_table(rows)}\n")
            _add_word_table(doc, f"Table 1. {_clean_tex(cap, bib)}", rows)
        elif hook == "fig2":
            _embed_image(
                "Figure 2: In-the-wild empirical audit (subreddit surface disparity, dual-axis 2024-2026 crossover, EntityLift CDF)",
                paper_dir / "figures/fig3_wild_empirical.png",
                "../../../paper/figures/fig3_wild_empirical.png",
                "paper/figures/fig3_wild_empirical.svg",
            )
        elif hook == "fig3":
            _embed_image(
                "Figure 3: Unshill four-stage upstream provenance architecture and reply-tree purification",
                paper_dir / "figures/fig3_architecture.png",
                "../../../paper/figures/fig3_architecture.png",
                "paper/figures/fig3_architecture.svg",
            )
        elif hook == "exp_block":
            _embed_image(
                "Figure 4: 4-family Criteria-Grounded kappa matrix, atomic 3-class taxonomy split, and Track A-Strict error anatomy (20 FN / 12 FP)",
                paper_dir / "figures/fig4_criteria_audit_errors.png",
                "../../../paper/figures/fig4_criteria_audit_errors.png",
                "paper/figures/fig4_criteria_audit_errors.svg",
            )
            for t_idx, (cap, rows) in enumerate(res_tables, start=2):
                c_clean = _clean_tex(cap, bib)
                md_parts.append(f"**Table {t_idx}.** {c_clean}\n\n{_md_table(rows)}\n")
                _add_word_table(doc, f"Table {t_idx}. {c_clean}", rows)
            _embed_image(
                "Figure 5: 6-paradigm stealth Pareto frontier (+/-95% CI), real 47-account adaptive camouflage stress, and 50 real-thread live RAG backfire",
                paper_dir / "figures/fig4_pareto_srr.png",
                "../../../paper/figures/fig4_pareto_srr.png",
                "paper/figures/fig4_pareto_srr.svg",
            )

    md_parts.append("## References (34 Verified Entries)\n")
    doc.add_heading("References (34 Verified Entries)", level=1)
    for idx, (_k, f) in enumerate(sorted(bib.items(), key=lambda kv: kv[1].get("author", "")), start=1):
        venue = f.get("booktitle") or f.get("journal") or ""
        ref_line = f"[{idx}] {f.get('author', '')} ({f.get('year', '')}). {f.get('title', '')}. {venue}."
        md_parts.append(f"- {ref_line}")
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(ref_line)
        r.font.size = Pt(8.5)

    md_path = out_dir / "Unshill_v3.0_Editable_Draft.md"
    docx_path = out_dir / "Unshill_v3.0_Editable_Draft.docx"
    zip_path = out_dir / "Unshill_v3.0_Overleaf_Source.zip"

    md_path.write_text("\n".join(md_parts), encoding="utf-8")
    doc.save(str(docx_path))

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(paper_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".tex", ".bib", ".pdf", ".png", ".svg"}:
                zf.write(p, p.relative_to(paper_dir))

    print(f"[v3.0-editable] Markdown : {md_path} ({md_path.stat().st_size:,} bytes)")
    print(f"[v3.0-editable] Word DOCX: {docx_path} ({docx_path.stat().st_size:,} bytes)")
    print(f"[v3.0-editable] Overleaf : {zip_path} ({zip_path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage 3: Clean and normalize extracted PDF text while preserving structure and terminology."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import CLEANED_DIR, EXTRACTED_DIR

# Font/glyph replacements observed during PDF inspection
CHAR_REPLACEMENTS = {
    "ĂŶĚ": "and",
    "\uf0a7": "- ",
    "\uf0e0": " -> ",
    "\uf0df": " <- ",
    "\uf04a": "",
    "◦": "  - ",
    "\xa0": " ",
    "\u2008": " ",
    "\u200b": "",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "--",
}

RE_SOFT_HYPHEN_BREAK = re.compile(r"\xad\s*\n\s*")
RE_HYPHEN_LINEBREAK = re.compile(r"([a-zA-Z]{2,})-\s*\n\s*([a-z]{2,})")
RE_MULTI_SPACES = re.compile(r"[ \t]{2,}")
RE_MULTI_NEWLINES = re.compile(r"\n{3,}")

# Header/footer patterns specific to our verified document set
RE_MIT_FOOTER = re.compile(r"^\s*6\.0001\s+LECTURE\s+[123]\s*$", re.IGNORECASE)
RE_OSHA_HEADER = re.compile(r"^\s*(?:L\s+A\s+B\s+O\s+R\s+A\s+T\s+O\s+R\s+Y\s+S\s+A\s+F\s+E\s+T\s+Y|LABORATORY\s+SAFETY)\s*$", re.IGNORECASE)
RE_SPACED_PAGENUM = re.compile(r"^\s*\d(?:\s+\d){0,2}\s*$")
RE_CDC_HEADER = re.compile(r"^\s*cdc\.gov/HEADSUP\s*$", re.IGNORECASE)


def _strip_headers_and_footers(lines: list[str], doc_type: str, page_number: int) -> list[str]:
    """Remove repeated running headers/footers and standalone page numbers."""
    # Trim leading/trailing blank lines first so edge page-number checks are exact
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    cleaned: list[str] = []
    skip_next_pagenum = False

    for i, line in enumerate(lines):
        stripped = line.strip()

        if skip_next_pagenum and RE_SPACED_PAGENUM.match(stripped):
            skip_next_pagenum = False
            continue
        skip_next_pagenum = False

        if doc_type == "academic_lecture":
            if RE_MIT_FOOTER.match(stripped):
                skip_next_pagenum = True
                continue
            if RE_SPACED_PAGENUM.match(stripped) and (i <= 2 or i >= len(lines) - 3):
                continue

        elif doc_type == "lab_safety":
            if page_number > 1 and RE_OSHA_HEADER.match(stripped):
                skip_next_pagenum = True
                continue

        elif doc_type == "sports_safety":
            if RE_CDC_HEADER.match(stripped) and i <= 2:
                continue

        cleaned.append(line)

    return cleaned


def _unwrap_prose_paragraphs(text: str) -> str:
    """Join wrapped prose lines into clean paragraphs while keeping headings and bullets."""
    lines = text.splitlines()
    out: list[str] = []
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            out.append(" ".join(para_buf))
            para_buf.clear()

    for line in lines:
        s = line.strip()
        if not s:
            flush_para()
            out.append("")
            continue

        is_bullet = s.startswith(("•", "- ", "* "))
        is_numbered = bool(re.match(r"^\d+[\.\)]\s+", s))
        is_short_heading = (
            len(s) <= 85
            and not s.endswith((".", ",", ";"))
            and (
                s.endswith(("?", ":"))
                or s.istitle()
                or s.isupper()
                or "Act of" in s
                or "(29 CFR" in s
            )
        )

        if is_bullet:
            flush_para()
            if s.startswith("•"):
                s = "- " + s[1:].lstrip()
            para_buf.append(s)
        elif is_numbered or is_short_heading:
            flush_para()
            if out and out[-1] != "":
                out.append("")
            out.append(s)
            if is_short_heading:
                out.append("")
        else:
            para_buf.append(s)

    flush_para()
    return "\n".join(out)


def clean_page_text(
    raw_text: str,
    doc_type: str,
    page_number: int = 1,
    tables_markdown: list[str] | None = None,
) -> str:
    """Clean one extracted page while preserving headings, bullets, code, and tables."""
    text = raw_text
    for old, new in CHAR_REPLACEMENTS.items():
        text = text.replace(old, new)

    # Rejoin soft-hyphenated words split across PDF lines (e.g. 'en\xad\nforcement')
    text = RE_SOFT_HYPHEN_BREAK.sub("", text)
    text = text.replace("\xad", "")
    text = RE_HYPHEN_LINEBREAK.sub(r"\1\2", text)

    lines = [ln.rstrip() for ln in text.splitlines()]
    lines = _strip_headers_and_footers(lines, doc_type, page_number)
    text = "\n".join(lines)

    if doc_type == "academic_lecture":
        # Preserve line structure & indentation for Python code snippets on slides
        cleaned_lines = []
        for ln in text.splitlines():
            stripped_left = ln.lstrip()
            if stripped_left.startswith("- "):
                ln = "- " + RE_MULTI_SPACES.sub(" ", stripped_left[2:])
            elif stripped_left.startswith("o "):
                ln = "  - " + RE_MULTI_SPACES.sub(" ", stripped_left[2:])
            cleaned_lines.append(ln)
        text = "\n".join(cleaned_lines)
    else:
        text = _unwrap_prose_paragraphs(text)
        text = RE_MULTI_SPACES.sub(" ", text)

    text = RE_MULTI_NEWLINES.sub("\n\n", text).strip()

    # Append extracted Markdown tables if their content adds structure
    if tables_markdown:
        for tbl in tables_markdown:
            if tbl.strip() and tbl.strip() not in text:
                text = f"{text}\n\n[Table]\n{tbl.strip()}".strip()

    return text


def clean_all_documents(
    extracted_dir: Path = EXTRACTED_DIR,
    cleaned_dir: Path = CLEANED_DIR,
) -> list[dict[str, Any]]:
    """Clean every extracted JSON document and write cleaned outputs."""
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    extracted_files = sorted(extracted_dir.glob("*_extracted.json"))
    if not extracted_files:
        raise FileNotFoundError(f"No extracted JSON files in {extracted_dir}")

    cleaned_docs: list[dict[str, Any]] = []
    for ef in extracted_files:
        doc = json.loads(ef.read_text(encoding="utf-8"))
        doc_type = doc["document_type"]
        cleaned_pages = []
        for pg in doc["pages"]:
            c_text = clean_page_text(
                pg["text"],
                doc_type=doc_type,
                page_number=pg["page_number"],
                tables_markdown=pg.get("tables_markdown", []),
            )
            cleaned_pages.append(
                {
                    "page_number": pg["page_number"],
                    "char_count": len(c_text),
                    "word_count": len(c_text.split()),
                    "text": c_text,
                }
            )

        out_doc = {
            "file_name": doc["file_name"],
            "document_name": doc["document_name"],
            "document_type": doc_type,
            "default_topic": doc["default_topic"],
            "page_count": doc["page_count"],
            "total_words": sum(p["word_count"] for p in cleaned_pages),
            "pages": cleaned_pages,
        }
        stem = ef.name.replace("_extracted.json", "")
        out_path = cleaned_dir / f"{stem}_cleaned.json"
        out_path.write_text(
            json.dumps(out_doc, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        cleaned_docs.append(out_doc)

    return cleaned_docs


if __name__ == "__main__":
    docs = clean_all_documents()
    for d in docs:
        print(
            f"[Cleaned] {d['file_name']} | pages={d['page_count']} | "
            f"clean_words={d['total_words']}"
        )

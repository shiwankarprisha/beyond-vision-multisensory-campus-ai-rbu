"""Stage 4: Semantic, heading- and paragraph-aware chunking with full metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import (
    CHUNKS_DIR,
    CHUNK_MAX_WORDS,
    CHUNK_MIN_WORDS,
    CHUNK_OVERLAP_WORDS,
    CHUNK_TARGET_WORDS,
    CLEANED_DIR,
)

# Known OSHA major headings (from Contents p.5) for reliable section tracking
OSHA_MAJOR_SECTIONS = {
    "Introduction",
    "OSHA Standards",
    "Hierarchy of Controls",
    "Chemical Hazards",
    "Laboratory Standard",
    "Hazard Communication Standard",
    "Specific Chemical Hazards",
    "Air Contaminants Standard",
    "Formaldehyde Standard",
    "Latex",
    "Chemical Fume Hoods",
    "Biological Hazards",
    "Bloodborne Pathogens",
    "Research Animals",
    "Biological Safety Cabinets (BSCs)",
    "Physical Hazards and Others",
    "Ergonomic Hazards",
    "Ionizing Radiation",
    "Non-ionizing Radiation",
    "Noise",
    "Safety Hazards",
    "Autoclaves and Sterilizers",
    "Centrifuges",
    "Compressed Gases",
    "Cryogens and Dry Ice",
    "Electrical",
    "Fire",
    "Lockout/Tagout",
    "Trips, Slips and Falls",
    "References",
    "Appendices",
    "Additional OSHA Information",
    "Complaints, Emergencies and Further Assistance",
    "OSHA Regional Offices",
}

RE_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def _is_mit_boilerplate(text: str) -> bool:
    lower = text.lower()
    return "mit opencourseware" in lower and "terms of use" in lower


def _is_heading(para: str, doc_type: str) -> bool:
    p = para.strip()
    if not p or "\n" in p or len(p) > 95:
        return False
    if p.startswith(("-", "*", "•", "[Table]")):
        return False
    if p in OSHA_MAJOR_SECTIONS:
        return True
    if doc_type == "sports_safety":
        return p.endswith("?") or (len(p.split()) <= 10 and p.endswith(":"))
    if doc_type == "lab_safety":
        if p.endswith((".", ",", ";")):
            return False
        words = p.split()
        return len(words) <= 10 and (p.istitle() or "(29 CFR" in p or p.endswith(":"))
    return False


def _format_page_range(pages: list[int]) -> str:
    unique = sorted(set(pages))
    if not unique:
        return ""
    if len(unique) == 1:
        return str(unique[0])
    if unique[-1] - unique[0] == len(unique) - 1:
        return f"{unique[0]}-{unique[-1]}"
    return ", ".join(str(p) for p in unique)


def _split_long_paragraph(para: str, max_words: int) -> list[str]:
    """Split an oversized paragraph on sentence boundaries."""
    if len(para.split()) <= max_words:
        return [para]
    sentences = RE_SENTENCE_SPLIT.split(para)
    pieces: list[str] = []
    buf: list[str] = []
    buf_words = 0
    for sent in sentences:
        sw = len(sent.split())
        if buf and buf_words + sw > max_words:
            pieces.append(" ".join(buf))
            buf = [sent]
            buf_words = sw
        else:
            buf.append(sent)
            buf_words += sw
    if buf:
        pieces.append(" ".join(buf))
    return pieces


def _chunk_lecture_doc(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Group consecutive lecture slides by slide topic up to target word budget."""
    chunks: list[dict[str, Any]] = []
    slides: list[tuple[int, str, str]] = []

    for pg in doc["pages"]:
        txt = pg["text"].strip()
        if not txt or _is_mit_boilerplate(txt):
            continue
        first_line = txt.splitlines()[0].strip()
        slide_title = first_line[:80] if first_line else doc["default_topic"]
        slides.append((pg["page_number"], slide_title, txt))

    idx = 0
    chunk_num = 1
    while idx < len(slides):
        cur_pages: list[int] = []
        cur_titles: list[str] = []
        cur_texts: list[str] = []
        cur_words = 0

        j = idx
        while j < len(slides):
            pg_num, title, txt = slides[j]
            w = len(txt.split())
            if cur_texts and cur_words + w > CHUNK_TARGET_WORDS and cur_words >= 120:
                break
            cur_pages.append(pg_num)
            if title and title not in cur_titles:
                cur_titles.append(title)
            cur_texts.append(f"[Slide {pg_num}]\n{txt}")
            cur_words += w
            j += 1

        combined = "\n\n".join(cur_texts)
        section_label = " | ".join(cur_titles[:3])
        if len(cur_titles) > 3:
            section_label += f" (+{len(cur_titles) - 3} more)"

        stem = Path(doc["file_name"]).stem.replace(" ", "_").replace(",", "")
        chunks.append(
            {
                "document_name": doc["document_name"],
                "document_type": doc["document_type"],
                "page_number": _format_page_range(cur_pages),
                "section": section_label or doc["default_topic"],
                "topic": doc["default_topic"],
                "chunk_id": f"{stem}_chunk_{chunk_num:03d}",
                "text": combined,
                "pages": sorted(set(cur_pages)),
                "word_count": len(combined.split()),
            }
        )
        chunk_num += 1

        # 1-slide overlap when advancing multiple slides so cross-slide concepts stay linked
        if j >= len(slides):
            break
        idx = j - 1 if (j - idx) > 1 else j

    return chunks


def _chunk_prose_doc(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Chunk multi-page prose documents along heading and paragraph boundaries."""
    doc_type = doc["document_type"]
    # Build ordered stream of (page_number, section_heading, paragraph_text)
    units: list[tuple[int, str, str]] = []
    current_section = "Overview"

    for pg in doc["pages"]:
        pg_num = pg["page_number"]
        raw = pg["text"].strip()
        if not raw:
            continue
        # Skip sparse cover page if under 12 words
        if pg_num == 1 and len(raw.split()) < 12:
            continue

        is_toc_page = doc_type == "lab_safety" and pg_num == 5 and "Contents" in raw[:80]
        if is_toc_page:
            units.append((pg_num, "Table of Contents", raw))
            continue

        paragraphs = [p.strip() for p in raw.split("\n\n") if p.strip()]
        for para in paragraphs:
            if _is_heading(para, doc_type):
                current_section = para.rstrip(":")
                # Keep heading attached to stream so context isn't lost
                units.append((pg_num, current_section, f"## {current_section}"))
            else:
                for piece in _split_long_paragraph(para, CHUNK_MAX_WORDS):
                    units.append((pg_num, current_section, piece))

    chunks: list[dict[str, Any]] = []
    stem = Path(doc["file_name"]).stem.replace(" ", "_").replace("-", "_")
    chunk_num = 1
    i = 0

    while i < len(units):
        cur_pages: list[int] = []
        cur_sections: list[str] = []
        cur_paras: list[str] = []
        cur_words = 0
        start_section = units[i][1]

        j = i
        while j < len(units):
            pg_num, sec, para = units[j]
            pw = len(para.split())

            # Flush before a new major section if we already have substantial context
            if (
                cur_paras
                and para.startswith("## ")
                and sec != start_section
                and cur_words >= 160
            ):
                break

            if cur_paras and cur_words + pw > CHUNK_TARGET_WORDS and cur_words >= 140:
                break

            cur_pages.append(pg_num)
            if sec not in cur_sections:
                cur_sections.append(sec)
            cur_paras.append(para)
            cur_words += pw
            j += 1

        text_block = "\n\n".join(cur_paras)
        # Merge tiny trailing fragment into previous chunk if possible
        if chunks and len(text_block.split()) < CHUNK_MIN_WORDS and j == len(units):
            prev = chunks[-1]
            prev["text"] = prev["text"] + "\n\n" + text_block
            prev["pages"] = sorted(set(prev["pages"] + cur_pages))
            prev["page_number"] = _format_page_range(prev["pages"])
            prev["word_count"] = len(prev["text"].split())
            break

        chunks.append(
            {
                "document_name": doc["document_name"],
                "document_type": doc_type,
                "page_number": _format_page_range(cur_pages),
                "section": " > ".join(cur_sections[:2]),
                "topic": doc["default_topic"],
                "chunk_id": f"{stem}_chunk_{chunk_num:03d}",
                "text": text_block,
                "pages": sorted(set(cur_pages)),
                "word_count": len(text_block.split()),
            }
        )
        chunk_num += 1

        if j >= len(units):
            break

        # Rewind up to CHUNK_OVERLAP_WORDS on paragraph boundaries without infinite loop
        overlap_words = 0
        back = j - 1
        while back > i and overlap_words < CHUNK_OVERLAP_WORDS:
            overlap_words += len(units[back][2].split())
            back -= 1
        next_i = max(i + 1, back + 1)
        i = next_i

    return chunks


def build_all_chunks(
    cleaned_dir: Path = CLEANED_DIR,
    chunks_dir: Path = CHUNKS_DIR,
) -> list[dict[str, Any]]:
    """Create semantic chunks with metadata across all cleaned documents."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    cleaned_files = sorted(cleaned_dir.glob("*_cleaned.json"))
    if not cleaned_files:
        raise FileNotFoundError(f"No cleaned JSON files in {cleaned_dir}")

    all_chunks: list[dict[str, Any]] = []
    for cf in cleaned_files:
        doc = json.loads(cf.read_text(encoding="utf-8"))
        if doc["document_type"] == "academic_lecture":
            doc_chunks = _chunk_lecture_doc(doc)
        else:
            doc_chunks = _chunk_prose_doc(doc)
        all_chunks.extend(doc_chunks)

    out_path = chunks_dir / "all_chunks.json"
    out_path.write_text(
        json.dumps(all_chunks, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return all_chunks


if __name__ == "__main__":
    chunks = build_all_chunks()
    by_doc: dict[str, list[int]] = {}
    for c in chunks:
        by_doc.setdefault(c["document_name"], []).append(c["word_count"])
    print(f"Total semantic chunks created: {len(chunks)}")
    for name, wlist in by_doc.items():
        print(
            f" - {name}: {len(wlist)} chunks | "
            f"min={min(wlist)}w, avg={sum(wlist)//len(wlist)}w, max={max(wlist)}w"
        )

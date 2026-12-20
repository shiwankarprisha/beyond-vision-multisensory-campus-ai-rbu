"""Stage 2: Page-by-page PDF text & table extraction using PyMuPDF (fitz)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf

from config import DATASET_DIR, DOCUMENT_CATALOG, EXTRACTED_DIR


@dataclass
class ExtractedPage:
    page_number: int
    char_count: int
    word_count: int
    image_count: int
    table_count: int
    needs_ocr_review: bool
    is_sparse: bool
    text: str
    tables_markdown: list[str]


def _table_to_markdown(rows: list[list[Any]]) -> str:
    """Convert extracted table cells into compact Markdown preserving structure."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned_cells = [
            " ".join(str(cell or "").split()) for cell in row
        ]
        if any(cleaned_cells):
            cleaned_rows.append(cleaned_cells)
    if len(cleaned_rows) < 2:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def extract_pdf_document(pdf_path: Path) -> dict[str, Any]:
    """Extract text, tables, and quality diagnostics page-by-page from a PDF."""
    doc = pymupdf.open(pdf_path)
    meta = DOCUMENT_CATALOG.get(
        pdf_path.name,
        {
            "document_name": pdf_path.stem,
            "document_type": pdf_path.parent.name.lower(),
            "topic": pdf_path.stem,
        },
    )

    pages: list[ExtractedPage] = []
    empty_pages: list[int] = []
    sparse_pages: list[int] = []
    ocr_review_pages: list[int] = []

    for idx, page in enumerate(doc):
        page_num = idx + 1
        # Default reading order preserves column-by-column flow in multi-column PDFs
        raw_text = page.get_text("text") or ""
        stripped = raw_text.strip()
        char_count = len(stripped)
        word_count = len(stripped.split())
        image_count = len(page.get_images(full=True))

        tables_md: list[str] = []
        try:
            finder = page.find_tables()
            for tbl in finder.tables:
                md = _table_to_markdown(tbl.extract())
                if md:
                    tables_md.append(md)
        except Exception:
            # Table detection is best-effort; plain text is always preserved
            pass

        is_empty = char_count == 0
        is_sparse = 0 < char_count < 80
        needs_ocr = char_count < 50 and image_count > 0

        if is_empty:
            empty_pages.append(page_num)
        if is_sparse:
            sparse_pages.append(page_num)
        if needs_ocr:
            ocr_review_pages.append(page_num)

        pages.append(
            ExtractedPage(
                page_number=page_num,
                char_count=char_count,
                word_count=word_count,
                image_count=image_count,
                table_count=len(tables_md),
                needs_ocr_review=needs_ocr,
                is_sparse=is_sparse,
                text=raw_text,
                tables_markdown=tables_md,
            )
        )

    total_chars = sum(p.char_count for p in pages)
    total_words = sum(p.word_count for p in pages)
    doc.close()

    return {
        "file_name": pdf_path.name,
        "file_path": str(pdf_path),
        "document_name": meta["document_name"],
        "document_type": meta["document_type"],
        "default_topic": meta["topic"],
        "page_count": len(pages),
        "total_chars": total_chars,
        "total_words": total_words,
        "avg_chars_per_page": round(total_chars / max(len(pages), 1), 1),
        "empty_pages": empty_pages,
        "sparse_pages": sparse_pages,
        "ocr_review_pages": ocr_review_pages,
        "is_scanned_document": len(ocr_review_pages) > len(pages) * 0.5,
        "pages": [asdict(p) for p in pages],
    }


def rasterize_pdf_page(page: pymupdf.Page, dpi: int = 200) -> np.ndarray:
    """Render a PyMuPDF page to an OpenCV-compatible BGR uint8 array without mutating the source PDF."""
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n >= 3:
        return rgb[:, :, :3][:, :, ::-1].copy()
    return np.repeat(rgb[:, :, :1], 3, axis=2).copy()


def extract_all_pdfs(
    dataset_dir: Path = DATASET_DIR,
    output_dir: Path = EXTRACTED_DIR,
) -> list[dict[str, Any]]:
    """Discover and extract all PDFs under dataset_dir, saving JSON artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_paths = sorted(dataset_dir.rglob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found under {dataset_dir}")

    all_docs: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for pdf_path in pdf_paths:
        doc_data = extract_pdf_document(pdf_path)
        out_file = output_dir / f"{pdf_path.stem}_extracted.json"
        out_file.write_text(
            json.dumps(doc_data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        all_docs.append(doc_data)
        summary_rows.append(
            {
                "file_name": doc_data["file_name"],
                "document_name": doc_data["document_name"],
                "document_type": doc_data["document_type"],
                "page_count": doc_data["page_count"],
                "total_chars": doc_data["total_chars"],
                "total_words": doc_data["total_words"],
                "empty_pages": doc_data["empty_pages"],
                "sparse_pages": doc_data["sparse_pages"],
                "ocr_review_pages": doc_data["ocr_review_pages"],
                "is_scanned_document": doc_data["is_scanned_document"],
            }
        )

    report_path = output_dir / "extraction_report.json"
    report_path.write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return all_docs


if __name__ == "__main__":
    docs = extract_all_pdfs()
    for d in docs:
        print(
            f"[Extracted] {d['file_name']} | pages={d['page_count']} | "
            f"words={d['total_words']} | sparse={d['sparse_pages']} | "
            f"ocr_review={d['ocr_review_pages']}"
        )

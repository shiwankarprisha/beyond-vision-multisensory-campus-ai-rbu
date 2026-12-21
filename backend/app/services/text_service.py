"""Text Intelligence service wrapping BeyondVision_Text_Trained RAG & runtime uploads."""

from __future__ import annotations

import json
import re
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from fastapi import HTTPException, UploadFile
from sklearn.feature_extraction.text import TfidfVectorizer

from app.core.config import (
    TEXT_MODULE_DIR,
    TEXT_RUNTIME_INDEX_DIR,
    TEXT_UPLOAD_DIR,
)
from app.core.state import log_activity
from app.models.schemas import TextIndexReviewedRequest
from app.services import ocr_service
from app.utils.file_validation import save_validated_upload

ALLOWED_TEXT_EXTENSIONS = {".pdf", ".txt", ".docx", ".csv", ".png", ".jpg", ".jpeg"}
ALLOWED_OCR_MODES = {"auto", "printed", "printed_force", "off"}

TEXT_SRC_DIR = TEXT_MODULE_DIR / "02_Source_Code" / "Text_Module"
if str(TEXT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(TEXT_SRC_DIR))

_LOCK = threading.Lock()
_ENGINE_CACHE: dict[str, Any] = {}

RUNTIME_CHUNKS_FILE = TEXT_RUNTIME_INDEX_DIR / "runtime_chunks.json"
RUNTIME_META_DOCS_FILE = TEXT_RUNTIME_INDEX_DIR / "runtime_docs.json"

RE_REF = re.compile(r"\b(?:29\s+CFR\s+\d+(?:\.\d+)*|6\.0001|OSHA\s+\d+[A-Z0-9-]*|CDC\s+HEADS\s+UP)\b")
RE_CAP_TERM = re.compile(r"\b[A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{2,}){0,2}\b")


def _load_base_chunks() -> list[dict[str, Any]]:
    p = TEXT_MODULE_DIR / "04_Outputs" / "Text_Module" / "chunks" / "all_chunks.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def _load_runtime_chunks() -> list[dict[str, Any]]:
    if not RUNTIME_CHUNKS_FILE.exists():
        return []
    try:
        return json.loads(RUNTIME_CHUNKS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return []


def _load_runtime_docs_meta() -> dict[str, dict[str, Any]]:
    if not RUNTIME_META_DOCS_FILE.exists():
        return {}
    try:
        return json.loads(RUNTIME_META_DOCS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _get_components():
    """Lazy-load FAISS VectorDatabase (base + runtime overlay) and RAG/Summarizer/Reasoner."""
    with _LOCK:
        if "rag" not in _ENGINE_CACHE:
            from cross_document_reasoning import CrossDocumentReasoner
            from rag_pipeline import TextIntelligenceRAG
            from summarization import DocumentSummarizer
            from vector_database import VectorDatabase

            db = VectorDatabase.load()
            # Eagerly initialize embedder inside _LOCK so concurrent requests never double-load BGE
            _ = db.engine
            runtime_chunks = _load_runtime_chunks()
            if runtime_chunks:
                texts = [
                    f"{c['document_name']} | {c['section']}\n{c['text']}"
                    for c in runtime_chunks
                ]
                vecs = db.engine.embed_documents(texts)
                db.index.add(vecs)
                db.chunks.extend(runtime_chunks)

            rag = TextIntelligenceRAG(vector_db=db)
            _ENGINE_CACHE["db"] = db
            _ENGINE_CACHE["rag"] = rag
            _ENGINE_CACHE["summarizer"] = DocumentSummarizer.from_rag(rag)
            _ENGINE_CACHE["reasoner"] = CrossDocumentReasoner.from_rag(rag)
        return _ENGINE_CACHE


def get_overview() -> dict[str, Any]:
    base_chunks = _load_base_chunks()
    runtime_chunks = _load_runtime_chunks()
    runtime_meta = _load_runtime_docs_meta()

    # Load cleaned docs stats for accurate page & word counts
    cleaned_dir = TEXT_MODULE_DIR / "04_Outputs" / "Text_Module" / "cleaned_text"
    cleaned_stats: dict[str, dict[str, Any]] = {}
    if cleaned_dir.exists():
        for f in cleaned_dir.glob("*_cleaned.json"):
            d = json.loads(f.read_text(encoding="utf-8"))
            cleaned_stats[d["document_name"]] = {
                "page_count": d["page_count"],
                "total_words": d["total_words"],
                "topic": d.get("default_topic", ""),
            }

    doc_map: dict[str, dict[str, Any]] = {}
    for is_rt, chunk_list in ((False, base_chunks), (True, runtime_chunks)):
        for c in chunk_list:
            name = c["document_name"]
            if name not in doc_map:
                st = cleaned_stats.get(name) or runtime_meta.get(name) or {}
                doc_map[name] = {
                    "document_name": name,
                    "document_type": c["document_type"],
                    "chunk_count": 0,
                    "page_count": st.get("page_count", len(set(c.get("pages", [1])))),
                    "total_words": st.get("total_words", 0),
                    "topic": st.get("topic", c.get("topic", "")),
                    "is_uploaded": is_rt,
                }
            doc_map[name]["chunk_count"] += 1
            if name not in cleaned_stats and name not in runtime_meta:
                doc_map[name]["total_words"] += c.get("word_count", len(c["text"].split()))

    eval_json_path = (
        TEXT_MODULE_DIR
        / "04_Outputs"
        / "Text_Module"
        / "evaluation_results"
        / "evaluation_results.json"
    )
    eval_md_path = (
        TEXT_MODULE_DIR
        / "04_Outputs"
        / "Text_Module"
        / "evaluation_results"
        / "evaluation_report.md"
    )

    eval_summary: dict[str, Any] = {}
    if eval_json_path.exists():
        raw_ev = json.loads(eval_json_path.read_text(encoding="utf-8")).get(
            "summary_metrics", {}
        )
        eval_summary = {
            "qa": {
                "recall_at_5": raw_ev.get("qa_recall_at_5", 1.0),
                "precision_at_5": raw_ev.get("qa_precision_at_5", 0.36),
                "answer_correctness": raw_ev.get("qa_answer_correctness", 0.833),
                "faithfulness": raw_ev.get("qa_faithfulness", 1.0),
                "citation_accuracy": raw_ev.get("qa_citation_accuracy", 1.0),
                "avg_latency_sec": raw_ev.get("qa_avg_latency_sec", 8.136),
            },
            "summarization": {
                "concept_coverage": raw_ev.get("summarization_concept_coverage", 0.933),
                "faithfulness": raw_ev.get("summarization_faithfulness", 0.914),
            },
            "cross_doc": {
                "multi_source_recall": raw_ev.get("cross_doc_multi_source_recall", 1.0),
                "citation_accuracy": raw_ev.get("cross_doc_citation_accuracy", 1.0),
            },
        }

    report_md = (
        eval_md_path.read_text(encoding="utf-8") if eval_md_path.exists() else ""
    )

    docs_list = list(doc_map.values())
    uploaded_count = sum(1 for d in docs_list if d["is_uploaded"])
    return {
        "counts": {
            "total_documents": len(docs_list),
            "dataset_documents": len(docs_list) - uploaded_count,
            "uploaded_documents": uploaded_count,
            "total_indexed_chunks": len(base_chunks) + len(runtime_chunks),
            "indexed_chunks_base": len(base_chunks),
            "indexed_chunks_runtime": len(runtime_chunks),
        },
        "documents": docs_list,
        "evaluation_summary": eval_summary,
        "evaluation_report_md": report_md,
        "ocr": {
            "rapidocr_available": ocr_service.is_rapidocr_available(),
            "confidence_threshold": ocr_service.CONFIDENCE_WARNING_THRESHOLD,
            "supported_extensions": sorted(ALLOWED_TEXT_EXTENSIONS),
        },
    }


def get_document_detail(name: str) -> dict[str, Any]:
    all_chunks = _load_base_chunks() + _load_runtime_chunks()
    matched = [c for c in all_chunks if c["document_name"] == name]
    if not matched:
        matched = [c for c in all_chunks if name.lower() in c["document_name"].lower()]
    if not matched:
        raise HTTPException(status_code=404, detail=f"Document '{name}' not found.")

    full_text = "\n\n".join(c["text"] for c in matched)
    tokens = re.findall(r"\b\w+\b", full_text)
    sentences = [s for s in re.split(r"[.!?]+", full_text) if len(s.strip()) > 3]

    # TF-IDF top keywords across chunks of this document
    keywords: list[str] = []
    try:
        vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=120,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b",
        )
        X = vec.fit_transform([c["text"] for c in matched])
        scores = np.asarray(X.sum(axis=0)).ravel()
        terms = vec.get_feature_names_out()
        keywords = [
            str(terms[i])
            for i in scores.argsort()[::-1][:10]
            if scores[i] > 0
        ]
    except Exception:
        keywords = []

    refs = sorted(set(RE_REF.findall(full_text)))[:10]
    cap_counts = Counter(RE_CAP_TERM.findall(full_text))
    cap_terms = [
        {"entity": term, "mentions": int(cnt)}
        for term, cnt in cap_counts.most_common(10)
        if term.lower() not in {"the", "slide", "this", "that", "for", "and"}
    ]

    return {
        "document_name": matched[0]["document_name"],
        "document_type": matched[0]["document_type"],
        "token_count": len(tokens),
        "sentence_count": len(sentences),
        "chunk_count": len(matched),
        "keywords": keywords,
        "regulation_or_course_refs": refs,
        "frequent_capitalized_terms": cap_terms,
        "preview_text": full_text[:5000],
    }


def _validate_ocr_mode(ocr_mode: str) -> str:
    mode = (ocr_mode or "auto").strip().lower()
    if mode not in ALLOWED_OCR_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ocr_mode '{ocr_mode}'. Allowed: {sorted(ALLOWED_OCR_MODES)}",
        )
    return mode


def _index_extracted_pages(
    *,
    doc_name: str,
    file_name: str,
    doc_type: str,
    pages_input: list[dict[str, Any]],
    default_topic: str,
    ocr_mode: str = "auto",
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    from chunking import _chunk_prose_doc
    from text_cleaning import clean_page_text

    cleaned_pages: list[dict[str, Any]] = []
    source_by_page: dict[int, str] = {}
    conf_by_page: dict[int, float] = {}

    for p in pages_input:
        pg_num = int(p["page_number"])
        raw = (p.get("text") or "").strip()
        if not raw:
            continue
        c_txt = clean_page_text(raw, doc_type=doc_type, page_number=pg_num).strip()
        if not c_txt:
            continue
        src = str(p.get("extraction_source") or "native_text")
        conf = p.get("mean_confidence")
        source_by_page[pg_num] = src
        if conf is not None:
            conf_by_page[pg_num] = float(conf)
        cleaned_pages.append(
            {
                "page_number": pg_num,
                "char_count": len(c_txt),
                "word_count": len(c_txt.split()),
                "text": c_txt,
                "extraction_source": src,
                "mean_confidence": conf,
            }
        )

    if not cleaned_pages:
        raise HTTPException(
            status_code=400,
            detail="No non-empty text found to index in document.",
        )

    safe_stem = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in Path(file_name).stem) or "doc"
    has_ocr_pages = any(p["extraction_source"] == "rapidocr_printed" for p in cleaned_pages)

    new_chunks: list[dict[str, Any]] = []
    if has_ocr_pages:
        # Preserve strict page boundaries for OCR/reviewed pages so citations stay page-accurate.
        for p in cleaned_pages:
            pg_num = p["page_number"]
            single_doc = {
                "file_name": file_name,
                "document_name": doc_name,
                "document_type": doc_type,
                "default_topic": default_topic,
                "page_count": 1,
                "total_words": p["word_count"],
                "pages": [p],
            }
            pg_chunks = _chunk_prose_doc(single_doc)
            if not pg_chunks:
                pg_chunks = [
                    {
                        "document_name": doc_name,
                        "document_type": doc_type,
                        "page_number": str(pg_num),
                        "section": f"Page {pg_num}",
                        "topic": default_topic,
                        "chunk_id": f"{safe_stem}_p{pg_num}_chunk_001",
                        "text": p["text"],
                        "pages": [pg_num],
                        "word_count": p["word_count"],
                    }
                ]
            for idx_c, ch in enumerate(pg_chunks, start=1):
                ch["chunk_id"] = f"{safe_stem}_p{pg_num}_chunk_{idx_c:03d}"
                ch["page_number"] = str(pg_num)
                ch["pages"] = [pg_num]
                ch["extraction_source"] = p["extraction_source"]
                if p["mean_confidence"] is not None:
                    ch["ocr_confidence"] = p["mean_confidence"]
            new_chunks.extend(pg_chunks)
    else:
        doc_dict = {
            "file_name": file_name,
            "document_name": doc_name,
            "document_type": doc_type,
            "default_topic": default_topic,
            "page_count": len(cleaned_pages),
            "total_words": sum(p["word_count"] for p in cleaned_pages),
            "pages": cleaned_pages,
        }
        new_chunks = _chunk_prose_doc(doc_dict)
        covered_pages = {
            int(pg) for ch in new_chunks for pg in ch.get("pages", []) if isinstance(pg, int)
        }
        for p in cleaned_pages:
            pg_num = p["page_number"]
            if pg_num not in covered_pages:
                new_chunks.append(
                    {
                        "document_name": doc_name,
                        "document_type": doc_type,
                        "page_number": str(pg_num),
                        "section": f"Page {pg_num}",
                        "topic": default_topic,
                        "chunk_id": f"{safe_stem}_p{pg_num}_chunk_001",
                        "text": p["text"],
                        "pages": [pg_num],
                        "word_count": p["word_count"],
                    }
                )
        for ch in new_chunks:
            ch_pages = [int(pg) for pg in ch.get("pages", []) if isinstance(pg, int)]
            sources = [source_by_page.get(pg, "native_text") for pg in ch_pages]
            ch["extraction_source"] = sources[0] if len(set(sources)) == 1 else "mixed"

    total_words = sum(p["word_count"] for p in cleaned_pages)
    ocr_pages_count = sum(1 for p in cleaned_pages if p["extraction_source"] == "rapidocr_printed")
    native_pages_count = len(cleaned_pages) - ocr_pages_count
    confs = [float(p["mean_confidence"]) for p in cleaned_pages if p["mean_confidence"] is not None]
    mean_confidence = round(sum(confs) / len(confs), 4) if confs else 1.0

    # Index into live FAISS + persist runtime overlay
    comps = _get_components()
    db = comps["db"]
    texts = [f"{c['document_name']} | {c['section']}\n{c['text']}" for c in new_chunks]
    vecs = db.engine.embed_documents(texts)
    with _LOCK:
        db.index.add(vecs)
        db.chunks.extend(new_chunks)

        rt_chunks = _load_runtime_chunks()
        rt_chunks.extend(new_chunks)
        RUNTIME_CHUNKS_FILE.write_text(
            json.dumps(rt_chunks, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        rt_meta = _load_runtime_docs_meta()
        rt_meta[doc_name] = {
            "page_count": len(cleaned_pages),
            "total_words": total_words,
            "topic": default_topic,
            "ocr_mode": ocr_mode,
            "ocr_pages_count": ocr_pages_count,
            "native_pages_count": native_pages_count,
            "mean_confidence": mean_confidence,
        }
        RUNTIME_META_DOCS_FILE.write_text(
            json.dumps(rt_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    log_activity(
        "text",
        "upload",
        f"Indexed '{doc_name}' ({len(cleaned_pages)} pages, {ocr_pages_count} OCR, {len(new_chunks)} chunks)",
    )
    warn_list = warnings or []
    return {
        "document_name": doc_name,
        "page_count": len(cleaned_pages),
        "total_words": total_words,
        "chunks_created": len(new_chunks),
        "ocr_mode": ocr_mode,
        "ocr_pages_count": ocr_pages_count,
        "native_pages_count": native_pages_count,
        "mean_confidence": mean_confidence,
        "uncertainty_warning": len(warn_list) > 0,
        "warnings": warn_list,
    }


async def extract_document_for_review(
    upload: UploadFile,
    doc_type: str = "uploaded_document",
    ocr_mode: str = "auto",
    enhance_ocr: bool = True,
) -> dict[str, Any]:
    mode = _validate_ocr_mode(ocr_mode)
    dest, _ = await save_validated_upload(
        upload,
        dest_dir=TEXT_UPLOAD_DIR,
        allowed_extensions=ALLOWED_TEXT_EXTENSIONS,
    )
    try:
        extracted = ocr_service.extract_pages_with_ocr(
            dest,
            ocr_mode=mode,
            enhance_ocr=enhance_ocr,
        )
    except RuntimeError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not extracted["pages"]:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="No extractable text or printed content found in uploaded document.",
        )

    extracted["doc_type"] = doc_type
    log_activity(
        "text",
        "ocr_extract",
        f"Extracted '{extracted['document_name']}' ({extracted['page_count']} pages, {extracted['ocr_pages_count']} OCR) for review",
    )
    return extracted


async def upload_and_index(
    upload: UploadFile,
    doc_type: str = "uploaded_document",
    ocr_mode: str = "auto",
    enhance_ocr: bool = True,
) -> dict[str, Any]:
    mode = _validate_ocr_mode(ocr_mode)
    dest, _ = await save_validated_upload(
        upload,
        dest_dir=TEXT_UPLOAD_DIR,
        allowed_extensions=ALLOWED_TEXT_EXTENSIONS,
    )
    try:
        extracted = ocr_service.extract_pages_with_ocr(
            dest,
            ocr_mode=mode,
            enhance_ocr=enhance_ocr,
        )
    except RuntimeError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not extracted["pages"]:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="No extractable text found in uploaded document.")

    try:
        return _index_extracted_pages(
            doc_name=extracted["document_name"],
            file_name=dest.name,
            doc_type=doc_type,
            pages_input=extracted["pages"],
            default_topic=f"Uploaded {dest.suffix.upper().lstrip('.')} document",
            ocr_mode=mode,
            warnings=extracted.get("warnings"),
        )
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise


def index_reviewed_document(req: TextIndexReviewedRequest) -> dict[str, Any]:
    doc_name = req.document_name.strip()
    file_name = (req.file_name or f"{doc_name}.txt").strip()
    pages_input = [
        {
            "page_number": p.page_number,
            "text": p.text,
            "extraction_source": p.extraction_source,
            "mean_confidence": p.mean_confidence,
        }
        for p in req.pages
    ]
    return _index_extracted_pages(
        doc_name=doc_name,
        file_name=file_name,
        doc_type=req.doc_type,
        pages_input=pages_input,
        default_topic="Reviewed OCR / Uploaded document",
        ocr_mode=req.ocr_mode,
        warnings=[],
    )


def summarize_document(
    document_name: str,
    mode: str = "summary",
    section_query: str | None = None,
) -> dict[str, Any]:
    comps = _get_components()
    res = comps["summarizer"].summarize(
        document_name=document_name,
        section_query=section_query,
        mode=mode,
        max_batches=4,
    )
    log_activity("text", "summarize", f"Summarized '{res['document_name']}' ({mode})")
    return res


def ask_documents(question: str, top_k: int = 5) -> dict[str, Any]:
    comps = _get_components()
    res = comps["rag"].answer_question(question=question, top_k=top_k)
    log_activity("text", "qa", f"Q&A: {question[:60]}")
    return res


def cross_reason(question: str) -> dict[str, Any]:
    comps = _get_components()
    res = comps["reasoner"].reason(question=question)
    log_activity("text", "cross_reason", f"Cross-doc: {question[:60]}")
    return res


TEXT_DENSE_MIN_SCORE = 0.65


def _is_low_value_text_chunk(hit: dict[str, Any]) -> bool:
    """Identify bibliography/reference lists, URL sheets, TOC pages, or short cover boilerplate for demotion."""
    sec = str(hit.get("section") or "").lower()
    txt = str(hit.get("text") or "").strip().lower()
    if "references" in sec or txt.startswith("references ") or txt.startswith("bibliography"):
        return True
    if "table of contents" in sec or txt.startswith("contents introduction") or len(txt.split()) < 16:
        return True
    if txt.count("http://") + txt.count("https://") >= 2 or "additional osha information on safety hazards" in txt:
        return True
    if "national academy press" in txt or "evidence-based biosafety:" in txt:
        return True
    if "creative commons license" in txt and "opencourseware" in txt and len(txt.split()) < 70:
        return True
    return False


def search_chunks(
    query: str,
    top_k: int = 4,
    min_score: float = 0.0,
    diverse: bool = False,
) -> list[dict[str, Any]]:
    """Lightweight FAISS chunk retrieval (without FLAN-T5 generation), preserving document/page/OCR metadata."""
    if not query.strip():
        return []
    comps = _get_components()
    fetch_k = min(24, max(top_k * 3, 10)) if diverse else top_k
    hits = comps["db"].search(query=query, top_k=fetch_k)
    candidates: list[dict[str, Any]] = []
    for h in hits:
        score = float(h.get("similarity_score", 0.0))
        if score < min_score:
            continue
        candidates.append(
            {
                "document_name": h["document_name"],
                "document_type": h.get("document_type", "document"),
                "page_number": h["page_number"],
                "section": h["section"],
                "topic": h.get("topic", ""),
                "chunk_id": h.get("chunk_id", ""),
                "extraction_source": h.get("extraction_source", "native_pdf"),
                "ocr_confidence": h.get("ocr_confidence"),
                "excerpt": h["text"][:220].replace("\n", " "),
                "text": h["text"],
                "score": round(score, 4),
                "score_type": "dense_bge_cosine",
            }
        )
    if not diverse or len(candidates) <= 1:
        return candidates[:top_k]

    # Demote bibliography/boilerplate chunks when substantive passages meet min_score
    substantive = [c for c in candidates if not _is_low_value_text_chunk(c)]
    low_value = [c for c in candidates if _is_low_value_text_chunk(c)]
    ordered = substantive + low_value

    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()
    seen_pages: set[tuple[str, str]] = set()
    doc_counts: dict[str, int] = {}

    # Pass 1: preserve document diversity (pick top hit per distinct document first)
    for item in ordered:
        key = (str(item["document_name"]), str(item["page_number"]), str(item.get("chunk_id") or ""))
        if key in seen_keys:
            continue
        doc = str(item["document_name"])
        if doc_counts.get(doc, 0) >= 1:
            continue
        selected.append(item)
        seen_keys.add(key)
        seen_pages.add((doc, str(item["page_number"])))
        doc_counts[doc] = 1
        if len(selected) >= top_k:
            return selected

    # Pass 2: prefer distinct pages across documents before repeating the same page
    for item in ordered:
        key = (str(item["document_name"]), str(item["page_number"]), str(item.get("chunk_id") or ""))
        page_key = (str(item["document_name"]), str(item["page_number"]))
        if key in seen_keys or page_key in seen_pages:
            continue
        selected.append(item)
        seen_keys.add(key)
        seen_pages.add(page_key)
        if len(selected) >= top_k:
            return selected

    # Pass 3: fill any remaining slots
    for item in ordered:
        key = (str(item["document_name"]), str(item["page_number"]), str(item.get("chunk_id") or ""))
        if key in seen_keys:
            continue
        selected.append(item)
        seen_keys.add(key)
        if len(selected) >= top_k:
            break
    return selected

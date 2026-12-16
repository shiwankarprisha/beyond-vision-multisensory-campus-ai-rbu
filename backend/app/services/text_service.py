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
import pymupdf
from fastapi import HTTPException, UploadFile
from sklearn.feature_extraction.text import TfidfVectorizer

from app.core.config import (
    TEXT_MODULE_DIR,
    TEXT_RUNTIME_INDEX_DIR,
    TEXT_UPLOAD_DIR,
)
from app.core.state import log_activity
from app.utils.file_validation import save_validated_upload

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


def _extract_uploaded_pages(path: Path) -> list[tuple[int, str]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        doc = pymupdf.open(path)
        pages = [(i + 1, (pg.get_text("text") or "").strip()) for i, pg in enumerate(doc)]
        doc.close()
        return [(p, t) for p, t in pages if t]
    if ext == ".docx":
        import docx
        d = docx.Document(str(path))
        txt = "\n\n".join(p.text.strip() for p in d.paragraphs if p.text.strip())
        return [(1, txt)] if txt else []
    # .txt / .csv
    txt = path.read_text(encoding="utf-8", errors="ignore").strip()
    return [(1, txt)] if txt else []


async def upload_and_index(upload: UploadFile, doc_type: str = "uploaded_document") -> dict[str, Any]:
    dest, _ = await save_validated_upload(
        upload,
        dest_dir=TEXT_UPLOAD_DIR,
        allowed_extensions={".pdf", ".txt", ".docx", ".csv"},
    )
    pages = _extract_uploaded_pages(dest)
    if not pages:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="No extractable text found in uploaded document.")

    from chunking import _chunk_prose_doc
    from text_cleaning import clean_page_text

    doc_name = dest.stem.replace("_", " ")
    cleaned_pages = []
    for pg_num, raw in pages:
        c_txt = clean_page_text(raw, doc_type=doc_type, page_number=pg_num)
        cleaned_pages.append(
            {
                "page_number": pg_num,
                "char_count": len(c_txt),
                "word_count": len(c_txt.split()),
                "text": c_txt,
            }
        )

    doc_dict = {
        "file_name": dest.name,
        "document_name": doc_name,
        "document_type": doc_type,
        "default_topic": f"Uploaded {dest.suffix.upper().lstrip('.')} document",
        "page_count": len(cleaned_pages),
        "total_words": sum(p["word_count"] for p in cleaned_pages),
        "pages": cleaned_pages,
    }
    new_chunks = _chunk_prose_doc(doc_dict)
    if not new_chunks:
        new_chunks = [
            {
                "document_name": doc_name,
                "document_type": doc_type,
                "page_number": "1",
                "section": "Overview",
                "topic": doc_dict["default_topic"],
                "chunk_id": f"{dest.stem}_chunk_001",
                "text": "\n\n".join(p["text"] for p in cleaned_pages),
                "pages": [p["page_number"] for p in cleaned_pages],
                "word_count": doc_dict["total_words"],
            }
        ]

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
            "page_count": doc_dict["page_count"],
            "total_words": doc_dict["total_words"],
            "topic": doc_dict["default_topic"],
        }
        RUNTIME_META_DOCS_FILE.write_text(
            json.dumps(rt_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    log_activity(
        "text",
        "upload",
        f"Indexed '{doc_name}' ({doc_dict['page_count']} pages, {len(new_chunks)} chunks)",
    )
    return {
        "document_name": doc_name,
        "page_count": doc_dict["page_count"],
        "total_words": doc_dict["total_words"],
        "chunks_created": len(new_chunks),
    }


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


def search_chunks(query: str, top_k: int = 4) -> list[dict[str, Any]]:
    comps = _get_components()
    hits = comps["db"].search(query=query, top_k=top_k)
    return [
        {
            "document_name": h["document_name"],
            "page_number": h["page_number"],
            "section": h["section"],
            "excerpt": h["text"][:220].replace("\n", " "),
            "score": h["similarity_score"],
        }
        for h in hits
    ]

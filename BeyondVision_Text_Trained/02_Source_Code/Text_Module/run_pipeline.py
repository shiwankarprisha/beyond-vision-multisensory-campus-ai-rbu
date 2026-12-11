"""End-to-end runner to rebuild or query the Beyond Vision Text Intelligence Module."""

from __future__ import annotations

import argparse

from chunking import build_all_chunks
from cross_document_reasoning import CrossDocumentReasoner
from evaluation import run_evaluation
from pdf_extraction import extract_all_pdfs
from rag_pipeline import TextIntelligenceRAG
from summarization import DocumentSummarizer
from text_cleaning import clean_all_documents
from vector_database import VectorDatabase


def rebuild_knowledge_base() -> VectorDatabase:
    """Run Stages 2-6: Extract -> Clean -> Chunk -> Embed -> Build & Save FAISS."""
    print("[1/4] Extracting PDFs with PyMuPDF...")
    extract_all_pdfs()
    print("[2/4] Cleaning and normalizing text...")
    clean_all_documents()
    print("[3/4] Creating semantic chunks with metadata...")
    build_all_chunks()
    print("[4/4] Generating BGE embeddings and saving FAISS index...")
    db = VectorDatabase.build_and_save()
    print(f"Done! Indexed {db.index.ntotal} chunks.")
    return db


def main() -> None:
    parser = argparse.ArgumentParser(description="Beyond Vision Text Intelligence Module")
    parser.add_argument("--rebuild", action="store_true", help="Re-extract PDFs and rebuild FAISS index")
    parser.add_argument("--evaluate", action="store_true", help="Run the 22-case evaluation suite")
    parser.add_argument("--ask", type=str, help="Ask a free-form question")
    parser.add_argument("--summarize", type=str, help="Summarize a document (e.g., 'Lecture 1', 'OSHA 3404', 'CDC')")
    parser.add_argument("--mode", type=str, default="summary", choices=["summary", "key_points", "study_notes"])
    parser.add_argument("--cross-doc", type=str, help="Ask a cross-document reasoning question")
    args = parser.parse_args()

    if args.rebuild:
        rebuild_knowledge_base()
    if args.evaluate:
        res = run_evaluation()
        print("Evaluation completed:", res["summary_metrics"])
    if args.ask:
        rag = TextIntelligenceRAG()
        print(rag.answer_question(args.ask)["answer"])
    if args.summarize:
        summ = DocumentSummarizer()
        print(summ.summarize(args.summarize, mode=args.mode)["summary"])
    if args.cross_doc:
        cdr = CrossDocumentReasoner()
        print(cdr.reason(args.cross_doc)["answer"])


if __name__ == "__main__":
    main()

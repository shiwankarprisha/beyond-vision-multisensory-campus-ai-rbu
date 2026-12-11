"""Stage 8 (Capability 3): Cross-Document Reasoning across multiple campus sources."""

from __future__ import annotations

import time
from typing import Any

from rag_pipeline import (
    GroundedLLM,
    TextIntelligenceRAG,
    format_context_block,
    select_focused_sentences,
)
from vector_database import VectorDatabase

CROSS_DOC_SYSTEM_PROMPT = (
    "Compare or connect the facts from the provided multiple documents. "
    "Use ONLY the provided evidence and cite each supporting document."
)


class CrossDocumentReasoner:
    """Balanced multi-source retrieval and grounded cross-document synthesis."""

    def __init__(
        self,
        vector_db: VectorDatabase | None = None,
        llm: GroundedLLM | None = None,
    ) -> None:
        self.db = vector_db or VectorDatabase.load()
        self.llm = llm or GroundedLLM()

    @classmethod
    def from_rag(cls, rag: TextIntelligenceRAG) -> "CrossDocumentReasoner":
        return cls(vector_db=rag.db, llm=rag.llm)

    def _infer_target_documents(self, question: str) -> list[str]:
        """Select relevant document filters so smaller docs aren't drowned out by larger ones."""
        q = question.lower()
        all_doc_names = sorted({c["document_name"] for c in self.db.chunks})
        targets: list[str] = []

        if any(k in q for k in ("lab", "osha", "chemical", "ppe", "safety", "hazard", "fume", "protective")):
            targets.extend([d for d in all_doc_names if "osha" in d.lower()])
        if any(k in q for k in ("sport", "athlete", "concussion", "cdc", "coach", "safety", "play", "helmet")):
            targets.extend([d for d in all_doc_names if "cdc" in d.lower()])
        if any(k in q for k in ("lecture", "python", "computation", "branch", "loop", "bisection", "string", "guess", "approximation", "mit", "while", "for")):
            targets.extend([d for d in all_doc_names if "mit 6.0001" in d.lower()])

        seen: list[str] = []
        for t in targets:
            if t not in seen:
                seen.append(t)

        return seen if len(seen) >= 2 else all_doc_names

    def reason(
        self,
        question: str,
        target_documents: list[str] | None = None,
        top_k_per_doc: int = 2,
        max_new_tokens: int = 160,
    ) -> dict[str, Any]:
        """Capability 3: Retrieve balanced evidence per source and synthesize comparison/connection."""
        t0 = time.perf_counter()
        targets = target_documents or self._infer_target_documents(question)

        evidence_chunks: list[dict[str, Any]] = []
        per_doc_hits: dict[str, list[dict[str, Any]]] = {}
        per_doc_summary_lines: list[str] = []
        per_doc_clean_notes: list[str] = []

        for doc_filter in targets:
            hits = self.db.search(
                query=question,
                top_k=top_k_per_doc,
                document_name_filter=doc_filter,
            )
            if hits:
                resolved_name = hits[0]["document_name"]
                per_doc_hits[resolved_name] = hits
                evidence_chunks.extend(hits)
                # Extract top focused prose per document without bracket prefixes so Seq2Seq generates clean facts
                focused_txt, focused_meta = select_focused_sentences(
                    question, hits, self.db, max_words=100, include_source_tags=False
                )
                doc_pt = self.llm.generate(
                    system_prompt="" if self.llm.is_seq2seq else "Summarize what this document says about the question using only the excerpt.",
                    user_prompt=f"Text: {focused_txt}\n\nQuestion: {question}\nSummarize the key points from this text in 1-2 sentences:",
                    max_new_tokens=75,
                    min_new_tokens=15,
                )
                pages_str = ", ".join(dict.fromkeys(h["page_number"] for h in hits))
                top_fact = focused_meta[0]["sentence"] if focused_meta else ""
                fact_note = f" [Key fact: {top_fact}]" if top_fact and top_fact not in doc_pt else ""
                per_doc_summary_lines.append(
                    f"- {resolved_name} (p. {pages_str}): {doc_pt}{fact_note}"
                )
                per_doc_clean_notes.append(f"{resolved_name}: {doc_pt}")

        if len(per_doc_hits) < 2:
            elapsed = round(time.perf_counter() - t0, 3)
            return {
                "question": question,
                "answer": "Insufficient multi-document evidence was retrieved to perform cross-document reasoning.",
                "supporting_documents": list(per_doc_hits.keys()),
                "citations": [],
                "retrieved_chunks": evidence_chunks,
                "latency_sec": elapsed,
            }

        if self.llm.is_seq2seq:
            synth_input = " ".join(per_doc_clean_notes)
            synth_prompt = (
                f"Question: {question}\n\n"
                f"Source summaries: {synth_input}\n\n"
                "Compare or connect the main points across these sources in 2-3 sentences:"
            )
            synth_sys = ""
        else:
            synth_input = format_context_block(evidence_chunks, max_words_per_chunk=120)
            synth_prompt = (
                f"Evidence by Document:\n{synth_input}\n\n"
                f"Question: {question}\n"
                "Synthesize the similarities, differences, or connections across these documents:"
            )
            synth_sys = CROSS_DOC_SYSTEM_PROMPT

        synthesis = self.llm.generate(
            system_prompt=synth_sys,
            user_prompt=synth_prompt,
            max_new_tokens=max_new_tokens,
            min_new_tokens=20,
        )

        full_answer = (
            f"{synthesis}\n\nPer-Document Supporting Evidence:\n"
            + "\n".join(per_doc_summary_lines)
        )
        elapsed = round(time.perf_counter() - t0, 3)

        citations = [
            {
                "document_name": c["document_name"],
                "document_type": c["document_type"],
                "page_number": c["page_number"],
                "section": c["section"],
                "similarity_score": c["similarity_score"],
            }
            for c in evidence_chunks
        ]
        return {
            "question": question,
            "answer": full_answer,
            "synthesis_overview": synthesis,
            "supporting_documents": list(per_doc_hits.keys()),
            "citations": citations,
            "retrieved_chunks": evidence_chunks,
            "latency_sec": elapsed,
        }


if __name__ == "__main__":
    reasoner = CrossDocumentReasoner()
    res = reasoner.reason(
        "Compare laboratory safety precautions in the OSHA guidance with sports safety precautions in the CDC concussion guide."
    )
    print(res["answer"])
    print("Latency:", res["latency_sec"], "s")

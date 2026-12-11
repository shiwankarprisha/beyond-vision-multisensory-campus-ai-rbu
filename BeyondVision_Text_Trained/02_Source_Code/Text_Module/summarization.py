"""Stage 8 (Capability 2): Hierarchical Map-Reduce Summarization & Study Notes."""

from __future__ import annotations

import time
from typing import Any

from rag_pipeline import GroundedLLM, TextIntelligenceRAG
from vector_database import VectorDatabase

MAP_SYSTEM_PROMPT = (
    "Summarize the main technical concepts or safety rules in the following excerpt "
    "using only facts stated in the text."
)

REDUCE_SYSTEM_PROMPT = (
    "Combine these section summaries into a clear, factual final summary. "
    "Preserve technical terms, safety rules, and page references."
)


class DocumentSummarizer:
    """Hierarchical Map-Reduce summarizer for full documents, sections, and study notes."""

    def __init__(
        self,
        vector_db: VectorDatabase | None = None,
        llm: GroundedLLM | None = None,
    ) -> None:
        self.db = vector_db or VectorDatabase.load()
        self.llm = llm or GroundedLLM()

    @classmethod
    def from_rag(cls, rag: TextIntelligenceRAG) -> "DocumentSummarizer":
        return cls(vector_db=rag.db, llm=rag.llm)

    def _select_chunks(
        self,
        document_name: str,
        section_query: str | None = None,
    ) -> list[dict[str, Any]]:
        matched = [
            c
            for c in self.db.chunks
            if document_name.lower() in c["document_name"].lower()
        ]
        if not matched:
            raise ValueError(f"No chunks matched document '{document_name}'")

        if section_query:
            q_low = section_query.lower()
            sec_matched = [
                c
                for c in matched
                if q_low in c["section"].lower() or q_low in c["text"].lower()
            ]
            if sec_matched:
                return sec_matched
            return self.db.search(
                query=section_query,
                top_k=5,
                document_name_filter=document_name,
            )
        return matched

    @staticmethod
    def _group_into_batches(
        chunks: list[dict[str, Any]],
        max_words_per_batch: int = 240,
        max_batches: int = 6,
    ) -> list[list[dict[str, Any]]]:
        """Group consecutive chunks into encoder-safe batches for Map-Reduce."""
        batches: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = []
        cur_w = 0
        for c in chunks:
            w = min(len(c["text"].split()), 180)
            if cur and cur_w + w > max_words_per_batch:
                batches.append(cur)
                cur = [c]
                cur_w = w
            else:
                cur.append(c)
                cur_w += w
        if cur:
            batches.append(cur)

        if len(batches) > max_batches:
            step = len(batches) / max_batches
            batches = [batches[int(i * step)] for i in range(max_batches)]
        return batches

    def summarize(
        self,
        document_name: str,
        section_query: str | None = None,
        mode: str = "summary",
        max_batches: int = 6,
    ) -> dict[str, Any]:
        """
        Hierarchical Map-Reduce summarization.
        mode: 'summary' | 'key_points' | 'study_notes'
        """
        t0 = time.perf_counter()
        chunks = self._select_chunks(document_name, section_query=section_query)
        resolved_doc_name = chunks[0]["document_name"]
        word_budget = 220 if self.llm.is_seq2seq else 700
        batches = self._group_into_batches(
            chunks, max_words_per_batch=word_budget, max_batches=max_batches
        )

        # MAP step
        map_outputs: list[str] = []
        raw_map_notes: list[str] = []
        pages_covered: list[str] = []
        sections_covered: list[str] = []
        for idx, batch in enumerate(batches, start=1):
            p_range = f"p.{batch[0]['page_number']}..{batch[-1]['page_number']}"
            for c in batch:
                pages_covered.append(c["page_number"])
                if c["section"] not in sections_covered:
                    sections_covered.append(c["section"])

            cleaned_pieces = []
            for c in batch:
                txt_no_tags = " ".join(
                    ln for ln in c["text"].splitlines()
                    if not ln.strip().startswith(("[Slide", "##"))
                )
                cleaned_pieces.append(" ".join(txt_no_tags.split()[:110]))
            combined_batch = " ".join(cleaned_pieces)

            map_prompt = (
                f"Summarize the main points and technical concepts from this text in 2 sentences:\n\n"
                f"{combined_batch}"
            )
            pt = self.llm.generate(
                system_prompt="" if self.llm.is_seq2seq else MAP_SYSTEM_PROMPT,
                user_prompt=map_prompt,
                max_new_tokens=85,
                min_new_tokens=15,
            )
            raw_map_notes.append(pt)
            map_outputs.append(f"[{p_range} | {batch[0]['section']}] {pt}")

        # REDUCE step
        mode_instruction = {
            "summary": "Write an overall summary combining these points in 2-4 clear sentences.",
            "key_points": "Combine these into a concise overview of the key precautions and points.",
            "study_notes": "Write concise study notes covering these core concepts and rules.",
        }.get(mode, "Write an overall summary.")

        reduce_prompt = (
            f"{mode_instruction}\n\n"
            + " ".join(raw_map_notes)
        )
        reduced = self.llm.generate(
            system_prompt="" if self.llm.is_seq2seq else REDUCE_SYSTEM_PROMPT,
            user_prompt=reduce_prompt,
            max_new_tokens=150,
            min_new_tokens=25,
        )

        structured_summary = (
            f"{reduced}\n\nSection Breakdown (Hierarchical Map-Reduce):\n"
            + "\n".join(f"- {m}" for m in map_outputs)
            + f"\n\nSource: {resolved_doc_name} | Pages covered: {', '.join(dict.fromkeys(pages_covered))}"
        )
        elapsed = round(time.perf_counter() - t0, 3)

        return {
            "document_name": resolved_doc_name,
            "section_query": section_query,
            "mode": mode,
            "chunks_considered": len(chunks),
            "batches_summarized": len(batches),
            "pages_covered": list(dict.fromkeys(pages_covered)),
            "sections_covered": sections_covered,
            "summary": structured_summary,
            "reduced_overview": reduced,
            "map_notes": map_outputs,
            "latency_sec": elapsed,
        }


if __name__ == "__main__":
    summarizer = DocumentSummarizer()
    res = summarizer.summarize("Lecture 1", mode="study_notes", max_batches=4)
    print(res["summary"])
    print("Latency:", res["latency_sec"], "s")

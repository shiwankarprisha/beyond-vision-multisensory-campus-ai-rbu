"""Stage 7 & 8 (Capability 1): Grounded RAG pipeline and Free-form Q&A."""

from __future__ import annotations

import os
import re
import time
from typing import Any

import numpy as np
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from config import (
    DEFAULT_LLM_MODEL,
    DEFAULT_TOP_K,
    GPU_RECOMMENDED_LLM_MODEL,
)
from vector_database import VectorDatabase

QA_SYSTEM_PROMPT = """You are the Text Intelligence assistant for Beyond Vision — Multi-Sensory Campus AI.
Answer ONLY using facts explicitly stated in the provided Context Excerpts.
Do NOT invent outside rules, statistics, or concepts. Preserve technical terminology and cite document names and page numbers."""

RE_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


class GroundedLLM:
    """Unified open-source LLM wrapper supporting Seq2Seq (FLAN-T5 on CPU) and CausalLM (Qwen on GPU)."""

    def __init__(self, model_id: str | None = None) -> None:
        if model_id is None:
            env_model = os.environ.get("BEYOND_VISION_LLM_MODEL")
            if env_model:
                model_id = env_model
            elif torch.cuda.is_available():
                model_id = GPU_RECOMMENDED_LLM_MODEL
            else:
                model_id = DEFAULT_LLM_MODEL

        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        try:
            cfg = AutoConfig.from_pretrained(self.model_id, local_files_only=True)
            self.is_seq2seq = bool(getattr(cfg, "is_encoder_decoder", False))
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, local_files_only=True
            )
            loader = AutoModelForSeq2SeqLM if self.is_seq2seq else AutoModelForCausalLM
            self.model = loader.from_pretrained(
                self.model_id, dtype=dtype, local_files_only=True
            )
        except Exception:
            cfg = AutoConfig.from_pretrained(self.model_id)
            self.is_seq2seq = bool(getattr(cfg, "is_encoder_decoder", False))
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            loader = AutoModelForSeq2SeqLM if self.is_seq2seq else AutoModelForCausalLM
            self.model = loader.from_pretrained(self.model_id, dtype=dtype)

        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 160,
        min_new_tokens: int = 16,
    ) -> str:
        """Generate deterministic, grounded text from system + user prompt."""
        if self.is_seq2seq:
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            inputs = self.tokenizer(
                full_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self.device)
            with torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    min_new_tokens=min_new_tokens,
                    max_new_tokens=max_new_tokens,
                    num_beams=2,
                    no_repeat_ngram_size=3,
                    repetition_penalty=1.15,
                    do_sample=False,
                )
            return self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=3072,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.15,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def select_focused_sentences(
    query: str,
    chunks: list[dict[str, Any]],
    db: VectorDatabase,
    max_words: int = 240,
    include_source_tags: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Rank sentences inside retrieved chunks by semantic similarity so encoder limits keep key facts."""
    candidates: list[tuple[str, dict[str, Any]]] = []
    for c in chunks:
        for seg in RE_SENTENCE_SPLIT.split(c["text"]):
            clean_seg = " ".join(seg.split()).lstrip("-•* ").strip()
            if (
                len(clean_seg.split()) >= 5
                and not clean_seg.startswith(("[Slide", "##", "|"))
            ):
                candidates.append((clean_seg, c))

    if not candidates:
        return format_context_block(chunks, max_words_per_chunk=100), []

    q_vec = db.engine.embed_query(query)[0]
    sent_vecs = db.engine.embed_documents([s for s, _ in candidates], batch_size=32)
    sims = np.dot(sent_vecs, q_vec)

    ranked_idx = np.argsort(-sims)
    chosen_lines: list[str] = []
    chosen_meta: list[dict[str, Any]] = []
    used_words = 0
    seen_texts: set[str] = set()

    for idx in ranked_idx:
        sent, chunk = candidates[int(idx)]
        if sent in seen_texts:
            continue
        w = len(sent.split())
        if chosen_lines and used_words + w > max_words:
            continue
        seen_texts.add(sent)
        if include_source_tags:
            chosen_lines.append(f"[{chunk['document_name']}, p. {chunk['page_number']}] {sent}")
        else:
            chosen_lines.append(sent)
        chosen_meta.append(
            {
                "document_name": chunk["document_name"],
                "page_number": chunk["page_number"],
                "section": chunk["section"],
                "sentence": sent,
                "score": round(float(sims[int(idx)]), 4),
            }
        )
        used_words += w
        if used_words >= max_words or len(chosen_lines) >= 8:
            break

    return "\n".join(chosen_lines), chosen_meta


def format_context_block(chunks: list[dict[str, Any]], max_words_per_chunk: int = 120) -> str:
    """Format retrieved chunks with document, page, and section tags for the LLM."""
    parts: list[str] = []
    for i, c in enumerate(chunks, start=1):
        words = c["text"].split()
        excerpt = " ".join(words[:max_words_per_chunk])
        if len(words) > max_words_per_chunk:
            excerpt += " ..."
        parts.append(
            f"[Excerpt {i} | {c['document_name']} | p. {c['page_number']} | {c['section']}]\n{excerpt}"
        )
    return "\n\n".join(parts)


class TextIntelligenceRAG:
    """End-to-end Text Intelligence engine combining FAISS retrieval and GroundedLLM."""

    def __init__(
        self,
        vector_db: VectorDatabase | None = None,
        llm: GroundedLLM | None = None,
    ) -> None:
        self.db = vector_db or VectorDatabase.load()
        self.llm = llm or GroundedLLM()

    def answer_question(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        doc_type_filter: str | None = None,
        document_name_filter: str | None = None,
        min_similarity: float = 0.65,
        max_new_tokens: int = 150,
    ) -> dict[str, Any]:
        """Capability 1: Free-form grounded Q&A with document/page citations and excerpts."""
        t0 = time.perf_counter()
        retrieved = self.db.search(
            query=question,
            top_k=top_k,
            doc_type_filter=doc_type_filter,
            document_name_filter=document_name_filter,
        )

        max_dense = max((c["similarity_score"] for c in retrieved), default=0.0)
        if not retrieved or max_dense < min_similarity:
            elapsed = round(time.perf_counter() - t0, 3)
            return {
                "question": question,
                "answer": "The provided documents do not contain enough relevant information to answer this question.",
                "citations": [],
                "excerpts": [],
                "retrieved_chunks": retrieved,
                "latency_sec": elapsed,
            }

        if self.llm.is_seq2seq:
            focused_ctx, focused_facts = select_focused_sentences(
                question, retrieved[:3], self.db, max_words=200, include_source_tags=False
            )
            user_prompt = (
                f"Context: {focused_ctx}\n\n"
                f"Question: {question}\n"
                "Answer in 1-3 clear sentences based only on the context:"
            )
        else:
            focused_facts = []
            focused_ctx = format_context_block(retrieved[:3], max_words_per_chunk=160)
            user_prompt = (
                f"Context Excerpts:\n{focused_ctx}\n\n"
                f"Question: {question}\n\n"
                "Answer strictly using the facts above and cite (Document Name, p. X)."
            )

        generated = self.llm.generate(
            system_prompt="" if self.llm.is_seq2seq else QA_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_new_tokens=max_new_tokens,
            min_new_tokens=15,
        )

        # Build verified citations and grounded supporting points directly from retrieved chunks
        unique_cites: list[str] = []
        seen_cite: set[tuple[str, str]] = set()
        for c in retrieved[:3]:
            key = (c["document_name"], c["page_number"])
            if key not in seen_cite:
                seen_cite.add(key)
                unique_cites.append(
                    f"- {c['document_name']} (p. {c['page_number']}, Section: {c['section']})"
                )

        supporting_bullets = ""
        if focused_facts:
            top_bullets = [
                f"- {f['sentence']} ({f['document_name']}, p. {f['page_number']})"
                for f in focused_facts[:4]
            ]
            supporting_bullets = "\n\nKey Grounded Evidence:\n" + "\n".join(top_bullets)

        answer = f"{generated}{supporting_bullets}\n\nSources:\n" + "\n".join(unique_cites)
        elapsed = round(time.perf_counter() - t0, 3)

        citations = [
            {
                "document_name": c["document_name"],
                "document_type": c["document_type"],
                "page_number": c["page_number"],
                "section": c["section"],
                "similarity_score": c["similarity_score"],
            }
            for c in retrieved
        ]
        excerpts = [
            {
                "chunk_id": c["chunk_id"],
                "document_name": c["document_name"],
                "page_number": c["page_number"],
                "excerpt": c["text"][:350].replace("\n", " "),
            }
            for c in retrieved[:3]
        ]
        return {
            "question": question,
            "answer": answer,
            "generated_summary_line": generated,
            "citations": citations,
            "excerpts": excerpts,
            "retrieved_chunks": retrieved,
            "latency_sec": elapsed,
        }


if __name__ == "__main__":
    rag = TextIntelligenceRAG()
    res = rag.answer_question("What should a coach do if an athlete has a possible concussion?", top_k=3)
    print(res["answer"])
    print("Latency:", res["latency_sec"], "s")

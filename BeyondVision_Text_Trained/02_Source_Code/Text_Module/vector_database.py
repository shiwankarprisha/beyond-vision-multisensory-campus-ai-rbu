"""Stage 6: Persistent FAISS vector database with metadata filtering and citations."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from config import CHUNKS_DIR, DEFAULT_TOP_K, EMBEDDING_MODEL_NAME, FAISS_INDEX_DIR
from embeddings import EmbeddingEngine, generate_and_save_embeddings


class VectorDatabase:
    """FAISS IndexFlatIP store paired with structured chunk metadata."""

    def __init__(
        self,
        index: faiss.Index,
        chunks: list[dict[str, Any]],
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        engine: EmbeddingEngine | None = None,
    ) -> None:
        self.index = index
        self.chunks = chunks
        self.embedding_model_name = embedding_model_name
        self._engine: EmbeddingEngine | None = engine

    @property
    def engine(self) -> EmbeddingEngine:
        if self._engine is None:
            self._engine = EmbeddingEngine(self.embedding_model_name)
        return self._engine

    @classmethod
    def build_and_save(
        cls,
        chunks_path: Path = CHUNKS_DIR / "all_chunks.json",
        index_dir: Path = FAISS_INDEX_DIR,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> "VectorDatabase":
        """Generate embeddings, build FAISS index, and persist index + metadata."""
        embeddings, chunks, engine = generate_and_save_embeddings(
            chunks_path=chunks_path,
            output_dir=index_dir,
            model_name=model_name,
        )
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(index_dir / "beyond_vision.faiss"))
        (index_dir / "chunks_metadata.json").write_text(
            json.dumps(chunks, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return cls(
            index=index,
            chunks=chunks,
            embedding_model_name=model_name,
            engine=engine,
        )

    @classmethod
    def load(
        cls,
        index_dir: Path = FAISS_INDEX_DIR,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> "VectorDatabase":
        """Load saved FAISS index and metadata from disk without reprocessing PDFs."""
        index_file = index_dir / "beyond_vision.faiss"
        meta_file = index_dir / "chunks_metadata.json"
        if not index_file.exists() or not meta_file.exists():
            raise FileNotFoundError(
                f"FAISS index not found in {index_dir}. Run build_and_save() first."
            )
        index = faiss.read_index(str(index_file))
        chunks = json.loads(meta_file.read_text(encoding="utf-8"))
        return cls(index=index, chunks=chunks, embedding_model_name=model_name)

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        doc_type_filter: str | None = None,
        document_name_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return top-k chunks using dense FAISS cosine similarity + lightweight keyword re-ranking."""
        q_vec = self.engine.embed_query(query)
        fetch_k = (
            len(self.chunks)
            if (doc_type_filter or document_name_filter)
            else min(max(top_k * 3, 15), len(self.chunks))
        )
        scores, indices = self.index.search(q_vec, fetch_k)

        q_terms = {
            t for t in re.findall(r"[a-zA-Z0-9_]{3,}", query.lower())
            if t not in {"what", "when", "where", "which", "does", "should", "with", "from", "that", "this", "have"}
        }

        candidates: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            if doc_type_filter and chunk["document_type"] != doc_type_filter:
                continue
            if (
                document_name_filter
                and document_name_filter.lower() not in chunk["document_name"].lower()
            ):
                continue

            dense_score = float(score)
            if q_terms:
                chunk_low = chunk["text"].lower()
                overlap = sum(1 for t in q_terms if t in chunk_low) / len(q_terms)
            else:
                overlap = 0.0
            hybrid_score = 0.85 * dense_score + 0.15 * overlap

            item = dict(chunk)
            # Keep raw dense cosine score for refusal thresholding; use hybrid_score for ranking
            item["similarity_score"] = round(dense_score, 4)
            item["hybrid_score"] = round(hybrid_score, 4)
            candidates.append(item)
            if (doc_type_filter or document_name_filter) and len(candidates) >= max(top_k * 3, 12):
                break

        candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return candidates[:top_k]


if __name__ == "__main__":
    db = VectorDatabase.build_and_save()
    print(
        f"[FAISS] Built & saved index with {db.index.ntotal} vectors "
        f"to {FAISS_INDEX_DIR}"
    )
    sample_queries = [
        "What is bisection search and how does it work?",
        "What PPE or precautions are required when handling formaldehyde in a lab?",
        "What should a coach do if an athlete has a possible concussion?",
    ]
    for q in sample_queries:
        hits = db.search(q, top_k=2)
        print(f"\nQuery: {q}")
        for h in hits:
            print(
                f"  -> score={h['similarity_score']} | {h['document_name']} "
                f"(p.{h['page_number']}, {h['section']})"
            )

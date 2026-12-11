"""Stage 5: Sentence-Transformer embedding generation and persistence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from config import (
    CHUNKS_DIR,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_QUERY_PREFIX,
    FAISS_INDEX_DIR,
)


class EmbeddingEngine:
    """Wrapper around SentenceTransformer with L2-normalized vectors for cosine search."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        try:
            self.model = SentenceTransformer(
                model_name, device="cpu", local_files_only=True
            )
        except Exception:
            self.model = SentenceTransformer(model_name, device="cpu")
        self.dimension = self.model.get_embedding_dimension()

    def embed_documents(
        self, texts: list[str], batch_size: int = 16
    ) -> np.ndarray:
        """Encode document chunks into float32 L2-normalized embeddings."""
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a search query with the BGE retrieval instruction prefix."""
        prefixed = (
            f"{EMBEDDING_QUERY_PREFIX}{query}"
            if "bge-" in self.model_name.lower()
            else query
        )
        vec = self.model.encode(
            [prefixed],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vec, dtype=np.float32)


def compute_chunks_hash(chunks: list[dict[str, Any]]) -> str:
    """Compute a deterministic hash so index regeneration can detect chunk edits."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(c["chunk_id"].encode("utf-8"))
        h.update(c["text"].encode("utf-8"))
    return h.hexdigest()


def generate_and_save_embeddings(
    chunks_path: Path = CHUNKS_DIR / "all_chunks.json",
    output_dir: Path = FAISS_INDEX_DIR,
    model_name: str = EMBEDDING_MODEL_NAME,
    engine: EmbeddingEngine | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], EmbeddingEngine]:
    """Load semantic chunks, compute embeddings, and save .npy + manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chunks: list[dict[str, Any]] = json.loads(
        chunks_path.read_text(encoding="utf-8")
    )

    # Prepend light title/section context to each embedded string for stronger retrieval
    texts_to_embed = [
        f"{c['document_name']} | {c['section']}\n{c['text']}"
        for c in chunks
    ]

    if engine is None:
        engine = EmbeddingEngine(model_name=model_name)
    embeddings = engine.embed_documents(texts_to_embed)

    emb_path = output_dir / "chunk_embeddings.npy"
    np.save(emb_path, embeddings)

    manifest = {
        "embedding_model": model_name,
        "dimension": int(embeddings.shape[1]),
        "num_chunks": int(embeddings.shape[0]),
        "normalized": True,
        "chunks_sha256": compute_chunks_hash(chunks),
    }
    (output_dir / "embedding_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return embeddings, chunks, engine


if __name__ == "__main__":
    embs, chks, _ = generate_and_save_embeddings()
    print(
        f"[Embeddings] Generated {embs.shape[0]} vectors of dim {embs.shape[1]} "
        f"using {EMBEDDING_MODEL_NAME}"
    )

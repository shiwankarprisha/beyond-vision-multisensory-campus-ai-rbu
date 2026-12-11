"""Steps 6-7: embed all chunks with all-MiniLM-L6-v2 and build one FAISS index.

All lectures go into a single index; each vector's text, lecture and timestamps are
stored in vector_db/metadata.json (row i of the index = entry i of the metadata).

Usage:  python lecture_system/create_embeddings.py
"""
import json

import numpy as np

from config import CHUNK_DIR, EMBED_MODEL, VECTOR_DIR

INDEX_PATH = VECTOR_DIR / "lectures.index"
META_PATH = VECTOR_DIR / "metadata.json"


def build_index():
    import faiss
    from sentence_transformers import SentenceTransformer

    metadata = []
    for path in sorted(CHUNK_DIR.glob("*_chunks.json")):
        with open(path, "r", encoding="utf-8") as f:
            metadata.extend(json.load(f))
    if not metadata:
        raise SystemExit("No chunk files found. Run chunk_text.py first.")

    print(f"Embedding {len(metadata)} chunks...")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(
        [c["text"] for c in metadata],
        batch_size=32,
        normalize_embeddings=True,     # so inner product == cosine similarity
        show_progress_bar=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))
    np.save(VECTOR_DIR / "embeddings.npy", embeddings)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"FAISS index saved: {INDEX_PATH} ({index.ntotal} vectors)")
    return index.ntotal


if __name__ == "__main__":
    build_index()

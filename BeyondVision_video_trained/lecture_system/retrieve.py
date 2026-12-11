"""Step 8a: semantic search over the lecture chunks.

Usage:  python lecture_system/retrieve.py "What is a variable?" [--lecture 1] [-k 5]
"""
import argparse
import json

from config import EMBED_MODEL, VECTOR_DIR, fmt_time, matches

INDEX_PATH = VECTOR_DIR / "lectures.index"
META_PATH = VECTOR_DIR / "metadata.json"
_cache = {}


def index_ready():
    return INDEX_PATH.exists() and META_PATH.exists()


def reset():
    """Forget the loaded index (call after rebuilding it)."""
    _cache.clear()


def _load():
    if not _cache:
        if not index_ready():
            raise SystemExit("No vector index yet. Run create_embeddings.py first.")
        import faiss
        from sentence_transformers import SentenceTransformer
        _cache["index"] = faiss.read_index(str(INDEX_PATH))
        _cache["model"] = SentenceTransformer(EMBED_MODEL)
        with open(META_PATH, "r", encoding="utf-8") as f:
            _cache["meta"] = json.load(f)
    return _cache["index"], _cache["model"], _cache["meta"]


def retrieve(question, k=5, lecture=None):
    """Return the k most relevant chunks (optionally restricted to one lecture)."""
    index, model, meta = _load()
    q = model.encode([question], normalize_embeddings=True).astype("float32")
    search_k = index.ntotal if lecture else min(k, index.ntotal)
    scores, ids = index.search(q, search_k)
    results = []
    for score, i in zip(scores[0], ids[0]):
        if i < 0:
            continue
        chunk = meta[i]
        if lecture and not matches(chunk["lecture"], lecture):
            continue
        results.append({**chunk, "score": float(score)})
        if len(results) == k:
            break
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--lecture")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    for r in retrieve(args.question, args.k, args.lecture):
        print(f"\n[{r['lecture']} {fmt_time(r['start'])}-{fmt_time(r['end'])}] score={r['score']:.3f}")
        print(r["text"])


if __name__ == "__main__":
    main()

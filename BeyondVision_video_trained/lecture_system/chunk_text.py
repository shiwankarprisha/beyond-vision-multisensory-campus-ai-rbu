"""Step 5: group Whisper segments into ~120-word chunks (1 segment overlap), keeping timestamps.

Usage:  python lecture_system/chunk_text.py [--only 1] [--words 120]
"""
import argparse
import json

from config import CHUNK_DIR, TRANSCRIPT_DIR, matches


def _make_chunk(lecture_id, index, segments):
    return {
        "id": f"{lecture_id}_{index:04d}",
        "lecture": lecture_id,
        "start": segments[0]["start"],
        "end": segments[-1]["end"],
        "text": " ".join(s["text"].strip() for s in segments),
    }


def make_chunks(lecture_id, segments, target_words=120, overlap=1):
    chunks, current, words, new_count = [], [], 0, 0
    for seg in segments:
        if not seg["text"].strip():
            continue
        current.append(seg)
        new_count += 1
        words += len(seg["text"].split())
        if words >= target_words:
            chunks.append(_make_chunk(lecture_id, len(chunks), current))
            current = current[-overlap:] if overlap else []
            words = sum(len(s["text"].split()) for s in current)
            new_count = 0
    if current and new_count > 0:          # leftover segments not yet in a chunk
        chunks.append(_make_chunk(lecture_id, len(chunks), current))
    return chunks


def chunk_lecture(lecture_id, target_words=120):
    with open(TRANSCRIPT_DIR / f"{lecture_id}.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    chunks = make_chunks(lecture_id, data["segments"], target_words)
    out_path = CHUNK_DIR / f"{lecture_id}_chunks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4, ensure_ascii=False)
    print(f"{lecture_id}: {len(chunks)} chunks -> {out_path.name}")
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only")
    parser.add_argument("--words", type=int, default=120)
    args = parser.parse_args()
    files = [p for p in sorted(TRANSCRIPT_DIR.glob("*.json")) if matches(p.stem, args.only)]
    if not files:
        raise SystemExit("No transcripts found. Run transcribe.py first.")
    for p in files:
        chunk_lecture(p.stem, args.words)


if __name__ == "__main__":
    main()

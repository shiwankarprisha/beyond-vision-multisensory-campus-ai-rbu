"""Step 9: lecture summary, topics, key points, definitions, revision questions.

Long lectures are summarised in sections (map step) and then combined (reduce step).
Without an LLM, a simple keyword list is produced instead.

Usage:  python lecture_system/summarize.py [--only 1] [--force]
"""
import argparse
import json
import re
from collections import Counter

import llm
from config import SUMMARY_DIR, TRANSCRIPT_DIR, fmt_time, matches

SECTION_WORDS = 1200

MAP_SYSTEM = "You take careful study notes from lecture transcripts. Use only the transcript."
REDUCE_SYSTEM = (
    "You are a teaching assistant. From the section notes of one lecture, write study material "
    "in Markdown with exactly these headings: '## Summary' (one short paragraph), "
    "'## Important Topics' (bullets, include approximate [MM:SS] timestamp when shown in the notes), "
    "'## Key Points' (bullets), "
    "'## Definitions' (term: meaning bullets), '## Revision Questions' (6-8 numbered questions). "
    "Use only the notes provided."
)
STOPWORDS = set("""a about all also am an and any are as at be because been but by can could did do does
don't down for from get got had has have he her here him his how i if in into is it it's its just let like
me more most my no not now of off okay on one or our out over right say see so some that that's the their
them then there these they this to too up us was we well were what when where which who will with would yeah
you your going gonna know think want look thing things really actually sort kind""".split())


def sections(segments):
    out, current, words, start = [], [], 0, None
    for s in segments:
        if start is None:
            start = s["start"]
        current.append(s["text"].strip())
        words += len(s["text"].split())
        if words >= SECTION_WORDS:
            out.append((start, " ".join(current)))
            current, words, start = [], 0, None
    if current:
        out.append((start, " ".join(current)))
    return out


def keyword_fallback(text):
    words = [w for w in re.findall(r"[a-zA-Z']{4,}", text.lower()) if w not in STOPWORDS]
    top = Counter(words).most_common(20)
    bullets = "\n".join(f"- {w} ({n})" for w, n in top)
    return ("## Important Topics (keyword frequency)\n" + bullets +
            "\n\n_No LLM configured. Set LLM_PROVIDER to generate a full summary, key points, "
            "definitions and revision questions._\n")


def summarize_lecture(lecture_id, force=False):
    out_path = SUMMARY_DIR / f"{lecture_id}.md"
    if out_path.exists() and not force:
        return out_path.read_text(encoding="utf-8")
    with open(TRANSCRIPT_DIR / f"{lecture_id}.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    if not llm.available():
        result = keyword_fallback(data["text"])
    else:
        notes = []
        for start, text in sections(data["segments"]):
            print(f"{lecture_id}: summarising section from {fmt_time(start)}...")
            prompt = (f"Transcript section (starts at {fmt_time(start)}):\n\n{text}\n\n"
                      "Write concise bullet-point notes: topics covered, key points, any definitions.")
            notes.append(f"### Section starting {fmt_time(start)}\n" +
                         llm.generate(prompt, MAP_SYSTEM, max_tokens=700))
        print(f"{lecture_id}: combining notes...")
        result = llm.generate("Section notes:\n\n" + "\n\n".join(notes),
                              REDUCE_SYSTEM, max_tokens=1800)
        result = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", result.strip()).strip()

    out_path.write_text(result, encoding="utf-8")
    print("Saved:", out_path)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for p in sorted(TRANSCRIPT_DIR.glob("*.json")):
        if matches(p.stem, args.only):
            summarize_lecture(p.stem, args.force)


if __name__ == "__main__":
    main()

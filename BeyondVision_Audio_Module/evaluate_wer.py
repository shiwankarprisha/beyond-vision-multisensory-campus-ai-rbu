"""
Evaluate Whisper accuracy with Word Error Rate (WER).

WER = (substitutions + deletions + insertions) / words in the reference
Lower is better. 0.10 = 10 % WER (roughly 90 % of words correct).

Usage
  python evaluate_wer.py  processed/transcripts/Interview_Audio.json  refs/Interview_Audio.txt
  python evaluate_wer.py  processed/transcripts/Interview_Audio.json  refs/Interview_Audio.txt --start 0 --end 90

  --start/--end (seconds) compare only that part of the audio, so you only need
  to type the reference for e.g. the first 90 seconds.

Reference file = plain text of what was REALLY said (you type / correct it).
"""
import argparse
import json
import re
import sys

# Number words so "twenty five" and "25" are not counted as errors is out of scope;
# keep references in the same style as Whisper (digits for numbers) to stay fair.


def normalise(text: str) -> list:
    t = text.lower()
    t = t.replace("-", " ")
    t = re.sub(r"[^a-z0-9' $%.]", " ", t)          # drop punctuation
    t = re.sub(r"(?<![0-9])\.|\.(?![0-9])", " ", t)  # keep decimals like 8.6
    t = re.sub(r"\s+", " ", t).strip()
    return t.split()


def edit_ops(ref: list, hyp: list):
    """Word-level Levenshtein. Returns (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    # backtrace
    i, j, S, D, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            D += 1
            i -= 1
        else:
            I += 1
            j -= 1
    return S, D, I


def wer(ref_text: str, hyp_text: str) -> dict:
    ref, hyp = normalise(ref_text), normalise(hyp_text)
    if not ref:
        raise ValueError("Reference is empty.")
    S, D, I = edit_ops(ref, hyp)
    return {"ref_words": len(ref), "hyp_words": len(hyp),
            "substitutions": S, "deletions": D, "insertions": I,
            "WER": round((S + D + I) / len(ref), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript_json")
    ap.add_argument("reference_txt")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    a = ap.parse_args()

    tr = json.load(open(a.transcript_json, encoding="utf-8"))
    segs = tr["segments"]
    if a.start is not None or a.end is not None:
        lo = a.start or 0
        hi = a.end if a.end is not None else float("inf")
        segs = [s for s in segs if lo <= s["start"] < hi]
    hyp = " ".join(s["text"] for s in segs)
    ref = open(a.reference_txt, encoding="utf-8").read()

    r = wer(ref, hyp)
    print(json.dumps(r, indent=2))
    print(f"\nWER = {r['WER'] * 100:.1f}%   (about {100 - r['WER'] * 100:.0f}% of words correct)")


if __name__ == "__main__":
    main()

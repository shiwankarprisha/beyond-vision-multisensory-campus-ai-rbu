"""Step 8b: retrieval-augmented question answering over the lectures.

Usage:  python lecture_system/ask_question.py "What is a variable?" [--lecture 1] [-k 5]
"""
import argparse

import llm
from config import fmt_time
from retrieve import retrieve

SYSTEM = (
    "You are a teaching assistant for MIT 6.0001 (Introduction to Computer Science and "
    "Programming in Python). Answer ONLY using the lecture excerpts provided. If the excerpts "
    "do not contain the answer, say you could not find it in the lecture. Be clear and concise, "
    "and cite the sources you used like [Lecture_01 12:30]."
)


def build_context(chunks):
    return "\n\n".join(
        f"[{c['lecture']} {fmt_time(c['start'])}-{fmt_time(c['end'])}]\n{c['text']}" for c in chunks
    )


def answer_question(question, k=5, lecture=None):
    chunks = retrieve(question, k, lecture)
    if not chunks:
        return "No relevant lecture content found.", []
    if not llm.available():
        top = "\n\n".join(
            f"**[{c['lecture']} {fmt_time(c['start'])}]** {c['text']}" for c in chunks[:3]
        )
        note = ("(No LLM configured, so these are the most relevant lecture passages. "
                "Set LLM_PROVIDER to get written answers.)")
        return f"{note}\n\n{top}", chunks
    prompt = f"Lecture excerpts:\n\n{build_context(chunks)}\n\nQuestion: {question}\n\nAnswer:"
    return llm.generate(prompt, system=SYSTEM, max_tokens=800), chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--lecture")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    answer, chunks = answer_question(args.question, args.k, args.lecture)
    print("\n" + answer)
    print("\nSources:")
    for c in chunks:
        print(f"  - {c['lecture']} at {fmt_time(c['start'])} (score {c['score']:.2f})")


if __name__ == "__main__":
    main()

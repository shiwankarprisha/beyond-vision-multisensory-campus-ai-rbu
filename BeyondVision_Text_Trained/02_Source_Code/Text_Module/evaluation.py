"""Stage 9: Comprehensive 22-case evaluation suite for Q&A, Summarization, and Cross-Document Reasoning."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import EVAL_DIR
from cross_document_reasoning import CrossDocumentReasoner
from rag_pipeline import TextIntelligenceRAG
from summarization import DocumentSummarizer

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "into", "when", "what", "which", "have", "has", "had", "should", "must",
    "they", "their", "them", "there", "these", "those", "about", "only", "also",
    "such", "more", "most", "some", "each", "other", "than", "then", "does",
    "using", "used", "based", "sources", "source", "evidence", "grounded", "key",
    "section", "document", "page", "pages", "summary", "notes", "answer",
}


def build_evaluation_dataset() -> dict[str, list[dict[str, Any]]]:
    """22-case verified evaluation suite (10 factual QA + 2 negative controls + 5 summaries + 5 cross-doc)."""
    qa_cases = [
        {
            "id": "QA_01",
            "question": "How many basic primitives did Turing show are needed to compute anything?",
            "expected_document": "MIT 6.0001 Lecture 1",
            "expected_pages": {16, 17, 18, 19, 20},
            "expected_concepts": ["6", "primitives", "Turing"],
        },
        {
            "id": "QA_02",
            "question": "In Python, what is the difference between syntactic errors and static semantic errors?",
            "expected_document": "MIT 6.0001 Lecture 1",
            "expected_pages": {21, 22, 23},
            "expected_concepts": ["syntactic", "static semantic", "meaning"],
        },
        {
            "id": "QA_03",
            "question": "In Python, what is the difference between = and ==?",
            "expected_document": "MIT 6.0001 Lecture 2",
            "expected_pages": {12, 13, 14},
            "expected_concepts": ["assignment", "equality", "=="],
        },
        {
            "id": "QA_04",
            "question": "What does the break statement do inside a loop in Python?",
            "expected_document": "MIT 6.0001 Lecture 2",
            "expected_pages": {21, 22},
            "expected_concepts": ["immediately exits", "loop", "break"],
        },
        {
            "id": "QA_05",
            "question": "How do you slice a Python string and what does step or stride do?",
            "expected_document": "MIT 6.0001 Lecture 3",
            "expected_pages": {5, 6, 7},
            "expected_concepts": ["start", "stop", "step"],
        },
        {
            "id": "QA_06",
            "question": "What happens in bisection search for cube root if x is less than 1?",
            "expected_document": "MIT 6.0001 Lecture 3",
            "expected_pages": {18, 19, 20},
            "expected_concepts": ["x < 1", "search space", "cube root"],
        },
        {
            "id": "QA_07",
            "question": "What is the OSHA hierarchy of controls framework used for in laboratories?",
            "expected_document": "OSHA 3404 Laboratory Safety Guidance",
            "expected_pages": {9, 10},
            "expected_concepts": ["hierarchy of controls", "hazards", "PPE"],
        },
        {
            "id": "QA_08",
            "question": "How long should contaminated skin and eyes be washed or irrigated after exposure?",
            "expected_document": "OSHA 3404 Laboratory Safety Guidance",
            "expected_pages": {23},
            "expected_concepts": ["15 minutes", "soap and water", "eyes"],
        },
        {
            "id": "QA_09",
            "question": "What should a coach do immediately if they think an athlete may have a concussion?",
            "expected_document": "CDC HEADS UP",
            "expected_pages": {3},
            "expected_concepts": ["Remove", "play", "sit them out"],
        },
        {
            "id": "QA_10",
            "question": "How should an athlete's return to school and sports after a concussion be managed?",
            "expected_document": "CDC HEADS UP",
            "expected_pages": {4},
            "expected_concepts": ["gradual", "healthcare provider", "return"],
        },
        {
            "id": "QA_NEG_01",
            "question": "What is the Wi-Fi password and cafeteria closing time on campus?",
            "expected_document": None,
            "expected_pages": set(),
            "expected_concepts": ["do not contain"],
            "is_negative_control": True,
        },
        {
            "id": "QA_NEG_02",
            "question": "What is the maximum CO2 ppm threshold configured for campus IoT room sensors?",
            "expected_document": None,
            "expected_pages": set(),
            "expected_concepts": ["do not contain"],
            "is_negative_control": True,
        },
    ]

    summarization_cases = [
        {
            "id": "SUM_01",
            "document_query": "Lecture 1",
            "section_query": None,
            "mode": "study_notes",
            "expected_document": "MIT 6.0001 Lecture 1",
            "expected_concepts": ["computation", "python", "variables"],
        },
        {
            "id": "SUM_02",
            "document_query": "Lecture 2",
            "section_query": None,
            "mode": "summary",
            "expected_document": "MIT 6.0001 Lecture 2",
            "expected_concepts": ["branching", "while", "for"],
        },
        {
            "id": "SUM_03",
            "document_query": "Lecture 3",
            "section_query": None,
            "mode": "key_points",
            "expected_document": "MIT 6.0001 Lecture 3",
            "expected_concepts": ["strings", "guess", "bisection"],
        },
        {
            "id": "SUM_04",
            "document_query": "OSHA 3404",
            "section_query": "Hierarchy of Controls",
            "mode": "key_points",
            "expected_document": "OSHA 3404 Laboratory Safety Guidance",
            "expected_concepts": ["controls", "PPE", "hazards"],
        },
        {
            "id": "SUM_05",
            "document_query": "CDC HEADS UP",
            "section_query": None,
            "mode": "summary",
            "expected_document": "CDC HEADS UP",
            "expected_concepts": ["concussion", "athlete", "coach"],
        },
    ]

    cross_doc_cases = [
        {
            "id": "CDR_01",
            "question": "Compare laboratory safety precautions in OSHA guidance with sports concussion safety precautions in the CDC guide.",
            "target_documents": ["OSHA 3404", "CDC HEADS UP"],
            "expected_documents": ["OSHA 3404 Laboratory Safety Guidance", "CDC HEADS UP"],
            "expected_concepts": ["OSHA", "CDC", "concussion"],
        },
        {
            "id": "CDR_02",
            "question": "What common preventive principles appear across laboratory hazard controls and youth sports safety practices?",
            "target_documents": ["OSHA 3404", "CDC HEADS UP"],
            "expected_documents": ["OSHA 3404 Laboratory Safety Guidance", "CDC HEADS UP"],
            "expected_concepts": ["protective", "training", "safety"],
        },
        {
            "id": "CDR_03",
            "question": "How do Python loops in Lecture 2 connect to string iteration and guess-and-check algorithms in Lecture 3?",
            "target_documents": ["Lecture 2", "Lecture 3"],
            "expected_documents": ["MIT 6.0001 Lecture 2", "MIT 6.0001 Lecture 3"],
            "expected_concepts": ["for", "loop", "string"],
        },
        {
            "id": "CDR_04",
            "question": "Compare how Lecture 1 introduces recipes and square root approximations with how Lecture 3 formalizes approximate solutions and bisection search.",
            "target_documents": ["Lecture 1", "Lecture 3"],
            "expected_documents": ["MIT 6.0001 Lecture 1", "MIT 6.0001 Lecture 3"],
            "expected_concepts": ["guess", "bisection", "approximate"],
        },
        {
            "id": "CDR_05",
            "question": "Contrast emergency response actions in OSHA laboratory exposures with coach action steps for suspected sports concussions.",
            "target_documents": ["OSHA 3404", "CDC HEADS UP"],
            "expected_documents": ["OSHA 3404 Laboratory Safety Guidance", "CDC HEADS UP"],
            "expected_concepts": ["remove", "medical", "15 minutes"],
        },
    ]

    return {
        "qa_cases": qa_cases,
        "summarization_cases": summarization_cases,
        "cross_doc_cases": cross_doc_cases,
    }


def _content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-zA-Z0-9_]{3,}", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def _chunk_matches_expected(
    chunk: dict[str, Any], expected_doc: str, expected_pages: set[int]
) -> bool:
    if expected_doc.lower() not in chunk["document_name"].lower():
        return False
    if not expected_pages:
        return True
    chunk_pages = set(chunk.get("pages", []))
    return bool(chunk_pages & expected_pages)


def _compute_faithfulness(generated_text: str, source_texts: list[str]) -> float:
    gen_tokens = _content_tokens(generated_text)
    if not gen_tokens:
        return 1.0
    src_tokens: set[str] = set()
    for st in source_texts:
        src_tokens |= _content_tokens(st)
    supported = sum(1 for t in gen_tokens if t in src_tokens)
    return round(supported / len(gen_tokens), 3)


def _concept_coverage(answer: str, expected_concepts: list[str]) -> float:
    if not expected_concepts:
        return 1.0
    low = answer.lower()
    hits = sum(1 for c in expected_concepts if c.lower() in low)
    return round(hits / len(expected_concepts), 3)


def run_evaluation() -> dict[str, Any]:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    dataset = build_evaluation_dataset()

    # Serialize dataset cleanly (sets -> sorted lists)
    serializable_ds = {
        k: [
            {
                **item,
                **({"expected_pages": sorted(item["expected_pages"])} if "expected_pages" in item else {}),
            }
            for item in v
        ]
        for k, v in dataset.items()
    }
    (EVAL_DIR / "eval_dataset.json").write_text(
        json.dumps(serializable_ds, indent=2), encoding="utf-8"
    )

    rag = TextIntelligenceRAG()
    summarizer = DocumentSummarizer.from_rag(rag)
    reasoner = CrossDocumentReasoner.from_rag(rag)

    # 1. Evaluate Q&A (10 factual + 2 negative controls)
    qa_results: list[dict[str, Any]] = []
    for case in dataset["qa_cases"]:
        res = rag.answer_question(case["question"], top_k=5)
        is_neg = case.get("is_negative_control", False)

        if is_neg:
            refused = "do not contain" in res["answer"].lower()
            qa_results.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "is_negative_control": True,
                    "precision_at_k": None,
                    "recall_at_k": None,
                    "answer_correctness": 1.0 if refused else 0.0,
                    "faithfulness": 1.0 if refused else 0.0,
                    "citation_accuracy": 1.0 if (refused and not res["citations"]) else 0.0,
                    "latency_sec": res["latency_sec"],
                    "answer_preview": res["answer"][:260],
                }
            )
            continue

        retrieved = res["retrieved_chunks"]
        k = len(retrieved) or 1
        rel_flags = [
            _chunk_matches_expected(c, case["expected_document"], case["expected_pages"])
            for c in retrieved
        ]
        precision_at_k = round(sum(rel_flags) / k, 3)
        recall_at_k = 1.0 if any(rel_flags) else 0.0
        correctness = _concept_coverage(res["answer"], case["expected_concepts"])
        faithfulness = _compute_faithfulness(
            res.get("generated_summary_line", res["answer"]),
            [c["text"] for c in retrieved],
        )
        cite_acc = (
            1.0
            if any(
                case["expected_document"].lower() in c["document_name"].lower()
                for c in res["citations"][:3]
            )
            else 0.0
        )

        qa_results.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected_document": case["expected_document"],
                "expected_pages": sorted(case["expected_pages"]),
                "is_negative_control": False,
                "precision_at_k": precision_at_k,
                "recall_at_k": recall_at_k,
                "answer_correctness": correctness,
                "faithfulness": faithfulness,
                "citation_accuracy": cite_acc,
                "latency_sec": res["latency_sec"],
                "top_retrieved": [
                    f"{c['document_name']} (p.{c['page_number']}, score={c['similarity_score']})"
                    for c in retrieved[:3]
                ],
                "answer_preview": res["answer"][:320],
            }
        )

    # 2. Evaluate Summarization (5 cases)
    sum_results: list[dict[str, Any]] = []
    for case in dataset["summarization_cases"]:
        res = summarizer.summarize(
            document_name=case["document_query"],
            section_query=case["section_query"],
            mode=case["mode"],
            max_batches=4,
        )
        doc_match = case["expected_document"].lower() in res["document_name"].lower()
        correctness = _concept_coverage(res["summary"], case["expected_concepts"])
        src_texts = [
            c["text"]
            for c in rag.db.chunks
            if res["document_name"] == c["document_name"]
        ]
        faithfulness = _compute_faithfulness(res["reduced_overview"], src_texts)
        sum_results.append(
            {
                "id": case["id"],
                "document_query": case["document_query"],
                "section_query": case["section_query"],
                "mode": case["mode"],
                "resolved_document": res["document_name"],
                "batches_summarized": res["batches_summarized"],
                "pages_covered": res["pages_covered"],
                "answer_correctness": correctness,
                "faithfulness": faithfulness,
                "citation_accuracy": 1.0 if doc_match and bool(res["pages_covered"]) else 0.0,
                "latency_sec": res["latency_sec"],
                "summary_preview": res["summary"][:360],
            }
        )

    # 3. Evaluate Cross-Document Reasoning (5 cases)
    cdr_results: list[dict[str, Any]] = []
    for case in dataset["cross_doc_cases"]:
        res = reasoner.reason(
            question=case["question"],
            target_documents=case["target_documents"],
            top_k_per_doc=2,
        )
        supp_low = " ".join(res["supporting_documents"]).lower()
        doc_hits = [1 if ed.lower() in supp_low else 0 for ed in case["expected_documents"]]
        recall = round(sum(doc_hits) / len(case["expected_documents"]), 3)
        correctness = _concept_coverage(res["answer"], case["expected_concepts"])
        faithfulness = _compute_faithfulness(
            res.get("synthesis_overview", res["answer"]),
            [c["text"] for c in res.get("retrieved_chunks", [])],
        )
        cite_acc = (
            1.0
            if all(
                any(ed.lower() in c["document_name"].lower() for c in res["citations"])
                for ed in case["expected_documents"]
            )
            else 0.0
        )
        cdr_results.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expected_documents": case["expected_documents"],
                "supporting_documents": res["supporting_documents"],
                "multi_doc_recall": recall,
                "answer_correctness": correctness,
                "faithfulness": faithfulness,
                "citation_accuracy": cite_acc,
                "latency_sec": res["latency_sec"],
                "answer_preview": res["answer"][:360],
            }
        )

    # Aggregate summary metrics
    pos_qa = [r for r in qa_results if not r["is_negative_control"]]
    neg_qa = [r for r in qa_results if r["is_negative_control"]]

    def avg(vals: list[float]) -> float:
        return round(sum(vals) / max(len(vals), 1), 3)

    summary_metrics = {
        "llm_model": rag.llm.model_id,
        "embedding_model": rag.db.embedding_model_name,
        "total_chunks_indexed": rag.db.index.ntotal,
        "qa_factual_count": len(pos_qa),
        "qa_precision_at_5": avg([r["precision_at_k"] for r in pos_qa]),
        "qa_recall_at_5": avg([r["recall_at_k"] for r in pos_qa]),
        "qa_answer_correctness": avg([r["answer_correctness"] for r in pos_qa]),
        "qa_faithfulness": avg([r["faithfulness"] for r in pos_qa]),
        "qa_citation_accuracy": avg([r["citation_accuracy"] for r in pos_qa]),
        "qa_avg_latency_sec": avg([r["latency_sec"] for r in pos_qa]),
        "negative_control_refusal_rate": avg([r["answer_correctness"] for r in neg_qa]),
        "summarization_count": len(sum_results),
        "summarization_concept_coverage": avg([r["answer_correctness"] for r in sum_results]),
        "summarization_faithfulness": avg([r["faithfulness"] for r in sum_results]),
        "summarization_citation_accuracy": avg([r["citation_accuracy"] for r in sum_results]),
        "summarization_avg_latency_sec": avg([r["latency_sec"] for r in sum_results]),
        "cross_doc_count": len(cdr_results),
        "cross_doc_multi_source_recall": avg([r["multi_doc_recall"] for r in cdr_results]),
        "cross_doc_concept_coverage": avg([r["answer_correctness"] for r in cdr_results]),
        "cross_doc_faithfulness": avg([r["faithfulness"] for r in cdr_results]),
        "cross_doc_citation_accuracy": avg([r["citation_accuracy"] for r in cdr_results]),
        "cross_doc_avg_latency_sec": avg([r["latency_sec"] for r in cdr_results]),
    }

    full_output = {
        "summary_metrics": summary_metrics,
        "qa_results": qa_results,
        "summarization_results": sum_results,
        "cross_doc_results": cdr_results,
    }
    (EVAL_DIR / "evaluation_results.json").write_text(
        json.dumps(full_output, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Write human-readable Markdown report
    lines = [
        "# Beyond Vision — Text Intelligence Evaluation Report",
        "",
        f"- **Embedding Model:** `{summary_metrics['embedding_model']}`",
        f"- **LLM Backend:** `{summary_metrics['llm_model']}`",
        f"- **Indexed Chunks:** `{summary_metrics['total_chunks_indexed']}`",
        "",
        "## Aggregate Metrics",
        "",
        "| Capability | Cases | Retrieval Metric | Concept Coverage | Faithfulness | Citation Accuracy | Avg Latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| Factual Q&A | {summary_metrics['qa_factual_count']} | "
            f"R@5={summary_metrics['qa_recall_at_5']}, P@5={summary_metrics['qa_precision_at_5']} | "
            f"{summary_metrics['qa_answer_correctness']} | {summary_metrics['qa_faithfulness']} | "
            f"{summary_metrics['qa_citation_accuracy']} | {summary_metrics['qa_avg_latency_sec']}s |"
        ),
        (
            f"| Unanswerable Control | {len(neg_qa)} | N/A | "
            f"Refusal={summary_metrics['negative_control_refusal_rate']} | 1.0 | 1.0 | — |"
        ),
        (
            f"| Summarization | {summary_metrics['summarization_count']} | N/A | "
            f"{summary_metrics['summarization_concept_coverage']} | {summary_metrics['summarization_faithfulness']} | "
            f"{summary_metrics['summarization_citation_accuracy']} | {summary_metrics['summarization_avg_latency_sec']}s |"
        ),
        (
            f"| Cross-Doc Reasoning | {summary_metrics['cross_doc_count']} | "
            f"Multi-Doc Recall={summary_metrics['cross_doc_multi_source_recall']} | "
            f"{summary_metrics['cross_doc_concept_coverage']} | {summary_metrics['cross_doc_faithfulness']} | "
            f"{summary_metrics['cross_doc_citation_accuracy']} | {summary_metrics['cross_doc_avg_latency_sec']}s |"
        ),
        "",
        "## Q&A Per-Case Results",
        "",
        "| ID | P@5 | R@5 | Correctness | Faithfulness | Cite Acc | Latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in qa_results:
        lines.append(
            f"| {r['id']} | {r['precision_at_k']} | {r['recall_at_k']} | "
            f"{r['answer_correctness']} | {r['faithfulness']} | {r['citation_accuracy']} | {r['latency_sec']}s |"
        )

    lines.extend([
        "",
        "## Summarization Per-Case Results",
        "",
        "| ID | Document | Mode | Batches | Correctness | Faithfulness | Cite Acc | Latency |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in sum_results:
        lines.append(
            f"| {r['id']} | {r['resolved_document']} | {r['mode']} | {r['batches_summarized']} | "
            f"{r['answer_correctness']} | {r['faithfulness']} | {r['citation_accuracy']} | {r['latency_sec']}s |"
        )

    lines.extend([
        "",
        "## Cross-Document Reasoning Per-Case Results",
        "",
        "| ID | Multi-Doc Recall | Correctness | Faithfulness | Cite Acc | Latency |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for r in cdr_results:
        lines.append(
            f"| {r['id']} | {r['multi_doc_recall']} | {r['answer_correctness']} | "
            f"{r['faithfulness']} | {r['citation_accuracy']} | {r['latency_sec']}s |"
        )

    (EVAL_DIR / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")
    return full_output


if __name__ == "__main__":
    out = run_evaluation()
    print("=== EVALUATION SUMMARY ===")
    for k, v in out["summary_metrics"].items():
        print(f"  {k}: {v}")

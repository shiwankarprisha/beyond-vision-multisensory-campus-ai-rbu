# Beyond Vision — Text Intelligence Evaluation Report

- **Embedding Model:** `BAAI/bge-small-en-v1.5`
- **LLM Backend:** `google/flan-t5-small`
- **Indexed Chunks:** `201`

## Aggregate Metrics

| Capability | Cases | Retrieval Metric | Concept Coverage | Faithfulness | Citation Accuracy | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| Factual Q&A | 10 | R@5=1.0, P@5=0.36 | 0.833 | 1.0 | 1.0 | 8.136s |
| Unanswerable Control | 2 | N/A | Refusal=1.0 | 1.0 | 1.0 | — |
| Summarization | 5 | N/A | 0.933 | 0.914 | 1.0 | 41.916s |
| Cross-Doc Reasoning | 5 | Multi-Doc Recall=1.0 | 0.6 | 0.753 | 1.0 | 19.175s |

## Q&A Per-Case Results

| ID | P@5 | R@5 | Correctness | Faithfulness | Cite Acc | Latency |
|---|---:|---:|---:|---:|---:|---:|
| QA_01 | 0.4 | 1.0 | 1.0 | 1.0 | 1.0 | 8.598s |
| QA_02 | 0.4 | 1.0 | 1.0 | 1.0 | 1.0 | 5.662s |
| QA_03 | 0.2 | 1.0 | 1.0 | 1.0 | 1.0 | 8.818s |
| QA_04 | 0.4 | 1.0 | 0.667 | 1.0 | 1.0 | 3.12s |
| QA_05 | 0.4 | 1.0 | 1.0 | 1.0 | 1.0 | 11.194s |
| QA_06 | 0.4 | 1.0 | 1.0 | 1.0 | 1.0 | 8.613s |
| QA_07 | 0.4 | 1.0 | 0.667 | 1.0 | 1.0 | 15.551s |
| QA_08 | 0.2 | 1.0 | 1.0 | 1.0 | 1.0 | 5.419s |
| QA_09 | 0.2 | 1.0 | 0.0 | 1.0 | 1.0 | 9.225s |
| QA_10 | 0.6 | 1.0 | 1.0 | 1.0 | 1.0 | 5.161s |
| QA_NEG_01 | None | None | 1.0 | 1.0 | 1.0 | 0.07s |
| QA_NEG_02 | None | None | 1.0 | 1.0 | 1.0 | 0.07s |

## Summarization Per-Case Results

| ID | Document | Mode | Batches | Correctness | Faithfulness | Cite Acc | Latency |
|---|---|---|---:|---:|---:|---:|---:|
| SUM_01 | MIT 6.0001 Lecture 1: What is Computation? | study_notes | 4 | 0.667 | 0.714 | 1.0 | 56.742s |
| SUM_02 | MIT 6.0001 Lecture 2: Branching and Iteration | summary | 4 | 1.0 | 1.0 | 1.0 | 46.955s |
| SUM_03 | MIT 6.0001 Lecture 3: String Manipulation, Guess-and-Check, Approximations, Bisection | key_points | 4 | 1.0 | 1.0 | 1.0 | 58.536s |
| SUM_04 | OSHA 3404 Laboratory Safety Guidance | key_points | 4 | 1.0 | 1.0 | 1.0 | 25.355s |
| SUM_05 | CDC HEADS UP: Concussion Safety Guide for Youth Sports Coaches | summary | 4 | 1.0 | 0.857 | 1.0 | 21.991s |

## Cross-Document Reasoning Per-Case Results

| ID | Multi-Doc Recall | Correctness | Faithfulness | Cite Acc | Latency |
|---|---:|---:|---:|---:|---:|
| CDR_01 | 1.0 | 1.0 | 0.562 | 1.0 | 27.679s |
| CDR_02 | 1.0 | 0.333 | 0.958 | 1.0 | 14.31s |
| CDR_03 | 1.0 | 0.667 | 0.571 | 1.0 | 8.532s |
| CDR_04 | 1.0 | 1.0 | 0.773 | 1.0 | 18.06s |
| CDR_05 | 1.0 | 0.0 | 0.9 | 1.0 | 27.295s |
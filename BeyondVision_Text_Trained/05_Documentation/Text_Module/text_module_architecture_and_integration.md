# Beyond Vision — Text Intelligence Module Architecture & Multimodal Integration

## 1. Module Overview
The **Text Intelligence Module** provides grounded Retrieval-Augmented Generation (RAG), hierarchical Map-Reduce summarization, and balanced cross-document reasoning over campus documents:
- **Academic Lectures (MIT 6.0001 Fall 2016):** Lectures 1, 2, and 3 (80 slides total).
- **Laboratory Safety:** OSHA 3404 Laboratory Safety Guidance (52 pages).
- **Sports Safety:** CDC HEADS UP Concussion Safety Guide for Youth Sports Coaches (4 pages).

## 2. Pipeline Stages & Reusable Modules
All source modules live in `02_Source_Code/Text_Module/`:
1. `config.py`: Central paths, document catalog metadata, chunking sizes, embedding (`BAAI/bge-small-en-v1.5`) and LLM configuration (`google/flan-t5-small` on low-RAM CPU; auto-switches to `Qwen/Qwen2.5-3B-Instruct` when CUDA GPU is present, or override via `BEYOND_VISION_LLM_MODEL`).
2. `pdf_extraction.py`: Extracts text and Markdown tables page-by-page using PyMuPDF (`pymupdf`) with multi-column reading order preserved and OCR/sparse page diagnostics.
3. `text_cleaning.py`: Fixes soft-hyphen breaks, font-encoding artifacts (`ĂŶĚ` -> `and`, Wingdings bullets/arrows), and repeated running headers/footers while keeping code indentation and headings intact.
4. `chunking.py`: Produces 201 semantic heading- and paragraph-aware chunks with structured metadata (`document_name`, `document_type`, `page_number`, `section`, `topic`, `chunk_id`, `text`).
5. `embeddings.py`: Generates 384-dimensional L2-normalized `BAAI/bge-small-en-v1.5` embeddings plus a SHA-256 chunk manifest for change detection.
6. `vector_database.py`: Builds and persists the `faiss.IndexFlatIP` vector index (`03_Models/Text_Module/faiss_index/`) with `doc_type_filter` and `document_name_filter`.
7. `rag_pipeline.py`: Implements `TextIntelligenceRAG.answer_question()` with similarity threshold refusal, sentence-level evidence ranking, and page-level citations.
8. `summarization.py`: Implements `DocumentSummarizer.summarize()` using hierarchical Map-Reduce across document/section batches (`summary`, `key_points`, `study_notes`).
9. `cross_document_reasoning.py`: Implements `CrossDocumentReasoner.reason()` using balanced per-document FAISS retrieval so smaller documents (e.g., 4-page CDC guide) are never drowned out by larger manuals (52-page OSHA).
10. `evaluation.py`: Executes a 22-case test suite (10 factual Q&A, 2 unanswerable negative controls, 5 summarization tasks, 5 cross-document reasoning tasks) and saves `eval_dataset.json`, `evaluation_results.json`, and `evaluation_report.md`.
11. `run_pipeline.py`: Unified CLI entrypoint (`--rebuild`, `--evaluate`, `--ask`, `--summarize`, `--cross-doc`).

## 3. Integrating with Beyond Vision's Multimodal Backend (Audio, Video, Sensor/IoT)
To connect the Text Intelligence Module with your teammates' Audio, Video, and Sensor/IoT modules in a shared FastAPI backend:

### A. Unified Knowledge Indexing (Audio + Text)
- **Audio transcripts** from `Audio_Dataset/MIT_Lectures` or `Meetings` can be converted into the **exact same chunk JSON schema** (`document_name`, `document_type="audio_transcript"`, `page_number="00:12:30-00:14:10"` timestamp range, `section`, `topic`, `chunk_id`, `text`) and indexed into the shared FAISS store so users can query spoken explanations alongside lecture PDFs.

### B. Event-Triggered Safety & Context Retrieval (Video + Sensor -> Text)
- **Video Module** detects events (e.g., *missing lab PPE/goggles*, *athlete head impact/fall* in `Video_Dataset/Sports`).
- **Sensor/IoT Module** detects threshold alerts (e.g., *high CO2 / temperature spike* in `Sensor_Dataset`).
- When an alert occurs, the central backend calls `TextIntelligenceRAG.answer_question(...)` or `CrossDocumentReasoner.reason(...)` with a structured query + `doc_type_filter` (e.g., `doc_type_filter="lab_safety"` or `"sports_safety"`) to surface immediate grounded OSHA/CDC safety protocols with exact page references.

### C. Shared JSON Response Contract
Every capability returns a standard JSON-serializable dictionary (`answer`/`summary`, `citations`, `supporting_documents`, `latency_sec`), making it drop-in ready for a FastAPI router (`POST /api/text/qa`, `POST /api/text/summarize`, `POST /api/text/cross-reason`).

# BeyondVision_Text_Trained — Text Intelligence Module

Modular Retrieval-Augmented Generation (RAG), hierarchical Map-Reduce summarization, and balanced cross-document reasoning module for **Beyond Vision — Multi-Sensory Campus AI**.

## Contents
- `02_Source_Code/Text_Module/`: Reusable Python pipeline (`config.py`, `pdf_extraction.py`, `text_cleaning.py`, `chunking.py`, `embeddings.py`, `vector_database.py`, `rag_pipeline.py`, `summarization.py`, `cross_document_reasoning.py`, `evaluation.py`, `run_pipeline.py`)
- `03_Models/Text_Module/faiss_index/`: Persisted FAISS vector index (`beyond_vision.faiss`, `chunks_metadata.json`, `chunk_embeddings.npy`, `embedding_manifest.json`) for 201 semantic chunks (`BAAI/bge-small-en-v1.5`, 384-dim)
- `04_Outputs/Text_Module/`: Extracted text, cleaned text, semantic chunks, and 22-case evaluation dataset & results (`evaluation_report.md`)
- `05_Documentation/Text_Module/`: Architecture and multimodal backend integration guide

## Quick Usage
```bash
cd 02_Source_Code/Text_Module
python run_pipeline.py --ask "What should a coach do if an athlete may have a concussion?"
python run_pipeline.py --summarize "Lecture 1" --mode study_notes
python run_pipeline.py --cross-doc "Compare laboratory safety precautions with sports safety precautions."
```

## Evaluated Performance (22 Test Cases)
- **Factual Q&A (10 cases):** Recall@5 = `1.0`, Faithfulness = `1.0`, Citation Accuracy = `1.0`, Avg Latency = `8.14s`
- **Unanswerable Controls (2 cases):** Refusal Rate = `1.0`
- **Summarization (5 cases):** Concept Coverage = `0.933`, Faithfulness = `0.914`, Citation Accuracy = `1.0`
- **Cross-Document Reasoning (5 cases):** Multi-Doc Recall = `1.0`, Citation Accuracy = `1.0`
